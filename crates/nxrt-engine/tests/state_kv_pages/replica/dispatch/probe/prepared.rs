//! Real Metal pipeline archive export and clean-process import. Graph
//! construction still runs in each child. Never persist live feedback.
use super::*;
use anyhow::{Context, ensure};
use onnx_model_package::{
    PreparedArtifact, PreparedExport, PreparedSelection, PreparedTarget, SelectionRequest,
    archive::{PackageArchive, PackageWriter},
};
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, File, OpenOptions},
    io::{self, Read},
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    process::Command,
};

const CASE: &str = "replica::dispatch::probe::prepared::metal_pipeline_distribution";
const CHILD: &str = "NXRT_TEST_METAL_GRAPH_PACKAGE";
const PREFIX: usize = 19;
const FORKS: usize = 4;

fn child(path: &Path) -> anyhow::Result<()> {
    let (graph, weights) = nxrt_model_io::open_package_graph(
        path,
        None,
        &SelectionRequest::named("portable"),
        &Default::default(),
        None,
    )?;
    let start = Instant::now();
    let session = InferenceSession::builder()
        .execution_provider(metal()?)
        .model_graph(graph, weights)
        .build()?;
    let result = run_dense(&Work::new(PREFIX), true, FORKS, session, start)?;
    assert_eq!(result.elapsed.len(), FORKS);
    println!("verified {FORKS} Metal forks");
    Ok(())
}

fn launch(path: &Path, cache: &Path) -> anyhow::Result<(usize, usize, usize)> {
    let mut cmd = Command::new(env::current_exe()?);
    for (k, _) in env::vars_os() {
        if k.to_string_lossy().starts_with("NXRT_") {
            cmd.env_remove(k);
        }
    }
    for key in ["NXRT_TEST_PLUGIN_PATH", "NXRT_ML_DRIFT_BACKEND_LIBRARY"] {
        cmd.env(key, env::var_os(key).context(key)?);
    }
    let output = cmd
        .args([
            "--ignored",
            "--exact",
            CASE,
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, path)
        .env("NXRT_ORT_LIB", "/nonexistent/nxrt-no-ort")
        .env("NXRT_DRIFT_COMPILE_PARTITION", "1")
        .env("NXRT_DRIFT_METAL_TIMING", "1")
        .env("NXRT_DRIFT_METAL_TRANSFER_TIMING", "1")
        .env("NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR", cache)
        .output()?;
    let log = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    ensure!(
        output.status.success()
            && log.contains("test result: ok. 1 passed")
            && log.contains(&format!("verified {FORKS} Metal forks"))
            && log.matches("drift-metal inputs=").count() == FORKS,
        "expected one Metal graph per fork, inspect {log}"
    );
    // The backend emits cumulative counters on flush. Summing lines
    // would count the same pipelines multiple times.
    let last = log
        .lines()
        .rfind(|l| l.contains("drift-metal-binary-cache path="))
        .context("missing Metal cache diagnostics, use a private cache under trusted ancestors")?;
    let counter = |key| -> anyhow::Result<usize> {
        Ok(last
            .split_whitespace()
            .rev()
            .find_map(|s| s.strip_prefix(key))
            .with_context(|| format!("missing {key} in {last}"))?
            .parse()?)
    };
    Ok((counter("loaded=")?, counter("hits=")?, counter("misses=")?))
}

fn digest(mut source: impl Read) -> io::Result<String> {
    use std::fmt::Write as _;
    let mut hash = Sha256::new();
    let mut buf = [0; 16384];
    loop {
        let n = source.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    let mut hex = String::with_capacity(64);
    for byte in hash.finalize() {
        write!(hex, "{byte:02x}").unwrap();
    }
    Ok(hex)
}

// Bound each pipeline file by the bridge limit. Allow space for two
// full-size profiles and the small graph and ZIP directory in this probe.
const MAX_PIPELINES: u64 = 256 << 20;
const MAX_PACKAGE: u64 = 2 * MAX_PIPELINES + (1 << 20);

enum Expect {
    Hit(String),
    Miss,
}

struct Incoming {
    path: PathBuf,
    package: String,
    expect: Expect,
}

fn checksum(value: &str, key: &str) -> anyhow::Result<String> {
    ensure!(
        value.len() == 64 && value.bytes().all(|c| c.is_ascii_hexdigit()),
        "set {key} to a trusted SHA-256 digest from export"
    );
    Ok(value.to_ascii_lowercase())
}

impl Incoming {
    fn from_env() -> anyhow::Result<Option<Self>> {
        const PACKAGE: &str = "NXRT_TEST_METAL_PACKAGE_SHA256";
        const EXPECT: &str = "NXRT_TEST_METAL_EXPECT";
        let Some(path) = env::var_os("NXRT_TEST_METAL_IMPORT") else {
            ensure!(
                env::var_os(PACKAGE).is_none() && env::var_os(EXPECT).is_none(),
                "set NXRT_TEST_METAL_IMPORT when verifying an exported package"
            );
            return Ok(None);
        };
        let package = checksum(&env::var(PACKAGE).context(PACKAGE)?, PACKAGE)?;
        let expect = match env::var(EXPECT)
            .context("set NXRT_TEST_METAL_EXPECT to miss or the expected pipeline SHA-256")?
            .as_str()
        {
            "miss" => Expect::Miss,
            value => Expect::Hit(checksum(value, EXPECT)?),
        };
        Ok(Some(Self {
            path: path.into(),
            package,
            expect,
        }))
    }
}

// Take a bounded private snapshot before any package parser or subprocess
// sees the input. The receipt must come from the trusted producer separately.
fn receive(
    path: &Path,
    expected: &str,
    snapshot: &tempfile::NamedTempFile,
    graph: &[u8],
) -> anyhow::Result<()> {
    let source = File::open(path).with_context(|| format!("open distributed fixture {path:?}"))?;
    let size = source.metadata()?.len();
    ensure!(
        size > 0 && size <= MAX_PACKAGE,
        "expected 1..={MAX_PACKAGE} bytes for {path:?}, got {size}"
    );
    let n = io::copy(&mut source.take(size), &mut snapshot.reopen()?)?;
    ensure!(
        n == size && digest(snapshot.reopen()?)? == expected,
        "package digest mismatch for {path:?}, check the trusted export receipt"
    );
    let mut archive = PackageArchive::open(snapshot.reopen()?, Default::default())?;
    let index = archive.select_graph_index(
        None,
        &SelectionRequest::named("portable"),
        onnx_model_package::MAX_JSON_BYTES,
    )?;
    ensure!(
        archive.read(index.model_member(), graph.len() as u64)? == graph,
        "unexpected Metal fixture graph in {path:?}, use the same fixture revision"
    );
    Ok(())
}

fn write_source(portable: &Path, graph: &[u8]) -> anyhow::Result<()> {
    let manifest = br#"{"schema_version":"1.0","components":{"model":{"component_name":"model","variants":{"portable":{"variant_directory":"v","executor_info":{"nxrt":{"model_file":"graph.onnx"}}}}}}}"#;
    PackageWriter::new(File::create_new(portable)?)
        .add_file("manifest.json", manifest.len() as u64, &manifest[..])?
        .add_file("v/graph.onnx", graph.len() as u64, graph)?
        .finish()?;
    Ok(())
}

fn local_target(cold: &Path, source: &Path) -> anyhow::Result<PreparedTarget> {
    let mut files = fs::read_dir(cold)?.collect::<std::io::Result<Vec<_>>>()?;
    files.retain(|f| f.path().extension().is_some_and(|e| e == "metallib"));
    ensure!(
        files.len() == 1,
        "expected one freshly checkpointed pipeline archive in {cold:?}"
    );
    let name = files[0].file_name();
    // Only the local cold control supplies the device/OS/language cache name.
    let identify = |key| -> anyhow::Result<String> {
        Ok(digest(File::open(env::var_os(key).context(key)?)?)?)
    };
    let (graph, weights) = nxrt_model_io::open_package_graph(
        source,
        None,
        &SelectionRequest::named("portable"),
        &Default::default(),
        None,
    )?;
    let stage = nxrt_session::compute_stage_fingerprint(&graph, &weights)?;
    let target = PreparedTarget {
        graph: stage.graph,
        weights: stage.weights,
        profile: onnx_model_package::PreparedProfile {
            semantics: "two-reader-fork-v1".into(),
            provider_abi: identify("NXRT_TEST_PLUGIN_PATH")?,
            compiler_abi: identify("NXRT_ML_DRIFT_BACKEND_LIBRARY")?,
            runtime_abi: "drift-v5".into(),
            device: name.to_str().context("Metal archive filename")?.into(),
            precision: "fp32".into(),
            shape: format!("prefix-{PREFIX}-row-1"),
            capacity: (PREFIX + 1).to_string(),
            options: "partition-1".into(),
        },
    };
    Ok(target)
}

fn artifacts(path: &Path) -> anyhow::Result<nxrt_model_io::GraphArtifacts> {
    let (_, _, artifacts) = nxrt_model_io::open_package_graph_with_artifacts(
        path,
        None,
        &SelectionRequest::named("portable"),
        &Default::default(),
        None,
    )?;
    Ok(artifacts)
}

fn verify_miss(
    path: &Path,
    cache: &Path,
    target: &PreparedTarget,
    initial: (usize, usize, usize),
) -> anyhow::Result<()> {
    let artifacts = artifacts(path)?;
    let selection = artifacts.stage_prepared(
        target,
        MAX_PIPELINES,
        || {
            Err(io::Error::other(
                "unexpected target match, expected incompatible device",
            ))
        },
        |_, _| panic!("unexpected approval"),
    )?;
    ensure!(
        matches!(selection, PreparedSelection::Incompatible),
        "expected an indexed incompatible profile, check the distributed package"
    );
    assert_eq!(launch(path, cache)?, initial);
    println!(
        "Metal source fallback verified incompatible_misses={}",
        initial.2
    );
    Ok(())
}

fn verify_hit(
    path: &Path,
    replay: PathBuf,
    target: &PreparedTarget,
    expected: &str,
    misses: usize,
) -> anyhow::Result<()> {
    let artifacts = artifacts(path)?;
    fs::DirBuilder::new().mode(0o700).create(&replay)?;
    let temp = tempfile::NamedTempFile::new_in(&replay)?;
    let PreparedSelection::Admitted(admitted) = artifacts.stage_prepared(
        target,
        MAX_PIPELINES,
        || temp.reopen(),
        |t, input| Ok(t == target && digest(input)? == expected),
    )?
    else {
        anyhow::bail!("expected an exact Metal pipeline hit for {target:?}, got a miss")
    };
    let limit = admitted.metadata()?.len();
    assert_eq!(digest(admitted)?, expected);
    // Publish only the verified file under a host-selected cache name.
    let staged = replay.join(&target.profile.device);
    drop(temp.persist_noclobber(&staged)?);
    let counters = launch(path, &replay)?;
    assert_eq!(counters, (1, misses, 0));
    assert_eq!(digest(File::open(staged)?)?, expected);
    println!(
        "Metal pipelines cold_misses={misses} replay_hits={} replay_misses={} bytes={limit}",
        counters.1, counters.2
    );
    Ok(())
}

#[test]
#[ignore = "requires a trusted Drift Metal plugin and a private cache root"]
fn metal_pipeline_distribution() -> anyhow::Result<()> {
    if let Some(path) = env::var_os(CHILD) {
        return child(Path::new(&path));
    }
    let root = env::var_os("NXRT_TEST_PRIVATE_ROOT")
        .context("set NXRT_TEST_PRIVATE_ROOT to a private directory outside /tmp")?;
    let dir = tempfile::tempdir_in(fs::canonicalize(root)?)?;
    let lock = OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    let portable = dir.path().join("portable.nxrtpackage");
    let export = env::var_os("NXRT_TEST_METAL_EXPORT").map(PathBuf::from);
    let incoming = Incoming::from_env()?;
    let snapshot = tempfile::Builder::new()
        .suffix(".nxrtpackage")
        .tempfile_in(dir.path())?;
    let cold = dir.path().join("cold");
    let replay = dir.path().join("replay");
    let graph = nxrt_loader::encode_model(&nxrt_loader::Model::new(&dense_graph(PREFIX)))?;
    if let Some(input) = &incoming {
        ensure!(
            export.is_none() || matches!(input.expect, Expect::Miss),
            "only export another profile after an expected miss, unset NXRT_TEST_METAL_EXPORT for a hit"
        );
        receive(&input.path, &input.package, &snapshot, &graph)?;
    }
    write_source(&portable, &graph)?;
    let initial = launch(&portable, &cold)?;
    let (loaded, _, misses) = initial;
    ensure!(loaded == 0 && misses > 0, "expected cold Metal compilation");
    let target = local_target(&cold, &portable)?;
    println!(
        "Metal receiver device={} plugin={} bridge={}",
        target.profile.device, target.profile.provider_abi, target.profile.compiler_abi
    );
    let base = if let Some(input) = incoming {
        match input.expect {
            Expect::Hit(expected) => {
                return verify_hit(snapshot.path(), replay, &target, &expected, misses);
            }
            Expect::Miss => {
                verify_miss(snapshot.path(), &dir.path().join("miss"), &target, initial)?
            }
        }
        if export.is_none() {
            return Ok(());
        }
        snapshot.path()
    } else {
        &portable
    };

    // Extend the verified distribution on a real miss. Keep the original
    // profile and graph, and publish only after replaying the new profile.
    let warmed = tempfile::Builder::new()
        .suffix(".nxrtpackage")
        .tempfile_in(dir.path())?;
    let archive = cold.join(&target.profile.device);
    let source = File::open(&archive)?;
    let expected = digest(File::open(&archive)?)?;
    PackageArchive::open(File::open(base)?, Default::default())?.repack_with_prepared(
        warmed.reopen()?,
        [PreparedExport {
            component: "model",
            variant: "portable",
            artifact: &PreparedArtifact {
                target: target.clone(),
                file: format!("prepared/{expected}.metallib"),
            },
            length: source.metadata()?.len(),
            source,
        }],
    )?;
    ensure!(
        warmed.as_file().metadata()?.len() <= MAX_PACKAGE,
        "export exceeds the probe's {MAX_PACKAGE}-byte package limit"
    );
    let wrong = PreparedTarget {
        profile: onnx_model_package::PreparedProfile {
            device: "unmatched".into(),
            ..target.profile.clone()
        },
        ..target.clone()
    };
    verify_miss(warmed.path(), &dir.path().join("control"), &wrong, initial)?;
    verify_hit(warmed.path(), replay, &target, &expected, misses)?;
    if let Some(path) = export {
        let package = digest(warmed.reopen()?)?;
        warmed.persist_noclobber(&path).with_context(|| {
            format!("publish {path:?} on the private test volume, choose a new file")
        })?;
        println!("Metal export {path:?}");
        println!("NXRT_TEST_METAL_PACKAGE_SHA256={package}");
        println!("NXRT_TEST_METAL_EXPECT={expected}");
    }
    Ok(())
}

#[test]
fn received_package_requires_trusted_digest_and_local_graph() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("source");
    write_source(&path, b"graph")?;
    let hash = digest(File::open(&path)?)?;
    assert!(checksum("bad", "test").is_err());
    let check = |expected: &str, graph: &[u8]| -> anyhow::Result<()> {
        let snapshot = tempfile::NamedTempFile::new_in(dir.path())?;
        receive(&path, expected, &snapshot, graph)
    };
    check(&hash, b"graph")?;
    let error = check(&hash, b"other").unwrap_err();
    assert!(error.to_string().contains("fixture graph"), "{error}");
    fs::write(&path, b"replaced")?;
    let error = check(&hash, b"graph").unwrap_err();
    assert!(error.to_string().contains("digest mismatch"), "{error}");
    Ok(())
}

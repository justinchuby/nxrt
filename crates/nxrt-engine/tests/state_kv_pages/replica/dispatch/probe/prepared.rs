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
    ffi::{CStr, CString},
    fs::{self, File, OpenOptions},
    io::{self, Read},
    os::unix::{ffi::OsStrExt, fs::DirBuilderExt},
    path::{Path, PathBuf},
    process::Command,
};

const CASE: &str = "replica::dispatch::probe::prepared::metal_pipeline_distribution";
const CHILD: &str = "NXRT_TEST_METAL_GRAPH_PACKAGE";
const PREFIX: usize = 19;
const FORKS: usize = 4;

const EXPECTED_PIPELINES: &str = "NXRT_TEST_METAL_CHILD_DIGEST";
const CONTROL: &str = "NXRT_TEST_METAL_CHILD_CONTROL";
const FOREIGN_DEVICE: &str = "unmatched";
const CACHE: &str = "NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR";

fn child(path: &Path) -> anyhow::Result<()> {
    use nxrt_engine::StagePreparation;
    use nxrt_session::{ExecutionProviderOrder, SessionResources};
    // Derive the target locally and pin the same archive for graph and cache.
    let (mut target, stage) = local_target(path)?;
    let directory = PathBuf::from(env::var_os(CACHE).context(CACHE)?);
    let staged = directory.join(&target.profile.device);
    if env::var_os(CONTROL).is_some() {
        target.profile.device = FOREIGN_DEVICE.into();
    }
    let expected = env::var(EXPECTED_PIPELINES).ok();
    let expect_install = expected.is_some();
    let (tx, rx) = std::sync::mpsc::channel();
    let matching = StagePreparation::immutable_file(
        target.profile.clone(),
        MAX_PIPELINES,
        staged,
        move |actual, input| {
            let trusted = expected
                .as_ref()
                .context("unexpected Metal archive delivery on a miss")?;
            ensure!(
                actual == &target && digest(input)? == *trusted,
                "host rejected prepared artifact for {actual:?}"
            );
            tx.send(())?;
            Ok(())
        },
    )?;
    let mut other = matching.profile.clone();
    other.options.push_str("-unavailable");
    let miss = StagePreparation::embedded(other, MAX_PIPELINES, |_, _| {
        anyhow::bail!("delivered an incompatible archive")
    });
    let resolve = StagePreparation::ordered_candidates(vec![miss, matching], stage.artifacts)?;
    let start = Instant::now();
    let session = SessionResources::from(ExecutionProviderOrder::new(metal()?))
        .ep_context_candidates(resolve)
        .builder()
        .model_graph(stage.graph, stage.weights)
        .build()?;
    assert_eq!(rx.try_iter().count(), usize::from(expect_install));
    let result = run_dense(&Work::new(PREFIX), true, FORKS, session, start)?;
    assert_eq!(result.elapsed.len(), FORKS);
    println!("verified {FORKS} Metal forks");
    Ok(())
}

enum Replay<'a> {
    Source,
    Control,
    Archive(&'a str),
}

fn launch(path: &Path, cache: &Path, replay: Replay<'_>) -> anyhow::Result<(usize, usize, usize)> {
    let mut cmd = Command::new(env::current_exe()?);
    for (k, _) in env::vars_os() {
        if k.to_string_lossy().starts_with("NXRT_") {
            cmd.env_remove(k);
        }
    }
    for key in ["NXRT_TEST_PLUGIN_PATH", "NXRT_ML_DRIFT_BACKEND_LIBRARY"] {
        cmd.env(key, env::var_os(key).context(key)?);
    }
    // Language feature probing must see the same policy as the receiver.
    if let Some(value) = env::var_os("NXRT_DRIFT_METAL_DISABLE_TENSOR") {
        cmd.env("NXRT_DRIFT_METAL_DISABLE_TENSOR", value);
    }
    match replay {
        Replay::Archive(expected) => {
            cmd.env(EXPECTED_PIPELINES, expected);
        }
        Replay::Control => {
            cmd.env(CONTROL, "1");
        }
        Replay::Source => {}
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
        .env(CACHE, cache)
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

fn cache_name(bytes: &[u8]) -> anyhow::Result<String> {
    let name = CStr::from_bytes_with_nul(bytes)?.to_str()?;
    let tag = name
        .strip_suffix(".metallib")
        .context("expected a Metal archive basename")?;
    ensure!(
        !tag.is_empty()
            && tag
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')),
        "invalid Metal archive basename {name:?}, check the trusted local bridge"
    );
    Ok(name.to_owned())
}

fn local_cache_name() -> anyhow::Result<String> {
    let path = PathBuf::from(
        env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .context("set NXRT_ML_DRIFT_BACKEND_LIBRARY to the trusted Metal bridge")?,
    );
    ensure!(
        path.is_absolute(),
        "use an absolute Metal bridge path, got {path:?}"
    );
    let name = CString::new(path.as_os_str().as_bytes())?;
    type Query = unsafe extern "C" fn(*mut libc::c_char, usize) -> usize;
    // SAFETY: this ignored test requires a trusted, caller-selected local image.
    // Query only its own export from mldrift.h and keep the image loaded while
    // the function is in use. Neither path nor symbol comes from the package.
    let mut bytes = [0xffu8; 256];
    let required = unsafe {
        let image = libc::dlopen(
            name.as_ptr(),
            libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_FIRST,
        );
        ensure!(
            !image.is_null(),
            "cannot load trusted Metal bridge {path:?}"
        );
        let symbol = libc::dlsym(image, c"nxrt_drift_metal_pipeline_cache_name_v1".as_ptr());
        if symbol.is_null() {
            libc::dlclose(image);
            anyhow::bail!("rebuild {path:?} with the Metal pipeline cache name query");
        }
        let query = std::mem::transmute::<*mut libc::c_void, Query>(symbol);
        let required = query(bytes.as_mut_ptr().cast(), bytes.len());
        libc::dlclose(image);
        required
    };
    ensure!(
        (2..=bytes.len()).contains(&required),
        "no usable Metal archive identity from {path:?} (size {required})"
    );
    cache_name(&bytes[..required])
}

struct LocalStage {
    graph: nxrt_ir::Graph,
    weights: Arc<nxrt_loader::WeightStore>,
    artifacts: nxrt_model_io::GraphArtifacts,
}

fn local_target(source: &Path) -> anyhow::Result<(PreparedTarget, LocalStage)> {
    let identify = |key| -> anyhow::Result<String> {
        Ok(digest(File::open(env::var_os(key).context(key)?)?)?)
    };
    let (graph, weights, artifacts) = nxrt_model_io::open_package_graph_with_artifacts(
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
            device: local_cache_name()?,
            precision: "fp32".into(),
            shape: format!("prefix-{PREFIX}-row-1"),
            capacity: (PREFIX + 1).to_string(),
            options: "partition-1".into(),
        },
    };
    Ok((
        target,
        LocalStage {
            graph,
            weights,
            artifacts,
        },
    ))
}

fn verify_miss(
    path: &Path,
    artifacts: &nxrt_model_io::GraphArtifacts,
    cache: &Path,
    target: &PreparedTarget,
    replay: Replay<'_>,
) -> anyhow::Result<(usize, usize, usize)> {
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
    let initial = launch(path, cache, replay)?;
    ensure!(
        initial.0 == 0 && initial.2 > 0,
        "expected source compilation on a miss, got {initial:?}"
    );
    println!(
        "Metal source fallback verified incompatible_misses={}",
        initial.2
    );
    Ok(initial)
}

fn verify_hit(
    path: &Path,
    replay: PathBuf,
    target: &PreparedTarget,
    expected: &str,
    cold_misses: Option<usize>,
) -> anyhow::Result<()> {
    fs::DirBuilder::new().mode(0o700).create(&replay)?;
    // The first session starts with an empty cache. A fresh process must
    // authenticate the package again even when the destination exists.
    let staged = replay.join(&target.profile.device);
    let counters = launch(path, &replay, Replay::Archive(expected))?;
    let admitted = File::open(&staged).context("expected an exact Metal pipeline hit")?;
    let limit = admitted.metadata()?.len();
    assert_eq!(digest(admitted)?, expected);
    assert_eq!(launch(path, &replay, Replay::Archive(expected))?, counters);
    ensure!(
        counters.0 == 1 && counters.1 > 0 && counters.2 == 0,
        "expected one loaded archive, pipeline hits and zero misses, got {counters:?}"
    );
    if let Some(misses) = cold_misses {
        assert_eq!(counters.1, misses);
    }
    assert_eq!(digest(File::open(staged)?)?, expected);
    let cold = cold_misses.map_or_else(|| "skipped".into(), |n| n.to_string());
    println!(
        "Metal pipelines cold_misses={cold} replay_hits={} replay_misses={} bytes={limit}",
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
    let base = if let Some(input) = &incoming {
        ensure!(
            export.is_none() || matches!(input.expect, Expect::Miss),
            "only export another profile after an expected miss, unset NXRT_TEST_METAL_EXPORT for a hit"
        );
        receive(&input.path, &input.package, &snapshot, &graph)?;
        snapshot.path()
    } else {
        write_source(&portable, &graph)?;
        &portable
    };
    let (target, stage) = local_target(base)?;
    println!(
        "Metal receiver device={} plugin={} bridge={}",
        target.profile.device, target.profile.provider_abi, target.profile.compiler_abi
    );
    // A receiver's first model execution must use the admitted archive or
    // the actual portable fallback. Never build a throwaway control first.
    let initial = if let Some(input) = incoming {
        match input.expect {
            Expect::Hit(expected) => {
                return verify_hit(base, replay, &target, &expected, None);
            }
            Expect::Miss => {
                let fallback = verify_miss(base, &stage.artifacts, &cold, &target, Replay::Source)?;
                if export.is_none() {
                    return Ok(());
                }
                fallback
            }
        }
    } else {
        launch(base, &cold, Replay::Source)?
    };
    let (loaded, _, misses) = initial;
    ensure!(loaded == 0 && misses > 0, "expected cold Metal compilation");
    let files = fs::read_dir(&cold)?.collect::<std::io::Result<Vec<_>>>()?;
    let archives: Vec<_> = files
        .iter()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "metallib"))
        .collect();
    let archive = cold.join(&target.profile.device);
    assert_eq!(
        archives.as_slice(),
        std::slice::from_ref(&archive),
        "local preflight must predict the only emitted archive"
    );

    // Extend the verified distribution on a real miss. Keep the original
    // profile and graph, and publish only after replaying the new profile.
    let warmed = tempfile::Builder::new()
        .suffix(".nxrtpackage")
        .tempfile_in(dir.path())?;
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
    let (reloaded, stage) = local_target(warmed.path())?;
    ensure!(
        target == reloaded,
        "local target changed during repack, retry with stable binaries and model"
    );
    let wrong = PreparedTarget {
        profile: onnx_model_package::PreparedProfile {
            device: FOREIGN_DEVICE.into(),
            ..target.profile.clone()
        },
        ..target.clone()
    };
    assert_eq!(
        verify_miss(
            warmed.path(),
            &stage.artifacts,
            &dir.path().join("control"),
            &wrong,
            Replay::Control
        )?,
        initial
    );
    verify_hit(warmed.path(), replay, &target, &expected, Some(misses))?;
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
fn local_archive_name_requires_one_terminated_basename() {
    assert_eq!(
        cache_name(b"v1-Apple-123.metallib\0").unwrap(),
        "v1-Apple-123.metallib"
    );
    for name in [
        &b"../file.metallib\0"[..],
        b"/tmp/file.metallib\0",
        b"file.metallib",
        b"file.metallib\0suffix\0",
        b".metallib\0",
        b"file.other\0",
        b"\xff.metallib\0",
    ] {
        assert!(cache_name(name).is_err(), "{name:?}");
    }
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

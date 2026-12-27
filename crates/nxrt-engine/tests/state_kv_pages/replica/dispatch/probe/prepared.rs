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
    path::Path,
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
    let warmed = dir.path().join("warmed.nxrtpackage");
    let cold = dir.path().join("cold");
    let replay = dir.path().join("replay");
    let manifest = br#"{"schema_version":"1.0","components":{"model":{"component_name":"model","variants":{"portable":{"variant_directory":"v","executor_info":{"nxrt":{"model_file":"graph.onnx"}}}}}}}"#;
    let graph = nxrt_loader::encode_model(&nxrt_loader::Model::new(&dense_graph(PREFIX)))?;
    PackageWriter::new(File::create_new(&portable)?)
        .add_file("manifest.json", manifest.len() as u64, &manifest[..])?
        .add_file("v/graph.onnx", graph.len() as u64, graph.as_slice())?
        .finish()?;
    let initial = launch(&portable, &cold)?;
    let (loaded, _, misses) = initial;
    ensure!(loaded == 0 && misses > 0, "expected cold Metal compilation");
    let mut files = fs::read_dir(&cold)?.collect::<std::io::Result<Vec<_>>>()?;
    files.retain(|f| f.path().extension().is_some_and(|e| e == "metallib"));
    ensure!(
        files.len() == 1,
        "expected one freshly checkpointed pipeline archive in {cold:?}"
    );
    let name = files[0].file_name();
    // Authenticate the staged file against a digest of the local cold run.
    // Device/OS/language are recorded in the backend's cache filename.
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
    let source = File::open(files[0].path())?;
    let limit = source.metadata()?.len();
    let expected = digest(File::open(files[0].path())?)?;
    let identify = |key| -> anyhow::Result<String> {
        Ok(digest(File::open(env::var_os(key).context(key)?)?)?)
    };
    let target = PreparedTarget {
        graph: digest(graph.as_slice())?,
        weights: "none".into(),
        semantics: "two-reader-fork-v1".into(),
        provider_abi: identify("NXRT_TEST_PLUGIN_PATH")?,
        compiler_abi: identify("NXRT_ML_DRIFT_BACKEND_LIBRARY")?,
        runtime_abi: "drift-v5".into(),
        device: name.to_str().context("Metal archive filename")?.into(),
        precision: "fp32".into(),
        shape: format!("prefix-{PREFIX}-row-1"),
        capacity: (PREFIX + 1).to_string(),
        options: "partition-1".into(),
    };
    PackageArchive::open(File::open(&portable)?, Default::default())?.repack_with_prepared(
        File::create_new(&warmed)?,
        [PreparedExport {
            component: "model",
            variant: "portable",
            artifact: &PreparedArtifact {
                target: target.clone(),
                file: "prepared/pipelines".into(),
            },
            length: limit,
            source,
        }],
    )?;
    let (_, _, artifacts) = nxrt_model_io::open_package_graph_with_artifacts(
        &warmed,
        None,
        &SelectionRequest::named("portable"),
        &Default::default(),
        None,
    )?;
    let wrong = PreparedTarget {
        device: "unmatched".into(),
        ..target.clone()
    };
    assert!(matches!(
        artifacts.stage_prepared(
            &wrong,
            limit,
            || panic!("unexpected file"),
            |_, _| panic!("unexpected approval")
        )?,
        PreparedSelection::Incompatible
    ));
    // A target miss must execute the very same warmed distribution
    // using its source alone. A third directory rules out local reuse.
    assert_eq!(launch(&warmed, &dir.path().join("miss"))?, initial);
    fs::DirBuilder::new().mode(0o700).create(&replay)?;
    let temp = tempfile::NamedTempFile::new_in(&replay)?;
    let PreparedSelection::Admitted(admitted) = artifacts.stage_prepared(
        &target,
        limit,
        || temp.reopen(),
        |t, input| Ok(t == &target && digest(input)? == expected),
    )?
    else {
        anyhow::bail!("missing prepared Metal pipeline archive")
    };
    assert_eq!(digest(admitted)?, expected);
    // Publish only the verified file under a host-selected cache name.
    let staged = replay.join(name);
    drop(temp.persist_noclobber(&staged)?);
    let counters = launch(&warmed, &replay)?;
    assert_eq!(counters, (1, misses, 0));
    assert_eq!(digest(File::open(staged)?)?, expected);
    println!(
        "Metal pipelines cold_misses={misses} incompatible_misses={misses} replay_hits={} replay_misses={} bytes={limit}",
        counters.1, counters.2
    );
    Ok(())
}

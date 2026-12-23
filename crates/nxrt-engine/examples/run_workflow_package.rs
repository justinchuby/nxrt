//! Run a workflow package with caller-supplied tensors and dump its outputs.
//!
//! Usage: run_workflow_package [--variant NAME] [--mapped-plugin PROVIDER LIBRARY | --component-plugins ROUTES.json] <package_dir> <spec.json> [more specs...]
//!
//! Use `--component-plugins routes.json` with a trusted deployment file.
//! Library paths resolve relative to that file. Named routes take precedence
//! over the optional default. Unlisted components otherwise use CPU.
//! Every plugin must claim its full component. Bind fixed axes only for
//! components that receive that shape on every invocation.
//!
//! ```json
//! {
//!   "default": {"provider":"ml_drift:metal","library":"libnxrt_ep_drift.dylib"},
//!   "components": {
//!     "audio_decoder": {
//!       "provider":"ane", "registration":"ane", "library":"libnxrt_ep_ane.dylib",
//!       "options":{"ep.ane.allow_fp16_compute":"1"},
//!       "dimensions":[["latent",0,1],["latent",1,48]]
//!     }
//!   }
//! }
//! ```
//!
//! Set `program` in a spec to run a named additional workflow. Use `-` as
//! the spec argument to read one JSON-encoded spec path per stdin line. The
//! runner prints a completion line after publishing each outputs.json.
//!
//! The spec names the request inputs, the raw little-endian tensor file backing
//! each one, and where the outputs should be written. It exists so an external
//! reference implementation can be compared against this runtime numerically
//! rather than by inspecting the graph. Several specs run back to back on one
//! engine, which is how per-invocation state release is observed: a later
//! request must not see anything the earlier ones left behind.
//!
//! ```json
//! {
//!   "max_new_tokens": 3,
//!   "outputs_dir": "out",
//!   "inputs": [
//!     {"name": "request.noise", "file": "noise.f32", "shape": [1, 3, 4, 2, 2], "dtype": "f32"}
//!   ]
//! }
//! ```
//!
//! Each output tensor is written to `<outputs_dir>/<name>.bin` and its shape and
//! dtype recorded in `<outputs_dir>/outputs.json`.

use anyhow::Context;
use nxrt_engine::{
    Engine, EngineConfig, GenerateOptions, GeneratePrompt, GenerateRequest, NativeDecodeDevice,
    NativePluginHostResources, PipelineGenerateRequest,
};
use nxrt_model_io::DataType;
use nxrt_model_io::Value;
use serde::Deserialize;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct InputSpec {
    name: String,
    file: String,
    shape: Vec<i64>,
    #[serde(default = "default_dtype")]
    dtype: String,
}

fn default_dtype() -> String {
    "f32".to_string()
}

#[derive(Deserialize)]
struct Spec {
    program: Option<String>,
    #[serde(default = "default_steps")]
    max_new_tokens: usize,
    outputs_dir: String,
    #[serde(default)]
    prompt_tokens: Vec<u32>,
    inputs: Vec<InputSpec>,
}

fn default_steps() -> usize {
    1
}

fn load_value(base: &Path, spec: &InputSpec) -> anyhow::Result<Value> {
    let path = base.join(&spec.file);
    let bytes = std::fs::read(&path)?;
    let value = match spec.dtype.as_str() {
        "f32" => {
            let floats: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            Value::from_slice_f32(&floats, &spec.shape)?
        }
        "i64" => {
            let ints: Vec<i64> = bytes
                .chunks_exact(8)
                .map(|chunk| {
                    i64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ])
                })
                .collect();
            Value::from_slice_i64(&ints, &spec.shape)?
        }
        "u8" => Value::from_raw_bytes(bytes, &spec.shape, DataType::Uint8)?,
        "bool" => Value::from_raw_bytes(bytes, &spec.shape, DataType::Bool)?,
        other => anyhow::bail!("unsupported dtype {other}"),
    };
    Ok(value)
}

fn run_spec(engine: &mut Engine, spec_path: &Path, load_ms: f64) -> anyhow::Result<()> {
    let spec: Spec = serde_json::from_slice(&std::fs::read(spec_path)?)?;
    let spec_base = spec_path.parent().unwrap_or(Path::new(".")).to_path_buf();

    let options = GenerateOptions {
        max_new_tokens: spec.max_new_tokens,
        ..Default::default()
    };
    let mut request = PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(spec.prompt_tokens.clone()),
        options,
    });
    for input in &spec.inputs {
        request = request.with_input(&input.name, load_value(&spec_base, input)?);
    }

    let ran = std::time::Instant::now();
    let outputs = engine.run_named_pipeline_outputs(spec.program.as_deref(), request)?;
    let elapsed = ran.elapsed();

    let out_dir = spec_base.join(&spec.outputs_dir);
    std::fs::create_dir_all(&out_dir)?;
    let mut manifest = serde_json::Map::new();
    for (name, value) in outputs.iter() {
        let (dtype, suffix) = match value.dtype() {
            DataType::Float32 => ("float32", "f32"),
            DataType::Float16 => ("float16", "f16"),
            DataType::BFloat16 => ("bfloat16", "bf16"),
            DataType::Int64 => ("int64", "i64"),
            DataType::Uint8 => ("uint8", "u8"),
            DataType::Bool => ("bool", "bool"),
            other => anyhow::bail!("unsupported output dtype {other:?} for '{name}'"),
        };
        let bytes = value.to_raw_bytes()?;
        std::fs::write(out_dir.join(format!("{name}.bin")), bytes)?;
        manifest.insert(
            name.clone(),
            serde_json::json!({"shape": value.shape(), "dtype": dtype, "suffix": suffix}),
        );
    }
    manifest.insert(
        "__timing_ms".to_string(),
        serde_json::json!({"load": load_ms, "run": elapsed.as_secs_f64() * 1000.0}),
    );
    std::fs::write(
        out_dir.join("outputs.json"),
        serde_json::to_vec_pretty(&serde_json::Value::Object(manifest))?,
    )?;
    eprintln!("wrote {} outputs to {}", outputs.len(), out_dir.display());
    Ok(())
}

fn arguments(
    args: impl Iterator<Item = String>,
) -> anyhow::Result<(EngineConfig, PathBuf, Vec<PathBuf>)> {
    let mut args = args.peekable();
    let mut config = EngineConfig::default();
    while args.peek().is_some_and(|arg| arg.starts_with("--")) {
        let Some(option) = args.next() else { break };
        let mut value = |label: &str| {
            args.next()
                .filter(|arg| !arg.trim().is_empty() && !arg.starts_with("--"))
                .ok_or_else(|| anyhow::anyhow!("{option} requires {label}"))
        };
        match option.as_str() {
            "--variant" if config.package_variant.is_none() => {
                config.package_variant = Some(value("a package variant name from manifest.json")?);
            }
            "--component-plugins"
                if config.native_device.is_none() && config.host_placement.is_none() =>
            {
                let path = value("a deployment JSON path")?;
                config.native_device = Some(NativeDecodeDevice::Cpu);
                config.host_placement = Some(std::sync::Arc::new(
                    nxrt_engine::native_decode::WorkflowPlugins::from_file(Path::new(&path))
                        .with_context(|| format!("read workflow plugin routes from {path}"))?,
                ));
            }
            "--mapped-plugin"
                if config.native_device.is_none() && config.host_placement.is_none() =>
            {
                config.native_device = Some(NativeDecodeDevice::Plugin {
                    provider_name: value("a provider name and plugin library path")?,
                    library: value("a plugin library path")?.into(),
                    registration_name: None,
                    session_options: Default::default(),
                    require_full_graph: true,
                    dimension_overrides: Vec::new(),
                    plugin_host_resources: Some(NativePluginHostResources::MappedWeights),
                });
            }
            _ => anyhow::bail!(
                "unexpected or repeated {option}. Use --variant NAME once and choose either --mapped-plugin PROVIDER LIBRARY or --component-plugins ROUTES.json"
            ),
        }
    }
    let package_dir = PathBuf::from(args.next().ok_or_else(|| {
        anyhow::anyhow!("supply the package directory followed by at least one spec.json")
    })?);
    let spec_paths: Vec<PathBuf> = args.map(PathBuf::from).collect();
    anyhow::ensure!(!spec_paths.is_empty(), "at least one spec is required");

    Ok((config, package_dir, spec_paths))
}

fn serve_specs(
    reader: impl BufRead,
    mut writer: impl Write,
    mut run: impl FnMut(&Path) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    for (index, line) in reader.lines().enumerate() {
        let path: PathBuf = serde_json::from_str(&line?)
            .with_context(|| format!("expected a JSON spec path on stdin line {}", index + 1))?;
        run(&path)?;
        writeln!(writer, "ok")?;
        writer.flush()?;
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let (config, package_dir, spec_paths) = arguments(std::env::args().skip(1))?;
    let started = std::time::Instant::now();
    let mut engine = Engine::from_dir(&package_dir, config)?;
    let mut load_ms = started.elapsed().as_secs_f64() * 1000.0;
    let mut run = |path: &Path| {
        run_spec(&mut engine, path, std::mem::take(&mut load_ms))
            .with_context(|| format!("run workflow spec {}", path.display()))
    };
    for spec_path in &spec_paths {
        if spec_path == Path::new("-") {
            serve_specs(std::io::stdin().lock(), std::io::stdout().lock(), &mut run)?;
        } else {
            run(spec_path)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn component_routes_are_explicit_and_exclusive() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("routes.json");
        std::fs::write(
            &path,
            r#"{"components":{"stage":{"provider":"test","library":"fixture.so","dimensions":[["x",0,3]]}}}"#,
        )?;
        let parse = |extra: &[&str]| {
            arguments(
                ["--component-plugins", path.to_str().unwrap()]
                    .into_iter()
                    .chain(extra.iter().copied())
                    .chain(["pkg", "spec"])
                    .map(String::from),
            )
        };
        let (config, _, _) = parse(&[])?;
        let policy = config.host_placement.unwrap();
        let scope = nxrt_engine::ProcessorAllocationScope::standalone(4096);
        assert!(policy.for_component("other", &scope)?.is_none());
        let owner = policy.for_component("stage", &scope)?.unwrap();
        assert_eq!(owner.component_dimensions(), &[("x".to_owned(), 0, 3)]);
        assert!(parse(&["--mapped-plugin", "test", "fixture.so"]).is_err());
        assert!(parse(&["--component-plugins", "other.json"]).is_err());
        std::fs::write(&path, r#"{"components":{}}"#)?;
        assert!(parse(&[]).is_err());
        Ok(())
    }

    #[test]
    fn stdin_acknowledges_only_completed_specs() {
        let mut ack = Vec::new();
        let mut calls = Vec::new();
        let input = b"\"a b.json\"\n\"two.json\"\ninvalid\n";
        let error = serve_specs(&input[..], &mut ack, |path| {
            calls.push(path.to_owned());
            Ok(())
        })
        .unwrap_err();
        assert_eq!(
            calls,
            [PathBuf::from("a b.json"), PathBuf::from("two.json")]
        );
        assert_eq!(ack, b"ok\nok\n");
        assert!(error.to_string().contains("line 3"));
        ack.clear();
        assert!(serve_specs(&input[..], &mut ack, |_| anyhow::bail!("failed")).is_err());
        assert!(ack.is_empty());
    }

    #[test]
    fn package_selection_is_explicit_and_applies_to_every_spec() {
        let parse = |args: &[&str]| arguments(args.iter().map(|s| s.to_string()));
        let (default, _, _) = parse(&["pkg", "first"]).unwrap();
        assert!(default.package_variant.is_none());
        let (config, path, specs) = parse(&["--variant", "second", "pkg", "one", "two"]).unwrap();
        assert_eq!(config.package_variant.as_deref(), Some("second"));
        assert_eq!(path, Path::new("pkg"));
        assert_eq!(specs, [PathBuf::from("one"), PathBuf::from("two")]);
        let (config, _, _) = parse(&[
            "--mapped-plugin",
            "test",
            "lib",
            "--variant",
            "second",
            "pkg",
            "one",
        ])
        .unwrap();
        assert!(
            matches!(config.native_device, Some(NativeDecodeDevice::Plugin {
            provider_name, require_full_graph: true, plugin_host_resources: Some(NativePluginHostResources::MappedWeights), ..
        }) if provider_name == "test")
        );
        for args in [
            &["--mapped-plugin", "test"][..],
            &["--variant"][..],
            &["--variant", " "],
            &["pkg"],
            &[],
        ] {
            assert!(parse(args).is_err());
        }
    }
}

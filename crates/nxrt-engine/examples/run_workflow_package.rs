//! Run a workflow package with caller-supplied tensors and dump its outputs.
//!
//! Usage: run_workflow_package [--variant NAME] [--mapped-plugin PROVIDER LIBRARY] <package_dir> <spec.json> [more specs...]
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

use nxrt_engine::{
    Engine, EngineConfig, GenerateOptions, GeneratePrompt, GenerateRequest, NativeDecodeDevice,
    NativePluginHostResources, PipelineGenerateRequest,
};
use nxrt_model_io::DataType;
use nxrt_model_io::Value;
use serde::Deserialize;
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
    let outputs = engine.run_pipeline_outputs(request)?;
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
    println!("wrote {} outputs to {}", outputs.len(), out_dir.display());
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
            "--mapped-plugin" if config.native_device.is_none() => {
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
                "unexpected or repeated {option}. Use --variant NAME and --mapped-plugin PROVIDER LIBRARY at most once each"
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

fn main() -> anyhow::Result<()> {
    let (config, package_dir, spec_paths) = arguments(std::env::args().skip(1))?;
    let started = std::time::Instant::now();
    let mut engine = Engine::from_dir(&package_dir, config)?;
    let load_ms = started.elapsed().as_secs_f64() * 1000.0;
    for spec_path in &spec_paths {
        run_spec(&mut engine, spec_path, load_ms)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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

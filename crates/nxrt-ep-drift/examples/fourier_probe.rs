//! Offline single-input inference probe. Run under the shared Darwin benchmark lock.
use anyhow::{Context, Result, ensure};
use nxrt_ep_api::ExecutionProvider;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::DataType;
use nxrt_session::{InferenceSession, PluginExecutionProvider, Tensor};
use std::{path::Path, sync::Arc, time::Instant};

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.first().is_some_and(|arg| arg == "--convert") {
        ensure!(
            args.len() == 3,
            "usage: fourier_probe --convert source.onnx current.onnx"
        );
        let (mut graph, weights) =
            nxrt_loader::load_model_with_weights(&args[1], &Default::default())?;
        onnx_std::pipeline::require_current_opset(&mut graph)
            .context("convert complete graph to the current ONNX opset")?;
        nxrt_loader::write_model(
            &nxrt_loader::Model::new(&graph).with_weights(&weights),
            &args[2],
        )?;
        return Ok(());
    }
    ensure!(
        args.len() == 9,
        "usage: fourier_probe model.onnx cpu|metal|metal-plugin backend-or-plugin.dylib input-name shape-csv f32|f64 input.bin output.bin repetitions"
    );
    let shape = args[4]
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<Vec<usize>, _>>()
        .context("parse shape-csv as nonnegative extents")?;
    let dtype = match args[5].as_str() {
        "f32" => DataType::Float32,
        "f64" => DataType::Float64,
        other => anyhow::bail!("unsupported probe input dtype {other}; choose f32 or f64"),
    };
    let input = Tensor::from_raw(
        dtype,
        shape.clone(),
        &std::fs::read(&args[6]).context("read input.bin")?,
    )?;
    let repeats: usize = args[8].parse().context("parse repetitions")?;
    let cpu: Arc<dyn ExecutionProvider> = Arc::new(CpuExecutionProvider::new()?);
    let ep: Arc<dyn ExecutionProvider> = match args[1].as_str() {
        "cpu" => cpu.clone(),
        "metal" => {
            // SAFETY: the caller explicitly selects a trusted synchronous Drift v5 runtime.
            Arc::from(unsafe { nxrt_ep_drift::open_provider(Path::new(&args[2]), "metal") }?)
        }
        "metal-plugin" => {
            let spec = nxrt_session::plugin_interop::NativePluginSpec::host(
                args[2].clone().into(),
                Some("ml_drift:metal".into()),
                "metal",
                "metal",
                Default::default(),
                nxrt_session::plugin_interop::PluginPlacement::AllowCpuFallback,
            )?;
            Arc::new(PluginExecutionProvider::new(spec, cpu.clone())?)
        }
        other if other.starts_with("plugin:") => {
            let registration = other.trim_start_matches("plugin:");
            let (registration, options) = if registration == "ane-fp16" {
                (
                    "ane",
                    nxrt_ep_api::abi::PluginSessionOptions::new([(
                        "ep.ane.allow_fp16_compute".into(),
                        "1".into(),
                    )])?,
                )
            } else {
                (registration, Default::default())
            };
            let spec = nxrt_session::plugin_interop::NativePluginSpec::host(
                args[2].clone().into(),
                Some(registration.into()),
                registration,
                registration,
                options,
                nxrt_session::plugin_interop::PluginPlacement::AllowCpuFallback,
            )?;
            Arc::new(PluginExecutionProvider::new(spec, cpu.clone())?)
        }
        other => anyhow::bail!(
            "unsupported provider {other}; choose cpu, metal, metal-plugin, or plugin:REGISTRATION"
        ),
    };
    let mut builder = InferenceSession::builder()
        .model(&args[0])
        .execution_provider(ep)
        .cpu_fallback_provider(cpu);
    for (axis, extent) in shape.into_iter().enumerate() {
        builder = builder.dimension_override(&args[3], axis, extent);
    }
    let mut session = builder.build().context("build probe session")?;
    eprintln!("placement: {:?}", session.heterogeneous_placement_report());
    eprintln!(
        "fallback: {:?}",
        session.execution_provider_fallback_report()
    );
    ensure!(
        session.inputs().len() == 1,
        "probe requires exactly one runtime input; supply scalar controls as initializers"
    );
    let feed = [(args[3].as_str(), &input)];
    let fourier_before = nxrt_ep_cpu::kernels::dft::dft_fast_path_hits();
    let result = session.run(&feed)?;
    eprintln!(
        "cpu_fourier_fast_transforms={}",
        nxrt_ep_cpu::kernels::dft::dft_fast_path_hits() - fourier_before
    );
    ensure!(result.len() == 1, "probe requires exactly one graph output");
    std::fs::write(&args[7], result[0].as_bytes()).context("write output.bin")?;
    println!("shape={:?} dtype={:?}", result[0].shape, result[0].dtype);
    if repeats != 0 {
        for _ in 0..5 {
            session.run(&feed)?;
        }
        let mut times = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            // Native run is synchronous and returns complete Host outputs.
            let start = Instant::now();
            let out = session.run(&feed)?;
            std::hint::black_box(out[0].as_bytes());
            times.push(start.elapsed().as_secs_f64() * 1000.);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "median_ms={} min_ms={} max_ms={} samples={times:?}",
            times[times.len() / 2],
            times[0],
            times[times.len() - 1]
        );
    }
    Ok(())
}

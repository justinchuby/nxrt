//! One process per arm. Compare emitted files with identical inputs and a
//! caller-selected CPU or exclusive first-party Drift Metal provider.
#[path = "state_kv_probe/handoff.rs"]
mod handoff;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_session::{
    DevicePreference, InferenceSession, PluginExecutionProvider, Tensor,
    plugin_interop::{NativePluginSpec, PluginPlacement, is_plugin_fused_node},
};
use std::{error::Error, path::PathBuf, sync::Arc, time::Instant};

fn feedback(g: &nxrt_ir::Graph) -> Result<nxrt_ir::state::KvBinding, Box<dyn Error>> {
    let ([k, v, _, _, _], [_, next_k, next_v]) = (g.inputs(), g.outputs()) else {
        return Err("expected state_kv portable.onnx input and output ports".into());
    };
    Ok(nxrt_ir::state::KvBinding {
        past: [*k, *v],
        present: Some([*next_k, *next_v]),
        capacity: 64.try_into()?,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let file = PathBuf::from(args.next().ok_or("provide a state_kv example model")?);
    let mode = args
        .next()
        .ok_or("provide a positive iteration count or --handoff")?;
    let handoff = mode == "--handoff";
    let iters: usize = if handoff {
        0
    } else {
        let n = mode
            .into_string()
            .map_err(|_| "invalid iteration count")?
            .parse()?;
        if n == 0 {
            return Err("at least one warm iteration required".into());
        }
        n
    };
    let mut args = args.peekable();
    let guarded = args.next_if(|v| v == "--guarded").is_some() || handoff;
    let plugin = args.next().map(PathBuf::from);
    let metal = plugin.is_some();
    let start = Instant::now();
    let (g, w) = nxrt_loader::load_model_ir_with_weights(&file, &Default::default())?;
    let b = InferenceSession::builder();
    let b = if let Some(path) = plugin {
        let spec = NativePluginSpec::host(
            path,
            Some("ml_drift:metal".into()),
            "ml_drift",
            "metal",
            Default::default(),
            PluginPlacement::Exclusive,
        )?;
        b.execution_provider(Arc::new(PluginExecutionProvider::new(
            spec,
            Arc::new(CpuExecutionProvider::new()?),
        )?))
    } else {
        b.device(DevicePreference::Cpu)
    };
    enum Runner {
        Guarded(Box<nxrt_session::state::StateSession>),
        Plain(Box<InferenceSession>),
    }
    let mut runner = if guarded {
        let binding = feedback(&g)?;
        Runner::Guarded(Box::new(b.build_kv_graph(g, w, &[binding])?))
    } else {
        Runner::Plain(Box::new(b.model_graph(g, w).build()?))
    };
    let prepared = match &runner {
        Runner::Guarded(s) => s.graph(),
        Runner::Plain(s) => s.graph(),
    };
    let build = start.elapsed();
    let nodes = prepared.num_nodes();
    let claimed = prepared
        .nodes()
        .values()
        .filter(|n| is_plugin_fused_node(n))
        .count();
    if metal && (claimed == 0 || claimed != nodes) {
        return Err(format!(
            "expected exclusive Metal placement, got {claimed}/{nodes} plugin nodes"
        )
        .into());
    }
    if handoff {
        let Runner::Guarded(s) = runner else {
            return Err("handoff requires the state_kv portable.onnx example".into());
        };
        println!("middle metal={metal} plugin_nodes={claimed}/{nodes}");
        return handoff::run(&file, *s);
    }
    let tensor = |l, d, data: &[f32]| Tensor::from_f32(&[1, 1, l, d], data);
    let k = (0..34)
        .map(|i| (i as f32 - 16.0) / 16.0)
        .collect::<Vec<_>>();
    let v = (0..51)
        .map(|i| (i as f32 - 25.0) / 16.0)
        .collect::<Vec<_>>();
    let pk = tensor(15, 2, &k[..30])?;
    let pv = tensor(15, 3, &v[..45])?;
    let q = tensor(2, 2, &[0.; 4])?;
    let dk = tensor(2, 2, &k[30..])?;
    let dv = tensor(2, 3, &v[45..])?;
    let inputs = [
        ("past_key_values.0.key", &pk),
        ("past_key_values.0.value", &pv),
        ("query", &q),
        ("key", &dk),
        ("value", &dv),
    ];
    let mut times = Vec::with_capacity(iters + 1);
    for _ in 0..=iters {
        let start = Instant::now();
        let outputs = match &mut runner {
            Runner::Guarded(s) => s.run(&inputs)?,
            Runner::Plain(s) => s.run(&inputs)?,
        };
        let context = outputs[0].to_vec_f32();
        let key = outputs[1].to_vec_f32();
        let value = outputs[2].to_vec_f32();
        times.push(start.elapsed().as_nanos());
        assert_eq!(key, k);
        assert_eq!(value, v);
        assert_eq!(context.len(), 6);
        for (i, x) in context.iter().enumerate() {
            let expected = (i as f32 % 3.0 - 1.) / 16.;
            assert!(
                (x - expected).abs() < 2e-5,
                "context[{i}]={x}, expected {expected}"
            );
        }
    }
    let first = times.remove(0);
    times.sort_unstable();
    println!(
        "metal={metal} guarded={guarded} plugin_nodes={claimed}/{nodes} build_ns={} first_ns={first} warm_n={iters} p50_ns={} p95_ns={}",
        build.as_nanos(),
        times[iters / 2],
        times[(iters - 1) * 95 / 100]
    );
    Ok(())
}

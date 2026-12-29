//! Matched steady-stream controls. Select a single ignored test per fresh
//! process with docs/validation/state-kv/typed_stream.py.
use super::*;
use nxrt_session::{
    PluginExecutionProvider,
    plugin_interop::{NativePluginSpec, PluginPlacement, is_plugin_fused_node},
};
use std::time::Instant;

const CHANNELS: usize = 32;
const WIDTH: usize = 128;
const STEPS: usize = 73;

#[derive(Default)]
struct Reference {
    raw: [[f32; 2]; CHANNELS],
    filtered: [[f32; 4]; CHANNELS],
}

impl Reference {
    fn check(&mut self, input: &[f32], output: &[f32], raw: &[f32], filtered: &[f32]) {
        assert_eq!(output.len(), input.len());
        for (i, &x) in input.iter().enumerate() {
            let c = i / WIDTH;
            let a = &mut self.raw[c];
            let b = &mut self.filtered[c];
            let y = a[0] * 0.25 - a[1] * 0.5 + x;
            assert_eq!(output[i], b[0] * 0.25 - b[2] * 0.5 + y);
            *a = [a[1], x];
            b.rotate_left(1);
            b[3] = y;
        }
        assert_eq!(raw, self.raw.as_flattened());
        assert_eq!(filtered, self.filtered.as_flattened());
    }
}

fn samples(step: usize) -> Vec<f32> {
    (0..CHANNELS * WIDTH)
        .map(|j| ((j * 13 + step * 7) % 31) as f32 - 15.)
        .collect()
}

fn measure(gpu: bool, typed: bool) -> anyhow::Result<()> {
    let mut oracle = Reference::default();
    let mut elapsed = [0; STEPS];
    // The last step inspects publication addresses outside all timed calls.
    let steps = elapsed.iter_mut().map(Some).chain([None]).enumerate();
    let mut relocated = 0;
    let begin = Instant::now();
    let group = SharedWeightGroup::new("stream");
    let (graph, pairs) = chain_graph(WIDTH, &[0.25, -0.5, 1.].repeat(CHANNELS));
    let store = Arc::new(WeightStore::new());
    let histories = [2, 4].map(|w| vec![0.; CHANNELS * w]);
    let setup;
    if typed {
        let provider: Box<dyn ExecutionProvider> = if gpu {
            metal()?
        } else {
            Box::new(CpuExecutionProvider::new()?)
        };
        let plan = ConvChainPlan::probe(&graph, &pairs).unwrap();
        let chain =
            ConvChain::select(plan, &[provider.as_ref()], &store, &group, CHANNELS * 3 * 4)?
                .program
                .unwrap();
        assert_eq!(chain.regions().len(), 2);
        assert_eq!(chain.provider(), provider.name());
        assert_eq!(chain.is_fused(), gpu && crate::whole_partition_enabled());
        let head = StateHandle::new(chain.initial(histories.into())?);
        setup = begin.elapsed();
        for (i, time) in steps {
            let x = samples(i);
            let start = Instant::now();
            let ticket = head.reserve(&head.version()?)?;
            let step = chain.stage(
                ticket.base().get(),
                &x,
                WIDTH,
                CHANNELS * (2 * WIDTH + 6) * 4,
            )?;
            let committed = if let Some(time) = time {
                let pin = ticket.publish_pinned(step.state)?;
                *time = start.elapsed().as_nanos();
                pin
            } else {
                let addresses: Vec<_> = step.state.histories().iter().map(Vec::as_ptr).collect();
                let pin = ticket.publish_pinned(step.state)?;
                for (ptr, history) in addresses.into_iter().zip(pin.get().histories()) {
                    if ptr != history.as_ptr() {
                        relocated += std::mem::size_of_val(history.as_slice());
                    }
                }
                pin
            };
            let h = committed.get().histories();
            oracle.check(&x, &step.signal, &h[0], &h[1]);
        }
    } else {
        let builder = InferenceSession::builder()
            .model_graph(graph, store)
            .weight_sharing_group(&group);
        let builder = if gpu {
            let path =
                std::env::var_os("NXRT_TEST_PLUGIN_PATH").expect("select a trusted Drift plugin");
            let spec = NativePluginSpec::host(
                path.into(),
                Some("ml_drift:metal".into()),
                "ml_drift",
                "metal",
                Default::default(),
                PluginPlacement::Exclusive,
            )?;
            builder.execution_provider(Arc::new(PluginExecutionProvider::new(
                spec,
                Arc::new(CpuExecutionProvider::new()?),
            )?))
        } else {
            builder.device(DevicePreference::Cpu)
        };
        let mut session = builder.build()?;
        if gpu {
            let nodes = session
                .whole_native_graph()
                .expect("expected a single compiled Drift host region")
                .nodes();
            assert!(!nodes.is_empty() && nodes.values().all(is_plugin_fused_node));
        }
        let mut h = [
            Tensor::from_f32(&[1, CHANNELS, 2], &histories[0])?,
            Tensor::from_f32(&[1, CHANNELS, 4], &histories[1])?,
        ];
        setup = begin.elapsed();
        for (i, time) in steps {
            let x = samples(i);
            let input = Tensor::from_f32(&[1, CHANNELS, WIDTH], &x)?;
            let start = Instant::now();
            let [y, a, b]: [Tensor; 3] = session
                .run(&[("x", &input), ("past1", &h[0]), ("past2", &h[1])])?
                .try_into()
                .unwrap();
            if let Some(time) = time {
                h = [a, b];
                *time = start.elapsed().as_nanos();
            } else {
                let addresses = [
                    a.try_as_host_bytes()?.as_ptr(),
                    b.try_as_host_bytes()?.as_ptr(),
                ];
                h = [a, b];
                for (ptr, history) in addresses.into_iter().zip(&h) {
                    let bytes = history.try_as_host_bytes()?;
                    if ptr != bytes.as_ptr() {
                        relocated += bytes.len();
                    }
                }
            }
            oracle.check(&x, &y.to_vec_f32(), &h[0].to_vec_f32(), &h[1].to_vec_f32());
        }
    }
    let first = elapsed[0];
    let warm = &mut elapsed[9..];
    warm.sort_unstable();
    eprintln!(
        "stream gpu={gpu} typed={typed} checked={} setup_ns={} first_ns={first} warm_p50_ns={} warm_p95_ns={} publication_relocated_bytes={relocated}",
        STEPS + 1,
        setup.as_nanos(),
        warm[31],
        warm[60]
    );
    Ok(())
}

#[test]
fn cpu_parity() -> anyhow::Result<()> {
    measure(false, false)?;
    measure(false, true)
}

#[test]
#[ignore = "release measurement"]
fn cpu_tensors() -> anyhow::Result<()> {
    measure(false, false)
}

#[test]
#[ignore = "release measurement"]
fn cpu_typed() -> anyhow::Result<()> {
    measure(false, true)
}

#[test]
#[ignore = "release measurement with a trusted Drift Metal plugin"]
fn metal_tensors() -> anyhow::Result<()> {
    measure(true, false)
}

#[test]
#[ignore = "release measurement with a trusted Drift Metal backend"]
fn metal_typed() -> anyhow::Result<()> {
    measure(true, true)
}

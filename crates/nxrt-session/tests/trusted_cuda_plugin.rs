#![allow(clippy::result_large_err)]

use std::{path::PathBuf, sync::Arc};

use nxrt_ep_api::DeviceGraphExecutable;
use nxrt_ep_api::device_recording::FixedReplayStorage;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{DataType, DeviceType, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
use nxrt_session::{
    InferenceSession, PluginExecutionProvider, Tensor, plugin_interop::PluginDeviceEnumeration,
    plugin_interop::PluginDeviceFactory, plugin_interop::PluginDeviceGeometry,
    plugin_interop::StrictDevicePluginSpec,
};

#[path = "support/half_tree.rs"]
mod half_tree;
#[path = "support/legacy_ml_classifier.rs"]
mod legacy_ml_classifier;
#[path = "support/mixed_device_cover.rs"]
mod mixed_device_cover;

#[test]
#[ignore = "requires an NVIDIA GPU and NXRT_CUDA_EP_LIB set to the absolute CUDA cdylib path"]
fn cuda_factory_sealed_executable_replays_exact_segments() -> Result<(), Box<dyn std::error::Error>>
{
    use nxrt_ep_api::{DeviceGraphOwner, DeviceGraphSlot};
    use nxrt_session::plugin_interop::cuda::CudaPluginFactoryHandle;

    let factory = CudaPluginFactoryHandle::open(0, None, None)?;
    let owner = DeviceGraphOwner::new();
    let slot = DeviceGraphSlot::Primary;
    let input = [3u8; 8];
    let seam = [7u8; 8];
    let mut source = factory.allocate(input.len(), 16)?;
    let mut intermediate = factory.allocate(input.len(), 16)?;
    let mut output = factory.allocate(input.len(), 16)?;
    factory.copy_from_host(&input, &mut source)?;

    let token = factory.begin_owned_device_graph_capture(owner, slot, None)?;
    factory.copy_device_to_device(&source, 0, &mut intermediate, 0, input.len())?;
    factory.end_owned_device_graph_capture(token)?;
    assert_eq!(
        factory.begin_owned_device_graph_capture(owner, slot, Some(token))?,
        token
    );
    factory.copy_device_to_device(&intermediate, 0, &mut output, 0, input.len())?;
    factory.end_owned_device_graph_capture(token)?;

    let sealed = factory
        .retain_owned_device_graph_executable(token)?
        .expect("CUDA executable tail");
    assert_eq!(sealed.segment_count(), 2);
    assert!(sealed.replay_segment(2).is_err());
    assert!(
        factory
            .begin_owned_device_graph_capture(owner, slot, Some(token))
            .expect_err("cannot extend a sealed executable")
            .to_string()
            .contains("sealed")
    );
    sealed.replay_segment(0)?;
    let mut actual = [0; 8];
    factory.copy_to_host(&intermediate, &mut actual)?;
    assert_eq!(actual, input);
    factory.copy_from_host(&seam, &mut intermediate)?;
    sealed.replay_segment(1)?;
    factory.copy_to_host(&output, &mut actual)?;
    assert_eq!(actual, seam);

    assert!(factory.reset_owned_device_graph(token)?);
    assert!(!sealed.is_live());
    let replacement = factory.begin_owned_device_graph_capture(owner, slot, None)?;
    assert_ne!(replacement, token);
    factory.copy_device_to_device(&source, 0, &mut output, 0, input.len())?;
    factory.end_owned_device_graph_capture(replacement)?;
    assert!(
        sealed
            .replay_segment(0)
            .expect_err("stale handle must stay revoked")
            .to_string()
            .contains("not installed")
    );
    let next = factory
        .retain_owned_device_graph_executable(replacement)?
        .unwrap();
    next.replay_segment(0)?;
    factory.copy_to_host(&output, &mut actual)?;
    assert_eq!(actual, input);
    assert!(factory.reset_owned_device_graph(replacement)?);
    factory.retire_owned_device_graphs(owner)?;
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_EP_LIB"]
fn cuda_factory_replays_independent_graph_owners_in_host_order()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::{DeviceGraphOwner, DeviceGraphSlot, DeviceGraphToken};
    use nxrt_session::plugin_interop::cuda::{
        CudaPluginBuffer, CudaPluginFactoryHandle, CudaPluginGraphExecutable,
    };

    fn capture_copy(
        factory: &CudaPluginFactoryHandle,
        owner: DeviceGraphOwner,
        source: &CudaPluginBuffer,
        output: &mut CudaPluginBuffer,
    ) -> nxrt_ep_api::Result<(DeviceGraphToken, Arc<CudaPluginGraphExecutable>)> {
        let token =
            factory.begin_owned_device_graph_capture(owner, DeviceGraphSlot::Primary, None)?;
        factory.copy_device_to_device(source, 0, output, 0, 8)?;
        factory.end_owned_device_graph_capture(token)?;
        Ok((
            token,
            factory
                .retain_owned_device_graph_executable(token)?
                .expect("CUDA executable tail"),
        ))
    }

    let factory = CudaPluginFactoryHandle::open(0, None, None)?;
    let producer = DeviceGraphOwner::new();
    let consumer = DeviceGraphOwner::new();
    let input = [2, 4, 6, 8, 10, 12, 14, 16];
    let sentinel = [0x5a; 8];
    let mut source = factory.allocate(8, 16)?;
    let mut edge = factory.allocate(8, 16)?;
    let mut output = factory.allocate(8, 16)?;
    factory.copy_from_host(&input, &mut source)?;
    let (producer_token, first) = capture_copy(&factory, producer, &source, &mut edge)?;
    let (consumer_token, second) = capture_copy(&factory, consumer, &edge, &mut output)?;

    let foreign_factory = CudaPluginFactoryHandle::open(0, None, None)?;
    let mut foreign_source = foreign_factory.allocate(8, 16)?;
    let mut foreign_output = foreign_factory.allocate(8, 16)?;
    foreign_factory.copy_from_host(&input, &mut foreign_source)?;
    let foreign_owner = DeviceGraphOwner::new();
    let (foreign_token, foreign) = capture_copy(
        &foreign_factory,
        foreign_owner,
        &foreign_source,
        &mut foreign_output,
    )?;

    let mut actual = [0; 8];
    for (invalid, message) in [
        ((second.as_ref(), 1), "selects segment 1"),
        ((foreign.as_ref(), 0), "belongs to another factory"),
    ] {
        factory.copy_from_host(&sentinel, &mut edge)?;
        let error = factory
            .replay_graph_sequence(&[(first.as_ref(), 0), invalid])
            .unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
        factory.copy_to_host(&edge, &mut actual)?;
        assert_eq!(
            actual, sentinel,
            "preflight must not launch the valid prefix"
        );
    }

    factory.replay_graph_sequence(&[(second.as_ref(), 0), (first.as_ref(), 0)])?;
    factory.copy_to_host(&output, &mut actual)?;
    assert_eq!(
        actual, sentinel,
        "the host's order controls the data dependency"
    );
    factory.copy_from_host(&sentinel, &mut edge)?;
    factory
        .clone()
        .replay_graph_sequence(&[(first.as_ref(), 0), (second.as_ref(), 0)])?;
    factory.copy_to_host(&output, &mut actual)?;
    assert_eq!(actual, input);

    assert!(factory.reset_owned_device_graph(producer_token)?);
    factory.retire_owned_device_graphs(producer)?;
    assert!(!first.is_live());
    assert!(second.is_live());
    factory.copy_from_host(&sentinel, &mut output)?;
    let error = factory
        .replay_graph_sequence(&[(second.as_ref(), 0), (first.as_ref(), 0)])
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("no longer has a live installation"),
        "{error}"
    );
    factory.copy_to_host(&output, &mut actual)?;
    assert_eq!(actual, sentinel);
    factory.replay_graph_sequence(&[(second.as_ref(), 0)])?;
    factory.copy_to_host(&output, &mut actual)?;
    assert_eq!(actual, input);
    assert!(factory.reset_owned_device_graph(consumer_token)?);
    factory.retire_owned_device_graphs(consumer)?;
    assert!(foreign_factory.reset_owned_device_graph(foreign_token)?);
    foreign_factory.retire_owned_device_graphs(foreign_owner)?;
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_EP_LIB"]
fn cuda_factory_rejected_finish_keeps_capture_and_provisional_buffer_pins()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::{DeviceGraphOwner, DeviceGraphSlot};
    use nxrt_session::plugin_interop::cuda::CudaPluginFactoryHandle;

    let factory = CudaPluginFactoryHandle::open(0, None, None)?;
    let expected = [1, 3, 5, 7, 9, 11, 13, 15];
    let mut source = factory.allocate(expected.len(), 16)?;
    let mut destination = factory.allocate(expected.len(), 16)?;
    factory.copy_from_host(&expected, &mut source)?;

    let owner = DeviceGraphOwner::new();
    let token = factory.begin_owned_device_graph_capture(owner, DeviceGraphSlot::Primary, None)?;
    factory.copy_device_to_device(&source, 0, &mut destination, 0, expected.len())?;
    let (end, abort) = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                (
                    factory.end_owned_device_graph_capture(token),
                    factory.abort_owned_device_graph_capture(token),
                )
            })
            .join()
            .unwrap()
    });

    // The initiating thread still owns the recording and its buffer pins.
    factory.end_owned_device_graph_capture(token)?;
    for rejected in [end, abort] {
        assert!(
            rejected
                .expect_err("the other thread cannot settle capture")
                .to_string()
                .contains("thread that began")
        );
    }

    // Deallocation after settlement must defer while the installed graph
    // can still read this source.
    drop(source);
    factory.replay_owned_device_graph_segment(token, 0)?;
    let mut actual = [0; 8];
    factory.copy_to_host(&destination, &mut actual)?;
    assert_eq!(actual, expected);
    assert!(factory.reset_owned_device_graph(token)?);
    factory.retire_owned_device_graphs(owner)?;
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn ml_fp64_legacy_classifier_runs_exact_label_selection_on_cuda()
-> Result<(), Box<dyn std::error::Error>> {
    legacy_ml_classifier::check_converted_classifier(strict_cuda_ml_builder()?)
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn ml_float16_tree_rounds_scores_on_cuda() -> Result<(), Box<dyn std::error::Error>> {
    half_tree::check_half_tree(strict_cuda_ml_builder()?)
}

type SessionResult = Result<InferenceSession, Box<dyn std::error::Error>>;

fn assert_whole_cuda(session: &InferenceSession) {
    let plan = session
        .heterogeneous_plan()
        .expect("complete CUDA placement");
    assert_eq!(plan.partitions.len(), 1);
    let region = &plan.partitions[0];
    assert_eq!(region.device, nxrt_ir::DeviceId::new(DeviceType::Cuda, 0));
    assert_eq!(region.nodes.len(), session.graph().num_nodes());
    assert!(plan.transfers.is_empty());
}

fn strict_cuda_ml_builder() -> Result<impl Fn(Graph) -> SessionResult, Box<dyn std::error::Error>> {
    let library = cuda_plugin_path()?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    // SAFETY: the runner supplies a trusted CUDA plugin with synchronous readback.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            library,
            None,
            "cuda_ep",
            DeviceType::Cuda,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Static,
        )
    }?;
    let plugin = Arc::new(PluginExecutionProvider::new(spec, cpu)?);
    Ok(move |graph| {
        let session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(plugin.clone())
            .build()?;
        assert_whole_cuda(&session);
        Ok(session)
    })
}

fn cuda_plugin_path() -> Result<PathBuf, Box<dyn std::error::Error>> {
    Ok(std::env::var_os("NXRT_CUDA_PLUGIN_PATH")
        .map(PathBuf::from)
        .ok_or("set NXRT_CUDA_PLUGIN_PATH to the separately built CUDA-enabled plugin cdylib")?
        .canonicalize()?)
}

#[path = "../../../tests/fixtures/cuda_fixed_pair_source.rs"]
mod fixed_pair_source;

#[test]
fn fixed_pair_mixed_source_preserves_visible_prefix_and_physical_fp16_tails()
-> Result<(), Box<dyn std::error::Error>> {
    use fixed_pair_source::{CACHE, ROW, authored};
    let mut source = InferenceSession::from_graph(authored(0, false))?;
    let half = |bits: &[u16]| {
        bits.iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    // At a cold start, a finite poisoned tail must remain physically intact
    // in the source graph but not change its sole observable attention result.
    let pk = Tensor::from_raw(DataType::Float16, CACHE.to_vec(), &half(&[0x4800; 24]))?;
    let pv = Tensor::from_raw(DataType::Float16, CACHE.to_vec(), &half(&[0x4c00; 24]))?;
    let uk = Tensor::from_raw(DataType::Float16, ROW.to_vec(), &half(&[0x3c00; 4]))?;
    let uv = Tensor::from_raw(DataType::Float16, ROW.to_vec(), &half(&[0x4000; 4]))?;
    let q = Tensor::from_f32(&ROW, &[1.; 4])?;
    let pos = Tensor::from_i64(&[1, 1], &[0])?;
    let out = source.run(&[
        ("pk", &pk),
        ("pv", &pv),
        ("uk", &uk),
        ("uv", &uv),
        ("q", &q),
        ("position_ids", &pos),
    ])?;
    for (state, (prefix, tail)) in out[..2].iter().zip([(0x3c00, 0x4800), (0x4000, 0x4c00)]) {
        let expected = [prefix; 2]
            .into_iter()
            .chain([tail; 10])
            .collect::<Vec<_>>();
        assert_eq!(
            state.as_bytes(),
            [half(&expected), half(&expected)].concat()
        );
    }
    assert_eq!(out[2].as_bytes(), [2_f32.to_le_bytes(); 4].concat());
    Ok(())
}

#[test]
fn fixed_pair_prefill_source_uses_distinct_prefixes_per_query()
-> Result<(), Box<dyn std::error::Error>> {
    use fixed_pair_source::{PREFILL_CACHE, PREFILL_ROWS, authored_fixed};
    let rows = [1, 2, PREFILL_ROWS, 2];
    let bytes = |values: &[f32]| {
        values
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let mut source =
        InferenceSession::from_graph(authored_fixed(0, false, PREFILL_ROWS, PREFILL_CACHE[2]))?;
    let past = Tensor::from_raw(
        DataType::Float16,
        PREFILL_CACHE.to_vec(),
        &bytes(&vec![999.; PREFILL_CACHE.iter().product()]),
    )?;
    let key = Tensor::from_raw(DataType::Float16, rows.to_vec(), &bytes(&[0.; 8]))?;
    let value = Tensor::from_raw(
        DataType::Float16,
        rows.to_vec(),
        &bytes(&[2., 4., 6., 8., 10., 20., 30., 40.]),
    )?;
    let q = Tensor::from_f32(&rows, &[0.; 8])?;
    let positions = Tensor::from_i64(&[1, PREFILL_ROWS], &[0, 1])?;
    let outputs = source.run(&[
        ("pk", &past),
        ("pv", &past),
        ("uk", &key),
        ("uv", &value),
        ("q", &q),
        ("position_ids", &positions),
    ])?;
    assert_eq!(
        outputs[2].as_bytes(),
        [2_f32, 4., 4., 6., 10., 20., 20., 30.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn fixed_pair_transition_source_keeps_one_cursor_across_widths()
-> Result<(), Box<dyn std::error::Error>> {
    use fixed_pair_source::{TRANSITION_CAPACITY, authored_transition};
    let cache = [1, 2, TRANSITION_CAPACITY, 2];
    let mut source = InferenceSession::from_graph(authored_transition(0, false))?;
    let tail = fixed_pair_f16(&vec![4096.; cache.iter().product()]);
    let mut pk = Tensor::from_raw(DataType::Float16, cache.to_vec(), &tail)?;
    let mut pv = pk.clone();
    let mut past = 0;
    for width in [2, 1, 2] {
        let live = past + width;
        let row = [1, 2, width, 2];
        let uk = Tensor::from_raw(
            DataType::Float16,
            row.to_vec(),
            &fixed_pair_f16(&vec![0.; width * 4]),
        )?;
        let values = |value: fn(usize, usize) -> f32| {
            (0..2)
                .flat_map(|head| (past..live).flat_map(move |pos| [value(head, pos); 2]))
                .collect::<Vec<_>>()
        };
        let uv = Tensor::from_raw(
            DataType::Float16,
            row.to_vec(),
            &fixed_pair_f16(&values(|h, p| (10 * h + p + 1) as f32)),
        )?;
        let q = Tensor::from_f32(&row, &vec![0.; width * 4])?;
        let pos = Tensor::from_i64(
            &[1, width],
            &(past..live).map(|p| p as i64).collect::<Vec<_>>(),
        )?;
        let mut out = source.run(&[
            ("pk", &pk),
            ("pv", &pv),
            ("uk", &uk),
            ("uv", &uv),
            ("q", &q),
            ("position_ids", &pos),
        ])?;
        let actual: Vec<_> = out[2]
            .as_bytes()
            .chunks_exact(4)
            .map(|bytes| f32::from_ne_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_fixed_pair_values(
            &actual,
            &values(|h, p| (10 * h) as f32 + (p + 2) as f32 / 2.),
            live,
            "symbolic authored CPU Y",
        );
        pk = out.remove(0);
        pv = out.remove(0);
        past = live;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn configured_cuda_fixed_pair_replays_closed_mixed_attention()
-> Result<(), Box<dyn std::error::Error>> {
    use fixed_pair_source::{CACHE, ROW};
    check_configured_fixed_pair_replay(
        FixedReplayStorage::Separate,
        "1",
        CACHE[2],
        &[ROW[2]; 5],
        false,
    )
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn configured_cuda_fixed_pair_replays_masked_flash_prefill()
-> Result<(), Box<dyn std::error::Error>> {
    use fixed_pair_source::{PREFILL_CACHE, PREFILL_ROWS};
    check_configured_fixed_pair_replay(
        FixedReplayStorage::Separate,
        "1",
        PREFILL_CACHE[2],
        &[PREFILL_ROWS; PREFILL_CACHE[2] / PREFILL_ROWS],
        false,
    )
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn configured_cuda_fixed_pair_replays_singleton_masked_flash()
-> Result<(), Box<dyn std::error::Error>> {
    use fixed_pair_source::{ROW, SINGLETON_FLASH_CAPACITY};
    check_configured_fixed_pair_replay(
        FixedReplayStorage::Separate,
        "singleton-flash",
        SINGLETON_FLASH_CAPACITY,
        &[ROW[2]; SINGLETON_FLASH_CAPACITY],
        false,
    )
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn configured_cuda_fixed_pair_replays_singleton_masked_flash_nonfinite()
-> Result<(), Box<dyn std::error::Error>> {
    check_fixed_pair_exceptional_values("singleton-flash")
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn configured_cuda_fixed_pair_row_nonfinite_oracle() -> Result<(), Box<dyn std::error::Error>> {
    check_fixed_pair_exceptional_values("1")
}

fn check_fixed_pair_exceptional_values(profile: &str) -> Result<(), Box<dyn std::error::Error>> {
    use fixed_pair_source::{ROW, SINGLETON_FLASH_CAPACITY};
    check_configured_fixed_pair_replay(
        FixedReplayStorage::Separate,
        profile,
        SINGLETON_FLASH_CAPACITY,
        &[ROW[2]; SINGLETON_FLASH_CAPACITY],
        true,
    )
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn configured_cuda_fixed_pair_replays_flash_width_transition()
-> Result<(), Box<dyn std::error::Error>> {
    check_configured_fixed_pair_replay(
        FixedReplayStorage::Separate,
        "transition-flash",
        fixed_pair_source::TRANSITION_CAPACITY,
        &[2, 2, 2, 2, 1, 1, 1, 1, 2, 1, 1],
        false,
    )
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn configured_cuda_fixed_pair_appends_across_widths() -> Result<(), Box<dyn std::error::Error>> {
    check_configured_fixed_pair_replay(
        FixedReplayStorage::Append,
        "transition-flash",
        fixed_pair_source::TRANSITION_CAPACITY,
        &[2, 2, 2, 2, 1, 1, 1, 1, 2, 1, 1],
        false,
    )
}

fn fixed_pair_exceptional_data(pos: i64) -> ([f32; 4], [f32; 4], [f32; 4]) {
    const P: f32 = f32::INFINITY;
    const N: f32 = f32::NAN;
    const M: f32 = f32::NEG_INFINITY;
    match pos {
        0 => ([0.; 4], [N, 1., P, M], [0., 0., 0., 1.]),
        // Head 1 has two live infinities of the same sign in each channel;
        // only the lower-logit weight rounds to zero.
        1 => ([400., 0., 400., 0.], [3., 5., P, M], [1., 0., 1., 0.]),
        // Head 0's logit gap is about 103.38: the final weight is the least
        // positive FP32 subnormal, but half of it rounds to zero.
        2 => ([0.; 4], [7., P, 3., -3.], [0.3655, 0., 0., 1.]),
        3 => ([0.; 4], [0., M, 4., -4.], [0., 0., 0., 1.]),
        16 => ([0., 0., 0., 20.], [1.; 4], [0., 0., 0., 1.]),
        17 => ([0., 0., 0., 400.], [2.; 4], [0., 0., 0., 1.]),
        _ => ([0.; 4], [1.; 4], [0., 0., 0., 1.]),
    }
}

fn fixed_pair_scalar_y(carries: &[Tensor], q: &[f32], live: usize, capacity: usize) -> [f32; 4] {
    use nxrt_ep_cpu::kernels::sdpa::{
        NoBias, NoMask, ScaleMode, SdpaConfig, SdpaTensors, sdpa_f32_scalar,
    };
    // The authored CPU TensorScatters supply the physical carries. The
    // canonical mask admits [0, live) in each head. Run the independent
    // scalar P*V on that region, not the CPU SIMD zero-weight shortcut.
    let prefix = |tensor: &Tensor| {
        tensor
            .as_bytes()
            .chunks_exact(capacity * 4)
            .flat_map(|head| head[..live * 4].chunks_exact(2))
            .map(|pair| half::f16::from_le_bytes(pair.try_into().unwrap()).to_f32())
            .collect::<Vec<_>>()
    };
    let k = prefix(&carries[0]);
    let v = prefix(&carries[1]);
    let mut y = [0.; 4];
    sdpa_f32_scalar(
        &SdpaTensors {
            q,
            k: &k,
            v: &v,
            batch: 1,
            num_heads: 2,
            num_kv_heads: 2,
            q_seq: 1,
            kv_seq: live,
            head_size: 2,
            v_head_size: 2,
        },
        &SdpaConfig {
            scale: ScaleMode::SplitSqrt(2_f32.sqrt().recip()),
            softcap: None,
            causal: false,
            past_seq: 0,
            causal_fill: f32::NEG_INFINITY,
        },
        &NoBias,
        &NoMask,
        &mut y,
        None,
    );
    y
}

fn assert_fixed_pair_values(actual: &[f32], expected: &[f32], live: usize, source: &str) {
    assert_eq!(actual.len(), expected.len());
    for (channel, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            if b.is_nan() {
                a.is_nan()
            } else if b.is_infinite() {
                a == b
            } else {
                (a - b).abs() < 1e-5
            },
            "{source}: live={live}, channel={channel}: actual={a}, expected={b}"
        );
    }
}

fn fixed_pair_exceptional_expected(live: usize) -> [f32; 4] {
    const P: f32 = f32::INFINITY;
    const N: f32 = f32::NAN;
    const M: f32 = f32::NEG_INFINITY;
    match live {
        1 => [N, 1., P, M],
        2 => [N, 5., N, N], // Same-tile underflow for visible NaN and both infinity signs.
        3 => [N, P, P, M],
        4..=17 => [N, N, P, M], // Mixed signs in head 0; head 1 survives the first rescale.
        18 => [N, N, N, N],     // The later tile pushes head 1's infinite values to zero weight.
        _ => unreachable!("expected classes only cover the capacity-18 singleton fixture"),
    }
}

fn fixed_pair_f16(data: &[f32]) -> Vec<u8> {
    data.iter()
        .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
        .collect()
}

#[test]
fn fixed_pair_singleton_nonfinite_scalar_oracle_uses_authored_carries()
-> Result<(), Box<dyn std::error::Error>> {
    use fixed_pair_source::{ROW, SINGLETON_FLASH_CAPACITY as CAP, authored_fixed};
    let cache = [1, 2, CAP, 2];
    let zero = vec![0; cache.iter().product::<usize>() * 2];
    let mut pk = Tensor::from_raw(DataType::Float16, cache.to_vec(), &zero)?;
    let mut pv = Tensor::from_raw(DataType::Float16, cache.to_vec(), &zero)?;
    let mut reference = InferenceSession::from_graph(authored_fixed(0, false, 1, CAP))?;
    for past in 0..CAP {
        let pos = i64::try_from(past)?;
        let (key, val, query) = fixed_pair_exceptional_data(pos);
        let uk = Tensor::from_raw(DataType::Float16, ROW.to_vec(), &fixed_pair_f16(&key))?;
        let uv = Tensor::from_raw(DataType::Float16, ROW.to_vec(), &fixed_pair_f16(&val))?;
        let q = Tensor::from_f32(&ROW, &query)?;
        let positions = Tensor::from_i64(&[1, 1], &[pos])?;
        let mut want = reference.run(&[
            ("pk", &pk),
            ("pv", &pv),
            ("uk", &uk),
            ("uv", &uv),
            ("q", &q),
            ("position_ids", &positions),
        ])?;
        let live = past + 1;
        assert_fixed_pair_values(
            &fixed_pair_scalar_y(&want[..2], &query, live, CAP),
            &fixed_pair_exceptional_expected(live),
            live,
            "authored scalar oracle vs IEEE classes",
        );
        pk = want.remove(0);
        pv = want.remove(0);
    }
    Ok(())
}

fn check_configured_fixed_pair_replay(
    storage: FixedReplayStorage,
    profile: &str,
    capacity: usize,
    widths: &[usize],
    exceptional: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use fixed_pair_source::{authored_fixed, authored_transition};
    use nxrt_ep_api::abi::{GovernedDeviceMemory, PluginOutputDisposition, PluginSessionOptions};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
    use std::collections::HashMap;

    let transition = profile == "transition-flash";
    let path = cuda_plugin_path()?;
    #[cfg(feature = "gpu-tests")]
    // SAFETY: this is the same trusted fixture image used by this Native session.
    let audit_image = unsafe { libloading::Library::new(&path)? };
    #[cfg(feature = "gpu-tests")]
    let audit: libloading::Symbol<'_, unsafe extern "C" fn(usize, *mut u8, usize, u8) -> u8> =
        unsafe { audit_image.get(b"nxrt_cuda_test_audit_fixed_pair\0")? };
    #[cfg(feature = "gpu-tests")]
    let binding_audit = if transition {
        // SAFETY: this test-only export is from the exact selected CUDA plugin.
        Some(unsafe {
            audit_image.get::<unsafe extern "C" fn(*mut [u64; 9]) -> u8>(
                b"nxrt_cuda_test_audit_fixed_pair_binding\0",
            )?
        })
    } else {
        None
    };
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let new_ledger = || LeaseLedger::new_for_device(DeviceKey::device(0), 64 << 20, 0, 0);
    let build = |g, retained, ledger| -> SessionResult {
        let governor = Arc::new(LedgerGovernor::new(ledger));
        let cfg = if retained {
            PluginSessionOptions::new([(
                "nxrt.pre_factory.cuda.fixed_pair_replay".into(),
                profile.into(),
            )])?
        } else {
            PluginSessionOptions::default()
        };
        // SAFETY: this test deliberately loads the stage-matched first-party CUDA
        // plugin; the Native host owns its Device allocations and stream fence.
        let spec = unsafe {
            StrictDevicePluginSpec::new_configured(
                path.clone(),
                None,
                "cuda_ep",
                DeviceType::Cuda,
                cfg,
                GovernedDeviceMemory::new(0, governor)?,
                PluginDeviceGeometry::Symbolic,
            )
        }?;
        Ok(InferenceSession::builder()
            .model_graph(g, Default::default())
            .execution_provider(Arc::new(PluginExecutionProvider::new(spec, cpu.clone())?))
            .build()?)
    };

    let authored = |index, escape| {
        if transition {
            authored_transition(index, escape)
        } else {
            authored_fixed(index, escape, widths[0], capacity)
        }
    };
    let source = authored(0, false);
    let ledger = new_ledger();
    let mut gpu = build(source.clone(), true, ledger.clone())?;
    assert!(gpu.execution_provider_fallback_report().is_none());
    assert_whole_cuda(&gpu);
    let in_slot = |name| {
        gpu.inputs()
            .iter()
            .position(|port| port.name == name)
            .unwrap()
    };
    let out_slot = |name| {
        gpu.outputs()
            .iter()
            .position(|port| port.name == name)
            .unwrap()
    };
    let pairs = [
        (in_slot("pk"), out_slot("nk")),
        (in_slot("pv"), out_slot("nv")),
    ];
    let mut dispositions = [PluginOutputDisposition::Resident; 3];
    dispositions[out_slot("y")] = PluginOutputDisposition::Host;
    let invocation = gpu.resident_program()?.prepare(&dispositions)?;
    let query_symbol = if transition {
        let [_, nxrt_ir::Dim::Symbolic(symbol)] = source.value(source.inputs()[5]).shape() else {
            panic!("transition positions must share the declared width symbol");
        };
        Some(*symbol)
    } else {
        None
    };
    let extents = |rows| {
        query_symbol
            .map(|symbol| (symbol, rows))
            .into_iter()
            .collect::<HashMap<_, _>>()
    };
    let mut replay = invocation.prepare_fixed_pair_replay(&extents(2), &pairs, storage, None)?;
    let mut reference = InferenceSession::from_graph(source)?;
    let f16 = fixed_pair_f16;
    let cache = [1, 2, capacity, 2];
    let zero = f16(&vec![0.; cache.iter().product()]);
    let mut pk = Tensor::from_raw(DataType::Float16, cache.to_vec(), &zero)?;
    let mut pv = Tensor::from_raw(DataType::Float16, cache.to_vec(), &zero)?;
    let encode_positions = |positions: &[i64]| {
        positions
            .iter()
            .flat_map(|pos| pos.to_le_bytes())
            .collect::<Vec<_>>()
    };
    #[cfg(feature = "gpu-tests")]
    let mut prior_binding = None;
    // Provisional writes use different values from the final run. Keep
    // one row, replace its successor, then reset on the same recorded plan.
    let provisional = storage == FixedReplayStorage::Append;
    let mut session_checks = Vec::new();
    let prefix = if provisional { &[2, 2, 1][..] } else { &[] };
    let widths = [prefix, widths].concat();
    let mut past = 0;
    for (step, &query_rows) in widths.iter().enumerate() {
        if provisional && (step == 2 || step == 3) {
            past = usize::from(step == 2);
            replay.truncate_fixed_prefix(past)?;
            assert!(replay.truncate_fixed_prefix(past + 1).is_err());
        }
        let row = [1, 2, query_rows, 2];
        let live = past + query_rows;
        let positions = (past..live)
            .map(i64::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let values = |head_values: fn(usize, f32) -> [f32; 2]| {
            (0..row[1])
                .flat_map(|head| {
                    positions
                        .iter()
                        .flat_map(move |&pos| head_values(head, pos as f32))
                })
                .collect::<Vec<_>>()
        };
        let transition_exceptional = transition && query_rows == 1 && live == capacity;
        let (k, v, query) = if step < prefix.len() {
            let count = row.iter().product::<usize>();
            (
                f16(&vec![1.; count]),
                f16(&vec![10. + step as f32; count]),
                vec![0.; count],
            )
        } else if transition_exceptional {
            // The final append has a visible NaN V at a score far below the
            // prior keys. It must still be NaN after singleton Flash transition.
            (
                f16(&[-400., 0., -400., 0.]),
                f16(&[f32::NAN, 1., 2., 3.]),
                vec![1., 0., 1., 0.],
            )
        } else if exceptional {
            let (k, v, q) = fixed_pair_exceptional_data(positions[0]);
            (f16(&k), f16(&v), q.to_vec())
        } else {
            (
                f16(&values(|head, pos| {
                    if head == 0 {
                        [0.5 * (pos + 1.), -0.5]
                    } else {
                        [0.25, 0.75 * pos]
                    }
                })),
                f16(&values(|head, pos| {
                    if head == 0 {
                        [1. + pos, 2. + pos]
                    } else {
                        [-2. - pos, 3. - pos]
                    }
                })),
                values(|head, pos| {
                    if head == 0 {
                        [1. + 0.125 * pos, 0.5]
                    } else {
                        [-0.75, 0.25 - 0.125 * pos]
                    }
                }),
            )
        };
        let q_bytes = query
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .collect::<Vec<_>>();
        let pos = encode_positions(&positions);
        let mut inputs = vec![None; 6];
        for (port, data) in [
            ("uk", k.as_slice()),
            ("uv", v.as_slice()),
            ("q", q_bytes.as_slice()),
            ("position_ids", pos.as_slice()),
        ] {
            inputs[in_slot(port)] = Some(data);
        }
        let switched_to_singleton =
            transition && query_rows == 1 && step > 0 && widths[step - 1] == 2;
        if past == 2 || switched_to_singleton {
            let mut invalid = positions.clone();
            *invalid.last_mut().unwrap() += if switched_to_singleton { -1 } else { 1 };
            let invalid = encode_positions(&invalid);
            let mut rejected = inputs.clone();
            rejected[in_slot("position_ids")] = Some(&invalid);
            let error = replay
                .run(&rejected, &extents(query_rows))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(&format!("position_ids row {}", query_rows - 1)),
                "{error}"
            );
        }
        let got = replay.run(&inputs, &extents(query_rows))?;
        assert!(got[out_slot("nk")].is_none() && got[out_slot("nv")].is_none());
        let uk = Tensor::from_raw(DataType::Float16, row.to_vec(), &k)?;
        let uv = Tensor::from_raw(DataType::Float16, row.to_vec(), &v)?;
        let q = Tensor::from_raw(DataType::Float32, row.to_vec(), &q_bytes)?;
        let position = Tensor::from_i64(&[1, query_rows], &positions)?;
        let mut want = reference.run(&[
            ("pk", &pk),
            ("pv", &pv),
            ("uk", &uk),
            ("uv", &uv),
            ("q", &q),
            ("position_ids", &position),
        ])?;
        let values = got[out_slot("y")].as_deref().unwrap();
        assert_eq!(values.len(), want[2].as_bytes().len());
        let decode = |bytes: &[u8]| {
            bytes
                .chunks_exact(4)
                .map(|p| f32::from_ne_bytes(p.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let actual = decode(values);
        if exceptional {
            let expected = fixed_pair_scalar_y(&want[..2], &query, live, capacity);
            assert_fixed_pair_values(
                &expected,
                &fixed_pair_exceptional_expected(live),
                live,
                "scalar oracle vs IEEE classes",
            );
            assert_fixed_pair_values(&actual, &expected, live, "CUDA exceptional vs scalar");
        } else if transition_exceptional {
            let expected = fixed_pair_scalar_y(&want[..2], &query, live, capacity);
            assert!(
                expected[0].is_nan(),
                "the authored live NaN must underflow visibly"
            );
            assert_fixed_pair_values(
                &actual,
                &expected,
                live,
                "transition singleton IEEE vs scalar",
            );
        } else {
            assert_fixed_pair_values(
                &actual,
                &decode(want[2].as_bytes()),
                live,
                "CUDA vs authored CPU Y",
            );
        }
        #[cfg(feature = "gpu-tests")]
        {
            let prefix = live * cache[3] * 2;
            let head_bytes = capacity * cache[3] * 2;
            let expected: Vec<_> = want[..2]
                .iter()
                .flat_map(|out| {
                    out.as_bytes()
                        .chunks_exact(head_bytes)
                        .flat_map(|head| &head[..prefix])
                })
                .copied()
                .collect();
            let mut observed = vec![0; expected.len()];
            // SAFETY: `replay` still owns both Device banks; this same-thread
            // audit reads initialized prefixes and poisons only the unused tail.
            assert_eq!(
                unsafe {
                    audit(
                        live,
                        observed.as_mut_ptr(),
                        observed.len(),
                        u8::from(past != 0),
                    )
                },
                1,
                "raw fixed K/V and inactive-tail diagnostic"
            );
            assert_eq!(observed, expected, "both compiled FP16 carry prefixes");
            if let Some(binding_audit) = &binding_audit {
                let mut ids = [0; 9];
                // SAFETY: the live replay owns the just-fenced bank and the
                // test lends the complete output array on the issuing thread.
                assert_eq!(unsafe { binding_audit(&mut ids) }, 1);
                assert_eq!(ids[4], query_rows as u64);
                if storage == FixedReplayStorage::Append {
                    assert_eq!(&ids[5..7], &ids[7..9], "each cache keeps its address");
                }
                if let Some(prior) = prior_binding {
                    let [plan, stream, slot, generation, _, pk, pv, nk, nv] = prior;
                    assert_eq!(&ids[..2], &[plan, stream]);
                    assert_eq!(ids[2] == slot, storage == FixedReplayStorage::Append);
                    assert_eq!(ids[3], generation + 1);
                    assert_eq!(
                        &ids[5..],
                        &[nk, nv, pk, pv],
                        "the next predecessor must be the completed successor across widths"
                    );
                }
                prior_binding = Some(ids);
            }
        }
        if step < prefix.len() {
            session_checks.push((uk, uv, q, position, values.to_vec()));
        }
        pk = want.remove(0);
        pv = want.remove(0);
        if live == capacity {
            let exhausted = (capacity..capacity + query_rows)
                .map(i64::try_from)
                .collect::<Result<Vec<_>, _>>()?;
            let exhausted = encode_positions(&exhausted);
            inputs[in_slot("position_ids")] = Some(&exhausted);
            let error = replay
                .run(&inputs, &extents(query_rows))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(&format!("capacity is {capacity}")),
                "{error}"
            );
        }
        past = live;
    }
    drop(replay);
    if transition {
        // V1 certifies operand roles, not a caller's requested capacity. Even
        // with a larger ceiling, metadata admission must reject Q=3 before
        // recording or replaying a graph or exposing output.
        let mut over_reserved =
            invocation.prepare_fixed_pair_replay(&extents(3), &pairs, storage, None)?;
        let positions = encode_positions(&[0, 1, 2]);
        let updates = [0; 24];
        let q = [0; 48];
        let mut inputs = [None; 6];
        inputs[in_slot("position_ids")] = Some(positions.as_slice());
        inputs[in_slot("uk")] = Some(updates.as_slice());
        inputs[in_slot("uv")] = Some(updates.as_slice());
        inputs[in_slot("q")] = Some(q.as_slice());
        let error = over_reserved
            .run(&inputs, &extents(3))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("transition positions must bind one or two rows"),
            "{error}"
        );
        #[cfg(feature = "gpu-tests")]
        {
            let mut ids = [0; 9];
            // SAFETY: output array is live; a rejected call must not install a
            // new fenced bank identity in the test-only snapshot.
            assert_eq!(unsafe { binding_audit.as_ref().unwrap()(&mut ids) }, 0);
        }
    }
    let error = build(authored(1, false), true, new_ledger())
        .err()
        .expect("nonzero Gather must refuse Compile");
    assert!(
        format!("{error:#}").contains("rank-zero INT64 zero"),
        "{error:#}"
    );
    for (graph, retained) in [(authored(0, true), true), (authored(0, false), false)] {
        let ordinary = match build(graph, retained, new_ledger()) {
            Ok(ordinary) => ordinary,
            Err(error) => {
                let message = format!("{error:#}");
                assert!(
                    message.contains("Device initializers require one complete claim with drop_constant_initializers"),
                    "expected an ordinary strict placement refusal, got: {message}"
                );
                continue;
            }
        };
        assert_whole_cuda(&ordinary);
        let input = |name| {
            ordinary
                .inputs()
                .iter()
                .position(|port| port.name == name)
                .unwrap()
        };
        let output = |name| {
            ordinary
                .outputs()
                .iter()
                .position(|port| port.name == name)
                .unwrap()
        };
        let pairs = [(input("pk"), output("nk")), (input("pv"), output("nv"))];
        let mut dispositions = vec![PluginOutputDisposition::Host; ordinary.outputs().len()];
        for (_, carry) in pairs {
            dispositions[carry] = PluginOutputDisposition::Resident;
        }
        let invocation = ordinary.resident_program()?.prepare(&dispositions)?;
        let error = invocation
            .prepare_fixed_pair_replay(&HashMap::new(), &pairs, storage, None)
            .err()
            .expect("ordinary compilation must not authorize the private fixed pair");
        assert!(
            error
                .to_string()
                .contains("does not authorize fixed-pair replay"),
            "{error}"
        );
    }
    if provisional {
        use nxrt_ep_api::abi::{PreparedDeviceReplayTurn, SharedReplayPositions};

        // Two independent banks on one compiled runtime. The second writer
        // borrows only the sealed positions, including after partial acceptance.
        let slot = in_slot("position_ids");
        let y = out_slot("y");
        let host: Arc<dyn nxrt_ep_api::ExecutionProvider> = cpu.clone();
        let mut first = invocation.prepare_fixed_pair_replay(&extents(2), &pairs, storage, None)?;
        let mut second = invocation.prepare_fixed_pair_replay(
            &extents(2),
            &pairs,
            storage,
            Some(SharedReplayPositions {
                source: &first,
                source_input: slot,
                destination_input: slot,
            }),
        )?;
        for (step, (uk, uv, q, position, expected)) in session_checks.iter().enumerate() {
            if step == 2 {
                first.truncate_fixed_prefix(1)?;
                second.truncate_fixed_prefix(1)?;
            }
            let mut feeds = [None; 6];
            feeds[in_slot("uk")] = Some(uk.as_bytes());
            feeds[in_slot("uv")] = Some(uv.as_bytes());
            feeds[in_slot("q")] = Some(q.as_bytes());
            feeds[slot] = Some(position.as_bytes());
            let shape = extents(q.shape[2]);
            let mut uploader = first.begin_turn()?;
            let mut reader = second.begin_turn()?;
            let a = uploader.run_in(&feeds, &shape, &host, None)?;
            feeds[slot] = None;
            let b = reader.run_in(&feeds, &shape, &host, Some(&uploader))?;
            assert_eq!(a[y].as_deref(), Some(expected.as_slice()));
            assert_eq!(b[y].as_deref(), Some(expected.as_slice()));
            PreparedDeviceReplayTurn::commit_fixed_appends(vec![uploader, reader])?;
        }
    }
    drop(invocation);
    if provisional {
        // Exercise the same compiled CUDA writer via the session publication
        // boundary after retiring the direct replay and its captures.
        let y = out_slot("y");
        let mut lane = gpu
            .execution_lane()
            .bind_fixed_append(&[[("pk", "nk"), ("pv", "nv")]], 2)?;
        for (step, (uk, uv, q, position, expected)) in session_checks.into_iter().enumerate() {
            if step == 2 {
                lane.truncate(1)?;
            }
            let actual = lane.run(nxrt_session::RegionInputs::Tensors(&[
                ("q", &q),
                ("uv", &uv),
                ("uk", &uk),
                ("position_ids", &position),
            ]))?;
            assert_eq!(actual.iter().flatten().count(), 1);
            let result = actual[y].as_ref().unwrap();
            assert_eq!(result.shape, q.shape);
            assert_eq!(result.as_bytes(), expected);
        }
    }
    drop(gpu);
    assert_eq!(
        ledger.used(Tier::Device),
        0,
        "fixed-pair replay must retire all governed device backing"
    );
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn configured_cuda_standard_attention_preserves_mask_semantics()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::GovernedDeviceMemory;
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};

    const SHAPE: [usize; 4] = [1, 1, 2, 2];
    let mask_boundary = |dtype| {
        if dtype == DataType::Bool {
            DataType::Int64
        } else {
            dtype
        }
    };
    let graph = |mask: Option<DataType>, value_dtype| {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let q = graph.create_named_value("q", DataType::Float32, static_shape(SHAPE));
        let k = graph.create_named_value("k", DataType::Float32, static_shape(SHAPE));
        let v = graph.create_named_value("v", value_dtype, static_shape(SHAPE));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(SHAPE));
        graph.add_input(q);
        graph.add_input(v);
        graph.add_output(y);
        graph.set_initializer(
            k,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                SHAPE.to_vec(),
                [1_f32, 0., 0., 1.]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ))),
        );
        let mut inputs = vec![Some(q), Some(k), Some(v)];
        if let Some(dtype) = mask {
            let mask = graph.create_named_value("mask", mask_boundary(dtype), static_shape(SHAPE));
            graph.add_input(mask);
            let mask = if dtype == DataType::Bool {
                // The imported decoder casts a numeric mask inside the
                // partition. Bool itself is not a strict Device boundary type.
                let boolean = graph.create_named_value("mask_bool", dtype, static_shape(SHAPE));
                let mut cast = Node::new(NodeId(0), "Cast", vec![Some(mask)], vec![boolean]);
                cast.attributes
                    .insert("to".into(), nxrt_ir::Attribute::Int(DataType::Bool as i64));
                graph.insert_node(cast);
                boolean
            } else {
                mask
            };
            inputs.push(Some(mask));
        }
        graph.insert_node(Node::new(NodeId(0), "Attention", inputs, vec![y]));
        graph
    };
    let library = cuda_plugin_path()?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let configured = |mask, value_dtype, budget| -> SessionResult {
        let memory = GovernedDeviceMemory::new(
            0,
            Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::device(0),
                budget,
                0,
                0,
            ))),
        )?;
        // SAFETY: the runner supplies the CUDA plugin built from this checkout.
        let spec = unsafe {
            nxrt_session::plugin_interop::cuda::configured_device_spec(
                library.clone(),
                memory,
                PluginDeviceGeometry::Static,
            )
        }?;
        let plugin = Arc::new(PluginExecutionProvider::new(spec, cpu.clone())?);
        Ok(InferenceSession::builder()
            .model_graph(graph(mask, value_dtype), Default::default())
            .execution_provider(plugin)
            .cpu_fallback_provider(cpu.clone())
            .build()?)
    };
    let q = Tensor::from_f32(&SHAPE, &[0.; 4])?;
    let v = Tensor::from_f32(&SHAPE, &[2., 4., 10., 14.])?;
    for dtype in [
        None,
        Some(DataType::Bool),
        Some(DataType::Float32),
        Some(DataType::Float16),
        Some(DataType::BFloat16),
    ] {
        let mut device = configured(dtype, DataType::Float32, 64 << 20).map_err(|error| {
            format!("configured CUDA Attention failed to compile mask {dtype:?}: {error:#}")
        })?;
        assert!(device.execution_provider_fallback_report().is_none());
        assert_whole_cuda(&device);
        let partition = device.graph();
        assert_eq!(
            partition.num_nodes(),
            1 + usize::from(dtype == Some(DataType::Bool))
        );
        assert_eq!(
            partition.inputs().len(),
            2 + usize::from(dtype.is_some()),
            "K must stay Compile-owned, not become a runtime input"
        );
        if let Some(dtype) = dtype {
            let attention = partition
                .nodes()
                .values()
                .find(|node| node.op_type == "Attention")
                .expect("the configured partition must preserve authored Attention");
            assert_eq!(
                partition.value(attention.inputs()[3].unwrap()).dtype(),
                dtype
            );
        }
        let mut host = InferenceSession::builder()
            .model_graph(graph(dtype, DataType::Float32), Default::default())
            .execution_provider(cpu.clone())
            .build()?;
        for (keep, expected) in [
            ([true, false, false, true], [2., 4., 10., 14.]),
            ([false, true, true, false], [10., 14., 2., 4.]),
        ] {
            let mut inputs = vec![("q", &q), ("v", &v)];
            let mask;
            let expected = if let Some(dtype) = dtype {
                let raw = match dtype {
                    DataType::Bool => keep
                        .into_iter()
                        .flat_map(|keep| i64::from(keep).to_le_bytes())
                        .collect::<Vec<_>>(),
                    DataType::Float32 => keep
                        .into_iter()
                        .flat_map(|keep| if keep { 0_f32 } else { f32::NEG_INFINITY }.to_le_bytes())
                        .collect(),
                    DataType::Float16 | DataType::BFloat16 => {
                        let infinity: u16 = if dtype == DataType::Float16 {
                            0xfc00
                        } else {
                            0xff80
                        };
                        keep.into_iter()
                            .flat_map(|keep| if keep { 0 } else { infinity }.to_le_bytes())
                            .collect()
                    }
                    _ => unreachable!(),
                };
                mask = Tensor::from_raw(mask_boundary(dtype), SHAPE.to_vec(), &raw)?;
                inputs.push(("mask", &mask));
                expected
            } else {
                // Equal QK scores give the exact average when no mask is supplied.
                [6., 9., 6., 9.]
            };
            let actual = device.run(&inputs)?;
            let control = host.run(&inputs)?;
            assert_eq!(actual[0].to_vec_f32(), expected, "mask={dtype:?}");
            assert_eq!(
                actual[0].to_vec_f32(),
                control[0].to_vec_f32(),
                "mask={dtype:?}"
            );
        }
        if dtype == Some(DataType::Bool) {
            let floats = Tensor::from_f32(&SHAPE, &[1., 0., 0., 1.])?;
            let error = device
                .run(&[("q", &q), ("v", &v), ("mask", &floats)])
                .expect_err("the compiled Int64 mask ingress must reject a Float32 binding");
            let reason = format!("{error:#}");
            assert!(
                reason.contains("mask") && reason.contains("Int64"),
                "{reason}"
            );
        } else if let Some(dtype) = dtype {
            let raw = match dtype {
                DataType::Float32 => [-1_f32, 1., f32::NEG_INFINITY, f32::NEG_INFINITY]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>(),
                DataType::Float16 | DataType::BFloat16 => {
                    let (one, inf): (u16, u16) = if dtype == DataType::Float16 {
                        (0x3c00, 0xfc00)
                    } else {
                        (0x3f80, 0xff80)
                    };
                    [one | 0x8000, one, inf, inf]
                        .into_iter()
                        .flat_map(u16::to_le_bytes)
                        .collect()
                }
                _ => unreachable!(),
            };
            let mask = Tensor::from_raw(dtype, SHAPE.to_vec(), &raw)?;
            let inputs = [("q", &q), ("v", &v), ("mask", &mask)];
            let actual = device.run(&inputs)?[0].to_vec_f32();
            let control = host.run(&inputs)?[0].to_vec_f32();
            let p = 1. / (1. + (-2_f32).exp());
            let expected = [2. + 8. * p, 4. + 10. * p, 0., 0.];
            assert_eq!(&actual[2..], &[0., 0.], "fully masked row: {dtype:?}");
            for (actual, (control, expected)) in
                actual.into_iter().zip(control.into_iter().zip(expected))
            {
                assert!(
                    (actual - expected).abs() < 1e-5 && (actual - control).abs() < 1e-5,
                    "additive mask {dtype:?}: CUDA {actual}, CPU {control}, expected {expected}"
                );
            }
        }
    }

    let Err(unfunded) = configured(Some(DataType::Bool), DataType::Float32, 0) else {
        panic!("an unfunded K initializer must fail at Compile, before Run");
    };
    assert!(
        format!("{unfunded:#}").contains("governed initializer"),
        "{unfunded:#}"
    );
    for (mask, value_dtype) in [
        (DataType::Int64, DataType::Float32),
        (DataType::Bool, DataType::Float16),
    ] {
        let Err(error) = configured(Some(mask), value_dtype, 0) else {
            panic!("malformed Attention was admitted: mask={mask:?}, V={value_dtype:?}");
        };
        let reason = format!("{error:#}");
        assert!(
            !reason.contains("governed initializer"),
            "unsupported types must be refused before Compile tries to fund K: {reason}"
        );
        assert!(
            reason.contains("one complete claim"),
            "expected a complete-claim refusal for mask={mask:?}, V={value_dtype:?}: {reason}"
        );
    }
    let Err(unknown) = configured(Some(DataType::Undefined), DataType::Float32, 0) else {
        panic!("an unknown mask dtype must be refused before Capability");
    };
    let reason = format!("{unknown:#}");
    assert!(
        reason.contains("mask") && reason.contains("byte-aligned numeric dtype"),
        "{reason}"
    );
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn configured_cuda_retains_canonical_packed_projection() -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::GovernedDeviceMemory;
    use nxrt_ir::{ModelFunctionKey, dequantize_packed::Format, gguf_functions};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
    use prost::Message as _;

    let path = cuda_plugin_path()?;
    let memory = GovernedDeviceMemory::new(
        0,
        Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::device(0),
            64 << 20,
            0,
            0,
        ))),
    )?;
    // SAFETY: the test runner supplies the CUDA plugin built from this checkout.
    let spec = unsafe {
        nxrt_session::plugin_interop::cuda::configured_device_spec(
            path,
            memory,
            PluginDeviceGeometry::Static,
        )
    }?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let build = |gather: bool, tamper: bool, extra: bool, short: bool| -> SessionResult {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        graph.set_opset_import(gguf_functions::DOMAIN, gguf_functions::VERSION as u64);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 32]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2]));
        graph.add_output(y);
        let mut quant = Vec::new();
        for code in [1u8, 2] {
            quant.extend_from_slice(&0x3c00u16.to_le_bytes());
            quant.extend([code; 32]);
        }
        let weight =
            graph.create_named_value("packed", DataType::Uint8, static_shape([quant.len()]));
        graph.set_initializer(
            weight,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Uint8,
                vec![quant.len()],
                quant,
            ))),
        );
        if gather {
            let ids = graph.create_named_value("ids", DataType::Int64, static_shape([2]));
            graph.add_input(ids);
            let rows = gguf_functions::PackedGetRows {
                format: Format::Q8_0,
                shape: vec![2, 32],
                batch_dims: 0,
                output_dtype: DataType::Float32,
            }
            .function()
            .unwrap();
            let mut call = Node::new(
                NodeId(0),
                &rows.name,
                vec![Some(weight), Some(ids)],
                vec![x],
            );
            call.set_domain(&rows.domain);
            call.overload.clone_from(&rows.overload);
            call.version = Some(gguf_functions::VERSION);
            graph.insert_node(call);
            graph.model_functions.insert(
                ModelFunctionKey::from_function(&rows),
                nxrt_loader::build_model_function(&rows, Some(12), Arc::from([]))?,
            );
        } else {
            graph.add_input(x);
        }
        let declaration = gguf_functions::packed_mul_mat(Format::Q8_0, 2, 32).unwrap();
        let mut f = declaration.clone();
        if tamper {
            f.node.last_mut().unwrap().output[0] = "product".into();
            f.node.push(nxrt_ir::onnx::NodeProto {
                op_type: "Identity".into(),
                input: vec!["product".into()],
                output: vec!["Y".into()],
                ..Default::default()
            });
        }
        let mut inputs = vec![Some(x), Some(weight)];
        if extra {
            let bias = graph.create_named_value("extra", DataType::Float32, static_shape([2]));
            graph.add_input(bias);
            inputs.push(Some(bias));
        }
        let mut node = Node::new(NodeId(0), &f.name, inputs, vec![y]);
        node.set_domain(&f.domain);
        node.overload.clone_from(&f.overload);
        node.version = Some(gguf_functions::VERSION);
        graph.insert_node(node);
        let mut function = nxrt_loader::build_model_function(&f, Some(12), Arc::from([]))?;
        function.declaration = declaration;
        graph
            .model_functions
            .insert(ModelFunctionKey::from_function(&f), function);
        let provider = Arc::new(PluginExecutionProvider::new(spec.clone(), cpu.clone())?);
        if !gather && !tamper && !extra && !short {
            let store = nxrt_loader::WeightStore::new();
            let resolver = nxrt_executor::WeightStoreInitializerResolver(&store);
            assert!(
                graph
                    .nodes()
                    .values()
                    .all(|node| node.verified_function_specialization().is_none())
            );
            let offers =
                nxrt_ep_api::SourceRegionClaim::query(provider.as_ref(), &graph, &resolver, None)?;
            assert_eq!(offers.len(), 1);
            assert_eq!(offers[0].input_values, [x, weight]);
            assert_eq!(offers[0].output_values, [y]);
            assert!(
                graph
                    .nodes()
                    .values()
                    .all(|node| node.verified_function_specialization().is_none())
            );
        }
        let builder = InferenceSession::builder().execution_provider(provider);
        if tamper {
            // Isolate executable IR tampering without altering the canonical declaration.
            return Ok(builder.model_graph(graph, Default::default()).build()?);
        }
        let mut bytes = nxrt_loader::encode_model(&nxrt_loader::encoder::Model::new(&graph))?;
        if short {
            let mut proto = nxrt_ir::onnx::ModelProto::decode(bytes.as_slice())?;
            proto.graph.as_mut().unwrap().initializer[0].raw_data.pop();
            bytes = proto.encode_to_vec();
        }
        Ok(builder.model_bytes(bytes).build()?)
    };

    let mut session = build(false, false, false, false)?;
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_cuda(&session);
    let projected = session.graph();
    assert_eq!(
        projected.inputs().len(),
        1,
        "packed weight must not become a runtime input"
    );
    assert_eq!(
        projected.num_nodes(),
        1,
        "portable body must not expand into dense scratch"
    );
    assert_eq!(
        projected.nodes().values().next().unwrap().domain(),
        gguf_functions::DOMAIN
    );

    let x = Tensor::from_f32(&[2, 32], &[1.; 64])?;
    let output = session.run(&[("x", &x)])?;
    assert_eq!(output.len(), 1);
    assert_eq!(output[0].to_vec_f32(), [32., 64., 32., 64.]);
    assert!(
        build(false, true, false, false).is_err(),
        "tampered body must not be retained"
    );
    assert!(
        build(false, false, true, false).is_err(),
        "extra operand must not become a CUDA bias"
    );
    assert!(
        build(false, false, false, true).is_err(),
        "short weight must be refused at load"
    );
    let mut decoder = build(true, false, false, false)?;
    assert!(decoder.execution_provider_fallback_report().is_none());
    assert_whole_cuda(&decoder);
    let projected = decoder.graph();
    assert_eq!(
        projected.inputs().len(),
        1,
        "the table remains owned by the plugin"
    );
    assert_eq!(projected.num_nodes(), 2);
    assert!(projected.nodes().values().any(|node| {
        node.domain() == gguf_functions::DOMAIN && node.op_type == gguf_functions::PACKED_GET_ROWS
    }));
    for (ids, expected) in [
        ([1, 0], [64., 128., 32., 64.]),
        ([0, 1], [32., 64., 64., 128.]),
    ] {
        let ids = Tensor::from_i64(&[2], &ids)?;
        let output = decoder.run(&[("ids", &ids)])?;
        assert_eq!(output[0].to_vec_f32(), expected);
    }
    Ok(())
}

fn relu_graph(extent: usize) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    let input = graph.create_named_value("x", DataType::Float32, static_shape([extent]));
    let output = graph.create_named_value("y", DataType::Float32, static_shape([extent]));
    graph.add_input(input);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(input)],
        vec![output],
    ));
    graph
}

#[cfg(feature = "cuda")]
#[test]
fn explicit_cuda_missing_plugin_never_falls_back() -> Result<(), Box<dyn std::error::Error>> {
    const CHILD: &str = "NXRT_TEST_EXPLICIT_CUDA_MISSING_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let exe = std::env::current_exe()?;
        let expected = exe.join("missing-cuda-plugin");
        let result = std::process::Command::new(exe)
            .args(["--exact", "explicit_cuda_missing_plugin_never_falls_back"])
            .env(CHILD, &expected)
            .env(
                nxrt_session::plugin_interop::cuda::CUDA_EP_LIB_ENV,
                &expected,
            )
            .output()?;
        assert!(
            result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        return Ok(());
    }
    for preference in [
        explicit_cuda_preference(),
        nxrt_session::DevicePreference::Gpu { index: Some(0) },
    ] {
        let result = InferenceSession::builder()
            .model_graph(relu_graph(2), Default::default())
            .device(preference)
            .build();
        let Err(error) = result else {
            panic!("CUDA selection accepted a missing plugin");
        };
        assert!(error.to_string().contains("missing-cuda-plugin"), "{error}");
    }
    let mut automatic = InferenceSession::builder()
        .model_graph(relu_graph(2), Default::default())
        .build()?;
    let x = Tensor::from_f32(&[2], &[-2., 3.])?;
    assert_eq!(automatic.run(&[("x", &x)])?[0].to_vec_f32(), [0., 3.]);
    Ok(())
}

#[cfg(feature = "cuda")]
fn heterogeneous_placement_disabled() -> bool {
    std::env::var_os("NXRT_HETERO").is_some_and(|value| {
        !value.to_str().is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on"
            )
        })
    })
}

#[cfg(feature = "cuda")]
fn explicit_cuda_preference() -> nxrt_session::DevicePreference {
    nxrt_session::DevicePreference::Explicit {
        device_type: DeviceType::Cuda,
        index: 0,
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires device 0 and the configured CUDA cdylib discoverable by ordinary Session selection"]
fn explicit_cuda_device_preferences_use_the_configured_plugin()
-> Result<(), Box<dyn std::error::Error>> {
    for (preference, strict) in [
        (explicit_cuda_preference(), true),
        (
            nxrt_session::DevicePreference::Gpu { index: Some(0) },
            false,
        ),
    ] {
        let mut session = InferenceSession::builder()
            .model_graph(relu_graph(2), Default::default())
            .device(preference)
            .runtime_policy(nxrt_session::SessionRuntimePolicy::default().with_require_cuda(strict))
            .build()?;
        assert!(session.execution_provider_fallback_report().is_none());
        {
            let plan = session
                .heterogeneous_plan()
                .expect("one ordinary CUDA region");
            assert_eq!(plan.partitions.len(), 1);
            assert_eq!(plan.partitions[0].device.device_type, DeviceType::Cuda);
            assert_eq!(plan.partitions[0].device.index, 0);
            assert!(plan.transfers.is_empty());
            let mut lane = session.execution_lane();
            lane.enable_fixed_sequence_capture()?;
            for (values, expected) in [([-2., 3.], [0., 3.]), ([4., -5.], [4., 0.])] {
                let x = Tensor::from_f32(&[2], &values)?;
                assert_eq!(lane.run(&[("x", &x)])?[0].to_vec_f32(), expected);
                assert_eq!(lane.captured_device_sequence_count(), 1);
            }
        }
        let x = Tensor::from_f32(&[2], &[-2., 3.])?;
        assert_eq!(session.run(&[("x", &x)])?[0].to_vec_f32(), [0., 3.]);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires device 0 and the configured CUDA cdylib discoverable by ordinary Session selection"]
fn built_in_cuda_selects_a_complete_mixed_region_cover() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let expanded = graph.create_named_value("expanded", DataType::Float32, static_shape([1, 2]));
    let magnitudes =
        graph.create_named_value("magnitudes", DataType::Float32, static_shape([1, 2]));
    let wide = graph.create_named_value("wide", DataType::Float64, static_shape([1, 2]));
    let wide_root = graph.create_named_value("wide_root", DataType::Float64, static_shape([1, 2]));
    let root = graph.create_named_value("root", DataType::Float32, static_shape([1, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y, root]);
    let mut unsqueeze = Node::new(NodeId(0), "Unsqueeze", vec![Some(x)], vec![expanded]);
    unsqueeze
        .attributes
        .insert("axes".into(), nxrt_ir::Attribute::Ints(vec![0]));
    graph.insert_node(unsqueeze);
    graph.insert_node(Node::new(
        NodeId(0),
        "Abs",
        vec![Some(expanded)],
        vec![magnitudes],
    ));
    let cast = |input, output, dtype: DataType| {
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
        node.attributes.insert(
            "to".into(),
            nxrt_ir::Attribute::Int(i64::from(dtype.to_onnx())),
        );
        node
    };
    graph.insert_node(cast(magnitudes, wide, DataType::Float64));
    // Float64 Sqrt is supported by CPU, not the strict CUDA plugin.
    graph.insert_node(Node::new(
        NodeId(0),
        "Sqrt",
        vec![Some(wide)],
        vec![wide_root],
    ));
    graph.insert_node(cast(wide_root, root, DataType::Float32));
    graph.insert_node(Node::new(
        NodeId(0),
        "Sub",
        vec![Some(magnitudes), Some(root)],
        vec![y],
    ));

    let builder = || {
        InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .device(explicit_cuda_preference())
    };
    let assert_strict_decline = |result| {
        assert!(matches!(
            result,
            Err(nxrt_session::SessionError::Optimize(
                nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { reason, .. }
            )) if reason.contains("strict Device requires one complete claim")
        ));
    };
    assert_strict_decline(
        builder()
            .runtime_policy(nxrt_session::SessionRuntimePolicy::default().with_require_cuda(true))
            .build(),
    );
    let session = builder().build();
    if heterogeneous_placement_disabled() {
        assert_strict_decline(session);
        return Ok(());
    }

    let mut session = session?;
    let report = session
        .heterogeneous_placement_report()
        .expect("built-in CUDA should select the mixed cover without a plugin-specific setting");
    assert!(report.contains("2 cross-provider transfer(s)"), "{report}");
    assert!(report.contains("Sqrt"), "{report}");
    assert_eq!(session.graph().opset_import(""), Some(11));
    assert!(session.enable_verify_sibling()?);
    let error = session
        .allocate_device_binding_fixed_strides("", "y", DataType::Float32, vec![1, 2], vec![1, 2])
        .expect_err("a CUDA region output is not a Native Host binding port");
    assert!(
        matches!(&error, nxrt_session::SessionError::UnsupportedModel { reason }
            if reason.contains("output 'y'") && reason.contains("without synchronous Host access")),
        "{error}"
    );
    for (input, expected, root) in [
        ([-1., 4.], [0., 2.], [1., 2.]),
        ([9., -1.], [6., 0.], [3., 1.]),
    ] {
        let x = Tensor::from_f32(&[2], &input)?;
        let output = session.run(&[("x", &x)])?;
        assert_eq!(output.len(), 2);
        assert_eq!(output[0].shape, [1, 2]);
        assert_eq!(output[0].to_vec_f32(), expected);
        assert_eq!(output[1].to_vec_f32(), root);
        let verify = session
            .bound_program(nxrt_session::ProgramTarget::Verify)?
            .run(nxrt_session::RegionInputs::Tensors(&[("x", &x)]), &mut [])?;
        assert_eq!(verify[0].as_ref().unwrap().to_vec_f32(), expected);
        assert_eq!(verify[1].as_ref().unwrap().to_vec_f32(), root);
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn trusted_cuda_plugin_executes_without_cpu_fallback() -> Result<(), Box<dyn std::error::Error>> {
    let library = cuda_plugin_path()?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let build = |library, extent| {
        // SAFETY: the runner supplies a trusted CUDA plugin whose stream work
        // completes before synchronous readback returns the staged output.
        let spec = unsafe {
            StrictDevicePluginSpec::new(
                library,
                None,
                "cuda_ep",
                DeviceType::Cuda,
                Default::default(),
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                PluginDeviceGeometry::Static,
            )
        }
        .expect("configure the trusted CUDA Device profile");
        let plugin = PluginExecutionProvider::new(spec, cpu.clone())
            .expect("bind trusted CUDA Device provider to CPU staging");
        InferenceSession::builder()
            .model_graph(relu_graph(extent), Default::default())
            .execution_provider(Arc::new(plugin))
            .cpu_fallback_provider(cpu.clone())
            .build()
    };

    let mut session = build(library.clone(), 4)?;
    assert_whole_cuda(&session);
    let x = Tensor::from_f32(&[4], &[-3., 2., -1., 5.])?;
    let outputs = session.run(&[("x", &x)])?;
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].to_vec_f32(), [0., 2., 0., 5.]);
    drop(session);

    let Err(error) = build(library, 0) else {
        panic!("an empty Device boundary must fail even with a CPU fallback configured");
    };
    assert!(error.to_string().contains("empty or oversized"), "{error}");
    Ok(())
}

#[cfg(feature = "cuda")]
fn mixed_cuda_batch_graph(shared_input: bool) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let second_input = if shared_input {
        x
    } else {
        graph.create_named_value("other", DataType::Float32, static_shape([2]))
    };
    let wide = graph.create_named_value("wide", DataType::Float64, static_shape([2]));
    let sigmoid = graph.create_named_value("sigmoid", DataType::Float32, static_shape([2]));
    let relu = graph.create_named_value("relu", DataType::Float32, static_shape([2]));
    let tanh = graph.create_named_value("tanh", DataType::Float32, static_shape([2]));
    let root = graph.create_named_value("root", DataType::Float64, static_shape([2]));
    graph.add_input(x);
    if !shared_input {
        graph.add_input(second_input);
    }
    graph.add_input(wide);
    graph.set_outputs(vec![sigmoid, relu, tanh, root]);
    for (op, input, output) in [
        ("Sigmoid", x, sigmoid),
        ("Relu", second_input, relu),
        ("Tanh", x, tanh),
        ("Sqrt", wide, root),
    ] {
        graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]));
    }
    graph
}

#[cfg(feature = "cuda")]
fn assert_mixed_cuda_batch_outputs(
    outputs: &[Tensor],
    x: [f32; 2],
    relu: [f32; 2],
    sqrt: [f64; 2],
) {
    assert_eq!(outputs.len(), 4);
    assert!(outputs.iter().all(|tensor| tensor.shape == [2]));
    let sigmoid = x.map(|x| 1. / (1. + (-x).exp()));
    for (actual, expected) in outputs[0].to_vec_f32().into_iter().zip(sigmoid) {
        assert!((actual - expected).abs() <= 2e-6, "{actual} != {expected}");
    }
    assert_eq!(outputs[1].to_vec_f32(), relu.map(|x| x.max(0.)));
    for (actual, expected) in outputs[2].to_vec_f32().into_iter().zip(x.map(f32::tanh)) {
        assert!((actual - expected).abs() <= 2e-6, "{actual} != {expected}");
    }
    assert_eq!(outputs[3].as_bytes(), sqrt.map(f64::to_ne_bytes).concat());
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_EP_LIB"]
#[cfg(feature = "cuda")]
fn built_in_cuda_batches_only_liveness_safe_device_sequences()
-> Result<(), Box<dyn std::error::Error>> {
    for shared_input in [true, false] {
        let mut session = InferenceSession::builder()
            .model_graph(mixed_cuda_batch_graph(shared_input), Default::default())
            .device(explicit_cuda_preference())
            .build()?;
        let report = session
            .heterogeneous_placement_report()
            .expect("mixed CUDA and CPU cover")
            .to_owned();
        assert!(report.contains("4 partition(s)"), "{report}");
        assert!(report.contains("ai.onnx::Sqrt"), "{report}");
        let x = Tensor::from_f32(&[2], &[-1., 1.])?;
        let other = Tensor::from_f32(&[2], &[2., -3.])?;
        let wide = Tensor::from_raw(
            DataType::Float64,
            vec![2],
            &[4_f64, 9.].map(f64::to_ne_bytes).concat(),
        )?;
        let mut inputs = vec![("x", &x), ("wide", &wide)];
        if !shared_input {
            inputs.push(("other", &other));
        }
        let (trace, events) = nxrt_tracer::TraceContext::in_memory();
        trace.set_enabled(true);
        for borrowed in [false, true] {
            let _span = trace.span("test.mixed_cuda", "test");
            let outputs = if borrowed {
                let mut views = Vec::new();
                for &(name, tensor) in inputs.iter().rev() {
                    views.push((name, tensor.borrow_host()?));
                }
                session.run_host_inputs(&views)?
            } else {
                session.run(&inputs)?
            };
            assert_mixed_cuda_batch_outputs(
                &outputs,
                [-1., 1.],
                if shared_input { [-1., 1.] } else { [2., -3.] },
                [2., 3.],
            );
        }
        assert_eq!(
            events
                .events()
                .iter()
                .filter(|event| event.name == "session.device_sequence")
                .map(|event| event.args.as_ref().unwrap()["calls"].as_u64().unwrap())
                .collect::<Vec<_>>(),
            if shared_input { vec![3; 2] } else { vec![1; 6] },
            "{report}, shared_input={shared_input}",
        );

        let mut lane = session.execution_lane();
        let (trace, events) = nxrt_tracer::TraceContext::in_memory();
        trace.set_enabled(true);
        let dispatches = || {
            events
                .events()
                .into_iter()
                .filter_map(|event| {
                    let phase = match event.name.as_str() {
                        "session.device_sequence" => "eager",
                        "session.fixed_device_sequence_run" => "warm",
                        "session.fixed_device_sequence_prepare" => "record",
                        "session.device_sequence_replay" => "replay",
                        _ => return None,
                    };
                    let args = event.args.unwrap();
                    Some((
                        phase,
                        args["calls"].as_u64().unwrap(),
                        args.get("captured").and_then(|captured| captured.as_bool()),
                    ))
                })
                .collect::<Vec<_>>()
        };
        let mut observed = 0;
        for (run, (x, other, roots)) in [
            ([-1., 1.], [2., -3.], [2_f64, 3.]),
            ([2., -3.], [-4., 1.], [3., 4.]),
            ([-4., 3.], [5., -2.], [4., 5.]),
        ]
        .into_iter()
        .enumerate()
        {
            let span = trace.span("test.default_mixed_cuda_lane", "test");
            if run == 1 {
                assert!(lane.run(&[]).is_err());
                assert_eq!(lane.captured_device_sequence_count(), 0);
                assert_eq!(
                    dispatches().len(),
                    observed,
                    "invalid feeds must not dispatch"
                );
            }
            let input = Tensor::from_f32(&[2], &x)?;
            let other_input = Tensor::from_f32(&[2], &other)?;
            let wide = Tensor::from_raw(
                DataType::Float64,
                vec![2],
                &roots.map(|x| (x * x).to_ne_bytes()).concat(),
            )?;
            let mut feeds = vec![("x", &input), ("wide", &wide)];
            if !shared_input {
                feeds.push(("other", &other_input));
            }
            let outputs = if run == 2 {
                let views = feeds
                    .iter()
                    .rev()
                    .map(|&(name, tensor)| Ok((name, tensor.borrow_host()?)))
                    .collect::<Result<Vec<_>, nxrt_session::SessionError>>()?;
                lane.run_host_inputs(&views)?
            } else {
                lane.run(&feeds)?
            };
            assert_mixed_cuda_batch_outputs(
                &outputs,
                x,
                if shared_input { x } else { other },
                roots,
            );
            assert_eq!(
                lane.captured_device_sequence_count(),
                usize::from(shared_input && run != 0),
                "{report}, shared_input={shared_input}, run={run}",
            );
            drop(span);
            let events = dispatches();
            let expected = if shared_input {
                vec![match run {
                    0 => ("warm", 3, None),
                    1 => ("record", 3, Some(true)),
                    _ => ("replay", 3, None),
                }]
            } else {
                vec![("eager", 1, None); 3]
            };
            assert_eq!(&events[observed..], expected, "{report}, run={run}");
            observed = events.len();
        }
        if !shared_input {
            // A later upload breaks eager batching, but explicit capture can
            // own both uploads and reuse x for the third call.
            lane.enable_fixed_sequence_capture()?;
            for (x, other, phase) in [
                ([2., -3.], [-4., 1.], ("record", 3, Some(true))),
                ([-4., 3.], [5., -2.], ("replay", 3, None)),
            ] {
                let span = trace.span("test.fixed_cuda_late_ingress", "test");
                let a = Tensor::from_f32(&[2], &x)?;
                let b = Tensor::from_f32(&[2], &other)?;
                let outputs = lane.run(&[("other", &b), ("wide", &wide), ("x", &a)])?;
                assert_mixed_cuda_batch_outputs(&outputs, x, other, [2., 3.]);
                assert_eq!(lane.captured_device_sequence_count(), 1);
                drop(span);
                let events = dispatches();
                assert_eq!(&events[observed..], &[phase]);
                observed = events.len();
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_EP_LIB"]
#[cfg(feature = "cuda")]
fn built_in_cuda_scoped_rebind_and_recapture_keep_primary_replaying()
-> Result<(), Box<dyn std::error::Error>> {
    let mut session = InferenceSession::builder()
        .model_graph(mixed_cuda_batch_graph(true), Default::default())
        .device(explicit_cuda_preference())
        .build()?;
    let plan = session
        .heterogeneous_plan()
        .expect("mixed CUDA and CPU cover");
    let first = plan
        .partitions
        .iter()
        .position(|part| part.device.device_type == DeviceType::Cuda)
        .expect("recordable CUDA regions");
    assert_eq!(plan.partitions.len(), 4);
    assert!(
        plan.partitions
            .get(first..first + 3)
            .is_some_and(|parts| parts
                .iter()
                .all(|part| part.device.device_type == DeviceType::Cuda)),
        "default capture needs three adjacent CUDA regions before the Host work"
    );

    let (mut primary, mut verify) = session.execution_lanes_with_verify()?;
    let (trace, events) = nxrt_tracer::TraceContext::in_memory();
    trace.set_enabled(true);
    let bind = |x: [f32; 2], roots: [f64; 2]| -> Result<_, Box<dyn std::error::Error>> {
        Ok((
            Tensor::from_f32(&[2], &x)?,
            Tensor::from_raw(
                DataType::Float64,
                vec![2],
                &roots.map(|x| (x * x).to_ne_bytes()).concat(),
            )?,
            x,
            roots,
        ))
    };
    let run = |lane: &mut nxrt_session::SessionExecutionLane<'_>,
               binding: &(Tensor, Tensor, [f32; 2], [f64; 2]),
               expected: &str,
               recapture: bool|
     -> Result<Vec<Tensor>, Box<dyn std::error::Error>> {
        let before = events.events().len();
        let span = trace.span("test.mixed_cuda_sibling_capture", "test");
        let (input, wide, x, roots) = binding;
        let outputs = lane.run_scoped_host_inputs(&[
            ("x", input.borrow_host()?),
            ("wide", wide.borrow_host()?),
        ])?;
        drop(span);
        assert_mixed_cuda_batch_outputs(&outputs, *x, *x, *roots);
        let dispatches: Vec<_> = events
            .events()
            .into_iter()
            .skip(before)
            .filter(|event| {
                matches!(
                    event.name.as_str(),
                    "session.device_sequence"
                        | "session.fixed_device_sequence_run"
                        | "session.fixed_device_sequence_prepare"
                        | "session.device_sequence_replay"
                )
            })
            .collect();
        let [dispatch] = dispatches.as_slice() else {
            panic!(
                "expected exactly one Device dispatch, got {}",
                dispatches.len()
            );
        };
        assert_eq!(dispatch.name, expected);
        let args = dispatch.args.as_ref().unwrap();
        assert_eq!(args["calls"].as_u64(), Some(3));
        if expected == "session.fixed_device_sequence_prepare" {
            assert_eq!(args["captured"].as_bool(), Some(true));
            assert_eq!(args["recapture"].as_bool(), Some(recapture));
        }
        Ok(outputs)
    };

    let first_binding = bind([-1., 1.], [2., 3.])?;
    let second_binding = bind([5., -4.], [6., 7.])?;
    for (index, phase) in [
        "session.fixed_device_sequence_run",
        "session.fixed_device_sequence_prepare",
        "session.device_sequence_replay",
    ]
    .into_iter()
    .enumerate()
    {
        let (primary_input, verify_input) = if index % 2 == 0 {
            (&first_binding, &second_binding)
        } else {
            (&second_binding, &first_binding)
        };
        run(&mut primary, primary_input, phase, false)?;
        run(&mut verify, verify_input, phase, false)?;
        assert_eq!(
            primary.captured_device_sequence_count(),
            usize::from(index != 0)
        );
        assert_eq!(
            verify.captured_device_sequence_count(),
            usize::from(index != 0)
        );
    }

    let retained = run(
        &mut verify,
        &first_binding,
        "session.device_sequence_replay",
        false,
    )?;
    assert!(verify.retire_fixed_sequence_capture(first)?);
    assert_eq!(verify.captured_device_sequence_count(), 0);
    assert_eq!(primary.captured_device_sequence_count(), 1);
    run(
        &mut primary,
        &second_binding,
        "session.device_sequence_replay",
        false,
    )?;
    run(
        &mut verify,
        &first_binding,
        "session.fixed_device_sequence_run",
        false,
    )?;
    assert_eq!(verify.captured_device_sequence_count(), 0);
    assert!(verify.request_fixed_sequence_recapture(first)?);
    run(
        &mut verify,
        &second_binding,
        "session.fixed_device_sequence_prepare",
        true,
    )?;
    let mut reused = bind([-6., 2.], [3., 4.])?;
    run(
        &mut verify,
        &reused,
        "session.device_sequence_replay",
        false,
    )?;
    let pointer = reused.0.as_bytes().as_ptr();
    reused.2 = [2., -6.];
    reused
        .0
        .unique_host_bytes_mut()?
        .copy_from_slice(&reused.2.map(f32::to_ne_bytes).concat());
    assert_eq!(reused.0.as_bytes().as_ptr(), pointer);
    run(
        &mut verify,
        &reused,
        "session.device_sequence_replay",
        false,
    )?;
    assert_eq!(verify.captured_device_sequence_count(), 1);
    drop(verify);
    run(
        &mut primary,
        &first_binding,
        "session.device_sequence_replay",
        false,
    )?;
    assert_eq!(primary.captured_device_sequence_count(), 1);
    assert_mixed_cuda_batch_outputs(&retained, [-1., 1.], [-1., 1.], [2., 3.]);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_EP_LIB"]
#[cfg(feature = "cuda")]
fn built_in_cuda_replays_a_mixed_cover_with_a_host_consumer()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = mixed_cuda_batch_graph(true);
    let x = graph.inputs()[0];
    let wide = graph.inputs()[1];
    let relu = graph.outputs()[1];
    let relu_node = graph.value(relu).producer().expect("Relu producer");
    let host = graph
        .value(graph.outputs()[3])
        .producer()
        .expect("Sqrt producer");
    graph.set_inputs(vec![x]);
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(relu)], vec![wide]);
    cast.attributes.insert(
        "to".into(),
        nxrt_ir::Attribute::Int(DataType::Float64 as i64),
    );
    let cast = graph.insert_node(cast);

    let mut cover = InferenceSession::builder()
        .model_graph(graph.clone(), Default::default())
        .device(explicit_cuda_preference())
        .build()?;
    let mut cpu = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .device(nxrt_session::DevicePreference::Explicit {
            device_type: DeviceType::Cpu,
            index: 0,
        })
        .build()?;
    let plan = cover
        .heterogeneous_plan()
        .expect("default mixed CUDA cover");
    let [transfer] = plan.transfers.as_slice() else {
        panic!(
            "expected exactly one cross-provider edge, got {:?}",
            plan.transfers
        );
    };
    assert_eq!(
        (transfer.value, transfer.from_ep, transfer.to_ep),
        (
            relu,
            plan.node_placement[&relu_node],
            plan.node_placement[&host]
        )
    );
    assert_eq!(plan.node_placement[&cast], transfer.to_ep);
    assert_eq!(transfer.from.device_type, DeviceType::Cuda);
    assert_eq!(transfer.to, nxrt_ir::DeviceId::cpu());

    let mut lane = cover.execution_lane();
    let (trace, events) = nxrt_tracer::TraceContext::in_memory();
    trace.set_enabled(true);
    let bindings = [
        ([-1., 4.], [0., 2.]),
        ([9., -2.], [3., 0.]),
        ([16., 25.], [4., 5.]),
    ]
    .map(|(values, root)| Tensor::from_f32(&[2], &values).map(|tensor| (values, root, tensor)));
    let [warmup, record, replay] = bindings;
    let (warmup, record, replay) = (warmup?, record?, replay?);
    assert_ne!(record.2.as_bytes().as_ptr(), replay.2.as_bytes().as_ptr());
    let mut retained = None;
    for (run, (values, root, input)) in [&warmup, &record, &replay].into_iter().enumerate() {
        let expected = cpu.run(&[("x", input)])?;
        let before = events.events().len();
        let span = trace.span("test.built_in_cuda_host_consumer", "test");
        let outputs = lane.run_scoped_host_inputs(&[("x", input.borrow_host()?)])?;
        drop(span);
        assert_mixed_cuda_batch_outputs(&outputs, *values, *values, *root);
        assert_eq!(outputs[3].as_bytes(), expected[3].as_bytes());
        assert_eq!(lane.captured_device_sequence_count(), usize::from(run > 0));
        assert_eq!(
            events.events()[before..]
                .iter()
                .filter(|event| event.name == "session.captured_device_readback")
                .count(),
            if run == 0 { 0 } else { 3 },
            "public Relu must reuse its Host consumer's readback on run {run}"
        );
        if run == 1 {
            retained = Some(outputs);
        }
    }
    let spans = events.events();
    assert!(spans.iter().any(|event| {
        event.name == "session.fixed_device_sequence_prepare"
            && event.args.as_ref().unwrap()["captured"].as_bool() == Some(true)
            && event.args.as_ref().unwrap()["calls"].as_u64() == Some(3)
    }));
    assert_eq!(
        spans
            .iter()
            .filter(|event| event.name == "session.device_sequence_replay")
            .count(),
        1
    );
    drop(lane);
    drop(cover);
    assert_mixed_cuda_batch_outputs(&retained.unwrap(), record.0, record.0, record.1);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn selected_whole_cuda_region_replays_on_the_shared_lane() -> Result<(), Box<dyn std::error::Error>>
{
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::LeaseLedger;

    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 64 << 20, 0, 0);
    let provider = governed_legacy_provider(ledger, PluginDeviceGeometry::Static)?;
    let host = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let relu = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    let mut cpu = InferenceSession::from_graph(graph.clone())?;
    // SAFETY: the first-party CUDA image retains every compiled ComputeInfo.
    let mut session = unsafe {
        InferenceSession::try_from_device_regions(
            &graph,
            &Arc::new(nxrt_loader::WeightStore::new()),
            host,
            provider,
            64 << 10,
            &nxrt_loader::OnnxLoadLimits::default(),
        )
    }?
    .expect("CUDA must admit the complete static Relu graph");
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(plan.partitions[0].device.device_type, DeviceType::Cuda);
    assert_eq!(plan.partitions[0].nodes, [relu]);
    assert!(plan.transfers.is_empty());
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_capture()?;
    for values in [[-1., 3.], [4., -2.], [-1., 3.]] {
        let x = Tensor::from_f32(&[2], &values)?;
        let feeds = [("x", &x)];
        let expected = cpu.run(&feeds)?;
        let outputs = if values[0] > 0. {
            lane.run_scoped_host_inputs(&[("x", x.borrow_host()?)])?
        } else {
            lane.run(&feeds)?
        };
        assert_eq!(outputs[0].to_vec_f32(), expected[0].to_vec_f32());
        assert_eq!(lane.captured_device_sequence_count(), 1);
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn selected_mixed_cuda_lane_replays_with_host_consumers() -> Result<(), Box<dyn std::error::Error>>
{
    for calls in [2, 3] {
        check_mixed_capture_host_consumer(calls, false)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn selected_mixed_cuda_lane_declines_with_later_device_consumers()
-> Result<(), Box<dyn std::error::Error>> {
    for calls in [2, 3] {
        check_mixed_capture_host_consumer(calls, true)?;
    }
    Ok(())
}

fn check_mixed_capture_host_consumer(
    calls: usize,
    later_device_consumer: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let sigmoid = graph.create_named_value("sigmoid", DataType::Float32, static_shape([2]));
    let relu = graph.create_named_value("relu", DataType::Float32, static_shape([2]));
    let shifted = graph.create_named_value("shifted", DataType::Float32, static_shape([2]));
    graph.set_inputs(vec![x]);
    let first = [graph.insert_node(Node::new(
        NodeId(0),
        "Sigmoid",
        vec![Some(x)],
        vec![sigmoid],
    ))];
    let second = [graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![relu]))];
    let mut device_regions = vec![first, second];
    let mut outputs = vec![sigmoid, relu, shifted];
    if calls == 3 {
        let tanh = graph.create_named_value("tanh", DataType::Float32, static_shape([2]));
        device_regions.push([graph.insert_node(Node::new(
            NodeId(0),
            "Tanh",
            vec![Some(x)],
            vec![tanh],
        ))]);
        outputs.push(tanh);
    }
    // Explicit placement keeps this consumer on Host. Its Relu input is
    // also returned as a public graph output.
    let consumer = graph.insert_node(Node::new(
        NodeId(0),
        "Softplus",
        vec![Some(relu)],
        vec![shifted],
    ));
    if later_device_consumer {
        let sum = graph.create_named_value("sum", DataType::Float32, static_shape([2]));
        // The Host dependency forces Add out of the first two Device regions.
        device_regions.push([graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(relu), Some(shifted)],
            vec![sum],
        ))]);
        outputs.push(sum);
    }
    graph.set_outputs(outputs);

    let (mut cover, ledger) = build_mixed_capture_fixture(&graph, &device_regions, consumer, None)?;
    let plan = cover.heterogeneous_plan().expect("mixed Device placement");
    let transfers = &plan.transfers;
    assert_eq!(transfers.len(), 1 + usize::from(later_device_consumer));
    let transfer = transfers
        .iter()
        .find(|transfer| transfer.value == relu)
        .expect("one planned transfer from CUDA Relu to Host Softplus");
    assert_eq!(transfer.from_ep, plan.node_placement[&second[0]]);
    assert_eq!(transfer.to_ep, plan.node_placement[&consumer]);
    let mut lane = cover.execution_lane();
    let (trace, events) = nxrt_tracer::TraceContext::in_memory();
    trace.set_enabled(true);
    for (run, values) in [[-1_f32, 1.], [2., -2.], [0., 4.]].into_iter().enumerate() {
        if later_device_consumer && run == 1 {
            lane.enable_fixed_sequence_capture()?;
        }
        let _span = trace.span("test.mixed_capture", "test");
        let x = Tensor::from_f32(&[2], &values)?;
        let outputs = if run == 2 {
            assert!(lane.run(&[]).is_err());
            lane.run_scoped_host_inputs(&[("x", x.borrow_host()?)])?
        } else {
            lane.run(&[("x", &x)])?
        };
        assert_eq!(
            lane.captured_device_sequence_count(),
            usize::from(run > 0 && !later_device_consumer)
        );
        for (actual, expected) in outputs[0]
            .to_vec_f32()
            .into_iter()
            .zip(values.map(|x| 1. / (1. + (-x).exp())))
        {
            assert!((actual - expected).abs() <= 2e-6);
        }
        assert_eq!(outputs[1].to_vec_f32(), values.map(|x| x.max(0.)));
        for (actual, expected) in outputs[2]
            .to_vec_f32()
            .into_iter()
            .zip(values.map(|x| x.max(0.).exp().ln_1p()))
        {
            assert!((actual - expected).abs() <= 2e-6);
        }
        if calls == 3 {
            for (actual, expected) in outputs[3]
                .to_vec_f32()
                .into_iter()
                .zip(values.map(f32::tanh))
            {
                assert!((actual - expected).abs() <= 2e-6);
            }
        }
        if later_device_consumer {
            for (actual, expected) in
                outputs[calls + 1]
                    .to_vec_f32()
                    .into_iter()
                    .zip(values.map(|x| {
                        let relu = x.max(0.);
                        relu + relu.exp().ln_1p()
                    }))
            {
                assert!((actual - expected).abs() <= 2e-6);
            }
        }
    }
    for name in [
        "session.fixed_device_sequence_prepare",
        "session.device_sequence_replay",
    ] {
        assert_eq!(
            events
                .events()
                .iter()
                .filter(|event| event.name == name)
                .map(|event| event.args.as_ref().unwrap()["calls"].as_u64().unwrap())
                .collect::<Vec<_>>(),
            if later_device_consumer {
                vec![]
            } else {
                vec![calls as u64]
            },
            "{name}"
        );
    }
    assert_eq!(
        events
            .events()
            .iter()
            .filter(|event| event.name == "session.captured_device_readback")
            .count(),
        if later_device_consumer { 0 } else { 2 * calls },
        "one readback per captured output; Relu publication reuses the Host consumer's readback"
    );
    if !later_device_consumer {
        assert!(lane.retire_fixed_sequence_capture(0)?);
        let before = events.events().len();
        let span = trace.span("test.mixed_capture_after_retirement", "test");
        let x = Tensor::from_f32(&[2], &[-3., 2.])?;
        let outputs = lane.run_scoped_host_inputs(&[("x", x.borrow_host()?)])?;
        drop(span);
        assert_eq!(outputs[1].to_vec_f32(), [0., 2.]);
        for (actual, expected) in outputs[2]
            .to_vec_f32()
            .into_iter()
            .zip([0_f32, 2.].map(|x| x.exp().ln_1p()))
        {
            assert!((actual - expected).abs() <= 2e-6);
        }
        assert_eq!(lane.captured_device_sequence_count(), 0);
        let events = events.events();
        let dispatches: Vec<_> = events[before..]
            .iter()
            .filter(|event| {
                matches!(
                    event.name.as_str(),
                    "session.fixed_device_sequence_run"
                        | "session.fixed_device_sequence_prepare"
                        | "session.device_sequence_replay"
                )
            })
            .map(|event| event.name.as_str())
            .collect();
        assert_eq!(dispatches, ["session.fixed_device_sequence_run"]);
    }
    drop(lane);
    drop(cover);
    wait_for_device_charge(&ledger, 0);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn mixed_cuda_replay_refills_from_published_host_output() -> Result<(), Box<dyn std::error::Error>>
{
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, a, b] = ["x", "a", "b"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([2])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![b, a]);
    let host = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![a]));
    let device = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(a)], vec![b]));
    let mut cpu = InferenceSession::from_graph(graph.clone())?;
    let (mut session, ledger) =
        build_mixed_capture_fixture(&graph, &[[device]], host, Some(&[&[device]]))?;
    let plan = session
        .heterogeneous_plan()
        .expect("explicit mixed placement");
    assert_eq!(plan.partitions.len(), 2);
    assert_eq!(plan.partitions[0].nodes, [host]);
    assert_eq!(plan.partitions[1].device.device_type, DeviceType::Cuda);
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, a);
    let device_bytes = || ledger.used(nxrt_memory_api::Tier::Device);
    let baseline = device_bytes();
    let verify_release = || {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while device_bytes() != baseline && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(
            device_bytes(),
            baseline,
            "CUDA must release retired bindings"
        );
    };
    let mut lane = session.execution_lane();
    let (trace, events) = nxrt_tracer::TraceContext::in_memory();
    trace.set_enabled(true);
    let mut snapshots = Vec::new();
    for (round, (values, dispatch)) in [
        ([-3., 1.], "session.fixed_device_sequence_run"),
        ([2., -4.], "session.fixed_device_sequence_prepare"),
        ([-7., -2.], "session.device_sequence_replay"),
        ([-5., 6.], "session.device_sequence"),
        ([8., -9.], "session.fixed_device_sequence_prepare"),
        ([10., -11.], "session.device_sequence_replay"),
    ]
    .into_iter()
    .enumerate()
    {
        if round == 3 {
            assert!(device_bytes() > baseline);
            lane.disable_fixed_sequences()?;
            assert_eq!(lane.captured_device_sequence_count(), 0);
            verify_release();
        } else if round == 4 {
            lane.enable_fixed_sequence_capture()?;
        }
        let x = Tensor::from_f32(&[2], &values)?;
        let feeds = [("x", &x)];
        let expected = cpu.run(&feeds)?;
        let before = events.events().len();
        let span = trace.span("test.mixed_cuda_rebind_host_ingress", "test");
        let outputs = lane.run(&feeds)?;
        drop(span);
        let observed: Vec<_> = events
            .events()
            .into_iter()
            .skip(before)
            .filter(|event| {
                matches!(
                    event.name.as_str(),
                    "session.device_sequence"
                        | "session.fixed_device_sequence_run"
                        | "session.fixed_device_sequence_prepare"
                        | "session.device_sequence_replay"
                )
            })
            .collect();
        let [event] = observed.as_slice() else {
            panic!("expected one Device dispatch on round {round}, got {observed:?}");
        };
        assert_eq!(event.name, dispatch);
        if dispatch == "session.fixed_device_sequence_prepare" {
            let args = event.args.as_ref().unwrap();
            assert_eq!(args["captured"].as_bool(), Some(true));
            assert_eq!(args["recapture"].as_bool(), Some(false));
        }
        assert_eq!(
            lane.captured_device_sequence_count(),
            usize::from(round != 0 && round != 3)
        );
        assert_eq!(outputs[0].to_vec_f32(), expected[0].to_vec_f32());
        assert_eq!(outputs[1].to_vec_f32(), expected[1].to_vec_f32());
        snapshots.push(outputs);
    }
    drop(lane);
    verify_release();
    assert_eq!(snapshots[0][0].to_vec_f32(), [3., 0.]);
    assert_eq!(snapshots[0][1].to_vec_f32(), [3., -1.]);
    assert_eq!(snapshots[2][0].to_vec_f32(), [7., 2.]);
    assert_eq!(snapshots[2][1].to_vec_f32(), [7., 2.]);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn mixed_cuda_independent_host_runs_before_eager_and_replay_fences()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, a, b, c] = ["x", "a", "b", "c"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([2])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![c, b, a]);
    let device = [("Sigmoid", a), ("Relu", b)]
        .map(|(op, out)| [graph.insert_node(Node::new(NodeId(0), op, vec![Some(x)], vec![out]))]);
    let cpu = graph.insert_node(Node::new(NodeId(0), "Softplus", vec![Some(x)], vec![c]));
    let cuts = [device[0].as_slice(), device[1].as_slice()];
    let (mut session, ledger) = build_mixed_capture_fixture(&graph, &device, cpu, Some(&cuts))?;
    let baseline = ledger.used(nxrt_memory_api::Tier::Device);
    {
        let (trace, events) = nxrt_tracer::TraceContext::in_memory();
        trace.set_enabled(true);
        let _span = trace.span("test.automatic_fixed_reuse", "test");
        let mut lane = session.execution_lane();
        let input = Tensor::from_f32(&[2], &[-1., 2.])?;
        assert_eq!(lane.run(&[("x", &input)])?[1].to_vec_f32(), [0., 2.]);
        assert_eq!(lane.captured_device_sequence_count(), 0);
        assert!(events.events().iter().any(|entry| {
            entry.name == "session.fixed_device_sequence_run"
                && entry.args.as_ref().unwrap()["calls"].as_u64() == Some(2)
        }));
        let retained = ledger.used(nxrt_memory_api::Tier::Device);
        assert!(
            !lane.request_fixed_sequence_recapture(0)?,
            "initial recording is already scheduled"
        );
        let changed = Tensor::from_f32(&[2], &[3., -2.])?;
        assert_eq!(lane.run(&[("x", &changed)])?[1].to_vec_f32(), [3., 0.]);
        assert_eq!(lane.captured_device_sequence_count(), 1);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), retained);
        lane.enable_fixed_sequence_capture()?;
        assert_eq!(lane.run(&[("x", &input)])?[1].to_vec_f32(), [0., 2.]);
    }
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), baseline);
    let (trace, events) = nxrt_tracer::TraceContext::in_memory();
    trace.set_enabled(true);
    let _span = trace.span("test.independent_host", "test");
    let mut lane = session.execution_lane();
    lane.disable_fixed_sequences()?;
    for (step, input) in [
        [-1f32, 2.],
        [3., -2.],
        [-4., 5.],
        [0.5, -0.5],
        [2., 4.],
        [-3., 1.],
    ]
    .into_iter()
    .enumerate()
    {
        match step {
            1 => lane.enable_fixed_sequence_reuse()?,
            2 => assert!(!lane.request_fixed_sequence_recapture(0)?),
            3 => lane.enable_fixed_sequence_capture()?,
            4 => {
                assert!(lane.retire_fixed_sequence_capture(0)?);
                assert!(lane.request_fixed_sequence_recapture(0)?);
            }
            5 => lane.enable_fixed_sequence_reuse()?,
            _ => {}
        }
        let tensor = Tensor::from_f32(&[2], &input)?;
        let outputs = lane.run(&[("x", &tensor)])?;
        assert_eq!(outputs.len(), 3);
        let expected = [
            input.map(|v| v.exp().ln_1p()),
            input.map(|v| v.max(0.)),
            input.map(|v| 1. / (1. + (-v).exp())),
        ];
        for (output, expected) in outputs.iter().zip(expected) {
            for (got, want) in output.to_vec_f32().into_iter().zip(expected) {
                assert!((got - want).abs() <= 2e-6);
            }
        }
        assert_eq!(
            lane.captured_device_sequence_count(),
            usize::from(step >= 3)
        );
    }
    drop(lane);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), baseline);
    // Each step has one independent region. Initial recording and
    // recapture overlap it on the first replay, after the recording fence.
    let spans = events.events();
    assert_eq!(
        spans
            .iter()
            .filter(|e| e.name == "session.independent_cpu_regions")
            .count(),
        6
    );
    assert_eq!(
        spans
            .iter()
            .filter(|e| e.name == "session.fixed_device_sequence_run")
            .count(),
        2,
    );
    assert_eq!(
        spans
            .iter()
            .filter(|e| e.name == "session.fixed_device_sequence_prepare")
            .map(|e| e.args.as_ref().unwrap()["recapture"].as_bool().unwrap())
            .collect::<Vec<_>>(),
        [false, true],
    );
    assert_eq!(
        spans
            .iter()
            .filter(|e| e.name == "session.device_sequence_replay")
            .count(),
        1
    );
    Ok(())
}

fn build_mixed_capture_fixture(
    graph: &Graph,
    device_regions: &[[NodeId; 1]],
    consumer: NodeId,
    exact_device_regions: Option<&[&[NodeId]]>,
) -> Result<(InferenceSession, Arc<nxrt_memory_governor::LeaseLedger>), Box<dyn std::error::Error>>
{
    use nxrt_ep_api::abi::PluginDeviceGeometry;
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::LeaseLedger;

    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 64 << 20, 0, 0);
    let provider = governed_legacy_provider(Arc::clone(&ledger), PluginDeviceGeometry::Static)?;
    let limits = nxrt_loader::OnnxLoadLimits::default();
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            ))),
    );
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let retained: Vec<_> = device_regions.iter().map(|one| one.as_slice()).collect();
    let host_offers = nxrt_ep_api::SourceRegionClaim::query_with_retained_regions(
        host.as_ref(),
        graph,
        &resolver,
        None,
        &retained,
    )?;
    assert_eq!(host_offers.len(), 1);
    assert_eq!(host_offers[0].node_ids, [consumer]);
    // SAFETY: this test runs the first-party CUDA plugin with independent
    // ComputeInfo ownership for each Compile on the governed runtime.
    let session = unsafe {
        InferenceSession::from_selected_device_regions(
            graph,
            &weights,
            host,
            host_offers,
            provider,
            exact_device_regions,
            64 << 10,
            &limits,
        )
    }?;
    Ok((session, ledger))
}

#[test]
#[ignore = "timing probe: requires a dedicated NVIDIA GPU and NXRT_CUDA_PLUGIN_PATH"]
fn mixed_cuda_capture_cost_probe() -> Result<(), Box<dyn std::error::Error>> {
    use std::{
        hint::black_box,
        time::{Duration, Instant},
    };

    use nxrt_memory_api::Tier;
    use nxrt_session::SessionExecutionLane;

    const CALLS: usize = 384;
    const REPS: usize = 8;
    const ARMS: [&str; 4] = ["eager", "fixed_eager", "replay", "eager_null"];
    // Balance both position and immediate predecessor across all four modes.
    const ORDER: [[usize; 4]; 4] = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
    for width in [256, 16_384] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let [x, a, b, y, shifted] = ["x", "a", "b", "y", "shifted"]
            .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([width])));
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y, shifted]);
        let cuts =
            [("Sigmoid", x, a), ("Tanh", a, b), ("Sigmoid", b, y)].map(|(op, input, output)| {
                [graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]))]
            });
        let cpu = graph.insert_node(Node::new(
            NodeId(0),
            "Softplus",
            vec![Some(y)],
            vec![shifted],
        ));
        let members = cuts.each_ref().map(|one| one.as_slice());
        let build = || build_mixed_capture_fixture(&graph, &cuts, cpu, Some(&members));
        let (mut eager, eager_ledger) = build()?;
        let (mut fixed, fixed_ledger) = build()?;
        let (mut captured, captured_ledger) = build()?;
        let (mut eager_null, null_ledger) = build()?;
        let ledgers = [eager_ledger, fixed_ledger, captured_ledger, null_ledger];
        let before = ledgers.each_ref().map(|ledger| ledger.used(Tier::Device));
        let mut lanes = [
            eager.execution_lane(),
            fixed.execution_lane(),
            captured.execution_lane(),
            eager_null.execution_lane(),
        ];
        lanes[0].disable_fixed_sequences()?;
        lanes[3].disable_fixed_sequences()?;
        let values = [-0.25_f32, 0.25].map(|bias| {
            (0..width)
                .map(|i| (i % 17) as f32 * 0.125 - 1.0 + bias)
                .collect::<Vec<_>>()
        });
        let inputs = [
            Tensor::from_f32(&[width], &values[0])?,
            Tensor::from_f32(&[width], &values[1])?,
        ];
        let elapsed =
            |lane: &mut SessionExecutionLane<'_>| -> Result<u128, Box<dyn std::error::Error>> {
                // End-to-end synchronous runs: input staging/refill, submission,
                // fences, Host readback/Softplus, output publication and drop.
                let start = Instant::now();
                for i in 0..CALLS {
                    drop(black_box(lane.run(&[("x", &inputs[i % 2])])?));
                }
                Ok(start.elapsed().as_nanos() / CALLS as u128)
            };
        for lane in &mut lanes {
            lane.run(&[("x", &inputs[0])])?;
        }
        for lane in &mut lanes[1..3] {
            lane.enable_fixed_sequence_capture()?;
            lane.run(&[("x", &inputs[0])])?;
            assert_eq!(lane.captured_device_sequence_count(), 1);
        }
        assert!(lanes[1].retire_fixed_sequence_capture(0)?);

        let check_outputs = |result: &[Tensor], input: usize| {
            assert_eq!(result.len(), 2);
            let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
            for (position, output) in result.iter().enumerate() {
                let expected = values[input].iter().map(|&x| {
                    let y = sigmoid(sigmoid(x).tanh());
                    if position == 0 { y } else { y.exp().ln_1p() }
                });
                assert_eq!(output.shape, [width]);
                for (got, want) in output.to_vec_f32().into_iter().zip(expected) {
                    assert!((got - want).abs() <= 2e-6);
                }
            }
        };
        let ramp = Instant::now();
        while ramp.elapsed() < Duration::from_secs(8) {
            for lane in &mut lanes {
                elapsed(lane)?;
            }
        }
        for (index, lane) in lanes.iter_mut().enumerate() {
            let (trace, events) = nxrt_tracer::TraceContext::in_memory();
            trace.set_enabled(true);
            let _span = trace.span("probe.mixed_capture", "test");
            for input in [0, 1, 0] {
                check_outputs(&lane.run(&[("x", &inputs[input])])?, input);
            }
            let (event, expected): (_, &[u64]) = match index {
                0 | 3 => ("session.device_sequence", &[1, 1, 1]),
                1 => ("session.fixed_device_sequence_run", &[3]),
                _ => ("session.device_sequence_replay", &[3]),
            };
            let events = events.events();
            let calls = events
                .iter()
                .filter(|entry| {
                    matches!(
                        entry.name.as_str(),
                        "session.device_sequence"
                            | "session.fixed_device_sequence_run"
                            | "session.device_sequence_replay"
                            | "session.fixed_device_sequence_prepare"
                    )
                })
                .map(|entry| {
                    (
                        entry.name.as_str(),
                        entry.args.as_ref().unwrap()["calls"].as_u64().unwrap(),
                    )
                })
                .collect::<Vec<_>>();
            let expected_trace: Vec<_> = (0..3)
                .flat_map(|_| expected.iter().map(|&calls| (event, calls)))
                .collect();
            assert_eq!(calls, expected_trace, "{event}");
            println!(
                "mixed_capture_path width={width} arm={} event={event} region_calls={expected:?}",
                ARMS[index]
            );
        }

        let live = ledgers.each_ref().map(|ledger| ledger.used(Tier::Device));
        for (arm, bytes) in ARMS.iter().zip(live) {
            println!("mixed_capture_backing width={width} arm={arm} governed_device_bytes={bytes}");
        }
        for rep in 0..REPS {
            for arm in ORDER[rep % ORDER.len()] {
                let ns = elapsed(&mut lanes[arm])?;
                println!(
                    "mixed_capture_sample width={width} rep={rep} arm={} ns_per_run={ns}",
                    ARMS[arm]
                );
            }
        }
        for arm in ORDER[0] {
            let ns = elapsed(&mut lanes[arm])?;
            println!(
                "mixed_capture_drift width={width} arm={} ns_per_run={ns}",
                ARMS[arm]
            );
        }
        // Exercise both retirement paths before taking any warm-pair samples.
        for rep in std::iter::once(None).chain((0..REPS).map(Some)) {
            let index = rep.unwrap_or(0);
            let input = (index / 2) % 2;
            let recapture_first = index % 2 == 1;
            let mut observations = [("", 0); 2];
            for (position, recapture) in [recapture_first, !recapture_first].into_iter().enumerate()
            {
                // Give both arms the same lead-in, ending on the alternate input.
                for lead_in in [input, 1 - input] {
                    check_outputs(&lanes[2].run(&[("x", &inputs[lead_in])])?, lead_in);
                }
                assert!(lanes[2].retire_fixed_sequence_capture(0)?);
                assert_eq!(ledgers[2].used(Tier::Device), live[2]);
                if recapture {
                    assert!(lanes[2].request_fixed_sequence_recapture(0)?);
                }
                // Time the first synchronous invocation after retirement.
                // Retirement, request, validation, and output drop are outside the timer.
                let start = Instant::now();
                let output = lanes[2].run(&[("x", &inputs[input])])?;
                let ns = start.elapsed().as_nanos();
                assert_eq!(
                    lanes[2].captured_device_sequence_count(),
                    usize::from(recapture),
                );
                check_outputs(&output, input);
                drop(output);
                assert_eq!(ledgers[2].used(Tier::Device), live[2]);
                let arm = if recapture {
                    "warm_recapture_run"
                } else {
                    // Restore the starting state outside the timed interval;
                    // both arms must retire an installed capture first.
                    assert!(lanes[2].request_fixed_sequence_recapture(0)?);
                    check_outputs(&lanes[2].run(&[("x", &inputs[input])])?, input);
                    assert_eq!(lanes[2].captured_device_sequence_count(), 1);
                    assert_eq!(ledgers[2].used(Tier::Device), live[2]);
                    "warm_no_record_run"
                };
                observations[position] = (arm, ns);
            }
            if let Some(rep) = rep {
                for (position, (arm, ns)) in observations.into_iter().enumerate() {
                    println!(
                        "mixed_capture_sample width={width} rep={rep} arm={arm} ns_per_run={ns} pair_position={position}"
                    );
                }
            }
        }
        drop(lanes);
        assert_eq!(
            ledgers.each_ref().map(|ledger| ledger.used(Tier::Device)),
            before
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn selected_mixed_cuda_cuts_keep_connected_device_regions_separate()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, sigmoid, tanh, relu, shifted] = ["x", "sigmoid", "tanh", "relu", "shifted"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([2])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![sigmoid, tanh, relu, shifted]);
    let device_regions = [
        ("Sigmoid", x, sigmoid),
        ("Tanh", sigmoid, tanh),
        ("Relu", x, relu),
    ]
    .map(|(op, input, output)| {
        [graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]))]
    });
    let consumer = graph.insert_node(Node::new(
        NodeId(0),
        "Softplus",
        vec![Some(tanh)],
        vec![shifted],
    ));
    let cuts: Vec<_> = device_regions.iter().map(|one| one.as_slice()).collect();
    for (invalid, reason) in [
        (&cuts[..2], "does not cover source node"),
        (&[cuts[0], cuts[0], cuts[2]][..], "appears more than once"),
    ] {
        let error = build_mixed_capture_fixture(&graph, &device_regions, consumer, Some(invalid))
            .err()
            .expect("reject an incomplete or overlapping Device selection");
        assert!(error.to_string().contains(reason), "{error}");
    }

    let (default, _) = build_mixed_capture_fixture(&graph, &device_regions, consumer, None)?;
    assert!(
        default
            .heterogeneous_plan()
            .unwrap()
            .partitions
            .iter()
            .any(|part| part.nodes == [device_regions[0][0], device_regions[1][0]])
    );
    drop(default);
    let (mut session, _) =
        build_mixed_capture_fixture(&graph, &device_regions, consumer, Some(&cuts))?;
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(
        plan.partitions
            .iter()
            .map(|part| part.nodes.as_slice())
            .collect::<Vec<_>>(),
        [
            &device_regions[0][..],
            &device_regions[1],
            &device_regions[2],
            &[consumer]
        ]
    );
    let (trace, events) = nxrt_tracer::TraceContext::in_memory();
    trace.set_enabled(true);
    let _span = trace.span("test.exact_device_cuts", "test");
    let input = [-1_f32, 2.];
    let x = Tensor::from_f32(&[2], &input)?;
    let verify = |outputs: &[Tensor], input: [f32; 2]| {
        let sig = input.map(|x| 1. / (1. + (-x).exp()));
        let t = sig.map(f32::tanh);
        assert_eq!(outputs.len(), 4);
        for (tensor, expected) in
            outputs
                .iter()
                .zip([sig, t, input.map(|x| x.max(0.)), t.map(|x| x.exp().ln_1p())])
        {
            for (actual, expected) in tensor.to_vec_f32().into_iter().zip(expected) {
                assert!((actual - expected).abs() <= 2e-6);
            }
        }
    };
    verify(&session.run(&[("x", &x)])?, input);
    {
        let mut lane = session.execution_lane();
        lane.enable_fixed_sequence_capture()?;
        for input in [[3., -2.], [-4., 5.]] {
            let x = Tensor::from_f32(&[2], &input)?;
            let outputs = lane.run_host_inputs(&[("x", x.borrow_host()?)])?;
            verify(&outputs, input);
            assert_eq!(lane.captured_device_sequence_count(), 1);
        }
    }
    for name in [
        "session.device_sequence",
        "session.fixed_device_sequence_prepare",
        "session.device_sequence_replay",
    ] {
        assert_eq!(
            events
                .events()
                .iter()
                .filter(|event| event.name == name)
                .map(|event| event.args.as_ref().unwrap()["calls"].as_u64().unwrap())
                .collect::<Vec<_>>(),
            [3],
            "{name}"
        );
    }
    assert_eq!(
        events
            .events()
            .iter()
            .filter(|event| event.name == "session.captured_device_readback")
            .count(),
        6,
        "three public Device outputs per run, including the Host consumer's readback"
    );
    drop(session);

    let wide = graph.create_named_value("wide", DataType::Float64, static_shape([2]));
    let root = graph.create_named_value("wide_root", DataType::Float64, static_shape([2]));
    graph.add_input(wide);
    graph.add_output(root);
    let unsupported = graph.insert_node(Node::new(NodeId(0), "Sqrt", vec![Some(wide)], vec![root]));
    let regions = [
        device_regions[0],
        device_regions[1],
        device_regions[2],
        [unsupported],
    ];
    let cuts: Vec<_> = regions.iter().map(|one| one.as_slice()).collect();
    let error = build_mixed_capture_fixture(&graph, &regions, consumer, Some(&cuts))
        .err()
        .expect("CUDA must not silently reassign the required FP64 Device cut");
    assert!(
        error.to_string().contains(&format!(
            "declined proposed Device region #3 with source nodes [{unsupported:?}]"
        )),
        "{error}"
    );
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn selected_mixed_cuda_lane_retains_early_released_private_bindings()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_memory_api::Tier;

    for (public_intermediate, public_tail, late_reader, recorded_calls) in [
        (true, true, None, 3),
        (false, true, None, 3),
        (false, false, None, 3), // The private tail has a planned Host mirror.
        (true, true, Some("x"), 0),
        (false, true, Some("sigmoid"), 0),
    ] {
        let captured = recorded_calls != 0;
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let [x, sigmoid, tanh, tail, shifted] = ["x", "sigmoid", "tanh", "tail", "shifted"]
            .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([2])));
        graph.set_inputs(vec![x]);
        let mut outputs = Vec::new();
        if public_intermediate {
            outputs.push(sigmoid);
        }
        outputs.push(tanh);
        if public_tail {
            outputs.push(tail);
        }
        outputs.push(shifted);
        let mut regions = vec![
            [graph.insert_node(Node::new(
                NodeId(0),
                "Sigmoid",
                vec![Some(x)],
                vec![sigmoid],
            ))],
            [graph.insert_node(Node::new(
                NodeId(0),
                "Tanh",
                vec![Some(sigmoid)],
                vec![tanh],
            ))],
            [graph.insert_node(Node::new(
                NodeId(0),
                "Sigmoid",
                vec![Some(tanh)],
                vec![tail],
            ))],
        ];
        let consumer = graph.insert_node(Node::new(
            NodeId(0),
            "Softplus",
            vec![Some(tail)],
            vec![shifted],
        ));
        if let Some(reader) = late_reader {
            let sum = graph.create_named_value("sum", DataType::Float32, static_shape([2]));
            let input = match reader {
                "x" => x,
                "sigmoid" => sigmoid,
                _ => unreachable!("fixture reader"),
            };
            regions.push([graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(input), Some(shifted)],
                vec![sum],
            ))]);
            outputs.push(sum);
        }
        graph.set_outputs(outputs);
        let cuts: Vec<_> = regions.iter().map(|one| one.as_slice()).collect();
        let (mut session, ledger) =
            build_mixed_capture_fixture(&graph, &regions, consumer, Some(&cuts))?;
        let (trace, events) = nxrt_tracer::TraceContext::in_memory();
        trace.set_enabled(true);
        let _span = trace.span("test.early_binding_release", "test");
        let x = Tensor::from_f32(&[2], &[-1., 2.])?;
        session.run(&[("x", &x)])?;
        if late_reader.is_none() {
            assert_eq!(
                events
                    .events()
                    .iter()
                    .filter(|event| event.name == "session.device_sequence")
                    .map(|event| event.args.as_ref().unwrap()["calls"].as_u64().unwrap())
                    .collect::<Vec<_>>(),
                if public_intermediate {
                    vec![1, 2]
                } else {
                    vec![1, 1, 1]
                },
                "ordinary execution releases x after Sigmoid and a private Sigmoid result after Tanh"
            );
        }
        let baseline = ledger.used(Tier::Device);
        let mut lane = session.execution_lane();
        lane.enable_fixed_sequence_capture()?;
        let check_outputs = |actual: Vec<Tensor>, values: [f32; 2]| {
            let sig = values.map(|x| 1. / (1. + (-x).exp()));
            let t = sig.map(f32::tanh);
            let tail = t.map(|x| 1. / (1. + (-x).exp()));
            let shifted = tail.map(|x| x.exp().ln_1p());
            let mut expected = Vec::new();
            if public_intermediate {
                expected.push(sig);
            }
            expected.push(t);
            if public_tail {
                expected.push(tail);
            }
            expected.push(shifted);
            if let Some(reader) = late_reader {
                let source = if reader == "x" { values } else { sig };
                expected.push([source[0] + shifted[0], source[1] + shifted[1]]);
            }
            assert_eq!(actual.len(), expected.len());
            for (tensor, expected) in actual.iter().zip(expected) {
                for (actual, expected) in tensor.to_vec_f32().into_iter().zip(expected) {
                    assert!((actual - expected).abs() <= 2e-6);
                }
            }
        };
        for values in [[3_f32, -2.], [-4., 5.]] {
            let x = Tensor::from_f32(&[2], &values)?;
            check_outputs(lane.run(&[("x", &x)])?, values);
            assert_eq!(
                lane.captured_device_sequence_count(),
                usize::from(captured),
                "public_intermediate={public_intermediate}, public_tail={public_tail}, late_reader={late_reader:?}"
            );
        }
        for name in [
            "session.fixed_device_sequence_prepare",
            "session.device_sequence_replay",
        ] {
            assert_eq!(
                events
                    .events()
                    .iter()
                    .filter(|event| event.name == name)
                    .map(|event| event.args.as_ref().unwrap()["calls"].as_u64().unwrap())
                    .collect::<Vec<_>>(),
                if captured {
                    vec![recorded_calls]
                } else {
                    vec![]
                },
                "{name}, public_intermediate={public_intermediate}, public_tail={public_tail}, late_reader={late_reader:?}"
            );
        }
        assert_eq!(
            events
                .events()
                .iter()
                .filter(|event| event.name == "session.captured_device_readback")
                .count(),
            if captured {
                2 * (2 + usize::from(public_intermediate))
            } else {
                0
            },
            "read back public outputs and the Host consumer's tail once per run"
        );
        if !public_intermediate && recorded_calls == 3 {
            assert!(ledger.used(Tier::Device) > baseline);
            assert!(lane.retire_fixed_sequence_capture(0)?);
            let values = [0.5_f32, -0.5];
            let x = Tensor::from_f32(&[2], &values)?;
            check_outputs(lane.run(&[("x", &x)])?, values);
            assert_eq!(lane.captured_device_sequence_count(), 0);
            assert!(events.events().iter().any(|event| {
                event.name == "session.fixed_device_sequence_run"
                    && event.args.as_ref().unwrap()["calls"].as_u64() == Some(3)
            }));
            drop(lane);
            assert_eq!(ledger.used(Tier::Device), baseline);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn selected_mixed_cuda_lane_retires_and_recaptures_one_sequence()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, z, sigmoid, relu_x, tanh, relu_z, shifted] =
        ["x", "z", "sigmoid", "relu_x", "tanh", "relu_z", "shifted"]
            .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([2])));
    graph.set_inputs(vec![x, z]);
    graph.set_outputs(vec![sigmoid, relu_x, tanh, relu_z, shifted]);
    let device_regions = [
        ("Sigmoid", x, sigmoid),
        ("Relu", x, relu_x),
        ("Tanh", z, tanh),
        ("Relu", z, relu_z),
    ]
    .map(|(op, input, output)| {
        [graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]))]
    });
    let consumer = graph.insert_node(Node::new(
        NodeId(0),
        "Softplus",
        vec![Some(relu_x)],
        vec![shifted],
    ));
    let (mut session, _) = build_mixed_capture_fixture(&graph, &device_regions, consumer, None)?;
    let plan = session
        .heterogeneous_plan()
        .expect("mixed Device placement");
    let start = |node| {
        plan.partitions
            .iter()
            .position(|part| part.nodes == [node])
            .expect("one source node per region")
    };
    let first = start(device_regions[0][0]);
    let member = start(device_regions[1][0]);
    let second = start(device_regions[2][0]);
    let host = start(consumer);
    let end = plan.partitions.len();
    let mut lane = session.execution_lane();
    assert!(!lane.retire_fixed_sequence_capture(first)?);
    assert!(!lane.request_fixed_sequence_recapture(first)?);
    for invalid in [host, end] {
        assert!(matches!(
            lane.retire_fixed_sequence_capture(invalid),
            Err(nxrt_session::SessionError::HeterogeneousExecutionUnsupported { .. })
        ));
        assert!(matches!(
            lane.request_fixed_sequence_recapture(invalid),
            Err(nxrt_session::SessionError::HeterogeneousExecutionUnsupported { .. })
        ));
    }
    lane.enable_fixed_sequence_capture()?;

    let (trace, events) = nxrt_tracer::TraceContext::in_memory();
    trace.set_enabled(true);
    let _span = trace.span("test.mixed_capture_retirement", "test");
    let x = Tensor::from_f32(&[2], &[-1., 1.])?;
    let z = Tensor::from_f32(&[2], &[3., -2.])?;
    let prior = lane.run(&[("x", &x), ("z", &z)])?;
    assert_eq!(lane.captured_device_sequence_count(), 2);
    assert!(!lane.retire_fixed_sequence_capture(member)?);
    assert!(lane.retire_fixed_sequence_capture(first)?);
    assert!(!lane.retire_fixed_sequence_capture(first)?);
    assert_eq!(lane.captured_device_sequence_count(), 1);

    for (run, (x_values, z_values, captured)) in [
        ([4., -1.], [-3., 5.], 1),
        ([2., -4.], [1., -6.], 2),
        ([-3., 6.], [7., -4.], 2),
        ([0., -2.], [6., -1.], 0),
    ]
    .into_iter()
    .enumerate()
    {
        let x = Tensor::from_f32(&[2], &x_values)?;
        let z = Tensor::from_f32(&[2], &z_values)?;
        let outputs = lane.run(&[("x", &x), ("z", &z)])?;
        let expected = [
            x_values.map(|x| 1. / (1. + (-x).exp())),
            x_values.map(|x| x.max(0.)),
            z_values.map(f32::tanh),
            z_values.map(|z| z.max(0.)),
            x_values.map(|x| x.max(0.).exp().ln_1p()),
        ];
        assert_eq!(outputs.len(), expected.len());
        for (tensor, expected) in outputs.iter().zip(expected) {
            for (actual, expected) in tensor.to_vec_f32().into_iter().zip(expected) {
                assert!((actual - expected).abs() <= 2e-6);
            }
        }
        assert_eq!(lane.captured_device_sequence_count(), captured);
        match run {
            0 => {
                assert!(lane.request_fixed_sequence_recapture(first)?);
                assert!(!lane.request_fixed_sequence_recapture(first)?);
                assert!(!lane.request_fixed_sequence_recapture(second)?);
                assert!(!lane.request_fixed_sequence_recapture(member)?);
                assert!(lane.run(&[]).is_err());
            }
            2 => {
                assert!(lane.reset_device_graph()?);
                assert_eq!(lane.captured_device_sequence_count(), 0);
                assert!(!lane.reset_device_graph()?);
            }
            _ => {}
        }
    }
    assert_eq!(prior[1].to_vec_f32(), [0., 1.]);
    assert_eq!(prior[3].to_vec_f32(), [3., 0.]);
    assert_eq!(
        events
            .events()
            .iter()
            .filter(|event| event.name == "session.fixed_device_sequence_prepare")
            .map(|event| event.args.as_ref().unwrap()["recapture"].as_bool().unwrap())
            .collect::<Vec<_>>(),
        [false, false, true]
    );
    for (name, count) in [
        ("session.fixed_device_sequence_run", 3),
        ("session.device_sequence_replay", 4),
    ] {
        assert_eq!(
            events
                .events()
                .iter()
                .filter(|event| event.name == name)
                .count(),
            count,
            "{name}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_selected_regions_share_one_device_runtime()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::{
        DeviceDispatchInput, PluginDeviceTensor, PluginOutputDisposition, PreparedDeviceInvocation,
    };
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::LeaseLedger;
    use nxrt_session::plugin_interop::StrictDeviceRegionOffer;

    let mut source = Graph::new();
    source.set_opset_import("", 11);
    let x = source.create_named_value("x", DataType::Float32, static_shape([2]));
    let [expanded, a, root, difference, y] = ["expanded", "a", "root", "difference", "y"]
        .map(|name| source.create_named_value(name, DataType::Float32, static_shape([1, 2])));
    let scale = source.create_named_value("scale", DataType::Float32, static_shape([2]));
    source.set_initializer(
        scale,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![2],
            [3_f32, 2.].into_iter().flat_map(f32::to_le_bytes).collect(),
        ))),
    );
    source.set_inputs(vec![x]);
    source.set_outputs(vec![y]);
    let mut unsqueeze = Node::new(NodeId(0), "Unsqueeze", vec![Some(x)], vec![expanded]);
    unsqueeze
        .attributes
        .insert("axes".into(), nxrt_ir::Attribute::Ints(vec![0]));
    let first = source.insert_node(unsqueeze);
    source.insert_node(Node::new(NodeId(0), "Relu", vec![Some(expanded)], vec![a]));
    let retained = [source.insert_node(Node::new(NodeId(0), "Sqrt", vec![Some(a)], vec![root]))];
    let second = source.insert_node(Node::new(
        NodeId(0),
        "Sub",
        vec![Some(a), Some(root)],
        vec![difference],
    ));
    source.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(difference), Some(scale)],
        vec![y],
    ));

    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 64 << 20, 0, 0);
    let provider = governed_legacy_provider(ledger.clone(), PluginDeviceGeometry::Static)?;
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let offers = provider.strict_device_region_offers(&source, &resolver, None, &[&retained])?;
    assert_eq!(offers.len(), 2);
    assert!(offers[0].claim().node_ids.contains(&first));
    assert_eq!(offers[0].runtime_inputs(), [x]);
    assert_eq!(offers[0].claim().output_values, [a]);
    assert!(offers[1].claim().node_ids.contains(&second));
    assert_eq!(offers[1].runtime_inputs(), [a, root]);
    assert!(offers[1].claim().input_values.contains(&scale));
    assert_eq!(offers[1].claim().output_values, [y]);
    assert_eq!(ledger.used(Tier::Device), 0);
    // SAFETY: this test loads the first-party CUDA cdylib built from this
    // checkout; each compile on one factory owns distinct ComputeInfo and weights.
    let kernels = unsafe { StrictDeviceRegionOffer::compile_together(offers) }?;
    let [first, second]: [_; 2] = kernels
        .try_into()
        .unwrap_or_else(|_| panic!("expected two compiled kernels"));
    let first = first.prepare_device_invocation(&[PluginOutputDisposition::Resident])?;
    let second = second.prepare_device_invocation(&[PluginOutputDisposition::Resident])?;
    let stream = first.open_device_stream()?;
    assert!(!first.supports_ordered_dispatch_on(&stream));
    assert!(!second.supports_ordered_dispatch_on(&stream));
    let run = |invocation: &PreparedDeviceInvocation, inputs: &[&PluginDeviceTensor]| {
        let resolved = invocation.resolve_resident(None)?;
        let mut output = vec![stream.allocate(8)?];
        let mut warmed = resolved
            .prepare_budgeted_dispatch(
                &stream,
                inputs.iter().copied().map(Ok),
                &mut output,
                &mut Vec::new(),
                64 << 10,
            )?
            .run()?;
        assert!(
            !warmed.scratch.is_empty(),
            "the routed intermediates need Device workspace"
        );
        let cold = stream.readback(&warmed.outputs[0])?;
        let sizes: Vec<_> = warmed.scratch.iter().map(|loan| loan.byte_len()).collect();
        for dynamic in [true, false] {
            let output = warmed
                .outputs
                .pop()
                .expect("one completed output")
                .try_into_allocation()
                .unwrap_or_else(|_| panic!("the fenced output has no outstanding readers"));
            warmed = if dynamic {
                resolved
                    .prepare_budgeted_dispatch(
                        &stream,
                        inputs.iter().copied().map(Ok),
                        &mut vec![output],
                        &mut warmed.scratch,
                        64 << 10,
                    )?
                    .run()?
            } else {
                resolved
                    .prepare_dispatch(
                        &stream,
                        inputs.iter().copied().map(Ok),
                        &mut vec![output],
                        &mut warmed.scratch,
                    )?
                    .enqueue()?
                    .finish_with_scratch()?
            };
            assert_eq!(stream.readback(&warmed.outputs[0])?, cold);
            assert_eq!(
                warmed
                    .scratch
                    .iter()
                    .map(|loan| loan.byte_len())
                    .collect::<Vec<_>>(),
                sizes
            );
        }
        assert_eq!(stream.readback(&warmed.outputs[0])?, cold);
        Ok::<_, nxrt_ep_api::EpError>(warmed)
    };
    let before = first.upload_input(0, &[0; 8], None)?;
    let mut input_loan = Some(
        before
            .try_into_allocation()
            .unwrap_or_else(|_| panic!("the untouched input has no outstanding readers")),
    );
    let before = first.upload_input_into(
        0,
        &[-4_f32, 4.]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect::<Vec<_>>(),
        &mut input_loan,
        None,
    )?;
    let mut warm_a = run(&first, &[&before])?;
    let device_a = &warm_a.outputs[0];
    let host_a = Tensor::from_raw(DataType::Float32, vec![1, 2], &stream.readback(device_a)?)?;
    assert_eq!(host_a.to_vec_f32(), [0., 4.]);
    let mut cpu = InferenceSession::from_graph(source.isolate_region(&retained, &[a], &[root])?)?;
    let host_root = cpu.run(&[("a", &host_a)])?;
    let device_root = second.upload_input(1, host_root[0].as_bytes(), None)?;
    let mut warm_y = run(&second, &[device_a, &device_root])?;
    let actual = Tensor::from_raw(
        DataType::Float32,
        vec![1, 2],
        &stream.readback(&warm_y.outputs[0])?,
    )?;
    assert_eq!(actual.to_vec_f32(), [0., 4.]);

    let alternate = first.upload_input(0, &[3_f32, -1.].map(f32::to_ne_bytes).concat(), None)?;
    let recycled = warm_y
        .outputs
        .pop()
        .unwrap()
        .try_into_allocation()
        .unwrap_or_else(|_| panic!("the fenced output has no outstanding readers"));
    let mut calls = [
        first.resolve_resident(None)?.prepare_dispatch(
            &stream,
            [Ok(&alternate)],
            &mut vec![stream.allocate(8)?],
            &mut warm_a.scratch,
        )?,
        second.resolve_resident(None)?.prepare_dispatch(
            &stream,
            [
                DeviceDispatchInput::EarlierOutput { call: 0, output: 0 },
                DeviceDispatchInput::Resident(&device_root),
            ]
            .map(Ok),
            &mut vec![recycled],
            &mut warm_y.scratch,
        )?,
    ];
    // SAFETY: both first-party kernels enqueue on this CUDA stream with
    // separate ComputeInfo, state, outputs and scratch. The second kernel's
    // read of the forwarded output follows the first kernel's queued write.
    let completed = unsafe { stream.run_dispatches(&mut calls) }?;
    assert_eq!(completed.len(), 2);
    for (region, expected) in completed.iter().zip([[3_f32, 0.], [9., -4.]]) {
        assert_eq!(
            stream.readback(&region.outputs[0])?,
            expected.map(f32::to_ne_bytes).concat()
        );
    }

    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_certifies_only_the_exact_ordered_compute() -> Result<(), Box<dyn std::error::Error>>
{
    use nxrt_ep_api::abi::{DeviceDispatchInput, FixedDeviceSequence, PluginOutputDisposition};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::LeaseLedger;

    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 64 << 20, 0, 0);
    let provider = governed_legacy_provider(ledger, PluginDeviceGeometry::Static)?;
    let mut source = Graph::new();
    source.set_opset_import("", 29);
    let x = source.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = source.create_named_value("y", DataType::Float32, static_shape([2]));
    source.add_input(x);
    source.add_output(y);
    source.insert_node(Node::new(NodeId(0), "Sigmoid", vec![Some(x)], vec![y]));
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let compile = || {
        let mut offers = provider.strict_device_region_offers(&source, &resolver, None, &[])?;
        assert_eq!(offers.len(), 1);
        offers
            .pop()
            .unwrap()
            .compile()?
            .prepare_device_invocation(&[PluginOutputDisposition::Resident])
    };
    let invocation = compile()?;
    let foreign = compile()?;
    let stream = invocation.open_device_stream()?;
    assert!(invocation.supports_ordered_dispatch_on(&stream));
    assert!(!foreign.supports_ordered_dispatch_on(&stream));
    let values = [-1_f32, 1.];
    let prepare = |values: [f32; 2]| -> nxrt_ep_api::Result<_> {
        let input = invocation.upload_input(0, &values.map(f32::to_ne_bytes).concat(), None)?;
        let resolved = invocation.resolve_resident(None)?;
        let mut calls = [
            resolved.prepare_dispatch(
                &stream,
                [Ok(&input)],
                &mut vec![stream.allocate(8)?],
                &mut vec![],
            )?,
            resolved.prepare_dispatch(
                &stream,
                [DeviceDispatchInput::EarlierOutput { call: 0, output: 0 }].map(Ok),
                &mut vec![stream.allocate(8)?],
                &mut vec![],
            )?,
        ];
        Ok((stream.prepare_fixed_sequence(&mut calls)?, input))
    };
    let run = |fixed: &mut FixedDeviceSequence,
               values: [f32; 2]|
     -> Result<(), Box<dyn std::error::Error>> {
        fixed.run()?;
        let mut expected = values;
        for call in 0..2 {
            expected = expected.map(|x| 1. / (1. + (-x).exp()));
            let actual = Tensor::from_raw(DataType::Float32, vec![2], &fixed.readback(call, 0)?)?;
            for (actual, expected) in actual.to_vec_f32().into_iter().zip(expected) {
                assert!((actual - expected).abs() <= 2e-6, "{actual} != {expected}");
            }
        }
        Ok(())
    };
    let refill = |fixed: &mut FixedDeviceSequence,
                  values: [f32; 2]|
     -> Result<(), Box<dyn std::error::Error>> {
        fixed.refill_input(0, 0, &values.map(f32::to_ne_bytes).concat())?;
        assert!(fixed.readback(0, 0).is_err());
        run(fixed, values)
    };
    let (mut fixed, input) = prepare(values)?;
    assert!(fixed.readback(0, 0).is_err());
    assert!(
        fixed.capture().is_err(),
        "capture requires a successful warm run"
    );
    assert!(fixed.refill_input(0, 0, &[0; 8]).is_err());
    drop(input);
    run(&mut fixed, values)?;
    assert!(
        fixed.capture()?,
        "warmed CUDA Sigmoid should record an actual graph"
    );
    assert!(
        fixed.readback(0, 0).is_err(),
        "recording must not publish replay outputs"
    );

    let (mut sibling, input) = prepare([4., 0.])?;
    drop(input);
    sibling.run_with_recording_during(&mut nxrt_ep_api::abi::FixedRecording::Initial, || {})?;
    assert!(sibling.is_captured());
    let output = Tensor::from_raw(DataType::Float32, vec![2], &sibling.readback(0, 0)?)?;
    assert!((output.to_vec_f32()[1] - 0.5).abs() <= 2e-6);
    assert!(
        sibling
            .run_with_recording_during(&mut nxrt_ep_api::abi::FixedRecording::Initial, || {})
            .is_err()
    );
    refill(&mut fixed, [2., -2.])?;
    refill(&mut sibling, [-4., 0.5])?;
    refill(&mut fixed, [0., 4.])?;
    refill(&mut sibling, [3., -1.])?;

    assert!(fixed.retire_capture()?);
    assert!(!fixed.is_captured());
    assert!(sibling.is_captured());
    assert!(!fixed.retire_capture()?);
    assert!(fixed.readback(0, 0).is_err());
    assert!(
        fixed.capture().is_err(),
        "recapture requires an ordinary warm run"
    );
    refill(&mut sibling, [-0.5, 2.])?;
    refill(&mut fixed, [1., -3.])?;
    assert!(fixed.capture()?);
    refill(&mut sibling, [2., 3.])?;
    drop(fixed);
    refill(&mut sibling, [0.25, 2.])?;
    refill(&mut sibling, [-3., -2.])?;
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_schedules_mixed_device_cover() -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::LeaseLedger;

    for discovery in [
        mixed_device_cover::CoverDiscovery::Selected,
        mixed_device_cover::CoverDiscovery::SelectedWithPrivateSymbol,
    ] {
        let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 64 << 20, 0, 0);
        let provider = governed_legacy_provider(ledger.clone(), PluginDeviceGeometry::Static)?;
        // SAFETY: the first-party CUDA factory retains independent ComputeInfos on one CUDA context.
        unsafe { mixed_device_cover::check(provider, ledger, discovery) }?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_completes_partially_pinned_custom_source_cover()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::EpId;
    use nxrt_ir::{DeviceId, Dim, linalg_ops::TORCH_ATEN_DOMAIN};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::LeaseLedger;
    use nxrt_session::{
        DevicePreference, ExecutionProviderOrder, PlacementControl, RegionSelector,
    };
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                Default::default(),
            ))),
    );
    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 64 << 20, 0, 0);
    let cuda = Arc::new(
        governed_legacy_provider_with_host(
            ledger.clone(),
            PluginDeviceGeometry::Static,
            host.clone(),
        )?
        .with_mixed_device_placement(64 << 10)?,
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import(TORCH_ATEN_DOMAIN, 1);
    let count = graph.intern_symbol("count");
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let clamped = graph.create_named_value("clamped", DataType::Float32, static_shape([2, 2]));
    let inverse = graph.create_named_value("inverse", DataType::Float32, static_shape([2, 2]));
    let coords = graph.create_named_value(
        "coords",
        DataType::Int64,
        vec![Dim::Static(2), count.into()],
    );
    let y = graph.create_named_value("shape", DataType::Int64, static_shape([2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y, inverse, clamped]);
    let relu = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![clamped]));
    let mut inv = Node::new(NodeId(0), "linalg_inv", vec![Some(clamped)], vec![inverse]);
    inv.set_domain(TORCH_ATEN_DOMAIN);
    let inv = graph.insert_node(inv);
    let nonzero = graph.insert_node(Node::new(
        NodeId(0),
        "NonZero",
        vec![Some(inverse)],
        vec![coords],
    ));
    let shape = graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(coords)], vec![y]));

    let mut reference = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Cpu,
            index: 0,
        })
        .build()?;
    let mut session = InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(ExecutionProviderOrder::new(host).then(cuda))
        .placement_control(
            PlacementControl::new()
                .pin_region(RegionSelector::Nodes([relu].into()), EpId(1))
                .pin_region(RegionSelector::Nodes([shape].into()), EpId(0)),
        )
        .build()?;
    let plan = session
        .heterogeneous_plan()
        .expect("expected the partially pinned Device/Host cover");
    let [device, host] = plan.partitions.as_slice() else {
        panic!("expected a CUDA region and private Host coordinates");
    };
    assert_eq!(
        (device.ep, device.device, device.nodes.as_slice()),
        (EpId(1), DeviceId::new(DeviceType::Cuda, 0), &[relu][..])
    );
    assert_eq!(
        (host.ep, host.device, host.nodes.as_slice()),
        (EpId(0), DeviceId::cpu(), &[inv, nonzero, shape][..])
    );
    let [edge] = plan.transfers.as_slice() else {
        panic!("only the fixed ReLU result may cross from CUDA to Host");
    };
    assert_eq!(
        (edge.value, edge.from_ep, edge.to_ep),
        (clamped, EpId(1), EpId(0))
    );
    assert_eq!(session.graph().node(inv).domain(), TORCH_ATEN_DOMAIN);
    assert_eq!(
        session.graph().value(coords).shape(),
        [Dim::Static(2), count.into()]
    );

    let before_runs = ledger.used(Tier::Device);
    let mut lane = session.execution_lane();
    for (input, expected_shape, expected_inverse) in [
        ([2., 0., -1., 4.], [2, 2], [0.5, 0., 0., 0.25]),
        ([4., 2., -3., 2.], [2, 3], [0.25, -0.25, 0., 0.5]),
        ([8., -3., 0., 2.], [2, 2], [0.125, 0., 0., 0.5]),
    ] {
        let x = Tensor::from_f32(&[2, 2], &input)?;
        let actual = lane.run(&[("x", &x)])?;
        let expected = reference.run(&[("x", &x)])?;
        assert_eq!(actual.len(), 3);
        assert_eq!(actual.len(), expected.len());
        assert_eq!(actual[0].to_vec_i64(), expected_shape);
        assert_eq!(actual[1].to_vec_f32(), expected_inverse);
        assert_eq!(actual[2].to_vec_f32(), input.map(|v| v.max(0.)));
        for (device, cpu) in actual.iter().zip(&expected) {
            assert_eq!(device.shape, cpu.shape);
            assert_eq!(device.as_bytes(), cpu.as_bytes());
        }
    }
    assert!(ledger.used(Tier::Device) > before_runs);
    drop(lane);
    wait_for_device_charge(&ledger, before_runs);
    drop(session);
    wait_for_device_charge(&ledger, 0);
    Ok(())
}

fn wait_for_device_charge(ledger: &nxrt_memory_governor::LeaseLedger, expected: u64) {
    use nxrt_memory_api::Tier;
    use std::time::{Duration, Instant};

    let deadline = Instant::now() + Duration::from_secs(5);
    while ledger.used(Tier::Device) != expected && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(ledger.used(Tier::Device), expected);
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_keeps_a_pinned_q8_function_with_a_private_host_tail()
-> Result<(), Box<dyn std::error::Error>> {
    check_governed_cuda_q8_cover(Q8Cover::PinnedDevice)
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_charges_only_portable_host_calls_in_a_pinned_q8_cover()
-> Result<(), Box<dyn std::error::Error>> {
    check_governed_cuda_q8_cover(Q8Cover::PinnedDeviceAndHost)
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_recovers_an_unpinned_q8_call_with_a_retained_host_tail()
-> Result<(), Box<dyn std::error::Error>> {
    check_governed_cuda_q8_cover(Q8Cover::Unpinned)
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_recovers_an_ordered_q8_call_with_a_portable_host_tail()
-> Result<(), Box<dyn std::error::Error>> {
    check_governed_cuda_q8_cover(Q8Cover::Ordered)
}

enum Q8Cover {
    PinnedDevice,
    PinnedDeviceAndHost,
    Unpinned,
    Ordered,
}

struct RetainedQ8Tail {
    native: nxrt_executor::NativeGraphCompiler,
    projection: NodeId,
}

impl nxrt_ep_api::GraphKernelCompiler for RetainedQ8Tail {
    fn claim_graph(
        &self,
        _: &Graph,
        _: &dyn nxrt_ep_api::ExecutionProvider,
    ) -> nxrt_ep_api::Result<Vec<NodeId>> {
        Ok(Vec::new())
    }

    fn claim_host_regions(
        &self,
        graph: &Graph,
        leaf: &dyn nxrt_ep_api::ExecutionProvider,
        retained: &[&[NodeId]],
        storage: nxrt_ep_api::TensorBodyOutputStorage,
        scope: nxrt_ep_api::GraphKernelScope,
    ) -> nxrt_ep_api::Result<Vec<nxrt_ep_api::SourceRegionClaim>> {
        if !retained
            .iter()
            .any(|nodes| nodes.contains(&self.projection))
        {
            return Ok(Vec::new());
        }
        self.native
            .claim_host_regions(graph, leaf, retained, storage, scope)
    }

    fn compile_host_region(
        &self,
        request: nxrt_ep_api::TensorBodyRequest<'_>,
        leaf: Arc<dyn nxrt_ep_api::ExecutionProvider>,
        context: &nxrt_ir::graph_rewrite::PassContext,
    ) -> nxrt_ep_api::Result<Box<dyn nxrt_ep_api::Kernel>> {
        self.native.compile_host_region(request, leaf, context)
    }

    fn compile(
        &self,
        request: nxrt_ep_api::GraphKernelRequest<'_>,
        leaf: Arc<dyn nxrt_ep_api::ExecutionProvider>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn nxrt_ep_api::Kernel>> {
        self.native.compile(request, leaf, shapes, opset)
    }
}

fn check_governed_cuda_q8_cover(cover: Q8Cover) -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::{EpId, abi::GovernedDeviceMemory};
    use nxrt_ir::{DeviceId, Dim, dequantize_packed::Format, gguf_functions};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
    use nxrt_session::{ExecutionProviderOrder, OnnxLoadLimits, PlacementControl, RegionSelector};

    let portable_host_calls = matches!(cover, Q8Cover::PinnedDeviceAndHost);
    let ordered = matches!(cover, Q8Cover::Ordered);
    let unpinned = matches!(cover, Q8Cover::Unpinned | Q8Cover::Ordered);
    let host_call_count = if unpinned {
        1
    } else {
        2 * usize::from(portable_host_calls)
    };
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import(gguf_functions::DOMAIN, gguf_functions::VERSION as u64);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 32]));
    let w = graph.create_named_value("packed", DataType::Uint8, static_shape([68]));
    let projected = graph.create_named_value("projected", DataType::Float32, static_shape([2, 2]));
    graph.add_input(x);
    graph.add_output(projected);
    let shape_tail = if unpinned {
        None
    } else {
        let count = graph.intern_symbol("nonzeros");
        let coords = graph.create_named_value(
            "coordinates",
            DataType::Int64,
            vec![Dim::Static(2), Dim::Symbolic(count)],
        );
        let shape = graph.create_named_value("shape", DataType::Int64, static_shape([2]));
        graph.add_output(shape);
        Some((count, coords, shape))
    };
    let mut bytes = Vec::new();
    for code in [1, 2] {
        bytes.extend_from_slice(&0x3c00_u16.to_le_bytes());
        bytes.extend([code; 32]);
    }
    graph.set_initializer(
        w,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Uint8,
            vec![bytes.len()],
            bytes,
        ))),
    );
    let declaration = gguf_functions::packed_mul_mat(Format::Q8_0, 2, 32).unwrap();
    let mut call = Node::new(
        NodeId(0),
        &declaration.name,
        vec![Some(x), Some(w)],
        vec![projected],
    );
    call.set_domain(&declaration.domain);
    call.overload.clone_from(&declaration.overload);
    call.version = Some(gguf_functions::VERSION);
    let projection = graph.insert_node(call);
    let mut host_nodes = Vec::new();
    let mut tail = projected;
    if host_call_count > 0 {
        use nxrt_ir::onnx::{FunctionProto, NodeProto, OperatorSetIdProto};
        let declaration = FunctionProto {
            name: "LocalNeg".into(),
            domain: "test.local".into(),
            input: vec!["x".into()],
            output: vec!["y".into()],
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: 29,
            }],
            node: vec![NodeProto {
                op_type: "Neg".into(),
                input: vec!["x".into()],
                output: vec!["y".into()],
                ..Default::default()
            }],
            ..Default::default()
        };
        let function = nxrt_loader::build_model_function(&declaration, Some(12), Arc::from([]))?;
        graph.set_opset_import("test.local", 1);
        graph.model_functions.insert(function.key(), function);
        for name in ["negated", "restored"].into_iter().take(host_call_count) {
            let value = graph.create_named_value(name, DataType::Float32, static_shape([2, 2]));
            let mut call = Node::new(NodeId(0), "LocalNeg", vec![Some(tail)], vec![value]);
            call.set_domain("test.local");
            host_nodes.push(graph.insert_node(call));
            tail = value;
            graph.add_output(value);
        }
    }
    let tail_nodes = if let Some((_, coords, shape)) = shape_tail {
        let nonzero = graph.insert_node(Node::new(
            NodeId(0),
            "NonZero",
            vec![Some(tail)],
            vec![coords],
        ));
        let shape_node = graph.insert_node(Node::new(
            NodeId(0),
            "Shape",
            vec![Some(coords)],
            vec![shape],
        ));
        vec![nonzero, shape_node]
    } else {
        Vec::new()
    };
    let function = nxrt_loader::build_model_function(&declaration, Some(12), Arc::from([]))?;
    graph.model_functions.insert(function.key(), function);
    let source_nodes = graph.num_nodes()
        + graph
            .model_functions
            .values()
            .map(|f| f.declaration.node.len() + f.body.num_nodes())
            .sum::<usize>();
    let mut control = PlacementControl::new();
    if !unpinned {
        control = control.pin_region(RegionSelector::Nodes([projection].into()), EpId(1));
    }
    if portable_host_calls {
        control = control.pin_region(
            RegionSelector::Nodes(host_nodes.iter().copied().collect()),
            EpId(0),
        );
    }
    // Each one-node Host expansion costs five nodes; the Q8 call stays native.
    // The unpinned audit also budgets the original packed call, its
    // declaration and body snapshots, and its two inlined body nodes.
    let max_nodes = source_nodes + 5 * host_call_count + if unpinned { 9 } else { 0 };
    let mut cpu_source = graph.clone();
    for &id in &host_nodes {
        let mut node = cpu_source.node_mut(id);
        node.set_domain("");
        node.set_op_type("Neg");
    }
    host_nodes.extend(tail_nodes);
    let limits = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(max_nodes).unwrap(),
        ..OnnxLoadLimits::default()
    };

    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let native = nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits);
    let compiler: Arc<dyn nxrt_ep_api::GraphKernelCompiler> = if unpinned {
        Arc::new(RetainedQ8Tail { native, projection })
    } else {
        Arc::new(native)
    };
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_host_region_compiler(compiler),
    );
    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 64 << 20, 0, 0);
    let memory = GovernedDeviceMemory::new(0, Arc::new(LedgerGovernor::new(ledger.clone())))?;
    // SAFETY: the hardware runner supplies the matching first-party CUDA plugin.
    let spec = unsafe {
        nxrt_session::plugin_interop::cuda::configured_device_spec(
            cuda_plugin_path()?,
            memory,
            PluginDeviceGeometry::Static,
        )
    }?;
    let cuda = Arc::new(
        PluginExecutionProvider::new(spec, host.clone())?.with_mixed_device_placement(64 << 10)?,
    );
    let mut reference = InferenceSession::builder()
        .model_graph(cpu_source, weights.clone())
        .device(nxrt_session::DevicePreference::Cpu)
        .build()?;
    let build = |limits| {
        let builder = InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(ExecutionProviderOrder::new(host.clone()).then(cuda.clone()))
            .load_limits(limits);
        if ordered {
            builder.build()
        } else {
            builder.placement_control(control.clone()).build()
        }
    };
    if portable_host_calls || unpinned {
        let Err(error) = build(OnnxLoadLimits {
            expanded_nodes: std::num::NonZeroUsize::new(max_nodes - 1).unwrap(),
            ..limits
        }) else {
            panic!("portable expansion must not fit one node below its cumulative budget");
        };
        let budget_diagnostic = matches!(
                &error,
                nxrt_session::SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                    limit: "expanded_nodes",
                    maximum,
                    ..
                }) if *maximum == max_nodes - 1
        );
        // Ordered recovery is optional. A failed audit leaves the primary
        // whole-provider diagnostic if legacy placement does not expand.
        let ordered_decline = ordered
            && matches!(&error, nxrt_session::SessionError::OrderedProviderDeclined { reason }
                if reason.contains("MulMat") && reason.contains("is not covered"));
        assert!(budget_diagnostic || ordered_decline, "{error:?}");
        wait_for_device_charge(&ledger, 0);
    }
    let mut session = build(limits)?;
    let plan = session
        .heterogeneous_plan()
        .expect("expected the closed CUDA/Host cover");
    let [device, host] = plan.partitions.as_slice() else {
        panic!("expected the original packed call and one Host remainder");
    };
    assert_eq!(
        (device.ep, device.device, device.nodes.as_slice()),
        (
            EpId(1),
            DeviceId::new(DeviceType::Cuda, 0),
            &[projection][..]
        ),
    );
    assert_eq!(
        (host.ep, host.device, host.nodes.as_slice()),
        (EpId(0), DeviceId::cpu(), host_nodes.as_slice()),
    );
    let [edge] = plan.transfers.as_slice() else {
        panic!("only the fixed projection output can cross from CUDA to Host");
    };
    assert_eq!(
        (edge.value, edge.from_ep, edge.to_ep),
        (projected, EpId(1), EpId(0))
    );
    if ordered {
        assert!(session.placement_plan().is_none());
    } else {
        let [upload] = session
            .placement_plan()
            .unwrap()
            .public_device_copies
            .as_slice()
        else {
            panic!("the Host tail's copy also serves the public projection");
        };
        assert_eq!(
            (upload.value, upload.from, upload.to, upload.device_ep),
            (x, DeviceId::cpu(), device.device, EpId(1))
        );
    }
    assert_eq!(
        session.graph().node(projection).domain(),
        gguf_functions::DOMAIN
    );
    if let Some((count, coords, _)) = shape_tail {
        assert_eq!(
            session.graph().value(coords).shape(),
            [Dim::Static(2), Dim::Symbolic(count)]
        );
    }

    let before_runs = ledger.used(Tier::Device);
    assert!(before_runs > 0, "the Device owns the packed initializer");
    let mut lane = session.execution_lane();
    for (rows, expected_count) in [([0., 0.], 0), ([1., 0.], 2), ([1., -2.], 4)] {
        let x = Tensor::from_f32(&[2, 32], &rows.map(|value| [value; 32]).concat())?;
        let actual = lane.run(&[("x", &x)])?;
        let expected = reference.run(&[("x", &x)])?;
        if !unpinned {
            assert_eq!(actual[1].to_vec_i64(), [2, expected_count]);
        }
        assert_eq!(actual.len(), expected.len());
        for (device, cpu) in actual.iter().zip(&expected) {
            assert_eq!(device.shape, cpu.shape);
            assert_eq!(device.as_bytes(), cpu.as_bytes());
        }
    }
    drop(lane);
    wait_for_device_charge(&ledger, before_runs);
    drop(session);
    wait_for_device_charge(&ledger, 0);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_reports_lowered_relu_work() -> Result<(), Box<dyn std::error::Error>> {
    for (opset, dtype) in [
        (17, DataType::Float32),
        (29, DataType::Float32),
        (29, DataType::Float16),
        (29, DataType::BFloat16),
    ] {
        check_governed_cuda_relu_work(opset, dtype)?;
    }
    Ok(())
}

fn check_governed_cuda_relu_work(
    opset: u64,
    dtype: DataType,
) -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::LeaseLedger;

    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 64 << 20, 0, 0);
    let provider = governed_legacy_provider(ledger.clone(), PluginDeviceGeometry::Static)?;
    let mut source = Graph::new();
    source.set_opset_import("", opset);
    let [x, y] = ["x", "y"].map(|name| source.create_named_value(name, dtype, static_shape([4])));
    source.set_inputs(vec![x]);
    source.set_outputs(vec![y]);
    let node = source.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let offers = provider.strict_device_region_offers(&source, &resolver, None, &[])?;
    let [offer] = offers.as_slice() else {
        panic!("expected one closed CUDA region");
    };
    assert_eq!(offer.claim().node_ids, [node]);
    let [work] = offer.claim().lowered_work.as_deref().unwrap_or_else(|| {
        panic!("CUDA reports its lowered {dtype:?} ReLU at source opset {opset}")
    }) else {
        panic!("one ReLU executes one CUDA launch");
    };
    assert_eq!(work.bytes_moved, 8 * dtype.byte_size() as u64);
    assert_eq!(work.flops, Some(4));
    assert_eq!(work.compute_dtype, Some(DataType::Float32));
    assert_eq!(work.launch_count, 1);
    drop(offers);

    let mut other = source.clone();
    let result = other.create_named_value("absolute", dtype, static_shape([4]));
    other.set_outputs(vec![result]);
    other.insert_node(Node::new(NodeId(0), "Abs", vec![Some(y)], vec![result]));
    let offers = provider.strict_device_region_offers(&other, &resolver, None, &[])?;
    let [offer] = offers.as_slice() else {
        panic!("the mixed CUDA recipe must still be admitted");
    };
    assert_eq!(offer.claim().node_ids.len(), 2);
    assert!(offer.claim().lowered_work.is_none());
    assert_eq!(ledger.used(Tier::Device), 0);
    drop(offers);

    let mut session = InferenceSession::builder()
        .model_graph(source, weights)
        .execution_provider(provider)
        .build()?;
    assert_eq!(session.graph().opset_import(""), Some(opset));
    let bytes = |values: [f32; 4]| match dtype {
        DataType::Float32 => values.map(f32::to_le_bytes).concat(),
        DataType::Float16 => values
            .map(|v| half::f16::from_f32(v).to_le_bytes())
            .concat(),
        DataType::BFloat16 => values
            .map(|v| half::bf16::from_f32(v).to_le_bytes())
            .concat(),
        _ => unreachable!("only supported CUDA unary storage types"),
    };
    let input = Tensor::from_raw(dtype, vec![4], &bytes([-3., 1., 0., 4.]))?;
    let outputs = session.run(&[("x", &input)])?;
    assert_eq!(outputs[0].dtype, dtype);
    assert_eq!(outputs[0].as_bytes(), bytes([0., 1., 0., 4.]));
    drop(session);
    assert_eq!(ledger.used(Tier::Device), 0);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_whole_cover_keeps_default_capture() -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::EpId;
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::LeaseLedger;
    use nxrt_session::{ExecutionProviderOrder, PlacementControl};

    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                Default::default(),
            ))),
    );
    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 64 << 20, 0, 0);
    let cuda = Arc::new(
        governed_legacy_provider_with_host(
            ledger.clone(),
            PluginDeviceGeometry::Static,
            host.clone(),
        )?
        .with_mixed_device_placement(64 << 10)?,
    );
    let mut graph = relu_graph(2);
    graph.set_opset_import("", 29);
    let mut session = InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(ExecutionProviderOrder::new(cuda).then(host))
        .placement_control(PlacementControl::new())
        .build()?;
    let plan = session.heterogeneous_plan().unwrap();
    let [region] = plan.partitions.as_slice() else {
        panic!("one closed CUDA region should cover the full graph");
    };
    assert_eq!(region.ep, EpId(0));
    assert_eq!(region.device.device_type, DeviceType::Cuda);
    assert!(plan.transfers.is_empty());

    let (trace, events) = nxrt_tracer::TraceContext::in_memory();
    trace.set_enabled(true);
    let _span = trace.span("test.governed_whole_cuda_default_capture", "test");
    let mut lane = session.execution_lane();
    let phases = [
        "session.fixed_device_sequence_run",
        "session.fixed_device_sequence_prepare",
        "session.device_sequence_replay",
    ];
    for (index, values) in [[-1., 3.], [4., -2.], [7., -5.]].into_iter().enumerate() {
        let x = Tensor::from_f32(&[2], &values)?;
        assert_eq!(
            lane.run(&[("x", &x)])?[0].to_vec_f32(),
            values.map(|x| x.max(0.)),
        );
        assert_eq!(
            lane.captured_device_sequence_count(),
            usize::from(index > 0)
        );
        let recorded = events.events();
        let dispatch: Vec<_> = recorded
            .iter()
            .filter(|event| {
                phases.contains(&event.name.as_str()) || event.name == "session.device_sequence"
            })
            .collect();
        assert_eq!(dispatch.len(), index + 1);
        assert_eq!(dispatch[index].name, phases[index]);
        let args = dispatch[index].args.as_ref().unwrap();
        assert_eq!(args["calls"].as_u64(), Some(1));
        if index == 1 {
            assert_eq!(args["captured"].as_bool(), Some(true));
        }
    }
    assert!(ledger.used(Tier::Device) > 0);
    drop(lane);
    drop(session);
    assert_eq!(ledger.used(Tier::Device), 0);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_compares_costed_unary_region_with_host() -> Result<(), Box<dyn std::error::Error>>
{
    use nxrt_cost_model::{DeviceKey, DeviceProfile, MemoryBandwidth, TransferProfile};
    use nxrt_ep_api::EpId;
    use nxrt_ir::DeviceId;
    use nxrt_memory_api::{DeviceKey as MemoryDeviceKey, Tier};
    use nxrt_memory_governor::LeaseLedger;
    use nxrt_session::{
        EpHardwareProfile, ExecutionProviderOrder, PlacementControl, PlacementCostModel,
    };
    use std::time::Duration;

    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                Default::default(),
            ))),
    );
    let ledger = LeaseLedger::new_for_device(MemoryDeviceKey::device(0), 64 << 20, 0, 0);
    let cuda = governed_legacy_provider_with_host(
        ledger.clone(),
        PluginDeviceGeometry::Static,
        host.clone(),
    )?;
    let cuda = Arc::new(cuda.with_mixed_device_placement(64 << 10)?);
    let mut source = Graph::new();
    source.set_opset_import("", 29);
    let [x, clamped, y] = ["x", "clamped", "y"]
        .map(|name| source.create_named_value(name, DataType::Float32, static_shape([4])));
    source.set_inputs(vec![x]);
    source.set_outputs(vec![y]);
    source.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![clamped]));
    source.insert_node(Node::new(NodeId(0), "Sqrt", vec![Some(clamped)], vec![y]));
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let offers = cuda.strict_device_region_offers(&source, &resolver, None, &[])?;
    let [offer] = offers.as_slice() else {
        panic!("expected one closed CUDA unary region");
    };
    let work = offer
        .claim()
        .lowered_work
        .as_deref()
        .expect("both unary launches are known");
    assert_eq!(work.len(), 2);
    for dispatch in work {
        assert_eq!(dispatch.bytes_moved, 32);
        assert_eq!(dispatch.flops, Some(4));
        assert_eq!(dispatch.compute_dtype, Some(DataType::Float32));
        assert_eq!(dispatch.launch_count, 1);
    }
    assert_eq!(ledger.used(Tier::Device), 0);
    drop(offers);

    let input = Tensor::from_f32(&[4], &[-3., 0., 4., 9.])?;
    let host_key = DeviceKey::cpu();
    let cuda_key = DeviceKey::from(DeviceId::new(DeviceType::Cuda, 0));
    let mut model = PlacementCostModel::new();
    for (key, bandwidth) in [(host_key.clone(), 1.0e3), (cuda_key.clone(), 1.0e9)] {
        let mut profile = DeviceProfile::new("synthetic arbitration calibration");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, bandwidth)]);
        profile.compute_throughput.set(DataType::Float32, 1.0e9);
        profile.launch_overhead = Some(Duration::ZERO);
        model.set_hardware_profile(
            key,
            EpHardwareProfile::from_device_profile(profile)
                .with_dispatch_overhead(Duration::from_micros(1)),
        );
    }
    let link = TransferProfile {
        latency_base: Some(Duration::from_micros(1)),
        pageable_bandwidth: Some(1.0e9),
        ..Default::default()
    };
    model.set_transfer_profile(cuda_key.clone(), host_key.clone(), link.clone());
    let incomplete = model.clone();
    model.set_transfer_profile(host_key, cuda_key, link);
    for (calibration, on_device) in [
        (None, false),
        (Some(incomplete), false),
        (Some(model), true),
    ] {
        let comparison_requested = calibration.is_some();
        let mut builder = InferenceSession::builder()
            .model_graph(source.clone(), weights.clone())
            .execution_providers(ExecutionProviderOrder::new(host.clone()).then(cuda.clone()))
            .placement_control(PlacementControl::new());
        if let Some(model) = calibration {
            builder = builder.placement_cost_model(model);
        }
        let mut session = builder.build()?;
        let placement = session.placement_plan().unwrap();
        let plan = session.heterogeneous_plan().unwrap();
        assert!(!plan.partitions.is_empty());
        let expected_device = if on_device {
            DeviceId::new(DeviceType::Cuda, 0)
        } else {
            DeviceId::cpu()
        };
        assert!(
            plan.partitions
                .iter()
                .all(|region| region.ep == EpId(u32::from(on_device))
                    && region.device == expected_device)
        );
        assert!(plan.transfers.is_empty());
        assert_eq!(placement.selected_by_region_cost, on_device);
        assert_eq!(
            placement.public_device_copies.len(),
            if on_device { 2 } else { 0 }
        );
        if !on_device {
            assert_eq!(ledger.used(Tier::Device), 0);
        }
        if comparison_requested {
            assert!(placement.total_estimated_time.is_some());
        }
        assert_eq!(
            session.run(&[("x", &input)])?[0].to_vec_f32(),
            [0., 0., 2., 3.]
        );
        drop(session);
        assert_eq!(ledger.used(Tier::Device), 0);
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_plugin_lowers_legacy_region_privately() -> Result<(), Box<dyn std::error::Error>> {
    check_governed_cuda_legacy_region(false, false)
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_plugin_binds_source_weights_and_private_literals()
-> Result<(), Box<dyn std::error::Error>> {
    check_governed_cuda_legacy_region(true, false)
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_plugin_reuses_lowered_region_at_two_extents()
-> Result<(), Box<dyn std::error::Error>> {
    check_governed_cuda_legacy_region(true, true)
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_plugin_lowers_legacy_reduce_mean() -> Result<(), Box<dyn std::error::Error>> {
    let mut source = Graph::new();
    source.set_opset_import("", 13);
    let x = source.create_named_value("x", DataType::Float32, static_shape([2, 3]));
    let mean = source.create_value(DataType::Float32, static_shape([2]));
    let y = source.create_named_value("y", DataType::Float32, static_shape([2]));
    let mut reduce = Node::new(NodeId(0), "ReduceMean", vec![Some(x)], vec![mean]);
    reduce
        .attributes
        .insert("axes".into(), nxrt_ir::Attribute::Ints(vec![1]));
    reduce
        .attributes
        .insert("keepdims".into(), nxrt_ir::Attribute::Int(0));
    source.insert_node(reduce);
    source.insert_node(Node::new(NodeId(0), "Relu", vec![Some(mean)], vec![y]));
    source.add_input(x);
    source.add_output(y);
    let input = Tensor::from_f32(&[2, 3], &[-6., -2., 2., 1., 2., 6.])?;
    check_governed_cuda_region_against_cpu(source, input, 0.0).map(|_| ())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_plugin_lowers_legacy_non_last_axis_softmax()
-> Result<(), Box<dyn std::error::Error>> {
    let mut source = Graph::new();
    source.set_opset_import("", 11);
    let x = source.create_named_value("x", DataType::Float32, static_shape([2, 2, 2]));
    let y = source.create_named_value("y", DataType::Float32, static_shape([2, 2, 2]));
    let mut softmax = Node::new(NodeId(0), "Softmax", vec![Some(x)], vec![y]);
    softmax
        .attributes
        .insert("axis".into(), nxrt_ir::Attribute::Int(1));
    source.insert_node(softmax);
    source.add_input(x);
    source.add_output(y);
    let input = Tensor::from_f32(&[2, 2, 2], &[0., 1., 2., 3., 3., 0., -200., 1.])?;
    let actual = check_governed_cuda_region_against_cpu(source, input, 1.0e-6)?;
    // Softmax-11 normalizes all four trailing elements together, not just
    // the two elements along axis 1. Check independently of conversion.
    for (actual, expected) in
        actual[..4]
            .iter()
            .zip([0.032058604, 0.08714432, 0.23688282, 0.6439143])
    {
        assert!(
            (actual - expected).abs() <= 1.0e-6,
            "legacy first row: {actual} != {expected}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_plugin_offers_unsqueeze_with_owned_axes() -> Result<(), Box<dyn std::error::Error>>
{
    let mut source = Graph::new();
    source.set_opset_import("", 29);
    let x = source.create_named_value("x", DataType::Float32, static_shape([2, 3]));
    let axes = source.create_named_value("axes", DataType::Int64, static_shape([1]));
    let y = source.create_named_value("y", DataType::Float32, static_shape([2, 1, 3]));
    source.set_initializer(
        axes,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![1],
            1_i64.to_le_bytes().to_vec(),
        ))),
    );
    source.add_input(x);
    source.add_output(y);
    source.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(x), Some(axes)],
        vec![y],
    ));
    let input = Tensor::from_f32(&[2, 3], &[-2., 0., 4., 1., 0., 5.])?;
    check_governed_cuda_region_against_cpu(source, input, 0.0).map(|_| ())
}

fn check_governed_cuda_region_against_cpu(
    source: Graph,
    input: Tensor,
    tolerance: f32,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::{PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::LeaseLedger;

    let opset = source.opset_import("");
    let ports = source.inputs().to_vec();
    let output_shape = source.value(source.outputs()[0]).shape().to_vec();
    let mut cpu = InferenceSession::from_graph(source.clone())?;
    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 64 << 20, 0, 0);
    let session =
        governed_legacy_session(source.clone(), ledger.clone(), PluginDeviceGeometry::Static)?;
    assert!(session.execution_provider_fallback_report().is_none());
    assert_eq!(session.graph().opset_import(""), opset);
    assert_eq!(session.graph().inputs(), ports);
    assert_eq!(
        session.graph().value(session.graph().outputs()[0]).shape(),
        output_shape
    );
    assert_whole_cuda(&session);
    assert!(ledger.used(Tier::Device) > 0, "shape operands are governed");
    let invocation = session
        .resident_program()?
        .prepare(&[PluginOutputDisposition::Host])?;
    let resident = invocation.upload_input(0, input.as_bytes(), None)?;
    let output = invocation.run(vec![PluginDeviceInput::Resident(&resident)], None)?;
    let [PluginDeviceOutput::Host(bytes)] = output.as_slice() else {
        panic!("expected a single requested host result");
    };
    let expected = cpu.run(&[("x", &input)])?.remove(0);
    let actual = Tensor::from_raw(DataType::Float32, expected.shape.clone(), bytes)?.to_vec_f32();
    for (actual, expected) in actual.iter().zip(expected.to_vec_f32()) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} != {expected} within {tolerance}"
        );
    }
    drop(resident);
    drop(invocation);
    drop(session);
    wait_for_device_charge(&ledger, 0);
    check_governed_cuda_mixed_offer(source, &input, &expected, tolerance, ledger)?;
    Ok(actual)
}

fn check_governed_cuda_mixed_offer(
    mut source: Graph,
    input: &Tensor,
    expected: &Tensor,
    tolerance: f32,
    ledger: Arc<nxrt_memory_governor::LeaseLedger>,
) -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::{OrtGraphView, StrictDeviceProbe};
    use nxrt_ir::Dim;
    use nxrt_memory_api::Tier;

    let original = source.topological_order()?;
    let public = source.outputs()[0];
    let rank = source.value(public).shape().len();
    let count = source.intern_symbol("count");
    let coordinates = source.create_value(
        DataType::Int64,
        vec![Dim::Static(rank), Dim::Symbolic(count)],
    );
    let shape = source.create_named_value("coordinate_shape", DataType::Int64, static_shape([2]));
    let nonzero = source.insert_node(Node::new(
        NodeId(0),
        "NonZero",
        vec![Some(public)],
        vec![coordinates],
    ));
    let shape_node = source.insert_node(Node::new(
        NodeId(0),
        "Shape",
        vec![Some(coordinates)],
        vec![shape],
    ));
    source.set_outputs(vec![public, shape]);

    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let limits = nxrt_loader::OnnxLoadLimits::default();
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            ))),
    );
    let device = governed_legacy_provider_with_host(
        ledger.clone(),
        PluginDeviceGeometry::Static,
        host.clone(),
    )?;
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let proposals = StrictDeviceProbe::source_candidates(
        &source,
        Some(&resolver),
        device.library()?,
        device.spec().registration(),
        None,
        None,
    )?;
    let cache = nxrt_ir::GraphViewCache::build(&source)?;
    let view = nxrt_ir::GraphView::new(&source, &cache);
    let ports = OrtGraphView::new(&view);
    for node in &original {
        let offer = proposals
            .iter()
            .find(|claim| claim.node_ids.contains(node))
            .unwrap_or_else(|| panic!("provider discovery omitted {}", source.node(*node).op_type));
        assert!(ports.classify_boundary(&offer.clone().into()).is_exact());
    }
    assert!(
        !proposals
            .iter()
            .any(|claim| claim.node_ids.contains(&nonzero))
    );
    assert_eq!(ledger.used(Tier::Device), 0);

    // SAFETY: the hardware runner supplied the first-party plugin certified by the caller.
    let mut session = unsafe {
        InferenceSession::try_from_device_regions(
            &source,
            &weights,
            host,
            device,
            64 << 10,
            &limits,
        )
    }?
    .expect("the converted source has a fixed cut before the Host tail");
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(session.graph().opset_import(""), source.opset_import(""));
    assert_eq!(session.graph().outputs(), source.outputs());
    let [cuda, host_tail] = plan.partitions.as_slice() else {
        panic!("one CUDA region feeds one Native CPU region");
    };
    assert_eq!(cuda.device.device_type, DeviceType::Cuda);
    assert_eq!(cuda.nodes, original);
    assert_eq!(cuda.outputs, [public]);
    assert_eq!(host_tail.device.device_type, DeviceType::Cpu);
    assert_eq!(host_tail.nodes, [nonzero, shape_node]);
    let [edge] = plan.transfers.as_slice() else {
        panic!("only the fixed Device output crosses to the Host tail");
    };
    assert_eq!(edge.value, public);
    assert_eq!((edge.from_ep, edge.to_ep), (cuda.ep, host_tail.ep));
    assert!(
        ledger.used(Tier::Device) > 0,
        "private CUDA operands must be governed"
    );
    let outputs = session.run(&[("x", input)])?;
    let expected = expected.to_vec_f32();
    let actual = outputs[0].to_vec_f32();
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(&expected) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} != {expected} within {tolerance}"
        );
    }
    let count = actual.iter().filter(|&&value| value != 0.0).count();
    assert_eq!(
        count,
        expected.iter().filter(|&&value| value != 0.0).count()
    );
    assert_eq!(outputs[1].to_vec_i64(), [rank as i64, count as i64]);
    drop(session);
    wait_for_device_charge(&ledger, 0);
    Ok(())
}

fn governed_legacy_session(
    source: Graph,
    ledger: Arc<nxrt_memory_governor::LeaseLedger>,
    geometry: PluginDeviceGeometry,
) -> SessionResult {
    Ok(InferenceSession::builder()
        .model_graph(source, Default::default())
        .execution_provider(governed_legacy_provider(ledger, geometry)?)
        .build()?)
}

fn governed_legacy_provider(
    ledger: Arc<nxrt_memory_governor::LeaseLedger>,
    geometry: PluginDeviceGeometry,
) -> Result<Arc<PluginExecutionProvider>, Box<dyn std::error::Error>> {
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    governed_legacy_provider_with_host(ledger, geometry, cpu)
}

fn governed_legacy_provider_with_host(
    ledger: Arc<nxrt_memory_governor::LeaseLedger>,
    geometry: PluginDeviceGeometry,
    cpu: Arc<CpuExecutionProvider>,
) -> Result<Arc<PluginExecutionProvider>, Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::GovernedDeviceMemory;
    use nxrt_memory_governor::LedgerGovernor;

    // SAFETY: the hardware runner supplies a trusted, ABI-matched Device plugin.
    let spec = unsafe {
        StrictDevicePluginSpec::new_configured(
            cuda_plugin_path()?,
            None,
            "cuda_ep",
            DeviceType::Cuda,
            Default::default(),
            GovernedDeviceMemory::new(0, Arc::new(LedgerGovernor::new(ledger)))?,
            geometry,
        )
    }?;
    Ok(Arc::new(PluginExecutionProvider::new(spec, cpu)?))
}

fn check_governed_cuda_legacy_region(
    with_weights: bool,
    symbolic: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::{PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::LeaseLedger;
    use std::collections::HashMap;

    let mut source = Graph::new();
    source.set_opset_import("", 11);
    let rows = symbolic.then(|| source.intern_symbol("rows"));
    let mut input_shape = static_shape([2]);
    if let Some(rows) = rows {
        input_shape.insert(0, nxrt_ir::Dim::Symbolic(rows));
    }
    let mut output_shape = input_shape.clone();
    output_shape.insert(0, nxrt_ir::Dim::Static(1));
    let x = source.create_named_value("x", DataType::Float32, input_shape);
    let expanded = source.create_named_value("expanded", DataType::Float32, output_shape.clone());
    let y = source.create_named_value("y", DataType::Float32, output_shape.clone());
    source.add_input(x);
    source.add_output(y);
    let mut unsqueeze = Node::new(NodeId(0), "Unsqueeze", vec![Some(x)], vec![expanded]);
    unsqueeze
        .attributes
        .insert("axes".into(), nxrt_ir::Attribute::Ints(vec![0]));
    source.insert_node(unsqueeze);
    let activated = if with_weights {
        let activated = source.create_value(DataType::Float32, output_shape.clone());
        let bias = source.create_named_value("bias", DataType::Float32, static_shape([2]));
        let scale = source.create_named_value("scale", DataType::Float32, static_shape([2]));
        for (id, values) in [(bias, [1_f32, -1.]), (scale, [2_f32, 3.])] {
            source.set_initializer(
                id,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float32,
                    vec![2],
                    values.map(f32::to_le_bytes).concat(),
                ))),
            );
        }
        let scaled = source.create_value(DataType::Float32, output_shape);
        source.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(activated), Some(scale)],
            vec![scaled],
        ));
        source.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(scaled), Some(bias)],
            vec![y],
        ));
        activated
    } else {
        y
    };
    source.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(expanded)],
        vec![activated],
    ));

    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 64 << 20, 0, 0);
    let provider = governed_legacy_provider(
        ledger.clone(),
        if symbolic {
            PluginDeviceGeometry::Symbolic
        } else {
            PluginDeviceGeometry::Static
        },
    )?;
    let mut mixed = source.clone();
    let terminal = mixed.create_named_value(
        "terminal",
        DataType::Float32,
        mixed.value(y).shape().to_vec(),
    );
    let retained = [mixed.insert_node(Node::new(NodeId(0), "Neg", vec![Some(y)], vec![terminal]))];
    mixed.set_outputs(vec![terminal]);
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let offers = provider.strict_device_region_offers(&mixed, &resolver, None, &[&retained])?;
    let Ok([offer]) = <[_; 1]>::try_from(offers) else {
        panic!("the remaining region must be offered as one closed CUDA claim");
    };
    let claim = offer.claim();
    assert_eq!(claim.node_ids.len(), source.num_nodes());
    assert!(
        claim
            .node_ids
            .iter()
            .all(|id| source.try_node(*id).is_some())
    );
    assert_eq!(offer.runtime_inputs(), [x]);
    assert_eq!(claim.input_values[0], x);
    assert_eq!(claim.input_values.len(), 1 + source.initializers().len());
    assert!(
        source
            .initializers()
            .keys()
            .all(|id| claim.input_values.contains(id))
    );
    assert_eq!(claim.output_values, [y]);
    assert_eq!(
        ledger.used(Tier::Device),
        0,
        "discovery must not upload private literals or weights"
    );
    let kernel = offer.compile()?;
    assert_eq!(mixed.opset_import(""), Some(11));
    assert_eq!(kernel.registered_device_ordinal(), Some(0));
    drop(mixed);
    drop(source);
    drop(weights);
    drop(provider);
    assert!(
        ledger.used(Tier::Device) > 0,
        "converted axes are funded on device"
    );

    let invocation = kernel.prepare_device_invocation(&[PluginOutputDisposition::Host])?;
    let bound = kernel.prepare_device_invocation(&[PluginOutputDisposition::Resident])?;
    let stream = bound.open_device_stream()?;
    let cases: [(&[f32], &[f32]); 2] = if symbolic {
        [
            (&[-3., 2.], &[1., 5.]),
            (&[4., -1., 2., 3.], &[9., -1., 5., 8.]),
        ]
    } else if with_weights {
        [(&[-3., 2.], &[1., 5.]), (&[4., -1.], &[9., -1.])]
    } else {
        [(&[-3., 2.], &[0., 2.]), (&[4., -1.], &[4., 0.])]
    };
    if symbolic {
        let Err(error) = invocation.upload_input(0, &[0; 8], Some(&HashMap::new())) else {
            panic!("a symbolic invocation must reject missing extents");
        };
        assert!(error.to_string().contains("unresolved symbol"), "{error}");
    }
    for (input, expected) in cases {
        let extents = rows.map(|symbol| HashMap::from([(symbol, input.len() / 2)]));
        let input: Vec<_> = input.iter().copied().flat_map(f32::to_ne_bytes).collect();
        let resident = invocation.upload_input(0, &input, extents.as_ref())?;
        let outputs = invocation.run(
            vec![PluginDeviceInput::Resident(&resident)],
            extents.as_ref(),
        )?;
        let [PluginDeviceOutput::Host(bytes)] = outputs.as_slice() else {
            panic!("expected one explicitly read-back output");
        };
        assert_eq!(
            bytes,
            &expected
                .iter()
                .copied()
                .flat_map(f32::to_ne_bytes)
                .collect::<Vec<_>>()
        );
        let resolved = bound.resolve_resident(extents.as_ref())?;
        if with_weights {
            let mut undersized = resolved.prepare_dispatch(
                &stream,
                [Ok(&resident)],
                &mut vec![stream.allocate(bytes.len())?],
                &mut vec![stream.allocate(1)?],
            )?;
            let Err(error) = undersized.enqueue()?.finish() else {
                panic!("an undersized caller scratch loan must not fall back to allocation");
            };
            assert!(
                error.to_string().contains("1 bytes of caller backing"),
                "{error}"
            );
        }
        let output = stream.allocate(bytes.len())?;
        let mut scratch = (0..4)
            .map(|_| stream.allocate(256))
            .collect::<Result<Vec<_>, _>>()?;
        let pending = resolved
            .prepare_dispatch(&stream, [Ok(&resident)], &mut vec![output], &mut scratch)?
            .enqueue()?;
        let outputs = pending.finish()?;
        assert_eq!(&stream.readback(&outputs[0])?, bytes);
    }
    drop(stream);
    drop(bound);
    drop(invocation);
    drop(kernel);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while ledger.used(Tier::Device) != 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        ledger.used(Tier::Device),
        0,
        "private device storage must retire"
    );
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_plugin_denies_then_runs_with_host_funding()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::GovernedDeviceMemory;
    use nxrt_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
    use nxrt_memory_governor::{
        HolderId, LeaseAccounting, LeaseLedger, MemoryAuthorityId, MemoryGovernor, MemoryLease,
    };
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Debug)]
    struct Observed {
        ledger: Arc<LeaseLedger>,
        largest_claim: AtomicU64,
    }
    impl LeaseAccounting for Observed {
        fn try_claim(&self, tier: Tier, bytes: u64, role: MemoryRole) -> Result<(), MemoryError> {
            LeaseAccounting::try_claim(self.ledger.as_ref(), tier, bytes, role)?;
            self.largest_claim.fetch_max(bytes, Ordering::Relaxed);
            Ok(())
        }

        fn release(&self, tier: Tier, bytes: u64) {
            LeaseAccounting::release(self.ledger.as_ref(), tier, bytes);
        }
    }
    struct Governor(Arc<Observed>);
    impl MemoryGovernor for Governor {
        fn authority_id(&self, _: Tier) -> MemoryAuthorityId {
            LeaseAccounting::authority_id(self.0.ledger.as_ref()).unwrap()
        }

        fn reserve(
            &self,
            tier: Tier,
            bytes: u64,
            role: MemoryRole,
            holder: HolderId,
        ) -> Result<MemoryLease, MemoryError> {
            self.0.try_claim(tier, bytes, role)?;
            Ok(MemoryLease::new(tier, bytes, role, holder, self.0.clone()))
        }

        fn available(&self, tier: Tier) -> u64 {
            self.0.ledger.available(tier)
        }

        fn used(&self, tier: Tier) -> u64 {
            self.0.ledger.used(tier)
        }
    }

    let path = cuda_plugin_path()?;
    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 0, 0, 0);
    let observed = Arc::new(Observed {
        ledger: ledger.clone(),
        largest_claim: AtomicU64::new(0),
    });
    let memory = GovernedDeviceMemory::new(0, Arc::new(Governor(observed.clone())))?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let build = |graph| -> Result<InferenceSession, Box<dyn std::error::Error>> {
        // SAFETY: the runner supplies a trusted image with synchronous readback.
        let spec = unsafe {
            StrictDevicePluginSpec::new(
                path.clone(),
                None,
                "cuda_ep",
                DeviceType::Cuda,
                Default::default(),
                PluginDeviceFactory::Governed(memory.clone()),
                PluginDeviceGeometry::Static,
            )
        }?;
        let plugin = PluginExecutionProvider::new(spec, cpu.clone())?;
        Ok(InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(plugin))
            .cpu_fallback_provider(cpu.clone())
            .build()?)
    };

    let input = Tensor::from_f32(&[4], &[-3., 2., -1., 5.])?;
    {
        let mut denied = build(relu_graph(4))?;
        let error = denied
            .run(&[("x", &input)])
            .expect_err("zero budget must deny staging");
        assert!(
            format!("{error:#}").contains("allocator rejected"),
            "{error:#}"
        );
        assert_eq!(ledger.used(Tier::Device), 0);
        assert_eq!(observed.largest_claim.load(Ordering::Relaxed), 0);
    }
    ledger.set_limit(Tier::Device, 64 << 20);
    let mut funded = build(relu_graph(4))?;
    assert_whole_cuda(&funded);
    assert_eq!(observed.largest_claim.load(Ordering::Relaxed), 0);
    let outputs = funded.run(&[("x", &input)])?;
    assert_eq!(outputs[0].to_vec_f32(), [0., 2., 0., 5.]);
    assert!(observed.largest_claim.load(Ordering::Relaxed) >= 16);
    drop(outputs);
    drop(funded);

    let add_graph = || {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
        let bias = graph.create_named_value("bias", DataType::Float32, static_shape([1]));
        let next_bias = graph.create_named_value("next_bias", DataType::Float32, static_shape([1]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
        let z = graph.create_named_value("z", DataType::Float32, static_shape([4]));
        graph.add_input(x);
        graph.add_output(z);
        graph.set_initializer(
            bias,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                1_f32.to_le_bytes().to_vec(),
            ))),
        );
        graph.set_initializer(
            next_bias,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                3_f32.to_le_bytes().to_vec(),
            ))),
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(x), Some(bias)],
            vec![y],
        ));
        graph.insert_node(Node::new(
            NodeId(1),
            "Add",
            vec![Some(y), Some(next_bias)],
            vec![z],
        ));
        graph
    };
    ledger.set_limit(Tier::Device, 0);
    let Err(error) = build(add_graph()) else {
        panic!("an unfunded initializer must fail during Compile, before any Run");
    };
    assert!(
        format!("{error:#}").contains("governed initializer"),
        "{error:#}"
    );

    ledger.set_limit(Tier::Device, 64 << 20);
    let mut funded = build(add_graph())?;
    assert!(
        ledger.used(Tier::Device) >= 4,
        "Compile must fund the initializer before Run"
    );
    assert_whole_cuda(&funded);
    for _ in 0..2 {
        let outputs = funded.run(&[("x", &input)])?;
        assert_eq!(outputs[0].to_vec_f32(), [1., 6., 3., 9.]);
    }
    drop(funded);
    // CUDA retires sealed allocations on its release worker, even after the
    // last session owner drops.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let remaining = ledger.used(Tier::Device);
        if remaining == 0 {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{remaining} Device bytes remain funded after waiting for CUDA retirement"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    Ok(())
}
#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn trusted_cuda_plugin_reuses_resident_input() -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::{
        PluginDeviceInput, PluginDeviceOutput, PluginExecutionPlan, PluginLibrary,
        PluginOutputDisposition,
    };

    let path = cuda_plugin_path()?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    // SAFETY: the runner supplies a trusted image whose CUDA work completes
    // on the invocation stream before Flush returns.
    let library = unsafe {
        let spec = StrictDevicePluginSpec::new(
            path,
            None,
            "cuda_ep",
            DeviceType::Cuda,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Static,
        )?;
        PluginLibrary::open_native(spec.spec())?
    };
    let (_, kernel) = PluginExecutionPlan::compile_tensor_body(
        &relu_graph(4),
        None,
        &library,
        None,
        "cuda:0",
        cpu,
    )?;
    let seed = [-3_f32, 2., -1., 5.].map(f32::to_ne_bytes).concat();
    let invocation = kernel.prepare_device_invocation(&[PluginOutputDisposition::Resident])?;
    let run = |input| {
        let mut outputs = invocation.run(vec![input], None)?;
        assert_eq!(outputs.len(), 1);
        let Some(PluginDeviceOutput::Resident(output)) = outputs.pop() else {
            panic!("expected a resident output");
        };
        Ok::<_, nxrt_ep_api::EpError>(output)
    };
    let resident = run(PluginDeviceInput::Host(&seed))?;
    let first = run(PluginDeviceInput::Resident(&resident))?;
    let second = run(PluginDeviceInput::Resident(&resident))?;
    // Both independently produced outputs can also serve as resident inputs.
    for output in [&first, &second] {
        run(PluginDeviceInput::Resident(output))?;
    }
    Ok(())
}

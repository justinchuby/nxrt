use super::*;
use nxrt_ir::{NodeId, ValueId};

fn fixture() -> (Node, Vec<Vec<usize>>) {
    let mut op = Node::new(
        NodeId(0),
        "BlockQuantizedSwiGLU",
        (0..4).map(|i| Some(ValueId(i))).collect(),
        vec![ValueId(4)],
    )
    .with_domain(nxrt_ir::RUNTIME_DOMAIN);
    for (key, value) in [("K", 512), ("N_ff", 1024), ("N", 512)] {
        op.attributes.insert(key.into(), Attribute::Int(value));
    }
    op.attributes.insert(
        "formats".into(),
        Attribute::Strings(vec![b"gguf:q4_0".to_vec(); 3]),
    );
    (
        op,
        vec![
            vec![1, 128, 512],
            vec![1024, 16, 18],
            vec![1024, 16, 18],
            vec![512, 32, 18],
        ],
    )
}

fn run_shared_swiglu(blockwise: bool, pair: bool, pipeline: bool) -> Result<()> {
    // Identity matrices in Q4_0. The expected activation at every element
    // is x * SiLU(x), independent of the preceding request's padding.
    const K: usize = 64;
    let mut bytes = vec![0x88u8; K * 2 * 18];
    for (i, block) in bytes.chunks_exact_mut(18).enumerate() {
        block[..2].copy_from_slice(&f16::ONE.to_le_bytes());
        let col = i / 2;
        if col / 32 == i % 2 {
            block[2 + col % 16] += if col % 32 < 16 { 1 } else { 16 };
        }
    }
    let bank = nxrt_ir::TensorBytes::from(bytes);
    let candidate = SharedProgram {
        exact_prefill: None,
        banks: vec![bank.clone(); 3].into(),
        surfaces: None,
        compiled: Arc::default(),
        programs: Default::default(),
        pairing: pair.then(|| Pairing {
            active: Arc::default(),
            wait: std::time::Duration::ZERO,
        }),
        tile: 128,
        blockwise,
        decode: !pipeline,
    };
    let counters = Arc::<Counters>::default();
    let region_for = |rows| Region {
        rows,
        k: K,
        n: K,
        op: Operation::SwiGlu {
            hidden: K,
            formats: [Format::Q4_0; 3],
        },
    };
    let lengths = [32, 1, 33, 65, 31, 34, 1, 128, 129, 182, 257];
    let shared = if pipeline {
        use std::num::NonZeroUsize;
        let first = region_for(lengths[0]);
        let key = BankKey::new(&first, &candidate.banks);
        let profile = Profile {
            min_rows: NonZeroUsize::new(2).unwrap(),
            ..profile()
        };
        let offer = RegionEstimate {
            node: nxrt_ir::NodeId(0),
            weight_bytes: NonZeroUsize::new(first.parameters() * 2).unwrap(),
            prefill_saved_us: 2.,
            decode_saved_us: 0.,
            pipeline_saved_us: 1.,
        };
        let admission = Admission::default();
        admission.commit([&offer])?;
        let slot = admission
            .bind(offer.node, offer.weight_bytes.get(), &key)?
            .unwrap();
        let pool = ProgramPool::with_prefill_pipelines(NonZeroUsize::MIN);
        pool.bind(
            offer.node,
            &key,
            candidate,
            slot.pool_mode(profile, &first, &counters)?,
        )?
    } else {
        Arc::new(candidate)
    };
    assert!(counters.timings().is_none());
    assert!(counters.pipeline_timing().is_none());
    counters.enable_timing();
    for rows in lengths {
        let region = region_for(rows);
        let mut projection = Projection {
            region_staging: None,
            layouts: Default::default(),
            boundary: Boundary::Plain,
            post: None,
            region,
            shared: shared.clone(),
            immutable: true,
            counters: counters.clone(),
        };
        let data: Vec<_> = (0..rows * K)
            .map(|i| ((i + rows) % 65) as f32 / 8. - 4.)
            .collect();
        let shape = [rows, K];
        let strides = [K as i64, 1];
        let x = TensorView::new(
            ep::DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let w = TensorView::new(
            ep::DevicePtr(bank.as_ptr().cast()),
            DataType::Uint8,
            &[K, 2, 18],
            &[36, 18, 1],
            DeviceId::cpu(),
        );
        let mut out = vec![f32::NAN; rows * K + 2];
        let y = TensorMut::new(
            ep::DevicePtrMut(out.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
        .with_byte_offset(4);
        projection.execute(&[x, w, w, w], &mut [y])?;
        let mut fused = vec![f32::NAN; rows * K + 2];
        let y = TensorMut::new(
            ep::DevicePtrMut(fused.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
        .with_byte_offset(4);
        projection.boundary = Boundary::Residual;
        assert!(!projection.can_run_in_place(0));
        projection.execute(&[x, w, w, w, x], &mut [y])?;
        assert!(fused[0].is_nan() && fused[rows * K + 1].is_nan());
        for ((v, a), b) in data.iter().zip(&out[1..]).zip(&fused[1..]) {
            assert_eq!(v + a, *b);
        }
        assert!(out[0].is_nan() && out[rows * K + 1].is_nan());
        for (value, result) in data.iter().zip(&out[1..]) {
            let expected = value * value / (1. + (-value).exp());
            assert!(
                (expected - result).abs() < 0.015 * (1. + expected),
                "{rows} rows: x={value} expected {expected}, got {result}"
            );
        }
    }
    let guard = shared.programs.lock(false).unwrap();
    let programs = guard.value.as_ref().unwrap();
    let stats = counters.pipeline_timing().unwrap();
    assert_eq!(stats.pairs, counters.pipeline_pairs() as u64);
    assert!(stats.overlap_ns <= stats.producer_ns.min(stats.consumer_ns));
    if pipeline {
        assert!(stats.producer_ns > 0 && stats.consumer_ns > 0);
        assert_eq!(programs.len(), 4);
        assert_eq!(counters.pipeline_pairs(), 8);
        let full = &programs[0];
        let Path::Pipeline(pipe) = &full.path else {
            panic!("expected a pipelined SwiGLU bank");
        };
        assert_eq!(
            counters.surface_bytes().0,
            full.input.allocation_size()
                + full.outputs[0].allocation_size()
                + 2 * pipe.buffer(0).allocation_size(),
            "narrow procedures must reuse both FP16 handoffs and F32 boundaries"
        );
        let padded: usize = lengths
            .into_iter()
            .map(|rows| executed_rows(rows, 128, false) - rows)
            .sum();
        assert_eq!(counters.padding_rows(), 2 * padded);
        assert_eq!(counters.snapshot(), (2, 60, 1786));
        assert_eq!(counters.staged_bytes(), 893 * K * (8 + 4));
        return Ok(());
    }
    assert_eq!(programs.len(), 5 + usize::from(pair));
    if pair {
        // Row zero is prepared and consumed through the solo view even
        // when the other owner dispatches both rows through the wider view.
        let solo = decode_program(&guard.value, 1)?;
        let both = decode_program(&guard.value, 2)?;
        solo.input.as_f32_slice_mut().map_err(error)?.fill(1.);
        both.input.as_f32_slice_mut().map_err(error)?[K..].fill(-2.);
        both.procedure
            .executable
            .run(&[&both.input], Some(&[&both.outputs[0]]), None)
            .map_err(error)?;
        for (view, offset, x) in [(solo, 0, 1f32), (both, K, -2f32)] {
            let expected = x * x / (1. + (-x).exp());
            let result = view.outputs[0].as_f32_slice().map_err(error)?;
            assert!(
                result[offset..offset + K]
                    .iter()
                    .all(|v| (v - expected).abs() < 0.015)
            );
        }
    }
    for p in programs {
        assert_eq!(p.input.base_address(), programs[0].input.base_address());
        assert_eq!(
            p.outputs[0].base_address(),
            programs[0].outputs[0].base_address()
        );
        assert_ne!(p.input.base_address(), p.outputs[0].base_address());
    }
    assert_eq!(counters.snapshot(), (1, 30, 1786));
    assert_eq!(counters.staged_bytes(), 893 * K * (8 + 4));
    let [prefill, decode] = counters.timings().unwrap();
    assert_eq!((prefill[0], decode[0]), (26, 4));
    assert!(prefill[2] > 0 && decode[2] > 0);
    Ok(())
}

fn check_linear_rows<const K: usize, const N: usize>(format: Format, tile: usize) -> Result<()> {
    check_linear_bank::<K, N>(format, tile, None, false)
}

fn check_linear_bank<const K: usize, const N: usize>(
    format: Format,
    tile: usize,
    exact_prefill: Option<ExactPrefill>,
    biased: bool,
) -> Result<()> {
    // Select N consecutive values from the second half of each input row.
    let (block, size) = format.block();
    let stride = K / block * size;
    let mut bytes = vec![if format == Format::Q4_0 { 0x88 } else { 0 }; N * stride];
    for (i, row) in bytes.chunks_exact_mut(stride).enumerate() {
        let col = K / 2 + i;
        let start = col / block * size;
        let selected = &mut row[start..start + size];
        selected[..2].copy_from_slice(&f16::ONE.to_le_bytes());
        if format == Format::Q4_0 {
            selected[2 + col % 16] += if col % 32 < 16 { 1 } else { 16 };
        } else {
            selected[2 + col % 32] = 1;
        }
    }
    // Reverse the weight rows so stale output from another bank is observable.
    let reverse: Vec<_> = bytes
        .chunks_exact(stride)
        .rev()
        .flatten()
        .copied()
        .collect();
    let banks = [
        nxrt_ir::TensorBytes::from(bytes),
        nxrt_ir::TensorBytes::from(reverse),
    ];
    for blockwise in [false, true] {
        if blockwise && format != Format::Q4_0 {
            continue;
        }
        let surfaces = Arc::default();
        let programs = banks.each_ref().map(|bank| {
            Arc::new(SharedProgram {
                exact_prefill,
                banks: Arc::new([bank.clone()]),
                surfaces: Some(Arc::clone(&surfaces)),
                compiled: Arc::default(),
                programs: Default::default(),
                pairing: None,
                tile,
                blockwise,
                decode: false,
            })
        });
        let counters = Arc::<Counters>::default();
        let lengths = if exact_prefill.is_some() {
            [433, 379, 307, 84, 84, 307, 379, 433]
        } else {
            [tile + 1, 32, 65, 144, 247, 471, 671, 672]
        };
        for (index, rows) in lengths.into_iter().enumerate() {
            let bank = &banks[index % 2];
            let shared = &programs[index % 2];
            let mut kernel = Projection {
                region_staging: None,
                layouts: Default::default(),
                boundary: Boundary::Plain,
                post: None,
                region: Region {
                    rows,
                    k: K,
                    n: N,
                    op: if biased {
                        Operation::Multi(multi::Group::biased(format, N))
                    } else {
                        Operation::Linear(format)
                    },
                },
                shared: shared.clone(),
                immutable: false,
                counters: counters.clone(),
            };
            let data: Vec<_> = (0..rows * K)
                .map(|i| ((i + rows) % 127) as f32 / 16. - 4.)
                .collect();
            let shape = [rows, K];
            let x = TensorView::new(
                ep::DevicePtr(data.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &[K as i64, 1],
                DeviceId::cpu(),
            );
            let weight_shape = [N, K / block, size];
            let weight_strides = [stride as i64, size as i64, 1];
            let w = TensorView::new(
                ep::DevicePtr(bank.as_ptr().cast()),
                DataType::Uint8,
                &weight_shape,
                &weight_strides,
                DeviceId::cpu(),
            );
            let mut out = vec![f32::NAN; rows * N + 2];
            let shape_y = [rows, N];
            let mut y = || {
                TensorMut::new(
                    ep::DevicePtrMut(out.as_mut_ptr().cast()),
                    DataType::Float32,
                    &shape_y,
                    &[N as i64, 1],
                    DeviceId::cpu(),
                )
                .with_byte_offset(4)
            };
            kernel.set_constant_inputs(&[false, false]);
            assert!(kernel.execute(&[x, w], &mut [y()]).is_err());
            kernel.set_constant_inputs(&[false, true]);
            let bias: Vec<_> = (0..N).map(|i| (i + index) as f32 / 97.).collect();
            if biased {
                let shape = [N];
                let view = TensorView::new(
                    ep::DevicePtr(bias.as_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &[1],
                    DeviceId::cpu(),
                );
                assert!(!kernel.can_run_in_place(0));
                kernel.execute(&[x, w, view], &mut [y()])?;
            } else {
                kernel.execute(&[x, w], &mut [y()])?;
            }
            assert!(out[0].is_nan() && out[rows * N + 1].is_nan());
            for (x, y) in data.chunks_exact(K).zip(out[1..].chunks_exact(N)) {
                let expected = &x[K / 2..K / 2 + N];
                for (i, &value) in y.iter().enumerate() {
                    let col = if index % 2 == 0 { i } else { N - 1 - i };
                    assert_eq!(value, expected[col] + if biased { bias[i] } else { 0. });
                }
            }
        }
        let rows = lengths.iter().sum();
        let launches = lengths.iter().map(|n| n.div_ceil(tile)).sum();
        assert_eq!(counters.snapshot(), (2, launches, rows));
        let padded: usize = lengths
            .iter()
            .map(|&n| executed_rows(n, tile, false) - n)
            .sum();
        assert_eq!(
            counters.padding_rows(),
            if exact_prefill.is_some() { 0 } else { padded }
        );
        assert_eq!(
            counters.staged_bytes(),
            rows * (K + if biased { 0 } else { N }) * 4
        );
        let (allocated, reused) = counters.surface_bytes();
        assert!(allocated > 0);
        assert_eq!(allocated, reused);
        let other = programs[1].programs.lock(false)?;
        let other = &other.value.as_ref().unwrap()[0];
        assert_ne!(other.input.base_address(), other.outputs[0].base_address());
        let shared = &programs[0];
        let guard = shared.programs.lock(false)?;
        let programs = guard.value.as_ref().unwrap();
        for procedure in programs {
            assert_eq!(procedure.input.base_address(), other.input.base_address());
            assert_eq!(
                procedure.outputs[0].base_address(),
                other.outputs[0].base_address()
            );
        }
    }
    Ok(())
}

pub(super) fn profile() -> Profile {
    Profile {
        tile_rows: std::num::NonZeroUsize::new(128).unwrap(),
        exact_prefill: None,
        min_rows: std::num::NonZeroUsize::MIN,
        host_gflops: 500.,
        host_multi_gflops: 1000.,
        host_gemv_gflops: 60.,
        linear_prefill: false,
        ane_gemv_gflops: 250.,
        ane_gflops: 5000.,
        dispatch_us: 160.,
        staging_gb_s: 20.,
        max_program_bytes: 64 << 20,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum ProjectionTrial {
    SingleRow,
    DistinctFallback,
    InsufficientCapacity,
    RefuseGrant,
    Hardware,
}

fn run_projection_root(trial: ProjectionTrial) {
    use nxrt_ir::{TensorData, WeightRef, static_shape};
    use nxrt_session::{InferenceSession, Tensor};

    use nxrt_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{AllocationRegistry, LeaseLedger, MemoryLedger};

    const K: usize = 128;
    let manager = AllocationRegistry::new().unwrap();
    let ledger = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        16 << 20,
        0,
    )));
    let memory = CpuMemoryResources::default()
        .with_buffer_memory(CpuBufferMemory::governed(&manager, ledger).unwrap())
        .unwrap();
    let cpu = || -> Arc<dyn ep::ExecutionProvider> {
        Arc::new(CpuExecutionProvider::initialized_with_resources(memory.clone()).unwrap())
    };
    let host = cpu();
    let fallback = if trial == ProjectionTrial::DistinctFallback {
        cpu()
    } else {
        host.clone()
    };
    let storage = nxrt_session::SiblingStoragePolicy::from_host_provider(host.as_ref()).unwrap();
    assert!(matches!(
        storage,
        nxrt_session::SiblingStoragePolicy::HostFunding(_)
    ));
    let resources = Arc::new(
        ep::resources::ExecutionResources::new(host.resource_domain().unwrap().clone(), vec![])
            .unwrap(),
    );
    let rates = Profile {
        linear_prefill: true,
        host_gflops: 1.,
        ..profile()
    };
    let rows = if matches!(
        trial,
        ProjectionTrial::SingleRow | ProjectionTrial::DistinctFallback
    ) {
        1
    } else {
        128
    };
    let mixed = match trial {
        ProjectionTrial::Hardware => MixedPrecisionProvider::new(host, rates).unwrap(),
        ProjectionTrial::SingleRow | ProjectionTrial::DistinctFallback => {
            MixedPrecisionProvider::from_host(host, rates, false)
        }
        ProjectionTrial::InsufficientCapacity | ProjectionTrial::RefuseGrant => {
            let budget = Arc::new(RuntimeBudget::default());
            let bytes = (K * K * 2) as u64;
            let available = if trial == ProjectionTrial::InsufficientCapacity {
                bytes - 1
            } else {
                bytes
            };
            budget.initialize(available.try_into().unwrap(), move |request| {
                assert_eq!(request, bytes);
                assert!(request <= available);
                Err("test refused the projection grant".into())
            });
            MixedPrecisionProvider::from_host(host, rates, false)
                .with_admission(Arc::new(Admission::runtime(budget)))
        }
    };
    let counters = mixed.counters();
    let provider: Arc<dyn ExecutionProvider> = Arc::new(mixed);
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([rows, K]));
    let w = graph.create_named_value("w", DataType::Float32, static_shape([K, K]));
    let [expanded, projected, y] = ["expanded", "projected", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1, rows, K])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let mut identity = vec![0f32; K * K];
    for i in 0..K {
        identity[i * K + i] = 1.;
    }
    graph.set_initializer(
        w,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![K, K],
            bytemuck::cast_slice(&identity).to_vec(),
        ))),
    );
    let mut expand = Node::new(NodeId(0), "Unsqueeze", vec![Some(x)], vec![expanded]);
    expand
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![0]));
    graph.insert_node(expand);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(expanded), Some(w)],
        vec![projected],
    ));
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(projected)], vec![y]));
    let mut builder = InferenceSession::builder()
        .model_graph(graph.clone(), Arc::new(nxrt_loader::WeightStore::new()))
        .execution_provider(provider.clone());
    if trial != ProjectionTrial::SingleRow {
        builder = builder
            .cpu_fallback_provider(fallback)
            .sibling_executor_storage(storage)
            .execution_resources(resources);
    }
    let built = builder.build();
    // A fixed projection is specialized while building the accepted
    // root. A failed grant cannot silently retry on the Host.
    if trial == ProjectionTrial::RefuseGrant {
        let err = built
            .err()
            .expect("the composite must consult its original projection budget");
        assert!(
            matches!(&err, nxrt_session::SessionError::Ep(ep::EpError::KernelFailed(reason))
                if reason.contains("test refused the projection grant")),
            "{err}"
        );
        // The offer was accepted once. The grant failed during
        // compilation and must not be retried on another provider.
        assert_eq!(counters.host_root_offers.load(Ordering::Relaxed), 1);
        assert_eq!(counters.snapshot(), (0, 0, 0));
        return;
    }
    let mut session = built.unwrap();
    assert_eq!(
        counters.host_root_offers.load(Ordering::Relaxed),
        usize::from(trial != ProjectionTrial::DistinctFallback)
    );
    if trial == ProjectionTrial::InsufficientCapacity {
        assert!(session.enable_verify_sibling().unwrap());
    }
    assert!(Arc::ptr_eq(
        session.host_tensor_allocator().unwrap().provider(),
        &provider
    ));
    let unsqueeze = |g: &Graph| {
        let node = g
            .nodes()
            .values()
            .find(|n| n.op_type == "Unsqueeze")
            .unwrap();
        (g.effective_opset(node), node.inputs().len())
    };
    assert_eq!(unsqueeze(&graph), (Some(11), 1));
    assert_eq!(
        unsqueeze(session.graph()),
        (Some(nxrt_ir::TARGET_ONNX_OPSET), 2)
    );
    for sign in [1., -1.] {
        let data = (0..rows * K)
            .map(|i| sign * ((i % 11) as f32 - 5.))
            .collect::<Vec<_>>();
        let input = Tensor::from_f32(&[rows, K], &data).unwrap();
        let output = session.run(&[("x", &input)]).unwrap();
        assert_eq!(output[0].shape, [1, rows, K]);
        assert_eq!(
            output[0].to_vec_f32(),
            data.iter().map(|x| -x).collect::<Vec<_>>()
        );
    }
    if trial == ProjectionTrial::Hardware {
        let (compiled, calls, executed) = counters.snapshot();
        assert!(compiled > 0);
        assert_eq!((calls, executed), (2, 2 * rows));
    } else {
        assert_eq!(counters.snapshot(), (0, 0, 0));
    }
}

mod admission_checks;
mod projection_checks;

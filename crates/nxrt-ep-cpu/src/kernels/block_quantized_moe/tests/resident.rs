use super::*;

#[test]
fn dense_resident_experts_do_not_initialize_projection_scratch() {
    let shapes = vec![
        Some((DataType::Float32, vec![1, H])),
        Some((DataType::Float32, vec![1, E])),
        Some((DataType::Uint8, vec![E, H, 1, 17])),
        None,
        Some((DataType::Uint8, vec![E, H, 1, 17])),
    ];
    let (graph, node) = model_node(&shapes, &attrs("identity", 1, true, 0));
    let ValidatedMetadata {
        attributes,
        formats,
        ..
    } = validate_metadata(graph.node(node), None).unwrap();
    let kernel = BlockQuantizedMoEKernel {
        arithmetic: ActivationArithmetic::Float32,
        attributes,
        formats,
        constant_inputs: [false, false, true, false, true, false, false, false, false],
        weight_identities: std::array::from_fn(|_| DenseWeightIdentity::default()),
        prepared_projection: std::cell::Cell::new(None),
        weight_cache: WeightCache::with_limit(2 * H * H * 4),
    };
    let input = Owned::f32(&[1, H], &[0.125; H]);
    let router = Owned::f32(&[1, E], &[4., -4.]);
    let fc1 = Owned::u8(&[E, H, 1, 17], &identity_projection([2, 4]));
    let fc2 = Owned::u8(&[E, H, 1, 17], &identity_projection([2, 2]));
    let views = [
        input.view(),
        router.view(),
        fc1.view(),
        TensorView::absent(DataType::Float32),
        fc2.view(),
    ];
    let metadata: Vec<_> = views
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
        .collect();
    let cached = kernel.workspace_requirement(&metadata, &[]).unwrap();
    assert!(matches!(
        cached,
        nxrt_ep_api::WorkspacePreparation::Deferred
    ));
    let req = kernel
        .workspace_requirement_for_execution(&views, &[], &metadata, &[], Some(cached))
        .unwrap()
        .require_ready()
        .unwrap();
    let mut scratch = vec![29.0f32; req.capacity.minimum() as usize / 4];
    assert!(!scratch.is_empty());
    let mut output = Owned::zeros_f32(&[1, H]);
    for _ in 0..2 {
        let workspace = WorkspaceView::new(
            DevicePtrMut(scratch.as_mut_ptr().cast()),
            req.capacity.minimum() as usize,
        );
        kernel
            .workspace_requirement_for_execution(&views, &[output.view_mut()], &metadata, &[], None)
            .unwrap()
            .require_ready()
            .unwrap();
        kernel
            .execute_in_context(
                &views,
                &mut [output.view_mut()],
                nxrt_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
            )
            .unwrap();
        let dims =
            validate_runtime_shapes(&metadata, None, &kernel.attributes, kernel.formats).unwrap();
        let layout = kernel
            .execution_workspace_layout(
                dims,
                PackedProjectionPlan::for_current_pool(kernel.arithmetic),
                0,
                [std::alloc::Layout::new::<()>(); 6],
                false,
            )
            .unwrap();
        let regions = layout.bind(Some(workspace)).unwrap();
        // SAFETY: decode scratch began initialized to 29; all bank values
        // below were initialized by the completed synchronous dense launch.
        let decode = unsafe {
            std::slice::from_raw_parts(regions[0].ptr().0.cast::<f32>(), regions[0].bytes() / 4)
        };
        assert!(
            decode.iter().all(|&v| v == 29.),
            "dense launches must leave decode scratch untouched"
        );
        for region in &regions[1..4] {
            let values = unsafe {
                std::slice::from_raw_parts(region.ptr().0.cast::<f32>(), region.bytes() / 4)
            };
            assert_eq!(values, &[0.125; H]);
        }
        assert_eq!(output.to_f32(), vec![0.125; H]);
    }
    assert_eq!(
        kernel.weight_cache.activity().1,
        2,
        "only the first call expands both dense projections"
    );
}

#[test]
fn streamed_workspace_covers_projection_banks_and_accumulator_without_warm_issuer_calls() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_governor::{AllocationRegistry, HolderId, HostWorkspacePool};
    // Construct with one logical shard, then execute in a larger pool. A
    // scheduling change must never increase the admitted scratch bound.
    let pool_threads = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool_threads.install(|| {
            for (arithmetic, format) in [
                (ActivationArithmetic::Float32, BlockFormat::Mxfp4),
                (ActivationArithmetic::Q8_0, BlockFormat::Q8_0),
            ] {
                let block_bytes = format.block_bytes();
                for (activation, fusion, separate) in [
                    ("identity", 0, false),
                    ("swiglu", 1, false),
                    ("swiglu", 2, false),
                    ("swiglu", 0, true),
                    ("silu", 0, true),
                ] {
                    let (rows, hidden, inter, experts) = (3, 32, 64, 4);
                    let fc1_size = if fusion == 0 { inter } else { 2 * inter };
                    let mut spec = attrs(activation, 2, true, fusion);
                    if separate {
                        spec = with_fc3_format(spec, "mxfp4");
                    }
                    if arithmetic == ActivationArithmetic::Q8_0 {
                        for (name, value) in &mut spec {
                            match *name {
                                "fc1_format" | "fc2_format" | "fc3_format" => *value = Attribute::String(b"q8_0".to_vec()),
                                "block_layout_version" => *value = Attribute::Int(2),
                                _ => {}
                            }
                        }
                        spec.push(("activation_arithmetic", Attribute::String(b"q8_0".to_vec())));
                    }
                    let shapes = vec![
                        Some((DataType::Float32, vec![rows, hidden])),
                        Some((DataType::Float32, vec![rows, experts])),
                        Some((DataType::Uint8, vec![experts, fc1_size, 1, block_bytes])),
                        None,
                        Some((DataType::Uint8, vec![experts, hidden, 2, block_bytes])),
                        None,
                        separate.then(|| (DataType::Uint8, vec![experts, inter, 1, block_bytes])),
                        None,
                    ];
                    let (graph, node) = model_node(&shapes, &spec);
                    let ValidatedMetadata {
                        attributes,
                        formats,
                        ..
                    } = validate_metadata(graph.node(node), None).unwrap();
                    let books = RecordingGovernor::new_host(1 << 20);
                    let manager = AllocationRegistry::new().unwrap();
                    let pool = HostWorkspacePool::governed(&manager, Arc::new(books.clone())).unwrap();
                    let memory = books.weight_memory(HolderId::new(13));
                    let resources = crate::CpuMemoryResources::new(memory.clone(), Default::default())
                        .unwrap()
                        .with_workspace_pool(pool.clone())
                        .unwrap();
                    let cpu = CpuExecutionProvider::initialized_with_resources(resources).unwrap();
                    let kernel = BlockQuantizedMoEKernel {
                    arithmetic,
                        attributes,
                        formats,
                        constant_inputs: [false; 9],
                        weight_identities: std::array::from_fn(|_| DenseWeightIdentity::default()),
                        weight_cache: WeightCache::new(memory, if arithmetic == ActivationArithmetic::Q8_0 { 1 << 20 } else { 0 }),
                        prepared_projection: std::cell::Cell::new(None),
                    };
                    let input = Owned::f32(&[rows, hidden], &vec![0.001; rows * hidden]);
                    // Every row selects experts 0 and 1: each receives all rows, while
                    // experts 2 and 3 receive none. The bound must cover this skew.
                    let router = Owned::f32(&[rows, experts], &[4., 3., -4., -5.].repeat(rows));
                    let w1 = Owned::u8(
                        &[experts, fc1_size, 1, block_bytes],
                        &packed_for_format(format, experts, fc1_size, hidden),
                    );
                    let w2 = Owned::u8(
                        &[experts, hidden, 2, block_bytes],
                        &packed_for_format(format, experts, hidden, inter),
                    );
                    let w3 = separate.then(|| {
                        Owned::u8(
                            &[experts, inter, 1, block_bytes],
                            &packed_for_format(format, experts, inter, hidden),
                        )

            });
                let views = [
                    input.view(),
                    router.view(),
                    w1.view(),
                    TensorView::absent(DataType::Float32),
                    w2.view(),
                    TensorView::absent(DataType::Float32),
                    w3.as_ref()
                        .map_or_else(|| TensorView::absent(DataType::Uint8), Owned::view),
                    TensorView::absent(DataType::Float32),
                ];
                let metadata: Vec<_> = views
                    .iter()
                    .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
                    .collect();
                let cached = kernel.workspace_requirement(&metadata, &[]).unwrap();
                assert!(matches!(cached, nxrt_ep_api::WorkspacePreparation::Deferred));
                let req = kernel.workspace_requirement_for_execution(&views, &[], &metadata, &[], Some(cached)).unwrap().require_ready().unwrap();
                let plan = PackedProjectionPlan::for_current_pool(arithmetic);
                let l1 = plan.layout(rows, hidden, fc1_size).unwrap();
                let l2 = plan.layout(rows, inter, hidden).unwrap();
                let l3 = plan.layout(rows, hidden, inter).unwrap();
                let max = l1
                    .bytes()
                    .max(l2.bytes())
                    .max(if separate { l3.bytes() } else { 0 });
                let (a, b) = if activation == "identity" {
                    (hidden, inter)
                } else {
                    (hidden.max(inter), (fc1_size + if separate { inter } else { 0 }).max(hidden))
                };
                assert_eq!(
                    req.capacity.minimum(), std::alloc::Layout::from_size_align(max + rows * (a + b + hidden) * std::mem::size_of::<f32>(),4).unwrap().extend(RoutingArena::layout(rows,experts,2,false).unwrap()).unwrap().0.size() as u64,
                    "serial projections share their max; routing separately covers rows*k and expert scratch"
                );
                assert!(max < l1.bytes() + l2.bytes());
                let mut output = Owned::zeros_f32(&[rows, hidden]);
                kernel.workspace_requirement_for_execution(
                    &views, &[output.view_mut()], &metadata, &[], None,
                ).unwrap().require_ready().unwrap();
                let err = kernel
                    .execute(&views, &mut [output.view_mut()])
                    .unwrap_err();
                assert!(
                    err.to_string()
                        .contains("BlockQuantizedMoE execution workspace binding"),
                    "{err}"
                );
                let mut expected = None;
                let mut counts = None;
                for _ in 0..17 {
                    let mut backing = cpu
                        .allocate_workspace(nxrt_ep_api::CapacityRange::exact(req.capacity.minimum()), req.alignment, req.role())
                        .unwrap();
                    let workspace =
                        WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr()), backing.len());
                    kernel.workspace_requirement_for_execution(
                        &views, &[output.view_mut()], &metadata, &[], None,
                    ).unwrap().require_ready().unwrap();
                    kernel.execute_in_context(&views, &mut [output.view_mut()], nxrt_ep_api::resources::KernelExecutionContext::new(Some(workspace), None)).unwrap();
                    cpu.deallocate_workspace(backing).unwrap();
                    assert_eq!(manager.process_used(nxrt_memory_api::Tier::Host), req.capacity.minimum(),
                        "idle backing stays charged at the complete physical lane capacity");
                    let current = (books.claims(), books.releases());
                    assert_eq!(
                        *counts.get_or_insert(current),
                        current,
                        "warm checkout/compute/return must never call the issuer, including zero bytes"
                    );
                    assert_eq!(
                        *expected.get_or_insert_with(|| output.bytes.clone()),
                        output.bytes
                    );
                }
                assert_eq!(kernel.weight_cache.activity(), (0, 0));
                drop(cpu);
                pool.trim_idle(u64::MAX).unwrap();
                assert_eq!(manager.process_used(nxrt_memory_api::Tier::Host), 0);
                assert!(books.releases() > counts.unwrap().1);
            }
        }
        });
}

#[test]
fn workspace_metadata_validates_optional_slots_and_empty_rows() {
    let shapes = vec![
        Some((DataType::Float32, vec![0, H])),
        Some((DataType::Float32, vec![0, E])),
        Some((DataType::Uint8, vec![E, H, 1, 17])),
        None,
        Some((DataType::Uint8, vec![E, H, 1, 17])),
    ];
    let (graph, node) = model_node(&shapes, &attrs("identity", 1, false, 0));
    let kernel = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(graph.node(node), &[], 1)
        .unwrap();
    let mut metadata: Vec<_> = shapes
        .iter()
        .map(|input| match input {
            Some((dtype, shape)) => TensorMetadata::new(*dtype, shape, true),
            None => TensorMetadata::new(DataType::Float32, &[], false),
        })
        .collect();
    assert_eq!(
        kernel
            .workspace_requirement(&metadata, &[])
            .unwrap()
            .require_ready()
            .unwrap()
            .capacity
            .minimum(),
        0
    );
    metadata[3].present = true;
    let err = kernel
        .workspace_requirement(&metadata, &[])
        .and_then(nxrt_ep_api::WorkspacePreparation::require_ready)
        .unwrap_err();
    assert!(
        err.to_string().contains("fc1_experts_bias must have shape"),
        "{err}"
    );
    metadata[3].present = false;
    metadata[4].present = false;
    let err = kernel
        .workspace_requirement(&metadata, &[])
        .and_then(nxrt_ep_api::WorkspacePreparation::require_ready)
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("required input 4 ('fc2_experts_weights') is absent"),
        "{err}"
    );
    let err = kernel
        .workspace_requirement(&metadata[..2], &[])
        .and_then(nxrt_ep_api::WorkspacePreparation::require_ready)
        .unwrap_err();
    assert!(err.to_string().contains("5..=9 positional inputs"), "{err}");
}

#[test]
fn constant_moe_expert_weights_reuse_bounded_cached_dense_path() {
    let experts = E;
    let fc1_out = H;
    let input_values: Vec<f32> = (0..H).map(|i| i as f32 / 16.0 - 1.0).collect();
    let logits_values = [4.0, -4.0];
    let fc1_values = identity_projection([2, 4]);
    let fc2_values = identity_projection([2, 2]);
    let shapes = vec![
        Some((DataType::Float32, vec![1, H])),
        Some((DataType::Float32, vec![1, experts])),
        Some((DataType::Uint8, vec![experts, fc1_out, 1, 17])),
        None,
        Some((DataType::Uint8, vec![experts, H, 1, 17])),
        None,
        None,
        None,
    ];
    let (graph, node) = model_node(&shapes, &attrs("identity", 1, false, 0));
    let ValidatedMetadata {
        attributes,
        formats,
        ..
    } = validate_metadata(graph.node(node), None).expect("valid BlockQuantizedMoE metadata");
    let mut kernel = BlockQuantizedMoEKernel {
        arithmetic: ActivationArithmetic::Float32,
        attributes,
        formats,
        constant_inputs: [false; 9],
        weight_identities: std::array::from_fn(|_| DenseWeightIdentity::default()),
        prepared_projection: std::cell::Cell::new(None),
        weight_cache: WeightCache::default(),
    };
    kernel.set_constant_inputs(&[false, false, true, false, true, false, false, false]);

    let input = Owned::f32(&[1, H], &input_values);
    let logits = Owned::f32(&[1, experts], &logits_values);
    let fc1 = Owned::u8(&[experts, fc1_out, 1, 17], &fc1_values);
    let fc2 = Owned::u8(&[experts, H, 1, 17], &fc2_values);
    let views = [
        input.view(),
        logits.view(),
        fc1.view(),
        TensorView::absent(DataType::Float32),
        fc2.view(),
        TensorView::absent(DataType::Float32),
        TensorView::absent(DataType::Uint8),
        TensorView::absent(DataType::Float32),
    ];
    let mut output = Owned::f32(&[1, H], &[0.0; H]);

    let hits_before = BLOCK_QUANT_MOE_CACHED_DENSE_TEST_HITS.load(Ordering::Relaxed);
    kernel
        .execute_prepared(&views, &mut [output.view_mut()])
        .expect("first MoE execution");
    let identity_after_first = [
        kernel.weight_identities[0].stats(),
        kernel.weight_identities[1].stats(),
    ];
    let activity_after_first = kernel.weight_cache.activity();
    kernel
        .execute_prepared(&views, &mut [output.view_mut()])
        .expect("second MoE execution");
    assert_eq!(
        kernel.weight_cache.stats().0,
        2,
        "one routed expert should cache exactly fc1 and fc2 dense projections across repeated calls"
    );
    assert_eq!(
        [
            kernel.weight_identities[0].stats(),
            kernel.weight_identities[1].stats(),
        ],
        identity_after_first,
        "repeat routing must not rehash or rematerialize either multi-expert tensor"
    );
    let fc1_expert_bytes = fc1_values.len() / experts;
    let fc2_expert_bytes = fc2_values.len() / experts;
    assert_eq!(
        identity_after_first,
        [(1, fc1_expert_bytes), (1, fc2_expert_bytes)],
        "only the routed expert slices should be hashed, never the full multi-expert tensors"
    );
    assert_eq!(
        kernel.weight_cache.activity(),
        (activity_after_first.0 + 2, activity_after_first.1),
        "the second MoE call must hit both cached projections without rebuilding"
    );
    assert!(
        BLOCK_QUANT_MOE_CACHED_DENSE_TEST_HITS.load(Ordering::Relaxed) >= hits_before + 2,
        "second MoE execution must hit cached-dense fc1 and fc2 weights"
    );
}

/// One expert's dense expansion is built once and handed to every row
/// routed to it -- not re-resolved per row, and not rebuilt per row block.
///
/// The sharing is what makes cached-dense affordable at prefill widths: a
/// 48-row batch routed to one expert must pay for one fc1 and one fc2
/// expansion, the same as a single decode token. Counting *builds* alone
/// would not see a regression that moved resolution into the row loop --
/// the cache would absorb it and turn 46 rows into 46 hits -- so this
/// pins the whole activity pair. `(hits, builds) == (0, 2)` says the
/// resolve happened once per projection for the entire batch.
///
/// Kernel-local counters deliberately, not the process-wide
/// `BLOCK_QUANT_MOE_DENSE_EXPANSIONS`: tests in this binary run
/// concurrently, so a delta on a global would be a race dressed as an
/// assertion.
#[test]
fn one_expert_expansion_is_shared_by_every_row_routed_to_it() {
    const ROWS: usize = 48;
    let experts = E;
    let fc1_out = H;
    let input_values: Vec<f32> = (0..ROWS * H)
        .map(|i| (i % 64) as f32 / 16.0 - 1.0)
        .collect();
    // Every row prefers expert 0, so the batch is one expert group of 48.
    let logits_values: Vec<f32> = (0..ROWS).flat_map(|_| [4.0f32, -4.0]).collect();
    let fc1_values = identity_projection([2, 4]);
    let fc2_values = identity_projection([2, 2]);
    let shapes = vec![
        Some((DataType::Float32, vec![ROWS, H])),
        Some((DataType::Float32, vec![ROWS, experts])),
        Some((DataType::Uint8, vec![experts, fc1_out, 1, 17])),
        None,
        Some((DataType::Uint8, vec![experts, H, 1, 17])),
        None,
        None,
        None,
    ];
    let (graph, node) = model_node(&shapes, &attrs("identity", 1, false, 0));
    let ValidatedMetadata {
        attributes,
        formats,
        ..
    } = validate_metadata(graph.node(node), None).expect("valid BlockQuantizedMoE metadata");
    let mut kernel = BlockQuantizedMoEKernel {
        arithmetic: ActivationArithmetic::Float32,
        attributes,
        formats,
        constant_inputs: [false; 9],
        weight_identities: std::array::from_fn(|_| DenseWeightIdentity::default()),
        prepared_projection: std::cell::Cell::new(None),
        // The default ceiling, pinned rather than inherited: `new()` reads
        // `NXRT_CPU_DENSE_WEIGHT_CACHE_BYTES` through a process-wide
        // `OnceLock`, so an ambient `=0` turns every resolve into
        // `MissNotStored` and this cell would be reporting the environment
        // instead of the kernel. It fails loudly there rather than
        // silently, but a cell about cache accounting should not depend on
        // the box it runs on.
        weight_cache: WeightCache::with_limit(DEFAULT_DENSE_WEIGHT_CACHE_BYTES),
    };
    kernel.set_constant_inputs(&[false, false, true, false, true, false, false, false]);

    let input = Owned::f32(&[ROWS, H], &input_values);
    let logits = Owned::f32(&[ROWS, experts], &logits_values);
    let fc1 = Owned::u8(&[experts, fc1_out, 1, 17], &fc1_values);
    let fc2 = Owned::u8(&[experts, H, 1, 17], &fc2_values);
    let views = [
        input.view(),
        logits.view(),
        fc1.view(),
        TensorView::absent(DataType::Float32),
        fc2.view(),
        TensorView::absent(DataType::Float32),
        TensorView::absent(DataType::Uint8),
        TensorView::absent(DataType::Float32),
    ];
    let mut output = Owned::f32(&[ROWS, H], &vec![0.0; ROWS * H]);

    kernel
        .execute_prepared(&views, &mut [output.view_mut()])
        .expect("48-row MoE execution");

    assert_eq!(
        kernel.weight_cache.activity(),
        (0, 2),
        "48 rows through one expert must resolve fc1 and fc2 once each, \
             not once per row"
    );
    assert_eq!(
        kernel.weight_cache.stats().0,
        2,
        "exactly the routed expert's two projections are resident"
    );

    // Non-vacuity: the batch really was 48 rows of real work. Without this
    // the assertions above are satisfied by a kernel that computed nothing,
    // which is the cheapest way to expand a weight zero times.
    let produced = output.to_f32();
    assert_eq!(produced.len(), ROWS * H);
    assert!(
        produced
            .chunks_exact(H)
            .all(|row| row.iter().any(|v| *v != 0.0)),
        "every routed row must carry expert output"
    );

    // The shared buffer itself, rather than a count that stands in for it:
    // two resolutions of the same expert projection hand back one
    // allocation, so every row block reads the same immutable pack.
    let resolve_fc1 = |expert| match kernel
        .dequantize_expert_group(
            &views,
            expert,
            Dimensions {
                rows: ROWS,
                hidden: H,
                experts,
                inter: H,
                fc1_size: fc1_out,
            },
            &mut ProjectionScratch::test_binding(&mut []),
        )
        .expect("resolve complete expert projection set")
    {
        WeightLoad::Ready(mut loaded) => loaded.weights.remove(0),
        WeightLoad::Declined(reason) => {
            panic!("standalone cache unexpectedly declined: {reason}")
        }
    };
    let first = resolve_fc1(0);
    let again = resolve_fc1(0);
    assert!(
        Arc::ptr_eq(&first, &again),
        "row blocks must share one immutable expansion, not copies of it"
    );

    // Negative control: the counter is not simply stuck. A different
    // expert is a different pack, and says so both ways.
    let builds_before = kernel.weight_cache.activity().1;
    let other = resolve_fc1(1);
    assert_eq!(
        kernel.weight_cache.activity().1,
        builds_before + 2,
        "an unseen expert must build both projections exactly once"
    );
    assert!(
        !Arc::ptr_eq(&first, &other),
        "two experts must not share one expansion"
    );
}

use super::*;

#[test]
fn active_host_cache_lease_blocks_eviction_until_drop() {
    let _guard = hold_metrics_test_lock();
    reset_offload_test_state(4);
    let weights = |value| DequantizedExpert {
        expert: 0,
        fc1: vec![value],
        fc2: Vec::new(),
        fc3: None,
        _residency: None,
        _grant: None,
    };
    let mut cache = HostExpertCache::default();

    drop(
        cache
            .lease(cache_key(0), 4, 4, || Ok(weights(1.0)))
            .unwrap(),
    );
    let held = cache
        .lease(cache_key(0), 4, 4, || Ok(weights(1.0)))
        .unwrap();
    drop(
        cache
            .lease(cache_key(1), 4, 4, || Ok(weights(2.0)))
            .unwrap(),
    );
    drop(
        cache
            .lease(cache_key(1), 4, 4, || Ok(weights(2.0)))
            .unwrap(),
    );
    drop(
        cache
            .lease(cache_key(1), 4, 4, || Ok(weights(2.0)))
            .unwrap(),
    );
    assert!(cache.entries.contains_key(&cache_key(0)));
    assert!(!cache.entries.contains_key(&cache_key(1)));

    drop(held);
    drop(
        cache
            .lease(cache_key(1), 4, 4, || Ok(weights(2.0)))
            .unwrap(),
    );
    assert!(!cache.entries.contains_key(&cache_key(0)));
    assert!(cache.entries.contains_key(&cache_key(1)));
    assert_eq!(crate::weight_offload_stats().host_cache_evictions, 1);
}

#[test]
fn qmoe_int2_single_block_matches_float_moe() {
    run_equivalence(2, 16, 16, 16, 1, false, false);
}

#[test]
fn qmoe_int1_single_block_matches_float_moe() {
    run_equivalence(1, 16, 16, 16, 1, false, false);
}

#[test]
fn qmoe_int8_matches_float_moe() {
    run_equivalence(8, 16, 16, 16, 1, false, false);
}

#[test]
fn qmoe_int4_multiple_blocks_affine_matches_float_moe() {
    run_equivalence(4, 32, 32, 16, 1, false, true);
}

#[test]
fn qmoe_int4_odd_blocks_affine_matches_float_moe() {
    run_equivalence(4, 48, 48, 16, 1, false, true);
}

#[test]
fn qmoe_sub4_odd_blocks_affine_match_float_moe() {
    run_equivalence(2, 48, 48, 16, 1, false, true);
    run_equivalence(1, 48, 48, 16, 1, false, true);
}

#[test]
fn qmoe_top2_normalized_matches_float_moe() {
    run_equivalence(4, 16, 16, 16, 2, true, false);
}

/// Default clipped-SwiGLU attributes (`alpha=1`, `beta=0`,
/// `limit=f32::MAX`) must match the independent formula oracle. This pins
/// the baseline shape of the activation before non-default attributes
/// are exercised.
#[test]
fn qmoe_swiglu_default_clip_attrs_match_reference_formula() {
    let (got, want) = run_clipped_swiglu(1.0, 0.0, nxrt_ir::moe::DEFAULT_SWIGLU_LIMIT);
    assert_close(&got, &want);
}

/// Non-default `activation_alpha`/`activation_beta`/`swiglu_limit` (the
/// GLM-5.2/DeepSeek-V4-style clipped-SwiGLU parameters CUDA already
/// supports) must be honored by the CPU kernel and match the same
/// independent formula oracle, not merely run without error.
#[test]
fn qmoe_swiglu_non_default_clip_attrs_match_reference_formula() {
    let (got, want) = run_clipped_swiglu(1.702, 1.0, 3.5);
    assert_close(&got, &want);
}

/// Regression guard for the silent-ignore failure mode: if the kernel
/// ever stopped reading `activation_alpha`/`activation_beta`/
/// `swiglu_limit` from the node (e.g. a future refactor drops them from
/// the parsed attributes or from the formula), this would produce the
/// *same* output as the default attributes above and this test would
/// catch that by asserting the non-default output differs.
#[test]
fn qmoe_swiglu_non_default_clip_attrs_change_output_vs_defaults() {
    let (default_output, _) = run_clipped_swiglu(1.0, 0.0, nxrt_ir::moe::DEFAULT_SWIGLU_LIMIT);
    let (non_default_output, _) = run_clipped_swiglu(1.702, 1.0, 3.5);
    assert_ne!(
        default_output, non_default_output,
        "non-default activation_alpha/activation_beta/swiglu_limit must change QMoE output"
    );
}

/// A non-finite `activation_alpha`/`activation_beta`/`swiglu_limit`
/// attribute must fail loudly at kernel-creation time rather than
/// silently producing NaN/Inf-poisoned output.
#[test]
fn qmoe_rejects_non_finite_clip_attrs() {
    let inputs = [
        Some((DataType::Float32, &[1, 16][..])),
        Some((DataType::Float32, &[1, 1])),
        Some((DataType::Uint8, &[1, 16, 16])),
        Some((DataType::Float32, &[1, 16, 1])),
        None,
        Some((DataType::Uint8, &[1, 16, 16])),
        Some((DataType::Float32, &[1, 16, 1])),
    ];
    for (name, value) in [
        ("activation_alpha", f32::NAN),
        ("activation_alpha", f32::INFINITY),
        ("activation_alpha", f32::NEG_INFINITY),
        ("activation_beta", f32::NAN),
        ("activation_beta", f32::INFINITY),
        ("activation_beta", f32::NEG_INFINITY),
        ("swiglu_limit", f32::NAN),
        ("swiglu_limit", f32::INFINITY),
        ("swiglu_limit", f32::NEG_INFINITY),
        ("swiglu_limit", 0.0),
        ("swiglu_limit", -1.0),
    ] {
        let mut attrs = vec![
            ("expert_weight_bits", Attribute::Int(8)),
            ("block_size", Attribute::Int(16)),
            ("k", Attribute::Int(1)),
            ("activation_type", Attribute::String(b"swiglu".to_vec())),
            ("swiglu_fusion", Attribute::Int(1)),
        ];
        attrs.push((name, Attribute::Float(value)));
        let (graph, node) = model_node("SelectedQuantizedExperts", &inputs, &[1, 16], &attrs);
        let error = kernel(&graph, node)
            .err()
            .unwrap_or_else(|| panic!("{name}={value} must be rejected"));
        assert!(
            error.to_string().contains(name),
            "error for {name}={value} should name the offending attribute, got: {error}"
        );
    }
}

#[test]
fn qmoe_rejects_unsupported_weight_bits() {
    let inputs = [
        Some((DataType::Float32, &[1, 16][..])),
        Some((DataType::Float32, &[1, 2])),
        Some((DataType::Uint8, &[2, 16, 8])),
        Some((DataType::Float32, &[2, 16, 1])),
        None,
        Some((DataType::Uint8, &[2, 16, 8])),
        Some((DataType::Float32, &[2, 16, 1])),
    ];
    for bits in [3, 5] {
        let attrs = attributes(bits, 16, 1, false);
        let (graph, node) = model_node("SelectedQuantizedExperts", &inputs, &[1, 16], &attrs);
        match kernel(&graph, node) {
            Err(EpError::KernelFailed(message)) => {
                assert!(message.contains("expert_weight_bits must be one of {1, 2, 4, 8}"));
                assert!(message.contains(&format!("got {bits}")));
            }
            Err(other) => panic!("expected KernelFailed for {bits}-bit QMoE, got {other}"),
            Ok(_) => panic!("unsupported {bits}-bit QMoE unexpectedly produced a kernel"),
        }
    }
}

#[test]
fn qmoe_rejects_unsupported_block_size() {
    let inputs = [
        Some((DataType::Float32, &[1, 16][..])),
        Some((DataType::Float32, &[1, 2])),
        Some((DataType::Uint8, &[2, 16, 8])),
        Some((DataType::Float32, &[2, 16, 2])),
        None,
        Some((DataType::Uint8, &[2, 16, 8])),
        Some((DataType::Float32, &[2, 16, 2])),
    ];
    let attrs = attributes(4, 8, 1, false);
    let (graph, node) = model_node("SelectedQuantizedExperts", &inputs, &[1, 16], &attrs);
    let failure = match kernel(&graph, node) {
        Ok(_) => panic!("unsupported block_size unexpectedly produced a kernel"),
        Err(error) => error.to_string(),
    };
    assert!(failure.contains("block_size must be a power of two and at least 16"));
}

#[test]
fn qmoe_rejects_flattened_rows_overflow_before_allocation() {
    let x = tiny_owned(DataType::Float32, &[usize::MAX, 2, 0]);
    let router = tiny_owned(DataType::Float32, &[0, 1]);
    let fc1_packed = tiny_owned(DataType::Uint8, &[1, 16, 0]);
    let fc1_scales = tiny_owned(DataType::Float32, &[1, 16, 0]);
    let fc2_packed = tiny_owned(DataType::Uint8, &[1, 0, 8]);
    let fc2_scales = tiny_owned(DataType::Float32, &[1, 0, 1]);
    let mut output = tiny_owned(DataType::Float32, &[usize::MAX, 2, 0]);

    let result = overflow_test_kernel().execute(
        &[
            x.view(),
            router.view(),
            fc1_packed.view(),
            fc1_scales.view(),
            TensorView::absent(DataType::Float32),
            fc2_packed.view(),
            fc2_scales.view(),
        ],
        &mut [output.view_mut()],
    );

    assert_kernel_failure_contains(result, "flattened input row count overflow");
}

#[test]
fn qmoe_rejects_zero_masked_tensor_overflow_before_allocation() {
    let x = tiny_owned(DataType::Float32, &[0, usize::MAX, 2]);
    let router = tiny_owned(DataType::Float32, &[0, 1]);
    let fc1_packed = tiny_owned(DataType::Uint8, &[1, 16, 1]);
    let fc1_scales = tiny_owned(DataType::Float32, &[1, 16, 0]);
    let fc2_packed = tiny_owned(DataType::Uint8, &[1, 2, 8]);
    let fc2_scales = tiny_owned(DataType::Float32, &[1, 2, 1]);
    let mut output = tiny_owned(DataType::Float32, &[0, usize::MAX, 2]);

    let result = overflow_test_kernel().execute(
        &[
            x.view(),
            router.view(),
            fc1_packed.view(),
            fc1_scales.view(),
            TensorView::absent(DataType::Float32),
            fc2_packed.view(),
            fc2_scales.view(),
        ],
        &mut [output.view_mut()],
    );

    assert_kernel_failure_contains(result, "input 0 element count overflow");
}

#[test]
fn qmoe_rejects_isize_max_exceeding_byte_count_before_allocation() {
    let hidden = isize::MAX as usize / std::mem::size_of::<f32>() + 1;
    let x = tiny_owned(DataType::Float32, &[1, hidden]);
    let router = tiny_owned(DataType::Float32, &[1, 1]);
    let fc1_packed = tiny_owned(DataType::Uint8, &[1, 16, hidden / 2]);
    let fc1_scales = tiny_owned(DataType::Float32, &[1, 16, hidden / 16]);
    let fc2_packed = tiny_owned(DataType::Uint8, &[1, hidden, 8]);
    let fc2_scales = tiny_owned(DataType::Float32, &[1, hidden, 1]);
    let mut output = tiny_owned(DataType::Float32, &[1, hidden]);

    let result = overflow_test_kernel().execute(
        &[
            x.view(),
            router.view(),
            fc1_packed.view(),
            fc1_scales.view(),
            TensorView::absent(DataType::Float32),
            fc2_packed.view(),
            fc2_scales.view(),
        ],
        &mut [output.view_mut()],
    );

    assert_kernel_failure_contains(result, "input 0 byte count exceeds isize::MAX");
}

#[test]
fn qmoe_rejects_quantized_expert_layout_overflow_before_allocation() {
    let experts = usize::MAX / 16 + 1;
    let x = tiny_owned(DataType::Float32, &[1, 16]);
    let router = tiny_owned(DataType::Float32, &[1, experts]);
    let fc1_packed = tiny_owned(DataType::Uint8, &[experts, 16, 8]);
    let fc1_scales = tiny_owned(DataType::Float32, &[experts, 16, 1]);
    let fc2_packed = tiny_owned(DataType::Uint8, &[experts, 16, 8]);
    let fc2_scales = tiny_owned(DataType::Float32, &[experts, 16, 1]);
    let mut output = tiny_owned(DataType::Float32, &[1, 16]);

    let result = overflow_test_kernel().execute(
        &[
            x.view(),
            router.view(),
            fc1_packed.view(),
            fc1_scales.view(),
            TensorView::absent(DataType::Float32),
            fc2_packed.view(),
            fc2_scales.view(),
        ],
        &mut [output.view_mut()],
    );

    assert_kernel_failure_contains(result, "input 2 element count overflow");
}

#[test]
fn scoped_routed_program_runs_one_snapshot_and_never_publishes_driver_failures() {
    use nxrt_ep_api::routed_execution::{RoutedDriver, RoutedOperation};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    struct Probe {
        mode: usize,
        calls: usize,
    }
    impl RoutedDriver for Probe {
        fn execute(&mut self, operation: RoutedOperation<'_>) -> Result<()> {
            self.calls += 1;
            assert_eq!(operation.routes().selected_experts(), &[0, 2]);
            assert_eq!(operation.routes().route_count(), 4);
            assert_eq!(operation.routes().groups().len(), 2);
            match self.mode {
                1 => return Ok(()),
                2 => return Err(error("injected driver rejection before compute")),
                _ => {}
            }
            use nxrt_ep_api::routed_experts::ExpertGroupIndex as Index;
            match self.mode {
                6 => operation.run_partitions(&[&[Index::new(1)], &[], &[Index::new(0)]])?,
                7 => operation.run_partitions(&[&[Index::new(0)], &[Index::new(2)]])?,
                8 => operation.run_partitions(&[&[Index::new(0)], &[Index::new(0)]])?,
                9 => operation.run_partitions(&[&[Index::new(0)]])?,
                _ => operation.run()?,
            }
            match self.mode {
                3 => Err(error("injected driver rejection after compute")),
                4 => panic!("injected driver unwind after compute"),
                _ => Ok(()),
            }
        }
    }
    const H: usize = 16;
    const E: usize = 4;
    let attrs = attributes(4, 16, 2, true);
    let (graph, node) = model_node(
        "SelectedQuantizedExperts",
        &[
            Some((DataType::Float32, &[2, H])),
            Some((DataType::Float32, &[2, E])),
            Some((DataType::Uint8, &[E, H, H / 2])),
            Some((DataType::Float32, &[E, H, 1])),
            None,
            Some((DataType::Uint8, &[E, H, H / 2])),
            Some((DataType::Float32, &[E, H, 1])),
        ],
        &[2, H],
        &attrs,
    );
    let first = quantize(E, H, H, 4, 16, false);
    let down = quantize(E, H, H, 4, 16, false);
    let x = Owned::f32(&[2, H], &pseudo_random_values(2 * H, 13));
    let router = Owned::f32(&[2, E], &[3., -10., 1., -20., 1., -10., 3., -20.]);
    let w1 = Owned::u8(&[E, H, H / 2], &first.packed);
    let s1 = Owned::f32(&[E, H, 1], &first.scales);
    let w2 = Owned::u8(&[E, H, H / 2], &down.packed);
    let s2 = Owned::f32(&[E, H, 1], &down.scales);
    let inputs = [
        x.view(),
        router.view(),
        w1.view(),
        s1.view(),
        TensorView::absent(DataType::Float32),
        w2.view(),
        s2.view(),
    ];
    let mut expected = Owned::zeros_f32(&[2, H]);
    kernel(&graph, node)
        .unwrap()
        .execute_prepared(&inputs, &mut [expected.view_mut()])
        .unwrap();
    let expected = expected.to_f32();
    for mode in 0..10 {
        let books = crate::kernels::testutil::RecordingGovernor::new_host((2 * H * H * 4) as u64);
        let resources = crate::CpuMemoryResources::new(
            books.weight_memory(nxrt_memory_governor::HolderId::new(13)),
            Default::default(),
        )
        .unwrap();
        let provider = CpuExecutionProvider::with_resources(resources).unwrap();
        let compiled = provider.get_kernel(graph.node(node), &[], 1).unwrap();
        // Governed construction mints a zero-byte authority anchor. Count
        // only this execution's payload attempts and physical returns.
        let issuer_before = (books.claims(), books.releases());
        let program = compiled
            .routed_program()
            .expect("factory declares a routed program");
        let mut output = Owned::f32(&[2, H], &[91.; 2 * H]);
        let metadata = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
            .collect::<Vec<_>>();
        let view = output.view_mut();
        let facts = [nxrt_ep_api::OutputMetadata::from_view(&view)];
        let requirement = compiled
            .workspace_requirement_for_execution(&inputs, &[view], &metadata, &facts, None)
            .unwrap()
            .require_ready()
            .unwrap();
        let mut backing = vec![0u128; (requirement.capacity.minimum() as usize).div_ceil(16)];
        let workspace = (mode != 5).then(|| {
            WorkspaceView::new(
                nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
                backing.len() * 16,
            )
        });
        let mut driver = Probe { mode, calls: 0 };
        let result = catch_unwind(AssertUnwindSafe(|| {
            program.execute_routed(
                &inputs,
                &mut [output.view_mut()],
                nxrt_ep_api::resources::KernelExecutionContext::new(workspace, None),
                &mut driver,
            )
        }));
        assert_eq!(driver.calls, usize::from(mode != 5));
        if mode == 0 || mode == 6 {
            result.unwrap().unwrap();
            assert_eq!(
                output
                    .to_f32()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        } else {
            if mode == 4 {
                assert!(result.is_err());
            } else {
                assert!(result.unwrap().is_err());
            }
            assert_eq!(output.to_f32(), [91.; 2 * H]);
        }
        let claims = books.claims() - issuer_before.0;
        let releases = books.releases() - issuer_before.1;
        assert_eq!(
            claims, releases,
            "mode {mode}: all transient expert grants must be returned"
        );
        assert_eq!(
            nxrt_memory_governor::MemoryAuthority::used(&books, nxrt_memory_api::Tier::Host),
            0
        );
        if [1, 2, 5, 7, 8, 9].contains(&mode) {
            assert_eq!(
                claims, 0,
                "invalid/skipped partition plans must not load any expert"
            );
        } else {
            assert_eq!(
                claims,
                if mode == 6 { 2 } else { 1 },
                "one serial payload allowance per actual coarse partition, not per routed row"
            );
        }
    }
}

#[test]
fn subset_prefetch_loads_only_members_and_joins_before_next_partition() {
    use nxrt_ep_api::{
        routed_execution::{RoutedDriver, RoutedOperation, dispatch_routed},
        routed_experts::{ExpertGroupIndex as Index, ExpertSchedule, RouteDecision},
    };
    use std::{mem::MaybeUninit, num::NonZeroUsize};
    struct Partitioned {
        fail: bool,
    }
    impl RoutedDriver for Partitioned {
        fn execute(&mut self, operation: RoutedOperation<'_>) -> Result<()> {
            if self.fail {
                operation.run_partitions(&[&[Index::new(1)], &[Index::new(0)], &[Index::new(2)]])
            } else {
                operation.run_partitions(&[&[Index::new(1)], &[Index::new(0), Index::new(2)]])
            }
        }
    }
    for fail in [false, true] {
        let decisions = [
            RouteDecision {
                expert: 3,
                weight: 1.,
            },
            RouteDecision {
                expert: 11,
                weight: 1.,
            },
            RouteDecision {
                expert: 41,
                weight: 1.,
            },
        ];
        let mut order = [MaybeUninit::uninit(); 3];
        let mut counts = [0; 42];
        let mut starts = [0; 43];
        let mut active = [0; 42];
        let routes = ExpertRoutes::group(
            &decisions,
            &mut order,
            &mut counts,
            &mut starts,
            &mut active,
            NonZeroUsize::new(1).unwrap(),
        )
        .unwrap();
        let probe = Arc::new(PrefetchDriverProbe::default());
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let result = dispatch_routed(
            &routes,
            &mut |schedule: ExpertSchedule<'_>| {
                for subset in schedule.subsets() {
                    assert_eq!(
                        probe.live.load(Ordering::SeqCst),
                        0,
                        "prior subset must join and retire before advancing"
                    );
                    assert_eq!(subset.counts().len(), subset.groups().len());
                    run_prefetched_expert_groups(
                        subset.groups().map(|g| (g.expert(), g)),
                        |expert| {
                            probe.loaded.lock().unwrap().push(expert);
                            let weight = PrefetchDriverWeight::new(expert, probe.clone());
                            if expert == 41 {
                                ready_tx
                                    .send(())
                                    .map_err(|_| error("subset prefetch observer closed"))?;
                            }
                            Ok(weight)
                        },
                        |expert, group, weight| {
                            assert_eq!(expert, group.expert());
                            assert_eq!(expert, weight.expert);
                            if !fail && expert == 3 {
                                ready_rx.recv_timeout(std::time::Duration::from_secs(5))
                                        .map_err(|_|error("next subset member must load while current member is live"))?;
                                assert_eq!(probe.live.load(Ordering::SeqCst), 2);
                            }
                            if fail && expert == 3 {
                                return Err(error("injected subset body failure"));
                            }
                            probe.computed.lock().unwrap().push(expert);
                            Ok(())
                        },
                    )?;
                }
                Ok(())
            },
            &mut Partitioned { fail },
        );
        assert_eq!(result.is_err(), fail);
        assert_eq!(probe.live.load(Ordering::SeqCst), 0);
        assert_eq!(
            *probe.loaded.lock().unwrap(),
            if fail { vec![11, 3] } else { vec![11, 3, 41] }
        );
        assert_eq!(
            *probe.computed.lock().unwrap(),
            if fail { vec![11] } else { vec![11, 3, 41] }
        );
        assert_eq!(probe.peak.load(Ordering::SeqCst), if fail { 1 } else { 2 });
    }
}

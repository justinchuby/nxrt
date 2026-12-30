use super::*;

fn assigned_whole_provider(
    graph: Graph,
    provider: AcceleratorEp,
) -> Result<crate::InferenceSession> {
    crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_providers(
            crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(Arc::new(provider)),
        )
        .cpu_fallback_provider(cpu_slot(2).provider)
        .placement_control(crate::PlacementControl::new().require_exclusive(EpId(1)))
        .build()
}

#[test]
fn ordered_coverage_decline_builds_only_the_terminal_candidate_after_rollback() {
    for (hetero, configured) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut graph = build_chain(&["Relu", "Abs"]);
        let audit = Arc::new(RegionAudit::default());
        let mut first = AcceleratorEp::new(vec!["Relu"]);
        first.device = DeviceId::cuda(0);
        first.enable_candidate_recovery();
        first.audit = Some(audit.clone());
        // A symbolic output prevents the compatibility split. Both
        // requested providers decline the whole graph.
        if hetero {
            let y = graph.outputs()[0];
            let n = graph.intern_symbol("n");
            graph
                .value_mut(y)
                .set_shape(vec![nxrt_ir::Dim::Symbolic(n)]);
        }
        let before = crate::session_build::IMPLICIT_CPU_FALLBACK_BUILDS.get();
        let fallback = configured.then(|| cpu_slot(2).provider);
        let mut session = crate::session_build::build_ordered_with_mode(
            graph,
            weights(),
            crate::ExecutionProviderOrder::new(Arc::new(first))
                .then(Arc::new(AcceleratorEp::new(vec![]))),
            false,
            hetero,
            fallback,
            None,
            &OnnxLoadLimits::default(),
        )
        .unwrap();
        assert_eq!(
            crate::session_build::IMPLICIT_CPU_FALLBACK_BUILDS.get() - before,
            usize::from(!configured)
        );
        let compiled = audit.compiled.lock().unwrap().clone();
        assert_eq!(
            compiled.len(),
            1,
            "hetero={hetero}, configured={configured}"
        );
        assert_eq!(*audit.drained.lock().unwrap(), compiled);
        assert_eq!(session.device_id(), DeviceId::cpu());
        let exec = session.single().unwrap();
        assert_ne!(exec.instance_id(), compiled[0].0);
        let report = exec.execution_provider_fallback_report().unwrap();
        assert_eq!(report.fallback_provider, exec.provider().name());
        assert_eq!(report.declines.len(), 1);
        assert_eq!(report.declines[0].op_type, "Abs");
        assert_eq!(report.assigned_node_count, 2);
        let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [0., 2., 0., 4.]
        );
        drop(session);
        assert_eq!(*audit.drained.lock().unwrap(), compiled);
    }
}

#[test]
fn coverage_rollback_failure_blocks_both_next_provider_and_fallback() {
    for ordered in [false, true] {
        let mut first = AcceleratorEp::new(vec!["Relu"]);
        first.device = DeviceId::cuda(0);
        first.enable_candidate_recovery();
        first.host_rollback_failure = true;
        let first_audit = Arc::new(RegionAudit::default());
        first.audit = Some(first_audit.clone());
        let other_audit = Arc::new(RegionAudit::default());
        let mut order = crate::ExecutionProviderOrder::new(Arc::new(first));
        if ordered {
            let mut next = AcceleratorEp::new(vec!["Relu", "Abs"]);
            next.audit = Some(other_audit.clone());
            order = order.then(Arc::new(next));
        }
        let mut fallback = AcceleratorEp::new(vec!["Relu", "Abs"]);
        fallback.device = DeviceId::cpu();
        fallback.audit = Some(other_audit.clone());
        let result = crate::session_build::build_ordered_with_mode(
            build_chain(&["Relu", "Abs"]),
            weights(),
            order,
            false,
            false,
            Some(Arc::new(fallback)),
            None,
            &OnnxLoadLimits::default(),
        );
        let Err(error) = result else {
            panic!("failed rollback must stop selection");
        };
        let message = error.to_string();
        assert!(
            message.contains("injected whole Host rollback failure"),
            "{message}"
        );
        assert!(message.contains("Abs"), "{message}");
        assert!(!message.contains("assigned to CPU"), "{message}");
        assert_eq!(first_audit.compiled.lock().unwrap().len(), 1);
        assert!(other_audit.compiled.lock().unwrap().is_empty());
    }
}

#[test]
fn candidate_kernel_probe_is_independent_of_device_and_cannot_override_exclusivity() {
    for (device, probe, exclusive) in [
        (DeviceId::cuda(0), false, false),
        (DeviceId::cuda(0), true, false),
        (DeviceId::new(DeviceType::Mlx, 0), true, false),
        (DeviceId::new(DeviceType::Mlx, 0), true, true),
    ] {
        let mut primary = AcceleratorEp::new(vec!["Relu"]);
        primary.device = device;
        primary.probe_kernels = probe;
        primary.exclusive_host = exclusive;
        let audit = Arc::new(RegionAudit::default());
        primary.audit = Some(audit.clone());
        let result = crate::session_build::build_ordered_with_mode(
            build_chain(&["Relu", "Abs"]),
            weights(),
            crate::ExecutionProviderOrder::new(Arc::new(primary)),
            false,
            false,
            Some(cpu_slot(1).provider),
            None,
            &OnnxLoadLimits::default(),
        );
        let compiled = audit.compiled.lock().unwrap().clone();
        let context = format!("device={device:?}, probe={probe}, exclusive={exclusive}");
        assert_eq!(compiled.len(), usize::from(probe), "{context}");
        let drained = audit.drained.lock().unwrap().clone();
        assert_eq!(drained.len(), 1, "{context}");
        if probe {
            assert_eq!(drained, compiled, "{context}");
        }
        if probe && !exclusive {
            let session = result.unwrap();
            assert_eq!(session.device_id(), DeviceId::cpu(), "{context}");
            let report = session
                .single()
                .unwrap()
                .execution_provider_fallback_report()
                .unwrap();
            assert_eq!(report.declines.len(), 1);
            assert_eq!(report.declines[0].op_type, "Abs");
        } else {
            let error = result.err().expect("no authorized whole retry");
            assert!(error.to_string().contains("Abs"), "{context}: {error}");
        }
    }
}

#[test]
fn ordered_factory_probe_only_retries_a_missing_handler() {
    for missing in [true, false] {
        let mut first = AcceleratorEp::new(vec!["Relu"]);
        first.probe_kernels = true;
        first.missing_leaf_handler = missing;
        first.unavailable_kernel = !missing;
        let mut next = AcceleratorEp::new(vec!["Relu"]);
        let audit = Arc::new(RegionAudit::default());
        next.audit = Some(audit.clone());
        let result = crate::session_build::build_ordered_with_mode(
            build_chain(&["Relu"]),
            weights(),
            crate::ExecutionProviderOrder::new(Arc::new(first)).then(Arc::new(next)),
            false,
            false,
            None,
            None,
            &OnnxLoadLimits::default(),
        );
        if missing {
            let plan = result.unwrap();
            let compiled = audit.compiled.lock().unwrap();
            assert_eq!(compiled.len(), 1);
            assert_eq!(compiled[0].0, plan.instance_id());
        } else {
            let error = result
                .err()
                .expect("an unavailable factory must stop ordered search");
            assert!(
                matches!(&error, SessionError::KernelCreationFailed(failure)
                if matches!(failure.source, nxrt_ep_api::EpError::NotInitialized)
                    && failure.op_type == "Relu" && failure.provider == "accel_ep"),
                "{error}"
            );
            assert!(audit.compiled.lock().unwrap().is_empty());
        }
    }
}

#[test]
fn automatic_recovery_consumes_one_placement_decision() {
    for (configured, implicit) in [(false, false), (false, true), (true, false)] {
        for claimed in [false, true] {
            let mut primary = AcceleratorEp::new(if claimed { vec!["Relu"] } else { vec![] });
            primary.probe_kernels = true;
            primary.implicit_cpu_retry = implicit;
            primary.missing_leaf_handler = claimed;
            let cpu = configured.then(|| cpu_slot(1).provider);
            let builds = crate::session_build::IMPLICIT_CPU_FALLBACK_BUILDS.get();
            let queries = SOURCE_LEAF_DISCOVERY_CALLS.get();
            let result = crate::session_build::build_with_mode(
                build_chain(&["Relu"]),
                weights(),
                Arc::new(primary),
                false,
                true,
                cpu.clone(),
                None,
                &OnnxLoadLimits::default(),
            );
            assert_eq!(
                (
                    crate::session_build::IMPLICIT_CPU_FALLBACK_BUILDS.get() - builds,
                    SOURCE_LEAF_DISCOVERY_CALLS.get() - queries
                ),
                (usize::from(!configured), if claimed { 1 } else { 2 }),
                "configured={configured}, implicit={implicit}, claimed={claimed}"
            );
            if !configured && !implicit {
                let error = result
                    .err()
                    .expect("split discovery cannot authorize replacement");
                assert!(
                    matches!(error, SessionError::OrderedProviderDeclined { .. }),
                    "{error}"
                );
                continue;
            }
            let mut plan = result.unwrap();
            let exec = plan.single().unwrap();
            if let Some(cpu) = cpu {
                assert!(Arc::ptr_eq(exec.provider(), &cpu));
            }
            let report = exec.execution_provider_fallback_report().unwrap();
            assert_eq!(report.declines.len(), 1);
            assert_eq!(report.declines[0].op_type, "Relu");
            let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
            assert_eq!(
                plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [0., 2., 0., 4.]
            );
        }
    }
}

#[test]
fn candidate_kernel_probe_alone_never_synthesizes_a_cpu() {
    for implicit in [false, true] {
        let mut provider = AcceleratorEp::new(vec!["Relu"]);
        provider.probe_kernels = true;
        provider.implicit_cpu_retry = implicit;
        let before = crate::session_build::IMPLICIT_CPU_FALLBACK_BUILDS.get();
        let result = crate::session_build::build_with_mode(
            build_chain(&["Relu", "Abs"]),
            weights(),
            Arc::new(provider),
            false,
            false,
            None,
            None,
            &OnnxLoadLimits::default(),
        );
        let builds = crate::session_build::IMPLICIT_CPU_FALLBACK_BUILDS.get() - before;
        assert_eq!(builds, usize::from(implicit));
        if implicit {
            let session = result.unwrap();
            assert_eq!(session.device_id(), DeviceId::cpu());
            assert!(
                session
                    .single()
                    .unwrap()
                    .execution_provider_fallback_report()
                    .is_some()
            );
        } else {
            let error = result.err().expect("a probe is not fallback consent");
            assert!(error.to_string().contains("Abs"), "{error}");
        }
    }
}

#[test]
fn whole_candidate_adopts_each_scoped_factory_once() {
    for (ordered, strict) in [(false, false), (false, true), (true, false)] {
        let audit = Arc::new(RegionAudit::default());
        let mut provider = AcceleratorEp::new(vec!["Relu", "Neg"]);
        provider.device = DeviceId::cuda(0);
        provider.enable_candidate_recovery();
        provider.audit = Some(audit.clone());
        let mut order = crate::ExecutionProviderOrder::new(Arc::new(provider));
        if ordered {
            order = order.then(cpu_slot(1).provider);
        }
        let mut graph = build_chain(&["Relu", "Neg"]);
        let constant = graph.create_named_value("constant", DataType::Float32, static_shape([1]));
        graph.set_initializer(
            constant,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                42f32.to_ne_bytes().to_vec(),
            ))),
        );
        graph.add_output(constant);
        let mut session = crate::session_build::build_ordered_with_mode(
            graph,
            weights(),
            order,
            strict,
            false,
            Some(cpu_slot(2).provider),
            None,
            &OnnxLoadLimits::default(),
        )
        .unwrap();
        assert_eq!(session.device_id(), DeviceId::cuda(0));
        let scope = audit.compiled.lock().unwrap().clone();
        // The ordered search retains its source. Only an automatic
        // candidate that can actually rebind needs a fallback snapshot.
        assert_eq!(
            audit.initializer_owners.load(Ordering::Relaxed),
            if strict { 1 } else { 2 },
            "ordered={ordered}, strict={strict}"
        );
        assert_eq!(scope.len(), 2, "ordered={ordered}, strict={strict}");
        assert_eq!(scope[0], scope[1]);
        assert_eq!(scope[0].0, session.instance_id());
        for values in [[1., -2., 3., -4.], [-5., 4., -3., 2.]] {
            let x = Tensor::from_f32(&[4], &values).unwrap();
            let y = session.run(&[("x", &x)]).unwrap();
            assert_eq!(y[0].to_vec_f32(), values.map(|n| -n.max(0.)));
        }
        assert_eq!(*audit.compiled.lock().unwrap(), scope);
        drop(session);
        assert_eq!(*audit.drained.lock().unwrap(), [scope[0]]);
    }
}

#[test]
fn assigned_whole_region_uses_one_scoped_kernel_factory() {
    let audit = Arc::new(RegionAudit::default());
    let mut provider = AcceleratorEp::new(vec!["Relu"]);
    provider.device = DeviceId::cuda(0);
    provider.enable_candidate_recovery();
    provider.audit = Some(audit.clone());
    let session = assigned_whole_provider(build_chain(&["Relu"]), provider).unwrap();
    assert_eq!(session.device_id(), DeviceId::cuda(0));
    assert!(session.execution_provider_fallback_report().is_none());
    let compiled = audit.compiled.lock().unwrap().clone();
    assert_eq!(compiled.len(), 1);
    assert_eq!(compiled[0].0, session.exec.instance_id());
    drop(session);
    assert_eq!(*audit.drained.lock().unwrap(), compiled);
}

#[test]
fn assigned_whole_region_cannot_reopen_placement_after_a_factory_miss() {
    for device in [DeviceId::new(DeviceType::Mlx, 0), DeviceId::cuda(0)] {
        let mut provider = AcceleratorEp::new(vec!["Relu"]);
        provider.device = device;
        provider.enable_candidate_recovery();
        provider.missing_leaf_handler = true;
        let error = assigned_whole_provider(build_chain(&["Relu"]), provider)
            .err()
            .expect("an exclusive placement must not run the selected region on CPU");
        assert!(
            matches!(&error, SessionError::KernelCreationFailed(failure)
            if failure.provider == "accel_ep" && failure.op_type == "Relu"
                && failure.node.contains("graph/node#")
                && matches!(failure.source, nxrt_ep_api::EpError::NoEpForOp { opset: 29, .. })),
            "{device:?}: {error}"
        );
    }
}

#[test]
fn assigned_whole_region_checks_unproduced_device_outputs_without_a_factory_probe() {
    let mut graph = build_chain(&["Relu"]);
    let text = graph.create_named_value("passthrough", DataType::String, static_shape([4]));
    graph.add_input(text);
    graph.add_output(text);
    let audit = Arc::new(RegionAudit::default());
    let mut provider = AcceleratorEp::new(vec!["Relu"]);
    provider.device = DeviceId::cuda(0);
    provider.enable_candidate_recovery();
    provider.audit = Some(audit.clone());
    let error = assigned_whole_provider(graph, provider)
        .err()
        .expect("a managed string output cannot be assigned to a Device")
        .to_string();
    assert!(
        error.contains("passthrough") && error.contains("no device representation"),
        "{error}"
    );
    assert!(audit.compiled.lock().unwrap().is_empty());
}

#[test]
fn assigned_region_does_not_probe_a_second_cuda_factory_before_compilation() {
    let audit = Arc::new(RegionAudit::default());
    let mut provider = AcceleratorEp::new(vec!["Relu"]);
    provider.device = DeviceId::new(DeviceType::Cuda, 0);
    provider.enable_candidate_recovery();
    provider.audit = Some(audit.clone());
    let providers = vec![
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(provider),
        },
        cpu_slot(1),
    ];
    let limits = OnnxLoadLimits::default();
    let graph = build_chain(&["Relu", "Neg"]);
    let plan = plan(&graph, &providers, &limits).unwrap();
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[1].provider,
        None,
        &limits,
    )
    .unwrap();
    let initial = executor
        .native_regions()
        .map(|e| e.cache_stats().misses)
        .collect::<Vec<_>>();
    let x = Tensor::from_f32(&[4], &[1.; 4]).unwrap();
    let error = executor
        .run_inputs(
            RegionInputs::ScopedHost(&[("x", x.borrow_host().unwrap())]),
            None,
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("scoped input 'x'")
            && error.contains("synchronous Host access in Native executor 0"),
        "{error}"
    );
    assert!(error.contains("run_host_inputs"), "{error}");
    assert!(
        executor
            .native_regions()
            .map(|e| e.cache_stats().misses)
            .eq(initial)
    );
    let compiled = audit.compiled.lock().unwrap().clone();
    assert_eq!(compiled.len(), 1);
    assert_eq!(
        compiled[0].0,
        executor.native_regions().next().unwrap().instance_id()
    );
    drop(executor);
    assert_eq!(*audit.drained.lock().unwrap(), compiled);
}

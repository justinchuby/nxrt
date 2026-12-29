use super::*;

#[test]
fn fixed_device_policy_defers_admission_to_assigned_regions() {
    {
        check_fixed_device_policy_defers_admission();
    }
}

fn check_fixed_device_policy_defers_admission() {
    use crate::PlacementRationale;

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "exclusive-device-cover",
        "plugin_ordered_regions.c",
    );
    let (plugin, ledger, stats) = deferred_region_provider(path, "ordered");
    let plugin = Arc::new(plugin.with_mixed_device_placement(0).unwrap());
    let probes = ProbeLog::default();
    let mut earlier = AcceleratorEp::new(vec!["Relu"]);
    earlier.probes = Some(probes.clone());
    let order = crate::ExecutionProviderOrder::new(Arc::new(earlier)).then(plugin);
    let build = |graph, control| {
        crate::InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_providers(order.clone())
            .placement_control(control)
            .build()
    };
    let (mut graph, first) = deferred_device_graph();
    let intermediate = graph.outputs()[0];
    let output = graph.create_named_value("z", DataType::Float32, static_shape([1]));
    let mut node = Node::new(
        NodeId(0),
        "Deferred",
        vec![Some(intermediate)],
        vec![output],
    );
    node.set_domain("fixture");
    let second = graph.insert_node(node);
    graph.set_outputs(vec![output]);

    let slot = EpId(1);
    let exclusive = PlacementControl::new().require_exclusive(slot);
    let pins = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([first, second].into()), slot);
    let split = pins
        .clone()
        .pin_region(crate::RegionSelector::Nodes([second].into()), EpId(0));
    let mixed = crate::session_build::hetero_placement_env_enabled(true);
    let partial =
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([first].into()), slot);
    for unfixed in [PlacementControl::new(), split.clone()]
        .into_iter()
        .chain(mixed.then_some(partial.clone()))
    {
        let undecided = build(graph.clone(), unfixed);
        assert!(matches!(undecided, Err(SessionError::UnsupportedOp { .. })));
        assert!(
            !probes.lock().unwrap().is_empty(),
            "partial or split Device pins still require the existing placement path"
        );
        probes.lock().unwrap().clear();
    }
    let rejected = build(graph.clone(), exclusive.clone().max_device_bytes(slot, 1));
    assert!(
        rejected.is_err(),
        "the deferred route cannot bypass a finite budget"
    );
    assert_eq!(stats()[3], 0);

    let mut symbolic = graph.clone();
    let dim = symbolic.intern_symbol("dynamic_output");
    symbolic.value_mut(output).set_shape(vec![dim.into()]);
    let error = build(symbolic, exclusive.clone())
        .err()
        .expect("an authored Device cover needs fixed public geometry");
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("(z) has unknown rank or symbolic shape")),
        "{error}"
    );
    assert_eq!(stats()[3], 0);

    let mut incomplete = graph.clone();
    incomplete.node_mut(second).set_op_type("Relu");
    incomplete.node_mut(second).set_domain("");
    let device = DeviceId::new(DeviceType::Custom(42), 7);
    for (control, rationale) in [
        (
            exclusive
                .clone()
                .latency_vs_memory_bias(0.0)
                .kv_placement(crate::KvPlacementPreference::HostDynamic),
            PlacementRationale::ExclusiveRequirement,
        ),
        (exclusive, PlacementRationale::ExclusiveRequirement),
        (
            PlacementControl::new().exclude_ep(EpId(0)),
            PlacementRationale::ExcludedEpFallback {
                excluded_ep: EpId(0),
            },
        ),
        (
            pins,
            PlacementRationale::PinnedByCaller {
                selector: "Nodes(2 nodes)".into(),
            },
        ),
        (
            split.phase_override(
                crate::PhaseKind::General,
                crate::PhasePlacementOverride {
                    pinned_regions: vec![(
                        crate::RegionSelector::TopologicalSlice { start: 0, end: 2 },
                        slot,
                    )],
                    ..Default::default()
                },
            ),
            PlacementRationale::PinnedByCaller {
                selector: "TopologicalSlice(0..2)".into(),
            },
        ),
        (
            PlacementControl::new().phase_override(
                crate::PhaseKind::General,
                crate::PhasePlacementOverride {
                    excluded_eps: [EpId(0)].into(),
                    ..Default::default()
                },
            ),
            PlacementRationale::ExcludedEpFallback {
                excluded_ep: EpId(0),
            },
        ),
    ] {
        let before = stats()[3];
        let mut session = build(graph.clone(), control.clone())
            .unwrap_or_else(|error| panic!("a hard Device owner owns region admission: {error}"));
        let report = session.placement_plan().unwrap();
        assert!(report.total_estimated_time.is_none());
        assert!(!report.has_lower_bound_estimates);
        let compiled = session.heterogeneous_plan().unwrap();
        assert_eq!(report.partitions.len(), compiled.partitions.len());
        assert!(std::ptr::eq(&report.heterogeneous, compiled));
        for (index, (record, region)) in report
            .partitions
            .iter()
            .zip(&compiled.partitions)
            .enumerate()
        {
            assert_eq!(record.partition_index, index);
            assert_eq!(record.device, device);
            assert_eq!(record.ep, slot);
            assert_eq!(record.nodes, region.nodes);
            assert_eq!(record.rationale, rationale);
            assert_eq!(record.activation_bytes, 8);
            assert_eq!(record.weight_bytes, 0);
            assert_eq!(record.estimated_compute_cost, None);
        }
        assert_eq!(report.ep_summaries[1].partition_count, 2);
        assert_eq!(report.ep_summaries[1].assigned_activation_bytes, 8);
        let second_graph = report.isolate_partition(session.graph(), 1).unwrap();
        assert_eq!(second_graph.num_nodes(), 1);
        assert_eq!(
            second_graph.value(second_graph.inputs()[0]).name.as_deref(),
            graph.value(intermediate).name.as_deref()
        );
        assert_eq!(
            report
                .ep_summaries
                .iter()
                .find(|summary| summary.ep == slot)
                .unwrap()
                .device,
            device
        );
        for node in [first, second] {
            assert_eq!(report.heterogeneous.node_placement[&node], slot);
        }
        let cover = session.heterogeneous_plan().unwrap();
        assert_eq!(cover.partitions.len(), 2);
        assert!(
            cover
                .partitions
                .iter()
                .all(|region| region.ep == slot && region.is_compiled_device())
        );
        assert!(cover.transfers.is_empty());
        let x = Tensor::from_f32(&[1], &[3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [5.]);
        drop(session);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

        let error = build(incomplete.clone(), control)
            .err()
            .expect("an incomplete cover must not advance to the earlier provider");
        assert!(
            matches!(
                error,
                SessionError::Optimize(
                    nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
                )
            ),
            "{error}"
        );
        assert_eq!(stats()[3] - before, 2);
        assert!(probes.lock().unwrap().is_empty());
    }
    if !mixed {
        // One pinned Device fixes ownership of both calls when splitting is disabled.
        let before = stats()[3];
        let mut session = build(graph, partial).unwrap();
        let report = session.placement_plan().unwrap();
        assert!(matches!(
            report.partitions[0].rationale,
            PlacementRationale::PinnedByCaller { .. }
        ));
        assert_eq!(
            report.partitions[1].rationale,
            PlacementRationale::HomogeneousPinRequirement
        );
        let cover = session.heterogeneous_plan().unwrap();
        assert_eq!(cover.partitions.len(), 2);
        assert!(
            cover
                .partitions
                .iter()
                .all(|part| part.ep == slot && part.is_compiled_device())
        );
        assert_eq!(stats()[3] - before, 2);
        assert!(probes.lock().unwrap().is_empty());
        let x = Tensor::from_f32(&[1], &[3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [5.]);
        drop(session);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

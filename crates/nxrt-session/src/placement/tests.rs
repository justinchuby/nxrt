use super::*;
use nxrt_cost_model::{
    DeviceProfile, DynamicShapeSupport, MeasuredLinkState, MemoryBandwidth, QuantizationFormat,
    TransferProfile,
};
use nxrt_ep_api::{
    DeviceBuffer, EpConfig, EpError, Fence, Kernel, KernelMatch, Result as EpResult,
};
use nxrt_ir::{
    DataType, DeviceType, Dim, Node, Shape, TensorData, TensorLayout, WeightRef, static_shape,
};
use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};

#[test]
fn cover_cost_comparison_keeps_priority_for_ties_and_lower_bounds() {
    let cover = |total| LoweredCoverCost {
        regions: Vec::new(),
        transfers: Vec::new(),
        public_device_copies: Vec::new(),
        total,
    };
    let priority = cover(Some(Cost::estimate(Duration::from_micros(20), 8)));
    let tied = cover(Some(Cost::estimate(Duration::from_micros(20), 4)));
    let optimistic = cover(Some(Cost::lower_bound(Duration::from_micros(1), 4)));
    assert!(!tied.is_cheaper_than(&priority));
    assert!(!optimistic.is_cheaper_than(&priority));
    assert!(!priority.is_cheaper_than(&optimistic));
}
struct MockEp {
    name: String,
    device: DeviceId,
    supported_ops: BTreeSet<String>,
    compiled_regions_only: bool,
}

impl MockEp {
    fn new(name: &str, device: DeviceId, ops: &[&str]) -> Arc<Self> {
        Arc::new(Self {
            name: name.to_string(),
            device,
            supported_ops: ops.iter().map(|s| (*s).to_string()).collect(),
            compiled_regions_only: false,
        })
    }
}

impl ExecutionProvider for MockEp {
    fn independent_regions(&self) -> Option<nxrt_ep_api::source_region::IndependentRegions<'_>> {
        (!self.compiled_regions_only)
            .then(|| nxrt_ep_api::source_region::IndependentRegions::from_kernel_registry(self))
    }

    fn name(&self) -> &str {
        &self.name
    }
    fn device_type(&self) -> DeviceType {
        self.device.device_type
    }
    fn device_id(&self) -> DeviceId {
        self.device
    }
    fn initialize(&mut self, _config: &EpConfig) -> EpResult<()> {
        Ok(())
    }
    fn shutdown(&mut self) -> EpResult<()> {
        Ok(())
    }
    fn supports_op(
        &self,
        op: &Node,
        _opset: u64,
        _shapes: &[Shape],
        _input_dtypes: &[DataType],
        _layouts: &[TensorLayout],
    ) -> KernelMatch {
        if self.supported_ops.contains(&op.op_type) {
            KernelMatch::Supported {
                cost: nxrt_ep_api::Cost::default(),
                workspace_planning: nxrt_ep_api::WorkspacePlanning::None,
                required_input_layouts: None,
                output_layouts: Vec::new(),
            }
        } else {
            KernelMatch::unsupported(format!("{} declines {}", self.name, op.op_type))
        }
    }
    fn get_kernel(
        &self,
        _op: &Node,
        _shapes: &[Vec<usize>],
        _opset: u64,
    ) -> EpResult<Box<dyn Kernel>> {
        Err(EpError::NotInitialized)
    }
    fn allocate(&self, _size: usize, _alignment: usize) -> EpResult<DeviceBuffer> {
        Err(EpError::NotInitialized)
    }
    fn deallocate(&self, _buffer: DeviceBuffer) -> EpResult<()> {
        Ok(())
    }
    fn copy(&self, _src: &DeviceBuffer, _dst: &mut DeviceBuffer, _size: usize) -> EpResult<()> {
        Ok(())
    }
    fn copy_async(
        &self,
        _src: &DeviceBuffer,
        _dst: &mut DeviceBuffer,
        _size: usize,
    ) -> EpResult<Fence> {
        Ok(Fence::default())
    }
    fn sync(&self) -> EpResult<()> {
        Ok(())
    }
}

#[test]
fn provider_declared_region_only_placement_does_not_probe_leaf_kernels() {
    let (graph, first, second) = make_two_matmul_graph(1, 16, 16);
    let mut compiler = MockEp::new("region compiler", DeviceId::cpu(), &["MatMul"]);
    Arc::get_mut(&mut compiler).unwrap().compiled_regions_only = true;
    let planner = PlacementPlanner::new(vec![
        EpCandidate::from_provider(EpId(0), compiler),
        EpCandidate::from_provider(EpId(1), MockEp::new("legacy", DeviceId::cpu(), &["MatMul"])),
    ]);
    let before = SCORED_SOURCE_LEAF_PROBES.get();
    let plan = planner
        .plan(&graph, None, &OnnxLoadLimits::default())
        .unwrap();
    assert_eq!(SCORED_SOURCE_LEAF_PROBES.get() - before, 2);
    assert_eq!(plan.heterogeneous.node_placement[&first], EpId(1));
    assert_eq!(plan.heterogeneous.node_placement[&second], EpId(1));
    assert!(
        plan.summary()
            .contains("region compiler requires a closed source region")
    );
}

#[test]
fn public_placement_admits_closed_offers_without_granting_standalone_kernels() {
    let (mut graph, first, second) = make_two_matmul_graph(1, 16, 16);
    let limits = OnnxLoadLimits::default();
    let weights = Arc::new(WeightStore::new());
    let cpu = nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(Default::default())
        .unwrap()
        .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
            weights, limits,
        )));
    let candidates = [
        EpCandidate::from_provider(EpId(3), Arc::new(cpu)),
        EpCandidate::from_provider(EpId(1), MockEp::new("legacy", DeviceId::cpu(), &["MatMul"])),
    ];
    let planner = PlacementPlanner::new(candidates.to_vec());
    let before = SCORED_SOURCE_LEAF_PROBES.get();
    let plan = planner.plan(&graph, None, &limits).unwrap();
    assert_eq!(SCORED_SOURCE_LEAF_PROBES.get() - before, 2);
    for node in [first, second] {
        assert_eq!(plan.heterogeneous.node_placement[&node], EpId(1));
    }
    assert!(plan.summary().contains("requires a closed source region"));

    let pinned = PlacementPlanner::new(candidates.to_vec()).with_control(
        PlacementControl::new().pin_region(RegionSelector::Nodes([first].into()), EpId(3)),
    );
    // The pinned node can run as part of the complete CPU claim.
    // Supplying no store still allows inline initializers.
    let assert_cpu_cover = |planner: &PlacementPlanner| {
        let before = SCORED_SOURCE_LEAF_PROBES.get();
        let report = planner.plan(&graph, None, &limits).unwrap();
        assert!(report.heterogeneous.is_compiled_host_cover());
        let [region] = report.heterogeneous.partitions.as_slice() else {
            panic!("expected one closed MatMul region")
        };
        assert_eq!(region.ep, EpId(3));
        assert_eq!(region.nodes, [first, second]);
        assert_eq!(region.outputs, graph.outputs());
        assert_eq!(SCORED_SOURCE_LEAF_PROBES.get(), before);
    };
    assert_cpu_cover(&pinned);

    let excluded = PlacementPlanner::new(candidates.to_vec())
        .with_control(PlacementControl::new().exclude_ep(EpId(3)))
        .plan(&graph, None, &limits)
        .unwrap();
    let summary = excluded.summary();
    assert!(summary.contains("EpId(3) excluded by caller"));
    assert!(!summary.contains("requires a closed source region"));

    let single = PlacementPlanner::new(vec![candidates[0].clone()]);
    assert_cpu_cover(&single);

    graph.set_opset_import("fixture", 1);
    graph.node_mut(first).set_domain("fixture");
    let before = SCORED_SOURCE_LEAF_PROBES.get();
    let plan = planner.plan(&graph, None, &limits).unwrap();
    assert_eq!(SCORED_SOURCE_LEAF_PROBES.get() - before, 2);
    for node in [first, second] {
        assert_eq!(plan.heterogeneous.node_placement[&node], EpId(1));
    }
    assert!(plan.summary().contains("requires a closed source region"));
    let before = SCORED_SOURCE_LEAF_PROBES.get();
    let error = pinned.plan(&graph, None, &limits).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("no compatible closed Host offer"),
        "{message}"
    );
    assert!(message.contains("fixture::MatMul"), "{message}");
    assert!(message.contains("pinned to EpId(3)"), "{message}");
    assert_eq!(SCORED_SOURCE_LEAF_PROBES.get(), before);
}

fn zero_weight(dtype: DataType, dims: Vec<usize>) -> WeightRef {
    let elems: usize = dims.iter().product();
    let bytes = tensor_storage_bytes(dtype, elems as u64) as usize;
    WeightRef::Inline(Arc::new(TensorData::from_raw(
        dtype,
        dims,
        vec![0u8; bytes],
    )))
}

fn make_two_matmul_graph(seq_len: usize, k: usize, n: usize) -> (Graph, NodeId, NodeId) {
    let mut g = Graph::new();
    g.set_opset_import("", 21);
    let x = g.create_named_value("x", DataType::Float16, static_shape([1, seq_len, k]));
    g.add_input(x);
    let w1 = g.create_named_value("w1", DataType::Float16, static_shape([k, n]));
    g.set_initializer(w1, zero_weight(DataType::Float16, vec![k, n]));
    let h = g.create_named_value("h", DataType::Float16, static_shape([1, seq_len, n]));
    let n1 = g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w1)],
        vec![h],
    ));
    let w2 = g.create_named_value("w2", DataType::Float16, static_shape([n, n]));
    g.set_initializer(w2, zero_weight(DataType::Float16, vec![n, n]));
    let y = g.create_named_value("y", DataType::Float16, static_shape([1, seq_len, n]));
    let n2 = g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(h), Some(w2)],
        vec![y],
    ));
    g.add_output(y);
    (g, n1, n2)
}

#[test]
fn standalone_region_prices_one_dispatch_per_final_cut() {
    let (graph, _, _) = make_two_matmul_graph(128, 512, 512);
    let (mut candidates, _) = calibrated_accel_and_cpu();
    candidates.truncate(1);
    let plan = |dispatch| {
        let mut slots = candidates.clone();
        slots[0].hardware_profile.dispatch_overhead = dispatch;
        PlacementPlanner::new(slots)
            .plan(&graph, None, &OnnxLoadLimits::default())
            .unwrap()
    };
    let baseline = plan(Some(Duration::ZERO));
    assert_eq!(baseline.partitions.len(), 1);
    assert_eq!(baseline.partitions[0].nodes.len(), 2);
    let kernels = baseline.partitions[0].estimated_compute_cost.unwrap();
    assert!(!kernels.is_lower_bound);
    let latency = Duration::from_micros(700);
    let priced = plan(Some(latency));
    assert_eq!(priced.total_estimated_time, Some(kernels.time + latency));
    assert_eq!(
        priced.partitions[0].estimated_compute_cost,
        Some(Cost::estimate(kernels.time + latency, kernels.memory_bytes))
    );
    let unmeasured = plan(None);
    assert!(unmeasured.has_lower_bound_estimates);
    assert_eq!(
        unmeasured.partitions[0].estimated_compute_cost,
        Some(Cost::lower_bound(kernels.time, kernels.memory_bytes))
    );
    let overflow = plan(Some(Duration::MAX));
    assert_eq!(overflow.partitions[0].estimated_compute_cost, None);
    assert_eq!(overflow.total_estimated_time, None);
}

#[test]
fn standalone_region_amortizes_dispatch_across_the_complete_cover() {
    let (graph, first, _) = make_two_matmul_graph(128, 512, 512);
    let latency = PlacementControl::new().latency_vs_memory_bias(1.0);
    let plan = |dispatch, control| {
        let (mut candidates, model) = calibrated_accel_and_cpu();
        // Same compute and bandwidth. Each launch saves 7 us on the accelerator.
        candidates[1].hardware_profile.device_profile =
            candidates[0].hardware_profile.device_profile.clone();
        candidates[1]
            .hardware_profile
            .device_profile
            .launch_overhead = Some(Duration::from_micros(12));
        candidates[0].hardware_profile.dispatch_overhead = Some(Duration::from_micros(dispatch));
        PlacementPlanner::new(candidates)
            .with_cost_model(model)
            .with_control(control)
            .plan(&graph, None, &OnnxLoadLimits::default())
            .unwrap()
    };
    let cheaper = plan(10, latency.clone());
    assert_eq!(cheaper.partitions.len(), 1);
    assert_eq!(cheaper.partitions[0].ep, EpId(0));
    assert!(cheaper.selected_by_region_cost);
    for keep in [
        plan(14, latency.clone()),
        plan(20, latency.clone()),
        plan(10, latency.clone().max_device_bytes(EpId(0), 1)),
        plan(
            10,
            latency.pin_region(RegionSelector::Nodes([first].into()), EpId(1)),
        ),
    ] {
        assert_eq!(keep.partitions.len(), 1);
        assert_eq!(keep.partitions[0].ep, EpId(1));
        assert!(!keep.selected_by_region_cost);
    }
}

#[test]
fn standalone_region_uses_model_dispatch_at_graph_entry() {
    let (graph, _, _) = make_two_matmul_graph(128, 512, 512);
    let (mut candidates, mut model) = calibrated_accel_and_cpu();
    candidates[0].hardware_profile.dispatch_overhead = None;
    candidates[1].hardware_profile.dispatch_overhead = Some(Duration::ZERO);
    let device = DeviceKey::from(candidates[0].provider.device_id());
    model.set_hardware_profile(
        device,
        candidates[0]
            .hardware_profile
            .clone()
            .with_dispatch_overhead(Duration::from_millis(20)),
    );
    let plan = PlacementPlanner::new(candidates)
        .with_cost_model(model)
        .with_control(PlacementControl::new().latency_vs_memory_bias(1.0))
        .plan(&graph, None, &OnnxLoadLimits::default())
        .unwrap();
    assert_eq!(plan.partitions[0].ep, EpId(1));
    assert_eq!(plan.partitions.len(), 1);
}

#[test]
fn finalized_legacy_plan_reports_uncalibrated_same_device_copy() {
    let (graph, first_node, second_node) = make_two_matmul_graph(1, 4, 4);
    let device = DeviceId::cpu();
    let slots = [
        ProviderPlacement {
            ep: EpId(0),
            provider: MockEp::new("first", device, &["MatMul"]),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: MockEp::new("second", device, &["MatMul"]),
        },
    ];
    let mut profile = DeviceProfile::new("cpu");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let mut model = PlacementCostModel::new();
    model.set_device_profile(DeviceKey::cpu(), profile);
    let candidates = slots
        .iter()
        .map(|slot| {
            EpCandidate::new(
                slot.ep,
                slot.provider.clone(),
                EpHardwareProfile::from_device_profile(DeviceProfile::new("cpu candidate")),
            )
        })
        .collect::<Vec<_>>();
    let control = PlacementControl::new()
        .pin_region(RegionSelector::Nodes(BTreeSet::from([first_node])), EpId(0))
        .pin_region(
            RegionSelector::Nodes(BTreeSet::from([second_node])),
            EpId(1),
        );
    let plan = PlacementPlanner::new(candidates)
        .with_control(control)
        .with_cost_model(model)
        .plan(&graph, None, &OnnxLoadLimits::default())
        .unwrap();
    let cover = &plan.heterogeneous;
    assert_eq!(cover.partitions.len(), 2);
    assert_eq!(cover.transfers.len(), 1);
    assert!(plan.partitions[1].estimated_transfer_in_cost.is_none());
    assert!(plan.total_estimated_time.is_none());
}

#[test]
fn shared_inbound_transfer_is_charged_once_or_reported_as_unknown() {
    for (symbolic, has_link) in [(false, true), (true, true), (false, false)] {
        let (mut candidates, calibrated) = calibrated_accel_and_cpu();
        let [accel, cpu] = candidates.as_mut_slice() else {
            panic!("expected accelerator and CPU");
        };
        accel.provider = MockEp::new("accel", accel.provider.device_id(), &["Add", "Abs"]);
        accel.hardware_profile.dynamic_shape_support = DynamicShapeSupport::Full;
        cpu.provider = MockEp::new("cpu", cpu.provider.device_id(), &["Relu"]);
        let accel_ep = accel.ep;

        let mut graph = Graph::new();
        graph.set_opset_import("", 21);
        let shape = if symbolic {
            vec![Dim::Symbolic(graph.intern_symbol("rows")), Dim::Static(64)]
        } else {
            static_shape([1, 64])
        };
        let x = graph.create_named_value("x", DataType::Float16, shape.clone());
        let shared = graph.create_named_value("shared", DataType::Float16, shape.clone());
        graph.add_input(x);
        graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![shared]));
        for (name, op, inputs) in [
            ("sum", "Add", vec![Some(shared), Some(shared)]),
            ("abs", "Abs", vec![Some(shared)]),
        ] {
            let out = graph.create_named_value(name, DataType::Float16, shape.clone());
            graph.insert_node(Node::new(NodeId(0), op, inputs, vec![out]));
            graph.add_output(out);
        }
        let model = if has_link {
            calibrated
        } else {
            PlacementCostModel::new()
        };
        let planner = PlacementPlanner::new(candidates).with_cost_model(model);
        let plan = planner
            .plan(&graph, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(plan.heterogeneous.transfers.len(), 1);
        assert!(
            plan.partitions
                .iter()
                .all(|part| part.estimated_compute_cost.is_some())
        );
        let inbound: Vec<_> = plan
            .partitions
            .iter()
            .filter(|part| part.ep == accel_ep)
            .map(|part| part.estimated_transfer_in_cost)
            .collect();
        assert_eq!(inbound.len(), 2);
        assert_eq!(inbound[1], Some(Cost::zero()));
        let lowered = planner
            .lowered_cover_cost(&graph, &plan.heterogeneous)
            .unwrap();
        assert!(
            lowered.regions.iter().all(Option::is_none),
            "legacy leaves report no lowered work"
        );
        assert_eq!(lowered.transfers, [inbound[0]]);
        assert_eq!(lowered.total, None);
        if has_link && !symbolic {
            assert_eq!(inbound[0].unwrap().memory_bytes, 128);
            assert!(plan.total_estimated_time.is_some());
        } else {
            assert!(inbound[0].is_none());
            assert!(plan.total_estimated_time.is_none());
        }
    }
}

#[test]
fn region_cost_prices_same_device_and_unified_host_copies_before_selection() {
    let (graph, first, second) = make_two_matmul_graph(64, 128, 128);
    for destination in [DeviceId::cpu(), DeviceId::new(DeviceType::Mlx, 0)] {
        let (mut candidates, _) = calibrated_accel_and_cpu();
        let fast = &mut candidates[0];
        fast.provider = MockEp::new("fast", destination, &["MatMul"]);
        fast.hardware_profile.memory_topology = MemoryTopology::UnifiedHost;
        fast.hardware_profile.preferred_quantization.clear();
        let fast_ep = fast.ep;
        // A third, unmeasured link must not erase the comparison
        // between the local route and the measured crossing.
        let mut unknown = fast.clone();
        unknown.ep = EpId(2);
        unknown.provider = MockEp::new(
            "unknown",
            DeviceId::new(DeviceType::Custom(2), 0),
            &["MatMul"],
        );
        candidates.push(unknown);
        let local = candidates[1].ep;
        candidates[1]
            .hardware_profile
            .device_profile
            .compute_throughput
            .set(DataType::Float16, 1.0e9);
        let control = PlacementControl::new()
            .pin_region(RegionSelector::Nodes(BTreeSet::from([first])), local)
            .latency_vs_memory_bias(1.0);
        for (bandwidth, expected) in [(Some(1.0e6), local), (None, local), (Some(32.0e9), fast_ep)]
        {
            let mut model = PlacementCostModel::new();
            model.set_transfer_profile(
                DeviceKey::cpu(),
                DeviceKey::from(destination),
                TransferProfile {
                    latency_base: Some(Duration::from_micros(1)),
                    pinned_bandwidth: Some(32.0e9),
                    pageable_bandwidth: bandwidth,
                    ..TransferProfile::unknown()
                },
            );
            let plan = PlacementPlanner::new(candidates.clone())
                .with_control(control.clone())
                .with_cost_model(model)
                .plan(&graph, None, &OnnxLoadLimits::default())
                .unwrap();
            assert_eq!(plan.heterogeneous.node_placement[&first], local);
            assert_eq!(
                plan.heterogeneous.node_placement[&second], expected,
                "{destination:?} {bandwidth:?}"
            );
            assert_eq!(
                plan.heterogeneous.transfers.len(),
                usize::from(expected == fast_ep)
            );
            if expected == fast_ep {
                let tail = plan.partitions.last().unwrap();
                assert_eq!(
                    tail.estimated_transfer_in_cost.unwrap().memory_bytes,
                    64 * 128 * 2
                );
            }
        }
    }
}

#[test]
fn region_cost_only_charges_the_first_selected_destination_for_fanout() {
    let (mut candidates, _) = calibrated_accel_and_cpu();
    let device = candidates[0].provider.device_id();
    let fast = candidates[0].ep;
    let cpu = candidates[1].ep;
    candidates[0].provider = MockEp::new("fast", device, &["Abs", "Add"]);
    candidates[0]
        .hardware_profile
        .preferred_quantization
        .clear();
    candidates[1].provider = MockEp::new("cpu", DeviceId::cpu(), &["Relu", "Add"]);
    candidates[1]
        .hardware_profile
        .device_profile
        .memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e8)]);
    let mut model = PlacementCostModel::new();
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::from(device),
        TransferProfile {
            latency_base: Some(Duration::from_millis(20)),
            pinned_bandwidth: Some(32.0e9),
            ..TransferProfile::unknown()
        },
    );
    for pinned in [None, Some(false), Some(true)] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 21);
        let shape = static_shape([1, 65536]);
        let input = graph.create_named_value("x", DataType::Float16, shape.clone());
        let shared = graph.create_named_value("shared", DataType::Float16, shape.clone());
        graph.add_input(input);
        graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(input)],
            vec![shared],
        ));
        let mut control = PlacementControl::new();
        if let Some(pin) = pinned {
            let out = graph.create_named_value("abs", DataType::Float16, shape.clone());
            let abs = graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(shared)], vec![out]));
            graph.add_output(out);
            if pin {
                control = control.pin_region(RegionSelector::Nodes(BTreeSet::from([abs])), fast);
            }
        }
        let mut adds = Vec::new();
        for name in ["first", "second"] {
            let out = graph.create_named_value(name, DataType::Float16, shape.clone());
            adds.push(graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(shared), Some(shared)],
                vec![out],
            )));
            graph.add_output(out);
        }
        let plan = PlacementPlanner::new(candidates.clone())
            .with_control(control)
            .with_cost_model(model.clone())
            .plan(&graph, None, &OnnxLoadLimits::default())
            .unwrap();
        for add in adds {
            assert_eq!(
                plan.heterogeneous.node_placement[&add],
                if pinned.is_some() { fast } else { cpu },
                "{pinned:?}"
            );
        }
        assert_eq!(
            plan.heterogeneous.transfers.len(),
            usize::from(pinned.is_some())
        );
        assert_eq!(
            plan.partitions
                .iter()
                .map(|part| part.estimated_transfer_in_cost.unwrap().memory_bytes)
                .sum::<u64>(),
            if pinned.is_some() { 131072 } else { 0 }
        );
    }
}

#[test]
fn an_unmeasured_link_cannot_win_as_a_free_provider_crossing() {
    let (mut candidates, calibrated) = calibrated_accel_and_cpu();
    let [accel, cpu] = candidates.as_mut_slice() else {
        panic!("expected accelerator and CPU");
    };
    accel.provider = MockEp::new("accel", accel.provider.device_id(), &["Add"]);
    accel.hardware_profile.preferred_quantization.clear();
    cpu.provider = MockEp::new("cpu", cpu.provider.device_id(), &["Relu", "Add"]);
    cpu.hardware_profile.device_profile.memory_bandwidth =
        MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let accel_ep = accel.ep;
    let cpu_ep = cpu.ep;
    let mut no_latency = PlacementCostModel::new();
    no_latency.set_transfer_profile(
        DeviceKey::from(cpu.provider.device_id()),
        DeviceKey::from(accel.provider.device_id()),
        TransferProfile {
            pinned_bandwidth: Some(32.0e9),
            ..TransferProfile::unknown()
        },
    );
    candidates.swap(0, 1);

    let mut graph = Graph::new();
    graph.set_opset_import("", 21);
    let shape = static_shape([1, 65_536]);
    let x = graph.create_named_value("x", DataType::Float16, shape.clone());
    let relu = graph.create_named_value("relu", DataType::Float16, shape.clone());
    let out = graph.create_named_value("out", DataType::Float16, shape);
    graph.add_input(x);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![relu]));
    let add = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(relu), Some(relu)],
        vec![out],
    ));
    graph.add_output(out);

    for (model, expected) in [
        (calibrated, accel_ep),
        (PlacementCostModel::new(), cpu_ep),
        (no_latency, cpu_ep),
    ] {
        let plan = PlacementPlanner::new(candidates.clone())
            .with_cost_model(model)
            .plan(&graph, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(plan.heterogeneous.node_placement[&add], expected);
    }
}

fn calibrated_accel_and_cpu() -> (Vec<EpCandidate>, PlacementCostModel) {
    let accel_dev = DeviceId::new(DeviceType::Custom(1), 0);
    let cpu_dev = DeviceId::cpu();

    // Accelerator: high FP16 compute (10 TFLOP/s), moderate bandwidth (80 GB/s).
    // Ridge point = 10e12 / 80e9 = 125 FLOP/byte.
    let mut accel_rates = DeviceProfile::new("accel");
    accel_rates.memory_bandwidth = MemoryBandwidth::from_samples([(1, 80.0e9)]);
    accel_rates
        .compute_throughput
        .set(DataType::Float16, 10.0e12);
    accel_rates.launch_overhead = Some(Duration::from_micros(5));
    let accel_hw = EpHardwareProfile::from_device_profile(accel_rates)
        .with_dynamic_shape_support(DynamicShapeSupport::FixedOnly)
        .with_memory_topology(MemoryTopology::DiscreteDevice)
        .with_preferred_quantization([
            QuantizationFormat::Int4Block,
            QuantizationFormat::Int8Symmetric,
            QuantizationFormat::Float16,
        ])
        .with_dispatch_overhead(Duration::from_micros(10));

    // Host CPU: lower FP16 compute (0.5 TFLOP/s), higher DRAM bandwidth (160 GB/s)
    // for modeling bandwidth-vs-compute asymmetry cleanly.
    let mut cpu_rates = DeviceProfile::new("cpu");
    cpu_rates.memory_bandwidth = MemoryBandwidth::from_samples([(1, 160.0e9)]);
    cpu_rates.compute_throughput.set(DataType::Float16, 0.5e12);
    cpu_rates.launch_overhead = Some(Duration::from_micros(2));
    let cpu_hw = EpHardwareProfile::from_device_profile(cpu_rates)
        .with_dispatch_overhead(Duration::ZERO)
        .with_dynamic_shape_support(DynamicShapeSupport::Full)
        .with_memory_topology(MemoryTopology::UnifiedHost);

    let accel_ep = MockEp::new(
        "accel_ep",
        accel_dev,
        &["MatMul", "Gather", "Attention", "Add"],
    );
    let cpu_ep = MockEp::new("cpu_ep", cpu_dev, &["MatMul", "Gather", "Attention", "Add"]);

    let mut model = PlacementCostModel::new();
    model.set_hardware_profile(DeviceKey::from(accel_dev), accel_hw.clone());
    model.set_hardware_profile(DeviceKey::from(cpu_dev), cpu_hw.clone());
    let link = TransferProfile {
        latency_base: Some(Duration::from_micros(5)),
        pinned_bandwidth: Some(32.0e9),
        pageable_bandwidth: Some(16.0e9),
        is_async_capable: true,
        measured_link_state: MeasuredLinkState::Active,
    };
    model.set_transfer_profile(
        DeviceKey::from(cpu_dev),
        DeviceKey::from(accel_dev),
        link.clone(),
    );
    model.set_transfer_profile(DeviceKey::from(accel_dev), DeviceKey::from(cpu_dev), link);

    let candidates = vec![
        EpCandidate::new(EpId(0), accel_ep, accel_hw),
        EpCandidate::new(EpId(1), cpu_ep, cpu_hw),
    ];
    (candidates, model)
}

#[test]
fn arithmetic_intensity_places_prefill_on_compute_ep_and_decode_on_bandwidth_ep() {
    let (candidates, model) = calibrated_accel_and_cpu();

    // Prefill M=512: AI = 2*512^3 / (1.5 MiB) ≈ 170 FLOP/B > 125 FLOP/B ridge ->
    // genuinely compute-bound on accelerator (10 TFLOP/s vs 0.5 TFLOP/s).
    let (g_prefill, n1, n2) = make_two_matmul_graph(512, 512, 512);
    let plan_prefill = PlacementPlanner::new(candidates.clone())
        .with_cost_model(model.clone())
        .with_control(
            PlacementControl::new()
                .phase(ExecutionPhase::Prefill { token_count: 512 })
                .latency_vs_memory_bias(1.0),
        )
        .plan(&g_prefill, None, &OnnxLoadLimits::default())
        .unwrap();
    assert_eq!(plan_prefill.heterogeneous.node_placement[&n1], EpId(0));
    assert_eq!(plan_prefill.heterogeneous.node_placement[&n2], EpId(0));
    assert_eq!(
        plan_prefill.partitions[0].regime,
        RooflineRegime::ComputeBound
    );

    // Decode M=1: bandwidth-bound -> CPU (160 GB/s vs 80 GB/s).
    let (g_decode, d1, d2) = make_two_matmul_graph(1, 512, 512);
    let plan_decode = PlacementPlanner::new(candidates)
        .with_cost_model(model)
        .with_control(
            PlacementControl::new()
                .phase(ExecutionPhase::Decode { batch_size: 1 })
                .latency_vs_memory_bias(1.0),
        )
        .plan(&g_decode, None, &OnnxLoadLimits::default())
        .unwrap();
    assert_eq!(plan_decode.heterogeneous.node_placement[&d1], EpId(1));
    assert_eq!(plan_decode.heterogeneous.node_placement[&d2], EpId(1));
    assert_eq!(
        plan_decode.partitions[0].regime,
        RooflineRegime::MemoryBound
    );
}

#[test]
fn region_cost_spills_to_a_measured_route_before_an_unpriced_copy() {
    let (mut candidates, _) = calibrated_accel_and_cpu();
    candidates.swap(0, 1);
    let cpu = candidates[0].ep;
    let accel = candidates[1].ep;
    let device = candidates[1].provider.device_id();
    let mut model = PlacementCostModel::new();
    // Moving the first MatMul to CPU leaves a measured upload. Moving
    // the second requires a readback with no rate or latency.
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::from(device),
        TransferProfile {
            pinned_bandwidth: Some(32.0e9),
            latency_base: Some(Duration::from_micros(5)),
            ..TransferProfile::unknown()
        },
    );
    let (graph, first, second) = make_two_matmul_graph(128, 512, 512);
    let control = PlacementControl::new()
        .max_device_bytes(accel, 900 * 1024)
        .latency_vs_memory_bias(1.0);
    for pin_first in [false, true] {
        let mut control = control.clone();
        if pin_first {
            control = control.pin_region(RegionSelector::Nodes(BTreeSet::from([first])), accel);
        }
        let plan = PlacementPlanner::new(candidates.clone())
            .with_control(control)
            .with_cost_model(model.clone())
            .plan(&graph, None, &OnnxLoadLimits::default())
            .unwrap();
        let expected = if pin_first {
            [accel, cpu]
        } else {
            [cpu, accel]
        };
        assert_eq!(
            [first, second].map(|id| plan.heterogeneous.node_placement[&id]),
            expected
        );
        assert_eq!(plan.heterogeneous.transfers.len(), 1);
        assert_eq!(plan.total_estimated_time.is_none(), pin_first);
        assert_eq!(
            plan.partitions[1].estimated_transfer_in_cost.is_none(),
            pin_first
        );
    }
}

#[test]
fn budget_constrained_spilling_emits_explicit_fallback_rationale() {
    let (candidates, model) = calibrated_accel_and_cpu();
    // Two FP16 [512, 512] weights = 512 KiB each + 256 KiB peak activation at M=128:
    // 1 MatMul requires 768 KiB (fits in 900 KiB); 2 MatMuls require 1280 KiB -> 1 spills!
    let (g, n1, n2) = make_two_matmul_graph(128, 512, 512);
    let gov = LedgerGovernor::new(LeaseLedger::new(900 * 1024, 16 * 1024 * 1024, 0));

    let plan = PlacementPlanner::new(candidates)
        .with_cost_model(model)
        .with_memory_governor(&gov)
        .with_control(
            PlacementControl::new()
                .phase(ExecutionPhase::Prefill { token_count: 128 })
                .latency_vs_memory_bias(1.0),
        )
        .plan(&g, None, &OnnxLoadLimits::default())
        .unwrap();

    let accel_count = [n1, n2]
        .iter()
        .filter(|n| plan.heterogeneous.node_placement[n] == EpId(0))
        .count();
    let cpu_count = [n1, n2]
        .iter()
        .filter(|n| plan.heterogeneous.node_placement[n] == EpId(1))
        .count();
    assert_eq!(
        accel_count, 1,
        "one MatMul fits within 900 KiB device budget"
    );
    assert_eq!(cpu_count, 1, "second MatMul must spill to fallback CPU EP");

    let spilled_part = plan
        .partitions
        .iter()
        .find(|p| matches!(p.rationale, PlacementRationale::BudgetFallback { .. }))
        .expect("spilled partition must carry BudgetFallback rationale");
    assert_eq!(spilled_part.ep, EpId(1));
    assert!(plan.summary().contains("budget fallback"));
}

#[test]
fn dynamic_control_pin_exclude_exclusive_and_kv_placement_work() {
    let (candidates, model) = calibrated_accel_and_cpu();
    let (g, n1, n2) = make_two_matmul_graph(128, 256, 256);

    // Pin n2 explicitly to CPU while n1 stays on accelerator.
    let pinned_plan = PlacementPlanner::new(candidates.clone())
        .with_cost_model(model.clone())
        .with_control(
            PlacementControl::new()
                .phase(ExecutionPhase::Prefill { token_count: 128 })
                .latency_vs_memory_bias(1.0)
                .pin_region(RegionSelector::Nodes(BTreeSet::from([n2])), EpId(1)),
        )
        .plan(&g, None, &OnnxLoadLimits::default())
        .unwrap();
    assert_eq!(pinned_plan.heterogeneous.node_placement[&n1], EpId(0));
    assert_eq!(pinned_plan.heterogeneous.node_placement[&n2], EpId(1));

    // Exclude EpId(0) -> everything moves to EpId(1).
    let excluded_plan = PlacementPlanner::new(candidates.clone())
        .with_cost_model(model.clone())
        .with_control(PlacementControl::new().exclude_ep(EpId(0)))
        .plan(&g, None, &OnnxLoadLimits::default())
        .unwrap();
    assert_eq!(excluded_plan.heterogeneous.node_placement[&n1], EpId(1));
    assert_eq!(excluded_plan.heterogeneous.node_placement[&n2], EpId(1));

    // Dynamic shapes on FixedOnly EpId(0) with require_exclusive(EpId(0)) must fail closed!
    let mut g_dyn = Graph::new();
    g_dyn.set_opset_import("", 21);
    let sym = g_dyn.intern_symbol("seq_len");
    let dx = g_dyn.create_named_value(
        "x",
        DataType::Float16,
        vec![Dim::Static(1), Dim::Symbolic(sym), Dim::Static(64)],
    );
    g_dyn.add_input(dx);
    let dw = g_dyn.create_named_value("w", DataType::Float16, static_shape([64, 64]));
    g_dyn.set_initializer(dw, zero_weight(DataType::Float16, vec![64, 64]));
    let dy = g_dyn.create_named_value(
        "y",
        DataType::Float16,
        vec![Dim::Static(1), Dim::Symbolic(sym), Dim::Static(64)],
    );
    g_dyn.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(dx), Some(dw)],
        vec![dy],
    ));
    g_dyn.add_output(dy);

    let err = PlacementPlanner::new(candidates.clone())
        .with_cost_model(model.clone())
        .with_control(PlacementControl::new().require_exclusive(EpId(0)))
        .plan(&g_dyn, None, &OnnxLoadLimits::default())
        .expect_err("FixedOnly exclusive EP must reject dynamic shape graph");
    assert!(err.to_string().contains("FixedOnly"));

    // Without require_exclusive, dynamic shape graph cleanly falls back to CPU EpId(1).
    let dyn_plan = PlacementPlanner::new(candidates)
        .with_cost_model(model)
        .plan(&g_dyn, None, &OnnxLoadLimits::default())
        .unwrap();
    assert_eq!(dyn_plan.partitions.len(), 1);
    assert_eq!(dyn_plan.partitions[0].ep, EpId(1));
}

#[test]
fn shared_weight_group_credits_already_resident_weights_against_device_budget() {
    struct FakeDeviceWeight(usize);
    impl nxrt_ep_api::SharedEpWeightArtifact for FakeDeviceWeight {
        fn byte_size(&self) -> usize {
            self.0
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    let (candidates, model) = calibrated_accel_and_cpu();
    // Each FP16 [64, 64] weight = 8 KiB; M=512 peak activations = 128 KiB.
    // Without sharing: 2 MatMuls = 16 KiB weights + 128 KiB act = 144 KiB > 140 KiB budget.
    // With w1 (8 KiB) already shared & resident: net = 8 KiB + 128 KiB = 136 KiB <= 140 KiB!
    let (mut g, n1, n2) = make_two_matmul_graph(512, 64, 64);
    let store = Arc::new(WeightStore::new());

    // Make w2 distinct. Even if packing doubles w1's storage it must
    // never pay for an unrelated weight in the same partition.
    let w2 = g.node(n2).inputs()[1].unwrap();
    g.set_initializer(
        w2,
        WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
            DataType::Float16,
            vec![64, 64],
            vec![1; 64 * 64 * 2],
        ))),
    );
    let group = SharedWeightGroup::new("shared-prefill-decode");
    let guard = group.attach_session("prefill");
    let w1_vid = g.node(n1).inputs()[1].unwrap();
    let w1_ref = &g.initializers()[&w1_vid];
    let w1_id = WeightId::from_digest(store.content_digest(w1_ref).unwrap());
    let ns = candidates[0].provider.shared_weight_namespace();
    guard
        .get_or_compile_ep_weight::<_, EpError>(&ns, w1_id, || {
            Ok(Arc::new(FakeDeviceWeight(64 * 64 * 4)))
        })
        .unwrap();

    let control = PlacementControl::new()
        .phase(ExecutionPhase::Prefill { token_count: 512 })
        .latency_vs_memory_bias(1.0);
    let planner = PlacementPlanner::new(candidates)
        .with_cost_model(model)
        .with_shared_weight_group(&group);
    let err = planner
        .with_control(
            control
                .clone()
                .require_exclusive(EpId(0))
                .max_device_bytes(EpId(0), 136 * 1024 - 1),
        )
        .plan(&g, Some(&store), &OnnxLoadLimits::default())
        .expect_err("padding must not cover the second weight");
    assert!(err.to_string().contains("exceeds its budget"), "{err}");

    let (mut candidates, model) = calibrated_accel_and_cpu();
    // Only the complete two-launch region amortizes this entry cost.
    candidates[0].hardware_profile.dispatch_overhead = Some(Duration::from_micros(5));
    let plan = PlacementPlanner::new(candidates)
        .with_cost_model(model)
        .with_control(control.max_device_bytes(EpId(0), 140 * 1024))
        .with_shared_weight_group(&group)
        .plan(&g, Some(&store), &OnnxLoadLimits::default())
        .unwrap();

    assert_eq!(plan.heterogeneous.node_placement[&n1], EpId(0));
    assert_eq!(plan.heterogeneous.node_placement[&n2], EpId(0));
    assert!(plan.selected_by_region_cost);
    assert_eq!(plan.ep_summaries[0].shared_weight_bytes_saved, 64 * 64 * 2);
    assert_eq!(
        plan.partitions
            .iter()
            .map(|p| p.shared_weight_bytes_saved)
            .sum::<u64>(),
        64 * 64 * 2
    );
    assert_eq!(plan.ep_summaries[0].spilled_partition_count, 0);
    drop(guard);
    assert_eq!(
        group.stats().ep_weight_artifacts,
        0,
        "a report must not keep the pack alive"
    );
    drop(plan);
}

#[test]
fn qdq_singletons_respect_individual_ports_and_assignments() {
    let accel_dev = DeviceId::new(DeviceType::Custom(3), 0);
    let cpu_dev = DeviceId::cpu();

    let accel_hw = EpHardwareProfile::new("quant_accel")
        .with_memory_topology(MemoryTopology::DiscreteDevice)
        .with_preferred_quantization([QuantizationFormat::Int4Block]);
    let cpu_hw = EpHardwareProfile::new("host_cpu")
        .with_memory_topology(MemoryTopology::UnifiedHost)
        .with_preferred_quantization([QuantizationFormat::Float32]);

    let candidates = vec![
        EpCandidate::new(
            EpId(0),
            MockEp::new(
                "accel_ep",
                accel_dev,
                &["DequantizeLinear", "Transpose", "MatMul"],
            ),
            accel_hw,
        ),
        EpCandidate::new(
            EpId(1),
            MockEp::new(
                "cpu_ep",
                cpu_dev,
                &["DequantizeLinear", "Transpose", "MatMul", "Relu"],
            ),
            cpu_hw,
        ),
    ];

    let mut g = Graph::new();
    g.set_opset_import("", 21);
    let x = g.create_named_value("x", DataType::Float16, static_shape([1, 32, 64]));
    g.add_input(x);
    let qw = g.create_named_value("qw", DataType::Int4, static_shape([64, 64]));
    g.set_initializer(qw, zero_weight(DataType::Int4, vec![64, 64]));
    let sc = g.create_named_value("sc", DataType::Float16, static_shape([64, 2]));
    g.set_initializer(sc, zero_weight(DataType::Float16, vec![64, 2]));
    let dq_out = g.create_named_value("dq", DataType::Float16, static_shape([64, 64]));
    let mut dq = Node::new(
        NodeId(0),
        "DequantizeLinear",
        vec![Some(qw), Some(sc)],
        vec![dq_out],
    );
    dq.attributes
        .insert("axis".into(), nxrt_ir::Attribute::Int(1));
    dq.attributes
        .insert("block_size".into(), nxrt_ir::Attribute::Int(32));
    let dq_id = g.insert_node(dq);

    let wt_out = g.create_named_value("wt", DataType::Float16, static_shape([64, 64]));
    let mut tr = Node::new(NodeId(0), "Transpose", vec![Some(dq_out)], vec![wt_out]);
    tr.attributes
        .insert("perm".into(), nxrt_ir::Attribute::Ints(vec![1, 0]));
    let tr_id = g.insert_node(tr);

    let mm_out = g.create_named_value("mm", DataType::Float16, static_shape([1, 32, 64]));
    let mm_id = g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(wt_out)],
        vec![mm_out],
    ));
    let y = g.create_named_value("y", DataType::Float16, static_shape([1, 32, 64]));
    let relu_id = g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(mm_out)], vec![y]));
    g.add_output(y);

    let plan = PlacementPlanner::new(candidates.clone())
        .with_control(PlacementControl::new().phase(ExecutionPhase::Prefill { token_count: 32 }))
        .plan(&g, None, &OnnxLoadLimits::default())
        .unwrap();

    // Entire DequantizeLinear -> Transpose -> MatMul chain stays co-located on EpId(0);
    // Relu (unsupported on accel) falls back to EpId(1).
    assert_eq!(plan.heterogeneous.node_placement[&dq_id], EpId(0));
    assert_eq!(plan.heterogeneous.node_placement[&tr_id], EpId(0));
    assert_eq!(plan.heterogeneous.node_placement[&mm_id], EpId(0));
    assert_eq!(plan.heterogeneous.node_placement[&relu_id], EpId(1));
    assert_eq!(plan.partitions.len(), 2);

    // Extract both partitions cleanly via Graph::isolate_region!
    let p0 = plan.isolate_partition(&g, 0).unwrap();
    let p1 = plan.isolate_partition(&g, 1).unwrap();
    assert_eq!(p0.num_nodes(), 3);
    assert_eq!(p1.num_nodes(), 1);

    // Pin only the FP16 consumer. A pattern match cannot authorize
    // moving its producers or require the consumer to accept INT4.
    for only_float in [false, true] {
        let mut slots = candidates.clone();
        if only_float {
            slots[1].hardware_profile.supported_quantization = vec![QuantizationFormat::Float16];
        }
        let split = PlacementPlanner::new(slots)
            .with_control(
                PlacementControl::new()
                    .phase(ExecutionPhase::Prefill { token_count: 32 })
                    .pin_region(RegionSelector::Nodes([mm_id].into()), EpId(1)),
            )
            .plan(&g, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(split.heterogeneous.node_placement[&dq_id], EpId(0));
        assert_eq!(split.heterogeneous.node_placement[&tr_id], EpId(0));
        assert_eq!(split.heterogeneous.node_placement[&mm_id], EpId(1));
        assert_eq!(split.heterogeneous.node_placement[&relu_id], EpId(1));
        assert_eq!(split.heterogeneous.transfers.len(), 1);
        assert_eq!(split.heterogeneous.transfers[0].value, wt_out);
    }
}

#[test]
fn stale_value_region_selector_fails_closed_without_panicking() {
    let (candidates, model) = calibrated_accel_and_cpu();
    let (g, _, _) = make_two_matmul_graph(16, 64, 64);
    let err = PlacementPlanner::new(candidates)
        .with_cost_model(model)
        .with_control(
            PlacementControl::new().pin_region(RegionSelector::ValueRegion(ValueId(9999)), EpId(0)),
        )
        .plan(&g, None, &OnnxLoadLimits::default())
        .expect_err("stale ValueId selector must fail closed instead of panicking");
    assert!(err.to_string().contains("value#9999"), "{err}");
}

#[test]
fn same_device_candidates_preserve_independent_calibration_profiles() {
    // Two providers on cpu:0 with distinct calibrated rates must NOT
    // overwrite each other in PlacementPlanner.
    let mut fast_dp = DeviceProfile::new("fast_cpu");
    fast_dp.memory_bandwidth = MemoryBandwidth::from_samples([(1, 200.0e9)]);
    fast_dp.compute_throughput.set(DataType::Float16, 4.0e12);
    fast_dp.launch_overhead = Some(Duration::from_micros(1));

    let mut slow_dp = DeviceProfile::new("slow_cpu");
    slow_dp.memory_bandwidth = MemoryBandwidth::from_samples([(1, 20.0e9)]);
    slow_dp.compute_throughput.set(DataType::Float16, 0.1e12);
    slow_dp.launch_overhead = Some(Duration::from_micros(10));

    // Put slow first in priority order, fast second; fast must win on cost!
    let candidates = vec![
        EpCandidate::new(
            EpId(0),
            MockEp::new("slow_cpu", DeviceId::cpu(), &["MatMul"]),
            EpHardwareProfile::from_device_profile(slow_dp).with_dispatch_overhead(Duration::ZERO),
        ),
        EpCandidate::new(
            EpId(1),
            MockEp::new("fast_cpu", DeviceId::cpu(), &["MatMul"]),
            EpHardwareProfile::from_device_profile(fast_dp).with_dispatch_overhead(Duration::ZERO),
        ),
    ];
    let (g, n1, n2) = make_two_matmul_graph(64, 128, 128);
    let plan = PlacementPlanner::new(candidates)
        .with_control(PlacementControl::new().latency_vs_memory_bias(1.0))
        .plan(&g, None, &OnnxLoadLimits::default())
        .unwrap();
    assert_eq!(plan.heterogeneous.node_placement[&n1], EpId(1));
    assert_eq!(plan.heterogeneous.node_placement[&n2], EpId(1));
}

#[test]
fn spill_admission_reuses_shared_initializer_already_on_destination() {
    // Two MatMuls sharing the EXACT same 64 KiB weight initializer `w`:
    // n1 is pinned to EpId(1) (which has a 100 KiB budget: holds `w` 64 KiB + 16 KiB act = 80 KiB).
    // n2 initially prefers EpId(0) (which only has a 32 KiB budget -> must spill to EpId(1)).
    // Naive admission would add 80 KiB + 80 KiB = 160 KiB > 100 KiB and reject!
    // Exact trial-move accounting sees `w` is ALREADY on EpId(1) and activation peak stays 16 KiB
    // (total 80 KiB <= 100 KiB), so spilling succeeds!
    let (candidates, model) = calibrated_accel_and_cpu();
    let mut g = Graph::new();
    g.set_opset_import("", 21);
    let x = g.create_named_value("x", DataType::Float16, static_shape([1, 32, 128]));
    g.add_input(x);
    let w = g.create_named_value("shared_w", DataType::Float16, static_shape([128, 128]));
    g.set_initializer(w, zero_weight(DataType::Float16, vec![128, 128])); // 32 KiB
    let h = g.create_named_value("h", DataType::Float16, static_shape([1, 32, 128]));
    let n1 = g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![h],
    ));
    let y = g.create_named_value("y", DataType::Float16, static_shape([1, 32, 128]));
    let n2 = g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(h), Some(w)],
        vec![y],
    ));
    g.add_output(y);

    // w = 32 KiB, each MatMul act = 16 KiB -> total on EpId(1) with BOTH nodes = 48 KiB.
    // Give EpId(1) 52 KiB budget (< 2 * 48 KiB) and EpId(0) 16 KiB budget (cannot hold w).
    let plan = PlacementPlanner::new(candidates)
        .with_cost_model(model)
        .with_control(
            PlacementControl::new()
                .phase(ExecutionPhase::Prefill { token_count: 32 })
                .latency_vs_memory_bias(1.0)
                .pin_region(RegionSelector::Nodes(BTreeSet::from([n1])), EpId(1))
                .max_device_bytes(EpId(0), 16 * 1024)
                .max_device_bytes(EpId(1), 52 * 1024),
        )
        .plan(&g, None, &OnnxLoadLimits::default())
        .unwrap();
    assert_eq!(plan.heterogeneous.node_placement[&n1], EpId(1));
    assert_eq!(plan.heterogeneous.node_placement[&n2], EpId(1));
}

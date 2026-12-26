#![cfg(target_os = "linux")]

use std::sync::Arc;

use nxrt_ep_api::abi::{PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{Attribute, DataType, DeviceType, Graph, Node, NodeId, static_shape};
use nxrt_memory_governor::LeaseLedger;
use nxrt_session::{DevicePreference, InferenceSession, SessionBuilder, SessionError, Tensor};
use prost::Message;

#[path = "support/half_tree.rs"]
mod half_tree;
#[path = "support/legacy_ml_classifier.rs"]
mod legacy_ml_classifier;
#[path = "support/mixed_device_cover.rs"]
mod mixed_device_cover;
#[path = "support/trusted_amdgpu_rotary.rs"]
mod rotary;

fn assert_whole_rocm(session: &InferenceSession) {
    let plan = session
        .heterogeneous_plan()
        .expect("complete ROCm placement");
    assert_eq!(plan.partitions.len(), 1);
    let region = &plan.partitions[0];
    assert_eq!(region.device, nxrt_ir::DeviceId::new(DeviceType::Rocm, 0));
    assert_eq!(region.nodes.len(), session.graph().num_nodes());
    assert!(plan.transfers.is_empty());
}

fn matmul_graph(dtype: DataType, opset: u64) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), opset);
    let a = graph.create_named_value("a", dtype, static_shape([2, 2]));
    let b = graph.create_named_value("b", dtype, static_shape([2, 2]));
    let y = graph.create_named_value("y", dtype, static_shape([2, 2]));
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(a), Some(b)],
        vec![y],
    ));
    graph
}

fn builder(index: u32, dtype: DataType, opset: u64) -> SessionBuilder {
    InferenceSession::builder()
        .model_graph(matmul_graph(dtype, opset), Default::default())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index,
        })
}

fn build(index: u32, dtype: DataType, opset: u64) -> Result<InferenceSession, Box<SessionError>> {
    builder(index, dtype, opset)
        .option("optimization", "none")
        .option("opset_conversion", "none")
        .build()
        .map_err(Box::new)
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn discovered_rocm_plugin_executes_matmul_with_resident_reuse()
-> Result<(), Box<dyn std::error::Error>> {
    let mut session = build(0, DataType::Float32, 29)?;
    assert!(session.execution_provider_fallback_report().is_none());
    let a = Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.])?;
    let b = Tensor::from_f32(&[2, 2], &[5., 6., 7., 8.])?;
    let host = session.run(&[("a", &a), ("b", &b)])?;
    assert_eq!(host[0].to_vec_f32(), [19., 22., 43., 50.]);

    assert_whole_rocm(&session);
    let resident = session.prepare_resident_invocation(&[PluginOutputDisposition::Resident])?;
    let readback = session.prepare_resident_invocation(&[PluginOutputDisposition::Host])?;
    let product = resident.run(
        vec![
            PluginDeviceInput::Host(a.as_bytes()),
            PluginDeviceInput::Host(b.as_bytes()),
        ],
        None,
    )?;
    let [PluginDeviceOutput::Resident(product)] = product.as_slice() else {
        panic!("AMD GPU plugin must produce a resident product");
    };
    let twice = readback.run(
        vec![
            PluginDeviceInput::Resident(product),
            PluginDeviceInput::Host(b.as_bytes()),
        ],
        None,
    )?;
    let [PluginDeviceOutput::Host(twice)] = twice.as_slice() else {
        panic!("expected explicit readback of the second product");
    };
    assert_eq!(
        twice.as_slice(),
        [249_f32, 290., 565., 658.].map(f32::to_ne_bytes).concat()
    );
    Ok(())
}

#[test]
#[ignore = "requires ROCm, default mixed placement, and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn built_in_rocm_discovers_and_executes_a_mixed_device_cover()
-> Result<(), Box<dyn std::error::Error>> {
    check_rocm_device_host_device(false)
}

#[test]
#[ignore = "requires ROCm, default mixed placement, and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_orders_device_regions_around_a_listed_host()
-> Result<(), Box<dyn std::error::Error>> {
    check_rocm_device_host_device(true)
}

struct HostGapCompiler {
    native: nxrt_executor::NativeGraphCompiler,
    op_filter: Option<&'static str>,
    requires_device_offer: bool,
}

impl nxrt_ep_api::GraphKernelCompiler for HostGapCompiler {
    fn claim_graph(
        &self,
        graph: &Graph,
        leaf: &dyn nxrt_ep_api::ExecutionProvider,
    ) -> nxrt_ep_api::Result<Vec<NodeId>> {
        self.native.claim_graph(graph, leaf)
    }

    fn claim_host_regions(
        &self,
        graph: &Graph,
        leaf: &dyn nxrt_ep_api::ExecutionProvider,
        retained: &[&[NodeId]],
        storage: nxrt_ep_api::TensorBodyOutputStorage,
        scope: nxrt_ep_api::GraphKernelScope,
        search: nxrt_ep_api::HostRegionSearch,
    ) -> nxrt_ep_api::Result<Vec<nxrt_ep_api::SourceRegionClaim>> {
        // A retained-only Host supplies a remainder after Device discovery.
        if self.requires_device_offer && retained.is_empty() {
            return Ok(Vec::new());
        }
        let reserved: Vec<_> = if let Some(op) = self.op_filter {
            graph
                .nodes()
                .iter()
                .filter(|(id, node)| {
                    node.op_type != op && !retained.iter().any(|region| region.contains(id))
                })
                .map(|(id, _)| [id])
                .collect()
        } else {
            Vec::new()
        };
        let retained: Vec<_> = retained
            .iter()
            .copied()
            .chain(reserved.iter().map(|nodes| nodes.as_slice()))
            .collect();
        let mut offers = self
            .native
            .claim_host_regions(graph, leaf, &retained, storage, scope, search)?;
        if self.op_filter.is_some()
            && let Some(offer) = offers.iter().find(|offer| offer.node_ids.len() > 1)
        {
            let cache = nxrt_ir::GraphViewCache::build(graph)?;
            let view = nxrt_ir::GraphView::new(graph, &cache);
            let index = view
                .node_index(offer.node_ids[0])
                .expect("first Host member");
            let prefix = nxrt_ep_api::SourceRegionClaim::from_membership(&view, &[index], |node| {
                node == index
            });
            offers.insert(0, prefix);
        }
        Ok(offers)
    }

    fn compile_host_region(
        &self,
        request: nxrt_ep_api::TensorBodyRequest<'_>,
        leaf: Arc<dyn nxrt_ep_api::ExecutionProvider>,
        context: &nxrt_ir::graph_rewrite::PassContext,
    ) -> nxrt_ep_api::Result<Box<dyn nxrt_ep_api::Kernel>> {
        assert!(
            self.op_filter
                .is_none_or(|op| request
                    .nodes
                    .iter()
                    .all(|&id| request.graph.node(id).op_type == op)),
            "only the requested Host operators should compile"
        );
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

fn check_rocm_device_host_device(ordered: bool) -> Result<(), Box<dyn std::error::Error>> {
    let mut source = Graph::new();
    source.set_opset_import("", 11);
    let x = source.create_named_value("x", DataType::Float32, static_shape([2]));
    let [expanded, magnitude, negative, y] = ["expanded", "magnitude", "negative", "y"]
        .map(|name| source.create_named_value(name, DataType::Float32, static_shape([1, 2])));
    source.set_inputs(vec![x]);
    source.set_outputs(vec![y, negative, x]);
    let mut unsqueeze = Node::new(NodeId(0), "Unsqueeze", vec![Some(x)], vec![expanded]);
    unsqueeze
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![0]));
    let unsqueeze = source.insert_node(unsqueeze);
    let abs = source.insert_node(Node::new(
        NodeId(0),
        "Abs",
        vec![Some(expanded)],
        vec![magnitude],
    ));
    // The AMD plugin does not claim Neg. This bridge must run on Host.
    let neg = source.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(magnitude)],
        vec![negative],
    ));
    let mul = source.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(magnitude), Some(negative)],
        vec![y],
    ));
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let mut reference = InferenceSession::builder()
        .model_graph(source.clone(), weights.clone())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Cpu,
            index: 0,
        })
        .build()?;
    let (mut session, ledger) = if ordered {
        let host = Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())?
                .with_host_region_compiler(Arc::new(HostGapCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(
                        weights.clone(),
                        Default::default(),
                    ),
                    op_filter: None,
                    requires_device_offer: true,
                })),
        );
        let (device, ledger) = governed_rocm_cover_provider(host.clone())?;
        let device = Arc::new(device.with_mixed_device_placement(64 << 10)?);
        let session = InferenceSession::builder()
            .model_graph(source, weights)
            .execution_providers(nxrt_session::ExecutionProviderOrder::new(host).then(device))
            .build()?;
        (session, Some(ledger))
    } else {
        let session = InferenceSession::builder()
            .model_graph(source, weights)
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .build()?;
        (session, None)
    };
    let plan = session
        .heterogeneous_plan()
        .expect("ROCm selection must choose a mixed cover");
    let [head, bridge, tail] = plan.partitions.as_slice() else {
        panic!("expected Device/Host/Device regions: {:?}", plan.partitions);
    };
    assert_eq!(head.device, nxrt_ir::DeviceId::new(DeviceType::Rocm, 0));
    assert_eq!(tail.device, head.device);
    assert_eq!(head.nodes, [unsqueeze, abs]);
    assert_eq!(bridge.device, nxrt_ir::DeviceId::cpu());
    assert_eq!(bridge.nodes, [neg]);
    assert_eq!(tail.nodes, [mul]);
    if ordered {
        assert_eq!(head.ep, nxrt_ep_api::EpId(1));
        assert_eq!(bridge.ep, nxrt_ep_api::EpId(0));
        assert_eq!(tail.ep, head.ep);
    }
    assert_eq!(plan.transfers.len(), 2);
    assert!(
        plan.transfers.iter().any(|edge| edge.value == magnitude
            && edge.from_ep == head.ep
            && edge.to_ep == bridge.ep)
    );
    assert!(
        plan.transfers.iter().any(|edge| edge.value == negative
            && edge.from_ep == bridge.ep
            && edge.to_ep == tail.ep)
    );
    assert_eq!(session.graph().opset_import(""), Some(11));
    let expand = session.graph().node(unsqueeze);
    assert_eq!(expand.inputs(), &[Some(x)]);
    assert!(expand.attr("axes").is_some());

    let mut lane = session.execution_lane();
    let (trace, events) = nxrt_tracer::TraceContext::in_memory();
    trace.set_enabled(true);
    let mut retained = None;
    for (run, values) in [[-1_f32, 4.], [9., -2.], [-3., 5.]].into_iter().enumerate() {
        let _span = trace.span("test.default_mixed_rocm_lane", "test");
        let input = Tensor::from_f32(&[2], &values)?;
        let outputs = if run == 0 {
            lane.run(&[("x", &input)])?
        } else {
            lane.run_host_inputs(&[("x", input.borrow_host()?)])?
        };
        assert_eq!(outputs.len(), 3);
        assert_eq!(outputs[0].shape, [1, 2]);
        assert_eq!(outputs[0].to_vec_f32(), values.map(|x| -(x * x)));
        assert_eq!(outputs[1].shape, [1, 2]);
        assert_eq!(outputs[1].to_vec_f32(), values.map(|x| -x.abs()));
        assert_eq!(outputs[2].to_vec_f32(), values);
        let expected = reference.run(&[("x", &input)])?;
        assert_eq!(outputs.len(), expected.len());
        for (device, cpu) in outputs.iter().zip(&expected) {
            assert_eq!(device.shape, cpu.shape);
            assert_eq!(device.as_bytes(), cpu.as_bytes());
        }
        if run == 0 {
            let expected: Vec<_> = expected
                .iter()
                .map(|output| output.as_bytes().to_vec())
                .collect();
            retained = Some((outputs, expected));
        }
        assert_eq!(
            lane.captured_device_sequence_count(),
            0,
            "this automatic mixed route stays eager"
        );
    }
    let spans = events.events();
    assert_eq!(
        spans
            .iter()
            .filter(|event| matches!(
                event.name.as_str(),
                "session.fixed_device_sequence_prepare" | "session.device_sequence_replay"
            ))
            .count(),
        0,
        "this automatic mixed route never attempts recording or replay",
    );
    drop(lane);
    drop(session);
    if let Some(ledger) = ledger {
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    let (outputs, expected) = retained.expect("retain the first mixed invocation's outputs");
    for (output, expected) in outputs.iter().zip(&expected) {
        assert_eq!(output.as_bytes(), expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_schedules_mixed_device_cover() -> Result<(), Box<dyn std::error::Error>> {
    check_governed_rocm_mixed_cover(mixed_device_cover::CoverDiscovery::Selected)
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_discovers_mixed_device_cover() -> Result<(), Box<dyn std::error::Error>> {
    for discovery in [
        mixed_device_cover::CoverDiscovery::Automatic,
        mixed_device_cover::CoverDiscovery::AutomaticWithPrivateSymbol,
    ] {
        check_governed_rocm_mixed_cover(discovery)?;
    }
    Ok(())
}

fn governed_rocm_cover_provider(
    cpu: Arc<CpuExecutionProvider>,
) -> Result<(nxrt_session::PluginExecutionProvider, Arc<LeaseLedger>), Box<dyn std::error::Error>> {
    governed_rocm_cover_provider_on(cpu, 0)
}

fn governed_rocm_cover_provider_on(
    cpu: Arc<CpuExecutionProvider>,
    ordinal: u32,
) -> Result<(nxrt_session::PluginExecutionProvider, Arc<LeaseLedger>), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::GovernedDeviceMemory;
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
    use nxrt_session::PluginExecutionProvider;
    use nxrt_session::plugin_interop::{
        PluginDeviceGeometry, StrictDevicePluginSpec, amdgpu::discover_amdgpu_plugin_library,
    };

    let ledger = LeaseLedger::new_for_device(DeviceKey::device(ordinal), 64 << 20, 0, 0);
    // SAFETY: the runner supplies the matching first-party ROCm plugin.
    let spec = unsafe {
        StrictDevicePluginSpec::new_configured(
            discover_amdgpu_plugin_library()?,
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            Default::default(),
            GovernedDeviceMemory::new(ordinal, Arc::new(LedgerGovernor::new(ledger.clone())))?,
            PluginDeviceGeometry::Static,
        )
    }?;
    Ok((PluginExecutionProvider::new(spec, cpu)?, ledger))
}

fn check_governed_rocm_mixed_cover(
    discovery: mixed_device_cover::CoverDiscovery,
) -> Result<(), Box<dyn std::error::Error>> {
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let (provider, ledger) = governed_rocm_cover_provider(cpu)?;
    let provider = Arc::new(provider);
    let library = provider.library()?;
    let info = library
        .probe_device_memory(0)?
        .expect("AMD GPU plugin should report the selected ordinal's capacity");
    assert!(info.free_bytes <= info.total_bytes);
    assert!(info.total_bytes > 0);
    let error = library.probe_device_memory(u32::MAX).unwrap_err();
    assert!(error.to_string().contains("HIP ordinal range"), "{error}");
    // SAFETY: the first-party AMD factory retains independent ComputeInfos on one HIP context.
    unsafe { mixed_device_cover::check(provider, ledger, discovery) }
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_runs_budgeted_fixed_device_cover() -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::EpId;
    use nxrt_memory_api::Tier;
    use nxrt_session::{ExecutionProviderOrder, PlacementControl};

    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                Default::default(),
            ))),
    );
    let (device, ledger) = governed_rocm_cover_provider(host.clone())?;
    let order = ExecutionProviderOrder::new(host)
        .then(Arc::new(device.with_mixed_device_placement(64 << 10)?));
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(x)], vec![y]));
    let ep = EpId(1);
    let build = |ceiling| {
        InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order.clone())
            .placement_control(
                PlacementControl::new()
                    .require_exclusive(ep)
                    .max_device_bytes(ep, ceiling),
            )
            .build()
    };
    let Err(error) = build(15) else {
        panic!("a budget below the modeled footprint must refuse the fixed Device cover");
    };
    assert!(
        error.to_string().contains("exceeds its budget of 15 bytes"),
        "{error}"
    );
    assert_eq!(ledger.used(Tier::Device), 0);

    let mut session = build(16)?;
    assert_whole_rocm(&session);
    let x = Tensor::from_f32(&[2], &[-3., 2.])?;
    assert_eq!(session.run(&[("x", &x)])?[0].to_vec_f32(), [3., 2.]);
    drop(session);
    assert_eq!(ledger.used(Tier::Device), 0);
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_places_pinned_private_symbol_cover() -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::EpId;
    use nxrt_session::{ExecutionProviderOrder, PlacementControl, RegionSelector};

    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let limits = nxrt_loader::OnnxLoadLimits::default();
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            ))),
    );
    let (device, ledger) = governed_rocm_cover_provider(host.clone())?;
    let device = Arc::new(device.with_mixed_device_placement(64 << 10)?);
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let count = graph.intern_symbol("count");
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let absolute = graph.create_named_value("absolute", DataType::Float32, static_shape([2]));
    let doubled = graph.create_named_value("doubled", DataType::Float32, static_shape([2]));
    let coords = graph.create_named_value(
        "coords",
        DataType::Int64,
        vec![nxrt_ir::Dim::Static(1), count.into()],
    );
    let y = graph.create_named_value("y", DataType::Int64, static_shape([2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y, doubled]);
    let device_node = graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(x)], vec![absolute]));
    let remainder = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(absolute), Some(absolute)],
        vec![doubled],
    ));
    let host_nodes = [
        graph.insert_node(Node::new(
            NodeId(0),
            "NonZero",
            vec![Some(doubled)],
            vec![coords],
        )),
        graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(coords)], vec![y])),
    ];
    for (device_first, pin_device, pin_host) in [
        (false, true, true),
        (true, true, true),
        (false, true, false),
        (true, false, true),
    ] {
        let host_ep = EpId(u32::from(device_first));
        let device_ep = EpId(u32::from(!device_first));
        let order = if device_first {
            ExecutionProviderOrder::new(device.clone()).then(host.clone())
        } else {
            ExecutionProviderOrder::new(host.clone()).then(device.clone())
        };
        let mut control = PlacementControl::new();
        if pin_device {
            control = control.pin_region(RegionSelector::Nodes([device_node].into()), device_ep);
        }
        if pin_host {
            control = control.pin_region(RegionSelector::Nodes([host_nodes[1]].into()), host_ep);
        }
        let mut session = InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(control)
            .build()?;
        let plan = session.heterogeneous_plan().unwrap();
        let [device, host] = plan.partitions.as_slice() else {
            panic!("keep the two pinned regions");
        };
        assert_eq!(device.device, nxrt_ir::DeviceId::new(DeviceType::Rocm, 0));
        assert_eq!(device.ep, device_ep);
        assert_eq!(host.ep, host_ep);
        assert_eq!(plan.node_placement[&device_node], device_ep);
        for node in host_nodes {
            assert_eq!(plan.node_placement[&node], host_ep);
        }
        assert_eq!(plan.node_placement[&remainder], EpId(0));
        assert_eq!(plan.transfers.len(), 1);
        assert_eq!(
            plan.transfers[0].value,
            if device_first { doubled } else { absolute }
        );
        assert_eq!(
            session.graph().value(coords).shape(),
            [nxrt_ir::Dim::Static(1), count.into()]
        );
        for (values, expected, twice) in [
            ([-3., 0.], [1, 1], [6., 0.]),
            ([-3., -2.], [1, 2], [6., 4.]),
        ] {
            let x = Tensor::from_f32(&[2], &values)?;
            let outputs = session.run(&[("x", &x)])?;
            assert_eq!(outputs[0].to_vec_i64(), expected);
            assert_eq!(outputs[1].to_vec_f32(), twice);
        }
        drop(session);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    let conflicting = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_providers(ExecutionProviderOrder::new(host.clone()).then(device.clone()))
        .placement_control(
            PlacementControl::new()
                .pin_region(RegionSelector::Nodes([host_nodes[0]].into()), EpId(1))
                .pin_region(RegionSelector::Nodes([host_nodes[1]].into()), EpId(0)),
        )
        .build();
    let Err(error) = conflicting else {
        panic!("pins cannot expose a symbolic cut to ROCm");
    };
    assert!(
        matches!(&error, nxrt_session::SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("(coords)") && placement_summary.contains("EpId(0)")
                && placement_summary.contains("EpId(1)")),
        "{error}"
    );
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

    let unowned = graph.intern_symbol("unowned");
    graph.symbol_unifications.push((count, unowned));
    let result = InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(ExecutionProviderOrder::new(host).then(device))
        .placement_control(
            PlacementControl::new()
                .pin_region(
                    RegionSelector::Nodes([device_node, remainder].into()),
                    EpId(1),
                )
                .pin_region(RegionSelector::Nodes(host_nodes.into()), EpId(0)),
        )
        .build();
    let Err(error) = result else {
        panic!("pins cannot authorize an unowned shape relation");
    };
    assert!(
        matches!(&error, nxrt_session::SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("source shape relation")
                && placement_summary.contains("is not private to one selected region")),
        "{error}"
    );
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_retries_ordered_cover_with_private_symbols()
-> Result<(), Box<dyn std::error::Error>> {
    check_governed_rocm_ordered_private_symbols(false)
}

#[test]
#[ignore = "requires ROCm, mixed placement, and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_recovers_private_symbols_after_whole_host_fallback_declines()
-> Result<(), Box<dyn std::error::Error>> {
    check_governed_rocm_ordered_private_symbols(true)
}

fn check_governed_rocm_ordered_private_symbols(
    configured_fallback: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::{
        DeviceBuffer, EpConfig, EpError, EpId, ExecutionProvider, Fence, Kernel, KernelMatch,
    };
    use nxrt_ir::{DeviceId, Shape, TensorLayout};
    use nxrt_session::ExecutionProviderOrder;

    // Keep the ordered list eligible for legacy discovery, but give this
    // compatibility provider no authority over the source.
    struct DecliningLegacyProvider;

    impl ExecutionProvider for DecliningLegacyProvider {
        fn name(&self) -> &str {
            "declining_legacy_fixture"
        }
        fn device_type(&self) -> DeviceType {
            DeviceType::Cpu
        }
        fn device_id(&self) -> DeviceId {
            DeviceId::cpu()
        }
        fn initialize(&mut self, _: &EpConfig) -> nxrt_ep_api::Result<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
            Ok(())
        }
        fn supports_op(
            &self,
            _: &Node,
            _: u64,
            _: &[Shape],
            _: &[DataType],
            _: &[TensorLayout],
        ) -> KernelMatch {
            KernelMatch::unsupported(
                "select ROCm or the Native CPU compiler; this legacy fixture does not execute",
            )
        }
        fn get_kernel(
            &self,
            node: &Node,
            _: &[Vec<usize>],
            opset: u64,
        ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
            Err(EpError::NoEpForOp {
                domain: node.domain().into(),
                op_type: node.op_type.clone(),
                opset,
            })
        }
        fn allocate(&self, _: usize, _: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
            Err(EpError::NotInitialized)
        }
        fn deallocate(&self, _: DeviceBuffer) -> nxrt_ep_api::Result<()> {
            Err(EpError::NotInitialized)
        }
        fn copy(
            &self,
            _: &DeviceBuffer,
            _: &mut DeviceBuffer,
            _: usize,
        ) -> nxrt_ep_api::Result<()> {
            Err(EpError::NotInitialized)
        }
        fn copy_async(
            &self,
            _: &DeviceBuffer,
            _: &mut DeviceBuffer,
            _: usize,
        ) -> nxrt_ep_api::Result<Fence> {
            Err(EpError::NotInitialized)
        }
        fn sync(&self) -> nxrt_ep_api::Result<()> {
            Err(EpError::NotInitialized)
        }
    }

    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_host_region_compiler(Arc::new(HostGapCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    Default::default(),
                ),
                op_filter: None,
                requires_device_offer: true,
            })),
    );
    let (device, ledger) = governed_rocm_cover_provider(host.clone())?;
    let device = Arc::new(device.with_mixed_device_placement(64 << 10)?);
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let count = graph.intern_symbol("count");
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let absolute = graph.create_named_value("absolute", DataType::Float32, static_shape([2]));
    let coords = graph.create_named_value(
        "coords",
        DataType::Int64,
        vec![nxrt_ir::Dim::Static(1), count.into()],
    );
    let y = graph.create_named_value("shape", DataType::Int64, static_shape([2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y, absolute]);
    let abs = graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(x)], vec![absolute]));
    let nonzero = graph.insert_node(Node::new(
        NodeId(0),
        "NonZero",
        vec![Some(absolute)],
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
    let order = ExecutionProviderOrder::new(host.clone()).then(device);
    let builder = InferenceSession::builder().model_graph(graph, weights);
    let (builder, host_ep) = if configured_fallback {
        (
            builder
                .execution_providers(order)
                .cpu_fallback_provider(host),
            EpId(2),
        )
    } else {
        (
            builder.execution_providers(order.then(Arc::new(DecliningLegacyProvider))),
            EpId(0),
        )
    };
    let mut session = builder.build()?;
    let plan = session
        .heterogeneous_plan()
        .expect("expected the ordered Device/Host retry");
    let [device, host] = plan.partitions.as_slice() else {
        panic!("expected the Device prefix and Host shape region");
    };
    assert_eq!(
        (device.ep, device.device, device.nodes.as_slice()),
        (EpId(1), DeviceId::new(DeviceType::Rocm, 0), &[abs][..])
    );
    assert_eq!(
        (host.ep, host.device, host.nodes.as_slice()),
        (host_ep, DeviceId::cpu(), &[nonzero, shape][..])
    );
    let [transfer] = plan.transfers.as_slice() else {
        panic!("only the fixed tensor may cross from ROCm to Host");
    };
    assert_eq!(
        (transfer.from_ep, transfer.to_ep, transfer.value),
        (device.ep, host.ep, absolute)
    );
    assert_eq!(
        session.graph().value(coords).shape(),
        [nxrt_ir::Dim::Static(1), count.into()]
    );
    let before_runs = ledger.used(nxrt_memory_api::Tier::Device);
    let mut lane = session.execution_lane();
    for (input, expected_shape, expected_abs) in [
        ([0., 0.], [1, 0], [0., 0.]),
        ([-3., 0.], [1, 1], [3., 0.]),
        ([-2., 4.], [1, 2], [2., 4.]),
    ] {
        let x = Tensor::from_f32(&[2], &input)?;
        let actual = lane.run(&[("x", &x)])?;
        let reference = reference.run(&[("x", &x)])?;
        assert_eq!(actual[0].to_vec_i64(), expected_shape);
        assert_eq!(actual[1].to_vec_f32(), expected_abs);
        for (device, cpu) in actual.iter().zip(&reference) {
            assert_eq!(device.shape, cpu.shape);
            assert_eq!(device.as_bytes(), cpu.as_bytes());
        }
    }
    assert!(
        ledger.used(nxrt_memory_api::Tier::Device) > before_runs,
        "the live execution lane must retain governed Device buffers"
    );
    drop(lane);
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_selects_unpinned_custom_source_cover() -> Result<(), Box<dyn std::error::Error>> {
    check_governed_rocm_unpinned_custom_source_cover(false, false)
}

#[test]
#[ignore = "requires ROCm, mixed placement, and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_recovers_unpinned_custom_source_after_host_first_declines()
-> Result<(), Box<dyn std::error::Error>> {
    check_governed_rocm_unpinned_custom_source_cover(true, false)
}

#[test]
#[ignore = "requires ROCm, mixed placement, and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_keeps_authored_unsqueeze_before_a_custom_host_tail()
-> Result<(), Box<dyn std::error::Error>> {
    check_governed_rocm_unpinned_custom_source_cover(true, true)
}

fn check_governed_rocm_unpinned_custom_source_cover(
    requires_device_offer: bool,
    authored: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::EpId;
    use nxrt_ir::{DeviceId, linalg_ops::TORCH_ATEN_DOMAIN};
    use nxrt_memory_api::Tier;
    use nxrt_session::{ExecutionProviderOrder, PlacementControl};

    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_host_region_compiler(Arc::new(HostGapCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    Default::default(),
                ),
                op_filter: Some("linalg_inv"),
                requires_device_offer,
            })),
    );
    let (device, ledger) = governed_rocm_cover_provider(host.clone())?;
    let device = Arc::new(device.with_mixed_device_placement(64 << 10)?);
    let mut graph = Graph::new();
    let opset = if authored { 11 } else { 29 };
    graph.set_opset_import("", opset);
    graph.set_opset_import(TORCH_ATEN_DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let (operand, shape, unsqueeze) = if authored {
        let shape = static_shape([1, 2, 2]);
        let expanded = graph.create_named_value("expanded", DataType::Float32, shape.clone());
        let mut node = Node::new(NodeId(0), "Unsqueeze", vec![Some(x)], vec![expanded]);
        node.attributes
            .insert("axes".into(), Attribute::Ints(vec![0]));
        (expanded, shape, Some(graph.insert_node(node)))
    } else {
        (x, static_shape([2, 2]), None)
    };
    let magnitude = graph.create_named_value("magnitude", DataType::Float32, shape.clone());
    let y = graph.create_named_value("inverse", DataType::Float32, shape);
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y, magnitude]);
    let abs = graph.insert_node(Node::new(
        NodeId(0),
        "Abs",
        vec![Some(operand)],
        vec![magnitude],
    ));
    let mut inv = Node::new(NodeId(0), "linalg_inv", vec![Some(magnitude)], vec![y]);
    inv.set_domain(TORCH_ATEN_DOMAIN);
    let inv = graph.insert_node(inv);
    let mut reference = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Cpu,
            index: 0,
        })
        .build()?;
    let mut session = InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(ExecutionProviderOrder::new(host).then(device))
        .option("optimization", "none")
        .option("opset_conversion", if authored { "none" } else { "auto" })
        .placement_control(PlacementControl::new())
        .build()?;
    assert!(!session.placement_plan().unwrap().selected_by_region_cost);
    let plan = session
        .heterogeneous_plan()
        .expect("expected an unpinned Device/Host cover");
    let (host, device_regions) = plan
        .partitions
        .split_last()
        .expect("ROCm and Native CPU cover");
    let device_nodes: Vec<_> = unsqueeze.into_iter().chain([abs]).collect();
    assert_eq!(
        device_regions
            .iter()
            .flat_map(|region| region.nodes.iter().copied())
            .collect::<Vec<_>>(),
        device_nodes
    );
    let device_id = DeviceId::new(DeviceType::Rocm, 0);
    assert!(
        device_regions
            .iter()
            .all(|region| region.ep == EpId(1) && region.device == device_id)
    );
    assert_eq!(
        (host.ep, host.device, host.nodes.as_slice()),
        (EpId(0), DeviceId::cpu(), &[inv][..])
    );
    let [edge] = plan.transfers.as_slice() else {
        panic!("only the fixed magnitude tensor may cross from ROCm to Host");
    };
    assert_eq!(
        (edge.value, edge.from_ep, edge.to_ep),
        (magnitude, EpId(1), host.ep)
    );
    assert_eq!((edge.from, edge.to), (device_id, host.device));
    assert_eq!(session.graph().node(inv).domain(), TORCH_ATEN_DOMAIN);
    assert_eq!(session.graph().opset_import(""), Some(opset));
    assert_eq!(session.graph().opset_import(TORCH_ATEN_DOMAIN), Some(1));
    if let Some(unsqueeze) = unsqueeze {
        let node = session.graph().node(unsqueeze);
        assert_eq!(node.inputs(), &[Some(x)]);
        assert!(matches!(node.attr("axes"), Some(Attribute::Ints(axes)) if axes == &[0]));
    }

    let before_runs = ledger.used(Tier::Device);
    let mut lane = session.execution_lane();
    for (input, expected_inverse) in [
        ([-2., 0., 0., -4.], [0.5, 0., 0., 0.25]),
        ([-4., 2., 0., -2.], [0.25, -0.25, 0., 0.5]),
    ] {
        let x = Tensor::from_f32(&[2, 2], &input)?;
        let outputs = lane.run(&[("x", &x)])?;
        let expected = reference.run(&[("x", &x)])?;
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs.len(), expected.len());
        let expected_shape: &[usize] = if authored { &[1, 2, 2] } else { &[2, 2] };
        assert!(outputs.iter().all(|output| output.shape == expected_shape));
        assert_eq!(outputs[0].to_vec_f32(), expected_inverse);
        assert_eq!(outputs[1].to_vec_f32(), input.map(f32::abs));
        for (device, cpu) in outputs.iter().zip(&expected) {
            assert_eq!(device.shape, cpu.shape);
            assert_eq!(device.as_bytes(), cpu.as_bytes());
        }
    }
    assert!(ledger.used(Tier::Device) > before_runs);
    drop(lane);
    drop(session);
    assert_eq!(ledger.used(Tier::Device), 0);
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_splits_a_partially_pinned_remainder() -> Result<(), Box<dyn std::error::Error>> {
    check_rocm_partially_pinned_remainder(
        &["Abs", "Neg", "Abs", "Neg"],
        &[&[0], &[1], &[2], &[3]],
        [-3., -2.],
        Some(16),
    )
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_tries_another_host_cut_after_device_declines()
-> Result<(), Box<dyn std::error::Error>> {
    check_rocm_partially_pinned_remainder(
        &["Abs", "Neg", "Neg", "Abs"],
        &[&[0], &[1, 2], &[3]],
        [3., 2.],
        None,
    )
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_tries_another_optional_host_cut() -> Result<(), Box<dyn std::error::Error>> {
    check_rocm_partially_pinned_remainder(
        &["Abs", "Neg", "Abs", "Neg", "Neg", "Abs"],
        &[&[0], &[1], &[2], &[3, 4], &[5]],
        [3., 2.],
        None,
    )
}

fn check_rocm_partially_pinned_remainder(
    ops: &[&str],
    regions: &[&[usize]],
    expected: [f32; 2],
    modeled_device_ceiling: Option<u64>,
) -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::EpId;
    use nxrt_session::{ExecutionProviderOrder, PlacementControl, RegionSelector};

    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_host_region_compiler(Arc::new(HostGapCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    Default::default(),
                ),
                op_filter: Some("Neg"),
                requires_device_offer: true,
            })),
    );
    let (device, ledger) = governed_rocm_cover_provider(host.clone())?;
    let device = Arc::new(device.with_mixed_device_placement(64 << 10)?);
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    graph.set_inputs(vec![x]);
    let mut input = x;
    let nodes: Vec<_> = ops
        .iter()
        .map(|&op| {
            let output = graph.create_named_value(
                format!("edge_{}", input.0),
                DataType::Float32,
                static_shape([2]),
            );
            let node = graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]));
            input = output;
            node
        })
        .collect();
    graph.set_outputs(vec![input]);
    let builder = |control| {
        InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(ExecutionProviderOrder::new(host.clone()).then(device.clone()))
            .placement_control(control)
    };
    let control = PlacementControl::new()
        .pin_region(RegionSelector::Nodes([nodes[0]].into()), EpId(1))
        .pin_region(RegionSelector::Nodes([nodes[1]].into()), EpId(0));
    let control = if let Some(ceiling) = modeled_device_ceiling {
        let Err(error) = builder(control.clone().max_device_bytes(EpId(1), ceiling - 1)).build()
        else {
            panic!("a ceiling below the fixed Device work must reject the cover");
        };
        assert!(
            matches!(&error, nxrt_session::SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("required Device/Host assignment already exceeds")
                    && placement_summary.contains("exceeds its budget")),
            "{error}"
        );
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
        control.max_device_bytes(EpId(1), ceiling)
    } else {
        control
    };
    let mut session = builder(control).build()?;
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.transfers.len(), regions.len() - 1);
    assert_eq!(plan.partitions.len(), regions.len());
    for (index, (part, region)) in plan.partitions.iter().zip(regions).enumerate() {
        let on_device = index % 2 == 0;
        assert_eq!(
            part.nodes,
            region
                .iter()
                .map(|&member| nodes[member])
                .collect::<Vec<_>>()
        );
        assert_eq!(part.ep, EpId(u32::from(on_device)));
        assert_eq!(
            part.device,
            if on_device {
                nxrt_ir::DeviceId::new(DeviceType::Rocm, 0)
            } else {
                nxrt_ir::DeviceId::cpu()
            }
        );
    }
    let x = Tensor::from_f32(&[2], &[-3., 2.])?;
    assert_eq!(session.run(&[("x", &x)])?[0].to_vec_f32(), expected);
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);

    let rejected_device = PlacementControl::new()
        .pin_region(
            RegionSelector::Nodes(nodes[..2].iter().copied().collect()),
            EpId(1),
        )
        .pin_region(
            RegionSelector::Nodes(nodes[2..].iter().copied().collect()),
            EpId(0),
        );
    let Err(error) = builder(rejected_device).build() else {
        panic!("ROCm must not move an unclaimed pinned node to Host");
    };
    assert!(
        matches!(&error, nxrt_session::SessionError::Ep(nxrt_ep_api::EpError::KernelFailed(reason))
            if reason.contains("declined proposed Device region")),
        "{error}"
    );
    let missing_host = PlacementControl::new()
        .pin_region(RegionSelector::Nodes([nodes[0]].into()), EpId(1))
        .pin_region(
            RegionSelector::Nodes(nodes[1..].iter().copied().collect()),
            EpId(0),
        );
    let Err(error) = builder(missing_host).build() else {
        panic!("the Host compiler cannot claim the pinned remainder");
    };
    assert!(
        matches!(&error, nxrt_session::SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("no complete closed cover of the pinned Host remainder")),
        "{error}"
    );
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_reports_work_for_its_lowered_arithmetic_region()
-> Result<(), Box<dyn std::error::Error>> {
    for opset in [17, 29] {
        check_governed_rocm_arithmetic_work(opset)?;
    }
    Ok(())
}

fn check_governed_rocm_arithmetic_work(opset: u64) -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::EpId;
    use nxrt_session::{ExecutionProviderOrder, PlacementControl, RegionSelector};

    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                Default::default(),
            ))),
    );
    let (device, ledger) = governed_rocm_cover_provider(host.clone())?;
    let device = Arc::new(device.with_mixed_device_placement(64 << 10)?);
    let mut source = Graph::new();
    source.set_opset_import("", opset);
    let [x, doubled, magnitude, root, squared, y] =
        ["x", "doubled", "magnitude", "root", "squared", "y"]
            .map(|name| source.create_named_value(name, DataType::Float32, static_shape([2])));
    source.set_inputs(vec![x]);
    source.set_outputs(vec![y]);
    let add = source.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(x)],
        vec![doubled],
    ));
    let abs = source.insert_node(Node::new(
        NodeId(0),
        "Abs",
        vec![Some(doubled)],
        vec![magnitude],
    ));
    let sqrt = source.insert_node(Node::new(
        NodeId(0),
        "Sqrt",
        vec![Some(magnitude)],
        vec![root],
    ));
    let mul = source.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(root), Some(root)],
        vec![squared],
    ));
    let neg = source.insert_node(Node::new(NodeId(0), "Neg", vec![Some(squared)], vec![y]));
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let offers = device.strict_device_region_offers(&source, &resolver, None, &[&[neg]])?;
    let [offer] = offers.as_slice() else {
        panic!("one closed ROCm region for the four arithmetic nodes");
    };
    assert_eq!(offer.claim().node_ids, [add, abs, sqrt, mul]);
    let work = offer
        .claim()
        .lowered_work
        .as_deref()
        .unwrap_or_else(|| panic!("AMD reports its lowered recipe at source opset {opset}"));
    assert_eq!(work.len(), 4);
    for (kernel, bytes) in work.iter().zip([24, 16, 16, 24]) {
        assert_eq!(kernel.bytes_moved, bytes);
        assert_eq!(kernel.flops, Some(2));
        assert_eq!(kernel.compute_dtype, Some(DataType::Float32));
        assert_eq!(kernel.launch_count, 1);
    }
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    drop(offers);

    let mut other = source.clone();
    other.node_mut(neg).set_op_type("Log");
    let offers = device.strict_device_region_offers(&other, &resolver, None, &[])?;
    let [offer] = offers.as_slice() else {
        panic!("the mixed ROCm recipe must still be admitted");
    };
    assert_eq!(offer.claim().node_ids.len(), 5);
    assert!(offer.claim().lowered_work.is_none());
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    drop(offers);

    let mut session = InferenceSession::builder()
        .model_graph(source, weights)
        .execution_providers(ExecutionProviderOrder::new(host).then(device))
        .option("optimization", "none")
        .placement_control(
            PlacementControl::new()
                .pin_region(RegionSelector::Nodes([add, abs, sqrt, mul].into()), EpId(1))
                .pin_region(RegionSelector::Nodes([neg].into()), EpId(0)),
        )
        .build()?;
    let plan = session.heterogeneous_plan().unwrap();
    let [device, host] = plan.partitions.as_slice() else {
        panic!("expected the reported Device region and the pinned Host complement");
    };
    assert_eq!(device.nodes, [add, abs, sqrt, mul]);
    assert_eq!(device.device, nxrt_ir::DeviceId::new(DeviceType::Rocm, 0));
    assert_eq!(host.nodes, [neg]);
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(session.graph().opset_import(""), Some(opset));
    let x = Tensor::from_f32(&[2], &[-3., 2.])?;
    let actual = session.run(&[("x", &x)])?[0].to_vec_f32();
    assert_eq!(actual.len(), 2);
    for (actual, expected) in actual.iter().zip([-6., -4.]) {
        assert!((actual - expected).abs() <= 2e-6);
    }
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_selects_a_cheaper_complete_calibrated_cover()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_cost_model::{DeviceKey, DeviceProfile, MemoryBandwidth, TransferProfile};
    use nxrt_ep_api::EpId;
    use nxrt_ir::DeviceId;
    use nxrt_session::{
        EpHardwareProfile, ExecutionProviderOrder, PlacementControl, PlacementCostModel,
        RegionSelector,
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
    let (device, ledger) = governed_rocm_cover_provider(host.clone())?;
    let device = Arc::new(device.with_mixed_device_placement(64 << 10)?);
    let host_key = DeviceKey::from(DeviceId::cpu());
    let device_key = DeviceKey::from(DeviceId::new(DeviceType::Rocm, 0));
    let mut model = PlacementCostModel::new();
    for (key, launch) in [
        (host_key.clone(), Duration::ZERO),
        (device_key.clone(), Duration::from_micros(2)),
    ] {
        let mut profile = DeviceProfile::new("synthetic arbitration calibration");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e9)]);
        profile.compute_throughput.set(DataType::Float32, 1.0e9);
        profile.launch_overhead = Some(launch);
        model.set_hardware_profile(
            key,
            EpHardwareProfile::from_device_profile(profile)
                .with_dispatch_overhead(Duration::from_micros(1)),
        );
    }
    let link = TransferProfile {
        latency_base: Some(Duration::from_micros(20)),
        pageable_bandwidth: Some(1.0e9),
        ..Default::default()
    };
    model.set_transfer_profile(device_key.clone(), host_key.clone(), link.clone());
    let incomplete = model.clone();
    model.set_transfer_profile(host_key, device_key, link);

    let mut source = Graph::new();
    source.set_opset_import("", 17);
    let [x, doubled, positive, second] = ["x", "doubled", "positive", "second"]
        .map(|name| source.create_named_value(name, DataType::Float32, static_shape([2])));
    source.set_inputs(vec![x]);
    source.set_outputs(vec![second]);
    let head = source.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(x)],
        vec![doubled],
    ));
    let bridge = source.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(doubled)],
        vec![positive],
    ));
    let tail = source.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(positive), Some(positive)],
        vec![second],
    ));
    for (calibration, tail_owner, host_end) in [
        (None, EpId(0), true),
        (Some(incomplete), EpId(0), true),
        (Some(model.clone()), EpId(1), true),
        (Some(model), EpId(1), false),
    ] {
        let mut graph = source.clone();
        let mut host_nodes = vec![bridge];
        if host_end {
            let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
            host_nodes.push(graph.insert_node(Node::new(
                NodeId(0),
                "Relu",
                vec![Some(second)],
                vec![y],
            )));
            graph.set_outputs(vec![y]);
        }
        let mut builder = InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_providers(ExecutionProviderOrder::new(device.clone()).then(host.clone()))
            .option("optimization", "none")
            .placement_control(
                PlacementControl::new()
                    .pin_region(RegionSelector::Nodes([head].into()), EpId(0))
                    .pin_region(
                        RegionSelector::Nodes(host_nodes.into_iter().collect()),
                        EpId(1),
                    ),
            );
        if let Some(model) = calibration {
            builder = builder.placement_cost_model(model);
        }
        let mut session = builder.build()?;
        let plan = session.heterogeneous_plan().unwrap();
        let report = session.placement_plan().unwrap();
        assert_eq!(report.heterogeneous.node_placement, plan.node_placement);
        assert_eq!(report.heterogeneous.transfers, plan.transfers);
        assert_eq!(plan.node_placement[&head], EpId(0));
        assert_eq!(plan.node_placement[&bridge], EpId(1));
        assert_eq!(plan.node_placement[&tail], tail_owner);
        let ranked = tail_owner == EpId(1);
        assert_eq!(plan.transfers.len(), if ranked { 1 } else { 3 });
        assert_eq!(report.public_device_copies.len(), 1);
        assert_eq!(report.public_device_copies[0].value, x);
        assert_eq!(report.public_device_copies[0].cost.is_some(), ranked);
        assert_eq!(report.total_estimated_time.is_some(), ranked);
        assert_eq!(report.selected_by_region_cost, ranked);
        if ranked {
            assert!(!report.has_lower_bound_estimates);
        }
        let x = Tensor::from_f32(&[2], &[3., -2.])?;
        assert_eq!(session.run(&[("x", &x)])?[0].to_vec_f32(), [12., 0.]);
        drop(session);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_compares_unpinned_whole_covers() -> Result<(), Box<dyn std::error::Error>> {
    check_rocm_unpinned_covers(&[0], 17, false)
}

#[test]
#[ignore = "requires two visible ROCm devices and the AMD GPU plugin cdylib"]
fn governed_rocm_compares_covers_on_distinct_devices() -> Result<(), Box<dyn std::error::Error>> {
    check_rocm_unpinned_covers(&[0, 1], 29, false)
}

#[test]
#[ignore = "requires ROCm, default mixed placement, and the matching AMD GPU plugin cdylib"]
fn governed_rocm_prices_a_mixed_cover_with_a_host_negation_tail()
-> Result<(), Box<dyn std::error::Error>> {
    check_rocm_unpinned_covers(&[0], 17, true)
}

fn check_rocm_unpinned_covers(
    ordinals: &[u32],
    opset: u64,
    with_host_tail: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_cost_model::{Cost, DeviceKey, DeviceProfile, MemoryBandwidth, TransferProfile};
    use nxrt_ep_api::EpId;
    use nxrt_ir::DeviceId;
    use nxrt_session::{
        EpHardwareProfile, ExecutionProviderOrder, PlacementControl, PlacementCostModel,
        RegionSelector,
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
    let mut order = ExecutionProviderOrder::new(host.clone());
    let mut ledgers = Vec::new();
    for &ordinal in ordinals {
        let (device, ledger) = governed_rocm_cover_provider_on(host.clone(), ordinal)?;
        order = order.then(Arc::new(device.with_mixed_device_placement(64 << 10)?));
        ledgers.push(ledger);
    }
    let host_key = DeviceKey::cpu();
    let priced_device = DeviceId::new(DeviceType::Rocm, *ordinals.last().unwrap());
    let device_key = DeviceKey::from(priced_device);
    let mut model = PlacementCostModel::new();
    let other_keys = ordinals[..ordinals.len() - 1]
        .iter()
        .map(|&ordinal| DeviceKey::from(DeviceId::new(DeviceType::Rocm, ordinal)));
    let profiles = [(host_key.clone(), 1.0e3), (device_key.clone(), 1.0e9)]
        .into_iter()
        .chain(other_keys.clone().map(|key| (key, 1.0e5)));
    for (key, bandwidth) in profiles {
        let mut profile = DeviceProfile::new("synthetic arbitration calibration");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, bandwidth)]);
        profile.compute_throughput.set(DataType::Float32, 1.0e9);
        profile.launch_overhead = Some(Duration::from_micros(1));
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
    model.set_transfer_profile(device_key.clone(), host_key.clone(), link.clone());
    let incomplete = model.clone();
    model.set_transfer_profile(host_key.clone(), device_key.clone(), link.clone());
    let cheap = model.clone();
    let mut cases = vec![
        (None, false, None),
        (Some(incomplete), false, None),
        (Some(model.clone()), true, None),
    ];
    if ordinals.len() == 1 && !with_host_tail {
        cases.push((Some(model.clone()), true, Some(24)));
        cases.push((Some(model.clone()), false, Some(15)));
    }
    if with_host_tail {
        let mut expensive = model.clone();
        expensive.set_transfer_profile(
            device_key,
            host_key.clone(),
            TransferProfile {
                latency_base: Some(Duration::from_secs(1)),
                ..link.clone()
            },
        );
        cases.push((Some(expensive), false, None));
    }
    if ordinals.len() > 1 {
        for key in other_keys {
            model.set_transfer_profile(host_key.clone(), key.clone(), link.clone());
            model.set_transfer_profile(key, host_key.clone(), link.clone());
        }
        cases.push((Some(model), true, None));
    }

    let mut source = Graph::new();
    source.set_opset_import("", opset);
    let [x, magnitude, doubled, difference, product, y] =
        ["x", "magnitude", "doubled", "difference", "product", "y"]
            .map(|name| source.create_named_value(name, DataType::Float32, static_shape([2])));
    source.set_inputs(vec![x]);
    source.set_outputs(vec![y]);
    let head = source.insert_node(Node::new(NodeId(0), "Abs", vec![Some(x)], vec![magnitude]));
    for (op, inputs, output) in [
        ("Add", [magnitude, magnitude], doubled),
        ("Sub", [doubled, x], difference),
        ("Mul", [difference, doubled], product),
    ] {
        source.insert_node(Node::new(
            NodeId(0),
            op,
            inputs.map(Some).to_vec(),
            vec![output],
        ));
    }
    let root = source.insert_node(Node::new(NodeId(0), "Sqrt", vec![Some(product)], vec![y]));
    let tail = with_host_tail.then(|| {
        let negative = source.create_named_value("negative", DataType::Float32, static_shape([2]));
        source.set_outputs(vec![negative]);
        source.insert_node(Node::new(NodeId(0), "Neg", vec![Some(y)], vec![negative]))
    });
    for (calibration, on_device, ceiling) in cases {
        let comparison_requested = calibration.is_some();
        let control = ceiling.map_or_else(PlacementControl::new, |ceiling| {
            PlacementControl::new().max_device_bytes(EpId(1), ceiling)
        });
        let mut builder = InferenceSession::builder()
            .model_graph(source.clone(), weights.clone())
            .execution_providers(order.clone())
            .option("optimization", "none")
            .placement_control(control);
        if let Some(model) = calibration {
            builder = builder.placement_cost_model(model);
        }
        let mut session = builder.build()?;
        let plan = session.heterogeneous_plan().unwrap();
        let report = session.placement_plan().unwrap();
        let selected_device = if let (true, Some(tail)) = (on_device, tail) {
            let [device, host] = plan.partitions.as_slice() else {
                panic!("expected a ROCm region and a CPU negation");
            };
            assert_eq!(device.nodes.len() + 1, source.num_nodes());
            assert_eq!(host.device, DeviceId::cpu());
            assert_eq!(host.nodes, [tail]);
            let [edge] = plan.transfers.as_slice() else {
                panic!("the mixed cover needs one Device-to-Host copy");
            };
            assert_eq!(
                (edge.value, edge.from, edge.to),
                (y, priced_device, DeviceId::cpu())
            );
            device.device
        } else {
            let [part] = plan.partitions.as_slice() else {
                panic!("expected a complete Host or Device region");
            };
            assert!(plan.transfers.is_empty());
            part.device
        };
        assert_eq!(
            selected_device,
            if on_device {
                priced_device
            } else {
                DeviceId::cpu()
            },
        );
        assert_eq!(report.selected_by_region_cost, on_device);
        if comparison_requested {
            assert!(report.total_estimated_time.is_some());
        }
        assert_eq!(
            report.public_device_copies.len(),
            if on_device {
                if with_host_tail { 1 } else { 2 }
            } else {
                0
            }
        );
        if on_device && with_host_tail {
            let copy_cost = Some(Cost::estimate(Duration::from_nanos(1_008), 8));
            assert_eq!(report.public_device_copies[0].value, x);
            assert_eq!(report.public_device_copies[0].to, priced_device);
            assert_eq!(report.public_device_copies[0].cost, copy_cost);
            assert_eq!(report.partitions[1].estimated_transfer_in_cost, copy_cost);
        }
        assert!(
            ledgers[..ledgers.len() - 1]
                .iter()
                .all(|ledger| ledger.used(nxrt_memory_api::Tier::Device) == 0)
        );
        let x = Tensor::from_f32(&[2], &[-3., 2.])?;
        let output = session.run(&[("x", &x)])?[0].to_vec_f32();
        assert_eq!(output.len(), 2);
        let expected =
            [54_f32.sqrt(), 8_f32.sqrt()].map(|value| if with_host_tail { -value } else { value });
        for (actual, expected) in output.iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= 2e-6,
                "opset {opset} on {selected_device:?}: got {actual}, expected {expected}",
            );
        }
        drop(session);
        assert!(
            ledgers
                .iter()
                .all(|ledger| ledger.used(nxrt_memory_api::Tier::Device) == 0)
        );
    }
    if let Some(tail) = tail {
        for (calibrated, pin_host_root, device_nodes) in [
            (false, false, Some(1)),
            (true, false, Some(5)),
            (true, true, None),
        ] {
            let mut control =
                PlacementControl::new().pin_region(RegionSelector::Nodes([head].into()), EpId(1));
            if pin_host_root {
                control = control.pin_region(RegionSelector::Nodes([root].into()), EpId(0));
            }
            let mut builder = InferenceSession::builder()
                .model_graph(source.clone(), weights.clone())
                .execution_providers(order.clone())
                .option("optimization", "none")
                .placement_control(control);
            if calibrated {
                builder = builder.placement_cost_model(cheap.clone());
            }
            let mut session = builder.build()?;
            let plan = session.heterogeneous_plan().unwrap();
            assert_eq!(plan.node_placement[&head], EpId(1));
            assert_eq!(plan.node_placement[&tail], EpId(0));
            if pin_host_root {
                assert_eq!(plan.node_placement[&root], EpId(0));
            }
            if let Some(device_nodes) = device_nodes {
                let [device, host] = plan.partitions.as_slice() else {
                    panic!("expected a Device prefix followed by a Host tail");
                };
                assert_eq!(device.device, priced_device);
                assert_eq!(device.nodes.len(), device_nodes);
                assert_eq!(host.device, DeviceId::cpu());
                assert_eq!(plan.transfers.len(), 1);
                assert_eq!(
                    session.placement_plan().unwrap().selected_by_region_cost,
                    calibrated
                );
            }
            let x = Tensor::from_f32(&[2], &[-3., 2.])?;
            let output = session.run(&[("x", &x)])?[0].to_vec_f32();
            assert_eq!(output.len(), 2);
            for (actual, expected) in output.iter().zip([-54_f32.sqrt(), -8_f32.sqrt()]) {
                assert!((actual - expected).abs() <= 2e-6);
            }
            drop(session);
            assert_eq!(ledgers[0].used(nxrt_memory_api::Tier::Device), 0);
        }

        // Relu is Host-only too, but only Neg is pinned. The whole-Device
        // remainder must decline; the Device's own source offer can leave
        // both Host operators together.
        let relu_out = source.create_named_value("relu_out", DataType::Float32, static_shape([2]));
        let relu = source.insert_node(Node::new(NodeId(0), "Relu", vec![Some(y)], vec![relu_out]));
        source.replace_input(tail, 0, Some(relu_out));
        for (calibrated, pin_host_root, mixed) in [
            (false, false, false),
            (true, false, true),
            (true, true, false),
        ] {
            let mut control =
                PlacementControl::new().pin_region(RegionSelector::Nodes([tail].into()), EpId(0));
            if pin_host_root {
                control = control.pin_region(RegionSelector::Nodes([root].into()), EpId(0));
            }
            let mut builder = InferenceSession::builder()
                .model_graph(source.clone(), weights.clone())
                .execution_providers(order.clone())
                .option("optimization", "none")
                .placement_control(control);
            if calibrated {
                builder = builder.placement_cost_model(cheap.clone());
            }
            let mut session = builder.build()?;
            let plan = session.heterogeneous_plan().unwrap();
            assert_eq!(plan.node_placement[&tail], EpId(0));
            assert_eq!(plan.node_placement[&relu], EpId(0));
            assert_eq!(plan.node_placement[&root], EpId(u32::from(mixed)));
            assert_eq!(plan.transfers.len(), usize::from(mixed));
            let report = session.placement_plan().unwrap();
            assert_eq!(report.selected_by_region_cost, mixed);
            assert_eq!(report.public_device_copies.len(), usize::from(mixed));
            if mixed {
                let [device, host] = plan.partitions.as_slice() else {
                    panic!("expected a Device prefix and one Host remainder");
                };
                assert_eq!(device.device, priced_device);
                assert_eq!(host.nodes, [tail, relu]);
            } else {
                assert_eq!(plan.partitions.len(), 1);
                assert_eq!(plan.partitions[0].device, DeviceId::cpu());
            }
            let input = Tensor::from_f32(&[2], &[-3., 2.])?;
            let output = session.run(&[("x", &input)])?[0].to_vec_f32();
            assert_eq!(output.len(), 2);
            for (actual, expected) in output.iter().zip([-54_f32.sqrt(), -8_f32.sqrt()]) {
                assert!((actual - expected).abs() <= 2e-6);
            }
            drop(session);
            assert_eq!(ledgers[0].used(nxrt_memory_api::Tier::Device), 0);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_pointwise_refuses_unfunded_device_io_and_releases_leases()
-> Result<(), Box<dyn std::error::Error>> {
    check_governed_rocm_pointwise(GovernedFixture::Pointwise)
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_pointwise_seals_initializer_weights_at_compile()
-> Result<(), Box<dyn std::error::Error>> {
    check_governed_rocm_pointwise(GovernedFixture::Weighted)
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_privately_lowers_legacy_unsqueeze_region() -> Result<(), Box<dyn std::error::Error>>
{
    check_governed_rocm_pointwise(GovernedFixture::Legacy { terminal: false })?;
    check_governed_rocm_pointwise(GovernedFixture::Legacy { terminal: true })
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn governed_rocm_offers_and_compiles_unsqueeze_with_owned_axes()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::StrictDeviceProbe;
    use nxrt_memory_api::Tier;

    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let limits = nxrt_loader::OnnxLoadLimits::default();
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            ))),
    );
    for (axis, expected_output, private_rank_known) in [
        (0_i64, [1, 4], true),
        (0, [1, 4], false),
        (-1, [4, 1], true),
        (2, [1, 4], true),
    ] {
        let (device, ledger) = governed_rocm_cover_provider(host.clone())?;
        let device = Arc::new(device);
        ledger.set_limit(Tier::Device, 0);
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
        let shape_operand = graph.create_named_value("operand", DataType::Int64, static_shape([1]));
        graph.set_initializer(
            shape_operand,
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![1],
                axis.to_le_bytes().to_vec(),
            ))),
        );
        let value =
            graph.create_named_value("value", DataType::Float32, static_shape(expected_output));
        let count = graph.intern_symbol("nonzeros");
        let coordinates =
            graph.create_value(DataType::Int64, vec![nxrt_ir::Dim::Static(2), count.into()]);
        if !private_rank_known {
            graph.value_mut(coordinates).clear_shape();
        }
        let shape = graph.create_named_value("shape", DataType::Int64, static_shape([2]));
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![value, shape]);
        let unsqueeze = graph.insert_node(Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(x), Some(shape_operand)],
            vec![value],
        ));
        let nonzero = graph.insert_node(Node::new(
            NodeId(0),
            "NonZero",
            vec![Some(value)],
            vec![coordinates],
        ));
        let shape_node = graph.insert_node(Node::new(
            NodeId(0),
            "Shape",
            vec![Some(coordinates)],
            vec![shape],
        ));
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        let claims = StrictDeviceProbe::source_candidates(
            &graph,
            Some(&resolver),
            device.library()?,
            device.spec().registration(),
            None,
            None,
        )?;
        let claim = claims
            .iter()
            .find(|claim| claim.node_ids.contains(&unsqueeze))
            .expect("ROCm discovery omitted Unsqueeze with an owned shape operand");
        assert_eq!(claim.node_ids, [unsqueeze]);
        assert_eq!(claim.input_values, [x, shape_operand]);
        assert_eq!(claim.output_values, [value]);
        let cut = [&claim.node_ids[..]];
        let host_offers = nxrt_ep_api::SourceRegionClaim::query_with_retained_regions(
            host.as_ref(),
            &graph,
            &resolver,
            None,
            &cut,
        )?;
        ledger.set_limit(Tier::Device, 64 << 20);

        // SAFETY: the first-party AMD factory retains independent ComputeInfos on one HIP context.
        let compiled = unsafe {
            InferenceSession::from_selected_device_regions(
                &graph,
                &weights,
                host.clone(),
                host_offers,
                device,
                Some(&cut),
                64 << 10,
                &limits,
            )
        };
        if axis == 2 {
            let Err(error) = compiled else {
                panic!("exact confirmation accepted an axis outside the output rank");
            };
            assert!(
                error
                    .to_string()
                    .contains("declined proposed Device region"),
                "{error}"
            );
            assert_eq!(ledger.used(Tier::Device), 0);
            continue;
        }
        let mut session = compiled?;
        assert_eq!(
            session.graph().value(coordinates).tensor_shape().is_some(),
            private_rank_known
        );
        let plan = session.heterogeneous_plan().unwrap();
        let [device, host] = plan.partitions.as_slice() else {
            panic!("expected a ROCm region feeding one Native CPU region");
        };
        assert_eq!(device.device.device_type, DeviceType::Rocm);
        assert_eq!(device.nodes, [unsqueeze]);
        assert_eq!(host.device.device_type, DeviceType::Cpu);
        assert_eq!(host.nodes, [nonzero, shape_node]);
        let [transfer] = plan.transfers.as_slice() else {
            panic!("the shaped output is the only cross-EP edge");
        };
        assert_eq!(
            (transfer.from_ep, transfer.to_ep, transfer.value),
            (device.ep, host.ep, value)
        );
        assert!(ledger.used(Tier::Device) > 0);
        let data = [-2., 0., 4., 1.];
        let x = Tensor::from_f32(&[4], &data)?;
        let result = session.run(&[("x", &x)])?;
        assert_eq!(result[0].shape, expected_output);
        assert_eq!(result[0].to_vec_f32(), data);
        assert_eq!(result[1].to_vec_i64(), [2, 3]);
        drop(session);
        assert_eq!(ledger.used(Tier::Device), 0);
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum GovernedFixture {
    Pointwise,
    Weighted,
    Legacy { terminal: bool },
}

fn check_governed_rocm_pointwise(
    fixture: GovernedFixture,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::sync::Arc;

    use nxrt_ep_api::abi::GovernedDeviceMemory;
    use nxrt_ep_cpu::CpuExecutionProvider;
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
    use nxrt_session::PluginExecutionProvider;
    use nxrt_session::plugin_interop::{
        PluginDeviceGeometry, StrictDevicePluginSpec, amdgpu::discover_amdgpu_plugin_library,
    };

    let with_weights = matches!(fixture, GovernedFixture::Weighted);
    let legacy_region = matches!(fixture, GovernedFixture::Legacy { .. });
    let terminal = matches!(fixture, GovernedFixture::Legacy { terminal: true });
    let mut graph = Graph::new();
    let opset = if legacy_region { 11 } else { 29 };
    graph.set_opset_import("", opset);
    let len = if with_weights { (1 << 18) + 4 } else { 4 };
    let x = graph.create_named_value("x", DataType::Float32, static_shape([len]));
    let output_shape = if legacy_region {
        static_shape([1, len])
    } else {
        static_shape([len])
    };
    let y = graph.create_named_value("y", DataType::Float32, output_shape.clone());
    graph.add_input(x);
    graph.add_output(y);
    if with_weights {
        let bias = graph.create_named_value("bias", DataType::Float32, static_shape([1]));
        let scale = graph.create_named_value("scale", DataType::Float32, static_shape([len]));
        for (id, count, value) in [(bias, 1, 1_f32), (scale, len, 2_f32)] {
            graph.set_initializer(
                id,
                nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                    DataType::Float32,
                    vec![count],
                    value.to_le_bytes().repeat(count),
                ))),
            );
        }
        let scaled = graph.create_value(DataType::Float32, static_shape([len]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(x), Some(scale)],
            vec![scaled],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(scaled), Some(bias)],
            vec![y],
        ));
    } else {
        let data = if legacy_region {
            let expanded = if terminal {
                y
            } else {
                graph.create_named_value("expanded", DataType::Float32, output_shape)
            };
            let mut unsqueeze = Node::new(NodeId(0), "Unsqueeze", vec![Some(x)], vec![expanded]);
            unsqueeze
                .attributes
                .insert("axes".into(), Attribute::Ints(vec![0]));
            graph.insert_node(unsqueeze);
            expanded
        } else {
            x
        };
        if !terminal {
            graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(data)], vec![y]));
        }
    }

    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 0, 0, 0);
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let build = || -> Result<InferenceSession, Box<dyn std::error::Error>> {
        // SAFETY: this test loads the matching first-party ROCm Device plugin.
        let spec = unsafe {
            StrictDevicePluginSpec::new_configured(
                discover_amdgpu_plugin_library()?,
                None,
                "amdgpu_ep",
                DeviceType::Rocm,
                Default::default(),
                GovernedDeviceMemory::new(0, Arc::new(LedgerGovernor::new(ledger.clone())))?,
                PluginDeviceGeometry::Static,
            )
        }?;
        Ok(InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .execution_provider(Arc::new(PluginExecutionProvider::new(spec, cpu.clone())?))
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .build()?)
    };
    let sealed_constants = with_weights || legacy_region;
    if sealed_constants {
        let Err(error) = build() else {
            panic!("zero Device budget must deny sealed weights during Compile");
        };
        assert!(
            format!("{error:#}").contains(if legacy_region {
                "fusion weight binding"
            } else {
                "Device initializer binding"
            }),
            "{error:#}"
        );
        assert_eq!(ledger.used(Tier::Device), 0);
        ledger.set_limit(Tier::Device, 16 << 20);
    }
    let session = build()?;
    assert_eq!(session.graph().inputs(), [x]);
    assert_eq!(session.graph().opset_import(""), Some(opset));
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&session);
    let invocation = session.prepare_resident_invocation(&[PluginOutputDisposition::Host])?;
    let bytes = [-3_f32, 2., -1., 5.]
        .map(f32::to_ne_bytes)
        .concat()
        .repeat(len / 4);
    let weight_charge = ledger.used(Tier::Device);
    if sealed_constants {
        let minimum = if with_weights {
            (bytes.len() + 4) as u64
        } else {
            8
        };
        assert!(
            weight_charge >= minimum,
            "immutable operands must be charged before invocation"
        );
        assert!(invocation.upload_input(1, &bytes, None).is_err());
    } else {
        let Err(error) = invocation.upload_input(0, &bytes, None) else {
            panic!("zero Device budget must deny the input allocation");
        };
        assert!(error.to_string().contains("allocator"), "{error}");
        assert_eq!(ledger.used(Tier::Device), 0);
        ledger.set_limit(Tier::Device, 1024);
    }
    let input = invocation.upload_input(0, &bytes, None)?;
    assert!(ledger.used(Tier::Device) >= weight_charge + bytes.len() as u64);
    let outputs = invocation.run(vec![PluginDeviceInput::Resident(&input)], None)?;
    let [PluginDeviceOutput::Host(result)] = outputs.as_slice() else {
        panic!("expected an explicitly read-back HIP output");
    };
    let expected = if terminal {
        [-3_f32, 2., -1., 5.]
    } else if with_weights {
        [-5_f32, 5., -1., 11.]
    } else {
        [3_f32, 2., 1., 5.]
    };
    assert_eq!(
        result,
        &expected.map(f32::to_ne_bytes).concat().repeat(len / 4)
    );
    if !sealed_constants {
        use nxrt_ep_api::abi::DeviceDispatchInput;
        let resident = session.prepare_resident_invocation(&[PluginOutputDisposition::Resident])?;
        let stream = resident.open_device_stream()?;
        assert!(resident.supports_ordered_dispatch_on(&stream));
        let mut calls = [
            resident.prepare_bound_dispatch(
                &stream,
                &[&input],
                &mut vec![stream.allocate(bytes.len())?],
                &mut vec![],
                None,
            )?,
            resident.prepare_sequence_dispatch(
                &stream,
                &[DeviceDispatchInput::EarlierOutput { call: 0, output: 0 }],
                &mut vec![stream.allocate(bytes.len())?],
                &mut vec![],
                None,
            )?,
        ];
        let done = stream.run_certified_dispatches(&mut calls)?;
        assert_eq!(done.len(), 2);
        for call in done {
            assert_eq!(stream.readback(&call.outputs[0])?, *result);
        }
    }
    drop(input);
    drop(invocation);
    assert_eq!(ledger.used(Tier::Device), weight_charge);
    drop(session);
    assert_eq!(ledger.used(Tier::Device), 0);
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn rocm_plugin_rejects_bad_ordinal_and_unclaimed_matmul() {
    let invalid = build(u32::MAX, DataType::Float32, 29)
        .err()
        .expect("invalid GPU ordinal");
    assert!(format!("{invalid:#}").contains("ordinal"), "{invalid:#}");
    assert!(
        build(0, DataType::Int32, 29).is_err(),
        "strict ROCm must never fall back to CPU MatMul"
    );
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn built_in_rocm_keeps_legacy_matmul_on_the_whole_provider()
-> Result<(), Box<dyn std::error::Error>> {
    let mut session = build(0, DataType::Float32, 28)?;
    assert_whole_rocm(&session);
    assert_eq!(session.graph().opset_import(""), Some(28));
    let a = Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.])?;
    let b = Tensor::from_f32(&[2, 2], &[5., 6., 7., 8.])?;
    assert_eq!(
        session.run(&[("a", &a), ("b", &b)])?[0].to_vec_f32(),
        [19., 22., 43., 50.]
    );
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn standard_opset_conversion_routes_legacy_matmul_to_the_rocm_plugin()
-> Result<(), Box<dyn std::error::Error>> {
    let mut session = builder(0, DataType::Float32, 13)
        .option("opset_conversion", "strict")
        .build()?;
    assert_eq!(session.graph().opset_import(""), Some(29));
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&session);
    let a = Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.])?;
    let b = Tensor::from_f32(&[2, 2], &[5., 6., 7., 8.])?;
    assert_eq!(
        session.run(&[("a", &a), ("b", &b)])?[0].to_vec_f32(),
        [19., 22., 43., 50.]
    );
    assert!(matches!(
        builder(0, DataType::Int32, 13)
            .option("opset_conversion", "strict")
            .build(),
        Err(SessionError::OpsetConversion { diagnostics }) if diagnostics.contains("unsupported after conversion")
    ));
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn ml_opset_conversion_routes_calibrated_svm_classification_to_the_rocm_plugin()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = graph.create_named_value("x", DataType::Int32, static_shape([2, 1]));
    let y = graph.create_named_value("y", DataType::Int64, static_shape([2]));
    let z = graph.create_named_value("z", DataType::Float32, static_shape([2, 5]));
    graph.add_input(x);
    graph.add_output(y);
    graph.add_output(z);
    let labels = [i64::MIN + 7, (1 << 53) + 1, -17, 0, i64::MAX - 3];
    let probabilities = [0.10f32, 0.20, 0.30, 0.25, 0.15];
    let offsets = probabilities
        .iter()
        .enumerate()
        .flat_map(|(i, &p_i)| {
            probabilities[i + 1..]
                .iter()
                .map(move |&p_j| (p_j / p_i).ln())
        })
        .collect();
    let mut node = Node::new(NodeId(0), "SVMClassifier", vec![Some(x)], vec![y, z]);
    node.set_domain("ai.onnx.ml");
    for (name, value) in [
        ("classlabels_ints", Attribute::Ints(labels.to_vec())),
        ("coefficients", Attribute::Floats(vec![1.0; 4])),
        ("support_vectors", Attribute::Floats(vec![1.0])),
        ("vectors_per_class", Attribute::Ints(vec![1, 0, 0, 0, 0])),
        ("rho", Attribute::Floats(vec![0.0; 10])),
        ("prob_a", Attribute::Floats(vec![0.0; 10])),
        ("prob_b", Attribute::Floats(offsets)),
    ] {
        node.attributes.insert(name.into(), value);
    }
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .option("opset_conversion", "strict")
        .build()?;
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&session);
    let bytes = [1i32, -1].map(i32::to_le_bytes).concat();
    let x = Tensor::from_raw(DataType::Int32, vec![2, 1], &bytes)?;
    let output = session.run(&[("x", &x)])?;
    assert_eq!(output[0].to_vec_i64(), [labels[0], labels[4]]);
    assert_eq!(output[1].shape, [2, 5]);
    let scores = output[1].to_vec_f32();
    for row in scores.chunks_exact(5) {
        for (&actual, expected) in row.iter().zip(probabilities) {
            assert!((actual - expected).abs() < 0.004, "{row:?}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn ml_opset_conversion_routes_svm_regression_to_the_rocm_plugin()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3, 1]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, 1]));
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "SVMRegressor", vec![Some(x)], vec![y]);
    node.set_domain("ai.onnx.ml");
    for (name, value) in [
        ("coefficients", Attribute::Floats(vec![0.75, -0.25])),
        ("n_supports", Attribute::Int(2)),
        ("support_vectors", Attribute::Floats(vec![1.0, -2.0])),
        ("kernel_type", Attribute::String("POLY".into())),
        ("kernel_params", Attribute::Floats(vec![0.5, 0.25, 3.0])),
        ("rho", Attribute::Floats(vec![-0.25])),
        ("post_transform", Attribute::String("LOGISTIC".into())),
    ] {
        node.attributes.insert(name.into(), value);
    }
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .option("opset_conversion", "strict")
        .build()?;
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&session);
    let features = [-1.0f32, 0.0, 2.0];
    let x = Tensor::from_f32(&[3, 1], &features)?;
    let scores = session.run(&[("x", &x)])?[0].to_vec_f32();
    for (actual, feature) in scores.iter().zip(features) {
        let score = 0.75 * (0.5 * feature + 0.25).powi(3) - 0.25 * (-feature + 0.25).powi(3) - 0.25;
        let expected = 1.0 / (1.0 + (-score).exp());
        assert!((actual - expected).abs() <= 1e-6, "{scores:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn ml_opset_conversion_routes_linear_classification_to_the_rocm_plugin()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 1]));
    let y = graph.create_named_value("y", DataType::Int64, static_shape([2]));
    let z = graph.create_named_value("z", DataType::Float32, static_shape([2, 3]));
    graph.add_input(x);
    graph.add_output(y);
    graph.add_output(z);
    let mut node = Node::new(NodeId(0), "LinearClassifier", vec![Some(x)], vec![y, z]);
    node.set_domain("ai.onnx.ml");
    for (name, value) in [
        (
            "coefficients",
            Attribute::Floats(vec![-1000.0, -1001.0, 0.0]),
        ),
        (
            "classlabels_ints",
            Attribute::Ints(vec![i64::MIN, i64::MAX, (1 << 53) + 1]),
        ),
        ("post_transform", Attribute::String("SOFTMAX_ZERO".into())),
    ] {
        node.attributes.insert(name.into(), value);
    }
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .option("opset_conversion", "strict")
        .build()?;
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&session);
    let x = Tensor::from_f32(&[2, 1], &[1.0, -1.0])?;
    let outputs = session.run(&[("x", &x)])?;
    assert_eq!(outputs[0].to_vec_i64(), [(1 << 53) + 1, i64::MAX]);
    let scores = outputs[1].to_vec_f32();
    for (actual, expected) in
        scores
            .iter()
            .zip([0.731_058_6, 0.268_941_4, 0., 0.268_941_4, 0.731_058_6, 0.])
    {
        assert!((actual - expected).abs() < 1e-6, "{scores:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn ml_opset_conversion_routes_linear_regression_to_the_rocm_plugin()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "LinearRegressor", vec![Some(x)], vec![y]);
    node.set_domain("ai.onnx.ml");
    for (name, value) in [
        (
            "coefficients",
            Attribute::Floats(vec![1.0, -1.0, -1.0, 1.0]),
        ),
        ("intercepts", Attribute::Floats(vec![0.25, 2.0])),
        ("targets", Attribute::Int(2)),
        ("post_transform", Attribute::String("SOFTMAX".into())),
    ] {
        node.attributes.insert(name.into(), value);
    }
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .option("opset_conversion", "strict")
        .build()?;
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&session);
    let bytes = [16_777_217.0f64, 16_777_216.0]
        .map(f64::to_le_bytes)
        .concat();
    let x = Tensor::from_raw(DataType::Float64, vec![2], &bytes)?;
    let outputs = session.run(&[("x", &x)])?;
    assert_eq!(outputs[0].shape, [1, 2]);
    let scores = outputs[0].to_vec_f32();
    assert!((scores[0] - 0.562_176_5).abs() <= 1e-6, "{scores:?}");
    assert!((scores[0] + scores[1] - 1.0).abs() <= 1e-6, "{scores:?}");
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn ml_opset_conversion_routes_feature_vectorizer_to_the_rocm_plugin()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let a = graph.create_named_value("a", DataType::Int64, static_shape([2, 3]));
    let b = graph.create_named_value("b", DataType::Int64, static_shape([2, 1]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 5]));
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        "FeatureVectorizer",
        vec![Some(a), Some(b)],
        vec![y],
    );
    node.set_domain("ai.onnx.ml");
    node.attributes
        .insert("inputdimensions".into(), Attribute::Ints(vec![2, 3]));
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .option("opset_conversion", "strict")
        .build()?;
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&session);
    let a = Tensor::from_i64(&[2, 3], &[16_777_217, -2, 999, 4, 5, 998])?;
    let b = Tensor::from_i64(&[2, 1], &[7, 8])?;
    let outputs = session.run(&[("a", &a), ("b", &b)])?;
    assert_eq!(outputs[0].shape, [2, 5]);
    assert_eq!(
        outputs[0].to_vec_f32(),
        [16_777_216., -2., 7., 0., 0., 4., 5., 8., 0., 0.]
    );
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn ml_opset_conversion_routes_feature_extraction_to_the_rocm_plugin()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([3]));
    let indices = graph.create_named_value("indices", DataType::Int64, static_shape([2, 2]));
    let y = graph.create_named_value("y", DataType::Float64, static_shape([1, 4]));
    graph.add_input(x);
    graph.add_input(indices);
    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        "ArrayFeatureExtractor",
        vec![Some(x), Some(indices)],
        vec![y],
    );
    node.set_domain("ai.onnx.ml");
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .option("opset_conversion", "strict")
        .build()?;
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&session);
    let bits = [
        0x8000_0000_0000_0000u64,
        0x7ff8_0000_0000_0042,
        0x3ff0_0000_0000_0000,
    ];
    let input = Tensor::from_raw(
        DataType::Float64,
        vec![3],
        &bits.map(u64::to_le_bytes).concat(),
    )?;
    let good = Tensor::from_i64(&[2, 2], &[1, 0, 1, 2])?;
    let outputs = session.run(&[("x", &input), ("indices", &good)])?;
    assert_eq!(outputs[0].shape, [1, 4]);
    assert_eq!(
        outputs[0].as_bytes(),
        [bits[1], bits[0], bits[1], bits[2]]
            .map(u64::to_le_bytes)
            .concat()
    );
    let bad = Tensor::from_i64(&[2, 2], &[0, 1, -1, 2])?;
    let error = session
        .run(&[("x", &input), ("indices", &bad)])
        .expect_err("indices must never wrap around the feature axis");
    assert!(error.to_string().contains("outside 0..3"), "{error}");
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn ml_opset_conversion_routes_one_hot_to_the_rocm_plugin() -> Result<(), Box<dyn std::error::Error>>
{
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([2, 3]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 3, 5]));
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "OneHotEncoder", vec![Some(x)], vec![y]);
    node.set_domain("ai.onnx.ml");
    node.attributes.insert(
        "cats_int64s".into(),
        Attribute::Ints(vec![-2, i64::MIN, -2, i64::MAX, 0]),
    );
    let node_id = graph.insert_node(node);
    let build = |graph| -> Result<_, Box<dyn std::error::Error>> {
        Ok(InferenceSession::builder()
            .model_graph(graph, Default::default())
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .option("opset_conversion", "strict")
            .build()?)
    };
    let mut session = build(graph.clone())?;
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&session);
    let edge = 9_223_372_036_854_775_808.0f64;
    let bytes = [-2.9, -edge, edge, -0.5, f64::NAN, f64::NEG_INFINITY]
        .map(f64::to_le_bytes)
        .concat();
    let x = Tensor::from_raw(DataType::Float64, vec![2, 3], &bytes)?;
    let outputs = session.run(&[("x", &x)])?;
    let mut expected = [0.0f32; 30];
    expected[2] = 1.0;
    expected[6] = 1.0;
    expected[19] = 1.0;
    assert_eq!(outputs[0].shape, [2, 3, 5]);
    assert_eq!(outputs[0].to_vec_f32(), expected);
    graph
        .node_mut(node_id)
        .attributes_mut()
        .insert("zeros".into(), Attribute::Int(0));
    let mut session = build(graph)?;
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    assert!(session.execution_provider_fallback_report().is_none());
    let good = [-2.9, -edge, -0.5, 0.0, -edge, -2.0]
        .map(f64::to_le_bytes)
        .concat();
    let good = Tensor::from_raw(DataType::Float64, vec![2, 3], &good)?;
    let outputs = session.run(&[("x", &good)])?;
    let mut expected = [0.0f32; 30];
    for (row, column) in [2, 1, 4, 4, 1, 2].into_iter().enumerate() {
        expected[row * 5 + column] = 1.0;
    }
    assert_eq!(outputs[0].to_vec_f32(), expected);
    let error = session
        .run(&[("x", &x)])
        .expect_err("zeros=0 rejects unknown categories");
    assert!(
        error.to_string().contains("unknown category with zeros=0"),
        "{error}"
    );
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn ml_opset_conversion_routes_label_lookup_to_the_rocm_plugin()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 2);
    let x = graph.create_named_value("x", DataType::Int64, static_shape([4]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    graph.add_output(y);
    let mut label = Node::new(NodeId(0), "LabelEncoder", vec![Some(x)], vec![y]);
    label.set_domain("ai.onnx.ml");
    label.attributes.insert(
        "keys_int64s".into(),
        Attribute::Ints(vec![i64::MAX, i64::MIN, 7]),
    );
    label.attributes.insert(
        "values_floats".into(),
        Attribute::Floats(vec![1.0, -2.0, 3.0]),
    );
    graph.insert_node(label);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .option("opset_conversion", "strict")
        .build()?;
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&session);
    let x = Tensor::from_i64(&[4], &[i64::MIN, 7, 0, i64::MAX])?;
    let result = session.run(&[("x", &x)])?;
    assert_eq!(
        result[0]
            .to_vec_f32()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [-2.0f32, 3.0, -0.0, 1.0].map(f32::to_bits),
    );
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn ml_opset_conversion_routes_tree_regression_to_the_rocm_plugin()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 3);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3, 1]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, 2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut tree = Node::new(NodeId(0), "TreeEnsembleRegressor", vec![Some(x)], vec![y]);
    tree.set_domain("ai.onnx.ml");
    for (name, data) in [
        ("nodes_treeids", vec![0, 0, 0]),
        ("nodes_nodeids", vec![0, 3, 4]),
        ("nodes_featureids", vec![0, 0, 0]),
        ("nodes_truenodeids", vec![3, 0, 0]),
        ("nodes_falsenodeids", vec![4, 0, 0]),
        ("nodes_missing_value_tracks_true", vec![1, 0, 0]),
        ("target_treeids", vec![0, 0]),
        ("target_nodeids", vec![3, 4]),
        ("target_ids", vec![0, 1]),
    ] {
        tree.attributes.insert(name.into(), Attribute::Ints(data));
    }
    tree.attributes
        .insert("n_targets".into(), Attribute::Int(2));
    tree.attributes.insert(
        "nodes_modes".into(),
        Attribute::Strings(
            ["BRANCH_LEQ", "LEAF", "LEAF"]
                .map(|s| s.as_bytes().to_vec())
                .into(),
        ),
    );
    tree.attributes.insert(
        "nodes_values".into(),
        Attribute::Floats(vec![0.5, 0.0, 0.0]),
    );
    tree.attributes
        .insert("target_weights".into(), Attribute::Floats(vec![-2.0, 4.0]));
    let input = Tensor::from_f32(&[3, 1], &[0.5, 0.75, f32::NAN])?;
    for transform in ["NONE", "SOFTMAX"] {
        let mut graph = graph.clone();
        let mut tree = tree.clone();
        tree.attributes.insert(
            "post_transform".into(),
            Attribute::String(transform.as_bytes().to_vec()),
        );
        graph.insert_node(tree);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .option("opset_conversion", "strict")
            .build()?;
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(session.execution_provider_fallback_report().is_none());
        assert_whole_rocm(&session);
        let scores = session.run(&[("x", &input)])?[0].to_vec_f32();
        if transform == "NONE" {
            assert_eq!(scores, [-2.0, 0.0, 0.0, 4.0, -2.0, 0.0]);
        } else {
            assert_eq!(scores.len(), 6);
            for (row, gap) in scores.chunks_exact(2).zip([2.0f32, 4.0, 2.0]) {
                let expected = 1.0 / (1.0 + gap.exp());
                assert!((row[0] - expected).abs() <= 1.0e-6);
                assert!((row[0] + row[1] - 1.0).abs() <= 1.0e-6);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn ml_fp64_tree_ensemble_keeps_double_scores_on_rocm() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 5);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([3, 1]));
    let y = graph.create_named_value("y", DataType::Float64, static_shape([3, 1]));
    graph.add_input(x);
    graph.add_output(y);
    let mut tree = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
    tree.set_domain("ai.onnx.ml");
    tree.attributes
        .insert("n_targets".into(), Attribute::Int(1));
    for (name, data) in [
        ("tree_roots", vec![0]),
        ("nodes_featureids", vec![0]),
        ("nodes_truenodeids", vec![0]),
        ("nodes_falsenodeids", vec![1]),
        ("nodes_trueleafs", vec![1]),
        ("nodes_falseleafs", vec![1]),
        ("nodes_missing_value_tracks_true", vec![1]),
        ("leaf_targetids", vec![0, 0]),
    ] {
        tree.attributes.insert(name.into(), Attribute::Ints(data));
    }
    let threshold = f64::from_bits(1.0f64.to_bits() + 1);
    let next = f64::from_bits(threshold.to_bits() + 1);
    tree.attributes.insert(
        "nodes_modes".into(),
        Attribute::Tensor(nxrt_ir::TensorData::from_raw(
            DataType::Uint8,
            vec![1],
            vec![0],
        )),
    );
    let bytes = |values: &[f64]| {
        values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    for (key, values) in [
        ("nodes_splits", &[threshold][..]),
        ("leaf_weights", &[16_777_217.0, next][..]),
    ] {
        tree.attributes.insert(
            key.into(),
            Attribute::Tensor(nxrt_ir::TensorData::from_raw(
                DataType::Float64,
                vec![values.len()],
                bytes(values),
            )),
        );
    }
    graph.insert_node(tree);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&session);
    let input = Tensor::from_raw(
        DataType::Float64,
        vec![3, 1],
        &bytes(&[threshold, next, f64::NAN]),
    )?;
    let output = session.run(&[("x", &input)])?;
    assert_eq!(
        output[0].as_bytes(),
        bytes(&[16_777_217.0, next, 16_777_217.0])
    );
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn ml_fp64_legacy_average_converts_and_runs_on_rocm() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    graph.set_opset_import("ai.onnx.ml", 3);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([3, 1]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, 1]));
    graph.add_input(x);
    graph.add_output(y);
    let mut tree = Node::new(NodeId(0), "TreeEnsembleRegressor", vec![Some(x)], vec![y]);
    tree.set_domain("ai.onnx.ml");
    for (name, data) in [
        ("nodes_treeids", vec![0, 0, 0, 1]),
        ("nodes_nodeids", vec![0, 1, 2, 0]),
        ("nodes_featureids", vec![0, 0, 0, 0]),
        ("nodes_truenodeids", vec![1, 0, 0, 0]),
        ("nodes_falsenodeids", vec![2, 0, 0, 0]),
        ("nodes_missing_value_tracks_true", vec![1, 0, 0, 0]),
        ("target_treeids", vec![0, 0, 0, 1]),
        ("target_nodeids", vec![1, 1, 2, 0]),
        ("target_ids", vec![0, 0, 0, 0]),
    ] {
        tree.attributes.insert(name.into(), Attribute::Ints(data));
    }
    let threshold = f64::from_bits(1.0f64.to_bits() + 1);
    let next = f64::from_bits(threshold.to_bits() + 1);
    let bytes = |values: &[f64]| {
        values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    for (key, values) in [
        ("nodes_values_as_tensor", &[threshold, 0.0, 0.0, 0.0][..]),
        (
            "target_weights_as_tensor",
            &[16_777_217.0, 0.5, 3.0, 4.0][..],
        ),
        ("base_values_as_tensor", &[0.25][..]),
    ] {
        tree.attributes.insert(
            key.into(),
            Attribute::Tensor(nxrt_ir::TensorData::from_raw(
                DataType::Float64,
                vec![values.len()],
                bytes(values),
            )),
        );
    }
    tree.attributes
        .insert("n_targets".into(), Attribute::Int(1));
    tree.attributes.insert(
        "aggregate_function".into(),
        Attribute::String(b"AVERAGE".to_vec()),
    );
    tree.attributes.insert(
        "nodes_modes".into(),
        Attribute::Strings(
            ["BRANCH_LEQ", "LEAF", "LEAF", "LEAF"]
                .map(|s| s.as_bytes().to_vec())
                .into(),
        ),
    );
    graph.insert_node(tree);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .option("opset_conversion", "strict")
        .build()?;
    assert_eq!(session.graph().opset_import(""), Some(29));
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&session);
    let input = Tensor::from_raw(
        DataType::Float64,
        vec![3, 1],
        &bytes(&[threshold, next, f64::NAN]),
    )?;
    let output = session.run(&[("x", &input)])?;
    assert_eq!(output[0].to_vec_f32(), [8_388_611.0, 3.75, 8_388_611.0]);
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn ml_fp64_legacy_score_transforms_convert_and_run_without_host_fallback_on_rocm()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("ai.onnx.ml", 3);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([2, 1]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let mut tree = Node::new(NodeId(0), "TreeEnsembleRegressor", vec![Some(x)], vec![y]);
    tree.set_domain("ai.onnx.ml");
    for (name, data) in [
        ("nodes_treeids", vec![0; 3]),
        ("nodes_nodeids", vec![0, 1, 2]),
        ("nodes_featureids", vec![0; 3]),
        ("nodes_truenodeids", vec![1, 0, 0]),
        ("nodes_falsenodeids", vec![2, 0, 0]),
        ("target_treeids", vec![0; 4]),
        ("target_nodeids", vec![1, 1, 2, 2]),
        ("target_ids", vec![0, 1, 0, 1]),
    ] {
        tree.attributes.insert(name.into(), Attribute::Ints(data));
    }
    tree.attributes.extend([
        ("n_targets".into(), Attribute::Int(2)),
        ("nodes_values".into(), Attribute::Floats(vec![0.0; 3])),
        (
            "nodes_modes".into(),
            Attribute::Strings(
                ["BRANCH_LEQ", "LEAF", "LEAF"]
                    .map(|s| s.as_bytes().to_vec())
                    .into(),
            ),
        ),
    ]);
    let high = (1_u64 << 53) as f64;
    let large = (1_u64 << 25) as f64;
    let p = 1.0 / (1.0 + 2.5f32.exp());
    let masked_p = 1.0 / (1.0 + 1.125f32.exp());
    for (transform, weights, base, expected) in [
        (
            "SOFTMAX",
            [high, high.next_up(), 0.0, 2.0],
            Some([0.0, 0.5]),
            vec![0.5, 0.5, p, 1.0 - p],
        ),
        (
            "LOGISTIC",
            [large, -large, large + 31.0, -large - 28.0],
            Some([-large - 32.0, large + 30.0]),
            vec![
                0.0,
                1.0,
                1.0 - 1.0 / (1.0 + (-1.0f32).exp()),
                1.0 / (1.0 + (-2.0f32).exp()),
            ],
        ),
        (
            "SOFTMAX_ZERO",
            [large, large + 1.0, 16.0, 17.125],
            None,
            vec![0.5, 0.5, 0.0, masked_p, 1.0 - masked_p, 0.0],
        ),
        (
            "PROBIT",
            [f64::from(0.5f32.next_up()), 0.25, 0.5, 0.75],
            None,
            vec![0.0, -0.674_574_2, 0.0, 0.674_574_2],
        ),
    ] {
        let mut graph = graph.clone();
        let mut tree = tree.clone();
        let targets = expected.len() / 2;
        graph.value_mut(y).set_shape(static_shape([2, targets]));
        tree.attributes
            .insert("n_targets".into(), Attribute::Int(targets as i64));
        for (key, values) in std::iter::once(("target_weights_as_tensor", weights.as_slice()))
            .chain(
                base.as_ref()
                    .map(|base| ("base_values_as_tensor", base.as_slice())),
            )
        {
            tree.attributes.insert(
                key.into(),
                Attribute::Tensor(nxrt_ir::TensorData::from_raw(
                    DataType::Float64,
                    vec![values.len()],
                    values.iter().flat_map(|x| x.to_le_bytes()).collect(),
                )),
            );
        }
        tree.attributes
            .insert("post_transform".into(), Attribute::String(transform.into()));
        graph.insert_node(tree);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .option("opset_conversion", "strict")
            .build()?;
        assert_eq!(session.graph().opset_import(""), Some(29));
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(session.execution_provider_fallback_report().is_none());
        assert_whole_rocm(&session);
        let x = Tensor::from_raw(
            DataType::Float64,
            vec![2, 1],
            &[-1.0f64, 1.0].map(f64::to_le_bytes).concat(),
        )?;
        let result = session.run(&[("x", &x)])?;
        let scores = result[0].to_vec_f32();
        assert_eq!(result[0].shape, [2, targets]);
        for (index, (&actual, want)) in scores.iter().zip(expected).enumerate() {
            assert!(
                if want == 0.0 || (index < targets && transform != "PROBIT") {
                    actual.to_bits() == want.to_bits()
                } else {
                    (actual - want).abs() <= 1e-6
                },
                "{transform}: {actual} != {want}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn ml_fp64_legacy_classifier_runs_exact_label_selection_on_rocm()
-> Result<(), Box<dyn std::error::Error>> {
    legacy_ml_classifier::check_converted_classifier(strict_rocm_ml_session)
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn ml_float16_tree_rounds_scores_on_rocm() -> Result<(), Box<dyn std::error::Error>> {
    half_tree::check_half_tree(strict_rocm_ml_session)
}

fn strict_rocm_ml_session(graph: Graph) -> Result<InferenceSession, Box<dyn std::error::Error>> {
    let session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .option("opset_conversion", "strict")
        .build()?;
    assert_whole_rocm(&session);
    Ok(session)
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn argmax_fp64_keeps_tie_order_and_strided_axis_on_rocm() -> Result<(), Box<dyn std::error::Error>>
{
    let high = 1.0f64.next_up();
    let x = Tensor::from_raw(
        DataType::Float64,
        vec![2, 3, 2],
        &[
            high,
            f64::NAN,
            1.0,
            7.0,
            high,
            8.0,
            f64::NAN,
            3.0,
            3.0,
            3.0,
            4.0,
            2.0,
        ]
        .map(f64::to_le_bytes)
        .concat(),
    )?;
    for (last, expected) in [(0, [0, 0, 0, 0]), (1, [2, 0, 0, 1])] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let input = graph.create_named_value("x", DataType::Float64, static_shape([2, 3, 2]));
        let output = graph.create_named_value("y", DataType::Int64, static_shape([2, 2]));
        graph.set_inputs(vec![input]);
        graph.set_outputs(vec![output]);
        let mut argmax = Node::new(NodeId(0), "ArgMax", vec![Some(input)], vec![output]);
        argmax.attributes.extend([
            ("axis".into(), Attribute::Int(-2)),
            ("keepdims".into(), Attribute::Int(0)),
            ("select_last_index".into(), Attribute::Int(last)),
        ]);
        graph.insert_node(argmax);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .option("opset_conversion", "strict")
            .build()?;
        assert!(session.execution_provider_fallback_report().is_none());
        let result = session.run(&[("x", &x)])?;
        assert_eq!(result[0].shape, [2, 2]);
        assert_eq!(result[0].to_vec_i64(), expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn softmax_fp64_reduces_the_strided_axis_and_writes_every_output_on_rocm()
-> Result<(), Box<dyn std::error::Error>> {
    let width = 257;
    let shape = [2, width, 2];
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float64, static_shape(shape));
    let y = graph.create_named_value("y", DataType::Float64, static_shape(shape));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let mut softmax = Node::new(NodeId(0), "Softmax", vec![Some(x)], vec![y]);
    softmax.attributes.insert("axis".into(), Attribute::Int(-2));
    graph.insert_node(softmax);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .option("opset_conversion", "strict")
        .build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    let large = (1_u64 << 53) as f64;
    let mut logits = Vec::new();
    for row in 0..2 {
        for column in 0..width {
            logits.push(large + 2.0 * (column % 7) as f64);
            logits.push(if row == 0 {
                f64::NEG_INFINITY
            } else if column == 193 {
                f64::NAN
            } else {
                0.0
            });
        }
    }
    let x = Tensor::from_raw(
        DataType::Float64,
        shape.to_vec(),
        &logits
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let result = session.run(&[("x", &x)])?;
    assert_eq!(result[0].shape, shape);
    assert_eq!(result[0].dtype, DataType::Float64);
    let denominator: f64 = (0..width)
        .map(|i| (2.0 * (i % 7) as f64 - 12.0).exp())
        .sum();
    for (i, bits) in result[0].as_bytes().chunks_exact(8).enumerate() {
        let got = f64::from_le_bytes(bits.try_into()?);
        if i % 2 == 1 {
            assert!(got.is_nan(), "invalid slice index {i}: {got}");
        } else {
            let expected = (logits[i] - (large + 12.0)).exp() / denominator;
            assert!(
                (got - expected).abs() <= 1e-14 * expected,
                "{got} != {expected}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn ml_opset_upgrade_executes_preprocessing_chain_on_rocm() -> Result<(), Box<dyn std::error::Error>>
{
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut input = x;
    for (name, attributes) in [
        (
            "Imputer",
            vec![
                ("imputed_value_floats", Attribute::Floats(vec![3.0, 4.0])),
                ("replaced_value_float", Attribute::Float(f32::NAN)),
            ],
        ),
        (
            "Scaler",
            vec![
                ("offset", Attribute::Floats(vec![1.0])),
                ("scale", Attribute::Floats(vec![2.0])),
            ],
        ),
        (
            "Normalizer",
            vec![("norm", Attribute::String(b"L1".to_vec()))],
        ),
        ("Binarizer", vec![("threshold", Attribute::Float(0.5))]),
    ] {
        let output = if name == "Binarizer" {
            y
        } else {
            graph.create_value(DataType::Float32, static_shape([2, 2]))
        };
        let mut node = Node::new(NodeId(0), name, vec![Some(input)], vec![output]);
        node.set_domain("ai.onnx.ml");
        node.attributes
            .extend(attributes.into_iter().map(|(key, attr)| (key.into(), attr)));
        graph.insert_node(node);
        input = output;
    }
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .option("opset_conversion", "strict")
        .build()?;
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&session);
    let x = Tensor::from_f32(&[2, 2], &[f32::NAN, 1.0, 1.0, f32::NAN])?;
    assert_eq!(
        session.run(&[("x", &x)])?[0].to_vec_f32(),
        [1.0, 0.0, 0.0, 1.0]
    );
    Ok(())
}

const Q8_ROWS: usize = 3;
const Q8_WIDTH: usize = 13;
const Q8_DEPTH: usize = 64;

fn append_q5_codes(packed: &mut Vec<u8>, code: impl Fn(usize) -> i8) {
    let mut high = 0u32;
    let mut low = [0u8; 16];
    for lane in 0..32 {
        let code = (code(lane) + 16) as u8;
        high |= u32::from(code >> 4) << lane;
        low[lane % 16] |= (code & 15) << (4 * (lane / 16));
    }
    packed.extend(high.to_le_bytes());
    packed.extend(low);
}

fn packed_projection_model(
    format: nxrt_ir::dequantize_packed::Format,
    [rows, width, depth]: [usize; 3],
    tamper: bool,
    packed_bytes: usize,
    initializer: Option<&[u8]>,
) -> Vec<u8> {
    use nxrt_ir::gguf_functions;
    use nxrt_ir::onnx::{
        GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto, TensorShapeProto,
        TypeProto, ValueInfoProto, tensor_shape_proto, type_proto,
    };

    let value = |name: &str, dtype: DataType, shape: &[usize]| ValueInfoProto {
        name: name.into(),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: dtype.to_onnx(),
                shape: Some(TensorShapeProto {
                    dim: shape
                        .iter()
                        .map(|&axis| tensor_shape_proto::Dimension {
                            value: Some(tensor_shape_proto::dimension::Value::DimValue(
                                axis as i64,
                            )),
                            ..Default::default()
                        })
                        .collect(),
                }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut function = gguf_functions::packed_mul_mat(format, width as i64, depth as i64)
        .expect("canonical packed function");
    if tamper {
        // Keep the same math and shapes but change the executable body.
        function.node.last_mut().unwrap().output[0] = "product".into();
        function.node.push(NodeProto {
            op_type: "Identity".into(),
            input: vec!["product".into()],
            output: vec!["Y".into()],
            ..Default::default()
        });
    }
    let call = NodeProto {
        domain: function.domain.clone(),
        op_type: function.name.clone(),
        overload: function.overload.clone(),
        input: vec!["x".into(), "packed_weight".into()],
        output: vec!["y".into()],
        ..Default::default()
    };
    let mut inputs = vec![value("x", DataType::Float32, &[rows, depth])];
    let mut initializers = Vec::new();
    if let Some(bytes) = initializer {
        initializers.push(TensorProto {
            dims: vec![packed_bytes as i64],
            data_type: DataType::Uint8.to_onnx(),
            raw_data: bytes.to_vec(),
            name: "packed_weight".into(),
            ..Default::default()
        });
    } else {
        inputs.push(value("packed_weight", DataType::Uint8, &[packed_bytes]));
    }
    ModelProto {
        ir_version: 12,
        opset_import: vec![
            OperatorSetIdProto {
                domain: String::new(),
                version: 29,
            },
            OperatorSetIdProto {
                domain: gguf_functions::DOMAIN.into(),
                version: gguf_functions::VERSION,
            },
        ],
        graph: Some(GraphProto {
            name: "packed_projection".into(),
            input: inputs,
            initializer: initializers,
            output: vec![value("y", DataType::Float32, &[rows, width])],
            node: vec![call],
            ..Default::default()
        }),
        functions: vec![function],
        ..Default::default()
    }
    .encode_to_vec()
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn exclusive_rocm_cover_retains_q8_projection_within_source_budget()
-> Result<(), Box<dyn std::error::Error>> {
    check_fixed_rocm_q8_source_budget(
        nxrt_session::PlacementControl::new().require_exclusive(nxrt_ep_api::EpId(0)),
    )
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn pinned_rocm_cover_retains_q8_projection_within_source_budget()
-> Result<(), Box<dyn std::error::Error>> {
    check_fixed_rocm_q8_source_budget(nxrt_session::PlacementControl::new().pin_region(
        nxrt_session::RegionSelector::Nodes([NodeId(0)].into()),
        nxrt_ep_api::EpId(0),
    ))
}

fn fixed_rocm_q8_model() -> Vec<u8> {
    use nxrt_ir::dequantize_packed::Format;
    let mut packed = Vec::new();
    for column in 0..Q8_WIDTH {
        for _ in 0..(Q8_DEPTH / 32) {
            packed.extend_from_slice(&0x3c00_u16.to_le_bytes());
            packed.extend([(column + 1) as u8; 32]);
        }
    }
    packed_projection_model(
        Format::Q8_0,
        [Q8_ROWS, Q8_WIDTH, Q8_DEPTH],
        false,
        packed.len(),
        Some(&packed),
    )
}

fn flat_q8_source_budget(graph: &Graph) -> nxrt_session::OnnxLoadLimits {
    let source_nodes = graph.num_nodes()
        + graph
            .model_functions
            .values()
            .map(|f| f.declaration.node.len() + f.body.num_nodes())
            .sum::<usize>();
    nxrt_session::OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(source_nodes).unwrap(),
        ..Default::default()
    }
}

fn check_fixed_rocm_q8_source_budget(
    control: nxrt_session::PlacementControl,
) -> Result<(), Box<dyn std::error::Error>> {
    let model = fixed_rocm_q8_model();
    let (graph, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&model, ".", &Default::default())?;
    let limits = flat_q8_source_budget(&graph);
    let mut reference = InferenceSession::builder()
        .model_bytes(model)
        .device(DevicePreference::Cpu)
        .build()?;
    let mut session = InferenceSession::builder()
        .model_graph(graph, weights)
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .load_limits(limits)
        .placement_control(control)
        .option("optimization", "none")
        .build()?;
    assert_whole_rocm(&session);
    assert_eq!(
        session.heterogeneous_plan().unwrap().partitions[0].ep,
        nxrt_ep_api::EpId(0)
    );
    assert!(session.execution_provider_fallback_report().is_none());
    assert_eq!(session.inputs().len(), 1);
    assert_eq!(session.graph().num_nodes(), 1);
    assert_eq!(
        session.graph().node(NodeId(0)).domain(),
        nxrt_ir::gguf_functions::DOMAIN
    );
    for rows in [[1., -2., 0.5], [3., 1., -0.5]] {
        let expected: Vec<_> = rows
            .into_iter()
            .flat_map(|x| (1..=Q8_WIDTH).map(move |column| x * (Q8_DEPTH * column) as f32))
            .collect();
        let values = rows.map(|row| [row; Q8_DEPTH]).concat();
        let x = Tensor::from_f32(&[Q8_ROWS, Q8_DEPTH], &values)?;
        let output = session.run(&[("x", &x)])?;
        let reference = reference.run(&[("x", &x)])?;
        assert_eq!(output[0].to_vec_f32(), expected);
        assert_eq!(output[0].as_bytes(), reference[0].as_bytes());
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn partial_rocm_pin_keeps_a_verified_q8_cover_under_the_opt_out()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::EpId;
    use nxrt_ep_api::abi::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, PluginSessionOptions,
        StrictDevicePluginSpec,
    };
    use nxrt_ir::DeviceId;
    use nxrt_session::plugin_interop::amdgpu::{
        AMDGPU_ORDINAL_OPTION, AMDGPU_PROVIDER_NAME, discover_amdgpu_plugin_library,
    };
    use nxrt_session::{
        ExecutionProviderOrder, PlacementControl, PluginExecutionProvider, RegionSelector,
    };

    if std::env::var("NXRT_HETERO").as_deref() != Ok("0") {
        let output = std::process::Command::new(std::env::current_exe()?)
            .env("NXRT_HETERO", "0")
            .args([
                "partial_rocm_pin_keeps_a_verified_q8_cover_under_the_opt_out",
                "--ignored",
                "--exact",
                "--nocapture",
            ])
            .output()?;
        assert!(
            output.status.success()
                && String::from_utf8_lossy(&output.stdout).contains("1 passed;"),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return Ok(());
    }

    let (mut graph, weights) = nxrt_loader::load_model_ir_bytes_with_weights(
        &fixed_rocm_q8_model(),
        ".",
        &Default::default(),
    )?;
    let projection = graph.nodes().keys().next().unwrap();
    let projection_output = graph.outputs()[0];
    let y = graph.create_named_value(
        "absolute",
        DataType::Float32,
        static_shape([Q8_ROWS, Q8_WIDTH]),
    );
    let tail = graph.insert_node(Node::new(
        NodeId(0),
        "Abs",
        vec![Some(projection_output)],
        vec![y],
    ));
    graph.set_outputs(vec![y]);
    let limits = flat_q8_source_budget(&graph);
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let options = PluginSessionOptions::new([(
        format!("nxrt.pre_factory.{AMDGPU_ORDINAL_OPTION}"),
        "0".to_string(),
    )])?;
    // SAFETY: the test loads the matching first-party ROCm plugin supplied by the runner.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            discover_amdgpu_plugin_library()?,
            None,
            AMDGPU_PROVIDER_NAME,
            DeviceType::Rocm,
            options,
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Static,
        )
    }?;
    let device = PluginExecutionProvider::new(spec, cpu.clone())?;
    let mut reference = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .device(DevicePreference::Cpu)
        .build()?;
    let mut session = InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(ExecutionProviderOrder::new(cpu).then(Arc::new(device)))
        .load_limits(limits)
        .placement_control(
            PlacementControl::new().pin_region(RegionSelector::Nodes([projection].into()), EpId(1)),
        )
        .option("optimization", "none")
        .build()?;
    assert_whole_rocm(&session);
    let region = &session.heterogeneous_plan().unwrap().partitions[0];
    assert_eq!(region.ep, EpId(1));
    assert_eq!(region.device, DeviceId::new(DeviceType::Rocm, 0));
    assert_eq!(region.nodes, [projection, tail]);
    assert!(session.execution_provider_fallback_report().is_none());
    assert_eq!(
        session.graph().node(projection).domain(),
        nxrt_ir::gguf_functions::DOMAIN
    );
    let x = Tensor::from_f32(&[Q8_ROWS, Q8_DEPTH], &[-1.; Q8_ROWS * Q8_DEPTH])?;
    let actual = session.run(&[("x", &x)])?;
    let expected = reference.run(&[("x", &x)])?;
    assert_eq!(actual[0].as_bytes(), expected[0].as_bytes());
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn verified_q8_projection_reuses_packed_device_weights() -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ir::dequantize_packed::Format;

    let (block_width, block_bytes) = Format::Q8_0.block();
    let blocks = Q8_DEPTH / block_width;
    let packed_bytes = Q8_WIDTH * blocks * block_bytes;
    let build = |tamper, bytes, initializer: Option<&[u8]>| {
        InferenceSession::builder()
            .model_bytes(packed_projection_model(
                Format::Q8_0,
                [Q8_ROWS, Q8_WIDTH, Q8_DEPTH],
                tamper,
                bytes,
                initializer,
            ))
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .build()
            .map_err(Box::new)
    };
    let session = build(false, packed_bytes, None)?;
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&session);
    assert_eq!(session.graph().opset_import(""), Some(29));
    let source = session.graph().nodes().values().next().unwrap();
    assert_eq!(source.domain(), nxrt_ir::gguf_functions::DOMAIN);
    assert_eq!(source.op_type, nxrt_ir::gguf_functions::PACKED_MUL_MAT);
    let invoke = session.prepare_resident_invocation(&[PluginOutputDisposition::Host])?;

    let qcode = |col, block, lane| ((col + 3 * block + lane) % 17) as i8 - 8;
    let mut packed = Vec::with_capacity(packed_bytes);
    for column in 0..Q8_WIDTH {
        for block in 0..blocks {
            let scale = if block == 0 { 0x3800_u16 } else { 0xbc00_u16 };
            packed.extend(scale.to_le_bytes());
            packed.extend((0..block_width).map(|lane| qcode(column, block, lane) as u8));
        }
    }
    assert!(
        invoke
            .upload_input(1, &packed[..packed.len() - 1], None)
            .is_err()
    );
    let weights = invoke.upload_input(1, &packed, None)?;
    let constant = build(false, packed_bytes, Some(&packed))?;
    assert!(constant.execution_provider_fallback_report().is_none());
    assert_eq!(constant.inputs().len(), 1);
    assert_whole_rocm(&constant);
    let constant_invoke = constant.prepare_resident_invocation(&[PluginOutputDisposition::Host])?;
    assert!(constant_invoke.upload_input(1, &packed, None).is_err());

    for shift in [0, 2] {
        let activation: Vec<f32> = (0..Q8_ROWS * Q8_DEPTH)
            .map(|i| ((i + shift) % 9) as f32 - 4.)
            .collect();
        let mut expected = Vec::with_capacity(Q8_ROWS * Q8_WIDTH);
        for row in activation.chunks_exact(Q8_DEPTH) {
            for col in 0..Q8_WIDTH {
                let value: f32 = row
                    .iter()
                    .enumerate()
                    .map(|(i, x)| {
                        let block = i / block_width;
                        let scale = if block == 0 { 0.5 } else { -1. };
                        x * scale * f32::from(qcode(col, block, i % block_width))
                    })
                    .sum();
                expected.extend(value.to_ne_bytes());
            }
        }
        let activation = Tensor::from_f32(&[Q8_ROWS, Q8_DEPTH], &activation)?;
        let outputs = invoke.run(
            vec![
                PluginDeviceInput::Host(activation.as_bytes()),
                PluginDeviceInput::Resident(&weights),
            ],
            None,
        )?;
        let [PluginDeviceOutput::Host(actual)] = outputs.as_slice() else {
            panic!("expected exactly one explicit FP32 readback");
        };
        assert_eq!(*actual, expected);
        let owned =
            constant_invoke.run(vec![PluginDeviceInput::Host(activation.as_bytes())], None)?;
        assert!(
            matches!(owned.as_slice(), [PluginDeviceOutput::Host(actual)] if *actual == expected)
        );
    }
    assert!(
        build(true, packed_bytes, None).is_err(),
        "noncanonical function must not be claimed"
    );
    assert!(
        build(false, packed_bytes - 1, None).is_err(),
        "truncated packed weights must be rejected"
    );
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_rocm_rejects_bad_k_quant_projection_and_unimplemented_embeddings()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::{OrtGraphView, PluginLibrary};
    use nxrt_ir::{
        GraphView, GraphViewCache, WeightRef, dequantize_packed::Format, gguf_functions,
        graph_rewrite::InitializerResolver, onnx::*,
    };
    use nxrt_session::plugin_interop::amdgpu::discover_amdgpu_plugin_library;

    struct Weights<'a>(&'a nxrt_loader::WeightStore);
    impl InitializerResolver for Weights<'_> {
        fn bytes<'a>(&'a self, weight: &'a WeightRef) -> Option<&'a [u8]> {
            self.0.bytes(weight)
        }
    }

    let path = discover_amdgpu_plugin_library()?;
    // SAFETY: Load the trusted bundled AMD plugin. This library handle is used
    // only for function candidacy and capability queries, never compilation.
    let library = unsafe {
        PluginLibrary::open(&path)?.with_device_execution(
            nxrt_ep_api::abi::PluginDeviceEnumeration::Plugin,
            nxrt_ep_api::abi::PluginPlacement::Exclusive,
        )
    };
    let limits = nxrt_loader::OnnxLoadLimits::default();
    let claim_count = |model: &[u8], expected_tag| -> Result<usize, Box<dyn std::error::Error>> {
        let (graph, store) = nxrt_loader::load_model_ir_bytes_with_weights(model, ".", &limits)?;
        assert_eq!(graph.nodes().len(), 1);
        let node = graph.nodes().values().next().unwrap();
        assert_eq!(
            node.verified_function_specialization().map(|tag| tag.get()),
            expected_tag
        );
        let cache = GraphViewCache::build(&graph)?;
        let view = GraphView::new(&graph, &cache);
        Ok(OrtGraphView::new(&view)
            .query_plugin_capabilities(&library, None, Some(&Weights(&store)), None, None)?
            .len())
    };
    // SAFETY: The library stays live and each call supplies a readable
    // serialized FunctionProto for the duration of the callback.
    let retain = unsafe { library.retain_model_function() }.expect("AMD function candidacy hook");
    let retained = |model: &[u8]| -> Result<u8, prost::DecodeError> {
        let function = ModelProto::decode(model)?
            .functions
            .remove(0)
            .encode_to_vec();
        Ok(unsafe { retain(function.as_ptr(), function.len(), 1) })
    };

    let strict = |model| {
        InferenceSession::builder()
            .model_bytes(model)
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .build()
            .map_err(Box::new)
    };
    let cpu = |model| {
        InferenceSession::builder()
            .model_bytes(model)
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .build()
            .map_err(Box::new)
    };
    for format in [Format::Q4K, Format::Q6K] {
        let (_, block_bytes) = format.block();
        let packed = vec![0; 7 * block_bytes];
        let shape = [1, 7, 256];
        let valid = packed_projection_model(format, shape, false, packed.len(), Some(&packed));
        let matmul_tag = gguf_functions::PACKED_MUL_MAT_TAG;
        assert_eq!(retained(&valid)?, matmul_tag, "{format:?}");
        assert_eq!(claim_count(&valid, Some(matmul_tag))?, 1, "{format:?}");
        assert!(
            strict(valid.clone())?
                .execution_provider_fallback_report()
                .is_none()
        );
        let tampered = packed_projection_model(format, shape, true, packed.len(), Some(&packed));
        let activation = Tensor::from_f32(&[1, 256], &[1.; 256])?;
        assert_eq!(
            cpu(tampered.clone())?.run(&[("x", &activation)])?[0].to_vec_f32(),
            vec![0.; 7]
        );
        assert_eq!(
            retained(&tampered)?,
            0,
            "{format:?} retained a noncanonical body"
        );
        assert_eq!(
            claim_count(&tampered, None)?,
            0,
            "{format:?} claimed a noncanonical body"
        );
        assert!(strict(tampered).is_err());

        let shorter = packed.len() - 1;
        let truncated =
            packed_projection_model(format, shape, false, shorter, Some(&packed[..shorter]));
        assert_eq!(
            retained(&truncated)?,
            matmul_tag,
            "the body is still canonical"
        );
        assert_eq!(
            claim_count(&truncated, Some(matmul_tag))?,
            0,
            "{format:?} claimed a short packed extent"
        );
        let error = nxrt_loader::load_model_bytes(&truncated, &limits).unwrap_err();
        let reason = format!(
            "packed input x has {shorter} bytes; expected exactly {} for {}",
            packed.len(),
            format.name()
        );
        assert!(error.to_string().contains(&reason), "{error}");
        assert!(strict(truncated).is_err());

        let function = gguf_functions::PackedGetRows {
            format,
            shape: vec![7, 256],
            batch_dims: 0,
            output_dtype: DataType::Float32,
        }
        .function()
        .unwrap();
        let mut model = ModelProto::decode(valid.as_slice())?;
        let graph = model.graph.as_mut().unwrap();
        graph.input[0] = ValueInfoProto {
            name: "ids".into(),
            r#type: Some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: DataType::Int64.to_onnx(),
                    shape: Some(TensorShapeProto {
                        dim: vec![tensor_shape_proto::Dimension {
                            value: Some(tensor_shape_proto::dimension::Value::DimValue(1)),
                            ..Default::default()
                        }],
                    }),
                })),
                ..Default::default()
            }),
            ..Default::default()
        };
        let Some(type_proto::Value::TensorType(output)) =
            graph.output[0].r#type.as_mut().unwrap().value.as_mut()
        else {
            panic!("test output must be a tensor");
        };
        output.shape.as_mut().unwrap().dim[1].value =
            Some(tensor_shape_proto::dimension::Value::DimValue(256));
        graph.node[0] = NodeProto {
            domain: function.domain.clone(),
            op_type: function.name.clone(),
            overload: function.overload.clone(),
            input: vec!["packed_weight".into(), "ids".into()],
            output: vec!["y".into()],
            ..Default::default()
        };
        model.functions = vec![function];
        let model = model.encode_to_vec();
        let index = Tensor::from_i64(&[1], &[2])?;
        assert_eq!(
            cpu(model.clone())?.run(&[("ids", &index)])?[0].to_vec_f32(),
            vec![0.; 256]
        );
        assert_eq!(
            claim_count(&model, Some(gguf_functions::PACKED_GET_ROWS_TAG))?,
            0,
            "{format:?} GetRows reported a Device claim"
        );
        assert!(
            strict(model).is_err(),
            "{format:?} GetRows must fail strict ROCm admission rather than run on CPU"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn verified_k_quant_projection_matches_decoded_f64_reference()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ir::{Attribute, dequantize_packed::Format};

    fn decoded_weights(
        format: Format,
        width: usize,
        depth: usize,
        packed: &[u8],
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let input =
            graph.create_named_value("packed", DataType::Uint8, static_shape([packed.len()]));
        let output =
            graph.create_named_value("weights", DataType::Float32, static_shape([width, depth]));
        graph.add_input(input);
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "DequantizePacked",
            vec![Some(input)],
            vec![output],
        );
        node.attributes.insert(
            "format".into(),
            Attribute::String(format.name().as_bytes().to_vec()),
        );
        node.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![width as i64, depth as i64]),
        );
        graph.insert_node(node);
        let mut cpu = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .build()?;
        let input = Tensor::from_raw(DataType::Uint8, vec![packed.len()], packed)?;
        Ok(cpu.run(&[("packed", &input)])?[0].to_vec_f32())
    }

    for format in [Format::Q4K, Format::Q6K] {
        let (block_width, block_bytes) = format.block();
        for (rows, depth, width) in [(1, 4864, 896), (5, 768, 67)] {
            let packed_bytes = width * (depth / block_width) * block_bytes;
            let mut rng = 0x0135_79bd_u32;
            let mut packed = Vec::with_capacity(packed_bytes);
            for block in 0..width * (depth / block_width) {
                let mut payload = vec![0u8; block_bytes];
                for byte in &mut payload {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    *byte = (rng >> 24) as u8;
                }
                let d = if block.is_multiple_of(2) {
                    0x2483_u16
                } else {
                    0x9765_u16
                };
                if format == Format::Q4K {
                    payload[..2].copy_from_slice(&d.to_le_bytes());
                    payload[2..4].copy_from_slice(&0x1957_u16.to_le_bytes());
                } else {
                    payload[208..].copy_from_slice(&d.to_le_bytes());
                }
                packed.extend(payload);
            }
            let decoded = decoded_weights(format, width, depth, &packed)?;
            assert_eq!(decoded.len(), width * depth);
            assert_ne!(decoded[..depth], decoded[32 * depth..33 * depth]);
            let model = packed_projection_model(
                format,
                [rows, width, depth],
                false,
                packed_bytes,
                Some(&packed),
            );
            let session = InferenceSession::builder()
                .model_bytes(model)
                .device(DevicePreference::Explicit {
                    device_type: DeviceType::Rocm,
                    index: 0,
                })
                .option("optimization", "none")
                .option("opset_conversion", "none")
                .build()?;
            assert!(session.execution_provider_fallback_report().is_none());
            assert_whole_rocm(&session);
            assert_eq!(
                session.inputs().len(),
                1,
                "packed weights must be owned after Compile"
            );
            assert_eq!(session.graph().opset_import(""), Some(29));
            let invoke = session.prepare_resident_invocation(&[PluginOutputDisposition::Host])?;
            for shift in [0, 7] {
                let values: Vec<_> = (0..rows * depth)
                    .map(|i| (((i * 13 + i / 32 * 3 + shift) % 97) as f32 - 48.) / 113.)
                    .collect();
                let x = Tensor::from_f32(&[rows, depth], &values)?;
                let result = invoke.run(vec![PluginDeviceInput::Host(x.as_bytes())], None)?;
                let [PluginDeviceOutput::Host(actual)] = result.as_slice() else {
                    panic!("expected exactly one explicit FP32 readback");
                };
                assert_eq!(actual.len(), rows * width * size_of::<f32>());
                // One FP32 FMA per term in each lane, then five shuffle adds.
                let error_factor = f64::from(f32::EPSILON) / 2. * (depth / 32 + 5) as f64;
                let gamma = error_factor / (1. - error_factor);
                for (i, got) in actual.chunks_exact(4).enumerate() {
                    let x = &values[i / width * depth..][..depth];
                    let weights = &decoded[i % width * depth..][..depth];
                    let (want, magnitude) =
                        x.iter()
                            .zip(weights)
                            .fold((0., 0.), |(sum, abs), (&a, &b)| {
                                let term = f64::from(a) * f64::from(b);
                                (sum + term, abs + term.abs())
                            });
                    let got = f64::from(f32::from_ne_bytes(got.try_into().unwrap()));
                    let bound = gamma * magnitude;
                    assert!(
                        (got - want).abs() <= bound,
                        "{format:?} M={rows}, K={depth}, N={width}: output {i} is {got}, f64 reference {want}, bound {bound}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn verified_q5_projection_matches_cpu_on_resident_packed_weights()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ir::dequantize_packed::Format;

    const DEPTH: usize = 896;
    let (lanes, bytes) = Format::Q5_0.block();
    let blocks = DEPTH / lanes;
    let quant =
        |col, depth| ((col * 5 + depth * 7 + depth / 16 * 3 + depth / 32 * 5) % 32) as i8 - 16;
    let scale = |col: usize, block: usize| {
        if (col + block).is_multiple_of(2) {
            0.5_f32
        } else {
            -1.
        }
    };
    for (rows, width) in [(1, 128), (3, 896), (5, 4864)] {
        let packed_bytes = width * blocks * bytes;
        let mut packed = Vec::with_capacity(packed_bytes);
        for col in 0..width {
            for block in 0..blocks {
                let d = if scale(col, block) > 0. {
                    0x3800_u16
                } else {
                    0xbc00_u16
                };
                packed.extend(d.to_le_bytes());
                append_q5_codes(&mut packed, |lane| quant(col, block * lanes + lane));
            }
        }
        let builder = |model| {
            InferenceSession::builder()
                .model_bytes(model)
                .option("optimization", "none")
                .option("opset_conversion", "none")
        };
        let model = packed_projection_model(
            Format::Q5_0,
            [rows, width, DEPTH],
            false,
            packed_bytes,
            Some(&packed),
        );
        let mut cpu = builder(model.clone())
            .device(DevicePreference::Cpu)
            .build()?;
        let rocm = builder(model)
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .build()?;
        assert!(rocm.execution_provider_fallback_report().is_none());
        assert_whole_rocm(&rocm);
        assert_eq!(
            rocm.inputs().len(),
            1,
            "packed weights must be owned after Compile"
        );
        assert_eq!(rocm.graph().opset_import(""), Some(29));
        let invoke = rocm.prepare_resident_invocation(&[PluginOutputDisposition::Host])?;
        for shift in [0, 3] {
            let activation: Vec<f32> = (0..rows * DEPTH)
                .map(|i| ((i * 3 + shift) % 13) as f32 - 6.)
                .collect();
            let x = Tensor::from_f32(&[rows, DEPTH], &activation)?;
            let cpu_out = cpu.run(&[("x", &x)])?[0].to_vec_f32();
            let result = invoke.run(vec![PluginDeviceInput::Host(x.as_bytes())], None)?;
            let [PluginDeviceOutput::Host(actual)] = result.as_slice() else {
                panic!("expected exactly one explicit FP32 readback");
            };
            assert_eq!(actual.len(), rows * width * size_of::<f32>());
            assert_eq!(cpu_out.len(), rows * width);
            for (i, (got, cpu)) in actual.chunks_exact(4).zip(cpu_out).enumerate() {
                let col = i % width;
                let x = &activation[i / width * DEPTH..][..DEPTH];
                let want = x
                    .iter()
                    .enumerate()
                    .map(|(k, x)| x * (scale(col, k / lanes) * f32::from(quant(col, k))))
                    .sum::<f32>();
                assert_eq!(cpu, want, "Native CPU [{rows},{DEPTH},{width}] at {i}");
                assert_eq!(
                    f32::from_ne_bytes(got.try_into().unwrap()),
                    want,
                    "ROCm [{rows},{DEPTH},{width}] at {i}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_rocm_binds_dense_constant_rhs_once() -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ir::{TensorData, WeightRef};

    let mut graph = matmul_graph(DataType::Float32, 29);
    let lhs = graph.inputs()[0];
    let rhs = graph.inputs()[1];
    let output = graph.outputs()[0];
    graph.value_mut(lhs).set_shape(static_shape([3, 2]));
    graph.value_mut(output).set_shape(static_shape([3, 2]));
    graph.set_inputs(vec![lhs]);
    graph.set_initializer(
        rhs,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![2, 2],
                [5_f32, 6., 7., 8.].map(f32::to_le_bytes).concat(),
            )
            .into(),
        ),
    );
    let mut session = builder(0, DataType::Float32, 29)
        .model_graph(graph, Default::default())
        .option("optimization", "none")
        .build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&session);
    assert_eq!(session.inputs().len(), 1);
    for (a, expected) in [
        ([1., 2., 3., 4., 1., 0.], [19., 22., 43., 50., 5., 6.]),
        ([0., 1., 1., 0., 1., 1.], [7., 8., 5., 6., 12., 14.]),
    ] {
        let a = Tensor::from_f32(&[3, 2], &a)?;
        assert_eq!(session.run(&[("a", &a)])?[0].to_vec_f32(), expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_symbolic_rocm_routes_rms_norm_with_resident_initializers()
-> Result<(), Box<dyn std::error::Error>> {
    use std::{collections::HashMap, sync::Arc};

    use nxrt_ep_api::abi::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
    };
    use nxrt_ir::{Attribute, Dim, TensorData, WeightRef};
    use nxrt_session::PluginExecutionProvider;
    use nxrt_session::plugin_interop::amdgpu::discover_amdgpu_plugin_library;

    let width = 576;
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    let shape = vec![
        Dim::Symbolic(batch),
        Dim::Symbolic(sequence),
        Dim::Static(width),
    ];
    let x = graph.create_named_value("x", DataType::Float32, shape.clone());
    let intermediate = graph.create_named_value("intermediate", DataType::Float32, shape.clone());
    let y = graph.create_named_value("y", DataType::Float32, shape);
    graph.add_input(x);
    graph.add_output(y);
    for (index, (input, output, axis, epsilon)) in
        [(x, intermediate, -1, 2e-4), (intermediate, y, 2, 1e-5)]
            .into_iter()
            .enumerate()
    {
        let weight = graph.create_named_value(
            format!("scale{index}"),
            DataType::Float32,
            static_shape([width]),
        );
        let bytes = (0..width)
            .flat_map(|i| (0.25 + ((i + index * 3) % 17) as f32 * 0.125).to_le_bytes())
            .collect();
        graph.set_initializer(
            weight,
            WeightRef::Inline(TensorData::from_raw(DataType::Float32, vec![width], bytes).into()),
        );
        let mut node = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(input), Some(weight)],
            vec![output],
        );
        node.attributes.insert("axis".into(), Attribute::Int(axis));
        node.attributes
            .insert("epsilon".into(), Attribute::Float(epsilon));
        graph.insert_node(node);
    }

    let builder = || {
        InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .option("optimization", "none")
            .option("opset_conversion", "none")
    };
    let mut cpu = builder().device(DevicePreference::Cpu).build()?;
    // SAFETY: Load the locally built first-party AMD plugin; each run supplies
    // both symbolic extents and requests only the final output readback.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            discover_amdgpu_plugin_library()?,
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )
    }?;
    let provider = Arc::new(PluginExecutionProvider::new(
        spec,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    let session = builder().execution_provider(provider.clone()).build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    let source = provider.resident_program_source(&session)?;
    assert_eq!(
        source.inputs().len(),
        1,
        "both scales must be initializer-owned"
    );
    assert_eq!(source.nodes().len(), 2);
    let invoke = session.prepare_resident_invocation(&[PluginOutputDisposition::Host])?;
    assert_eq!(invoke.kernel().registered_device_ordinal(), Some(0));
    for (b, s) in [(2, 3), (2, 1), (1, 7)] {
        let values = (0..b * s * width)
            .map(|i| {
                if i < width {
                    0.
                } else {
                    ((i * 13 + s) % 29) as f32 / 64. - 0.25
                }
            })
            .collect::<Vec<_>>();
        let input = Tensor::from_f32(&[b, s, width], &values)?;
        let expected = cpu.run(&[("x", &input)])?[0].to_vec_f32();
        let output = invoke.run(
            vec![PluginDeviceInput::Host(input.as_bytes())],
            Some(&HashMap::from([(batch, b), (sequence, s)])),
        )?;
        let [PluginDeviceOutput::Host(actual)] = output.as_slice() else {
            panic!("strict symbolic RMSNormalization must return one explicit readback");
        };
        assert_eq!(actual.len(), expected.len() * size_of::<f32>());
        for (i, (got, want)) in actual.chunks_exact(4).zip(expected).enumerate() {
            let got = f32::from_ne_bytes(got.try_into().unwrap());
            assert!(
                (got - want).abs() <= 2e-6,
                "B={b} S={s} at {i}: {got} vs CPU {want}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_rocm_group_norm_uses_declared_stash_before_float64_affine()
-> Result<(), Box<dyn std::error::Error>> {
    let make_double = |shape, values: &[f64]| {
        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        Tensor::from_raw(DataType::Float64, shape, &bytes)
    };
    let x = make_double(
        vec![1, 4, 1],
        &[16_777_216.0, 16_777_217.0, 16_777_216.0, 16_777_217.0],
    )?;
    for (opset, expected) in [
        (18, [-1.25, 0.75, 16_777_215.5, 16_777_218.5]),
        (29, [-0.25, -0.25, 16_777_217.0, 16_777_217.0]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", opset);
        let (scale, bias): (&[f64], &[f64]) = if opset == 18 {
            (&[2.0, 3.0], &[-0.25, 16_777_217.0])
        } else {
            (
                &[2.0, 2.0, 3.0, 3.0],
                &[-0.25, -0.25, 16_777_217.0, 16_777_217.0],
            )
        };
        let input = graph.create_named_value("x", DataType::Float64, static_shape([1, 4, 1]));
        let scale_id =
            graph.create_named_value("scale", DataType::Float64, static_shape([scale.len()]));
        let bias_id =
            graph.create_named_value("bias", DataType::Float64, static_shape([bias.len()]));
        let y = graph.create_named_value("y", DataType::Float64, static_shape([1, 4, 1]));
        graph.set_inputs(vec![input, scale_id, bias_id]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(
            NodeId(0),
            "GroupNormalization",
            vec![Some(input), Some(scale_id), Some(bias_id)],
            vec![y],
        );
        node.attributes
            .insert("num_groups".into(), Attribute::Int(2));
        node.attributes
            .insert("epsilon".into(), Attribute::Float(0.75));
        graph.insert_node(node);
        let mut rocm = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("optimization", "none")
            .option("opset_conversion", "strict")
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .build()?;
        assert_eq!(rocm.graph().opset_import(""), Some(29));
        assert!(rocm.execution_provider_fallback_report().is_none());
        assert_whole_rocm(&rocm);
        let scale = make_double(vec![scale.len()], scale)?;
        let bias = make_double(vec![bias.len()], bias)?;
        let output = rocm.run(&[("x", &x), ("scale", &scale), ("bias", &bias)])?;
        assert_eq!(
            output[0].as_bytes(),
            expected.map(f64::to_le_bytes).concat(),
            "opset {opset}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_rocm_gather_preserves_bits_and_rejects_bad_indices()
-> Result<(), Box<dyn std::error::Error>> {
    let data = Tensor::from_raw(
        DataType::Uint16,
        vec![2, 3, 2],
        &[u16::MAX, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            .map(u16::to_le_bytes)
            .concat(),
    )?;
    for (dtype, invalid) in [
        (DataType::Int32, i64::from(i32::MIN)),
        (DataType::Int64, i64::MIN),
    ] {
        let make_indices = |values: [i64; 4]| {
            let bytes = if dtype == DataType::Int32 {
                values.map(|x| (x as i32).to_le_bytes()).concat()
            } else {
                values.map(i64::to_le_bytes).concat()
            };
            Tensor::from_raw(dtype, vec![2, 2], &bytes)
        };
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let x = graph.create_named_value("x", DataType::Uint16, static_shape([2, 3, 2]));
        let indices = graph.create_named_value("indices", dtype, static_shape([2, 2]));
        let y = graph.create_named_value("y", DataType::Uint16, static_shape([2, 2, 2, 2]));
        graph.set_inputs(vec![x, indices]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "Gather", vec![Some(x), Some(indices)], vec![y]);
        node.attributes.insert("axis".into(), Attribute::Int(-2));
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .option("optimization", "none")
            .option("opset_conversion", "strict")
            .build()?;
        assert!(session.execution_provider_fallback_report().is_none());
        assert_whole_rocm(&session);
        let indices = make_indices([-1, 0, 0, 1])?;
        let output = session.run(&[("x", &data), ("indices", &indices)])?;
        assert_eq!(output[0].shape, [2, 2, 2, 2]);
        assert_eq!(
            output[0].as_bytes(),
            [
                4,
                5,
                u16::MAX,
                1,
                u16::MAX,
                1,
                2,
                3,
                10,
                11,
                6,
                7,
                6,
                7,
                8,
                9
            ]
            .map(u16::to_le_bytes)
            .concat()
        );
        let indices = make_indices([0, 0, 0, invalid])?;
        let error = session
            .run(&[("x", &data), ("indices", &indices)])
            .unwrap_err();
        assert!(
            error.to_string().contains("out of range for axis dim 3"),
            "{error}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_rocm_group_norm_preserves_float16_and_bfloat16_stashes()
-> Result<(), Box<dyn std::error::Error>> {
    for (opset, dtype, stash, values) in [
        (18, DataType::Float16, None, [0.0, 300.0, -300.0, 0.0]),
        (18, DataType::BFloat16, None, [16.0, 17.0, -17.0, -16.0]),
        (
            29,
            DataType::Float64,
            Some(10),
            [
                1.000_488_281_25f64.next_up(),
                1.0,
                -1.0,
                -1.000_488_281_25f64.next_up(),
            ],
        ),
        (
            29,
            DataType::Float64,
            Some(16),
            [
                1.003_906_25f64.next_up(),
                1.0,
                -1.0,
                -1.003_906_25f64.next_up(),
            ],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", opset);
        let x = graph.create_named_value("x", dtype, static_shape([1, 2, 2]));
        let scale = graph.create_named_value("scale", dtype, static_shape([2]));
        let bias = graph.create_named_value("bias", dtype, static_shape([2]));
        let y = graph.create_named_value("y", dtype, static_shape([1, 2, 2]));
        graph.set_inputs(vec![x, scale, bias]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(
            NodeId(0),
            "GroupNormalization",
            vec![Some(x), Some(scale), Some(bias)],
            vec![y],
        );
        node.attributes
            .insert("num_groups".into(), Attribute::Int(2));
        node.attributes
            .insert("epsilon".into(), Attribute::Float(0.75));
        if let Some(stash) = stash {
            node.attributes
                .insert("stash_type".into(), Attribute::Int(stash));
        }
        graph.insert_node(node);
        let mut cpu = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .option("opset_conversion", "off")
            .device(DevicePreference::Cpu)
            .build()?;
        let mut rocm = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("optimization", "none")
            .option("opset_conversion", "strict")
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .build()?;
        assert_eq!(rocm.graph().opset_import(""), Some(29));
        assert!(rocm.execution_provider_fallback_report().is_none());
        assert_eq!(rocm.graph().nodes().len(), 1);
        assert_whole_rocm(&rocm);
        let tensor = |shape, values: &[f64]| {
            let bytes: Vec<_> = match dtype {
                DataType::Float16 => values
                    .iter()
                    .flat_map(|&x| half::f16::from_f64(x).to_le_bytes())
                    .collect(),
                DataType::BFloat16 => values
                    .iter()
                    .flat_map(|&x| half::bf16::from_f64(x).to_le_bytes())
                    .collect(),
                _ => values.iter().flat_map(|x| x.to_le_bytes()).collect(),
            };
            Tensor::from_raw(dtype, shape, &bytes)
        };
        let x = tensor(vec![1, 2, 2], &values)?;
        let scale = tensor(vec![2], &[1.0, 2.0])?;
        let bias = tensor(vec![2], &[0.25, 0.5])?;
        let feeds = [("x", &x), ("scale", &scale), ("bias", &bias)];
        let expected = cpu.run(&feeds)?;
        let output = rocm.run(&feeds)?;
        assert_eq!(
            output[0].as_bytes(),
            expected[0].as_bytes(),
            "{dtype:?} stash={stash:?}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_rocm_rms_norm_rounds_float_squares_before_reduction()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ir::{Attribute, TensorData, WeightRef};

    const WIDTH: usize = 256;
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, WIDTH]));
    let scale = graph.create_named_value("scale", DataType::Float32, static_shape([WIDTH]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, WIDTH]));
    graph.add_input(x);
    graph.add_output(y);
    graph.set_initializer(
        scale,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![WIDTH],
                1.0_f32.to_le_bytes().repeat(WIDTH),
            )
            .into(),
        ),
    );
    let mut node = Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(x), Some(scale)],
        vec![y],
    );
    node.attributes
        .insert("epsilon".into(), Attribute::Float(0.));
    graph.insert_node(node);
    let builder = || {
        InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .option("optimization", "none")
            .option("opset_conversion", "none")
    };
    let mut cpu = builder().device(DevicePreference::Cpu).build()?;
    let mut rocm = builder()
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .build()?;
    assert!(rocm.execution_provider_fallback_report().is_none());
    assert_whole_rocm(&rocm);

    let small = 3. * 2.0_f32.powi(-76); // Square rounds to one subnormal unit.
    let large = 2.0_f32.powi(-75); // Square is a halfway tie that rounds to zero.
    for (name, stride) in [("half blocks", 128), ("striped blocks", 64)] {
        let values = std::array::from_fn::<_, WIDTH, _>(|i| {
            if (i / stride).is_multiple_of(2) {
                small
            } else {
                large
            }
        });
        let x = Tensor::from_f32(&[1, WIDTH], &values)?;
        // Force the reference Mul boundary, then evaluate ReduceMean, Sqrt and Div.
        let squares = values.map(|v| v * v);
        let mean = squares.iter().sum::<f32>() / WIDTH as f32;
        assert_eq!(mean.to_bits(), 0, "{name}");
        let reference = values.map(|v| v / mean.sqrt());
        let cpu_y = cpu.run(&[("x", &x)])?[0].to_vec_f32();
        let actual = rocm.run(&[("x", &x)])?[0].to_vec_f32();
        let cpu_finite = cpu_y.iter().filter(|v| v.is_finite()).count();
        let gpu_finite = actual.iter().filter(|v| v.is_finite()).count();
        eprintln!(
            "{name}: Native CPU finite={cpu_finite}/{WIDTH}, ROCm finite={gpu_finite}/{WIDTH}"
        );
        assert_eq!(actual.len(), WIDTH);
        assert!(
            actual.iter().zip(reference).all(|(&got, want)| got == want),
            "{name}: ROCm output differs from expanded FLOAT stash; finite={gpu_finite}/{WIDTH}, first={:?}",
            actual.first()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn verified_q8_get_rows_reuses_initializer_and_checks_indices()
-> Result<(), Box<dyn std::error::Error>> {
    verified_packed_get_rows(nxrt_ir::dequantize_packed::Format::Q8_0, 576)
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn verified_q5_get_rows_reuses_initializer_and_checks_indices()
-> Result<(), Box<dyn std::error::Error>> {
    verified_packed_get_rows(nxrt_ir::dequantize_packed::Format::Q5_0, 896)
}

fn verified_packed_get_rows(
    format: nxrt_ir::dequantize_packed::Format,
    width: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ir::dequantize_packed::Format;
    use nxrt_ir::{gguf_functions, onnx::*};

    fn value(name: &str, data_type: DataType, shape: &[i64]) -> ValueInfoProto {
        ValueInfoProto {
            name: name.into(),
            r#type: Some(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: data_type.to_onnx(),
                    shape: Some(TensorShapeProto {
                        dim: shape
                            .iter()
                            .map(|&axis| tensor_shape_proto::Dimension {
                                value: Some(if axis < 0 {
                                    tensor_shape_proto::dimension::Value::DimParam(
                                        "sequence".into(),
                                    )
                                } else {
                                    tensor_shape_proto::dimension::Value::DimValue(axis)
                                }),
                                ..Default::default()
                            })
                            .collect(),
                    }),
                })),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    const ROWS: usize = 7;
    let (block_width, block_bytes) = format.block();
    let mut packed = Vec::with_capacity(ROWS * (width / block_width) * block_bytes);
    let qcode = |row, col| {
        if format == Format::Q5_0 {
            ((row * 7 + col + col / 16 * 3 + col / 32 * 5) % 32) as i8 - 16
        } else {
            ((row * 7 + col) % 19) as i8 - 9
        }
    };
    for row in 0..ROWS {
        for block in 0..width / block_width {
            packed.extend(
                if block.is_multiple_of(2) {
                    0x3800_u16
                } else {
                    0xbc00_u16
                }
                .to_le_bytes(),
            );
            let quant = |lane| qcode(row, block * block_width + lane);
            if format == Format::Q5_0 {
                append_q5_codes(&mut packed, quant);
            } else {
                packed.extend((0..block_width).map(|lane| quant(lane) as u8));
            }
        }
    }
    let model = |dtype, sequence| {
        let declaration = gguf_functions::PackedGetRows {
            format,
            shape: vec![ROWS as i64, width as i64],
            batch_dims: 0,
            output_dtype: DataType::Float32,
        }
        .function()
        .unwrap();
        ModelProto {
            ir_version: 12,
            opset_import: vec![
                OperatorSetIdProto {
                    domain: String::new(),
                    version: 29,
                },
                OperatorSetIdProto {
                    domain: gguf_functions::DOMAIN.into(),
                    version: 1,
                },
            ],
            graph: Some(GraphProto {
                name: "packed_embedding".into(),
                input: vec![value("ids", dtype, &[1, sequence])],
                output: vec![value(
                    "embedding",
                    DataType::Float32,
                    &[1, sequence, width as i64],
                )],
                initializer: vec![TensorProto {
                    name: "packed".into(),
                    dims: vec![packed.len() as i64],
                    data_type: DataType::Uint8.to_onnx(),
                    raw_data: packed.clone(),
                    ..Default::default()
                }],
                node: vec![NodeProto {
                    domain: declaration.domain.clone(),
                    op_type: declaration.name.clone(),
                    overload: declaration.overload.clone(),
                    input: vec!["packed".into(), "ids".into()],
                    output: vec!["embedding".into()],
                    ..Default::default()
                }],
                ..Default::default()
            }),
            functions: vec![declaration],
            ..Default::default()
        }
        .encode_to_vec()
    };
    let build = |dtype| {
        InferenceSession::builder()
            .model_bytes(model(dtype, 3))
            .device(DevicePreference::Explicit {
                device_type: DeviceType::Rocm,
                index: 0,
            })
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .build()
            .map_err(Box::new)
    };
    let oracle = |ids: &[usize]| {
        ids.iter()
            .flat_map(|&row| {
                (0..width).map(move |col| {
                    f32::from(qcode(row, col))
                        * if (col / block_width).is_multiple_of(2) {
                            0.5
                        } else {
                            -1.
                        }
                })
            })
            .collect::<Vec<_>>()
    };
    for dtype in [DataType::Int32, DataType::Int64] {
        let mut session = build(dtype)?;
        let mut reference = InferenceSession::builder()
            .model_bytes(model(dtype, 3))
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .build()?;
        assert!(session.execution_provider_fallback_report().is_none());
        assert_whole_rocm(&session);
        assert_eq!(session.inputs().len(), 1);
        assert!(
            session
                .graph()
                .nodes()
                .values()
                .any(|n| n.op_type == gguf_functions::PACKED_GET_ROWS)
        );
        let tensor = |ids: [i64; 3]| {
            let bytes = if dtype == DataType::Int32 {
                ids.map(|id| (id as i32).to_ne_bytes()).concat()
            } else {
                ids.map(i64::to_ne_bytes).concat()
            };
            Tensor::from_raw(dtype, vec![1, 3], &bytes).unwrap()
        };
        for (ids, expected) in [([-1, 0, 0], [6, 0, 0]), ([-7, 2, 1], [0, 2, 1])] {
            let input = tensor(ids);
            let expected = oracle(&expected);
            let y = session.run(&[("ids", &input)])?;
            let cpu = reference.run(&[("ids", &input)])?;
            assert_eq!(cpu[0].to_vec_f32(), expected, "Native CPU {format:?}");
            assert_eq!(y[0].to_vec_f32(), expected, "ROCm {format:?}");
        }
        let Err(error) = session.run(&[("ids", &tensor([0, -8, 1]))]) else {
            panic!("out-of-range ID must not publish the output");
        };
        assert!(
            error.to_string().contains("index outside [-7, 7)"),
            "{error:#}"
        );
        assert_eq!(
            session.run(&[("ids", &tensor([1, 2, 3]))])?[0].to_vec_f32(),
            oracle(&[1, 2, 3])
        );
        assert!(session.execution_provider_fallback_report().is_none());
    }

    use nxrt_ep_api::abi::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
    };
    use nxrt_session::PluginExecutionProvider;
    use nxrt_session::plugin_interop::amdgpu::discover_amdgpu_plugin_library;
    use std::{collections::HashMap, sync::Arc};

    let library = discover_amdgpu_plugin_library()?;
    // SAFETY: this test loads the bundled AMD plugin and supplies exact shape
    // bindings; GetRows validates the writable output before launching.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            library,
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )
    }?;
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?);
    let provider = Arc::new(PluginExecutionProvider::new(spec, cpu)?);
    let session = InferenceSession::builder()
        .model_bytes(model(DataType::Int64, -1))
        .execution_provider(provider.clone())
        .option("optimization", "none")
        .option("opset_conversion", "none")
        .build()?;
    let ids = session.graph().inputs()[0];
    let [_, nxrt_ir::Dim::Symbolic(sequence)] = session.graph().value(ids).shape() else {
        panic!("sequence must remain symbolic");
    };
    let invocation =
        provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host])?;
    let bad_extents = HashMap::from([(*sequence, 1)]);
    let bad = invocation.upload_input(0, &7_i64.to_ne_bytes(), Some(&bad_extents))?;
    let Err(error) = invocation.run(vec![PluginDeviceInput::Resident(&bad)], Some(&bad_extents))
    else {
        panic!("out-of-range resident ID must not publish any output");
    };
    assert!(
        error.to_string().contains("index outside [-7, 7)"),
        "{error:#}"
    );
    for ids in [&[2_i64][..], &[0, -1, 2, 3][..]] {
        let extents = HashMap::from([(*sequence, ids.len())]);
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_ne_bytes()).collect();
        let resident_ids = invocation.upload_input(0, &bytes, Some(&extents))?;
        let outputs = invocation.run(
            vec![PluginDeviceInput::Resident(&resident_ids)],
            Some(&extents),
        )?;
        let [PluginDeviceOutput::Host(actual)] = outputs.as_slice() else {
            panic!("expected one explicit readback");
        };
        let rows: Vec<usize> = ids
            .iter()
            .map(|&id| id.rem_euclid(ROWS as i64) as usize)
            .collect();
        let expected: Vec<u8> = oracle(&rows)
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect();
        assert_eq!(*actual, expected);
    }
    assert!(session.execution_provider_fallback_report().is_none());
    Ok(())
}

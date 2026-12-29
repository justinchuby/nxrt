use super::*;

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(super) fn deferred_region_provider(
    path: std::path::PathBuf,
    profile: &str,
) -> (
    Arc<crate::PluginExecutionProvider>,
    Arc<nxrt_memory_governor::LeaseLedger>,
    impl Fn() -> [usize; 4],
) {
    deferred_region_provider_on(path, profile, DeviceType::Custom(42))
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(super) fn deferred_region_provider_on(
    path: std::path::PathBuf,
    profile: &str,
    device_type: DeviceType,
) -> (
    Arc<crate::PluginExecutionProvider>,
    Arc<nxrt_memory_governor::LeaseLedger>,
    impl Fn() -> [usize; 4],
) {
    use crate::{
        PluginExecutionProvider,
        plugin_interop::{PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec},
    };
    use nxrt_ep_api::abi::GovernedDeviceMemory;
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};

    let ledger = LeaseLedger::new_for_device(DeviceKey::device(7), 64 << 20, 0, 0);
    let memory =
        GovernedDeviceMemory::new(7, Arc::new(LedgerGovernor::new(ledger.clone()))).unwrap();
    // SAFETY: this test owns the fixture. Its callback synchronously
    // writes four counts and cannot outlive the library.
    let fixture = unsafe { libloading::Library::new(&path) }.unwrap();
    let stats = move || {
        let mut counts = [0; 4];
        unsafe {
            fixture
                .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_append_stats\0")
                .unwrap()(counts.as_mut_ptr());
        }
        counts
    };
    // SAFETY: the local fixture completes writes before returning or at
    // Flush and certifies ordered dispatch only for its scratch-free stream.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            path,
            Some(
                if profile == "symbolic" {
                    "ordered"
                } else {
                    profile
                }
                .into(),
            ),
            "fixture",
            device_type,
            Default::default(),
            PluginDeviceFactory::Governed(memory),
            if profile == "symbolic" {
                PluginDeviceGeometry::Symbolic
            } else {
                PluginDeviceGeometry::Static
            },
        )
    }
    .unwrap();
    let provider = Arc::new(
        PluginExecutionProvider::new(spec, Arc::new(CpuExecutionProvider::new().unwrap())).unwrap(),
    );
    (provider, ledger, stats)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(super) fn deferred_region_session(
    path: std::path::PathBuf,
    profile: &str,
    host_reads_y: bool,
) -> (
    crate::InferenceSession,
    Arc<nxrt_memory_governor::LeaseLedger>,
    impl Fn() -> [usize; 4],
) {
    use crate::InferenceSession;
    let (provider, ledger, stats) = deferred_region_provider(path, profile);
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("fixture", 1);
    let [x, a, y, b, z] = ["x", "a", "y", "b", "z"]
        .map(|n| graph.create_named_value(n, DataType::Float32, static_shape([1])));
    let idx = graph.create_named_value("idx", DataType::Int64, static_shape([1]));
    graph.set_inputs(vec![x, a, idx]);
    graph.set_outputs(vec![z, y, b]);
    let mut node = Node::new(NodeId(0), "Deferred", vec![Some(x)], vec![y]);
    node.set_domain("fixture");
    let writer = graph.insert_node(node);
    let independent = graph.insert_node(Node::new(
        NodeId(1),
        "Gather",
        vec![Some(a), Some(idx)],
        vec![b],
    ));
    let addend = if host_reads_y {
        y
    } else {
        let past = graph.create_named_value("past", DataType::Float32, static_shape([1]));
        graph.add_input(past);
        past
    };
    let dependent = graph.insert_node(Node::new(
        NodeId(2),
        "Add",
        vec![Some(addend), Some(b)],
        vec![z],
    ));
    let limits = OnnxLoadLimits::default();
    let weights = Arc::new(WeightStore::new());
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            ))),
    );
    let offers = vec![
        SourceRegionClaim {
            node_ids: vec![independent],
            input_values: vec![a, idx],
            output_values: vec![b],
            lowered_work: None,
        },
        SourceRegionClaim {
            node_ids: vec![dependent],
            input_values: vec![addend, b],
            output_values: vec![z],
            lowered_work: None,
        },
    ];
    // SAFETY: the image owns one immutable ComputeInfo for this exact writer.
    let session = unsafe {
        InferenceSession::from_selected_device_regions(
            &graph,
            &weights,
            host,
            offers,
            provider,
            Some(&[&[writer]]),
            64 << 10,
            &limits,
        )
    }
    .unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(
        plan.partitions
            .iter()
            .map(|p| p.nodes[0])
            .collect::<Vec<_>>(),
        [writer, independent, dependent]
    );
    let Some(execution) = session.exec.routing() else {
        panic!("expected the Device writer and two Host regions");
    };
    let device = plan.partitions[0].ep;
    let host = plan.partitions[2].ep;
    let published = if host_reads_y { host } else { device };
    if !host_reads_y {
        let RegionTarget::Device(writer) = &execution.program.steps[0].runner else {
            panic!("expected the ordered Device fixture");
        };
        assert_eq!(writer.independent_cpu, 2);
    }
    assert_eq!(
        execution.program.outputs[1],
        OutputSlot::Resident(
            y,
            published,
            execution.program.slots.get(y, published).unwrap()
        )
    );
    assert_eq!(
        execution.program.steps[0].release_after,
        [RegionRelease::DevicePort(
            x,
            device,
            execution.program.slots.get(x, device).unwrap()
        )]
    );
    assert!(execution.program.steps[1].release_after.is_empty());
    if host_reads_y {
        // The Host mirror serves both the Add and publication.
        assert_eq!(
            execution.program.steps[2].release_after,
            [RegionRelease::Resident(
                y,
                device,
                execution.program.slots.get(y, device).unwrap()
            )]
        );
    } else {
        assert!(execution.program.steps[2].release_after.is_empty());
    }
    (session, ledger, stats)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(super) fn fixture_recording_stats(image: &libloading::Library) -> [usize; 2] {
    let mut counts = [0; 2];
    // SAFETY: the fixture writes exactly two size_t counts without retaining the slice.
    unsafe {
        image
            .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_recording_stats\0")
            .unwrap()(counts.as_mut_ptr());
    }
    counts
}

pub(super) fn grouped_host_compiler(graph: &Graph, members: &[NodeId]) -> AcceleratorEp {
    let mut provider = AcceleratorEp::new(vec![]);
    provider.device = DeviceId::cpu();
    provider.compiled_regions_only = true;
    provider.legacy_optimizer_decline = Some("ordinary path cannot compile this source");
    provider.host_model_paths = Some(ModelPathLog::default());
    provider.host_search_events = Some(Mutex::default());
    provider.return_host_artifact = true;
    provider.host_offers = Some(
        members
            .iter()
            .map(|&id| SourceRegionClaim {
                node_ids: vec![id],
                input_values: graph.node(id).input_values().collect(),
                output_values: graph.node(id).output_values().collect(),
                lowered_work: None,
            })
            .collect(),
    );
    provider
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(super) fn relu_cover_calibration() -> (PlacementCostModel, PlacementCostModel) {
    let host_key = DeviceKey::cpu();
    let device_key = DeviceKey::from(DeviceId::new(DeviceType::Custom(42), 7));
    let mut model = PlacementCostModel::new();
    for (key, bandwidth) in [(host_key.clone(), 1.0e3), (device_key.clone(), 1.0e9)] {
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
    model.set_transfer_profile(device_key.clone(), host_key.clone(), link.clone());
    let incomplete = model.clone();
    model.set_transfer_profile(host_key, device_key, link);
    (incomplete, model)
}

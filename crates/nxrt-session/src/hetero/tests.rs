//! Placement and execution tests compare mixed graphs with a single
//! reference provider. The CPU-backed accelerator fixtures exercise
//! ownership and transfer rules on machines without a GPU. The Metal
//! cases below load a real plugin and run in isolated processes.

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[path = "region_resources_tests.rs"]
mod region_resources_tests;

#[path = "workspace_tests.rs"]
mod workspace_tests;

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use nxrt_cost_model::{
    Cost as PlacementCost, DeviceKey, DeviceProfile, EpHardwareProfile, KernelStructure,
    MemoryBandwidth, PlacementCostModel, TransferProfile,
};
use nxrt_ir::ModelFunctionKey;
use prost::Message;

use nxrt_ep_api::executor_artifacts::{
    ExecutorArtifactGeneration, ExecutorArtifactProviderId, ExecutorInstanceId, ExecutorKernelScope,
};
use nxrt_ep_api::{
    Cost, DeviceBuffer, DeviceId, DeviceType, EpConfig, EpId, ExecutionProvider, Fence, Kernel,
    KernelMatch, KernelSizedOutputPolicy, Result as EpResult, TensorMut, TensorView,
};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{
    Attribute, DataType, Graph, ModelFunction, Node, NodeId, Shape, TensorData, TensorLayout,
    WeightRef, static_shape,
};
use nxrt_loader::WeightStore;
use nxrt_loader::proto::onnx;

use super::*;

mod device_fixtures;
mod fixtures;
mod graphs;
mod providers;

use device_fixtures::*;
use fixtures::*;
use graphs::*;
use providers::*;

mod async_transfers;
mod compile_only;
mod control_flow;
mod device_offers;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod device_policy;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod device_ranking;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod device_sources;
mod fixed_host;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod fixed_sequences;
mod functions;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod governed_cuts;
mod graph_claims;
mod host_cost;
mod host_execution;
mod host_ownership;
mod host_retry;
mod host_roots;
mod host_search;
mod host_views;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod mixed;
mod ordered_fallback;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod pinned_devices;
mod placement;
mod projection_cover;
mod recovery;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod replay;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod resident_ports;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod search_budget;
mod split_recovery;
mod standalone;
mod strings;
mod symbolic_shapes;

// Keep the exact test paths used by subprocesses and the Metal test script.
#[test]
#[cfg_attr(
    miri,
    ignore = "requires spawning a subprocess with an isolated environment"
)]
fn automatic_numeric_split_defaults_on_and_can_be_disabled() {
    for setting in [None, Some("0")] {
        run_placement_child("hetero::tests::automatic_numeric_split_child", setting);
    }
}

fn run_placement_child(test: &str, hetero: Option<&str>) {
    let exe =
        std::env::current_exe().expect("resolve the test runner for isolated placement tests");
    let mut command = std::process::Command::new(exe);
    command.args(["--exact", test, "--ignored"]);
    if let Some(hetero) = hetero {
        command.env("NXRT_HETERO", hetero);
    } else {
        command.env_remove("NXRT_HETERO");
    }
    let output = command.output().unwrap_or_else(|error| {
        panic!("could not run placement subprocess {test} with NXRT_HETERO={hetero:?}: {error}")
    });
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed;"),
        "placement subprocess {test} with NXRT_HETERO={hetero:?} exited with {}: {stdout}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
#[cfg_attr(
    miri,
    ignore = "requires spawning a subprocess with an isolated environment"
)]
fn compile_only_host_covers_respect_heterogeneous_opt_out() {
    run_placement_child(
        "hetero::tests::compile_only_host_covers_opt_out_child",
        Some("0"),
    );
}

#[test]
#[ignore = "run in an isolated environment by compile_only_host_covers_respect_heterogeneous_opt_out"]
fn compile_only_host_covers_opt_out_child() {
    assert!(!crate::session_build::hetero_placement_env_enabled(true));
    fixed_host::default_explicit_placement_keeps_single_owner_closed_regions();
    fixed_host::default_explicit_placement_prefers_closed_regions_for_standard_onnx_ml();
    functions::explicit_source_pins_keep_live_functions_in_a_closed_host_cover();
    compile_only::controlled_compile_only_hosts_select_closed_custom_source_offers();
    host_search::compile_only_host_placement_names_required_hardware_limits();
    compile_only::costed_compile_only_hosts_select_unpriced_fused_offers_by_priority();
    host_search::costed_host_placement_keeps_private_shapes_in_a_multi_region_single_owner_cover();
    host_search::compile_only_host_placement_keeps_private_symbols_inside_selected_regions();
    host_search::compile_only_host_search_reserves_a_later_whole_offer();
    host_cost::controlled_host_cover_ignores_an_excluded_standalone_registration();
    host_cost::controlled_host_cover_preserves_flat_custom_source();
    host_ownership::authored_compile_only_host_pin_can_use_an_ordinary_native_cpu();
    functions::source_function_cover_can_use_installed_or_forked_host_compilers();
    host_retry::homogeneous_host_retry_can_complete_a_cover_with_a_live_function();
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        device_offers::controlled_device_host_cover_accepts_custom_source_offers();
        device_offers::authored_governed_device_cover_respects_ownership_constraints();
        compile_only::compile_only_host_placement_preserves_covers_without_exclusive_offers();
        pinned_devices::partially_pinned_host_placement_can_select_a_whole_or_mixed_closed_cover();
        fixed_host::partially_pinned_device_cover_allows_a_standard_onnx_ml_host_region();
        pinned_devices::partially_pinned_device_placement_does_not_require_a_host_pin();
        device_ranking::unpinned_device_host_placement_can_select_a_calibrated_whole_cover();
        device_ranking::unpinned_governed_devices_keep_whole_cover_priority();
        device_ranking::unpinned_device_host_placement_compares_splits_with_whole_covers();
        pinned_devices::unpinned_priority_device_cover_recovers_only_after_a_host_first_miss();
        pinned_devices::partially_pinned_priority_device_cover_can_recover_after_a_host_first_miss(
        );
    }
}

#[test]
#[ignore = "run in an isolated environment by automatic_numeric_split_defaults_on_and_can_be_disabled"]
fn automatic_numeric_split_child() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec!["Relu"]).provider)
        .then(accel_slot(1, vec!["Abs"]).provider);
    let tensor = Tensor::from_f32(&[4], &[-2., 1., -3., 4.]).unwrap();
    let expected = reference(&graph, &[("x", &tensor)]);
    let mut session = crate::InferenceSession::from_graph_with_providers(
        graph.clone(),
        weights(),
        Path::new("."),
        order,
        Some(cpu_slot(2).provider),
    )
    .unwrap();
    if std::env::var_os("NXRT_HETERO").is_none() {
        let report = session.heterogeneous_placement_report().unwrap();
        assert!(report.contains("3 partition(s)"));
        assert!(report.contains("2 cross-provider transfer(s)"));
    } else {
        assert!(session.heterogeneous_placement_report().is_none());
    }
    let actual = session.run(&[("x", &tensor)]).unwrap();
    assert_eq!(actual[0].as_bytes(), expected[0].as_bytes());

    // Neither a kernel-sized boundary nor an overridable initializer can
    // enter a split. The caller must still be able to run the whole CPU graph.
    let mut mutable = graph.clone();
    mutable.ir_version = Some(10);
    mutable.set_initializer(
        mutable.inputs()[0],
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![4],
            vec![0; 16],
        ))),
    );
    for (graph, mut cuda) in [
        (graph, AcceleratorEp::device_sized(vec!["Relu"])),
        (mutable, AcceleratorEp::new(vec!["Relu"])),
    ] {
        cuda.device = DeviceId::cuda(0);
        cuda.enable_candidate_recovery();
        let mut session = crate::InferenceSession::from_graph_with_provider(
            graph,
            weights(),
            Path::new("."),
            Arc::new(cuda),
            Some(cpu_slot(1).provider),
        )
        .unwrap();
        assert!(session.heterogeneous_placement_report().is_none());
        assert_eq!(session.device_id(), DeviceId::cpu());
        let actual = session.run(&[("x", &tensor)]).unwrap();
        assert_eq!(actual[0].as_bytes(), expected[0].as_bytes());
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH, fresh trace and actual Metal"]
fn mlx_fixed_cut_keeps_data_dependent_host_intermediate_private() {
    let trace = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").unwrap();
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let mlx = crate::PluginExecutionProvider::new(
        crate::plugin_interop::NativePluginSpec::host(
            path.into(),
            None,
            "mlx",
            "mlx",
            Default::default(),
            crate::plugin_interop::PluginPlacement::AllowCpuFallback,
        )
        .unwrap(),
        cpu.clone(),
    )
    .unwrap();
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(mlx),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: cpu,
        },
    ];
    let (mut graph, [relu, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    graph.node_mut(relu).set_op_type("Relu");
    let cut = graph.node(relu).outputs()[0].unwrap();
    let host = SourceRegionClaim {
        node_ids: vec![nonzero, shape],
        input_values: vec![cut],
        output_values: graph.outputs().to_vec(),
        lowered_work: None,
    };
    let plan = plan_with_selected_host_regions(
        &graph,
        &providers,
        vec![(EpId(1), host)],
        &weights,
        None,
        &limits,
    )
    .unwrap();
    assert_eq!(plan.partitions.len(), 2);
    assert_eq!(plan.partitions[0].ep, EpId(0));
    assert_eq!(plan.partitions[0].nodes, [relu]);
    assert_eq!(plan.partitions[1].nodes, [nonzero, shape]);
    let mut primary = SessionPlan::build(
        plan,
        &graph,
        &weights,
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    let mut verify = primary.verify_sibling(Default::default(), None).unwrap();
    let host = primary.native_regions().nth(1).unwrap().graph();
    assert!(host.nodes().values().any(|node| node.op_type == "NonZero"));
    assert!(std::ptr::eq(
        host,
        verify.native_regions().nth(1).unwrap().graph()
    ));
    for (value, count) in [(2., 1), (-2., 0), (0., 0), (3., 1)] {
        let input = Tensor::from_f32(&[1], &[value]).unwrap();
        let feeds = [("x", &input)];
        let outputs = primary.run(&feeds).unwrap();
        assert_eq!(outputs[0].to_vec_i64(), [1, count]);
        assert_byte_identical(&outputs, &verify.run(&feeds).unwrap());
    }
    drop(verify);
    drop(primary);
    drop(providers);
    let events: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(trace).unwrap()).unwrap();
    let gpu_runs = events
        .iter()
        .filter(|event| event["name"] == "mlx.eval" && event["args"]["device"] == "gpu")
        .count();
    assert_eq!(gpu_runs, 8);
    let calls: Vec<_> = events
        .iter()
        .filter(|event| event["name"] == "mlx.compute[general]" && event["args"]["ops"] == "Relu")
        .collect();
    assert_eq!(calls.len(), gpu_runs);
    // Each lane has seen the fixed input once. Private shape changes
    // downstream must not cause the preceding MLX region to retrace.
    assert!(
        calls[2..]
            .iter()
            .all(|event| event["args"]["cache"] == "HIT")
    );
}

#[test]
#[ignore = "requires Metal, NXRT_MLX_PLUGIN_PATH, ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 and a fresh MLX trace"]
fn mlx_governed_device_cuts_survive_pressure_and_session_teardown() {
    use crate::plugin_interop::{
        PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
    };
    use nxrt_ep_api::abi::{GovernedDeviceMemory, PluginDeviceIo};
    use nxrt_memory_api::{DeviceKey, MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};

    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("set the trusted MLX plugin path");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 1 << 20, 0, 0);
    let governor = Arc::new(MemoryLedger::new(ledger.clone()));
    let graph = build_chain(&["Neg", "Relu", "Neg"]);
    let [head, bridge, tail] = graph.topological_order().unwrap().try_into().unwrap();
    let mixed = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([head, tail].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([bridge].into()), EpId(0));
    let build = |ordinal, control: Option<PlacementControl>| {
        let memory = if ordinal == 0 {
            GovernedDeviceMemory::new(0, governor.clone()).unwrap()
        } else {
            let other = LeaseLedger::new_for_device(DeviceKey::device(ordinal), 1 << 20, 0, 0);
            GovernedDeviceMemory::new(ordinal, Arc::new(MemoryLedger::new(other))).unwrap()
        };
        // SAFETY: the hardware runner supplies the trusted first-party MLX
        // image with fenced device tensors and independent compiled plans.
        let spec = unsafe {
            StrictDevicePluginSpec::new(
                std::fs::canonicalize(&path).unwrap(),
                None,
                "mlx",
                DeviceType::Mlx,
                Default::default(),
                PluginDeviceFactory::Governed(memory),
                PluginDeviceGeometry::Static,
            )
        }
        .unwrap();
        let device = crate::PluginExecutionProvider::new(spec.spec().clone(), cpu.clone())?
            .with_mixed_device_placement(0)?;
        let builder =
            crate::InferenceSession::builder().model_graph(graph.clone(), weights.clone());
        match control {
            Some(control) => builder
                .execution_providers(
                    crate::ExecutionProviderOrder::new(cpu.clone()).then(Arc::new(device)),
                )
                .placement_control(control)
                .build(),
            None => builder.execution_provider(Arc::new(device)).build(),
        }
    };
    let mut a = build(0, Some(mixed.clone())).unwrap();
    let plan = a.heterogeneous_plan().unwrap();
    let [head, bridge, tail] = plan.partitions.as_slice() else {
        panic!("expected MLX, CPU, MLX");
    };
    assert!(head.is_compiled_device() && tail.is_compiled_device());
    assert!(matches!(
        bridge.execution,
        PartitionExecution::CompiledHost(_)
    ));
    let gpu = DeviceId::new(DeviceType::Mlx, 0);
    assert_eq!(
        [head.device, bridge.device, tail.device],
        [gpu, DeviceId::cpu(), gpu]
    );
    assert_eq!(plan.transfers.len(), 2);
    let input = |x| Tensor::from_f32(&[4], &[x, -x, 0., -2.]).unwrap();
    let pressure = governor
        .reserve(
            Tier::Device,
            governor.available(Tier::Device),
            MemoryRole::Activation,
            HolderId::new(1),
        )
        .unwrap();
    let (failure, io) = PluginDeviceIo::measure(|| a.run(&[("x", &input(2.))]));
    let error = failure.expect_err("an unfunded Device binding must fail");
    assert!(error.to_string().contains("alloc"), "{error}");
    assert_eq!(io.readback.calls, 0);
    drop(pressure);
    let mut reference = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_provider(cpu.clone())
        .build()
        .unwrap();
    let mut whole = build(0, None).unwrap();
    let whole_plan = whole.heterogeneous_plan().unwrap();
    assert_eq!(whole_plan.partitions.len(), 1);
    assert!(whole_plan.partitions[0].is_compiled_device());
    assert_eq!(whole_plan.partitions[0].device, gpu);
    assert!(whole_plan.transfers.is_empty());
    let mut run = |session: &mut crate::InferenceSession, x: f32| {
        let tensor = input(x);
        let feeds = [("x", &tensor)];
        let cpu_out = reference.run(&feeds).unwrap();
        let (single, single_io) = PluginDeviceIo::measure(|| whole.run(&feeds).unwrap());
        assert_eq!((single_io.upload.calls, single_io.upload.bytes), (1, 16));
        assert_eq!(
            (single_io.readback.calls, single_io.readback.bytes),
            (1, 16)
        );
        assert_eq!((single_io.local.calls, single_io.flush.calls), (0, 1));
        let (out, io) = PluginDeviceIo::measure(|| session.run(&feeds).unwrap());
        assert_eq!(out[0].to_vec_f32(), cpu_out[0].to_vec_f32());
        assert_eq!(out[0].to_vec_f32(), single[0].to_vec_f32());
        assert_eq!(out[0].to_vec_f32(), [x.min(0.), (-x).min(0.), 0., -2.]);
        assert_eq!((io.upload.calls, io.upload.bytes), (2, 32));
        assert_eq!((io.readback.calls, io.readback.bytes), (2, 32));
        assert_eq!((io.local.calls, io.flush.calls), (0, 2));
    };
    run(&mut a, 2.);
    let mut b = build(0, Some(mixed.clone())).unwrap();
    run(&mut b, 9.);
    run(&mut a, -4.);
    drop(b);
    let error = build(1, Some(mixed))
        .err()
        .expect("MLX must reject another GPU ordinal");
    assert!(error.to_string().contains("GPU 1"), "{error}");
    run(&mut a, 2.);
    drop(a);
    drop(whole);
    assert_eq!(ledger.used(Tier::Device), 0);
    let trace = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").expect("set a fresh MLX trace path");
    let events: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(trace).unwrap()).unwrap();
    let whole_calls: Vec<_> = events
        .iter()
        .filter(|event| {
            event["name"] == "mlx.compute[general]" && event["args"]["ops"] == "Neg,Relu,Neg"
        })
        .map(|event| &event["args"]["cache"])
        .collect();
    assert_eq!(whole_calls.len(), 4);
    assert_eq!(whole_calls[0], "MISS");
    assert!(whole_calls[1..].iter().all(|value| **value == "HIT"));
    let calls: Vec<_> = events
        .iter()
        .filter(|event| event["name"] == "mlx.compute[general]" && event["args"]["ops"] == "Neg")
        .map(|event| &event["args"])
        .collect();
    assert_eq!(calls.len(), 8);
    // A, B, A, A. Both regions of A retain their original specialization
    // across a second session, its teardown and a refused registration.
    for (index, call) in calls.iter().enumerate() {
        assert_eq!(call["cache"], if index < 4 { "MISS" } else { "HIT" });
        if index >= 4 {
            assert_eq!(call["partition_id"], calls[index % 2]["partition_id"]);
        }
    }
    assert!(
        events
            .iter()
            .any(|event| event["name"] == "mlx.eval" && event["args"]["device"] == "gpu")
    );
}

use super::*;
use crate::plugin_interop::PluginPlacement;
#[cfg(any(target_os = "macos", target_os = "linux"))]
use crate::plugin_interop::{
    PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
};
use nxrt_ep_api::{EpId, abi::SubgraphClaim};
use nxrt_ir::{DataType, ValueId, static_shape};
use std::path::PathBuf;

#[test]
fn whole_device_ports_keep_runtime_order_and_only_referenced_weights() {
    use nxrt_ir::{GraphView, GraphViewCache, TensorData, WeightRef};
    let mut graph = Graph::new();
    let [x, y, unused, a, b, out] = ["x", "y", "unused", "a", "b", "out"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![y, x]);
    graph.add_output(out);
    for id in [unused, a, b] {
        graph.set_initializer(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                1_f32.to_ne_bytes().to_vec(),
            ))),
        );
    }
    let node = graph.insert_node(Node::new(
        NodeId(0),
        "Sum",
        [b, x, a, y, b].map(Some).to_vec(),
        vec![out],
    ));
    let cache = GraphViewCache::build(&graph).unwrap();
    let ports = DeviceRegionPorts::whole(
        &GraphView::new(&graph, &cache),
        SourceRegionClaim {
            node_ids: vec![node],
            input_values: graph.inputs().to_vec(),
            output_values: graph.outputs().to_vec(),
            lowered_work: None,
        },
    );
    assert_eq!(ports.runtime_inputs.as_ref(), [y, x]);
    assert_eq!(ports.claim.input_values, [y, x, b, a]);
    assert_eq!(ports.claim.output_values, [out]);
}

#[test]
fn model_attributes_cannot_authorize_a_plugin_kernel() {
    let provider = Arc::new(PluginIdentity {
        spec: NativePluginSpec::host(
            "unused".into(),
            None,
            "fixture",
            "cpu",
            Default::default(),
            PluginPlacement::AllowCpuFallback,
        )
        .unwrap(),
        image: OnceLock::new(),
    });
    let mut forged = Node::new(NodeId(0), PLUGIN_FUSED_OP, vec![], vec![]);
    forged.set_domain(PLUGIN_FUSED_DOMAIN);
    forged
        .attributes
        .insert(FUSION_ID_ATTR.into(), Attribute::Int(0));
    assert!(artifact_kernel(&forged, &provider).is_err());
    forged.set_runtime_artifact(Arc::new(17usize));
    assert!(
        artifact_kernel(&forged, &provider).is_err(),
        "wrong opaque implementation type is not authority"
    );
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) fn readback_address(path: &std::path::Path) -> impl Fn(usize) -> usize + use<> {
    // SAFETY: tests build and own this image. The callback returns only
    // address bits from the last two downloads on the calling thread.
    let fixture = unsafe { libloading::Library::new(path) }.unwrap();
    move |age| unsafe {
        fixture
            .get::<unsafe extern "C" fn(usize) -> usize>(b"fixture_readback_address\0")
            .unwrap()(age)
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) fn device_fixture(label: &str) -> (impl Drop, PathBuf) {
    compile_device_fixture(label, "plugin_device_profile.c")
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) fn compile_device_fixture(label: &str, source: &str) -> (impl Drop, PathBuf) {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_FIXTURE: AtomicUsize = AtomicUsize::new(0);
    let fixture = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    // Separate images keep C statics private even when parallel tests share a label.
    // Bazel's checkout is read-only, so use its writable test directory when supplied.
    let dir = std::env::var_os("TEST_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest.join("target"))
        .join(format!("device-{label}-{}-{fixture}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let cleanup = Cleanup(dir.clone());
    let library = dir.join("fixture.so");
    assert!(
        std::process::Command::new("cc")
            .args(["-shared", "-fPIC", "-I"])
            .arg(manifest.join("../nxrt-ort-sys/third_party/onnxruntime/include"))
            .arg(manifest.join("tests/fixtures").join(source))
            .arg("-o")
            .arg(&library)
            .status()
            .expect("compile fake ORT plugin")
            .success()
    );
    (cleanup, library)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn staged_claims_keep_independent_ports_without_resident_rights() {
    let (_cleanup, library) = device_fixture("staged-pair");
    let cpu = crate::session_build::auto_detect_cpu_ep().unwrap();
    // SAFETY: The local fixture negates the declared FP32 vectors and
    // completes the pending element at Flush before dropping its address.
    let spec = unsafe {
        NativePluginSpec::staged_device(
            library,
            Some("staged-pair".into()),
            "fixture",
            DeviceType::Custom(42),
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
        )
    }
    .unwrap();
    let staged = Arc::new(PluginExecutionProvider::new(spec, cpu.clone()).unwrap());
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let mut outputs = Vec::new();
    for (name, width) in [("x", 1), ("y", 3)] {
        let x = graph.create_named_value(name, DataType::Float32, static_shape([width]));
        let y = graph.create_named_value(
            format!("out_{name}"),
            DataType::Float32,
            static_shape([width]),
        );
        graph.add_input(x);
        graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![y]));
        outputs.push(y);
    }
    outputs.reverse();
    graph.set_outputs(outputs);
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_providers(crate::ExecutionProviderOrder::new(staged.clone()).then(cpu.clone()))
        .cpu_fallback_provider(cpu)
        .build()
        .unwrap();
    assert_eq!(session.graph().nodes().len(), 2);
    for node in session.graph().nodes().values() {
        let kernel = artifact_kernel(node, &staged.identity).unwrap();
        assert!(kernel.supports_device_stream());
        for error in [
            kernel.prepare_external_device_invocation().err().unwrap(),
            kernel
                .prepare_device_invocation(&[PluginOutputDisposition::Resident])
                .err()
                .unwrap(),
        ] {
            assert!(
                error.to_string().contains("staged Device partitions"),
                "{error}"
            );
        }
    }
    for value in [7., -2.] {
        let x = crate::Tensor::from_f32(&[1], &[value]).unwrap();
        let y = crate::Tensor::from_f32(&[3], &[1., value, -5.]).unwrap();
        let out = session.run(&[("y", &y), ("x", &x)]).unwrap();
        assert_eq!(out[0].to_vec_f32(), [-1., -value, 5.]);
        assert_eq!(out[1].to_vec_f32(), [-value]);
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn trusted_device_entry_point_compiles_only_complete_closed_regions() {
    let (_cleanup, library) = device_fixture("profile");
    let cpu = Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::with_resources_and_backend(
            nxrt_ep_cpu::CpuMemoryResources::default(),
            nxrt_ep_cpu::CpuBackend::Generic,
        ),
    );
    let cold_load = |provider: &PluginExecutionProvider| {
        let pass = provider
            .custom_passes()
            .into_iter()
            .find(|p| p.name() == "plugin_ep_fusion")
            .unwrap();
        pass.run(&mut Graph::new(), &PassContext::new())
            .unwrap_err()
            .to_string()
    };
    let host = PluginExecutionProvider::new(
        crate::plugin_interop::NativePluginSpec::host(
            library.clone(),
            None,
            "fixture",
            "custom:42",
            Default::default(),
            crate::plugin_interop::PluginPlacement::AllowCpuFallback,
        )
        .unwrap(),
        cpu.clone(),
    )
    .unwrap();
    assert!(cold_load(&host).contains("fixture reached Host CreateEp"));
    let trusted_spec = |registration| unsafe {
        StrictDevicePluginSpec::new(
            library.clone(),
            registration,
            "fixture",
            DeviceType::Custom(42),
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Static,
        )
        .unwrap()
    };
    let device = PluginExecutionProvider::new(trusted_spec(None), cpu.clone()).unwrap();
    assert!(device.requires_exclusive_graph_claim());
    let ledger = nxrt_memory_governor::LeaseLedger::new_for_device(
        nxrt_memory_api::DeviceKey::device(0),
        1 << 20,
        0,
        0,
    );
    let memory = nxrt_ep_api::abi::GovernedDeviceMemory::new(
        0,
        Arc::new(nxrt_memory_governor::MemoryLedger::new(ledger)),
    )
    .unwrap();
    // SAFETY: this fixture is a trusted image. Checking admission does
    // not invoke its factory or presume that it implements this profile.
    let uncertified = unsafe {
        StrictDevicePluginSpec::new(
            library.clone(),
            None,
            "fixture",
            DeviceType::Custom(42),
            Default::default(),
            PluginDeviceFactory::Governed(memory),
            PluginDeviceGeometry::Static,
        )
    }
    .unwrap();
    let uncertified = PluginExecutionProvider::new(uncertified, cpu.clone()).unwrap();
    let error = uncertified.with_mixed_device_placement(0).err().unwrap();
    assert!(
        error
            .to_string()
            .contains("does not certify independent Compile batches")
    );
    assert!(matches!(
        uncertified
            .prefer_mixed_device_placement(1 << 20)
            .device_placement()
            .unwrap(),
        Some(super::DevicePlacement::Whole)
    ));
    let error = cold_load(&device);
    assert!(
        error.contains("fixture reached Device CreateEp with its exact hardware"),
        "{error}"
    );

    let graph = |extent| {
        let mut graph = Graph::new();
        let x = graph.create_named_value("x", DataType::Float32, static_shape([extent]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([extent]));
        let z = graph.create_named_value("z", DataType::Float32, static_shape([extent]));
        graph.add_input(x);
        graph.add_output(z);
        graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
        graph.insert_node(Node::new(NodeId(1), "Relu", vec![Some(y)], vec![z]));
        graph
    };
    // SAFETY: this is the same trusted fixture and standard registration.
    let image = unsafe { PluginLibrary::open_native(trusted_spec(None).spec()) }.unwrap();
    let compile = |graph: &Graph, registration: &std::ffi::CStr| {
        PluginExecutionPlan::compile_with_device_label(
            graph,
            None,
            &image,
            Some(registration),
            "custom:42",
            cpu.clone(),
            nxrt_ep_api::abi::PluginClaimRequirement::AtLeastOneNode,
        )
    };
    let valid = graph(2);
    let compile_batch = |registration: &std::ffi::CStr| {
        // SAFETY: the batch fixture retains earlier ComputeInfos across
        // Compile callbacks and gives each result its own allocation.
        unsafe {
            PluginExecutionPlan::compile_strict_device_regions(
                [Ok(&valid), Ok(&valid)],
                None,
                &image,
                Some(registration),
                "custom:42",
                cpu.clone(),
                PluginDeviceGeometry::Static,
                None,
                false,
            )
        }
    };
    let error = compile_batch(c"missing-release").err().unwrap().to_string();
    assert!(error.contains("require ReleaseNodeComputeInfos"), "{error}");
    let error = compile_batch(c"batch-failure").err().unwrap().to_string();
    assert!(
        error.contains("selected Device region 1")
            && error.contains("injected second region Compile failure"),
        "{error}"
    );
    drop(compile(&valid, c"batch-check").unwrap());
    let kernels = compile_batch(c"batch-success").unwrap();
    assert_eq!(kernels.len(), 2);
    assert!(
        kernels
            .iter()
            .all(|kernel| kernel.registered_device_ordinal() == Some(7))
    );
    drop(kernels);
    drop(compile(&valid, c"batch-check").unwrap());
    let probe = |graph: &Graph, registration: &std::ffi::CStr| {
        let discovery = PluginExecutionPlan::discover_strict_device_claim(
            graph,
            None,
            &image,
            Some(registration),
            PluginDeviceGeometry::Static,
            None,
            None,
        )?;
        Ok::<_, EpError>(match discovery {
            StrictDeviceRegionDiscovery::Complete { claim, .. } => Some(claim),
            StrictDeviceRegionDiscovery::Declined(_) => None,
        })
    };
    let offer = probe(&valid, c"claim-only").unwrap().unwrap();
    assert_eq!(offer.input_values, valid.inputs());
    assert_eq!(offer.output_values, valid.outputs());
    let error = compile(&valid, c"claim-only").err().unwrap().to_string();
    assert!(
        error.contains("claim-only fixture must not run Compile"),
        "{error}"
    );
    assert!(probe(&valid, c"partial").unwrap().is_none());
    assert!(probe(&graph(0), c"unavailable").unwrap().is_none());

    let mut mixed = valid.clone();
    let edge = mixed.outputs()[0];
    let terminal = mixed.create_named_value("terminal", DataType::Float32, static_shape([2]));
    let retained = [mixed.insert_node(Node::new(
        NodeId(0),
        "Abs",
        vec![Some(edge)],
        vec![terminal],
    ))];
    mixed.set_outputs(vec![terminal]);
    let plugin =
        PluginExecutionProvider::new(trusted_spec(Some("claim-only".into())), cpu.clone()).unwrap();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(&nxrt_loader::WeightStore::new());
    let error = plugin
        .claim_source_regions(&mixed, &resolver, None, &[])
        .unwrap_err()
        .to_string();
    assert!(error.contains("wrong graph node count"), "{error}");
    let offers = plugin
        .claim_source_regions(&mixed, &resolver, None, &[&retained])
        .unwrap();
    let [offer] = offers.as_slice() else {
        panic!("expected one source claim for the remaining Device region: {offers:?}");
    };
    assert_eq!(offer.node_ids.len(), 2);
    assert!(
        offer
            .node_ids
            .iter()
            .all(|id| valid.try_node(*id).is_some())
    );
    assert_eq!(offer.input_values, valid.inputs());
    assert_eq!(offer.output_values, [edge]);
    let query = || {
        plugin
            .strict_device_region_offers(&mixed, &resolver, None, &[&retained])
            .unwrap()
            .pop()
            .unwrap()
    };
    // SAFETY: the overlap check rejects both offers before invoking Compile.
    let overlap = unsafe { StrictDeviceRegionOffer::compile_together(vec![query(), query()]) };
    let error = overlap.err().unwrap().to_string();
    assert!(error.contains("overlap"), "{error}");
    let mut selected = plugin
        .strict_device_region_offers(&mixed, &resolver, None, &[&retained])
        .unwrap();
    let selected = selected.pop().unwrap();
    assert_eq!(selected.claim(), offer);
    assert_eq!(selected.runtime_inputs(), valid.inputs());
    let error = selected.compile().err().unwrap().to_string();
    assert!(
        error.contains("claim-only fixture must not run Compile"),
        "{error}"
    );
    let plugin =
        PluginExecutionProvider::new(trusted_spec(Some("path-aware".into())), cpu.clone()).unwrap();
    let mut path_offers = plugin
        .strict_device_region_offers(
            &mixed,
            &resolver,
            Some(Path::new("selected-source.onnx")),
            &[&retained],
        )
        .unwrap();
    let offer = path_offers.pop().unwrap();
    assert_eq!(
        offer.compile().unwrap().registered_device_ordinal(),
        Some(7)
    );

    let error = compile(&valid, c"domain-add-failure")
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("CustomOpDomain_Add"), "{error}");
    for _ in 0..2 {
        drop(compile(&valid, c"domain-success").unwrap());
    }
    let (claims, plan) = compile(&valid, c"whole").unwrap();
    assert_eq!(claims.len(), 1);
    assert_eq!(claims[0].node_ids.len(), 2);
    assert_eq!(claims[0].input_values, valid.inputs());
    assert_eq!(claims[0].output_values, valid.outputs());
    assert!(
        plan.kernel(0)
            .unwrap()
            .require_stateless_semantic_inventory()
            .is_ok()
    );
    drop(plan);
    let partial = compile(&valid, c"partial").err().unwrap().to_string();
    assert!(
        partial.contains("did not claim the complete graph"),
        "{partial}"
    );
    let invalid = compile(&graph(0), c"whole").err().unwrap().to_string();
    assert!(invalid.contains("empty or oversized"), "{invalid}");

    use nxrt_ep_api::{DevicePtr, DevicePtrMut, Kernel, TensorMut, TensorView};
    use nxrt_ir::{TensorData, WeightRef};
    let mut weighted = Graph::new();
    let mut value = |name| weighted.create_named_value(name, DataType::Float32, static_shape([1]));
    let (x, y, w, sum, out) = (
        value("x"),
        value("y"),
        value("w"),
        value("sum"),
        value("out"),
    );
    weighted.add_input(x);
    weighted.add_input(y);
    weighted.add_output(out);
    weighted.set_initializer(
        w,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![1],
            6_f32.to_ne_bytes().to_vec(),
        ))),
    );
    weighted.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(w), Some(x)],
        vec![sum],
    ));
    weighted.insert_node(Node::new(
        NodeId(1),
        "Sub",
        vec![Some(sum), Some(y)],
        vec![out],
    ));
    let missing_opt_in = compile(&weighted, c"whole").err().unwrap().to_string();
    assert!(
        missing_opt_in.contains("drop_constant_initializers"),
        "{missing_opt_in}"
    );
    assert!(probe(&weighted, c"whole").unwrap().is_none());
    let offer = probe(&weighted, c"initializer").unwrap().unwrap();
    assert_eq!(offer.input_values, [x, y]);
    assert_eq!(offer.output_values, [out]);
    let plugin =
        PluginExecutionProvider::new(trusted_spec(Some("initializer".into())), cpu.clone())
            .unwrap();
    let mut offers = plugin
        .strict_device_region_offers(&weighted, &resolver, None, &[])
        .unwrap();
    let offer = offers.pop().unwrap();
    assert_eq!(offer.claim().input_values, [x, y, w]);
    assert_eq!(offer.runtime_inputs(), [x, y]);
    {
        let DeviceOffers::Whole { ports, .. } = plugin
            .automatic_device_offers(
                &weighted,
                &resolver,
                None,
                crate::hetero::DeviceCoverPolicy::WholeDevice(EpId(0)),
                false,
                WholeDeviceAdmission::Probe,
            )
            .unwrap()
        else {
            panic!("the initializer fixture must compile one complete Device region");
        };
        assert_eq!(ports.claim.input_values, offer.claim().input_values);
        assert_eq!(ports.claim.output_values, offer.claim().output_values);
        assert_eq!(ports.runtime_inputs.as_ref(), offer.runtime_inputs());
    }
    assert_eq!(
        offer.compile().unwrap().registered_device_ordinal(),
        Some(7)
    );
    let mut unresolved = weighted.clone();
    unresolved.set_initializer(
        w,
        WeightRef::Unresolved {
            dtype: DataType::Float32,
            dims: vec![1],
        },
    );
    let error = compile(&unresolved, c"initializer")
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("immutable dense backing"), "{error}");
    let (claims, plan) = compile(&weighted, c"initializer").unwrap();
    assert_eq!(claims[0].input_values, [x, y]);
    assert_eq!(claims[0].output_values, [out]);
    let kernel = plan.kernel(0).unwrap();
    drop(plan);
    for (x, y, expected) in [(5_f32, 2_f32, 9_f32), (1., 4., 3.)] {
        let view = |v: &f32| {
            TensorView::new(
                DevicePtr(std::ptr::from_ref(v).cast()),
                DataType::Float32,
                &[1],
                &[1],
                DeviceId::cpu(),
            )
        };
        let mut result = f32::NAN;
        let output = TensorMut::new(
            DevicePtrMut(std::ptr::from_mut(&mut result).cast()),
            DataType::Float32,
            &[1],
            &[1],
            DeviceId::cpu(),
        );
        kernel
            .execute(&[view(&x), view(&y)], &mut [output])
            .unwrap();
        assert_eq!(result, expected);
    }

    use nxrt_ep_api::abi::{PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition};
    {
        use nxrt_ir::Dim;
        use std::collections::HashMap;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);
        let past = graph.intern_symbol("past");
        let present = graph.intern_symbol("present");
        let input = graph.create_named_value("past", DataType::Float32, vec![Dim::Symbolic(past)]);
        let weight = graph.create_named_value("weight", DataType::Float32, static_shape([1]));
        let sum = graph.create_named_value("sum", DataType::Float32, vec![Dim::Symbolic(past)]);
        let output =
            graph.create_named_value("present", DataType::Float32, vec![Dim::Symbolic(present)]);
        graph.add_input(input);
        graph.add_output(output);
        graph.set_initializer(
            weight,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                6_f32.to_ne_bytes().to_vec(),
            ))),
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(input), Some(weight)],
            vec![sum],
        ));
        let mut concat = Node::new(
            NodeId(1),
            "Concat",
            vec![Some(sum), Some(weight)],
            vec![output],
        );
        concat.attributes.insert("axis".into(), Attribute::Int(0));
        graph.insert_node(concat);
        assert!(
            compile(&graph, c"explicit-extents")
                .err()
                .unwrap()
                .to_string()
                .contains("concrete shape")
        );
        // SAFETY: the fixture supports the staged Device profile above.
        let staged = unsafe {
            NativePluginSpec::staged_device(
                library.clone(),
                Some("explicit-extents".into()),
                "fixture",
                DeviceType::Custom(42),
                Default::default(),
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            )
        }
        .unwrap();
        let staged_image = image.clone().with_native_spec(&staged).unwrap();
        // SAFETY: the fixture sizes writes from the concrete input and GetOutput.
        let result = unsafe {
            PluginExecutionPlan::compile_with_explicit_device_extents(
                &graph,
                None,
                &staged_image,
                Some(c"explicit-extents"),
                "custom:42",
                cpu.clone(),
            )
        };
        assert!(
            result
                .err()
                .unwrap()
                .to_string()
                .contains("require strict Device")
        );
        // SAFETY: the fixture completes all stream work and validates
        // the concrete output geometry before writing.
        let spec = unsafe {
            StrictDevicePluginSpec::new(
                library.clone(),
                Some("explicit-extents".into()),
                "fixture",
                DeviceType::Custom(42),
                Default::default(),
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                PluginDeviceGeometry::Symbolic,
            )
        }
        .unwrap();
        let provider = Arc::new(PluginExecutionProvider::new(spec, cpu.clone()).unwrap());
        let build = || {
            crate::InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .device(crate::DevicePreference::Cpu)
                .execution_provider(provider.clone())
                .build()
                .unwrap()
        };
        let mut session = build();
        assert_eq!(session.heterogeneous_plan().unwrap().partitions.len(), 1);
        // The output-only symbol has no implicit relation to the input.
        let empty = crate::Tensor::from_f32(&[0], &[]).unwrap();
        let err = session.run(&[("past", &empty)]).unwrap_err();
        assert!(err.to_string().contains("unresolved symbol"), "{err}");
        let other = build();
        let program = session
            .resident_program()
            .unwrap()
            .require_owner(&provider)
            .unwrap();
        let resident = program
            .prepare(&[PluginOutputDisposition::Resident])
            .unwrap();
        let readback = program.prepare(&[PluginOutputDisposition::Host]).unwrap();
        let foreign = other
            .resident_program()
            .unwrap()
            .require_owner(&provider)
            .unwrap()
            .prepare(&[PluginOutputDisposition::Resident])
            .unwrap();
        drop((session, other));
        // SAFETY: this test built the fixture and reads its counter only
        // between synchronous invocations.
        let fixture = unsafe { libloading::Library::new(&library) }.unwrap();
        let streams = unsafe {
            fixture.get::<unsafe extern "C" fn() -> usize>(b"fixture_device_stream_creations\0")
        }
        .unwrap();
        let seed = 7_f32.to_ne_bytes();
        let first = HashMap::from([(past, 1), (present, 2)]);
        let before = unsafe { streams() };
        assert!(
            resident
                .run(vec![PluginDeviceInput::Host(&seed)], None)
                .err()
                .unwrap()
                .to_string()
                .contains("requires explicit invocation extents")
        );
        assert!(
            resident
                .run(
                    vec![PluginDeviceInput::Host(&[])],
                    Some(&HashMap::from([(past, 0)]))
                )
                .err()
                .unwrap()
                .to_string()
                .contains("unresolved symbol")
        );
        assert_eq!(unsafe { streams() }, before);
        let empty = resident
            .resolve_resident(Some(&HashMap::from([(past, 0), (present, 1)])))
            .unwrap();
        let stream = resident.open_device_stream().unwrap();
        let seed_port = empty.upload_input(&stream, 0, &[], &mut None).unwrap();
        let mut reclaimed = Some(seed_port.try_into_allocation().ok().unwrap());
        let seed_port = empty.upload_input(&stream, 0, &[], &mut reclaimed).unwrap();
        assert!(reclaimed.is_none());
        let mut loans = vec![stream.allocate(size_of::<f32>()).unwrap()];
        let initial = empty
            .prepare_budgeted_dispatch(&stream, [Ok(&seed_port)], &mut loans, &mut Vec::new(), 0)
            .unwrap()
            .run()
            .unwrap()
            .outputs
            .remove(0);
        let mut outputs = resident
            .run(vec![PluginDeviceInput::Resident(&initial)], Some(&first))
            .unwrap();
        let PluginDeviceOutput::Resident(owner) = outputs.remove(0) else {
            panic!("expected resident output")
        };
        let next = HashMap::from([(past, 2), (present, 3)]);
        let before = unsafe { streams() };
        assert!(
            readback
                .run(vec![PluginDeviceInput::Resident(&owner)], Some(&first))
                .err()
                .unwrap()
                .to_string()
                .contains("distinct completed")
        );
        assert!(
            foreign
                .run(vec![PluginDeviceInput::Resident(&owner)], Some(&next))
                .err()
                .unwrap()
                .to_string()
                .contains("this exact runtime")
        );
        assert!(
            readback
                .run(vec![PluginDeviceInput::Host(&seed)], Some(&next))
                .err()
                .unwrap()
                .to_string()
                .contains("Host input 0 needs 8 bytes")
        );
        assert_eq!(
            unsafe { streams() },
            before,
            "invalid bindings must not create an invocation stream"
        );
        let outputs = readback
            .run(vec![PluginDeviceInput::Resident(&owner)], Some(&next))
            .unwrap();
        let expected: Vec<_> = [21_f32, 12., 6.]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect();
        assert!(matches!(&outputs[..], [PluginDeviceOutput::Host(bytes)] if *bytes == expected));
    }

    let resident_provider = || {
        PluginExecutionProvider::new(trusted_spec(Some("resident".into())), cpu.clone())
            .map(Arc::new)
            .unwrap()
    };
    let provider = resident_provider();
    let mut resident_graph = graph(1);
    resident_graph.set_opset_import(String::new(), 13);
    let session = crate::InferenceSession::builder()
        .model_graph(resident_graph, Arc::new(nxrt_loader::WeightStore::new()))
        .device(crate::DevicePreference::Cpu)
        .execution_provider(provider.clone())
        .build()
        .unwrap();
    let seed = 7_f32.to_ne_bytes();
    let dispositions = [PluginOutputDisposition::Resident];
    assert!(
        session
            .resident_program()
            .unwrap()
            .require_owner(&resident_provider())
            .err()
            .unwrap()
            .to_string()
            .contains("different provider instance")
    );
    let plan = session
        .resident_program()
        .unwrap()
        .require_owner(&provider)
        .unwrap()
        .prepare(&dispositions)
        .unwrap();
    let outputs = plan
        .run(vec![PluginDeviceInput::Host(&seed)], None)
        .unwrap();
    let [PluginDeviceOutput::Resident(output)] = outputs.as_slice() else {
        panic!("expected a resident output");
    };
    for _ in 0..2 {
        let next = plan
            .run(vec![PluginDeviceInput::Resident(output)], None)
            .unwrap();
        assert_eq!(next.len(), 1);
    }
    drop((plan, kernel));

    let build_session = |mut graph: Graph, registration: &str| {
        graph.set_opset_import(String::new(), 24);
        let provider =
            PluginExecutionProvider::new(trusted_spec(Some(registration.to_owned())), cpu.clone())
                .unwrap();
        let provider = Arc::new(provider);
        let session = crate::InferenceSession::builder()
            .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
            .device(crate::DevicePreference::Gpu { index: Some(42) })
            .execution_provider(provider.clone())
            .build()?;
        Ok::<_, crate::SessionError>((session, provider))
    };
    let mut mixed = graph(2);
    mixed.set_opset_import(String::new(), 29);
    let weight = mixed.create_named_value("staged_weight", DataType::Float32, static_shape([1]));
    mixed.set_initializer(
        weight,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![1],
            10_f32.to_ne_bytes().to_vec(),
        ))),
    );
    mixed.node_mut(NodeId(0)).set_op_type("Add");
    mixed.push_input(NodeId(0), Some(weight));
    mixed.node_mut(NodeId(1)).set_op_type("Neg");
    // SAFETY: the fake Device plugin completes all work before readback.
    let staged_spec = unsafe {
        NativePluginSpec::staged_device(
            library.clone(),
            Some("staged".into()),
            "fixture",
            DeviceType::Custom(42),
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
        )
    }
    .unwrap();
    let staged = Arc::new(PluginExecutionProvider::new(staged_spec, cpu.clone()).unwrap());
    assert!(!staged.requires_exclusive_graph_claim());
    let mut mixed_session = crate::InferenceSession::builder()
        .model_graph(mixed, Arc::new(nxrt_loader::WeightStore::new()))
        .execution_providers(crate::ExecutionProviderOrder::new(staged.clone()).then(cpu.clone()))
        .cpu_fallback_provider(cpu.clone())
        .build()
        .unwrap();
    assert_eq!(mixed_session.graph().nodes().len(), 2);
    assert!(mixed_session.graph().nodes().values().any(is_plugin_fused));
    assert!(
        mixed_session
            .graph()
            .nodes()
            .values()
            .any(|node| node.op_type == "Neg")
    );
    let input = crate::Tensor::from_f32(&[2], &[-3., 2.]).unwrap();
    // SAFETY: this test built the fixture above and owns its synchronous
    // session; the counter is read only before and after the invocation.
    let fixture = unsafe { libloading::Library::new(&library) }.unwrap();
    let calls = unsafe {
        fixture.get::<unsafe extern "C" fn() -> usize>(b"fixture_staged_compute_calls\0")
    }
    .unwrap();
    assert_eq!(unsafe { calls() }, 0);
    let output = mixed_session.run(&[("x", &input)]).unwrap();
    assert_eq!(unsafe { calls() }, 1);
    // The fixture uses the weight it read in Compile; native Neg negates both values.
    assert_eq!(output[0].to_vec_f32(), [-7., -12.]);
    let fused = mixed_session
        .graph()
        .nodes()
        .values()
        .find(|node| is_plugin_fused(node))
        .unwrap();
    let replay = plugin_shape_graph(fused).unwrap();
    assert_eq!(replay.inputs().len(), 1);
    assert_eq!(replay.outputs().len(), 1);
    assert_eq!(replay.nodes().len(), 1);
    assert!(replay.nodes().values().any(|node| node.op_type == "Add"));
    let kernel = artifact_kernel(fused, &staged.identity).unwrap();
    assert!(
        kernel
            .prepare_external_device_invocation()
            .err()
            .unwrap()
            .to_string()
            .contains("staged Device partitions")
    );
    assert!(
        kernel
            .prepare_device_invocation(&dispositions)
            .err()
            .unwrap()
            .to_string()
            .contains("staged Device partitions")
    );
    drop(mixed_session);

    // SAFETY: this fixture exports a synchronous writer of three counters.
    // The borrowed symbol cannot outlive the loaded library.
    let builds =
        unsafe { fixture.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }
            .unwrap();
    let stats = || {
        let mut counts = [0; 3];
        unsafe { builds(counts.as_mut_ptr()) };
        counts
    };
    let before = stats();
    let (mut session, provider) = build_session(weighted, "initializer").unwrap();
    let region = &session.heterogeneous_plan().unwrap().partitions[0];
    assert_eq!(region.nodes.len(), 2);
    assert_eq!(region.device, DeviceId::new(DeviceType::Custom(42), 7));
    let program = session
        .resident_program()
        .unwrap()
        .require_owner(&provider)
        .unwrap();
    assert_eq!(program.source().num_nodes(), 2);
    assert_eq!(stats(), before.map(|value| value + 1));
    for error in [
        program
            .prepare(&[PluginOutputDisposition::Resident])
            .err()
            .unwrap()
            .to_string(),
        program.prepare_external("x").err().unwrap().to_string(),
    ] {
        assert!(error.contains("stream-aware plugin"), "{error}");
    }
    let invocation = program.prepare(&[PluginOutputDisposition::Host]).unwrap();
    assert!(invocation.try_open_device_stream().unwrap().is_none());
    assert!(invocation.open_device_stream().is_err());
    assert_eq!(session.device_id(), DeviceId::cpu());
    let x = crate::Tensor::from_f32(&[1], &[5.]).unwrap();
    let y = crate::Tensor::from_f32(&[1], &[2.]).unwrap();
    let outputs = session.run(&[("x", &x), ("y", &y)]).unwrap();
    assert_eq!(outputs[0].device(), DeviceId::cpu());
    assert_eq!(outputs[0].to_vec_f32(), vec![9.]);
    let changed = crate::Tensor::from_f32(&[1], &[6.]).unwrap();
    let outputs = session.run(&[("x", &changed), ("y", &y)]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), vec![10.]);
    assert_eq!(stats(), before.map(|value| value + 1));
    drop(invocation);
    drop(session);

    let (session, provider) = build_session(valid.clone(), "whole").unwrap();
    let session = Arc::new(std::sync::Mutex::new(session));
    let plan = {
        let locked = session.lock().unwrap();
        assert!(
            locked
                .resident_program()
                .unwrap()
                .require_owner(&resident_provider())
                .err()
                .unwrap()
                .to_string()
                .contains("different provider instance")
        );
        let program = locked
            .resident_program()
            .unwrap()
            .require_owner(&provider)
            .unwrap();
        assert!(matches!(program.prepare_external("missing"),
                Err(crate::SessionError::InputNotFound { name }) if name == "missing"));
        program.prepare_external("x").unwrap()
    };
    let payload = Box::new([5.0_f32, 2.0]);
    unsafe {
        plan.run(move |stream| {
            assert_ne!(stream, 0);
            assert!(
                session.try_lock().is_ok(),
                "producer must run outside the Session lock"
            );
            Ok(payload.as_ptr() as usize)
        })
    }
    .unwrap();

    let payload = Box::new([5.0_f32, 2.0]);
    let bytes = unsafe { plan.run_to_host(move |_| Ok(payload.as_ptr() as usize)) }.unwrap();
    assert_eq!(
        bytes,
        [6.0_f32.to_ne_bytes(), 2.0_f32.to_ne_bytes()].concat()
    );

    let error = build_session(valid, "partial").err().unwrap().to_string();
    assert!(
        error.contains("did not claim the complete graph"),
        "{error}"
    );

    let fallback: Arc<dyn ExecutionProvider> = Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
    );
    let host = Arc::new(
        PluginExecutionProvider::new(
            NativePluginSpec::host(
                library.clone(),
                Some("host-add".into()),
                "fixture",
                "cpu",
                Default::default(),
                crate::plugin_interop::PluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
            fallback.clone(),
        )
        .unwrap(),
    );
    let mut source = Graph::new();
    source.set_opset_import("", 29);
    let [x, bias, sum, y] = ["x", "bias", "sum", "y"]
        .map(|name| source.create_named_value(name, DataType::Float32, static_shape([2])));
    source.set_inputs(vec![x, bias]);
    source.set_outputs(vec![y]);
    source.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(bias)],
        vec![sum],
    ));
    let cpu_node = source.insert_node(Node::new(NodeId(0), "Relu", vec![Some(sum)], vec![y]));
    let build = |source| {
        crate::session_build::build_ordered_with_mode(
            source,
            Arc::new(nxrt_loader::WeightStore::new()),
            crate::ExecutionProviderOrder::new(host.clone()),
            false,
            true,
            Some(fallback.clone()),
            None,
            &Default::default(),
        )
        .unwrap()
    };
    let mut plan = build(source.clone());
    let Some(execution) = plan.routing() else {
        panic!("the Host plugin Add and linked CPU Relu should form a complete mixed cover");
    };
    assert_eq!(execution.compiled_host_partition_count(), 2);
    assert!(
        execution
            .placement_report()
            .contains("0 cross-provider transfer(s)")
    );
    let input = crate::Tensor::from_f32(&[2], &[-5., 4.]).unwrap();
    let bias = crate::Tensor::from_f32(&[2], &[3., 2.]).unwrap();
    assert_eq!(
        plan.run(&[("x", &input), ("bias", &bias)]).unwrap()[0].to_vec_f32(),
        [0., 6.],
    );
    drop(plan);

    // The unscoped CPU compiler cannot own RNG state. This is a
    // discovery decline, so the existing mixed leaf path stays available.
    source.node_mut(cpu_node).set_op_type("RandomUniformLike");
    let mut plan = build(source);
    let Some(execution) = plan.routing() else {
        panic!("a declined CPU offer must preserve the admitted Host plugin and CPU leaf split");
    };
    assert_eq!(execution.compiled_host_partition_count(), 1);
    let outputs = plan.run(&[("x", &input), ("bias", &bias)]).unwrap();
    assert_eq!(outputs[0].shape, [2]);
    assert!(
        outputs[0]
            .to_vec_f32()
            .iter()
            .all(|value| (0.0..1.0).contains(value))
    );
}

#[test]
fn model_shape_graph_attribute_without_actual_artifact_is_not_runtime_metadata() {
    let mut graph = Graph::new();
    graph.set_opset_import(PLUGIN_FUSED_DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut forged = Node::new(NodeId(0), PLUGIN_FUSED_OP, vec![Some(x)], vec![y]);
    forged.set_domain(PLUGIN_FUSED_DOMAIN);
    forged
        .attributes
        .insert(FUSION_ID_ATTR.into(), Attribute::Int(0));
    forged.attributes.insert(
        "native_plugin_shape_graph".into(),
        Attribute::Graph(Box::default()),
    );
    assert!(
        plugin_shape_graph(&forged).is_none(),
        "model Graph attributes cannot select private shape replay metadata"
    );
    assert!(nxrt_ep_api::abi::plugin_host_retained_kv_tail_rows(&forged, "x", "y", "x").is_none());
    graph.insert_node(forged);
    let error = nxrt_loader::validate_model_for_native_execution(&graph).unwrap_err();
    assert!(
        matches!(
            error,
            nxrt_loader::LoaderError::UnsupportedControlFlow { .. }
        ),
        "{error}"
    );
}

#[test]
fn semantic_inventory_delegates_cpu_nodes_and_refuses_uncompiled_fused_nodes() {
    let cpu = Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::with_resources_and_backend(
            nxrt_ep_cpu::CpuMemoryResources::default(),
            nxrt_ep_cpu::CpuBackend::Generic,
        ),
    );
    let provider = PluginExecutionProvider::new(
        crate::plugin_interop::NativePluginSpec::host(
            PathBuf::from("not-loaded-plugin.dylib"),
            None,
            "unknown",
            "unknown",
            Default::default(),
            crate::plugin_interop::PluginPlacement::AllowCpuFallback,
        )
        .unwrap(),
        cpu,
    )
    .unwrap();
    let add = Node::new(NodeId(1), "Add", vec![], vec![]);
    assert!(provider.create_node_run_state(&add, 29).unwrap().is_none());
    let mut custom = Node::new(NodeId(2), "UnregisteredStatefulOp", vec![], vec![]);
    custom.set_domain("unknown.test");
    assert!(provider.create_node_run_state(&custom, 1).is_err());
    let mut forged = Node::new(NodeId(3), PLUGIN_FUSED_OP, vec![], vec![]);
    forged.set_domain(PLUGIN_FUSED_DOMAIN);
    forged
        .attributes
        .insert(FUSION_ID_ATTR.into(), Attribute::Int(0));
    assert!(provider.create_node_run_state(&forged, 1).is_err());
}

/// The fused operator must live in our domain, not someone else's.
///
/// It is invented here and means "a subgraph some plugin claimed"; it has
/// no meaning outside this runtime and no specification anyone else wrote.
/// Putting it in `com.microsoft` — which it was, briefly — asserts a
/// provenance that does not exist and collides the moment they define an
/// operator by this name. A reader uses the domain to decide whose
/// definition applies, so this is a factual claim about the graph.
#[test]
fn the_fused_operator_is_in_this_runtimes_own_domain() {
    assert_eq!(PLUGIN_FUSED_DOMAIN, nxrt_ir::RUNTIME_DOMAIN);
    assert_ne!(PLUGIN_FUSED_DOMAIN, "com.microsoft");
    assert_ne!(
        PLUGIN_FUSED_DOMAIN, "",
        "the default ONNX domain belongs to the spec, not to us"
    );
    assert_ne!(PLUGIN_FUSED_DOMAIN, "ai.onnx");
}

#[test]
fn cost_model_declines_tiny_runtime_invariant_claims_by_default() {
    let mut graph = Graph::new();
    let output = graph.create_value(DataType::Float32, static_shape([1]));
    let node = graph.insert_node(Node::new(
        NodeId(0),
        "AnyRuntimeInvariantOp",
        vec![],
        vec![output],
    ));
    let claim = claim(vec![node], vec![], vec![output]);

    let estimate = PluginFusionCostModel {
        plugin_device: DeviceType::Mlx,
    }
    .estimate(
        &graph,
        &claim.node_ids,
        &claim.input_values,
        &claim.output_values,
    );

    assert!(estimate.constant_foldable);
    assert!(
        estimate.net_score < 0,
        "a one-node runtime-invariant claim should not beat the fixed plugin ABI overhead"
    );
}

#[test]
fn cost_model_accepts_runtime_dependent_single_node_claims_by_default() {
    let mut graph = Graph::new();
    let input = graph.create_value(DataType::Float32, static_shape([1]));
    graph.add_input(input);
    let output = graph.create_value(DataType::Float32, static_shape([1]));
    let node = graph.insert_node(Node::new(
        NodeId(0),
        "AnyRuntimeDependentOp",
        vec![Some(input)],
        vec![output],
    ));
    let claim = claim(vec![node], vec![input], vec![output]);

    let estimate = PluginFusionCostModel {
        plugin_device: DeviceType::Mlx,
    }
    .estimate(
        &graph,
        &claim.node_ids,
        &claim.input_values,
        &claim.output_values,
    );

    assert!(!estimate.constant_foldable);
    assert!(
        estimate.net_score >= 0,
        "runtime-dependent work carries enough metadata-estimated benefit to fuse by default"
    );
}

#[test]
fn cost_model_excludes_constant_initializers_from_boundary_transfer_penalty() {
    let mut graph = Graph::new();
    let input = graph.create_value(DataType::Float32, static_shape([1, 8]));
    graph.add_input(input);
    // Large constant weight initializer (4 MiB) that stays resident on the
    // plugin device once compiled, not transferred per invocation.
    let weight = graph.create_value(DataType::Float32, static_shape([1024, 1024]));
    graph.set_initializer(
        weight,
        nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![1024, 1024],
            vec![0u8; 4 * 1024 * 1024],
        ))),
    );
    let output = graph.create_value(DataType::Float32, static_shape([1, 8]));
    let node = graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(input), Some(weight)],
        vec![output],
    ));
    let claim = claim(vec![node], vec![input, weight], vec![output]);

    let estimate = PluginFusionCostModel {
        plugin_device: DeviceType::Mlx,
    }
    .estimate(
        &graph,
        &claim.node_ids,
        &claim.input_values,
        &claim.output_values,
    );

    assert_eq!(
        estimate.boundary_bytes,
        Some(64),
        "constant initializers must not inflate per-run boundary_bytes"
    );
    assert!(
        estimate.net_score >= 0,
        "weight-bearing static-shape partition must not be rejected by initializer size, got net_score={}",
        estimate.net_score
    );
}

fn claim(
    node_ids: Vec<NodeId>,
    input_values: Vec<ValueId>,
    output_values: Vec<ValueId>,
) -> SubgraphClaim {
    SubgraphClaim {
        ep_id: EpId(0),
        node_ids,
        input_values,
        output_values,
        meta_def: None,
    }
}

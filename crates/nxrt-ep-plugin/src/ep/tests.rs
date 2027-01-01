mod owned_axes {
    use super::super::*;
    use nxrt_ep_api::{DeviceBuffer, DeviceId, EpConfig, Fence, Kernel, KernelMatch, Result};
    use nxrt_ir::{Graph, Node, NodeId, Shape, TensorData, TensorLayout, WeightRef, static_shape};
    use std::sync::atomic::{AtomicBool, Ordering};

    struct DeviceProbe(nxrt_ep_cpu::CpuExecutionProvider, Option<Arc<AtomicBool>>);
    impl ExecutionProvider for DeviceProbe {
        fn name(&self) -> &str {
            "owned_axes_probe"
        }
        fn device_type(&self) -> DeviceType {
            DeviceType::Cuda
        }
        fn device_id(&self) -> DeviceId {
            self.0.device_id()
        }
        fn initialize(&mut self, config: &EpConfig) -> Result<()> {
            self.0.initialize(config)
        }
        fn shutdown(&mut self) -> Result<()> {
            self.0.shutdown()
        }
        fn allocate(&self, bytes: usize, align: usize) -> Result<DeviceBuffer> {
            self.0.allocate(bytes, align)
        }
        fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
            self.0.deallocate(buffer)
        }
        fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, bytes: usize) -> Result<()> {
            self.0.copy(src, dst, bytes)
        }
        fn copy_async(
            &self,
            src: &DeviceBuffer,
            dst: &mut DeviceBuffer,
            bytes: usize,
        ) -> Result<Fence> {
            self.0.copy_async(src, dst, bytes)
        }
        fn sync(&self) -> Result<()> {
            self.0.sync()
        }
        fn lower_closed_region(
            &self,
            graph: &Graph,
        ) -> nxrt_ir::graph_rewrite::Result<Option<Graph>> {
            if self
                .1
                .as_ref()
                .is_some_and(|fault| fault.load(Ordering::Relaxed))
            {
                return Err(
                    nxrt_ir::graph_rewrite::OptimizerError::ProviderOperationFailed {
                        provider: self.name().into(),
                        operation: "preparing the private Device region".into(),
                        source: Box::new(std::io::Error::other("injected Device lowering failure")),
                    },
                );
            }
            self.0.lower_closed_region(graph)
        }
        fn supports_op(
            &self,
            node: &Node,
            opset: u64,
            shapes: &[Shape],
            dtypes: &[DataType],
            layouts: &[TensorLayout],
        ) -> KernelMatch {
            if self.1.is_some() && opset < 29 {
                return KernelMatch::unsupported("probe requires privately lowered opset 29");
            }
            self.0.supports_op(node, opset, shapes, dtypes, layouts)
        }
        fn get_kernel(
            &self,
            node: &Node,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> Result<Box<dyn Kernel>> {
            self.0.get_kernel(node, shapes, opset)
        }
    }

    unsafe extern "C" fn add_claim(
        support: *mut ort::OrtEpGraphSupportInfo,
        _: *const *const ort::OrtNode,
        count: usize,
        options: *const ort::OrtNodeFusionOptions,
    ) -> ort::OrtStatusPtr {
        let owns = unsafe { options.as_ref() }.is_some_and(|o| o.drop_constant_initializers);
        unsafe { *support.cast::<(usize, bool)>() = (count, owns) };
        ptr::null_mut()
    }
    unsafe extern "C" fn get_ep_api() -> *const ort::OrtEpApi {
        static API: std::sync::OnceLock<ort::OrtEpApi> = std::sync::OnceLock::new();
        API.get_or_init(|| ort::OrtEpApi {
            EpGraphSupportInfo_AddNodesToFuse: Some(add_claim),
            ..Default::default()
        })
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "isolates the process-global callback API in a test child"
    )]
    fn device_proposals_keep_a_neighbor_of_an_ineligible_node() {
        unsafe extern "C" fn record_claim(
            support: *mut ort::OrtEpGraphSupportInfo,
            nodes: *const *const ort::OrtNode,
            count: usize,
            _: *const ort::OrtNodeFusionOptions,
        ) -> ort::OrtStatusPtr {
            // SAFETY: the test supplies this Vec; the exporter supplies live nodes.
            unsafe {
                let claims = &mut *support.cast::<Vec<Vec<*const ort::OrtNode>>>();
                claims.push(std::slice::from_raw_parts(nodes, count).to_vec());
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn recording_api() -> *const ort::OrtEpApi {
            static API: std::sync::OnceLock<ort::OrtEpApi> = std::sync::OnceLock::new();
            API.get_or_init(|| ort::OrtEpApi {
                EpGraphSupportInfo_AddNodesToFuse: Some(record_claim),
                ..Default::default()
            })
        }
        const CHILD: &str = "DEVICE_PROPOSAL_REGISTRY_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "ep::tests::owned_axes::device_proposals_keep_a_neighbor_of_an_ineligible_node",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&result.stderr)
            );
            return;
        }
        for weight_elements in [None, Some(0), Some(1)] {
            check_neighbor_device_proposal(weight_elements, recording_api);
        }
    }

    fn check_neighbor_device_proposal(
        weight_elements: Option<usize>,
        recording_api: unsafe extern "C" fn() -> *const ort::OrtEpApi,
    ) {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let [x, a] = ["x", "a"]
            .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([4])));
        let y = graph.create_named_value(
            "y",
            DataType::Float32,
            static_shape([4 + weight_elements.unwrap_or(0)]),
        );
        graph.add_input(x);
        graph.add_output(y);
        graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![a]));
        let (op, dtype) = if let Some(elements) = weight_elements {
            let dims = vec![elements];
            let w = graph.create_named_value("w", DataType::Float32, static_shape([elements]));
            graph.set_initializer(
                w,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float32,
                    dims,
                    vec![0; elements * size_of::<f32>()],
                ))),
            );
            let mut concat = Node::new(NodeId(0), "Concat", vec![Some(a), Some(w)], vec![y]);
            concat
                .attributes
                .insert("axis".into(), nxrt_ir::Attribute::Int(0));
            graph.insert_node(concat);
            ("Concat", DataType::Float32)
        } else {
            graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(a)], vec![y]));
            ("Neg", DataType::Float64)
        };
        nxrt_ep_api::abi::with_ort_graph(&graph, |host, raw| {
                let api = Box::leak(Box::new(ort::OrtApi {
                    GetEpApi: Some(recording_api),
                    ..*host
                }));
                let mut ep = ExportedEp::new(Box::new(DeviceProbe(
                    nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
                    None,
                )));
                ep.registry_entries = [("Relu", DataType::Float32), (op, dtype)]
                    .into_iter()
                    .map(|(op_type, dtype)| KernelRegistryEntry {
                        op_type,
                        domain: "",
                        since_version: 29,
                        end_version: 29,
                        supported_dtypes: if dtype == DataType::Float32 {
                            &[DataType::Float32]
                        } else {
                            &[DataType::Float64]
                        },
                        input_dtype_constraints: &[],
                        output_dtype_constraints: &[],
                    })
                    .collect();
                ep.device_region_proposals_only = true;
                ep.device_initializer_ownership =
                    crate::factory::DeviceInitializerOwnership::Governed;
                let mut claims: Vec<Vec<*const ort::OrtNode>> = Vec::new();
                // SAFETY: the child owns the installed callback table and the live graph.
                unsafe {
                    crate::status::set_host_api(api);
                    let status = ep_get_capability(
                        ptr::from_mut(&mut ep).cast(),
                        raw,
                        ptr::from_mut(&mut claims).cast(),
                    );
                    nxrt_ep_api::abi::check_host_status(
                        std::path::Path::new("Device proposal registry"),
                        "GetCapability",
                        status,
                    )
                    .unwrap();
                    let [claim] = claims.as_slice() else {
                        panic!("expected one offer containing Relu with {weight_elements:?} weight elements");
                    };
                    let names: Vec<_> = claim.iter().map(|&node| {
                        let mut name = ptr::null();
                        let status = host.Node_GetOperatorType.unwrap()(node, &mut name);
                        assert!(status.is_null() && !name.is_null());
                        std::ffi::CStr::from_ptr(name).to_str().unwrap()
                    }).collect();
                    if weight_elements == Some(1) {
                        assert_eq!(names, ["Relu", "Concat"]);
                    } else {
                        assert_eq!(names, ["Relu"]);
                    }
                }
            })
            .unwrap();
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "isolates the process-global callback API in a test child"
    )]
    fn device_region_probes_use_declarations_and_keep_lowering_errors() {
        const CHILD: &str = "DEVICE_REGION_OPERATION_FAILURE_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "ep::tests::owned_axes::device_region_probes_use_declarations_and_keep_lowering_errors", "--nocapture"])
                    .env(CHILD, "1")
                    .output().unwrap();
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&result.stderr)
            );
            return;
        }
        for owns_initializer in [false, true] {
            assert_device_proposal_and_lowering_failure(owns_initializer);
        }
    }

    fn assert_device_proposal_and_lowering_failure(owns_initializer: bool) {
        let mut graph = Graph::new();
        graph.set_opset_import("", 13);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
        graph.add_input(x);
        graph.add_output(y);
        if owns_initializer {
            let weight = graph.create_named_value("weight", DataType::Float32, static_shape([2]));
            graph.set_initializer(
                weight,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float32,
                    vec![2],
                    [1.0_f32, 2.0]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect(),
                ))),
            );
            graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(x), Some(weight)],
                vec![y],
            ));
        } else {
            graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(x)], vec![y]));
        }
        nxrt_ep_api::abi::with_ort_graph(&graph, |host, mut raw| {
            let api = Box::leak(Box::new(ort::OrtApi {
                GetEpApi: Some(get_ep_api),
                ..*host
            }));
            let fail = Arc::new(AtomicBool::new(false));
            let mut ep = ExportedEp::new(Box::new(DeviceProbe(
                nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
                Some(fail.clone()),
            )));
            ep.device_initializer_ownership = crate::factory::DeviceInitializerOwnership::Governed;
            ep.inventories_node_run_state = true;
            let path = std::path::Path::new("Device region probe");
            let mut claim = (0usize, false);
            let proposal_api = Box::leak(Box::new(ort::OrtApi {
                ValueInfo_GetInitializerValue: None,
                GetTensorData: None,
                ..*api
            }));
            ep.device_region_proposals_only = true;
            unsafe {
                crate::status::set_host_api(proposal_api);
                let status = ep_get_capability(
                    ptr::from_mut(&mut ep).cast(),
                    raw,
                    ptr::from_mut(&mut claim).cast(),
                );
                nxrt_ep_api::abi::check_host_status(path, "source proposals", status).unwrap();
                assert_eq!(
                    claim,
                    (1, owns_initializer),
                    "metadata-only source proposal"
                );
            }

            ep.device_region_proposals_only = false;
            let ep = ptr::from_mut(&mut ep).cast::<ort::OrtEp>();
            claim = (0, false);
            unsafe {
                crate::status::set_host_api(api);
                let status = ep_get_capability(ep, raw, ptr::from_mut(&mut claim).cast());
                nxrt_ep_api::abi::check_host_status(path, "GetCapability", status).unwrap();
                assert_eq!(claim, (1, owns_initializer));

                fail.store(true, Ordering::Relaxed);
                let mut info = ptr::null_mut();
                let status =
                    ep_compile(ep, &mut raw, ptr::null_mut(), 1, &mut info, ptr::null_mut());
                let error = nxrt_ep_api::abi::check_host_status(path, "Compile", status)
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.contains("Compile: subgraph 0 Device region:")
                        && error.contains("injected Device lowering failure"),
                    "{error}"
                );
                assert!(info.is_null());

                claim = (0, false);
                let status = ep_get_capability(ep, raw, ptr::from_mut(&mut claim).cast());
                let error = nxrt_ep_api::abi::check_host_status(path, "GetCapability", status)
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.contains("GetCapability: Device ")
                        && error.contains("injected Device lowering failure"),
                    "{error}"
                );
                assert_eq!(claim, (0, false));
            }
        })
        .unwrap();
    }

    #[test]
    fn ordinary_unsqueeze_without_declared_input_rank_keeps_runtime_shape_planning() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 4]));
        graph.mark_value_shape_unknown(x);
        let axes = graph.create_named_value("axes", DataType::Int64, static_shape([2]));
        graph.set_initializer(
            axes,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [1_i64.to_le_bytes(), 2_i64.to_le_bytes()].concat(),
            ))),
        );
        let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 1, 1, 4]));
        let mut node = Node::new(NodeId(0), "Unsqueeze", vec![Some(x), Some(axes)], vec![y]);
        node.version = Some(29);
        let node = graph.insert_node(node);
        let strategy = crate::compute::ShapeInference::for_graph_node(
            graph.node(node),
            &graph,
            None,
            &[vec![], vec![Some(2)]],
            1,
        );
        assert!(
            matches!(strategy, crate::compute::ShapeInference::Unsqueeze { axes } if axes == [1, 2])
        );
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "isolates the process-global callback API in a test child"
    )]
    fn strict_owned_unsqueeze_axes_reach_capability_and_compile() {
        unsafe extern "C" fn record_shape_claim(
            support: *mut ort::OrtEpGraphSupportInfo,
            _: *const *const ort::OrtNode,
            count: usize,
            options: *const ort::OrtNodeFusionOptions,
        ) -> ort::OrtStatusPtr {
            // SAFETY: the child supplies the precise Vec type and live API options.
            unsafe {
                let owns = options
                    .as_ref()
                    .is_some_and(|o| o.drop_constant_initializers);
                (*support.cast::<Vec<(usize, bool)>>()).push((count, owns));
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn proposals_api() -> *const ort::OrtEpApi {
            static API: std::sync::OnceLock<ort::OrtEpApi> = std::sync::OnceLock::new();
            API.get_or_init(|| ort::OrtEpApi {
                EpGraphSupportInfo_AddNodesToFuse: Some(record_shape_claim),
                ..Default::default()
            })
        }
        // Other unit tests intentionally reset the process-global API.
        if std::env::var_os("OWNED_AXES_TEST_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "ep::tests::owned_axes::strict_owned_unsqueeze_axes_reach_capability_and_compile", "--nocapture"])
                    .env("OWNED_AXES_TEST_CHILD", "1")
                    .output().unwrap();
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&result.stderr)
            );
            return;
        }
        for (axes, dtype, runtime, initializer, proposed, valid) in [
            (vec![1_i64, 2], DataType::Int64, false, true, true, true),
            (vec![-1], DataType::Int64, false, true, true, true),
            (vec![1, -3], DataType::Int64, false, true, true, false),
            (vec![-4], DataType::Int64, false, true, true, false),
            (vec![0; 65], DataType::Int64, false, true, false, false),
            (vec![-1], DataType::Int32, false, true, false, false),
            (vec![-1], DataType::Int64, true, false, false, false),
            (vec![-1], DataType::Int64, true, true, false, false),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import("", 29);
            let data_dtype = if axes == [1, 2] {
                DataType::Bool
            } else {
                DataType::Float32
            };
            let x = graph.create_named_value("x", data_dtype, static_shape([1, 4]));
            let axes_id = graph.create_named_value("axes", dtype, static_shape([axes.len()]));
            let y = graph.create_named_value(
                "y",
                data_dtype,
                static_shape(if axes == [1, 2] {
                    vec![1, 1, 1, 4]
                } else {
                    vec![1, 4, 1]
                }),
            );
            graph.add_input(x);
            if runtime {
                graph.add_input(axes_id);
            }
            if initializer {
                let mut data = Vec::new();
                for &axis in &axes {
                    if dtype == DataType::Int64 {
                        data.extend(axis.to_le_bytes());
                    } else {
                        data.extend((axis as i32).to_le_bytes());
                    }
                }
                graph.set_initializer(
                    axes_id,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        dtype,
                        vec![axes.len()],
                        data,
                    ))),
                );
            }
            graph.add_output(y);
            let mut node = Node::new(
                NodeId(0),
                "Unsqueeze",
                vec![Some(x), Some(axes_id)],
                vec![y],
            );
            node.version = Some(29);
            let unsqueeze = graph.insert_node(node);
            let mut mixed = graph.clone();
            let copied = mixed.create_value(data_dtype, static_shape([1, 4]));
            mixed.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(x)],
                vec![copied],
            ));
            mixed.set_node_inputs(unsqueeze, vec![Some(copied), Some(axes_id)]);
            let mut ep = ExportedEp::new(Box::new(DeviceProbe(
                nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
                None,
            )));
            nxrt_ep_api::abi::with_ort_graph(&mixed, |host, raw| {
                let proposal_api = Box::leak(Box::new(ort::OrtApi {
                    GetEpApi: Some(proposals_api),
                    ValueInfo_GetInitializerValue: None,
                    GetTensorData: None,
                    ..*host
                }));
                ep.device_initializer_ownership =
                    crate::factory::DeviceInitializerOwnership::Governed;
                ep.inventories_node_run_state = true;
                ep.device_region_proposals_only = true;
                let mut claims: Vec<(usize, bool)> = Vec::new();
                unsafe {
                    crate::status::set_host_api(proposal_api);
                    let status = ep_get_capability(
                        ptr::from_mut(&mut ep).cast(),
                        raw,
                        ptr::from_mut(&mut claims).cast(),
                    );
                    nxrt_ep_api::abi::check_host_status(
                        std::path::Path::new("owned axes"),
                        "source proposals",
                        status,
                    )
                    .unwrap();
                }
                let expected: &[(usize, bool)] = if proposed {
                    &[(1, false), (1, true)]
                } else {
                    &[(1, false)]
                };
                assert_eq!(
                    claims, expected,
                    "source proposals: {axes:?} {dtype:?} runtime={runtime}"
                );
            })
            .unwrap();

            nxrt_ep_api::abi::with_ort_graph(&graph, |host, raw| {
                    let api = Box::leak(Box::new(ort::OrtApi { GetEpApi: Some(get_ep_api), ..*host }));
                    unsafe { crate::status::set_host_api(api) };
                    ep.device_region_proposals_only = false;
                    ep.inventories_node_run_state = false;
                    ep.device_initializer_ownership = crate::factory::DeviceInitializerOwnership::Provider;
                    let ep = ptr::from_mut(&mut ep).cast::<ort::OrtEp>();
                    let mut claim = (0usize, false);
                    let status = unsafe { ep_get_capability(ep, raw, ptr::from_mut(&mut claim).cast()) };
                    unsafe { nxrt_ep_api::abi::check_host_status(std::path::Path::new("owned axes"), "GetCapability", status) }.unwrap();
                    assert_eq!(claim, if valid { (1, true) } else { (0, false) }, "{axes:?} {dtype:?} runtime={runtime}");
                    let mut raw = raw;
                    let mut info = ptr::null_mut();
                    let status = unsafe { ep_compile(ep, &mut raw, ptr::null_mut(), 1, &mut info, ptr::null_mut()) };
                    let result = unsafe { nxrt_ep_api::abi::check_host_status(std::path::Path::new("owned axes"), "Compile", status) };
                    if valid {
                        result.unwrap();
                        assert!(!info.is_null());
                        let compiled = unsafe { &*info.cast::<crate::compute::ExportedComputeInfo>() };
                        assert!(matches!(&compiled.entries[0].shape_inference, crate::compute::ShapeInference::Unsqueeze { axes: actual } if *actual == axes));
                        unsafe { ep_release_node_compute_infos(ep, &mut info, 1) };
                    } else {
                        assert!(result.is_err());
                        assert!(info.is_null());
                    }
                }).unwrap();
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "isolates the process-global callback API in a test child"
    )]
    fn strict_owned_reshape_shape_reaches_capability_and_compile() {
        // Other unit tests intentionally reset the process-global API.
        if std::env::var_os("OWNED_AXES_TEST_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "ep::tests::owned_axes::strict_owned_reshape_shape_reaches_capability_and_compile", "--nocapture"])
                    .env("OWNED_AXES_TEST_CHILD", "1")
                    .output().unwrap();
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&result.stderr)
            );
            return;
        }
        for (shape, output, runtime, valid) in [
            (vec![-1_i64, 2], vec![2, 2], false, true),
            (vec![4], vec![4], false, true),
            (vec![4], vec![4], true, false),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import("", 21);
            let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 4]));
            let shape_id =
                graph.create_named_value("shape", DataType::Int64, static_shape([shape.len()]));
            let y = graph.create_named_value("y", DataType::Float32, static_shape(output));
            graph.add_input(x);
            if runtime {
                graph.add_input(shape_id);
            }
            graph.set_initializer(
                shape_id,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![shape.len()],
                    shape.iter().flat_map(|dim| dim.to_le_bytes()).collect(),
                ))),
            );
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), "Reshape", vec![Some(x), Some(shape_id)], vec![y]);
            node.version = Some(21);
            graph.insert_node(node);
            nxrt_ep_api::abi::with_ort_graph(&graph, |host, raw| {
                    let api = Box::leak(Box::new(ort::OrtApi { GetEpApi: Some(get_ep_api), ..*host }));
                    unsafe { crate::status::set_host_api(api) };
                    let mut ep = ExportedEp::new(Box::new(DeviceProbe(
                        nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
                        None,
                    )));
                    ep.device_initializer_ownership = crate::factory::DeviceInitializerOwnership::Provider;
                    let ep = ptr::from_mut(&mut ep).cast::<ort::OrtEp>();
                    let mut claim = (0usize, false);
                    let status = unsafe { ep_get_capability(ep, raw, ptr::from_mut(&mut claim).cast()) };
                    unsafe { nxrt_ep_api::abi::check_host_status(std::path::Path::new("owned shape"), "GetCapability", status) }.unwrap();
                    assert_eq!(claim, if valid { (1, true) } else { (0, false) }, "{shape:?} runtime={runtime}");
                    if !valid {
                        return;
                    }
                    let mut raw = raw;
                    let mut info = ptr::null_mut();
                    let status = unsafe { ep_compile(ep, &mut raw, ptr::null_mut(), 1, &mut info, ptr::null_mut()) };
                    unsafe { nxrt_ep_api::abi::check_host_status(std::path::Path::new("owned shape"), "Compile", status) }.unwrap();
                    assert!(!info.is_null());
                    let compiled = unsafe { &*info.cast::<crate::compute::ExportedComputeInfo>() };
                    assert!(matches!(&compiled.entries[0].shape_inference, crate::compute::ShapeInference::ReshapeConstant { shape: actual, allowzero: false } if *actual == shape));
                    unsafe { ep_release_node_compute_infos(ep, &mut info, 1) };
                }).unwrap();
        }
    }
}

use super::*;
use std::ptr;

/// Helper to build a minimal Graph with a single node and typed values.
fn graph_with_node(
    op_type: &str,
    domain: &str,
    input_dtypes: &[DataType],
    output_dtypes: &[DataType],
) -> (nxrt_ir::Graph, nxrt_ir::NodeId) {
    use nxrt_ir::{Graph, Node, NodeId, Shape};
    let mut g = Graph::new();
    let inputs: Vec<Option<nxrt_ir::ValueId>> = input_dtypes
        .iter()
        .map(|&dt| {
            let vid = g.create_named_value(format!("in_{dt:?}"), dt, Shape::default());
            Some(vid)
        })
        .collect();
    let outputs: Vec<nxrt_ir::ValueId> = output_dtypes
        .iter()
        .map(|&dt| g.create_named_value(format!("out_{dt:?}"), dt, Shape::default()))
        .collect();
    let mut node = Node::new(NodeId(0), op_type, inputs, outputs);
    node.set_domain(domain);
    let nid = g.insert_node(node);
    (g, nid)
}

fn check_bitshift_plugin_admission(opset: i64) {
    use nxrt_ep_api::abi::OrtGraphView;
    use nxrt_ep_cpu::CpuExecutionProvider;
    use nxrt_ir::{Attribute, Graph, GraphView, GraphViewCache, Node, NodeId, Shape};

    let (_, descriptors) = nxrt_ep_cpu::build_cpu_registry_with_descriptors().unwrap();
    let entries = ["BitShift", "Cast"].map(|op_type| {
        let descriptor = descriptors
            .iter()
            .find(|d| d.op_type == op_type && d.domain.is_empty())
            .unwrap();
        KernelRegistryEntry {
            op_type,
            domain: "",
            since_version: i32::try_from(descriptor.since_version).unwrap(),
            end_version: i32::try_from(descriptor.end_version).unwrap_or(i32::MAX),
            supported_dtypes: descriptor.supported_dtypes,
            input_dtype_constraints: &[],
            output_dtype_constraints: &[],
        }
    });
    let mut graph = Graph::new();
    let x = graph.create_named_value("x", DataType::Int32, Shape::default());
    let count = graph.create_named_value("count", DataType::Int32, Shape::default());
    let unsigned_count =
        graph.create_named_value("unsigned_count", DataType::Uint8, Shape::default());
    for input in [x, count, unsigned_count] {
        graph.add_input(input);
    }
    let signed = graph.create_named_value("signed", DataType::Int32, Shape::default());
    let converted = graph.create_named_value("converted", DataType::Uint8, Shape::default());
    let y = graph.create_named_value("y", DataType::Uint8, Shape::default());
    graph.add_output(y);

    let bitshift = |inputs, output| {
        let mut node = Node::new(NodeId(0), "BitShift", inputs, vec![output]);
        node.version = Some(opset);
        node.attributes
            .insert("direction".into(), Attribute::String(b"RIGHT".to_vec()));
        node
    };
    let signed_id = graph.insert_node(bitshift(vec![Some(x), Some(count)], signed));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(signed)], vec![converted]);
    cast.version = Some(if opset == 11 { 9 } else { 19 });
    cast.attributes.insert("to".into(), Attribute::Int(2)); // UINT8
    let cast_id = graph.insert_node(cast);
    let unsigned_id = graph.insert_node(bitshift(vec![Some(converted), Some(unsigned_count)], y));
    let cache = GraphViewCache::build(&graph).unwrap();
    let view = GraphView::new(&graph, &cache);
    let ep = CpuExecutionProvider::for_ort_plugin().unwrap();
    let ort = OrtGraphView::new(&view);

    let unfiltered_claims = ort.query_capabilities_filtered(&ep, |_, _| true).unwrap();
    assert_eq!(unfiltered_claims.len(), 1);
    assert_eq!(
        unfiltered_claims[0].node_ids.as_slice(),
        &[signed_id, cast_id, unsigned_id]
    );
    let plugin_claims = query_plugin_capabilities(&view, &ep, &entries, &[], |_, _| true).unwrap();
    assert_eq!(plugin_claims.len(), 1);
    assert_eq!(
        plugin_claims[0].node_ids.as_slice(),
        &[cast_id, unsigned_id]
    );
    let passes_final_filter = |claim: &nxrt_ep_api::abi::SubgraphClaim| {
        claim
            .node_ids
            .iter()
            .all(|&id| node_passes_dtype_filter(graph.node(id), &graph, &entries))
    };
    assert!(!passes_final_filter(&unfiltered_claims[0]));
    assert!(passes_final_filter(&plugin_claims[0]));
    // Compile uses this same check before looking up the native factory.
    assert!(!plugin_bitshift_is_admissible(
        graph.node(signed_id),
        &graph,
        &entries
    ));
    assert!(plugin_bitshift_is_admissible(
        graph.node(unsigned_id),
        &graph,
        &entries
    ));
}

mod dtype;
mod ffi;
mod gather;
mod operands;
mod shapes;

use super::*;

#[test]
fn configured_row_gather_checks_its_table_and_indices() {
    use nxrt_ir::{Graph, Node, NodeId, dequantize_packed::Format, gguf_functions, static_shape};
    let body = gguf_functions::PackedGetRows {
        format: Format::Q8_0,
        shape: vec![2, 32],
        batch_dims: 0,
        output_dtype: DataType::Float32,
    }
    .function()
    .unwrap();
    let mut graph = Graph::new();
    let table = graph.create_named_value("table", DataType::Uint8, static_shape([68]));
    let short = graph.create_named_value("short", DataType::Uint8, static_shape([67]));
    let ids = graph.create_named_value("ids", DataType::Int64, static_shape([3]));
    let float = graph.create_named_value("float", DataType::Float32, static_shape([3]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, 32]));
    let wrong = graph.create_named_value("wrong", DataType::Float32, static_shape([2, 32]));
    let mut call = Node::new(NodeId(0), &body.name, vec![Some(table), Some(ids)], vec![y]);
    call.set_domain(&body.domain);
    call.overload.clone_from(&body.overload);
    call.set_verified_function_specialization(std::num::NonZeroU8::new(
        gguf_functions::verify_tag(&body).unwrap(),
    ));
    let check = |call: &Node, owned: &[_]| {
        super::super::verified_owned_packed_call(call, &graph, owned).unwrap()
    };
    assert!(check(&call, &[table]).is_ok());
    assert!(check(&call, &[]).is_err());
    call.set_inputs(vec![Some(short), Some(ids)]);
    assert!(check(&call, &[short]).is_err());
    call.set_inputs(vec![Some(ids), Some(table)]);
    assert!(check(&call, &[table]).is_err());
    call.set_inputs(vec![Some(table), Some(float)]);
    assert!(check(&call, &[table]).is_err());
    call.set_inputs(vec![Some(table), Some(ids)]);
    call.set_outputs(vec![Some(wrong)]);
    assert!(check(&call, &[table]).is_err());
}

#[test]
fn private_quantized_grouped_and_moe_admission_uses_positional_storage_types() {
    use nxrt_ep_cpu::kernels::{
        input_dtype_constraints_for_op, output_dtype_constraints_for_op, supported_dtypes_for_op,
    };
    use nxrt_ir::{RUNTIME_DOMAIN, quantized_grouped, routed_moe};
    for (op, dtypes, code, route) in [
        (
            routed_moe::OP,
            vec![
                DataType::Float32,
                DataType::Float32,
                DataType::Uint8,
                DataType::Float32,
                DataType::Uint8,
                DataType::Uint8,
                DataType::Float32,
                DataType::Uint8,
            ],
            2,
            None,
        ),
        (
            routed_moe::softmax_first::OP,
            vec![
                DataType::Float32,
                DataType::Float32,
                DataType::Uint8,
                DataType::Float32,
                DataType::Uint8,
                DataType::Uint8,
                DataType::Float32,
                DataType::Uint8,
            ],
            2,
            None,
        ),
        (
            quantized_grouped::OP,
            vec![
                DataType::Float32,
                DataType::Uint8,
                DataType::Int64,
                DataType::Float32,
                DataType::Uint8,
            ],
            1,
            Some(2),
        ),
        (
            quantized_grouped::PACKED_OP,
            vec![DataType::Float32, DataType::Uint8, DataType::Int32],
            1,
            Some(2),
        ),
    ] {
        let entry = KernelRegistryEntry {
            op_type: op,
            domain: RUNTIME_DOMAIN,
            since_version: 1,
            end_version: i32::MAX,
            supported_dtypes: supported_dtypes_for_op(op, RUNTIME_DOMAIN),
            input_dtype_constraints: input_dtype_constraints_for_op(op, RUNTIME_DOMAIN),
            output_dtype_constraints: output_dtype_constraints_for_op(op, RUNTIME_DOMAIN),
        };
        let (mut graph, id) = graph_with_node(op, RUNTIME_DOMAIN, &dtypes, &[DataType::Float32]);
        assert!(
            super::super::node_passes_dtype_filter(
                graph.node(id),
                &graph,
                std::slice::from_ref(&entry)
            ),
            "{op}: valid byte banks and integer routes must be admitted"
        );
        if op == routed_moe::OP {
            for slot in [3, 4, 6, 7] {
                graph.replace_input(id, slot, None);
            }
            assert!(
                super::super::node_passes_dtype_filter(
                    graph.node(id),
                    &graph,
                    std::slice::from_ref(&entry)
                ),
                "packed banks retain absent affine slots"
            );
        }
        for slot in std::iter::once(code).chain(route) {
            let mut bad = dtypes.clone();
            bad[slot] = DataType::Float32;
            let (graph, id) = graph_with_node(op, RUNTIME_DOMAIN, &bad, &[DataType::Float32]);
            assert!(
                !super::super::node_passes_dtype_filter(
                    graph.node(id),
                    &graph,
                    std::slice::from_ref(&entry)
                ),
                "{op}: slot {slot} cannot use Float32 storage"
            );
        }
    }
}

#[test]
fn ordinary_device_proposals_partition_around_indivisible_packed_hints() {
    use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, static_shape};

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, a, b, c, d] = ["x", "a", "b", "c", "d"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.add_input(x);
    graph.set_outputs(vec![c, d]);
    // Each group is convex by itself. Fusing both groups would create
    // a cycle: packed_first -> ordinary_last and ordinary_first -> packed_last.
    let packed_first = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![a]));
    let ordinary_first = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![b]));
    let packed_last =
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(a), Some(b)], vec![c]));
    let ordinary_last =
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(a), Some(b)], vec![d]));
    let packed = [packed_first, packed_last];
    let cache = GraphViewCache::build(&graph).unwrap();
    let view = GraphView::new(&graph, &cache);
    let ports = nxrt_ep_api::abi::OrtGraphView::new(&view);
    let cpu = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
    let without_retained =
        super::super::query_plugin_capabilities(&view, &cpu, &[], &[], |index, _| {
            !packed.contains(&view.node_id(index))
        })
        .unwrap();
    assert_eq!(
        without_retained[0].node_ids,
        [ordinary_first, ordinary_last]
    );
    assert!(
        !ports.source_regions_are_schedulable(
            std::iter::once(packed.as_slice()).chain(
                without_retained
                    .iter()
                    .map(|claim| claim.node_ids.as_slice())
            )
        )
    );

    let ordinary = super::super::query_remaining_plugin_capabilities(
        &view,
        &cpu,
        &[],
        &[],
        &[&packed],
        |_, _| true,
    )
    .unwrap();
    assert_eq!(
        ordinary
            .iter()
            .map(|claim| claim.node_ids.as_slice())
            .collect::<Vec<_>>(),
        [&[ordinary_first][..], &[ordinary_last][..]]
    );
    assert!(
        ports.source_regions_are_schedulable(
            std::iter::once(packed.as_slice())
                .chain(ordinary.iter().map(|claim| claim.node_ids.as_slice()))
        )
    );
}

#[test]
fn causal_conv_plugin_claims_legacy_schema_not_graph_import() {
    use nxrt_ep_cpu::CpuExecutionProvider;
    use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, static_shape};

    let mut provider = CpuExecutionProvider::for_ort_plugin().unwrap();
    provider
        .initialize(&nxrt_ep_api::EpConfig::default())
        .unwrap();
    for (domain, revision, allowed) in [
        ("", Some(27), true),
        ("ai.onnx", Some(28), true),
        ("com.microsoft", Some(1), false),
        ("", Some(29), false),
        ("ai.onnx", Some(29), false),
        ("", None, false),
        ("", Some(0), false),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(domain, if domain == "com.microsoft" { 1 } else { 29 });
        let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 2, 4]));
        let w = graph.create_named_value("w", DataType::Float32, static_shape([2, 1, 3]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2, 4]));
        let state = graph.create_named_value("state", DataType::Float32, static_shape([1, 2, 2]));
        graph.add_input(x);
        graph.add_input(w);
        graph.add_output(y);
        graph.add_output(state);
        let mut node = Node::new(
            NodeId(0),
            "CausalConvWithState",
            vec![Some(x), Some(w)],
            vec![y, state],
        );
        node.set_domain(domain);
        node.version = revision;
        let id = graph.insert_node(node);
        let cache = GraphViewCache::build(&graph).unwrap();
        let view = GraphView::new(&graph, &cache);

        let standalone =
            super::super::query_plugin_capabilities(&view, &provider, &[], &[], |_, _| true)
                .unwrap();
        if domain == "com.microsoft" {
            assert!(standalone.is_empty(), "ingress must lower contrib nodes");
        } else {
            assert_eq!(standalone[0].node_ids, [id], "{domain:?} {revision:?}");
        }
        let claims = super::super::query_plugin_capabilities(
            &view,
            &provider,
            &[],
            super::super::STANDALONE_CAUSAL_CONV,
            |_, _| {
                assert!(
                    domain == "com.microsoft" || allowed,
                    "{domain:?} {revision:?} reached plugin admission"
                );
                true
            },
        )
        .unwrap();
        assert_eq!(
            claims.len(),
            usize::from(allowed),
            "{domain:?} {revision:?}"
        );
    }
}

#[test]
fn causal_conv_plugin_shapes_decline_standalone_schema() {
    use crate::compute::ShapeInference;
    use nxrt_ir::{Node, NodeId};

    for (domain, revision, allowed) in [
        ("", 27, true),
        ("ai.onnx", 28, true),
        ("com.microsoft", 1, true),
        ("", 29, false),
        ("ai.onnx", 29, false),
    ] {
        let mut node = Node::new(NodeId(0), "CausalConvWithState", vec![], vec![]);
        node.set_domain(domain);
        node.version = Some(revision);
        let strategy = ShapeInference::for_node(
            &node,
            &[
                vec![Some(1), Some(2), Some(4)],
                vec![Some(2), Some(1), Some(3)],
            ],
            2,
        );
        assert_eq!(
            matches!(
                strategy,
                ShapeInference::NativeRegistry { .. } | ShapeInference::CausalConvWithState { .. }
            ),
            allowed,
            "{domain:?} {revision}"
        );
        if !allowed {
            assert!(matches!(strategy, ShapeInference::Declined { .. }));
        }
    }
}

#[test]
fn bitshift_plugin_admission_preserves_unsigned_partition() {
    for opset in [11, 28] {
        check_bitshift_plugin_admission(opset);
    }
}

#[test]
fn resolved_cast_like_declines_fp8_at_the_ort_claim_boundary() {
    use nxrt_ep_cpu::kernels::{input_dtype_constraints_for_op, output_dtype_constraints_for_op};
    use nxrt_ep_cpu::{CpuExecutionProvider, build_cpu_registry_with_descriptors};
    use nxrt_ir::static_shape;

    let (_, descriptors) = build_cpu_registry_with_descriptors().unwrap();
    let cast_like = descriptors
        .iter()
        .filter(|d| d.op_type == "CastLike" && d.domain.is_empty() && d.supports_raw_tensor_abi)
        .collect::<Vec<_>>();
    let [descriptor] = cast_like.as_slice() else {
        panic!("expected exactly one shipped CPU CastLike descriptor");
    };
    let entries = [KernelRegistryEntry {
        op_type: "CastLike",
        domain: "",
        since_version: i32::try_from(descriptor.since_version).unwrap(),
        end_version: i32::try_from(descriptor.end_version).unwrap_or(i32::MAX),
        supported_dtypes: descriptor.supported_dtypes,
        input_dtype_constraints: input_dtype_constraints_for_op("CastLike", ""),
        output_dtype_constraints: output_dtype_constraints_for_op("CastLike", ""),
    }];
    let provider = CpuExecutionProvider::for_ort_plugin().unwrap();
    let shapes = [static_shape([2]), static_shape([1])];
    for (opset, fp8) in [(19, DataType::Float8E4M3FN), (24, DataType::Float8E8M0)] {
        for (source, target, allowed) in [
            (DataType::Float32, DataType::Int64, true),
            (fp8, DataType::Float32, false),
            (DataType::Float32, fp8, false),
        ] {
            let dtypes = [source, target];
            let (graph, id) = graph_with_node("CastLike", "", &dtypes, &[target]);
            let node = graph.node(id);
            assert!(
                provider
                    .supports_op(node, opset, &shapes, &dtypes, &[])
                    .is_supported(),
                "unfiltered CastLike-{opset} must accept {source:?} -> {target:?}"
            );
            assert_eq!(
                super::super::node_passes_dtype_filter(node, &graph, &entries),
                allowed,
                "ORT CastLike-{opset} eligibility for {source:?} -> {target:?}"
            );
        }
    }
}

#[test]
fn standalone_only_nodes_are_excluded_before_plugin_partitioning() {
    use nxrt_ep_api::{
        Cost, DeviceBuffer, DeviceId, EpConfig, Fence, Kernel, KernelMatch, Result,
        WorkspacePlanning,
    };
    use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, Shape, TensorLayout};

    struct ClaimingEp(Option<NodeId>);

    impl ExecutionProvider for ClaimingEp {
        fn name(&self) -> &str {
            "claiming_test_ep"
        }
        fn device_type(&self) -> DeviceType {
            DeviceType::Cpu
        }
        fn device_id(&self) -> DeviceId {
            DeviceId::cpu()
        }
        fn initialize(&mut self, _: &EpConfig) -> Result<()> {
            unreachable!()
        }
        fn shutdown(&mut self) -> Result<()> {
            unreachable!()
        }
        fn supports_op(
            &self,
            _: &Node,
            _: u64,
            _: &[Shape],
            _: &[DataType],
            _: &[TensorLayout],
        ) -> KernelMatch {
            KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![],
            }
        }
        fn claim_graph(&self, _: &Graph) -> Result<Vec<NodeId>> {
            Ok(self.0.into_iter().collect())
        }
        fn get_kernel(&self, _: &Node, _: &[Vec<usize>], _: u64) -> Result<Box<dyn Kernel>> {
            unreachable!()
        }
        fn allocate(&self, _: usize, _: usize) -> Result<DeviceBuffer> {
            unreachable!()
        }
        fn deallocate(&self, _: DeviceBuffer) -> Result<()> {
            unreachable!()
        }
        fn copy(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> Result<()> {
            unreachable!()
        }
        fn copy_async(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> Result<Fence> {
            unreachable!()
        }
        fn sync(&self) -> Result<()> {
            unreachable!()
        }
    }

    for (op_type, domain, version, excluded) in [
        ("RandomUniformLike", "", Some(1), true),
        ("RandomUniformLike", "ai.onnx", Some(22), true),
        ("RandomUniformLike", "", None, true),
        ("RandomUniformLike", "test.custom", Some(22), false),
        ("CompactGroupQueryAttention", "nxrt.internal", Some(1), true),
        ("CompactGroupQueryAttention", "nxrt.internal", None, true),
        ("CompactGroupQueryAttention", "test.custom", Some(1), false),
        ("Identity", "nxrt.internal", Some(1), false),
        ("GroupQueryAttention", "com.microsoft", Some(1), false),
    ] {
        let (mut graph, selected) =
            graph_with_node(op_type, domain, &[DataType::Float32], &[DataType::Float32]);
        graph.node_mut(selected).set_version(version);
        let selected_input = graph.node(selected).inputs()[0].unwrap();
        let selected_output = graph.node(selected).outputs()[0];
        graph.add_input(selected_input);
        let output = graph.create_named_value("neighbor", DataType::Float32, Shape::default());
        let neighbor = graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![selected_output],
            vec![output],
        ));
        graph.add_output(output);
        let cache = GraphViewCache::build(&graph).unwrap();
        let view = GraphView::new(&graph, &cache);

        for graph_kernel in [false, true] {
            let ep = ClaimingEp(graph_kernel.then_some(selected));
            let baseline = query_plugin_capabilities(&view, &ep, &[], &[], |_, _| true).unwrap();
            assert_eq!(baseline.len(), 1);
            assert_eq!(baseline[0].node_ids, [selected, neighbor]);

            let mut saw_selected = false;
            let claims = query_plugin_capabilities(
                &view,
                &ep,
                &[],
                SHIPPED_ORT_EXCLUSIONS,
                |node, via_graph| {
                    if view.node(node).id() == selected {
                        assert_eq!(via_graph, graph_kernel);
                        saw_selected = true;
                    }
                    true
                },
            )
            .unwrap();
            assert_eq!(saw_selected, !excluded);
            assert_eq!(claims.len(), 1);
            if excluded {
                assert_eq!(claims[0].node_ids, [neighbor]);
            } else {
                assert_eq!(claims[0].node_ids, [selected, neighbor]);
            }
        }
    }
}

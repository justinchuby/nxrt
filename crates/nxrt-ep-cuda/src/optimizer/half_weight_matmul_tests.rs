use super::*;
use crate::kernels::half_weight_matmul::OP;

/// `x[2, 4] (f32)` times a `[3, 4]` weight initializer of `dtype`.
pub(super) fn graph_with(
    dtype: DataType,
    build: impl FnOnce(&mut Graph, ValueId, ValueId, ValueId),
) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(2), Dim::Static(4)]);
    graph.add_input(x);
    let weight = graph.create_named_value("w", dtype, vec![Dim::Static(3), Dim::Static(4)]);
    let bytes = vec![0u8; 12 * dtype.byte_size()];
    graph.set_initializer(
        weight,
        WeightRef::Inline(TensorData::from_raw(dtype, vec![3, 4], bytes).into()),
    );
    let y = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(2), Dim::Static(3)]);
    graph.add_output(y);
    build(&mut graph, x, weight, y);
    graph
}

fn cast_to_f32(graph: &mut Graph, weight: ValueId) -> ValueId {
    let wide = graph.create_value(DataType::Float32, vec![Dim::Static(3), Dim::Static(4)]);
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(weight)], vec![wide]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cast);
    wide
}

pub(super) fn matmul_of_transposed_cast(
    perm: Option<Vec<i64>>,
) -> impl FnOnce(&mut Graph, ValueId, ValueId, ValueId) {
    move |graph, x, weight, y| {
        let wide = cast_to_f32(graph, weight);
        let transposed =
            graph.create_value(DataType::Float32, vec![Dim::Static(4), Dim::Static(3)]);
        let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(wide)], vec![transposed]);
        if let Some(perm) = perm {
            transpose
                .attributes
                .insert("perm".into(), Attribute::Ints(perm));
        }
        graph.insert_node(transpose);
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(transposed)],
            vec![y],
        ));
    }
}

fn lower(graph: &mut Graph) -> Vec<String> {
    CudaHalfWeightMatMulFusion(CudaRewriteTarget::Standalone)
        .run(graph, &PassContext::new())
        .unwrap();
    let mut ops: Vec<_> = graph.nodes().values().map(|n| n.op_type.clone()).collect();
    ops.sort();
    ops
}

#[test]
fn widened_transposed_half_weight_projections_read_the_stored_weight() {
    for dtype in [DataType::BFloat16, DataType::Float16] {
        let mut graph = graph_with(dtype, matmul_of_transposed_cast(Some(vec![1, 0])));
        assert_eq!(
            lower(&mut graph),
            vec![OP.to_string()],
            "{dtype:?} MatMul form"
        );
        let node = graph.nodes().values().next().unwrap();
        assert!(StandaloneCudaRewrite::matches(node));

        let mut gemm = graph_with(dtype, |graph, x, weight, y| {
            let wide = cast_to_f32(graph, weight);
            let mut node = Node::new(NodeId(0), "Gemm", vec![Some(x), Some(wide)], vec![y]);
            node.attributes.insert("transB".into(), Attribute::Int(1));
            graph.insert_node(node);
        });
        assert_eq!(
            lower(&mut gemm),
            vec![OP.to_string()],
            "{dtype:?} Gemm form"
        );
    }
    // Default Transpose perm reverses the two axes too.
    let mut graph = graph_with(DataType::BFloat16, matmul_of_transposed_cast(None));
    assert_eq!(lower(&mut graph), vec![OP.to_string()]);
}

#[test]
fn gemm_half_weight_fuses_empty_bias_slot_but_not_a_bound_bias() {
    for has_bias in [false, true] {
        let mut graph = graph_with(DataType::Float16, |graph, x, weight, y| {
            let wide = cast_to_f32(graph, weight);
            let bias = has_bias.then(|| {
                let bias =
                    graph.create_named_value("bias", DataType::Float32, vec![Dim::Static(3)]);
                graph.add_input(bias);
                bias
            });
            let mut node = Node::new(NodeId(0), "Gemm", vec![Some(x), Some(wide), bias], vec![y]);
            node.attributes.insert("transB".into(), Attribute::Int(1));
            graph.insert_node(node);
        });
        if has_bias {
            assert_eq!(lower(&mut graph), ["Cast", "Gemm"]);
        } else {
            assert_eq!(lower(&mut graph), [OP]);
            let node = graph.nodes().values().next().unwrap();
            let [Some(_), Some(weight)] = node.inputs() else {
                panic!("expected activation and stored half weight");
            };
            assert!(graph.initializers().contains_key(weight));
        }
    }
}

fn half_mul_mat(dtype: DataType, verified: bool) -> Graph {
    graph_with(dtype, |graph, x, weight, y| {
        let spec = nxrt_ir::gguf_functions::HalfMulMat {
            weight_dtype: dtype,
            width: 3,
            depth: 4,
            activation_dtype: DataType::Float32,
            output_dtype: DataType::Float32,
        };
        let function = spec.function().unwrap();
        let mut node = Node::new(
            NodeId(0),
            nxrt_ir::gguf_functions::PACKED_MUL_MAT,
            vec![Some(x), Some(weight)],
            vec![y],
        );
        node.set_domain(nxrt_ir::gguf_functions::DOMAIN);
        node.overload = function.overload.clone();
        if verified {
            let tag = nxrt_ir::gguf_functions::verify_tag(&function).unwrap();
            node.set_verified_function_specialization(std::num::NonZeroU8::new(tag));
        }
        graph.insert_node(node);
    })
}

#[test]
fn verified_half_mul_mat_reads_the_stored_weight() {
    for dtype in [DataType::BFloat16, DataType::Float16] {
        let mut graph = half_mul_mat(dtype, true);
        assert_eq!(lower(&mut graph), vec![OP.to_string()], "{dtype:?}");
    }
    // Without a verified function specialization its body is unknown.
    let mut unverified = half_mul_mat(DataType::BFloat16, false);
    assert_eq!(lower(&mut unverified), vec!["MulMat".to_string()]);
}

#[test]
fn other_projections_are_left_unchanged() {
    // Float32 weights already run on cuBLAS without a per-step widen.
    let mut f32_weight = graph_with(
        DataType::Float32,
        matmul_of_transposed_cast(Some(vec![1, 0])),
    );
    assert_eq!(lower(&mut f32_weight), ["Cast", "MatMul", "Transpose"]);
    // A non-swapping permutation is not `X · Wᵀ`.
    let mut identity_perm = graph_with(
        DataType::BFloat16,
        matmul_of_transposed_cast(Some(vec![0, 1])),
    );
    assert_eq!(lower(&mut identity_perm), ["Cast", "MatMul", "Transpose"]);
    // A scaled Gemm is not a plain projection.
    let mut scaled = graph_with(DataType::BFloat16, |graph, x, weight, y| {
        let wide = cast_to_f32(graph, weight);
        let mut node = Node::new(NodeId(0), "Gemm", vec![Some(x), Some(wide)], vec![y]);
        node.attributes.insert("transB".into(), Attribute::Int(1));
        node.attributes
            .insert("alpha".into(), Attribute::Float(0.5));
        graph.insert_node(node);
    });
    assert_eq!(lower(&mut scaled), ["Cast", "Gemm"]);
}

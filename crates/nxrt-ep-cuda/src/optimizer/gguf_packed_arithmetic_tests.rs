use super::*;
use nxrt_ir::dequantize_packed::Format;
use nxrt_ir::packed_arithmetic::{ActivationArithmetic, ArithmeticPreference};

/// `x[1, 256]` times a verified packed `pkg.gguf::MulMat` over `format`.
pub(super) fn packed_mul_mat(format: Format) -> (Graph, NodeId) {
    let (width, bytes) = format.block();
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value(
        "x",
        DataType::Float32,
        vec![Dim::Static(1), Dim::Static(width)],
    );
    graph.add_input(x);
    let weight = graph.create_named_value("w", DataType::Uint8, vec![Dim::Static(2 * bytes)]);
    graph.set_initializer(
        weight,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Uint8, vec![2 * bytes], vec![0; 2 * bytes]).into(),
        ),
    );
    let y = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(1), Dim::Static(2)]);
    graph.add_output(y);
    let function = nxrt_ir::gguf_functions::packed_mul_mat(format, 2, width as i64).unwrap();
    let mut node = Node::new(
        NodeId(0),
        nxrt_ir::gguf_functions::PACKED_MUL_MAT,
        vec![Some(x), Some(weight)],
        vec![y],
    );
    node.set_domain(nxrt_ir::gguf_functions::DOMAIN);
    node.overload = function.overload.clone();
    let tag = nxrt_ir::gguf_functions::verify_tag(&function).unwrap();
    node.set_verified_function_specialization(std::num::NonZeroU8::new(tag));
    let id = graph.insert_node(node);
    (graph, id)
}

#[test]
fn model_metadata_lowers_verified_packed_projections_with_its_arithmetic() {
    for (format, expected) in [
        (Format::Q4K, ActivationArithmetic::Q8K),
        (Format::Q8_0, ActivationArithmetic::Q8_0),
    ] {
        let (mut graph, id) = packed_mul_mat(format);
        ArithmeticPreference::Q8.stamp_model_metadata(&mut graph);
        CudaGgufPackedArithmetic
            .run(&mut graph, &PassContext::new())
            .unwrap();
        let node = graph.node(id);
        assert_eq!(node.op_type, "BlockQuantizedMatMul", "{format:?}");
        assert_eq!(node.domain(), nxrt_ir::RUNTIME_DOMAIN);
        assert_eq!(ActivationArithmetic::from_node(node).unwrap(), expected);
        assert!(crate::kernels::block_quantized_matmul::unsupported_reason(node).is_none());
    }
}

/// A verified Q4_K `pkg.gguf::MulMatId` over a rank-2 activation.
fn packed_routed(skip_minus_one: bool) -> (Graph, NodeId) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value(
        "x",
        DataType::Float32,
        vec![Dim::Static(1), Dim::Static(256)],
    );
    let ids =
        graph.create_named_value("ids", DataType::Int64, vec![Dim::Static(1), Dim::Static(1)]);
    graph.add_input(x);
    graph.add_input(ids);
    let bytes = 2 * 2 * 144;
    let weight = graph.create_named_value("w", DataType::Uint8, vec![Dim::Static(bytes)]);
    graph.set_initializer(
        weight,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Uint8, vec![bytes], vec![0; bytes]).into(),
        ),
    );
    let y = graph.create_named_value(
        "y",
        DataType::Float32,
        vec![Dim::Static(1), Dim::Static(1), Dim::Static(2)],
    );
    graph.add_output(y);
    let function = nxrt_ir::gguf_functions::PackedRouted {
        gate: Format::Q4K,
        up: None,
        shape: [2, 2, 256],
        skip_minus_one,
    }
    .function()
    .unwrap();
    let mut node = Node::new(
        NodeId(0),
        &function.name,
        vec![Some(x), Some(weight), Some(ids)],
        vec![y],
    );
    node.set_domain(&function.domain);
    node.overload = function.overload.clone();
    let tag = nxrt_ir::gguf_functions::verify_tag(&function).unwrap();
    node.set_verified_function_specialization(std::num::NonZeroU8::new(tag));
    let id = graph.insert_node(node);
    (graph, id)
}

#[test]
fn declined_grouped_calls_stay_legalizable() {
    for (skip_minus_one, expected) in [
        (false, nxrt_ir::quantized_grouped::PACKED_OP),
        // CUDA declines skipped routes; keep the call for legalization.
        (true, "MulMatId"),
    ] {
        let (mut graph, id) = packed_routed(skip_minus_one);
        ArithmeticPreference::Q8.stamp_model_metadata(&mut graph);
        CudaGgufPackedArithmetic
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.node(id).op_type, expected, "skip={skip_minus_one}");
    }
}

#[test]
fn float32_models_keep_the_verified_call() {
    for preference in [None, Some(ArithmeticPreference::FLOAT32)] {
        let (mut graph, id) = packed_mul_mat(Format::Q4K);
        if let Some(preference) = preference {
            preference.stamp_model_metadata(&mut graph);
        }
        CudaGgufPackedArithmetic
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(
            graph.node(id).op_type,
            nxrt_ir::gguf_functions::PACKED_MUL_MAT
        );
    }
}

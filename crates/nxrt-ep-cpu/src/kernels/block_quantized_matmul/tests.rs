use super::super::weight_cache::{
    DEFAULT_DENSE_WEIGHT_CACHE_BYTES, parse_dense_weight_cache_bytes,
};
use super::*;
use crate::CpuExecutionProvider;
use crate::kernels::testutil::PreparedTestKernel;
use crate::kernels::testutil::{InitialWorkspaceForTest, Owned};
use nxrt_ep_api::ExecutionProvider;
use nxrt_ir::{Attribute, Graph, NodeId, static_shape};
use nxrt_loader::Model;

fn model_node(
    format: &str,
    a_shape: &[usize],
    b_shape: &[usize],
    output_shape: &[usize],
    k: usize,
    n: usize,
    with_bias: bool,
) -> (Graph, NodeId) {
    let mut graph = Graph::new();
    graph.set_opset_import(DOMAIN, 1);
    let a = graph.create_named_value(
        "A",
        DataType::Float32,
        static_shape(a_shape.iter().copied()),
    );
    graph.add_input(a);
    let packed_b = graph.create_named_value(
        "packed_B",
        DataType::Uint8,
        static_shape(b_shape.iter().copied()),
    );
    graph.add_input(packed_b);
    let mut inputs = vec![Some(a), Some(packed_b)];
    if with_bias {
        let bias = graph.create_named_value("bias", DataType::Float32, static_shape([n]));
        graph.add_input(bias);
        inputs.push(Some(bias));
    }
    let output = graph.create_named_value(
        "Y",
        DataType::Float32,
        static_shape(output_shape.iter().copied()),
    );
    let mut node = Node::new(NodeId(0), OP, inputs, vec![output]);
    node.set_domain(DOMAIN);
    node.attributes.insert("K".into(), Attribute::Int(k as i64));
    node.attributes.insert("N".into(), Attribute::Int(n as i64));
    node.attributes.insert(
        "format".into(),
        Attribute::String(format.as_bytes().to_vec()),
    );
    node.attributes
        .insert("block_layout_version".into(), Attribute::Int(1));
    let node = graph.insert_node(node);
    graph.add_output(output);
    (graph, node)
}

fn compute_values(tensor: &Owned, dtype: DataType) -> Vec<f32> {
    match dtype {
        DataType::Float32 => tensor.to_f32(),
        DataType::Float16 => tensor.to_f16_as_f32(),
        DataType::BFloat16 => tensor.to_bf16_as_f32(),
        _ => panic!("test requires a supported compute storage dtype, got {dtype:?}"),
    }
}

fn kernel(graph: &Graph, node: NodeId) -> Box<dyn Kernel> {
    let model = Model::new(graph);
    CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .expect("CPU EP must register BlockQuantizedMatMul")
}

fn packed_smoke_matrix(format: BlockFormat, n: usize) -> (usize, Vec<u8>) {
    let k = format.qk();
    let block_bytes = format.block_bytes();
    let mut packed = vec![0u8; n * block_bytes];
    for output in 0..n {
        let block = &mut packed[output * block_bytes..][..block_bytes];
        match format {
            BlockFormat::Mxfp4 => {
                block[0] = 127;
                for (index, byte) in block[1..].iter_mut().enumerate() {
                    *byte = ((index as u8) & 0x0f) | (((15 - index as u8) & 0x0f) << 4);
                }
            }
            BlockFormat::Iq1M => {}
            _ => block[..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes()),
        }
    }
    (k, packed)
}

mod formats;
mod identity;
mod projection;
mod retention;

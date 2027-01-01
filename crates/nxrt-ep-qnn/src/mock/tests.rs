use super::*;
use crate::config::{GpuPrecision, HtpPerformanceMode};
use crate::kernel::QnnCompiledGraphKernel;
use crate::partition::{compile_partition, partition_graph};
use crate::provider::QnnExecutionProvider;
use crate::rpcmem::RegisteredQnnMem;
use crate::shared_context::{QnnSharedContext, QuantEncoding};
use nxrt_ep_api::ExecutionProvider;
use nxrt_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};

fn add_val(g: &mut Graph, name: &str, dt: DataType, dims: &[usize]) -> ValueId {
    g.create_named_value(name, dt, static_shape(dims.iter().copied()))
}

fn add_op(
    g: &mut Graph,
    op_type: &str,
    inputs: Vec<Option<ValueId>>,
    outputs: Vec<Option<ValueId>>,
) -> NodeId {
    let outs: Vec<ValueId> = outputs.into_iter().flatten().collect();
    g.insert_node(Node::new(NodeId(0), op_type, inputs, outs))
}

fn set_inline_init(g: &mut Graph, vid: ValueId, dt: DataType, dims: Vec<usize>, bytes: Vec<u8>) {
    g.set_initializer(
        vid,
        WeightRef::Inline(Arc::new(TensorData::from_raw(dt, dims, bytes))),
    );
}

fn add_f32_initializer(g: &mut Graph, name: &str, dims: &[usize], vals: &[f32]) -> ValueId {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let vid = add_val(g, name, DataType::Float32, dims);
    set_inline_init(g, vid, DataType::Float32, dims.to_vec(), bytes);
    vid
}

fn build_linear_graph(m: usize, k: usize, n: usize, w_vals: &[f32], b_vals: &[f32]) -> Graph {
    let mut g = Graph::new();
    g.ensure_opset_import("", 21);
    let x = add_val(&mut g, "x", DataType::Float32, &[1, m, k]);
    let w = add_f32_initializer(&mut g, "weight", &[k, n], w_vals);
    let b = add_f32_initializer(&mut g, "bias", &[n], b_vals);
    let mm = add_val(&mut g, "mm", DataType::Float32, &[1, m, n]);
    let y = add_val(&mut g, "y", DataType::Float32, &[1, m, n]);
    add_op(&mut g, "MatMul", vec![Some(x), Some(w)], vec![Some(mm)]);
    add_op(&mut g, "Add", vec![Some(mm), Some(b)], vec![Some(y)]);
    g.set_inputs(vec![x]);
    g.set_outputs(vec![y]);
    g
}

fn check_htp_binary(
    op: &str,
    kernel: QnnCompiledGraphKernel,
    check_codes: impl FnOnce(&QnnCompiledGraphKernel),
) {
    let owner = Arc::downgrade(kernel.shared_context());
    let runtime = Arc::downgrade(kernel.shared_context().runtime());
    let binary = kernel.shared_context().serialize_binary().unwrap();
    let name = kernel.graph_name().to_owned();
    let inputs = kernel.input_specs().to_vec();
    let outputs = kernel.output_specs().to_vec();
    drop(kernel);
    assert!(owner.upgrade().is_none(), "{op}");
    assert!(runtime.upgrade().is_none(), "{op}");
    let (rt, telemetry) = mock_runtime(QnnConfig::htp(), false, false, false);
    let (gpu, rejected) = mock_runtime(QnnConfig::gpu(), false, false, false);
    assert!(QnnSharedContext::from_binary(gpu, &binary).is_err());
    assert_eq!(rejected.lock().unwrap().contexts_from_binary, 0);
    assert!(QnnSharedContext::from_binary(Arc::clone(&rt), &binary[..binary.len() - 1]).is_err());
    let restored = QnnSharedContext::from_binary(rt, &binary).unwrap();
    drop(binary);
    let cached = QnnCompiledGraphKernel::new(restored, name, inputs, outputs).unwrap();
    check_codes(&cached);
    let trace = telemetry.lock().unwrap();
    assert_eq!(trace.contexts_from_binary, 1, "{op}");
    assert!(trace.ops_added.is_empty(), "{op}");
    assert_eq!(trace.graphs_finalized, 0, "{op}");
    assert_eq!(trace.graphs_executed, 1, "{op}");
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

mod audio;
mod classifier;
mod configuration;
mod constants;
mod encoding;
mod features;
mod maps;
mod membership;
mod placement;
mod probability;
mod quantization;
mod trees;

//! Build a context-only graph from public tensor boundaries and a binary.
//! No tensor descriptors or live graph handles from the compiler are reused.

use nxrt_ep_api::EpContext;
use nxrt_ir::{Attribute, Graph, Node, NodeId};

pub fn wrapper(graph: &Graph, partition: &str, ctx: &EpContext<'_>) -> Graph {
    let mut result = Graph::new();
    result.set_opset_import("", 21);
    result.set_opset_import(nxrt_ir::EP_CONTEXT_DOMAIN, 1);
    let mut port = |&id| {
        let v = graph.value(id);
        result.create_named_value(v.name.clone().unwrap(), v.dtype(), v.shape().to_vec())
    };
    let inputs: Vec<_> = graph.inputs().iter().map(&mut port).collect();
    let outputs: Vec<_> = graph.outputs().iter().map(&mut port).collect();
    let mut node = Node::new(
        NodeId(0),
        nxrt_ir::EP_CONTEXT_OP,
        inputs.iter().copied().map(Some).collect(),
        outputs.clone(),
    );
    node.set_domain(nxrt_ir::EP_CONTEXT_DOMAIN);
    for (key, value) in [
        ("source", b"QNN".as_slice()),
        ("partition_name", partition.as_bytes()),
        ("ep_sdk_version", ctx.ep_version.as_bytes()),
        ("hardware_architecture", ctx.device_fingerprint.as_bytes()),
        ("ep_cache_context", ctx.data.as_ref()),
    ] {
        node.attributes
            .insert(key.into(), Attribute::String(value.to_vec()));
    }
    result.insert_node(node);
    result.set_inputs(inputs);
    result.set_outputs(outputs);
    result
}

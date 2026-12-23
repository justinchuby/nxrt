//! Exercise the native CPU admission gate at each authored revision. A CPU
//! session converts to the provider's own opset before claiming, so a session
//! cannot observe how the provider treats an older revision.
use nxrt_ir::Graph;

/// The first decline reason the CPU provider gives a node of `graph` at its
/// authored opset, or `None` when it claims every node.
pub fn first_decline(graph: &Graph) -> Option<String> {
    let cpu = nxrt_ep_cpu::CpuExecutionProvider::new().unwrap();
    graph.nodes().values().find_map(|node| {
        let opset = graph.effective_opset(node).expect("declared opset import");
        nxrt_ep_api::capability::node_capability_at_opset(graph, node, opset, &cpu)
            .reason()
            .map(str::to_owned)
    })
}

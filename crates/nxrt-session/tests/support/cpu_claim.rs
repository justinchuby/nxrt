//! CPU sessions convert before dispatch. Check the current-only Native
//! boundary and use the versioned ORT registry for source schema probes.
use nxrt_ir::Graph;

/// Return the first source-revision decline from the external CPU bridge.
pub fn first_decline(graph: &Graph) -> Option<String> {
    let native = nxrt_ep_cpu::CpuExecutionProvider::new().unwrap();
    let bridge = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
    graph.nodes().values().find_map(|node| {
        let opset = graph.effective_opset(node).expect("declared opset import");
        if node.is_default_domain() && opset != nxrt_ir::TARGET_ONNX_OPSET {
            let claim =
                nxrt_ep_api::capability::node_capability_at_opset(graph, node, opset, &native);
            assert!(
                !claim.is_supported(),
                "Native must require graph conversion"
            );
        }
        nxrt_ep_api::capability::node_capability_at_opset(graph, node, opset, &bridge)
            .reason()
            .map(str::to_owned)
    })
}

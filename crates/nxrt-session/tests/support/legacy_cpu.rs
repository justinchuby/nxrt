//! Direct CPU kernel reference for testing Microsoft ingress lowering.
#[allow(
    clippy::result_large_err,
    reason = "ChildCompiler uses the executor error type"
)]
pub fn build(
    bytes: &[u8],
    cpu: nxrt_ep_cpu::CpuExecutionProvider,
) -> nxrt_executor::selected::Executor {
    use nxrt_executor::selected::{
        BuildEnvironment, ChildCompiler, Executor, SelectedBuildOptions,
    };
    let mut graph = nxrt_loader::load_model_bytes(bytes, &Default::default()).unwrap();
    nxrt_executor::selected::prepare_execution(&mut graph).unwrap();
    Executor::build_selected(
        graph,
        Default::default(),
        std::sync::Arc::new(cpu),
        BuildEnvironment {
            load_limits: Default::default(),
            node_state_scope: None,
            fallback_ep: None,
            execution_resources: None,
            model_path: None,
            shared_weights: None,
        },
        SelectedBuildOptions {
            preallocated_outputs: false,
            pass_context: nxrt_ir::graph_rewrite::PassContext::new().with_required_only(),
            require_cuda: false,
            log_growing_symbols: false,
            ordered_probe: false,
            preserve_single_opset: true,
            child_compiler: ChildCompiler::new(|_| unreachable!("flat reference graph")),
            default_host_provider: None,
        },
        nxrt_executor::selected::RegionAdmission::Assigned,
    )
    .unwrap()
}

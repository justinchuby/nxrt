//! Direct CPU kernel reference for testing Microsoft ingress lowering.
pub fn build(
    bytes: &[u8],
    cpu: nxrt_ep_cpu::CpuExecutionProvider,
) -> nxrt_executor::selected::Executor {
    use nxrt_executor::selected::{
        BuildEnvironment, Executor, RegionAdmission, RegionBoundary, SelectedBuildOptions,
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
            pass_context: nxrt_ir::graph_rewrite::PassContext::new().with_required_only(),
            log_growing_symbols: false,
            preserve_single_opset: true,
            default_host_provider: None,
        },
        RegionBoundary::KernelOwned {
            admission: RegionAdmission::Direct,
            ordered_probe: false,
            child_compiler: &|| unreachable!("flat reference graph"),
        },
    )
    .unwrap()
}

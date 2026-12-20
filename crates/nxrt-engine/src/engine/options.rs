//! Resolve Native placement before opening a graph or allocating a worker.
use nxrt_runtime_config::{
    CudaDevice, EpSelection,
    provider::{ResolvedEp, resolve_execution_provider, resolve_execution_provider_entry},
    runtime_config,
};

#[derive(Clone, Debug)]
pub(crate) struct LoadOptions {
    pub(crate) onnx_load_limits: nxrt_loader::OnnxLoadLimits,
    pub(crate) execution_providers: Vec<ResolvedEp>,
    pub(crate) session_config_entries: Vec<(String, String)>,
}

fn default_cuda_device() -> i32 {
    match &runtime_config().cuda_device {
        CudaDevice::Id(id) => *id,
        CudaDevice::Invalid(value) => {
            tracing::warn!(%value,"Invalid NXRT_CUDA_DEVICE, using device 0");
            0
        }
    }
}

impl LoadOptions {
    pub(crate) fn with_execution_provider(selection: EpSelection) -> Self {
        Self::from_providers(vec![resolve_execution_provider(
            &selection,
            default_cuda_device,
        )])
    }
    fn from_providers(execution_providers: Vec<ResolvedEp>) -> Self {
        Self {
            onnx_load_limits: Default::default(),
            execution_providers,
            session_config_entries: runtime_config().session_config_entries.clone(),
        }
    }
}
impl Default for LoadOptions {
    fn default() -> Self {
        let config = runtime_config();
        if !config.execution_providers.is_empty() {
            return Self::from_providers(
                config
                    .execution_providers
                    .iter()
                    .map(|entry| resolve_execution_provider_entry(entry, default_cuda_device))
                    .collect(),
            );
        }
        #[cfg(target_os = "macos")]
        if config
            .metal_ep_lib
            .as_ref()
            .is_some_and(|path| path.is_file())
        {
            return Self::with_execution_provider(EpSelection::new("metal"));
        }
        Self::with_execution_provider(EpSelection::new("cpu"))
    }
}

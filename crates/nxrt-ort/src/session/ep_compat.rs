//! Reference provider availability depends on the compiled adapter and installed libraries.
pub use nxrt_runtime_config::provider::{
    EpCapabilities, HardwareKind, NativePluginBridge, ResolvedEp, capability,
};
pub(crate) use nxrt_runtime_config::provider::{
    ProviderBinding as AppendStrategy, known_execution_provider_values, qnn_plugin_library_name,
};
use nxrt_runtime_config::{EpSelection, runtime_config};

#[must_use]
pub fn resolve_execution_provider(selection: &EpSelection) -> ResolvedEp {
    nxrt_runtime_config::provider::resolve_execution_provider(
        selection,
        super::cuda_device_id_from_env,
    )
}

/// Offer providers this build can actually load.
#[must_use]
pub fn selectable_execution_providers() -> Vec<&'static str> {
    let mut names = vec!["cpu"];
    if cfg!(feature = "cuda") {
        names.push("cuda");
    }
    if cfg!(target_os = "macos")
        && runtime_config()
            .metal_ep_lib
            .as_ref()
            .is_some_and(|library| library.is_file())
    {
        names.push("metal");
    }
    if std::path::Path::new(qnn_plugin_library_name()).is_file() {
        names.push("qnn");
    }
    names
}

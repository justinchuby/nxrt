//! Shared provider descriptors. Resolution does no hardware probing, loading or execution.
use std::collections::BTreeSet;
use std::path::PathBuf;

use crate::{EpSelection, ExecutionProviderEntry, PluginSpec, runtime_config};

/// Broad class of hardware an execution provider targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareKind {
    Cpu,
    Gpu,
    Npu,
    Other,
}

/// Capability-flag vocabulary. These `&str` constants are the *only* stable
/// identifiers the runtime core uses to reason about EP behavior, so
/// decode/allocation code never branches on an EP name.
pub mod capability {
    /// EP honors ORT's pre-bound fixed-capacity `present.*` output contract
    /// that the SharedBuffer O(1)/token decode path needs.
    pub const FIXED_CAPACITY_PRESENT_BINDING: &str = "fixed_capacity_present_binding";
    /// EP supports ORT graph capture/replay.
    pub const GRAPH_CAPTURE: &str = "graph_capture";
    /// EP owns device memory usable for device-resident KV.
    pub const DEVICE_KV: &str = "device_kv";
    /// EP exposes device-resident logits + a device allocator for on-device
    /// argmax/sampling.
    pub const DEVICE_SAMPLING: &str = "device_sampling";
    /// EP permits several threads to call `Run`/`RunWithBinding` on one session
    /// at the same time.
    ///
    /// ORT's session-level contract allows concurrent `Run`, but that only
    /// holds when every provider underneath it does too — a provider that keeps
    /// one mutable per-session context (a QNN HTP context, a plugin EP with a
    /// single command queue) turns a second concurrent run into corruption
    /// rather than contention. So this is declared per EP, and
    /// `Session::supports_concurrent_run` is the conjunction over the
    /// providers a session actually resolved to. Absence means "not known to be
    /// safe", which is the answer that fails closed.
    pub const CONCURRENT_RUN: &str = "concurrent_run";
}

/// Capabilities the runtime core reasons about, resolved once per EP.
#[derive(Debug, Clone)]
pub struct EpCapabilities {
    pub name: String,
    pub hardware: HardwareKind,
    pub device_id: Option<i32>,
    pub vendor: Option<String>,
    flags: BTreeSet<String>,
}

impl EpCapabilities {
    fn new(
        name: impl Into<String>,
        hardware: HardwareKind,
        device_id: Option<i32>,
        vendor: Option<String>,
        flags: &[&str],
    ) -> Self {
        Self {
            name: name.into(),
            hardware,
            device_id,
            vendor,
            flags: flags.iter().map(|flag| (*flag).to_string()).collect(),
        }
    }

    /// Whether this EP advertises the given capability flag.
    #[must_use]
    pub fn has(&self, flag: &str) -> bool {
        self.flags.contains(flag)
    }

    /// Whether this EP targets a GPU.
    #[must_use]
    pub fn is_gpu(&self) -> bool {
        self.hardware == HardwareKind::Gpu
    }

    /// Whether this EP is the host (CPU) provider.
    #[must_use]
    pub fn is_host(&self) -> bool {
        self.hardware == HardwareKind::Cpu
    }

    /// Device id this EP is bound to, if any.
    #[must_use]
    pub fn device_id(&self) -> Option<i32> {
        self.device_id
    }

    /// Whether this EP reports an NVIDIA vendor (case-insensitive).
    #[must_use]
    pub fn is_nvidia(&self) -> bool {
        self.vendor
            .as_deref()
            .is_some_and(|vendor| vendor.to_ascii_lowercase().contains("nvidia"))
    }

    /// The default host (CPU) capabilities.
    #[must_use]
    pub fn host() -> Self {
        Self::new(
            "cpu",
            HardwareKind::Cpu,
            None,
            None,
            &[
                capability::FIXED_CAPACITY_PRESENT_BINDING,
                capability::CONCURRENT_RUN,
            ],
        )
    }
}

/// Configuration for binding a provider. Each executor checks build and device availability.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderBinding {
    /// CPU / no-op (the host provider is implicit in ORT).
    HostDefault,
    /// Permanent built-in CUDA EP appended via the typed CUDA V2 API.
    CudaTyped { device_id: i32 },
    /// Self-registering plugin EP: register the library, match an
    /// EP-reported device name, and append via V2 (Metal today).
    PluginLibrary {
        lib: PathBuf,
        registration_name: String,
        options: Vec<(String, String)>,
        device: Option<String>,
    },
    /// ORT built-in appended by name (WebGPU/CoreML transitional).
    NamedGeneric {
        ort_name: String,
        provider_name: String,
    },
    /// A requested provider name that this compatibility table does not know.
    UnsupportedName { name: String },
    /// A provider entry that could not be resolved because its configuration is
    /// incomplete or contradictory.
    InvalidConfiguration { message: String },
}

/// An [`EpSelection`] resolved into capabilities plus an append strategy.
#[derive(Debug, Clone)]
pub struct ResolvedEp {
    pub selection: EpSelection,
    pub caps: EpCapabilities,
    strategy: ProviderBinding,
    /// Whether this EP's provider-specific graph-capture env flag is enabled.
    pub graph_capture_env: bool,
    /// TRANSITIONAL: whether WebGPU session-config entries apply to this EP.
    pub transitional_webgpu: bool,
}

impl ResolvedEp {
    /// Inspect the selected binding without changing its registration details.
    #[must_use]
    pub fn binding(&self) -> &ProviderBinding {
        &self.strategy
    }

    pub fn same_configuration_as(&self, other: &Self) -> bool {
        self.selection == other.selection && self.strategy == other.strategy
    }

    /// A strict provider must NOT silently fall back to CPU on load failure.
    /// Explicit CUDA and self-registering plugin EPs are strict.
    #[must_use]
    pub fn is_strict(&self) -> bool {
        matches!(
            self.strategy,
            ProviderBinding::CudaTyped { .. } | ProviderBinding::PluginLibrary { .. }
        )
    }

    pub fn is_unsupported_name(&self) -> bool {
        matches!(
            self.strategy,
            ProviderBinding::UnsupportedName { .. } | ProviderBinding::InvalidConfiguration { .. }
        )
    }

    /// Native-runtime plugin bridge metadata, when this EP is backed by an
    /// ORT plugin library. This keeps provider-name knowledge inside
    /// the shared provider table while allowing the native backend to load the same plugin.
    #[must_use]
    pub fn native_plugin_bridge(&self) -> Option<NativePluginBridge> {
        match &self.strategy {
            ProviderBinding::PluginLibrary {
                lib,
                registration_name,
                options,
                ..
            } => Some(NativePluginBridge {
                lib: lib.clone(),
                registration_name: registration_name.clone(),
                provider_name: self.caps.name.clone(),
                options: options.clone(),
            }),
            _ => None,
        }
    }
}

/// Metadata needed by the native runtime to load a plugin EP through the
/// ORT C ABI without duplicating provider-name logic outside the provider table.
#[derive(Debug, Clone)]
pub struct NativePluginBridge {
    pub lib: PathBuf,
    pub registration_name: String,
    pub provider_name: String,
    pub options: Vec<(String, String)>,
}

#[must_use]
pub fn known_execution_provider_values() -> &'static str {
    "cpu, cuda, webgpu (aliases: web-gpu, web_gpu), coreml (aliases: core-ml, core_ml), metal, qnn (aliases: qnn-htp, qnn_htp), plugin:<library>|name=<registration>|device=<CPU|GPU|NPU>|opt.<key>=<value>"
}

/// Resolve an [`EpSelection`] into capabilities and an append strategy.
///
/// This is the single compatibility table mapping EP *names* to behavior.
#[must_use]
pub fn resolve_execution_provider(
    selection: &EpSelection,
    default_cuda_device: impl FnOnce() -> i32,
) -> ResolvedEp {
    use capability::{
        CONCURRENT_RUN, DEVICE_KV, DEVICE_SAMPLING, FIXED_CAPACITY_PRESENT_BINDING, GRAPH_CAPTURE,
    };

    if selection.is_host_default() {
        return ResolvedEp {
            selection: selection.clone(),
            caps: EpCapabilities::host(),
            strategy: ProviderBinding::HostDefault,
            graph_capture_env: false,
            transitional_webgpu: false,
        };
    }

    match selection.name.as_str() {
        // Permanent built-in.
        "cuda" => {
            let device_id = selection
                .options
                .get("device_id")
                .and_then(|value| value.parse::<i32>().ok())
                .unwrap_or_else(default_cuda_device);
            let caps = EpCapabilities::new(
                "cuda",
                HardwareKind::Gpu,
                Some(device_id),
                Some("NVIDIA".to_string()),
                &[
                    FIXED_CAPACITY_PRESENT_BINDING,
                    GRAPH_CAPTURE,
                    DEVICE_KV,
                    DEVICE_SAMPLING,
                    CONCURRENT_RUN,
                ],
            );
            let strategy = ProviderBinding::CudaTyped { device_id };
            ResolvedEp {
                selection: selection.clone(),
                caps,
                strategy,
                graph_capture_env: runtime_config().cuda_graph.unwrap_or(false),
                transitional_webgpu: false,
            }
        }
        // TRANSITIONAL: WebGPU is an ORT built-in appended by name today; it
        // will become a self-registering plugin EP. Separator aliases are
        // accepted here (the single EP-name table) rather than in the generic
        // config parser.
        "webgpu" | "web-gpu" | "web_gpu" => ResolvedEp {
            selection: selection.clone(),
            caps: EpCapabilities::new(
                "webgpu",
                HardwareKind::Gpu,
                None,
                None,
                &[FIXED_CAPACITY_PRESENT_BINDING, GRAPH_CAPTURE, DEVICE_KV],
            ),
            strategy: ProviderBinding::NamedGeneric {
                ort_name: "WebGPU".to_string(),
                provider_name: "WebGpuExecutionProvider".to_string(),
            },
            graph_capture_env: runtime_config().webgpu_graph_capture,
            transitional_webgpu: true,
        },
        // TRANSITIONAL: CoreML is an ORT built-in appended by name today.
        "coreml" | "core-ml" | "core_ml" => ResolvedEp {
            selection: selection.clone(),
            caps: EpCapabilities::new("coreml", HardwareKind::Npu, None, None, &[]),
            strategy: ProviderBinding::NamedGeneric {
                ort_name: "CoreML".to_string(),
                provider_name: "CoreMLExecutionProvider".to_string(),
            },
            graph_capture_env: false,
            transitional_webgpu: false,
        },
        // NXRT_METAL_EP_LIB selects the MLX plugin. The registration name is
        // independent of the platform-specific shared library filename.
        // The MLX plugin implements the fixed-capacity
        // in-place-write GQA contract, so Metal carries
        // FIXED_CAPACITY_PRESENT_BINDING (preserving today's SharedBuffer
        // decode path) but no other device capabilities by default.
        "metal" => ResolvedEp {
            selection: selection.clone(),
            caps: EpCapabilities::new(
                "metal",
                HardwareKind::Gpu,
                None,
                None,
                &[FIXED_CAPACITY_PRESENT_BINDING],
            ),
            strategy: ProviderBinding::PluginLibrary {
                lib: runtime_config().metal_ep_lib.clone().unwrap_or_default(),
                registration_name: "onnxruntime_mlx_ep".to_string(),
                options: selection
                    .options
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect(),
                device: None,
            },
            graph_capture_env: false,
            transitional_webgpu: false,
        },
        // Qualcomm QNN ships as a self-registering ORT plugin EP. Keep the
        // runtime capabilities conservative until HTP fixed-shape KV and
        // device-resident buffers are proven on hardware.
        "qnn" | "qnn-htp" | "qnn_htp" => ResolvedEp {
            selection: selection.clone(),
            caps: EpCapabilities::new(
                "qnn",
                HardwareKind::Npu,
                None,
                Some("Qualcomm".to_string()),
                &[],
            ),
            strategy: ProviderBinding::PluginLibrary {
                lib: PathBuf::from(qnn_plugin_library_name()),
                registration_name: "onnxruntime_qnn_ep".to_string(),
                options: qnn_provider_options(selection),
                device: Some("NPU".to_string()),
            },
            graph_capture_env: false,
            transitional_webgpu: false,
        },
        other => ResolvedEp {
            selection: selection.clone(),
            caps: EpCapabilities::new(selection.name.clone(), HardwareKind::Other, None, None, &[]),
            strategy: ProviderBinding::UnsupportedName {
                name: other.to_string(),
            },
            graph_capture_env: false,
            transitional_webgpu: false,
        },
    }
}

pub fn qnn_plugin_library_name() -> &'static str {
    if cfg!(windows) {
        "onnxruntime_providers_qnn.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime_providers_qnn.dylib"
    } else {
        "libonnxruntime_providers_qnn.so"
    }
}

fn qnn_htp_backend_library_name() -> &'static str {
    if cfg!(windows) {
        "QnnHtp.dll"
    } else if cfg!(target_os = "macos") {
        "libQnnHtp.dylib"
    } else {
        "libQnnHtp.so"
    }
}

fn qnn_provider_options(selection: &EpSelection) -> Vec<(String, String)> {
    let mut options = selection
        .options
        .iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect::<Vec<_>>();

    if !options.iter().any(|(key, _)| {
        key.eq_ignore_ascii_case("backend_path") || key.eq_ignore_ascii_case("backend_type")
    }) {
        options.push((
            "backend_path".to_string(),
            qnn_htp_backend_library_name().to_owned(),
        ));
    }
    options
}
fn invalid_plugin_configuration(selection: EpSelection, message: impl Into<String>) -> ResolvedEp {
    ResolvedEp {
        caps: EpCapabilities::new(selection.name.clone(), HardwareKind::Other, None, None, &[]),
        selection,
        strategy: ProviderBinding::InvalidConfiguration {
            message: message.into(),
        },
        graph_capture_env: false,
        transitional_webgpu: false,
    }
}

fn resolve_inline_plugin(spec: &PluginSpec) -> ResolvedEp {
    if spec.library.as_os_str().is_empty() {
        return invalid_plugin_configuration(
            EpSelection::new("plugin"),
            "Invalid NXRT_EP inline plugin entry: plugin:<library> requires a non-empty library path",
        );
    }
    resolve_plugin_selection(
        EpSelection::new("plugin"),
        spec.library.clone(),
        spec.registration_name
            .clone()
            .unwrap_or_else(|| plugin_registration_name_from_path(&spec.library)),
        spec.options.clone(),
        spec.device.clone(),
    )
}

fn resolve_plugin_selection(
    selection: EpSelection,
    library: std::path::PathBuf,
    registration_name: String,
    options: Vec<(String, String)>,
    device: Option<String>,
) -> ResolvedEp {
    let hardware = match device.as_deref().map(str::to_ascii_uppercase).as_deref() {
        Some("CPU") => HardwareKind::Cpu,
        Some("GPU") => HardwareKind::Gpu,
        Some("NPU") => HardwareKind::Npu,
        _ => HardwareKind::Other,
    };
    ResolvedEp {
        caps: EpCapabilities::new(selection.name.clone(), hardware, None, None, &[]),
        selection,
        strategy: ProviderBinding::PluginLibrary {
            lib: library,
            registration_name,
            options,
            device,
        },
        graph_capture_env: false,
        transitional_webgpu: false,
    }
}

/// Derive a stable registration handle for a plugin library from its file name.
///
/// This is only an opaque handle passed to ORT's
/// `RegisterExecutionProviderLibrary`; it does not need to match (and must not
/// be confused with) the provider's internal EP name.
fn plugin_registration_name_from_path(path: &std::path::Path) -> String {
    path.file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .filter(|stem| !stem.is_empty())
        .unwrap_or_else(|| "onnx_genai_ep_plugin".to_string())
}

pub fn resolve_execution_provider_entry(
    entry: &ExecutionProviderEntry,
    default_cuda_device: impl FnOnce() -> i32,
) -> ResolvedEp {
    match entry {
        ExecutionProviderEntry::Builtin(selection) if selection.name == "plugin" => {
            invalid_plugin_configuration(
                selection.clone(),
                "Invalid bare NXRT_EP=plugin request: specify the plugin inline as \
                 NXRT_EP=plugin:<library>[|name=<registration>][|device=<CPU|GPU|NPU>][|opt.<key>=<value>]",
            )
        }
        ExecutionProviderEntry::Builtin(selection) => {
            resolve_execution_provider(selection, default_cuda_device)
        }
        ExecutionProviderEntry::Plugin(spec) => resolve_inline_plugin(spec),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_cuda_ordinal_survives_without_a_cuda_build() {
        let mut selection = EpSelection::new("cuda");
        selection.options.insert("device_id".into(), "7".into());
        let resolved = resolve_execution_provider(&selection, || panic!("explicit ordinal"));
        assert_eq!(resolved.caps.device_id(), Some(7));
        assert_eq!(
            resolved.strategy,
            ProviderBinding::CudaTyped { device_id: 7 }
        );
    }

    #[test]
    fn inline_plugin_keeps_identity_and_options_without_loading() {
        let entry = ExecutionProviderEntry::Plugin(PluginSpec {
            library: "missing/example.so".into(),
            registration_name: None,
            options: vec![("key".into(), "value".into())],
            device: Some("NPU".into()),
        });
        let resolved = resolve_execution_provider_entry(&entry, || panic!("plugin"));
        let bridge = resolved.native_plugin_bridge().unwrap();
        assert_eq!(resolved.caps.hardware, HardwareKind::Npu);
        assert_eq!(bridge.registration_name, "example");
        assert_eq!(bridge.options, [("key".into(), "value".into())]);
    }
}

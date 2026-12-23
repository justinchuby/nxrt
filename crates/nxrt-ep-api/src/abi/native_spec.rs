use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};

use nxrt_ir::DeviceType;

use super::{GovernedDeviceMemory, PluginHardwareDevice, PluginLibrary, PluginSessionOptions};
use crate::{EpError, Result};

/// Placement of a Host-boundary plugin's claims.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HostPluginPlacement {
    AllowCpuFallback,
    Exclusive,
}

/// Where a standard Device factory gets its hardware candidate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PluginDeviceEnumeration {
    /// The caller has already selected a hardware candidate.
    Explicit(PluginHardwareDevice),
    /// Let the plugin register hardware with no host-supplied candidates.
    Plugin,
}

/// Factory selection for a trusted Device plugin.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PluginDeviceFactory {
    Standard(PluginDeviceEnumeration),
    /// The authority supplies the ordinal and the factory enumerates that device.
    /// Never falls back to the standard factory.
    Governed(GovernedDeviceMemory),
}

/// Boundary geometry for a strict Device plugin.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PluginDeviceGeometry {
    Static,
    /// The caller resolves each invocation's boundary symbols before submission.
    Symbolic,
}

/// Effective Native execution profile. Staged Device always allows CPU fallback;
/// strict Device always requires a complete claim.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NativePluginProfile {
    Host(HostPluginPlacement),
    StagedDevice(PluginDeviceFactory),
    StrictDevice {
        factory: PluginDeviceFactory,
        geometry: PluginDeviceGeometry,
    },
}

impl NativePluginProfile {
    pub fn allows_cpu_fallback(&self) -> bool {
        matches!(
            self,
            Self::Host(HostPluginPlacement::AllowCpuFallback) | Self::StagedDevice(_)
        )
    }

    pub fn uses_symbolic_geometry(&self) -> bool {
        matches!(
            self,
            Self::StrictDevice {
                geometry: PluginDeviceGeometry::Symbolic,
                ..
            }
        )
    }
}

/// Immutable configuration for one Native plugin provider. It does not load the
/// image or bind a CPU allocator; providers created from clones have separate
/// execution identities.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativePluginSpec {
    library: PathBuf,
    registration: Option<CString>,
    provider_name: String,
    device_label: String,
    device_type: DeviceType,
    options: PluginSessionOptions,
    profile: NativePluginProfile,
    require_configured_factory: bool,
}

impl NativePluginSpec {
    /// Configure Host I/O using the backend label supplied by the plugin package.
    pub fn host(
        library: PathBuf,
        registration: Option<String>,
        provider_name: impl Into<String>,
        device_label: impl Into<String>,
        options: PluginSessionOptions,
        placement: HostPluginPlacement,
    ) -> Result<Self> {
        let label = device_label.into();
        let kind = DeviceType::from_trace_name(&label).unwrap_or(DeviceType::Custom(0));
        Self::build(
            library,
            registration,
            provider_name.into(),
            (kind, label),
            options,
            NativePluginProfile::Host(placement),
        )
    }

    /// Configure independently claimed static, stateless Device regions with
    /// synchronous Host staging and CPU fallback for unclaimed nodes.
    ///
    /// # Safety
    /// The image, registration, device and options must satisfy the trust,
    /// completion and ownership contract of [`StrictDevicePluginSpec::new`].
    pub unsafe fn staged_device(
        library: PathBuf,
        registration: Option<String>,
        provider_name: impl Into<String>,
        device_type: DeviceType,
        options: PluginSessionOptions,
        factory: PluginDeviceFactory,
    ) -> Result<Self> {
        Self::device(
            library,
            registration,
            provider_name.into(),
            device_type,
            options,
            NativePluginProfile::StagedDevice(factory),
        )
    }

    fn device(
        library: PathBuf,
        registration: Option<String>,
        provider_name: String,
        device_type: DeviceType,
        options: PluginSessionOptions,
        profile: NativePluginProfile,
    ) -> Result<Self> {
        if device_type == DeviceType::Cpu {
            return Err(EpError::EpLoadFailed {
                path: library,
                reason: "trusted Device execution requires an accelerator placement kind; select the Host profile for CPU execution".into(),
            });
        }
        Self::build(
            library,
            registration,
            provider_name,
            (device_type, device_type.trace_name().into_owned()),
            options,
            profile,
        )
    }

    fn build(
        library: PathBuf,
        registration: Option<String>,
        provider_name: String,
        (device_type, device_label): (DeviceType, String),
        options: PluginSessionOptions,
        profile: NativePluginProfile,
    ) -> Result<Self> {
        let registration = registration
            .map(CString::new)
            .transpose()
            .map_err(|_| EpError::EpLoadFailed {
                path: library.clone(),
                reason: "plugin registration name contains an interior NUL byte; provide a valid registration name".into(),
            })?;
        // Standard ORT session config contract: when CPU fallback is disabled
        // (`Exclusive` / `StrictDevice`), inform plugin EPs via
        // `session.disable_cpu_ep_fallback = "1"` so they do not intentionally
        // leave graph-boundary Q/DQ or cast nodes for a CPU fallback EP.
        let options = if !profile.allows_cpu_fallback()
            && options.get("session.disable_cpu_ep_fallback").is_none()
        {
            options.with_entry("session.disable_cpu_ep_fallback", "1")?
        } else {
            options
        };
        Ok(Self {
            library,
            registration,
            provider_name,
            device_label,
            device_type,
            options,
            profile,
            require_configured_factory: false,
        })
    }

    pub fn library(&self) -> &Path {
        &self.library
    }

    pub fn registration(&self) -> Option<&CStr> {
        self.registration.as_deref()
    }

    pub fn provider_name(&self) -> &str {
        &self.provider_name
    }

    pub fn device_label(&self) -> &str {
        &self.device_label
    }

    pub fn device_type(&self) -> DeviceType {
        self.device_type
    }

    pub fn profile(&self) -> &NativePluginProfile {
        &self.profile
    }

    pub fn options(&self) -> &PluginSessionOptions {
        &self.options
    }

    /// Return a copy of this spec modifying only standard ORT `EPContext`
    /// cache-serialization entries (`ep.context_enable`,
    /// `ep.context_file_path`), preserving all trusted profile and FFI safety
    /// invariants.
    pub fn with_ep_context_options(&self, enable: bool, file_path: Option<&Path>) -> Result<Self> {
        let mut options = self
            .options
            .without_entries(&["ep.context_enable", "ep.context_file_path"]);
        if enable {
            options = options.with_entry("ep.context_enable", "1")?;
            if options.get("ep.context_embed_mode").is_none() {
                // Default disk-cache serialization to external binary sidecar
                // mode (`0`) so large LLM contexts avoid the 2 GiB protobuf
                // attribute limit and reload quickly.
                options = options.with_entry("ep.context_embed_mode", "0")?;
            }
            if let Some(path) = file_path {
                options = options.with_entry("ep.context_file_path", &path.to_string_lossy())?;
            }
        }
        let mut next = self.clone();
        next.options = options;
        Ok(next)
    }
}

/// A Native plugin spec that can only describe strict whole-session Device
/// execution. Consumers that do not implement CPU fallback take this proof.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StrictDevicePluginSpec(NativePluginSpec);

impl StrictDevicePluginSpec {
    /// Require the configured-factory ABI for a governed strict Device plugin.
    /// The caller supplies provider-specific options; the host selects Native
    /// compile-only dispatch rather than building an ORT dispatcher.
    ///
    /// # Safety
    /// `library` and its dependencies must be trusted and must implement the
    /// Native strict Device and configured factory contracts described in
    /// [`Self::new`].
    pub unsafe fn new_configured(
        library: PathBuf,
        registration: Option<String>,
        provider_name: impl Into<String>,
        device_type: DeviceType,
        options: PluginSessionOptions,
        memory: GovernedDeviceMemory,
        geometry: PluginDeviceGeometry,
    ) -> Result<Self> {
        // SAFETY: this constructor inherits the image and ABI trust contract.
        let mut spec = unsafe {
            Self::new(
                library,
                registration,
                provider_name,
                device_type,
                options,
                PluginDeviceFactory::Governed(memory),
                geometry,
            )?
        };
        spec.0.require_configured_factory = true;
        Ok(spec)
    }

    /// Configure one complete stateless Device partition with no CPU fallback.
    ///
    /// `device_type` describes placement; the registered hardware supplies the
    /// actual ordinal. Use a governed factory to bind an ordinal by authority.
    ///
    /// # Safety
    /// The image at `library` and its dependencies must be trusted for the
    /// lifetime of this spec and its clones. The selected registration, device
    /// and options must meet [`PluginLibrary::with_device_execution`]'s
    /// initializer, stream, completion and lifetime guarantees. For symbolic
    /// geometry the plugin must additionally validate concrete output shapes
    /// before writing (see [`super::PluginExecutionPlan::compile_with_explicit_device_extents`]).
    pub unsafe fn new(
        library: PathBuf,
        registration: Option<String>,
        provider_name: impl Into<String>,
        device_type: DeviceType,
        options: PluginSessionOptions,
        factory: PluginDeviceFactory,
        geometry: PluginDeviceGeometry,
    ) -> Result<Self> {
        NativePluginSpec::device(
            library,
            registration,
            provider_name.into(),
            device_type,
            options,
            NativePluginProfile::StrictDevice { factory, geometry },
        )
        .map(Self)
    }

    pub fn spec(&self) -> &NativePluginSpec {
        &self.0
    }
}

impl From<StrictDevicePluginSpec> for NativePluginSpec {
    fn from(spec: StrictDevicePluginSpec) -> Self {
        spec.0
    }
}

impl PluginLibrary {
    /// Open the image with a validated Native profile and immutable options.
    ///
    /// # Safety
    /// The native image and dependencies must satisfy [`Self::open`].
    pub unsafe fn open_native(spec: &NativePluginSpec) -> Result<Self> {
        // SAFETY: the caller chooses and trusts the native image. Only the
        // unsafe spec constructors can select the Device contracts below.
        unsafe { Self::open(spec.library()) }?.into_native_profile(spec)
    }

    /// Apply a Native profile to this exact loaded image, without reopening
    /// the path. The specification must identify the same trusted path.
    pub fn into_native_profile(self, spec: &NativePluginSpec) -> Result<Self> {
        if self.path != spec.library {
            return Err(EpError::EpLoadFailed {
                path: self.path,
                reason: format!(
                    "the loaded image does not match the Native profile's path '{}'; configure the profile for the exact opened plugin",
                    spec.library.display(),
                ),
            });
        }
        let library = Self {
            session_options: spec.options.clone(),
            execution: super::PluginExecution::Host,
            device_candidate: None,
            governed_device: None,
            ..self
        };
        if spec.require_configured_factory
            && library
                .image
                .extensions()
                .create_configured_factory
                .is_none()
        {
            return Err(EpError::EpLoadFailed {
                path: spec.library.clone(),
                reason: format!(
                    "strict Device plugin '{}' requires CAP_CREATE_CONFIGURED_FACTORY_V1; install a compatible plugin build that advertises this capability",
                    spec.provider_name(),
                ),
            });
        }
        let (library, factory) = match spec.profile() {
            NativePluginProfile::Host(_) => return Ok(library),
            NativePluginProfile::StagedDevice(factory) => {
                (unsafe { library.with_staged_device_partitions() }, factory)
            }
            NativePluginProfile::StrictDevice { factory, .. } => {
                (unsafe { library.with_device_execution() }, factory)
            }
        };
        Ok(match factory {
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Explicit(candidate)) => {
                library.with_device_candidate(*candidate)
            }
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin) => {
                library.with_empty_device_enumeration()
            }
            PluginDeviceFactory::Governed(memory) => {
                library.require_governed_factory(memory.clone())
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configured_governed_symbolic_spec_requires_configured_factory() {
        use nxrt_memory_api::DeviceKey;
        use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
        use std::sync::Arc;

        let path = std::env::current_exe().unwrap();
        let key = "nxrt.pre_factory.cuda.fixed_pair_replay";
        let options = PluginSessionOptions::new([(key.into(), "1".into())]).unwrap();
        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::device(0),
            64 << 20,
            0,
            0,
        )));
        let memory = GovernedDeviceMemory::new(0, governor).unwrap();
        // SAFETY: this test validates the declaration only and never opens
        // the executable as a plugin.
        let spec = unsafe {
            StrictDevicePluginSpec::new_configured(
                path,
                None,
                "cuda_ep",
                DeviceType::Cuda,
                options,
                memory,
                PluginDeviceGeometry::Symbolic,
            )
        }
        .unwrap();
        assert!(spec.spec().require_configured_factory);
        assert!(matches!(
            spec.spec().profile(),
            NativePluginProfile::StrictDevice {
                factory: PluginDeviceFactory::Governed(_),
                geometry: PluginDeviceGeometry::Symbolic,
            }
        ));
        assert_eq!(
            spec.spec().options().pre_factory_iter().collect::<Vec<_>>(),
            [("cuda.fixed_pair_replay", "1")]
        );
        assert_eq!(spec.spec().options().get(key), None);
    }

    #[test]
    fn malformed_registration_is_rejected_without_opening_the_image() {
        let error = NativePluginSpec::host(
            "not-a-library".into(),
            Some("name\0suffix".into()),
            "fixture",
            "metal",
            PluginSessionOptions::default(),
            HostPluginPlacement::Exclusive,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("registration name contains an interior NUL")
        );
    }
}

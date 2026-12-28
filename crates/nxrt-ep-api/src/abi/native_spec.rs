use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};

use nxrt_ir::DeviceType;

use super::{GovernedDeviceMemory, PluginHardwareDevice, PluginLibrary, PluginSessionOptions};
use crate::{EpError, Result};

/// Whether the caller permits CPU fallback for unclaimed work.
/// This does not identify the computing device or its memory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PluginPlacement {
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

/// The caller can stage static ports or bind resident tensors. Fallback
/// policy alone never authorizes access to a device allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DeviceIo {
    Staged,
    Resident(PluginDeviceGeometry),
}

/// One immutable boundary contract shared by placement, loading and compilation.
/// Only the registration constructors can authorize opaque device access.
/// This describes I/O. A plugin may still use private storage inside a region.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PluginContract {
    placement: PluginPlacement,
    device: Option<(PluginDeviceFactory, DeviceIo)>,
}

impl PluginContract {
    pub(super) fn host(placement: PluginPlacement) -> Self {
        Self {
            placement,
            device: None,
        }
    }

    fn device(placement: PluginPlacement, factory: PluginDeviceFactory, io: DeviceIo) -> Self {
        Self {
            placement,
            device: Some((factory, io)),
        }
    }

    pub fn allows_cpu_fallback(&self) -> bool {
        self.placement == PluginPlacement::AllowCpuFallback
    }

    pub fn host_accessible(&self) -> bool {
        self.device.is_none()
    }

    /// Factory and extent requirements for caller-bound resident tensors.
    pub fn resident_binding(&self) -> Option<(&PluginDeviceFactory, PluginDeviceGeometry)> {
        match self.device.as_ref()? {
            (factory, DeviceIo::Resident(geometry)) => Some((factory, *geometry)),
            (_, DeviceIo::Staged) => None,
        }
    }

    pub(super) fn device_access(&self) -> Option<super::device::DeviceAccess> {
        use super::device::DeviceAccess;
        Some(match &self.device.as_ref()?.1 {
            DeviceIo::Staged => DeviceAccess::StagingOnly,
            DeviceIo::Resident(_) => DeviceAccess::Resident,
        })
    }

    pub fn stages_device_io(&self) -> bool {
        self.device_access() == Some(super::device::DeviceAccess::StagingOnly)
    }

    pub fn uses_symbolic_geometry(&self) -> bool {
        matches!(
            self.resident_binding(),
            Some((_, PluginDeviceGeometry::Symbolic))
        )
    }

    /// Validate a delegated binding budget before discovery or compilation.
    pub fn validate_workspace_domain(
        &self,
        domain: Option<&crate::resources::ResourceDomain>,
    ) -> Result<()> {
        if let Some(memory) = self.governed_memory() {
            memory.validate_domain(domain)?;
        }
        Ok(())
    }

    /// Free capacity within an explicitly delegated shared workspace.
    /// The original physical reservation is already charged to the parent.
    pub fn shared_workspace_available(&self) -> Option<u64> {
        self.governed_memory()?.shared_workspace_available()
    }

    pub(super) fn governed_memory(&self) -> Option<&GovernedDeviceMemory> {
        match &self.device {
            Some((PluginDeviceFactory::Governed(memory), _)) => Some(memory),
            _ => None,
        }
    }

    pub(super) fn candidate(&self) -> Option<PluginHardwareDevice> {
        match &self.device {
            Some((PluginDeviceFactory::Standard(PluginDeviceEnumeration::Explicit(device)), _)) => {
                Some(*device)
            }
            _ => None,
        }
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
    contract: PluginContract,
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
        placement: PluginPlacement,
    ) -> Result<Self> {
        let label = device_label.into();
        let kind = DeviceType::from_trace_name(&label).unwrap_or(DeviceType::Custom(0));
        Self::build(
            library,
            registration,
            provider_name.into(),
            (kind, label),
            options,
            PluginContract::host(placement),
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
            PluginContract::device(PluginPlacement::AllowCpuFallback, factory, DeviceIo::Staged),
        )
    }

    fn device(
        library: PathBuf,
        registration: Option<String>,
        provider_name: String,
        device_type: DeviceType,
        options: PluginSessionOptions,
        contract: PluginContract,
    ) -> Result<Self> {
        if device_type == DeviceType::Cpu {
            return Err(EpError::EpLoadFailed {
                path: library,
                reason: "trusted Device execution requires an accelerator placement kind; select the Host contract for CPU execution".into(),
            });
        }
        Self::build(
            library,
            registration,
            provider_name,
            (device_type, device_type.trace_name().into_owned()),
            options,
            contract,
        )
    }

    fn build(
        library: PathBuf,
        registration: Option<String>,
        provider_name: String,
        (device_type, device_label): (DeviceType, String),
        options: PluginSessionOptions,
        contract: PluginContract,
    ) -> Result<Self> {
        let registration = registration
            .map(CString::new)
            .transpose()
            .map_err(|_| EpError::EpLoadFailed {
                path: library.clone(),
                reason: "plugin registration name contains an interior NUL byte; provide a valid registration name".into(),
            })?;
        // Standard ORT session config contract: when CPU fallback is disabled
        // (`Exclusive`), inform plugin EPs via
        // `session.disable_cpu_ep_fallback = "1"` so they do not intentionally
        // leave graph-boundary Q/DQ or cast nodes for a CPU fallback EP.
        let options = if !contract.allows_cpu_fallback()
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
            contract,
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

    pub fn contract(&self) -> &PluginContract {
        &self.contract
    }

    pub fn options(&self) -> &PluginSessionOptions {
        &self.options
    }

    /// Request a self-contained compiled context without a filesystem target.
    /// Keep the trusted plugin contract and all unrelated options unchanged.
    pub fn with_embedded_ep_context(&self) -> Result<Self> {
        let mut next = self.with_ep_context_options(false, None)?;
        next.options = next
            .options
            .without_entries(&["ep.context_embed_mode"])
            .with_entry("ep.context_enable", "1")?
            .with_entry("ep.context_embed_mode", "1")?;
        Ok(next)
    }

    /// Return a copy of this spec modifying only standard ORT `EPContext`
    /// cache-serialization entries (`ep.context_enable`,
    /// `ep.context_file_path`), preserving all trusted contract and FFI safety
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
    /// and options must uphold the following guarantees.
    ///
    /// * When claiming with `drop_constant_initializers`, copy or upload any
    ///   required initializer data into plugin storage during Compile.
    /// * A stream-aware plugin must submit invocation work to the supplied
    ///   stream or order it before that stream's `Flush` completes. An
    ///   `ORT_INVALID_ARGUMENT` Compute error is recoverable only after this
    ///   stream's `Flush` proves every use of invocation buffers has ended.
    /// * For every pair accepted by `CanCopy`, a successful `CopyTensors` with
    ///   null streams must finish accessing both endpoints before returning.
    ///   This includes same-device copies between distinct resident allocations.
    /// * A single-output plugin without a stream must order synchronous
    ///   readback after its producer on the calling thread. Multiple outputs
    ///   require a stream completion proof. No detached work may outlive the
    ///   readback and retain boundary allocations or Compute state. Readback
    ///   alone supplies no general Device fence.
    /// * Symbolic geometry requires checking concrete output shapes before
    ///   writing (see [`super::PluginExecutionPlan::compile_with_explicit_device_extents`]).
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
            PluginContract::device(
                PluginPlacement::Exclusive,
                factory,
                DeviceIo::Resident(geometry),
            ),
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
    /// Open the image with a validated Native contract and immutable options.
    ///
    /// # Safety
    /// The native image and dependencies must satisfy [`Self::open`].
    pub unsafe fn open_native(spec: &NativePluginSpec) -> Result<Self> {
        // SAFETY: the caller chooses and trusts the native image. Only the
        // unsafe spec constructors can select the Device contracts below.
        unsafe { Self::open(spec.library()) }?.with_native_spec(spec)
    }

    /// Apply a Native contract to this exact loaded image, without reopening
    /// the path. The specification must identify the same trusted path.
    pub fn with_native_spec(self, spec: &NativePluginSpec) -> Result<Self> {
        if self.path != spec.library {
            return Err(EpError::EpLoadFailed {
                path: self.path,
                reason: format!(
                    "the loaded image does not match the Native contract's path '{}'; configure the contract for the exact opened plugin",
                    spec.library.display(),
                ),
            });
        }
        let library = Self {
            session_options: spec.options.clone(),
            contract: spec.contract.clone(),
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
        Ok(library)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accelerator_placement_does_not_imply_opaque_ports() {
        for placement in [
            PluginPlacement::AllowCpuFallback,
            PluginPlacement::Exclusive,
        ] {
            let spec = NativePluginSpec::host(
                "fixture".into(),
                None,
                "fixture",
                "metal",
                Default::default(),
                placement,
            )
            .unwrap();
            assert_eq!(spec.device_type(), DeviceType::Mlx);
            let contract = spec.contract();
            assert!(contract.host_accessible());
            assert!(contract.resident_binding().is_none());
            assert!(!contract.stages_device_io());
            assert!(contract.governed_memory().is_none());
            assert_eq!(
                contract.allows_cpu_fallback(),
                placement == PluginPlacement::AllowCpuFallback
            );
            assert_eq!(
                spec.options().get("session.disable_cpu_ep_fallback"),
                (placement == PluginPlacement::Exclusive).then_some("1")
            );
        }
    }

    #[test]
    fn device_bindings_survive_cache_options_without_changing_authority() {
        let candidate =
            PluginHardwareDevice::new(super::super::ort::OrtHardwareDeviceType_GPU, 7, 2);
        let factory = PluginDeviceFactory::Standard(PluginDeviceEnumeration::Explicit(candidate));
        // SAFETY: these declarations never load or invoke an image.
        let (staged, resident) = unsafe {
            (
                NativePluginSpec::staged_device(
                    "fixture".into(),
                    None,
                    "fixture",
                    DeviceType::Custom(1),
                    Default::default(),
                    factory.clone(),
                )
                .unwrap(),
                StrictDevicePluginSpec::new(
                    "fixture".into(),
                    None,
                    "fixture",
                    DeviceType::Custom(1),
                    Default::default(),
                    factory.clone(),
                    PluginDeviceGeometry::Symbolic,
                )
                .unwrap(),
            )
        };
        for spec in [&staged, resident.spec()] {
            let cached = spec.with_ep_context_options(true, None).unwrap();
            assert_eq!(cached.contract(), spec.contract());
            assert_eq!(cached.contract().candidate(), Some(candidate));
            assert!(!cached.contract().host_accessible());
            assert!(cached.contract().governed_memory().is_none());
        }
        assert!(staged.contract().allows_cpu_fallback());
        assert!(staged.contract().stages_device_io());
        assert!(staged.contract().resident_binding().is_none());
        assert!(!staged.contract().uses_symbolic_geometry());
        let resident = resident.spec().contract();
        assert!(!resident.allows_cpu_fallback());
        assert!(!resident.stages_device_io());
        assert_eq!(
            resident.resident_binding(),
            Some((&factory, PluginDeviceGeometry::Symbolic))
        );
    }

    #[test]
    fn embedded_context_replaces_only_serialization_options() {
        let disk = NativePluginSpec::host(
            "fixture".into(),
            None,
            "fixture",
            "metal",
            Default::default(),
            PluginPlacement::Exclusive,
        )
        .unwrap()
        .with_ep_context_options(true, Some(Path::new("old.onnx")))
        .unwrap();
        let embedded = disk.with_embedded_ep_context().unwrap();
        assert_eq!(embedded.options().get("ep.context_enable"), Some("1"));
        assert_eq!(embedded.options().get("ep.context_embed_mode"), Some("1"));
        assert_eq!(embedded.options().get("ep.context_file_path"), None);
        assert_eq!(
            embedded.options().get("session.disable_cpu_ep_fallback"),
            Some("1")
        );
        assert_eq!(disk.options().get("ep.context_embed_mode"), Some("0"));
        assert_eq!(disk.options().get("ep.context_file_path"), Some("old.onnx"));
    }

    #[test]
    #[cfg_attr(miri, ignore = "requires the OS dynamic loader")]
    fn loaded_image_only_gets_device_authority_from_the_matching_spec() {
        let path = PathBuf::from("fixture");
        let factory = PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin);
        // SAFETY: no callbacks are invoked through this test image.
        let spec = unsafe {
            StrictDevicePluginSpec::new(
                path.clone(),
                None,
                "fixture",
                DeviceType::Mlx,
                Default::default(),
                factory,
                PluginDeviceGeometry::Static,
            )
        }
        .unwrap();
        let host = NativePluginSpec::host(
            path.clone(),
            None,
            "fixture",
            "metal",
            Default::default(),
            PluginPlacement::Exclusive,
        )
        .unwrap();
        let library = PluginLibrary {
            path,
            image: super::super::code::NativeCodeImage::current_process(),
            session_options: host.options().clone(),
            contract: host.contract().clone(),
        };
        let mut foreign = spec.spec().clone();
        foreign.library = PathBuf::from("other");
        let error = library
            .clone()
            .with_native_spec(&foreign)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("other") && error.contains("exact opened plugin"),
            "{error}"
        );

        let device = library.clone().with_native_spec(spec.spec()).unwrap();
        assert_eq!(
            library
                .session_options
                .get("session.disable_cpu_ep_fallback"),
            Some("1")
        );
        assert_eq!(
            device
                .session_options
                .get("session.disable_cpu_ep_fallback"),
            Some("1")
        );
        assert!(library.contract.host_accessible());
        assert!(device.contract.resident_binding().is_some());
        assert!(
            device
                .with_native_spec(&host)
                .unwrap()
                .contract
                .host_accessible()
        );
    }

    #[test]
    fn reject_cpu_opaque_ports_before_loading_a_plugin() {
        // SAFETY: no library is loaded by the constructor.
        let result = unsafe {
            NativePluginSpec::staged_device(
                "fixture".into(),
                None,
                "fixture",
                DeviceType::Cpu,
                Default::default(),
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            )
        };
        let error = result.unwrap_err().to_string();
        assert!(error.contains("accelerator placement kind"), "{error}");
        assert!(error.contains("Host"), "{error}");
    }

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
            spec.spec().contract().resident_binding(),
            Some((
                PluginDeviceFactory::Governed(_),
                PluginDeviceGeometry::Symbolic
            ))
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
            PluginPlacement::Exclusive,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("registration name contains an interior NUL")
        );
    }
}

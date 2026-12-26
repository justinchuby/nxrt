//! Bind selected, declared graph assets using caller-owned execution policy.
use super::*;
use nxrt_loader::{OnnxLoadLimits, PackageGraphs};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_model_io::PipelineAssets;
use nxrt_session::{ExecutionProviderOrder, state::KvOwner};
use std::path::Path;

/// Runtime choices for an immutable package. No provider, cache layout or
/// capacity comes from graph names or package-supplied code.
pub struct ManagedLoadOptions {
    pub providers: ExecutionProviderOrder,
    pub allocator: HostTensorAllocator,
    pub scope: crate::ProcessorAllocationScope,
    pub limits: OnnxLoadLimits,
    pub mapping_admission: Option<Arc<dyn ExternalMappingAdmission>>,
    /// Default maximum logical history for independently owned dense slots.
    pub capacity: NonZeroUsize,
    /// Explicit owner overrides, keyed by logical slot across all components.
    pub owners: BTreeMap<String, KvOwner>,
}

impl ManagedLoadOptions {
    /// Construct an independent Native Host owner over the deployment's
    /// shared authority. Mapped sources, tensor allocations and processor
    /// work all use this same governor.
    fn native_host(
        config: &crate::EngineConfig,
        provider: Option<Arc<dyn crate::MemoryAuthorityProvider>>,
        capacity: NonZeroUsize,
    ) -> Result<(Self, crate::EngineResourceGovernor)> {
        use crate::{DeviceCompatibilityDomain, DevicePolicy, NativeDecodeDevice};
        ensure!(
            config.decode_backend == crate::EngineDecodeBackend::Native
                && matches!(config.native_device, None | Some(NativeDecodeDevice::Cpu))
                && matches!(config.device_policy, DevicePolicy::Auto | DevicePolicy::Cpu)
                && config.host_placement.is_none()
                && config.host_prefill.is_none()
                && config.prefill_load.is_none()
                && config.fixed_pipeline.is_none(),
            "managed Host execution needs Native CPU placement without a separate prefill or fixed pipeline, select CPU"
        );
        ensure!(
            config.package_variant.is_none()
                && config.startup_lora.is_empty()
                && config.mmproj.is_none()
                && config.native_state_files != crate::NativeStateFilePolicy::Required
                && matches!(config.speculative_mode, crate::SpeculativeMode::None)
                && config.draft_model.is_none()
                && matches!(config.kv_connector.backend, crate::KvConnectorBackend::Null),
            "managed Host execution requires a self-contained default workflow without adapters, state files, draft models or external KV, remove these deployment options"
        );
        let domain = DeviceCompatibilityDomain::Host;
        crate::engine::validate_shared_authority_limit(
            provider.as_ref(),
            &domain,
            config.limits.vram_limit,
        )?;
        // Actual external backing is charged at mapping admission, once per file.
        let governor = crate::engine::component_governor(
            config,
            None,
            0,
            0,
            None,
            provider.as_ref(),
            &domain,
            None,
        )?;
        let cpu = Arc::new(
            nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(
                governor.managed_cpu_memory_resources(Default::default())?,
            )?,
        );
        let allocator = HostTensorAllocator::new(cpu.clone())?;
        let scope = crate::ProcessorAllocationScope::host(
            Arc::new(governor.memory().clone()),
            &governor.process_memory_manager(),
            allocator.clone(),
        )?;
        Ok((
            Self {
                providers: ExecutionProviderOrder::new(cpu),
                allocator,
                scope,
                limits: config.onnx_load_limits,
                mapping_admission: Some(governor.mapping_admission()),
                capacity: config.context_limit.map_or(capacity, |n| n.min(capacity)),
                owners: Default::default(),
            },
            governor,
        ))
    }
}

impl crate::Engine {
    /// Open a managed Native CPU entrypoint for ordinary workflow execution
    /// and generation. The caller chooses the maximum logical slot capacity.
    pub fn from_workflow_package(
        root: &Path,
        entrypoint: Option<&str>,
        config: &crate::EngineConfig,
        capacity: NonZeroUsize,
        authority: Option<Arc<dyn crate::MemoryAuthorityProvider>>,
    ) -> Result<Self> {
        let (options, governor) = ManagedLoadOptions::native_host(config, authority, capacity)?;
        let limit = options.capacity;
        let program = ManagedWorkflow::load(root, entrypoint, options, Driver::Engine)?;
        for (id, (init, _)) in &program.graphs.slots {
            ensure!(
                *init == SlotInitializer::Empty,
                "slot {id} requires external initialization, use ManagedWorkflow::start"
            );
        }
        let mut runtime = program.plan.worker();
        runtime.bind_managed_backend(ManagedBackend {
            program,
            histories: Default::default(),
        });
        Self::from_workflow(runtime, governor, Some(limit)).map(|engine| *engine)
    }
}

impl ManagedWorkflow {
    /// Open the root program (None) or one named additional workflow.
    /// All graph files and external backing must remain immutable while in use.
    pub fn open_package(
        root: &Path,
        entrypoint: Option<&str>,
        options: ManagedLoadOptions,
    ) -> Result<Self> {
        Self::load(root, entrypoint, options, Driver::Explicit)
    }

    fn load(
        root: &Path,
        entrypoint: Option<&str>,
        mut options: ManagedLoadOptions,
        driver: Driver,
    ) -> Result<Self> {
        let (assets, root_source) =
            PipelineAssets::load_entrypoint(root, entrypoint, &options.limits).with_context(
                || format!("load workflow {entrypoint:?} under '{}'", root.display()),
            )?;
        let directory = &assets.directory;
        let metadata = directory
            .metadata
            .as_ref()
            .context("native workflow package requires inference metadata")?;
        ensure!(
            metadata.adapters.is_none()
                && metadata.preprocessing.is_none()
                && metadata.speculative.is_none()
                && metadata.hardware_requirements.is_none(),
            "this managed entrypoint cannot admit adapters, preprocessing, speculative drivers or hardware requirements, select a compatible runtime"
        );
        let (w, compiled) = Self::prepare(directory.spec.root_workflow(), driver)?;
        let slots = compiled.state_plan().opaque_slots();
        ensure!(
            !slots.groups().is_empty(),
            "managed execution requires slot_groups, use the tensor workflow runner for a tensor-only program"
        );
        let mut owners = BTreeMap::new();
        for group in slots.groups().values() {
            for id in group.binding.slots.keys() {
                let owner = options
                    .owners
                    .remove(id)
                    .unwrap_or_else(|| KvOwner::dense(options.capacity));
                owners.insert(id.as_str(), owner);
            }
        }
        ensure!(
            options.owners.is_empty(),
            "unknown owner overrides {:?}, bind only slots in the selected workflow",
            options.owners.keys()
        );
        let artifacts = w
            .components
            .values()
            .filter_map(|component| match &component.implementation {
                ComponentImplementation::Onnx { artifact } => Some(artifact.as_str()),
                _ => None,
            })
            .collect::<BTreeSet<_>>();
        let weights = crate::keyed_weights::GraphWeightFiles::resolve_for(
            &directory.root,
            metadata,
            |path| artifacts.contains(path),
        )?;
        let mut source = PackageGraphs::new(root_source, options.mapping_admission);
        let mut opaque = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        for (id, path) in &directory.model_paths {
            let files = weights
                .for_graph(path)?
                .map(|f| f.containers.as_slice())
                .unwrap_or_default();
            let inputs = slots
                .bindings(id)
                .map(|(slot, b)| (b.input.as_str(), owners[slot].clone()))
                .collect::<Vec<_>>();
            let context = || format!("bind component {id:?} at '{}'", path.display());
            if inputs.is_empty() {
                let (graph, store) = source
                    .executable(path, files, &options.limits)
                    .with_context(context)?;
                let session = InferenceSession::from_graph_with_providers(
                    graph,
                    store,
                    path.parent().context("missing graph parent directory")?,
                    options.providers.clone(),
                    None,
                )
                .with_context(context)?;
                tensors.insert(id.clone(), session);
            } else {
                let (graph, store) = source
                    .source(path, files, &options.limits)
                    .with_context(context)?;
                let session =
                    InvocationSession::new(graph, store, options.providers.clone(), &inputs)
                        .with_context(context)?;
                opaque.insert(id.clone(), session);
            }
        }
        Self::finish(
            w,
            compiled,
            opaque,
            tensors,
            options.allocator,
            options.scope,
            Some(assets),
        )
    }
}

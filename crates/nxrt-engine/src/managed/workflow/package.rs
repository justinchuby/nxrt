//! Bind selected, declared graph assets using caller-owned execution policy.
use super::*;
use nxrt_loader::{OnnxLoadLimits, PackageGraphs};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_model_io::{PackageSource, PipelineAssets};
use nxrt_session::{ExecutionProviderOrder, SessionResources, state::StateOwner};
use onnx_model_package::{PreparedProfile, PreparedTarget, SelectionRequest};
use std::path::Path;

type AuthorizeContext =
    dyn Fn(&PreparedTarget, &[u8]) -> Result<crate::EpContextApproval> + Send + Sync;

/// Host policy for one invoked ONNX component. Select a manifest variant
/// for the same graph and authenticate its exact target and wrapper bytes.
/// See [`crate::packaged_ep_context`] for the authorization contract.
pub struct ManagedEpContext {
    pub selection: SelectionRequest,
    pub profile: PreparedProfile,
    pub byte_limit: u64,
    pub authorize: Arc<AuthorizeContext>,
}

impl ManagedEpContext {
    fn bind(
        &self,
        source: &mut PackageSource,
        assets: &PipelineAssets,
        id: &str,
        resources: &SessionResources,
    ) -> Result<SessionResources> {
        ensure!(
            !resources.has_ep_context_resolver(),
            "two context resolvers, choose either a package policy or a session resolver"
        );
        let artifacts = source.component_artifacts(assets, id, &self.selection)?;
        let authorize = self.authorize.clone();
        let resolve = crate::packaged_ep_context(
            artifacts,
            self.profile.clone(),
            self.byte_limit,
            move |target, bytes| authorize(target, bytes),
        );
        Ok(resources.clone().ep_context_resolver(resolve))
    }
}

/// One occurrence of a workflow in a package load. The caller can bind
/// the same workflow multiple times with different session resources.
#[derive(Default)]
pub struct ManagedEntrypoint<'a> {
    /// None selects the package's default workflow.
    pub name: Option<&'a str>,
    /// Replace the load's entire resource choice for this workflow.
    pub resources: Option<&'a SessionResources>,
    /// Replace the workflow choice for specific invoked ONNX component IDs.
    pub components: BTreeMap<&'a str, &'a SessionResources>,
    /// Opt individual components into this package's manifest. The effective
    /// resources for each selected component must have no other resolver.
    pub prepared: BTreeMap<&'a str, ManagedEpContext>,
}

impl<'a> ManagedEntrypoint<'a> {
    fn resources_for(&self, id: &str, options: &'a ManagedLoadOptions) -> &'a SessionResources {
        self.components
            .get(id)
            .copied()
            .or(self.resources)
            .unwrap_or(&options.resources)
    }

    pub fn new(name: Option<&'a str>) -> Self {
        Self {
            name,
            ..Self::default()
        }
    }
}

/// Runtime choices for an immutable package. No provider, cache layout or
/// capacity comes from graph names or package-supplied code.
pub struct ManagedLoadOptions {
    /// Default EP order, weight group and prepared context resolver.
    pub resources: SessionResources,
    pub allocator: HostTensorAllocator,
    pub scope: crate::ProcessorAllocationScope,
    pub limits: OnnxLoadLimits,
    pub mapping_admission: Option<Arc<dyn ExternalMappingAdmission>>,
    /// Default maximum logical history for independently owned dense slots.
    pub capacity: NonZeroUsize,
    /// Explicit owner overrides, keyed by logical slot across all components.
    pub owners: BTreeMap<String, StateOwner>,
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
                resources: ExecutionProviderOrder::new(cpu).into(),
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

/// A single selected closure with its original mapping source and load
/// limits. Move it into an owner thread after inspecting the request contract.
pub struct PreparedWorkflowPackage {
    assets: PipelineAssets,
    source: PackageSource,
    config: crate::EngineConfig,
}

struct PackagePlan {
    workflow: nxrt_metadata::WorkflowSpec,
    compiled: nxrt_metadata::lowering::CompiledWorkflow,
    weights: crate::keyed_weights::GraphWeightFiles,
    prepared: BTreeMap<String, SessionResources>,
}

impl PreparedWorkflowPackage {
    /// Resolve an exact additional workflow key or discover the default.
    /// Only implicit discovery can return None for a different source kind.
    pub fn discover(
        root: &Path,
        entrypoint: Option<&str>,
        config: &crate::EngineConfig,
    ) -> Result<Option<Self>> {
        Ok(
            PipelineAssets::discover_managed(root, entrypoint, &config.onnx_load_limits)
                .with_context(|| {
                    let name = entrypoint
                        .map_or_else(|| "default root".to_owned(), |key| format!("{key:?}"));
                    format!("discover managed workflow {name} at '{}'", root.display())
                })?
                .map(|(assets, source)| Self {
                    assets,
                    source,
                    config: config.clone(),
                }),
        )
    }

    pub fn assets(&self) -> &PipelineAssets {
        &self.assets
    }

    /// Check the selected declarations and dependency paths for explicit
    /// ManagedWorkflow execution. Does not open graphs or map weights.
    /// The caller still supplies required initial state and request tensors.
    pub fn check_explicit_workflow(&self) -> Result<()> {
        let plan = ManagedWorkflow::prepare_package(&self.assets, Driver::Explicit)?;
        BundlePolicy::resolve(&plan.compiled)?;
        Ok(())
    }

    /// Check the selected declarations for token generation from text with
    /// the configured context limit. Graph signatures, placement, concrete
    /// request inputs and resource availability are checked at load or run.
    pub fn check_text_generation(&self) -> Result<()> {
        let plan = ManagedWorkflow::prepare_package(&self.assets, Driver::Engine)?;
        BundlePolicy::resolve(&plan.compiled)?;
        pipeline::generation_token_output(&plan.workflow, &plan.compiled)?;
        self.generation_capacity()?;
        ensure!(
            self.assets.shared_tokenizer.is_some(),
            "text generation requires package.tokenizer.artifacts, include the tokenizer in the package"
        );
        Ok(())
    }

    /// Bound generation storage by both the published context and the host
    /// ceiling. Callers with their own resource plan can pass it to `into_engine`.
    pub fn generation_capacity(&self) -> Result<NonZeroUsize> {
        let declared = self
            .assets
            .directory
            .metadata
            .as_ref()
            .and_then(|m| m.model.as_ref()?.max_sequence_length);
        let ceiling = self.config.context_limit.map(NonZeroUsize::get);
        declared.into_iter().chain(ceiling).min().and_then(NonZeroUsize::new)
            .context("managed generation needs a positive model.max_sequence_length or a configured context limit")
    }

    /// Bind graph sessions on the execution thread without reopening the archive.
    pub fn into_engine(
        self,
        capacity: NonZeroUsize,
        authority: Option<Arc<dyn crate::MemoryAuthorityProvider>>,
    ) -> Result<crate::Engine> {
        let (options, governor) =
            ManagedLoadOptions::native_host(&self.config, authority, capacity)?;
        // KV storage enforces its own capacity for every graph invocation.
        // Only an explicit generation ceiling requires a host selection clock.
        let limit = self.config.context_limit;
        let program = ManagedWorkflow::bind_packages(
            [(self.assets, &ManagedEntrypoint::default())],
            self.source,
            options,
            Driver::Engine,
        )?
        .pop()
        .expect("one bound workflow");
        let mut runtime = program.plan.worker();
        runtime.bind_managed_backend(ManagedBackend {
            program,
            histories: Default::default(),
        });
        let engine = crate::Engine::from_workflow(runtime, governor, limit)?;
        #[cfg(feature = "workflow-test-support")]
        let engine = {
            let mut engine = engine;
            engine.workflow_selection_test_gate =
                self.config.__test_hooks.workflow_selection_test_gate;
            engine
        };
        Ok(*engine)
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
        let (assets, source) =
            PipelineAssets::load_entrypoint(root, entrypoint, &config.onnx_load_limits)
                .with_context(|| {
                    format!("load workflow {entrypoint:?} under '{}'", root.display())
                })?;
        PreparedWorkflowPackage {
            assets,
            source,
            config: config.clone(),
        }
        .into_engine(capacity, authority)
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
        Ok(
            Self::open_package_group(root, &[ManagedEntrypoint::new(entrypoint)], options)?
                .pop()
                .expect("one bound workflow"),
        )
    }

    /// Load related workflows together in request order. Each occurrence
    /// can select its own providers, weight group and resolver. Component
    /// overrides take precedence over entry defaults and then load defaults.
    /// The caller asserts that equal slot IDs identify the
    /// same logical resource across these programs. They share an owner and
    /// allocation scope, never a cursor or a mutable state value. Use
    /// [Self::plan_handoff] to transfer a committed history explicitly.
    ///
    /// Keep package files immutable for the lifetime of all consumers.
    /// External mappings are shared, EP-specific prepared weights may differ.
    pub fn open_package_group(
        root: &Path,
        entrypoints: &[ManagedEntrypoint<'_>],
        options: ManagedLoadOptions,
    ) -> Result<Vec<Self>> {
        let names = entrypoints
            .iter()
            .map(|entry| entry.name)
            .collect::<Vec<_>>();
        let (programs, source) = PipelineAssets::load_entrypoints(root, &names, &options.limits)
            .with_context(|| format!("load workflows {names:?} under '{}'", root.display()))?;
        Self::bind_packages(
            programs.into_iter().zip(entrypoints),
            source,
            options,
            Driver::Explicit,
        )
    }

    fn prepare_package(assets: &PipelineAssets, driver: Driver) -> Result<PackagePlan> {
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
        if matches!(driver, Driver::Engine) {
            for group in slots.groups().values() {
                for (id, slot) in &group.binding.slots {
                    ensure!(
                        matches!(
                            slot.initializer,
                            SlotInitializer::Empty | SlotInitializer::Zero
                        ),
                        "slot {id} requires external initialization, use ManagedWorkflow::start"
                    );
                }
            }
        }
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
        Ok(PackagePlan {
            workflow: w,
            compiled,
            weights,
            prepared: BTreeMap::new(),
        })
    }

    fn bind_packages<'a>(
        programs: impl IntoIterator<Item = (PipelineAssets, &'a ManagedEntrypoint<'a>)>,
        mut root_source: PackageSource,
        mut options: ManagedLoadOptions,
        driver: Driver,
    ) -> Result<Vec<Self>> {
        let plans = programs
            .into_iter()
            .map(|(assets, entry)| {
                for id in entry.components.keys() {
                    ensure!(
                        assets.directory.model_paths.contains_key(*id),
                        "workflow {:?} has no invoked ONNX component {id:?}, remove its resource override or select a graph in this workflow",
                        entry.name
                    );
                }
                let mut plan = Self::prepare_package(&assets, driver)?;
                for (&id, policy) in &entry.prepared {
                    let resources = policy.bind(
                        &mut root_source, &assets, id, entry.resources_for(id, &options),
                    ).with_context(|| format!(
                        "select prepared graph for component {id:?} in workflow {:?}", entry.name
                    ))?;
                    plan.prepared.insert(id.to_owned(), resources);
                }
                Ok((assets, plan, entry))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut types = BTreeMap::new();
        for (_, plan, _) in &plans {
            for group in plan.compiled.state_plan().opaque_slots().groups().values() {
                for (id, slot) in &group.binding.slots {
                    let ty = &slot.value_type;
                    if let Some(previous) = types.insert(id.as_str(), ty) {
                        ensure!(
                            previous == ty,
                            "shared slot {id:?} has conflicting types {}::{} and {}::{}, use different IDs or open the workflows separately",
                            previous.domain,
                            previous.name,
                            ty.domain,
                            ty.name
                        );
                    }
                }
            }
        }
        let mut owners = BTreeMap::new();
        for (id, ty) in types {
            let owner = match options.owners.remove(id) {
                Some(owner) => owner,
                None => StateOwner::host(&ty.domain, &ty.name, options.capacity)
                    .with_context(|| format!("resolve state owner for slot {id:?}"))?,
            };
            owners.insert(id.to_owned(), owner);
        }
        ensure!(
            options.owners.is_empty(),
            "unknown owner overrides {:?}, bind only slots in the selected workflows",
            options.owners.keys()
        );
        let mut source =
            PackageGraphs::new(root_source.graph_root(), options.mapping_admission.take());
        plans
            .into_iter()
            .map(|(assets, plan, entry)| {
                Self::bind_program(assets, plan, &owners, &mut source, &options, entry)
            })
            .collect()
    }

    fn bind_program(
        assets: PipelineAssets,
        plan: PackagePlan,
        owners: &BTreeMap<String, StateOwner>,
        source: &mut PackageGraphs,
        options: &ManagedLoadOptions,
        entry: &ManagedEntrypoint<'_>,
    ) -> Result<Self> {
        let PackagePlan {
            workflow: w,
            compiled,
            weights,
            prepared,
        } = plan;
        let directory = &assets.directory;
        let slots = compiled.state_plan().opaque_slots();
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
            let context = || {
                format!(
                    "bind component {id:?} in workflow {:?} at '{}'",
                    entry.name,
                    path.display()
                )
            };
            let resources = prepared
                .get(id)
                .unwrap_or_else(|| entry.resources_for(id, options));
            if inputs.is_empty() {
                let (graph, store) = source
                    .executable(path, files, &options.limits)
                    .with_context(context)?;
                let session = resources
                    .builder()
                    .model_graph_in(
                        graph,
                        store,
                        path.parent().context("missing graph parent directory")?,
                    )
                    .build()
                    .with_context(context)?;
                tensors.insert(id.clone(), session);
            } else {
                let (graph, store) = source
                    .source(path, files, &options.limits)
                    .with_context(context)?;
                let session = InvocationSession::new(graph, store, resources.clone(), &inputs)
                    .with_context(context)?;
                opaque.insert(id.clone(), session);
            }
        }
        Self::finish(
            w,
            compiled,
            opaque,
            tensors,
            options.allocator.clone(),
            options.scope.clone(),
            Some(assets),
        )
    }
}

//! Bind selected, declared graph assets using caller-owned execution policy.
use super::*;
use crate::native_decode::{HostPlacement, HostPlacementRun, attach_host_placement};
use nxrt_loader::{OnnxLoadLimits, PackageGraphs};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_model_io::{PackageSource, PipelineAssets};
use nxrt_session::{ExecutionProviderOrder, SessionResources, state::StateOwner};
use onnx_model_package::SelectionRequest;
use std::path::Path;

/// Select the manifest variant for the invoked graph and supply a
/// host-controlled policy for its tensor stages.
pub struct ManagedPreparation {
    pub selection: SelectionRequest,
    /// Host-authorized profiles in preference order, one delivery policy per profile.
    pub stages: Vec<crate::StagePreparation>,
}

// Share only the host's selection and immutable artifact access. Every
// worker resolves its own tensor stages against its own effective EPs.
type PreparedCandidates = dyn Fn(&nxrt_ir::Graph, &nxrt_loader::WeightStore) -> nxrt_session::ContextCandidates
    + Send
    + Sync;

impl ManagedPreparation {
    fn resolve(
        &self,
        source: &mut PackageSource,
        assets: &PipelineAssets,
        id: &str,
    ) -> Result<Arc<PreparedCandidates>> {
        let artifacts = source.component_artifacts(assets, id, &self.selection)?;
        let resolve = crate::StagePreparation::ordered_candidates(self.stages.clone(), artifacts)?;
        Ok(Arc::new(resolve))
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
    pub prepared: BTreeMap<&'a str, ManagedPreparation>,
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
    /// Bind explicit multi-entrypoint programs to one governed Native CPU deployment.
    pub fn for_host(
        config: &crate::EngineConfig,
        capacity: NonZeroUsize,
    ) -> Result<(Self, crate::EngineResources)> {
        let governor = Self::host_governor(config, None)?;
        Ok((Self::native_owner(config, &governor, capacity)?, governor))
    }
    /// Check owner requirements before reserving resources or loading graphs.
    pub(crate) fn validate_host_config(config: &crate::EngineConfig) -> Result<()> {
        use crate::{DevicePolicy, NativeDecodeDevice};
        ensure!(
            config.decode_backend == crate::EngineDecodeBackend::Native
                && matches!(config.native_device, None | Some(NativeDecodeDevice::Cpu))
                && matches!(config.device_policy, DevicePolicy::Auto | DevicePolicy::Cpu)
                && config.host_prefill.is_none()
                && config.prefill_load.is_none()
                && config.fixed_pipeline.is_none(),
            "managed Host execution requires a Native CPU owner without a separate prefill or fixed pipeline"
        );
        ensure!(
            config.package_variant.is_none()
                && config.startup_lora.is_empty()
                && config.mmproj.is_none()
                && matches!(config.speculative_mode, crate::SpeculativeMode::None)
                && config.draft_model.is_none()
                && matches!(config.kv_connector.backend, crate::KvConnectorBackend::Null),
            "managed Host execution requires a self-contained default workflow without adapters, draft models or external KV, remove these deployment options"
        );
        Ok(())
    }

    /// Resolve one governor for the deployment. Mapped sources, tensor
    /// allocations and processor work share its memory authority.
    fn host_governor(
        config: &crate::EngineConfig,
        provider: Option<Arc<crate::ResourceManager>>,
    ) -> Result<crate::EngineResources> {
        use crate::DeviceCompatibilityDomain;
        Self::validate_host_config(config)?;
        let provider = crate::resources::resolve(config, provider)?;
        let domain = DeviceCompatibilityDomain::Host;
        crate::engine::validate_shared_authority_limit(
            provider.as_ref(),
            &domain,
            config.limits.vram_limit,
        )?;
        // Actual external backing is charged at mapping admission, once per file.
        crate::engine::component_governor(
            config,
            None,
            0,
            0,
            None,
            provider.as_ref(),
            &domain,
            None,
        )
    }

    fn effective_capacity(config: &crate::EngineConfig, capacity: NonZeroUsize) -> NonZeroUsize {
        config.context_limit.map_or(capacity, |n| n.min(capacity))
    }

    fn native_owner(
        config: &crate::EngineConfig,
        governor: &crate::EngineResources,
        capacity: NonZeroUsize,
    ) -> Result<Self> {
        Self::native_worker(
            governor,
            config.onnx_load_limits,
            Self::effective_capacity(config, capacity),
        )
    }

    pub(crate) fn native_worker(
        governor: &crate::EngineResources,
        limits: OnnxLoadLimits,
        capacity: NonZeroUsize,
    ) -> Result<Self> {
        let cpu = Arc::new(
            nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(
                governor.managed_cpu_memory_resources(Default::default())?,
            )?,
        );
        let allocator = HostTensorAllocator::new(cpu.clone())?;
        let scope = crate::ProcessorAllocationScope::host(
            Arc::new(governor.memory().clone()),
            &governor.allocation_registry(),
            allocator.clone(),
        )?;
        Ok(Self {
            resources: ExecutionProviderOrder::new(cpu).into(),
            allocator,
            scope,
            limits,
            mapping_admission: Some(governor.mapping_admission()),
            capacity,
            owners: Default::default(),
        })
    }
}

/// Explicit Host execution choices for one pinned workflow. Borrowed IDs
/// need only outlive configuration. No provider or executable is selected by
/// the package. Only explicitly cloned owners share authority.
pub struct ManagedEngineBindings<'a> {
    /// Share immutable weights and compatible compiled artifacts across stages.
    pub weights: Option<&'a nxrt_session::SharedWeightGroup>,
    /// Opt in to the selected manifest for individual ONNX components.
    pub prepared: BTreeMap<&'a str, ManagedPreparation>,
    /// Bind a cloned owner for the same logical slot across trusted engines.
    /// External owners retain their grants. Unbound slots use `EngineConfig::managed_kv`.
    pub kv_owners: BTreeMap<&'a str, nxrt_session::state::KvOwner>,
    capacity: NonZeroUsize,
    memory: crate::memory_authority::DomainBindings,
}

impl<'a> ManagedEngineBindings<'a> {
    /// Bind a fresh authority, even when another slot uses the same pool.
    pub fn bind_kv_store(
        &mut self,
        slot: &'a str,
        store: Arc<dyn nxrt_session::state::KvRowStore>,
    ) {
        self.kv_owners.insert(
            slot,
            nxrt_session::state::KvOwner::with_store(self.capacity, store),
        );
    }

    fn new(capacity: NonZeroUsize, governor: &crate::EngineResources) -> Self {
        Self {
            weights: None,
            prepared: BTreeMap::new(),
            kv_owners: BTreeMap::new(),
            capacity,
            memory: governor.memory().clone(),
        }
    }

    fn take_owners(&mut self) -> Result<BTreeMap<String, StateOwner>> {
        let mut owners = BTreeMap::new();
        for (slot, owner) in std::mem::take(&mut self.kv_owners) {
            ensure!(
                owner.capacity() == self.capacity,
                "KV owner for slot {slot:?} has capacity {}, bind an owner matching the effective capacity {}",
                owner.capacity(),
                self.capacity
            );
            owners.insert(slot.to_owned(), owner.into());
        }
        Ok(owners)
    }

    fn default_kv(
        &self,
        config: &crate::EngineConfig,
    ) -> Result<Option<Arc<dyn nxrt_session::state::KvRowStore>>> {
        Ok(match config.managed_kv {
            ManagedKvStorage::Dense => None,
            ManagedKvStorage::Contiguous => Some(Arc::new(self.contiguous_kv())),
            ManagedKvStorage::Paged => Some(Arc::new(storage::HistoryPages {
                memory: self.memory.clone(),
                rows: NonZeroUsize::new(config.page_size).context(
                    "managed paged KV requires a positive page_size, choose at least one row",
                )?,
            })),
        })
    }

    /// Effective per-history bound after applying the configured context limit.
    pub fn capacity(&self) -> NonZeroUsize {
        self.capacity
    }

    /// Allocate an FP32 Host pool against this engine's authority. Initial
    /// pages are shared by all histories. Growth, migration and private
    /// writes can require additional grants. Use a separately governed
    /// store with `bind_kv_store` for an isolated budget.
    pub fn paged_kv(
        &self,
        geometry: nxrt_kv::LayerTensorConfig,
        rows_per_page: NonZeroUsize,
        initial_pages: NonZeroUsize,
    ) -> Result<crate::native_decode::PagedKvStore> {
        storage::paged_pool(&self.memory, geometry, rows_per_page, initial_pages)
    }

    /// Charge each new FP32 Host bank to this engine, including COW forks.
    pub fn contiguous_kv(&self) -> crate::native_decode::ContiguousKvStore {
        crate::native_decode::ContiguousKvStore::new(
            self.capacity,
            Arc::new(self.memory.clone()),
            crate::engine::Holder::NativeKvCache.id(),
        )
    }
}

/// A single selected closure with its original mapping source and load
/// limits. Move it into an owner thread after inspecting the request contract.
pub struct PreparedWorkflowPackage {
    assets: PipelineAssets,
    source: PackageSource,
    config: crate::EngineConfig,
}

/// Immutable sources for independent Native generation owners. No live
/// session, mutable slot, compiled placement or worker crosses threads.
pub struct ManagedWorkerFactory {
    assets: Arc<PipelineAssets>,
    declaration: Declaration,
    graphs: BTreeMap<String, ComponentSource>,
    group: nxrt_session::SharedWeightGroup,
    bindings: OwnerBindings,
    prepared: BTreeMap<String, Arc<PreparedCandidates>>,
    peer_domain: Arc<()>,
    governor: Arc<crate::EngineResources>,
    config: crate::EngineConfig,
    capacity: NonZeroUsize,
}

impl PreparedWorkflowPackage {
    /// Admit the selected package graphs and their external mappings once.
    /// Use into_engine for a single owner to avoid retaining source graphs.
    pub fn into_worker_factory(
        self,
        capacity: NonZeroUsize,
        authority: Option<Arc<crate::ResourceManager>>,
    ) -> Result<ManagedWorkerFactory> {
        self.into_worker_factory_with(capacity, authority, |_| Ok(()))
    }

    /// Configure Host resources once for all workers built by this factory.
    /// Explicit KV owners and the weight group may also be held by trusted
    /// peers. Worker-local sessions and the factory domain remain independent.
    pub fn into_worker_factory_with<'a>(
        mut self,
        capacity: NonZeroUsize,
        authority: Option<Arc<crate::ResourceManager>>,
        configure: impl FnOnce(&mut ManagedEngineBindings<'a>) -> Result<()>,
    ) -> Result<ManagedWorkerFactory> {
        let (declaration, files) = ManagedWorkflow::prepare_package(
            &self.assets,
            Driver::Engine(self.config.native_state_files, Delivery::Direct),
        )?;
        let governor = ManagedLoadOptions::host_governor(&self.config, authority)?;
        let capacity = ManagedLoadOptions::effective_capacity(&self.config, capacity);
        let mut choices = ManagedEngineBindings::new(capacity, &governor);
        configure(&mut choices).context("configure managed worker resources")?;
        let kv = choices.default_kv(&self.config)?;
        let bindings = ManagedWorkflow::bind_owners(
            std::iter::once(&declaration),
            capacity,
            choices.take_owners()?,
            kv.as_ref(),
        )?;
        let mut prepared = BTreeMap::new();
        for (id, policy) in choices.prepared {
            ensure!(
                self.assets.directory.model_paths.contains_key(id),
                "no invoked ONNX component {id:?}, choose a graph from the selected workflow"
            );
            let resolve = policy
                .resolve(&mut self.source, &self.assets, id)
                .with_context(|| format!("select prepared graph for component {id:?}"))?;
            prepared.insert(id.to_owned(), resolve);
        }
        let mut loader =
            PackageGraphs::new(self.source.graph_root(), Some(governor.mapping_admission()));
        let mut source = GraphSource::Package(&mut loader, &files);
        let slots = declaration.compiled.state_plan().opaque_slots();
        let graphs = self
            .assets
            .directory
            .model_paths
            .iter()
            .map(|(id, path)| {
                let opaque = slots.bindings(id).next().is_some();
                let input = source
                    .load(id, path, opaque, &self.config.onnx_load_limits)
                    .with_context(|| {
                        format!("admit shared component {id:?} at '{}'", path.display())
                    })?;
                Ok((id.clone(), input))
            })
            .collect::<Result<_>>()?;
        Ok(ManagedWorkerFactory {
            bindings,
            prepared,
            peer_domain: Arc::new(()),
            assets: Arc::new(self.assets),
            declaration,
            graphs,
            group: choices
                .weights
                .cloned()
                .unwrap_or_else(|| nxrt_session::SharedWeightGroup::new("managed package workers")),
            governor: Arc::new(governor),
            config: self.config,
            capacity,
        })
    }
}

impl ManagedWorkerFactory {
    /// Inspect the whole weight group, including peers in other factories.
    pub fn weight_stats(&self) -> nxrt_session::SharedWeightGroupStats {
        self.group.stats()
    }

    /// Build on the execution thread. Each owner prepares its own graph
    /// copies, placement reservations, allocator and histories. Workers
    /// share slot authorities. Only an explicit transfer pins another
    /// worker's committed versions.
    pub fn build_worker(&self) -> Result<crate::Engine> {
        let mut options =
            ManagedLoadOptions::native_owner(&self.config, &self.governor, self.capacity)?;
        options.resources = options.resources.weight_sharing_group(&self.group);
        let mut plan = PackagePlan::new(self.declaration.clone());
        if let Some(policy) = &self.config.host_placement {
            plan.place(policy.as_ref(), Some(&self.group), &self.assets, &options)?;
        }
        for (id, resolve) in &self.prepared {
            plan.attach_prepared(id, &options.resources, resolve.clone())?;
        }
        let program = ManagedWorkflow::bind_program(
            self.assets.clone(),
            plan,
            &self.bindings,
            GraphSource::Shared(&self.graphs),
            &options,
            &ManagedEntrypoint::default(),
        )?;
        program.into_generation_engine(
            &self.config,
            self.governor.clone(),
            self.peer_domain.clone(),
        )
    }
}

/// Engine-only defaults. Explicit entrypoints already supply their own
/// per-component resources and state authorities.
struct EngineDefaults<'a> {
    state_files: crate::NativeStateFilePolicy,
    placement: Option<&'a dyn HostPlacement>,
    weights: Option<&'a nxrt_session::SharedWeightGroup>,
    kv: Option<Arc<dyn nxrt_session::state::KvRowStore>>,
}

struct OwnerBindings {
    owners: BTreeMap<String, StateOwner>,
    governed: Vec<(String, Arc<dyn nxrt_session::state::KvRowStore>)>,
}

type ComponentSource = (nxrt_ir::Graph, Arc<nxrt_loader::WeightStore>);

enum GraphSource<'a> {
    Package(
        &'a mut PackageGraphs,
        &'a crate::keyed_weights::GraphWeightFiles,
    ),
    Shared(&'a BTreeMap<String, ComponentSource>),
}

impl GraphSource<'_> {
    fn load(
        &mut self,
        id: &str,
        path: &Path,
        opaque: bool,
        limits: &OnnxLoadLimits,
    ) -> Result<ComponentSource> {
        match self {
            Self::Shared(graphs) => graphs.get(id).cloned().with_context(|| {
                format!("missing admitted source for {id:?}, rebuild the managed worker factory")
            }),
            Self::Package(loader, weights) => {
                let files = weights
                    .for_graph(path)?
                    .map(|f| f.containers.as_slice())
                    .unwrap_or_default();
                Ok(if opaque {
                    loader.source(path, files, limits)
                } else {
                    loader.executable(path, files, limits)
                }?)
            }
        }
    }
}

struct PackagePlan {
    declaration: Declaration,
    resources: BTreeMap<String, SessionResources>,
    placements: BTreeMap<String, ComponentPlacement>,
}

struct ComponentPlacement {
    dimensions: Vec<(String, usize, usize)>,
    run: Box<dyn HostPlacementRun>,
}

/// The caller chooses the policy. Only selected ONNX names are routable.
/// Bind before adding package resolvers so the provider, weight group and
/// prepared artifact policy all address the same executable.
impl PackagePlan {
    fn new(declaration: Declaration) -> Self {
        Self {
            declaration,
            resources: BTreeMap::new(),
            placements: BTreeMap::new(),
        }
    }

    fn attach_prepared(
        &mut self,
        id: &str,
        default: &SessionResources,
        resolve: Arc<PreparedCandidates>,
    ) -> Result<()> {
        let effective = self.resources.get(id).unwrap_or(default);
        ensure!(
            !effective.has_ep_context_resolver(),
            "two context resolvers for component {id:?}, choose either a package policy or a session resolver"
        );
        let resources = effective
            .clone()
            .ep_context_candidates(move |g, w| resolve(g, w));
        self.resources.insert(id.to_owned(), resources);
        Ok(())
    }

    fn place(
        &mut self,
        policy: &dyn HostPlacement,
        group: Option<&nxrt_session::SharedWeightGroup>,
        assets: &PipelineAssets,
        options: &ManagedLoadOptions,
    ) -> Result<()> {
        let names = assets
            .directory
            .model_paths
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>();
        policy.validate_components(&names)?;
        for id in names {
            let Some(owner) = policy
                .for_component(id, &options.scope)
                .with_context(|| format!("select Host placement for managed component {id:?}"))?
            else {
                continue;
            };
            let (provider, run) = attach_host_placement(
                owner.as_ref(),
                options.allocator.provider().clone(),
                &options.scope,
            )
            .with_context(|| format!("attach Host placement for managed component {id:?}"))?;
            let mut resources = SessionResources::from(ExecutionProviderOrder::new(provider));
            if let Some(group) = group {
                resources = resources.weight_sharing_group(group);
            }
            self.resources.insert(id.to_owned(), resources);
            self.placements.insert(
                id.to_owned(),
                ComponentPlacement {
                    dimensions: owner.component_dimensions().to_vec(),
                    run,
                },
            );
        }
        Ok(())
    }
}

impl PreparedWorkflowPackage {
    pub(crate) fn from_inspection(
        package: nxrt_model_io::InspectedPackage,
        entry: Option<&str>,
        config: crate::EngineConfig,
    ) -> Result<Self> {
        let (assets, source) = package.select(entry)?;
        Ok(Self {
            assets,
            source,
            config,
        })
    }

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
        ManagedWorkflow::prepare_package(&self.assets, Driver::Explicit)?;
        Ok(())
    }

    /// Check the selected declarations for token generation from text with
    /// the configured context limit. Graph signatures, placement, concrete
    /// request inputs and resource availability are checked at load or run.
    pub fn check_text_generation(&self) -> Result<()> {
        let (plan, _) = ManagedWorkflow::prepare_package(
            &self.assets,
            Driver::Engine(self.config.native_state_files, Delivery::Direct),
        )?;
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
            .context("managed workflow needs a positive model.max_sequence_length or a configured context limit")
    }

    /// Empty TensorBundles can grow along their own axes. Only KVCache
    /// owners use the logical row limit shared with serving.
    pub(crate) fn into_application_engine(self) -> Result<crate::Engine> {
        self.application_engine(Delivery::Direct)
    }

    pub(crate) fn into_journal_engine(self) -> Result<crate::Engine> {
        self.application_engine(Delivery::CommittedJournal)
    }

    fn application_engine(self, delivery: Delivery) -> Result<crate::Engine> {
        let slots = &self.assets.directory.spec.workflow.slot_groups;
        let history = slots
            .values()
            .flat_map(|group| &group.binding.slots)
            .find(|(_, slot)| {
                let ty = &slot.value_type;
                ty.domain == nxrt_ir::state::DOMAIN
                    && ty.name == "KVCache"
                    && matches!(slot.initializer, SlotInitializer::Empty)
            });
        let capacity = if let Some((name, _)) = history {
            self.generation_capacity().with_context(|| {
                format!("size KVCache slot {name:?}, set context_limit when opening this package")
            })?
        } else {
            // Unused by tensor stages and bundles. Required slots are
            // rejected during admission before owners are created.
            NonZeroUsize::MIN
        };
        self.bind_engine(capacity, None, |_| Ok(()), delivery)
    }

    /// Bind graph sessions on the execution thread without reopening the archive.
    pub fn into_engine(
        self,
        capacity: NonZeroUsize,
        authority: Option<Arc<crate::ResourceManager>>,
    ) -> Result<crate::Engine> {
        self.into_engine_with(capacity, authority, |_| Ok(()))
    }

    /// Bind host-selected resources before preparing the first graph.
    /// Keep the original source, CPU allocator, limits and memory authority.
    pub fn into_engine_with<'a>(
        self,
        capacity: NonZeroUsize,
        authority: Option<Arc<crate::ResourceManager>>,
        configure: impl FnOnce(&mut ManagedEngineBindings<'a>) -> Result<()>,
    ) -> Result<crate::Engine> {
        self.bind_engine(capacity, authority, configure, Delivery::Direct)
    }

    fn bind_engine<'a>(
        self,
        capacity: NonZeroUsize,
        authority: Option<Arc<crate::ResourceManager>>,
        configure: impl FnOnce(&mut ManagedEngineBindings<'a>) -> Result<()>,
        delivery: Delivery,
    ) -> Result<crate::Engine> {
        let governor = ManagedLoadOptions::host_governor(&self.config, authority)?;
        let mut options = ManagedLoadOptions::native_owner(&self.config, &governor, capacity)?;
        let mut bindings = ManagedEngineBindings::new(options.capacity, &governor);
        configure(&mut bindings).context("configure managed workflow resources")?;
        if let Some(group) = bindings.weights {
            options.resources = options.resources.weight_sharing_group(group);
        }
        let kv = bindings.default_kv(&self.config)?;
        options.owners = bindings.take_owners()?;
        let entry = ManagedEntrypoint {
            prepared: bindings.prepared,
            ..Default::default()
        };
        let program = ManagedWorkflow::bind_packages(
            [(self.assets, &entry)],
            self.source,
            options,
            Driver::Engine(
                EngineDefaults {
                    state_files: self.config.native_state_files,
                    placement: self.config.host_placement.as_deref(),
                    weights: bindings.weights,
                    kv,
                },
                delivery,
            ),
        )?
        .pop()
        .expect("one bound workflow");
        program.into_generation_engine(&self.config, Arc::new(governor), Arc::new(()))
    }
}

impl ManagedWorkflow {
    fn into_generation_engine(
        self,
        config: &crate::EngineConfig,
        governor: Arc<crate::EngineResources>,
        peer_domain: Arc<()>,
    ) -> Result<crate::Engine> {
        // KV storage enforces its own capacity for every graph invocation.
        // Only an explicit generation ceiling requires a host selection clock.
        let limit = config.context_limit;
        let mut runtime = self.plan.worker();
        runtime.bind_managed_backend(ManagedBackend {
            peer_domain,
            program: self,
            histories: Default::default(),
        });
        if config.native_state_files == crate::NativeStateFilePolicy::Required {
            runtime
                .portable_identity()
                .context("admit managed state files for this deployment")?;
        }
        let engine = crate::Engine::from_workflow(runtime, governor, limit)?;
        #[cfg(feature = "workflow-test-support")]
        let engine = {
            let mut engine = engine;
            engine.workflow_selection_test_gate =
                config.__test_hooks.workflow_selection_test_gate.clone();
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
        authority: Option<Arc<crate::ResourceManager>>,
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

    pub(crate) fn bind_inspected_group(
        inspected: nxrt_model_io::InspectedPackage,
        entries: &[ManagedEntrypoint<'_>],
        options: ManagedLoadOptions,
    ) -> Result<Vec<Self>> {
        let names = entries.iter().map(|e| e.name).collect::<Vec<_>>();
        let (programs, source) = inspected
            .select_group(&names)
            .with_context(|| format!("prepare inspected programs {names:?}"))?;
        Self::bind_packages(
            programs.into_iter().zip(entries),
            source,
            options,
            Driver::Inspected,
        )
    }

    fn prepare_package(
        assets: &PipelineAssets,
        driver: Driver,
    ) -> Result<(Declaration, crate::keyed_weights::GraphWeightFiles)> {
        let directory = &assets.directory;
        let metadata = directory
            .metadata
            .as_ref()
            .context("native workflow package requires inference metadata")?;
        // The application layer binds its transform before each Engine
        // invocation. The interpreter receives ordinary tensor inputs.
        // No other preprocessing service is installed by this driver.
        let tensor_engine =
            matches!(driver, Driver::Engine(..)) && directory.spec.workflow.slot_groups.is_empty();
        let preprocessing = metadata.preprocessing.as_ref();
        ensure!(
            metadata.adapters.is_none()
                && preprocessing.is_none_or(|p| tensor_engine
                    && p.application.is_some()
                    && p.text.is_empty()
                    && p.image.is_none()
                    && p.audio.is_none()
                    && p.video.is_none())
                && metadata.speculative.is_none()
                && metadata.hardware_requirements.is_none(),
            "this managed entrypoint cannot admit adapters, preprocessing, speculative drivers or hardware requirements, select a compatible runtime"
        );
        let declaration = Self::prepare(directory.spec.root_workflow(), driver)?;
        let slots = declaration.compiled.state_plan().opaque_slots();
        ensure!(
            tensor_engine || matches!(driver, Driver::Inspected) || !slots.groups().is_empty(),
            "explicit managed execution requires slot_groups, use Engine::from_workflow_package for a tensor-only program"
        );
        if matches!(driver, Driver::Engine(..)) {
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
        let artifacts = declaration
            .workflow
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
        Ok((declaration, weights))
    }

    fn bind_packages<'a>(
        programs: impl IntoIterator<Item = (PipelineAssets, &'a ManagedEntrypoint<'a>)>,
        mut root_source: PackageSource,
        mut options: ManagedLoadOptions,
        binding: Driver<EngineDefaults<'_>>,
    ) -> Result<Vec<Self>> {
        let (driver, engine) = match binding {
            Driver::Engine(defaults, delivery) => (
                Driver::Engine(defaults.state_files, delivery),
                Some(defaults),
            ),
            Driver::Explicit => (Driver::Explicit, None),
            Driver::Inspected => (Driver::Inspected, None),
        };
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
                let (declaration, files) = Self::prepare_package(&assets, driver)?;
                let mut plan = PackagePlan::new(declaration);
                if let Some(binding) = &engine
                    && let Some(policy) = binding.placement
                {
                    plan.place(policy, binding.weights, &assets, &options)?;
                }
                for (&id, policy) in &entry.prepared {
                    let resolve = policy
                        .resolve(&mut root_source, &assets, id)
                        .with_context(|| format!(
                            "select prepared graph for component {id:?} in workflow {:?}", entry.name
                        ))?;
                    plan.attach_prepared(id, entry.resources_for(id, &options), resolve)?;
                }
                Ok((assets, plan, files, entry))
            })
            .collect::<Result<Vec<_>>>()?;
        let default_store = engine.and_then(|e| e.kv);
        let bindings = Self::bind_owners(
            plans.iter().map(|(_, p, _, _)| &p.declaration),
            options.capacity,
            std::mem::take(&mut options.owners),
            default_store.as_ref(),
        )?;
        let mut source =
            PackageGraphs::new(root_source.graph_root(), options.mapping_admission.take());
        plans
            .into_iter()
            .map(|(assets, plan, files, entry)| {
                Self::bind_program(
                    Arc::new(assets),
                    plan,
                    &bindings,
                    GraphSource::Package(&mut source, &files),
                    &options,
                    entry,
                )
            })
            .collect()
    }

    fn bind_owners<'a>(
        plans: impl Iterator<Item = &'a Declaration>,
        capacity: NonZeroUsize,
        mut overrides: BTreeMap<String, StateOwner>,
        default_store: Option<&Arc<dyn nxrt_session::state::KvRowStore>>,
    ) -> Result<OwnerBindings> {
        let mut types = BTreeMap::new();
        for declaration in plans {
            for group in declaration
                .compiled
                .state_plan()
                .opaque_slots()
                .groups()
                .values()
            {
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
        let mut governed = Vec::new();
        for (id, ty) in types {
            let owner = match overrides.remove(id) {
                Some(owner) => owner,
                None => {
                    let owner = StateOwner::host(&ty.domain, &ty.name, capacity)
                        .with_context(|| format!("resolve state owner for slot {id:?}"))?;
                    match (default_store, owner) {
                        (Some(store), StateOwner::Kv(_)) => {
                            governed.push((id.to_owned(), store.clone()));
                            nxrt_session::state::KvOwner::with_store(capacity, store.clone()).into()
                        }
                        (_, owner) => owner,
                    }
                }
            };
            owners.insert(id.to_owned(), owner);
        }
        ensure!(
            overrides.is_empty(),
            "unknown owner overrides {:?}, bind only slots in the selected workflows",
            overrides.keys()
        );
        Ok(OwnerBindings { owners, governed })
    }

    fn bind_program(
        assets: Arc<PipelineAssets>,
        plan: PackagePlan,
        bindings: &OwnerBindings,
        mut source: GraphSource<'_>,
        options: &ManagedLoadOptions,
        entry: &ManagedEntrypoint<'_>,
    ) -> Result<Self> {
        let OwnerBindings { owners, governed } = bindings;
        let PackagePlan {
            mut declaration,
            resources,
            placements,
        } = plan;
        let directory = &assets.directory;
        let slots = declaration.compiled.state_plan().opaque_slots();
        if let Some(hash) = &mut declaration.checkpoint {
            use crate::state_identity::{hash_workflow_assets, part};
            part(hash, b"nxrt.managed.package.v1");
            crate::state_identity::canonical(hash, &serde_json::to_value(entry.name)?)?;
            hash_workflow_assets(hash, &assets)?;
            hash.update((directory.model_paths.len() as u64).to_le_bytes());
        }
        let mut opaque = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        for (id, path) in &directory.model_paths {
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
            let resources = resources
                .get(id)
                .unwrap_or_else(|| entry.resources_for(id, options));
            let (mut graph, store) = source
                .load(id, path, !inputs.is_empty(), &options.limits)
                .with_context(context)?;
            if let Some(placement) = placements.get(id) {
                // Bind named axes on the source before opaque admission creates
                // any private tensor ports or checks the shared slot geometry.
                nxrt_session::apply_dimension_overrides(&mut graph, &placement.dimensions)
                    .with_context(context)?;
            }
            if let Some(hash) = &mut declaration.checkpoint {
                // Bind the graph, initializers and compiled sidecars before
                // projection or EP preparation. No path is reopened at save time.
                let stage = nxrt_session::compute_stage_fingerprint(&graph, &store)
                    .with_context(|| format!("identify loaded component {id:?} for checkpointing, verify initializer and EPContext sidecar bindings"))?;
                for field in [id, &stage.graph, &stage.weights] {
                    crate::state_identity::part(hash, field.as_bytes());
                }
            }
            if inputs.is_empty() {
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
                let session = InvocationSession::new(graph, store, resources.clone(), &inputs)
                    .with_context(context)?;
                opaque.insert(id.clone(), session);
            }
        }
        let mut program = Self::finish(
            declaration,
            opaque,
            tensors,
            options.allocator.clone(),
            options.scope.clone(),
            Some(assets),
        )?;
        // Check the intersection across every consumer before committing
        // component placements. No physical pages or banks are needed yet.
        for (id, store) in governed {
            let (_, input) = &program.graphs.slots[id];
            let history = input.kv_requirements()?.empty_history().with_context(|| {
                format!("cannot infer empty managed KV slot {id:?}, supply graph dimensions or use an explicit initializer")
            })?;
            store.check_exact_import(history).with_context(|| {
                format!("cannot bind managed KV storage for slot {id:?}, use dense storage or a compatible store")
            })?;
        }
        // Commit only the executable actually prepared. A store-only update
        // or a split row program has no whole optimized graph to admit.
        for (id, placement) in &placements {
            let graph = program
                .tensors
                .get(id)
                .map(InferenceSession::graph)
                .or_else(|| {
                    program
                        .graphs
                        .components
                        .get(id)?
                        .session()
                        .tensor_projection_graph()
                })
                .with_context(|| format!(
                    "managed component {id:?} has no complete tensor graph for Host placement, leave row or store operations unrouted"
                ))?;
            placement
                .run
                .commit(graph, &options.scope)
                .with_context(|| format!("commit Host placement for managed component {id:?}"))?;
        }
        program.placements = placements.into_values().map(|p| p.run).collect();
        Ok(program)
    }
}

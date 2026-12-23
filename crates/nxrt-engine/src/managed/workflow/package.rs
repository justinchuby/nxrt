//! Bind selected, declared graph assets using caller-owned execution policy.
use super::*;
use nxrt_loader::{OnnxLoadLimits, PackageGraphs};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_model_io::{PipelineAssets, PipelineModelDirectory};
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

impl ManagedWorkflow {
    /// Open the root program (None) or one named additional workflow.
    /// All graph files and external backing must remain immutable while in use.
    pub fn open_directory(
        root: &Path,
        entrypoint: Option<&str>,
        mut options: ManagedLoadOptions,
    ) -> Result<Self> {
        let directory = PipelineModelDirectory::load_entrypoint(root, entrypoint, &options.limits)
            .with_context(|| format!("load workflow {entrypoint:?} under '{}'", root.display()))?;
        let metadata = directory
            .metadata
            .as_ref()
            .context("native workflow package requires inference metadata")?;
        ensure!(
            metadata.adapters.is_none()
                && metadata.preprocessing.is_none()
                && metadata.speculative.is_none()
                && metadata.hardware_requirements.is_none(),
            "this graph-only entrypoint cannot admit adapters, preprocessing, speculative drivers or hardware requirements, select a compatible runtime"
        );
        let (w, compiled) = Self::prepare(directory.spec.root_workflow())?;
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
        let mut source = PackageGraphs::new(&directory.root, options.mapping_admission)?;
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
        let assets = PipelineAssets::with_graph_io(directory, options.limits, Default::default())?;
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

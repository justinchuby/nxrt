//! Session-side EPContext admission and export.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use nxrt_ep_api::{EpContext, EpId, ExecutionProvider};
pub use nxrt_executor::EpContextPlacement;
use nxrt_ir::{Graph, NodeId};
use nxrt_loader::{
    EpContextDumpConfig, EpContextPartition, Model, dump_ep_context, ep_context_nodes,
    resolve_ep_context,
};

use crate::error::{Result, SessionError};

/// Reserved only on the ONNX wrapper exchanged by explicit capture and
/// embedded restore. Never derive a provider or permission from this value.
pub(super) const COMPATIBILITY: &str = "pkg.nxrt.ep_context.compatibility.v1";

fn embedded_claim(graph: &Graph) -> Result<Option<&str>> {
    let mut claims = graph
        .model_metadata_props
        .iter()
        .filter(|entry| entry.key == COMPATIBILITY)
        .map(|entry| entry.value.as_str());
    let claim = claims.next();
    if claims.next().is_some() {
        return Err(nxrt_loader::LoaderError::EpContext(format!(
            "duplicate {COMPATIBILITY} in the embedded wrapper, export exactly one plugin claim"
        ))
        .into());
    }
    Ok(claim)
}

/// An authenticated external claim can add a constraint, never replace one.
fn required_claim<'a>(graph: &'a Graph, external: Option<&'a str>) -> Result<Option<&'a str>> {
    let embedded = embedded_claim(graph)?;
    if embedded.is_some() && external.is_some() && embedded != external {
        return Err(nxrt_loader::LoaderError::EpContext(format!(
            "plugin compatibility conflicts with {COMPATIBILITY}, supply the exact claim or use the authenticated wrapper alone"
        )).into());
    }
    Ok(embedded.or(external))
}

impl crate::SessionBuilder {
    /// The host supplies independently trusted candidates. No provider can
    /// see a partial restore or a source graph changed by a rejected target.
    pub(super) fn resolve_stage_context(
        &mut self,
        source: &Graph,
        weights: &nxrt_loader::WeightStore,
        provider: &crate::Provider,
        context: crate::ContextBuild<'_>,
        allow_embedded: bool,
    ) -> Result<Option<(Graph, Arc<nxrt_loader::WeightStore>)>> {
        let check_source = || -> Result<()> {
            if !allow_embedded {
                return Err(nxrt_loader::LoaderError::EpContext(
                    "embedded restore or capture requires a single source, disable parameter overlays, compiled Host covers, context export and disk caching".into()
                ).into());
            }
            Ok(())
        };
        if self.capture_context.is_some() {
            check_source()?;
        }
        if let crate::ContextBuild::Embedded {
            wrapper,
            compatibility,
        } = context
        {
            check_source()?;
            return self.admit_embedded_context(source, provider, wrapper, compatibility, None);
        }
        let Some(resolve) = self.resolve_context.take() else {
            return Ok(None);
        };
        let candidates = resolve(source, weights).map_err(SessionError::ExecutionPolicy)?;
        for candidate in candidates {
            let Some(artifact) = candidate.map_err(SessionError::ExecutionPolicy)? else {
                // The host chose source planning (e.g. installed a file cache).
                return Ok(None);
            };
            check_source()?;
            if let Some(admitted) = self.admit_embedded_context(
                source,
                provider,
                &artifact.wrapper,
                artifact.compatibility.as_deref(),
                self.replan_context.as_deref(),
            )? {
                return Ok(Some(admitted));
            }
        }
        Ok(None)
    }

    /// None permits the next candidate or source planning after host approval.
    /// Every other failure must survive intact, including a failed validator call.
    fn admit_embedded_context(
        &self,
        source: &Graph,
        provider: &crate::Provider,
        wrapper: &[u8],
        compatibility: Option<&str>,
        replan: Option<&crate::ReplanContext>,
    ) -> Result<Option<(Graph, Arc<nxrt_loader::WeightStore>)>> {
        if crate::epcontext_cache::has_context(source) {
            return Err(nxrt_loader::LoaderError::EpContext(
                "embedded restore requires an ordinary source, supply the original tensor graph"
                    .into(),
            )
            .into());
        }
        let (mut compiled, owner) =
            nxrt_loader::load_inline_model_bytes(wrapper, &self.load_limits)?;
        require_embedded(&compiled)?;
        if let Some(info) = required_claim(&compiled, compatibility)? {
            let plugin = provider
                .as_any()
                .and_then(|p| p.downcast_ref::<crate::PluginExecutionProvider>());
            if !crate::epcontext_cache::plugin_supports_target(plugin, info)? {
                let authorize = replan.ok_or_else(|| nxrt_loader::LoaderError::EpContext(
                    "embedded context compatibility check failed (unsupported target), select a matching plugin and device or rebuild from source".into()
                ))?;
                // A negative target verdict must not hide malformed state,
                // missing payloads, dangling contexts or a different boundary.
                let rejected = info.to_owned();
                self.prepare_signature(&mut compiled, Some(source))?;
                validate_ep_context_nodes_before_plugin(&compiled, Path::new(""))?;
                authorize(&rejected).map_err(SessionError::ExecutionPolicy)?;
                return Ok(None);
            }
        }
        Ok(Some((compiled, owner)))
    }
}

/// One pending export per actual tensor stage. Only the builder can deliver it.
pub(super) struct StageCapture {
    pub slot: Arc<OnceLock<crate::EmbeddedEpContext>>,
    sink: Arc<crate::CaptureContext>,
    identity: crate::StageFingerprint,
}

impl StageCapture {
    pub fn new(sink: Arc<crate::CaptureContext>, identity: crate::StageFingerprint) -> Self {
        Self {
            slot: Arc::default(),
            sink,
            identity,
        }
    }

    pub fn finish(self, source: &Graph, limits: &nxrt_loader::OnnxLoadLimits) -> Result<()> {
        let artifact = Arc::into_inner(self.slot)
                .and_then(OnceLock::into_inner)
                .ok_or_else(|| nxrt_loader::LoaderError::EpContext(
                    "primary plugin did not produce a complete EPContext, disable capture or select a plugin supporting embedded export".into()
                ))?;
        if let Some(info) = &artifact.compatibility
            && !crate::epcontext_cache::valid_compatibility(info)
        {
            return Err(nxrt_loader::LoaderError::EpContext(
                "invalid captured compatibility data, expected nonempty plugin data without NUL"
                    .into(),
            )
            .into());
        }
        {
            let (mut compiled, _owner) =
                nxrt_loader::load_inline_model_bytes(&artifact.wrapper, limits)?;
            if embedded_claim(&compiled)? != artifact.compatibility.as_deref() {
                return Err(nxrt_loader::LoaderError::EpContext(format!(
                    "captured {COMPATIBILITY} differs from the plugin result, rebuild the wrapper"
                ))
                .into());
            }
            require_embedded(&compiled)?;
            validate_ep_context_nodes_before_plugin(&compiled, Path::new(""))?;
            crate::epcontext_cache::restore_boundary(source, &mut compiled)?;
        }
        (self.sink)(self.identity, artifact).map_err(SessionError::ExecutionPolicy)
    }
}

/// Restore compiled contexts using the caller-selected provider registry.
pub fn load_ep_context_nodes(
    graph: &Graph,
    model_dir: &Path,
    eps: &[(EpId, &dyn ExecutionProvider)],
) -> Result<EpContextPlacement> {
    Ok(nxrt_executor::restore_ep_context_nodes(
        graph, model_dir, None, eps,
    )?)
}

/// The authorized bytes cannot grant access to a second file via a
/// residual control-flow branch or a secondary context.
pub(super) fn require_embedded(graph: &Graph) -> Result<()> {
    for node in ep_context_nodes(graph) {
        node.require_embedded()?;
    }
    for subgraph in graph
        .subgraphs()
        .values()
        .chain(graph.model_functions.values().map(|f| &f.body))
    {
        require_embedded(subgraph)?;
    }
    Ok(())
}

/// Pre-validate `com.microsoft::EPContext` nodes recursively across the root
/// graph and all nested subgraphs before handing them to an ORT plugin EP's
/// `GetCapability`/`Compile` callbacks: every `main_context=1` external sidecar
/// path must pass the loader's model-relative containment and readability
/// checks, and every `main_context=0` reference must have a primary context
/// (`main_context=1`) for the same `source` (allowing distinct `partition_name`
/// values across multi-partition plugin contexts).
pub(crate) fn validate_ep_context_nodes_before_plugin(
    graph: &Graph,
    model_dir: &Path,
) -> Result<()> {
    fn collect_and_validate(
        graph: &Graph,
        model_dir: &Path,
        primary_sources: &mut HashSet<Option<String>>,
        secondaries: &mut Vec<(Option<String>, Option<String>)>,
    ) -> Result<()> {
        for node in ep_context_nodes(graph) {
            if node.main_context {
                let _ = resolve_ep_context(model_dir, &node)?;
                primary_sources.insert(node.source.map(str::to_owned));
            } else {
                secondaries.push((
                    node.source.map(str::to_owned),
                    node.partition_name.map(str::to_owned),
                ));
            }
        }
        for sub in graph.subgraphs().values() {
            collect_and_validate(sub, model_dir, primary_sources, secondaries)?;
        }
        Ok(())
    }

    let mut primary_sources = HashSet::new();
    let mut secondaries = Vec::new();
    collect_and_validate(graph, model_dir, &mut primary_sources, &mut secondaries)?;
    for (source_key, partition_name) in secondaries {
        if !primary_sources.contains(&source_key) {
            return Err(SessionError::DanglingEpContext {
                source_key,
                partition_name,
            });
        }
    }
    Ok(())
}

// ── EPContext DUMP / WRITER path ─────────────────────────────────────────────

/// One compiled partition the session hands to the EPContext writer.
///
/// The session owns compilation and partition boundaries; it names the owning
/// EP and the graph nodes that EP compiled. The driver ([`dump_session_ep_context`])
/// pulls the compiled blob + SDK version from the EP via
/// [`ExecutionProvider::save_partition_context`] and the `source` key from
/// [`ExecutionProvider::context_source_keys`] — nothing is hardcoded.
pub struct CompiledPartition<'a> {
    /// The EP that compiled this partition (and owns its context).
    pub ep: &'a dyn ExecutionProvider,
    /// The ORT-partition name emitted as the node's `partition_name` attribute.
    pub partition_name: String,
    /// The graph nodes this partition covers (replaced by one EPContext node).
    pub covered_nodes: Vec<NodeId>,
}

/// Drive the EPContext dump path: serialise `model` to a `*_ctx.onnx` context-cache
/// model, replacing each compiled `partition`'s subgraph with a single
/// `com.microsoft::EPContext` node.
///
/// For each partition the driver calls [`ExecutionProvider::save_partition_context`] to
/// obtain the runtime context (blob + `ep_version`) and takes the EP's first
/// declared [`ExecutionProvider::context_source_keys`] as the node's `source`
/// key (model-agnostic; no vendor name is hardcoded here). It then hands
/// the neutral partition views to the loader-owned writer
/// ([`nxrt_loader::dump_ep_context`]). Returns the written model path.
///
/// If [`EpContextDumpConfig::enable`] is `false` this is a no-op: it does **not**
/// call any EP's `save_partition_context`, writes no files, and returns the path it *would*
/// have written to — so a disabled config has no side effects by construction.
///
/// # Errors
///
/// * [`nxrt_ep_api::EpError::UnsupportedContext`] — an EP with no compile step (its
///   `save_context` default).
/// * [`SessionError::Internal`] — an EP that participates in compilation but
///   declares no `source` key (it cannot be dispatched on reload).
/// * loader errors from the writer (I/O, encoding).
pub fn dump_session_ep_context(
    model: &Model,
    orig_path: &Path,
    partitions: &[CompiledPartition],
    config: &EpContextDumpConfig,
) -> Result<PathBuf> {
    // Honour `ep.context_enable` before any side effect (no `save_context`, no
    // I/O): a disabled config is a no-op. Delegate the would-be path to the
    // loader so both drivers agree on the default `<stem>_ctx.onnx` location.
    if !config.enable {
        return Ok(dump_ep_context(model, orig_path, &[], config)?);
    }

    // Materialise each EP's runtime context first so the loader partition views
    // can borrow its bytes / version for the duration of the dump.
    struct Owned {
        source: String,
        ctx: EpContext<'static>,
        partition_name: String,
        covered_nodes: Vec<NodeId>,
    }
    let mut owned = Vec::with_capacity(partitions.len());
    for part in partitions {
        let ctx = part.ep.save_partition_context(
            model.graph,
            &part.covered_nodes,
            &part.partition_name,
        )?;
        let source = part
            .ep
            .context_source_keys()
            .into_iter()
            .next()
            .ok_or_else(|| {
                SessionError::Internal(format!(
                    "EP {:?} produced a context but declares no `source` key — the \
                 EPContext node could not be dispatched on reload",
                    part.ep.name()
                ))
            })?;
        owned.push(Owned {
            source,
            ctx,
            partition_name: part.partition_name.clone(),
            covered_nodes: part.covered_nodes.clone(),
        });
    }

    let loader_parts: Vec<EpContextPartition<'_>> = owned
        .iter()
        .map(|o| EpContextPartition {
            source: &o.source,
            ep_sdk_version: &o.ctx.ep_version,
            hardware_architecture: &o.ctx.device_fingerprint,
            partition_name: &o.partition_name,
            // The session emits primaries; multi-graph `main_context=0`
            // referencing is an EP-packing concern handled on the load side.
            main_context: true,
            blob: &o.ctx.data,
            covered_nodes: &o.covered_nodes,
        })
        .collect();

    Ok(dump_ep_context(model, orig_path, &loader_parts, config)?)
}

//! Explicit Host plugin routing for named workflow components.
use super::{HostPlacement, HostPlacementRun};
use crate::ProcessorAllocationScope;
use anyhow::{Context, Result, bail, ensure};
use nxrt_ep_api::ExecutionProvider;
use nxrt_session::{PluginExecutionProvider, plugin_interop::NativePluginSpec};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::{collections::BTreeMap, num::NonZeroUsize, sync::Arc};

/// One Host plugin and its component-local input or output axis bindings.
#[derive(Debug, Clone)]
pub struct WorkflowPlugin {
    spec: NativePluginSpec,
    dimensions: Vec<(String, usize, usize)>,
}

impl WorkflowPlugin {
    pub fn new(spec: NativePluginSpec, dimensions: Vec<(String, usize, usize)>) -> Result<Self> {
        ensure!(
            spec.contract().host_accessible(),
            "workflow plugin '{}' requires Host I/O. Select a Host plugin or use a dedicated Device workflow",
            spec.provider_name()
        );
        Ok(Self { spec, dimensions })
    }
}

/// Bind to EngineConfig::host_placement. Unlisted components use the default
/// plugin or, when absent, the engine's ordinary CPU provider.
#[derive(Debug, Clone)]
pub struct WorkflowPlugins {
    pub default: Option<WorkflowPlugin>,
    pub components: BTreeMap<String, WorkflowPlugin>,
}

type Attachment = (Arc<dyn ExecutionProvider>, Box<dyn HostPlacementRun>);

impl HostPlacement for WorkflowPlugins {
    fn validate_components(&self, names: &[&str]) -> Result<()> {
        for name in self.components.keys() {
            ensure!(
                names.contains(&name.as_str()),
                "workflow plugin target '{name}' is not loaded. Choose a component from {names:?}"
            );
        }
        Ok(())
    }

    fn for_component(
        &self,
        name: &str,
        _: &ProcessorAllocationScope,
    ) -> Result<Option<Arc<dyn HostPlacement>>> {
        Ok(self
            .components
            .get(name)
            .or(self.default.as_ref())
            .map(|route| {
                Arc::new(Owner {
                    route: route.clone(),
                    compiled: None,
                    sampler: Default::default(),
                }) as Arc<dyn HostPlacement>
            }))
    }

    fn attach(&self, _: Arc<dyn ExecutionProvider>) -> Result<Attachment> {
        bail!(
            "workflow plugin routing requires named components. Select an ordinary provider for a standalone decoder"
        )
    }
}

#[derive(Clone)]
struct Owner {
    route: WorkflowPlugin,
    // A bound sibling graph contains artifacts keyed to this exact provider.
    // Independent source loads always start with a fresh provider.
    compiled: Option<Arc<PluginExecutionProvider>>,
    sampler: std::sync::OnceLock<Arc<super::device_sampler::DeviceLogitsSampler>>,
}

impl std::fmt::Debug for Owner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkflowPluginOwner")
            .field("route", &self.route)
            .finish_non_exhaustive()
    }
}

impl HostPlacement for Owner {
    fn component_dimensions(&self) -> &[(String, usize, usize)] {
        &self.route.dimensions
    }

    fn attach(&self, cpu: Arc<dyn ExecutionProvider>) -> Result<Attachment> {
        let provider = match &self.compiled {
            Some(ep) => Arc::clone(ep),
            None => Arc::new(
                PluginExecutionProvider::new(self.route.spec.clone(), cpu)?
                    .with_fusion_min_net_score(
                        nxrt_runtime_config::runtime_config().plugin_fusion_min_net_score,
                    ),
            ),
        };
        Ok((
            provider.clone(),
            Box::new(Self {
                route: self.route.clone(),
                compiled: Some(provider),
                sampler: Default::default(),
            }),
        ))
    }
}

impl HostPlacementRun for Owner {
    fn program_plugin(&self) -> Option<Arc<PluginExecutionProvider>> {
        self.compiled.clone()
    }

    fn greedy_token(&self, logits: &nxrt_session::Tensor) -> Result<Option<u32>> {
        let Some(provider) = &self.compiled else {
            return Ok(None);
        };
        self.sampler
            .get_or_init(|| {
                Arc::new(super::device_sampler::DeviceLogitsSampler::new(
                    provider.clone(),
                ))
            })
            .try_sample(logits, None)
    }

    fn component_provider_name(&self) -> Option<&str> {
        Some(self.route.spec.provider_name())
    }

    fn commit(&self, _: &nxrt_ir::Graph, _: &ProcessorAllocationScope) -> Result<()> {
        // Plugin admission and compilation finish inside session construction.
        Ok(())
    }
    fn has_prefill_work(&self, _: &nxrt_ir::Graph, _: NonZeroUsize) -> Result<bool> {
        Ok(false)
    }
    fn worker_policy(&self) -> Arc<dyn HostPlacement> {
        Arc::new(self.clone())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PluginRoute {
    provider: String,
    library: PathBuf,
    registration: Option<String>,
    #[serde(default)]
    options: std::collections::BTreeMap<String, String>,
    #[serde(default)]
    dimensions: Vec<(String, usize, usize)>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Routes {
    default: Option<PluginRoute>,
    components: std::collections::BTreeMap<String, PluginRoute>,
}

impl WorkflowPlugins {
    /// Load an explicitly trusted deployment file outside the model package.
    /// Relative plugin paths are resolved against the directory of this file.
    pub fn from_file(path: &Path) -> Result<Self> {
        use nxrt_session::plugin_interop::PluginPlacement;
        let path = std::path::absolute(path)?;
        let bytes = std::fs::read(&path).with_context(|| {
            format!(
                "read trusted workflow plugin routes from {}",
                path.display()
            )
        })?;
        let routes: Routes = serde_json::from_slice(&bytes)
            .with_context(|| format!("parse workflow plugin routes in {}", path.display()))?;
        anyhow::ensure!(
            !routes.components.is_empty(),
            "specify at least one named component route"
        );
        let bind = |route: PluginRoute| {
            let spec = NativePluginSpec::host(
                path.parent().unwrap_or(Path::new(".")).join(route.library),
                route.registration,
                route.provider.clone(),
                route.provider,
                nxrt_ep_api::abi::PluginSessionOptions::new(route.options)?,
                PluginPlacement::Exclusive,
            )?;
            WorkflowPlugin::new(spec, route.dimensions)
        };
        Ok(WorkflowPlugins {
            default: routes.default.map(bind).transpose()?,
            components: routes
                .components
                .into_iter()
                .map(|(name, route)| {
                    let plugin =
                        bind(route).with_context(|| format!("configure plugin for '{name}'"))?;
                    Ok((name, plugin))
                })
                .collect::<anyhow::Result<_>>()?,
        })
    }
}

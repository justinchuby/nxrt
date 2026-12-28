//! Opt-in binding between a selected package and tensor stage preparation.

use anyhow::{Context, Result};
use nxrt_ir::Graph;
use nxrt_loader::WeightStore;
use nxrt_model_io::GraphArtifacts;
use nxrt_session::{ContextResolution, EmbeddedEpContext, compute_stage_fingerprint_if};
use onnx_model_package::{PreparedProfile, PreparedSelection, PreparedTarget};
use std::{io::Read, path::PathBuf, sync::Arc};
use tempfile::NamedTempFile;

/// Explicit host approval for one authenticated wrapper and exact target.
/// Deny execution by returning an error from the authorization callback.
pub enum EpContextApproval {
    /// The provider validates its embedded binary without a separate claim.
    Native,
    /// Require the primary plugin to accept this authenticated compatibility string.
    Plugin(String),
}

type Deliver = dyn Fn(&GraphArtifacts, &PreparedTarget, u64) -> Result<Option<EmbeddedEpContext>>
    + Send
    + Sync;

/// Host policy for one kind of immutable, prepared tensor stage. Include
/// the artifact format and version in the independently derived profile.
/// Rebind on deployment changes. Authenticate the full target and exact
/// bytes together. Keep sources immutable through lazy preparation.
#[derive(Clone)]
pub struct StagePreparation {
    pub profile: PreparedProfile,
    pub byte_limit: u64,
    deliver: Arc<Deliver>,
}

impl StagePreparation {
    /// Restore an embedded EPContext. Authenticate any plugin claim too.
    pub fn embedded(
        profile: PreparedProfile,
        byte_limit: u64,
        authorize: impl Fn(&PreparedTarget, &[u8]) -> Result<EpContextApproval> + Send + Sync + 'static,
    ) -> Self {
        let deliver = move |artifacts: &GraphArtifacts, target: &PreparedTarget, byte_limit| {
            let mut verdict = None;
            let selected = artifacts.load_prepared(target, byte_limit, |target, bytes| {
                verdict = Some(authorize(target, bytes));
                matches!(verdict, Some(Ok(_)))
            });
            // Preserve the host's cause before propagating the package rejection.
            let approval = verdict
                .transpose()
                .context("authorize prepared EPContext")?;
            let PreparedSelection::Admitted(wrapper) = selected? else {
                return Ok(None);
            };
            let compatibility =
                match approval.context("missing host approval for prepared EPContext")? {
                    EpContextApproval::Native => None,
                    EpContextApproval::Plugin(claim) => Some(claim),
                };
            Ok(Some(EmbeddedEpContext {
                wrapper,
                compatibility,
            }))
        };
        Self {
            profile,
            byte_limit,
            deliver: Arc::new(deliver),
        }
    }

    /// Seed a provider's file cache before normal source planning. Stage
    /// only an exact match in a fresh file under a private host directory.
    /// Verify the entire stream. Only then can the host consume the rewound
    /// file or publish it under a trusted local name. Installation may race
    /// across workers and must handle an existing entry safely. The provider
    /// must see the installed cache before its first compile.
    pub fn file(
        profile: PreparedProfile,
        byte_limit: u64,
        directory: PathBuf,
        authorize: impl Fn(&PreparedTarget, &mut dyn Read) -> Result<()> + Send + Sync + 'static,
        install: impl Fn(&PreparedTarget, NamedTempFile) -> Result<()> + Send + Sync + 'static,
    ) -> Self {
        let deliver = move |artifacts: &GraphArtifacts, target: &PreparedTarget, byte_limit| {
            let mut staging = None;
            let mut verdict = None;
            let selected = artifacts.stage_prepared(
                target,
                byte_limit,
                || {
                    let file = NamedTempFile::new_in(&directory)?;
                    // Duplicate the open handle, never resolve the path again.
                    let handle = file.as_file().try_clone()?;
                    staging = Some(file);
                    Ok(handle)
                },
                |target, reader| {
                    verdict = Some(authorize(target, reader).and_then(|()| {
                        anyhow::ensure!(
                            reader.read(&mut [0])? == 0,
                            "incomplete verification, authenticate the entire cache file"
                        );
                        Ok(())
                    }));
                    Ok(matches!(verdict, Some(Ok(()))))
                },
            );
            verdict
                .transpose()
                .context("authorize prepared cache file")?;
            if let PreparedSelection::Admitted(handle) = selected.with_context(|| {
                format!(
                    "stage prepared cache file in private directory {}",
                    directory.display()
                )
            })? {
                drop(handle);
                let file = staging.context("missing admitted cache file")?;
                install(target, file).with_context(|| {
                    format!(
                        "install verified cache file for stage {:?} on {:?}",
                        target.graph, target.profile.device
                    )
                })?;
            }
            Ok(None)
        };
        Self {
            profile,
            byte_limit,
            deliver: Arc::new(deliver),
        }
    }

    /// Bind a pinned index for [session preparation](nxrt_session::SessionResources::ep_context_resolver).
    /// Absent and incompatible targets keep ordinary planning. Read,
    /// authorization, installation and restore failures abort the build.
    pub fn resolver(
        self,
        artifacts: GraphArtifacts,
    ) -> impl Fn(&Graph, &WeightStore) -> ContextResolution + Send + Sync + 'static {
        move |graph, weights| {
            // A foreign device or ABI must never fault in a model's weights.
            let candidates = artifacts.prepared_graphs(&self.profile)?;
            if candidates.is_empty() {
                return Ok(None);
            }
            let Some(live) =
                compute_stage_fingerprint_if(graph, weights, |id| candidates.contains(id))?
            else {
                return Ok(None);
            };
            let target = PreparedTarget {
                graph: live.graph,
                weights: live.weights,
                profile: self.profile.clone(),
            };
            Ok((self.deliver)(&artifacts, &target, self.byte_limit)?)
        }
    }
}

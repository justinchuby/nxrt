//! Opt-in binding between a selected package and tensor stage preparation.

use anyhow::{Context, Result};
use nxrt_ir::Graph;
use nxrt_loader::WeightStore;
use nxrt_model_io::GraphArtifacts;
use nxrt_session::{
    ContextCandidates, ContextResolution, EmbeddedEpContext, compute_stage_fingerprint_if,
};
use onnx_model_package::{PreparedProfile, PreparedSelection, PreparedTarget};
use std::{
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
    sync::Arc,
};
use tempfile::NamedTempFile;

/// Explicit host approval for one authenticated wrapper and exact target.
/// Deny execution by returning an error from the authorization callback.
pub enum EpContextApproval {
    /// The authorized wrapper is sufficient. A claim embedded by capture
    /// still requires a positive verdict from the primary plugin.
    Native,
    /// Require the primary plugin to accept this authenticated compatibility
    /// string. It must match any claim inside the wrapper exactly.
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
                anyhow::bail!("selected prepared EPContext missing from the bound index");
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
            let PreparedSelection::Admitted(handle) = selected.with_context(|| {
                format!(
                    "stage prepared cache file in private directory {}",
                    directory.display()
                )
            })?
            else {
                anyhow::bail!("selected prepared cache file missing from the bound index");
            };
            drop(handle);
            let file = staging.context("missing admitted cache file")?;
            install(target, file).with_context(|| {
                format!(
                    "install verified cache file for stage {:?} on {:?}",
                    target.graph, target.profile.device
                )
            })?;
            Ok(None)
        };
        Self {
            profile,
            byte_limit,
            deliver: Arc::new(deliver),
        }
    }

    /// Install a verified artifact at a trusted, absolute local path. Multiple
    /// workers can share the entry when its bytes match exactly. Every worker
    /// still authenticates its own package member and target before reuse.
    ///
    /// Keep the directory private and the published files immutable. For
    /// mutable caches or a provider-specific merge policy use [Self::file].
    pub fn immutable_file(
        profile: PreparedProfile,
        byte_limit: u64,
        destination: PathBuf,
        authorize: impl Fn(&PreparedTarget, &mut dyn Read) -> Result<()> + Send + Sync + 'static,
    ) -> Result<Self> {
        anyhow::ensure!(
            destination.is_absolute() && destination.file_name().is_some(),
            "invalid prepared cache destination {destination:?}, choose an absolute file path in a private host directory"
        );
        let directory = destination
            .parent()
            .context("choose a cache file inside a private host directory")?
            .to_owned();
        Ok(Self::file(
            profile,
            byte_limit,
            directory,
            authorize,
            move |_, file| {
                install_immutable(file, &destination).with_context(|| {
                    format!(
                        "install immutable cache entry {destination:?}, use a private directory \
                         with a distinct path per artifact"
                    )
                })
            },
        ))
    }

    /// Bind a pinned index for [session preparation](nxrt_session::SessionResources::ep_context_resolver).
    /// Absent and incompatible targets keep ordinary planning. Read,
    /// authorization, installation and restore failures abort the build.
    /// A clean plugin mismatch can select the source only with explicit
    /// [host approval](nxrt_session::SessionResources::replan_incompatible_ep_context).
    pub fn resolver(
        self,
        artifacts: GraphArtifacts,
    ) -> impl Fn(&Graph, &WeightStore) -> ContextResolution + Send + Sync + 'static {
        let resolve = Self::bind(vec![self], artifacts);
        move |graph, weights| resolve(graph, weights)?.next().unwrap_or(Ok(None))
    }

    /// Supply [session candidates](nxrt_session::SessionResources::ep_context_candidates)
    /// in host order. Fingerprint once and authenticate each exact match on
    /// demand. Only an approved plugin incompatibility can advance the search.
    /// A file installation selects source planning and ends this search.
    pub fn ordered_candidates(
        stages: Vec<Self>,
        artifacts: GraphArtifacts,
    ) -> Result<impl Fn(&Graph, &WeightStore) -> ContextCandidates + Send + Sync + 'static> {
        anyhow::ensure!(
            !stages.is_empty(),
            "empty prepared policy list, omit preparation for ordinary source planning"
        );
        let mut seen = std::collections::BTreeSet::new();
        for stage in &stages {
            anyhow::ensure!(
                seen.insert(&stage.profile),
                "duplicate prepared profile {:?}, choose one verifier and delivery method per profile",
                stage.profile
            );
        }
        Ok(Self::bind(stages, artifacts))
    }

    fn bind(
        stages: Vec<Self>,
        artifacts: GraphArtifacts,
    ) -> impl Fn(&Graph, &WeightStore) -> ContextCandidates + Send + Sync + 'static {
        let artifacts = Arc::new(artifacts);
        move |graph, weights| {
            // Reject a foreign deployment before inspecting any model data.
            let mut possible = Vec::new();
            for stage in &stages {
                let candidates = artifacts.prepared_candidates(&stage.profile)?;
                if !candidates.is_empty() {
                    possible.push((stage, candidates));
                }
            }
            if possible.is_empty() {
                return Ok(Box::new(std::iter::empty()));
            }
            // Inspect the graph once, and touch initializer payloads only
            // when at least one allowed profile matches its structure.
            let Some(live) = compute_stage_fingerprint_if(graph, weights, |id| {
                possible.iter().any(|(_, c)| c.contains_graph(id))
            })?
            else {
                return Ok(Box::new(std::iter::empty()));
            };
            // Retain only host policies. Each wrapper and its decoded graph
            // can drop before the next member is read.
            let matches = possible
                .into_iter()
                .filter(|(_, c)| c.contains_stage(&live.graph, &live.weights))
                .map(|(stage, _)| stage.clone())
                .collect::<Vec<_>>();
            let artifacts = artifacts.clone();
            Ok(Box::new(matches.into_iter().map(move |stage| {
                let target = PreparedTarget {
                    graph: live.graph.clone(),
                    weights: live.weights.clone(),
                    profile: stage.profile,
                };
                Ok((stage.deliver)(&artifacts, &target, stage.byte_limit)?)
            })))
        }
    }
}

// The only valid collision is a complete, byte-identical publication.
// Compare the winning file against the admitted handle, never a reopened
// package path or a digest supplied by the package.
fn install_immutable(file: NamedTempFile, destination: &Path) -> Result<()> {
    let mut verified = match file.persist_noclobber(destination) {
        Ok(_) => return Ok(()),
        Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => error.file,
        Err(error) => return Err(error.error.into()),
    };
    let meta = fs::symlink_metadata(destination)?;
    anyhow::ensure!(
        meta.is_file(),
        "existing cache entry must be a regular file, refuse links and special files"
    );
    let mut options = File::options();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let mut existing = options.open(destination)?;
    let mut remaining = verified.as_file().metadata()?.len();
    let current = existing.metadata()?;
    anyhow::ensure!(
        current.is_file() && current.len() == remaining,
        "expected {remaining} verified bytes in an existing cache file, found {} bytes",
        current.len()
    );
    let mut expected = [0; 8192];
    let mut actual = [0; 8192];
    while remaining != 0 {
        let n = remaining.min(expected.len() as u64) as usize;
        verified.read_exact(&mut expected[..n])?;
        existing.read_exact(&mut actual[..n])?;
        anyhow::ensure!(
            actual[..n] == expected[..n],
            "existing cache contents differ from the verified artifact"
        );
        remaining -= n as u64;
    }
    anyhow::ensure!(
        existing.read(&mut [0])? == 0,
        "existing cache file grew during verification"
    );
    Ok(())
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod tests;

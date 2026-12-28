//! Optional prepared artifacts for an already selected semantic variant.
//! Runtime planning remains available without inspecting or loading a binary.
use super::{ExecutorInfo, PackageError, SelectedVariantIndex};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{self, Read, Seek},
};

/// Exact, host-derived identities for one prepared execution profile.
/// Construct independently from the selected graph, bound weights and live
/// provider configuration. Never copy these facts from the untrusted manifest.
/// Each identity includes its own revision. No wildcard matching is permitted.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedTarget {
    pub graph: String,
    pub weights: String,
    #[serde(flatten)]
    pub profile: PreparedProfile,
}

/// The part of a prepared target known before fingerprinting a tensor stage.
/// Derive this from trusted live configuration, including artifact kind and revision.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedProfile {
    pub semantics: String,
    pub provider_abi: String,
    pub compiler_abi: String,
    pub runtime_abi: String,
    pub device: String,
    pub precision: String,
    pub shape: String,
    pub capacity: String,
    pub options: String,
}

impl PreparedTarget {
    pub(super) fn validate(&self) -> Result<(), PackageError> {
        for (name, value) in [("graph", &self.graph), ("weights", &self.weights)] {
            require_identity(name, value)?;
        }
        self.profile.validate()
    }
}

fn require_identity(name: &str, value: &str) -> Result<(), PackageError> {
    if value.trim().is_empty() {
        return Err(PackageError::Invalid(format!(
            "prepared_v1 target requires an explicit {name} identity"
        )));
    }
    Ok(())
}

impl PreparedProfile {
    fn validate(&self) -> Result<(), PackageError> {
        for (name, value) in [
            ("semantics", &self.semantics),
            ("provider_abi", &self.provider_abi),
            ("compiler_abi", &self.compiler_abi),
            ("runtime_abi", &self.runtime_abi),
            ("device", &self.device),
            ("precision", &self.precision),
            ("shape", &self.shape),
            ("capacity", &self.capacity),
            ("options", &self.options),
        ] {
            require_identity(name, value)?;
        }
        Ok(())
    }
}

/// Serialize an array of these under the selected executor's `prepared_v1`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedArtifact {
    pub target: PreparedTarget,
    pub file: String,
}

/// One immutable product to add to a package. The reader must supply
/// exactly `length` bytes from its current position through EOF. Use the
/// same variant-relative path to share identical payloads within a variant.
/// Every profile supplies its own reader. The writer checks byte equality.
pub struct PreparedExport<'a, S> {
    pub component: &'a str,
    pub variant: &'a str,
    pub artifact: &'a PreparedArtifact,
    pub length: u64,
    pub source: S,
}

#[derive(Debug, PartialEq, Eq)]
pub enum PreparedSelection<T = Vec<u8>> {
    /// No optional artifact declared. Use the ordinary model.
    Absent,
    /// No exact target. Replan without opening mismatched artifacts.
    Incompatible,
    /// The exact bytes approved by the caller. No path needs to be reopened.
    Admitted(T),
}

impl ExecutorInfo {
    pub(super) fn prepared_artifacts(
        &self,
        variant: &str,
    ) -> Result<Vec<PreparedArtifact>, PackageError> {
        let Some(index) = self.unknown_fields.get("prepared_v1") else {
            return Ok(Vec::new());
        };
        let candidates = Vec::<PreparedArtifact>::deserialize(index)
            .map_err(|e| PackageError::Invalid(format!("variant {variant:?} prepared_v1: {e}")))?;
        let mut seen = std::collections::HashSet::new();
        for candidate in &candidates {
            candidate.target.validate()?;
            if !seen.insert(&candidate.target) {
                return Err(PackageError::Invalid(format!(
                    "ambiguous prepared_v1 target for variant {variant:?}"
                )));
            }
        }
        Ok(candidates)
    }
}

/// Lazily decode and sort the immutable selected variant once, even when
/// several sibling sessions ask for different stages. No payloads are cached.
#[derive(Debug, Default)]
pub(super) struct PreparedCache(std::sync::OnceLock<Result<PreparedIndex, String>>);

impl PreparedCache {
    pub(super) fn get(
        &self,
        executor: &ExecutorInfo,
        variant: &str,
    ) -> Result<&PreparedIndex, PackageError> {
        self.0
            .get_or_init(|| {
                let mut items = executor.prepared_artifacts(variant).map_err(|e| match e {
                    PackageError::Invalid(message) => message,
                    other => other.to_string(),
                })?;
                items.sort_unstable_by(|a, b| {
                    fn key(t: &PreparedTarget) -> (&PreparedProfile, &str, &str) {
                        (&t.profile, &t.graph, &t.weights)
                    }
                    key(&a.target).cmp(&key(&b.target))
                });
                Ok(PreparedIndex(items))
            })
            .as_ref()
            .map_err(|e| PackageError::Invalid(e.clone()))
    }
}

#[derive(Debug)]
pub(super) struct PreparedIndex(Vec<PreparedArtifact>);

/// A borrowed slice of one validated profile. A candidate identifies a
/// possible match, never permission to load or execute its bytes.
#[derive(Clone, Copy)]
pub struct PreparedCandidates<'a>(&'a [PreparedArtifact]);

impl<'a> PreparedCandidates<'a> {
    pub fn is_empty(self) -> bool {
        self.0.is_empty()
    }

    pub fn contains_graph(self, graph: &str) -> bool {
        self.0
            .binary_search_by(|a| a.target.graph.as_str().cmp(graph))
            .is_ok()
    }

    pub fn contains_stage(self, graph: &str, weights: &str) -> bool {
        self.member(graph, weights).is_some()
    }

    fn member(self, graph: &str, weights: &str) -> Option<&'a str> {
        let i = self
            .0
            .binary_search_by(|a| {
                (a.target.graph.as_str(), a.target.weights.as_str()).cmp(&(graph, weights))
            })
            .ok()?;
        Some(&self.0[i].file)
    }
}

impl PreparedIndex {
    pub(super) fn candidates(
        &self,
        profile: &PreparedProfile,
    ) -> Result<PreparedCandidates<'_>, PackageError> {
        profile.validate()?;
        let lo = self.0.partition_point(|a| &a.target.profile < profile);
        let hi = self.0.partition_point(|a| &a.target.profile <= profile);
        Ok(PreparedCandidates(&self.0[lo..hi]))
    }

    pub(super) fn load_prepared(
        &self,
        variant: &str,
        target: &PreparedTarget,
        byte_limit: u64,
        read: impl FnOnce(&str) -> Result<Vec<u8>, PackageError>,
        approve: impl FnOnce(&PreparedTarget, &[u8]) -> bool,
    ) -> Result<PreparedSelection, PackageError> {
        self.admit_prepared(
            variant,
            target,
            byte_limit,
            |file| {
                let bytes = read(file)?;
                let length = bytes.len() as u64;
                Ok((bytes, length))
            },
            |bytes| Ok(approve(target, bytes)),
        )
    }

    pub(super) fn stage_prepared(
        &self,
        variant: &str,
        target: &PreparedTarget,
        byte_limit: u64,
        create: impl FnOnce() -> io::Result<File>,
        copy: impl FnOnce(&str, &mut File) -> Result<u64, PackageError>,
        approve: impl FnOnce(&PreparedTarget, &mut dyn Read) -> io::Result<bool>,
    ) -> Result<PreparedSelection<File>, PackageError> {
        let staging_error = |e| {
            PackageError::Invalid(format!(
                "stage prepared artifact for variant {variant:?} in a private read/write file: {e}"
            ))
        };
        let stage = |name: &str| {
            let mut file = create().map_err(staging_error)?;
            if file.seek(io::SeekFrom::End(0)).map_err(staging_error)? != 0 {
                return Err(PackageError::Invalid(format!(
                    "prepared artifact {name:?} needs a new empty staging file"
                )));
            }
            let length = copy(name, &mut file)?;
            if file.metadata().map_err(staging_error)?.len() != length {
                return Err(PackageError::Invalid(format!(
                    "prepared artifact {name:?} expected {length} staged bytes, check the private file"
                )));
            }
            Ok((file, length))
        };
        let verify = |file: &mut File| {
            file.rewind().map_err(staging_error)?;
            let allowed = approve(target, file).map_err(|e| {
                PackageError::Invalid(format!(
                    "verify prepared artifact for variant {variant:?}: {e}"
                ))
            })?;
            file.rewind().map_err(staging_error)?;
            Ok(allowed)
        };
        self.admit_prepared(variant, target, byte_limit, stage, verify)
    }

    fn admit_prepared<T>(
        &self,
        variant: &str,
        target: &PreparedTarget,
        byte_limit: u64,
        read: impl FnOnce(&str) -> Result<(T, u64), PackageError>,
        approve: impl FnOnce(&mut T) -> Result<bool, PackageError>,
    ) -> Result<PreparedSelection<T>, PackageError> {
        target.validate()?;
        if self.0.is_empty() {
            return Ok(PreparedSelection::Absent);
        }
        let Some(file) = self
            .candidates(&target.profile)?
            .member(&target.graph, &target.weights)
        else {
            return Ok(PreparedSelection::Incompatible);
        };
        let (mut payload, length) = read(file)?;
        if length == 0 || length > byte_limit {
            return Err(PackageError::Invalid(format!(
                "prepared artifact {file:?} requires 1..={byte_limit} bytes"
            )));
        }
        if !approve(&mut payload)? {
            return Err(PackageError::Invalid(format!(
                "host rejected prepared artifact {file:?} for variant {variant:?}"
            )));
        }
        Ok(PreparedSelection::Admitted(payload))
    }
}

impl SelectedVariantIndex {
    /// Candidate graphs for this profile, without opening payloads.
    /// A candidate still requires an exact target and host approval.
    pub fn prepared_candidates(
        &self,
        profile: &PreparedProfile,
    ) -> Result<PreparedCandidates<'_>, PackageError> {
        self.prepared_index()?.candidates(profile)
    }

    fn prepared_index(&self) -> Result<&PreparedIndex, PackageError> {
        self.prepared.get(&self.executor_info, &self.variant_name)
    }

    /// Resolve at most one exact candidate under the package path policy.
    /// The embedding host must approve the bytes *for this target* using its
    /// independent trust policy. A match alone conveys no trust. Selected file
    /// errors and approval failures propagate instead of becoming cache misses.
    pub fn load_prepared(
        &self,
        target: &PreparedTarget,
        byte_limit: u64,
        approve: impl FnOnce(&PreparedTarget, &[u8]) -> bool,
    ) -> Result<PreparedSelection, PackageError> {
        self.prepared_index()?.load_prepared(
            &self.variant_name,
            target,
            byte_limit,
            |file| {
                let mut bytes = Vec::new();
                self.copy_artifact(file, byte_limit, &mut bytes)?;
                Ok(bytes)
            },
            approve,
        )
    }

    /// Stream the exact candidate into a fresh private read/write file supplied
    /// only on a match. Keep it isolated and remove it on error. Approval reads
    /// the staged bytes. Only the approved, rewound handle is returned.
    pub fn stage_prepared(
        &self,
        target: &PreparedTarget,
        byte_limit: u64,
        create: impl FnOnce() -> io::Result<File>,
        approve: impl FnOnce(&PreparedTarget, &mut dyn Read) -> io::Result<bool>,
    ) -> Result<PreparedSelection<File>, PackageError> {
        self.prepared_index()?.stage_prepared(
            &self.variant_name,
            target,
            byte_limit,
            create,
            |name, out| self.copy_artifact(name, byte_limit, out),
            approve,
        )
    }

    fn copy_artifact(
        &self,
        name: &str,
        byte_limit: u64,
        out: &mut impl io::Write,
    ) -> Result<u64, PackageError> {
        let path = self.resolve_artifact(name)?;
        let io_error = |source| PackageError::Io {
            path: path.clone(),
            source,
        };
        let mut file = File::open(&path).map_err(io_error)?;
        let length = file.metadata().map_err(io_error)?.len();
        if length > byte_limit {
            return Err(PackageError::Invalid(format!(
                "prepared artifact {name:?} needs {length} bytes, exceeding read limit {byte_limit}"
            )));
        }
        let n = io::copy(&mut file.by_ref().take(length), out).map_err(|e| {
            PackageError::Invalid(format!(
                "copy prepared artifact {name:?} into private storage: {e}"
            ))
        })?;
        if n != length || file.read(&mut [0]).map_err(io_error)? != 0 {
            return Err(PackageError::Invalid(format!(
                "prepared artifact {name:?} changed length while staging, keep the package immutable"
            )));
        }
        Ok(n)
    }
}

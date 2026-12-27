//! Optional prepared artifacts for an already selected semantic variant.
//! Runtime planning remains available without inspecting or loading a binary.
use super::{ExecutorInfo, PackageError, SelectedVariantIndex};
use serde::{Deserialize, Serialize};
use std::{fs::File, io::Read};

/// Exact, host-derived identities for one prepared execution profile.
/// Construct independently from the selected graph, bound weights and live
/// provider configuration. Never copy these facts from the untrusted manifest.
/// Each identity includes its own revision. No wildcard matching is permitted.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedTarget {
    pub graph: String,
    pub weights: String,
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
        for (name, value) in [
            ("graph", &self.graph),
            ("weights", &self.weights),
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
            if value.trim().is_empty() {
                return Err(PackageError::Invalid(format!(
                    "prepared_v1 target requires an explicit {name} identity"
                )));
            }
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
/// exactly `length` bytes from its current position through EOF.
pub struct PreparedExport<'a, S> {
    pub component: &'a str,
    pub variant: &'a str,
    pub artifact: &'a PreparedArtifact,
    pub length: u64,
    pub source: S,
}

#[derive(Debug, PartialEq, Eq)]
pub enum PreparedSelection {
    /// No optional artifact declared. Use the ordinary model.
    Absent,
    /// No exact target. Replan without opening mismatched artifacts.
    Incompatible,
    /// The exact bytes approved by the caller. No path needs to be reopened.
    Admitted(Vec<u8>),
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

    pub(super) fn load_prepared(
        &self,
        variant: &str,
        target: &PreparedTarget,
        byte_limit: u64,
        read: impl FnOnce(&str) -> Result<Vec<u8>, PackageError>,
        approve: impl FnOnce(&PreparedTarget, &[u8]) -> bool,
    ) -> Result<PreparedSelection, PackageError> {
        target.validate()?;
        let candidates = self.prepared_artifacts(variant)?;
        if candidates.is_empty() {
            return Ok(PreparedSelection::Absent);
        }
        let Some(PreparedArtifact { file, .. }) =
            candidates.into_iter().find(|a| a.target == *target)
        else {
            return Ok(PreparedSelection::Incompatible);
        };
        let bytes = read(&file)?;
        if bytes.is_empty() || bytes.len() as u64 > byte_limit {
            return Err(PackageError::Invalid(format!(
                "prepared artifact {file:?} requires 1..={byte_limit} bytes"
            )));
        }
        if !approve(target, &bytes) {
            return Err(PackageError::Invalid(format!(
                "host rejected prepared artifact {file:?} for variant {variant:?}"
            )));
        }
        Ok(PreparedSelection::Admitted(bytes))
    }
}

impl SelectedVariantIndex {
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
        self.executor_info.load_prepared(
            &self.variant_name,
            target,
            byte_limit,
            |file| {
                let path = self.resolve_artifact(file)?;
                let io = |source| PackageError::Io {
                    path: path.clone(),
                    source,
                };
                let mut bytes = Vec::new();
                File::open(&path)
                    .map_err(io)?
                    .take(byte_limit.saturating_add(1))
                    .read_to_end(&mut bytes)
                    .map_err(io)?;
                Ok(bytes)
            },
            approve,
        )
    }
}

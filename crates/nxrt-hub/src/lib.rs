//! Hub wire metadata and immutable selection shared by native and serving clients.
#![forbid(unsafe_code)]
use anyhow::{Context, ensure};
use serde::Deserialize;
use std::collections::BTreeSet;

pub const INFO_BYTES: usize = 8 * 1024 * 1024;
pub fn valid_component(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 96
        && value != "."
        && value != ".."
        && !value.starts_with('.')
        && !value.ends_with('.')
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

#[derive(Debug, Clone, Copy)]
pub struct HubLimits {
    pub bytes: u64,
    pub files: usize,
}
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DownloadFile {
    pub name: String,
    pub bytes: u64,
    pub sha256: Option<String>,
}
pub fn admit_lfs(name: &str, size: u64, lfs: Option<&LfsFile>) -> anyhow::Result<Option<String>> {
    lfs.map(|lfs| {
        ensure!(lfs.size == size && lfs.sha256.len() == 64 && lfs.sha256.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "Hub file {name:?} has inconsistent LFS size/hash metadata; repair the repository before downloading");
        Ok(lfs.sha256.to_ascii_lowercase())
    }).transpose()
}

pub fn validate_commit(commit: &str, model: &str) -> anyhow::Result<()> {
    ensure!(
        commit_pin(commit).is_some(),
        "Hub model {model:?} returned an invalid immutable Git commit; retry or repair the Hub endpoint"
    );
    Ok(())
}

pub fn valid_file(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 4096
        && !name.contains(['\\', ':'])
        && !name.chars().any(char::is_control)
        && name.split('/').all(|part| {
            !part.is_empty() && part != "." && part != ".." && !part.starts_with(".nxrt-")
        })
}

#[derive(Deserialize)]
pub struct RepositoryInfo {
    pub sha: String,
    pub siblings: Vec<RepositoryFile>,
}
#[derive(Deserialize)]
pub struct RepositoryFile {
    pub rfilename: String,
    pub size: Option<u64>,
    pub lfs: Option<LfsFile>,
}
#[derive(Deserialize)]
pub struct LfsFile {
    pub size: u64,
    pub sha256: String,
}

/// A checked selection after caller-owned format and variant selection.
pub struct Selection {
    pub names: BTreeSet<String>,
    pub files: Vec<DownloadFile>,
    pub bytes: u64,
    pub commit: String,
}

pub fn admit_files(
    model: &str,
    info: RepositoryInfo,
    limits: HubLimits,
) -> anyhow::Result<Selection> {
    validate_commit(&info.sha, model)?;
    ensure!(
        !info.siblings.is_empty() && info.siblings.len() <= limits.files,
        "Hub model '{}' contains {} files; require 1..={} files under the configured download limit",
        model,
        info.siblings.len(),
        limits.files
    );
    let mut names = BTreeSet::new();
    let mut files = Vec::new();
    let mut bytes = 0_u64;
    for file in info.siblings {
        let name = file.rfilename;
        ensure!(
            valid_file(&name) && names.insert(name.clone()),
            "Hub file {name:?} has an unsafe, reserved or duplicate relative path; publish regular files beneath the package root"
        );
        let size = file.size.context(format!("Hub file {name:?} omits its size; request file metadata with blobs=true before downloading"))?;
        bytes = bytes
            .checked_add(size)
            .context("Hub download byte count overflow; select a smaller package")?;
        ensure!(
            bytes <= limits.bytes,
            "Hub package exceeds configured download limit {} bytes; choose a smaller package or raise the configured byte limit",
            limits.bytes
        );
        let sha256 = admit_lfs(&name, size, file.lfs.as_ref())?;
        files.push(DownloadFile {
            name,
            bytes: size,
            sha256,
        });
    }

    Ok(Selection {
        names,
        files,
        bytes,
        commit: info.sha,
    })
}

/// Only a full immutable reference is a pin. Branches and tags require resolution.
pub fn commit_pin(revision: &str) -> Option<&str> {
    (revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit())).then_some(revision)
}

pub fn validate_repository(repository: &str) -> anyhow::Result<()> {
    let mut parts = repository.split('/');
    ensure!(
        parts.next().is_some_and(valid_component)
            && parts.next().is_none_or(valid_component)
            && parts.next().is_none(),
        "model {repository:?} must be a Hugging Face repository or owner/repository identifier; URLs and local paths are not package identifiers; use owner/repository[:variant] with an explicitly published model-package variant or GGUF filename quant"
    );
    Ok(())
}

impl RepositoryInfo {
    /// Shared admission before using the returned commit to fetch any additional assets.
    pub fn parse(data: &[u8], repository: &str, pin: Option<&str>) -> anyhow::Result<Self> {
        Ok(Self::parse_listing(data, repository, pin)?.0)
    }

    fn parse_listing(
        data: &[u8],
        repository: &str,
        pin: Option<&str>,
    ) -> anyhow::Result<(Self, discovery::Notice)> {
        #[derive(Deserialize)]
        struct Response {
            #[serde(default, rename = "cardData")]
            card: serde_json::Value,
            #[serde(default)]
            gated: serde_json::Value,
            private: Option<bool>,
            id: Option<String>,
            #[serde(flatten)]
            info: RepositoryInfo,
        }
        validate_repository(repository)?;
        ensure!(
            data.len() <= INFO_BYTES,
            "Hub repository metadata exceeds {INFO_BYTES} bytes; select a smaller repository"
        );
        let Response {
            id,
            info,
            card,
            gated,
            private,
        } = serde_json::from_slice(data)
            .context("parse Hub repository metadata; expected sha and sized file siblings")?;
        if let Some(id) = id {
            ensure!(
                id.eq_ignore_ascii_case(repository),
                "requested repository {repository:?} but Hub returned {id:?}; select the canonical repository explicitly"
            );
        }
        validate_commit(&info.sha, repository)?;
        if let Some(expected) = pin {
            ensure!(
                expected.eq_ignore_ascii_case(&info.sha),
                "Hub returned commit {} for {repository}, expected {expected}; retry the pinned revision",
                info.sha
            );
        }
        let notice = discovery::Notice::new(repository, &info.sha, &card, &gated, private);
        Ok((info, notice))
    }
}

mod artifact;
mod discovery;
mod link;
mod transfer;
pub use artifact::{Artifact, ArtifactGroup, InstallReport, metadata_url};
pub use discovery::{SEARCH_BYTES, browse, search_results, search_url};
pub use link::FileLink;
pub use transfer::{Transfer, response_offset};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use sha2::{Digest, Sha256};

    const FILE: &str = "subdir/model #1?.nxrtpackage";
    const COMMIT: &str = "aaaaaaaabbbbbbbbccccccccddddddddeeeeeeee";
    const LIMIT: HubLimits = HubLimits {
        files: 5,
        bytes: 10,
    };

    fn listing() -> serde_json::Value {
        json!({"id":"org/model","sha":COMMIT,"siblings":[
            {"rfilename":"other.onnx","size":10000},
            {"rfilename":FILE,"size":3,"lfs":{"size":3,"sha256":hex::encode(Sha256::digest(b"abc"))}}
        ]})
    }
    fn resolve(info: serde_json::Value) -> anyhow::Result<Artifact> {
        Artifact::resolve(
            "org/model",
            "main",
            FILE,
            &serde_json::to_vec(&info)?,
            LIMIT,
        )
    }

    #[test]
    fn preflight_rechecks_current_budget_without_installing() -> anyhow::Result<()> {
        let pin = resolve(listing())?;
        let unknown = pin.inspect_install(None)?;
        assert_eq!(unknown.download_bytes, 3);
        assert_eq!(unknown.installed_bytes, 3);
        assert_eq!(unknown.peak_payload_bytes, 6);
        assert_eq!(unknown.shortfall_bytes, None);
        for (budget, missing) in [(6, 0), (0, 6), (5, 1), (u64::MAX, 0)] {
            let report = pin.inspect_install(Some(budget))?;
            assert_eq!(report.shortfall_bytes, Some(missing));
            let json: serde_json::Value = serde_json::from_slice(&report.to_json()?)?;
            assert_eq!(json["availableBytes"], budget);
            assert_eq!(json["shortfallBytes"], missing);
        }
        let mut huge: serde_json::Value = serde_json::from_slice(&pin.to_json()?)?;
        huge["bytes"] = json!(u64::MAX);
        let large = Artifact::from_json(&serde_json::to_vec(&huge)?, u64::MAX)?;
        assert!(large.inspect_install(None).is_err());
        Ok(())
    }

    #[test]
    fn exact_choice_is_pinned_and_round_trips() -> anyhow::Result<()> {
        assert_eq!(
            metadata_url("org/model", "branch/one")?,
            "https://huggingface.co/api/models/org/model/revision/branch%2Fone?blobs=true"
        );
        let a = resolve(listing())?;
        assert_eq!(
            a.url(),
            format!(
                "https://huggingface.co/org/model/resolve/{COMMIT}/subdir/model%20%231%3F.nxrtpackage"
            )
        );
        assert_eq!(a.bytes(), 3);
        let b = Artifact::from_json(&a.to_json()?, 3)?;
        assert_eq!(a.url(), b.url());
        assert!(Artifact::from_json(&a.to_json()?, 2).is_err());
        Ok(())
    }
    #[test]
    fn reject_substitution_duplicate_unsafe_path_and_unverifiable_files() {
        let info = listing();
        let data = serde_json::to_vec(&info).unwrap();
        for (repo, revision, name) in [
            ("org/model", "main", "other.onnx"),
            ("org/model", "main", "../model"),
            ("org/model", "main", "missing"),
            ("org/other", "main", FILE),
            (
                "org/model",
                "1111111111111111111111111111111111111111",
                FILE,
            ),
            ("org/model", "..", FILE),
            ("org/../model", "main", FILE),
        ] {
            assert!(Artifact::resolve(repo, revision, name, &data, LIMIT).is_err());
        }
        let mut duplicate = listing();
        duplicate["siblings"][0] = info["siblings"][1].clone();
        assert!(resolve(duplicate).is_err());
        for field in ["size", "lfs"] {
            let mut bad = listing();
            bad["siblings"][1][field] = serde_json::Value::Null;
            assert!(resolve(bad).is_err());
        }
        assert!(
            Artifact::resolve(
                "org/model",
                "main",
                FILE,
                &data,
                HubLimits {
                    files: 1,
                    bytes: 10
                }
            )
            .is_err()
        );
        assert!(resolve(info).is_ok());
    }

    #[test]
    fn failed_publication_preserves_offline_file() -> anyhow::Result<()> {
        let a = resolve(listing())?;
        let dir = tempfile::tempdir()?;
        let p = a.install(dir.path(), &b"abc"[..])?;
        assert_eq!(p.parent(), Some(dir.path()));
        assert_eq!(p.extension().unwrap(), "nxrtpackage");
        for bad in ["ab", "abcd", "aba"] {
            assert!(a.install(dir.path(), bad.as_bytes()).is_err());
            assert_eq!(std::fs::read(a.open(dir.path())?)?, b"abc");
            assert_eq!(std::fs::read_dir(dir.path())?.count(), 1);
        }
        std::fs::write(&p, b"bad")?;
        assert!(a.open(dir.path()).is_err());
        a.install(dir.path(), &b"abc"[..])?;
        assert_eq!(a.open(dir.path())?, p);
        Ok(())
    }
}

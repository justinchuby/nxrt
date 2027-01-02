//! An explicit file is data. Model I/O determines whether it can be executed.
mod group;
use super::{
    HubLimits, RepositoryInfo, admit_files, commit_pin, valid_file, validate_commit,
    validate_repository,
};
use anyhow::{Context, Result, ensure};
pub use group::ArtifactGroup;
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, utf8_percent_encode};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

#[derive(Debug)]
pub(crate) struct DigestMismatch(String);

impl std::fmt::Display for DigestMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "SHA-256 mismatch for {:?}; discard the transfer and retry",
            self.0
        )
    }
}

impl std::error::Error for DigestMismatch {}

const SEGMENT: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'_')
    .remove(b'.')
    .remove(b'~');

/// The caller supplies transport, credentials and a bounded response body.
pub fn metadata_url(repository: &str, revision: &str) -> Result<String> {
    validate_repository(repository)?;
    ensure!(
        !revision.is_empty()
            && revision.len() <= 255
            && !matches!(revision, "." | "..")
            && !revision.chars().any(char::is_control),
        "invalid revision for {repository}; supply a branch, tag or full commit"
    );
    Ok(format!(
        "https://huggingface.co/api/models/{repository}/revision/{}?blobs=true",
        utf8_percent_encode(revision, SEGMENT)
    ))
}

/// Serializable identity. Never accept a serialized URL or local destination.
#[derive(Serialize, Deserialize)]
struct Descriptor {
    repository: String,
    revision: String,
    filename: String,
    bytes: u64,
    sha256: String,
}

/// A single pinned artifact. A digest is mandatory for autonomous installation.
#[derive(Serialize)]
pub struct Artifact(Descriptor);

/// Same-volume download followed by verified installation in an empty slot.
/// Payload bytes exclude filesystem overhead, descriptors and other concurrent writes.
/// This is a storage check only. It provides no execution or RSS evidence.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InstallReport {
    pub download_bytes: u64,
    pub installed_bytes: u64,
    pub peak_payload_bytes: u64,
    pub available_bytes: Option<u64>,
    pub shortfall_bytes: Option<u64>,
    pub explanation: String,
}

impl InstallReport {
    pub fn to_json(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(self)?)
    }
}

impl RepositoryInfo {
    // Bound the full listing before filtering. Only selected files count
    // towards the transfer byte budget in admit_files.
    fn artifact_listing(
        listing: &[u8],
        repository: &str,
        pin: Option<&str>,
        max_files: usize,
    ) -> Result<(Self, crate::discovery::Notice)> {
        let (info, notice) = Self::parse_listing(listing, repository, pin)?;
        ensure!(
            info.siblings.len() <= max_files,
            "Hub listing exceeds {max_files} files; choose a smaller repository"
        );
        Ok((info, notice))
    }
}

impl Artifact {
    /// Recompute with a fresh host grant immediately before transfer.
    pub fn inspect_install(&self, available_bytes: Option<u64>) -> Result<InstallReport> {
        let bytes = self.bytes();
        let peak = bytes.checked_mul(2).context(
            "download and verified copy exceed the storage counter; select a smaller file",
        )?;
        let shortfall = available_bytes.map(|available| peak.saturating_sub(available));
        let space = match shortfall {
            None => "Free space unknown. Check storage before downloading.".to_owned(),
            Some(0) => {
                "Payload fits the current disk budget. Allow extra space for filesystem overhead."
                    .to_owned()
            }
            Some(missing) => format!(
                "Insufficient disk space. Free at least {missing} more bytes or choose a smaller file."
            ),
        };
        Ok(InstallReport {
            download_bytes: bytes,
            installed_bytes: bytes,
            peak_payload_bytes: peak,
            available_bytes,
            shortfall_bytes: shortfall,
            explanation: format!(
                "{bytes} bytes to download and keep. Installation needs at least {peak} bytes for the transfer and verified copy. {space}"
            ),
        })
    }

    /// Resolve an exact case-sensitive path. Unselected weights don't consume the transfer budget.
    pub fn resolve(
        repository: &str,
        revision: &str,
        name: &str,
        listing: &[u8],
        limits: HubLimits,
    ) -> Result<Self> {
        Ok(Self::resolve_listing(repository, revision, name, listing, limits)?.0)
    }

    /// JSON for native clients. Persist only the descriptor string. Recheck
    /// publisher claims on every new selection, including pinned revisions.
    pub fn review(
        repository: &str,
        revision: &str,
        name: &str,
        listing: &[u8],
        limits: HubLimits,
    ) -> Result<Vec<u8>> {
        let (artifact, notice) =
            Self::resolve_listing(repository, revision, name, listing, limits)?;
        let descriptor = serde_json::to_string(&artifact)?;
        Ok(serde_json::to_vec(
            &serde_json::json!({"descriptor": descriptor, "notice": notice}),
        )?)
    }

    fn resolve_listing(
        repository: &str,
        revision: &str,
        name: &str,
        listing: &[u8],
        limits: HubLimits,
    ) -> Result<(Self, crate::discovery::Notice)> {
        metadata_url(repository, revision)?;
        ensure!(
            valid_file(name),
            "invalid Hub file {name:?}; select a repository-relative path"
        );
        let (mut info, notice) = RepositoryInfo::artifact_listing(
            listing,
            repository,
            commit_pin(revision),
            limits.files,
        )?;
        info.siblings.retain(|f| f.rfilename == name);
        ensure!(
            info.siblings.len() == 1,
            "expected one Hub file {name:?} at {repository}@{}, found {}; check the exact filename",
            info.sha,
            info.siblings.len()
        );
        let selected = admit_files(repository, info, limits)?;
        let file = selected
            .files
            .into_iter()
            .next()
            .context("missing selected Hub artifact")?;
        let digest = file.sha256.with_context(|| format!("Hub file {name:?} has no SHA-256; supply a trusted pinned descriptor before installing"))?;
        let artifact = Self::checked(
            Descriptor {
                repository: repository.into(),
                revision: selected.commit,
                filename: file.name,
                bytes: file.bytes,
                sha256: digest,
            },
            limits.bytes,
        )?;
        Ok((artifact, notice))
    }

    /// Restore a previously admitted identity or one pinned by the application.
    pub fn from_json(data: &[u8], max_bytes: u64) -> Result<Self> {
        ensure!(
            data.len() <= 32 * 1024,
            "Hub descriptor exceeds 32 KiB; supply one pinned file"
        );
        Self::checked(
            serde_json::from_slice(data)
                .context("expected repository, revision, filename, bytes and sha256")?,
            max_bytes,
        )
    }

    fn checked(mut entry: Descriptor, max_bytes: u64) -> Result<Self> {
        validate_repository(&entry.repository)?;
        validate_commit(&entry.revision, &entry.repository)?;
        ensure!(
            valid_file(&entry.filename),
            "invalid file path {:?}; use a repository-relative path",
            entry.filename
        );
        ensure!(
            entry.bytes > 0 && entry.bytes <= max_bytes,
            "artifact has {} bytes, expected 1..={max_bytes}; choose a smaller nonempty file",
            entry.bytes
        );
        ensure!(
            entry.sha256.len() == 64 && entry.sha256.bytes().all(|c| c.is_ascii_hexdigit()),
            "invalid SHA-256 for {:?}; provide 64 hexadecimal digits",
            entry.filename
        );
        entry.sha256.make_ascii_lowercase();
        entry.revision.make_ascii_lowercase();
        Ok(Self(entry))
    }

    pub fn to_json(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(&self.0)?)
    }

    pub fn url(&self) -> String {
        let d = &self.0;
        let path = d
            .filename
            .split('/')
            .map(|s| utf8_percent_encode(s, SEGMENT).to_string())
            .collect::<Vec<_>>()
            .join("/");
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            d.repository, d.revision, path
        )
    }

    pub fn bytes(&self) -> u64 {
        self.0.bytes
    }

    /// Only a validated digest and a safe extension reach the local filesystem.
    /// Keep the extension to allow source routing of .nxrtpackage archives.
    pub fn path(&self, root: &Path) -> PathBuf {
        let ext = Path::new(&self.0.filename)
            .extension()
            .and_then(|e| e.to_str())
            .filter(|s| {
                !s.is_empty() && s.len() <= 24 && s.bytes().all(|c| c.is_ascii_alphanumeric())
            })
            .unwrap_or("bin");
        root.join(format!("{}.{}", self.0.sha256, ext.to_ascii_lowercase()))
    }

    /// The caller grants an app-private root. Verify every restored blob before use.
    pub fn open(&self, root: &Path) -> Result<PathBuf> {
        let path = self.path(root);
        self.verify(&path)?;
        Ok(path)
    }

    fn verify(&self, path: &Path) -> Result<()> {
        let name = &self.0.filename;
        let meta = fs::symlink_metadata(path).with_context(|| {
            format!("Cannot inspect installed Hub file {name:?}. Reinstall the model.")
        })?;
        ensure!(
            meta.is_file() && meta.len() == self.bytes(),
            "Invalid installed Hub file {name:?}. Expected a regular file of {} bytes. Reinstall the model.",
            self.bytes()
        );
        let file = fs::File::open(path).with_context(|| {
            format!("Cannot read installed Hub file {name:?}. Check file access.")
        })?;
        self.copy_checked(file, std::io::sink()).with_context(|| {
            format!("Cannot verify installed Hub file {name:?}. Reinstall the model.")
        })
    }

    /// Stage on the destination volume. Dropping a failed write leaves the old blob untouched.
    pub fn install(&self, root: &Path, reader: impl Read) -> Result<PathBuf> {
        fs::create_dir_all(root)
            .with_context(|| format!("create private Hub store {}", root.display()))?;
        let path = self.path(root);
        let mut stage = tempfile::NamedTempFile::new_in(root)
            .context("stage Hub file; check writable space")?;
        self.copy_checked(reader, stage.as_file_mut())?;
        stage
            .as_file()
            .sync_all()
            .context("flush staged Hub file; check available space")?;
        stage
            .persist(&path)
            .with_context(|| format!("publish verified Hub file {}", path.display()))?;
        Ok(path)
    }

    fn copy_checked(&self, mut reader: impl Read, mut writer: impl Write) -> Result<()> {
        let mut digest = Sha256::new();
        let mut buf = vec![0; 64 * 1024];
        let mut left = self.bytes();
        while left > 0 {
            let next = left.min(buf.len() as u64) as usize;
            let chunk = &mut buf[..next];
            reader.read_exact(chunk).with_context(|| {
                format!(
                    "incomplete {:?}; expected {} bytes, retry the download",
                    self.0.filename,
                    self.bytes()
                )
            })?;
            digest.update(&*chunk);
            writer
                .write_all(chunk)
                .context("write staged Hub data; check available disk space")?;
            left -= next as u64;
        }
        ensure!(
            reader.read(&mut buf[..1])? == 0,
            "Hub file {:?} exceeds {} bytes; retry the pinned download",
            self.0.filename,
            self.bytes()
        );
        ensure!(
            hex::encode(digest.finalize()) == self.0.sha256,
            DigestMismatch(self.0.filename.clone())
        );
        Ok(())
    }
}

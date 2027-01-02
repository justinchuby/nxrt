//! Pin a root artifact and its model-relative data as one immutable selection.
use super::{Artifact, Descriptor};
use crate::{HubLimits, INFO_BYTES, RepositoryInfo, admit_files, valid_file};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

/// Only the entrypoint and its exact dependencies. The host owns the trusted
/// serialized descriptor, transport and exclusive private staging directory.
#[derive(Serialize)]
pub struct ArtifactGroup {
    entry: Artifact,
    files: Vec<Artifact>,
}

impl Artifact {
    fn parent_prefix(&self) -> &str {
        self.0
            .filename
            .rfind('/')
            .map_or("", |i| &self.0.filename[..=i])
    }

    fn relative<'a>(&self, file: &'a Artifact) -> Result<&'a str> {
        let name = file
            .0
            .filename
            .strip_prefix(self.parent_prefix())
            .filter(|name| valid_file(name))
            .context("Hub dependency must be relative to the entrypoint directory")?;
        Ok(name)
    }

    fn stage_member(
        &self,
        source: &Path,
        target: &Path,
        link: impl FnOnce(&Path, &Path) -> std::io::Result<()>,
    ) -> Result<()> {
        match link(source, target) {
            Ok(()) => Ok(()),
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::Unsupported
                ) =>
            {
                // Android app sandboxes can deny link(2) inside private storage.
                // Never overwrite a colliding path, even on case-folding volumes.
                let mut output = fs::File::create_new(target)?;
                self.copy_checked(fs::File::open(source)?, &mut output)?;
                output.sync_all()?;
                Ok(())
            }
            Err(error) => Err(error.into()),
        }
    }

    /// Resolve required relative paths and minimum lengths in one immutable listing.
    /// The byte budget covers selected files including the entrypoint.
    pub fn group(
        self,
        listing: &[u8],
        requirements: &BTreeMap<String, u64>,
        limits: HubLimits,
    ) -> Result<ArtifactGroup> {
        let d = &self.0;
        let (mut info, _) = RepositoryInfo::artifact_listing(
            listing,
            &d.repository,
            Some(&d.revision),
            limits.files,
        )?;
        ensure!(
            requirements.len() < limits.files,
            "too many Hub dependencies; select a smaller model"
        );
        let prefix = self.parent_prefix();
        let mut wanted = BTreeMap::new();
        for (path, minimum) in requirements {
            ensure!(
                valid_file(path),
                "unsafe Hub dependency {path:?}; supply a relative filename"
            );
            let name = format!("{prefix}{path}");
            ensure!(
                name != d.filename,
                "Hub dependency {path:?} points to the model itself; repair the model"
            );
            wanted.insert(name, *minimum);
        }
        info.siblings
            .retain(|file| file.rfilename == d.filename || wanted.contains_key(&file.rfilename));
        let selected = admit_files(&d.repository, info, limits)?;
        ensure!(
            selected.names.contains(&d.filename),
            "pinned entrypoint {:?} missing; refresh the repository",
            d.filename
        );
        let mut files = Vec::new();
        for file in selected.files {
            let digest = file.sha256.with_context(|| {
                format!(
                    "Hub file {:?} lacks SHA-256; publish verified weights before installing",
                    file.name
                )
            })?;
            if file.name == d.filename {
                ensure!(
                    file.bytes == d.bytes && digest == d.sha256,
                    "Hub entrypoint metadata differs from the verified file; resolve the model again"
                );
                continue;
            }
            let minimum = wanted
                .remove(&file.name)
                .context("unexpected Hub dependency; check listing")?;
            ensure!(
                file.bytes >= minimum,
                "Hub dependency {:?} has {} bytes, requires at least {minimum}; repair the model",
                file.name,
                file.bytes
            );
            files.push(Artifact::checked(
                Descriptor {
                    repository: d.repository.clone(),
                    revision: d.revision.clone(),
                    filename: file.name,
                    bytes: file.bytes,
                    sha256: digest,
                },
                limits.bytes,
            )?);
        }
        if let Some(name) = wanted.keys().next() {
            anyhow::bail!(
                "missing Hub dependency {name:?} at {}; upload the referenced file or choose another revision",
                d.revision
            );
        }
        let group = ArtifactGroup { entry: self, files };
        group.validate(limits)?;
        Ok(group)
    }
}

impl ArtifactGroup {
    pub fn files(&self) -> &[Artifact] {
        &self.files
    }
    pub fn entry(&self) -> &Artifact {
        &self.entry
    }

    pub fn to_json(&self) -> Result<Vec<u8>> {
        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct Estimate<'a> {
            #[serde(flatten)]
            group: &'a ArtifactGroup,
            download_bytes: u64,
            additional_peak_bytes: u64,
        }
        // validate() bounded the sum by the total byte grant. The graph is
        // already present. Reserve all sidecars plus one complete assembly
        // in case the filesystem cannot create hard links.
        let download_bytes: u64 = self.files.iter().map(Artifact::bytes).sum();
        let additional_peak_bytes = download_bytes
            .checked_mul(2)
            .and_then(|bytes| bytes.checked_add(self.entry.bytes()))
            .context("Hub assembly exceeds the storage counter; choose a smaller selection")?;
        let data = serde_json::to_vec(&Estimate {
            group: self,
            download_bytes,
            additional_peak_bytes,
        })?;
        ensure!(
            data.len() <= INFO_BYTES,
            "Hub selection exceeds {INFO_BYTES} bytes; select fewer files"
        );
        Ok(data)
    }

    /// Restore an app-owned plan. Never treat a remote manifest as trusted digests.
    pub fn from_json(data: &[u8], limits: HubLimits) -> Result<Self> {
        #[derive(Deserialize)]
        struct Plan {
            entry: Descriptor,
            files: Vec<Descriptor>,
        }
        ensure!(
            data.len() <= INFO_BYTES,
            "Hub selection exceeds {INFO_BYTES} bytes; select fewer files"
        );
        let plan: Plan = serde_json::from_slice(data)
            .context("read saved Hub group; reinstall the selected model")?;
        let entry = Artifact::checked(plan.entry, limits.bytes)?;
        let files = plan
            .files
            .into_iter()
            .map(|d| Artifact::checked(d, limits.bytes))
            .collect::<Result<Vec<_>>>()?;
        let group = Self { entry, files };
        group.validate(limits)?;
        Ok(group)
    }

    fn members(&self) -> impl Iterator<Item = &Artifact> {
        std::iter::once(&self.entry).chain(&self.files)
    }

    fn validate(&self, limits: HubLimits) -> Result<()> {
        ensure!(
            self.files.len() < limits.files,
            "Hub selection exceeds {} files; select fewer files",
            limits.files
        );
        let mut remaining = limits.bytes;
        let mut names = BTreeSet::new();
        for file in self.members() {
            ensure!(
                file.0.repository == self.entry.0.repository
                    && file.0.revision == self.entry.0.revision,
                "mixed Hub repository or revision; reinstall from one pinned snapshot"
            );
            remaining = remaining
                .checked_sub(file.bytes())
                .context("Hub selection exceeds total byte limit; choose smaller files")?;
            let name = self.entry.relative(file)?;
            ensure!(
                names.insert(name),
                "duplicate Hub file {name:?}; select each file once"
            );
        }
        for name in &names {
            for (slash, _) in name.match_indices('/') {
                ensure!(
                    !names.contains(&name[..slash]),
                    "Hub file and directory collide at {name:?}; select distinct paths"
                );
            }
        }
        Ok(())
    }

    /// Publish a fresh directory atomically. Inputs are verified blobs installed
    /// under root. Budget one extra copy on filesystems that deny hard links.
    /// Callers grant exclusive access to this private root while publishing.
    pub fn publish(&self, root: &Path) -> Result<PathBuf> {
        let dest = root.join("assembly");
        ensure!(
            !dest.try_exists()?,
            "Hub assembly already installed; use a fresh private staging directory"
        );
        let stage = tempfile::tempdir_in(root)
            .context("create Hub assembly stage; check storage permissions")?;
        for member in self.members() {
            let source = member.open(root)?;
            let target = stage.path().join(self.entry.relative(member)?);
            fs::create_dir_all(target.parent().context("missing Hub parent directory")?)?;
            member
                .stage_member(&source, &target, |src, dst| fs::hard_link(src, dst))
                .with_context(|| {
                    format!(
                        "assemble {:?}; check space and distinct filenames",
                        member.0.filename
                    )
                })?;
        }
        fs::rename(stage.path(), &dest).context("publish Hub assembly; check writable storage")?;
        Ok(dest.join(self.entry.relative(&self.entry)?))
    }

    /// Verify the actual files used by the loader, independent of the blob cache.
    /// Keep the root private and immutable for the lifetime of any mappings.
    pub fn open(&self, root: &Path) -> Result<PathBuf> {
        let dest = root.join("assembly");
        for member in self.members() {
            let name = self.entry.relative(member)?;
            let mut path = dest.clone();
            for component in name.split('/') {
                let meta = fs::symlink_metadata(&path).with_context(|| {
                    format!(
                        "Cannot inspect parent of Hub file {:?}. Reinstall the model.",
                        member.0.filename
                    )
                })?;
                ensure!(
                    meta.is_dir(),
                    "Invalid parent of Hub file {:?}. Reinstall the model.",
                    member.0.filename
                );
                path.push(component);
            }
            member.verify(&path)?;
        }
        Ok(dest.join(self.entry.relative(&self.entry)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};
    const LIMITS: HubLimits = HubLimits { bytes: 9, files: 4 };

    fn listing() -> Value {
        let record = |name: &str, bytes: &[u8]| {
            json!({"rfilename":name,"size":bytes.len(),
            "lfs":{"size":bytes.len(),"sha256":hex::encode(Sha256::digest(bytes))}})
        };
        json!({"sha":"a".repeat(40),"id":"org/repo","siblings":[
            record("dir/m.onnx",b"model"), record("dir/sub/data",b"1234"), record("other",b"ignored")]})
    }

    fn plan(info: Value, need: u64) -> Result<ArtifactGroup> {
        Artifact::resolve(
            "org/repo",
            "main",
            "dir/m.onnx",
            &serde_json::to_vec(&listing())?,
            LIMITS,
        )?
        .group(
            &serde_json::to_vec(&info)?,
            &BTreeMap::from([("sub/data".into(), need)]),
            LIMITS,
        )
    }

    #[test]
    fn listing_limits_apply_before_selection_and_bytes_after_selection() -> Result<()> {
        let data = serde_json::to_vec(&listing())?;
        let resolve = |limits| Artifact::resolve("org/repo", "main", "dir/m.onnx", &data, limits);
        let requirements = BTreeMap::from([("sub/data".into(), 4)]);
        let exact = HubLimits { files: 3, bytes: 9 };
        let tight = HubLimits { files: 2, ..exact };
        // Two selected files fit, but the unrelated third file still counts.
        assert!(resolve(tight).is_err());
        assert!(resolve(exact)?.group(&data, &requirements, tight).is_err());
        let entry = resolve(HubLimits { bytes: 5, ..exact })?;
        let group = entry.group(&data, &requirements, exact)?;
        assert_eq!(group.files().len(), 1);
        assert!(
            resolve(exact)?
                .group(&data, &requirements, HubLimits { bytes: 8, ..exact })
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn missing_corrupt_and_substituted_files_never_publish() -> Result<()> {
        let group = plan(listing(), 4)?;
        let root = tempfile::tempdir()?;
        let dir = root.path();
        group.entry().install(dir, &b"model"[..])?;
        assert!(group.publish(dir).is_err());
        assert!(!dir.join("assembly").exists());
        let data = group.files()[0].install(dir, &b"1234"[..])?;
        fs::write(&data, b"9999")?;
        assert!(group.publish(dir).is_err());
        assert!(!dir.join("assembly").exists());
        fs::write(&data, b"1234")?;
        let graph = group.publish(dir)?;
        assert!(group.publish(dir).is_err());
        assert_eq!(graph, dir.join("assembly/m.onnx"));
        fs::remove_file(data)?;
        let report: Value = serde_json::from_slice(&group.to_json()?)?;
        assert_eq!(report["downloadBytes"], 4);
        assert_eq!(report["additionalPeakBytes"], 13);
        let saved = ArtifactGroup::from_json(&group.to_json()?, LIMITS)?;
        assert_eq!(saved.open(dir)?, graph);
        let weights = dir.join("assembly/sub/data");
        assert_eq!(fs::read(&weights)?, b"1234");
        let check_invalid = || {
            let error = format!("{:#}", saved.open(dir).unwrap_err());
            assert!(
                error.contains("dir/sub/data") && error.contains("Reinstall"),
                "{error}"
            );
            assert!(!error.contains(&dir.display().to_string()));
        };
        fs::write(&weights, b"0000")?;
        check_invalid();
        fs::write(&weights, b"0")?;
        check_invalid();
        fs::remove_file(&weights)?;
        check_invalid();
        fs::remove_dir(dir.join("assembly/sub"))?;
        check_invalid();
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn offline_assembly_rejects_redirected_companions_even_with_matching_bytes() -> Result<()> {
        use std::os::unix::fs::symlink;

        let group = plan(listing(), 4)?;
        let root = tempfile::tempdir()?;
        let dir = root.path();
        group.entry().install(dir, &b"model"[..])?;
        let blob = group.files()[0].install(dir, &b"1234"[..])?;
        group.publish(dir)?;
        let parent = dir.join("assembly/sub");
        let weights = parent.join("data");
        fs::remove_file(&weights)?;
        symlink(&blob, &weights)?;
        assert!(group.open(dir).is_err());

        fs::remove_file(&weights)?;
        fs::remove_dir(&parent)?;
        let other = tempfile::tempdir()?;
        fs::copy(blob, other.path().join("data"))?;
        symlink(other.path(), parent)?;
        let error = group.open(dir).unwrap_err().to_string();
        assert!(error.contains("dir/sub/data"));
        Ok(())
    }

    #[test]
    fn sandbox_copy_checks_digest_and_never_overwrites() -> Result<()> {
        let group = plan(listing(), 4)?;
        let weight = &group.files()[0];
        let dir = tempfile::tempdir()?;
        let source = weight.install(dir.path(), &b"1234"[..])?;
        let target = dir.path().join("w");
        let denied = |_: &Path, _: &Path| Err(std::io::ErrorKind::PermissionDenied.into());
        weight.stage_member(&source, &target, denied)?;
        fs::write(&source, b"bad!")?;
        assert!(weight.stage_member(&source, &target, denied).is_err());
        assert_eq!(fs::read(&target)?, b"1234");
        assert!(
            weight
                .stage_member(&source, &dir.path().join("other"), denied)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn reject_incomplete_or_mixed_plans() -> Result<()> {
        assert!(plan(listing(), 5).is_err());
        for (key, value) in [("rfilename", json!("different")), ("lfs", Value::Null)] {
            let mut info = listing();
            info["siblings"][1][key] = value;
            assert!(plan(info, 4).is_err());
        }
        let mut info = listing();
        info["siblings"][0]["lfs"]["sha256"] = json!("b".repeat(64));
        assert!(plan(info, 4).is_err());
        let group = plan(listing(), 4)?;
        assert!(
            ArtifactGroup::from_json(&group.to_json()?, HubLimits { bytes: 8, ..LIMITS }).is_err()
        );
        for (key, value) in [
            ("filename", "dir/../other"),
            ("filename", "other"),
            ("filename", "dir/m.onnx"),
            ("repository", "org/other"),
            ("revision", &"b".repeat(40)),
        ] {
            let mut saved: Value = serde_json::from_slice(&group.to_json()?)?;
            saved["files"][0][key] = json!(value);
            assert!(ArtifactGroup::from_json(&serde_json::to_vec(&saved)?, LIMITS).is_err());
        }
        Ok(())
    }
}

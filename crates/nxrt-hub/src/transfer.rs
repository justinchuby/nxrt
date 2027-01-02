//! Resumption for immutable, digest-pinned artifacts. The host owns HTTP and a
//! private cache directory. Only Artifact::install may publish a completed file.
use crate::Artifact;
use anyhow::{Context, Result, ensure};
use std::fs::{self, File};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Return the starting byte of an identity-encoded response to an open-ended
/// request. A full response restarts at zero. A partial one must cover the
/// entire remaining interval of the immutable artifact.
pub fn response_offset(
    total: u64,
    requested: u64,
    status: u32,
    range: Option<&str>,
) -> Result<u64> {
    match status {
        200 if range.is_none() => Ok(0),
        206 if requested < total => {
            let expected = format!("bytes {requested}-{}/{total}", total - 1);
            ensure!(
                range == Some(expected.as_str()),
                "invalid Hub Content-Range; expected {expected}, retry the pinned revision"
            );
            Ok(requested)
        }
        _ => anyhow::bail!(
            "unexpected Hub HTTP {status}; require a complete 200 response or a matching 206 Content-Range"
        ),
    }
}

/// A single-writer transfer. Dropping it pauses without publishing.
/// The cache may be evicted while no transfers are active.
pub struct Transfer {
    artifact: Artifact,
    file: File,
    offset: u64,
    writing: bool,
}

impl Transfer {
    /// The cache must be private and free of concurrent external mutations.
    /// The digest and expected length identify a prefix across restarts.
    pub fn begin(artifact: Artifact, cache: &Path) -> Result<Self> {
        fs::create_dir_all(cache).context("create Hub transfer cache; check write permission")?;
        let path = artifact
            .path(cache)
            .with_added_extension(format!("{}.part", artifact.bytes()));
        // Check the directory entry itself, even for a cache URL ending in '/'.
        let directory = path
            .parent()
            .context("provide a private Hub transfer directory")?;
        ensure!(
            fs::symlink_metadata(directory)
                .context("inspect Hub transfer cache; check directory permissions")?
                .is_dir(),
            "expected a private Hub transfer directory, not a link; discard the stale download"
        );
        if let Ok(meta) = fs::symlink_metadata(&path) {
            ensure!(
                meta.is_file(),
                "expected a regular Hub partial file; clear the transfer cache"
            );
        }
        let mut file = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .context("open Hub partial file; check cache permissions and free space")?;
        file.try_lock().context("cannot lock Hub partial file; finish the other transfer or choose a private local cache")?;
        // Only immutable published blobs may share an inode. Resuming, restarting
        // or cleaning up a partial mutates the open file in place.
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let meta = file.metadata().context("inspect locked Hub partial file")?;
            ensure!(
                meta.is_file() && meta.nlink() == 1,
                "expected an unshared Hub partial file; discard the stale download and retry"
            );
        }
        let mut offset = file.seek(SeekFrom::End(0))?;
        if offset > artifact.bytes() {
            file.set_len(0)?;
            file.rewind()?;
            offset = 0;
        }
        Ok(Self {
            artifact,
            file,
            offset,
            writing: false,
        })
    }

    /// Request bytes from this offset. At the expected size, finish directly.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Accept exactly one identity-encoded body. A server ignoring Range must
    /// supply the whole file. Never append a full response to an old prefix.
    pub fn accept(&mut self, status: u32, range: Option<&str>) -> Result<()> {
        ensure!(
            !self.writing && self.offset < self.artifact.bytes(),
            "unexpected Hub response; start a new transfer or finish the complete file"
        );
        let start = response_offset(self.artifact.bytes(), self.offset, status, range)?;
        if start != self.offset {
            self.file.set_len(0)?;
            self.file.rewind()?;
            self.offset = 0;
        }
        self.writing = true;
        Ok(())
    }

    pub fn append(&mut self, chunk: &[u8]) -> Result<()> {
        ensure!(
            self.writing,
            "validate the Hub response before writing its body"
        );
        ensure!(
            chunk.len() as u64 <= self.artifact.bytes() - self.offset,
            "Hub response exceeds the pinned length; retry the selected revision"
        );
        self.writing = false;
        self.file
            .write_all(chunk)
            .context("write Hub transfer; check free disk space and resume")?;
        self.offset += chunk.len() as u64;
        self.writing = true;
        Ok(())
    }

    /// Verify the entire file including any restored prefix. Keep a complete
    /// transfer for retry on a publishing I/O error. Reset corrupt content.
    pub fn finish(mut self, root: &Path) -> Result<PathBuf> {
        ensure!(
            self.offset == self.artifact.bytes(),
            "incomplete Hub response ({} of {} bytes); resume the download",
            self.offset,
            self.artifact.bytes()
        );
        self.file.rewind()?;
        let result = self.artifact.install(root, &mut self.file);
        if result.is_ok()
            || result
                .as_ref()
                .is_err_and(|e| e.is::<crate::artifact::DigestMismatch>())
        {
            // Keep the locked inode stable across writers. Publication has
            // already succeeded or failed, so cleanup must not change it.
            let _ = self.file.set_len(0);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn pin(data: &[u8]) -> Artifact {
        let descriptor = serde_json::json!({
            "repository":"org/demo","filename":"model.onnx","revision":"a".repeat(40),
            "bytes":data.len(),"sha256":hex::encode(Sha256::digest(data))
        });
        Artifact::from_json(descriptor.to_string().as_bytes(), 32).unwrap()
    }

    #[cfg(unix)]
    #[test]
    fn linked_partials_cannot_mutate_a_working_install() -> Result<()> {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir()?;
        let cache = dir.path().join(".transfers");
        fs::create_dir(&cache)?;
        let old = pin(b"working");
        let installed = old.install(dir.path(), &b"working"[..])?;
        let next = pin(b"new");
        let partial = next.path(&cache).with_added_extension("3.part");

        // An oversized prefix is truncated by begin, before HTTP validation.
        match fs::hard_link(&installed, &partial) {
            Ok(()) => {
                let attempt = Transfer::begin(pin(b"new"), &cache);
                assert_eq!(fs::read(&installed)?, b"working");
                assert!(attempt.is_err());
                fs::remove_file(&partial)?;
            }
            // Some Android sandboxes prohibit creating hard links altogether.
            #[cfg(target_os = "android")]
            Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => {
                assert!(!partial.try_exists()?);
                assert_eq!(fs::read(&installed)?, b"working");
            }
            Err(error) => return Err(error).context("create a hard-linked partial"),
        }
        symlink(&installed, &partial).context("create a symlinked partial")?;
        assert!(Transfer::begin(pin(b"new"), &cache).is_err());
        fs::remove_file(&partial)?;
        fs::remove_dir(&cache)?;

        let other = tempfile::tempdir()?;
        symlink(other.path(), &cache).context("create a symlinked cache")?;
        assert!(Transfer::begin(pin(b"new"), &cache).is_err());
        assert!(Transfer::begin(pin(b"new"), &cache.join("")).is_err());
        assert!(fs::read_dir(other.path())?.next().is_none());
        fs::remove_file(&cache)?;

        let mut retry = Transfer::begin(next, &cache)?;
        retry.accept(200, None)?;
        retry.append(b"new")?;
        assert_eq!(fs::read(retry.finish(dir.path())?)?, b"new");
        assert_eq!(fs::read(old.open(dir.path())?)?, b"working");
        Ok(())
    }

    #[test]
    fn interruption_resume_and_publication() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("cache");
        let start = || Transfer::begin(pin(b"abcdef"), &cache).unwrap();
        let mut t = start();
        assert!(Transfer::begin(pin(b"abcdef"), &cache).is_err());
        assert!(t.append(b"oops").is_err());
        t.accept(200, None).unwrap();
        t.append(b"abc").unwrap();
        assert!(t.finish(dir.path()).is_err());
        assert!(pin(b"abcdef").open(dir.path()).is_err());
        assert_eq!(Transfer::begin(pin(b"abcdeg"), &cache).unwrap().offset(), 0);
        let mut t = start();
        assert_eq!(t.offset(), 3);
        for status in [401, 403, 429, 416] {
            assert!(t.accept(status, None).is_err());
        }
        for stale in ["bytes 0-5/6", "bytes 3-4/6", "bytes 3-5/9"] {
            assert!(t.accept(206, Some(stale)).is_err());
        }
        t.accept(206, Some("bytes 3-5/6")).unwrap();
        assert!(t.append(b"defg").is_err());
        t.append(b"def").unwrap();
        drop(t);
        let blocked = dir.path().join("not-a-directory");
        fs::write(&blocked, b"x").unwrap();
        assert!(start().finish(&blocked).is_err());
        assert_eq!(start().offset(), 6);
        let path = start().finish(dir.path()).unwrap();
        assert_eq!(fs::read(path).unwrap(), b"abcdef");
        assert_eq!(start().offset(), 0);
    }

    #[test]
    fn corrupt_prefix_and_ignored_range_preserve_existing_install() {
        let dir = tempfile::tempdir().unwrap();
        let start = || Transfer::begin(pin(b"abc"), dir.path()).unwrap();
        let installed = pin(b"abc").install(dir.path(), &b"abc"[..]).unwrap();
        let mut t = start();
        t.accept(200, None).unwrap();
        t.append(b"x").unwrap();
        drop(t);
        let mut t = start();
        t.accept(206, Some("bytes 1-2/3")).unwrap();
        t.append(b"bc").unwrap();
        assert!(t.finish(dir.path()).is_err());
        assert_eq!(fs::read(installed).unwrap(), b"abc");
        let mut t = start();
        assert_eq!(t.offset(), 0);
        t.accept(200, None).unwrap();
        t.append(b"x").unwrap();
        drop(t);
        let mut t = start();
        t.accept(200, None).unwrap();
        assert_eq!(t.offset(), 0);
        t.append(b"abc").unwrap();
        t.finish(dir.path()).unwrap();
    }
}

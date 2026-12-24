//! Keep archive parsing and logical member resolution at package ingress.
use crate::{ModelIoError, Result};
use nxrt_loader::{LoaderError, PackageMembers};
use onnx_model_package::archive::{Limits, PackageArchive};
use std::{
    fs::File,
    path::Path,
    sync::{Arc, Mutex},
};

pub(crate) struct Members {
    file: Arc<File>,
    archive: Mutex<PackageArchive<File>>,
}
impl std::fmt::Debug for Members {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Members").finish_non_exhaustive()
    }
}

fn name(path: &Path) -> std::result::Result<String, LoaderError> {
    let mut parts = Vec::new();
    for part in path.components() {
        let std::path::Component::Normal(segment) = part else {
            return Err(LoaderError::ExternalDataPath {
                path: path.display().to_string(),
                reason: "use a package-relative file name",
            });
        };
        parts.push(segment.to_str().ok_or_else(|| {
            LoaderError::GraphBuild(format!("use UTF-8 package paths, got {}", path.display()))
        })?);
    }
    Ok(parts.join("/"))
}

fn load_error(e: onnx_model_package::PackageError) -> LoaderError {
    LoaderError::GraphBuild(format!("read package member: {e}"))
}

impl Members {
    pub(crate) fn open(file: File) -> Result<Self> {
        let handle = file.try_clone()?;
        let archive = PackageArchive::open(file, Limits::default())
            .map_err(|e| ModelIoError::InvalidArgument(e.to_string()))?;
        Ok(Self {
            file: Arc::new(handle),
            archive: Mutex::new(archive),
        })
    }

    fn lock(
        &self,
    ) -> std::result::Result<std::sync::MutexGuard<'_, PackageArchive<File>>, LoaderError> {
        self.archive.lock().map_err(|_| {
            LoaderError::GraphBuild("package reader failed, reopen the package".into())
        })
    }

    pub(crate) fn contains(&self, path: &str) -> Result<bool> {
        let archive = self
            .lock()
            .map_err(|e| ModelIoError::InvalidArgument(e.to_string()))?;
        Ok(archive.contains(path))
    }
}

impl PackageMembers for Members {
    fn read(&self, path: &Path, limit: u64) -> std::result::Result<Vec<u8>, LoaderError> {
        self.lock()?.read(&name(path)?, limit).map_err(load_error)
    }

    fn stored_length(&self, path: &Path) -> std::result::Result<u64, LoaderError> {
        self.lock()?
            .stored_range_unverified_full(&name(path)?)
            .map(|r| r.end - r.start)
            .map_err(load_error)
    }

    fn verified_region(&self, path: &Path) -> std::result::Result<(Arc<File>, u64), LoaderError> {
        let name = name(path)?;
        let mut archive = self.lock()?;
        let span = archive
            .stored_range_unverified_full(&name)
            .map_err(load_error)?;
        archive.verify(&name).map_err(load_error)?;
        Ok((self.file.clone(), span.start))
    }
}

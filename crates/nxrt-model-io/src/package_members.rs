//! Keep archive parsing and logical member resolution at package ingress.
use crate::{ModelIoError, Result};
use nxrt_loader::{
    ExternalMappingAdmission, LoaderError, OnnxLoadLimits, PackageGraphs, PackageMembers,
    PackageRoot, WeightStore,
};
use onnx_model_package::archive::{Limits, PackageArchive};
use onnx_model_package::{ModelPackage, SelectionRequest};
use std::{
    fs::File,
    path::Path,
    sync::{Arc, Mutex},
};

/// Open a source graph and its external weights from a manifest directory or ZIP.
/// Passing no component selects the manifest's default model. This does not
/// interpret workflow metadata, tokenizer declarations or execution options.
/// Keep the selected files immutable for the lifetime of all mapped views.
pub fn open_package_graph(
    path: &Path,
    component: Option<&str>,
    request: &SelectionRequest,
    limits: &OnnxLoadLimits,
    admission: Option<Arc<dyn ExternalMappingAdmission>>,
) -> Result<(onnx_std::ir::Graph, Arc<WeightStore>)> {
    let root = path.canonicalize()?;
    let limit = limits.text_bytes.get() as u64;
    let invalid = |e: onnx_model_package::PackageError| {
        ModelIoError::InvalidArgument(format!("select graph in {}: {e}", path.display()))
    };
    let (source, model) = if root.is_dir() {
        let package = ModelPackage::open_bounded(&root, limit).map_err(invalid)?;
        let name = match component {
            Some(name) => name,
            None => package.manifest().model_component_name().map_err(invalid)?,
        };
        let selected = package.select_index(name, request).map_err(invalid)?;
        (
            PackageRoot::Directory(root.into()),
            selected.model_path().map_err(invalid)?,
        )
    } else if root.is_file() {
        let members = Members::open(File::open(&root)?)?;
        let member = members
            .lock()
            .map_err(|e| ModelIoError::InvalidArgument(e.to_string()))?
            .select_graph(component, request, limit)
            .map_err(invalid)?;
        let model = root.join(member);
        (
            PackageRoot::Members {
                label: root.into(),
                source: Arc::new(members),
            },
            model,
        )
    } else {
        return Err(ModelIoError::InvalidArgument(format!(
            "expected a package directory or regular archive file at {}",
            path.display()
        )));
    };
    PackageGraphs::new(source, admission)
        .source(&model, &[], limits)
        .map_err(|e| ModelIoError::InvalidArgument(format!("load {}: {e}", model.display())))
}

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

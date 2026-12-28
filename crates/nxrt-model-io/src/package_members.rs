//! Keep archive parsing and logical member resolution at package ingress.
use crate::{ModelIoError, Result};
use nxrt_loader::{
    ExternalMappingAdmission, LoaderError, OnnxLoadLimits, PackageGraphs, PackageMembers,
    PackageRoot, WeightStore,
};
use onnx_model_package::archive::{Limits, PackageArchive};
use onnx_model_package::{
    ArchiveGraphIndex, ModelPackage, PackageError, PreparedProfile, PreparedSelection,
    PreparedTarget, SelectedVariantIndex, SelectionRequest,
};
use onnx_std::ir::Graph;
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
) -> Result<(Graph, Arc<WeightStore>)> {
    let (graph, weights, _) =
        open_package_graph_with_artifacts(path, component, request, limits, admission)?;
    Ok((graph, weights))
}

/// Optional prepared artifacts from the exact variant that supplied a graph.
/// Retains the admitted index and, for ZIPs, the same open archive. The host
/// can defer member access until a particular tensor stage needs preparation.
pub struct GraphArtifacts(Source);

enum Source {
    Directory(Box<SelectedVariantIndex>),
    Archive(Box<ArchiveGraphIndex>, Arc<Members>),
}

impl GraphArtifacts {
    /// Inspect the pinned index without reading any prepared member.
    pub fn has_prepared_profile(&self, profile: &PreparedProfile) -> Result<bool> {
        match &self.0 {
            Source::Directory(index) => index.has_prepared_profile(profile),
            Source::Archive(index, _) => index.has_prepared_profile(profile),
        }
        .map_err(|e| ModelIoError::InvalidArgument(format!("check prepared graph profile: {e}")))
    }

    /// Derive the target independently from the graph, weights and live
    /// configuration. The host must authorize the exact bytes for this target.
    pub fn load_prepared(
        &self,
        target: &PreparedTarget,
        byte_limit: u64,
        approve: impl FnOnce(&PreparedTarget, &[u8]) -> bool,
    ) -> Result<PreparedSelection> {
        match &self.0 {
            Source::Directory(index) => index.load_prepared(target, byte_limit, approve),
            Source::Archive(index, source) => index.load_prepared(
                target,
                byte_limit,
                |name, limit| {
                    source
                        .lock()
                        .map_err(|e| PackageError::Invalid(e.to_string()))?
                        .read(name, limit)
                },
                approve,
            ),
        }
        .map_err(|e| ModelIoError::InvalidArgument(format!("load prepared graph artifact: {e}")))
    }

    /// For file-based consumers, stage a matching artifact without allocating
    /// its payload in memory. Create a fresh private read/write file on demand,
    /// remove it on failure and only publish the returned, rewound file. Neither
    /// creation nor host approval runs under the archive lock.
    pub fn stage_prepared(
        &self,
        target: &PreparedTarget,
        byte_limit: u64,
        create: impl FnOnce() -> std::io::Result<File>,
        approve: impl FnOnce(&PreparedTarget, &mut dyn std::io::Read) -> std::io::Result<bool>,
    ) -> Result<PreparedSelection<File>> {
        match &self.0 {
            Source::Directory(index) => index.stage_prepared(target, byte_limit, create, approve),
            Source::Archive(index, source) => index.stage_prepared(
                target,
                byte_limit,
                create,
                |name, limit, file| {
                    source
                        .lock()
                        .map_err(|e| PackageError::Invalid(e.to_string()))?
                        .copy(name, limit, file)
                },
                approve,
            ),
        }
        .map_err(|e| ModelIoError::InvalidArgument(format!("stage prepared graph artifact: {e}")))
    }
}

/// Bind the selected source and keep its artifact index for later use.
/// No archive lock spans host approval. Keep the selected files immutable
/// until all consumers, including lazy stage builders, have finished.
pub fn open_package_graph_with_artifacts(
    path: &Path,
    component: Option<&str>,
    request: &SelectionRequest,
    limits: &OnnxLoadLimits,
    admission: Option<Arc<dyn ExternalMappingAdmission>>,
) -> Result<(Graph, Arc<WeightStore>, GraphArtifacts)> {
    let root = path.canonicalize()?;
    let limit = limits.text_bytes.get() as u64;
    let invalid = |e: onnx_model_package::PackageError| {
        ModelIoError::InvalidArgument(format!("select graph in {}: {e}", path.display()))
    };
    let load = |source, model: &Path| {
        PackageGraphs::new(source, admission)
            .source(model, &[], limits)
            .map_err(|e| ModelIoError::InvalidArgument(format!("load {}: {e}", model.display())))
    };
    if root.is_dir() {
        let package = ModelPackage::open_bounded(&root, limit).map_err(invalid)?;
        let name = match component {
            Some(name) => name,
            None => package.manifest().model_component_name().map_err(invalid)?,
        };
        let selected = package.select_index(name, request).map_err(invalid)?;
        let (graph, weights) = load(
            PackageRoot::Directory(root.into()),
            &selected.model_path().map_err(invalid)?,
        )?;
        Ok((
            graph,
            weights,
            GraphArtifacts(Source::Directory(Box::new(selected))),
        ))
    } else if root.is_file() {
        let members = Arc::new(Members::open(File::open(&root)?)?);
        let selected = members
            .lock()
            .map_err(|e| ModelIoError::InvalidArgument(e.to_string()))?
            .select_graph_index(component, request, limit)
            .map_err(invalid)?;
        let model = root.join(selected.model_member());
        let (graph, weights) = load(
            PackageRoot::Members {
                label: root.into(),
                source: members.clone(),
            },
            &model,
        )?;
        Ok((
            graph,
            weights,
            GraphArtifacts(Source::Archive(Box::new(selected), members)),
        ))
    } else {
        Err(ModelIoError::InvalidArgument(format!(
            "expected a package directory or regular archive file at {}",
            path.display()
        )))
    }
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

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
    path::{Path, PathBuf},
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
    /// Candidate graph identities in the pinned index. No member reads.
    pub fn prepared_candidates(
        &self,
        profile: &PreparedProfile,
    ) -> Result<onnx_model_package::PreparedCandidates<'_>> {
        match &self.0 {
            Source::Directory(index) => index.prepared_candidates(profile),
            Source::Archive(index, _) => index.prepared_candidates(profile),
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
    let mut source = PackageSource::open(path, limits)?;
    let (model, artifacts) = source.select_graph(component, request)?;
    let (graph, weights) = PackageGraphs::new(source.graph_root(), admission)
        .source(&model, &[], limits)
        .map_err(|e| ModelIoError::InvalidArgument(format!("load {}: {e}", model.display())))?;
    Ok((graph, weights, artifacts))
}

/// One admitted directory or pinned archive. Graph reads and optional
/// manifest selections use the same source and the original document limit.
pub struct PackageSource {
    pub(crate) root: PathBuf,
    pub(crate) archive: Option<Arc<Members>>,
    directory_index: Option<ModelPackage>,
    document_limit: u64,
}

impl PackageSource {
    pub(crate) fn open(path: &Path, limits: &OnnxLoadLimits) -> Result<Self> {
        let root = path.canonicalize()?;
        let archive = if root.is_dir() {
            None
        } else if root.is_file() {
            Some(Arc::new(Members::open(File::open(&root)?)?))
        } else {
            return Err(ModelIoError::InvalidArgument(format!(
                "expected a package directory or regular archive file at {}",
                path.display()
            )));
        };
        Ok(Self {
            root,
            archive,
            directory_index: None,
            document_limit: limits.text_bytes.get() as u64,
        })
    }

    /// Bind a shared mapping scope without reopening the package.
    pub fn graph_root(&self) -> PackageRoot {
        match &self.archive {
            None => PackageRoot::Directory(self.root.as_path().into()),
            Some(source) => PackageRoot::Members {
                label: self.root.as_path().into(),
                source: source.clone(),
            },
        }
    }

    /// Select the optional artifact index for an invoked workflow component.
    /// An explicit manifest selection must name the same graph as the workflow.
    pub fn component_artifacts(
        &mut self,
        assets: &crate::PipelineAssets,
        component: &str,
        request: &SelectionRequest,
    ) -> Result<GraphArtifacts> {
        let expected = assets.directory.model_paths.get(component).ok_or_else(|| {
            ModelIoError::InvalidArgument(format!(
                "component {component:?} has no invoked ONNX graph, select a graph in this workflow"
            ))
        })?;
        let (path, artifacts) = self.select_graph(Some(component), request)?;
        if &path != expected {
            return Err(ModelIoError::InvalidArgument(format!(
                "manifest component {component:?} selects '{}' but the workflow invokes '{}', select a variant for the declared graph",
                path.display(),
                expected.display()
            )));
        }
        Ok(artifacts)
    }

    fn select_graph(
        &mut self,
        component: Option<&str>,
        request: &SelectionRequest,
    ) -> Result<(PathBuf, GraphArtifacts)> {
        let invalid = |e: PackageError| {
            ModelIoError::InvalidArgument(format!("select graph in {}: {e}", self.root.display()))
        };
        if let Some(members) = &self.archive {
            let selected = members
                .lock()
                .map_err(|e| ModelIoError::InvalidArgument(e.to_string()))?
                .select_graph_index(component, request, self.document_limit)
                .map_err(invalid)?;
            Ok((
                self.root.join(selected.model_member()),
                GraphArtifacts(Source::Archive(Box::new(selected), members.clone())),
            ))
        } else {
            let package = match &self.directory_index {
                Some(package) => package,
                None => self.directory_index.insert(
                    ModelPackage::open_bounded(&self.root, self.document_limit).map_err(invalid)?,
                ),
            };
            let name = match component {
                Some(name) => name,
                None => package.manifest().model_component_name().map_err(invalid)?,
            };
            let selected = package.select_index(name, request).map_err(invalid)?;
            Ok((
                selected.model_path().map_err(invalid)?,
                GraphArtifacts(Source::Directory(Box::new(selected))),
            ))
        }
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

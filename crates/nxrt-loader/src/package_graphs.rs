//! One external mapping scope across source-preserving and executable graphs.
use super::*;

/// Read logical files from one pinned, immutable package. Paths are relative
/// to the package. Reserve the logical payload size before verifying its
/// bytes. The returned region must belong to the same file as the index.
pub trait PackageMembers: std::fmt::Debug + Send + Sync {
    fn read(&self, path: &Path, limit: u64) -> Result<Vec<u8>, LoaderError>;
    fn stored_length(&self, path: &Path) -> Result<u64, LoaderError>;
    fn verified_region(&self, path: &Path) -> Result<(Arc<std::fs::File>, u64), LoaderError>;
}

#[derive(Debug, Clone)]
pub enum PackageRoot {
    Directory(Arc<Path>),
    Members {
        label: Arc<Path>,
        source: Arc<dyn PackageMembers>,
    },
}

impl PackageRoot {
    pub(crate) fn label(&self) -> &Path {
        match self {
            Self::Directory(root) => root,
            Self::Members { label, .. } => label,
        }
    }

    pub(crate) fn relative<'a>(&self, path: &'a Path) -> Result<&'a Path, LoaderError> {
        path.strip_prefix(self.label()).map_err(|_| LoaderError::ExternalDataPath {
            path: path.display().to_string(),
            reason: "external weight escapes package root, include the payload inside the package",
        })
    }
}

/// Load graphs from one immutable package. Reuse each canonical
/// payload and its grant across components. Drop this object after binding
/// the sessions. Graph-specific initializer names never enter the shared set.
pub struct PackageGraphs {
    root: PackageRoot,
    shared: WeightStore,
    admission: Option<Arc<dyn ExternalMappingAdmission>>,
}

impl PackageGraphs {
    pub fn new(root: PackageRoot, admission: Option<Arc<dyn ExternalMappingAdmission>>) -> Self {
        let mut shared = admission
            .clone()
            .map_or_else(WeightStore::new, WeightStore::with_mapping_admission);
        shared.package_root = Some(root.clone());
        Self {
            root,
            shared,
            admission,
        }
    }

    /// Preserve original ports, functions and opsets for a later lowering pass.
    pub fn source(
        &mut self,
        path: &Path,
        files: &[KeyedWeightFile],
        limits: &OnnxLoadLimits,
    ) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
        self.load(path, files, FunctionLoading::Preserve, limits)
    }

    /// Prepare and infer a regular tensor graph before session construction.
    pub fn executable(
        &mut self,
        path: &Path,
        files: &[KeyedWeightFile],
        limits: &OnnxLoadLimits,
    ) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
        self.load(path, files, FunctionLoading::InlineAll, limits)
    }

    fn load(
        &mut self,
        path: &Path,
        files: &[KeyedWeightFile],
        mode: FunctionLoading<'_>,
        limits: &OnnxLoadLimits,
    ) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
        let (path, bytes) = match &self.root {
            PackageRoot::Directory(_) => {
                let path = path.canonicalize().map_err(|source| LoaderError::Io {
                    path: path.to_owned(),
                    source,
                })?;
                self.root.relative(&path)?;
                if !path.is_file() {
                    return Err(LoaderError::GraphBuild(format!(
                        "expected a regular package graph file at {}",
                        path.display()
                    )));
                }
                let bytes = read_model_binary(&path, limits)?;
                (path, bytes)
            }
            PackageRoot::Members { source, .. } => {
                if !files.is_empty() {
                    return Err(LoaderError::GraphBuild("keyed containers require directory storage, use packaged ONNX external data for member loading".into()));
                }
                let relative = self.root.relative(path)?;
                if relative.extension().is_some_and(|s| s == "textproto") {
                    return Err(LoaderError::GraphBuild(format!(
                        "use a binary ONNX graph instead of {} in a package member",
                        relative.display()
                    )));
                }
                let bytes = source.read(relative, limits.binary_bytes.get() as u64)?;
                (path.to_path_buf(), bytes)
            }
        };
        let mut store = self
            .admission
            .clone()
            .map_or_else(WeightStore::new, WeightStore::with_mapping_admission);
        store.package_root = Some(self.root.clone());
        store.seed_shared_external_mappings_from(&self.shared);
        let graph = build_in_store(
            &bytes,
            path.parent().ok_or_else(|| {
                LoaderError::GraphBuild(format!(
                    "missing parent for package graph {}",
                    path.display()
                ))
            })?,
            files,
            mode,
            &mut store,
            limits,
        )?;
        // Publish newly opened mappings only after the entire graph succeeds.
        self.shared.seed_shared_external_mappings_from(&store);
        Ok((graph, Arc::new(store)))
    }
}

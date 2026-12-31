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
    shared: weights::PackageMappings,
    admission: Option<Arc<dyn ExternalMappingAdmission>>,
}

impl PackageGraphs {
    pub fn new(root: PackageRoot, admission: Option<Arc<dyn ExternalMappingAdmission>>) -> Self {
        Self {
            root,
            shared: Default::default(),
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

    /// Inspect the selected graph without resolving external payloads.
    pub fn declarations(
        &self,
        path: &Path,
        limits: &OnnxLoadLimits,
    ) -> Result<DeclaredGraphPorts, LoaderError> {
        let (_, bytes) = self.read_binary(path, &[], limits)?;
        declared_graph_ports(&bytes, limits)
    }

    fn read_binary(
        &self,
        path: &Path,
        files: &[KeyedWeightFile],
        limits: &OnnxLoadLimits,
    ) -> Result<(std::path::PathBuf, Vec<u8>), LoaderError> {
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
                let format = ModelFormat::for_path(relative);
                let bytes = source.read(relative, format.source_limit(limits).1 as u64)?;
                let bytes = format.into_binary(bytes, limits)?;
                (path.to_path_buf(), bytes)
            }
        };
        Ok((path, bytes))
    }

    /// Inspect bounded properties and construct a source graph from the same
    /// bytes. The caller owns the interpretation of each property.
    pub fn source_with_properties(
        &mut self,
        path: &Path,
        files: &[KeyedWeightFile],
        limits: &OnnxLoadLimits,
        prefix: &str,
        properties: &mut Vec<(String, String)>,
    ) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
        let (path, bytes) = self.read_binary(path, files, limits)?;
        let props = scan_metadata(
            &path,
            Some(prefix),
            bytes.len() as u64,
            std::io::Cursor::new(&bytes),
        )?;
        let result = self.build_source(path, bytes, files, FunctionLoading::Preserve, limits)?;
        *properties = props;
        Ok(result)
    }
    fn load(
        &mut self,
        path: &Path,
        files: &[KeyedWeightFile],
        mode: FunctionLoading<'_>,
        limits: &OnnxLoadLimits,
    ) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
        let (path, bytes) = self.read_binary(path, files, limits)?;
        self.build_source(path, bytes, files, mode, limits)
    }
    fn build_source(
        &mut self,
        path: std::path::PathBuf,
        bytes: Vec<u8>,
        files: &[KeyedWeightFile],
        mode: FunctionLoading<'_>,
        limits: &OnnxLoadLimits,
    ) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
        let mut store = self
            .admission
            .clone()
            .map_or_else(WeightStore::new, WeightStore::with_mapping_admission);
        store.package_root = Some(self.root.clone());
        let graph = self.shared.build(&mut store, |store| {
            let model_dir = path.parent().ok_or_else(|| {
                LoaderError::GraphBuild(format!(
                    "missing parent for package graph {}",
                    path.display()
                ))
            })?;
            let graph = build_in_store(&bytes, model_dir, files, mode, store, limits)?;
            store.bind_package_contexts(&graph, model_dir)?;
            Ok(graph)
        })?;
        Ok((graph, Arc::new(store)))
    }
}

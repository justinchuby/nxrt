//! One external mapping scope across source-preserving and executable graphs.
use super::*;

/// Load graphs under an immutable admitted directory. Reuse each canonical
/// payload and its grant across components. Drop this object after binding
/// the sessions. Graph-specific initializer names never enter the shared set.
pub struct PackageGraphs {
    root: Arc<Path>,
    shared: WeightStore,
    admission: Option<Arc<dyn ExternalMappingAdmission>>,
}

impl PackageGraphs {
    pub fn new(
        root: &Path,
        admission: Option<Arc<dyn ExternalMappingAdmission>>,
    ) -> Result<Self, LoaderError> {
        let root = root.canonicalize().map_err(|source| LoaderError::Io {
            path: root.to_owned(),
            source,
        })?;
        if !root.is_dir() {
            return Err(LoaderError::GraphBuild(format!(
                "expected a package directory at {}",
                root.display()
            )));
        }
        Ok(Self {
            root: root.into(),
            shared: admission
                .clone()
                .map_or_else(WeightStore::new, WeightStore::with_mapping_admission),
            admission,
        })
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
        let path = path.canonicalize().map_err(|source| LoaderError::Io {
            path: path.to_owned(),
            source,
        })?;
        if !path.starts_with(&self.root) || !path.is_file() {
            return Err(LoaderError::ExternalDataPath {
                path: path.display().to_string(),
                reason: "supply a graph file inside the package root",
            });
        }
        let bytes = read_model_binary(&path, limits)?;
        let mut store = self
            .admission
            .clone()
            .map_or_else(WeightStore::new, WeightStore::with_mapping_admission);
        store.package_root = Some(self.root.clone());
        store.seed_shared_external_mappings_from(&self.shared);
        let graph = build_in_store(
            &bytes,
            path.parent().expect("canonical file"),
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

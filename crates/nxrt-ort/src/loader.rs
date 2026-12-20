//! Explicit ORT loading from an admitted backend-neutral model directory.
use crate::{Environment, GraphIoMetadata, Result, Session, SessionOptions, Tokenizer};
use nxrt_model_io::{PipelineAssets, PipelineModelDirectory};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};
/// The one ORT environment a pipeline's sessions share, created on first use.
fn lazy_environment(cell: &OnceLock<Arc<Environment>>) -> Result<&Arc<Environment>> {
    if let Some(environment) = cell.get() {
        return Ok(environment);
    }
    let created = Arc::new(Environment::new("onnx-genai-pipeline")?);
    Ok(cell.get_or_init(|| created))
}

/// Loaded ORT sessions and tokenizer assets for a pipeline model directory.
pub struct PipelineModels {
    /// Component sessions, co-ownable so that anything ORT derives from a
    /// session (an `IoBinding`, a `CreateAllocator` allocator) can hold the
    /// session alive for as long as it needs it. ORT frees that derived state
    /// through the session, so `ReleaseSession` has to come last; an `Arc` makes
    /// that a refcount fact rather than a field-order convention.
    pub sessions: BTreeMap<String, Arc<Session>>,
    pub assets: PipelineAssets,
    session_options: SessionOptions,
    /// Created on first use so a package inspected without ORT sessions never
    /// initializes the ORT runtime, while generated execution islands can still
    /// obtain the one environment their sessions share.
    environment: OnceLock<Arc<Environment>>,
}

impl PipelineModels {
    /// Open every component for reference execution.
    pub fn load(root: impl AsRef<Path>) -> Result<Self> {
        let options = SessionOptions::default();
        let directory = PipelineModelDirectory::load(root, &options.onnx_load_limits)?;
        Self::load_resolved_with_component_options(directory, options.clone(), options)
    }

    /// Construct the reference sessions without reopening admitted metadata.
    pub fn load_resolved_with_component_options(
        directory: PipelineModelDirectory,
        component_options: SessionOptions,
        generated_options: SessionOptions,
    ) -> Result<Self> {
        let mut sessions = BTreeMap::new();
        let mut ports = BTreeMap::new();
        let environment = OnceLock::new();
        for (name, path) in &directory.model_paths {
            let session = Session::new(
                lazy_environment(&environment)?.as_ref(),
                path,
                component_options.clone(),
            )?;
            ports.insert(
                name.clone(),
                GraphIoMetadata::new(session.inputs().to_vec(), session.outputs().to_vec()),
            );
            sessions.insert(name.clone(), Arc::new(session));
        }
        let assets =
            PipelineAssets::with_graph_io(directory, component_options.onnx_load_limits, ports)?;
        Ok(Self {
            sessions,
            assets,
            session_options: generated_options,
            environment,
        })
    }

    /// Keep an already admitted package free of reference sessions.
    pub fn from_assets(assets: PipelineAssets, session_options: SessionOptions) -> Self {
        Self {
            sessions: BTreeMap::new(),
            assets,
            session_options,
            environment: OnceLock::new(),
        }
    }

    pub fn hosted(
        directory: PipelineModelDirectory,
        session_options: SessionOptions,
        shared_tokenizer: Option<Tokenizer>,
    ) -> Self {
        Self::from_assets(
            PipelineAssets::hosted(
                directory,
                session_options.onnx_load_limits,
                shared_tokenizer,
            ),
            session_options,
        )
    }

    pub fn session_free_sibling(&self, directory: PipelineModelDirectory) -> Self {
        Self::from_assets(self.assets.sibling(directory), self.session_options.clone())
    }

    /// Program-local metadata holder reusing immutable `Arc<Session>` entries
    /// for components explicitly referenced by a named sibling workflow.
    pub fn shared_session_sibling(
        &self,
        directory: PipelineModelDirectory,
        components: &std::collections::BTreeSet<String>,
    ) -> Self {
        let sessions = self
            .sessions
            .iter()
            .filter(|(name, _)| components.contains(name.as_str()))
            .map(|(name, session)| (name.clone(), Arc::clone(session)))
            .collect();
        Self {
            sessions,
            assets: self.assets.sibling(directory),
            session_options: self.session_options.clone(),
            environment: OnceLock::new(),
        }
    }
    /// Return a loaded session by component name.
    pub fn session(&self, component: &str) -> Option<&Session> {
        self.sessions.get(component).map(Arc::as_ref)
    }

    /// Return a co-ownable handle to a loaded session.
    ///
    /// Callers that build an `IoBinding` or a session-derived `Allocator` and
    /// store it alongside (or outliving) their borrow of `PipelineModels` take
    /// the session this way, so the session cannot be released first.
    pub fn shared_session(&self, component: &str) -> Option<Arc<Session>> {
        self.sessions.get(component).map(Arc::clone)
    }

    /// Environment shared by package sessions and generated execution islands,
    /// created on first use.
    ///
    /// A package whose components all run on the native backend never builds an
    /// ORT session, so the environment stays uncreated until an execution island
    /// actually needs one.
    pub fn environment(&self) -> Result<&Environment> {
        lazy_environment(&self.environment).map(Arc::as_ref)
    }

    #[doc(hidden)]
    pub fn environment_handle(&self) -> Option<Arc<Environment>> {
        self.environment.get().cloned()
    }

    /// Session options used to load package components.
    pub fn session_options(&self) -> SessionOptions {
        self.session_options.clone()
    }
}

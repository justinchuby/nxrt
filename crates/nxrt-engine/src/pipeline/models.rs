//! A workflow owns its package assets. Only differential tests open ORT sessions.
use crate::engine::LoadOptions;
use nxrt_model_io::{PipelineAssets, PipelineModelDirectory, Tokenizer};
use std::sync::Arc;

pub(crate) struct WorkflowModels {
    pub(crate) assets: Arc<PipelineAssets>,
    #[cfg(test)]
    pub(crate) sessions: std::collections::BTreeMap<String, std::sync::Arc<nxrt_ort::Session>>,
    // Drop every session before the shared environment, including named siblings.
    #[cfg(test)]
    environment: Option<std::sync::Arc<nxrt_ort::Environment>>,
}

impl WorkflowModels {
    pub(crate) fn hosted(
        directory: PipelineModelDirectory,
        options: LoadOptions,
        tokenizer: Option<Tokenizer>,
    ) -> Self {
        Self::from_assets(PipelineAssets::hosted(
            directory,
            options.onnx_load_limits,
            tokenizer,
        ))
    }
    pub(super) fn from_assets(assets: impl Into<Arc<PipelineAssets>>) -> Self {
        Self {
            assets: assets.into(),
            #[cfg(test)]
            sessions: Default::default(),
            #[cfg(test)]
            environment: None,
        }
    }
    pub(super) fn load(
        directory: PipelineModelDirectory,
        options: LoadOptions,
        _backend: crate::EngineDecodeBackend,
    ) -> anyhow::Result<Self> {
        #[cfg(test)]
        if _backend == crate::EngineDecodeBackend::Ort {
            let mut reference =
                nxrt_ort::SessionOptions::with_execution_provider(nxrt_ort::ep_selection("cpu"))
                    .with_intra_op_threads(1);
            reference.onnx_load_limits = options.onnx_load_limits;
            let environment =
                std::sync::Arc::new(nxrt_ort::Environment::new("workflow-reference")?);
            let mut sessions = std::collections::BTreeMap::new();
            let mut ports = std::collections::BTreeMap::new();
            for (name, path) in &directory.model_paths {
                let session = nxrt_ort::Session::new(&environment, path, reference.clone())?;
                ports.insert(
                    name.clone(),
                    nxrt_model_io::GraphIoMetadata::new(
                        session.inputs().to_vec(),
                        session.outputs().to_vec(),
                    ),
                );
                sessions.insert(name.clone(), std::sync::Arc::new(session));
            }
            return Ok(Self {
                assets: Arc::new(PipelineAssets::with_graph_io(
                    directory,
                    options.onnx_load_limits,
                    ports,
                )?),
                sessions,
                environment: Some(environment),
            });
        }
        Ok(Self::from_assets(PipelineAssets::load_resolved(
            directory,
            options.onnx_load_limits,
        )?))
    }
    pub(super) fn sibling(
        &self,
        directory: PipelineModelDirectory,
        _names: &std::collections::BTreeSet<String>,
    ) -> Self {
        Self {
            assets: Arc::new(self.assets.sibling(directory)),
            #[cfg(test)]
            sessions: self
                .sessions
                .iter()
                .filter(|(name, _)| _names.contains(name.as_str()))
                .map(|(name, s)| (name.clone(), s.clone()))
                .collect(),
            #[cfg(test)]
            environment: self.environment.clone(),
        }
    }
}

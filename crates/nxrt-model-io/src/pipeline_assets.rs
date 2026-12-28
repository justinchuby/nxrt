//! Workflow contracts and tokenizer assets from a single admitted directory.
use crate::input_artifacts::InputArtifacts;
use crate::{
    GraphIo, GraphIoMetadata, PipelineModelDirectory, Result, Tokenizer, TokenizerAsset,
    graph_io_from_model_path,
};
use nxrt_loader::OnnxLoadLimits;
use std::collections::BTreeMap;

/// Loaded package data independent of any executor or session.
pub struct PipelineAssets {
    pub(crate) input_artifacts: InputArtifacts,
    pub graph_io_metadata: BTreeMap<String, GraphIoMetadata>,
    pub tokenizers: BTreeMap<String, Tokenizer>,
    /// Declared rendering asset, independent of the generation implementation.
    pub prompt_template: Option<crate::ChatTemplate>,
    pub shared_tokenizer: Option<Tokenizer>,
    pub directory: PipelineModelDirectory,
    pub onnx_load_limits: OnnxLoadLimits,
}

impl PipelineAssets {
    /// Inspect declared ports under the caller's limits, without reopening metadata.
    pub fn load_resolved(
        directory: PipelineModelDirectory,
        limits: OnnxLoadLimits,
    ) -> Result<Self> {
        let ports = directory
            .model_paths
            .iter()
            .map(|(name, path)| Ok((name.clone(), graph_io_from_model_path(path, &limits)?)))
            .collect::<Result<_>>()?;
        Self::with_graph_io(directory, limits, ports)
    }

    /// Load declared tokenizers when a caller already obtained the port contracts.
    pub fn with_graph_io(
        directory: PipelineModelDirectory,
        onnx_load_limits: OnnxLoadLimits,
        graph_io_metadata: BTreeMap<String, GraphIoMetadata>,
    ) -> Result<Self> {
        let shared_tokenizer = directory
            .tokenizer_assets
            .shared
            .as_ref()
            .map(TokenizerAsset::load)
            .transpose()?;
        let tokenizers = directory
            .tokenizer_assets
            .per_component
            .iter()
            .map(|(name, path)| Ok((name.clone(), path.load()?)))
            .collect::<Result<_>>()?;

        Ok(Self {
            input_artifacts: InputArtifacts::load(
                &directory.spec.workflow,
                &onnx_load_limits,
                |path, field, size| {
                    let member =
                        nxrt_metadata::resolve_package_artifact(&directory.root, path, field)
                            .map_err(|e| crate::ModelIoError::InvalidArgument(e.to_string()))?;
                    InputArtifacts::read_file(&member, size)
                },
            )?,
            directory,
            prompt_template: None,
            onnx_load_limits,
            graph_io_metadata,
            shared_tokenizer,
            tokenizers,
        })
    }

    /// The caller already admitted the graph and owns its executable.
    pub fn hosted(
        directory: PipelineModelDirectory,
        onnx_load_limits: OnnxLoadLimits,
        shared_tokenizer: Option<Tokenizer>,
    ) -> Self {
        Self {
            input_artifacts: Default::default(),
            directory,
            prompt_template: None,
            onnx_load_limits,
            shared_tokenizer,
            graph_io_metadata: BTreeMap::new(),
            tokenizers: BTreeMap::new(),
        }
    }

    /// Reuse loaded contracts and tokenizers for a named workflow in the same package.
    pub fn sibling(&self, directory: PipelineModelDirectory) -> Self {
        Self {
            input_artifacts: if directory.root == self.directory.root {
                self.input_artifacts
                    .shared_with(&self.directory.spec.workflow, &directory.spec.workflow)
            } else {
                Default::default()
            },
            directory,
            onnx_load_limits: self.onnx_load_limits,
            graph_io_metadata: self.graph_io_metadata.clone(),
            tokenizers: self.tokenizers.clone(),
            shared_tokenizer: self.shared_tokenizer.clone(),
            prompt_template: self.prompt_template.clone(),
        }
    }
    /// Borrow the immutable tensor sources in workflow input name order.
    /// Shape and dtype live in the selected workflow's input contracts.
    pub fn artifact_inputs(&self) -> impl ExactSizeIterator<Item = (&str, &[u8])> {
        self.input_artifacts.bindings()
    }

    /// Materialize a private turn value using only the admitted workflow assets.
    pub fn artifact_input(&self, name: &str) -> Result<crate::Value> {
        self.input_artifacts.value(name)
    }

    /// Return a component-specific tokenizer, falling back to the shared tokenizer.
    pub fn tokenizer_for(&self, component: &str) -> Option<&Tokenizer> {
        self.tokenizers
            .get(component)
            .or(self.shared_tokenizer.as_ref())
    }

    pub fn graph_io(&self, component: &str) -> Option<&dyn GraphIo> {
        self.graph_io_metadata
            .get(component)
            .map(|graph| graph as &dyn GraphIo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::{Path, PathBuf};
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/model_assets.rs"
    ));
    #[test]
    fn pipeline_loads_declared_gguf_json_without_a_standalone_tokenizer() {
        let (_temp, root) = staged_pipeline("embedded-gguf", "assets/vocabulary.data");
        let metadata_path = root.join("inference_metadata.yaml");
        let mut document: serde_json::Value =
            serde_yaml::from_str(&fs::read_to_string(&metadata_path).unwrap()).unwrap();
        document["schema_version"] = serde_json::json!("v2");
        document["package"]["tokenizer"]["artifacts"][0]["format"] =
            serde_json::json!("gguf_hugging_face_json");
        document["pipeline"]["workflow"]["publication_mode"] = serde_json::json!("commit_only");
        for output in document["pipeline"]["workflow"]["outputs"]
            .as_object_mut()
            .unwrap()
            .values_mut()
        {
            output["family"] = serde_json::json!({"kind":"materialized"});
        }
        fs::write(&metadata_path, serde_yaml::to_string(&document).unwrap()).unwrap();
        let json = fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-tokenizer.json"),
        )
        .unwrap();
        let string = |value: &[u8]| {
            let mut bytes = (value.len() as u64).to_le_bytes().to_vec();
            bytes.extend(value);
            bytes
        };
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(string(b"tokenizer.huggingface.json"));
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(string(&json));
        write_tokenizer(&root, "assets/vocabulary.data", &bytes);
        assert!(!root.join("tokenizer.json").exists());
        let directory =
            PipelineModelDirectory::load(&root, &nxrt_loader::OnnxLoadLimits::default()).unwrap();
        assert_eq!(
            directory.tokenizer_assets.shared.as_ref().unwrap().format,
            nxrt_metadata::TokenizerArtifactFormat::GgufHuggingFaceJson
        );
        let models = PipelineAssets::load_resolved(directory, OnnxLoadLimits::default()).unwrap();
        assert_eq!(
            models
                .shared_tokenizer
                .as_ref()
                .unwrap()
                .encode("hello world")
                .unwrap(),
            [2, 3]
        );
    }
    #[test]
    fn resolved_pipeline_models_do_not_reread_metadata_after_admission() {
        let (_temp, root) = staged_legacy_pipeline("resolved-directory-is-authoritative");
        let directory =
            PipelineModelDirectory::load(&root, &nxrt_loader::OnnxLoadLimits::default()).unwrap();
        fs::remove_file(
            directory
                .metadata_path
                .as_ref()
                .expect("fixture has native metadata"),
        )
        .unwrap();

        let models = PipelineAssets::load_resolved(directory, OnnxLoadLimits::default())
            .expect("resolved directory remains authoritative");
        assert!(!models.graph_io_metadata.is_empty());
    }

    #[test]
    fn resolved_graph_inspection_obeys_the_callers_binary_limit() {
        let (_temp, root) = staged_legacy_pipeline("resolved-binary-limit");
        let directory = PipelineModelDirectory::load(&root, &OnnxLoadLimits::default()).unwrap();
        let limits = OnnxLoadLimits {
            binary_bytes: std::num::NonZeroUsize::MIN,
            ..Default::default()
        };
        let error = PipelineAssets::load_resolved(directory, limits)
            .err()
            .expect("tiny budget should reject the graph");
        assert!(error.to_string().contains("limit"), "{error}");
    }
}

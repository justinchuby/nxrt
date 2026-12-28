//! Actual task graph and its canonical decoder contract, shared by topology families.
use crate::{Result, component::TensorBinding};
use nxrt_ir::Graph;

/// History contract for causal append layers. A full append bank may be
/// entirely valid. Keeping all rows does not require a padding tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppendHistory<'a> {
    /// An unpadded task may retain a local suffix when all readers allow it.
    AllowLocal,
    /// Preserve all append rows, optionally supplying INT64 [batch,total]
    /// key validity. Explicit masks follow the decoder's padding contract.
    Full { mask_input: Option<&'a str> },
}

impl<'a> AppendHistory<'a> {
    pub fn mask_input(self) -> Option<&'a str> {
        match self {
            Self::AllowLocal => None,
            Self::Full { mask_input } => mask_input,
        }
    }
}

/// Task construction choices independent of original model facts and weights.
#[derive(Clone, Copy, Debug)]
pub struct TaskOptions {
    pub sequence_source: nxrt_metadata::SequenceInputKind,
    pub context_limit: Option<std::num::NonZeroUsize>,
}
impl TaskOptions {
    /// Accept preassembled Float32 embedding rows instead of token IDs.
    pub fn with_inputs_embeds(mut self) -> Self {
        self.sequence_source = nxrt_metadata::SequenceInputKind::InputsEmbeds;
        self
    }

    pub fn effective_context(self, source_context: usize) -> usize {
        self.context_limit
            .map_or(source_context, |cap| source_context.min(cap.get()))
    }
}
impl Default for TaskOptions {
    fn default() -> Self {
        Self {
            sequence_source: nxrt_metadata::SequenceInputKind::TokenIds,
            context_limit: None,
        }
    }
}
pub struct BuiltModel {
    pub input_embedding: TensorBinding,
    pub decoder: nxrt_metadata::DecoderAbi,
    pub graph: Graph,
    pub source_bindings: Vec<TensorBinding>,
    pub input_vocab: usize,
    pub output_vocab: usize,
    pub max_sequence_length: usize,
}
impl BuiltModel {
    /// Actual graph ports are authoritative; no ONNX serialization is involved.
    pub fn graph_info(&self) -> Result<crate::ModelGraphInfo> {
        crate::io::model_graph_info(&self.graph)
    }
    pub fn decoder_abi(&self) -> nxrt_metadata::DecoderAbi {
        self.decoder.clone()
    }
    /// Publish the ONNX workflow for a single portable decoder with resolved stop IDs.
    pub fn export_metadata(
        &self,
        artifact: &str,
        facts: &nxrt_metadata::TokenFacts,
    ) -> Result<nxrt_metadata::InferenceMetadata> {
        let metadata = crate::metadata::declare_decoder_metadata(
            self.decoder_abi(),
            0,
            &self.graph_info()?,
            nxrt_metadata::ComponentImplementation::Onnx {
                artifact: artifact.into(),
            },
            self.metadata_facts(),
            facts,
        )?;
        crate::assembly::finalize_metadata(
            metadata,
            [(
                nxrt_metadata::decoder_workflow::DECODER_COMPONENT,
                &self.graph,
            )],
            |_| false,
        )
    }

    /// Tokenizer artifacts, actual resolved special tokens and source labels are
    /// supplied separately by the Engine's prepared tokenizer/source product.
    pub fn metadata_facts(&self) -> nxrt_metadata::InferenceMetadata {
        let mut metadata = nxrt_metadata::InferenceMetadata::default();
        metadata.model = Some(nxrt_metadata::ModelCapabilities {
            max_sequence_length: Some(self.max_sequence_length),
            vocab_size: Some(self.output_vocab),
            ..Default::default()
        });
        metadata
    }
}

pub(crate) fn head_major_decoder_io(
    sequence_source: nxrt_metadata::SequenceInputKind,
    cache_bindings: &[nxrt_metadata::DecoderStatePort],
) -> nxrt_metadata::DecoderAbi {
    use nxrt_metadata::{
        DecoderAbi, KvCacheLayout, KvNamedLayout, SequenceInputKind, StateAliasing,
    };
    DecoderAbi {
        sequence_source: Some(sequence_source),
        token_input: (sequence_source == SequenceInputKind::TokenIds).then(|| "input_ids".into()),
        inputs_embeds_input: (sequence_source == SequenceInputKind::InputsEmbeds)
            .then(|| "inputs_embeds".into()),
        position_ids_input: Some("position_ids".into()),
        logits_output: Some("logits".into()),
        hidden_output: Some("last_hidden_state".into()),
        kv_layout: Some(KvCacheLayout::Named(KvNamedLayout::HeadMajorBnsh)),
        kv_inputs: Some(
            cache_bindings
                .iter()
                .map(|port| port.input.clone())
                .collect(),
        ),
        kv_outputs: Some(
            cache_bindings
                .iter()
                .map(|port| port.output.clone())
                .collect(),
        ),
        aliasing: Some(StateAliasing::Forbidden),
        ..DecoderAbi::default()
    }
}

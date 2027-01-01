//! Keep raw token rows available independently of the text driver.
use super::*;
use crate::{
    component::ComponentArtifact,
    models::encoder::{BuiltEncoderModel, EncoderPooling},
};
use nxrt_metadata::PoolingKind;
use std::sync::Arc;

pub fn encoder_pooling(pooling: EncoderPooling) -> Result<PoolingKind> {
    match pooling {
        EncoderPooling::Mean => Ok(PoolingKind::Mean),
        EncoderPooling::Cls => Ok(PoolingKind::Cls),
        EncoderPooling::LastToken => Ok(PoolingKind::LastToken),
        EncoderPooling::Rank => Err(invalid(
            "pooling_type=RANK requires a reranking or classification interface",
        )),
        EncoderPooling::None => Err(invalid(
            "pooling_type=NONE emits token rows only, select the raw tensor program",
        )),
    }
}

pub fn encoder_product<W: InitializerResolver>(
    model: BuiltEncoderModel,
    weights: Arc<W>,
    path: &str,
    tokenizer: Option<nxrt_ir::TensorBytes>,
) -> Result<ModelArtifact<W, ResolvedPackage>> {
    let mut doc = direct_program("encode", "encoder", path, &model.graph)?;
    let mut assembly = ModelAssembly::new(
        "encoder",
        ComponentArtifact::from_graph(model.graph),
        weights,
    );
    if let Some(bytes) = tokenizer {
        let binding = embedding::Embedding {
            tokenizer: "tokenizer.json".into(),
            add_special: true,
            ids: "input_ids".into(),
            hidden: model.output_name,
            max_tokens: model.max_sequence_length,
            input_vocab: model.input_vocab,
            pooling: encoder_pooling(model.pooling)?,
            normalize: true,
        };
        // Shape inference may assign a fresh symbol after reshapes. The
        // encoder head promises exactly one hidden row per input token.
        // Express that equality at the public boundary and check the graph
        // against it during assembly.
        let entry = doc
            .programs
            .get_mut("encode")
            .ok_or_else(|| invalid("missing encoder entry"))?;
        let ids = entry
            .inputs
            .get(&binding.ids)
            .ok_or_else(|| invalid("missing encoder IDs"))?;
        let rows = entry
            .outputs
            .get_mut(&binding.hidden)
            .ok_or_else(|| invalid("missing encoder hidden rows"))?;
        if let ([_, sequence], [_, row @ Dim::Symbol(_), _]) =
            (ids.shape.as_slice(), rows.shape.as_mut_slice())
        {
            *row = sequence.clone();
        }
        assembly = assembly.asset(&binding.tokenizer, bytes)?;
        doc.interfaces.insert(
            "embed".into(),
            binding.interface("encode").map_err(invalid)?,
        );
    }
    assembly.finish_program(doc.check(Limits::default()).map_err(invalid)?)
}

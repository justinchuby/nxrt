//! Expose the probability head independently of the text policy.
use super::*;
use crate::{component::ComponentArtifact, models::decision::BuiltDecisionModel};
use std::{num::NonZeroUsize, sync::Arc};

pub fn decision_product<W: InitializerResolver>(
    model: BuiltDecisionModel,
    weights: Arc<W>,
    path: &str,
    assets: Option<(nxrt_metadata::schema::DecisionSpec, nxrt_ir::TensorBytes)>,
) -> Result<ModelArtifact<W, ResolvedPackage>> {
    let mut doc = direct_program("score", "head", path, &model.graph)?;
    let mut assembly =
        ModelAssembly::new("head", ComponentArtifact::from_graph(model.graph), weights);
    if let Some((policy, tokenizer)) = assets {
        let binding = text_decision::TextDecision {
            tokenizer: "tokenizer.json".into(),
            tokens: "input_ids".into(),
            option_count: model.needs_option_count.then(|| "option_count".into()),
            probabilities: "probabilities".into(),
            max_tokens: NonZeroUsize::new(model.max_sequence_length)
                .ok_or_else(|| invalid("empty decision context"))?,
            input_vocab: NonZeroUsize::new(model.input_vocab)
                .ok_or_else(|| invalid("empty decision vocabulary"))?,
            policy,
        };
        assembly = assembly.asset(&binding.tokenizer, tokenizer)?;
        doc.interfaces.insert(
            "decide".into(),
            binding.interface("score").map_err(invalid)?,
        );
    }
    assembly.finish_program(doc.check(Limits::default()).map_err(invalid)?)
}

//! Text-only decision@1. Never inspect the underlying component or infer a head.
use super::*;
use crate::application::{ApplicationModel, TensorEntry, TensorModel};
use nxrt_metadata::program::text_decision::{CONTRACT, TextDecision};
use nxrt_session::Tensor;
use std::sync::Arc;

pub(crate) const ID: &str = "pkg.nxrt.decision";

pub struct DecisionModel {
    binding: TextDecision,
    contract: Arc<DecisionContract>,
    tokenizer: Tokenizer,
    model: TensorModel,
}

impl DecisionModel {
    pub(crate) fn bind(
        binding: TextDecision,
        tokenizer: Tokenizer,
        model: TensorModel,
    ) -> anyhow::Result<Self> {
        let contract = Arc::new(DecisionContract::text_program(&binding)?);
        Ok(Self {
            binding,
            contract,
            tokenizer,
            model,
        })
    }

    pub fn from_product(
        product: &nxrt_model_io::program::Product,
        config: crate::EngineConfig,
        key: &str,
    ) -> anyhow::Result<Self> {
        ensure!(
            !config.disabled_workflow_drivers.contains(CONTRACT),
            "{CONTRACT} is disabled"
        );
        let doc = product
            .metadata()
            .context("supply a checked program package")?
            .declaration()
            .document();
        let view = doc
            .interfaces
            .get(key)
            .with_context(|| format!("unknown decision interface {key}"))?;
        ensure!(
            view.contract.as_deref() == Some(CONTRACT),
            "{key} must select {CONTRACT}"
        );
        let entry = TensorEntry::Program(view.program.clone().context("bind a decision program")?);
        let binding: TextDecision =
            serde_json::from_value(serde_json::to_value(&view.parameters)?)?;
        let tokenizer = nxrt_model_io::program::decision_tokenizer(product, &binding)?;
        Self::bind(
            binding,
            tokenizer,
            TensorModel(ApplicationModel::from_product(
                product,
                config,
                Some(entry),
            )?),
        )
    }

    pub fn interface(&self) -> &TextDecision {
        &self.binding
    }

    pub fn decide(
        &mut self,
        state: &serde_json::Value,
        question: serde_json::Value,
        mut limits: DecisionLimits,
    ) -> anyhow::Result<DecisionResult> {
        let b = &self.binding;
        limits.max_input_tokens = limits.max_input_tokens.min(b.max_tokens);
        let q = DecisionQuestion::from_value(&self.contract, question, b.policy.max_options)?;
        let request =
            PreparedDecision::prepare(&self.tokenizer, DecisionInput::text(state), q, limits)?;
        request.evaluate(|_, variant, count, _, _| {
            let used = variant.mask.iter().filter(|&&v| v != 0).count();
            let ids = variant.ids.into_iter().map(i64::from).collect::<Vec<_>>();
            let tokens = Tensor::from_i64(&[1, ids.len()], &ids)?;
            let options;
            let mut args = vec![(b.tokens.as_str(), &tokens)];
            if let Some(key) = &b.option_count {
                options = Tensor::from_i64(&[1], &[i64::try_from(count)?])?;
                args.push((key, &options));
            }
            let result = self
                .model
                .run(&args, &[&b.probabilities])?
                .pop()
                .context("decision program omitted probabilities")?;
            ensure!(
                result.shape == [count] || result.shape == [1, count],
                "expected {count} decision probabilities, got {:?}",
                result.shape
            );
            let data = result
                .try_as_slice_f32()
                .context("decision requires float32 host probabilities")?;
            Ok((
                data.to_vec(),
                probability_tolerance(nxrt_model_io::DataType::Float32),
                used,
            ))
        })
    }

    pub(crate) fn run(
        &mut self,
        inputs: &[(&str, &Tensor)],
        outputs: &[&str],
    ) -> anyhow::Result<Vec<Tensor>> {
        let (state, question) = match inputs {
            [("state", s), ("question", q)] | [("question", q), ("state", s)] => (s, q),
            _ => anyhow::bail!("provide one state and one question as JSON byte vectors"),
        };
        ensure!(
            matches!(
                outputs,
                ["probabilities"]
                    | ["prompt_tokens"]
                    | ["probabilities", "prompt_tokens"]
                    | ["prompt_tokens", "probabilities"]
            ),
            "request probabilities or prompt_tokens once each"
        );
        let json = |t: &Tensor| -> anyhow::Result<serde_json::Value> {
            ensure!(
                t.dtype == nxrt_ir::DataType::Uint8 && t.shape.len() == 1,
                "provide decision JSON as a uint8 vector"
            );
            Ok(serde_json::from_slice(t.try_as_host_bytes()?)?)
        };
        let result = self.decide(&json(state)?, json(question)?, DecisionLimits::default())?;
        outputs
            .iter()
            .map(|key| {
                Ok(if *key == "prompt_tokens" {
                    Tensor::from_i64(&[], &[i64::try_from(result.prompt_tokens())?])?
                } else {
                    let values = result
                        .probabilities()
                        .iter()
                        .map(|&v| v as f32)
                        .collect::<Vec<_>>();
                    Tensor::from_f32(&[values.len()], &values)?
                })
            })
            .collect()
    }
}

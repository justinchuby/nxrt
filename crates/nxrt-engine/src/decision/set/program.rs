//! Prepared decision@4 over one checked public tensor program.
use super::*;
use nxrt_session::Tensor;

pub struct DecisionSetModel {
    pub(super) contract: Arc<DecisionContract>,
    pub(super) tokenizer: Tokenizer,
    pub(super) resources: Arc<crate::EngineResources>,
    tokens: String,
    model: crate::application::TensorModel,
}

impl DecisionSetModel {
    pub(crate) fn bind(
        contract: DecisionContract,
        tokens: String,
        tokenizer: Tokenizer,
        resources: Arc<crate::EngineResources>,
        model: crate::application::TensorModel,
    ) -> Self {
        Self {
            contract: Arc::new(contract),
            tokens,
            tokenizer,
            resources,
            model,
        }
    }

    pub fn contract(&self) -> &Arc<DecisionContract> {
        &self.contract
    }

    pub fn decide_batch(
        &mut self,
        request: DecisionBatchRequest,
    ) -> anyhow::Result<DecisionBatchResult> {
        self.decide_batch_with_control(request, GenerationControl::new())
    }

    pub fn decide_batch_with_control(
        &mut self,
        request: DecisionBatchRequest,
        control: GenerationControl,
    ) -> anyhow::Result<DecisionBatchResult> {
        control.check(GenerationBoundary::BeforeWorkflowNode)?;
        let contract = self.contract.clone();
        Executor::Program(self).evaluate(contract, request, control)
    }

    pub(super) fn execute(
        &mut self,
        mut prepared: PreparedSet,
        control: &GenerationControl,
    ) -> anyhow::Result<crate::pipeline::PipelineTensors> {
        let n = i64::try_from(prepared.ids.len())?;
        prepared.values.push((
            self.tokens.clone(),
            Value::from_vec_i64(prepared.ids.into_iter().map(i64::from).collect(), &[1, n])?,
        ));
        self.model.call_host(prepared.values, control)
    }

    pub(crate) fn run(
        &mut self,
        inputs: &[(&str, &Tensor)],
        outputs: &[&str],
    ) -> anyhow::Result<Vec<Tensor>> {
        ensure!(
            !outputs.is_empty()
                && outputs.iter().enumerate().all(|(i, k)| matches!(
                    *k,
                    "probabilities" | "option_counts" | "prompt_tokens"
                ) && !outputs[..i].contains(k)),
            "request probabilities, option_counts or prompt_tokens once each"
        );
        let mut bytes = BTreeMap::new();
        for &(key, t) in inputs {
            ensure!(
                t.dtype == nxrt_ir::DataType::Uint8
                    && t.shape.len() == 1
                    && bytes.insert(key, t.try_as_host_bytes()?).is_none(),
                "provide {key} once as a uint8 vector"
            );
        }
        let state = serde_json::from_slice(bytes.remove("state").context("provide state JSON")?)?;
        let values: Vec<serde_json::Value> = serde_json::from_slice(
            bytes
                .remove("questions")
                .context("provide questions JSON")?,
        )?;
        let questions = values
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                let question = DecisionQuestion::from_value(
                    &self.contract,
                    v,
                    self.contract.spec().max_options,
                )?;
                let spoken = bytes.remove(format!("spoken.{i}").as_str()).map(Arc::from);
                Ok(DecisionBatchQuestion { question, spoken })
            })
            .collect::<anyhow::Result<_>>()?;
        let media = self
            .contract
            .media()
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let key = format!("media.{i}");
                let data = bytes
                    .remove(key.as_str())
                    .with_context(|| format!("provide {key}"))?;
                m.input.admit_bytes(data.len())?;
                Ok(DecisionMedia {
                    kind: m.kind,
                    bytes: Arc::from(data),
                })
            })
            .collect::<anyhow::Result<_>>()?;
        ensure!(
            bytes.is_empty(),
            "unexpected decision set input {:?}",
            bytes.keys().next()
        );
        let result = self.decide_batch(DecisionBatchRequest {
            state,
            media,
            questions,
            limits: DecisionLimits::default(),
        })?;
        outputs
            .iter()
            .map(|key| {
                Ok(match *key {
                    "prompt_tokens" => {
                        Tensor::from_i64(&[], &[i64::try_from(result.prompt_tokens())?])?
                    }
                    "option_counts" => {
                        let counts = result
                            .answers()
                            .map(|a| i64::try_from(a.probabilities().len()))
                            .collect::<Result<Vec<_>, _>>()?;
                        Tensor::from_i64(&[counts.len()], &counts)?
                    }
                    _ => {
                        let values = result
                            .answers()
                            .flat_map(|a| a.probabilities().iter().map(|&v| v as f32))
                            .collect::<Vec<_>>();
                        Tensor::from_f32(&[values.len()], &values)?
                    }
                })
            })
            .collect()
    }
}

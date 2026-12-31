//! A single example and a row of class logits. Only an explicit contract
//! assigns these roles. A rank-two output alone says nothing about its use.
use super::{ApplicationIo, Input, TensorModel};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::TensorDimension::Fixed;
use nxrt_session::Tensor;
use serde::{Deserialize, Serialize};

pub const ID: &str = "pkg.nxrt.classification";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    input: String,
    logits: String,
}

#[derive(Debug, Serialize)]
pub struct ClassificationInterface {
    pub input: nxrt_metadata::application::Port,
    pub classes: usize,
    pub outputs: std::collections::BTreeMap<&'static str, nxrt_metadata::application::Port>,
    #[serde(skip)]
    binding: Binding,
}

impl ClassificationInterface {
    pub(super) fn read(
        metadata: &nxrt_metadata::InferenceMetadata,
        io: &ApplicationIo,
    ) -> Result<Self> {
        let extension = metadata
            .extensions
            .get(ID)
            .context("declare a classification extension")?;
        ensure!(
            extension.version == "1",
            "unsupported classification version {:?}, use version 1",
            extension.version
        );
        let binding: Binding = serde_json::from_value(serde_json::to_value(&extension.config)?)
            .context("bind input and logits to workflow keys")?;
        let Some(Input::Tensor {
            port,
            required: true,
            ..
        }) = io.inputs.get(&binding.input)
        else {
            anyhow::bail!("bind input {:?} to a required tensor", binding.input)
        };
        ensure!(
            io.inputs.len() == 1,
            "classification v1 needs one input, bind any extra arguments in the workflow"
        );
        let output = io
            .outputs
            .get(&binding.logits)
            .with_context(|| format!("bind logits {:?} to an existing output", binding.logits))?;
        let [Fixed(1), Fixed(count)] = output.shape.as_slice() else {
            anyhow::bail!("expected [1, classes] logits, got {:?}", output.shape)
        };
        ensure!(
            output.dtype == "float32" && *count > 0,
            "declare positive class count and float32 logits, got {output:?}"
        );
        let vector = |dtype: &str| nxrt_metadata::application::Port {
            dtype: dtype.into(),
            shape: vec![Fixed(*count)],
        };
        let outputs = [
            ("indices", vector("int64")),
            ("probabilities", vector("float32")),
        ]
        .into();
        Ok(Self {
            input: port.clone(),
            classes: usize::try_from(*count)?,
            outputs,
            binding,
        })
    }
}

pub struct Classifier {
    pub(super) model: TensorModel,
    pub(super) io: ClassificationInterface,
}

pub struct Ranking {
    /// Class IDs in descending logit order, breaking ties by ascending ID.
    pub indices: Vec<i64>,
    /// Softmax probabilities in the same order as indices.
    pub probabilities: Vec<f32>,
}

pub(super) fn softmax(scores: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        !scores.is_empty() && scores.iter().all(|v| v.is_finite()),
        "expected a nonempty row of finite logits, check input normalization and model output"
    );
    let peak = f64::from(scores.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let weight = |value: f32| (f64::from(value) - peak).exp();
    let total: f64 = scores.iter().map(|&v| weight(v)).sum();
    Ok(scores.iter().map(|&v| (weight(v) / total) as f32).collect())
}

fn rank(scores: &[f32]) -> Result<Ranking> {
    let probs = softmax(scores)?;
    let mut indices = (0..i64::try_from(scores.len())?).collect::<Vec<_>>();
    indices.sort_unstable_by(|&a, &b| {
        scores[b as usize]
            .partial_cmp(&scores[a as usize])
            .expect("finite")
            .then(a.cmp(&b))
    });
    let probabilities = indices.iter().map(|&i| probs[i as usize]).collect();
    Ok(Ranking {
        indices,
        probabilities,
    })
}

impl Classifier {
    pub fn interface(&self) -> &ClassificationInterface {
        &self.io
    }
    pub fn classify(&mut self, input: &Tensor) -> Result<Ranking> {
        let b = &self.io.binding;
        let row = self
            .model
            .run(&[(&b.input, input)], &[&b.logits])?
            .pop()
            .context("missing declared logits output")?;
        ensure!(
            row.dtype == nxrt_ir::DataType::Float32 && row.shape == [1, self.io.classes],
            "expected [1, {}] classification logits, got {:?}",
            self.io.classes,
            row.shape
        );
        rank(row.try_as_slice_f32().context(
            "classification requires contiguous host float32 logits, declare a host output",
        )?)
    }

    /// Logical tensor view of the same ranked result.
    pub fn run(&mut self, inputs: &[(&str, &Tensor)], outputs: &[&str]) -> Result<Vec<Tensor>> {
        let [("input", input)] = inputs else {
            anyhow::bail!("classification expects one tensor named input")
        };
        ensure!(
            !outputs.is_empty()
                && outputs
                    .iter()
                    .enumerate()
                    .all(|(i, k)| matches!(*k, "indices" | "probabilities")
                        && !outputs[..i].contains(k)),
            "request indices or probabilities once each"
        );
        let ranking = self.classify(input)?;
        outputs
            .iter()
            .map(|&key| {
                Ok(if key == "indices" {
                    Tensor::from_i64(&[self.io.classes], &ranking.indices)?
                } else {
                    Tensor::from_f32(&[self.io.classes], &ranking.probabilities)?
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stable_softmax_ranks_before_rounding() {
        let result = rank(&[-1000., 1000., 1000., -900.]).unwrap();
        assert_eq!(result.indices, [1, 2, 3, 0]);
        assert_eq!(result.probabilities, [0.5, 0.5, 0., 0.]);
        assert_eq!(rank(&[-0., 0.]).unwrap().indices, [0, 1]);
        assert!(rank(&[f32::NAN]).is_err());
        assert!(rank(&[]).is_err());
    }
}

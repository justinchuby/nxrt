//! A single example and a row of class logits. Only an explicit contract
//! assigns these roles. A rank-two output alone says nothing about its use.
use super::{ApplicationIo, Input, TensorModel};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::TensorDimension::Fixed;
use nxrt_session::Tensor;
use serde::{Deserialize, Serialize};

pub const ID: &str = "pkg.nxrt.classification";

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    #[serde(skip_serializing)]
    input: String,
    #[serde(skip_serializing)]
    logits: String,
    canvas: Option<nxrt_preprocess::image::CanvasPolicy>,
    labels: Option<Labels>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Labels {
    pub(super) path: String,
    format: Format,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Format {
    Lines,
    Wordnet,
}

impl Labels {
    pub(super) fn parse(&self, text: &str, count: usize) -> Result<Vec<String>> {
        ensure!(
            text.lines().count() == count,
            "{} needs one UTF-8 line per class, expected {count} labels",
            self.path
        );
        text.lines()
            .enumerate()
            .map(|(i, line)| {
                let name = match self.format {
                    Format::Lines => Some(line),
                    Format::Wordnet => line
                        .split_once(' ')
                        .filter(|(id, _)| {
                            id.len() == 9
                                && id.starts_with('n')
                                && id[1..].bytes().all(|b| b.is_ascii_digit())
                        })
                        .and_then(|(_, names)| names.split(',').next()),
                }
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.contains(['\r', '\0']))
                .with_context(|| {
                    format!(
                        "invalid label {} in {}, supply a nonempty {:?} entry",
                        i + 1,
                        self.path,
                        self.format
                    )
                })?;
                Ok(name.to_owned())
            })
            .collect()
    }
}

#[derive(Debug, Serialize)]
pub struct ClassificationInterface {
    pub input: nxrt_metadata::application::Port,
    pub classes: usize,
    pub outputs: std::collections::BTreeMap<&'static str, nxrt_metadata::application::Port>,
    #[serde(flatten)]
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
        let mut outputs: std::collections::BTreeMap<_, _> = [
            ("indices", vector("int64")),
            ("probabilities", vector("float32")),
        ]
        .into();
        let input = if binding.canvas.is_some() {
            outputs.insert("canvas", port.clone());
            super::canvas::source(port)?
        } else {
            port.clone()
        };
        if binding.labels.is_some() {
            outputs.insert(
                "labels",
                nxrt_metadata::application::Port {
                    dtype: "uint8".into(),
                    shape: vec![nxrt_metadata::TensorDimension::Any],
                },
            );
        }
        Ok(Self {
            input,
            classes: usize::try_from(*count)?,
            outputs,
            binding,
        })
    }
}

impl ClassificationInterface {
    pub(super) fn labels(&self) -> Option<&Labels> {
        self.binding.labels.as_ref()
    }
}

pub struct Classifier {
    pub(super) labels: Option<Vec<String>>,
    pub(super) model: TensorModel,
    pub(super) io: ClassificationInterface,
}

pub struct Ranking {
    /// Class IDs in descending logit order, breaking ties by ascending ID.
    pub indices: Vec<i64>,
    /// Softmax probabilities in the same order as indices.
    pub probabilities: Vec<f32>,
    /// Display names in rank order when declared by the package.
    pub labels: Option<Vec<String>>,
    pub canvas: Option<Tensor>,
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
        labels: None,
        canvas: None,
    })
}

impl Classifier {
    pub fn interface(&self) -> &ClassificationInterface {
        &self.io
    }
    pub fn classify(&mut self, input: &Tensor) -> Result<Ranking> {
        let b = &self.io.binding;
        let canvas = b
            .canvas
            .map(|policy| super::canvas::apply(Some(policy), &self.io.outputs["canvas"], input))
            .transpose()?;
        let input = canvas.as_ref().unwrap_or(input);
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
        let mut result = rank(row.try_as_slice_f32().context(
            "classification requires contiguous host float32 logits, declare a host output",
        )?)?;
        result.canvas = canvas;
        result.labels = self.labels.as_ref().map(|names| {
            result
                .indices
                .iter()
                .map(|&i| names[i as usize].clone())
                .collect()
        });
        Ok(result)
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
                    .all(|(i, k)| self.io.outputs.contains_key(*k) && !outputs[..i].contains(k)),
            "request declared classification outputs once each, got {outputs:?}, available {:?}",
            self.io.outputs.keys()
        );
        let ranking = self.classify(input)?;
        outputs
            .iter()
            .map(|&key| {
                Ok(if key == "indices" {
                    Tensor::from_i64(&[self.io.classes], &ranking.indices)?
                } else if key == "canvas" {
                    ranking.canvas.clone().context("declare canvas geometry")?
                } else if key == "labels" {
                    let names = ranking
                        .labels
                        .as_ref()
                        .context("declare classification labels")?
                        .join("\n");
                    Tensor::from_raw(
                        nxrt_ir::DataType::Uint8,
                        vec![names.len()],
                        names.as_bytes(),
                    )?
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
    fn validates_label_order_and_format() {
        let table = Labels {
            path: "labels.txt".into(),
            format: Format::Wordnet,
        };
        assert_eq!(
            table
                .parse("n00000001 cat, kitten\nn00000002 dog\n", 2)
                .unwrap(),
            ["cat", "dog"]
        );
        assert!(table.parse("cat", 1).is_err());
        assert!(table.parse("n00000001 ", 1).is_err());
        assert!(table.parse("n00000001 cat", 2).is_err());
    }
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

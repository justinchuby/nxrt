//! Portable Host projection and scoring for ONNX ML linear and SVM models.

use nxrt_ep_api::tensor::host::{to_dense_bytes, write_dense_bytes, write_dense_f32};
use nxrt_ep_api::{
    EpError, HostKernelData, HostKernelInput, HostKernelOutput, Kernel, KernelFactory, Result,
    TensorMut, TensorView,
};
use nxrt_ir::{
    DataType, Node, Shape, checked_expected_bytes, linear_classifier as classifier,
    linear_regressor::{self as regressor, Transform},
    svm_classifier,
    svm_regressor::{self as svm, KernelKind},
};

use crate::score_transform::{SOFTMAX_ZERO_EPSILON, logistic, probit, softmax};

pub mod device;
mod svm_classification;
use svm_classification::SvmClassifier;

pub const DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float64,
    DataType::Int32,
    DataType::Int64,
];

fn invalid(op: &str, detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{op}: {detail}"))
}

/// Validate transforms for which a legacy one-margin classifier needs probabilities.
pub fn validate_svm_classifier_transform(attrs: &svm_classifier::Attributes<'_>) -> Result<()> {
    if attrs.supports > 0
        && attrs.classes() == 2
        && attrs.probability.is_none()
        && matches!(attrs.transform, Transform::Probit)
    {
        return Err(invalid(
            svm_classifier::OP,
            "one-margin PROBIT requires calibrated probabilities; supply prob_a/prob_b or use a compatible score transform",
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum ScoreRows {
    Fixed { features: usize, count: usize },
    Binary { coefficients: usize },
}

#[derive(Clone, Copy)]
struct Layout {
    op: &'static str,
    scored: ScoreRows,
    classification_columns: Option<usize>,
    transform: Transform,
}

impl Layout {
    fn classifier(attrs: &classifier::Attributes<'_>) -> Result<Self> {
        let layout = Self {
            op: classifier::OP,
            scored: match (attrs.features, attrs.scored_classes) {
                (Some(features), Some(count)) => ScoreRows::Fixed { features, count },
                _ => ScoreRows::Binary {
                    coefficients: attrs.coefficients.len(),
                },
            },
            classification_columns: Some(attrs.classes()),
            transform: attrs.transform,
        };
        if let ScoreRows::Fixed { count, .. } = layout.scored {
            layout.validate_transform(count)?;
        }
        Ok(layout)
    }

    fn validate_transform(self, scored: usize) -> Result<()> {
        if self.op == classifier::OP && scored == 1 && matches!(self.transform, Transform::Probit) {
            return Err(invalid(
                self.op,
                "one-margin PROBIT is not supported; supply two explicit score rows or select a compatible provider",
            ));
        }
        Ok(())
    }

    fn scored(self, features: usize) -> Result<usize> {
        let scored = match self.scored {
            ScoreRows::Fixed {
                features: expected,
                count,
            } => {
                if features != expected {
                    return Err(invalid(
                        self.op,
                        format_args!(
                            "input has {features} features; supply the model's {expected} features per row"
                        ),
                    ));
                }
                count
            }
            // With two labels and no intercepts, the weight rows distinguish a
            // single binary margin from two independent class scores.
            ScoreRows::Binary { coefficients } if features != 0 => {
                if coefficients == features {
                    1
                } else if features.checked_mul(2) == Some(coefficients) {
                    2
                } else {
                    return Err(invalid(
                        self.op,
                        format_args!(
                            "input has {features} features but coefficients has {coefficients} entries; supply one or two weight rows of length {features}"
                        ),
                    ));
                }
            }
            ScoreRows::Binary { .. } => {
                return Err(invalid(
                    self.op,
                    "supply intercepts to disambiguate the score count for a zero-width binary input",
                ));
            }
        };
        self.validate_transform(scored)?;
        Ok(scored)
    }
}

struct Spec<'a> {
    layout: Layout,
    coefficients: &'a [f32],
    intercepts: Option<&'a [f32]>,
    labels: Option<classifier::Labels<'a>>,
    svm: Option<SvmSpec<'a>>,
}

enum SvmSpec<'a> {
    Regressor(svm::Attributes<'a>),
    Classifier(svm_classifier::Attributes<'a>),
}

fn validate_labels(op: &str, labels: classifier::Labels<'_>) -> Result<()> {
    if let classifier::Labels::Strings(values) = labels
        && values
            .iter()
            .any(|value| std::str::from_utf8(value).is_err())
    {
        return Err(invalid(op, "encode classlabels_strings as UTF-8"));
    }
    Ok(())
}

impl<'a> Spec<'a> {
    fn parse(node: &'a Node) -> Result<Self> {
        if node.op_type == classifier::OP {
            let attrs = classifier::Attributes::parse(node)
                .map_err(|detail| invalid(classifier::OP, detail))?;
            validate_labels(classifier::OP, attrs.labels)?;
            Ok(Self {
                layout: Layout::classifier(&attrs)?,
                coefficients: attrs.coefficients,
                intercepts: attrs.intercepts,
                labels: Some(attrs.labels),
                svm: None,
            })
        } else if node.op_type == svm_classifier::OP {
            let attrs = svm_classifier::Attributes::parse(node)
                .map_err(|detail| invalid(svm_classifier::OP, detail))?;
            validate_labels(svm_classifier::OP, attrs.labels)?;
            validate_svm_classifier_transform(&attrs)?;
            Ok(Self {
                layout: Layout {
                    op: svm_classifier::OP,
                    scored: ScoreRows::Fixed {
                        features: attrs.features,
                        count: attrs.score_count,
                    },
                    classification_columns: Some(attrs.score_count),
                    transform: attrs.transform,
                },
                coefficients: attrs.coefficients,
                intercepts: None,
                labels: Some(attrs.labels),
                svm: Some(SvmSpec::Classifier(attrs)),
            })
        } else if node.op_type == svm::OP {
            let attrs = svm::Attributes::parse(node).map_err(|detail| invalid(svm::OP, detail))?;
            Ok(Self {
                layout: Layout {
                    op: svm::OP,
                    scored: ScoreRows::Fixed {
                        features: attrs.features,
                        count: 1,
                    },
                    classification_columns: None,
                    transform: attrs.transform,
                },
                coefficients: attrs.coefficients,
                intercepts: None,
                labels: None,
                svm: Some(SvmSpec::Regressor(attrs)),
            })
        } else {
            let attrs = regressor::Attributes::parse(node)
                .map_err(|detail| invalid(regressor::OP, detail))?;
            Ok(Self {
                layout: Layout {
                    op: regressor::OP,
                    scored: ScoreRows::Fixed {
                        features: attrs.features,
                        count: attrs.targets,
                    },
                    classification_columns: None,
                    transform: attrs.transform,
                },
                coefficients: attrs.coefficients,
                intercepts: attrs.intercepts,
                labels: None,
                svm: None,
            })
        }
    }
}

enum Labels {
    Ints(Vec<i64>),
    Strings(Vec<String>),
}

pub struct LinearFactory;

impl KernelFactory for LinearFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        let validate = || {
            let spec = Spec::parse(node)?;
            let ([shape], [dtype]) = (shapes, dtypes) else {
                return Err(invalid(spec.layout.op, "bind one numeric tensor"));
            };
            if !DTYPES.contains(dtype) {
                return Err(invalid(
                    spec.layout.op,
                    format_args!("replace {dtype:?} input with Float32, Float64, Int32, or Int64"),
                ));
            }
            let features = match shape.as_slice() {
                [features] | [_, features] => features,
                _ => {
                    return Err(invalid(
                        spec.layout.op,
                        "bind [features] or [batch, features] input",
                    ));
                }
            };
            if let Some(features) = features.as_static() {
                spec.layout.scored(features)?;
            }
            Ok(())
        };
        validate().err().map(|error| error.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let spec = Spec::parse(node)?;
        let labels = match spec.labels {
            Some(classifier::Labels::Ints(labels)) => Some(Labels::Ints(labels.to_vec())),
            Some(classifier::Labels::Strings(labels)) => Some(Labels::Strings(
                labels
                    .iter()
                    .map(|label| {
                        String::from_utf8(label.clone()).map_err(|_| {
                            invalid(spec.layout.op, "encode classlabels_strings as UTF-8")
                        })
                    })
                    .collect::<Result<_>>()?,
            )),
            None => None,
        };
        Ok(Box::new(LinearModel {
            layout: spec.layout,
            coefficients: spec.coefficients.to_vec(),
            intercepts: spec.intercepts.map(<[f32]>::to_vec),
            labels,
            svm: spec.svm.map(|svm| match svm {
                SvmSpec::Regressor(attrs) => SvmModel::Regressor(SvmProjection {
                    rho: attrs.rho,
                    one_class: attrs.one_class,
                    supports: (attrs.supports > 0).then(|| SupportKernel {
                        vectors: attrs.support_vectors.to_vec(),
                        kind: attrs.kind,
                        parameters: attrs.parameters,
                    }),
                }),
                SvmSpec::Classifier(attrs) => SvmModel::Classifier(SvmClassifier::new(attrs)),
            }),
        }))
    }
}

struct LinearModel {
    layout: Layout,
    coefficients: Vec<f32>,
    intercepts: Option<Vec<f32>>,
    labels: Option<Labels>,
    svm: Option<SvmModel>,
}

enum SvmModel {
    Regressor(SvmProjection),
    Classifier(SvmClassifier),
}

struct SvmProjection {
    rho: f32,
    one_class: bool,
    supports: Option<SupportKernel>,
}

struct SupportKernel {
    vectors: Vec<f32>,
    kind: KernelKind,
    parameters: [f32; 3],
}

fn dot<const DOUBLE: bool>(sample: &[f64], weights: &[f32]) -> f64 {
    if DOUBLE {
        sample
            .iter()
            .zip(weights)
            .map(|(&x, &w)| x * f64::from(w))
            .sum()
    } else {
        f64::from(
            sample
                .iter()
                .zip(weights)
                .map(|(&x, &w)| x as f32 * w)
                .sum::<f32>(),
        )
    }
}

fn round<const DOUBLE: bool>(value: f64) -> f64 {
    if DOUBLE {
        value
    } else {
        f64::from(value as f32)
    }
}

impl SupportKernel {
    fn response<const DOUBLE: bool>(&self, sample: &[f64], index: usize) -> f64 {
        let width = sample.len();
        let support = &self.vectors[index * width..(index + 1) * width];
        let [gamma, offset, degree] = self.parameters.map(f64::from);
        match self.kind {
            KernelKind::Linear => dot::<DOUBLE>(sample, support),
            KernelKind::Rbf => {
                let squared = sample.iter().zip(support).fold(0.0, |sum, (&x, &v)| {
                    let delta = round::<DOUBLE>(x - f64::from(v));
                    round::<DOUBLE>(sum + round::<DOUBLE>(delta * delta))
                });
                round::<DOUBLE>(round::<DOUBLE>(-gamma * squared).exp())
            }
            KernelKind::Polynomial | KernelKind::Sigmoid => {
                let base = round::<DOUBLE>(
                    round::<DOUBLE>(gamma * dot::<DOUBLE>(sample, support)) + offset,
                );
                let value = if matches!(self.kind, KernelKind::Polynomial) {
                    base.powf(degree)
                } else {
                    base.tanh()
                };
                round::<DOUBLE>(value)
            }
        }
    }
}

impl SvmProjection {
    fn margin<const DOUBLE: bool>(&self, sample: &[f64], weights: &[f32]) -> f64 {
        let score = if let Some(supports) = &self.supports {
            weights
                .iter()
                .enumerate()
                .fold(0.0, |sum, (index, &weight)| {
                    let response = supports.response::<DOUBLE>(sample, index);
                    round::<DOUBLE>(sum + round::<DOUBLE>(f64::from(weight) * response))
                })
        } else {
            dot::<DOUBLE>(sample, weights)
        };
        round::<DOUBLE>(score + f64::from(self.rho))
    }
}

struct Predictions {
    scores: Vec<f32>,
    indices: Vec<usize>,
}

fn first_max(scores: &[f64]) -> usize {
    let mut best = 0;
    for (index, &value) in scores.iter().enumerate().skip(1) {
        if value > scores[best] {
            best = index;
        }
    }
    best
}

fn transform(scores: &mut [f64], transform: Transform, double: bool) {
    match transform {
        Transform::None => {}
        Transform::Logistic => scores
            .iter_mut()
            .for_each(|score| *score = logistic(*score)),
        Transform::Probit => scores.iter_mut().for_each(|score| *score = probit(*score)),
        Transform::Softmax => softmax(scores, None),
        Transform::SoftmaxZero => {
            let cutoff = if double {
                SOFTMAX_ZERO_EPSILON
            } else {
                f64::from(SOFTMAX_ZERO_EPSILON as f32)
            };
            softmax(scores, Some(cutoff));
        }
    }
}

impl LinearModel {
    fn dimensions(&self, shape: &[usize]) -> Result<(usize, usize, usize)> {
        let (rows, features) = match *shape {
            [features] => (1, features),
            [rows, features] => (rows, features),
            _ => {
                return Err(invalid(
                    self.layout.op,
                    format_args!("bind [features] or [batch, features] input, got {shape:?}"),
                ));
            }
        };
        Ok((rows, features, self.layout.scored(features)?))
    }

    fn predict(
        &self,
        dtype: DataType,
        shape: &[usize],
        bytes: &[u8],
        (rows, features, scored): (usize, usize, usize),
    ) -> Result<Predictions> {
        let op = self.layout.op;
        if checked_expected_bytes(dtype, shape) != Some(bytes.len()) {
            return Err(invalid(
                op,
                format_args!("input byte length does not match {dtype:?} shape {shape:?}"),
            ));
        }
        let read: fn(&[u8]) -> f64 = match dtype {
            DataType::Float64 if self.labels.is_some() => {
                |v| f64::from(f64::from_le_bytes(v.try_into().expect("8 byte chunk")) as f32)
            }
            DataType::Float64 => |v| f64::from_le_bytes(v.try_into().expect("8 byte chunk")),
            DataType::Float32 => {
                |v| f64::from(f32::from_le_bytes(v.try_into().expect("4 byte chunk")))
            }
            DataType::Int64 => {
                |v| f64::from(i64::from_le_bytes(v.try_into().expect("8 byte chunk")) as f32)
            }
            DataType::Int32 => {
                |v| f64::from(i32::from_le_bytes(v.try_into().expect("4 byte chunk")) as f32)
            }
            _ => {
                return Err(invalid(
                    op,
                    format_args!("bind a supported numeric dtype, got {dtype:?}"),
                ));
            }
        };
        let count = rows
            .checked_mul(self.layout.classification_columns.unwrap_or(scored))
            .ok_or_else(|| {
                invalid(
                    op,
                    "output size overflows; reduce batch size or the number of score columns",
                )
            })?;
        let mut scores = Vec::new();
        scores.try_reserve_exact(count).map_err(|error| {
            invalid(
                op,
                format_args!("cannot reserve {count} scores; reduce batch size: {error}"),
            )
        })?;
        let mut indices = Vec::new();
        if self.labels.is_some() {
            indices.try_reserve_exact(rows).map_err(|error| {
                invalid(
                    op,
                    format_args!("cannot reserve {rows} labels; reduce batch size: {error}"),
                )
            })?;
        }
        if rows == 0 {
            return Ok(Predictions { scores, indices });
        }
        let double = dtype == DataType::Float64 && self.labels.is_none();
        let mut svm_classifier = match &self.svm {
            Some(SvmModel::Classifier(model)) => Some((model, model.scratch()?)),
            _ => None,
        };
        let mut sample = vec![0.0; features];
        let mut raw = vec![0.0; scored];
        let mut elements = bytes.chunks_exact(dtype.byte_size());
        for _ in 0..rows {
            for value in &mut sample {
                *value = read(elements.next().expect("validated input byte count"));
            }
            if let Some((model, scratch)) = &mut svm_classifier {
                indices.push(model.evaluate(
                    &sample,
                    &self.coefficients,
                    &mut raw,
                    self.layout.transform,
                    scratch,
                ));
                scores.extend(raw.iter().map(|&value| value as f32));
                continue;
            }
            if let Some(SvmModel::Regressor(svm)) = &self.svm {
                let margin = if double {
                    svm.margin::<true>(&sample, &self.coefficients)
                } else {
                    svm.margin::<false>(&sample, &self.coefficients)
                };
                if svm.one_class {
                    scores.push(if margin > 0.0 { 1.0 } else { -1.0 });
                    continue;
                }
                raw[0] = margin;
            } else {
                for (index, value) in raw.iter_mut().enumerate() {
                    let weights = &self.coefficients[index * features..(index + 1) * features];
                    let bias = self.intercepts.as_ref().map_or(0.0, |biases| biases[index]);
                    *value = if double {
                        dot::<true>(&sample, weights) + f64::from(bias)
                    } else {
                        round::<false>(dot::<false>(&sample, weights) + f64::from(bias))
                    };
                }
            }
            if self.labels.is_some() {
                if let [margin] = raw.as_slice() {
                    indices.push(usize::from(*margin > 0.0));
                    if matches!(self.layout.transform, Transform::Logistic) {
                        scores.extend([logistic(-*margin) as f32, logistic(*margin) as f32]);
                    } else {
                        // The legacy ONNX Runtime / Drift one-margin score convention.
                        scores.extend([(1.0 - *margin) as f32, *margin as f32]);
                    }
                    continue;
                }
                indices.push(first_max(&raw));
            }
            transform(&mut raw, self.layout.transform, double);
            scores.extend(raw.iter().map(|&value| value as f32));
        }
        Ok(Predictions { scores, indices })
    }
}

impl Kernel for LinearModel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let op = self.layout.op;
        let [input] = inputs else {
            return Err(invalid(op, "bind one numeric input"));
        };
        let dims @ (rows, _, scored) = self.dimensions(input.shape)?;
        let (labels, output) = match (outputs, &self.labels) {
            ([output], None) => (None, output),
            ([labels, output], Some(Labels::Ints(values)))
                if !labels.is_absent()
                    && labels.dtype == DataType::Int64
                    && labels.shape == [rows] =>
            {
                (Some((labels, values)), output)
            }
            _ => {
                return Err(invalid(
                    op,
                    "bind the model's declared score output and, for classification, an Int64 [batch] or managed String label output",
                ));
            }
        };
        if input.is_absent()
            || output.is_absent()
            || output.dtype != DataType::Float32
            || output.shape != [rows, self.layout.classification_columns.unwrap_or(scored)]
        {
            return Err(invalid(
                op,
                "bind a Float32 score output with shape [batch, score columns]",
            ));
        }
        let data = to_dense_bytes(input)?;
        let predictions = self.predict(input.dtype, input.shape, &data, dims)?;
        if let Some((labels, values)) = labels {
            let bytes: Vec<_> = predictions
                .indices
                .into_iter()
                .flat_map(|i| values[i].to_le_bytes())
                .collect();
            write_dense_bytes(labels, &bytes)?;
        }
        write_dense_f32(output, &predictions.scores)
    }

    fn execute_managed_host(
        &self,
        inputs: &[HostKernelInput<'_>],
    ) -> Result<Vec<HostKernelOutput>> {
        let (
            [
                HostKernelInput::Raw {
                    dtype,
                    shape,
                    bytes,
                },
            ],
            Some(Labels::Strings(values)),
        ) = (inputs, &self.labels)
        else {
            return Err(invalid(
                self.layout.op,
                "bind one numeric tensor and a managed String label output",
            ));
        };
        let dims @ (rows, _, scored) = self.dimensions(shape)?;
        let predictions = self.predict(*dtype, shape, bytes, dims)?;
        Ok(vec![
            HostKernelOutput {
                shape: vec![rows],
                data: HostKernelData::Strings(
                    predictions
                        .indices
                        .into_iter()
                        .map(|i| values[i].clone())
                        .collect(),
                ),
            },
            HostKernelOutput {
                shape: vec![rows, self.layout.classification_columns.unwrap_or(scored)],
                data: HostKernelData::Raw {
                    dtype: DataType::Float32,
                    bytes: predictions
                        .scores
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect(),
                },
            },
        ])
    }
}

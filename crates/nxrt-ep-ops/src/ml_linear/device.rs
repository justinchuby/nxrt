//! Shared CUDA/HIP linear and SVM projection programs and launch geometry.

use nxrt_ep_api::{Result, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceId, Node, Shape, TensorLayout};

use super::{
    DTYPES, Layout, ScoreRows, Transform, classifier, invalid, regressor, svm, svm_classifier,
    validate_svm_classifier_transform,
};

mod svm_class;
use svm_class::ClassifierPolicy;

pub const SOURCE: &str = concat!(
    include_str!("cuda_hip_start.h"),
    "\n",
    include_str!("../score_transform/probit.h"),
    "\n",
    include_str!("../score_transform/softmax.h"),
    "\n",
    include_str!("cuda_hip_svm.h"),
    "\n",
    include_str!("cuda_hip_svm_class.h"),
    "\n",
    include_str!("cuda_hip_dispatch.h"),
);
pub const THREADS: u32 = 128;
const SCORE_WORKSPACE_BYTES: usize = 16 * 1024;
const ONE_CLASS: u32 = 5;

pub fn matches(node: &Node) -> bool {
    node.domain() == regressor::DOMAIN
        && matches!(
            node.op_type.as_str(),
            regressor::OP | classifier::OP | svm::OP | svm_classifier::OP
        )
}

pub struct LinearProgram<'a> {
    layout: Layout,
    weights: &'a [f32],
    biases: Option<&'a [f32]>,
    labels: Option<&'a [i64]>,
    svm: Option<svm::Attributes<'a>>,
    svm_classifier: Option<svm_classifier::Attributes<'a>>,
}

#[derive(Clone, Copy)]
pub struct LinearGeometry {
    layout: Layout,
    shared_bytes: u32,
    supports: u64,
    kernel_kind: u32,
    one_class: bool,
    classes: u64,
    classifier_policy: ClassifierPolicy,
}

pub struct LinearDispatch {
    pub rows: u64,
    pub features: u64,
    pub scored: u64,
    pub columns: u64,
    pub supports: u64,
    pub dtype: u32,
    pub transform: u32,
    pub kernel_kind: u32,
    pub classes: u64,
    pub classifier_policy: u32,
    pub blocks: u32,
    pub shared_bytes: u32,
}

impl<'a> LinearProgram<'a> {
    pub fn parse(node: &'a Node, opset: u64) -> Result<Self> {
        let op = node.op_type.as_str();
        if !matches(node) || !(1..=5).contains(&opset) || !node.overload.is_empty() {
            return Err(invalid(
                op,
                format_args!(
                    "use a supported standard ML linear or SVM schema under import 1 through 5, got {opset}"
                ),
            ));
        }
        if op == classifier::OP {
            let attrs =
                classifier::Attributes::parse(node).map_err(|detail| invalid(op, detail))?;
            let classifier::Labels::Ints(labels) = attrs.labels else {
                return Err(invalid(
                    op,
                    "device execution requires Int64 labels; select a provider supporting managed strings for string labels",
                ));
            };
            Ok(Self {
                layout: Layout::classifier(&attrs)?,
                weights: attrs.coefficients,
                biases: attrs.intercepts,
                labels: Some(labels),
                svm: None,
                svm_classifier: None,
            })
        } else if op == svm_classifier::OP {
            let attrs =
                svm_classifier::Attributes::parse(node).map_err(|detail| invalid(op, detail))?;
            validate_svm_classifier_transform(&attrs)?;
            let classifier::Labels::Ints(labels) = attrs.labels else {
                return Err(invalid(
                    op,
                    "device execution requires Int64 labels; select a provider supporting managed strings for string labels",
                ));
            };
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
                weights: attrs.coefficients,
                biases: None,
                labels: Some(labels),
                svm: None,
                svm_classifier: Some(attrs),
            })
        } else if op == svm::OP {
            let attrs = svm::Attributes::parse(node).map_err(|detail| invalid(op, detail))?;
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
                weights: attrs.coefficients,
                biases: None,
                labels: None,
                svm: Some(attrs),
                svm_classifier: None,
            })
        } else {
            let attrs = regressor::Attributes::parse(node).map_err(|detail| invalid(op, detail))?;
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
                weights: attrs.coefficients,
                biases: attrs.intercepts,
                labels: None,
                svm: None,
                svm_classifier: None,
            })
        }
    }

    fn max_scored_rows(&self) -> usize {
        match self.layout.scored {
            ScoreRows::Fixed { count, .. } => count,
            ScoreRows::Binary { .. } => 2,
        }
    }

    pub fn geometry(&self) -> Result<LinearGeometry> {
        let scored = self.max_scored_rows();
        let normalizes = matches!(
            self.layout.transform,
            Transform::Softmax | Transform::SoftmaxZero
        );
        let one_class = self.svm.as_ref().is_some_and(|model| model.one_class);
        let pairwise = self
            .svm_classifier
            .as_ref()
            .filter(|attrs| attrs.supports > 0);
        let shared_bytes = if let Some(pairwise) = pairwise {
            svm_class::shared_bytes(pairwise)?
        } else if normalizes && !one_class && (self.labels.is_none() || scored > 1) {
            scored.checked_mul(size_of::<f64>())
                .filter(|&bytes| bytes <= SCORE_WORKSPACE_BYTES)
                .ok_or_else(|| invalid(self.layout.op, format_args!(
                    "{scored} scores exceed the {SCORE_WORKSPACE_BYTES}-byte device workspace for score normalization; use fewer score rows or select a compatible provider"
                )))? as u32
        } else {
            0
        };
        Ok(LinearGeometry {
            layout: self.layout,
            shared_bytes,
            supports: pairwise.map_or_else(
                || self.svm.as_ref().map_or(0, |model| model.supports as u64),
                |model| model.supports as u64,
            ),
            kernel_kind: pairwise.map_or_else(
                || self.svm.as_ref().map_or(0, |model| model.kind as u32),
                |model| model.kind as u32,
            ),
            one_class,
            classes: self.labels.map_or(0, |labels| labels.len() as u64),
            classifier_policy: self
                .svm_classifier
                .as_ref()
                .map_or(ClassifierPolicy::Argmax, svm_class::policy),
        })
    }

    pub fn parameter_bytes(&self) -> Result<Vec<u8>> {
        if let Some(attrs) = &self.svm_classifier {
            return svm_class::parameters(attrs);
        }
        let bytes = self
            .weights
            .len()
            .checked_add(self.max_scored_rows())
            .and_then(|words| match self.svm.as_ref() {
                Some(model) if model.supports > 0 => words
                    .checked_add(model.parameters.len())
                    .and_then(|n| n.checked_add(model.support_vectors.len())),
                _ => Some(words),
            })
            .and_then(|words| words.checked_mul(size_of::<f32>()))
            .ok_or_else(|| {
                invalid(
                    self.layout.op,
                    "weight and bias table size overflows; reduce feature or score count",
                )
            })?;
        let mut table = Vec::new();
        reserve(&mut table, bytes, self.layout.op)?;
        table.extend(self.weights.iter().flat_map(|x| x.to_le_bytes()));
        if let Some(model) = self.svm.as_ref() {
            table.extend_from_slice(&model.rho.to_le_bytes());
            if model.supports > 0 {
                table.extend(
                    model
                        .parameters
                        .iter()
                        .chain(model.support_vectors)
                        .flat_map(|x| x.to_le_bytes()),
                );
            }
        } else if let Some(biases) = self.biases {
            table.extend(biases.iter().flat_map(|x| x.to_le_bytes()));
        } else {
            table.resize(bytes, 0);
        }
        Ok(table)
    }

    pub fn label_bytes(&self) -> Result<Option<Vec<u8>>> {
        let Some(labels) = self.labels else {
            return Ok(None);
        };
        let bytes = labels.len().checked_mul(size_of::<i64>()).ok_or_else(|| {
            invalid(
                self.layout.op,
                "label table size overflows; reduce class count",
            )
        })?;
        let mut table = Vec::new();
        reserve(&mut table, bytes, self.layout.op)?;
        table.extend(labels.iter().flat_map(|x| x.to_le_bytes()));
        Ok(Some(table))
    }
}

fn reserve(table: &mut Vec<u8>, bytes: usize, op: &str) -> Result<()> {
    table.try_reserve_exact(bytes).map_err(|error| {
        invalid(
            op,
            format_args!("cannot reserve {bytes} parameter bytes; reduce model size: {error}"),
        )
    })
}

impl LinearGeometry {
    pub fn admit(&self, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
        let op = self.layout.op;
        let ([shape], [dtype]) = (shapes, dtypes) else {
            return Err(invalid(
                op,
                "bind one numeric tensor and its shape metadata",
            ));
        };
        if !DTYPES.contains(dtype) {
            return Err(invalid(
                op,
                format_args!("bind numeric input, got {dtype:?}"),
            ));
        }
        let ([features] | [_, features]) = shape.as_slice() else {
            return Err(invalid(op, "bind a [features] or [batch, features] tensor"));
        };
        if let Some(features) = features.as_static() {
            self.layout.scored(features)?;
        } else if matches!(self.layout.scored, ScoreRows::Binary { .. })
            && matches!(self.layout.transform, Transform::Probit)
        {
            return Err(invalid(
                op,
                "PROBIT requires two explicit binary score rows; bind a known feature width or provide two intercepts",
            ));
        }
        Ok(())
    }

    pub fn check_layouts(node: &Node, shapes: &[Shape], layouts: &[TensorLayout]) -> Result<()> {
        let op = node.op_type.as_str();
        let ([shape], [layout]) = (shapes, layouts) else {
            return Err(invalid(op, "bind one input with tensor layout metadata"));
        };
        if layout.strides.is_some()
            && !nxrt_ir::as_static_shape(shape).is_some_and(|shape| layout.is_contiguous(&shape))
        {
            return Err(invalid(op, "materialize strided input before binding"));
        }
        Ok(())
    }

    pub fn dispatch(
        &self,
        input: &TensorView<'_>,
        outputs: &mut [TensorMut<'_>],
        device: DeviceId,
    ) -> Result<LinearDispatch> {
        let op = self.layout.op;
        let (rows, features) = match *input.shape {
            [features] => (1, features),
            [rows, features] => (rows, features),
            _ => return Err(invalid(op, "bind a [features] or [batch, features] tensor")),
        };
        if !DTYPES.contains(&input.dtype) {
            return Err(invalid(
                op,
                format_args!("bind numeric input, got {:?}", input.dtype),
            ));
        }
        let scored = self.layout.scored(features)?;
        let columns = self.layout.classification_columns.unwrap_or(scored);
        let (label_output, scores) = match (self.layout.classification_columns, outputs) {
            (None, [scores]) => (None, scores),
            (Some(_), [labels, scores]) if labels.shape == [rows] => (Some(labels), scores),
            _ => {
                return Err(invalid(
                    op,
                    "bind Float32 scores and, for a classifier, Int64 labels shaped [batch]",
                ));
            }
        };
        if scores.shape != [rows, columns] {
            return Err(invalid(
                op,
                format_args!("bind Float32 scores of shape [{rows}, {columns}]"),
            ));
        }
        crate::dense_device::validate_bindings(
            op,
            input,
            scores,
            device,
            input.dtype,
            DataType::Float32,
        )?;
        if let Some(labels) = label_output {
            crate::dense_device::validate_bindings(
                op,
                input,
                labels,
                device,
                input.dtype,
                DataType::Int64,
            )?;
            let a = labels.data_ptr_mut::<u8>().addr();
            let b = scores.data_ptr_mut::<u8>().addr();
            if rows != 0
                && (if a <= b {
                    b - a < labels.byte_size()
                } else {
                    a - b < scores.byte_size()
                })
            {
                return Err(invalid(op, "bind disjoint label and score output buffers"));
            }
        }
        let binary = self.layout.classification_columns.is_some() && scored == 1;
        let shared_bytes = if binary { 0 } else { self.shared_bytes };
        let blocks = if binary {
            rows.div_ceil(THREADS as usize)
        } else if shared_bytes == 0 && self.layout.classification_columns.is_none() {
            scores.numel().div_ceil(THREADS as usize)
        } else {
            rows
        }
        .min(65_535) as u32;
        Ok(LinearDispatch {
            rows: rows as u64,
            features: features as u64,
            scored: scored as u64,
            columns: columns as u64,
            supports: self.supports,
            dtype: input.dtype.to_onnx() as u32,
            transform: if self.one_class {
                ONE_CLASS
            } else {
                self.layout.transform as u32
            },
            kernel_kind: self.kernel_kind,
            classes: self.classes,
            classifier_policy: self.classifier_policy as u32,
            blocks,
            shared_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId, ValueId, static_shape};

    #[test]
    fn regression_workspace_limit_applies_only_to_row_normalization() {
        let mut node = Node::new(
            NodeId(0),
            regressor::OP,
            vec![Some(ValueId(0))],
            vec![ValueId(1)],
        );
        node.set_domain(regressor::DOMAIN);
        node.attributes
            .insert("coefficients".into(), Attribute::Floats(vec![]));
        node.attributes
            .insert("post_transform".into(), Attribute::String("SOFTMAX".into()));
        for targets in [2048, 2049] {
            node.attributes
                .insert("targets".into(), Attribute::Int(targets));
            let result = LinearProgram::parse(&node, 5).unwrap().geometry();
            if targets == 2048 {
                assert_eq!(result.unwrap().shared_bytes as usize, SCORE_WORKSPACE_BYTES);
            } else {
                assert!(
                    result
                        .err()
                        .unwrap()
                        .to_string()
                        .contains("device workspace")
                );
            }
        }
        node.attributes
            .insert("post_transform".into(), Attribute::String("PROBIT".into()));
        assert_eq!(
            LinearProgram::parse(&node, 5)
                .unwrap()
                .geometry()
                .unwrap()
                .shared_bytes,
            0
        );
    }

    #[test]
    fn device_binary_projection_handles_both_weight_layouts_and_validates_probit() {
        let mut node = Node::new(
            NodeId(0),
            classifier::OP,
            vec![Some(ValueId(0))],
            vec![ValueId(1), ValueId(2)],
        );
        node.set_domain(classifier::DOMAIN);
        node.attributes
            .insert("coefficients".into(), Attribute::Floats(vec![1.0, -1.0]));
        node.attributes.insert(
            "classlabels_ints".into(),
            Attribute::Ints(vec![i64::MAX, i64::MIN]),
        );
        node.attributes
            .insert("post_transform".into(), Attribute::String("PROBIT".into()));
        let program = LinearProgram::parse(&node, 5).unwrap();
        assert_eq!(
            program.parameter_bytes().unwrap().len(),
            size_of::<[f32; 4]>()
        );
        let geometry = program.geometry().unwrap();
        assert!(
            geometry
                .admit(&[static_shape([1, 1])], &[DataType::Float32])
                .is_ok()
        );
        let error = geometry
            .admit(&[static_shape([1, 2])], &[DataType::Float32])
            .unwrap_err();
        assert!(error.to_string().contains("one-margin PROBIT"), "{error}");
    }
}

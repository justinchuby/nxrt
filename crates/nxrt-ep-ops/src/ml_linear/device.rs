//! Shared CUDA/HIP regression program and launch geometry.

use nxrt_ep_api::{Result, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceId, Node, Shape, TensorLayout};

use super::{DTYPES, Transform, invalid, regressor};

pub const REGRESSION_SOURCE: &str = concat!(
    include_str!("regression_start.h"),
    "\n",
    include_str!("../score_transform/probit.h"),
    "\n",
    include_str!("../score_transform/softmax.h"),
    "\n",
    include_str!("regression_dispatch.h"),
);
pub const THREADS: u32 = 128;
const SCORE_WORKSPACE_BYTES: usize = 16 * 1024;
const OP: &str = regressor::OP;

pub fn matches_regressor(node: &Node) -> bool {
    node.domain() == regressor::DOMAIN && node.op_type == OP
}

pub struct RegressionProgram<'a> {
    attributes: regressor::Attributes<'a>,
}

#[derive(Clone, Copy)]
pub struct RegressionGeometry {
    features: usize,
    targets: usize,
    transform: Transform,
    shared_bytes: u32,
}

pub struct RegressionDispatch {
    pub rows: u64,
    pub features: u64,
    pub targets: u64,
    pub dtype: u32,
    pub transform: u32,
    pub blocks: u32,
    pub shared_bytes: u32,
}

impl<'a> RegressionProgram<'a> {
    pub fn parse(node: &'a Node, opset: u64) -> Result<Self> {
        if !(1..=5).contains(&opset) || !node.overload.is_empty() {
            return Err(invalid(
                OP,
                format_args!(
                    "use the standard ML LinearRegressor schema under import 1 through 5, got {opset}"
                ),
            ));
        }
        let attributes =
            regressor::Attributes::parse(node).map_err(|detail| invalid(OP, detail))?;
        Ok(Self { attributes })
    }

    pub fn geometry(&self) -> Result<RegressionGeometry> {
        let attrs = &self.attributes;
        let shared_bytes = if matches!(attrs.transform, Transform::Softmax | Transform::SoftmaxZero)
        {
            attrs.targets.checked_mul(size_of::<f64>())
                .filter(|&bytes| bytes <= SCORE_WORKSPACE_BYTES)
                .ok_or_else(|| invalid(OP, format_args!(
                    "{} targets exceed the {SCORE_WORKSPACE_BYTES}-byte device workspace for score normalization; use fewer targets or select a compatible provider",
                    attrs.targets
                )))? as u32
        } else {
            0
        };
        Ok(RegressionGeometry {
            features: attrs.features,
            targets: attrs.targets,
            transform: attrs.transform,
            shared_bytes,
        })
    }

    pub fn parameter_bytes(&self) -> Result<Vec<u8>> {
        let attrs = &self.attributes;
        let bytes = attrs
            .coefficients
            .len()
            .checked_add(attrs.targets)
            .and_then(|words| words.checked_mul(size_of::<f32>()))
            .ok_or_else(|| {
                invalid(
                    OP,
                    "weight and bias table size overflows; reduce feature or target count",
                )
            })?;
        let mut table = Vec::new();
        table.try_reserve_exact(bytes).map_err(|error| invalid(OP, format_args!(
            "cannot reserve {bytes} weight and bias bytes; reduce feature or target count: {error}"
        )))?;
        table.extend(attrs.coefficients.iter().flat_map(|x| x.to_le_bytes()));
        if let Some(intercepts) = attrs.intercepts {
            table.extend(intercepts.iter().flat_map(|x| x.to_le_bytes()));
        } else {
            table.resize(bytes, 0);
        }
        Ok(table)
    }
}

impl RegressionGeometry {
    pub fn admit(&self, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
        let ([shape], [dtype]) = (shapes, dtypes) else {
            return Err(invalid(
                OP,
                "bind one numeric tensor and its shape metadata",
            ));
        };
        if !DTYPES.contains(dtype) {
            return Err(invalid(
                OP,
                format_args!("bind numeric input, got {dtype:?}"),
            ));
        }

        let ([features] | [_, features]) = shape.as_slice() else {
            return Err(invalid(OP, "bind a [features] or [batch, features] tensor"));
        };
        if let Some(features) = features.as_static()
            && features != self.features
        {
            return Err(invalid(
                OP,
                format_args!(
                    "input has {features} features; the model needs {}",
                    self.features
                ),
            ));
        }
        Ok(())
    }

    pub fn check_layouts(shapes: &[Shape], layouts: &[TensorLayout]) -> Result<()> {
        let ([shape], [layout]) = (shapes, layouts) else {
            return Err(invalid(OP, "bind one input with tensor layout metadata"));
        };
        if layout.strides.is_some()
            && !nxrt_ir::as_static_shape(shape).is_some_and(|shape| layout.is_contiguous(&shape))
        {
            return Err(invalid(OP, "materialize strided input before binding"));
        }
        Ok(())
    }

    pub fn dispatch(
        &self,
        input: &TensorView<'_>,
        output: &mut TensorMut<'_>,
        device: DeviceId,
    ) -> Result<RegressionDispatch> {
        let (rows, features) = match *input.shape {
            [features] => (1, features),
            [rows, features] => (rows, features),
            _ => return Err(invalid(OP, "bind a [features] or [batch, features] tensor")),
        };
        if !DTYPES.contains(&input.dtype)
            || features != self.features
            || output.shape != [rows, self.targets]
        {
            return Err(invalid(
                OP,
                format_args!(
                    "bind numeric input with {} features and a Float32 [{rows}, {}] output",
                    self.features, self.targets
                ),
            ));
        }
        crate::dense_device::validate_bindings(
            OP,
            input,
            output,
            device,
            input.dtype,
            DataType::Float32,
        )?;
        let blocks = if self.shared_bytes == 0 {
            output.numel().div_ceil(THREADS as usize)
        } else {
            rows
        }
        .min(65_535) as u32;
        Ok(RegressionDispatch {
            rows: rows as u64,
            features: features as u64,
            targets: self.targets as u64,
            dtype: input.dtype.to_onnx() as u32,
            transform: self.transform as u32,
            blocks,
            shared_bytes: self.shared_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId, ValueId};

    #[test]
    fn regression_workspace_limit_applies_only_to_row_normalization() {
        let mut node = Node::new(NodeId(0), OP, vec![Some(ValueId(0))], vec![ValueId(1)]);
        node.set_domain(regressor::DOMAIN);
        node.attributes
            .insert("coefficients".into(), Attribute::Floats(vec![]));
        node.attributes
            .insert("post_transform".into(), Attribute::String("SOFTMAX".into()));
        for targets in [2048, 2049] {
            node.attributes
                .insert("targets".into(), Attribute::Int(targets));
            let result = RegressionProgram::parse(&node, 5).unwrap().geometry();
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
            RegressionProgram::parse(&node, 5)
                .unwrap()
                .geometry()
                .unwrap()
                .shared_bytes,
            0
        );
    }
}

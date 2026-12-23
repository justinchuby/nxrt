//! Convolutional residual pyramid with additive global token mixing.
use super::{conv_norm::pooled_classifier, spatial_conv::SpatialProjection};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Activation, Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::collections::BTreeMap;

const FLOAT: DataType = DataType::Float32;

pub struct NormalizedProjection {
    pub conv: SpatialProjection,
    pub norm: [Parameter; 4],
}

pub struct PointwiseMlp {
    pub expand: SpatialProjection,
    pub contract: SpatialProjection,
    pub activation: Activation,
}

pub struct ConvolutionalMixer {
    pub depthwise: NormalizedProjection,
    pub mlp: PointwiseMlp,
    pub scale: Parameter,
}

pub struct AdditiveMixer {
    pub local: ConvolutionalMixer,
    pub query: Linear,
    pub key: Linear,
    pub weight: Parameter,
    pub project: Linear,
    pub output: Linear,
    pub norm: [Parameter; 4],
    pub mlp: PointwiseMlp,
    pub scales: Option<[Parameter; 2]>,
}

pub struct AdditiveStage {
    pub local: Vec<ConvolutionalMixer>,
    pub global: AdditiveMixer,
    pub next: Option<NormalizedProjection>,
}

pub struct DistilledSpatialHead {
    pub norm: [Parameter; 4],
    pub classifiers: [LinearWeights; 2],
}

pub struct AdditiveSpatialAttention {
    pub input_channels: usize,
    pub epsilon: f32,
    pub stem: [NormalizedProjection; 2],
    pub stages: Vec<AdditiveStage>,
    pub head: Option<DistilledSpatialHead>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("additive spatial attention: {message}"))
}

fn normalize(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    let length = op.onnx("ReduceL2", &[x.into(), Input::Ints(&[-1])], &[])?;
    let length = op.onnx("Max", &[(&length).into(), Input::F32(1e-12)], &[])?;
    op.div(x, &length)
}

impl AdditiveSpatialAttention {
    fn bn(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        c: usize,
        norm: &[Parameter; 4],
    ) -> Result<Value> {
        if norm.iter().any(|p| p.binding().logical_shape != [c]) {
            return Err(invalid(format!(
                "BatchNorm vectors must match {c} channels"
            )));
        }
        let weight = norm
            .iter()
            .map(|p| read_parameter(op, p, FLOAT))
            .collect::<Result<Vec<_>>>()?;
        let mut args = vec![Input::Value(x)];
        args.extend(weight.iter().map(Input::Value));
        op.onnx(
            "BatchNormalization",
            &args,
            &[("epsilon", Attribute::Float(self.epsilon))],
        )
    }

    fn project(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        c: usize,
        p: &NormalizedProjection,
    ) -> Result<(Value, usize)> {
        let (x, out) = p.conv.forward(op, &self.tensors, x, c)?;
        Ok((self.bn(op, &x, out, &p.norm)?, out))
    }

    fn mlp(&self, op: &mut OpBuilder<'_>, x: &Value, c: usize, p: &PointwiseMlp) -> Result<Value> {
        let (x, inner) = p.expand.forward(op, &self.tensors, x, c)?;
        let x = p.activation.forward(op, x)?;
        let (x, out) = p.contract.forward(op, &self.tensors, &x, inner)?;
        if c != out {
            return Err(invalid(format!(
                "pointwise MLP returned {out} channels for a {c}-channel residual"
            )));
        }
        Ok(x)
    }

    fn residual(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        y: Value,
        c: usize,
        scale: Option<&Parameter>,
    ) -> Result<Value> {
        let y = if let Some(scale) = scale {
            if scale.binding().logical_shape != [c, 1, 1] {
                return Err(invalid(format!(
                    "residual scale must have original [{c},1,1] shape"
                )));
            }
            let scale = read_parameter(op, scale, FLOAT)?;
            op.mul(&y, &scale)?
        } else {
            y
        };
        op.add(x, &y)
    }

    fn local(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        c: usize,
        layer: &ConvolutionalMixer,
    ) -> Result<Value> {
        let (y, width) = self.project(op, x, c, &layer.depthwise)?;
        if width != c {
            return Err(invalid("local mixer must preserve residual channel width"));
        }
        let y = self.mlp(op, &y, c, &layer.mlp)?;
        self.residual(op, x, y, c, Some(&layer.scale))
    }

    fn global(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        c: usize,
        a: &AdditiveMixer,
    ) -> Result<Value> {
        let x = self.local(op, x, c, &a.local)?;
        let tokens = op.transpose(&x, &[0, 2, 3, 1])?;
        let shape = op.unary("Shape", &tokens)?;
        let tokens = op.reshape_to(&tokens, &[1, -1, c as i64])?;
        let query = a.query.forward(op, tokens.clone())?;
        let key = a.key.forward(op, tokens)?;
        let query = normalize(op, &query)?;
        let key = normalize(op, &key)?;
        let weight = read_parameter(op, &a.weight, FLOAT)?;
        let scores = op.onnx("MatMul", &[(&query).into(), (&weight).into()], &[])?;
        let scores = op.onnx(
            "Mul",
            &[(&scores).into(), Input::F32((c as f32).sqrt().recip())],
            &[],
        )?;
        // The source normalizes the singleton score axis, not the token axis.
        let scores = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let queries = op.mul(&scores, &query)?;
        let global = op.onnx("ReduceSum", &[(&queries).into(), Input::Ints(&[1])], &[])?;
        let out = op.mul(&global, &key)?;
        let out = a.project.forward(op, out)?;
        let out = op.add(&out, &query)?;
        let out = a.output.forward(op, out)?;
        let out = op.onnx("Reshape", &[(&out).into(), (&shape).into()], &[])?;
        let out = op.transpose(&out, &[0, 3, 1, 2])?;
        let x = self.residual(op, &x, out, c, a.scales.as_ref().map(|s| &s[0]))?;
        let y = self.bn(op, &x, c, &a.norm)?;
        let y = self.mlp(op, &y, c, &a.mlp)?;
        self.residual(op, &x, y, c, a.scales.as_ref().map(|s| &s[1]))
    }

    pub fn build(&self, limits: Limits) -> Result<(Graph, usize)> {
        if self.input_channels == 0
            || self.stages.is_empty()
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(invalid(
                "positive pixel channels and BatchNorm epsilon and nonempty stages are required",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let h = graph.symbol("image_height")?;
        let w = graph.symbol("image_width")?;
        let pixels = graph.input(
            "pixel_values",
            FLOAT,
            vec![1usize.into(), self.input_channels.into(), h, w],
        )?;
        let (x, width) = graph.ops().with_scope("additive_spatial_attention", |op| {
            let mut x = pixels;
            let mut width = self.input_channels;
            for p in &self.stem {
                (x, width) = self.project(op, &x, width, p)?;
                x = op.unary("Relu", &x)?;
            }
            for (i, stage) in self.stages.iter().enumerate() {
                (x, width) = op.with_scope(format!("stage/{i}"), |op| {
                    for (j, b) in stage.local.iter().enumerate() {
                        x =
                            op.with_scope(format!("local/{j}"), |op| self.local(op, &x, width, b))?;
                    }
                    x = self.global(op, &x, width, &stage.global)?;
                    if let Some(next) = &stage.next {
                        self.project(op, &x, width, next)
                    } else {
                        Ok((x, width))
                    }
                })?;
            }
            if let Some(head) = &self.head {
                let x = self.bn(op, &x, width, &head.norm)?;
                let (a, labels) =
                    pooled_classifier(op, &self.tensors, &x, width, &head.classifiers[0])?;
                let (b, other) =
                    pooled_classifier(op, &self.tensors, &x, width, &head.classifiers[1])?;
                if labels != other {
                    return Err(invalid(
                        "class and distillation heads must have the same label geometry",
                    ));
                }
                let x = op.add(&a, &b)?;
                Ok((
                    op.onnx("Mul", &[(&x).into(), Input::F32(0.5)], &[])?,
                    labels,
                ))
            } else {
                Ok((x, width))
            }
        })?;
        graph.output(
            if self.head.is_some() {
                "logits"
            } else {
                "hidden_states"
            },
            &x,
        )?;
        Ok((graph.finish()?, width))
    }
}

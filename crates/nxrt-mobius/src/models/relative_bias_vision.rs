//! Fixed-grid vision transformer with learned 2D attention biases.
use super::spatial_conv::{SpatialProjection, shaped_parameter};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Activation, LayerNorm, Linear, Mlp, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::collections::BTreeMap;

const FLOAT: DataType = DataType::Float32;
const MAX_IMAGE_SIDE: usize = 4096;
const MAX_TOKENS: usize = 1025;
const MAX_SCORE_ELEMENTS: usize = 32 * 1024 * 1024;

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("relative-bias vision: {message}"))
}

pub struct FixedGrid {
    image: usize,
    patch: usize,
    channels: usize,
    side: usize,
    tokens: usize,
    hidden: usize,
    heads: usize,
    head_dim: usize,
    attention_width: usize,
}

impl FixedGrid {
    pub fn new(
        image: usize,
        patch: usize,
        channels: usize,
        hidden: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        if !(1..=MAX_IMAGE_SIDE).contains(&image)
            || patch == 0
            || !image.is_multiple_of(patch)
            || channels == 0
            || i64::try_from(channels).is_err()
            || hidden == 0
            || i64::try_from(hidden).is_err()
        {
            return Err(invalid(format!(
                "image={image}, patch={patch}, channels={channels}, hidden={hidden}: use a positive image side at most {MAX_IMAGE_SIDE} divisible by its patch size, and positive Int64 channel and hidden widths"
            )));
        }
        let side = image / patch;
        let tokens = side * side + 1;
        if tokens > MAX_TOKENS
            || heads
                .checked_mul(tokens * tokens)
                .is_none_or(|n| n > MAX_SCORE_ELEMENTS)
        {
            return Err(invalid(format!(
                "{side}x{side} grid and {heads} heads exceed the {MAX_TOKENS}-token or {MAX_SCORE_ELEMENTS}-element attention score limit; select a smaller original model"
            )));
        }
        let attention_width = heads
            .checked_mul(head_dim)
            .filter(|&n| n > 0 && i64::try_from(n).is_ok())
            .ok_or_else(|| {
                invalid(format!(
                    "head count {heads} × head width {head_dim} must produce a positive Int64 attention width"
                ))
            })?;
        Ok(Self {
            image,
            patch,
            channels,
            side,
            tokens,
            hidden,
            heads,
            head_dim,
            attention_width,
        })
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    pub fn table_rows(&self) -> usize {
        (2 * self.side - 1).pow(2) + 3
    }

    pub fn attention_width(&self) -> usize {
        self.attention_width
    }

    fn relative_indices(&self, op: &mut OpBuilder<'_>) -> Result<Value> {
        let patches = self.tokens - 1;
        let stride = 2 * self.side - 1;
        // The separable raster coordinate gives the signed query-minus-key
        // displacement without embedding a quadratic index initializer.
        let coords: Vec<_> = (0..patches)
            .map(|index| (index / self.side * stride + index % self.side) as i64)
            .collect();
        let query = unsqueeze_literal(op, &coords, 1)?;
        let key = unsqueeze_literal(op, &coords, 0)?;
        let delta = op.sub(&query, &key)?;
        let center = ((self.side - 1) * (stride + 1)) as i64;
        let indices = op.onnx("Add", &[(&delta).into(), Input::I64(center)], &[])?;

        let cls_query = (self.table_rows() - 3) as i64;
        let cls_key = cls_query + 1;
        let cls_pair = cls_query + 2;
        let first_row: Vec<_> = std::iter::once(cls_pair)
            .chain(std::iter::repeat_n(cls_query, patches))
            .collect();
        let first_row = unsqueeze_literal(op, &first_row, 0)?;
        let first_column = unsqueeze_literal(op, &vec![cls_key; patches], 1)?;
        let patches = concat(op, &first_column, &indices, 1)?;
        concat(op, &first_row, &patches, 0)
    }
}

fn unsqueeze_literal(op: &mut OpBuilder<'_>, xs: &[i64], axis: i64) -> Result<Value> {
    op.onnx("Unsqueeze", &[Input::Ints(xs), Input::Ints(&[axis])], &[])
}

fn concat(op: &mut OpBuilder<'_>, lhs: &Value, rhs: &Value, axis: i64) -> Result<Value> {
    op.onnx(
        "Concat",
        &[lhs.into(), rhs.into()],
        &[("axis", Attribute::Int(axis))],
    )
}

pub struct AffineNormWeights {
    pub scale: String,
    pub bias: String,
}

pub struct RelativeBiasBlock {
    pub before_attention: AffineNormWeights,
    pub query: LinearWeights,
    pub key: LinearWeights,
    pub value: LinearWeights,
    pub attention_output: LinearWeights,
    pub local_bias: Option<String>,
    pub before_mlp: AffineNormWeights,
    pub up: LinearWeights,
    pub down: LinearWeights,
    pub residual_scales: Option<[String; 2]>,
}

pub enum Pooling {
    /// Normalize the CLS token with the encoder's final per-token normalization.
    ClassToken(AffineNormWeights),
    /// Exclude CLS, average the raw patch rows, then apply the pooler's normalization.
    MeanPatches(AffineNormWeights),
}

pub enum RelativeBiasOutput {
    Classifier {
        pooling: Pooling,
        classifier: LinearWeights,
        labels: usize,
    },
    Features {
        final_norm: Option<AffineNormWeights>,
    },
    MaskedTokens {
        mask_token: String,
        final_norm: Option<AffineNormWeights>,
        head_norm: AffineNormWeights,
        head: LinearWeights,
        vocabulary: usize,
    },
}

pub struct RelativeBiasVision {
    pub grid: FixedGrid,
    pub patch_weight: String,
    pub patch_bias: String,
    pub class_token: String,
    pub absolute_positions: Option<String>,
    pub shared_bias: Option<String>,
    pub blocks: Vec<RelativeBiasBlock>,
    pub intermediate: usize,
    pub activation: Activation,
    pub epsilon: f32,
    pub output: RelativeBiasOutput,
    pub tensors: BTreeMap<String, TensorBinding>,
}

impl RelativeBiasVision {
    fn parameter(&self, name: &str, dims: &[usize]) -> Result<Parameter> {
        shaped_parameter(&self.tensors, name, dims)
    }

    fn read(&self, op: &mut OpBuilder<'_>, name: &str, dims: &[usize]) -> Result<Value> {
        read_parameter(op, &self.parameter(name, dims)?, FLOAT)
    }

    fn norm(&self, weights: &AffineNormWeights) -> Result<LayerNorm> {
        let width = [self.grid.hidden];
        LayerNorm::new(
            self.parameter(&weights.scale, &width)?,
            Some(self.parameter(&weights.bias, &width)?),
            self.epsilon,
            FLOAT,
        )
    }

    fn linear(&self, weights: &LinearWeights, output: usize, input: usize) -> Result<Linear> {
        if weights.scale.is_some() {
            return Err(invalid(format!(
                "projection {:?} has a separate scale; supply an ordinary Float32 affine projection",
                weights.weight
            )));
        }
        Linear::new(
            self.parameter(&weights.weight, &[output, input])?,
            weights
                .bias
                .as_deref()
                .map(|bias| self.parameter(bias, &[output]))
                .transpose()?,
            FLOAT,
        )
    }

    fn embed(
        &self,
        op: &mut OpBuilder<'_>,
        pixels: &Value,
        mask: Option<(&Value, &str)>,
    ) -> Result<Value> {
        let g = &self.grid;
        self.parameter(
            &self.patch_weight,
            &[g.hidden, g.channels, g.patch, g.patch],
        )?;
        let (patches, _) = SpatialProjection {
            weight: self.patch_weight.clone(),
            bias: self.patch_bias.clone(),
            stride: g.patch,
            padding: 0,
            groups: 1,
        }
        .forward(op, &self.tensors, pixels, g.channels)?;
        let patches = op.reshape_to(&patches, &[1, g.hidden as i64, (g.tokens - 1) as i64])?;
        let patches = op.transpose(&patches, &[0, 2, 1])?;
        let patches = if let Some((mask, name)) = mask {
            let mask = op.onnx("Unsqueeze", &[mask.into(), Input::Ints(&[-1])], &[])?;
            let mask = op.cast(&mask, FLOAT)?;
            let keep = op.onnx("Sub", &[Input::F32(1.), (&mask).into()], &[])?;
            let visible = op.mul(&patches, &keep)?;
            let token = self.read(op, name, &[1, 1, g.hidden])?;
            let replacements = op.mul(&token, &mask)?;
            op.add(&visible, &replacements)?
        } else {
            patches
        };
        let class = self.read(op, &self.class_token, &[1, 1, g.hidden])?;
        let tokens = concat(op, &class, &patches, 1)?;
        if let Some(position) = &self.absolute_positions {
            let position = self.read(op, position, &[1, g.tokens, g.hidden])?;
            op.add(&tokens, &position)
        } else {
            Ok(tokens)
        }
    }

    fn bias(&self, op: &mut OpBuilder<'_>, indices: &Value, name: &str) -> Result<Value> {
        let g = &self.grid;
        let table = self.read(op, name, &[g.table_rows(), g.heads])?;
        let indexed = op.onnx("Gather", &[(&table).into(), indices.into()], &[])?;
        op.transpose(&indexed, &[2, 0, 1])
    }

    fn attention(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        block: &RelativeBiasBlock,
        bias: Option<&Value>,
    ) -> Result<Value> {
        let g = &self.grid;
        let mut projection = |weights: &LinearWeights, permutation: &[i64]| {
            let projected = self
                .linear(weights, g.attention_width, g.hidden)?
                .forward(op, x.clone())?;
            let split = op.reshape_to(
                &projected,
                &[1, g.tokens as i64, g.heads as i64, g.head_dim as i64],
            )?;
            op.transpose(&split, permutation)
        };
        let q = projection(&block.query, &[0, 2, 1, 3])?;
        let k = projection(&block.key, &[0, 2, 3, 1])?;
        let v = projection(&block.value, &[0, 2, 1, 3])?;
        let scores = op.onnx("MatMul", &[(&q).into(), (&k).into()], &[])?;
        let scale = Input::F32((g.head_dim as f32).sqrt().recip());
        let scores = op.onnx("Mul", &[(&scores).into(), scale], &[])?;
        let scores = if let Some(bias) = bias {
            op.add(&scores, bias)?
        } else {
            scores
        };
        let probs = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let attended = op.onnx("MatMul", &[(&probs).into(), (&v).into()], &[])?;
        let attended = op.transpose(&attended, &[0, 2, 1, 3])?;
        let attended = op.reshape_to(&attended, &[1, g.tokens as i64, g.attention_width as i64])?;
        self.linear(&block.attention_output, g.hidden, g.attention_width)?
            .forward(op, attended)
    }

    fn block(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        block: &RelativeBiasBlock,
        indices: Option<&Value>,
        shared_bias: Option<&Value>,
    ) -> Result<Value> {
        let local_bias = block
            .local_bias
            .as_deref()
            .map(|name| {
                self.bias(
                    op,
                    indices.ok_or_else(|| invalid("missing fixed-grid relative indices"))?,
                    name,
                )
            })
            .transpose()?;
        let both = match (local_bias.as_ref(), shared_bias) {
            (Some(local), Some(shared)) => Some(op.add(local, shared)?),
            _ => None,
        };
        let bias = both.as_ref().or(local_bias.as_ref()).or(shared_bias);
        let normalized = self.norm(&block.before_attention)?.forward(op, x.clone())?;
        let mut attention = self.attention(op, &normalized, block, bias)?;
        let hidden = self.grid.hidden;
        if let Some([first, _]) = &block.residual_scales {
            let scale = self.read(op, first, &[hidden])?;
            attention = op.mul(&scale, &attention)?;
        }
        let x = op.add(&attention, &x)?;
        let normalized = self.norm(&block.before_mlp)?.forward(op, x.clone())?;
        let mut mlp = Mlp::new(
            self.linear(&block.up, self.intermediate, hidden)?,
            self.linear(&block.down, hidden, self.intermediate)?,
            self.activation,
        )?
        .forward(op, normalized)?;
        if let Some([_, second]) = &block.residual_scales {
            let scale = self.read(op, second, &[hidden])?;
            mlp = op.mul(&scale, &mlp)?;
        }
        op.add(&mlp, &x)
    }

    fn patch_rows(&self, op: &mut OpBuilder<'_>, tokens: &Value) -> Result<Value> {
        op.onnx(
            "Slice",
            &[
                tokens.into(),
                Input::Ints(&[1]),
                Input::Ints(&[self.grid.tokens as i64]),
                Input::Ints(&[1]),
            ],
            &[],
        )
    }

    fn pool(&self, op: &mut OpBuilder<'_>, tokens: Value, pooling: &Pooling) -> Result<Value> {
        let (pooled, norm) = match pooling {
            Pooling::ClassToken(norm) => (
                op.onnx(
                    "Gather",
                    &[(&tokens).into(), Input::I64(0)],
                    &[("axis", Attribute::Int(1))],
                )?,
                norm,
            ),
            Pooling::MeanPatches(norm) => {
                let patches = self.patch_rows(op, &tokens)?;
                let mean = op.onnx(
                    "ReduceMean",
                    &[(&patches).into(), Input::Ints(&[1])],
                    &[("keepdims", Attribute::Int(0))],
                )?;
                (mean, norm)
            }
        };
        // Normalizing a single selected row is equivalent to normalizing all rows then selecting it.
        self.norm(norm)?.forward(op, pooled)
    }

    /// Emit batch-one NCHW `pixel_values` to raw `logits` or final `hidden_states`.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        if self.blocks.is_empty()
            || self.intermediate == 0
            || i64::try_from(self.intermediate).is_err()
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(invalid(
                "supply nonempty blocks, a positive Int64 intermediate width, and finite positive epsilon",
            ));
        }
        if let Some((name, weight)) = self.tensors.iter().find(|(_, w)| {
            w.storage_dtype != FLOAT
                || w.packed_format.is_some()
                || w.storage_shape != w.logical_shape
        }) {
            return Err(invalid(format!(
                "{name:?} has {:?} storage {:?}; this profile requires original, unpacked Float32 parameters without layout changes",
                weight.storage_dtype, weight.storage_shape
            )));
        }
        let g = &self.grid;
        let mut graph = GraphBuilder::new(limits);
        let pixels = graph.input(
            "pixel_values",
            FLOAT,
            vec![
                1usize.into(),
                g.channels.into(),
                g.image.into(),
                g.image.into(),
            ],
        )?;
        let mask = match &self.output {
            RelativeBiasOutput::MaskedTokens { mask_token, .. } => Some((
                graph.input(
                    "bool_masked_pos",
                    DataType::Bool,
                    vec![1usize.into(), (g.tokens - 1).into()],
                )?,
                mask_token.as_str(),
            )),
            _ => None,
        };
        let output = graph.ops().with_scope("relative_bias_vision", |op| {
            let mut x = self.embed(
                op,
                &pixels,
                mask.as_ref().map(|(value, name)| (value, *name)),
            )?;
            let indices = (self.shared_bias.is_some()
                || self.blocks.iter().any(|block| block.local_bias.is_some()))
            .then(|| g.relative_indices(op))
            .transpose()?;
            let shared = indices
                .as_ref()
                .zip(self.shared_bias.as_deref())
                .map(|(indices, name)| self.bias(op, indices, name))
                .transpose()?;
            for (i, block) in self.blocks.iter().enumerate() {
                x = op.with_scope(format!("blocks/{i}"), |op| {
                    self.block(op, x, block, indices.as_ref(), shared.as_ref())
                })?;
            }
            match &self.output {
                RelativeBiasOutput::Classifier {
                    pooling,
                    classifier,
                    labels,
                } => {
                    if *labels == 0 || i64::try_from(*labels).is_err() {
                        return Err(invalid(format!(
                            "classifier label width {labels} must be positive and fit Int64"
                        )));
                    }
                    let x = self.pool(op, x, pooling)?;
                    let logits = self.linear(classifier, *labels, g.hidden)?.forward(op, x)?;
                    Ok(("logits", logits))
                }
                RelativeBiasOutput::Features { final_norm } => {
                    let x = match final_norm {
                        Some(norm) => self.norm(norm)?.forward(op, x)?,
                        None => x,
                    };
                    Ok(("hidden_states", x))
                }
                RelativeBiasOutput::MaskedTokens {
                    final_norm,
                    head_norm,
                    head,
                    vocabulary,
                    ..
                } => {
                    if *vocabulary == 0 || i64::try_from(*vocabulary).is_err() {
                        return Err(invalid(format!(
                            "visual vocabulary size {vocabulary} must be positive and fit Int64"
                        )));
                    }
                    let x = self.patch_rows(op, &x)?;
                    let x = if let Some(norm) = final_norm {
                        self.norm(norm)?.forward(op, x)?
                    } else {
                        x
                    };
                    let x = self.norm(head_norm)?.forward(op, x)?;
                    let logits = self.linear(head, *vocabulary, g.hidden)?.forward(op, x)?;
                    Ok(("logits", logits))
                }
            }
        })?;
        graph.output(output.0, &output.1)?;
        graph.finish()
    }
}

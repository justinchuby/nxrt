//! Shared non-causal bidirectional encoder, T5 encoder-decoder, and masked
//! diffusion Transformer builders. All weights and geometry arrive as explicit
//! typed definitions; container frontends supply already interpreted roles.
mod convolution;
mod disentangled;
#[path = "dynamic_conv_encoder.rs"]
mod dynamic_conv_encoder;
#[path = "grouped_conv_encoder.rs"]
pub mod grouped_conv_encoder;
#[path = "local_window_encoder.rs"]
mod local_window_encoder;

pub use convolution::FirstLayerConvolution;
pub(crate) use convolution::{FirstLayerConvParameters, apply_first_layer_convolution};
pub use disentangled::{DisentangledPosition, DisentangledScale, RelativeProjection};
pub(crate) use disentangled::{position_heads, select_position_scores};
pub use dynamic_conv_encoder::DynamicConvEncoderLayer;

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    functional::rms_norm,
    models::dense::{NormalizationKind, QkvWeights, Rotary, RotaryFactors, RotaryLayout},
    nn::{
        Activation, ExpertActivation, ExpertGateUp, ExpertLinear, LayerNorm, Linear, RmsNorm,
        RoutedMlp, RouterScore, Routing, SelectedNormalization, read_parameter,
        read_parameter_rows,
    },
    state::KvSpec,
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};
use std::collections::BTreeMap;

fn bad(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("non-causal encoder: {detail}"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderPooling {
    None,
    Mean,
    Cls,
    LastToken,
    Rank,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderNormPlacement {
    /// Post-norm residual (`Norm(x + sublayer(x))`): BERT, Nomic-BERT, Jina-BERT.
    PostNorm,
    /// Pre-norm residual (`x + sublayer(Norm(x))`): ModernBERT, NeoBERT, EuroBERT,
    /// Llama-Embed, T5, Dream, LLaDA, RND1.
    PreNorm,
    /// Pre- and post-sublayer norm (`x + PostNorm(sublayer(PreNorm(x)))`):
    /// EmbeddingGemma, EmbeddingGemma2.
    PreAndPostNorm,
}

#[derive(Clone, Debug)]
pub struct NormSpec {
    pub kind: NormalizationKind,
    pub weight: String,
    pub bias: Option<String>,
    pub epsilon: f32,
}

#[derive(Clone, Debug)]
pub enum EncoderQkNorm {
    None,
    PerHeadRms {
        query: String,
        key: String,
        epsilon: f32,
        unit_v_rms: bool,
    },
    FullWidthLayer {
        query: Option<NormSpec>,
        key: Option<NormSpec>,
    },
}

#[derive(Clone, Debug)]
pub enum EncoderPosEncoding {
    None,
    Rotary {
        base: f64,
        scale: f32,
        layout: RotaryLayout,
        rotary_width: usize,
        factors: RotaryFactors,
        cos_sin_scale: f32,
        yarn: Option<(usize, f32, f32, f32)>,
    },
    /// Full-head rotation from original `[positions, head_width]` rows with sine followed by cosine.
    RotaryTable {
        table: String,
        layout: RotaryLayout,
        rotate_value: bool,
    },
    Disentangled(Box<DisentangledPosition>),
    SymmetricAlibi {
        max_bias: f32,
    },
    T5RelativeBias {
        table: String,
        num_buckets: usize,
        max_distance: usize,
    },
}

#[derive(Clone, Debug)]
pub enum EncoderFfn {
    Plain {
        up: LinearWeights,
        down: LinearWeights,
        activation: Activation,
    },
    /// Two equal halves in a source `[2 * n_ff, hidden]` projection.
    SplitGated {
        projection: LinearWeights,
        order: SplitGateOrder,
        down: LinearWeights,
        activation: Activation,
    },
    Gated {
        gate: LinearWeights,
        up: LinearWeights,
        down: LinearWeights,
        activation: Activation,
    },
    MoE {
        router: LinearWeights,
        gate_exps: Option<String>,
        up_exps: String,
        down_exps: String,
        experts: usize,
        selected: usize,
        activation: Activation,
        normalize: bool,
        output_scale: f32,
    },
}

#[derive(Clone, Copy, Debug)]
pub enum SplitGateOrder {
    GateUp,
    UpGate,
}

#[derive(Clone, Debug)]
pub struct PerLayerEmbedLayer {
    pub inp_gate: LinearWeights,
    pub proj: LinearWeights,
    pub post_norm: NormSpec,
    pub out_scale: String,
}

#[derive(Clone, Debug)]
pub struct EncoderLayerDefinition {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub attention_scale: f32,
    pub qkv: QkvWeights,
    pub qk_norm: EncoderQkNorm,
    pub attn_out: LinearWeights,
    pub positional: EncoderPosEncoding,
    /// Symmetric sliding-window total width (`|i - j| <= w / 2`) if local SWA.
    pub symmetric_window: Option<usize>,
    pub attn_norm: Option<NormSpec>,
    pub attn_post_norm: Option<NormSpec>,
    /// Jina-BERT-v2 optional double residual LayerNorm (`blk.i.attn_norm_2`).
    pub attn_norm_2: Option<NormSpec>,
    pub ffn_norm: Option<NormSpec>,
    pub ffn_post_norm: Option<NormSpec>,
    /// Optional depthwise 1D conv applied to normalized FFN input (`tiny-voca`).
    pub ffn_pre_dwconv: Option<(String, Option<String>)>,
    pub ffn: EncoderFfn,
    pub per_layer_embed: Option<PerLayerEmbedLayer>,
}

#[derive(Clone, Debug)]
pub enum EncoderLayer {
    Attention(Box<EncoderLayerDefinition>),
    Fourier(Box<FourierEncoderLayer>),
    GroupedConv(Box<grouped_conv_encoder::GroupedConvEncoderLayer>),
    DynamicConv(Box<DynamicConvEncoderLayer>),
    Windowed {
        layer: Box<EncoderLayerDefinition>,
        radius: usize,
    },
}

impl From<EncoderLayerDefinition> for EncoderLayer {
    fn from(layer: EncoderLayerDefinition) -> Self {
        Self::Attention(Box::new(layer))
    }
}

#[derive(Clone, Debug)]
pub struct FourierEncoderLayer {
    pub mix_norm: NormSpec,
    pub up: LinearWeights,
    pub down: LinearWeights,
    pub activation: Activation,
    pub output_norm: NormSpec,
}

#[derive(Clone, Debug)]
pub struct PerLayerEmbedInput {
    pub model_proj: LinearWeights,
    pub proj_norm: NormSpec,
    pub per_layer_width: usize,
}

#[derive(Clone, Debug)]
pub enum EncoderHead {
    /// Emit `[1, seq, out_dim]` per-token hidden states after optional dense
    /// projection layers (`dense_2`, `dense_3`, or `output.weight` projection).
    HiddenStates {
        projections: Vec<LinearWeights>,
        output_dim: usize,
    },
    /// Mean-pool visible projected tokens, then normalize each sentence vector.
    SentenceMeanNormalized { projection: LinearWeights },
    /// Retrieve a first-token embedding, with an optional linear projection.
    FirstTokenEmbedding { projection: Option<LinearWeights> },
    /// Emit per-token vocabulary logits after the checkpoint's masked-language transform.
    MaskedLanguageModel(Box<MaskedLanguageHead>),
    /// Emit both per-token vocabulary logits and the first-token sentence relationship logits.
    Pretraining(Box<EncoderPretrainingHead>),
    /// Emit one vector of raw scores from the first token of the sequence.
    SequenceClassification(Box<SequenceClassificationHead>),
    /// Apply a task-selected projection, optionally after a normalized transform.
    Classification(Box<ClassificationHead>),
    /// Emit one raw score per token as `[1, sequence]`.
    TokenScores(Box<TokenScoreHead>),
    /// Emit `[1, seq, vocab]` logits for masked diffusion language models
    /// (`dream`, `llada`, `llada-moe`, `rnd1`).
    MaskedDiffusionLm {
        output: LinearWeights,
        output_vocab: usize,
    },
}

#[derive(Clone, Debug)]
pub struct MaskedLanguageHead {
    pub transform: PredictionTransform,
    pub decoder: LinearWeights,
    pub vocab_size: usize,
}

#[derive(Clone, Debug)]
pub struct EncoderPretrainingHead {
    pub masked: MaskedLanguageHead,
    pub sentence: SequenceClassificationHead,
    pub objective: SentenceObjective,
}

#[derive(Clone, Copy, Debug)]
pub enum SentenceObjective {
    NextSentence,
    SentenceOrder,
}

impl SentenceObjective {
    fn output_name(self) -> &'static str {
        match self {
            Self::NextSentence => "seq_relationship_logits",
            Self::SentenceOrder => "sop_logits",
        }
    }
}

#[derive(Clone, Debug)]
pub struct PredictionTransform {
    pub dense: LinearWeights,
    pub activation: Activation,
    pub norm: NormSpec,
}

#[derive(Clone, Copy, Debug)]
pub enum ClassificationTask {
    SequenceCls,
    SequenceMean,
    Token,
    Span,
}

#[derive(Clone, Debug)]
pub struct ClassificationHead {
    pub task: ClassificationTask,
    pub transform: Option<PredictionTransform>,
    pub output: LinearWeights,
}

#[derive(Clone, Copy, Debug)]
pub enum EncoderActivation {
    Tanh,
    Elementwise(Activation),
}

impl EncoderActivation {
    fn forward(self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        match self {
            Self::Tanh => op.unary("Tanh", &x),
            Self::Elementwise(activation) => activation.forward(op, x),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SequenceClassificationHead {
    pub transform: LinearWeights,
    pub activation: EncoderActivation,
    pub output: LinearWeights,
    pub labels: usize,
}

#[derive(Clone, Debug)]
pub struct TokenScoreHead {
    pub transform: LinearWeights,
    pub activation: Activation,
    pub output: LinearWeights,
}

#[derive(Clone, Debug)]
pub struct T5CrossDecoderLayer {
    pub self_norm: NormSpec,
    pub self_qkv: QkvWeights,
    pub self_o: LinearWeights,
    pub self_q_norm: Option<String>,
    pub self_k_norm: Option<String>,
    pub self_rel_bias: Option<String>,
    pub cross_norm: NormSpec,
    pub cross_q: LinearWeights,
    pub cross_k: LinearWeights,
    pub cross_v: LinearWeights,
    pub cross_o: LinearWeights,
    pub cross_q_norm: Option<String>,
    pub cross_k_norm: Option<String>,
    pub ffn_norm: NormSpec,
    pub ffn: EncoderFfn,
}

#[derive(Clone, Debug)]
pub struct T5DecoderDefinition {
    pub heads: usize,
    pub kv_heads: usize,
    pub cross_kv_heads: usize,
    pub head_width: usize,
    pub attention_scale: f32,
    pub self_rope: Option<(usize, f64, f32, RotaryLayout)>,
    pub num_buckets: usize,
    pub max_distance: usize,
    pub epsilon: f32,
    pub layers: Vec<T5CrossDecoderLayer>,
    pub output_norm: NormSpec,
    pub output: LinearWeights,
    pub output_vocab: usize,
    pub decoder_start_token_id: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct EncoderEmbeddingProjection {
    pub input_width: usize,
    pub weights: LinearWeights,
    pub order: EmbeddingProjectionOrder,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddingProjectionOrder {
    NormalizeThenProject,
    ProjectThenNormalize,
}

#[derive(Clone, Copy, Debug, Default)]
pub enum EmbeddingSumOrder {
    #[default]
    SegmentsThenPositions,
    PositionsThenSegments,
}

#[derive(Clone, Debug)]
pub struct EncoderDefinition {
    pub arch: String,
    pub hidden: usize,
    pub context: usize,
    pub input_vocab: usize,
    pub embedding: String,
    pub embedding_scale: f32,
    /// Optional small-width embedding view and its ordered linear projection.
    pub token_embd_proj: Option<EncoderEmbeddingProjection>,
    pub token_types: Option<String>,
    pub position_embedding: Option<String>,
    pub embedding_norm: Option<NormSpec>,
    /// Apply the numeric input mask to normalized embedding rows before the first layer.
    pub mask_embeddings: bool,
    pub norm_placement: EncoderNormPlacement,
    pub per_layer_input: Option<PerLayerEmbedInput>,
    pub layers: Vec<EncoderLayer>,
    pub first_layer_convolution: Option<FirstLayerConvolution>,
    pub final_norm: Option<NormSpec>,
    pub head: EncoderHead,
    pub pooling: EncoderPooling,
    pub t5_decoder: Option<T5DecoderDefinition>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

pub struct BuiltEncoderModel {
    pub graph: Graph,
    pub source_bindings: Vec<TensorBinding>,
    pub input_vocab: usize,
    pub output_dim: usize,
    pub max_sequence_length: usize,
    pub pooling: EncoderPooling,
    /// Name of the first graph output; additional outputs are described by `graph`.
    pub output_name: String,
    pub is_diffusion: bool,
    pub output_vocab: Option<usize>,
}

enum HeadValues {
    Single(Value),
    Pair {
        primary: Value,
        secondary: Value,
        secondary_name: &'static str,
    },
}

/// Optional explicit request ports for token-based encoders.
#[derive(Clone, Copy, Debug, Default)]
pub struct EncoderRequestPorts {
    /// Accept an Int64 [1, sequence] `attention_mask`; nonzero entries are visible keys.
    pub attention_mask: bool,
    /// Accept Int64 [1, sequence] `token_type_ids` instead of using segment zero.
    pub token_type_ids: bool,
    /// Indexing rule for an original absolute position embedding table.
    pub positions: EncoderPositions,
}

pub struct MediaPlaceholder<'a> {
    pub name: &'a str,
    pub token_id: i64,
    pub dtype: DataType,
}

#[derive(Clone, Copy, Debug, Default)]
pub enum EncoderPositions {
    #[default]
    SequenceOrder,
    /// Padding uses its own row. Positions of other tokens start at pad_id + 1
    /// and do not advance across padding tokens, regardless of the attention mask.
    PaddingOffset { pad_id: i64 },
}

pub struct BuiltT5DecoderModel {
    pub graph: Graph,
    pub state_groups: Vec<nxrt_metadata::DecoderStateGroup>,
    pub source_bindings: Vec<TensorBinding>,
    pub input_vocab: usize,
    pub output_vocab: usize,
    pub max_sequence_length: usize,
    pub decoder_start_token_id: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct T5DecoderOptions {
    /// Accept the encoder's original Int64 [1, encoder_sequence] key mask.
    pub encoder_attention_mask: bool,
    /// Optional Float32 gain applied after final decoder normalization and before the head.
    pub logits_gain: Option<f32>,
}

pub struct NonCausalEncoder {
    def: EncoderDefinition,
    max_inline_bytes: usize,
    embedding_sum_order: EmbeddingSumOrder,
}

/// Cache only the views a particular encoder consumes. Padding-relative
/// embeddings and Fourier mixing may never need absolute sequence order.
#[derive(Default)]
struct SequenceOrder {
    indices: Option<Value>,
    row: Option<Value>,
    column: Option<Value>,
}

impl SequenceOrder {
    fn indices(&mut self, op: &mut OpBuilder, port: &Value) -> Result<Value> {
        if let Some(value) = &self.indices {
            return Ok(value.clone());
        }
        let extent = op.shape_span(port, 1..2)?;
        let length = op.onnx("Squeeze", &[(&extent).into(), Input::Ints(&[0])], &[])?;
        let value = op.onnx(
            "Range",
            &[Input::I64(0), (&length).into(), Input::I64(1)],
            &[],
        )?;
        self.indices = Some(value.clone());
        Ok(value)
    }

    fn row(&mut self, op: &mut OpBuilder, port: &Value) -> Result<Value> {
        if let Some(value) = &self.row {
            return Ok(value.clone());
        }
        let indices = self.indices(op, port)?;
        let value = op.onnx("Unsqueeze", &[(&indices).into(), Input::Ints(&[0])], &[])?;
        self.row = Some(value.clone());
        Ok(value)
    }

    fn column(&mut self, op: &mut OpBuilder, port: &Value) -> Result<Value> {
        if let Some(value) = &self.column {
            return Ok(value.clone());
        }
        let indices = self.indices(op, port)?;
        let value = op.onnx("Unsqueeze", &[(&indices).into(), Input::Ints(&[1])], &[])?;
        self.column = Some(value.clone());
        Ok(value)
    }
}

impl NonCausalEncoder {
    pub fn new(def: EncoderDefinition, max_inline_bytes: usize) -> Result<Self> {
        if def.hidden == 0
            || def.context == 0
            || def.input_vocab == 0
            || (def.layers.is_empty() && def.t5_decoder.is_none())
        {
            return Err(bad(
                "encoder requires positive hidden width, context, vocab size, and at least one encoder or decoder layer",
            ));
        }
        if !def.tensors.contains_key(&def.embedding) {
            return Err(bad(format!(
                "missing required token embedding tensor {:?}",
                def.embedding
            )));
        }
        if def.layers.iter().any(|layer| {
            matches!(
                layer,
                EncoderLayer::GroupedConv(_) | EncoderLayer::DynamicConv(_)
            )
        }) && (!matches!(def.norm_placement, EncoderNormPlacement::PostNorm)
            || def.per_layer_input.is_some())
        {
            return Err(bad(
                "convolutional encoder blocks require post-residual normalization without per-layer token embeddings",
            ));
        }
        Ok(Self {
            def,
            max_inline_bytes,
            embedding_sum_order: EmbeddingSumOrder::default(),
        })
    }

    pub fn with_embedding_sum_order(mut self, order: EmbeddingSumOrder) -> Self {
        self.embedding_sum_order = order;
        self
    }

    pub fn source_context(&self) -> usize {
        self.def.context
    }

    pub fn pooling(&self) -> EncoderPooling {
        self.def.pooling
    }

    pub fn is_diffusion(&self) -> bool {
        matches!(self.def.head, EncoderHead::MaskedDiffusionLm { .. })
    }

    pub fn has_t5_decoder(&self) -> bool {
        self.def.t5_decoder.is_some()
    }

    pub fn definition(&self) -> &EncoderDefinition {
        &self.def
    }

    fn param(&self, name: &str) -> Result<Parameter> {
        let binding = self
            .def
            .tensors
            .get(name)
            .ok_or_else(|| bad(format!("missing required weight tensor {name:?}")))?
            .clone();
        Ok(Parameter::new(binding))
    }

    fn make_linear(&self, w: &LinearWeights) -> Result<Linear> {
        let weight = self.param(&w.weight)?;
        let bias = w.bias.as_deref().map(|b| self.param(b)).transpose()?;
        Linear::new(weight, bias, DataType::Float32)
    }

    fn make_grouped_projection(
        &self,
        weights: &LinearWeights,
        groups: usize,
        widths: [usize; 3],
        biases: &[Option<String>; 3],
    ) -> Result<crate::nn::Projection3> {
        let [query, key, value] = biases
            .each_ref()
            .map(|name| name.as_deref().map(|name| self.param(name)).transpose());
        crate::nn::Projection3::grouped(
            self.make_linear(weights)?,
            groups,
            widths,
            [query?, key?, value?],
        )
    }

    fn prediction_transform(
        &self,
        op: &mut OpBuilder<'_>,
        transform: &PredictionTransform,
        x: Value,
    ) -> Result<Value> {
        let x = self.make_linear(&transform.dense)?.forward(op, x)?;
        let x = transform.activation.forward(op, x)?;
        self.apply_norm(op, &transform.norm, x)
    }

    fn encoder_attention_output(
        &self,
        op: &mut OpBuilder<'_>,
        layer: &EncoderLayerDefinition,
        ctx: Value,
        batch: i64,
    ) -> Result<Value> {
        let ctx = op.transpose(&ctx, &[0, 2, 1, 3])?;
        let ctx = op.reshape_to(&ctx, &[batch, -1, (layer.heads * layer.head_width) as i64])?;
        self.make_linear(&layer.attn_out)?.forward(op, ctx)
    }

    fn fourier_layer(
        &self,
        op: &mut OpBuilder<'_>,
        layer: &FourierEncoderLayer,
        x: &Value,
    ) -> Result<Value> {
        let complex = op.onnx("Unsqueeze", &[x.into(), Input::Ints(&[-1])], &[])?;
        let hidden_freq = op.onnx(
            "DFT",
            &[(&complex).into(), Input::Missing, Input::I64(2)],
            &[],
        )?;
        let mixed = op.onnx(
            "DFT",
            &[(&hidden_freq).into(), Input::Missing, Input::I64(1)],
            &[],
        )?;
        let real = op.onnx(
            "Gather",
            &[(&mixed).into(), Input::I64(0)],
            &[("axis", Attribute::Int(-1))],
        )?;
        let residual = op.add(x, &real)?;
        let x = self.apply_norm(op, &layer.mix_norm, residual)?;
        let up = self.make_linear(&layer.up)?.forward(op, x.clone())?;
        let activated = layer.activation.forward(op, up)?;
        let down = self.make_linear(&layer.down)?.forward(op, activated)?;
        let residual = op.add(&x, &down)?;
        self.apply_norm(op, &layer.output_norm, residual)
    }

    fn masked_language_logits(
        &self,
        op: &mut OpBuilder<'_>,
        head: &MaskedLanguageHead,
        x: Value,
    ) -> Result<Value> {
        let x = self.prediction_transform(op, &head.transform, x)?;
        self.make_linear(&head.decoder)?.forward(op, x)
    }

    fn sequence_classification_logits(
        &self,
        op: &mut OpBuilder<'_>,
        head: &SequenceClassificationHead,
        x: &Value,
    ) -> Result<Value> {
        let first = first_token(op, x)?;
        let x = self.make_linear(&head.transform)?.forward(op, first)?;
        let x = head.activation.forward(op, x)?;
        let output = self.make_linear(&head.output)?;
        if output.output_width() != head.labels {
            return Err(bad(format!(
                "sequence classifier {:?} has {} rows but declares {} labels; restore the original label projection",
                head.output.weight,
                output.output_width(),
                head.labels
            )));
        }
        output.forward(op, x)
    }

    fn apply_norm(&self, op: &mut OpBuilder<'_>, spec: &NormSpec, x: Value) -> Result<Value> {
        match spec.kind {
            NormalizationKind::Rms => {
                RmsNorm::new(self.param(&spec.weight)?, spec.epsilon, DataType::Float32)?
                    .forward(op, x)
            }
            NormalizationKind::Layer => {
                let bias = spec.bias.as_deref().map(|b| self.param(b)).transpose()?;
                LayerNorm::new(
                    self.param(&spec.weight)?,
                    bias,
                    spec.epsilon,
                    DataType::Float32,
                )?
                .forward(op, x)
            }
        }
    }

    fn apply_ffn(&self, op: &mut OpBuilder<'_>, ffn: &EncoderFfn, x: Value) -> Result<Value> {
        match ffn {
            EncoderFfn::Plain {
                up,
                down,
                activation,
            } => {
                let h = self.make_linear(up)?.forward(op, x)?;
                let h = activation.forward(op, h)?;
                self.make_linear(down)?.forward(op, h)
            }
            EncoderFfn::SplitGated {
                projection,
                order,
                down,
                activation,
            } => {
                let proj = self.make_linear(projection)?;
                let total = proj.output_width();
                if total % 2 != 0 || total == 0 {
                    return Err(bad(format!(
                        "split-gated FFN projection width {total} must be a positive even integer"
                    )));
                }
                let half = (total / 2) as i64;
                let joined = proj.forward(op, x)?;
                let mut parts = op.onnx_multi(
                    "Split",
                    2,
                    &[(&joined).into(), Input::Ints(&[half, half])],
                    &[("axis", Attribute::Int(-1))],
                )?;
                let second = parts.pop().unwrap();
                let first = parts.pop().unwrap();
                let (gate, up) = match order {
                    SplitGateOrder::GateUp => (first, second),
                    SplitGateOrder::UpGate => (second, first),
                };
                let gated = activation.gated(op, gate, up)?;
                self.make_linear(down)?.forward(op, gated)
            }
            EncoderFfn::Gated {
                gate,
                up,
                down,
                activation,
            } => {
                let g = self.make_linear(gate)?.forward(op, x.clone())?;
                let u = self.make_linear(up)?.forward(op, x)?;
                let gated = activation.gated(op, g, u)?;
                self.make_linear(down)?.forward(op, gated)
            }
            EncoderFfn::MoE {
                router,
                gate_exps,
                up_exps,
                down_exps,
                experts: _,
                selected,
                activation,
                normalize,
                output_scale,
            } => {
                let router_lin = self.make_linear(router)?;
                let up = ExpertLinear::new(self.param(up_exps)?)?;
                let down = ExpertLinear::new(self.param(down_exps)?)?;
                let (gate_up, act) = match gate_exps {
                    Some(g) => (
                        ExpertGateUp::separate(ExpertLinear::new(self.param(g)?)?, up)?,
                        ExpertActivation::Gated(*activation),
                    ),
                    None => (
                        ExpertGateUp::plain(up),
                        ExpertActivation::Plain(*activation),
                    ),
                };
                let routing = Routing {
                    selected: *selected,
                    normalization: if *normalize {
                        SelectedNormalization::Sum { floor: 1e-20 }
                    } else {
                        SelectedNormalization::None
                    },
                    output_scale: *output_scale,
                };
                let moe = RoutedMlp::with_options(
                    router_lin,
                    gate_up,
                    down,
                    act,
                    routing,
                    RouterScore::Softmax,
                    None,
                )?;
                moe.forward(op, x)
            }
        }
    }

    pub fn build(
        &self,
        context_limit: Option<std::num::NonZeroUsize>,
        limits: Limits,
    ) -> Result<BuiltEncoderModel> {
        self.build_with_source(
            nxrt_metadata::SequenceInputKind::TokenIds,
            context_limit,
            limits,
        )
    }

    pub fn build_with_source(
        &self,
        sequence_source: nxrt_metadata::SequenceInputKind,
        context_limit: Option<std::num::NonZeroUsize>,
        limits: Limits,
    ) -> Result<BuiltEncoderModel> {
        self.build_with_ports(
            sequence_source,
            EncoderRequestPorts::default(),
            context_limit,
            limits,
            &[],
            Some(1),
        )
    }

    pub fn build_with_token_ports(
        &self,
        ports: EncoderRequestPorts,
        context_limit: Option<std::num::NonZeroUsize>,
        limits: Limits,
    ) -> Result<BuiltEncoderModel> {
        self.build_with_ports(
            nxrt_metadata::SequenceInputKind::TokenIds,
            ports,
            context_limit,
            limits,
            &[],
            Some(1),
        )
    }

    /// Replace selected token rows with caller-supplied text-width feature rows.
    pub fn build_with_media_ports(
        &self,
        ports: EncoderRequestPorts,
        media: &[MediaPlaceholder<'_>],
        context_limit: Option<std::num::NonZeroUsize>,
        limits: Limits,
    ) -> Result<BuiltEncoderModel> {
        self.build_with_ports(
            nxrt_metadata::SequenceInputKind::TokenIds,
            ports,
            context_limit,
            limits,
            media,
            Some(1),
        )
    }

    /// Build independent token rows with a shared sequence extent. Restrict
    /// batching to dense attention encoders whose positions broadcast across rows.
    /// Pass None for a symbolic batch shared by token IDs and masks.
    pub fn build_token_batch(
        &self,
        batch: impl Into<Option<std::num::NonZeroUsize>>,
        ports: EncoderRequestPorts,
        context_limit: Option<std::num::NonZeroUsize>,
        limits: Limits,
    ) -> Result<BuiltEncoderModel> {
        let batch = batch.into().map(std::num::NonZeroUsize::get);
        if batch != Some(1)
            && (!matches!(self.def.head, EncoderHead::HiddenStates { .. })
                || self.def.per_layer_input.is_some()
                || self.def.first_layer_convolution.is_some()
                || !self.def.layers.iter().all(|layer| {
                    matches!(layer, EncoderLayer::Attention(layer)
                if matches!(layer.positional,EncoderPosEncoding::T5RelativeBias{..}))
                }))
        {
            return Err(bad(
                "token batches require dense relative-bias attention and hidden-state output",
            ));
        }
        self.build_with_ports(
            nxrt_metadata::SequenceInputKind::TokenIds,
            ports,
            context_limit,
            limits,
            &[],
            batch,
        )
    }

    fn build_with_ports(
        &self,
        sequence_source: nxrt_metadata::SequenceInputKind,
        ports: EncoderRequestPorts,
        context_limit: Option<std::num::NonZeroUsize>,
        limits: Limits,
        media: &[MediaPlaceholder<'_>],
        batch: Option<usize>,
    ) -> Result<BuiltEncoderModel> {
        let _ = self.max_inline_bytes;
        if ports.token_type_ids && self.def.token_types.is_none() {
            return Err(bad(
                "token_type_ids requires an original token-type embedding table; supply the source binding or omit the input port",
            ));
        }
        if let EncoderPositions::PaddingOffset { pad_id } = ports.positions {
            let rows = self
                .def
                .position_embedding
                .as_ref()
                .and_then(|name| self.def.tensors.get(name))
                .and_then(|binding| binding.logical_shape.first());
            if sequence_source != nxrt_metadata::SequenceInputKind::TokenIds
                || !usize::try_from(pad_id)
                    .ok()
                    .zip(rows)
                    .is_some_and(|(pad, rows)| pad < *rows)
            {
                return Err(bad(format!(
                    "pad-offset positions require input_ids and a valid padding row; pad_id={pad_id}, position rows={rows:?}"
                )));
            }
        }
        let max_seq = context_limit.map_or(self.def.context, |l| self.def.context.min(l.get()));
        let mut graph = GraphBuilder::new(limits);
        let seq_sym = graph.symbol("sequence")?;
        let rows = match batch {
            Some(n) => n.into(),
            None => graph.symbol("batch")?,
        };
        let token_shape = vec![rows, seq_sym];
        // A zero reshape dimension copies axis zero from the projection.
        let batch =
            i64::try_from(batch.unwrap_or(0)).map_err(|_| bad("encoder batch exceeds int64"))?;
        let (seq_port, raw_embeds) = match sequence_source {
            nxrt_metadata::SequenceInputKind::TokenIds => {
                let ids = graph.input("input_ids", DataType::Int64, token_shape.clone())?;
                (ids, None)
            }
            nxrt_metadata::SequenceInputKind::InputsEmbeds => {
                let emb = graph.input(
                    "inputs_embeds",
                    DataType::Float32,
                    vec![1usize.into(), seq_sym, self.def.hidden.into()],
                )?;
                (emb.clone(), Some(emb))
            }
        };
        let attention_mask = ports
            .attention_mask
            .then(|| graph.input("attention_mask", DataType::Int64, token_shape.clone()))
            .transpose()?;
        let mut feature_rows = Vec::with_capacity(media.len());
        for (i, port) in media.iter().enumerate() {
            if usize::try_from(port.token_id).map_or(true, |id| id >= self.def.input_vocab)
                || media[..i].iter().any(|p| p.token_id == port.token_id)
                || !matches!(
                    port.dtype,
                    DataType::Float32 | DataType::BFloat16 | DataType::Float16
                )
            {
                return Err(bad(format!(
                    "media port {:?} needs a unique in-vocabulary placeholder ID and floating rows",
                    port.name
                )));
            }
            let rows = graph.symbol(&format!("media_rows_{i}"))?;
            feature_rows.push(graph.input(
                port.name,
                port.dtype,
                vec![rows, self.def.hidden.into()],
            )?);
        }
        let token_type_ids = ports
            .token_type_ids
            .then(|| graph.input("token_type_ids", DataType::Int64, token_shape))
            .transpose()?;
        // Block-local attention indexes the original binary mask directly.
        let needs_padding = self.def.layers.iter().any(|layer| {
            !matches!(
                layer,
                EncoderLayer::Windowed { .. } | EncoderLayer::Fourier(_)
            )
        });
        let padding_mask = attention_mask
            .as_ref()
            .filter(|_| needs_padding)
            .map(|mask| graph.ops().kv_padding(mask))
            .transpose()?;

        // SqueezeBERT and ConvBERT use a finite additive penalty, including
        // on fully masked rows. Keep that behavior when using ONNX Attention.
        let conv_bias = if self.def.layers.iter().any(|layer| {
            matches!(
                layer,
                EncoderLayer::GroupedConv(_) | EncoderLayer::DynamicConv(_)
            )
        }) {
            padding_mask
                .as_ref()
                .map(|mask| {
                    graph.ops().onnx(
                        "Where",
                        &[mask.into(), Input::F32(0.), Input::F32(f32::MIN)],
                        &[],
                    )
                })
                .transpose()?
        } else {
            None
        };

        let mut order = SequenceOrder::default();

        // Input embeddings (or pre-conditioned `inputs_embeds` for voice/stress TTS encoders)
        let mut x = if let Some(emb) = raw_embeds {
            emb
        } else {
            graph.ops().with_scope("encoder/embed", |scope| {
                let table = self.param(&self.def.embedding)?;
                let emb = read_parameter_rows(scope, &table, &seq_port, DataType::Float32)?;
                let mut emb = if (self.def.embedding_scale - 1.0).abs() > 1e-7 {
                    scope.onnx(
                        "Mul",
                        &[(&emb).into(), Input::F32(self.def.embedding_scale)],
                        &[],
                    )?
                } else {
                    emb
                };
                if let Some(projection) = &self.def.token_embd_proj
                    && table.binding().logical_shape.last().copied() != Some(projection.input_width)
                {
                    emb = scope.onnx(
                        "Slice",
                        &[
                            (&emb).into(),
                            Input::Ints(&[0]),
                            Input::Ints(&[projection.input_width as i64]),
                            Input::Ints(&[2]),
                        ],
                        &[],
                    )?;
                }
                let segments = if let Some(tt_key) = &self.def.token_types {
                    let tt_param = self.param(tt_key)?;
                    let type_emb = if let Some(ids) = &token_type_ids {
                        read_parameter_rows(scope, &tt_param, ids, DataType::Float32)?
                    } else {
                        let zero = scope.onnx(
                            "Constant",
                            &[],
                            &[(
                                "value",
                                Attribute::Tensor(TensorData::from_raw(
                                    DataType::Int64,
                                    vec![1],
                                    0i64.to_le_bytes().to_vec(),
                                )),
                            )],
                        )?;
                        let row0 = read_parameter_rows(scope, &tt_param, &zero, DataType::Float32)?;
                        scope.onnx("Unsqueeze", &[(&row0).into(), Input::Ints(&[0])], &[])?
                    };
                    Some(type_emb)
                } else {
                    None
                };
                let positions = if let Some(pos_key) = &self.def.position_embedding {
                    let pos_param = self.param(pos_key)?;
                    let indices = match ports.positions {
                        EncoderPositions::SequenceOrder => order.row(scope, &seq_port)?,
                        EncoderPositions::PaddingOffset { pad_id } => {
                            let is_pad = scope.onnx(
                                "Equal",
                                &[(&seq_port).into(), Input::I64(pad_id)],
                                &[],
                            )?;
                            let valid = scope.onnx("Not", &[(&is_pad).into()], &[])?;
                            let steps = scope.cast(&valid, DataType::Int64)?;
                            let counts =
                                scope.onnx("CumSum", &[(&steps).into(), Input::I64(1)], &[])?;
                            let indices = scope.mul(&counts, &steps)?;
                            scope.onnx("Add", &[(&indices).into(), Input::I64(pad_id)], &[])?
                        }
                    };
                    Some(read_parameter_rows(
                        scope,
                        &pos_param,
                        &indices,
                        DataType::Float32,
                    )?)
                } else {
                    None
                };
                let additions = match self.embedding_sum_order {
                    EmbeddingSumOrder::SegmentsThenPositions => [segments, positions],
                    EmbeddingSumOrder::PositionsThenSegments => [positions, segments],
                };
                for addition in additions.iter().flatten() {
                    emb = scope.add(&emb, addition)?;
                }
                if let Some(projection) = &self.def.token_embd_proj
                    && projection.order == EmbeddingProjectionOrder::ProjectThenNormalize
                {
                    emb = self.make_linear(&projection.weights)?.forward(scope, emb)?;
                }
                if let Some(norm) = &self.def.embedding_norm {
                    emb = self.apply_norm(scope, norm, emb)?;
                }
                if let Some(projection) = &self.def.token_embd_proj
                    && projection.order == EmbeddingProjectionOrder::NormalizeThenProject
                {
                    emb = self.make_linear(&projection.weights)?.forward(scope, emb)?;
                }
                Ok(emb)
            })?
        };

        if self.def.mask_embeddings
            && let Some(mask) = &attention_mask
        {
            let mut op = graph.ops();
            let mask = convolution::row_weights(&mut op, mask)?;
            x = op.mul(&x, &mask)?;
        }

        for (port, rows) in media.iter().zip(&feature_rows) {
            x = super::embedding::replace_token_rows(
                &mut graph.ops(),
                &seq_port,
                x,
                port.token_id,
                rows,
            )?;
        }

        // Optional EmbeddingGemma2 per-layer input projection: [1, seq, n_layer, n_embd_per_layer]
        let per_layer_all = if let Some(ple) = &self.def.per_layer_input {
            let val = graph.ops().with_scope("encoder/per_layer_input", |scope| {
                let proj = self
                    .make_linear(&ple.model_proj)?
                    .forward(scope, x.clone())?;
                let inv_sqrt = 1.0 / (self.def.hidden as f32).sqrt();
                let scaled = scope.onnx("Mul", &[(&proj).into(), Input::F32(inv_sqrt)], &[])?;
                let reshaped = scope.reshape_to(
                    &scaled,
                    &[
                        1,
                        -1,
                        self.def.layers.len() as i64,
                        ple.per_layer_width as i64,
                    ],
                )?;
                self.apply_norm(scope, &ple.proj_norm, reshaped)
            })?;
            Some(val)
        } else {
            None
        };

        let convolution = self
            .def
            .first_layer_convolution
            .as_ref()
            .map(|conv| (conv, x.clone()));

        // Cache RoPE cos/sin phases by unique (base, scale, rotary_width, factor_key, yarn)
        let mut rotary_cache: BTreeMap<String, (Rotary, Value, Value)> = BTreeMap::new();
        // One sequence and padding predicate per encoder invocation.
        let mut windows = BTreeMap::<i64, Value>::new();
        let mut alibi = BTreeMap::<(usize, u32), Value>::new();
        let mut masked_biases: Vec<(Value, Value, Value)> = Vec::new();
        let mut buckets = RelativeBuckets::default();
        let mut relative_bias_cache: BTreeMap<(&str, usize, usize), Value> = BTreeMap::new();

        for (i, layer) in self.def.layers.iter().enumerate() {
            x = graph.ops().with_scope(format!("encoder/layers/{i}"), |lscope| {
                let (layer, window_radius) = match layer {
                    EncoderLayer::Attention(layer) => (layer, None),
                    EncoderLayer::Fourier(layer) => return self.fourier_layer(lscope, layer, &x),
                    EncoderLayer::GroupedConv(layer) => {
                        return layer.forward(self, lscope, &x, conv_bias.as_ref());
                    }
                    EncoderLayer::DynamicConv(layer) => {
                        let positions_1d = order.indices(lscope, &seq_port)?;
                        return self.dynamic_conv_layer(
                            lscope, layer, &x, &positions_1d, conv_bias.as_ref(),
                        );
                    }
                    EncoderLayer::Windowed { layer, radius } => (layer, Some(*radius)),
                };
                // 1. Attention sublayer
                let residual_attn = x.clone();
                let attn_in = match self.def.norm_placement {
                    EncoderNormPlacement::PostNorm => x.clone(),
                    EncoderNormPlacement::PreNorm | EncoderNormPlacement::PreAndPostNorm => {
                        match &layer.attn_norm {
                            Some(norm) => self.apply_norm(lscope, norm, x.clone())?,
                            None => x.clone(),
                        }
                    }
                };

                let attn_out = lscope.with_scope("attn", |ascope| {
                    let (q_lin, k_lin, v_lin) = match &layer.qkv {
                        QkvWeights::Fused {
                            projection,
                            widths,
                            output_biases,
                        } => {
                            let qkv = self.make_linear(projection)?.forward(ascope, attn_in)?;
                            let mut parts = ascope.onnx_multi(
                                "Split",
                                3,
                                &[
                                    (&qkv).into(),
                                    Input::Ints(&[
                                        widths[0] as i64,
                                        widths[1] as i64,
                                        widths[2] as i64,
                                    ]),
                                ],
                                &[("axis", Attribute::Int(-1))],
                            )?;
                            let mut v = parts.pop().unwrap();
                            let mut k = parts.pop().unwrap();
                            let mut q = parts.pop().unwrap();
                            if let Some([qb, kb, vb]) = output_biases {
                                let qb_v = read_parameter(ascope, &self.param(qb)?, DataType::Float32)?;
                                let kb_v = read_parameter(ascope, &self.param(kb)?, DataType::Float32)?;
                                let vb_v = read_parameter(ascope, &self.param(vb)?, DataType::Float32)?;
                                q = ascope.add(&q, &qb_v)?;
                                k = ascope.add(&k, &kb_v)?;
                                v = ascope.add(&v, &vb_v)?;
                            }
                            (q, k, v)
                        }
                        QkvWeights::Grouped { projection, groups, widths, output_biases } => {
                            let qkv = self.make_grouped_projection(
                                projection, *groups, *widths, output_biases,
                            )?.forward(ascope, attn_in)?;
                            (qkv.query, qkv.key, qkv.value)
                        }
                        QkvWeights::Separate { query, key, value } => {
                            let q = self.make_linear(query)?.forward(ascope, attn_in.clone())?;
                            let k = self.make_linear(key)?.forward(ascope, attn_in.clone())?;
                            let v = self.make_linear(value)?.forward(ascope, attn_in)?;
                            (q, k, v)
                        }
                    };
                    // Full-width Q/K LayerNorm (Jina-BERT-v2) operates independently before head split.
                    let (q_lin, k_lin) = match &layer.qk_norm {
                        EncoderQkNorm::FullWidthLayer { query, key } => {
                            let q_out = match query {
                                Some(spec) => self.apply_norm(ascope, spec, q_lin)?,
                                None => q_lin,
                            };
                            let k_out = match key {
                                Some(spec) => self.apply_norm(ascope, spec, k_lin)?,
                                None => k_lin,
                            };
                            (q_out, k_out)
                        }
                        _ => (q_lin, k_lin),
                    };
                    let split_heads = |s: &mut OpBuilder<'_>, t: Value, n_h: usize| -> Result<Value> {
                        let r = s.reshape_to(&t, &[batch, -1, n_h as i64, layer.head_width as i64])?;
                        s.onnx(
                            "Transpose",
                            &[(&r).into()],
                            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
                        )
                    };
                    let mut q = split_heads(ascope, q_lin, layer.heads)?;
                    let mut k = split_heads(ascope, k_lin, layer.kv_heads)?;
                    let mut v = split_heads(ascope, v_lin, layer.kv_heads)?;
                    if let EncoderQkNorm::PerHeadRms {
                        query,
                        key,
                        epsilon,
                        unit_v_rms,
                    } = &layer.qk_norm
                    {
                        q = RmsNorm::new(self.param(query)?, *epsilon, DataType::Float32)?
                            .forward(ascope, q)?;
                        k = RmsNorm::new(self.param(key)?, *epsilon, DataType::Float32)?
                            .forward(ascope, k)?;
                        if *unit_v_rms {
                            let ones = vec![1.0f32; layer.head_width];
                            let ones_td = TensorData::from_raw(
                                DataType::Float32,
                                vec![layer.head_width],
                                ones.iter().flat_map(|v| v.to_le_bytes()).collect(),
                            );
                            let ones_val = ascope.onnx(
                                "Constant",
                                &[],
                                &[("value", Attribute::Tensor(ones_td))],
                            )?;
                            v = rms_norm(ascope, &v, &ones_val, -1, *epsilon)?;
                        }
                    }

                    if let Some(radius) = window_radius {
                        if layer.heads != layer.kv_heads
                            || !matches!(layer.positional, EncoderPosEncoding::None)
                        {
                            return Err(bad(
                                "block-local attention requires equal Q/KV head counts and no additional positional attention transform",
                            ));
                        }
                        let mask = attention_mask.as_ref().ok_or_else(|| {
                            bad("block-local attention requires the original binary attention_mask input")
                        })?;
                        let ctx = local_window_encoder::context(
                            ascope,
                            [&q, &k, &v],
                            mask,
                            local_window_encoder::WindowGeometry {
                                radius,
                                heads: layer.heads,
                                head_width: layer.head_width,
                                max_sequence_length: max_seq,
                                query_scale: layer.attention_scale,
                            },
                        )?;
                        return self.encoder_attention_output(ascope, layer, ctx, batch);
                    }
                    let mut attn_bias: Option<Value> = None;
                    match &layer.positional {
                        EncoderPosEncoding::None => {}
                        EncoderPosEncoding::Disentangled(spec) => {
                            let query_positions=order.column(ascope,&seq_port)?;
                            let key_positions=order.row(ascope,&seq_port)?;
                            let ctx = self.disentangled_context(
                                ascope, layer, spec, [&q, &k, &v], [&query_positions,&key_positions], padding_mask.as_ref(),
                            )?;
                            return self.encoder_attention_output(ascope, layer, ctx, batch);
                        }
                        EncoderPosEncoding::Rotary {
                            base,
                            scale,
                            layout,
                            rotary_width,
                            factors,
                            cos_sin_scale,
                            yarn,
                        } => {
                            let cache_key = format!(
                                "{base:?}|{scale:?}|{rotary_width}|{layout:?}|{factors:?}|{cos_sin_scale:?}|{yarn:?}"
                            );
                            let (rotary, cos, sin) = if let Some(entry) = rotary_cache.get(&cache_key)
                            {
                                (entry.0.clone(), entry.1.clone(), entry.2.clone())
                            } else {
                                let rotary = if let Some(y) = yarn {
                                    Rotary::new_yarn(*rotary_width, *base, *scale, *y, *layout)?
                                } else if let RotaryFactors::WavelengthRamp(ramp) = factors {
                                    Rotary::new_wavelength_ramp(
                                        *rotary_width,
                                        *base,
                                        *scale,
                                        *layout,
                                        *ramp,
                                        *cos_sin_scale,
                                    )?
                                } else {
                                    let f_param = match factors {
                                        RotaryFactors::Static { source } => {
                                            Some(self.param(source)?)
                                        }
                                        _ => None,
                                    };
                                    Rotary::new(
                                        *rotary_width,
                                        *base,
                                        *scale,
                                        *layout,
                                        f_param,
                                        *cos_sin_scale,
                                    )?
                                };
                                let positions_2d = order.row(ascope, &seq_port)?;
                                let (cos, sin) = rotary.phases(ascope, &positions_2d)?;
                                rotary_cache.insert(
                                    cache_key,
                                    (rotary.clone(), cos.clone(), sin.clone()),
                                );
                                (rotary, cos, sin)
                            };
                            q = rotary.rotate(ascope, &q, &cos, &sin, layer.heads)?;
                            k = rotary.rotate(ascope, &k, &cos, &sin, layer.kv_heads)?;
                        }
                        EncoderPosEncoding::RotaryTable { table, layout, rotate_value } => {
                            let width = i64::try_from(layer.head_width).ok()
                                .filter(|&n| n > 0 && n % 2 == 0)
                                .ok_or_else(|| bad(format!("rotary table {table:?} requires a positive even head width that fits ONNX Int64")))?;
                            let positions_2d = order.row(ascope, &seq_port)?;
                            let (cos, sin) = ascope.memo_pair(
                                &positions_2d,
                                format!("encoder_rotary_table/{width}/{table}").into_bytes(),
                                |s| {
                                    let param = self.param(table)?;
                                    if !matches!(param.binding().logical_shape.as_slice(),
                                        [rows, cols] if *rows >= self.def.context && *cols == layer.head_width)
                                    {
                                        return Err(bad(format!(
                                            "rotary table {table:?} has shape {:?}; restore at least {} position rows of width {width}",
                                            param.binding().logical_shape,
                                            self.def.context
                                        )));
                                    }
                                    let table = read_parameter(s, &param, DataType::Float32)?;
                                    let selected = s.onnx("Gather", &[(&table).into(), (&positions_2d).into()], &[])?;
                                    let mut half = |start, end| s.onnx(
                                        "Slice",
                                        &[(&selected).into(), Input::Ints(&[start]), Input::Ints(&[end]), Input::Ints(&[-1])],
                                        &[],
                                    );
                                    let sin = half(0, width / 2)?;
                                    let cos = half(width / 2, width)?;
                                    Ok((cos, sin))
                                },
                            )?;
                            q = Rotary::apply_phases(ascope, &q, &cos, &sin, layer.heads, width, *layout)?;
                            k = Rotary::apply_phases(ascope, &k, &cos, &sin, layer.kv_heads, width, *layout)?;
                            if *rotate_value {
                                v = Rotary::apply_phases(ascope, &v, &cos, &sin, layer.kv_heads, width, *layout)?;
                            }
                        }
                        EncoderPosEncoding::SymmetricAlibi { max_bias } => {
                            let positions_1d = order.indices(ascope, &seq_port)?;
                            let key = (layer.heads, max_bias.to_bits());
                            attn_bias = Some(if let Some(bias) = alibi.get(&key) {
                                bias.clone()
                            } else {
                                let bias = build_symmetric_alibi_bias(ascope, &positions_1d, layer.heads, *max_bias)?;
                                alibi.insert(key,bias.clone());
                                bias
                            });
                        }
                        EncoderPosEncoding::T5RelativeBias {
                            table,
                            num_buckets,
                            max_distance,
                        } => {
                            let key = (table.as_str(), *num_buckets, *max_distance);
                            let bias = if let Some(bias) = relative_bias_cache.get(&key) {
                                bias.clone()
                            } else {
                                let qp = order.column(ascope, &seq_port)?;
                                let kp = order.row(ascope, &seq_port)?;
                                let indices = buckets.indices(ascope, &qp, &kp, *num_buckets, *max_distance, true)?;
                                let bias = build_t5_relative_bias(ascope, &indices, &self.param(table)?)?;
                                relative_bias_cache.insert(key, bias.clone());
                                bias
                            };
                            attn_bias = Some(bias);
                        }
                    }

                    let mut keep_mask = padding_mask.clone();
                    if let Some(window) = layer.symmetric_window {
                        let half = (window / 2) as i64;
                        keep_mask = Some(if let Some(mask) = windows.get(&half) {
                            mask.clone()
                        } else {
                            let q_pos = order.column(ascope, &seq_port)?;
                            let k_pos = order.row(ascope, &seq_port)?;
                            let diff = ascope.onnx("Sub", &[(&q_pos).into(), (&k_pos).into()], &[])?;
                            let abs_diff = ascope.onnx("Abs", &[(&diff).into()], &[])?;
                            let keep =
                                ascope.onnx("LessOrEqual", &[(&abs_diff).into(), Input::I64(half)], &[])?;
                            let keep_4d =
                                ascope.onnx("Unsqueeze", &[(&keep).into(), Input::Ints(&[0, 1])], &[])?;
                            let mask = match keep_mask {
                                None => keep_4d,
                                Some(existing) => ascope.onnx("And", &[(&existing).into(), (&keep_4d).into()], &[])?,
                            };
                            windows.insert(half,mask.clone());
                            mask
                        });
                    }
                    if let Some(keep) = keep_mask {
                        attn_bias = Some(match attn_bias {
                            None => keep,
                            Some(existing) => {
                                // Relative bias can be tied across layers. Both operands
                                // must match, including any layer-specific window.
                                if let Some((_, _, bias)) = masked_biases.iter().find(
                                    |(mask, bias, _)| *mask == keep && *bias == existing,
                                ) {
                                    bias.clone()
                                } else {
                                    let bias = ascope.onnx(
                                        "Where",
                                        &[(&keep).into(), (&existing).into(), Input::F32(f32::NEG_INFINITY)],
                                        &[],
                                    )?;
                                    masked_biases.push((keep, existing, bias.clone()));
                                    bias
                                }
                            }
                        });
                    }

                    let mut inputs = vec![(&q).into(), (&k).into(), (&v).into()];
                    if let Some(mask) = &attn_bias {
                        inputs.push(mask.into());
                    }
                    let ctx = ascope.onnx(
                        "Attention",
                        &inputs,
                        &[
                            ("is_causal", Attribute::Int(0)),
                            ("scale", Attribute::Float(layer.attention_scale)),
                        ],
                    )?;
                    self.encoder_attention_output(ascope, layer, ctx, batch)
                })?;

                let post_attn = match self.def.norm_placement {
                    EncoderNormPlacement::PostNorm => {
                        let sum = lscope.add(&attn_out, &residual_attn)?;
                        let normed = match &layer.attn_post_norm {
                            Some(norm) => self.apply_norm(lscope, norm, sum)?,
                            None => sum,
                        };
                        if let Some(norm2) = &layer.attn_norm_2 {
                            let sum2 = lscope.add(&normed, &residual_attn)?;
                            self.apply_norm(lscope, norm2, sum2)?
                        } else {
                            normed
                        }
                    }
                    EncoderNormPlacement::PreNorm => lscope.add(&attn_out, &residual_attn)?,
                    EncoderNormPlacement::PreAndPostNorm => {
                        let normed = match &layer.attn_post_norm {
                            Some(norm) => self.apply_norm(lscope, norm, attn_out)?,
                            None => attn_out,
                        };
                        lscope.add(&normed, &residual_attn)?
                    }
                };

                // 2. FFN sublayer
                let ffn_in = match self.def.norm_placement {
                    EncoderNormPlacement::PostNorm => post_attn.clone(),
                    EncoderNormPlacement::PreNorm | EncoderNormPlacement::PreAndPostNorm => {
                        match &layer.ffn_norm {
                            Some(norm) => self.apply_norm(lscope, norm, post_attn.clone())?,
                            None => post_attn.clone(),
                        }
                    }
                };
                let ffn_out = lscope.with_scope("ffn", |fscope| {
                    let ffn_in = if let Some((dw_w, dw_b)) = &layer.ffn_pre_dwconv {
                        let p = self.param(dw_w)?;
                        let k = *p.binding().logical_shape.last().unwrap_or(&7) as i64;
                        let pad = k / 2;
                        let w_raw = read_parameter(fscope, &p, DataType::Float32)?;
                        let w_3d = fscope.reshape_to(&w_raw, &[self.def.hidden as i64, 1, k])?;
                        let x_bct = fscope.onnx(
                            "Transpose",
                            &[(&ffn_in).into()],
                            &[("perm", Attribute::Ints(vec![0, 2, 1]))],
                        )?;
                        let conv_in = if let Some(bk) = dw_b {
                            let b = read_parameter(fscope, &self.param(bk)?, DataType::Float32)?;
                            fscope.onnx(
                                "Conv",
                                &[(&x_bct).into(), (&w_3d).into(), (&b).into()],
                                &[
                                    ("group", Attribute::Int(self.def.hidden as i64)),
                                    ("pads", Attribute::Ints(vec![pad, pad])),
                                ],
                            )?
                        } else {
                            fscope.onnx(
                                "Conv",
                                &[(&x_bct).into(), (&w_3d).into()],
                                &[
                                    ("group", Attribute::Int(self.def.hidden as i64)),
                                    ("pads", Attribute::Ints(vec![pad, pad])),
                                ],
                            )?
                        };
                        fscope.onnx(
                            "Transpose",
                            &[(&conv_in).into()],
                            &[("perm", Attribute::Ints(vec![0, 2, 1]))],
                        )?
                    } else {
                        ffn_in
                    };
                    self.apply_ffn(fscope, &layer.ffn, ffn_in)
                })?;
                let mut layer_out = match self.def.norm_placement {
                    EncoderNormPlacement::PostNorm => {
                        let sum = lscope.add(&ffn_out, &post_attn)?;
                        match &layer.ffn_post_norm {
                            Some(norm) => self.apply_norm(lscope, norm, sum)?,
                            None => sum,
                        }
                    }
                    EncoderNormPlacement::PreNorm => lscope.add(&ffn_out, &post_attn)?,
                    EncoderNormPlacement::PreAndPostNorm => {
                        let normed = match &layer.ffn_post_norm {
                            Some(norm) => self.apply_norm(lscope, norm, ffn_out)?,
                            None => ffn_out,
                        };
                        lscope.add(&normed, &post_attn)?
                    }
                };

                // 3. Optional EmbeddingGemma2 per-layer gated input + layer_output_scale
                if let (Some(ple_layer), Some(ple_tensor)) =
                    (&layer.per_layer_embed, &per_layer_all)
                {
                    layer_out = lscope.with_scope("per_layer_embed", |pscope| {
                        let gate = self
                            .make_linear(&ple_layer.inp_gate)?
                            .forward(pscope, layer_out.clone())?;
                        let idx = pscope.onnx(
                            "Constant",
                            &[],
                            &[(
                                "value",
                                Attribute::Tensor(TensorData::from_raw(
                                    DataType::Int64,
                                    vec![],
                                    (i as i64).to_le_bytes().to_vec(),
                                )),
                            )],
                        )?;
                        let inp_i = pscope.onnx(
                            "Gather",
                            &[ple_tensor.into(), (&idx).into()],
                            &[("axis", Attribute::Int(2))],
                        )?;
                        let mul = Activation::GeluTanh.gated(pscope, gate, inp_i)?;
                        let proj = self.make_linear(&ple_layer.proj)?.forward(pscope, mul)?;
                        let normed = self.apply_norm(pscope, &ple_layer.post_norm, proj)?;
                        let sum = pscope.add(&layer_out, &normed)?;
                        let scale = read_parameter(
                            pscope,
                            &self.param(&ple_layer.out_scale)?,
                            DataType::Float32,
                        )?;
                        pscope.mul(&sum, &scale)
                    })?;
                }

                Ok(layer_out)
            })?;
            if i == 0
                && let Some((conv, embeddings)) = &convolution
            {
                x = graph
                    .ops()
                    .with_scope("encoder/first_layer_convolution", |op| {
                        self.convolve_first_layer(op, conv, embeddings, &x, attention_mask.as_ref())
                    })?;
            }
        }

        // Final normalization + output head
        let (final_out, output_name, output_dim, is_diffusion, output_vocab) =
            graph.ops().with_scope("encoder/head", |scope| {
                if let Some(norm) = &self.def.final_norm {
                    x = self.apply_norm(scope, norm, x)?;
                }
                match &self.def.head {
                    EncoderHead::HiddenStates {
                        projections,
                        output_dim,
                    } => {
                        for proj in projections {
                            x = self.make_linear(proj)?.forward(scope, x)?;
                        }
                        Ok((HeadValues::Single(x), "hidden_states", *output_dim, false, None))
                    }
                    EncoderHead::SentenceMeanNormalized { projection } => {
                        let projection = self.make_linear(projection)?;
                        let width = projection.output_width();
                        let rows = projection.forward(scope, x)?;
                        let pooled = mean_pool_with_floor(scope, rows, attention_mask.as_ref(), Some(1e-9))?;
                        let embedding = super::codebook::normalize_rows(scope, &pooled)?;
                        Ok((HeadValues::Single(embedding), "sentence_embedding", width, false, None))
                    }
                    EncoderHead::FirstTokenEmbedding { projection } => {
                        let pooled = first_token(scope, &x)?;
                        let (pooled, width) = if let Some(projection) = projection {
                            let projection = self.make_linear(projection)?;
                            (projection.forward(scope, pooled)?, projection.output_width())
                        } else {
                            (pooled, self.def.hidden)
                        };
                        Ok((HeadValues::Single(pooled), "pooler_output", width, false, None))
                    }
                    EncoderHead::MaskedLanguageModel(head) => {
                        let logits = self.masked_language_logits(scope, head, x)?;
                        Ok((
                            HeadValues::Single(logits),
                            "logits",
                            head.vocab_size,
                            false,
                            Some(head.vocab_size),
                        ))
                    }
                    EncoderHead::Pretraining(head) => {
                        if head.sentence.labels != 2 {
                            return Err(bad(format!(
                                "{} requires two output rows, got {}; restore the original sentence head",
                                head.objective.output_name(), head.sentence.labels
                            )));
                        }
                        let sentence = self.sequence_classification_logits(scope, &head.sentence, &x)?;
                        let masked = self.masked_language_logits(scope, &head.masked, x)?;
                        Ok((HeadValues::Pair {
                            primary: masked,
                            secondary: sentence,
                            secondary_name: head.objective.output_name(),
                        }, "prediction_logits", head.masked.vocab_size, false, Some(head.masked.vocab_size)))
                    }
                    EncoderHead::SequenceClassification(head) => {
                        let logits = self.sequence_classification_logits(scope, head, &x)?;
                        Ok((HeadValues::Single(logits), "logits", head.labels, false, None))
                    }
                    EncoderHead::Classification(head) => {
                        let x = match head.task {
                            ClassificationTask::SequenceCls => first_token(scope, &x)?,
                            ClassificationTask::SequenceMean => mean_pool(scope, x, attention_mask.as_ref())?,
                            ClassificationTask::Token | ClassificationTask::Span => x,
                        };
                        let x = if let Some(transform) = &head.transform {
                            self.prediction_transform(scope, transform, x)?
                        } else {
                            x
                        };
                        let projection = self.make_linear(&head.output)?;
                        let width = projection.output_width();
                        let logits = projection.forward(scope, x)?;
                        if matches!(head.task, ClassificationTask::Span) {
                            if width != 2 {
                                return Err(bad(format!(
                                    "span output {:?} must have exactly two rows (start/end), got {width}; restore the original question-answering head",
                                    head.output.weight,
                                )));
                            }
                            let mut column = |index| scope.onnx(
                                "Gather",
                                &[(&logits).into(), Input::I64(index)],
                                &[("axis", Attribute::Int(-1))],
                            );
                            Ok((HeadValues::Pair { primary: column(0)?, secondary: column(1)?, secondary_name: "end_logits" },
                                "start_logits", 1, false, None))
                        } else {
                            Ok((HeadValues::Single(logits), "logits", width, false, None))
                        }
                    }
                    EncoderHead::TokenScores(head) => {
                        let transform = self.make_linear(&head.transform)?;
                        let output = self.make_linear(&head.output)?;
                        if output.output_width() != 1 {
                            return Err(bad(format!(
                                "token-score output {:?} must project to one score per token, got {} rows; restore the original scalar head",
                                head.output.weight,
                                output.output_width()
                            )));
                        }
                        let x = transform.forward(scope, x)?;
                        let x = head.activation.forward(scope, x)?;
                        let logits = output.forward(scope, x)?;
                        let scores = scope.onnx("Squeeze", &[(&logits).into(), Input::Ints(&[-1])], &[])?;
                        Ok((HeadValues::Single(scores), "logits", 1, false, None))
                    }
                    EncoderHead::MaskedDiffusionLm {
                        output,
                        output_vocab,
                    } => {
                        let logits = self.make_linear(output)?.forward(scope, x)?;
                        Ok((
                            HeadValues::Single(logits),
                            "logits",
                            *output_vocab,
                            true,
                            Some(*output_vocab),
                        ))
                    }
                }
            })?;

        match final_out {
            HeadValues::Single(value) => graph.output(output_name, &value)?,
            HeadValues::Pair {
                primary,
                secondary,
                secondary_name,
            } => {
                graph.output(output_name, &primary)?;
                graph.output(secondary_name, &secondary)?;
            }
        }
        let built_graph = graph.finish()?;
        let source_bindings: Vec<TensorBinding> = self.def.tensors.values().cloned().collect();
        Ok(BuiltEncoderModel {
            graph: built_graph,
            source_bindings,
            input_vocab: self.def.input_vocab,
            output_dim,
            max_sequence_length: max_seq,
            pooling: self.def.pooling,
            output_name: output_name.into(),
            is_diffusion,
            output_vocab,
        })
    }

    /// Build the cross-attention causal T5 decoder graph for `t5` GGUFs.
    /// Inputs: `input_ids [1, dec_seq]`, `encoder_hidden_states [1, enc_seq, hidden]`,
    /// `past_key_values.{i}.{key,value} [1, kv_heads, past_len, head_width]`.
    /// Outputs: `logits [1, dec_seq, vocab]`, `present.{i}.{key,value}`.
    pub fn build_t5_decoder(
        &self,
        context_limit: Option<std::num::NonZeroUsize>,
        limits: Limits,
    ) -> Result<BuiltT5DecoderModel> {
        self.build_t5_decoder_with_options(context_limit, limits, T5DecoderOptions::default())
    }

    pub fn build_t5_decoder_with_options(
        &self,
        context_limit: Option<std::num::NonZeroUsize>,
        limits: Limits,
        options: T5DecoderOptions,
    ) -> Result<BuiltT5DecoderModel> {
        let dec = self
            .def
            .t5_decoder
            .as_ref()
            .ok_or_else(|| bad("model does not define a T5 cross-attention decoder"))?;
        if dec.layers.is_empty() {
            return Err(bad(
                "T5 cross-attention decoder requires at least one layer",
            ));
        }
        if !options
            .logits_gain
            .is_none_or(|gain| gain.is_finite() && gain > 0.)
        {
            return Err(bad(
                "T5 logits gain must be finite and positive; restore the original output scaling",
            ));
        }
        let max_seq = context_limit.map_or(self.def.context, |l| self.def.context.min(l.get()));
        let mut graph = GraphBuilder::new(limits);
        let dec_seq_sym = graph.symbol("dec_sequence")?;
        let enc_seq_sym = graph.symbol("enc_sequence")?;
        let past_seq_sym = graph.symbol("past_sequence")?;
        let input_ids = graph.input(
            "input_ids",
            DataType::Int64,
            vec![1usize.into(), dec_seq_sym],
        )?;
        let enc_hidden = graph.input(
            "encoder_hidden_states",
            DataType::Float32,
            vec![1usize.into(), enc_seq_sym, self.def.hidden.into()],
        )?;
        let encoder_key_mask = if options.encoder_attention_mask {
            let input = graph.input(
                "encoder_attention_mask",
                DataType::Int64,
                vec![1usize.into(), enc_seq_sym],
            )?;
            Some(graph.ops().kv_padding(&input)?)
        } else {
            None
        };

        let positive = |size, role| {
            std::num::NonZeroUsize::new(size)
                .ok_or_else(|| bad(format!("T5 decoder {role} must be positive")))
        };
        let cache_spec = KvSpec {
            batch: 1.into(),
            heads: positive(dec.kv_heads, "KV head count")?,
            key_width: positive(dec.head_width, "head width")?,
            value_width: positive(dec.head_width, "head width")?,
            capacity: positive(max_seq, "context capacity")?,
        };
        let mut past_kv = Vec::with_capacity(dec.layers.len());
        for i in 0..dec.layers.len() {
            past_kv.push(graph.kv_input(&format!("t5.{i}.kv"), i, cache_spec, past_seq_sym)?);
        }

        // Dynamic past_len + dec_seq positions for causal T5 relative position bias.
        let (q_pos, qp, kp, keep_4d) = {
            let mut op = graph.ops();
            let dec_seq_1d = op.shape_span(&input_ids, 1..2)?;
            let dec_seq = op.onnx("Squeeze", &[(&dec_seq_1d).into(), Input::Ints(&[0])], &[])?;
            let past_len_1d = op.shape_span(&past_kv[0].operands()[0], 2..3)?;
            let past_len = op.onnx("Squeeze", &[(&past_len_1d).into(), Input::Ints(&[0])], &[])?;
            let total_len = op.add(&past_len, &dec_seq)?;
            let q_pos = op.onnx(
                "Range",
                &[(&past_len).into(), (&total_len).into(), Input::I64(1)],
                &[],
            )?;
            let k_pos = op.onnx(
                "Range",
                &[Input::I64(0), (&total_len).into(), Input::I64(1)],
                &[],
            )?;
            let qp = op.onnx("Unsqueeze", &[(&q_pos).into(), Input::Ints(&[1])], &[])?;
            let kp = op.onnx("Unsqueeze", &[(&k_pos).into(), Input::Ints(&[0])], &[])?;
            let keep = op.onnx("LessOrEqual", &[(&kp).into(), (&qp).into()], &[])?;
            let keep_4d = op.onnx("Unsqueeze", &[(&keep).into(), Input::Ints(&[0, 1])], &[])?;
            (q_pos, qp, kp, keep_4d)
        };
        // A relative table can be tied across decoder blocks. The positions,
        // bucket policy and causal predicate are shared for this invocation.
        let mut masks = BTreeMap::<&str, Value>::new();
        let mut buckets = RelativeBuckets::default();

        let mut x = graph.ops().with_scope("decoder/embed", |scope| {
            read_parameter_rows(
                scope,
                &self.param(&self.def.embedding)?,
                &input_ids,
                DataType::Float32,
            )
        })?;

        let mut present_kv = Vec::with_capacity(dec.layers.len());
        let split_heads =
            |s: &mut OpBuilder<'_>, t: Value, n_h: usize, hw: usize| -> Result<Value> {
                let r = s.reshape_to(&t, &[1, -1, n_h as i64, hw as i64])?;
                s.onnx(
                    "Transpose",
                    &[(&r).into()],
                    &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
                )
            };

        for (i, layer) in dec.layers.iter().enumerate() {
            let (next_x, present) =
                graph
                    .ops()
                    .with_scope(format!("decoder/layers/{i}"), |lscope| {
                        // 1. Causal self-attention with T5 relative bias + KV cache
                        let sa_in = self.apply_norm(lscope, &layer.self_norm, x.clone())?;
                        let (sa_out, present) = lscope.with_scope("self_attn", |s| {
                            let (q, k, v) = match &layer.self_qkv {
                                QkvWeights::Grouped {
                                    projection,
                                    groups,
                                    widths,
                                    output_biases,
                                } => {
                                    let qkv = self
                                        .make_grouped_projection(
                                            projection,
                                            *groups,
                                            *widths,
                                            output_biases,
                                        )?
                                        .forward(s, sa_in)?;
                                    (qkv.query, qkv.key, qkv.value)
                                }
                                QkvWeights::Separate { query, key, value } => (
                                    self.make_linear(query)?.forward(s, sa_in.clone())?,
                                    self.make_linear(key)?.forward(s, sa_in.clone())?,
                                    self.make_linear(value)?.forward(s, sa_in)?,
                                ),
                                QkvWeights::Fused {
                                    projection,
                                    widths,
                                    output_biases,
                                } => {
                                    let qkv = self.make_linear(projection)?.forward(s, sa_in)?;
                                    let mut parts = s.onnx_multi(
                                        "Split",
                                        3,
                                        &[
                                            (&qkv).into(),
                                            Input::Ints(&[
                                                widths[0] as i64,
                                                widths[1] as i64,
                                                widths[2] as i64,
                                            ]),
                                        ],
                                        &[("axis", Attribute::Int(-1))],
                                    )?;
                                    let mut v = parts.pop().unwrap();
                                    let mut k = parts.pop().unwrap();
                                    let mut q = parts.pop().unwrap();
                                    if let Some([qb, kb, vb]) = output_biases {
                                        let qbv =
                                            read_parameter(s, &self.param(qb)?, DataType::Float32)?;
                                        let kbv =
                                            read_parameter(s, &self.param(kb)?, DataType::Float32)?;
                                        let vbv =
                                            read_parameter(s, &self.param(vb)?, DataType::Float32)?;
                                        q = s.add(&q, &qbv)?;
                                        k = s.add(&k, &kbv)?;
                                        v = s.add(&v, &vbv)?;
                                    }
                                    (q, k, v)
                                }
                            };
                            let mut q = split_heads(s, q, dec.heads, dec.head_width)?;
                            let mut k = split_heads(s, k, dec.kv_heads, dec.head_width)?;
                            let v = split_heads(s, v, dec.kv_heads, dec.head_width)?;
                            if let Some(qn) = &layer.self_q_norm {
                                q = RmsNorm::new(self.param(qn)?, dec.epsilon, DataType::Float32)?
                                    .forward(s, q)?;
                            }
                            if let Some(kn) = &layer.self_k_norm {
                                k = RmsNorm::new(self.param(kn)?, dec.epsilon, DataType::Float32)?
                                    .forward(s, k)?;
                            }
                            if let Some((rot_w, base, scale, layout)) = dec.self_rope {
                                let rotary = Rotary::new(
                                    rot_w.min(dec.head_width),
                                    base,
                                    scale,
                                    layout,
                                    None,
                                    1.0,
                                )?;
                                let q_pos_2d = s.memo_value(
                                    &q_pos,
                                    b"decoder.rope.positions".to_vec(),
                                    |op| {
                                        op.onnx(
                                            "Unsqueeze",
                                            &[(&q_pos).into(), Input::Ints(&[0])],
                                            &[],
                                        )
                                    },
                                )?;
                                let (cos, sin) = rotary.phases(s, &q_pos_2d)?;
                                q = rotary.rotate(s, &q, &cos, &sin, dec.heads)?;
                                k = rotary.rotate(s, &k, &cos, &sin, dec.kv_heads)?;
                            }
                            let present = s.kv_append(&past_kv[i], &k, &v)?;
                            let [pres_k, pres_v] = present.operands();
                            let mask = if let Some(rel_key) = &layer.self_rel_bias {
                                if let Some(mask) = masks.get(rel_key.as_str()) {
                                    mask.clone()
                                } else {
                                    let indices = buckets.indices(
                                        s,
                                        &qp,
                                        &kp,
                                        dec.num_buckets,
                                        dec.max_distance,
                                        false,
                                    )?;
                                    let rel_bias =
                                        build_t5_relative_bias(s, &indices, &self.param(rel_key)?)?;
                                    let mask = s.onnx(
                                        "Where",
                                        &[
                                            (&keep_4d).into(),
                                            (&rel_bias).into(),
                                            Input::F32(f32::NEG_INFINITY),
                                        ],
                                        &[],
                                    )?;
                                    masks.insert(rel_key.as_str(), mask.clone());
                                    mask
                                }
                            } else {
                                keep_4d.clone()
                            };
                            let ctx = s.onnx(
                                "Attention",
                                &[(&q).into(), pres_k.into(), pres_v.into(), (&mask).into()],
                                &[
                                    ("is_causal", Attribute::Int(0)),
                                    ("scale", Attribute::Float(dec.attention_scale)),
                                ],
                            )?;
                            let ctx = s.onnx(
                                "Transpose",
                                &[(&ctx).into()],
                                &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
                            )?;
                            let ctx =
                                s.reshape_to(&ctx, &[1, -1, (dec.heads * dec.head_width) as i64])?;
                            let out = self.make_linear(&layer.self_o)?.forward(s, ctx)?;
                            Ok((out, present))
                        })?;
                        let x1 = lscope.add(&x, &sa_out)?;

                        // 2. Cross-attention over encoder_hidden_states
                        let ca_in = self.apply_norm(lscope, &layer.cross_norm, x1.clone())?;
                        let ca_out = lscope.with_scope("cross_attn", |s| {
                            let q = self.make_linear(&layer.cross_q)?.forward(s, ca_in)?;
                            let k = self
                                .make_linear(&layer.cross_k)?
                                .forward(s, enc_hidden.clone())?;
                            let v = self
                                .make_linear(&layer.cross_v)?
                                .forward(s, enc_hidden.clone())?;
                            let mut q = split_heads(s, q, dec.heads, dec.head_width)?;
                            let mut k = split_heads(s, k, dec.cross_kv_heads, dec.head_width)?;
                            let v = split_heads(s, v, dec.cross_kv_heads, dec.head_width)?;
                            if let Some(qn) = &layer.cross_q_norm {
                                q = RmsNorm::new(self.param(qn)?, dec.epsilon, DataType::Float32)?
                                    .forward(s, q)?;
                            }
                            if let Some(kn) = &layer.cross_k_norm {
                                k = RmsNorm::new(self.param(kn)?, dec.epsilon, DataType::Float32)?
                                    .forward(s, k)?;
                            }
                            let bank = s.read_only_kv(&k, &v)?;
                            let ctx = s.kv_cross_attention_with_options(
                                &q,
                                &bank,
                                nxrt_ir::state::KvAttentionOptions {
                                    scale: Some(dec.attention_scale),
                                    ..Default::default()
                                },
                                encoder_key_mask.as_ref(),
                            )?;
                            let ctx = s.onnx(
                                "Transpose",
                                &[(&ctx).into()],
                                &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
                            )?;
                            let ctx =
                                s.reshape_to(&ctx, &[1, -1, (dec.heads * dec.head_width) as i64])?;
                            self.make_linear(&layer.cross_o)?.forward(s, ctx)
                        })?;
                        let x2 = lscope.add(&x1, &ca_out)?;

                        // 3. FFN
                        let ffn_in = self.apply_norm(lscope, &layer.ffn_norm, x2.clone())?;
                        let ffn_out = lscope.with_scope("ffn", |fscope| {
                            self.apply_ffn(fscope, &layer.ffn, ffn_in)
                        })?;
                        let next_x = lscope.add(&x2, &ffn_out)?;
                        Ok((next_x, present))
                    })?;
            x = next_x;
            present_kv.push(present);
        }

        let logits = graph.ops().with_scope("decoder/head", |scope| {
            let normed = self.apply_norm(scope, &dec.output_norm, x)?;
            let normed = match options.logits_gain {
                Some(gain) if gain != 1. => {
                    scope.onnx("Mul", &[(&normed).into(), Input::F32(gain)], &[])?
                }
                _ => normed,
            };
            self.make_linear(&dec.output)?.forward(scope, normed)
        })?;
        graph.output("logits", &logits)?;
        for (past, present) in past_kv.iter().zip(&present_kv) {
            graph.kv_output(past, present)?;
        }
        let (built_graph, state_groups) = graph.finish_component()?.into_parts();
        let source_bindings: Vec<TensorBinding> = self.def.tensors.values().cloned().collect();
        Ok(BuiltT5DecoderModel {
            graph: built_graph,
            state_groups,
            source_bindings,
            input_vocab: self.def.input_vocab,
            output_vocab: dec.output_vocab,
            max_sequence_length: max_seq,
            decoder_start_token_id: dec.decoder_start_token_id,
        })
    }
}

pub(crate) fn mean_pool(
    op: &mut OpBuilder<'_>,
    rows: Value,
    mask: Option<&Value>,
) -> Result<Value> {
    mean_pool_with_floor(op, rows, mask, None)
}

fn mean_pool_with_floor(
    op: &mut OpBuilder<'_>,
    rows: Value,
    mask: Option<&Value>,
    floor: Option<f32>,
) -> Result<Value> {
    let Some(mask) = mask else {
        return op.onnx(
            "ReduceMean",
            &[(&rows).into(), Input::Ints(&[1])],
            &[("keepdims", Attribute::Int(0))],
        );
    };
    let count = op.onnx("ReduceSum", &[mask.into(), Input::Ints(&[1])], &[])?;
    let count = op.cast(&count, DataType::Float32)?;
    let count = if let Some(floor) = floor {
        op.onnx("Max", &[(&count).into(), Input::F32(floor)], &[])?
    } else {
        count
    };
    let weights = op.cast(mask, DataType::Float32)?;
    let weights = op.onnx("Unsqueeze", &[(&weights).into(), Input::Ints(&[-1])], &[])?;
    let weighted = op.mul(&rows, &weights)?;
    let summed = op.onnx(
        "ReduceSum",
        &[(&weighted).into(), Input::Ints(&[1])],
        &[("keepdims", Attribute::Int(0))],
    )?;
    op.div(&summed, &count)
}

fn first_token(op: &mut OpBuilder<'_>, rows: &Value) -> Result<Value> {
    op.onnx(
        "Gather",
        &[rows.into(), Input::I64(0)],
        &[("axis", Attribute::Int(1))],
    )
}

/// Compute symmetric bidirectional ALiBi bias `[1, heads, seq, seq]` = `-slope_h * |i - j|`.
fn build_symmetric_alibi_bias(
    op: &mut OpBuilder<'_>,
    positions_1d: &Value,
    heads: usize,
    max_bias: f32,
) -> Result<Value> {
    let n_log2_floor = (heads as f64).log2().floor() as u32;
    let n_pow2 = 1usize << n_log2_floor;
    let base_m0 = 2.0f64.powf(-(max_bias as f64) / (n_pow2 as f64));
    let base_m1 = 2.0f64.powf(-(max_bias as f64) / (2.0 * n_pow2 as f64));
    let mut slopes = Vec::with_capacity(heads);
    for h in 0..heads {
        let m = if h < n_pow2 {
            base_m0.powi((h + 1) as i32)
        } else {
            base_m1.powi((2 * (h - n_pow2) + 1) as i32)
        };
        slopes.push(-(m as f32));
    }
    let slope_td = TensorData::from_raw(
        DataType::Float32,
        vec![1, heads, 1, 1],
        slopes.iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    let slope_val = op.onnx("Constant", &[], &[("value", Attribute::Tensor(slope_td))])?;
    let q_pos = op.onnx("Unsqueeze", &[positions_1d.into(), Input::Ints(&[1])], &[])?;
    let k_pos = op.onnx("Unsqueeze", &[positions_1d.into(), Input::Ints(&[0])], &[])?;
    let diff = op.onnx("Sub", &[(&q_pos).into(), (&k_pos).into()], &[])?;
    let abs_diff = op.onnx("Abs", &[(&diff).into()], &[])?;
    let dist = op.cast(&abs_diff, DataType::Float32)?;
    let dist_4d = op.onnx("Unsqueeze", &[(&dist).into(), Input::Ints(&[0, 1])], &[])?;
    op.mul(&slope_val, &dist_4d)
}

// Gather accepts negative indices. Keep positive offsets at the front
// and negative offsets at the back so a signed distance needs no shift.
fn bucket_table(count: usize, distance: usize, bidirectional: bool) -> Vec<i64> {
    let half = if bidirectional { count / 2 } else { count };
    let exact = half / 2;
    let scale = (half - exact) as f32 / (distance as f32 / exact as f32).ln();
    let bucket = |n: usize| {
        if n < exact {
            n as i64
        } else {
            (exact + ((n as f32 / exact as f32).ln() * scale).floor() as usize).min(half - 1) as i64
        }
    };
    let end = if bidirectional { distance } else { 0 };
    (0..=end)
        .map(|n| if n == 0 { 0 } else { half as i64 + bucket(n) })
        .chain((1..=distance).rev().map(bucket))
        .collect()
}

fn relative_buckets(
    op: &mut OpBuilder<'_>,
    rel: &Value,
    num_buckets: usize,
    max_distance: usize,
    bidirectional: bool,
) -> Result<Value> {
    // Materialize at most 8 KiB. Larger distance domains retain the
    // arithmetic path, as do builds with a tight inline constant budget.
    let count = if bidirectional {
        num_buckets / 2
    } else {
        num_buckets
    };
    if max_distance <= 511
        && max_distance > count / 2
        && op
            .check_inline_budget((2 * max_distance + 1) * 8 + 16)
            .is_ok()
    {
        let table = bucket_table(num_buckets, max_distance, bidirectional);
        let bound = max_distance as i64;
        let lo = op.onnx("Max", &[rel.into(), Input::I64(-bound)], &[])?;
        let offset = op.onnx(
            "Min",
            &[
                (&lo).into(),
                Input::I64(if bidirectional { bound } else { 0 }),
            ],
            &[],
        )?;
        return op.onnx("Gather", &[Input::Ints(&table), (&offset).into()], &[]);
    }

    let (half, base_bucket, nonneg_rel) = if bidirectional {
        let half = (num_buckets / 2) as i64;
        let is_pos = op.onnx("Greater", &[rel.into(), Input::I64(0)], &[])?;
        let base = op.onnx(
            "Where",
            &[(&is_pos).into(), Input::I64(half), Input::I64(0)],
            &[],
        )?;
        let abs_rel = op.onnx("Abs", &[rel.into()], &[])?;
        (half, base, abs_rel)
    } else {
        let half = num_buckets as i64;
        let neg_rel = op.onnx("Neg", &[rel.into()], &[])?;
        let clamped = op.onnx("Max", &[(&neg_rel).into(), Input::I64(0)], &[])?;
        (
            half,
            op.onnx(
                "Constant",
                &[],
                &[(
                    "value",
                    Attribute::Tensor(TensorData::from_raw(
                        DataType::Int64,
                        vec![],
                        0i64.to_le_bytes().to_vec(),
                    )),
                )],
            )?,
            clamped,
        )
    };

    let max_exact = half / 2;
    let is_small = op.onnx("Less", &[(&nonneg_rel).into(), Input::I64(max_exact)], &[])?;
    // Safe log argument: max(nonneg_rel, 1)
    let safe_rel = op.onnx("Max", &[(&nonneg_rel).into(), Input::I64(1)], &[])?;
    let safe_f = op.cast(&safe_rel, DataType::Float32)?;
    let ratio = op.onnx(
        "Div",
        &[(&safe_f).into(), Input::F32(max_exact as f32)],
        &[],
    )?;
    let log_ratio = op.onnx("Log", &[(&ratio).into()], &[])?;
    let scale = (half - max_exact) as f32 / (max_distance as f32 / max_exact as f32).ln();
    let scaled = op.onnx("Mul", &[(&log_ratio).into(), Input::F32(scale)], &[])?;
    let floored = op.onnx("Floor", &[(&scaled).into()], &[])?;
    let shifted = op.onnx(
        "Add",
        &[(&floored).into(), Input::F32(max_exact as f32)],
        &[],
    )?;
    let log_bucket = op.cast(&shifted, DataType::Int64)?;
    let log_bucket = op.onnx("Min", &[(&log_bucket).into(), Input::I64(half - 1)], &[])?;
    let val_bucket = op.onnx(
        "Where",
        &[
            (&is_small).into(),
            (&nonneg_rel).into(),
            (&log_bucket).into(),
        ],
        &[],
    )?;
    op.add(&base_bucket, &val_bucket)
}

/// Scoped to a single encoder or decoder invocation. All layers in that
/// stack have the same query/key positions, even with untied bias weights.
#[derive(Default)]
struct RelativeBuckets {
    offsets: Option<Value>,
    indices: BTreeMap<(usize, usize, bool), Value>,
}

impl RelativeBuckets {
    fn indices(
        &mut self,
        op: &mut OpBuilder<'_>,
        qp: &Value,
        kp: &Value,
        num_buckets: usize,
        max_distance: usize,
        bidirectional: bool,
    ) -> Result<Value> {
        let key = (num_buckets, max_distance, bidirectional);
        if let Some(indices) = self.indices.get(&key) {
            return Ok(indices.clone());
        }
        if num_buckets < 4 || max_distance < 2 {
            return Err(bad(format!(
                "T5 relative attention requires num_buckets >= 4 and max_distance >= 2, got ({num_buckets}, {max_distance})"
            )));
        }
        let offsets = match &self.offsets {
            Some(offsets) => offsets.clone(),
            None => {
                let value = op.onnx("Sub", &[kp.into(), qp.into()], &[])?;
                self.offsets = Some(value.clone());
                value
            }
        };
        let indices = relative_buckets(op, &offsets, num_buckets, max_distance, bidirectional)?;
        self.indices.insert(key, indices.clone());
        Ok(indices)
    }
}

/// Exact T5 relative position bucket bias `[1, heads, q_len, k_len]`.
fn build_t5_relative_bias(
    op: &mut OpBuilder<'_>,
    bucket_idx: &Value,
    table_param: &Parameter,
) -> Result<Value> {
    // Gather from attn_rel_b [num_buckets, n_head] -> [q_len, k_len, n_head] -> [1, n_head, q_len, k_len]
    let table = read_parameter(op, table_param, DataType::Float32)?;
    let gathered = op.onnx(
        "Gather",
        &[(&table).into(), bucket_idx.into()],
        &[("axis", Attribute::Int(0))],
    )?;
    let transposed = op.onnx(
        "Transpose",
        &[(&gathered).into()],
        &[("perm", Attribute::Ints(vec![2, 0, 1]))],
    )?;
    op.onnx("Unsqueeze", &[(&transposed).into(), Input::Ints(&[0])], &[])
}

#[test]
fn relative_bucket_tables_cover_both_directions_and_saturate() {
    for bidirectional in [false, true] {
        for (buckets, distance) in [(8, 128), (32, 128), (16, 64), (64, 256)] {
            let table = bucket_table(buckets, distance, bidirectional);
            let count = if bidirectional { buckets / 2 } else { buckets };
            let exact = count / 2;
            for delta in -512i64..=512 {
                let relative = if bidirectional { delta } else { delta.min(0) };
                let n = relative.unsigned_abs() as usize;
                let expected = if n < exact {
                    n
                } else {
                    let fraction =
                        (n as f64 / exact as f64).ln() / (distance as f64 / exact as f64).ln();
                    (exact + (fraction * (count - exact) as f64) as usize).min(count - 1)
                } + if relative > 0 { count } else { 0 };
                let i = relative
                    .clamp(-(distance as i64), distance as i64)
                    .rem_euclid(table.len() as i64) as usize;
                assert_eq!(
                    table[i], expected as i64,
                    "{buckets}/{distance} offset {delta}"
                );
            }
        }
    }
}

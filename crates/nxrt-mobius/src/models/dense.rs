// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! Shared typed dense causal topology, independent of input container/name scheme.
//! Causal sequential topology with explicit normalization, feed-forward and local-window
//! structure; original-parameter modules and declared-pairing RoPE are shared.
use super::decoder::{BuiltModel, head_major_decoder_io};
use crate::{
    MobiusError, Result,
    builder::{
        BundleField, BundleSpec, GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value,
    },
    component::{LinearWeights, TensorBinding},
    functional::WeightOrientation,
    nn::{
        self, Activation, ChunkedAttentionMask, ExpertActivation, ExpertGateUp, ExpertGroupRouting,
        ExpertLinear, ExpertWeightPlacement, GatedMlp, LayerNorm, Linear, Mlp, Projection3,
        RmsNorm, RoutedMlp, RoutedWithShared, RouterScore, Routing, SlidingWindowMask, Softcap,
        SplitExpert, SplitRoutedMlp, WindowInputs, XIeluMlp, XIeluScalar,
    },
    state::{CoordinateHistory, KvCache, KvSpec, KvState},
};
use nxrt_ir::{Attribute, DataType, TensorData};
use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
};

fn invalid(field: &str, detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("dense model role {field:?}: {detail}"))
}
fn require(field: &str, condition: bool, detail: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(invalid(field, detail))
    }
}
/// Uniform hidden-state normalization; per-head Q/K normalization is separate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormalizationKind {
    Rms,
    Layer,
}
#[derive(Clone)]
enum NormalizationModule {
    Identity,
    Rms(RmsNorm),
    WeightlessRms(f32),
    Layer(LayerNorm),
    HeadLayer(nn::HeadLayerNorm),
}
impl Module for NormalizationModule {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        match self {
            Self::Identity => Ok(input),
            Self::Rms(norm) => norm.forward(op, input),
            Self::WeightlessRms(eps) => nn::unit_rms_norm(op, &input, *eps),
            Self::Layer(norm) => norm.forward(op, input),
            Self::HeadLayer(norm) => norm.forward(op, input),
        }
    }
}
#[derive(Clone, Debug)]
pub struct DenseWeights {
    pub embedding: String,
    pub output_norm: NormalizationWeights,
    pub output: LinearWeights,
}
/// Original three-way affine source layout, independent of model/container names.
#[derive(Clone, Debug)]
pub enum QkvWeights {
    Separate {
        query: LinearWeights,
        key: LinearWeights,
        value: LinearWeights,
    },
    Fused {
        projection: LinearWeights,
        widths: [usize; 3],
        output_biases: Option<[String; 3]>,
    },
    /// One linear projection with Q, K, and V fields repeated within each group.
    Grouped {
        projection: LinearWeights,
        groups: usize,
        widths: [usize; 3],
        output_biases: [Option<String>; 3],
    },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualKind {
    Sequential,
    ParallelSharedNorm,
    ParallelDualNorm,
}
/// Explicit whole-projection or per-head query/key preprocessing before RoPE.
/// Scales refer to original source tensors, never transformed or inferred names.
#[derive(Clone, Debug)]
pub enum QueryKeyNorm {
    None,
    PerHeadRms {
        query: String,
        key: String,
        epsilon: f32,
    },
    PerHeadOffsetRms {
        query: String,
        key: String,
        epsilon: f32,
        offset: f32,
    },
    /// Head-specific [heads,width] scales, centered feature normalization.
    PerHeadLayer {
        query: String,
        key: String,
        epsilon: f32,
    },
    /// Normalize each complete projection before splitting its heads.
    FullRms {
        query: String,
        key: String,
        epsilon: f32,
    },
}
#[derive(Clone, Debug)]
pub enum SingleHeadLayerNorm {
    Query { scale: String, epsilon: f32 },
    Key { scale: String, epsilon: f32 },
}
fn per_head_layer_scales<'a>(
    paired: &'a QueryKeyNorm,
    single: Option<&'a SingleHeadLayerNorm>,
) -> Option<([Option<&'a str>; 2], f32)> {
    match (paired, single) {
        (
            QueryKeyNorm::PerHeadLayer {
                query,
                key,
                epsilon,
            },
            _,
        ) => Some(([Some(query), Some(key)], *epsilon)),
        (_, Some(SingleHeadLayerNorm::Query { scale, epsilon })) => {
            Some(([Some(scale), None], *epsilon))
        }
        (_, Some(SingleHeadLayerNorm::Key { scale, epsilon })) => {
            Some(([None, Some(scale)], *epsilon))
        }
        _ => None,
    }
}
/// Semantic FFN roles; no graph-owned handles or container-specific names.
#[derive(Clone, Debug)]
pub struct RoutedWeights {
    pub router: LinearWeights,
    pub gate: String,
    pub up: String,
    pub down: String,
    pub experts: usize,
    pub routing: Routing,
}
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct DenseSharedWeights {
    pub gate: Option<LinearWeights>,
    pub up: LinearWeights,
    pub down: LinearWeights,
    pub scalar_gate: Option<String>,
    pub activation: Activation,
    pub sum_scale: f32,
    pub swiglu_clamp: Option<(f32, bool)>,
}
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct RoutedCustomWeights {
    pub router: LinearWeights,
    pub gate: Option<String>,
    pub gate_bias: Option<String>,
    pub gate_up_fused: bool,
    pub up: String,
    pub up_bias: Option<String>,
    pub down: String,
    pub down_bias: Option<String>,
    pub experts: usize,
    pub routing: Routing,
    pub score: RouterScore,
    pub selection_bias: Option<String>,
    pub group_routing: Option<ExpertGroupRouting>,
    pub weight_placement: ExpertWeightPlacement,
    pub activation: ExpertActivation,
    pub shared: Option<DenseSharedWeights>,
    pub latent_down: Option<LinearWeights>,
    pub latent_up: Option<LinearWeights>,
}
/// Source for xIELU `alpha_p` / `alpha_n`: either an explicit tensor name or a scalar metadata value.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub enum XIeluScalarSource {
    Tensor(String),
    Scalar(f32),
}
#[derive(Clone, Copy, Debug, Default)]
pub enum LayerRotary {
    #[default]
    Default,
    /// Disable RoPE on this layer (NoPE layers: Cohere2, SmolLM3, Llama4, Exaone4).
    None,
    /// Override base frequency and scale on this layer (Gemma3 SWA, OLMo3, Mistral3).
    Custom {
        base: f64,
        scale: f32,
        use_model_factors: bool,
    },
}
#[derive(Clone, Copy, Debug)]
pub struct AttentionTempTuning {
    pub scale: f32,
    pub floor_scale: f32,
}
#[derive(Clone, Debug, Default)]
pub struct LayerAttentionExtensions {
    /// Apply a declared projection clip after Q/K normalization and before rotary.
    pub qkv_clip_after_qk_norm: bool,
    pub rotary: LayerRotary,
    pub temp_tuning: Option<AttentionTempTuning>,
    pub post_rotary_qk_norm_epsilon: Option<f32>,
    pub post_rotary_qk_norm: Option<QueryKeyNorm>,
    pub weightless_q_weighted_k_rms: Option<(String, f32)>,
    pub attention_sub_norm: Option<NormalizationWeights>,
    pub attention_value_scale: Option<f32>,
    pub loop_post_norm: Option<NormalizationWeights>,
    /// Normalize the attention residual sum before it enters the sequential FFN.
    pub attention_residual_norm: Option<NormalizationWeights>,
    pub router_from_block_input: bool,
    pub sinks: Option<String>,
    pub attn_gate: Option<LinearWeights>,
}
#[derive(Clone, Debug)]
pub enum EmbeddingNormalization {
    /// Normalize with the model normalization kind and these original weights.
    Weights(NormalizationWeights),
    /// Normalize the sum of token and learned position embeddings.
    WeightsAfterPosition(NormalizationWeights),
    /// Weightless RMS normalization with the model epsilon.
    UnitRms,
}
#[derive(Clone, Debug, Default)]
pub struct DenseModelExtensions {
    pub embedding_norm: Option<EmbeddingNormalization>,
    /// Original projections between token embedding width and the decoder width.
    pub embedding_projections: Option<EmbeddingProjections>,
    /// Original unpacked projections stored as `[input,output]`, even when square.
    pub input_major_projections: BTreeSet<String>,
    /// Round only the embedding multiplier to the original embedding dtype before Float32 compute.
    pub round_embedding_gain_to_storage: bool,
    /// Epsilon of the attention and feed-forward post-sublayer norms when it
    /// differs from the model epsilon.
    pub post_norm_epsilon: Option<f32>,
}
#[derive(Clone, Debug)]
pub struct EmbeddingProjections {
    pub input: LinearWeights,
    pub output: LinearWeights,
}
#[derive(Clone, Debug)]
pub enum GateUpWeights {
    Separate {
        gate: LinearWeights,
        up: LinearWeights,
    },
    Concatenated {
        projection: LinearWeights,
    },
}
#[derive(Clone, Debug)]
pub struct SplitExpertWeights {
    pub gate: String,
    pub up: String,
    pub down: String,
}
#[derive(Clone, Debug)]
pub enum FeedForwardWeights {
    Plain {
        up: LinearWeights,
        down: LinearWeights,
    },
    Gated {
        gate_up: GateUpWeights,
        down: LinearWeights,
    },
    #[doc(hidden)]
    GatedSubNorm {
        gate_up: GateUpWeights,
        sub_norm: String,
        sub_norm_epsilon: f32,
        down: LinearWeights,
    },
    Routed(RoutedWeights),
    RoutedSplit {
        router: LinearWeights,
        experts: Vec<SplitExpertWeights>,
        routing: Routing,
        shared: Option<Box<DenseSharedWeights>>,
    },
    #[doc(hidden)]
    RoutedCustom(Box<RoutedCustomWeights>),
    #[doc(hidden)]
    XIelu {
        up: LinearWeights,
        down: LinearWeights,
        alpha_p: XIeluScalarSource,
        alpha_n: XIeluScalarSource,
        beta: XIeluScalarSource,
        eps: XIeluScalarSource,
    },
}
#[derive(Clone)]
pub(crate) enum FeedForwardModule {
    Plain(Mlp),
    Gated(Box<GatedMlp>),
    Routed(Box<RoutedMlp>),
    RoutedSplit(Box<SplitRoutedMlp>),
    RoutedShared(Box<RoutedWithShared>),
    RoutedSplitShared(Box<RoutedWithShared<SplitRoutedMlp>>),
    XIelu(XIeluMlp),
}
impl FeedForwardModule {
    fn is_routed(&self) -> bool {
        match self {
            Self::Routed(_)
            | Self::RoutedSplit(_)
            | Self::RoutedShared(_)
            | Self::RoutedSplitShared(_) => true,
            Self::Plain(_) | Self::Gated(_) | Self::XIelu(_) => false,
        }
    }
}
impl std::fmt::Debug for FeedForwardModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Plain(_) => "Mlp",
            Self::Gated(_) => "GatedMlp",
            Self::Routed(_) => "RoutedMlp",
            Self::RoutedSplit(_) => "SplitRoutedMlp",
            Self::RoutedShared(_) => "RoutedWithShared",
            Self::RoutedSplitShared(_) => "SplitRoutedWithShared",
            Self::XIelu(_) => "XIeluMlp",
        })
    }
}
impl Module for FeedForwardModule {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        match self {
            Self::Plain(module) => module.forward(op, input),
            Self::Gated(module) => module.forward(op, input),
            Self::Routed(module) => module.forward(op, input),
            Self::RoutedSplit(module) => module.forward(op, input),
            Self::RoutedShared(module) => module.forward(op, input),
            Self::RoutedSplitShared(module) => module.forward(op, input),
            Self::XIelu(module) => module.forward(op, input),
        }
    }
}
/// Original normalization source roles for an explicit pre- or post-branch slot.
#[derive(Clone, Debug)]
pub enum NormalizationWeights {
    Identity,
    /// Add to the original LayerNorm scale in storage precision before using it.
    OffsetLayer {
        scale: String,
        bias: Option<String>,
        offset: f32,
    },
    /// Original affine source roles, never synthetic coefficients.
    Affine {
        scale: String,
        bias: Option<String>,
    },
    /// Add a scalar to the original RMS scale after reading it in compute dtype.
    OffsetRms {
        scale: String,
        offset: f32,
    },
    /// Execute centered LayerNorm without original affine parameters.
    NonAffine,
}
/// Actual attention stage; absent stages own no affine, norm or cache fields.
#[derive(Clone, Debug)]
pub enum AttentionDefinition {
    Causal(Box<CausalAttentionDefinition>),
    Projection {
        norm: Option<NormalizationWeights>,
        projection: LinearWeights,
        post_norm: Option<NormalizationWeights>,
    },
    Absent,
}
/// Explicit causality/mask semantics, independent of positional transforms.
#[derive(Clone, Debug)]
pub enum CausalMaskPolicy {
    AppendOrder {
        window: Option<usize>,
    },
    /// Head-specific logit bias over physical append order. Hiding a key
    /// does not renumber the keys after it.
    AppendLinearBias {
        slopes: Vec<f32>,
    },
    PositionOrder {
        slopes: Option<Vec<f32>>,
        window: Option<usize>,
    },
    /// Keep absolute positions below `prefix` in addition to the causal window.
    /// The dense export requires coordinate history aligned with the K/V rows.
    PrefixWindow {
        prefix: usize,
        window: usize,
    },
    /// Chunked causal attention (Llama 4): query `q` attends to key `k` iff
    /// `k <= q` and `floor(k / chunk_size) == floor(q / chunk_size)`.
    Chunked {
        chunk_size: usize,
    },
}
#[derive(Clone, Debug)]
pub struct CausalAttentionDefinition {
    /// Complete Q/K/V affine results are clipped to [-limit, limit] before
    /// query/key normalization and RoPE. None emits no clipping; Some(0) clips.
    pub qkv_clip: Option<f32>,
    pub norm: Option<NormalizationWeights>,
    pub post_norm: Option<NormalizationWeights>,
    pub query_key_norm: QueryKeyNorm,
    pub qkv: QkvWeights,
    pub output: LinearWeights,
    pub mask: CausalMaskPolicy,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub rotary_width: Option<usize>,
    pub declared_key_width: Option<usize>,
    pub declared_value_width: Option<usize>,
}
/// A preserved hidden value cannot accidentally own an unexecuted FFN.
#[derive(Clone, Debug)]
pub enum FinishDefinition {
    FeedForward {
        weights: Box<FeedForwardWeights>,
        norm: Option<NormalizationWeights>,
        post_norm: Option<NormalizationWeights>,
        declared_width: Option<usize>,
    },
    PreserveInput,
}
/// Mathematical pairing of features inside each rotary head. Input frontends
/// choose this from their actual source contract; model builders/kernels do not
/// infer it from architecture names or tensor-name spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotaryLayout {
    AdjacentPairs,
    SplitHalves,
}
impl RotaryLayout {
    fn interleaved(self) -> i64 {
        match self {
            Self::AdjacentPairs => 1,
            Self::SplitHalves => 0,
        }
    }
}
/// Explicit positional policy. Learned indices are independent of the append
/// clock; rotary prefix None continues to mean full-width rotation only here.
#[derive(Clone, Debug)]
pub enum RotaryFactors {
    None,
    Static {
        source: String,
    },
    ContextSelected {
        short: String,
        long: String,
        original_context: std::num::NonZeroUsize,
    },
    WavelengthRamp(WavelengthRamp),
    /// YaRN per-frequency interpolation/extrapolation with an explicit ramp bound.
    #[doc(hidden)]
    Yarn {
        orig_ctx: usize,
        beta_fast: f32,
        beta_slow: f32,
        correction_range: YarnCorrectionRange,
    },
}
#[derive(Clone, Copy, Debug)]
pub enum YarnCorrectionRange {
    /// Clamp the upper end to the last frequency band.
    FrequencyBands,
    /// Clamp the upper end to the last rotary feature, not the last band.
    RotaryFeatures,
}
impl RotaryFactors {
    pub fn source_keys(&self) -> Vec<&str> {
        match self {
            Self::None | Self::Yarn { .. } | Self::WavelengthRamp(_) => vec![],
            Self::Static { source } => vec![source],
            Self::ContextSelected { short, long, .. } => vec![short, long],
        }
    }
}
/// Smoothly transition from stretched low frequencies to unchanged high frequencies.
#[derive(Clone, Copy, Debug)]
pub struct WavelengthRamp {
    original_context: std::num::NonZeroUsize,
    low: f64,
    high: f64,
    stretch: f64,
}

impl WavelengthRamp {
    pub fn new(
        original_context: std::num::NonZeroUsize,
        low: f64,
        high: f64,
        stretch: f64,
    ) -> Result<Self> {
        require(
            "rotary wavelength ramp",
            low.is_finite()
                && high.is_finite()
                && stretch.is_finite()
                && low > 0.
                && high > low
                && stretch >= 1.,
            &format!(
                "low={low}, high={high}, stretch={stretch}; require finite coefficients with 0 < low < high and stretch >= 1"
            ),
        )?;
        Ok(Self {
            original_context,
            low,
            high,
            stretch,
        })
    }

    fn apply(self, frequency: f64) -> f64 {
        let rotations = frequency * (self.original_context.get() as f64 / std::f64::consts::TAU);
        let blend = ((rotations - self.low) / (self.high - self.low)).clamp(0., 1.);
        frequency * (blend + (1. - blend) / self.stretch)
    }
}
#[derive(Clone, Debug)]
pub enum PositionEncoding {
    None,
    Rotary {
        base: f64,
        scale: f32,
        layout: RotaryLayout,
        factors: RotaryFactors,
        cos_sin_scale: f32,
    },
    LearnedAbsolute {
        embedding: String,
        /// Physical rows reserved before the first logical position ID.
        index_offset: usize,
    },
}
/// Input to the validated constructor, not an executable capability.
#[derive(Clone, Debug)]
pub struct DenseLayerDefinition {
    pub residual: ResidualKind,
    pub attention: AttentionDefinition,
    pub finish: FinishDefinition,
}
#[derive(Clone, Debug)]
pub struct DenseDefinition {
    pub attention_softcap: Option<f32>,
    pub final_softcap: Option<f32>,
    pub normalization: NormalizationKind,
    /// InputsEmbeds supplies raw embedding vectors. The declared embedding
    /// gain is applied inside this graph exactly once, as for token lookups.
    pub embedding_gain: f32,
    /// Finite multiplier on each complete sequential residual branch.
    pub residual_gain: f32,
    /// Finite multiplier after the complete output head and before final softcap.
    pub logits_gain: f32,
    pub activation: Activation,
    pub hidden: usize,
    pub max_sequence_length: usize,
    pub declared_input_vocab: Option<usize>,
    pub epsilon: f32,
    pub position: PositionEncoding,
    pub attention_scale: Option<f32>,
    pub weights: DenseWeights,
    pub layers: Vec<DenseLayerDefinition>,
    pub tensors: BTreeMap<String, TensorBinding>,
}
#[derive(Clone, Debug)]
struct ResolvedCausalAttention {
    definition: CausalAttentionDefinition,
    single_head_layer_norm: Option<SingleHeadLayerNorm>,
    extensions: LayerAttentionExtensions,
    projection: Projection3,
    rotary_width: Option<usize>,
    head_width: usize,
    value_width: usize,
}
#[derive(Clone, Debug)]
enum ResolvedAttention {
    Causal(Box<ResolvedCausalAttention>),
    Projection {
        norm: Option<NormalizationWeights>,
        projection: LinearWeights,
        post_norm: Option<NormalizationWeights>,
    },
    Absent,
}
#[derive(Clone, Debug)]
enum ResolvedFinish {
    FeedForward {
        norm: Option<NormalizationWeights>,
        post_norm: Option<NormalizationWeights>,
        mlp: Box<FeedForwardModule>,
    },
    PreserveInput,
}
#[derive(Clone, Debug)]
struct DenseLayer {
    residual: ResidualKind,
    attention: ResolvedAttention,
    finish: ResolvedFinish,
}
/// Only resolve() constructs this private validated structural capability.
#[derive(Clone, Debug)]
pub struct ResolvedDenseModel {
    normalization: NormalizationKind,
    embedding_norm: Option<EmbeddingNormalization>,
    embedding_projections: Option<EmbeddingProjections>,
    post_norm_epsilon: f32,
    embedding_gain: f32,
    embedding_gain_rounding: Option<DataType>,
    residual_gain: f32,
    logits_gain: f32,
    max_sequence_length: usize,
    input_vocab: usize,
    output_vocab: usize,
    layers: Vec<DenseLayer>,
    epsilon: f32,
    position: PositionEncoding,
    attention_scale: Option<f32>,
    attention_softcap: Option<f32>,
    final_softcap: Option<f32>,
    weights: DenseWeights,
    tensors: BTreeMap<String, TensorBinding>,
    input_major_projections: BTreeSet<String>,
}
mod affine;
pub use affine::*;

mod feed_forward;
pub(crate) use feed_forward::*;

/// The one geometry validator shared by all input frontends. Wire field typing,
/// semantic-field closure and container source ranges are frontend obligations.
fn validate_normalization_slot(
    tensors: &BTreeMap<String, TensorBinding>,
    kind: NormalizationKind,
    slot: &NormalizationWeights,
    hidden: usize,
    used: &mut BTreeSet<String>,
) -> Result<()> {
    match slot {
        NormalizationWeights::Identity => Ok(()),
        NormalizationWeights::Affine { scale, bias }
        | NormalizationWeights::OffsetLayer { scale, bias, .. } => {
            if let NormalizationWeights::OffsetLayer { offset, .. } = slot {
                require(
                    scale,
                    kind == NormalizationKind::Layer && offset.is_finite(),
                    "offset LayerNorm requires centered LayerNorm and a finite storage scale offset",
                )?;
            }
            require(
                scale,
                shape(tensors, scale)? == [hidden],
                &format!(
                    "actual normalization shape {:?} must have one scale per hidden width {hidden}",
                    shape(tensors, scale)?
                ),
            )?;
            used.insert(scale.clone());
            validate_norm_bias(tensors, kind, bias.as_deref(), hidden, used)
        }
        NormalizationWeights::OffsetRms { scale, offset } => {
            require(
                scale,
                kind == NormalizationKind::Rms
                    && offset.is_finite()
                    && shape(tensors, scale)? == [hidden],
                "offset RMS normalization requires RMSNorm, a finite offset and a vector scale matching the hidden width",
            )?;
            used.insert(scale.clone());
            Ok(())
        }
        NormalizationWeights::NonAffine => require(
            "non-affine normalization",
            kind == NormalizationKind::Layer,
            &format!(
                "actual normalization kind {kind:?} has no admitted non-affine contract; use centered LayerNorm or provide the original RMS scale"
            ),
        ),
    }
}
mod resolve;
pub use resolve::*;

fn parameter(c: &ResolvedDenseModel, name: &str) -> Result<Parameter> {
    c.tensors
        .get(name)
        .cloned()
        .map(Parameter::new)
        .ok_or_else(|| invalid(name, "validated parameter is absent"))
}
fn normalization(
    c: &ResolvedDenseModel,
    slot: &NormalizationWeights,
) -> Result<NormalizationModule> {
    normalization_with_epsilon(c, slot, c.epsilon)
}
fn normalization_with_epsilon(
    c: &ResolvedDenseModel,
    slot: &NormalizationWeights,
    epsilon: f32,
) -> Result<NormalizationModule> {
    let (scale, bias) = match slot {
        NormalizationWeights::Identity => return Ok(NormalizationModule::Identity),
        NormalizationWeights::OffsetLayer {
            scale,
            bias,
            offset,
        } => {
            return Ok(NormalizationModule::Layer(
                LayerNorm::new(
                    parameter(c, scale)?,
                    bias.as_ref().map(|name| parameter(c, name)).transpose()?,
                    epsilon,
                    DataType::Float32,
                )?
                .with_storage_scale_offset(*offset)?,
            ));
        }
        NormalizationWeights::NonAffine => {
            require(
                "non-affine normalization",
                c.normalization == NormalizationKind::Layer,
                "resolved non-affine slot requires centered LayerNorm; rebuild a valid typed definition",
            )?;
            return Ok(NormalizationModule::Layer(LayerNorm::without_affine(
                epsilon,
                DataType::Float32,
            )?));
        }
        NormalizationWeights::Affine { scale, bias } => (parameter(c, scale)?, bias.as_deref()),
        NormalizationWeights::OffsetRms { scale, offset } => {
            require(
                "offset RMS normalization",
                c.normalization == NormalizationKind::Rms,
                "offset RMS scales require a resolved RMS model",
            )?;
            return Ok(NormalizationModule::Rms(
                RmsNorm::new(parameter(c, scale)?, epsilon, DataType::Float32)?
                    .with_scale_offset(*offset)?,
            ));
        }
    };
    match c.normalization {
        NormalizationKind::Rms => Ok(NormalizationModule::Rms(RmsNorm::new(
            scale,
            epsilon,
            DataType::Float32,
        )?)),
        NormalizationKind::Layer => Ok(NormalizationModule::Layer(LayerNorm::new(
            scale,
            bias.map(|n| parameter(c, n)).transpose()?,
            epsilon,
            DataType::Float32,
        )?)),
    }
}
fn weight_orientation(
    input_major: &BTreeSet<String>,
    binding: &LinearWeights,
) -> WeightOrientation {
    if input_major.contains(&binding.weight) {
        WeightOrientation::InputOutput
    } else {
        WeightOrientation::OutputInput
    }
}

fn affine(c: &ResolvedDenseModel, binding: &LinearWeights) -> Result<Linear> {
    build_affine(
        &c.tensors,
        binding,
        weight_orientation(&c.input_major_projections, binding),
    )
}
mod rotary;
pub use rotary::*;

mod attention;
pub(crate) use attention::*;

#[derive(Clone, Copy)]
enum NormalizationExtent {
    HeadFeatures,
    FullProjection,
}
#[derive(Clone)]
struct QueryKeyNormalizer {
    extent: NormalizationExtent,
    query: Option<NormalizationModule>,
    key: Option<NormalizationModule>,
}

fn per_head_rms_pair(
    model: &ResolvedDenseModel,
    query: &str,
    key: &str,
    epsilon: f32,
    offset: f32,
) -> Result<QueryKeyNormalizer> {
    let norm = |name| -> Result<NormalizationModule> {
        Ok(NormalizationModule::Rms(
            RmsNorm::new(parameter(model, name)?, epsilon, DataType::Float32)?
                .with_scale_offset(offset)?,
        ))
    };
    Ok(QueryKeyNormalizer {
        extent: NormalizationExtent::HeadFeatures,
        query: Some(norm(query)?),
        key: Some(norm(key)?),
    })
}

impl QueryKeyNormalizer {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        query: Value,
        key: Value,
        qh: usize,
        kh: usize,
        width: usize,
    ) -> Result<(Value, Value)> {
        if matches!(self.extent, NormalizationExtent::FullProjection) {
            let query = match &self.query {
                Some(norm) => norm.forward(op, query)?,
                None => query,
            };
            let key = match &self.key {
                Some(norm) => norm.forward(op, key)?,
                None => key,
            };
            return Ok((query, key));
        }
        let mut normalize = |value: Value, norm: &Option<NormalizationModule>, heads| {
            if let Some(norm) = norm {
                let value = op.reshape_to(&value, &[0, 0, heads as i64, width as i64])?;
                let value = norm.forward(op, value)?;
                op.reshape_to(&value, &[0, 0, -1])
            } else {
                Ok(value)
            }
        };
        let query = normalize(query, &self.query, qh)?;
        let key = normalize(key, &self.key, kh)?;
        Ok((query, key))
    }
}
/// One real graph-owned position-history tensor, never reconstructed from length.
#[derive(Clone)]
pub struct PositionHistory(PositionHistoryValue);

#[derive(Clone)]
enum PositionHistoryValue {
    Declared(CoordinateHistory),
    Tensor(Value),
}

impl PositionHistory {
    /// Publish the successor of the same graph-local coordinate declaration.
    pub fn bind(&self, graph: &mut GraphBuilder, successor: &Self) -> Result<()> {
        let (PositionHistoryValue::Declared(input), PositionHistoryValue::Declared(next)) =
            (&self.0, &successor.0)
        else {
            return Err(invalid(
                "position history",
                "only a declared coordinate input and its typed successor can bind feedback; use DenseForward::position_history_input",
            ));
        };
        graph.coordinate_history_output(input, next)
    }

    /// Use an invocation-local coordinate tensor without publishing feedback.
    pub fn new(op: &OpBuilder<'_>, value: Value) -> Result<Self> {
        Self::validate_type(op, &value)?;
        Ok(Self(PositionHistoryValue::Tensor(value)))
    }
    fn validate_type(op: &OpBuilder<'_>, value: &Value) -> Result<()> {
        let info = op.type_info(value)?;
        if !info.is_some_and(|t| t.dtype == DataType::Int32 && t.rank() == 2) {
            return Err(invalid(
                "position history",
                format!(
                    "actual type {info:?}; require Int32 [batch,past_tokens] owned by this graph"
                ),
            ));
        }
        Ok(())
    }
    pub fn value(&self) -> &Value {
        match &self.0 {
            PositionHistoryValue::Declared(state) => state.value(),
            PositionHistoryValue::Tensor(value) => value,
        }
    }
    fn append(&self, op: &mut OpBuilder<'_>, current: &Value) -> Result<Self> {
        match &self.0 {
            PositionHistoryValue::Declared(past) => {
                let next = op.append_coordinate_history(past, current)?;
                Self::validate_type(op, next.value())?;
                Ok(Self(PositionHistoryValue::Declared(next)))
            }
            PositionHistoryValue::Tensor(past) => {
                let next = op.concat_position_coordinates(past, current)?;
                Self::new(op, next)
            }
        }
    }
    fn validate_coordinates(&self, op: &OpBuilder<'_>, positions: &Value) -> Result<()> {
        let history = op
            .type_info(self.value())?
            .ok_or_else(|| invalid("position history", "missing declared type"))?;
        let current = op
            .type_info(positions)?
            .ok_or_else(|| invalid("position coordinates", "missing declared type"))?;
        if current.dtype != DataType::Int32
            || current.rank() != 2
            || history.dtype != DataType::Int32
            || history.rank() != 2
            || current.shape[0] != history.shape[0]
        {
            return Err(invalid(
                "position history",
                format!(
                    "current {:?} {:?}, history {:?} {:?}; require same actual Int32 batch extent/symbol and rank2",
                    current.dtype, current.shape, history.dtype, history.shape
                ),
            ));
        }
        Ok(())
    }
    fn validate_caches(&self, op: &OpBuilder<'_>, caches: &[KvCache]) -> Result<()> {
        let history = op.type_info(self.value())?.expect("validated coordinates");
        for (index, cache) in caches.iter().enumerate() {
            for (role, value) in ["key", "value"].into_iter().zip(cache.operands()) {
                let info = op.type_info(value)?.ok_or_else(|| {
                    invalid(
                        "position history",
                        format!("cache {index} {role} has no declared type"),
                    )
                })?;
                if info.rank() != 4
                    || info.shape[0] != history.shape[0]
                    || info.shape[2] != history.shape[1]
                {
                    return Err(invalid(
                        "position history",
                        format!(
                            "actual cache {index} {role} {:?} and history {:?} must share exact batch/past extent or symbol; do not mask a mismatched history",
                            info.shape, history.shape
                        ),
                    ));
                }
            }
        }
        Ok(())
    }
}
pub struct DenseInputs<C = KvCache> {
    pub embeddings: Value,
    pub positions: Value,
    pub caches: Vec<C>,
    pub position_history: Option<PositionHistory>,
}
pub struct DenseOutputs<C = KvCache> {
    pub logits: Value,
    pub hidden: Value,
    pub caches: Vec<C>,
    pub position_history: Option<PositionHistory>,
}

/// Vocabulary rows to project from the current segment. Indices follow ONNX
/// indexing semantics. Selection never changes the history or hidden output.
#[derive(Clone, Copy, Debug, Default)]
pub enum LogitsRows<'a> {
    /// Project every token.
    #[default]
    All,
    /// Name an INT64 [rows] input shared by all lanes.
    Shared(&'a str),
    /// Name an INT64 [batch, rows] input with independent indices per lane.
    PerLane(&'a str),
}

impl LogitsRows<'_> {
    fn input(self, graph: &mut GraphBuilder, batch: nxrt_ir::Dim) -> Result<Option<Value>> {
        let (name, mut shape) = match self {
            Self::All => return Ok(None),
            Self::Shared(name) => (name, vec![]),
            Self::PerLane(name) => (name, vec![batch]),
        };
        shape.push(graph.symbol("logits_rows")?);
        graph.input(name, DataType::Int64, shape).map(Some)
    }
}

/// Observable ports for one symbolic dense decoder with opaque history.
#[derive(Clone, Copy, Debug, Default)]
pub struct DenseHistoryOptions<'a> {
    /// Optional INT64 [batch, total_tokens] key visibility across past and new keys.
    pub attention_mask_input: Option<&'a str>,
    /// Select hidden rows before projecting to the vocabulary.
    pub logits_rows: LogitsRows<'a>,
    /// Export the complete [batch, tokens, hidden] segment as last_hidden_state.
    pub output_hidden_state: bool,
}

fn select_logits_hidden(
    op: &mut OpBuilder<'_>,
    hidden: &Value,
    indices: Option<&Value>,
) -> Result<Value> {
    let Some(indices) = indices else {
        return Ok(hidden.clone());
    };
    let info = op.type_info(indices)?.ok_or_else(|| {
        invalid(
            "logits indices",
            "declare INT64 [rows] or [batch, rows] before projection",
        )
    })?;
    match (info.dtype, info.rank()) {
        (DataType::Int64, 1) => op.onnx(
            "Gather",
            &[hidden.into(), indices.into()],
            &[("axis", Attribute::Int(1))],
        ),
        (DataType::Int64, 2) => {
            let tuples = op.onnx("Unsqueeze", &[indices.into(), Input::Ints(&[-1])], &[])?;
            op.onnx(
                "GatherND",
                &[hidden.into(), (&tuples).into()],
                &[("batch_dims", Attribute::Int(1))],
            )
        }
        _ => Err(invalid(
            "logits indices",
            format!(
                "got {:?} {:?}, supply INT64 [rows] or [batch, rows]",
                info.dtype, info.shape
            ),
        )),
    }
}

mod prompt;
enum Readout<'a> {
    Hidden,
    Vocabulary(Option<&'a Value>),
    Marked(
        &'a super::decision::MarkedScalarDecision,
        &'a Value,
        &'a Value,
    ),
}
enum StackMask<'a> {
    Tensor {
        indexed: bool,
        padding: Option<&'a Value>,
    },
    Attention(Option<Value>),
}
struct BlockInputs<C> {
    hidden: Value,
    positions: Value,
    cache: Option<C>,
    position_history: Option<Value>,
    attention_mask: Option<Value>,
    fixed: Option<super::fixed_attention::Positions>,
}
struct BlockOutputs<C> {
    hidden: Value,
    cache: Option<C>,
}
#[derive(Clone)]
struct RotarySpec {
    width: usize,
    base: f64,
    scale: f32,
    layout: RotaryLayout,
    cos_sin_scale: f32,
    factors: RotaryFactorParameters,
}
#[derive(Clone)]
enum RotaryFactorParameters {
    None,
    Static(Parameter),
    WavelengthRamp(WavelengthRamp),
    ContextSelected {
        short: Parameter,
        long: Parameter,
        original_context: std::num::NonZeroUsize,
    },
    Yarn {
        orig_ctx: usize,
        beta_fast: f32,
        beta_slow: f32,
        correction_range: YarnCorrectionRange,
    },
}
impl RotarySpec {
    fn lower(&self, capacity: std::num::NonZeroUsize) -> Result<Rotary> {
        if let RotaryFactorParameters::Yarn {
            orig_ctx,
            beta_fast,
            beta_slow,
            correction_range,
        } = self.factors
        {
            return Rotary::new_yarn_with_range(
                self.width,
                self.base,
                self.scale,
                (orig_ctx, beta_fast, beta_slow, self.cos_sin_scale),
                self.layout,
                correction_range,
            );
        }
        let selected = match &self.factors {
            RotaryFactorParameters::None => None,
            RotaryFactorParameters::Static(source) => Some(source.clone()),
            RotaryFactorParameters::WavelengthRamp(ramp) => {
                return Rotary::new_wavelength_ramp(
                    self.width,
                    self.base,
                    self.scale,
                    self.layout,
                    *ramp,
                    self.cos_sin_scale,
                );
            }
            RotaryFactorParameters::ContextSelected {
                short,
                long,
                original_context,
            } => Some(
                if capacity.get() > original_context.get() {
                    long
                } else {
                    short
                }
                .clone(),
            ),
            RotaryFactorParameters::Yarn { .. } => unreachable!(),
        };
        Rotary::new(
            self.width,
            self.base,
            self.scale,
            self.layout,
            selected,
            self.cos_sin_scale,
        )
    }
}
#[derive(Clone)]
enum ResolvedCausalMask {
    AppendOrder {
        window: Option<SlidingWindowMask>,
    },
    AppendLinearBias(nn::LinearDistanceBias),
    PositionOrder {
        window: Option<SlidingWindowMask>,
        mask: nn::PositionCausalMask,
    },
    PrefixWindow(nn::PrefixWindowMask),
    Chunked(ChunkedAttentionMask),
}
impl ResolvedCausalMask {
    fn bind<'a, C>(&'a self, input: &'a BlockInputs<C>) -> Result<CausalAttentionMask<'a>> {
        Ok(match self {
            ResolvedCausalMask::AppendOrder { window } => CausalAttentionMask::AppendOrder {
                mask: input.attention_mask.as_ref(),
                window: window.as_ref(),
            },
            ResolvedCausalMask::AppendLinearBias(bias) => {
                CausalAttentionMask::AppendLinearBias(bias, input.attention_mask.as_ref())
            }
            ResolvedCausalMask::PositionOrder { window, mask } => {
                CausalAttentionMask::PositionOrder {
                    keep: input.attention_mask.as_ref(),
                    window: window.as_ref(),
                    mask,
                    positions: &input.positions,
                    history: input.position_history.as_ref().ok_or_else(|| {
                        invalid(
                            "position history",
                            "validated position-ordered block lost its actual history",
                        )
                    })?,
                }
            }
            ResolvedCausalMask::PrefixWindow(mask) => CausalAttentionMask::PrefixWindow {
                keep: input.attention_mask.as_ref(),
                mask,
                positions: &input.positions,
                history: input.position_history.as_ref().ok_or_else(|| {
                    invalid(
                        "position history",
                        "prefix-window attention requires K/V-aligned absolute coordinates",
                    )
                })?,
            },
            ResolvedCausalMask::Chunked(mask) => CausalAttentionMask::Chunked {
                mask,
                keep: input.attention_mask.as_ref(),
            },
        })
    }
}
mod block;
use block::*;

mod decoder;
pub use decoder::*;

mod forward;
pub use forward::*;

mod task;
pub use task::*;

#[cfg(test)]
mod tests;

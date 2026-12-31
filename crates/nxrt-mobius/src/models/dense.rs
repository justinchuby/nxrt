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
fn shape<'a>(tensors: &'a BTreeMap<String, TensorBinding>, key: &str) -> Result<&'a [usize]> {
    tensors
        .get(key)
        .map(|t| t.logical_shape.as_slice())
        .ok_or_else(|| invalid(key, "required semantic tensor role has no source binding"))
}
pub(crate) fn source_parameter(
    tensors: &BTreeMap<String, TensorBinding>,
    name: &str,
) -> Result<Parameter> {
    tensors
        .get(name)
        .cloned()
        .map(Parameter::new)
        .ok_or_else(|| {
            invalid(
                name,
                "required semantic parameter has no original source binding",
            )
        })
}
pub(crate) fn source_affine(
    tensors: &BTreeMap<String, TensorBinding>,
    role: &LinearWeights,
    used: &mut BTreeSet<String>,
) -> Result<Linear> {
    bind_affine(tensors, role, WeightOrientation::OutputInput, used)
}

fn bind_affine(
    tensors: &BTreeMap<String, TensorBinding>,
    role: &LinearWeights,
    orientation: WeightOrientation,
    used: &mut BTreeSet<String>,
) -> Result<Linear> {
    let linear = build_affine(tensors, role, orientation)?;
    used.insert(role.weight.clone());
    used.extend(role.bias.iter().chain(&role.scale).cloned());
    Ok(linear)
}

fn build_affine(
    tensors: &BTreeMap<String, TensorBinding>,
    role: &LinearWeights,
    orientation: WeightOrientation,
) -> Result<Linear> {
    let mut linear = Linear::with_orientation(
        source_parameter(tensors, &role.weight)?,
        role.bias
            .as_ref()
            .map(|name| source_parameter(tensors, name))
            .transpose()?,
        DataType::Float32,
        orientation,
    )?;
    if let Some(scale) = &role.scale {
        linear = linear.with_output_scale(output_scale_parameter(tensors, role, scale)?)?;
    }
    Ok(linear)
}
fn output_scale_parameter(
    tensors: &BTreeMap<String, TensorBinding>,
    role: &LinearWeights,
    scale: &str,
) -> Result<Parameter> {
    let parameter = source_parameter(tensors, scale)?;
    let binding = parameter.binding();
    require(
        scale,
        binding.storage_dtype == DataType::Float32 && binding.packed_format.is_none(),
        &format!(
            "output scale for projection {:?} is stored as {:?} (packed format {:?}); expected one unpacked Float32 value",
            role.weight, binding.storage_dtype, binding.packed_format
        ),
    )?;
    Ok(parameter)
}
fn validate_norm_bias(
    tensors: &BTreeMap<String, TensorBinding>,
    kind: NormalizationKind,
    bias: Option<&str>,
    hidden: usize,
    used: &mut BTreeSet<String>,
) -> Result<()> {
    if let Some(name) = bias {
        require(
            name,
            kind == NormalizationKind::Layer,
            "RMS normalization cannot consume an additive normalization bias",
        )?;
        require(
            name,
            shape(tensors, name)? == [hidden],
            "normalization bias must have one value per hidden feature",
        )?;
        used.insert(name.into());
    }
    Ok(())
}
pub fn source_projection(
    tensors: &BTreeMap<String, TensorBinding>,
    weights: &QkvWeights,
    used: &mut BTreeSet<String>,
) -> Result<Projection3> {
    source_projection_with(tensors, weights, used, |w, used| {
        source_affine(tensors, w, used)
    })
}

fn source_projection_with(
    tensors: &BTreeMap<String, TensorBinding>,
    weights: &QkvWeights,
    used: &mut BTreeSet<String>,
    mut affine: impl FnMut(&LinearWeights, &mut BTreeSet<String>) -> Result<Linear>,
) -> Result<Projection3> {
    match weights {
        QkvWeights::Separate { query, key, value } => Projection3::separate(
            affine(query, used)?,
            affine(key, used)?,
            affine(value, used)?,
        ),
        QkvWeights::Fused {
            projection,
            widths,
            output_biases,
        } => {
            let projection = affine(projection, used)?;
            let biases = match output_biases {
                None => None,
                Some([query, key, value]) => {
                    let actual = [
                        source_parameter(tensors, query)?,
                        source_parameter(tensors, key)?,
                        source_parameter(tensors, value)?,
                    ];
                    used.extend([query.clone(), key.clone(), value.clone()]);
                    Some(actual)
                }
            };
            Projection3::fused(projection, *widths, biases)
        }
        QkvWeights::Grouped {
            projection,
            groups,
            widths,
            output_biases,
        } => {
            let projection = affine(projection, used)?;
            let [query, key, value] = output_biases.each_ref().map(|name| {
                name.as_ref()
                    .map(|name| -> Result<_> {
                        let bias = source_parameter(tensors, name)?;
                        used.insert(name.clone());
                        Ok(bias)
                    })
                    .transpose()
            });
            Projection3::grouped(projection, *groups, *widths, [query?, key?, value?])
        }
    }
}
pub(crate) fn feed_forward(
    tensors: &BTreeMap<String, TensorBinding>,
    role: &FeedForwardWeights,
    activation: Activation,
    hidden: usize,
    used: &mut BTreeSet<String>,
) -> Result<(FeedForwardModule, usize)> {
    feed_forward_with(tensors, role, activation, hidden, used, |w, used| {
        source_affine(tensors, w, used)
    })
}

fn routed_with_shared<R>(
    tensors: &BTreeMap<String, TensorBinding>,
    routed: R,
    hidden: usize,
    weights: &DenseSharedWeights,
    used: &mut BTreeSet<String>,
    affine: &mut impl FnMut(&LinearWeights, &mut BTreeSet<String>) -> Result<Linear>,
) -> Result<RoutedWithShared<R>> {
    let up = affine(&weights.up, used)?;
    let down = affine(&weights.down, used)?;
    let width = down.input_width();
    let gated = weights.gate.is_some() || width.checked_mul(2) == Some(up.output_width());
    let (shared, scalar_gate) = if gated {
        let pair = match &weights.gate {
            Some(gate) => nn::ProjectionPair::separate(affine(gate, used)?, up)?,
            None => nn::ProjectionPair::concatenated(up, [width, width])?,
        };
        let shared =
            GatedMlp::with_options(pair, down, weights.activation, None, weights.swiglu_clamp)?;
        let scalar_gate = weights
            .scalar_gate
            .as_ref()
            .map(|name| -> Result<_> {
                let p = source_parameter(tensors, name)?;
                used.insert(name.clone());
                if p.binding().logical_shape == [1, hidden] {
                    Ok(nn::SharedGate::Matrix(Linear::new(
                        p,
                        None,
                        DataType::Float32,
                    )?))
                } else {
                    Ok(nn::SharedGate::Vector(p))
                }
            })
            .transpose()?;
        (nn::SharedBranch::Gated(shared), scalar_gate)
    } else {
        (
            nn::SharedBranch::Plain(Mlp::new(up, down, weights.activation)?),
            None,
        )
    };
    RoutedWithShared::with_gate(hidden, routed, shared, scalar_gate, DataType::Float32)?
        .with_sum_scale(weights.sum_scale)
}

fn feed_forward_with(
    tensors: &BTreeMap<String, TensorBinding>,
    role: &FeedForwardWeights,
    activation: Activation,
    hidden: usize,
    used: &mut BTreeSet<String>,
    mut affine: impl FnMut(&LinearWeights, &mut BTreeSet<String>) -> Result<Linear>,
) -> Result<(FeedForwardModule, usize)> {
    match role {
        FeedForwardWeights::Plain { up, down } => {
            let up = affine(up, used)?;
            let down = affine(down, used)?;
            require(
                "plain MLP residual",
                up.input_width() == hidden && down.output_width() == hidden,
                "plain MLP input/output must match the residual hidden width",
            )?;
            let width = up.output_width();
            Ok((
                FeedForwardModule::Plain(Mlp::new(up, down, activation)?),
                width,
            ))
        }
        FeedForwardWeights::Gated { gate_up, down } => {
            let down = affine(down, used)?;
            let width = down.input_width();
            let pair = match gate_up {
                GateUpWeights::Separate { gate, up } => {
                    crate::nn::ProjectionPair::separate(affine(gate, used)?, affine(up, used)?)?
                }
                GateUpWeights::Concatenated { projection } => {
                    crate::nn::ProjectionPair::concatenated(
                        affine(projection, used)?,
                        [width, width],
                    )?
                }
            };
            require(
                "feed forward residual",
                pair.input_width() == hidden && down.output_width() == hidden,
                "gated MLP input/output widths must match the residual hidden width",
            )?;
            Ok((
                FeedForwardModule::Gated(Box::new(GatedMlp::new(pair, down, activation)?)),
                width,
            ))
        }
        FeedForwardWeights::GatedSubNorm {
            gate_up,
            sub_norm,
            sub_norm_epsilon,
            down,
        } => {
            let down = affine(down, used)?;
            let width = down.input_width();
            let pair = match gate_up {
                GateUpWeights::Separate { gate, up } => {
                    crate::nn::ProjectionPair::separate(affine(gate, used)?, affine(up, used)?)?
                }
                GateUpWeights::Concatenated { projection } => {
                    crate::nn::ProjectionPair::concatenated(
                        affine(projection, used)?,
                        [width, width],
                    )?
                }
            };
            require(
                "feed forward residual",
                pair.input_width() == hidden && down.output_width() == hidden,
                "gated MLP input/output widths must match the residual hidden width",
            )?;
            let sub_norm_param = source_parameter(tensors, sub_norm)?;
            used.insert(sub_norm.clone());
            let sub_norm = RmsNorm::new(sub_norm_param, *sub_norm_epsilon, DataType::Float32)?;
            Ok((
                FeedForwardModule::Gated(Box::new(GatedMlp::with_sub_norm(
                    pair,
                    down,
                    activation,
                    Some(sub_norm),
                )?)),
                width,
            ))
        }
        FeedForwardWeights::Routed(weights) => {
            let router = affine(&weights.router, used)?;
            let gate = ExpertLinear::new(source_parameter(tensors, &weights.gate)?)?;
            let up = ExpertLinear::new(source_parameter(tensors, &weights.up)?)?;
            let down = ExpertLinear::new(source_parameter(tensors, &weights.down)?)?;
            require(
                "expert count",
                weights.experts == gate.experts(),
                "declared expert count differs from actual original bank geometry",
            )?;
            require(
                "routed residual",
                router.input_width() == hidden,
                "router input width must match the actual residual hidden width",
            )?;
            let width = gate.output_width();
            let module = RoutedMlp::new(
                router,
                ExpertGateUp::separate(gate, up)?,
                down,
                activation,
                weights.routing,
            )?;
            for name in [&weights.gate, &weights.up, &weights.down] {
                used.insert(name.clone());
            }
            Ok((FeedForwardModule::Routed(Box::new(module)), width))
        }
        FeedForwardWeights::RoutedSplit {
            router,
            experts,
            routing,
            shared,
        } => {
            let router = affine(router, used)?;
            require(
                "split-expert router",
                router.input_width() == hidden,
                "routing input must match the decoder hidden width",
            )?;
            let mut parameter = |key: &str| {
                let source = source_parameter(tensors, key)?;
                used.insert(key.to_owned());
                Ok::<_, MobiusError>(source)
            };
            let experts = experts
                .iter()
                .map(|expert| {
                    Ok(SplitExpert {
                        gate: parameter(&expert.gate)?,
                        up: parameter(&expert.up)?,
                        down: parameter(&expert.down)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let module = SplitRoutedMlp::new(router, experts, *routing, activation)?;
            let width = module.intermediate_width();
            let module = if let Some(shared) = shared {
                FeedForwardModule::RoutedSplitShared(Box::new(routed_with_shared(
                    tensors,
                    module,
                    hidden,
                    shared,
                    used,
                    &mut affine,
                )?))
            } else {
                FeedForwardModule::RoutedSplit(Box::new(module))
            };
            Ok((module, width))
        }
        FeedForwardWeights::RoutedCustom(weights) => {
            let router = affine(&weights.router, used)?;
            let up_bias = weights
                .up_bias
                .as_deref()
                .map(|n| {
                    used.insert(n.into());
                    source_parameter(tensors, n)
                })
                .transpose()?;
            let up = ExpertLinear::with_bias(source_parameter(tensors, &weights.up)?, up_bias)?;
            used.insert(weights.up.clone());
            let down_bias = weights
                .down_bias
                .as_deref()
                .map(|n| {
                    used.insert(n.into());
                    source_parameter(tensors, n)
                })
                .transpose()?;
            let down =
                ExpertLinear::with_bias(source_parameter(tensors, &weights.down)?, down_bias)?;
            used.insert(weights.down.clone());
            let gate_up = if weights.gate_up_fused {
                ExpertGateUp::concatenated(up, down.input_width())?
            } else if let Some(gate_name) = &weights.gate {
                let gate_bias = weights
                    .gate_bias
                    .as_deref()
                    .map(|n| {
                        used.insert(n.into());
                        source_parameter(tensors, n)
                    })
                    .transpose()?;
                let gate =
                    ExpertLinear::with_bias(source_parameter(tensors, gate_name)?, gate_bias)?;
                used.insert(gate_name.clone());
                ExpertGateUp::separate(gate, up)?
            } else {
                ExpertGateUp::plain(up)
            };
            let selection_bias = weights
                .selection_bias
                .as_deref()
                .map(|n| {
                    used.insert(n.into());
                    source_parameter(tensors, n)
                })
                .transpose()?;
            require(
                "expert count",
                weights.experts == gate_up.experts(),
                "declared expert count differs from actual original bank geometry",
            )?;
            require(
                "routed residual",
                router.input_width() == hidden,
                "router input width must match the actual residual hidden width",
            )?;
            let width = gate_up.intermediate_width();
            let latent_down = weights
                .latent_down
                .as_ref()
                .map(|w| affine(w, used))
                .transpose()?;
            let latent_up = weights
                .latent_up
                .as_ref()
                .map(|w| affine(w, used))
                .transpose()?;
            let routed = RoutedMlp::with_full_options(
                router,
                gate_up,
                down,
                weights.activation,
                weights.routing,
                weights.score,
                selection_bias,
                weights.group_routing,
                weights.weight_placement,
                latent_down,
                latent_up,
            )?;
            if let Some(shared) = &weights.shared {
                let module =
                    routed_with_shared(tensors, routed, hidden, shared, used, &mut affine)?;
                Ok((FeedForwardModule::RoutedShared(Box::new(module)), width))
            } else {
                Ok((FeedForwardModule::Routed(Box::new(routed)), width))
            }
        }
        FeedForwardWeights::XIelu {
            up,
            down,
            alpha_p,
            alpha_n,
            beta,
            eps,
        } => {
            let up = affine(up, used)?;
            let down = affine(down, used)?;
            require(
                "xIELU MLP residual",
                up.input_width() == hidden && down.output_width() == hidden,
                "xIELU MLP input/output must match the residual hidden width",
            )?;
            let mut resolve_scalar = |src: &XIeluScalarSource| -> Result<XIeluScalar> {
                match src {
                    XIeluScalarSource::Tensor(name) => {
                        let p = source_parameter(tensors, name)?;
                        used.insert(name.clone());
                        Ok(XIeluScalar::Parameter(p))
                    }
                    XIeluScalarSource::Scalar(v) => Ok(XIeluScalar::Scalar(*v)),
                }
            };
            let width = up.output_width();
            Ok((
                FeedForwardModule::XIelu(XIeluMlp::new(
                    up,
                    down,
                    resolve_scalar(alpha_p)?,
                    resolve_scalar(alpha_n)?,
                    resolve_scalar(beta)?,
                    resolve_scalar(eps)?,
                    DataType::Float32,
                )?),
                width,
            ))
        }
    }
}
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
pub fn resolve(
    def: DenseDefinition,
    max_layers: usize,
    max_tensors: usize,
) -> Result<ResolvedDenseModel> {
    resolve_with_extensions(
        def,
        max_layers,
        max_tensors,
        BTreeMap::new(),
        BTreeMap::new(),
    )
}
pub fn resolve_with_single_head_layer_norms(
    def: DenseDefinition,
    max_layers: usize,
    max_tensors: usize,
    single_head_layer_norms: BTreeMap<usize, SingleHeadLayerNorm>,
) -> Result<ResolvedDenseModel> {
    resolve_with_extensions(
        def,
        max_layers,
        max_tensors,
        single_head_layer_norms,
        BTreeMap::new(),
    )
}
pub fn resolve_with_extensions(
    def: DenseDefinition,
    max_layers: usize,
    max_tensors: usize,
    single_head_layer_norms: BTreeMap<usize, SingleHeadLayerNorm>,
    attention_extensions: BTreeMap<usize, LayerAttentionExtensions>,
) -> Result<ResolvedDenseModel> {
    resolve_with_model_extensions(
        def,
        max_layers,
        max_tensors,
        single_head_layer_norms,
        attention_extensions,
        DenseModelExtensions::default(),
    )
}
pub fn resolve_with_model_extensions(
    def: DenseDefinition,
    max_layers: usize,
    max_tensors: usize,
    mut single_head_layer_norms: BTreeMap<usize, SingleHeadLayerNorm>,
    mut attention_extensions: BTreeMap<usize, LayerAttentionExtensions>,
    model_extensions: DenseModelExtensions,
) -> Result<ResolvedDenseModel> {
    require(
        "layers",
        !def.layers.is_empty() && def.layers.len() <= max_layers,
        "layer count must be positive and within the configured construction bound",
    )?;
    require(
        "tensor inventory",
        def.tensors.len() <= max_tensors,
        "tensor inventory exceeds configured construction bound",
    )?;
    require(
        "hidden/context",
        def.hidden > 0 && def.max_sequence_length > 0,
        "hidden width and context length must be positive",
    )?;
    for (field, gain) in [
        ("embedding gain", def.embedding_gain),
        ("residual gain", def.residual_gain),
        ("logits gain", def.logits_gain),
    ] {
        if !gain.is_finite() {
            return Err(invalid(
                field,
                format!(
                    "actual gain {gain:?} must be finite; zero and signed finite gains are valid"
                ),
            ));
        }
    }
    for (layer, definition) in def.layers.iter().enumerate() {
        if def.residual_gain != 1. && definition.residual != ResidualKind::Sequential {
            return Err(invalid(
                "residual gain",
                format!(
                    "layer {layer} policy {:?} does not support actual gain {:?}; use identity gain or Sequential residuals",
                    definition.residual, def.residual_gain
                ),
            ));
        }
    }
    require(
        "norm epsilon",
        def.epsilon.is_finite() && def.epsilon > 0.,
        "normalization epsilon must be finite and positive",
    )?;
    if let PositionEncoding::Rotary {
        base,
        scale,
        cos_sin_scale,
        ..
    } = &def.position
        && !(base.is_finite()
            && *base > 0.
            && scale.is_finite()
            && *scale > 0.
            && cos_sin_scale.is_finite()
            && *cos_sin_scale > 0.)
    {
        return Err(invalid(
            "rotary parameters",
            format!(
                "base {base:?}, frequency scale {scale:?}, cos/sin amplitude {cos_sin_scale:?}: all must be finite and positive"
            ),
        ));
    }
    require(
        "attention scale",
        def.attention_scale.is_none_or(f32::is_finite),
        "attention scale must be finite",
    )?;
    for (field, cap) in [
        ("attention softcap", def.attention_softcap),
        ("final softcap", def.final_softcap),
    ] {
        if let Some(cap) = cap {
            Softcap::new(cap).map_err(|error| invalid(field, error))?;
        }
    }

    for (name, t) in &def.tensors {
        require(
            name,
            *name == t.name,
            "map key must identify its exact initializer binding",
        )?;
        require(
            name,
            t.logical_shape
                .iter()
                .all(|&n| n > 0 && i64::try_from(n).is_ok()),
            "logical weight dimensions must be positive and fit graph dimension representation",
        )?;
        require(
            name,
            t.storage_shape
                .iter()
                .all(|&n| n > 0 && i64::try_from(n).is_ok()),
            "physical weight dimensions must be positive and fit graph dimension representation",
        )?;
        require(
            name,
            t.logical_shape
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .is_some()
                && t.storage_shape
                    .iter()
                    .try_fold(1usize, |n, &d| n.checked_mul(d))
                    .is_some(),
            "logical or physical weight element count overflows the host representation",
        )?;
        require(
            name,
            t.packed_format.is_some()
                || t.logical_shape == t.storage_shape
                || t.has_redundant_storage_axes(),
            "unpacked logical and physical weight geometry must agree up to leading unit storage axes",
        )?;
    }
    let mut used = BTreeSet::new();
    let embedding = shape(&def.tensors, &def.weights.embedding)?;
    require(
        &def.weights.embedding,
        embedding.len() == 2,
        &format!(
            "embedding logical shape {embedding:?} must be [vocab, embedding_width]; retain the original table"
        ),
    )?;
    let input_vocab = embedding[0];
    let embedding_width = embedding[1];
    let embedding_gain_rounding = if model_extensions.round_embedding_gain_to_storage {
        let source = &def.tensors[&def.weights.embedding];
        require(
            &def.weights.embedding,
            source.packed_format.is_none()
                && matches!(
                    source.storage_dtype,
                    DataType::Float16 | DataType::BFloat16 | DataType::Float32
                ),
            "embedding gain rounding requires original unpacked Float16, BFloat16 or Float32 embeddings",
        )?;
        (source.storage_dtype != DataType::Float32).then_some(source.storage_dtype)
    } else {
        None
    };
    used.insert(def.weights.embedding.clone());
    require(
        "input vocabulary",
        def.declared_input_vocab.is_none_or(|v| v == input_vocab),
        "declared vocabulary differs from actual embedding rows",
    )?;
    validate_normalization_slot(
        &def.tensors,
        def.normalization,
        &def.weights.output_norm,
        def.hidden,
        &mut used,
    )?;
    if let Some(norm) = &model_extensions.embedding_norm {
        let slot = match norm {
            EmbeddingNormalization::Weights(slot) => Some(slot),
            EmbeddingNormalization::WeightsAfterPosition(slot) => {
                require(
                    "embedding normalization",
                    matches!(def.position, PositionEncoding::LearnedAbsolute { .. }),
                    "normalization after position addition requires a learned absolute position table",
                )?;
                Some(slot)
            }
            EmbeddingNormalization::UnitRms => None,
        };
        if let Some(slot) = slot {
            validate_normalization_slot(
                &def.tensors,
                def.normalization,
                slot,
                def.hidden,
                &mut used,
            )?;
        }
    }
    let post_norm_epsilon = model_extensions.post_norm_epsilon.unwrap_or(def.epsilon);
    require(
        "post-sublayer normalization epsilon",
        post_norm_epsilon.is_finite() && post_norm_epsilon > 0.0,
        &format!("expected a finite positive epsilon, got {post_norm_epsilon}"),
    )?;
    let input_major_projections = model_extensions.input_major_projections;
    let mut used_input_major = BTreeSet::new();
    let mut bind_projection = |role: &LinearWeights, used: &mut BTreeSet<String>| {
        let orientation = weight_orientation(&input_major_projections, role);
        if orientation == WeightOrientation::InputOutput {
            used_input_major.insert(role.weight.clone());
        }
        bind_affine(&def.tensors, role, orientation, used)
    };
    if let Some(projections) = &model_extensions.embedding_projections {
        let input = bind_projection(&projections.input, &mut used)?;
        let output = bind_projection(&projections.output, &mut used)?;
        require(
            "embedding projections",
            input.input_width() == embedding_width
                && input.output_width() == def.hidden
                && output.input_width() == def.hidden
                && output.output_width() == embedding_width,
            "input and output projections must map the original embedding width to and from decoder hidden width",
        )?;
    } else {
        require(
            &def.weights.embedding,
            embedding_width == def.hidden,
            "embedding width must equal hidden width unless explicit input and output projections are supplied",
        )?;
    }
    let output = bind_projection(&def.weights.output, &mut used)?;
    let (output_vocab, output_width) = (output.output_width(), output.input_width());
    require(
        "output projection",
        output_width == embedding_width && output_vocab <= input_vocab,
        "output must project the effective embedding width to actual admitted vocabulary IDs",
    )?;
    let mut layers = Vec::with_capacity(def.layers.len());
    for (ordinal, layer) in def.layers.into_iter().enumerate() {
        let finish = match layer.finish {
            FinishDefinition::FeedForward {
                weights,
                norm,
                post_norm,
                declared_width,
            } => {
                for slot in [&norm, &post_norm].into_iter().flatten() {
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        slot,
                        def.hidden,
                        &mut used,
                    )?;
                }
                let (mlp, width) = feed_forward_with(
                    &def.tensors,
                    &weights,
                    def.activation,
                    def.hidden,
                    &mut used,
                    &mut bind_projection,
                )?;
                require(
                    "declared feed forward",
                    declared_width.is_none_or(|declared| declared == width),
                    &format!(
                        "layer {ordinal}: declared feed-forward width {declared_width:?} differs from actual FFN width {width}"
                    ),
                )?;
                ResolvedFinish::FeedForward {
                    norm,
                    post_norm,
                    mlp: Box::new(mlp),
                }
            }
            FinishDefinition::PreserveInput => {
                require(
                    "preserved hidden residual",
                    layer.residual == ResidualKind::Sequential,
                    &format!(
                        "layer {ordinal}: PreserveInput requires Sequential, actual {:?}",
                        layer.residual
                    ),
                )?;
                ResolvedFinish::PreserveInput
            }
        };
        let attention = match layer.attention {
            AttentionDefinition::Causal(attention) => {
                let w = &attention;
                if let Some(limit) = w.qkv_clip {
                    require(
                        "QKV clip",
                        limit.is_finite() && limit >= 0.,
                        &format!(
                            "layer {ordinal}: actual symmetric QKV clip limit {limit:?} must be finite and nonnegative; use None to disable clipping"
                        ),
                    )?;
                }
                let qh = attention.query_heads;
                let kh = attention.kv_heads;
                require(
                    "attention heads",
                    qh > 0 && kh > 0 && qh % kh == 0,
                    "query/KV heads must be positive and integrally grouped",
                )?;
                let projection =
                    source_projection_with(&def.tensors, &w.qkv, &mut used, &mut bind_projection)?;
                let [q, k, v] = projection.output_widths();
                let qi = projection.input_width();
                require(
                    "query/key/value",
                    qi == def.hidden && q % qh == 0 && k % kh == 0 && v % kh == 0,
                    "projection inputs or output/head grouping disagree",
                )?;
                let width = q / qh;
                let value_width = v / kh;
                let q_val = qh * value_width;
                require(
                    "head width",
                    width > 0 && k / kh == width && value_width > 0,
                    "complete Q/K head widths must match and Q/K/V head widths must be positive",
                )?;
                if let QueryKeyNorm::PerHeadRms {
                    query,
                    key,
                    epsilon,
                }
                | QueryKeyNorm::PerHeadOffsetRms {
                    query,
                    key,
                    epsilon,
                    ..
                } = &w.query_key_norm
                {
                    require(
                        "query/key norm epsilon",
                        epsilon.is_finite() && *epsilon > 0.,
                        "per-head RMS epsilon must be finite and positive",
                    )?;
                    if let QueryKeyNorm::PerHeadOffsetRms { offset, .. } = &w.query_key_norm {
                        require(
                            "query/key RMS scale offset",
                            offset.is_finite(),
                            "per-head RMS offset must be finite",
                        )?;
                    }
                    for role in [query, key] {
                        require(
                            role,
                            shape(&def.tensors, role)? == [width],
                            "per-head query/key RMS scale must have exactly one value per head feature",
                        )?;
                        used.insert(role.clone());
                    }
                }
                let single_head_layer_norm = single_head_layer_norms.remove(&ordinal);
                require(
                    "query/key LayerNorm",
                    single_head_layer_norm.is_none()
                        || matches!(&w.query_key_norm, QueryKeyNorm::None),
                    &format!(
                        "layer {ordinal}: declare either a single-side scale or paired query/key normalization, not both"
                    ),
                )?;
                if let Some((scales, epsilon)) =
                    per_head_layer_scales(&w.query_key_norm, single_head_layer_norm.as_ref())
                {
                    require(
                        "query/key LayerNorm epsilon",
                        epsilon.is_finite() && epsilon > 0.,
                        "centered per-head normalization requires finite positive epsilon",
                    )?;
                    for (role, heads) in scales.into_iter().zip([qh, kh]) {
                        let Some(role) = role else { continue };
                        require(
                            role,
                            shape(&def.tensors, role)? == [heads, width],
                            "original head-specific LayerNorm scale must be [actual heads,head width]",
                        )?;
                        used.insert(role.to_owned());
                    }
                }
                if let QueryKeyNorm::FullRms {
                    query,
                    key,
                    epsilon,
                } = &w.query_key_norm
                {
                    require(
                        "full query/key RMS epsilon",
                        epsilon.is_finite() && *epsilon > 0.,
                        "full-width RMS normalization requires finite positive source epsilon",
                    )?;
                    for (role, extent) in [(query, q), (key, k)] {
                        require(
                            role,
                            shape(&def.tensors, role)? == [extent],
                            "full query/key RMS scales must match the entire actual projection width before head reshape",
                        )?;
                        used.insert(role.clone());
                    }
                }
                let ext = attention_extensions.remove(&ordinal).unwrap_or_default();
                let rotary_width = match (&def.position, ext.rotary) {
                    (_, LayerRotary::None) => None,
                    (PositionEncoding::Rotary { .. }, _) => {
                        if let LayerRotary::Custom { base, scale, .. } = ext.rotary {
                            require(
                                "custom layer rotary",
                                base.is_finite() && base > 0. && scale.is_finite() && scale > 0.,
                                "custom per-layer rotary requires finite positive base and scale",
                            )?;
                        }
                        let prefix = attention.rotary_width.unwrap_or(width);
                        require(
                            "rotary width",
                            prefix > 0 && prefix <= width && prefix.is_multiple_of(2),
                            "rotary prefix must be positive, even and no wider than the actual head",
                        )?;
                        Some(prefix)
                    }
                    (PositionEncoding::None, _) => {
                        require(
                            "position encoding",
                            attention.rotary_width.is_none(),
                            &format!(
                                "layer {ordinal}: no positional transform cannot consume rotary width {:?}; remove the incompatible rotary fact",
                                attention.rotary_width
                            ),
                        )?;
                        None
                    }
                    (PositionEncoding::LearnedAbsolute { .. }, _) => {
                        require(
                            "learned position policy",
                            attention.rotary_width.is_none(),
                            "learned absolute positions cannot declare a rotary prefix; remove the incompatible rotary fact",
                        )?;
                        None
                    }
                };
                if let Some(sinks) = &ext.sinks {
                    require(
                        sinks,
                        shape(&def.tensors, sinks)? == [qh],
                        "attention sinks must have one scalar logit per query head",
                    )?;
                    used.insert(sinks.clone());
                }
                if let Some(gate) = &ext.attn_gate {
                    let gate = bind_projection(gate, &mut used)?;
                    let (go, gi) = (gate.output_width(), gate.input_width());
                    require(
                        "attention gate",
                        gi == def.hidden && (go == q_val || go == qh),
                        "attention output gate must project residual hidden width to attention value width or query head count",
                    )?;
                }
                if let Some(sub_norm) = &ext.attention_sub_norm {
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        sub_norm,
                        q_val,
                        &mut used,
                    )?;
                }
                if let Some(v_scale) = ext.attention_value_scale {
                    require(
                        "attention value scale",
                        v_scale.is_finite(),
                        "attention value scale must be finite",
                    )?;
                }
                if let Some(loop_norm) = &ext.loop_post_norm {
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        loop_norm,
                        def.hidden,
                        &mut used,
                    )?;
                }
                if let Some(norm) = &ext.attention_residual_norm {
                    require(
                        "attention residual normalization",
                        layer.residual == ResidualKind::Sequential
                            && matches!(&finish, ResolvedFinish::FeedForward { .. })
                            && !ext.router_from_block_input,
                        "attention residual normalization requires the sequential attention/FFN path",
                    )?;
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        norm,
                        def.hidden,
                        &mut used,
                    )?;
                }
                if let Some((key, epsilon)) = &ext.weightless_q_weighted_k_rms {
                    require(
                        "query/key norm epsilon",
                        epsilon.is_finite() && *epsilon > 0.,
                        "per-head RMS epsilon must be finite and positive",
                    )?;
                    require(
                        key,
                        shape(&def.tensors, key)? == [width],
                        "per-head key RMS scale must have exactly one value per head feature",
                    )?;
                    used.insert(key.clone());
                }
                if let Some(post_qk) = &ext.post_rotary_qk_norm {
                    match post_qk {
                        QueryKeyNorm::PerHeadRms {
                            query,
                            key,
                            epsilon,
                        }
                        | QueryKeyNorm::PerHeadOffsetRms {
                            query,
                            key,
                            epsilon,
                            ..
                        } => {
                            require(
                                "post-rotary query/key norm epsilon",
                                epsilon.is_finite() && *epsilon > 0.,
                                "post-rotary per-head RMS epsilon must be finite and positive",
                            )?;
                            if let QueryKeyNorm::PerHeadOffsetRms { offset, .. } = post_qk {
                                require(
                                    "post-rotary query/key RMS scale offset",
                                    offset.is_finite(),
                                    "per-head RMS offset must be finite",
                                )?;
                            }
                            for role in [query, key] {
                                require(
                                    role,
                                    shape(&def.tensors, role)? == [width],
                                    "post-rotary per-head RMS scales must match head width",
                                )?;
                                used.insert(role.clone());
                            }
                        }
                        QueryKeyNorm::FullRms {
                            query,
                            key,
                            epsilon,
                        } => {
                            require(
                                "post-rotary full query/key RMS epsilon",
                                epsilon.is_finite() && *epsilon > 0.,
                                "post-rotary full-width RMS epsilon must be finite and positive",
                            )?;
                            for (role, extent) in [(query, q), (key, k)] {
                                require(
                                    role,
                                    shape(&def.tensors, role)? == [extent],
                                    "post-rotary full query/key RMS scales must match projection width",
                                )?;
                                used.insert(role.clone());
                            }
                        }
                        QueryKeyNorm::PerHeadLayer { .. } | QueryKeyNorm::None => {}
                    }
                }
                if let Some(tuning) = ext.temp_tuning {
                    require(
                        "attention temperature tuning",
                        tuning.scale.is_finite()
                            && tuning.floor_scale.is_finite()
                            && tuning.floor_scale > 0.,
                        "attention temperature tuning requires finite scale and positive floor_scale",
                    )?;
                }
                require(
                    "declared head width",
                    attention.declared_key_width.is_none_or(|n| n == width)
                        && attention
                            .declared_value_width
                            .is_none_or(|n| n == value_width),
                    "declared head geometry differs from source projections",
                )?;
                let output = bind_projection(&attention.output, &mut used)?;
                let (o, oi) = (output.output_width(), output.input_width());
                require(
                    "attention output",
                    o == def.hidden && oi == q_val,
                    "attention projection does not match concatenated value heads/residual width",
                )?;

                require(
                    "residual normalization",
                    match layer.residual {
                        ResidualKind::Sequential => true,
                        ResidualKind::ParallelSharedNorm => {
                            w.norm.is_some()
                                && matches!(&finish, ResolvedFinish::FeedForward { norm: None, .. })
                        }
                        ResidualKind::ParallelDualNorm => {
                            w.norm.is_some()
                                && matches!(
                                    &finish,
                                    ResolvedFinish::FeedForward { norm: Some(_), .. }
                                )
                        }
                    },
                    &format!(
                        "layer {ordinal}: actual {:?} requires its declared complete causal/FFN normalization sources",
                        layer.residual
                    ),
                )?;
                for slot in [&w.norm, &w.post_norm].into_iter().flatten() {
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        slot,
                        def.hidden,
                        &mut used,
                    )?;
                }
                let (window, slopes) = match &attention.mask {
                    CausalMaskPolicy::AppendOrder { window } => (*window, None),
                    CausalMaskPolicy::AppendLinearBias { slopes } => (None, Some(slopes)),
                    CausalMaskPolicy::PositionOrder { window, slopes } => {
                        (*window, slopes.as_ref())
                    }
                    CausalMaskPolicy::PrefixWindow { prefix, window } => {
                        nn::PrefixWindowMask::new(*prefix, *window)?;
                        (Some(*window), None)
                    }
                    CausalMaskPolicy::Chunked { chunk_size } => {
                        ChunkedAttentionMask::new(*chunk_size)?;
                        (Some(*chunk_size), None)
                    }
                };
                require(
                    "local attention window",
                    window.is_none_or(|n| n > 0 && i64::try_from(n).is_ok()),
                    &format!(
                        "layer {ordinal}: window {window:?} must be absent or positive and fit int64"
                    ),
                )?;
                if let Some(slopes) = slopes {
                    require(
                        "position bias head slopes",
                        slopes.len() == qh,
                        &format!(
                            "layer {ordinal}: {} slopes differ from actual {qh} query heads",
                            slopes.len()
                        ),
                    )?;
                    if let Some((index, value)) =
                        slopes.iter().enumerate().find(|(_, v)| !v.is_finite())
                    {
                        return Err(invalid(
                            "position bias head slopes",
                            format!(
                                "layer {ordinal}: slope {index} of {} is {value}; supply finite actual coefficients",
                                slopes.len()
                            ),
                        ));
                    }
                }
                let use_factors = !matches!(
                    ext.rotary,
                    LayerRotary::None
                        | LayerRotary::Custom {
                            use_model_factors: false,
                            ..
                        }
                );
                if use_factors
                    && let (PositionEncoding::Rotary { factors, .. }, Some(rotary_width)) =
                        (&def.position, rotary_width)
                {
                    for factor in factors.source_keys() {
                        require(
                            factor,
                            shape(&def.tensors, factor)? == [rotary_width / 2],
                            "rotary factors must have one value per consuming pair",
                        )?;
                        used.insert(factor.into());
                    }
                }

                ResolvedAttention::Causal(Box::new(ResolvedCausalAttention {
                    definition: *attention,
                    single_head_layer_norm,
                    extensions: ext,
                    projection,
                    rotary_width,
                    head_width: width,
                    value_width,
                }))
            }
            AttentionDefinition::Projection {
                norm,
                projection,
                post_norm,
            } => {
                require(
                    "projection residual",
                    layer.residual == ResidualKind::Sequential,
                    &format!(
                        "layer {ordinal}: Projection requires Sequential, actual {:?}",
                        layer.residual
                    ),
                )?;
                let module = bind_projection(&projection, &mut used)?;
                let (rows, columns) = (module.output_width(), module.input_width());
                require(
                    &projection.weight,
                    rows == def.hidden && columns == def.hidden,
                    &format!(
                        "layer {ordinal}: actual projection [{rows},{columns}] must map hidden width {} to itself",
                        def.hidden
                    ),
                )?;
                for slot in [&norm, &post_norm].into_iter().flatten() {
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        slot,
                        def.hidden,
                        &mut used,
                    )?;
                }
                ResolvedAttention::Projection {
                    norm,
                    projection,
                    post_norm,
                }
            }
            AttentionDefinition::Absent => {
                require(
                    "absent attention residual",
                    layer.residual == ResidualKind::Sequential,
                    &format!(
                        "layer {ordinal}: Absent attention requires Sequential, actual {:?}",
                        layer.residual
                    ),
                )?;
                ResolvedAttention::Absent
            }
        };
        layers.push(DenseLayer {
            residual: layer.residual,
            attention,
            finish,
        });
    }
    if let Some((&layer, _)) = single_head_layer_norms.first_key_value() {
        return Err(invalid(
            "query/key LayerNorm",
            format!(
                "layer {layer} has a single-side scale but is not a declared causal layer; attach it only to its original causal projection"
            ),
        ));
    }
    if let Some((&layer, _)) = attention_extensions.first_key_value() {
        return Err(invalid(
            "attention extensions",
            format!("layer {layer} has attention extensions but is not a declared causal layer"),
        ));
    }
    if let PositionEncoding::LearnedAbsolute {
        embedding,
        index_offset,
    } = &def.position
    {
        let rows = def.max_sequence_length.checked_add(*index_offset).ok_or_else(|| {
            invalid(embedding, "learned position context plus index offset overflows; restore the original table geometry")
        })?;
        require(
            embedding,
            shape(&def.tensors, embedding)? == [rows, def.hidden],
            "learned position table must preserve the full original [source_context + index_offset, hidden] geometry; do not drop reserved rows or truncate to the task context cap",
        )?;
        used.insert(embedding.clone());
    }
    for key in def.tensors.keys() {
        require(
            key,
            used.contains(key),
            "initializer has no semantic role in the selected dense topology",
        )?;
    }
    if let Some(key) = input_major_projections.difference(&used_input_major).next() {
        return Err(invalid(
            key,
            "input-major orientation does not name a dense projection role; declare it on an original rank-two linear weight",
        ));
    }
    Ok(ResolvedDenseModel {
        normalization: def.normalization,
        embedding_norm: model_extensions.embedding_norm,
        embedding_projections: model_extensions.embedding_projections,
        post_norm_epsilon,
        embedding_gain: def.embedding_gain,
        embedding_gain_rounding,
        residual_gain: def.residual_gain,
        logits_gain: def.logits_gain,
        max_sequence_length: def.max_sequence_length,
        input_vocab,
        output_vocab,
        layers,
        epsilon: def.epsilon,
        position: def.position,
        attention_scale: def.attention_scale,
        attention_softcap: def.attention_softcap,
        final_softcap: def.final_softcap,
        weights: def.weights,
        tensors: def.tensors,
        input_major_projections,
    })
}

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
#[derive(Clone)]
pub struct Rotary {
    frequencies: TensorData,
    factors: Option<Parameter>,
    cos_sin_scale: f32,
    scale: f32,
    width: i64,
    layout: RotaryLayout,
    sections: Option<RotarySections>,
}

#[derive(Clone, Copy)]
enum RotarySections {
    Contiguous([usize; 3]),
    Interleaved([usize; 3]),
}
fn fits_interleaved_lanes(sections: [usize; 3], half: usize) -> bool {
    sections[1] <= half.saturating_add(1) / 3 && sections[2] <= half / 3
}
impl Rotary {
    /// Shared stride-three multimodal coordinates for non-cached attention.
    pub(crate) fn interleaved(width: usize, base: f64, sections: [usize; 3]) -> Result<Self> {
        let half = width / 2;
        if sections.into_iter().try_fold(0usize, usize::checked_add) != Some(half)
            || !fits_interleaved_lanes(sections, half)
        {
            return Err(invalid(
                "interleaved rotary sections",
                "expected frequency pairs fitting the temporal, height and width lanes",
            ));
        }
        let mut rotary = Self::new(width, base, 1., RotaryLayout::SplitHalves, None, 1.)?;
        rotary.sections = Some(RotarySections::Interleaved(sections));
        Ok(rotary)
    }
    pub fn new(
        width: usize,
        base: f64,
        scale: f32,
        layout: RotaryLayout,
        factors: Option<Parameter>,
        cos_sin_scale: f32,
    ) -> Result<Self> {
        Self::with_frequency_map(width, base, scale, layout, factors, cos_sin_scale, |_, f| f)
    }

    pub(crate) fn new_wavelength_ramp(
        width: usize,
        base: f64,
        scale: f32,
        layout: RotaryLayout,
        ramp: WavelengthRamp,
        cos_sin_scale: f32,
    ) -> Result<Self> {
        Self::with_frequency_map(width, base, scale, layout, None, cos_sin_scale, |_, f| {
            ramp.apply(f)
        })
    }

    /// Rotate the first fraction of split-half frequency pairs using the full
    /// head width for frequency progression; the remaining pairs do not rotate.
    pub fn new_proportional(width: usize, base: f64, factor: f32, fraction: f64) -> Result<Self> {
        if !fraction.is_finite()
            || !(0. ..=1.).contains(&fraction)
            || !factor.is_finite()
            || factor <= 0.
        {
            return Err(invalid(
                "proportional rotary geometry",
                format!(
                    "fraction {fraction} must be in [0, 1] and factor {factor} must be finite and positive"
                ),
            ));
        }
        let active = (width as f64 * fraction) as usize / 2;
        Self::with_frequency_map(
            width,
            base,
            1.,
            RotaryLayout::SplitHalves,
            None,
            1.,
            |i, freq| {
                if i < active {
                    freq / f64::from(factor)
                } else {
                    0.
                }
            },
        )
    }

    fn with_frequency_map(
        width: usize,
        base: f64,
        scale: f32,
        layout: RotaryLayout,
        factors: Option<Parameter>,
        cos_sin_scale: f32,
        map: impl Fn(usize, f64) -> f64,
    ) -> Result<Self> {
        if !(width > 0
            && width.is_multiple_of(2)
            && i64::try_from(width).is_ok()
            && base.is_finite()
            && base > 0.
            && scale.is_finite()
            && scale > 0.
            && cos_sin_scale.is_finite()
            && cos_sin_scale > 0.)
        {
            return Err(invalid(
                "rotary geometry",
                format!(
                    "width {width}, base {base:?}, frequency scale {scale:?}, cos/sin amplitude {cos_sin_scale:?}: require a positive even int64 width and finite positive base/scale/amplitude"
                ),
            ));
        }
        if let Some(p) = &factors {
            p.validate_geometry()?;
            require(
                "rotary factors",
                p.binding().logical_shape == [width / 2],
                "original rotary factor count must match the consuming prefix",
            )?;
        }
        let mut frequencies = Vec::new();
        frequencies
            .try_reserve_exact((width / 2).checked_mul(4).ok_or_else(|| {
                invalid(
                    "rotary constants",
                    "frequency byte extent overflows the platform",
                )
            })?)
            .map_err(|e| {
                invalid(
                    "rotary constants",
                    format!("allocate bounded numeric scratch: {e}"),
                )
            })?;
        frequencies.extend(
            (0..width / 2).flat_map(|f| {
                (map(f, base.powf(-2. * f as f64 / width as f64)) as f32).to_le_bytes()
            }),
        );
        Ok(Self {
            frequencies: TensorData::from_raw(DataType::Float32, vec![width / 2], frequencies),
            factors,
            cos_sin_scale,
            scale,
            width: width as i64,
            layout,
            sections: None,
        })
    }
    pub(crate) fn new_yarn(
        width: usize,
        base: f64,
        factor: f32,
        yarn: (usize, f32, f32, f32),
        layout: RotaryLayout,
    ) -> Result<Self> {
        Self::new_yarn_with_range(
            width,
            base,
            factor,
            yarn,
            layout,
            YarnCorrectionRange::FrequencyBands,
        )
    }

    fn new_yarn_with_range(
        width: usize,
        base: f64,
        factor: f32,
        yarn: (usize, f32, f32, f32),
        layout: RotaryLayout,
        correction_range: YarnCorrectionRange,
    ) -> Result<Self> {
        let (orig_ctx, beta_fast, beta_slow, cos_sin_scale) = yarn;
        if !(width > 0
            && width.is_multiple_of(2)
            && i64::try_from(width).is_ok()
            && base.is_finite()
            && base > 1.
            && factor.is_finite()
            && factor > 0.
            && orig_ctx > 0
            && beta_fast.is_finite()
            && beta_slow.is_finite()
            && cos_sin_scale.is_finite()
            && cos_sin_scale > 0.)
        {
            return Err(invalid(
                "rotary yarn geometry",
                format!(
                    "width {width}, base {base:?}, factor {factor:?}, orig_ctx {orig_ctx}, beta_fast {beta_fast:?}, beta_slow {beta_slow:?}, cos_sin_scale {cos_sin_scale:?}"
                ),
            ));
        }
        let half = width / 2;
        let corr_dim = |n_rot: f64| -> f64 {
            (width as f64) * ((orig_ctx as f64) / (n_rot * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corr_dim(f64::from(beta_fast)).floor().max(0.0);
        let upper = match correction_range {
            YarnCorrectionRange::FrequencyBands => half - 1,
            YarnCorrectionRange::RotaryFeatures => width - 1,
        };
        let high = corr_dim(f64::from(beta_slow)).ceil().min(upper as f64);
        let denom = if (high - low).abs() < 0.001 {
            0.001
        } else {
            high - low
        };
        let mut frequencies = Vec::with_capacity(half * 4);
        let factor_f64 = f64::from(factor);
        for i in 0..half {
            let freq_base = base.powf(-2.0 * (i as f64) / (width as f64));
            let ramp = (((i as f64) - low) / denom).clamp(0.0, 1.0);
            let freq = (freq_base / factor_f64) * ramp + freq_base * (1.0 - ramp);
            frequencies.extend_from_slice(&(freq as f32).to_le_bytes());
        }
        Ok(Self {
            frequencies: TensorData::from_raw(DataType::Float32, vec![half], frequencies),
            factors: None,
            cos_sin_scale,
            // Factor is already baked into the per-dimension YaRN frequencies.
            scale: 1.0,
            width: width as i64,
            layout,
            sections: None,
        })
    }
    /// Rotate a query and key with the same positions and frequency policy.
    /// Each operand supplies its own head count. Positions are explicit graph
    /// values, independent of cache length and state ownership.
    pub fn rotate_pair(
        &self,
        op: &mut OpBuilder<'_>,
        positions: &Value,
        (query, query_heads): (&Value, usize),
        (key, key_heads): (&Value, usize),
    ) -> Result<(Value, Value)> {
        for heads in [query_heads, key_heads] {
            if heads == 0 || i64::try_from(heads).is_err() {
                return Err(invalid(
                    "rotary head count",
                    format!("received {heads}, supply a positive Int64 count for each operand"),
                ));
            }
        }
        let (cos, sin) = self.phases(op, positions)?;
        Ok((
            self.rotate(op, query, &cos, &sin, query_heads)?,
            self.rotate(op, key, &cos, &sin, key_heads)?,
        ))
    }

    pub(crate) fn phases(
        &self,
        op: &mut OpBuilder<'_>,
        positions: &Value,
    ) -> Result<(Value, Value)> {
        let mut key = Vec::with_capacity(64 + self.frequencies.data.len());
        key.extend_from_slice(b"rotary_phases\0");
        key.extend_from_slice(&self.scale.to_bits().to_le_bytes());
        key.extend_from_slice(&self.cos_sin_scale.to_bits().to_le_bytes());
        key.extend_from_slice(&(self.frequencies.data.len() as u64).to_le_bytes());
        key.extend_from_slice(&self.frequencies.data);
        if let Some(factors) = &self.factors {
            let b = factors.binding();
            key.push(1);
            key.extend_from_slice(&(b.name.len() as u64).to_le_bytes());
            key.extend_from_slice(b.name.as_bytes());
            key.extend_from_slice(&(b.storage_dtype as u32).to_le_bytes());
            key.extend_from_slice(&(b.storage_shape.len() as u64).to_le_bytes());
            for &dim in &b.storage_shape {
                key.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            key.extend_from_slice(&(b.logical_shape.len() as u64).to_le_bytes());
            for &dim in &b.logical_shape {
                key.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            match &b.packed_format {
                Some(fmt) => {
                    key.push(1);
                    key.extend_from_slice(&(fmt.len() as u64).to_le_bytes());
                    key.extend_from_slice(fmt.as_bytes());
                }
                None => key.push(0),
            }
        } else {
            key.push(0);
        }
        if let Some(sections) = self.sections {
            let (tag, sections) = match sections {
                RotarySections::Contiguous(sections) => (1, sections),
                RotarySections::Interleaved(sections) => (2, sections),
            };
            key.push(tag);
            for section in sections {
                key.extend_from_slice(&section.to_le_bytes());
            }
        }

        op.memo_pair(positions, key, |op| {
            // Different frequency tables may share the same position column.
            let mut position_key = b"rotary_positions".to_vec();
            position_key.extend_from_slice(&self.scale.to_bits().to_le_bytes());
            let interleaved = matches!(self.sections, Some(RotarySections::Interleaved(_)));
            position_key.push(u8::from(interleaved));
            let (scaled, column) = op.memo_pair(positions, position_key, |op| {
                let positions = op.float_positions(positions)?;
                let scaled = if self.scale == 1.0 {
                    positions
                } else {
                    op.onnx(
                        "Div",
                        &[Input::Value(&positions), Input::F32(self.scale)],
                        &[],
                    )?
                };
                let column = if interleaved {
                    scaled.clone()
                } else {
                    op.onnx("Unsqueeze", &[(&scaled).into(), Input::Ints(&[-1])], &[])?
                };
                Ok((scaled, column))
            })?;
            let frequencies = |op: &mut OpBuilder<'_>| {
                let base = op.constant(&self.frequencies)?;
                match &self.factors {
                    Some(factors) => {
                        let factors = nn::read_parameter(op, factors, DataType::Float32)?;
                        // Different position blocks can use the same scaled frequencies.
                        let mut key = b"rotary.factored_frequencies".to_vec();
                        key.extend_from_slice(&self.frequencies.data);
                        op.memo_value(&factors, key, |op| op.div(&base, &factors))
                    }
                    None => Ok(base),
                }
            };
            let angles = if let Some(RotarySections::Interleaved([_, h, w])) = self.sections {
                let axes = (0..self.width as usize / 2)
                    .map(|lane| match lane % 3 {
                        1 if lane / 3 < h => 1,
                        2 if lane / 3 < w => 2,
                        _ => 0,
                    })
                    .collect::<Vec<i64>>();
                let by_lane = op.onnx(
                    "Gather",
                    &[(&scaled).into(), Input::Ints(&axes)],
                    &[("axis", Attribute::Int(0))],
                )?;
                let by_lane = op.transpose(&by_lane, &[1, 2, 0])?;
                let frequencies = frequencies(op)?;
                op.mul(&by_lane, &frequencies)?
            } else {
                if let Some(RotarySections::Contiguous(sections)) = self.sections {
                    let factored = self.factors.as_ref().map(|_| frequencies(op)).transpose()?;
                    let mut start = 0;
                    let mut bands = Vec::new();
                    for (axis, pairs) in sections.into_iter().enumerate() {
                        if pairs == 0 {
                            continue;
                        }
                        let position = op.onnx(
                            "Gather",
                            &[(&column).into(), Input::I64(axis as i64)],
                            &[("axis", Attribute::Int(0))],
                        )?;
                        let end = start + pairs;
                        let frequency = if let Some(factored) = &factored {
                            op.onnx(
                                "Slice",
                                &[
                                    factored.into(),
                                    Input::Ints(&[start as i64]),
                                    Input::Ints(&[end as i64]),
                                ],
                                &[],
                            )?
                        } else {
                            // The bands are known at graph construction, so their geometry
                            // need not be recovered from Device Slice operands at runtime.
                            let data = &self.frequencies.data
                                [start * size_of::<f32>()..end * size_of::<f32>()];
                            op.constant(&TensorData::from_raw(
                                DataType::Float32,
                                vec![pairs],
                                data.to_vec(),
                            ))?
                        };
                        bands.push(op.mul(&position, &frequency)?);
                        start = end;
                    }
                    let inputs = bands.iter().map(Input::Value).collect::<Vec<_>>();
                    op.onnx("Concat", &inputs, &[("axis", Attribute::Int(-1))])?
                } else {
                    let frequencies = frequencies(op)?;
                    op.mul(&column, &frequencies)?
                }
            };
            let mut cos = op.unary("Cos", &angles)?;
            let mut sin = op.unary("Sin", &angles)?;
            if self.cos_sin_scale != 1. {
                cos = op.onnx(
                    "Mul",
                    &[Input::Value(&cos), Input::F32(self.cos_sin_scale)],
                    &[],
                )?;
                sin = op.onnx(
                    "Mul",
                    &[Input::Value(&sin), Input::F32(self.cos_sin_scale)],
                    &[],
                )?;
            }
            Ok((cos, sin))
        })
    }
    pub(crate) fn rotate(
        &self,
        op: &mut OpBuilder<'_>,
        value: &Value,
        cos: &Value,
        sin: &Value,
        heads: usize,
    ) -> Result<Value> {
        Self::apply_phases(op, value, cos, sin, heads, self.width, self.layout)
    }

    pub(crate) fn apply_phases(
        op: &mut OpBuilder<'_>,
        value: &Value,
        cos: &Value,
        sin: &Value,
        heads: usize,
        width: i64,
        layout: RotaryLayout,
    ) -> Result<Value> {
        op.onnx(
            "RotaryEmbedding",
            &[Input::Value(value), Input::Value(cos), Input::Value(sin)],
            &[
                ("num_heads", Attribute::Int(heads as i64)),
                ("rotary_embedding_dim", Attribute::Int(width)),
                ("interleaved", Attribute::Int(layout.interleaved())),
            ],
        )
    }
}
/// Explicit geometry, storage and attention semantics for the shared operation.
#[derive(Clone, Copy)]
pub(crate) struct CausalAttentionOptions<'a> {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub scale: Option<f32>,
    pub softcap: Option<f32>,
    pub sinks: Option<&'a Parameter>,
    pub mask: CausalAttentionMask<'a>,
}
#[derive(Clone, Copy)]
pub(crate) enum CausalAttentionMask<'a> {
    AppendOrder {
        mask: Option<&'a Value>,
        window: Option<&'a SlidingWindowMask>,
    },
    AppendLinearBias(&'a nn::LinearDistanceBias, Option<&'a Value>),
    PositionOrder {
        keep: Option<&'a Value>,
        window: Option<&'a SlidingWindowMask>,
        mask: &'a nn::PositionCausalMask,
        positions: &'a Value,
        history: &'a Value,
    },
    PrefixWindow {
        keep: Option<&'a Value>,
        mask: &'a nn::PrefixWindowMask,
        positions: &'a Value,
        history: &'a Value,
    },
    Chunked {
        mask: &'a ChunkedAttentionMask,
        keep: Option<&'a Value>,
    },
}
// Only append-indexed rules need to ask how to obtain the key extent.
enum MaskSource<'a> {
    Past(&'a KvCache),
    Appended(&'a KvState),
}
impl<'a> CausalAttentionMask<'a> {
    fn lower(
        self,
        op: &mut OpBuilder<'_>,
        query: &Value,
        source: MaskSource<'_>,
    ) -> Result<(Option<Value>, Option<&'a SlidingWindowMask>, bool)> {
        Ok(match self {
            CausalAttentionMask::AppendOrder { mask, window } => (mask.cloned(), window, true),
            CausalAttentionMask::AppendLinearBias(bias, keep) => {
                let bias = match source {
                    MaskSource::Past(cache) => {
                        bias.for_appended_keys(op, query, &cache.operands()[0])?
                    }
                    MaskSource::Appended(next) => bias.for_history(op, next)?,
                };
                (
                    Some(nn::PositionMaskValue::restrict_bias(op, bias, keep)?),
                    None,
                    true,
                )
            }
            CausalAttentionMask::PositionOrder {
                keep,
                window,
                mask,
                positions,
                history,
            } => {
                let position = mask.forward(
                    op,
                    nn::PositionBiasInputs {
                        query_positions: positions.clone(),
                        key_positions: history.clone(),
                    },
                )?;
                let position = match keep {
                    Some(keep) => position.intersect(op, keep.clone())?,
                    None => position,
                };
                // Position order alone need not follow append order. The optional
                // local window also imposed append causality on the original mask.
                (Some(position.into_value()), window, window.is_some())
            }
            CausalAttentionMask::PrefixWindow {
                keep,
                mask,
                positions,
                history,
            } => {
                let local = mask.batched(
                    op,
                    nn::PositionBiasInputs {
                        query_positions: positions.clone(),
                        key_positions: history.clone(),
                    },
                )?;
                (
                    Some(nn::PositionMaskValue::restrict_visibility(op, local, keep)?),
                    None,
                    false,
                )
            }
            CausalAttentionMask::Chunked { mask, keep } => {
                let cache = match source {
                    MaskSource::Past(cache) => cache,
                    MaskSource::Appended(next) => {
                        return Ok((
                            Some(mask.same_chunk_for_history(op, query, next, keep)?),
                            None,
                            true,
                        ));
                    }
                };
                let same = mask.forward(
                    op,
                    WindowInputs {
                        query: query.clone(),
                        past_key: cache.operands()[0].clone(),
                    },
                )?;
                (
                    Some(nn::PositionMaskValue::restrict_visibility(op, same, keep)?),
                    None,
                    true,
                )
            }
        })
    }
}
/// Format-independent causal Attention and logical cache outputs.
pub(crate) fn causal_attention_with_state(
    op: &mut OpBuilder<'_>,
    query: Value,
    key: Value,
    value: Value,
    cache: &KvCache,
    options: CausalAttentionOptions<'_>,
) -> Result<(Value, KvCache)> {
    lower_causal_attention(
        op,
        query,
        key,
        value,
        cache,
        options,
        OpBuilder::kv_causal_attention,
    )
}

pub(crate) fn causal_attention_with_pending_state(
    op: &mut OpBuilder<'_>,
    query: Value,
    key: Value,
    value: Value,
    cache: &KvCache,
    options: CausalAttentionOptions<'_>,
) -> Result<(Value, crate::state::PendingCausalKv)> {
    lower_causal_attention(
        op,
        query,
        key,
        value,
        cache,
        options,
        OpBuilder::kv_causal_attention_pending,
    )
}

type CausalKvEmitter<'a, C> = fn(
    &mut OpBuilder<'a>,
    &KvCache,
    [&Value; 3],
    Option<&Value>,
    &[(&str, Attribute)],
    bool,
    Option<&SlidingWindowMask>,
) -> Result<(Value, C, Option<Value>)>;

fn lower_causal_attention<'a, C>(
    op: &mut OpBuilder<'a>,
    query: Value,
    key: Value,
    value: Value,
    cache: &KvCache,
    options: CausalAttentionOptions<'_>,
    emit: CausalKvEmitter<'a, C>,
) -> Result<(Value, C)> {
    let CausalAttentionOptions {
        query_heads,
        kv_heads,
        scale,
        softcap,
        sinks,
        mask,
    } = options;
    let (query, scale) = op.attention_scale(query, scale)?;
    let (mask, window, is_causal) = mask.lower(op, &query, MaskSource::Past(cache))?;
    let mut attributes = vec![
        ("is_causal", Attribute::Int(i64::from(is_causal))),
        ("q_num_heads", Attribute::Int(query_heads as i64)),
        ("kv_num_heads", Attribute::Int(kv_heads as i64)),
    ];
    if let Some(window) = window {
        attributes.push(("left_window_size", Attribute::Int(window.left_extent())));
    }
    if let Some(scale) = scale {
        attributes.push(("scale", Attribute::Float(scale)));
    }
    if let Some(cap) = softcap {
        attributes.push(("softcap", Attribute::Float(cap)));
    }
    if sinks.is_some() {
        // qk_matmul_output_mode = 2 yields post-mask, post-softcap logits [B, H_q, T_q, T_kv]
        // so attention sinks apply the exact identity:
        //   O_sink = sigmoid(logsumexp(scores, -1) - sink_h) * O_no_sink
        attributes.push(("qk_matmul_output_mode", Attribute::Int(2)));
    }
    let qkv = [&query, &key, &value];
    let (mut context, cache, scores) = emit(
        op,
        cache,
        qkv,
        mask.as_ref(),
        &attributes,
        sinks.is_some(),
        window,
    )?;
    if let Some(sinks) = sinks {
        let scores = scores.ok_or_else(|| {
            invalid(
                "attention",
                "canonical operator omitted qk scores for sinks",
            )
        })?;
        let gate = sink_gate(op, &scores, sinks, query_heads)?;
        let gate = op.transpose(&gate, &[0, 2, 1, 3])?;
        let ctx_4d = op.reshape_to(&context, &[0, 0, query_heads as i64, -1])?;
        let gated = op.mul(&ctx_4d, &gate)?;
        context = op.reshape_to(&gated, &[0, 0, -1])?;
    }

    Ok((context, cache))
}

/// A learned sink contributes to the normalizer but has zero value.
/// Share the gate between merged and head-major context layouts.
fn sink_gate(
    op: &mut OpBuilder<'_>,
    scores: &Value,
    sinks: &Parameter,
    query_heads: usize,
) -> Result<Value> {
    let lse = op.onnx(
        "ReduceLogSumExp",
        &[Input::Value(scores), Input::Ints(&[-1])],
        &[("keepdims", Attribute::Int(1))],
    )?;
    let sink_logits = nn::read_parameter(op, sinks, DataType::Float32)?;
    let sink_logits = op.reshape_to(&sink_logits, &[1, query_heads as i64, 1, 1])?;
    let diff = op.sub(&lse, &sink_logits)?;
    op.unary("Sigmoid", &diff)
}

fn apply_gain(op: &mut OpBuilder<'_>, value: Value, gain: f32) -> Result<Value> {
    if gain == 1. {
        Ok(value)
    } else {
        op.onnx("Mul", &[Input::Value(&value), Input::F32(gain)], &[])
    }
}
/// Borrowed execution policy for the one sequential residual/FFN envelope.
pub(crate) enum SequentialFinish<'a, N, F> {
    FeedForward {
        after_attention: Option<&'a N>,
        norm: Option<&'a N>,
        mlp: &'a F,
        post: Option<&'a N>,
    },
    PreserveInput,
}
pub(crate) fn sequential_finish<N, F>(
    op: &mut OpBuilder<'_>,
    residual: Value,
    branch: Option<Value>,
    finish: SequentialFinish<'_, N, F>,
    gain: f32,
) -> Result<Value>
where
    N: Module<Inputs = Value, Outputs = Value>,
    F: Module<Inputs = Value, Outputs = Value>,
{
    match finish {
        SequentialFinish::PreserveInput => Ok(residual),
        SequentialFinish::FeedForward {
            after_attention,
            norm,
            mlp,
            post,
        } => {
            let residual = match branch {
                Some(branch) => {
                    let branch = apply_gain(op, branch, gain)?;
                    op.add(&residual, &branch)?
                }
                None => residual,
            };
            let residual = match after_attention {
                Some(norm) => {
                    op.with_scope("attention_residual_norm", |op| norm.forward(op, residual))?
                }
                None => residual,
            };
            let unit = match norm {
                Some(norm) => op.with_scope("post_attention_layernorm", |op| {
                    norm.forward(op, residual.clone())
                })?,
                None => residual.clone(),
            };
            let branch = op.with_scope("mlp", |op| mlp.forward(op, unit))?;
            let branch = match post {
                Some(norm) => {
                    op.with_scope("post_feedforward_layernorm", |op| norm.forward(op, branch))?
                }
                None => branch,
            };
            let branch = apply_gain(op, branch, gain)?;
            op.add(&residual, &branch)
        }
    }
}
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
#[derive(Clone)]
struct CausalBlock {
    qkv_clip: Option<f32>,
    qkv_clip_after_qk_norm: bool,
    mask: ResolvedCausalMask,
    attention_norm: Option<NormalizationModule>,
    attention_sub_norm: Option<NormalizationModule>,
    attention_post_norm: Option<NormalizationModule>,
    attention_softcap: Option<f32>,
    qkv: Projection3,
    output: Linear,
    query_key_normalizer: Option<QueryKeyNormalizer>,
    post_rotary_qk_normalizer: Option<QueryKeyNormalizer>,
    rotary: Option<RotarySpec>,
    temp_tuning: Option<AttentionTempTuning>,
    post_rotary_qk_norm_epsilon: Option<f32>,
    sinks: Option<Parameter>,
    attn_gate: Option<Linear>,
    query_heads: usize,
    kv_heads: usize,
    width: usize,
    value_width: usize,
    attention_scale: Option<f32>,
    attention_value_scale: Option<f32>,
}
// Both representations share projections, rotary math, gating and the complete
// residual stack. Only this boundary can inspect a tensor pair or append a
// typed history. A block returns the same representation it consumed.
trait LayerHistory: Sized {
    fn attend(
        &self,
        layer: &CausalBlock,
        op: &mut OpBuilder<'_>,
        qkv: [Value; 3],
        input: &BlockInputs<Self>,
    ) -> Result<(Value, Self)>;
}

impl LayerHistory for KvCache {
    fn attend(
        &self,
        layer: &CausalBlock,
        op: &mut OpBuilder<'_>,
        [query, key, value]: [Value; 3],
        input: &BlockInputs<Self>,
    ) -> Result<(Value, Self)> {
        if let Some(positions) = input.fixed.as_ref() {
            let ResolvedCausalMask::AppendOrder { window } = &layer.mask else {
                return Err(invalid(
                    "fixed KV",
                    "use append-order visibility for contiguous writes",
                ));
            };
            super::fixed_attention::CausalReader {
                heads: layer.query_heads,
                kv_heads: layer.kv_heads,
                head_width: layer.width,
                value_width: layer.value_width,
                left: window.as_ref().map(SlidingWindowMask::left_extent),
                scale: layer.attention_scale,
                softcap: layer.attention_softcap,
            }
            .forward_state(
                op,
                crate::nn::ProjectionValues { query, key, value },
                positions,
                self,
                input.attention_mask.as_ref(),
            )
        } else {
            causal_attention_with_state(
                op,
                query,
                key,
                value,
                self,
                CausalAttentionOptions {
                    query_heads: layer.query_heads,
                    kv_heads: layer.kv_heads,
                    scale: layer.attention_scale,
                    softcap: layer.attention_softcap,
                    sinks: layer.sinks.as_ref(),
                    mask: layer.mask.bind(input)?,
                },
            )
        }
    }
}

impl LayerHistory for KvState {
    fn attend(
        &self,
        layer: &CausalBlock,
        op: &mut OpBuilder<'_>,
        [query, key, value]: [Value; 3],
        input: &BlockInputs<Self>,
    ) -> Result<(Value, Self)> {
        let extent = |n| {
            i64::try_from(n).map_err(|_| invalid("head geometry", "reshape extents must fit INT64"))
        };
        let (query, scale) = op.attention_scale(query, layer.attention_scale)?;
        let mut split = |x: &Value, heads, width| {
            let x = op.reshape_to(x, &[0, 0, extent(heads)?, extent(width)?])?;
            op.transpose(&x, &[0, 2, 1, 3])
        };
        let q = split(&query, layer.query_heads, layer.width)?;
        let k = split(&key, layer.kv_heads, layer.width)?;
        let v = split(&value, layer.kv_heads, layer.value_width)?;
        let next = self.append(op, &k, &v)?;
        let (score, window, causal) =
            layer
                .mask
                .bind(input)?
                .lower(op, &q, MaskSource::Appended(&next))?;
        let options = nxrt_ir::state::KvAttentionOptions {
            visibility: nxrt_ir::state::KvVisibility {
                causal,
                left: window.map(SlidingWindowMask::left_extent),
                right: None,
            },
            scale,
            softcap: layer.attention_softcap,
        };
        let mask = score.as_ref();
        let read = if let Some(sinks) = &layer.sinks {
            let [context, scores] = next.attention_with_scores(
                op,
                &q,
                options,
                mask,
                nxrt_ir::state::KvScoreMode::Masked,
            )?;
            let gate = sink_gate(op, &scores, sinks, layer.query_heads)?;
            op.mul(&context, &gate)?
        } else {
            next.attention_with_options(op, &q, options, mask)?
        };
        let read = op.transpose(&read, &[0, 2, 1, 3])?;
        let width = layer
            .query_heads
            .checked_mul(layer.value_width)
            .ok_or_else(|| invalid("head geometry", "merged attention width overflows usize"))?;
        Ok((op.reshape_to(&read, &[0, 0, extent(width)?])?, next))
    }
}
impl CausalBlock {
    fn forward<C: LayerHistory>(
        &self,
        op: &mut OpBuilder<'_>,
        input: BlockInputs<C>,
        rotary: Option<&Rotary>,
        need_branch: bool,
    ) -> Result<(Option<Value>, Value, C)> {
        let normalized = match &self.attention_norm {
            Some(norm) => op.with_scope("input_layernorm", |op| {
                norm.forward(op, input.hidden.clone())
            })?,
            None => input.hidden.clone(),
        };
        let (projected, cache) = op.with_scope("self_attn", |op| {
            let projected =
                op.with_scope("qkv_proj", |op| self.qkv.forward(op, normalized.clone()))?;
            let (mut query, mut key, mut value) = (projected.query, projected.key, projected.value);
            let clip =
                |op: &mut OpBuilder<'_>, limit: f32, values: [&mut Value; 3]| -> Result<()> {
                    for tensor in values {
                        *tensor = op.onnx(
                            "Clip",
                            &[Input::Value(tensor), Input::F32(-limit), Input::F32(limit)],
                            &[],
                        )?;
                    }
                    Ok(())
                };
            if let Some(limit) = self.qkv_clip.filter(|_| !self.qkv_clip_after_qk_norm) {
                clip(op, limit, [&mut query, &mut key, &mut value])?;
            }
            if let Some(norm) = &self.query_key_normalizer {
                (query, key) = op.with_scope("qk_norm", |op| {
                    norm.forward(op, query, key, self.query_heads, self.kv_heads, self.width)
                })?;
            }
            if let Some(limit) = self.qkv_clip.filter(|_| self.qkv_clip_after_qk_norm) {
                clip(op, limit, [&mut query, &mut key, &mut value])?;
            }
            if let Some(rotary) = rotary {
                (query, key) = op.with_scope("rotary_emb", |op| {
                    rotary.rotate_pair(
                        op,
                        &input.positions,
                        (&query, self.query_heads),
                        (&key, self.kv_heads),
                    )
                })?;
            }
            if let Some(norm) = &self.post_rotary_qk_normalizer {
                (query, key) = op.with_scope("post_rotary_qk_norm", |op| {
                    norm.forward(op, query, key, self.query_heads, self.kv_heads, self.width)
                })?;
            }
            if let Some(eps) = self.post_rotary_qk_norm_epsilon {
                (query, key) = op.with_scope("post_rotary_qk_norm", |op| {
                    let rms_per_head =
                        |op: &mut OpBuilder<'_>, val: Value, heads: usize| -> Result<Value> {
                            let reshaped =
                                op.reshape_to(&val, &[0, 0, heads as i64, self.width as i64])?;
                            let normed = nn::unit_rms_norm(op, &reshaped, eps)?;
                            op.reshape_to(&normed, &[0, 0, -1])
                        };
                    let q = rms_per_head(op, query, self.query_heads)?;
                    let k = rms_per_head(op, key, self.kv_heads)?;
                    Ok((q, k))
                })?;
            }
            if let Some(tuning) = self.temp_tuning {
                query = op.with_scope("temp_tuning", |op| {
                    // Llama 4 temperature tuning:
                    //   scale(pos) = log(floor((pos + 1) / floor_scale) + 1) * attn_scale + 1
                    let mut key = b"llama4.temperature".to_vec();
                    key.extend_from_slice(&tuning.floor_scale.to_bits().to_le_bytes());
                    key.extend_from_slice(&tuning.scale.to_bits().to_le_bytes());
                    let factor = op.memo_value(&input.positions, key, |op| {
                        let pos_f32 = op.float_positions(&input.positions)?;
                        let pos_p1 =
                            op.onnx("Add", &[Input::Value(&pos_f32), Input::F32(1.)], &[])?;
                        let bucket = op.onnx(
                            "Div",
                            &[Input::Value(&pos_p1), Input::F32(tuning.floor_scale)],
                            &[],
                        )?;
                        let bucket = op.unary("Floor", &bucket)?;
                        let log_term = op.unary("Log1p", &bucket)?;
                        let scaled = op.onnx(
                            "Mul",
                            &[Input::Value(&log_term), Input::F32(tuning.scale)],
                            &[],
                        )?;
                        let factor =
                            op.onnx("Add", &[Input::Value(&scaled), Input::F32(1.)], &[])?;
                        let factor = op.onnx(
                            "Unsqueeze",
                            &[Input::Value(&factor), Input::Ints(&[-1])],
                            &[],
                        )?;
                        Ok(factor)
                    })?;
                    op.mul(&query, &factor)
                })?;
            }
            let cache = input.cache.as_ref().ok_or_else(|| {
                invalid(
                    "cache participant",
                    "causal stage requires its ordered history",
                )
            })?;
            let (mut context, cache) = cache.attend(self, op, [query, key, value], &input)?;
            let projected = if need_branch {
                if let Some(attn_gate) = &self.attn_gate {
                    let gate = op.with_scope("attn_gate", |op| {
                        let g = attn_gate.forward(op, normalized.clone())?;
                        op.unary("Sigmoid", &g)
                    })?;
                    if attn_gate.output_width() == self.query_heads && self.value_width > 1 {
                        let ctx_4d = op.reshape_to(
                            &context,
                            &[0, 0, self.query_heads as i64, self.value_width as i64],
                        )?;
                        let gate_4d = op.reshape_to(&gate, &[0, 0, self.query_heads as i64, 1])?;
                        let gated = op.mul(&ctx_4d, &gate_4d)?;
                        context = op.reshape_to(&gated, &[0, 0, -1])?;
                    } else {
                        context = op.mul(&context, &gate)?;
                    }
                }
                if let Some(sub_norm) = &self.attention_sub_norm {
                    context = op.with_scope("attn_sub_norm", |op| sub_norm.forward(op, context))?;
                }
                let mut projected =
                    op.with_scope("o_proj", |op| self.output.forward(op, context))?;
                if let Some(norm) = &self.attention_post_norm {
                    projected = op.with_scope("post_norm", |op| norm.forward(op, projected))?;
                }
                if let Some(v_scale) = self.attention_value_scale
                    && v_scale != 1.0
                {
                    projected =
                        op.onnx("Mul", &[Input::Value(&projected), Input::F32(v_scale)], &[])?;
                }
                Some(projected)
            } else {
                None
            };
            Ok((projected, cache))
        })?;

        Ok((projected, normalized, cache))
    }
}
#[derive(Clone)]
enum AttentionModule {
    Causal(Box<CausalBlock>),
    Projection {
        norm: Option<NormalizationModule>,
        projection: Linear,
        post_norm: Option<NormalizationModule>,
    },
    Absent,
}

/// Declare local-window caches as sliding-attention state so runtimes can bind
/// storage by attention role. Ports, their order and the graph are unchanged;
/// the groups roll back, snapshot and fork together.
fn declare_sliding_groups(decoder: &mut nxrt_metadata::DecoderAbi, module: &DenseDecoder) {
    let window = |layer: Option<usize>| match layer.and_then(|i| module.blocks.get(i)) {
        Some(DenseBlock {
            attention: AttentionModule::Causal(block),
            ..
        }) => match &block.mask {
            ResolvedCausalMask::AppendOrder {
                window: Some(window),
            } => std::num::NonZeroUsize::new(window.width()),
            _ => None,
        },
        _ => None,
    };
    let [group] = decoder.state_groups.as_slice() else {
        return;
    };
    if group.kind != nxrt_metadata::StateKind::FullAttention
        || !group.ports.iter().any(|port| window(port.layer).is_some())
    {
        return;
    }
    let mut base = decoder.state_groups.pop().expect("one state group");
    let ports = std::mem::take(&mut base.ports);
    let mut groups = std::collections::BTreeMap::new();
    for port in ports {
        let width = window(port.layer);
        groups
            .entry(width)
            .or_insert_with(|| {
                let mut group = base.clone();
                if let Some(window_size) = width {
                    group.name = format!("{}.sliding_{window_size}", base.name);
                    group.kind = nxrt_metadata::StateKind::SlidingAttention;
                    group.retention = Some(nxrt_metadata::WindowRetention {
                        window_size,
                        sink_tokens: 0,
                    });
                }
                group
            })
            .ports
            .push(port);
    }
    let names: std::collections::BTreeSet<_> = groups.values().map(|g| g.name.clone()).collect();
    decoder.state_groups = groups
        .into_values()
        .map(|mut group| {
            group.recovery.coordinate_with = names
                .iter()
                .filter(|n| **n != group.name)
                .cloned()
                .collect();
            group
        })
        .collect();
}
#[derive(Clone)]
#[allow(
    clippy::large_enum_variant,
    reason = "Layer assembly normally uses the feed-forward variant. Keep its modules inline."
)]
enum FinishModule {
    FeedForward {
        norm: Option<NormalizationModule>,
        post_norm: Option<NormalizationModule>,
        mlp: FeedForwardModule,
    },
    PreserveInput,
}
impl FinishModule {
    fn borrowed<'a>(
        &'a self,
        after_attention: Option<&'a NormalizationModule>,
    ) -> SequentialFinish<'a, NormalizationModule, FeedForwardModule> {
        match self {
            Self::FeedForward {
                norm,
                post_norm,
                mlp,
            } => SequentialFinish::FeedForward {
                after_attention,
                norm: norm.as_ref(),
                post: post_norm.as_ref(),
                mlp,
            },
            Self::PreserveInput => SequentialFinish::PreserveInput,
        }
    }
}
#[derive(Clone)]
struct DenseBlock {
    residual_gain: f32,
    residual: ResidualKind,
    attention: AttentionModule,
    finish: FinishModule,
    loop_post_norm: Option<NormalizationModule>,
    attention_residual_norm: Option<NormalizationModule>,
    router_from_block_input: bool,
}
impl DenseBlock {
    fn forward<C: LayerHistory>(
        &self,
        op: &mut OpBuilder<'_>,
        input: BlockInputs<C>,
        rotary: Option<&Rotary>,
    ) -> Result<BlockOutputs<C>> {
        let original = input.hidden.clone();
        let need_branch = matches!(self.finish, FinishModule::FeedForward { .. });
        let (branch, normalized, cache) = match &self.attention {
            AttentionModule::Causal(causal) => {
                let (branch, normalized, cache) = causal.forward(op, input, rotary, need_branch)?;
                (branch, Some(normalized), Some(cache))
            }
            AttentionModule::Projection {
                norm,
                projection,
                post_norm,
            } => {
                if need_branch {
                    let normalized = match norm {
                        Some(norm) => norm.forward(op, input.hidden)?,
                        None => input.hidden,
                    };
                    let projected = projection.forward(op, normalized.clone())?;
                    let projected = match post_norm {
                        Some(norm) => norm.forward(op, projected)?,
                        None => projected,
                    };
                    (Some(projected), Some(normalized), None)
                } else {
                    (None, None, None)
                }
            }
            AttentionModule::Absent => (None, None, None),
        };
        let hidden = match self.residual {
            ResidualKind::Sequential => {
                if self.router_from_block_input
                    && let FinishModule::FeedForward {
                        norm,
                        post_norm,
                        mlp: FeedForwardModule::Routed(routed),
                    } = &self.finish
                {
                    let residual = match branch {
                        Some(branch) => {
                            let branch = apply_gain(op, branch, self.residual_gain)?;
                            op.add(&original, &branch)?
                        }
                        None => original.clone(),
                    };
                    let unit = match norm {
                        Some(norm) => op.with_scope("post_attention_layernorm", |op| {
                            norm.forward(op, residual.clone())
                        })?,
                        None => residual.clone(),
                    };
                    let ffn_branch = op.with_scope("mlp", |op| {
                        routed.forward_with_router_input(op, unit, original)
                    })?;
                    let ffn_branch = match post_norm {
                        Some(norm) => op.with_scope("post_feedforward_layernorm", |op| {
                            norm.forward(op, ffn_branch)
                        })?,
                        None => ffn_branch,
                    };
                    let ffn_branch = apply_gain(op, ffn_branch, self.residual_gain)?;
                    op.add(&residual, &ffn_branch)?
                } else {
                    sequential_finish(
                        op,
                        original,
                        branch,
                        self.finish.borrowed(self.attention_residual_norm.as_ref()),
                        self.residual_gain,
                    )?
                }
            }
            ResidualKind::ParallelSharedNorm | ResidualKind::ParallelDualNorm => {
                let FinishModule::FeedForward {
                    norm,
                    post_norm,
                    mlp,
                } = &self.finish
                else {
                    return Err(invalid(
                        "parallel finish",
                        "validated parallel block lost its actual FFN",
                    ));
                };
                let ffn_input = match self.residual {
                    ResidualKind::ParallelSharedNorm => normalized.ok_or_else(|| {
                        invalid(
                            "parallel source",
                            "validated shared attention normalization is absent",
                        )
                    })?,
                    ResidualKind::ParallelDualNorm => norm
                        .as_ref()
                        .ok_or_else(|| {
                            invalid(
                                "parallel source",
                                "validated independent FFN normalization is absent",
                            )
                        })?
                        .forward(op, original.clone())?,
                    ResidualKind::Sequential => {
                        return Err(invalid(
                            "parallel source",
                            "sequential block entered a parallel envelope",
                        ));
                    }
                };
                let ffn = mlp.forward(op, ffn_input)?;
                let ffn = match post_norm {
                    Some(norm) => norm.forward(op, ffn)?,
                    None => ffn,
                };
                let branch = branch.ok_or_else(|| {
                    invalid(
                        "parallel source",
                        "validated causal output branch is absent",
                    )
                })?;
                let branches = op.add(&branch, &ffn)?;
                op.add(&original, &branches)?
            }
        };
        let hidden = if let Some(loop_norm) = &self.loop_post_norm {
            op.with_scope("loop_norm", |op| loop_norm.forward(op, hidden))?
        } else {
            hidden
        };
        Ok(BlockOutputs { hidden, cache })
    }
}
/// Mathematical decoder over raw embedding values. Token lookup, public names
/// and representation selection belong to CausalLMTask.
#[derive(Clone)]
pub struct DenseDecoder {
    logits_gain: f32,
    pub input_embedding: Parameter,
    embedding_norm: Option<(EmbeddingNormSite, NormalizationModule)>,
    embedding_projections: Option<(Linear, Linear)>,
    learned_position: Option<nn::LearnedAbsolutePosition>,
    blocks: Vec<DenseBlock>,
    cache_layers: Vec<usize>,
    position_history: bool,
    rotary_sections: Option<RotarySections>,
    output_norm: NormalizationModule,
    output: Linear,
    final_softcap: Option<Softcap>,
    gain: f32,
    gain_rounding: Option<DataType>,
    input_vocab: usize,
    output_vocab: usize,
    max_sequence_length: usize,
    source_bindings: Vec<TensorBinding>,
}
#[derive(Clone, Copy)]
enum EmbeddingNormSite {
    BeforePosition,
    AfterPosition,
}

impl DenseDecoder {
    pub fn source_context(&self) -> usize {
        self.max_sequence_length
    }

    pub fn set_rotary_sections(&mut self, sections: [usize; 3]) -> Result<()> {
        self.set_rotary_axes(RotarySections::Contiguous(sections))
    }

    /// Recompose height and width as stride-three lanes over temporal
    /// coordinates. Causal layers without RoPE remain unrotated.
    pub fn set_interleaved_rotary_sections(&mut self, sections: [usize; 3]) -> Result<()> {
        self.set_rotary_axes(RotarySections::Interleaved(sections))
    }

    fn set_rotary_axes(&mut self, layout: RotarySections) -> Result<()> {
        require(
            "MRoPE position contract",
            self.learned_position.is_none() && !self.position_history && !self.blocks.is_empty(),
            "multi-axis coordinates need rotary-only inputs without one-dimensional history",
        )?;
        let (sections, interleaved) = match layout {
            RotarySections::Contiguous(sections) => (sections, false),
            RotarySections::Interleaved(sections) => (sections, true),
        };
        let pairs = sections.iter().try_fold(0usize, |n, &s| n.checked_add(s));
        let mut active = false;
        for (index, block) in self.blocks.iter().enumerate() {
            let AttentionModule::Causal(block) = &block.attention else {
                return Err(invalid(
                    "MRoPE position contract",
                    format!("layer {index} is not a causal KV owner"),
                ));
            };
            let Some(rotary) = &block.rotary else {
                if interleaved
                    && matches!(block.mask, ResolvedCausalMask::AppendOrder { .. })
                    && block.temp_tuning.is_none()
                {
                    continue;
                }
                return Err(invalid(
                    "MRoPE position contract",
                    format!("layer {index} has no rotary frequencies"),
                ));
            };
            active = true;
            require(
                "MRoPE position contract",
                matches!(block.mask, ResolvedCausalMask::AppendOrder { .. })
                    && block.temp_tuning.is_none()
                    && rotary.layout == RotaryLayout::SplitHalves,
                &format!(
                    "layer {index} requires split-half rotary with physical append-order attention and no scalar position tuning"
                ),
            )?;
            require(
                "rope.dimension_sections",
                pairs == Some(rotary.width / 2),
                &format!(
                    "sections {sections:?} must cover the {} frequency pairs in layer {index}; correct the exported sections or rotary width",
                    rotary.width / 2,
                ),
            )?;
            let half = rotary.width / 2;
            require(
                "rope.dimension_sections",
                !interleaved || fits_interleaved_lanes(sections, half),
                &format!(
                    "sections {sections:?} exceed stride-three lanes in layer {index}; correct the height and width section extents"
                ),
            )?;
        }
        require(
            "MRoPE position contract",
            active,
            "at least one causal layer must use rotary frequencies",
        )?;
        self.rotary_sections = Some(layout);
        Ok(())
    }
    /// Declared original factor roles; executable GGUF admission scans these
    /// against its canonical complete source group before graph publication.
    pub fn rotary_factor_bindings(&self) -> Vec<&TensorBinding> {
        let mut bindings = Vec::new();
        for block in &self.blocks {
            if let AttentionModule::Causal(causal) = &block.attention
                && let Some(rotary) = &causal.rotary
            {
                match &rotary.factors {
                    RotaryFactorParameters::None
                    | RotaryFactorParameters::Yarn { .. }
                    | RotaryFactorParameters::WavelengthRamp(_) => {}
                    RotaryFactorParameters::Static(source) => bindings.push(source.binding()),
                    RotaryFactorParameters::ContextSelected { short, long, .. } => {
                        bindings.push(short.binding());
                        bindings.push(long.binding());
                    }
                }
            }
        }
        bindings
    }

    pub fn new(c: ResolvedDenseModel, max_rotary_bytes: usize) -> Result<Self> {
        let bytes = c
            .layers
            .iter()
            .try_fold(0usize, |sum, layer| {
                let width = match &layer.attention {
                    ResolvedAttention::Causal(causal) => causal.rotary_width.unwrap_or(0),
                    _ => 0,
                };
                (width / 2).checked_mul(4).and_then(|n| sum.checked_add(n))
            })
            .ok_or_else(|| {
                invalid(
                    "rotary constants",
                    "numeric frequency scratch size overflows",
                )
            })?;
        require(
            "rotary constants",
            bytes <= max_rotary_bytes,
            "numeric frequency constants exceed the coarse construction byte limit",
        )?;
        let slot = |slot: &Option<NormalizationWeights>| {
            slot.as_ref()
                .map(|norm| normalization(&c, norm))
                .transpose()
        };
        let post_slot = |slot: &Option<NormalizationWeights>| {
            slot.as_ref()
                .map(|norm| normalization_with_epsilon(&c, norm, c.post_norm_epsilon))
                .transpose()
        };
        let mut blocks = Vec::new();
        let mut cache_layers = Vec::new();
        let mut position_history = false;
        for (ordinal, layer) in c.layers.iter().enumerate() {
            let attention = match &layer.attention {
                ResolvedAttention::Causal(causal) => {
                    let rotary = match (&c.position, causal.rotary_width, causal.extensions.rotary)
                    {
                        (_, None, LayerRotary::None) => None,
                        (
                            PositionEncoding::Rotary {
                                base,
                                scale,
                                layout,
                                factors,
                                cos_sin_scale,
                            },
                            Some(width),
                            layer_rotary,
                        ) => {
                            let (base, scale, use_factors) = match layer_rotary {
                                LayerRotary::Default => (*base, *scale, true),
                                LayerRotary::Custom {
                                    base,
                                    scale,
                                    use_model_factors,
                                } => (base, scale, use_model_factors),
                                LayerRotary::None => unreachable!(),
                            };
                            let (factors, layer_cos_sin_scale) = if !use_factors {
                                (RotaryFactorParameters::None, 1.0)
                            } else {
                                let f = match factors {
                                    RotaryFactors::None => RotaryFactorParameters::None,
                                    RotaryFactors::WavelengthRamp(ramp) => {
                                        RotaryFactorParameters::WavelengthRamp(*ramp)
                                    }
                                    RotaryFactors::Static { source } => {
                                        RotaryFactorParameters::Static(parameter(&c, source)?)
                                    }
                                    RotaryFactors::ContextSelected {
                                        short,
                                        long,
                                        original_context,
                                    } => RotaryFactorParameters::ContextSelected {
                                        short: parameter(&c, short)?,
                                        long: parameter(&c, long)?,
                                        original_context: *original_context,
                                    },
                                    RotaryFactors::Yarn {
                                        orig_ctx,
                                        beta_fast,
                                        beta_slow,
                                        correction_range,
                                    } => RotaryFactorParameters::Yarn {
                                        orig_ctx: *orig_ctx,
                                        beta_fast: *beta_fast,
                                        beta_slow: *beta_slow,
                                        correction_range: *correction_range,
                                    },
                                };
                                (f, *cos_sin_scale)
                            };
                            Some(RotarySpec {
                                width,
                                base,
                                scale,
                                layout: *layout,
                                cos_sin_scale: layer_cos_sin_scale,
                                factors,
                            })
                        }
                        (
                            PositionEncoding::LearnedAbsolute { .. } | PositionEncoding::None,
                            None,
                            _,
                        ) => None,
                        _ => {
                            return Err(invalid(
                                "position encoding",
                                "validated positional policy and layer prefix disagree; rebuild the typed definition",
                            ));
                        }
                    };

                    let weights = &causal.definition;
                    let query_key_normalizer = match &weights.query_key_norm {
                        QueryKeyNorm::PerHeadRms {
                            query,
                            key,
                            epsilon,
                        } => Some(per_head_rms_pair(&c, query, key, *epsilon, 0.)?),
                        QueryKeyNorm::PerHeadOffsetRms {
                            query,
                            key,
                            epsilon,
                            offset,
                        } => Some(per_head_rms_pair(&c, query, key, *epsilon, *offset)?),
                        QueryKeyNorm::None | QueryKeyNorm::PerHeadLayer { .. } => {
                            per_head_layer_scales(
                                &weights.query_key_norm,
                                causal.single_head_layer_norm.as_ref(),
                            )
                            .map(|([query, key], epsilon)| -> Result<QueryKeyNormalizer> {
                                let normalize = |name: Option<&str>| {
                                    name.map(|name| -> Result<NormalizationModule> {
                                        Ok(NormalizationModule::HeadLayer(nn::HeadLayerNorm::new(
                                            parameter(&c, name)?,
                                            epsilon,
                                        )?))
                                    })
                                    .transpose()
                                };
                                Ok(QueryKeyNormalizer {
                                    extent: NormalizationExtent::HeadFeatures,
                                    query: normalize(query)?,
                                    key: normalize(key)?,
                                })
                            })
                            .transpose()?
                        }
                        QueryKeyNorm::FullRms {
                            query,
                            key,
                            epsilon,
                        } => Some(QueryKeyNormalizer {
                            extent: NormalizationExtent::FullProjection,
                            query: Some(NormalizationModule::Rms(RmsNorm::new(
                                parameter(&c, query)?,
                                *epsilon,
                                DataType::Float32,
                            )?)),
                            key: Some(NormalizationModule::Rms(RmsNorm::new(
                                parameter(&c, key)?,
                                *epsilon,
                                DataType::Float32,
                            )?)),
                        }),
                    };
                    let query_key_normalizer = if let Some((key, epsilon)) =
                        &causal.extensions.weightless_q_weighted_k_rms
                    {
                        Some(QueryKeyNormalizer {
                            extent: NormalizationExtent::HeadFeatures,
                            query: Some(NormalizationModule::WeightlessRms(*epsilon)),
                            key: Some(NormalizationModule::Rms(RmsNorm::new(
                                parameter(&c, key)?,
                                *epsilon,
                                DataType::Float32,
                            )?)),
                        })
                    } else {
                        query_key_normalizer
                    };

                    cache_layers.push(ordinal);
                    AttentionModule::Causal(Box::new(CausalBlock {
                        qkv_clip: weights.qkv_clip,
                        qkv_clip_after_qk_norm: causal.extensions.qkv_clip_after_qk_norm,
                        mask: match &weights.mask {
                            CausalMaskPolicy::AppendOrder { window } => {
                                ResolvedCausalMask::AppendOrder {
                                    window: window.map(SlidingWindowMask::new).transpose()?,
                                }
                            }
                            CausalMaskPolicy::AppendLinearBias { slopes } => {
                                ResolvedCausalMask::AppendLinearBias(nn::LinearDistanceBias::new(
                                    slopes.clone(),
                                )?)
                            }
                            CausalMaskPolicy::PositionOrder { window, slopes } => {
                                position_history = true;
                                ResolvedCausalMask::PositionOrder {
                                    window: window.map(SlidingWindowMask::new).transpose()?,
                                    mask: nn::PositionCausalMask::new(slopes.clone())?,
                                }
                            }
                            CausalMaskPolicy::PrefixWindow { prefix, window } => {
                                position_history = true;
                                ResolvedCausalMask::PrefixWindow(nn::PrefixWindowMask::new(
                                    *prefix, *window,
                                )?)
                            }
                            CausalMaskPolicy::Chunked { chunk_size } => {
                                ResolvedCausalMask::Chunked(ChunkedAttentionMask::new(*chunk_size)?)
                            }
                        },
                        attention_norm: slot(&weights.norm)?,
                        attention_sub_norm: slot(&causal.extensions.attention_sub_norm)?,
                        attention_post_norm: post_slot(&weights.post_norm)?,
                        attention_softcap: c.attention_softcap,
                        qkv: causal.projection.clone(),
                        output: affine(&c, &weights.output)?,
                        query_key_normalizer,
                        post_rotary_qk_normalizer: match &causal.extensions.post_rotary_qk_norm {
                            Some(QueryKeyNorm::PerHeadRms {
                                query,
                                key,
                                epsilon,
                            }) => Some(per_head_rms_pair(&c, query, key, *epsilon, 0.)?),
                            Some(QueryKeyNorm::PerHeadOffsetRms {
                                query,
                                key,
                                epsilon,
                                offset,
                            }) => Some(per_head_rms_pair(&c, query, key, *epsilon, *offset)?),
                            Some(QueryKeyNorm::FullRms {
                                query,
                                key,
                                epsilon,
                            }) => Some(QueryKeyNormalizer {
                                extent: NormalizationExtent::FullProjection,
                                query: Some(NormalizationModule::Rms(RmsNorm::new(
                                    parameter(&c, query)?,
                                    *epsilon,
                                    DataType::Float32,
                                )?)),
                                key: Some(NormalizationModule::Rms(RmsNorm::new(
                                    parameter(&c, key)?,
                                    *epsilon,
                                    DataType::Float32,
                                )?)),
                            }),
                            _ => None,
                        },
                        rotary,
                        temp_tuning: causal.extensions.temp_tuning,
                        post_rotary_qk_norm_epsilon: causal.extensions.post_rotary_qk_norm_epsilon,
                        sinks: causal
                            .extensions
                            .sinks
                            .as_deref()
                            .map(|name| parameter(&c, name))
                            .transpose()?,
                        attn_gate: causal
                            .extensions
                            .attn_gate
                            .as_ref()
                            .map(|binding| affine(&c, binding))
                            .transpose()?,
                        query_heads: weights.query_heads,
                        kv_heads: weights.kv_heads,
                        width: causal.head_width,
                        value_width: causal.value_width,
                        attention_scale: c.attention_scale,
                        attention_value_scale: causal.extensions.attention_value_scale,
                    }))
                }
                ResolvedAttention::Projection {
                    norm,
                    projection,
                    post_norm,
                } => AttentionModule::Projection {
                    norm: slot(norm)?,
                    projection: affine(&c, projection)?,
                    post_norm: post_slot(post_norm)?,
                },
                ResolvedAttention::Absent => AttentionModule::Absent,
            };
            let (loop_post_norm, attention_residual_norm, router_from_block_input) =
                match &layer.attention {
                    ResolvedAttention::Causal(causal) => (
                        slot(&causal.extensions.loop_post_norm)?,
                        slot(&causal.extensions.attention_residual_norm)?,
                        causal.extensions.router_from_block_input,
                    ),
                    _ => (None, None, false),
                };
            let finish = match &layer.finish {
                ResolvedFinish::FeedForward {
                    norm,
                    post_norm,
                    mlp,
                } => FinishModule::FeedForward {
                    norm: slot(norm)?,
                    post_norm: post_slot(post_norm)?,
                    mlp: mlp.as_ref().clone(),
                },
                ResolvedFinish::PreserveInput => FinishModule::PreserveInput,
            };
            blocks.push(DenseBlock {
                residual_gain: c.residual_gain,
                residual: layer.residual,
                attention,
                finish,
                loop_post_norm,
                attention_residual_norm,
                router_from_block_input,
            });
        }
        Ok(Self {
            logits_gain: c.logits_gain,
            input_embedding: parameter(&c, &c.weights.embedding)?,
            embedding_norm: match &c.embedding_norm {
                None => None,
                Some(EmbeddingNormalization::Weights(norm)) => {
                    Some((EmbeddingNormSite::BeforePosition, normalization(&c, norm)?))
                }
                Some(EmbeddingNormalization::WeightsAfterPosition(norm)) => {
                    Some((EmbeddingNormSite::AfterPosition, normalization(&c, norm)?))
                }
                Some(EmbeddingNormalization::UnitRms) => Some((
                    EmbeddingNormSite::BeforePosition,
                    NormalizationModule::WeightlessRms(c.epsilon),
                )),
            },
            embedding_projections: c
                .embedding_projections
                .as_ref()
                .map(|p| -> Result<_> { Ok((affine(&c, &p.input)?, affine(&c, &p.output)?)) })
                .transpose()?,
            learned_position: match &c.position {
                PositionEncoding::LearnedAbsolute {
                    embedding,
                    index_offset,
                } => Some(nn::LearnedAbsolutePosition::with_index_offset(
                    parameter(&c, embedding)?,
                    *index_offset,
                )?),
                PositionEncoding::Rotary { .. } | PositionEncoding::None => None,
            },
            output_norm: normalization(&c, &c.weights.output_norm)?,
            output: affine(&c, &c.weights.output)?,
            final_softcap: c.final_softcap.map(Softcap::new).transpose()?,
            gain: c.embedding_gain,
            gain_rounding: c.embedding_gain_rounding,
            input_vocab: c.input_vocab,
            output_vocab: c.output_vocab,
            max_sequence_length: c.max_sequence_length,
            source_bindings: c.tensors.values().cloned().collect(),
            blocks,
            cache_layers,
            position_history,
            rotary_sections: None,
        })
    }
}
pub struct DenseForward<'a> {
    capacity: NonZeroUsize,
    decoder: &'a DenseDecoder,
    rotaries: Vec<Option<Rotary>>,
}
impl DenseDecoder {
    /// Freeze context-dependent positional choices once before graph construction.
    pub fn lower(&self, effective_context: std::num::NonZeroUsize) -> Result<DenseForward<'_>> {
        if effective_context.get() > self.max_sequence_length {
            return Err(invalid(
                "task context",
                format!(
                    "effective capacity {} exceeds original source_context {}; lower the task cap or use the complete source declaration",
                    effective_context.get(),
                    self.max_sequence_length
                ),
            ));
        }
        let rotaries = self
            .blocks
            .iter()
            .map(|b| match &b.attention {
                AttentionModule::Causal(causal) => causal
                    .rotary
                    .as_ref()
                    .map(|r| {
                        let mut rotary = r.lower(effective_context)?;
                        rotary.sections = self.rotary_sections;
                        Ok(rotary)
                    })
                    .transpose(),
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(DenseForward {
            capacity: effective_context,
            decoder: self,
            rotaries,
        })
    }
}
impl Module for DenseForward<'_> {
    type Inputs = DenseInputs;
    type Outputs = DenseOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: DenseInputs) -> Result<DenseOutputs> {
        self.forward_with_logits_indices(op, input, None)
    }
}

impl DenseDecoder {
    /// Whether indexed causal reads can represent all cache layers.
    pub fn supports_fixed_attention(&self) -> bool {
        self.uses_append_order()
            && self.cache_layers.iter().all(|&i| {
                let AttentionModule::Causal(layer) = &self.blocks[i].attention else {
                    return false;
                };
                layer.sinks.is_none()
                    && matches!(layer.mask, ResolvedCausalMask::AppendOrder { .. })
            })
    }

    fn validate_attention_inputs(&self, fixed: bool, masked: bool) -> Result<()> {
        if fixed {
            require(
                "fixed KV",
                self.supports_fixed_attention(),
                "requires contiguous append-order attention without learned sinks. Use the dynamic cache for this graph",
            )?;
        }
        if masked && !self.supports_attention_mask() {
            return Err(invalid(
                "attention_mask",
                "external key padding requires a causal attention layer. Omit attention_mask for this graph",
            ));
        }
        Ok(())
    }

    pub fn is_dense_causal(&self) -> bool {
        !self.blocks.is_empty()
            && self.blocks.iter().all(|block| {
                matches!(block.attention, AttentionModule::Causal(_))
                    && !matches!(&block.finish, FinishModule::FeedForward { mlp, .. } if mlp.is_routed())
            })
    }

    /// A key validity input can restrict every causal reader in this stack.
    /// It leaves the append order and all explicit coordinates unchanged.
    pub fn supports_attention_mask(&self) -> bool {
        !self.cache_layers.is_empty()
    }

    fn uses_append_order(&self) -> bool {
        !self.position_history
            && !self.cache_layers.is_empty()
            && self.cache_layers.iter().all(|&i| {
                matches!(
                    &self.blocks[i].attention,
                    AttentionModule::Causal(layer)
                        if matches!(layer.mask, ResolvedCausalMask::AppendOrder { .. } | ResolvedCausalMask::AppendLinearBias(_) | ResolvedCausalMask::Chunked(_))
                )
            })
    }

    pub fn speculative_trunk_layers(&self) -> Option<usize> {
        // Append-order causal attention (including a sliding window) and
        // token-local dense blocks cannot observe a future proposal row.
        (self.is_dense_causal() && self.uses_append_order()).then_some(self.blocks.len())
    }
}

impl DenseForward<'_> {
    /// Declare actual prior coordinates when this mask depends on them.
    /// Pass the same batch and past symbols as the KV declarations.
    pub fn position_history_input(
        &self,
        graph: &mut GraphBuilder,
        batch: nxrt_ir::Dim,
        past: nxrt_ir::Dim,
    ) -> Result<Option<PositionHistory>> {
        if !self.decoder.position_history {
            return Ok(None);
        }
        if !matches!(past, nxrt_ir::Dim::Symbolic(_)) {
            return Err(invalid(
                "position history",
                "use the same symbolic past length as the append cache",
            ));
        }
        let history = graph.coordinate_history(batch, past, self.capacity)?;
        Ok(Some(PositionHistory(PositionHistoryValue::Declared(
            history,
        ))))
    }

    /// Ordered participating source layers and their exact logical KV geometry.
    pub fn cache_specs(
        &self,
        batch: nxrt_ir::Dim,
    ) -> impl Iterator<Item = Result<(usize, KvSpec)>> + '_ {
        self.decoder.cache_layers.iter().map(move |&i| {
            let AttentionModule::Causal(layer) = &self.decoder.blocks[i].attention else {
                return Err(invalid(
                    "cache participants",
                    format!("original source layer {i} is not its validated causal cache owner"),
                ));
            };
            let positive = |size| {
                NonZeroUsize::new(size).ok_or_else(|| {
                    invalid(
                        "cache geometry",
                        format!("source layer {i} must have positive KV head counts and widths"),
                    )
                })
            };
            let shape = KvSpec {
                batch,
                heads: positive(layer.kv_heads)?,
                key_width: positive(layer.width)?,
                value_width: positive(layer.value_width)?,
                capacity: self.capacity,
            };
            Ok((i, shape))
        })
    }

    fn forward_with_logits_indices(
        &self,
        op: &mut OpBuilder<'_>,
        input: DenseInputs,
        logits_indices: Option<&Value>,
    ) -> Result<DenseOutputs> {
        self.forward_with_inputs(
            op,
            input,
            Readout::Vocabulary(logits_indices),
            None,
            None,
            None,
        )
    }

    /// Restrict reads with Boolean or INT32/INT64 key validity [batch, keys].
    /// Append banks use past + new rows. Linear indexed banks use capacity,
    /// with the written prefix derived from positions independently of padding.
    /// Masked rows are still written and keep their absolute positions.
    pub fn forward_with_padding(
        &self,
        op: &mut OpBuilder<'_>,
        input: DenseInputs,
        padding: &Value,
    ) -> Result<DenseOutputs> {
        self.forward_with_inputs(
            op,
            input,
            Readout::Vocabulary(None),
            Some(padding),
            None,
            None,
        )
    }

    /// Compose the same decoder stack with immutable KV versions in a caller's
    /// graph. Supply one state per causal block. A Boolean mask can further
    /// restrict the layer rules. Coordinate rules take Boolean key validity
    /// [B,1,1,L]. A plain append-order reader also accepts FP32 bias.
    /// Optional INT64 logits indices select segment rows before projection.
    /// Supply [rows] for a shared selection or [batch, rows] for independent lanes.
    pub fn forward_with_history(
        &self,
        op: &mut OpBuilder<'_>,
        input: DenseInputs<KvState>,
        mask: Option<Value>,
        logits_indices: Option<&Value>,
    ) -> Result<DenseOutputs<KvState>> {
        require(
            "opaque KV history",
            !self.decoder.cache_layers.is_empty(),
            "supply at least one causal attention block",
        )?;
        let embeddings = self.validate_sequence(op, &input)?;
        if !self.decoder.position_history && self.decoder.rotary_sections.is_none() {
            require(
                "opaque KV positions",
                embeddings.rank() == 3
                    && op.type_info(&input.positions)?.is_some_and(|p| {
                        p.dtype == DataType::Int64 && p.shape[..] == embeddings.shape[..2]
                    }),
                "supply INT64 [batch,tokens] positions matching the embedding rows",
            )?;
        }
        self.forward_stack(
            op,
            input,
            Readout::Vocabulary(logits_indices),
            StackMask::Attention(mask),
            None,
            None,
        )
    }

    fn validate_sequence<'a, C>(
        &self,
        op: &'a OpBuilder<'_>,
        input: &DenseInputs<C>,
    ) -> Result<&'a nxrt_shape_inference::TypeInfo> {
        let decoder = self.decoder;
        let embeddings = op.type_info(&input.embeddings)?.ok_or_else(|| {
            invalid(
                "embedding dtype",
                "dense computation requires declared Float32 embeddings before graph construction",
            )
        })?;
        let embedding_dtype = embeddings.dtype;
        if embedding_dtype != DataType::Float32 {
            return Err(invalid(
                "embedding dtype",
                format!(
                    "dense computation is Float32, got {embedding_dtype:?}; explicitly cast actual embeddings before invoking the module"
                ),
            ));
        }
        let positions = op.type_info(&input.positions)?;
        if decoder.rotary_sections.is_some() {
            require(
                "MRoPE position_ids",
                embeddings.rank() == 3
                    && positions.is_some_and(|p| {
                        p.dtype == DataType::Int64
                            && p.rank() == 3
                            && p.shape[0].as_const() == Some(3)
                            && p.shape[1..] == embeddings.shape[..2]
                    }),
                "supply INT64 [3, batch, tokens] in temporal, height, width order with the same batch and tokens as the embeddings",
            )?;
        }
        if let Some(position) = &decoder.learned_position
            && !decoder.position_history
        {
            position.validate_ids(op, &input.positions)?;
        }
        require(
            "cache participants",
            input.caches.len() == decoder.cache_layers.len(),
            &format!(
                "actual {} histories differ from ordered causal source participants {:?}; do not fabricate cache ports for absent or projection stages",
                input.caches.len(),
                decoder.cache_layers
            ),
        )?;
        match (decoder.position_history, &input.position_history) {
            (true, Some(history)) => {
                history.validate_coordinates(op, &input.positions)?;
                let positions = positions.expect("position type checked above");
                if embeddings.rank() != 3
                    || embeddings.shape[0] != positions.shape[0]
                    || embeddings.shape[1] != positions.shape[1]
                {
                    return Err(invalid(
                        "position coordinates",
                        format!(
                            "embedding {:?} and positions {:?} must share actual batch/tokens extents or symbols",
                            embeddings.shape, positions.shape
                        ),
                    ));
                }
            }
            (false, None) => {}
            (required, actual) => {
                return Err(invalid(
                    "position history",
                    format!(
                        "resolved mask requires_history={required}, actual history present={}; supply exactly the declared history state, never auto-fill it",
                        actual.is_some()
                    ),
                ));
            }
        }
        Ok(embeddings)
    }

    fn forward_with_inputs(
        &self,
        op: &mut OpBuilder<'_>,
        input: DenseInputs,
        readout: Readout<'_>,
        attention_mask: Option<&Value>,
        residuals: Option<&mut Vec<Value>>,
        visual_residuals: Option<(&Value, &[Value])>,
    ) -> Result<DenseOutputs> {
        let decoder = self.decoder;
        let embeddings = self.validate_sequence(op, &input)?;
        let positions = op.type_info(&input.positions)?;
        let batch = embeddings
            .shape
            .first()
            .and_then(|dim| {
                dim.as_symbol().map(nxrt_ir::Dim::Symbolic).or_else(|| {
                    usize::try_from(dim.as_const()?)
                        .ok()
                        .map(nxrt_ir::Dim::Static)
                })
            })
            .ok_or_else(|| invalid("embeddings", "supply a batched embedding tensor"))?;
        let mut indexed = None;
        for (cache, spec) in input.caches.iter().zip(self.cache_specs(batch)) {
            let (layer, spec) = spec?;
            let fixed = cache.check_dense_layer(op, layer, spec)?;
            if indexed
                .replace(fixed)
                .is_some_and(|previous| previous != fixed)
            {
                return Err(invalid(
                    "cache participants",
                    "use a consistent indexed or append policy across this dense forward",
                ));
            }
        }
        let fixed = indexed.unwrap_or(false);
        decoder.validate_attention_inputs(fixed, attention_mask.is_some())?;
        if fixed {
            if let Some(mask) = attention_mask {
                require(
                    "fixed KV padding",
                    op.type_info(mask)?.is_some_and(|ty| {
                        ty.rank() == 2
                            && ty.shape[0] == embeddings.shape[0]
                            && ty.shape[1] == nxrt_ir::Dim::Static(self.capacity.get()).into()
                    }),
                    &format!(
                        "supply [batch, {}] key validity covering all indexed slots, including unused ones",
                        self.capacity
                    ),
                )?;
            }
            require(
                "fixed KV positions",
                embeddings.rank() == 3
                    && positions.is_some_and(|p| {
                        p.dtype == DataType::Int64 && p.shape[..] == embeddings.shape[..2]
                    }),
                "supply INT64 [batch, tokens] positions matching the embeddings for contiguous indexed KV writes",
            )?;
        }
        if let Some(history) = &input.position_history {
            history.validate_caches(op, &input.caches)?;
        }
        self.forward_stack(
            op,
            input,
            readout,
            StackMask::Tensor {
                indexed: fixed,
                padding: attention_mask,
            },
            residuals,
            visual_residuals,
        )
    }

    fn forward_stack<C: LayerHistory>(
        &self,
        op: &mut OpBuilder<'_>,
        input: DenseInputs<C>,
        readout: Readout<'_>,
        mask: StackMask<'_>,
        mut residuals: Option<&mut Vec<Value>>,
        visual_residuals: Option<(&Value, &[Value])>,
    ) -> Result<DenseOutputs<C>> {
        let decoder = self.decoder;
        let position_history = input
            .position_history
            .as_ref()
            .map(|history| history.append(op, &input.positions))
            .transpose()?;
        let mut hidden = if decoder.gain == 1. {
            input.embeddings
        } else if let Some(dtype) = decoder.gain_rounding {
            let rounded = op.onnx(
                "Cast",
                &[Input::F32(decoder.gain)],
                &[("to", Attribute::Int(i64::from(dtype.to_onnx())))],
            )?;
            let gain = op.cast(&rounded, DataType::Float32)?;
            op.mul(&input.embeddings, &gain)?
        } else {
            op.onnx(
                "Mul",
                &[Input::Value(&input.embeddings), Input::F32(decoder.gain)],
                &[],
            )?
        };
        if let Some((project_input, _)) = &decoder.embedding_projections {
            hidden = op.with_scope("project_in", |op| project_input.forward(op, hidden))?;
        }
        if let Some((EmbeddingNormSite::BeforePosition, emb_norm)) = &decoder.embedding_norm {
            hidden = op.with_scope("embedding_norm", |op| emb_norm.forward(op, hidden))?;
        }
        if let Some(position) = &decoder.learned_position {
            let ids = if decoder.position_history {
                op.position_cast(&input.positions, DataType::Int64)?
            } else {
                input.positions.clone()
            };
            let positional = position.forward(op, ids)?;
            hidden = op.add(&hidden, &positional)?;
        }
        if let Some((EmbeddingNormSite::AfterPosition, emb_norm)) = &decoder.embedding_norm {
            hidden = op.with_scope("embedding_norm", |op| emb_norm.forward(op, hidden))?;
        }
        let (fixed, attn_mask_4d) = match mask {
            StackMask::Tensor { indexed, padding } => (
                indexed
                    .then(|| super::fixed_attention::Positions::new(op, &input.positions))
                    .transpose()?,
                padding.map(|mask| op.kv_padding(mask)).transpose()?,
            ),
            StackMask::Attention(mask) => (None, mask),
        };
        let visual_locations = visual_residuals
            .map(|(mask, _)| crate::models::embedding::mask_indices(op, mask))
            .transpose()?;
        let mut caches = Vec::new();
        let mut supplied = input.caches.into_iter();
        let hidden = op.with_scope("model", |op| {
            for (layer_idx, (block, rotary)) in
                decoder.blocks.iter().zip(&self.rotaries).enumerate()
            {
                let cache = if matches!(block.attention, AttentionModule::Causal(_)) {
                    supplied.next()
                } else {
                    None
                };
                let result = op.with_scope(format!("layers.{layer_idx}"), |op| {
                    block.forward(
                        op,
                        BlockInputs {
                            hidden: hidden.clone(),
                            positions: input.positions.clone(),
                            cache,
                            position_history: position_history.as_ref().map(|h| h.value().clone()),
                            attention_mask: attn_mask_4d.clone(),
                            fixed: fixed.clone(),
                        },
                        rotary.as_ref(),
                    )
                })?;
                hidden = result.hidden;
                if let Some((_, features)) = visual_residuals
                    && let Some(feature) = features.get(layer_idx)
                    && let Some(locations) = &visual_locations
                {
                    hidden =
                        op.with_scope(format!("layers.{layer_idx}/visual_residual"), |op| {
                            crate::models::embedding::add_indexed_rows(
                                op, hidden, locations, feature,
                            )
                        })?;
                }
                if let Some(residuals) = residuals.as_mut() {
                    residuals.push(hidden.clone());
                }
                if let Some(cache) = result.cache {
                    caches.push(cache);
                }
            }
            let hidden = op.with_scope("norm", |op| decoder.output_norm.forward(op, hidden))?;
            match &decoder.embedding_projections {
                Some((_, project_output)) => {
                    op.with_scope("project_out", |op| project_output.forward(op, hidden))
                }
                None => Ok(hidden),
            }
        })?;
        let logits = match readout {
            Readout::Hidden => hidden.clone(),
            Readout::Marked(head, positions, valid) => {
                head.forward(op, &hidden, positions, valid)?
            }
            Readout::Vocabulary(logits_indices) => op.with_scope("lm_head", |op| {
                let logits_hidden = select_logits_hidden(op, &hidden, logits_indices)?;
                let logits = decoder.output.forward(op, logits_hidden)?;
                let logits = apply_gain(op, logits, decoder.logits_gain)?;
                match &decoder.final_softcap {
                    Some(cap) => cap.forward(op, logits),
                    None => Ok(logits),
                }
            })?,
        };
        Ok(DenseOutputs {
            logits,
            hidden,
            caches,
            position_history,
        })
    }
}
#[derive(Clone, Copy, Default)]
pub struct CausalLMTask {
    pub options: crate::models::decoder::TaskOptions,
}

#[derive(Default)]
struct ResidualProfile<'a> {
    tap_layers: &'a [usize],
    visual_features: usize,
}

impl CausalLMTask {
    /// Build an opaque KV graph. Each attention layer consumes past.i and
    /// publishes present.i, indexed by source block. Optionally supply a
    /// name for INT64 [batch,total_tokens] key validity across the full
    /// history. Padding restricts reads and does not suppress appends.
    /// Coordinate rules take INT32 position_ids and an opaque
    /// past_position_history bundle. Publish present_position_history
    /// together with the matching KV versions. Padding follows the same
    /// chronological key axis, including gaps and repeated coordinates.
    pub fn build_with_history(
        self,
        module: &DenseDecoder,
        limits: Limits,
        ports: DenseHistoryOptions<'_>,
    ) -> Result<nxrt_ir::Graph> {
        let attention_mask_input = ports.attention_mask_input;
        module.validate_attention_inputs(false, attention_mask_input.is_some())?;
        let capacity =
            std::num::NonZeroUsize::new(self.options.effective_context(module.max_sequence_length))
                .ok_or_else(|| invalid("task context", "effective capacity must be positive"))?;
        let lowered = module.lower(capacity)?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let tokens = graph.symbol("tokens")?;
        let (embeddings, positions) = self.sequence_inputs(&mut graph, module, batch, tokens)?;
        let padding = Self::padding_input(&mut graph, batch, attention_mask_input)?
            .map(|input| graph.ops().kv_padding(&input))
            .transpose()?;
        let (coordinates, position_history) = if module.position_history {
            let past = graph.symbol("past_tokens")?;
            let input = graph.bundle_input(
                "past_position_history",
                BundleSpec {
                    schema: "pkg.nxrt.position_history.v1".into(),
                    fields: vec![BundleField {
                        name: "positions".into(),
                        dtype: DataType::Int32,
                        shape: vec![batch, past],
                    }],
                },
            )?;
            let positions = input.read(&mut graph.ops())?.remove(0);
            (
                Some(input),
                Some(PositionHistory::new(&graph.ops(), positions)?),
            )
        } else {
            (None, None)
        };
        let caches = module
            .cache_layers
            .iter()
            .map(|i| graph.kv_state_input(&format!("past.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let indices = ports.logits_rows.input(&mut graph, batch)?;
        let result = lowered.forward_with_history(
            &mut graph.ops(),
            DenseInputs {
                embeddings,
                positions,
                caches,
                position_history,
            },
            padding,
            indices.as_ref(),
        )?;
        if let Some(input) = coordinates {
            let next = result.position_history.ok_or_else(|| {
                invalid(
                    "position history",
                    "missing successor for the coordinate bundle",
                )
            })?;
            graph.bundle_append_output("present_position_history", &input, 1, next.value())?;
        }
        graph.output("logits", &result.logits)?;
        if ports.output_hidden_state {
            graph.output("last_hidden_state", &result.hidden)?;
        }
        require(
            "opaque KV history",
            result.caches.len() == module.cache_layers.len(),
            "each attention block must return exactly one successor. Check block state threading",
        )?;
        for (i, state) in module.cache_layers.iter().zip(result.caches) {
            graph.kv_state_output(&format!("present.{i}"), &state)?;
        }
        graph.finish()
    }

    fn padding_input(
        graph: &mut GraphBuilder,
        batch: nxrt_ir::Dim,
        name: Option<&str>,
    ) -> Result<Option<Value>> {
        name.map(|name| {
            let total = graph.symbol("total_tokens")?;
            graph.input(name, DataType::Int64, vec![batch, total])
        })
        .transpose()
    }

    fn sequence_inputs(
        self,
        graph: &mut GraphBuilder,
        module: &DenseDecoder,
        batch: nxrt_ir::Dim,
        tokens: nxrt_ir::Dim,
    ) -> Result<(Value, Value)> {
        let input = match self.options.sequence_source {
            nxrt_metadata::SequenceInputKind::TokenIds => {
                let ids = graph.input("input_ids", DataType::Int64, vec![batch, tokens])?;
                let mut op = graph.ops();
                op.with_scope("model/embed_tokens", |op| {
                    crate::models::embedding::TokenEmbedding::new(module.input_embedding.clone())?
                        .forward(op, ids)
                })?
            }
            nxrt_metadata::SequenceInputKind::InputsEmbeds => graph.input(
                "inputs_embeds",
                DataType::Float32,
                vec![
                    batch,
                    tokens,
                    module.input_embedding.binding().logical_shape[1].into(),
                ],
            )?,
        };
        let positions = graph.input(
            "position_ids",
            if module.position_history {
                DataType::Int32
            } else {
                DataType::Int64
            },
            if module.rotary_sections.is_some() {
                vec![3.into(), batch, tokens]
            } else {
                vec![batch, tokens]
            },
        )?;
        Ok((input, positions))
    }

    pub fn build(self, module: &DenseDecoder, limits: Limits) -> Result<BuiltModel> {
        self.build_with_logits_indices(module, limits, None)
    }

    pub fn build_with_logits_indices(
        self,
        module: &DenseDecoder,
        limits: Limits,
        logits_indices_input: Option<&str>,
    ) -> Result<BuiltModel> {
        self.build_with_inputs(module, limits, logits_indices_input, None)
    }

    pub fn build_with_inputs(
        self,
        module: &DenseDecoder,
        limits: Limits,
        logits_indices_input: Option<&str>,
        attention_mask_input: Option<&str>,
    ) -> Result<BuiltModel> {
        self.build_profile(
            module,
            limits,
            logits_indices_input,
            attention_mask_input,
            false,
        )
        .map(|(model, _)| model)
    }
    /// Build fixed-capacity attention, returning graph-local post-block residuals.
    pub fn build_fixed_with_residuals(
        self,
        module: &DenseDecoder,
        limits: Limits,
        logits_indices: Option<&str>,
    ) -> Result<(BuiltModel, Vec<nxrt_ir::ValueId>)> {
        self.build_profile(module, limits, logits_indices, None, true)
    }

    pub(crate) fn build_profile(
        self,
        module: &DenseDecoder,
        limits: Limits,
        logits_indices_input: Option<&str>,
        attention_mask_input: Option<&str>,
        fixed: bool,
    ) -> Result<(BuiltModel, Vec<nxrt_ir::ValueId>)> {
        self.build_profile_with_taps(
            module,
            limits,
            logits_indices_input,
            attention_mask_input,
            fixed,
            &[],
        )
    }

    pub fn build_profile_with_taps(
        self,
        module: &DenseDecoder,
        limits: Limits,
        logits_indices_input: Option<&str>,
        attention_mask_input: Option<&str>,
        fixed: bool,
        tap_layers: &[usize],
    ) -> Result<(BuiltModel, Vec<nxrt_ir::ValueId>)> {
        self.build_residual_profile(
            module,
            limits,
            logits_indices_input,
            attention_mask_input,
            fixed,
            ResidualProfile {
                tap_layers,
                ..ResidualProfile::default()
            },
        )
    }

    /// Add packed visual features to the masked token rows after each of the
    /// first `feature_count` blocks. Supply zero feature rows and an all-false
    /// mask for text-only steps.
    pub fn build_with_visual_residuals(
        self,
        module: &DenseDecoder,
        limits: Limits,
        feature_count: NonZeroUsize,
    ) -> Result<BuiltModel> {
        self.build_residual_profile(
            module,
            limits,
            None,
            None,
            false,
            ResidualProfile {
                visual_features: feature_count.get(),
                ..ResidualProfile::default()
            },
        )
        .map(|(model, _)| model)
    }

    fn build_residual_profile(
        self,
        module: &DenseDecoder,
        limits: Limits,
        logits_indices_input: Option<&str>,
        attention_mask_input: Option<&str>,
        fixed: bool,
        profile: ResidualProfile<'_>,
    ) -> Result<(BuiltModel, Vec<nxrt_ir::ValueId>)> {
        let ResidualProfile {
            tap_layers,
            visual_features,
        } = profile;
        if visual_features != 0 {
            require(
                "visual residuals",
                module.rotary_sections.is_some()
                    && self.options.sequence_source
                        == nxrt_metadata::SequenceInputKind::InputsEmbeds
                    && visual_features <= module.blocks.len()
                    && module.embedding_projections.is_none(),
                "supply prepared embeddings with three-axis positions, no embedding projection and at most one visual feature stream per block",
            )?;
        }
        if !tap_layers.is_empty() {
            require(
                "hidden_tap_layers",
                module.speculative_trunk_layers().is_some()
                    && tap_layers
                        .iter()
                        .all(|&layer| layer > 0 && layer < module.blocks.len())
                    && tap_layers.windows(2).all(|pair| pair[0] < pair[1]),
                "supply strictly increasing block-input indices after the embedding stage for a causal decoder with block-input taps",
            )?;
        }
        module.validate_attention_inputs(fixed, attention_mask_input.is_some())?;
        // A generated decoder step supplies [batch, past + query] validity.
        // A caller composing an indexed graph can instead bind all slots.
        require(
            "attention_mask_input",
            !fixed || attention_mask_input.is_none(),
            "the decoder step mask covers past + query rows. Use DenseForward::forward_with_padding for capacity-wide indexed validity or choose append KV",
        )?;
        let capacity =
            std::num::NonZeroUsize::new(self.options.effective_context(module.max_sequence_length))
                .ok_or_else(|| invalid("task context", "effective capacity must be positive"))?;
        let bounded_append = !fixed
            && !module.cache_layers.is_empty()
            && !module.position_history
            && self.options.sequence_source == nxrt_metadata::SequenceInputKind::TokenIds
            && module.cache_layers.iter().all(|&layer| {
                matches!(
                    &module.blocks[layer].attention,
                    AttentionModule::Causal(layer)
                        if matches!(layer.mask, ResolvedCausalMask::AppendOrder { window: None })
                )
            });
        if bounded_append {
            require(
                "task context",
                i64::try_from(capacity.get()).is_ok(),
                "bounded append context must fit an INT64 extent; reduce the configured context",
            )?;
        }
        let lowered = module.lower(capacity)?;
        let mut graph = GraphBuilder::new(limits);
        let batch = if fixed {
            1.into()
        } else {
            graph.symbol("batch")?
        };
        let tokens = graph.symbol("tokens")?;
        let past = graph.symbol("past_tokens")?;
        let (input, positions) = self.sequence_inputs(&mut graph, module, batch, tokens)?;
        let logits_indices = logits_indices_input
            .map_or(LogitsRows::All, LogitsRows::Shared)
            .input(&mut graph, batch)?;
        let attention_mask = Self::padding_input(&mut graph, batch, attention_mask_input)?;
        let visual = if visual_features == 0 {
            None
        } else {
            let mask = graph.input("visual_pos_mask", DataType::Bool, vec![batch, tokens])?;
            let rows = graph.symbol("visual_rows")?;
            let width = module.input_embedding.binding().logical_shape[1].into();
            let features = (0..visual_features)
                .map(|i| {
                    graph.input(
                        &format!("deepstack_features.{i}"),
                        DataType::Float32,
                        vec![rows, width],
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            Some((mask, features))
        };
        let history_state = lowered.position_history_input(&mut graph, batch, past)?;
        let mut caches = Vec::new();
        let mut cache_states = Vec::new();
        for spec in lowered.cache_specs(batch) {
            let (i, shape) = spec?;
            let name = format!("decoder_kv.{i}");
            let cache = if fixed {
                graph.indexed_kv_input(&name, i, shape, nxrt_metadata::StateAliasing::Permitted)?
            } else {
                graph.decoder_kv_input(&name, i, shape, past, bounded_append)?
            };
            caches.push(cache.clone());
            cache_states.push(cache);
        }
        let mut residuals = Vec::new();
        let result = lowered.forward_with_inputs(
            &mut graph.ops(),
            DenseInputs {
                embeddings: input,
                positions,
                caches,
                position_history: history_state.clone(),
            },
            Readout::Vocabulary(logits_indices.as_ref()),
            attention_mask.as_ref(),
            (fixed || !tap_layers.is_empty()).then_some(&mut residuals),
            visual
                .as_ref()
                .map(|(mask, features)| (mask, features.as_slice())),
        )?;
        if !tap_layers.is_empty() {
            // Block N consumes the residual left after block N-1, not the
            // normalized input to attention or the final model norm.
            let inputs: Vec<Input<'_>> = tap_layers
                .iter()
                .map(|&layer| (&residuals[layer - 1]).into())
                .collect();
            let taps = graph
                .ops()
                .onnx("Concat", &inputs, &[("axis", Attribute::Int(-1))])?;
            graph.output("hidden_tap_features", &taps)?;
        }
        let residuals = if fixed {
            residuals
                .iter()
                .map(|value| graph.check(value))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        graph.output("logits", &result.logits)?;
        graph.output("last_hidden_state", &result.hidden)?;
        if cache_states.len() != result.caches.len() {
            return Err(invalid(
                "cache participants",
                "forward must return one K/V pair per declared source layer",
            ));
        }
        for (state, cache) in cache_states.iter().zip(result.caches) {
            graph.kv_output(state, &cache)?;
        }
        if let Some(state) = &history_state {
            let next = result.position_history.ok_or_else(|| {
                invalid(
                    "position history",
                    "position-ordered forward must return its typed coordinate successor",
                )
            })?;
            state.bind(&mut graph, &next)?;
        }
        let (graph, groups) = graph.finish_component()?.into_parts();
        let mut groups = groups.into_iter();
        let history_group = if history_state.is_some() {
            Some(groups.next().ok_or_else(|| {
                invalid(
                    "position history",
                    "the finalized component lost its coordinate carry",
                )
            })?)
        } else {
            None
        };
        let mut cache_group = groups.next().map(|mut first| {
            first.name = "decoder_kv".into();
            first.ports.extend(groups.flat_map(|group| group.ports));
            if !fixed && !module.position_history {
                first.reuse = nxrt_metadata::StateReuse {
                    prefix_reusable: true,
                    evictable_prefix: true,
                };
            }
            first
        });
        let mut decoder = head_major_decoder_io(
            self.options.sequence_source,
            cache_group
                .as_ref()
                .map_or(&[], |group| group.ports.as_slice()),
        );
        decoder.logits_indices_input = logits_indices_input.map(str::to_owned);
        decoder.attention_mask_input = attention_mask_input.map(str::to_owned);
        if !tap_layers.is_empty() {
            decoder.auxiliary_outputs.push("hidden_tap_features".into());
        }
        if let [layer] = module.cache_layers.as_slice()
            && let AttentionModule::Causal(attention) = &module.blocks[*layer].attention
            && matches!(attention.mask, ResolvedCausalMask::PrefixWindow(_))
        {
            decoder.kv_ownership = Some(nxrt_metadata::KvOwnership::Owned);
            let group = cache_group.as_mut().ok_or_else(|| {
                invalid(
                    "cache participants",
                    "prefix-window attention requires a declared K/V pair",
                )
            })?;
            group.kind = nxrt_metadata::StateKind::SlidingAttention;
            group.update = Some(nxrt_metadata::StateUpdate::Append);
        }
        decoder.state_groups.extend(cache_group);
        if !fixed && history_group.is_none() {
            declare_sliding_groups(&mut decoder, module);
        }
        if let Some(group) = history_group {
            decoder.state_pairs = Some(vec![nxrt_metadata::LoopStatePair {
                input: "past_position_history".into(),
                output: "present_position_history".into(),
            }]);
            decoder.state_groups.push(group);
        }
        Ok((
            BuiltModel {
                input_embedding: module.input_embedding.binding().clone(),
                decoder,
                graph,
                source_bindings: module.source_bindings.clone(),
                input_vocab: module.input_vocab,
                output_vocab: module.output_vocab,
                max_sequence_length: capacity.get(),
            },
            residuals,
        ))
    }

    /// Score marked rows in one unpadded prompt, without a vocabulary
    /// projection or persistent state. Positions and masks are [1, options].
    pub fn build_marked_decision(
        self,
        module: &DenseDecoder,
        head: &super::decision::MarkedScalarDecision,
        limits: Limits,
    ) -> Result<nxrt_ir::Graph> {
        let capacity =
            NonZeroUsize::new(self.options.effective_context(module.max_sequence_length))
                .ok_or_else(|| invalid("task context", "effective capacity must be positive"))?;
        let lowered = module.lower(capacity)?;
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("tokens")?;
        let options = graph.symbol("options")?;
        let ids = graph.input("input_ids", DataType::Int64, vec![1.into(), tokens])?;
        let positions = graph.input("opt_positions", DataType::Int64, vec![1.into(), options])?;
        let mask = graph.input("opt_mask", DataType::Bool, vec![1.into(), options])?;
        let mut op = graph.ops();
        let (input, _) = Self::prefill(&mut op, module, &ids)?;
        let result = lowered.forward_with_inputs(
            &mut op,
            input,
            Readout::Marked(head, &positions, &mask),
            None,
            None,
            None,
        )?;
        graph.output("logits", &result.logits)?;
        graph.finish()
    }

    fn prefill(
        op: &mut OpBuilder<'_>,
        module: &DenseDecoder,
        input_ids: &Value,
    ) -> Result<(DenseInputs, Value)> {
        let pos_dtype = if module.position_history {
            DataType::Int32
        } else {
            DataType::Int64
        };
        let (length, positions) = super::decision::prefill_positions(op, input_ids, pos_dtype)?;
        let position_history = if module.position_history {
            let empty = super::decision::zero_tensor(op, &[1, 0], DataType::Int32)?;
            Some(PositionHistory::new(op, empty)?)
        } else {
            None
        };
        let mut caches = Vec::with_capacity(module.cache_layers.len());
        for &i in &module.cache_layers {
            let AttentionModule::Causal(layer) = &module.blocks[i].attention else {
                return Err(invalid(
                    "cache participants",
                    format!("original source layer {i} is not its validated causal cache owner"),
                ));
            };
            let key = super::decision::zero_tensor(
                op,
                &[1, layer.kv_heads as i64, 0, layer.width as i64],
                DataType::Float32,
            )?;
            let value = super::decision::zero_tensor(
                op,
                &[1, layer.kv_heads as i64, 0, layer.value_width as i64],
                DataType::Float32,
            )?;
            caches.push(op.transient_kv(key, value)?);
        }
        let embeddings = op.with_scope("model/embed_tokens", |op| {
            crate::models::embedding::TokenEmbedding::new(module.input_embedding.clone())?
                .forward(op, input_ids.clone())
        })?;
        Ok((
            DenseInputs {
                embeddings,
                positions,
                caches,
                position_history,
            },
            length,
        ))
    }

    /// Build a prefill-only non-generative decision graph emitting calibrated
    /// `probabilities: float32 [options]` with zero KV state ports.
    pub fn build_decision(
        self,
        module: &DenseDecoder,
        head: &super::decision::DecisionHeadSpec,
        limits: Limits,
    ) -> Result<super::decision::BuiltDecisionModel> {
        let capacity =
            std::num::NonZeroUsize::new(self.options.effective_context(module.max_sequence_length))
                .ok_or_else(|| invalid("task context", "effective capacity must be positive"))?;
        let lowered = module.lower(capacity)?;
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("tokens")?;
        let input_ids = graph.input("input_ids", DataType::Int64, vec![1.into(), tokens])?;
        let option_count = if head.needs_option_count() {
            Some(graph.input("option_count", DataType::Int64, vec![1.into()])?)
        } else {
            None
        };
        let mut op = graph.ops();
        let (input, length) = Self::prefill(&mut op, module, &input_ids)?;
        let last_idx = op.onnx("Sub", &[(&length).into(), Input::Ints(&[1])], &[])?;
        let logits_indices = match head {
            super::decision::DecisionHeadSpec::KevPointer { .. } => None,
            super::decision::DecisionHeadSpec::LogitLabels { .. } => Some(&last_idx),
        };
        let result = lowered.forward_with_logits_indices(&mut op, input, logits_indices)?;
        let probabilities = super::decision::apply_decision_head(
            &mut op,
            &input_ids,
            &last_idx,
            &result.logits,
            option_count.as_ref(),
            head,
        )?;
        graph.output("probabilities", &probabilities)?;
        Ok(super::decision::BuiltDecisionModel {
            graph: graph.finish()?,
            source_bindings: module.source_bindings.clone(),
            input_vocab: module.input_vocab,
            max_sequence_length: capacity.get(),
            needs_option_count: head.needs_option_count(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn causal(layer: &mut DenseLayerDefinition) -> &mut CausalAttentionDefinition {
        let AttentionDefinition::Causal(causal) = &mut layer.attention else {
            panic!("fixture requires an actual causal payload")
        };
        causal
    }
    fn tensor(tensors: &mut BTreeMap<String, TensorBinding>, key: &str, dims: &[usize]) -> String {
        tensors.insert(
            key.into(),
            TensorBinding {
                name: key.into(),
                storage_dtype: DataType::Float32,
                storage_shape: dims.into(),
                logical_shape: dims.into(),
                packed_format: None,
            },
        );
        key.into()
    }
    fn projection(
        tensors: &mut BTreeMap<String, TensorBinding>,
        key: &str,
        rows: usize,
        cols: usize,
    ) -> LinearWeights {
        LinearWeights {
            weight: tensor(tensors, key, &[rows, cols]),
            bias: None,
            scale: None,
        }
    }
    fn definition() -> DenseDefinition {
        let mut tensors = BTreeMap::new();
        let embedding = tensor(&mut tensors, "checkpoint token table", &[13, 16]);
        let output_norm = tensor(&mut tensors, "final scale", &[16]);
        let output = projection(&mut tensors, "language projection", 7, 16);

        DenseDefinition {
            attention_softcap: None,
            final_softcap: None,
            normalization: crate::models::dense::NormalizationKind::Rms,
            embedding_gain: 1.,
            residual_gain: 1.,
            logits_gain: 1.,
            activation: Activation::Silu,
            hidden: 16,
            max_sequence_length: 64,
            declared_input_vocab: Some(13),
            epsilon: 1e-5,
            position: PositionEncoding::Rotary {
                base: 10000.,
                scale: 1.,
                layout: RotaryLayout::AdjacentPairs,
                factors: RotaryFactors::None,
                cos_sin_scale: 1.,
            },
            attention_scale: None,
            weights: DenseWeights {
                embedding,
                output_norm: crate::models::dense::NormalizationWeights::Affine {
                    scale: output_norm,
                    bias: None,
                },
                output,
            },
            layers: vec![DenseLayerDefinition {
                residual: crate::models::dense::ResidualKind::Sequential,
                attention: AttentionDefinition::Causal(Box::new(CausalAttentionDefinition {
                    qkv_clip: None,
                    norm: Some(NormalizationWeights::Affine {
                        scale: tensor(&mut tensors, "attention scale", &[16]),
                        bias: None,
                    }),
                    post_norm: None,
                    qkv: crate::models::dense::QkvWeights::Separate {
                        query: projection(&mut tensors, "query matrix", 16, 16),
                        key: projection(&mut tensors, "key matrix", 8, 16),
                        value: projection(&mut tensors, "value matrix", 8, 16),
                    },
                    output: projection(&mut tensors, "mix heads", 16, 16),
                    query_key_norm: QueryKeyNorm::None,
                    mask: crate::models::dense::CausalMaskPolicy::AppendOrder { window: None },
                    query_heads: 4,
                    kv_heads: 2,
                    rotary_width: None,
                    declared_key_width: None,
                    declared_value_width: None,
                })),
                finish: FinishDefinition::FeedForward {
                    weights: Box::new(FeedForwardWeights::Gated {
                        gate_up: GateUpWeights::Separate {
                            gate: projection(&mut tensors, "gate matrix", 24, 16),
                            up: projection(&mut tensors, "expand matrix", 24, 16),
                        },
                        down: projection(&mut tensors, "contract matrix", 16, 24),
                    }),
                    norm: Some(NormalizationWeights::Affine {
                        scale: tensor(&mut tensors, "ff scale", &[16]),
                        bias: None,
                    }),
                    post_norm: None,
                    declared_width: Some(24),
                },
            }],
            tensors,
        }
    }
    #[test]
    fn split_experts_with_a_shared_branch_are_not_a_dense_speculative_trunk() -> Result<()> {
        let mut def = definition();
        let tensors = &mut def.tensors;
        for key in ["gate matrix", "expand matrix", "contract matrix"] {
            tensors.remove(key);
        }
        let experts = (0..2)
            .map(|index| SplitExpertWeights {
                gate: tensor(tensors, &format!("expert {index} gate"), &[24, 16]),
                up: tensor(tensors, &format!("expert {index} up"), &[24, 16]),
                down: tensor(tensors, &format!("expert {index} down"), &[16, 24]),
            })
            .collect();
        let FinishDefinition::FeedForward { weights, .. } = &mut def.layers[0].finish else {
            panic!("fixture requires a feed-forward block");
        };
        **weights = FeedForwardWeights::RoutedSplit {
            router: projection(tensors, "router", 2, 16),
            experts,
            routing: Routing {
                selected: 1,
                normalization: nn::SelectedNormalization::None,
                output_scale: 1.,
            },
            shared: Some(Box::new(DenseSharedWeights {
                gate: None,
                up: projection(tensors, "shared fused gate and up", 48, 16),
                down: projection(tensors, "shared down", 16, 24),
                scalar_gate: None,
                activation: Activation::Silu,
                sum_scale: 1.,
                swiglu_clamp: None,
            })),
        };
        let decoder = DenseDecoder::new(resolve(def, 4, 64)?, 4096)?;
        assert!(decoder.supports_attention_mask());
        assert!(!decoder.is_dense_causal());
        assert_eq!(decoder.speculative_trunk_layers(), None);
        Ok(())
    }

    fn lower(
        config: &ResolvedDenseModel,
        max_nodes: usize,
        max_inline_bytes: usize,
    ) -> Result<BuiltModel> {
        let module = DenseDecoder::new(config.clone(), max_inline_bytes)?;
        CausalLMTask::default().build(
            &module,
            Limits {
                max_nodes,
                max_inline_bytes,
            },
        )
    }
    #[test]
    fn dense_actual_gains_reject_nonfinite_and_nonunit_parallel_policies() {
        for (field, bad) in [
            ("embedding", f32::NAN),
            ("residual", f32::INFINITY),
            ("logits", f32::NEG_INFINITY),
        ] {
            let mut def = definition();
            match field {
                "embedding" => def.embedding_gain = bad,
                "residual" => def.residual_gain = bad,
                _ => def.logits_gain = bad,
            }
            let error = resolve(def, 4, 64).unwrap_err().to_string();
            assert!(
                error.contains(field) && error.contains("must be finite"),
                "{error}"
            );
        }
        for policy in [
            ResidualKind::ParallelSharedNorm,
            ResidualKind::ParallelDualNorm,
        ] {
            let mut def = definition();
            def.residual_gain = -0.75;
            def.layers[0].residual = policy;
            let error = resolve(def, 4, 64).unwrap_err().to_string();
            assert!(
                error.contains("-0.75") && error.contains(&format!("{policy:?}")),
                "{error}"
            );
        }
    }
    #[test]
    fn causal_taps_are_ordered_block_inputs_and_admit_prefix_verification() -> Result<()> {
        let mut module = DenseDecoder::new(resolve(definition(), 4, 64)?, 4096)?;
        module.blocks.resize(3, module.blocks[0].clone());
        module.cache_layers = vec![0, 1, 2];
        let limits = Limits {
            max_nodes: 4096,
            max_inline_bytes: 4096,
        };
        let task = CausalLMTask::default();
        for fixed in [false, true] {
            let (built, edges) =
                task.build_profile_with_taps(&module, limits, None, None, fixed, &[1, 2])?;
            assert_eq!(edges.len(), if fixed { 3 } else { 0 });
            assert_eq!(module.speculative_trunk_layers(), Some(3));
            let graph = &built.graph;
            let tap = graph
                .outputs()
                .iter()
                .copied()
                .find(|&id| graph.value(id).name.as_deref() == Some("hidden_tap_features"))
                .unwrap();
            let producer = graph.value(tap).producer().unwrap();
            assert_eq!(graph.node(producer).op_type, "Concat");
            let inputs = graph.node(producer).inputs();
            assert_eq!(inputs.len(), 2);
            for (layer, value) in inputs.iter().enumerate() {
                let residual = graph.node(graph.value(value.unwrap()).producer().unwrap());
                assert_eq!(residual.op_type, "Add");
                assert!(
                    residual.name.contains(&format!("layers.{layer}")),
                    "{}",
                    residual.name
                );
            }
            assert!(
                task.build_profile_with_taps(&module, limits, None, None, fixed, &[0])
                    .is_err()
            );
            assert!(
                task.build_profile_with_taps(&module, limits, None, None, fixed, &[2, 1])
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn fixed_attention_checks_positions_before_emitting_nodes() -> Result<()> {
        let module = DenseDecoder::new(resolve(definition(), 4, 64)?, 4096)?;
        let lowered = module.lower(NonZeroUsize::new(64).unwrap())?;
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 1024,
            max_inline_bytes: 4096,
        });
        let tokens = graph.symbol("tokens")?;
        let embeddings = graph.input(
            "embeddings",
            DataType::Float32,
            vec![1.into(), tokens, 16.into()],
        )?;
        let wrong = graph.input("wrong", DataType::Int64, vec![1.into(), 1.into()])?;
        let correct = graph.input("positions", DataType::Int64, vec![1.into(), tokens])?;
        let (layer, spec) = lowered.cache_specs(1.into()).next().unwrap()?;
        let cache =
            graph.indexed_kv_input("self", layer, spec, nxrt_metadata::StateAliasing::Permitted)?;
        let inputs = |positions| DenseInputs {
            embeddings: embeddings.clone(),
            positions,
            caches: vec![cache.clone()],
            position_history: None,
        };
        let error = lowered
            .forward(&mut graph.ops(), inputs(wrong))
            .err()
            .expect("mismatched token dimension");
        assert!(error.to_string().contains("fixed KV positions"), "{error}");
        let result = lowered.forward(&mut graph.ops(), inputs(correct))?;
        graph.output("logits", &result.logits)?;
        graph.kv_output(&cache, &result.caches[0])?;
        let artifact = graph.finish_component()?;
        assert_eq!(
            artifact
                .graph()
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == "TensorScatter")
                .count(),
            2
        );
        Ok(())
    }

    #[test]
    fn chunk_membership_uses_the_observed_version_in_both_decoder_graphs() -> Result<()> {
        let mut def = definition();
        let AttentionDefinition::Causal(layer) = &mut def.layers[0].attention else {
            unreachable!()
        };
        layer.mask = CausalMaskPolicy::Chunked { chunk_size: 3 };
        let module = DenseDecoder::new(resolve(def, 4, 64)?, 4096)?;
        assert!(module.supports_attention_mask());
        assert!(module.validate_attention_inputs(true, false).is_err());
        let limits = Limits {
            max_nodes: 1024,
            max_inline_bytes: 4096,
        };
        for keep in [None, Some("keep")] {
            let flat = CausalLMTask::default().build_with_inputs(&module, limits, None, keep)?;
            let native = CausalLMTask::default().build_with_history(
                &module,
                limits,
                DenseHistoryOptions {
                    attention_mask_input: keep,
                    ..Default::default()
                },
            )?;
            for (g, kind, slot) in [(&flat.graph, "Attention", 3), (&native, "KVAttention", 2)] {
                let reader = g.nodes().values().find(|n| n.op_type == kind).unwrap();
                assert_eq!(
                    reader.attr("is_causal").and_then(Attribute::as_int),
                    Some(1)
                );
                let mask = g.value(reader.inputs()[slot].unwrap());
                assert_eq!(mask.tensor_dtype(), Some(DataType::Bool));
                if keep.is_some() {
                    assert_eq!(g.node(mask.producer().unwrap()).op_type, "And");
                }
            }
            let read = native
                .nodes()
                .values()
                .find(|n| n.op_type == "KVRead")
                .unwrap();
            let reader = native
                .nodes()
                .values()
                .find(|n| n.op_type == "KVAttention")
                .unwrap();
            assert_eq!(read.inputs()[0], reader.inputs()[1]);
        }
        Ok(())
    }

    #[test]
    fn chronological_bias_intersects_padding_in_both_decoder_graphs() -> Result<()> {
        let mut def = definition();
        let AttentionDefinition::Causal(layer) = &mut def.layers[0].attention else {
            unreachable!()
        };
        layer.mask = CausalMaskPolicy::AppendLinearBias {
            slopes: vec![0.125; layer.query_heads],
        };
        let module = DenseDecoder::new(resolve(def, 4, 64)?, 4096)?;
        assert!(module.validate_attention_inputs(true, false).is_err());
        let limits = Limits {
            max_nodes: 1024,
            max_inline_bytes: 4096,
        };
        let flat =
            CausalLMTask::default().build_with_inputs(&module, limits, None, Some("keep"))?;
        let native = CausalLMTask::default().build_with_history(
            &module,
            limits,
            DenseHistoryOptions {
                attention_mask_input: Some("keep"),
                ..Default::default()
            },
        )?;
        for (g, kind, slot) in [(&flat.graph, "Attention", 3), (&native, "KVAttention", 2)] {
            let attention = g.nodes().values().find(|n| n.op_type == kind).unwrap();
            let mask = g.value(attention.inputs()[slot].unwrap());
            assert_eq!(&mask.tensor_shape().unwrap()[1..3], &[4.into(), 1.into()]);
            let select = g.node(mask.producer().unwrap());
            assert_eq!(select.op_type, "Where");
            let keep = g.value(select.inputs()[0].unwrap());
            assert_eq!(&keep.tensor_shape().unwrap()[1..3], &[1.into(), 1.into()]);
        }
        Ok(())
    }

    #[test]
    fn native_sink_only_requests_masked_logits_for_the_gate() -> Result<()> {
        let mut def = definition();
        let sinks = tensor(&mut def.tensors, "sink logits", &[4]);
        let ext = LayerAttentionExtensions {
            sinks: Some(sinks),
            ..Default::default()
        };
        let model =
            resolve_with_extensions(def, 4, 64, BTreeMap::new(), BTreeMap::from([(0, ext)]))?;
        let module = DenseDecoder::new(model, 4096)?;
        assert!(module.validate_attention_inputs(true, false).is_err());
        assert!(module.supports_attention_mask());
        let g = CausalLMTask::default().build_with_history(
            &module,
            Limits {
                max_nodes: 1024,
                max_inline_bytes: 4096,
            },
            DenseHistoryOptions {
                attention_mask_input: Some("valid"),
                ..Default::default()
            },
        )?;
        nxrt_ir::state::validate_native_schema(&g).unwrap();
        let reader = g
            .nodes()
            .values()
            .find(|n| n.op_type == "KVAttention")
            .unwrap();
        assert_eq!(
            reader
                .attr("qk_matmul_output_mode")
                .and_then(Attribute::as_int),
            Some(2)
        );
        assert_eq!(reader.outputs().len(), 2);
        assert!(
            g.nodes()
                .values()
                .any(|n| n.op_type == "ReduceLogSumExp" && n.inputs()[0] == reader.outputs()[1])
        );
        Ok(())
    }

    #[test]
    fn native_history_preserves_each_layers_attention_options() -> Result<()> {
        let limits = Limits {
            max_nodes: 1024,
            max_inline_bytes: 4096,
        };
        let mut scaled = definition();
        scaled.attention_scale = Some(0.25);
        let mut zero = definition();
        zero.attention_scale = Some(0.);
        let mut negative = definition();
        negative.attention_scale = Some(-0.5);
        let mut capped = definition();
        capped.attention_softcap = Some(3.);
        let mut windowed = definition();
        let AttentionDefinition::Causal(layer) = &mut windowed.layers[0].attention else {
            unreachable!()
        };
        layer.mask = CausalMaskPolicy::AppendOrder { window: Some(4) };
        let module = DenseDecoder::new(resolve(windowed, 4, 64)?, 4096)?;
        let graph =
            CausalLMTask::default().build_with_history(&module, limits, Default::default())?;
        assert!(graph.nodes().values().any(|n| n.op_type == "KVAttention"
            && n.attr("left_window_size").and_then(Attribute::as_int) == Some(3)));
        let (fixed, _) =
            CausalLMTask::default().build_fixed_with_residuals(&module, limits, None)?;
        assert!(
            fixed
                .graph
                .nodes()
                .values()
                .any(|n| n.op_type == "Attention"
                    && n.attr("left_window_size").and_then(Attribute::as_int) == Some(3))
        );
        for (def, attr, expected) in [
            (scaled, "scale", 0.25),
            (zero, "scale", 1.),
            (negative, "scale", 0.5),
            (capped, "softcap", 3.),
        ] {
            let module = DenseDecoder::new(resolve(def, 4, 64)?, 4096)?;
            let graph =
                CausalLMTask::default().build_with_history(&module, limits, Default::default())?;
            assert!(graph.nodes().values().any(|n| n.op_type == "KVAttention"
                && n.attr(attr).and_then(Attribute::as_float) == Some(expected)));
            let (fixed, _) =
                CausalLMTask::default().build_fixed_with_residuals(&module, limits, None)?;
            assert!(
                fixed
                    .graph
                    .nodes()
                    .values()
                    .any(|n| n.op_type == "Attention"
                        && n.attr(attr).and_then(Attribute::as_float) == Some(expected))
            );
        }
        Ok(())
    }

    #[test]
    fn indexed_stack_intersects_padding_without_expanding_query_rows() -> Result<()> {
        let mut def = definition();
        causal(&mut def.layers[0]).mask = CausalMaskPolicy::AppendOrder { window: Some(4) };
        let module = DenseDecoder::new(resolve(def, 4, 64)?, 4096)?;
        let lowered = module.lower(NonZeroUsize::new(32).unwrap())?;
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 1024,
            max_inline_bytes: 4096,
        });
        let tokens = graph.symbol("tokens")?;
        let embeddings = graph.input("x", DataType::Float32, vec![1.into(), tokens, 16.into()])?;
        let positions = graph.input("pos", DataType::Int64, vec![1.into(), tokens])?;
        let short = graph.input("short", DataType::Bool, vec![1.into(), tokens])?;
        let padding = graph.input("keep", DataType::Int64, vec![1.into(), 32.into()])?;
        let (layer, spec) = lowered.cache_specs(1.into()).next().unwrap()?;
        let cache =
            graph.indexed_kv_input("self", layer, spec, nxrt_metadata::StateAliasing::Permitted)?;
        let inputs = || DenseInputs {
            embeddings: embeddings.clone(),
            positions: positions.clone(),
            caches: vec![cache.clone()],
            position_history: None,
        };
        let error = lowered
            .forward_with_padding(&mut graph.ops(), inputs(), &short)
            .err()
            .unwrap();
        assert!(error.to_string().contains("[batch, 32]"), "{error}");
        let result = lowered.forward_with_padding(&mut graph.ops(), inputs(), &padding)?;
        graph.output("logits", &result.logits)?;
        graph.kv_output(&cache, &result.caches[0])?;
        let mut g = graph.finish_component()?.into_parts().0;
        let reader = g
            .nodes()
            .values()
            .find(|n| n.op_type == "Attention")
            .unwrap();
        assert_eq!(
            reader.attr("left_window_size").and_then(Attribute::as_int),
            Some(3)
        );
        let mask = reader.inputs()[3].unwrap();
        assert_eq!(g.value(mask).dtype(), DataType::Bool);
        assert_eq!(
            g.value(mask).shape(),
            &[1.into(), 1.into(), 1.into(), 32.into()]
        );
        let id = reader.id();
        nxrt_ir::state::lower_fixed_attention_prefix(&mut g, 32).unwrap();
        let reader = g.node(id);
        let keys = g.value(reader.inputs()[1].unwrap()).shape()[2];
        assert!(matches!(keys, nxrt_ir::Dim::Symbolic(_)));
        assert_eq!(
            g.value(reader.inputs()[3].unwrap()).shape(),
            &[1.into(), 1.into(), 1.into(), keys]
        );
        Ok(())
    }

    #[test]
    fn fixed_attention_declares_replacement_state_and_rejects_append_width_masks() -> Result<()> {
        use nxrt_metadata::{StateAliasing, StateUpdate, TensorDimension::Fixed};
        let module = DenseDecoder::new(resolve(definition(), 4, 64)?, 4096)?;
        let build = |fixed, mask| {
            CausalLMTask::default().build_profile(
                &module,
                Limits {
                    max_nodes: 1024,
                    max_inline_bytes: 4096,
                },
                Some("indices"),
                mask,
                fixed,
            )
        };
        let (built, edges) = build(true, None)?;
        assert_eq!(edges.len(), module.blocks.len());
        assert!(
            edges
                .iter()
                .all(|id| built.graph.value(*id).producer().is_some())
        );
        let count = |op| {
            built
                .graph
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == op)
                .count()
        };
        assert_eq!(count("TensorScatter"), 2);
        assert_eq!(count("LessOrEqual"), 0);
        let group = &built.decoder.state_groups[0];
        assert_eq!(group.update, Some(StateUpdate::Replace));
        assert_eq!(group.aliasing, StateAliasing::Permitted);
        assert_eq!(group.sequence_axis, None);
        assert_eq!(group.ports.len(), 2);
        let graph = &built.graph;
        let attention = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "Attention")
            .unwrap();
        assert_eq!(
            attention.attr("is_causal").and_then(Attribute::as_int),
            Some(1)
        );
        assert_eq!(attention.inputs()[3..6], [None; 3]);
        let lengths = attention.inputs()[6].unwrap();
        assert_eq!(graph.value(lengths).shape(), &[nxrt_ir::Dim::Static(1)]);
        for (port, read_slot) in group.ports.iter().zip([1, 2]) {
            assert_eq!(
                port.contract.shape,
                [Fixed(1), Fixed(2), Fixed(64), Fixed(4)]
            );
            let present = attention.inputs()[read_slot].unwrap();
            assert!(graph.outputs().contains(&present));
            assert_eq!(
                graph.value(present).name.as_deref(),
                Some(port.output.as_str())
            );
            let write = graph.node(graph.value(present).producer().unwrap());
            assert_eq!(write.op_type, "TensorScatter");
            assert_eq!(write.attr("axis").and_then(Attribute::as_int), Some(2));
            let past = write.inputs()[0].unwrap();
            assert!(graph.inputs().contains(&past));
            assert_eq!(graph.value(past).name.as_deref(), Some(port.input.as_str()));
        }
        // The capacity lowering slices only reads. A circular write or
        // mismatched slot count must decline before any reader changes.
        let lower = nxrt_ir::state::lower_fixed_attention_prefix;
        let mut lowered = graph.clone();
        assert!(lower(&mut lowered, 63).is_err());
        assert_eq!(lowered.num_nodes(), graph.num_nodes());
        let v = attention.inputs()[2].unwrap();
        let writer = graph.value(v).producer().unwrap();
        lowered
            .node_mut(writer)
            .attributes_mut()
            .insert("mode".into(), Attribute::String(b"circular".to_vec()));
        assert!(lower(&mut lowered, 64).is_err());
        assert_eq!(lowered.num_nodes(), graph.num_nodes());
        assert_eq!(lowered.node(attention.id()).inputs(), attention.inputs());
        let mut lowered = graph.clone();
        let sum = graph.value(lengths).producer().unwrap();
        let count = graph.node(sum).inputs()[1].unwrap();
        let shape = graph.value(count).producer().unwrap();
        lowered
            .node_mut(shape)
            .attributes_mut()
            .insert("start".into(), Attribute::Int(0));
        assert!(
            lower(&mut lowered, 64)
                .unwrap_err()
                .contains("position count")
        );
        assert_eq!(lowered.num_nodes(), graph.num_nodes());
        assert_eq!(lowered.node(attention.id()).inputs(), attention.inputs());
        let mut lowered = graph.clone();
        lower(&mut lowered, 64).unwrap();
        assert_eq!(lowered.outputs(), graph.outputs());
        assert_eq!(lowered.node(attention.id()).inputs()[6], Some(lengths));
        for i in [1, 2] {
            let old = attention.inputs()[i].unwrap();
            let read = lowered.node(attention.id()).inputs()[i].unwrap();
            let slice = lowered.node(lowered.value(read).producer().unwrap());
            assert_eq!(slice.op_type, "Slice");
            assert_eq!(slice.inputs()[0], Some(old));
            assert_eq!(slice.inputs()[2], Some(lengths));
            assert_eq!(lowered.value(old).shape(), graph.value(old).shape());
        }
        let error = build(true, Some("mask")).err().unwrap();
        assert!(
            error.to_string().contains("forward_with_padding"),
            "{error}"
        );
        assert!(
            !build(false, None)?
                .0
                .graph
                .nodes()
                .iter()
                .any(|(_, n)| n.op_type == "TensorScatter")
        );
        Ok(())
    }
    #[test]
    fn dense_full_attention_declares_only_its_actual_bounded_append_ports() -> Result<()> {
        use nxrt_metadata::{ShapeRecurrence, StatePortRole, StateUpdate, TensorDimension};

        let build = |definition: DenseDefinition| {
            let module = DenseDecoder::new(resolve(definition, 4, 64)?, 4096)?;
            CausalLMTask {
                options: crate::models::decoder::TaskOptions {
                    context_limit: std::num::NonZeroUsize::new(17),
                    ..Default::default()
                },
            }
            .build_with_inputs(
                &module,
                Limits {
                    max_nodes: 1024,
                    max_inline_bytes: 4096,
                },
                Some("indices"),
                Some("visible"),
            )
        };
        let model = build(definition())?;
        let metadata = crate::metadata::declare_decoder_metadata(
            model.decoder_abi(),
            0,
            &model.graph_info()?,
            nxrt_metadata::ComponentImplementation::Graph,
            model.metadata_facts(),
            &nxrt_metadata::TokenFacts {
                eos_token_id: vec![2],
                ..Default::default()
            },
        )?;
        let group = &metadata
            .decoder_io()
            .expect("authored decoder workflow")
            .state_groups[0];
        assert_eq!(group.update, Some(StateUpdate::Append));
        assert_eq!(group.sequence_axis, Some(2));
        assert_eq!(group.ports.len(), 2);
        for (port, role, input_slot, output_slot) in [
            (&group.ports[0], StatePortRole::Key, 4, 1),
            (&group.ports[1], StatePortRole::Value, 5, 2),
        ] {
            assert_eq!(port.role, Some(role));
            assert!(matches!(
                port.recurrence,
                ShapeRecurrence::Bounded { axis: 2, .. }
            ));
            assert_eq!(port.maximum_extent, Some(17));
            let seed = port
                .initializer
                .as_ref()
                .expect("authored zero-history seed");
            assert_eq!(seed.contract.dtype, "float32");
            assert_eq!(
                seed.contract.shape,
                [
                    TensorDimension::Symbol("batch".into()),
                    TensorDimension::Fixed(2),
                    TensorDimension::Fixed(0),
                    TensorDimension::Fixed(4),
                ]
            );
            let graph = &model.graph;
            let present = graph
                .outputs()
                .iter()
                .copied()
                .find(|&id| graph.value(id).name.as_deref() == Some(port.output.as_str()))
                .expect("present port");
            let attention = graph.node(graph.value(present).producer().expect("cache producer"));
            assert_eq!(attention.op_type, "Attention");
            assert_eq!(attention.outputs()[output_slot], Some(present));
            let mask = attention.inputs()[3].expect("external mask is an Attention operand");
            let unsqueeze = graph.node(graph.value(mask).producer().expect("broadcast mask"));
            assert_eq!(unsqueeze.op_type, "Unsqueeze");
            let cast = unsqueeze.inputs()[0].expect("cast mask");
            let cast = graph.node(graph.value(cast).producer().expect("mask cast node"));
            assert_eq!(cast.op_type, "Cast");
            assert_eq!(
                graph
                    .value(cast.inputs()[0].expect("public mask port"))
                    .name
                    .as_deref(),
                Some("visible")
            );
            assert!(matches!(
                attention.attr("is_causal"),
                Some(Attribute::Int(1))
            ));
            assert!(attention.attr("left_window_size").is_none());
            let past = graph.value(attention.inputs()[input_slot].expect("corresponding past"));
            assert_eq!(past.name.as_deref(), Some(port.input.as_str()));
            assert_eq!(past.dtype(), DataType::Float32);
        }
        let mut windowed = definition();
        causal(&mut windowed.layers[0]).mask = CausalMaskPolicy::AppendOrder { window: Some(8) };
        let windowed = build(windowed)?;
        let group = &windowed.decoder.state_groups[0];
        assert!(group.update.is_none());
        let (_, attention) = windowed
            .graph
            .nodes()
            .iter()
            .find(|(_, node)| node.op_type == "Attention")
            .expect("windowed Attention");
        assert!(attention.inputs()[3].is_some());
        assert!(matches!(
            attention.attr("is_causal"),
            Some(Attribute::Int(1))
        ));
        assert!(matches!(
            attention.attr("left_window_size"),
            Some(Attribute::Int(7))
        ));
        assert!(group.ports.iter().all(|port| {
            port.recurrence == ShapeRecurrence::Invariant
                && port.maximum_extent.is_none()
                && port
                    .initializer
                    .as_ref()
                    .is_some_and(|seed| seed.contract.shape[2] == TensorDimension::Fixed(0))
        }));
        // A windowed history is unbounded but still starts empty, so it
        // publishes through the same decoder metadata product as the CLI import.
        crate::metadata::declare_decoder_metadata(
            windowed.decoder_abi(),
            0,
            &windowed.graph_info()?,
            nxrt_metadata::ComponentImplementation::Graph,
            windowed.metadata_facts(),
            &nxrt_metadata::TokenFacts {
                eos_token_id: vec![2],
                ..Default::default()
            },
        )?;
        Ok(())
    }

    #[test]
    fn shared_dense_semantic_roles_build_without_container_naming() -> Result<()> {
        let model = resolve(definition(), 4, 64)?;
        let built = lower(&model, 1024, 4096)?;
        assert_eq!((built.input_vocab, built.output_vocab), (13, 7));
        assert!(
            built
                .source_bindings
                .iter()
                .any(|t| t.name == "checkpoint token table")
        );
        assert_eq!(
            built
                .source_bindings
                .iter()
                .map(|t| t.name.clone())
                .collect::<Vec<_>>(),
            model.tensors.keys().cloned().collect::<Vec<_>>()
        );
        assert_eq!(built.decoder.kv_inputs.as_ref().unwrap().len(), 2);
        assert!(
            built
                .graph
                .nodes()
                .iter()
                .any(|(_, node)| node.op_type == "Attention")
        );
        Ok(())
    }
    #[test]
    fn normalization_after_position_requires_a_learned_position_table() {
        let mut def = definition();
        let scale = tensor(&mut def.tensors, "embedding scale", &[16]);
        let extensions = DenseModelExtensions {
            embedding_norm: Some(EmbeddingNormalization::WeightsAfterPosition(
                NormalizationWeights::Affine { scale, bias: None },
            )),
            ..Default::default()
        };
        let Err(error) =
            resolve_with_model_extensions(def, 4, 64, BTreeMap::new(), BTreeMap::new(), extensions)
        else {
            panic!("post-position normalization requires an absolute position table");
        };
        assert!(
            error
                .to_string()
                .contains("requires a learned absolute position table")
        );
    }

    #[test]
    fn learned_position_policy_preserves_source_table_and_rejects_rotary_prefix() -> Result<()> {
        let mut def = definition();
        let embedding = tensor(&mut def.tensors, "original absolute table", &[64, 16]);
        def.position = PositionEncoding::LearnedAbsolute {
            embedding,
            index_offset: 0,
        };
        def.embedding_gain = 2.;
        let resolved = resolve(def.clone(), 4, 64)?;
        // No frequency constants and no RotaryEmbedding for absolute positions.
        let module = DenseDecoder::new(resolved, 0)?;
        let mut probe = GraphBuilder::new(Limits {
            max_nodes: 1024,
            max_inline_bytes: 4096,
        });
        let embeddings = probe.input(
            "embeddings",
            DataType::Float32,
            vec![1.into(), 1.into(), 16.into()],
        )?;
        let positions = probe.input(
            "wrong positions",
            DataType::Float32,
            vec![1.into(), 1.into()],
        )?;
        assert!(
            module
                .lower(std::num::NonZeroUsize::new(module.source_context()).unwrap())?
                .forward(
                    &mut probe.ops(),
                    DenseInputs {
                        embeddings: embeddings.clone(),
                        positions,
                        caches: vec![],
                        position_history: None,
                    }
                )
                .is_err()
        );
        probe.output("probe", &embeddings)?;
        let rejected = probe.finish()?;
        assert_eq!(
            rejected.num_nodes(),
            1,
            "learned ID dtype must be checked before non-unit gain nodes"
        );
        assert!(rejected.initializers().is_empty());
        let built = CausalLMTask {
            options: crate::models::decoder::TaskOptions {
                context_limit: std::num::NonZeroUsize::new(4),
                ..Default::default()
            },
        }
        .build(
            &module,
            Limits {
                max_nodes: 1024,
                max_inline_bytes: 4096,
            },
        )?;
        assert!(
            !built
                .graph
                .nodes()
                .iter()
                .any(|(_, n)| n.op_type == "RotaryEmbedding")
        );
        assert_eq!(
            built
                .source_bindings
                .iter()
                .find(|t| t.name == "original absolute table")
                .unwrap()
                .logical_shape,
            [64, 16]
        );
        let mut wrong = def.clone();
        causal(&mut wrong.layers[0]).rotary_width = Some(4);
        assert!(
            resolve(wrong, 4, 64)
                .err()
                .unwrap()
                .to_string()
                .contains("cannot declare a rotary prefix")
        );
        let table = def.tensors.get_mut("original absolute table").unwrap();
        table.logical_shape[0] = 4;
        table.storage_shape[0] = 4;
        assert!(
            resolve(def, 4, 64)
                .err()
                .unwrap()
                .to_string()
                .contains("full original")
        );
        Ok(())
    }
    #[test]
    fn optional_pre_norm_slots_are_explicit_identity_and_parallel_contracts_stay_strict()
    -> Result<()> {
        let mut def = definition();
        let attention = causal(&mut def.layers[0]);
        attention.post_norm = attention.norm.take();
        let FinishDefinition::FeedForward {
            norm, post_norm, ..
        } = &mut def.layers[0].finish
        else {
            panic!("fixture requires the actual FFN finish")
        };
        *post_norm = norm.take();
        let count = def.tensors.len();
        let resolved = resolve(def.clone(), 4, 64)?;
        let module = DenseDecoder::new(resolved.clone(), 4096)?;
        let mut probe = GraphBuilder::new(Limits {
            max_nodes: 32,
            max_inline_bytes: 64,
        });
        let embeddings = probe.input(
            "wrong embeddings",
            DataType::Float16,
            vec![1.into(), 1.into(), 16.into()],
        )?;
        let positions = probe.input("positions", DataType::Int64, vec![1.into(), 1.into()])?;
        let error = module
            .lower(std::num::NonZeroUsize::new(module.source_context()).unwrap())?
            .forward(
                &mut probe.ops(),
                DenseInputs {
                    embeddings: embeddings.clone(),
                    positions,
                    caches: vec![],
                    position_history: None,
                },
            )
            .err()
            .expect("incompatible embedding dtype must fail before cache or operator construction");
        assert!(error.to_string().contains("dense computation is Float32"));
        probe.output("probe", &embeddings)?;
        let rejected = probe.finish()?;
        assert_eq!(rejected.num_nodes(), 1);
        assert!(rejected.initializers().is_empty());
        let built = lower(&resolved, 2048, 4096)?;
        assert_eq!(built.source_bindings.len(), count);
        assert_eq!(
            built
                .graph
                .initializers()
                .values()
                .filter(|w| matches!(w, nxrt_ir::WeightRef::Unresolved { .. }))
                .count(),
            count,
            "identity normalization must not invent source parameters"
        );
        for residual in [
            ResidualKind::ParallelSharedNorm,
            ResidualKind::ParallelDualNorm,
        ] {
            let mut wrong = def.clone();
            wrong.layers[0].residual = residual;
            assert!(
                resolve(wrong, 4, 64)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("residual normalization")
            );
        }
        Ok(())
    }
    #[test]
    fn full_projection_query_key_norm_uses_distinct_q_and_k_widths() -> Result<()> {
        let mut def = definition();
        let query = tensor(&mut def.tensors, "original whole Q scale", &[16]);
        let key = tensor(&mut def.tensors, "original whole K scale", &[8]);
        causal(&mut def.layers[0]).query_key_norm = QueryKeyNorm::FullRms {
            query: query.clone(),
            key,
            epsilon: 1e-5,
        };
        let resolved = resolve(def.clone(), 4, 64)?;
        lower(&resolved, 2048, 4096)?;
        let scale = def.tensors.get_mut(&query).unwrap();
        scale.logical_shape = vec![4];
        scale.storage_shape = vec![4];
        assert!(
            resolve(def, 4, 64)
                .err()
                .unwrap()
                .to_string()
                .contains("entire actual projection width")
        );
        Ok(())
    }
    #[test]
    fn single_head_layer_normalization_requires_a_valid_epsilon() {
        let norms = BTreeMap::from([(
            0,
            SingleHeadLayerNorm::Key {
                scale: "key norm".into(),
                epsilon: 0.,
            },
        )]);
        let error = resolve_with_single_head_layer_norms(definition(), 4, 64, norms)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("centered per-head normalization requires finite positive epsilon"),
            "{error}"
        );
    }
    #[test]
    fn shared_dense_geometry_is_validated_before_build_and_retries() -> Result<()> {
        let mut wrong = definition();
        wrong.tensors.get_mut("query matrix").unwrap().logical_shape[0] = 15;
        wrong.tensors.get_mut("query matrix").unwrap().storage_shape[0] = 15;
        assert!(resolve(wrong, 4, 64).is_err());
        let mut wrong = definition();
        if let QkvWeights::Separate { key, .. } = &mut causal(&mut wrong.layers[0]).qkv {
            key.bias = Some("missing scale".into());
        } else {
            panic!("fixture uses separate projections");
        }
        assert!(resolve(wrong, 4, 64).is_err());
        let mut wrong = definition();
        tensor(&mut wrong.tensors, "unclaimed semantic branch", &[16]);
        assert!(resolve(wrong, 4, 64).is_err());
        let model = resolve(definition(), 4, 64)?;
        assert!(lower(&model, 1024, 1).is_err());
        assert!(lower(&model, 1, 4096).is_err());
        assert!(lower(&model, 1024, 4096).is_ok());
        Ok(())
    }
    #[test]
    fn context_selected_rotary_is_cold_lowered_from_effective_capacity_and_keeps_original_roles()
    -> Result<()> {
        let mut def = definition();
        causal(&mut def.layers[0]).rotary_width = Some(2);
        let short = tensor(&mut def.tensors, "original short factors", &[1]);
        let long = tensor(&mut def.tensors, "original long factors", &[1]);
        def.position = PositionEncoding::Rotary {
            base: 10000.,
            scale: 1.,
            layout: RotaryLayout::SplitHalves,
            factors: RotaryFactors::ContextSelected {
                short: short.clone(),
                long: long.clone(),
                original_context: std::num::NonZeroUsize::new(8).unwrap(),
            },
            cos_sin_scale: 1.7,
        };
        let module = DenseDecoder::new(resolve(def, 4, 64)?, 4096)?;
        assert_eq!(
            module
                .rotary_factor_bindings()
                .iter()
                .map(|b| b.name.as_str())
                .collect::<Vec<_>>(),
            [short.as_str(), long.as_str()]
        );
        for (cap, expected, unused) in [(6, &short, &long), (8, &short, &long), (12, &long, &short)]
        {
            let lowered = module.lower(std::num::NonZeroUsize::new(cap).unwrap())?;
            let rotary = lowered.rotaries[0].as_ref().unwrap();
            assert_eq!(rotary.factors.as_ref().unwrap().binding().name, *expected);
            assert_eq!(rotary.cos_sin_scale, 1.7);
            let product = CausalLMTask {
                options: crate::models::decoder::TaskOptions {
                    context_limit: std::num::NonZeroUsize::new(cap),
                    ..Default::default()
                },
            }
            .build(
                &module,
                Limits {
                    max_nodes: 1024,
                    max_inline_bytes: 4096,
                },
            )?;
            assert_eq!(product.max_sequence_length, cap);
            assert!(product.source_bindings.iter().any(|b| b.name == *unused));
            let emitted = product
                .graph
                .initializers()
                .iter()
                .filter(|(_, w)| matches!(w, nxrt_ir::WeightRef::Unresolved { .. }))
                .map(|(id, _)| product.graph.value(*id).name.as_deref().unwrap())
                .collect::<std::collections::BTreeSet<_>>();
            assert!(emitted.contains(expected.as_str()) && !emitted.contains(unused.as_str()));
        }
        let error = module
            .lower(std::num::NonZeroUsize::new(65).unwrap())
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("effective capacity 65") && error.contains("source_context 64"),
            "{error}"
        );
        Ok(())
    }
    include!("dense/position_history_tests.rs");
}

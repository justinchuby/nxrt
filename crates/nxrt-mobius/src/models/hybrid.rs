//! Reusable multi-stream hybrid topology; sources, state ABI and public names
//! belong to frontends/tasks. First computation policy is explicitly F32 over
//! dense valid-token sequences (no implicit padded recurrent mask semantics).
pub use crate::state::PleState;
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Module, OpBuilder, Parameter, Value},
    nn::{
        ConditionedNGram, GatedDeltaMixer, GatedDeltaMixerConfig, GatedDeltaMixerWeights,
        GatedResidual, GroupedRmsNorm, HeadwiseGateProjection, IndexedAttentionCache,
        IndexedSparseAttention, IndexedSparseAttentionConfig, IndexerStepInputs, Linear,
        PooledKeyIndexer, PooledKeyIndexerConfig, PooledKeyIndexerWeights, RoutedWithShared,
        ScaleConvention, StreamGeometry, StreamMixer, read_parameter_rows,
    },
    state::{GatedDeltaState, QsaIndexHistory},
};
use nxrt_ir::{Attribute, DataType, Dim};

use super::{
    fixed_attention::{CausalReader, Positions},
    hybrid_causal::HybridTaskGeometry,
};

// Every fixed layer receives the same contiguous position rows. Build the
// shared write offset and length only if a layer can read the whole prefix.
struct FixedRows<'a> {
    ids: &'a Value,
    prefix: Option<Positions>,
}
impl<'a> FixedRows<'a> {
    fn new(ids: &'a Value) -> Self {
        Self { ids, prefix: None }
    }
    fn prefix(&mut self, op: &mut OpBuilder<'_>) -> Result<&Positions> {
        Ok(match self.prefix {
            Some(ref prefix) => prefix,
            None => self.prefix.insert(Positions::new(op, self.ids)?),
        })
    }
}
fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("hybrid stream backbone: {detail}"))
}
fn extent(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .ok_or_else(|| invalid("positive projection extent must fit INT64"))
}
fn same_geometry(a: StreamGeometry, b: StreamGeometry) -> bool {
    a.streams() == b.streams() && a.hidden() == b.hidden() && a.lowrank() == b.lowrank()
}
/// Configured mathematical head geometry, not a family selector.
#[derive(Clone, Copy)]
pub struct IndexedMixerConfig {
    pub hidden: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub rotary_width: usize,
    pub norm_epsilon: f32,
    pub attention_scale: f32,
    pub token_budget: usize,
    pub indexer: PooledKeyIndexerConfig,
}
pub struct IndexedMixerWeights {
    /// One actual original matrix, interleaved Q/gate by head output rows.
    pub query_gate: Parameter,
    pub key: Parameter,
    pub value: Parameter,
    pub output: Parameter,
    pub query_norm: Parameter,
    pub key_norm: Parameter,
    pub indexer: PooledKeyIndexerWeights,
}
struct IndexedMixer {
    config: IndexedMixerConfig,
    query_gate: HeadwiseGateProjection,
    key: Linear,
    value: Linear,
    output: Linear,
    query_norm: GroupedRmsNorm,
    key_norm: GroupedRmsNorm,
    attention: IndexedSparseAttention,
    query_width: usize,
    kv_width: usize,
}
impl IndexedMixer {
    fn new(config: IndexedMixerConfig, weights: IndexedMixerWeights) -> Result<Self> {
        let query_width = extent(config.query_heads, config.head_width)?;
        let kv_width = extent(config.kv_heads, config.head_width)?;
        if config.hidden == 0
            || i64::try_from(config.hidden).is_err()
            || config.rotary_width == 0
            || !config.rotary_width.is_multiple_of(2)
            || config.rotary_width > config.head_width
            || config.indexer.hidden != config.hidden
            || config.indexer.rotary_width != config.rotary_width
            || config.indexer.dtype != DataType::Float32
        {
            return Err(invalid(
                "indexed mixer requires actual positive hidden/head geometry, even partial rotary width and matching explicit F32 indexer",
            ));
        }
        let linear = |parameter: Parameter, rows: usize, input: usize| -> Result<Linear> {
            let module = Linear::new(parameter, None, DataType::Float32)?;
            if module.input_width() != input || module.output_width() != rows {
                return Err(invalid(format!(
                    "indexed original projection requires [{rows},{input}]"
                )));
            }
            Ok(module)
        };
        let query_gate = HeadwiseGateProjection::new(
            linear(
                weights.query_gate,
                query_width
                    .checked_mul(2)
                    .filter(|&n| i64::try_from(n).is_ok())
                    .ok_or_else(|| invalid("Q/gate projection extent overflow"))?,
                config.hidden,
            )?,
            config.query_heads,
            config.head_width,
        )?;
        let key = linear(weights.key, kv_width, config.hidden)?;
        let value = linear(weights.value, kv_width, config.hidden)?;
        let output = linear(weights.output, config.hidden, query_width)?;
        for scale in [&weights.query_norm, &weights.key_norm] {
            let count = scale
                .binding()
                .logical_shape
                .iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b));
            if count != Some(config.head_width) {
                return Err(invalid(
                    "indexed effective per-head RMS scale must have exactly head_width elements",
                ));
            }
        }
        let query_norm = GroupedRmsNorm::new(
            weights.query_norm,
            config.head_width,
            config.norm_epsilon,
            ScaleConvention::Effective,
        )?;
        let key_norm = GroupedRmsNorm::new(
            weights.key_norm,
            config.head_width,
            config.norm_epsilon,
            ScaleConvention::Effective,
        )?;
        let indexer = PooledKeyIndexer::new(config.indexer, weights.indexer)?;
        let attention = IndexedSparseAttention::new(
            indexer,
            IndexedSparseAttentionConfig {
                query_heads: config.query_heads,
                kv_heads: config.kv_heads,
                head_width: config.head_width,
                token_budget: config.token_budget,
                attention_scale: config.attention_scale,
            },
        )?;
        Ok(Self {
            config,
            query_gate,
            key,
            value,
            output,
            query_norm,
            key_norm,
            attention,
            query_width,
            kv_width,
        })
    }
    fn rotary(
        &self,
        op: &mut OpBuilder<'_>,
        input: &Value,
        cos: &Value,
        sin: &Value,
    ) -> Result<Value> {
        let r = self.config.rotary_width as i64;
        let slice = |op: &mut OpBuilder<'_>, x: &Value, start: i64, end: i64| {
            op.onnx(
                "Slice",
                &[
                    x.into(),
                    Input::Ints(&[start]),
                    Input::Ints(&[end]),
                    Input::Ints(&[-1]),
                ],
                &[],
            )
        };
        let rotating = slice(op, input, 0, r)?;
        let left = slice(op, &rotating, 0, r / 2)?;
        let right = slice(op, &rotating, r / 2, r)?;
        let right = op.unary("Neg", &right)?;
        let rotated = op.onnx(
            "Concat",
            &[(&right).into(), (&left).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let (cos, sin) = op.rotary_head_views(cos, sin)?;
        let a = op.mul(&rotating, &cos)?;
        let b = op.mul(&rotated, &sin)?;
        let rotary = op.add(&a, &b)?;
        if self.config.rotary_width == self.config.head_width {
            return Ok(rotary);
        }
        let rest = slice(op, input, r, self.config.head_width as i64)?;
        op.onnx(
            "Concat",
            &[(&rotary).into(), (&rest).into()],
            &[("axis", Attribute::Int(-1))],
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        hidden: Value,
        cos: &Value,
        sin: &Value,
        layout: &QueryLayout,
        state: IndexedLayerState,
        fixed: Option<&mut FixedRows<'_>>,
    ) -> Result<IndexedStep> {
        let projected = self.query_gate.forward(op, hidden.clone())?;
        let query = self.query_norm.forward(op, projected.query)?;
        let key = self.key.forward(op, hidden.clone())?;
        let key = op.reshape_to(
            &key,
            &[
                0,
                0,
                self.config.kv_heads as i64,
                self.config.head_width as i64,
            ],
        )?;
        let key = self.key_norm.forward(op, key)?;
        let query = self.rotary(op, &query, cos, sin)?;
        let key = self.rotary(op, &key, cos, sin)?;
        let query = op.reshape_to(&query, &[0, 0, self.query_width as i64])?;
        let key = op.reshape_to(&key, &[0, 0, self.kv_width as i64])?;
        let value = self.value.forward(op, hidden.clone())?;
        let (context, state, diagnostics, raw) = if let QueryLayout::FixedDense { capacity } =
            layout
            && self.attention.all_groups_visible(*capacity)
            && let Some(rows) = fixed
        {
            // A right-padded chunk still writes U physical rows. Earlier
            // queries cannot see its suffix. Only the accepted prefix advances
            // the caller's cursor, so the next write replaces tentative rows.
            let prefix = rows.prefix(op)?;
            let (context, cache) = CausalReader {
                heads: self.config.query_heads,
                kv_heads: self.config.kv_heads,
                head_width: self.config.head_width,
                value_width: self.config.head_width,
                left: None,
                scale: Some(self.config.attention_scale),
                softcap: None,
            }
            .forward_state(
                op,
                crate::nn::ProjectionValues { query, key, value },
                prefix,
                state.cache.declared()?,
                None,
            )?;
            (
                context,
                IndexedLayerState {
                    cache: IndexedAttentionCache::Declared(cache),
                    ..state
                },
                None,
                None,
            )
        } else {
            let QueryLayout::Indexed { counts, contiguous } = layout else {
                return Err(invalid(
                    "fixed dense attention requires fixed rows and an all-visible context",
                ));
            };
            let index = state
                .index
                .ok_or_else(|| invalid("indexed attention requires pool and tail feedback"))?;
            let attention = self.attention.forward_with_context(
                op,
                IndexerStepInputs {
                    hidden,
                    cos: cos.clone(),
                    sin: sin.clone(),
                    boundary_counts: counts.clone(),
                    tail: index.tail,
                    pooled_keys: index.pool,
                },
                [&query, &key, &value],
                state.cache,
                contiguous.as_ref().map(|(capacity, end)| (*capacity, end)),
                fixed.map(|rows| rows.ids),
            )?;
            (
                attention.context,
                IndexedLayerState {
                    cache: attention.cache,
                    index: Some(attention.index),
                },
                attention.selection.map(|selection| IndexedDiagnostics {
                    physical_indices: selection.physical_indices,
                    visibility: selection.visibility,
                    raw_groups: attention.indexer_raw_groups,
                    raw_states: attention.indexer_raw_states.clone(),
                    query_counts: selection.query_counts,
                    sequence_starts: selection.sequence_starts,
                }),
                Some(attention.indexer_raw_states),
            )
        };
        let gate = op.reshape_to(&projected.gate, &[0, 0, self.query_width as i64])?;
        let gate = op.unary("Sigmoid", &gate)?;
        let gated = op.mul(&context, &gate)?;
        let output = self.output.forward(op, gated)?;
        Ok(IndexedStep {
            output,
            state,
            diagnostics,
            raw,
        })
    }
}
/// Construction seals matching config and module; callers cannot pair a module
/// with unrelated state geometry after validation.
pub struct HybridMixer {
    inner: Mixer,
}
struct IndexedStep {
    output: Value,
    state: IndexedLayerState,
    diagnostics: Option<IndexedDiagnostics>,
    raw: Option<Value>,
}

enum Mixer {
    GatedDelta {
        module: Box<GatedDeltaMixer>,
        config: GatedDeltaMixerConfig,
    },
    Indexed(Box<IndexedMixer>),
}
impl HybridMixer {
    pub fn gated_delta(
        config: GatedDeltaMixerConfig,
        weights: GatedDeltaMixerWeights,
    ) -> Result<Self> {
        if config.dtype != DataType::Float32 {
            return Err(invalid(
                "hybrid first profile requires explicit F32 GDN computation",
            ));
        }
        Ok(Self {
            inner: Mixer::GatedDelta {
                module: Box::new(GatedDeltaMixer::new(config, weights)?),
                config,
            },
        })
    }
    pub fn indexed(config: IndexedMixerConfig, weights: IndexedMixerWeights) -> Result<Self> {
        Ok(Self {
            inner: Mixer::Indexed(Box::new(IndexedMixer::new(config, weights)?)),
        })
    }
    fn hidden(&self) -> usize {
        match &self.inner {
            Mixer::GatedDelta { config, .. } => config.hidden,
            Mixer::Indexed(m) => m.config.hidden,
        }
    }
}
pub struct IndexedState {
    /// Task-declared feedback, or caller-owned K/V for standalone append graphs.
    pub cache: IndexedAttentionCache,
    pub pooled_keys: Value,
    pub tail: Value,
}
pub(super) struct IndexedLayerState {
    pub(super) cache: IndexedAttentionCache,
    pub(super) index: Option<QsaIndexHistory>,
}

pub enum MixerState<I = IndexedState> {
    GatedDelta(GatedDeltaState),
    Indexed(I),
}

pub struct HybridLayerState<I = IndexedState> {
    pub mixer: MixerState<I>,
    pub ple: Option<PleState>,
}

impl<I> HybridLayerState<I> {
    fn map_index<J>(self, map: impl FnOnce(I) -> J) -> HybridLayerState<J> {
        HybridLayerState {
            mixer: match self.mixer {
                MixerState::GatedDelta(state) => MixerState::GatedDelta(state),
                MixerState::Indexed(state) => MixerState::Indexed(map(state)),
            },
            ple: self.ple,
        }
    }
}
pub struct IndexedDiagnostics {
    pub physical_indices: Value,
    pub visibility: Value,
    pub raw_groups: Value,
    pub raw_states: Value,
    pub query_counts: Value,
    pub sequence_starts: Value,
}
pub struct HybridLayerVerifyTrace {
    pub gdn_trajectory: Option<Value>,
    pub gdn_conv_in: Option<Value>,
    pub ple_conv_in: Option<Value>,
    pub qsa_tail_in: Option<Value>,
}
pub enum HybridDiagnostics {
    GatedDelta { trajectory: Option<Value> },
    Indexed(IndexedDiagnostics),
}
pub struct HybridLayer {
    geometry: StreamGeometry,
    attention_residual: GatedResidual,
    mixer: HybridMixer,
    feed_forward_residual: GatedResidual,
    feed_forward: RoutedWithShared,
    ple: Option<ConditionedNGram>,
}
impl HybridLayer {
    pub fn new(
        geometry: StreamGeometry,
        attention_residual: GatedResidual,
        mixer: HybridMixer,
        feed_forward_residual: GatedResidual,
        feed_forward: RoutedWithShared,
        ple: Option<ConditionedNGram>,
    ) -> Result<Self> {
        if !same_geometry(geometry, attention_residual.geometry())
            || !same_geometry(geometry, feed_forward_residual.geometry())
            || attention_residual.compute_dtype() != DataType::Float32
            || feed_forward_residual.compute_dtype() != DataType::Float32
            || mixer.hidden() != geometry.hidden()
            || feed_forward.hidden_width() != geometry.hidden()
            || ple.as_ref().is_some_and(|m| {
                m.hidden_width() != geometry.hidden() || m.stream_count() != geometry.streams()
            })
        {
            return Err(invalid(
                "all residual, mixer, shared/routed and PLE modules must match one validated stream/hidden geometry and explicit F32 policy",
            ));
        }
        Ok(Self {
            geometry,
            attention_residual,
            mixer,
            feed_forward_residual,
            feed_forward,
            ple,
        })
    }
    pub(crate) fn geometry(&self) -> StreamGeometry {
        self.geometry
    }

    pub(super) fn validate_task_geometry(&self, g: &HybridTaskGeometry) -> Result<()> {
        let matches_mixer = match &self.mixer.inner {
            Mixer::Indexed(m) => {
                m.config.kv_heads == g.kv_heads
                    && m.config.head_width == g.key_width
                    && m.config.head_width == g.value_width
                    && m.config.rotary_width == g.rope_width
                    && m.config.indexer.head_width == g.index_width
                    && m.config.indexer.group_size == g.compression
            }
            Mixer::GatedDelta { module, config } => {
                config.core.key_heads == g.linear_key_heads
                    && config.core.key_width == g.linear_key_width
                    && config.core.value_heads == g.linear_value_heads
                    && config.core.value_width == g.linear_value_width
                    && module.convolution_history_width() + 1 == g.convolution_kernel
            }
        };
        if self.geometry.hidden() != g.hidden
            || self.geometry.streams() != g.streams
            || !matches_mixer
        {
            return Err(invalid(
                "task port geometry must match the validated layer mixer and residual streams",
            ));
        }
        Ok(())
    }

    pub(super) fn is_indexed(&self) -> bool {
        matches!(&self.mixer.inner, Mixer::Indexed(_))
    }

    pub(crate) fn fixed_qsa_eligible(&self, ceiling: usize) -> bool {
        match &self.mixer.inner {
            Mixer::Indexed(module) => module.attention.all_groups_visible(ceiling),
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_indexed(
        &self,
        op: &mut OpBuilder<'_>,
        hyper: Value,
        cos: &Value,
        sin: &Value,
        boundary_counts: &QueryLayout,
        state: IndexedLayerState,
        fixed_positions: Option<&Value>,
    ) -> Result<(Value, IndexedLayerState)> {
        let residual = self.attention_residual.forward(op, hyper)?;
        let (mixed, next_state) = match &self.mixer.inner {
            Mixer::Indexed(module) => {
                let step = module.forward(
                    op,
                    residual.mixed,
                    cos,
                    sin,
                    boundary_counts,
                    state,
                    fixed_positions.map(FixedRows::new).as_mut(),
                )?;
                (step.output, step.state)
            }
            _ => {
                return Err(invalid(
                    "MTP layer requires an indexed QSA mixer, not a recurrent mixer",
                ));
            }
        };
        let hyper = residual.context.combine(op, mixed)?;
        let residual = self.feed_forward_residual.forward(op, hyper)?;
        let mixed = self.feed_forward.forward(op, residual.mixed)?;
        let hyper = residual.context.combine(op, mixed)?;
        Ok((hyper, next_state))
    }
}
pub struct HybridBackbone {
    geometry: StreamGeometry,
    embedding: Parameter,
    layers: Vec<HybridLayer>,
    head: StreamMixer,
}
/// A dense fixed bank reads its prefix from the actual positions. Only an
/// indexed bank needs the compression boundaries and logical end coordinate.
pub(super) enum QueryLayout {
    FixedDense {
        capacity: usize,
    },
    Indexed {
        counts: Value,
        contiguous: Option<(usize, Value)>,
    },
}

pub struct HybridInputs<I = IndexedState, B = Value> {
    /// True text IDs, not physical-position placeholders.
    pub token_ids: Value,
    /// Actual shared mRoPE producer outputs [B or1,S,R].
    pub cos: Value,
    pub sin: Value,
    /// Actual full compression-mask boundaries, never RoPE positions.
    pub boundary_counts: B,
    pub states: Vec<HybridLayerState<I>>,
}
pub struct HybridOutputs<I = IndexedState> {
    pub hidden: Value,
    /// Pre-head multi-stream residual `[B, S, streams * hidden]` (consumed by Qwen4 Native MTP).
    pub stream_hidden: Value,
    /// Per-layer features selected by the task's hidden tap source.
    pub tap_hiddens: Vec<(usize, Value)>,
    pub states: Vec<HybridLayerState<I>>,
    pub diagnostics: Vec<HybridDiagnostics>,
    /// Per-layer raw step traces for zero-replay speculative verify rollback.
    pub verify_traces: Vec<HybridLayerVerifyTrace>,
}
impl HybridBackbone {
    /// Declare a layer's gated-delta feedback, with convolution then matrix port names.
    pub fn gated_delta_state_input(
        &self,
        graph: &mut GraphBuilder,
        layer: usize,
        group: &str,
        ports: [(&str, &str); 2],
        batch: Dim,
    ) -> Result<GatedDeltaState> {
        match self.layers.get(layer).map(|layer| &layer.mixer.inner) {
            Some(Mixer::GatedDelta { module, .. }) => {
                module.declare_state(graph, group, ports, Some(layer), batch)
            }
            _ => Err(invalid(format!(
                "layer {layer} has no gated-delta mixer; declare feedback for a gated-delta layer"
            ))),
        }
    }

    /// Declare a layer's PLE feedback, with token IDs then convolution port names.
    pub fn ple_state_input(
        &self,
        graph: &mut GraphBuilder,
        layer: usize,
        group: &str,
        ports: [(&str, &str); 2],
        batch: Dim,
    ) -> Result<PleState> {
        let module = self
            .layers
            .get(layer)
            .and_then(|layer| layer.ple.as_ref())
            .ok_or_else(|| {
                invalid(format!(
                    "layer {layer} has no PLE; declare histories only for a layer with PLE"
                ))
            })?;
        module.declare_state(graph, layer, group, ports, batch)
    }

    pub(crate) fn layers(
        &self,
    ) -> impl ExactSizeIterator<Item = (bool, Option<&ConditionedNGram>)> {
        self.layers
            .iter()
            .map(|layer| (layer.is_indexed(), layer.ple.as_ref()))
    }

    pub(crate) fn embedding(&self) -> &Parameter {
        &self.embedding
    }

    pub(super) fn validate_task_geometry(&self, geometry: &HybridTaskGeometry) -> Result<()> {
        self.layers
            .iter()
            .try_for_each(|layer| layer.validate_task_geometry(geometry))
    }

    pub fn new(
        geometry: StreamGeometry,
        embedding: Parameter,
        layers: Vec<HybridLayer>,
        head: StreamMixer,
    ) -> Result<Self> {
        embedding.validate_geometry()?;
        let shape = &embedding.binding().logical_shape;
        if shape.len() != 2
            || shape.iter().any(|&n| i64::try_from(n).is_err())
            || shape[0] == 0
            || shape[1] != geometry.hidden()
            || layers.is_empty()
            || layers.iter().any(|l| !same_geometry(l.geometry, geometry))
            || !same_geometry(head.geometry(), geometry)
            || head.compute_dtype() != DataType::Float32
        {
            return Err(invalid(
                "backbone requires original nonempty [vocabulary,hidden] embedding, nonempty matching layers and final F32 stream mixer",
            ));
        }
        Ok(Self {
            geometry,
            embedding,
            layers,
            head,
        })
    }
    fn validate(
        &self,
        op: &OpBuilder<'_>,
        input: &HybridInputs<IndexedLayerState, QueryLayout>,
        fixed_cache: bool,
    ) -> Result<()> {
        if input.states.len() != self.layers.len() {
            return Err(invalid("state vector must match every actual layer"));
        }
        // Complete origin census precedes even the first input-dependent node.
        for v in [&input.token_ids, &input.cos, &input.sin] {
            op.type_info(v)?;
        }
        if let QueryLayout::Indexed { counts, contiguous } = &input.boundary_counts {
            op.type_info(counts)?;
            if let Some((_, end)) = contiguous {
                op.type_info(end)?;
            }
        }
        for state in &input.states {
            match &state.mixer {
                MixerState::GatedDelta(s) => {
                    let (history, matrix) = s.operands()?;
                    op.type_info(history)?;
                    op.type_info(matrix)?;
                }
                MixerState::Indexed(s) => {
                    let [key, value] = s.cache.operands();
                    op.type_info(key)?;
                    op.type_info(value)?;
                    if let Some(index) = &s.index {
                        op.type_info(index.pool.value())?;
                        op.type_info(index.tail.value())?;
                    }
                }
            }
        }
        let ids = op
            .type_info(&input.token_ids)?
            .ok_or_else(|| invalid("true IDs require actual rank/type"))?;
        if ids.dtype != DataType::Int64
            || ids.rank() != 2
            || ids.shape.iter().any(|d| d.as_const() == Some(0))
        {
            return Err(invalid(
                "dense valid-token profile requires nonempty INT64 true IDs[B,S]",
            ));
        }
        let tensor = |value: &Value,
                      dtype: DataType,
                      rank: usize,
                      last: Option<i64>|
         -> Result<()> {
            let ty = op
                .type_info(value)?
                .ok_or_else(|| invalid("state requires actual rank/type"))?;
            if ty.dtype != dtype
                || ty.rank() != rank
                || ty.shape[0] != ids.shape[0]
                || last.is_some_and(|w| ty.shape.last().and_then(|d| d.as_const()) != Some(w))
            {
                return Err(invalid(
                    "actual state dtype/rank/batch/final geometry disagrees with declared module",
                ));
            }
            Ok(())
        };
        for (layer, state) in self.layers.iter().zip(&input.states) {
            match (&layer.mixer.inner, &state.mixer) {
                (Mixer::GatedDelta { module, config }, MixerState::GatedDelta(state)) => {
                    let (history, matrix) = state.operands()?;
                    tensor(
                        history,
                        DataType::Float32,
                        3,
                        Some(module.convolution_history_width() as i64),
                    )?;
                    tensor(
                        matrix,
                        DataType::Float32,
                        4,
                        Some(config.core.value_width as i64),
                    )?;
                    let conv = op.type_info(history)?.expect("validated");
                    let rec = op.type_info(matrix)?.expect("validated");
                    let channels = config.core.key_heads * config.core.key_width * 2
                        + config.core.value_heads * config.core.value_width;
                    if conv.shape[1].as_const() != Some(channels as i64)
                        || rec.shape[1].as_const() != Some(config.core.value_heads as i64)
                        || rec.shape[2].as_const() != Some(config.core.key_width as i64)
                    {
                        return Err(invalid(
                            "GDN original stored conv or grouped recurrent state axes disagree",
                        ));
                    }
                }
                (Mixer::Indexed(module), MixerState::Indexed(state)) => {
                    let c = module.config;
                    let [key, value] = state.cache.operands();
                    tensor(key, DataType::Float32, 4, Some(c.head_width as i64))?;
                    tensor(value, DataType::Float32, 4, Some(c.head_width as i64))?;
                    let key = op.type_info(key)?.expect("validated");
                    let value = op.type_info(value)?.expect("validated");
                    if key.shape != value.shape
                        || key.shape[1].as_const() != Some(c.kv_heads as i64)
                    {
                        return Err(invalid("indexed actual K/V geometry disagrees"));
                    }
                    if let Some(index) = &state.index {
                        tensor(
                            index.pool.value(),
                            DataType::Float32,
                            3,
                            Some(c.indexer.head_width as i64),
                        )?;
                        tensor(
                            index.tail.value(),
                            DataType::Float32,
                            3,
                            Some((c.indexer.head_width + 2 * c.rotary_width) as i64),
                        )?;
                        let tail = op.type_info(index.tail.value())?.expect("validated");
                        if tail.shape[1].as_const() != Some(c.indexer.group_size as i64) {
                            return Err(invalid("indexed raw-tail geometry disagrees"));
                        }
                    }
                    for position in [&input.cos, &input.sin] {
                        let ty = op
                            .type_info(position)?
                            .ok_or_else(|| invalid("mRoPE producer requires actual shape"))?;
                        if ty.dtype != DataType::Float32
                            || ty.rank() != 3
                            || (ty.shape[0] != ids.shape[0] && ty.shape[0].as_const() != Some(1))
                            || ty.shape[1] != ids.shape[1]
                            || ty.shape[2].as_const() != Some(c.rotary_width as i64)
                        {
                            return Err(invalid(
                                "actual mRoPE cosine/sine must be F32[B or1,S,rotary_width]",
                            ));
                        }
                    }
                    match &input.boundary_counts {
                        QueryLayout::FixedDense { capacity } => {
                            if state.index.is_some()
                                || !fixed_cache
                                || !module.attention.all_groups_visible(*capacity)
                            {
                                return Err(invalid(
                                    "omitting compression boundaries requires a fixed all-visible bank",
                                ));
                            }
                        }
                        QueryLayout::Indexed { counts, .. } => {
                            if state.index.is_none() {
                                return Err(invalid(
                                    "indexed layout requires pool and tail histories",
                                ));
                            }
                            let counts = op.type_info(counts)?.ok_or_else(|| {
                                invalid("compression boundaries require actual type")
                            })?;
                            match c.indexer.count_layout {
                                crate::nn::CompressionCountLayout::Batched
                                    if counts.dtype == DataType::Int64
                                        && counts.rank() == 2
                                        && counts.shape[0] == ids.shape[0] =>
                                {
                                    if let (Some(l), Some(s)) =
                                        (counts.shape[1].as_const(), ids.shape[1].as_const())
                                        && l <= s
                                    {
                                        return Err(invalid("full boundaries require S+1 entries"));
                                    }
                                }
                                crate::nn::CompressionCountLayout::Packed
                                    if counts.dtype == DataType::Int64
                                        && counts.rank() == 1
                                        && ids.shape[0].as_const() == Some(1) =>
                                {
                                    if let (Some(l), Some(s)) =
                                        (counts.shape[0].as_const(), ids.shape[1].as_const())
                                        && l <= s
                                    {
                                        return Err(invalid(
                                            "packed full boundaries require S+1 entries",
                                        ));
                                    }
                                }
                                _ => {
                                    return Err(invalid(
                                        "actual compression boundary layout disagrees with indexer",
                                    ));
                                }
                            }
                        }
                    }
                }
                _ => {
                    return Err(invalid(
                        "actual layer state kind disagrees with mixer; no implicit seed/fallback",
                    ));
                }
            }
            match (&layer.ple, &state.ple) {
                (None, None) => {}
                (Some(module), Some(state)) => module.check_history(op, state, &ids.shape[0])?,
                _ => {
                    return Err(invalid(
                        "PLE module needs both actual histories, and non-PLE layer accepts neither",
                    ));
                }
            }
        }
        Ok(())
    }
}
/// Feature exported for each requested block, in the order declared by the task.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HiddenTapSource {
    /// Residual at block entry, averaged over parallel streams.
    #[default]
    LayerInput,
    /// Learned mix after any per-layer embedding, before the attention or recurrent operation.
    AttentionInput,
}

impl Module for HybridBackbone {
    type Inputs = HybridInputs;
    type Outputs = HybridOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: HybridInputs) -> Result<HybridOutputs> {
        let next = self.forward_with_options(
            op,
            HybridInputs {
                token_ids: input.token_ids,
                cos: input.cos,
                sin: input.sin,
                boundary_counts: QueryLayout::Indexed {
                    counts: input.boundary_counts,
                    contiguous: None,
                },
                states: input
                    .states
                    .into_iter()
                    .map(|layer| {
                        layer.map_index(|state| IndexedLayerState {
                            cache: state.cache,
                            index: Some(QsaIndexHistory::external(state.pooled_keys, state.tail)),
                        })
                    })
                    .collect(),
            },
            None,
            None,
            None,
            &[],
            HiddenTapSource::LayerInput,
            false,
        )?;
        Ok(HybridOutputs {
            hidden: next.hidden,
            stream_hidden: next.stream_hidden,
            tap_hiddens: next.tap_hiddens,
            states: next
                .states
                .into_iter()
                .map(|layer| {
                    layer.map_index(|state| {
                        // Public HybridInputs always supply an indexed layout.
                        let index = state.index.expect("validated indexed layout");
                        IndexedState {
                            cache: state.cache,
                            pooled_keys: index.pool.value().clone(),
                            tail: index.tail.value().clone(),
                        }
                    })
                })
                .collect(),
            diagnostics: next.diagnostics,
            verify_traces: next.verify_traces,
        })
    }
}
impl HybridBackbone {
    /// Largest contiguous context for which every indexed layer can omit
    /// its index history. A backbone without indexed layers has no QSA profile.
    pub fn fixed_qsa_limit(&self) -> Option<usize> {
        self.layers
            .iter()
            .filter_map(|layer| match &layer.mixer.inner {
                Mixer::Indexed(module) => Some(module.attention.all_visible_limit()),
                _ => None,
            })
            .min()
    }

    pub fn fixed_qsa_eligible(&self, ceiling: usize) -> bool {
        self.fixed_qsa_limit().is_some_and(|limit| ceiling <= limit)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_with_options(
        &self,
        op: &mut OpBuilder<'_>,
        input: HybridInputs<IndexedLayerState, QueryLayout>,
        fixed_positions: Option<&Value>,
        valid_tokens: Option<&Value>,
        valid_prefix: Option<crate::nn::GatedDeltaValidPrefix<'_>>,
        tap_layers: &[usize],
        tap_source: HiddenTapSource,
        record_verify_trajectories: bool,
    ) -> Result<HybridOutputs<IndexedLayerState>> {
        self.validate(op, &input, fixed_positions.is_some())?;
        let embedding = op.with_scope("model/embed_tokens", |op| {
            read_parameter_rows(op, &self.embedding, &input.token_ids, DataType::Float32)
        })?;
        let mut hyper = op.with_scope("model/embed_tokens", |op| {
            op.onnx(
                "Tile",
                &[
                    (&embedding).into(),
                    Input::Ints(&[1, 1, self.geometry.streams() as i64]),
                ],
                &[],
            )
        })?;
        let mut states = Vec::with_capacity(self.layers.len());
        let mut diagnostics = Vec::with_capacity(self.layers.len());
        let mut tap_hiddens = Vec::with_capacity(tap_layers.len());
        let mut verify_traces = Vec::with_capacity(self.layers.len());
        let mut fixed = fixed_positions.map(FixedRows::new);
        for (layer_idx, (layer, state)) in self.layers.iter().zip(input.states).enumerate() {
            let capture = tap_layers.contains(&layer_idx);
            if capture && tap_source == HiddenTapSource::LayerInput {
                let split = op.grouped_view(
                    &hyper,
                    3,
                    self.geometry.streams() as i64,
                    self.geometry.hidden() as i64,
                )?;
                let collapsed = op.onnx(
                    "ReduceMean",
                    &[(&split).into(), Input::Ints(&[2])],
                    &[("keepdims", Attribute::Int(0))],
                )?;
                tap_hiddens.push((layer_idx, collapsed));
            }
            let (
                next_hyper,
                mixer,
                ple,
                diagnostic,
                gdn_trajectory,
                gdn_conv_in,
                ple_conv_in,
                qsa_tail_in,
            ) = op.with_scope(format!("model/layers.{layer_idx}"), |op| {
                let mut hyper = hyper.clone();
                let (ple, ple_conv_in) = match (&layer.ple, state.ple) {
                    (Some(module), Some(state)) => {
                        let result = op.with_scope("ple", |op| {
                            module.forward_with_state(
                                op,
                                hyper.clone(),
                                input.token_ids.clone(),
                                state,
                                valid_tokens,
                            )
                        })?;
                        hyper = op.add(&hyper, &result.additive)?;
                        let conv_in = record_verify_trajectories.then_some(result.raw_conv_in);
                        (Some(result.next), conv_in)
                    }
                    (None, None) => (None, None),
                    _ => return Err(invalid("private PLE state shape changed after preflight")),
                };
                let residual = op.with_scope("input_layernorm", |op| {
                    layer.attention_residual.forward(op, hyper)
                })?;
                if capture && tap_source == HiddenTapSource::AttentionInput {
                    tap_hiddens.push((layer_idx, residual.mixed.clone()));
                }
                let (mixed, mixer, diagnostic, gdn_trajectory, gdn_conv_in, qsa_tail_in) =
                    match (&layer.mixer.inner, state.mixer) {
                        (Mixer::GatedDelta { module, .. }, MixerState::GatedDelta(state)) => {
                            let result = op.with_scope("linear_attn", |op| {
                                module.forward_with_options(
                                    op,
                                    residual.mixed,
                                    &state,
                                    valid_prefix,
                                    record_verify_trajectories,
                                )
                            })?;
                            let traj = result.trajectory.clone();
                            let conv_in = record_verify_trajectories.then_some(result.raw_qkv);
                            (
                                result.output,
                                MixerState::GatedDelta(result.state),
                                Some(HybridDiagnostics::GatedDelta {
                                    trajectory: result.trajectory,
                                }),
                                traj,
                                conv_in,
                                None,
                            )
                        }
                        (Mixer::Indexed(module), MixerState::Indexed(state)) => {
                            let step = op.with_scope("self_attn", |op| {
                                module.forward(
                                    op,
                                    residual.mixed,
                                    &input.cos,
                                    &input.sin,
                                    &input.boundary_counts,
                                    state,
                                    fixed.as_mut(),
                                )
                            })?;
                            let tail_in = if record_verify_trajectories {
                                step.raw
                            } else {
                                None
                            };
                            (
                                step.output,
                                MixerState::Indexed(step.state),
                                step.diagnostics.map(HybridDiagnostics::Indexed),
                                None,
                                None,
                                tail_in,
                            )
                        }
                        _ => {
                            return Err(invalid(
                                "private mixer state kind changed after preflight",
                            ));
                        }
                    };
                let hyper = residual.context.combine(op, mixed)?;
                let residual = op.with_scope("post_attention_layernorm", |op| {
                    layer.feed_forward_residual.forward(op, hyper)
                })?;
                let mixed =
                    op.with_scope("mlp", |op| layer.feed_forward.forward(op, residual.mixed))?;
                let hyper = residual.context.combine(op, mixed)?;
                Ok((
                    hyper,
                    mixer,
                    ple,
                    diagnostic,
                    gdn_trajectory,
                    gdn_conv_in,
                    ple_conv_in,
                    qsa_tail_in,
                ))
            })?;
            hyper = next_hyper;
            states.push(HybridLayerState { mixer, ple });
            diagnostics.extend(diagnostic);
            verify_traces.push(HybridLayerVerifyTrace {
                gdn_trajectory,
                gdn_conv_in,
                ple_conv_in,
                qsa_tail_in,
            });
        }
        let stream_hidden = hyper.clone();
        Ok(HybridOutputs {
            hidden: op.with_scope("model/norm", |op| self.head.forward(op, hyper))?,
            stream_hidden,
            tap_hiddens,
            states,
            diagnostics,
            verify_traces,
        })
    }
}

//! Dense-valid batch-one text task for a reusable hybrid backbone.
//! Ports and canonical state contracts are authored here, not in nn modules.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, Value},
    component::TensorBinding,
    models::{decoder::BuiltModel, hybrid::*},
    nn::{IndexedAttentionCache, Linear},
    state::{GatedDeltaState, KvCache, KvSpec, ModelSlot, QsaIndexHistory},
};
use nxrt_ir::{Attribute, DataType, TensorData};
use nxrt_metadata::{
    DecoderAbi, KvCacheLayout, KvNamedLayout, SequenceInputKind, StateAliasing, StateUpdate,
};
use std::{collections::BTreeSet, num::NonZeroUsize};
fn invalid(s: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("hybrid causal task: {s}"))
}
#[derive(Clone, Copy)]
pub(super) enum IndexedCacheProfile {
    Append,
    FixedSparse,
    FixedDense,
}

impl IndexedCacheProfile {
    // Dense fixed banks can omit index history only when every complete
    // group fits the model's selection budget throughout this capacity.
    pub(super) fn select(context: usize, dense: bool, sparse: bool) -> Self {
        if context == 0 || i64::try_from(context).is_err() {
            return Self::Append;
        }
        if dense {
            Self::FixedDense
        } else if sparse {
            Self::FixedSparse
        } else {
            Self::Append
        }
    }
    pub(super) fn fixed(self) -> bool {
        !matches!(self, Self::Append)
    }
}

impl IndexedCacheProfile {
    pub(super) fn queries(
        self,
        op: &mut crate::builder::OpBuilder<'_>,
        context: usize,
        ids: &Value,
        positions: &Value,
        first_key: Option<&Value>,
        valid_tokens: Option<&Value>,
    ) -> Result<QueryLayout> {
        if matches!(self, Self::FixedDense) {
            return Ok(QueryLayout::FixedDense { capacity: context });
        }
        let fixed_sparse_qsa = matches!(self, Self::FixedSparse);
        let (length, _) = query_length(op, ids)?;
        let start = if fixed_sparse_qsa {
            let start = op.onnx(
                "Gather",
                &[positions.into(), Input::I64(0)],
                &[("axis", Attribute::Int(1))],
            )?;
            op.onnx("Squeeze", &[(&start).into(), Input::Ints(&[0])], &[])?
        } else if let Some(key) = first_key {
            let shape = op.shape(key)?;
            op.onnx(
                "Gather",
                &[(&shape).into(), Input::I64(2)],
                &[("axis", Attribute::Int(0))],
            )?
        } else {
            op.literal_value(Input::I64(0))?
        };
        let total = if !fixed_sparse_qsa && first_key.is_some() {
            op.add(&start, &length)?
        } else {
            length.clone()
        };
        let counts = if fixed_sparse_qsa {
            let extent = op.onnx("Add", &[(&length).into(), Input::I64(1)], &[])?;
            let local = op.onnx(
                "Range",
                &[Input::I64(0), (&extent).into(), Input::I64(1)],
                &[],
            )?;
            let local = if let Some(vt) = valid_tokens {
                op.onnx("Min", &[(&local).into(), vt.into()], &[])?
            } else {
                local
            };
            op.add(&local, &start)?
        } else {
            let end = op.onnx("Add", &[(&total).into(), Input::I64(1)], &[])?;
            op.onnx(
                "Range",
                &[(&start).into(), (&end).into(), Input::I64(1)],
                &[],
            )?
        };
        let counts = op.onnx("Unsqueeze", &[(&counts).into(), Input::Ints(&[0])], &[])?;
        Ok(QueryLayout::Indexed {
            counts,
            // Fixed positions already identify a contiguous query window.
            // Only growing pools use the logical end for allocation.
            contiguous: (!fixed_sparse_qsa).then_some((context, total)),
        })
    }
}

// Sparse attention, valid-prefix masking and bounded verification can all
// consume the same sequence extent. A plain dense decode needs neither view.
fn query_length(op: &mut crate::builder::OpBuilder<'_>, ids: &Value) -> Result<(Value, Value)> {
    op.memo_pair(ids, b"hybrid/query_length".to_vec(), |op| {
        let extent = op.shape_span(ids, 1..2)?;
        let length = op.onnx("Squeeze", &[(&extent).into(), Input::Ints(&[0])], &[])?;
        Ok((length, extent))
    })
}

impl HybridBackbone {
    fn cache_profile(&self, context: usize, dense: bool, sparse: bool) -> IndexedCacheProfile {
        IndexedCacheProfile::select(context, dense && self.fixed_qsa_eligible(context), sparse)
    }

    /// Right padding freezes recurrent state at the real prefix. It requires
    /// fixed banks so that later writes can replace the uncommitted suffix.
    pub fn supports_valid_tokens_for_qsa(&self, context: usize, dense: bool, sparse: bool) -> bool {
        self.cache_profile(context, dense, sparse).fixed()
    }
}

pub(super) struct IndexedBinding {
    cache: KvCache,
    index: Option<QsaIndexHistory>,
}

impl IndexedBinding {
    pub(super) fn declare(
        graph: &mut GraphBuilder,
        prefix: &str,
        layer: usize,
        g: &HybridTaskGeometry,
        context: usize,
        profile: IndexedCacheProfile,
    ) -> Result<Self> {
        let positive = |size, role| {
            NonZeroUsize::new(size)
                .ok_or_else(|| invalid(format!("indexed state {role} must be positive")))
        };
        let spec = KvSpec {
            batch: 1.into(),
            heads: positive(g.kv_heads, "head count")?,
            key_width: positive(g.key_width, "key width")?,
            value_width: positive(g.value_width, "value width")?,
            capacity: positive(context, "context capacity")?,
        };
        let cache = if matches!(profile, IndexedCacheProfile::Append) {
            let past = graph.symbol("past_tokens")?;
            graph.kv_input(&format!("{prefix}.kv"), layer, spec, past)?
        } else {
            graph.indexed_kv_input(
                &format!("{prefix}.fixed_kv"),
                layer,
                spec.fixed_slots(),
                StateAliasing::Permitted,
            )?
        };
        let index = if matches!(profile, IndexedCacheProfile::FixedDense) {
            None
        } else {
            let groups = positive(context.div_ceil(g.compression), "pooled capacity")?;
            let pool = if matches!(profile, IndexedCacheProfile::Append) {
                let past = graph.symbol("pooled_groups")?;
                ModelSlot::float(layer, "pooled", vec![1.into(), past, g.index_width.into()])
                    .bounded(1, groups)
            } else {
                ModelSlot::float(
                    layer,
                    "pooled",
                    vec![1.into(), groups.get().into(), g.index_width.into()],
                )
            };
            let tail_width = g
                .rope_width
                .checked_mul(2)
                .and_then(|n| n.checked_add(g.index_width))
                .ok_or_else(|| invalid("indexer tail width overflow"))?;
            Some(graph.qsa_index_inputs(
                prefix,
                pool,
                ModelSlot::float(
                    layer,
                    "tail",
                    vec![1.into(), g.compression.into(), tail_width.into()],
                ),
            )?)
        };
        Ok(Self { cache, index })
    }

    pub(super) fn state(&self) -> IndexedLayerState {
        IndexedLayerState {
            cache: IndexedAttentionCache::Declared(self.cache.clone()),
            index: self.index.clone(),
        }
    }

    pub(super) fn bind(self, graph: &mut GraphBuilder, state: IndexedLayerState) -> Result<()> {
        let IndexedAttentionCache::Declared(next) = state.cache else {
            return Err(invalid(
                "indexed attention must return the successor of its declared KV feedback edge",
            ));
        };
        graph.kv_output(&self.cache, &next)?;
        match (self.index, state.index) {
            (Some(index), Some(next)) => graph.qsa_index_outputs(&index, &next)?,
            (None, None) => {}
            _ => return Err(invalid("QSA successor changed the index feedback layout")),
        }
        Ok(())
    }
}

/// Maximum sequence length for which bounded speculative verify step-state
/// trajectories are materialized (`2 <= S <= MAX_VERIFY_TRAJECTORY_STEPS`).
/// Strictly below the smallest prefill bucket (`16`) so plain decode (`S == 1`)
/// and bucket prefill (`S >= 16`) collapse every verify output to a 4-byte
/// constant and elide `LinearAttention` trajectory writes completely.
pub const MAX_VERIFY_TRAJECTORY_STEPS: i64 = 12;

/// Logical port and rotary geometry shared by the hybrid trunk and its draft.
pub struct HybridTaskGeometry {
    pub context: usize,
    pub hidden: usize,
    pub streams: usize,
    pub rope_base: f64,
    pub rope_width: usize,
    pub kv_heads: usize,
    pub key_width: usize,
    pub value_width: usize,
    pub linear_key_heads: usize,
    pub linear_value_heads: usize,
    pub linear_key_width: usize,
    pub linear_value_width: usize,
    pub convolution_kernel: usize,
    pub index_width: usize,
    pub compression: usize,
}

impl HybridTaskGeometry {
    pub(super) fn validate(&self) -> Result<()> {
        let Self {
            context,
            hidden,
            streams,
            rope_base,
            rope_width,
            kv_heads,
            key_width,
            value_width,
            linear_key_heads,
            linear_value_heads,
            linear_key_width,
            linear_value_width,
            convolution_kernel,
            index_width,
            compression,
        } = *self;
        if [
            context,
            hidden,
            streams,
            rope_width,
            kv_heads,
            key_width,
            value_width,
            convolution_kernel,
            index_width,
            compression,
        ]
        .into_iter()
        .any(|size| size == 0 || i64::try_from(size).is_err())
            || !rope_base.is_finite()
            || rope_base <= 0.0
            || !rope_width.is_multiple_of(2)
        {
            return Err(invalid(
                "declare positive INT64 port dimensions, a finite positive rotary base and an even rotary width",
            ));
        }
        let gdn_channels = linear_key_heads
            .checked_mul(linear_key_width)
            .and_then(|n| n.checked_mul(2))
            .zip(linear_value_heads.checked_mul(linear_value_width))
            .and_then(|(k, v)| k.checked_add(v));
        let tail = rope_width
            .checked_mul(2)
            .and_then(|n| n.checked_add(index_width));
        if [
            hidden.checked_mul(streams),
            gdn_channels,
            tail.and_then(|n| n.checked_mul(compression))
                .and_then(|n| n.checked_mul(4)),
        ]
        .into_iter()
        .any(|size| size.is_none_or(|n| i64::try_from(n).is_err()))
        {
            return Err(invalid(
                "hybrid stream, mixer, or index tail extent overflows; reduce the declared geometry",
            ));
        }
        Ok(())
    }
}

/// Optional speculative-decoding outputs exported by [`HybridCausalLMTask`].
/// Defaults to all disabled so plain hybrid graphs remain byte-identical.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HybridExportExtras<'a> {
    /// Export the pre-head multi-stream residual (`[1, S, streams * hidden]`)
    /// as `"mtp_hidden_state"` for Qwen4 Native MTP and DMTP.
    pub export_mtp_hidden: bool,
    /// Layer indices whose selected features (`[1, S, hidden]`)
    /// are concatenated along the last axis as `"hidden_tap_features"` for
    /// DFlash2 / DMTP / EAGLE-3.
    pub hidden_tap_layers: &'a [usize],
    /// All consumers of the shared feature port must agree on the source.
    pub hidden_tap_source: HiddenTapSource,
    /// Export bounded step-state trajectories (`verify_gdn_trajectory.*`,
    /// `verify_gdn_conv_in.*`, `verify_ple_conv_in.*`, `verify_qsa_tail_in.*`)
    /// for zero-replay speculative verify rollback on `2 <= S <= 12`.
    pub export_verify_trajectories: bool,
}

pub struct HybridCausalLMTask;
impl HybridCausalLMTask {
    /// No padding/packed validity or embedding-only lexical-ID inference is
    /// implied. Rank2 text positions share the same coordinate on all mRoPE axes.
    /// Fixed banks require consecutive absolute positions for the complete
    /// physical chunk, including any right padding.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_extras(
        self,
        g: &HybridTaskGeometry,
        module: &HybridBackbone,
        output: &Linear,
        source_bindings: Vec<TensorBinding>,
        task: crate::models::decoder::TaskOptions,
        limits: Limits,
        logits_indices_input: Option<&str>,
        valid_tokens_input: Option<&str>,
        prefer_fixed_qsa: bool,
        prefer_fixed_sparse_qsa: bool,
        extras: HybridExportExtras<'_>,
    ) -> Result<BuiltModel> {
        if task.sequence_source != SequenceInputKind::TokenIds {
            return Err(invalid(
                "hybrid text task requires true token IDs; declare lexical IDs before selecting InputsEmbeds",
            ));
        }
        g.validate()?;
        module.validate_task_geometry(g)?;
        if output.input_width() != g.hidden {
            return Err(invalid(
                "logits projection input width must match the residual stream width",
            ));
        }
        let context = task.effective_context(g.context);
        let profile = module.cache_profile(context, prefer_fixed_qsa, prefer_fixed_sparse_qsa);
        let fixed_kv = profile.fixed();
        if valid_tokens_input.is_some() && !fixed_kv {
            return Err(invalid(
                "valid_tokens prefix masking requires fixed-capacity QSA",
            ));
        }
        let frequency_bytes = (g.rope_width / 2)
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| invalid("rotary frequency byte extent overflows the platform"))?;
        if frequency_bytes > limits.max_inline_bytes {
            return Err(invalid(format!(
                "rotary frequencies require {frequency_bytes} inline bytes, exceeding max_inline_bytes={}; raise the construction limit or choose a smaller declared rotary geometry",
                limits.max_inline_bytes
            )));
        }
        let mut graph = GraphBuilder::new(limits);
        let sequence = graph.symbol("tokens")?;
        let ids = graph.input("input_ids", DataType::Int64, vec![1.into(), sequence])?;
        let positions = graph.input("position_ids", DataType::Int64, vec![1.into(), sequence])?;
        let logits_indices = if let Some(name) = logits_indices_input {
            let rows = graph.symbol("logits_rows")?;
            Some(graph.input(name, DataType::Int64, vec![rows])?)
        } else {
            None
        };
        let valid_tokens = if let Some(name) = valid_tokens_input {
            Some(graph.input(name, DataType::Int64, vec![1.into()])?)
        } else {
            None
        };
        enum MixerBinding {
            Delta(GatedDeltaState),
            Indexed(Box<IndexedBinding>),
        }

        let mut states = Vec::new();
        let mut bindings = Vec::new();
        let mut first_key = None;
        for (i, (indexed, ple)) in module.layers().enumerate() {
            let (mixer, binding) = match indexed {
                false => {
                    let state = module.gated_delta_state_input(
                        &mut graph,
                        i,
                        &format!("hybrid.{i}.gdn"),
                        [
                            (
                                &format!("past_state.{i}.gdn_conv"),
                                &format!("present_state.{i}.gdn_conv"),
                            ),
                            (
                                &format!("past_state.{i}.gdn_recurrent"),
                                &format!("present_state.{i}.gdn_recurrent"),
                            ),
                        ],
                        1.into(),
                    )?;
                    (
                        MixerState::GatedDelta(state.clone()),
                        MixerBinding::Delta(state),
                    )
                }
                true => {
                    let binding = IndexedBinding::declare(
                        &mut graph,
                        &format!("hybrid.{i}"),
                        i,
                        g,
                        context,
                        profile,
                    )?;
                    let state = binding.state();
                    if !fixed_kv {
                        first_key.get_or_insert_with(|| state.cache.operands()[0].clone());
                    }
                    (
                        MixerState::Indexed(state),
                        MixerBinding::Indexed(Box::new(binding)),
                    )
                }
            };
            let (ple, ple_binding) = if let Some(p) = ple {
                let state = p.declare_state(
                    &mut graph,
                    i,
                    &format!("hybrid.{i}.ple"),
                    [
                        (
                            &format!("past_state.{i}.ple_tokens"),
                            &format!("present_state.{i}.ple_tokens"),
                        ),
                        (
                            &format!("past_state.{i}.ple_conv"),
                            &format!("present_state.{i}.ple_conv"),
                        ),
                    ],
                    1.into(),
                )?;
                (Some(state.clone()), Some(state))
            } else {
                (None, None)
            };
            states.push(HybridLayerState { mixer, ple });
            bindings.push((binding, ple_binding));
        }
        let mut op = graph.ops();
        let positions32 = op.cast(&positions, DataType::Float32)?;
        let positions32 = op.onnx(
            "Unsqueeze",
            &[(&positions32).into(), Input::Ints(&[-1])],
            &[],
        )?;
        let mut frequencies = Vec::new();
        frequencies.try_reserve_exact(frequency_bytes).map_err(|e| invalid(format!("reserve {frequency_bytes} rotary frequency bytes: {e}; reduce geometry or free construction memory")))?;
        for j in 0..g.rope_width / 2 {
            frequencies.extend_from_slice(
                &(g.rope_base.powf(-2. * j as f64 / g.rope_width as f64) as f32).to_le_bytes(),
            );
        }
        let frequency =
            TensorData::from_raw(DataType::Float32, vec![g.rope_width / 2], frequencies);
        let angle = op.onnx(
            "Mul",
            &[(&positions32).into(), Input::Tensor(&frequency)],
            &[],
        )?;
        let angle = op.onnx(
            "Concat",
            &[(&angle).into(), (&angle).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let cos = op.unary("Cos", &angle)?;
        let sin = op.unary("Sin", &angle)?;
        let queries = profile.queries(
            &mut op,
            context,
            &ids,
            &positions,
            first_key.as_ref(),
            valid_tokens.as_ref(),
        )?;
        let valid_prefix_values = if let Some(vt) = &valid_tokens {
            let (length, _) = query_length(&mut op, &ids)?;
            let indices = op.onnx(
                "Range",
                &[Input::I64(0), (&length).into(), Input::I64(1)],
                &[],
            )?;
            let valid_1d = op.onnx("Less", &[(&indices).into(), vt.into()], &[])?;
            let valid_3d = op.onnx(
                "Unsqueeze",
                &[(&valid_1d).into(), Input::Ints(&[0, 2])],
                &[],
            )?;
            let history_offsets: Vec<i64> = (0..(g.convolution_kernel - 1) as i64).collect();
            let conv_indices = op.onnx("Add", &[vt.into(), Input::Ints(&history_offsets)], &[])?;
            Some((valid_3d, conv_indices))
        } else {
            None
        };
        let valid_prefix = valid_prefix_values
            .as_ref()
            .map(|(mask, conv_indices)| crate::nn::GatedDeltaValidPrefix { mask, conv_indices });
        let trunk_layer_count = module.layers().len();
        for &tap_idx in extras.hidden_tap_layers {
            if tap_idx >= trunk_layer_count {
                return Err(invalid(format!(
                    "hidden_tap_layers index {tap_idx} out of range for {trunk_layer_count} trunk layers"
                )));
            }
        }
        let result = module.forward_with_options(
            &mut op,
            HybridInputs {
                token_ids: ids.clone(),
                cos,
                sin,
                boundary_counts: queries,
                states,
            },
            fixed_kv.then_some(&positions),
            valid_tokens.as_ref(),
            valid_prefix,
            extras.hidden_tap_layers,
            extras.hidden_tap_source,
            extras.export_verify_trajectories,
        )?;
        let logits_hidden = if let Some(indices) = &logits_indices {
            op.onnx(
                "Gather",
                &[(&result.hidden).into(), indices.into()],
                &[("axis", Attribute::Int(1))],
            )?
        } else {
            result.hidden.clone()
        };
        let logits = output.forward(&mut op, logits_hidden)?;
        let tap_features = if !extras.hidden_tap_layers.is_empty() {
            let mut ordered = Vec::with_capacity(extras.hidden_tap_layers.len());
            for &tap_idx in extras.hidden_tap_layers {
                let (_, val) = result
                    .tap_hiddens
                    .iter()
                    .find(|(idx, _)| *idx == tap_idx)
                    .ok_or_else(|| {
                        invalid(format!("missing captured hidden tap for layer {tap_idx}"))
                    })?;
                ordered.push(val);
            }
            if ordered.len() == 1 {
                Some(ordered[0].clone())
            } else {
                let inputs: Vec<Input<'_>> = ordered.iter().map(|v| (*v).into()).collect();
                Some(op.onnx("Concat", &inputs, &[("axis", Attribute::Int(-1))])?)
            }
        } else {
            None
        };
        let mut verify_outputs: Vec<(String, Value)> = Vec::new();
        if extras.export_verify_trajectories {
            let (length, length_1d) = query_length(&mut op, &ids)?;
            let gt1 = op.onnx("Greater", &[(&length).into(), Input::I64(1)], &[])?;
            let lt_cap = op.onnx(
                "Less",
                &[
                    (&length).into(),
                    Input::I64(MAX_VERIFY_TRAJECTORY_STEPS + 1),
                ],
                &[],
            )?;
            let active = op.onnx("And", &[(&gt1).into(), (&lt_cap).into()], &[])?;
            let gdn_channels = (2 * g.linear_key_heads * g.linear_key_width
                + g.linear_value_heads * g.linear_value_width)
                as i64;
            let ple_channels = (g.streams * g.hidden) as i64;
            let qsa_tail_width = (g.index_width + 2 * g.rope_width) as i64;
            let guard_3d =
                |op: &mut crate::builder::OpBuilder<'_>, x: &Value, width: i64| -> Result<Value> {
                    let ends_active = op.onnx(
                        "Concat",
                        &[(&length_1d).into(), Input::Ints(&[width])],
                        &[("axis", Attribute::Int(0))],
                    )?;
                    let ends = op.onnx(
                        "Where",
                        &[
                            (&active).into(),
                            (&ends_active).into(),
                            Input::Ints(&[1, 1]),
                        ],
                        &[],
                    )?;
                    let sliced = op.onnx(
                        "Slice",
                        &[
                            x.into(),
                            Input::Ints(&[0, 0]),
                            (&ends).into(),
                            Input::Ints(&[1, 2]),
                        ],
                        &[],
                    )?;
                    op.onnx(
                        "Where",
                        &[(&active).into(), (&sliced).into(), Input::F32(0.0)],
                        &[],
                    )
                };
            let guard_5d = |op: &mut crate::builder::OpBuilder<'_>,
                            x: &Value,
                            h: i64,
                            k: i64,
                            v: i64|
             -> Result<Value> {
                let ends_active = op.onnx(
                    "Concat",
                    &[(&length_1d).into(), Input::Ints(&[h, k, v])],
                    &[("axis", Attribute::Int(0))],
                )?;
                let ends = op.onnx(
                    "Where",
                    &[
                        (&active).into(),
                        (&ends_active).into(),
                        Input::Ints(&[1, 1, 1, 1]),
                    ],
                    &[],
                )?;
                let sliced = op.onnx(
                    "Slice",
                    &[
                        x.into(),
                        Input::Ints(&[0, 0, 0, 0]),
                        (&ends).into(),
                        Input::Ints(&[1, 2, 3, 4]),
                    ],
                    &[],
                )?;
                op.onnx(
                    "Where",
                    &[(&active).into(), (&sliced).into(), Input::F32(0.0)],
                    &[],
                )
            };
            for (i, trace) in result.verify_traces.iter().enumerate() {
                if let Some(traj) = &trace.gdn_trajectory {
                    let guarded = guard_5d(
                        &mut op,
                        traj,
                        g.linear_value_heads as i64,
                        g.linear_key_width as i64,
                        g.linear_value_width as i64,
                    )?;
                    verify_outputs.push((format!("verify_gdn_trajectory.{i}"), guarded));
                }
                if let Some(conv_in) = &trace.gdn_conv_in {
                    let guarded = guard_3d(&mut op, conv_in, gdn_channels)?;
                    verify_outputs.push((format!("verify_gdn_conv_in.{i}"), guarded));
                }
                if let Some(ple_in) = &trace.ple_conv_in {
                    let guarded = guard_3d(&mut op, ple_in, ple_channels)?;
                    verify_outputs.push((format!("verify_ple_conv_in.{i}"), guarded));
                }
                if let Some(tail_in) = &trace.qsa_tail_in
                    && !matches!(profile, IndexedCacheProfile::FixedDense)
                {
                    let guarded = guard_3d(&mut op, tail_in, qsa_tail_width)?;
                    verify_outputs.push((format!("verify_qsa_tail_in.{i}"), guarded));
                }
            }
        }
        graph.output("logits", &logits)?;
        graph.output("last_hidden_state", &result.hidden)?;
        let mut auxiliary_outputs = Vec::new();
        if extras.export_mtp_hidden {
            graph.output("mtp_hidden_state", &result.stream_hidden)?;
            auxiliary_outputs.push("mtp_hidden_state".into());
        }
        if let Some(taps) = &tap_features {
            graph.output("hidden_tap_features", taps)?;
            auxiliary_outputs.push("hidden_tap_features".into());
        }
        for (name, value) in verify_outputs {
            graph.output(&name, &value)?;
            auxiliary_outputs.push(name);
        }
        if result.states.len() != bindings.len() {
            return Err(invalid(
                "forward returned a different number of states than declared layers",
            ));
        }
        for (i, ((mixer, ple), state)) in bindings.into_iter().zip(result.states).enumerate() {
            match (mixer, state.mixer) {
                (MixerBinding::Delta(input), MixerState::GatedDelta(next)) => {
                    graph.gated_delta_state_output(&input, &next)?;
                }
                (MixerBinding::Indexed(input), MixerState::Indexed(next)) => {
                    input.bind(&mut graph, next)?;
                }
                _ => {
                    return Err(invalid(format!(
                        "layer {i} returned a mixer state different from its declaration"
                    )));
                }
            }
            match (ple, state.ple) {
                (Some(input), Some(next)) => graph.ple_state_output(&input, &next)?,
                (None, None) => {}
                _ => {
                    return Err(invalid(format!(
                        "layer {i} returned a PLE state different from its declaration"
                    )));
                }
            }
        }
        let (graph, mut groups) = graph.finish_component()?.into_parts();
        // Every state participant belongs to this single graph turn; declare
        // coupled snapshot/fork semantics rather than pretending pooled rows
        // are independently reusable token KV.
        let names = groups
            .iter()
            .map(|g| g.name.clone())
            .collect::<BTreeSet<_>>();
        for group in &mut groups {
            group.recovery.coordinate_with = names
                .iter()
                .filter(|n| n.as_str() != group.name.as_str())
                .cloned()
                .collect();
        }
        let mut kv_inputs = Vec::new();
        let mut kv_outputs = Vec::new();
        let mut state_pairs = Vec::new();
        for group in &groups {
            for p in &group.ports {
                if group.update == Some(StateUpdate::Append) {
                    kv_inputs.push(p.input.clone());
                    kv_outputs.push(p.output.clone());
                } else {
                    state_pairs.push(nxrt_metadata::LoopStatePair {
                        input: p.input.clone(),
                        output: p.output.clone(),
                    });
                }
            }
        }
        let decoder = DecoderAbi {
            sequence_source: Some(SequenceInputKind::TokenIds),
            token_input: Some("input_ids".into()),
            position_ids_input: Some("position_ids".into()),
            logits_indices_input: logits_indices_input.map(str::to_owned),
            valid_tokens_input: valid_tokens_input.map(str::to_owned),
            logits_output: Some("logits".into()),
            hidden_output: Some("last_hidden_state".into()),
            kv_layout: (!kv_inputs.is_empty())
                .then_some(KvCacheLayout::Named(KvNamedLayout::HeadMajorBnsh)),
            kv_inputs: (!kv_inputs.is_empty()).then_some(kv_inputs),
            kv_outputs: (!kv_outputs.is_empty()).then_some(kv_outputs),
            state_pairs: Some(state_pairs),
            state_groups: groups,
            auxiliary_outputs,
            aliasing: Some(StateAliasing::Forbidden),
            ..DecoderAbi::default()
        };
        Ok(BuiltModel {
            input_embedding: module.embedding().binding().clone(),
            decoder,
            graph,
            source_bindings,
            input_vocab: module.embedding().binding().logical_shape[0],
            output_vocab: output.output_width(),
            max_sequence_length: context,
        })
    }
}

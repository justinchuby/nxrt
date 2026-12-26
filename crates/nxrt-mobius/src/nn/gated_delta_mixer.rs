//! Stateful projected gated-delta mixer built from format-independent operators.
use super::projection::slice_last;
use super::{
    CausalDepthwiseConv, GatedDeltaConfig, GatedDeltaCore, GatedDeltaInputs, Linear,
    ProjectionPair, ProjectionPairWeights, RmsNorm, ShortConvActivation, ShortConvInputs,
    compute_dtype, invalid, read_parameter, zeros,
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Module, OpBuilder, Parameter, Value},
    state::{GatedDeltaState, LinearAttentionInputs, LinearAttentionUpdate, RecurrentStateSpec},
};
use nxrt_ir::{DataType, Dim};
use std::num::NonZeroUsize;

/// Explicit output-gate semantics, independent of convolution activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatedDeltaOutputGate {
    Silu,
    Sigmoid,
}
/// Order of value heads in the actual stored projection channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueHeadLayout {
    Grouped,
    Tiled,
}
pub struct GatedDeltaMixerWeights {
    /// First = Q,K,V concatenation; second = output gate Z.
    pub qkv_gate: ProjectionPairWeights,
    /// First = beta preactivation B; second = step preactivation A.
    pub beta_alpha: ProjectionPairWeights,
    pub convolution: Parameter,
    /// Effective negative decay coefficient, already -exp(A_log) if converted.
    pub decay: Parameter,
    pub dt_bias: Parameter,
    /// Actual effective per-value-channel scale [Dv], not an offset parameter.
    pub norm: Parameter,
    pub output: Parameter,
}
#[derive(Clone, Copy, Debug)]
pub struct GatedDeltaMixerConfig {
    pub hidden: usize,
    pub core: GatedDeltaConfig,
    pub dtype: DataType,
    pub norm_epsilon: f32,
    pub output_gate: GatedDeltaOutputGate,
    pub stored_value_layout: ValueHeadLayout,
    /// Actual input column order of output weight; it may differ from the
    /// other projections (for example an explicitly transformed source).
    pub output_value_layout: ValueHeadLayout,
}
#[derive(Clone)]
pub struct GatedDeltaMixer {
    config: GatedDeltaMixerConfig,
    qkv_gate: ProjectionPair,
    beta_alpha: ProjectionPair,
    convolution: CausalDepthwiseConv,
    core: GatedDeltaCore,
    decay: Parameter,
    decay_encoding: DecayEncoding,
    dt_bias: Parameter,
    norm: Parameter,
    output: Linear,
    key_width: usize,
    value_width: usize,
    conv_width: usize,
}

#[derive(Clone, Copy)]
enum DecayEncoding {
    Effective,
    LogMagnitude,
}

pub struct GatedDeltaMixerInputs {
    pub hidden: Value,
    /// Raw convolution inputs in declared stored channel order [B,C,K-1].
    pub convolution_history: Option<Value>,
    /// F32 canonical GROUPED [B,Hv,Dk,Dv], independent of stored weight order.
    pub recurrent_state: Option<Value>,
}
/// Optional prefix-validity controls for right-padded causal prefill buckets.
#[derive(Clone, Copy)]
pub(crate) struct GatedDeltaValidPrefix<'a> {
    /// `[1, T, 1]` Bool mask: `true` for leading valid positions `t < valid_tokens`.
    pub mask: &'a Value,
    /// `[K-1]` INT64 indices `valid_tokens + [0, 1, ..., K-2]` into `Concat(past, x, axis=2)`.
    pub conv_indices: &'a Value,
}
pub struct GatedDeltaMixerOutputs {
    pub output: Value,
    pub convolution_history: Value,
    pub recurrent_state: Value,
    pub trajectory: Option<Value>,
    /// Pre-convolution token-major QKV `[B, T, conv_width]` for zero-replay verify rollback.
    pub raw_qkv: Value,
}

pub(crate) struct GatedDeltaMixerStep {
    pub output: Value,
    pub state: GatedDeltaState,
    pub trajectory: Option<Value>,
    pub raw_qkv: Value,
}

struct MixerStep<H, S> {
    output: Value,
    convolution_history: H,
    recurrent_state: S,
    trajectory: Option<Value>,
    raw_qkv: Value,
}

impl GatedDeltaMixer {
    pub fn new(config: GatedDeltaMixerConfig, weights: GatedDeltaMixerWeights) -> Result<Self> {
        compute_dtype(config.dtype)?;
        let core = GatedDeltaCore::new(config.core)?;
        let key_width = config
            .core
            .key_heads
            .checked_mul(config.core.key_width)
            .ok_or_else(|| invalid("gated delta key width overflow"))?;
        let value_width = config
            .core
            .value_heads
            .checked_mul(config.core.value_width)
            .ok_or_else(|| invalid("gated delta value width overflow"))?;
        let conv_width = key_width
            .checked_mul(2)
            .and_then(|n| n.checked_add(value_width))
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or_else(|| invalid("gated delta convolution channels exceed INT64"))?;
        if config.hidden == 0
            || i64::try_from(config.hidden).is_err()
            || !config.norm_epsilon.is_finite()
            || config.norm_epsilon <= 0.
        {
            return Err(invalid(
                "gated delta mixer needs positive representable hidden width and finite positive RMS epsilon",
            ));
        }
        for (name, parameter, width) in [
            ("effective decay", &weights.decay, config.core.value_heads),
            ("dt bias", &weights.dt_bias, config.core.value_heads),
            ("norm scale", &weights.norm, config.core.value_width),
        ] {
            parameter.validate_geometry()?;
            if parameter.binding().logical_shape != [width] {
                return Err(invalid(format!(
                    "gated delta {name} requires actual [{width}] parameter geometry"
                )));
            }
        }
        if !matches!(weights.convolution.binding().logical_shape.as_slice(),[c,_]|[c,1,_] if *c==conv_width)
        {
            return Err(invalid(
                "gated delta convolution must have actual [2*Hk*Dk+Hv*Dv,K] depthwise geometry",
            ));
        }
        let qkv_gate = ProjectionPair::from_weights(
            weights.qkv_gate,
            config.hidden,
            conv_width,
            value_width,
            config.dtype,
        )?;
        let beta_alpha = ProjectionPair::from_weights(
            weights.beta_alpha,
            config.hidden,
            config.core.value_heads,
            config.core.value_heads,
            config.dtype,
        )?;
        let convolution = CausalDepthwiseConv::new(
            weights.convolution,
            None,
            config.dtype,
            ShortConvActivation::Silu,
            1,
        )?;
        let output = Linear::new(weights.output, None, config.dtype)?;
        if output.input_width() != value_width || output.output_width() != config.hidden {
            return Err(invalid(
                "gated delta output weight must map actual value width to hidden width",
            ));
        }
        Ok(Self {
            config,
            qkv_gate,
            beta_alpha,
            convolution,
            core,
            decay: weights.decay,
            decay_encoding: DecayEncoding::Effective,
            dt_bias: weights.dt_bias,
            norm: weights.norm,
            output,
            key_width,
            value_width,
            conv_width,
        })
    }
    pub fn convolution_history_width(&self) -> usize {
        self.convolution.history_width()
    }

    pub(crate) fn use_log_decay_parameter(&mut self) {
        self.decay_encoding = DecayEncoding::LogMagnitude;
    }

    /// Declare this mixer's feedback, with names in convolution-history then matrix order.
    pub fn state_input(
        &self,
        graph: &mut GraphBuilder,
        group: &str,
        ports: [(&str, &str); 2],
        batch: Dim,
    ) -> Result<GatedDeltaState> {
        self.declare_state(graph, group, ports, None, batch)
    }

    pub(crate) fn declare_state(
        &self,
        graph: &mut GraphBuilder,
        group: &str,
        ports: [(&str, &str); 2],
        layer: Option<usize>,
        batch: Dim,
    ) -> Result<GatedDeltaState> {
        let core = self.config.core;
        let positive = |size| {
            NonZeroUsize::new(size)
                .ok_or_else(|| invalid("gated delta recurrence needs positive head dimensions"))
        };
        graph.declare_gated_delta_state(
            group,
            ports,
            layer,
            self.convolution.history_spec(batch)?,
            RecurrentStateSpec {
                batch,
                heads: positive(core.value_heads)?,
                key_width: positive(core.key_width)?,
                value_width: positive(core.value_width)?,
                dtype: DataType::Float32,
            },
        )
    }

    /// Swap ONLY activation head axes. Original parameter backing stays intact.
    fn order(
        &self,
        op: &mut OpBuilder<'_>,
        value: &Value,
        width: usize,
        from: ValueHeadLayout,
        to: ValueHeadLayout,
    ) -> Result<Value> {
        if from == to || self.config.core.value_heads == self.config.core.key_heads {
            return Ok(value.clone());
        }
        let k = self.config.core.key_heads as i64;
        let repeat = (self.config.core.value_heads / self.config.core.key_heads) as i64;
        let axes = match from {
            ValueHeadLayout::Grouped => [k, repeat],
            ValueHeadLayout::Tiled => [repeat, k],
        };
        let x = op.reshape_to(value, &[0, 0, axes[0], axes[1], width as i64])?;
        let x = op.transpose(&x, &[0, 1, 3, 2, 4])?;
        op.reshape_to(&x, &[0, 0, (self.config.core.value_heads * width) as i64])
    }
}
impl Module for GatedDeltaMixer {
    type Inputs = GatedDeltaMixerInputs;
    type Outputs = GatedDeltaMixerOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Self::Outputs> {
        self.validate_inputs(
            op,
            &input.hidden,
            input.convolution_history.as_ref(),
            input.recurrent_state.as_ref(),
        )?;
        let step = self.forward_step(
            op,
            input.hidden,
            None,
            |op, qkv| {
                let conv = self.convolution.forward(
                    op,
                    ShortConvInputs {
                        input: qkv,
                        past: input.convolution_history,
                    },
                )?;
                Ok((conv.output, conv.present))
            },
            |op, projected| {
                let core = self.core.forward_with_trajectory(
                    op,
                    GatedDeltaInputs {
                        past: input.recurrent_state,
                        ..projected
                    },
                    self.config.core.trajectory,
                )?;
                Ok((core.output, core.present, core.trajectory))
            },
        )?;
        Ok(GatedDeltaMixerOutputs {
            output: step.output,
            convolution_history: step.convolution_history,
            recurrent_state: step.recurrent_state,
            trajectory: step.trajectory,
            raw_qkv: step.raw_qkv,
        })
    }
}

impl GatedDeltaMixer {
    /// Run an unmasked step and return the actual convolution and matrix feedback.
    pub fn forward_with_state(
        &self,
        op: &mut OpBuilder<'_>,
        hidden: Value,
        state: &GatedDeltaState,
    ) -> Result<(Value, GatedDeltaState)> {
        let step = self.forward_with_options(op, hidden, state, None, false)?;
        Ok((step.output, step.state))
    }

    pub(crate) fn forward_with_options(
        &self,
        op: &mut OpBuilder<'_>,
        hidden: Value,
        state: &GatedDeltaState,
        valid_prefix: Option<GatedDeltaValidPrefix<'_>>,
        record_trajectory: bool,
    ) -> Result<GatedDeltaMixerStep> {
        let (history, matrix) = state.operands()?;
        self.validate_inputs(op, &hidden, Some(history), Some(matrix))?;
        let step = self.forward_step(
            op,
            hidden,
            valid_prefix,
            |op, qkv| {
                self.convolution.forward_with_prefix_history(
                    op,
                    &qkv,
                    &state.convolution,
                    valid_prefix.map(|prefix| prefix.conv_indices),
                )
            },
            |op, projected| {
                let core = self.core.forward_with_state_and_trajectory(
                    op,
                    LinearAttentionInputs {
                        query: &projected.query,
                        key: &projected.key,
                        value: &projected.value,
                        update: LinearAttentionUpdate::GatedDelta {
                            log_decay: &projected.log_decay,
                            beta: &projected.beta,
                        },
                    },
                    &state.recurrent,
                    record_trajectory,
                )?;
                Ok((core.output, core.next, core.trajectory))
            },
        )?;
        Ok(GatedDeltaMixerStep {
            output: step.output,
            state: GatedDeltaState {
                convolution: step.convolution_history,
                recurrent: step.recurrent_state,
            },
            trajectory: step.trajectory,
            raw_qkv: step.raw_qkv,
        })
    }

    pub(crate) fn forward_zero_prefill(
        &self,
        op: &mut OpBuilder<'_>,
        hidden: Value,
        batch: i64,
    ) -> Result<Value> {
        let core = self.config.core;
        let convolution = zeros(
            op,
            Input::Ints(&[
                batch,
                self.conv_width as i64,
                self.convolution_history_width() as i64,
            ]),
            self.config.dtype,
        )?;
        let recurrent = zeros(
            op,
            Input::Ints(&[
                batch,
                core.value_heads as i64,
                core.key_width as i64,
                core.value_width as i64,
            ]),
            DataType::Float32,
        )?;
        Ok(self
            .forward(
                op,
                GatedDeltaMixerInputs {
                    hidden,
                    convolution_history: Some(convolution),
                    recurrent_state: Some(recurrent),
                },
            )?
            .output)
    }

    fn validate_inputs(
        &self,
        op: &OpBuilder<'_>,
        hidden: &Value,
        history: Option<&Value>,
        state: Option<&Value>,
    ) -> Result<()> {
        // Validate all actual Value origins, state precision and geometry before
        // parameter registration/projection. No mutation on foreign input.
        let hidden = op.type_info(hidden)?.ok_or_else(|| {
            invalid("gated delta mixer requires actual hidden rank/type contract")
        })?;
        if hidden.dtype != self.config.dtype
            || hidden.rank() != 3
            || hidden.shape[2].as_const() != Some(self.config.hidden as i64)
        {
            return Err(invalid(
                "gated delta mixer needs explicit configured dtype hidden[B,T,hidden]",
            ));
        }
        let batch = hidden.shape[0].clone();
        if let Some(history) = history {
            let ty = op.type_info(history)?.ok_or_else(|| {
                invalid("gated delta convolution history requires actual type contract")
            })?;
            if ty.dtype != self.config.dtype
                || ty.rank() != 3
                || ty.shape[0] != batch
                || ty.shape[1].as_const() != Some(self.conv_width as i64)
                || ty.shape[2].as_const() != Some(self.convolution_history_width() as i64)
            {
                return Err(invalid(
                    "gated delta convolution history must be raw stored-order [B,conv_channels,K-1] in configured compute dtype",
                ));
            }
        }
        if let Some(state) = state {
            let ty = op.type_info(state)?.ok_or_else(|| {
                invalid("gated delta recurrent state requires actual type contract")
            })?;
            let c = self.config.core;
            if ty.dtype != DataType::Float32
                || ty.rank() != 4
                || ty.shape[0] != batch
                || ty.shape[1].as_const() != Some(c.value_heads as i64)
                || ty.shape[2].as_const() != Some(c.key_width as i64)
                || ty.shape[3].as_const() != Some(c.value_width as i64)
            {
                return Err(invalid(
                    "gated delta recurrent state must be F32 grouped [B,Hv,Dk,Dv]",
                ));
            }
        }
        Ok(())
    }

    fn forward_step<H, S>(
        &self,
        op: &mut OpBuilder<'_>,
        hidden: Value,
        valid_prefix: Option<GatedDeltaValidPrefix<'_>>,
        convolve: impl FnOnce(&mut OpBuilder<'_>, Value) -> Result<(Value, H)>,
        attend: impl FnOnce(&mut OpBuilder<'_>, GatedDeltaInputs) -> Result<(Value, S, Option<Value>)>,
    ) -> Result<MixerStep<H, S>> {
        let (raw_qkv, z) = self.qkv_gate.forward(op, hidden.clone())?;
        let (b, a) = self.beta_alpha.forward(op, hidden)?;
        let qkv = op.transpose(&raw_qkv, &[0, 2, 1])?;
        let (convolved, convolution_history) = convolve(op, qkv)?;
        let qkv = op.transpose(&convolved, &[0, 2, 1])?;
        let q = slice_last(op, &qkv, 0, self.key_width)?;
        let k = slice_last(op, &qkv, self.key_width, self.key_width * 2)?;
        let v = slice_last(op, &qkv, self.key_width * 2, self.conv_width)?;
        let stored = self.config.stored_value_layout;
        let grouped = ValueHeadLayout::Grouped;
        let v = self.order(op, &v, self.config.core.value_width, stored, grouped)?;
        let z = self.order(op, &z, self.config.core.value_width, stored, grouped)?;
        // Beta sigmoid rounds in projection dtype BEFORE recurrence F32 cast.
        let beta = op.unary("Sigmoid", &b)?;
        let beta = op.cast(&beta, DataType::Float32)?;
        let beta = self.order(op, &beta, 1, stored, grouped)?;
        let a = op.cast(&a, DataType::Float32)?;
        let dt = read_parameter(op, &self.dt_bias, DataType::Float32)?;
        let a = op.add(&a, &dt)?;
        let step = op.unary("Softplus", &a)?;
        let decay_parameter = read_parameter(op, &self.decay, DataType::Float32)?;
        let effective_decay = match self.decay_encoding {
            DecayEncoding::Effective => decay_parameter,
            DecayEncoding::LogMagnitude => {
                let magnitude = op.onnx("Exp", &[(&decay_parameter).into()], &[])?;
                op.onnx("Neg", &[(&magnitude).into()], &[])?
            }
        };
        let decay = op.mul(&step, &effective_decay)?;
        let decay = self.order(op, &decay, 1, stored, grouped)?;
        let (decay, beta) = if let Some(vp) = valid_prefix {
            (
                op.onnx(
                    "Where",
                    &[vp.mask.into(), (&decay).into(), Input::F32(0.0)],
                    &[],
                )?,
                op.onnx(
                    "Where",
                    &[vp.mask.into(), (&beta).into(), Input::F32(0.0)],
                    &[],
                )?,
            )
        } else {
            (decay, beta)
        };
        let query = op.cast(&q, DataType::Float32)?;
        let key = op.cast(&k, DataType::Float32)?;
        let value = op.cast(&v, DataType::Float32)?;
        let (attended, recurrent_state, trajectory) = attend(
            op,
            GatedDeltaInputs {
                query,
                key,
                value,
                log_decay: decay,
                beta,
                past: None,
            },
        )?;
        let x = op.cast(&attended, self.config.dtype)?;
        let x = op.reshape_to(
            &x,
            &[
                0,
                0,
                self.config.core.value_heads as i64,
                self.config.core.value_width as i64,
            ],
        )?;
        let z = op.reshape_to(
            &z,
            &[
                0,
                0,
                self.config.core.value_heads as i64,
                self.config.core.value_width as i64,
            ],
        )?;
        let gated = RmsNormGated::new(
            self.norm.clone(),
            self.config.norm_epsilon,
            self.config.dtype,
            self.config.output_gate,
        )?
        .forward(op, RmsNormGatedInputs { hidden: x, gate: z })?
        .output;
        let gated = op.reshape_to(&gated, &[0, 0, self.value_width as i64])?;
        let gated = self.order(
            op,
            &gated,
            self.config.core.value_width,
            grouped,
            self.config.output_value_layout,
        )?;
        let output = self.output.forward(op, gated)?;
        Ok(MixerStep {
            output,
            convolution_history,
            recurrent_state,
            trajectory,
            raw_qkv,
        })
    }
}

/// RMS-then-gate with explicit compute-stage rounding. This differs from
/// full-F32 scale-before-cast RMS and is useful independently of any mixer.
#[derive(Clone)]
pub struct RmsNormGated {
    scale: Parameter,
    epsilon: f32,
    dtype: DataType,
    width: usize,
    gate: GatedDeltaOutputGate,
}
pub struct RmsNormGatedInputs {
    pub hidden: Value,
    pub gate: Value,
}
pub struct RmsNormGatedOutputs {
    pub output: Value,
    /// Effective-scale result in compute dtype before promotion/gating.
    /// Useful for composition/diagnostics without recomputing normalization.
    pub weighted: Value,
}
impl RmsNormGated {
    pub fn new(
        scale: Parameter,
        epsilon: f32,
        dtype: DataType,
        gate: GatedDeltaOutputGate,
    ) -> Result<Self> {
        compute_dtype(dtype)?;
        scale.validate_geometry()?;
        let width = match scale.binding().logical_shape.as_slice() {
            [width] if *width > 0 && i64::try_from(*width).is_ok() => *width,
            _ => {
                return Err(invalid(
                    "gated RMS needs actual positive one-dimensional effective scale",
                ));
            }
        };
        if !epsilon.is_finite() || epsilon <= 0. {
            return Err(invalid("gated RMS epsilon must be finite and positive"));
        }
        Ok(Self {
            scale,
            epsilon,
            dtype,
            width,
            gate,
        })
    }
}
impl Module for RmsNormGated {
    type Inputs = RmsNormGatedInputs;
    type Outputs = RmsNormGatedOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Self::Outputs> {
        let hidden = op.type_info(&input.hidden)?.cloned();
        let gate = op.type_info(&input.gate)?.cloned();
        let (Some(hidden), Some(gate)) = (hidden, gate) else {
            return Err(invalid(
                "gated RMS requires actual hidden/gate rank and dtype contracts",
            ));
        };
        if hidden.dtype != self.dtype
            || gate.dtype != self.dtype
            || hidden.shape.is_empty()
            || hidden.shape != gate.shape
            || hidden.shape.last().and_then(|d| d.as_const()) != Some(self.width as i64)
        {
            return Err(invalid(
                "gated RMS needs same-shape configured dtype hidden/gate tensors with final axis matching effective scale",
            ));
        }
        let weighted = if self.dtype == DataType::Float32 {
            RmsNorm::new(self.scale.clone(), self.epsilon, self.dtype)?.forward(op, input.hidden)?
        } else {
            let x32 = op.cast(&input.hidden, DataType::Float32)?;
            let normalized = super::unit_rms_norm(op, &x32, self.epsilon)?;
            let normalized = op.cast(&normalized, self.dtype)?;
            let scale = read_parameter(op, &self.scale, self.dtype)?;
            op.mul(&normalized, &scale)?
        };
        let weighted32 = op.cast(&weighted, DataType::Float32)?;
        let gate = op.cast(&input.gate, DataType::Float32)?;
        let output = match self.gate {
            GatedDeltaOutputGate::Silu => super::Activation::Silu.gated(op, gate, weighted32)?,
            GatedDeltaOutputGate::Sigmoid => {
                let gate = op.unary("Sigmoid", &gate)?;
                op.mul(&weighted32, &gate)?
            }
        };
        let output = op.cast(&output, self.dtype)?;
        Ok(RmsNormGatedOutputs { output, weighted })
    }
}

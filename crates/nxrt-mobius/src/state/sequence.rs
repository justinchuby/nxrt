mod qsa;
pub(crate) use qsa::{CompressionTail, PooledKeyTable, QsaIndexHistory};

use super::{BundleField, BundleSpec, Edge, Port, StateBundle, group, invalid};
use crate::{
    Result,
    builder::{GraphBuilder, Input, OpBuilder, Value},
    nn::{NGramInputs, NGramLookup, ShortConvActivation},
};
use nxrt_ir::{Attribute, DataType, Dim, Shape};
use nxrt_metadata::{LiteralValue, ScalarValue, StateAliasing, StateKind, StateUpdate};
use nxrt_shape_inference::DimExpr;
use std::num::NonZeroUsize;

/// One graph-local feedback pair. Names are chosen by the author, not inferred.
#[derive(Clone, Copy, Debug)]
pub struct StateNames<'a> {
    pub group: &'a str,
    pub input: &'a str,
    pub output: &'a str,
}

pub(super) fn replacement(name: &str) -> nxrt_metadata::DecoderStateGroup {
    group(
        name.into(),
        StateKind::Recurrent,
        "explicit",
        StateUpdate::Replace,
        StateAliasing::Forbidden,
        None,
    )
}

pub(super) fn fixed_port(
    input: &str,
    output: &str,
    dtype: DataType,
    shape: Shape,
    batch_axis: Option<usize>,
    initial: Option<ScalarValue>,
) -> Port {
    Port {
        input: input.into(),
        output: output.into(),
        dtype,
        shape,
        role: None,
        layer: None,
        batch_axis,
        initial: initial.map(LiteralValue::Scalar),
        empty_axis: None,
        growth: None,
    }
}

pub(crate) struct IndexerHistory(Edge<1>);

pub(crate) struct IndexerFeedback(Edge<1>);

impl IndexerFeedback {
    pub(crate) fn keys(&self) -> &Value {
        &self.0.values[0]
    }
}

pub(crate) struct AudioDownsampleHistory {
    edge: Edge<1>,
    width: i64,
}

pub(crate) struct AudioDownsampleFeedback(Edge<1>);

#[derive(Clone, Debug)]
pub(crate) struct CoordinateHistory(Edge<1>);

impl CoordinateHistory {
    pub(crate) fn value(&self) -> &Value {
        &self.0.values[0]
    }
}

pub(crate) struct ModelSlot(Port);

impl ModelSlot {
    pub(crate) fn float(layer: usize, role: &str, shape: Shape) -> Self {
        Self::new(
            layer,
            role,
            shape,
            DataType::Float32,
            ScalarValue::Float(0.),
        )
    }

    pub(crate) fn bounded(mut self, axis: usize, capacity: NonZeroUsize) -> Self {
        self.0.growth = Some((axis, capacity, ""));
        self
    }

    fn new(layer: usize, role: &str, shape: Shape, dtype: DataType, seed: ScalarValue) -> Self {
        let mut port = fixed_port(
            &format!("past_state.{layer}.{role}"),
            &format!("present_state.{layer}.{role}"),
            dtype,
            shape,
            Some(0),
            Some(seed),
        );
        port.layer = Some(layer);
        Self(port)
    }
}

impl GraphBuilder {
    pub(super) fn declare_fixed_float_replacement(
        &mut self,
        names: StateNames<'_>,
        layer: usize,
        shape: Shape,
    ) -> Result<Edge<1>> {
        let mut port = fixed_port(
            names.input,
            names.output,
            DataType::Float32,
            shape,
            Some(0),
            Some(ScalarValue::Float(0.)),
        );
        port.layer = Some(layer);
        self.declare(replacement(names.group), [port])
    }

    pub(crate) fn coordinate_history(
        &mut self,
        batch: Dim,
        past: Dim,
        capacity: NonZeroUsize,
    ) -> Result<CoordinateHistory> {
        if i64::try_from(capacity.get()).is_err() {
            return Err(invalid(format!(
                "coordinate history capacity {capacity} exceeds INT64"
            )));
        }

        let name = "position_history";
        let mut port = fixed_port(
            "past_position_history",
            "present_position_history",
            DataType::Int32,
            vec![batch, past],
            Some(0),
            None,
        );
        port.initial = Some(LiteralValue::Elements(Vec::new()));
        port.growth = Some((1, capacity, ""));
        self.declare(replacement(name), [port])
            .map(CoordinateHistory)
    }

    pub(crate) fn coordinate_history_output(
        &mut self,
        input: &CoordinateHistory,
        next: &CoordinateHistory,
    ) -> Result<()> {
        self.bind(&input.0, &next.0)
    }

    pub(crate) fn indexer_history(
        &mut self,
        names: StateNames<'_>,
        layer: usize,
        batch: Dim,
        past: Dim,
        width: NonZeroUsize,
        capacity: NonZeroUsize,
    ) -> Result<IndexerHistory> {
        let mut port = fixed_port(
            names.input,
            names.output,
            DataType::Float32,
            vec![batch, past, width.get().into()],
            Some(0),
            Some(ScalarValue::Float(0.)),
        );
        port.layer = Some(layer);
        port.growth = Some((1, capacity, ""));
        self.declare(replacement(names.group), [port])
            .map(IndexerHistory)
    }

    pub(crate) fn indexer_history_output(
        &mut self,
        input: &IndexerHistory,
        next: &IndexerFeedback,
    ) -> Result<()> {
        self.bind(&input.0, &next.0)
    }
}

impl OpBuilder<'_> {
    pub(crate) fn append_coordinate_history(
        &mut self,
        past: &CoordinateHistory,
        current: &Value,
    ) -> Result<CoordinateHistory> {
        self.builder.check_write(&past.0)?;
        let next = self.concat_position_coordinates(past.value(), current)?;
        Ok(CoordinateHistory(past.0.successor([next])))
    }

    pub(crate) fn concat_position_coordinates(
        &mut self,
        past: &Value,
        current: &Value,
    ) -> Result<Value> {
        self.onnx(
            "Concat",
            &[past.into(), current.into()],
            &[("axis", Attribute::Int(1))],
        )
    }
}

fn compute_dtype(dtype: DataType) -> Result<()> {
    if matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        Ok(())
    } else {
        Err(invalid(format!(
            "sequence state does not support {dtype:?}; choose Float32, Float16 or BFloat16"
        )))
    }
}

/// The operator is independent of how a caller exposes its one field.
/// Only explicit tensor contracts may split fields from a larger tuple.
#[derive(Clone, Debug)]
enum SequenceEdge {
    Native(StateBundle),
    Tensor(Edge<1>),
}

impl SequenceEdge {
    fn native(&self) -> Result<&StateBundle> {
        match self {
            Self::Native(state) => Ok(state),
            Self::Tensor(_) => Err(invalid(
                "tensor feedback requires binding the declared input to its successor, use the tensor output API",
            )),
        }
    }

    fn tensor(&self) -> Result<&Edge<1>> {
        match self {
            Self::Tensor(edge) => Ok(edge),
            Self::Native(_) => Err(invalid(
                "opaque state has no tensor feedback binding, expose the successor on a named state output",
            )),
        }
    }

    fn read(&self, op: &mut OpBuilder<'_>) -> Result<Value> {
        match self {
            Self::Native(state) => {
                let [value]: [Value; 1] = state
                    .read(op)?
                    .try_into()
                    .map_err(|_| invalid("sequence state requires a single field"))?;
                Ok(value)
            }
            Self::Tensor(edge) => {
                op.builder.check_write(edge)?;
                Ok(edge.values[0].clone())
            }
        }
    }

    fn replace(&self, op: &mut OpBuilder<'_>, value: Value) -> Result<Self> {
        Ok(match self {
            Self::Native(state) => {
                Self::Native(state.replace(op, &[(&state.spec().fields[0].name, &value)])?)
            }
            Self::Tensor(edge) => Self::Tensor(edge.successor([value])),
        })
    }
}

fn sequence_port(field: BundleField, names: StateNames<'_>, layer: Option<usize>) -> Port {
    let mut port = fixed_port(
        names.input,
        names.output,
        field.dtype,
        field.shape,
        Some(0),
        Some(ScalarValue::Float(0.)),
    );
    port.layer = layer;
    port
}

/// Float recurrence matrix `[B,Hv,Dk,Dv]`. State storage precision does not
/// change the Float32 arithmetic inside one LinearAttention invocation.
#[derive(Clone, Copy, Debug)]
pub struct RecurrentStateSpec {
    pub batch: Dim,
    pub heads: NonZeroUsize,
    pub key_width: NonZeroUsize,
    pub value_width: NonZeroUsize,
    pub dtype: DataType,
}

#[derive(Clone, Debug)]
pub struct RecurrentState(SequenceEdge);

impl RecurrentStateSpec {
    fn field(self) -> Result<BundleField> {
        compute_dtype(self.dtype)?;
        Ok(BundleField {
            name: "matrix".into(),
            dtype: self.dtype,
            shape: vec![
                self.batch,
                self.heads.get().into(),
                self.key_width.get().into(),
                self.value_width.get().into(),
            ],
        })
    }

    fn port(self, names: StateNames<'_>, layer: Option<usize>) -> Result<Port> {
        Ok(sequence_port(self.field()?, names, layer))
    }
}

/// The gate operands are tied to the exact ONNX update equation.
#[derive(Clone, Copy, Debug)]
pub enum LinearAttentionUpdate<'a> {
    Linear,
    Gated {
        log_decay: &'a Value,
    },
    Delta {
        beta: &'a Value,
    },
    GatedDelta {
        log_decay: &'a Value,
        beta: &'a Value,
    },
}

pub struct LinearAttentionInputs<'a> {
    pub query: &'a Value,
    pub key: &'a Value,
    pub value: &'a Value,
    pub update: LinearAttentionUpdate<'a>,
}

#[derive(Clone, Copy, Debug)]
pub struct LinearAttentionOptions {
    pub query_heads: NonZeroUsize,
    pub key_heads: NonZeroUsize,
    /// Omit for standard grouped-query geometry; specify for grouped value heads.
    pub value_heads: Option<NonZeroUsize>,
    pub scale: f32,
    pub trajectory: bool,
}

impl LinearAttentionOptions {
    pub(crate) fn grouped(key_heads: usize, value_heads: usize) -> Result<Self> {
        let heads = |count| {
            NonZeroUsize::new(count).ok_or_else(|| {
                invalid("LinearAttention grouped key and value head counts must be positive")
            })
        };
        Ok(Self {
            query_heads: heads(key_heads)?,
            key_heads: heads(key_heads)?,
            value_heads: Some(heads(value_heads)?),
            scale: 1.,
            trajectory: false,
        })
    }
}

pub struct LinearAttentionOutput {
    pub output: Value,
    pub next: RecurrentState,
    /// State after each step; there is no entry for the initial matrix.
    pub trajectory: Option<Value>,
}

#[derive(Clone, Copy, Debug)]
pub struct ConvHistorySpec {
    pub batch: Dim,
    pub channels: NonZeroUsize,
    pub kernel: NonZeroUsize,
    pub dilation: NonZeroUsize,
    pub dtype: DataType,
}

impl ConvHistorySpec {
    pub fn history_width(self) -> Result<usize> {
        history_width(self.kernel.get(), self.dilation.get())
    }

    fn field(self) -> Result<BundleField> {
        compute_dtype(self.dtype)?;
        Ok(BundleField {
            name: "history".into(),
            dtype: self.dtype,
            shape: vec![
                self.batch,
                self.channels.get().into(),
                self.history_width()?.into(),
            ],
        })
    }

    fn port(self, names: StateNames<'_>, layer: Option<usize>) -> Result<Port> {
        Ok(sequence_port(self.field()?, names, layer))
    }
}

pub(crate) fn history_width(kernel: usize, dilation: usize) -> Result<usize> {
    kernel.checked_sub(1)
        .and_then(|k| k.checked_mul(dilation))
        .filter(|&n| dilation != 0 && i64::try_from(dilation).is_ok() && i64::try_from(n).is_ok_and(|n| n < i64::MAX))
        .ok_or_else(|| invalid(format!("causal convolution kernel {kernel} and dilation {dilation} must be positive with (kernel-1)*dilation below INT64_MAX")))
}

/// Chronological raw samples `[B,C,dilation*(K-1)]`, independent of output activation.
#[derive(Clone, Debug)]
pub struct ConvHistory {
    edge: SequenceEdge,
    spec: ConvHistorySpec,
}

#[derive(Clone, Debug)]
pub(crate) struct NGramHistory {
    edge: Edge<1>,
    batch: Dim,
    width: usize,
    eos: i64,
}

/// Chronological token IDs and raw convolution samples from one PLE layer.
#[derive(Clone, Debug)]
pub struct PleState {
    pub(crate) tokens: NGramHistory,
    pub(crate) convolution: ConvHistory,
}

impl PleState {
    fn tuple(&self) -> Result<Edge<2>> {
        let tokens = &self.tokens.edge;
        let conv = self.convolution.edge.tensor()?;
        if tokens.anchor != conv.anchor || tokens.is_input != conv.is_input {
            return Err(invalid(
                "PLE feedback requires token and convolution histories from the same declaration; supply both inputs or both successors",
            ));
        }
        Ok(tokens.with_values(
            [tokens.values[0].clone(), conv.values[0].clone()],
            tokens.is_input,
        ))
    }
}

impl NGramHistory {
    pub(crate) fn check_consumer(
        &self,
        op: &OpBuilder<'_>,
        lookup: &NGramLookup,
        batch: &DimExpr,
    ) -> Result<()> {
        op.builder.check_write(&self.edge)?;
        if &DimExpr::from(self.batch) != batch
            || self.width != lookup.history_length()
            || self.eos != lookup.boundary_token_id()
        {
            return Err(invalid(format!(
                "n-gram history batch/width/EOS {:?}/{}/{} do not match the input batch {:?} and lookup width/EOS {}/{}; declare history from that module",
                self.batch,
                self.width,
                self.eos,
                batch,
                lookup.history_length(),
                lookup.boundary_token_id(),
            )));
        }
        Ok(())
    }
}

impl NGramLookup {
    pub(crate) fn forward_with_history(
        &self,
        op: &mut OpBuilder<'_>,
        token_ids: Value,
        history: &NGramHistory,
        valid_tokens: Option<&Value>,
    ) -> Result<(Value, NGramHistory)> {
        let batch = op
            .type_info(&token_ids)?
            .and_then(|ty| ty.shape.first())
            .ok_or_else(|| invalid("n-gram history requires token IDs with a known batch axis"))?;
        history.check_consumer(op, self, batch)?;
        let result = self.forward_with_prefix(
            op,
            NGramInputs {
                token_ids,
                past_tokens: history.edge.values[0].clone(),
            },
            valid_tokens,
        )?;
        Ok((
            result.embeddings,
            NGramHistory {
                edge: history.edge.successor([result.present_tokens]),
                ..history.clone()
            },
        ))
    }
}

/// Raw convolution history and the grouped matrix of the same gated-delta layer.
#[derive(Clone, Debug)]
pub struct GatedDeltaState {
    pub(crate) convolution: ConvHistory,
    pub(crate) recurrent: RecurrentState,
}

/// Raw convolution history and the gated recurrence matrix of a Mamba mixer.
#[derive(Clone, Debug)]
pub struct MambaState {
    pub(crate) convolution: ConvHistory,
    pub(crate) recurrent: RecurrentState,
}

fn feedback_operands<'a>(
    conv: &'a ConvHistory,
    recurrent: &'a RecurrentState,
) -> Result<(&'a Value, &'a Value)> {
    Ok((
        &conv.edge.tensor()?.values[0],
        &recurrent.0.tensor()?.values[0],
    ))
}

fn feedback_tuple(conv: &ConvHistory, recurrent: &RecurrentState, mixer: &str) -> Result<Edge<2>> {
    let conv = conv.edge.tensor()?;
    let recurrent = recurrent.0.tensor()?;
    let [history, matrix] = [&conv.values[0], &recurrent.values[0]];
    if conv.anchor != recurrent.anchor || conv.is_input != recurrent.is_input {
        return Err(invalid(format!(
            "{mixer} feedback requires convolution and recurrence from the same declaration; supply both inputs or both successors"
        )));
    }
    Ok(conv.with_values([history.clone(), matrix.clone()], conv.is_input))
}

impl GatedDeltaState {
    pub(crate) fn operands(&self) -> Result<(&Value, &Value)> {
        feedback_operands(&self.convolution, &self.recurrent)
    }

    fn tuple(&self) -> Result<Edge<2>> {
        feedback_tuple(&self.convolution, &self.recurrent, "gated-delta")
    }
}

impl MambaState {
    pub(crate) fn operands(&self) -> Result<(&Value, &Value)> {
        feedback_operands(&self.convolution, &self.recurrent)
    }

    fn tuple(&self) -> Result<Edge<2>> {
        feedback_tuple(&self.convolution, &self.recurrent, "Mamba")
    }
}

impl ConvHistory {
    pub(crate) fn batch(&self) -> Dim {
        self.spec.batch
    }

    pub(crate) fn check_consumer(
        &self,
        op: &OpBuilder<'_>,
        channels: usize,
        kernel: usize,
        dilation: NonZeroUsize,
        dtype: DataType,
    ) -> Result<()> {
        if let SequenceEdge::Tensor(edge) = &self.edge {
            op.builder.check_write(edge)?;
        }
        if self.spec.channels.get() != channels
            || self.spec.kernel.get() != kernel
            || self.spec.dilation != dilation
            || self.spec.dtype != dtype
        {
            return Err(invalid(format!(
                "history {:?} does not match causal convolution with {channels} channels, kernel {kernel}, dilation {dilation} and dtype {dtype:?}; declare a history from that module",
                self.spec
            )));
        }
        Ok(())
    }
}

impl GraphBuilder {
    pub(crate) fn audio_downsample_history_input(
        &mut self,
        names: StateNames<'_>,
        layer: usize,
        channels: usize,
        frequency: usize,
        temporal_kernel: usize,
        stride: usize,
    ) -> Result<AudioDownsampleHistory> {
        let history = temporal_kernel.checked_sub(stride).ok_or_else(|| {
            invalid(format!(
                "audio downsample layer {layer} stride {stride} exceeds temporal kernel {temporal_kernel}; use a stride no larger than the temporal kernel"
            ))
        })?;
        let width = i64::try_from(history).map_err(|_| {
            invalid(format!(
                "audio downsample layer {layer} history {history} exceeds INT64; reduce the temporal kernel"
            ))
        })?;
        let mut port = fixed_port(
            names.input,
            names.output,
            DataType::Float32,
            vec![1.into(), channels.into(), frequency.into(), history.into()],
            Some(0),
            Some(ScalarValue::Float(0.)),
        );
        port.layer = Some(layer);
        let edge = self.declare(replacement(names.group), [port])?;
        Ok(AudioDownsampleHistory { edge, width })
    }

    pub(crate) fn audio_downsample_history_output(
        &mut self,
        input: &AudioDownsampleHistory,
        next: &AudioDownsampleFeedback,
    ) -> Result<()> {
        self.bind(&input.edge, &next.0)
    }

    /// A metadata-free checkpoint. The caller supplies the initial value.
    pub fn recurrent_state_input(
        &mut self,
        name: &str,
        spec: RecurrentStateSpec,
    ) -> Result<RecurrentState> {
        let edge = SequenceEdge::Native(self.bundle_input(
            name,
            BundleSpec {
                schema: "pkg.nxrt.linear_attention.bhkv.v1".into(),
                fields: vec![spec.field()?],
            },
        )?);
        Ok(RecurrentState(edge))
    }

    pub fn recurrent_state_output(&mut self, name: &str, next: &RecurrentState) -> Result<()> {
        self.bundle_output(name, next.0.native()?)
    }

    /// Declare an explicit tensor feedback contract for a tensor workflow.
    pub fn tensor_recurrent_state_input(
        &mut self,
        names: StateNames<'_>,
        spec: RecurrentStateSpec,
    ) -> Result<RecurrentState> {
        self.declare_recurrent_state(names, spec, None)
    }

    pub(crate) fn declare_recurrent_state(
        &mut self,
        names: StateNames<'_>,
        spec: RecurrentStateSpec,
        layer: Option<usize>,
    ) -> Result<RecurrentState> {
        let group = replacement(names.group);
        self.declare(group, [spec.port(names, layer)?])
            .map(|edge| RecurrentState(SequenceEdge::Tensor(edge)))
    }

    pub fn tensor_recurrent_state_output(
        &mut self,
        input: &RecurrentState,
        next: &RecurrentState,
    ) -> Result<()> {
        self.bind(input.0.tensor()?, next.0.tensor()?)
    }

    /// A metadata-free checkpoint. The caller supplies the initial value.
    pub fn conv_history_input(&mut self, name: &str, spec: ConvHistorySpec) -> Result<ConvHistory> {
        let edge = SequenceEdge::Native(self.bundle_input(
            name,
            BundleSpec {
                schema: "pkg.nxrt.causal_conv.bct.v1".into(),
                fields: vec![spec.field()?],
            },
        )?);
        Ok(ConvHistory { edge, spec })
    }

    pub fn conv_history_output(&mut self, name: &str, next: &ConvHistory) -> Result<()> {
        self.bundle_output(name, next.edge.native()?)
    }

    /// Declare an explicit tensor feedback contract for a tensor workflow.
    pub fn tensor_conv_history_input(
        &mut self,
        names: StateNames<'_>,
        spec: ConvHistorySpec,
    ) -> Result<ConvHistory> {
        self.declare_conv_history(names, spec, None)
    }

    pub(crate) fn declare_conv_history(
        &mut self,
        names: StateNames<'_>,
        spec: ConvHistorySpec,
        layer: Option<usize>,
    ) -> Result<ConvHistory> {
        let group = replacement(names.group);
        let edge = self.declare(group, [spec.port(names, layer)?])?;
        Ok(ConvHistory {
            edge: SequenceEdge::Tensor(edge),
            spec,
        })
    }

    pub fn tensor_conv_history_output(
        &mut self,
        input: &ConvHistory,
        next: &ConvHistory,
    ) -> Result<()> {
        self.bind(input.edge.tensor()?, next.edge.tensor()?)
    }

    pub(crate) fn declare_ple_state(
        &mut self,
        group: &str,
        [(tokens_in, tokens_out), (conv_in, conv_out)]: [(&str, &str); 2],
        layer: usize,
        lookup: &NGramLookup,
        convolution: ConvHistorySpec,
    ) -> Result<PleState> {
        let batch = convolution.batch;
        let width = lookup.history_length();
        let eos = lookup.boundary_token_id();
        let mut tokens = fixed_port(
            tokens_in,
            tokens_out,
            DataType::Int64,
            vec![batch, width.into()],
            Some(0),
            Some(ScalarValue::Integer(eos)),
        );
        tokens.layer = Some(layer);
        let edge = self.declare(
            replacement(group),
            [
                tokens,
                convolution.port(
                    StateNames {
                        group,
                        input: conv_in,
                        output: conv_out,
                    },
                    Some(layer),
                )?,
            ],
        )?;
        let [tokens, history] = edge.values.clone();
        Ok(PleState {
            tokens: NGramHistory {
                edge: edge.with_values([tokens], true),
                batch,
                width,
                eos,
            },
            convolution: ConvHistory {
                edge: SequenceEdge::Tensor(edge.with_values([history], true)),
                spec: convolution,
            },
        })
    }

    /// Bind both histories as one replacement; neither port can be bound alone.
    pub fn ple_state_output(&mut self, input: &PleState, next: &PleState) -> Result<()> {
        self.bind(&input.tuple()?, &next.tuple()?)
    }

    pub(crate) fn declare_gated_delta_state(
        &mut self,
        group: &str,
        ports: [(&str, &str); 2],
        layer: Option<usize>,
        convolution: ConvHistorySpec,
        recurrent: RecurrentStateSpec,
    ) -> Result<GatedDeltaState> {
        let (convolution, recurrent) =
            self.declare_conv_recurrent_state(group, ports, layer, convolution, recurrent)?;
        Ok(GatedDeltaState {
            convolution,
            recurrent,
        })
    }

    pub(crate) fn declare_mamba_state(
        &mut self,
        group: &str,
        ports: [(&str, &str); 2],
        layer: Option<usize>,
        convolution: ConvHistorySpec,
        recurrent: RecurrentStateSpec,
    ) -> Result<MambaState> {
        let (convolution, recurrent) =
            self.declare_conv_recurrent_state(group, ports, layer, convolution, recurrent)?;
        Ok(MambaState {
            convolution,
            recurrent,
        })
    }

    pub(crate) fn mamba_state_output(
        &mut self,
        input: &MambaState,
        next: &MambaState,
    ) -> Result<()> {
        self.bind(&input.tuple()?, &next.tuple()?)
    }

    fn declare_conv_recurrent_state(
        &mut self,
        group: &str,
        [(conv_in, conv_out), (rec_in, rec_out)]: [(&str, &str); 2],
        layer: Option<usize>,
        convolution: ConvHistorySpec,
        recurrent: RecurrentStateSpec,
    ) -> Result<(ConvHistory, RecurrentState)> {
        let edge = self.declare(
            replacement(group),
            [
                convolution.port(
                    StateNames {
                        group,
                        input: conv_in,
                        output: conv_out,
                    },
                    layer,
                )?,
                recurrent.port(
                    StateNames {
                        group,
                        input: rec_in,
                        output: rec_out,
                    },
                    layer,
                )?,
            ],
        )?;
        let [history, matrix] = edge.values.clone();
        Ok((
            ConvHistory {
                edge: SequenceEdge::Tensor(edge.with_values([history], true)),
                spec: convolution,
            },
            RecurrentState(SequenceEdge::Tensor(edge.with_values([matrix], true))),
        ))
    }

    /// Bind both typed successors as a single replacement.
    pub fn gated_delta_state_output(
        &mut self,
        input: &GatedDeltaState,
        next: &GatedDeltaState,
    ) -> Result<()> {
        self.bind(&input.tuple()?, &next.tuple()?)
    }
}

impl OpBuilder<'_> {
    pub(crate) fn append_indexer_keys(
        &mut self,
        past: &IndexerHistory,
        keys: &Value,
    ) -> Result<IndexerFeedback> {
        self.builder.check_write(&past.0)?;
        let full = self.onnx(
            "Concat",
            &[(&past.0.values[0]).into(), keys.into()],
            &[("axis", Attribute::Int(1))],
        )?;
        Ok(IndexerFeedback(past.0.successor([full])))
    }

    pub(crate) fn audio_downsample_history(
        &mut self,
        history: &AudioDownsampleHistory,
        input: &Value,
    ) -> Result<(Value, AudioDownsampleFeedback)> {
        self.builder.check_write(&history.edge)?;
        let combined = self.onnx(
            "Concat",
            &[(&history.edge.values[0]).into(), input.into()],
            &[("axis", Attribute::Int(3))],
        )?;
        let width = history.width;
        let end = if width == 0 { 0 } else { i64::MAX };
        let tail = self.onnx(
            "Slice",
            &[
                (&combined).into(),
                Input::Ints(&[-width]),
                Input::Ints(&[end]),
                Input::Ints(&[3]),
            ],
            &[],
        )?;
        Ok((
            combined,
            AudioDownsampleFeedback(history.edge.successor([tail])),
        ))
    }

    /// Emit exact opset-29 LinearAttention with immutable input state and one
    /// successor. Graph output precision follows the declared ONNX operands.
    pub fn linear_attention(
        &mut self,
        input: LinearAttentionInputs<'_>,
        state: &RecurrentState,
        options: LinearAttentionOptions,
    ) -> Result<LinearAttentionOutput> {
        let past = state.0.read(self)?;
        let (output, present, trajectory) =
            emit_linear_attention(self, input, Some(&past), options)?;
        Ok(LinearAttentionOutput {
            output,
            next: RecurrentState(state.0.replace(self, present)?),
            trajectory,
        })
    }

    /// Emit depthwise opset-29 causal convolution. Chunk length may be zero;
    /// that invocation still returns a new edge with the unchanged raw history.
    pub fn causal_conv(
        &mut self,
        input: &Value,
        history: &ConvHistory,
        weight: &Value,
        bias: Option<&Value>,
        activation: ShortConvActivation,
    ) -> Result<(Value, ConvHistory)> {
        self.causal_conv_with_prefix(input, history, weight, bias, activation, None)
    }

    pub(crate) fn causal_conv_with_prefix(
        &mut self,
        input: &Value,
        history: &ConvHistory,
        weight: &Value,
        bias: Option<&Value>,
        activation: ShortConvActivation,
        prefix_history_indices: Option<&Value>,
    ) -> Result<(Value, ConvHistory)> {
        let past = &history.edge.read(self)?;
        let (output, present) = emit_causal_conv(
            self,
            input,
            weight,
            bias,
            Some(past),
            history.spec.dilation.get() as i64,
            activation,
        )?;
        // The convolution still evaluates the full chunk; only accepted raw
        // samples belong in the persisted history.
        let present = if let Some(indices) = prefix_history_indices {
            let combined = self.onnx(
                "Concat",
                &[past.into(), input.into()],
                &[("axis", Attribute::Int(2))],
            )?;
            self.onnx(
                "Gather",
                &[(&combined).into(), indices.into()],
                &[("axis", Attribute::Int(2))],
            )?
        } else {
            present
        };
        Ok((
            output,
            ConvHistory {
                edge: history.edge.replace(self, present)?,
                spec: history.spec,
            },
        ))
    }
}

pub(crate) fn emit_linear_attention(
    op: &mut OpBuilder<'_>,
    input: LinearAttentionInputs<'_>,
    past: Option<&Value>,
    options: LinearAttentionOptions,
) -> Result<(Value, Value, Option<Value>)> {
    let (rule, decay, beta) = match input.update {
        LinearAttentionUpdate::Linear => ("linear", None, None),
        LinearAttentionUpdate::Gated { log_decay } => ("gated", Some(log_decay), None),
        LinearAttentionUpdate::Delta { beta } => ("delta", None, Some(beta)),
        LinearAttentionUpdate::GatedDelta { log_decay, beta } => {
            ("gated_delta", Some(log_decay), Some(beta))
        }
    };
    if !options.scale.is_finite() || options.scale <= 0. {
        return Err(invalid("LinearAttention scale must be finite and positive"));
    }
    let heads = |n: NonZeroUsize| {
        i64::try_from(n.get()).map_err(|_| invalid("LinearAttention head count exceeds INT64"))
    };
    let mut attrs = vec![
        ("q_num_heads", Attribute::Int(heads(options.query_heads)?)),
        ("kv_num_heads", Attribute::Int(heads(options.key_heads)?)),
        ("scale", Attribute::Float(options.scale)),
        ("update_rule", Attribute::String(rule.as_bytes().to_vec())),
    ];
    if let Some(value_heads) = options.value_heads {
        attrs.push(("v_num_heads", Attribute::Int(heads(value_heads)?)));
    }
    let dtype = op.type_info(input.query)?.map(|ty| ty.dtype);
    if let Some(dtype) = dtype {
        compute_dtype(dtype)?;
    }
    for operand in [Some(input.key), Some(input.value), decay, beta]
        .into_iter()
        .flatten()
    {
        if let Some(ty) = op.type_info(operand)?
            && dtype.is_some_and(|dtype| dtype != ty.dtype)
        {
            return Err(invalid(format!(
                "LinearAttention Q/K/V and gates must share activation dtype {dtype:?}; got {:?}",
                ty.dtype
            )));
        }
    }
    let values = op.onnx_multi(
        "LinearAttention",
        if options.trajectory { 3 } else { 2 },
        &[
            input.query.into(),
            input.key.into(),
            input.value.into(),
            past.map_or(Input::Missing, Input::Value),
            decay.map_or(Input::Missing, Input::Value),
            beta.map_or(Input::Missing, Input::Value),
        ],
        &attrs,
    )?;
    let mut values = values.into_iter();
    let output = values
        .next()
        .ok_or_else(|| invalid("LinearAttention omitted output"))?;
    let present = values
        .next()
        .ok_or_else(|| invalid("LinearAttention omitted present_state"))?;
    Ok((output, present, values.next()))
}

pub(crate) fn emit_causal_conv(
    op: &mut OpBuilder<'_>,
    input: &Value,
    weight: &Value,
    bias: Option<&Value>,
    past: Option<&Value>,
    dilation: i64,
    activation: ShortConvActivation,
) -> Result<(Value, Value)> {
    let [output, present]: [Value; 2] = op
        .onnx_multi(
            "CausalConvWithState",
            2,
            &[
                input.into(),
                weight.into(),
                bias.map_or(Input::Missing, Input::Value),
                past.map_or(Input::Missing, Input::Value),
            ],
            &[
                ("dilation", Attribute::Int(dilation)),
                (
                    "activation",
                    Attribute::String(match activation {
                        ShortConvActivation::None => b"none".to_vec(),
                        ShortConvActivation::Silu => b"silu".to_vec(),
                    }),
                ),
            ],
        )?
        .try_into()
        .map_err(|_| invalid("CausalConvWithState omitted output or present history"))?;
    Ok((output, present))
}

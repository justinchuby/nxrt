use super::{
    Edge, invalid,
    sequence::{StateNames, fixed_port, replacement},
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, OpBuilder, Value},
};
use nxrt_ir::{Attribute, DataType, Dim};
use nxrt_metadata::ScalarValue;
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecurrentCell {
    Rnn,
    Gru,
    Lstm,
}

impl RecurrentCell {
    fn contract(self) -> (&'static str, usize, usize) {
        match self {
            Self::Rnn => ("RNN", 1, 1),
            Self::Gru => ("GRU", 3, 1),
            Self::Lstm => ("LSTM", 4, 2),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum RecurrentLayout {
    TimeMajor,
    BatchMajor,
}

impl RecurrentLayout {
    fn axes(self) -> (usize, usize, usize) {
        match self {
            Self::TimeMajor => (0, 1, 1),
            Self::BatchMajor => (1, 0, 0),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum RecurrentDirection {
    Forward,
    Reverse,
    Bidirectional,
}

#[derive(Clone, Copy, Debug)]
pub struct HiddenStateSpec {
    pub cell: RecurrentCell,
    pub batch: Dim,
    pub width: NonZeroUsize,
    pub dtype: DataType,
    pub layout: RecurrentLayout,
}

#[derive(Clone, Debug)]
enum HiddenEdge {
    H(Edge<1>),
    Hc(Edge<2>),
}

/// One H or one atomic (H,C) successor; an individual LSTM port cannot be bound.
#[derive(Clone, Debug)]
pub struct HiddenState {
    edge: HiddenEdge,
    spec: HiddenStateSpec,
}

pub struct RecurrentInputs<'a> {
    pub sequence: &'a Value,
    pub input_weights: &'a Value,
    pub recurrent_weights: &'a Value,
    pub bias: Option<&'a Value>,
    /// Number of active samples per batch lane in this chunk.
    pub sequence_lens: Option<&'a Value>,
    pub peepholes: Option<&'a Value>,
}

pub struct RecurrentOptions<'a> {
    pub direction: RecurrentDirection,
    pub sequence_output: bool,
    /// Standard cell attributes (`activations`, `clip`, and cell-specific gates).
    /// Layout, direction and hidden size are controlled by the typed declaration.
    pub attributes: &'a [(&'a str, Attribute)],
}

pub struct RecurrentOutput {
    pub sequence: Option<Value>,
    pub next: HiddenState,
}

impl GraphBuilder {
    pub fn hidden_state_input(
        &mut self,
        names: StateNames<'_>,
        spec: HiddenStateSpec,
        cell_ports: Option<(&str, &str)>,
    ) -> Result<HiddenState> {
        if !matches!(
            spec.dtype,
            DataType::Float32 | DataType::Float64 | DataType::Float16 | DataType::BFloat16
        ) || spec.batch == Dim::Static(0)
            || spec
                .width
                .get()
                .checked_mul(spec.cell.contract().1 * 2)
                .is_none_or(|n| i64::try_from(n).is_err())
        {
            return Err(invalid(format!(
                "hidden state requires a floating dtype, positive batch and representable gate geometry; got {spec:?}"
            )));
        }
        let (_, _, batch_axis) = spec.layout.axes();
        let mut shape = vec![1.into(), 1.into(), spec.width.get().into()];
        shape[batch_axis] = spec.batch;
        let port = |input, output| {
            fixed_port(
                input,
                output,
                spec.dtype,
                shape.clone(),
                Some(batch_axis),
                Some(ScalarValue::Float(0.)),
            )
        };
        let hidden = port(names.input, names.output);
        use nxrt_metadata::StateGroupProperties;
        let mut group = replacement(names.group);
        group.properties = Some(match spec.cell {
            RecurrentCell::Rnn => StateGroupProperties::Rnn,
            RecurrentCell::Gru => StateGroupProperties::Gru,
            RecurrentCell::Lstm => StateGroupProperties::Lstm,
        });
        let edge = match (spec.cell, cell_ports) {
            (RecurrentCell::Lstm, Some((input, output))) => {
                HiddenEdge::Hc(self.declare(group, [hidden, port(input, output)])?)
            }
            (RecurrentCell::Lstm, None) => {
                return Err(invalid(
                    "LSTM requires both H and C feedback ports; declare them as one pair",
                ));
            }
            (_, Some(_)) => {
                return Err(invalid("RNN or GRU carries only H; omit C feedback ports"));
            }
            (_, None) => HiddenEdge::H(self.declare(group, [hidden])?),
        };
        Ok(HiddenState { edge, spec })
    }

    pub fn hidden_state_output(&mut self, input: &HiddenState, next: &HiddenState) -> Result<()> {
        match (&input.edge, &next.edge) {
            (HiddenEdge::H(a), HiddenEdge::H(b)) => self.bind(a, b),
            (HiddenEdge::Hc(a), HiddenEdge::Hc(b)) => self.bind(a, b),
            _ => Err(invalid(
                "hidden state successor changes tuple arity; bind the original H or (H,C) declaration",
            )),
        }
    }
}

impl OpBuilder<'_> {
    /// Forward-only chunk semantics. A lane with no active input keeps its
    /// previous carry even though the raw ONNX cell reports a zero final value.
    pub fn recurrent(
        &mut self,
        input: RecurrentInputs<'_>,
        state: &HiddenState,
        options: RecurrentOptions<'_>,
    ) -> Result<RecurrentOutput> {
        if !matches!(options.direction, RecurrentDirection::Forward) {
            return Err(crate::MobiusError::UnsupportedStateExport(
                "reverse and bidirectional recurrent cells are not forward-chunk equivalent; author a full-sequence ONNX cell without feedback",
            ));
        }
        let spec = state.spec;
        let (op, gates, carries) = spec.cell.contract();
        let (time_axis, batch_axis, state_batch) = spec.layout.axes();
        let (hidden, cell) = match &state.edge {
            HiddenEdge::H(edge) => {
                self.builder.check_write(edge)?;
                (&edge.values[0], None)
            }
            HiddenEdge::Hc(edge) => {
                self.builder.check_write(edge)?;
                (&edge.values[0], Some(&edge.values[1]))
            }
        };
        let x = tensor(self, input.sequence, 3, spec.dtype, "X")?;
        let h = tensor(self, hidden, 3, spec.dtype, "H")?;
        if differ(
            x.shape[batch_axis].as_const(),
            h.shape[state_batch].as_const(),
        ) {
            return Err(invalid(
                "recurrent X batch does not match H; use the declared layout and lane mapping",
            ));
        }
        let width = spec.width.get() as i64;
        let gate_width = (gates as i64) * width;
        for (value, label, expected) in [
            (
                Some(input.input_weights),
                "W",
                &[Some(1), Some(gate_width), x.shape[2].as_const()][..],
            ),
            (
                Some(input.recurrent_weights),
                "R",
                &[Some(1), Some(gate_width), Some(width)][..],
            ),
            (input.bias, "B", &[Some(1), Some(2 * gate_width)][..]),
            (input.peepholes, "P", &[Some(1), width.checked_mul(3)][..]),
        ] {
            if let Some(value) = value
                && (label == "P" && spec.cell != RecurrentCell::Lstm
                    || tensor(self, value, expected.len(), spec.dtype, label)?
                        .shape
                        .iter()
                        .zip(expected)
                        .any(|(axis, size)| differ(axis.as_const(), *size)))
            {
                return Err(invalid(format!(
                    "{op} operand {label} does not match cell geometry {expected:?}; use the standard forward layout"
                )));
            }
        }
        if let Some(lens) = input.sequence_lens
            && differ(
                tensor(self, lens, 1, DataType::Int32, "sequence_lens")?.shape[0].as_const(),
                x.shape[batch_axis].as_const(),
            )
        {
            return Err(invalid(
                "sequence_lens must have one Int32 length per batch lane",
            ));
        }
        let mut attrs = vec![
            ("hidden_size", Attribute::Int(width)),
            ("layout", Attribute::Int(i64::from(batch_axis == 0))),
        ];
        for &(name, ref value) in options.attributes {
            if !(matches!(
                name,
                "activations" | "activation_alpha" | "activation_beta" | "clip"
            ) || name == "linear_before_reset" && spec.cell == RecurrentCell::Gru
                || name == "input_forget" && spec.cell == RecurrentCell::Lstm)
            {
                return Err(invalid(format!(
                    "{op} attribute {name:?} is not valid for this typed forward cell"
                )));
            }
            attrs.push((name, value.clone()));
        }
        let operands = [
            input.sequence.into(),
            input.input_weights.into(),
            input.recurrent_weights.into(),
            optional(input.bias),
            optional(input.sequence_lens),
            hidden.into(),
            optional(cell),
            optional(input.peepholes),
        ];
        let mut values = if options.sequence_output {
            let mut values = self
                .onnx_multi(op, carries + 1, &operands, &attrs)?
                .into_iter();
            let sequence = values.next();
            (sequence, values)
        } else {
            (
                None,
                self.onnx_without_first_output(op, carries + 1, &operands, &attrs)?
                    .into_iter(),
            )
        };
        let active = if let Some(lengths) = input.sequence_lens {
            let lengths = self.cast(lengths, DataType::Int64)?;
            let active = self.onnx("Greater", &[(&lengths).into(), Input::I64(0)], &[])?;
            let axes = if state_batch == 0 { [1, 2] } else { [0, 2] };
            self.onnx("Unsqueeze", &[(&active).into(), Input::Ints(&axes)], &[])?
        } else {
            let axis = time_axis as i64;
            let length = self.onnx(
                "Shape",
                &[input.sequence.into()],
                &[
                    ("start", Attribute::Int(axis)),
                    ("end", Attribute::Int(axis + 1)),
                ],
            )?;
            self.onnx("Greater", &[(&length).into(), Input::I64(0)], &[])?
        };
        let mut preserve_inactive = |past: &Value| {
            let candidate = values
                .1
                .next()
                .ok_or_else(|| invalid(format!("{op} did not emit all state outputs")))?;
            self.onnx(
                "Where",
                &[(&active).into(), (&candidate).into(), past.into()],
                &[],
            )
        };
        let next = match &state.edge {
            HiddenEdge::H(edge) => {
                HiddenEdge::H(edge.successor([preserve_inactive(&edge.values[0])?]))
            }
            HiddenEdge::Hc(edge) => HiddenEdge::Hc(edge.successor([
                preserve_inactive(&edge.values[0])?,
                preserve_inactive(&edge.values[1])?,
            ])),
        };
        Ok(RecurrentOutput {
            sequence: values.0,
            next: HiddenState { edge: next, spec },
        })
    }
}

fn optional(value: Option<&Value>) -> Input<'_> {
    value.map_or(Input::Missing, Input::Value)
}

fn differ(a: Option<i64>, b: Option<i64>) -> bool {
    matches!((a, b), (Some(a), Some(b)) if a != b)
}

fn tensor<'a>(
    op: &'a OpBuilder<'_>,
    value: &Value,
    rank: usize,
    dtype: DataType,
    name: &str,
) -> Result<&'a nxrt_shape_inference::TypeInfo> {
    op.type_info(value)?
        .filter(|ty| ty.rank() == rank && ty.dtype == dtype)
        .ok_or_else(|| {
            invalid(format!(
                "recurrent operand {name} requires rank {rank} and dtype {dtype:?}"
            ))
        })
}

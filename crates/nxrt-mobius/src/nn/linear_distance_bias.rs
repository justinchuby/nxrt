//! Position-ordered causality and head-specific linear distance bias.
//! Int32 coordinates widen before subtraction; the distance never overflows Int64.
use crate::{
    MobiusError, Result,
    builder::{Input, KvState, Module, OpBuilder, Value},
};
use nxrt_ir::{DataType, TensorData};

pub struct PositionBiasInputs {
    pub query_positions: Value,
    pub key_positions: Value,
}
#[derive(Clone)]
pub struct LinearDistanceBias {
    slopes: TensorData,
}
/// Typed ONNX Attention input-mask value; composition preserves mask semantics.
pub struct PositionMaskValue {
    kind: PositionMaskKind,
}
enum PositionMaskKind {
    Boolean(Value),
    Additive(Value),
}
impl PositionMaskValue {
    /// Apply visibility to additive scores without changing the positions
    /// of later keys. Hidden keys contribute no softmax mass.
    pub fn restrict_bias(
        op: &mut OpBuilder<'_>,
        bias: Value,
        keep: Option<&Value>,
    ) -> Result<Value> {
        if !op
            .type_info(&bias)?
            .is_some_and(|ty| ty.dtype == DataType::Float32)
        {
            return Err(invalid(
                "supply an FP32 additive bias before applying key visibility",
            ));
        }
        let Some(keep) = keep else { return Ok(bias) };
        let scores = Self {
            kind: PositionMaskKind::Additive(bias),
        };
        Ok(scores.intersect(op, keep.clone())?.into_value())
    }
    pub(crate) fn restrict_visibility(
        op: &mut OpBuilder<'_>,
        mask: Value,
        keep: Option<&Value>,
    ) -> Result<Value> {
        let Some(keep) = keep else { return Ok(mask) };
        let scores = Self {
            kind: PositionMaskKind::Boolean(mask),
        };
        Ok(scores.intersect(op, keep.clone())?.into_value())
    }
    pub fn into_value(self) -> Value {
        match self.kind {
            PositionMaskKind::Boolean(value) | PositionMaskKind::Additive(value) => value,
        }
    }
    pub fn intersect(self, op: &mut OpBuilder<'_>, keep: Value) -> Result<Self> {
        let info = op.type_info(&keep)?;
        if !info.is_some_and(|v| v.dtype == DataType::Bool) {
            return Err(invalid(format!(
                "local keep mask has type {info:?}; require a Boolean keep mask before intersecting position causality"
            )));
        }
        match self.kind {
            PositionMaskKind::Boolean(value) => Ok(Self {
                kind: PositionMaskKind::Boolean(op.onnx(
                    "And",
                    &[(&keep).into(), (&value).into()],
                    &[],
                )?),
            }),
            PositionMaskKind::Additive(value) => Ok(Self {
                kind: PositionMaskKind::Additive(op.onnx(
                    "Where",
                    &[
                        (&keep).into(),
                        (&value).into(),
                        Input::F32(f32::NEG_INFINITY),
                    ],
                    &[],
                )?),
            }),
        }
    }
}
#[derive(Clone)]
pub struct PositionCausalMask {
    bias: Option<LinearDistanceBias>,
}
fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("position attention mask: {detail}"))
}
pub(super) fn validate(op: &OpBuilder<'_>, input: &PositionBiasInputs) -> Result<()> {
    // Inspect both real graph origins before any cast, axes or slope literal.
    let query = op.type_info(&input.query_positions)?;
    let key = op.type_info(&input.key_positions)?;
    for (name, info) in [("query_positions", query), ("key_positions", key)] {
        if !info.is_some_and(|v| v.dtype == DataType::Int32 && v.rank() == 2) {
            return Err(invalid(format!(
                "{name} has declared type {info:?}; require actual Int32 [batch,tokens] coordinates, with checked range conversion at the caller rather than an unchecked Int64 narrowing cast"
            )));
        }
    }
    let query = query.expect("checked declared query shape");
    let key = key.expect("checked declared key shape");
    if query.shape[0] != key.shape[0] {
        return Err(invalid(format!(
            "query batch {:?} differs from key batch {:?}; use the same declared batch extent/symbol for actual position history",
            query.shape[0], key.shape[0]
        )));
    }
    Ok(())
}
pub(super) fn layout(op: &mut OpBuilder<'_>, input: PositionBiasInputs) -> Result<(Value, Value)> {
    let query = op.position_cast(&input.query_positions, DataType::Int64)?;
    let key = op.position_cast(&input.key_positions, DataType::Int64)?;
    let query = op.onnx("Unsqueeze", &[(&query).into(), Input::Ints(&[1, 3])], &[])?;
    let key = op.onnx("Unsqueeze", &[(&key).into(), Input::Ints(&[1, 2])], &[])?;
    Ok((query, key))
}
impl LinearDistanceBias {
    /// Slopes are explicit mathematical coefficients, not source bindings.
    /// Finite zero and signed slopes are valid; source sentinel policy is cold.
    pub fn new(slopes: Vec<f32>) -> Result<Self> {
        if slopes.is_empty()
            || slopes.len() > i64::MAX as usize
            || slopes.len().checked_mul(4).is_none()
        {
            return Err(invalid(format!(
                "head slope count {} must be positive and its Float32 vector shape/byte extent representable; correct the actual source head geometry",
                slopes.len()
            )));
        }
        if let Some((index, value)) = slopes.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(invalid(format!(
                "head slope {index} of {} is {value}; supply finite Float32 source-derived coefficients",
                slopes.len()
            )));
        }
        let heads = slopes.len();
        Ok(Self {
            slopes: TensorData::from_raw(
                DataType::Float32,
                vec![1, heads, 1, 1],
                slopes.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
        })
    }
    /// Broadcast a bias over chronological keys. Under append causality,
    /// dropping the query coordinate changes each row by a softmax-invariant constant.
    pub(crate) fn for_appended_keys(
        &self,
        op: &mut OpBuilder<'_>,
        query: &Value,
        past_key: &Value,
    ) -> Result<Value> {
        let query_rank = op.type_info(query)?.map(|t| t.rank());
        let past_rank = op.type_info(past_key)?.map(|t| t.rank());
        let query_axis = match (query_rank, past_rank) {
            (Some(3), Some(4)) => 1,
            (Some(4), Some(4)) => 2,
            _ => {
                return Err(invalid(format!(
                    "append-order bias requires rank-three packed or rank-four head-major queries and rank-four past K/V; got query rank {query_rank:?}, past key rank {past_rank:?}"
                )));
            }
        };
        let current = op.axis_extent(query, query_axis)?;
        let past = op.axis_extent(past_key, 2)?;
        let total = op.add(&past, &current)?;
        self.for_length(op, total)
    }

    /// Return FP32 [1,H,1,L] with slope[h] * j at chronological key j.
    /// Pass the result to attention on this same version. For causal
    /// softmax this omits a query-dependent constant shared by all keys.
    /// This uses KVRead and can require tensor fallback on paged stores.
    pub fn for_history(&self, op: &mut OpBuilder<'_>, history: &KvState) -> Result<Value> {
        let [keys, _] = history.read(op)?;
        let total = op.axis_extent(&keys, 2)?;
        self.for_length(op, total)
    }

    fn for_length(&self, op: &mut OpBuilder<'_>, total: Value) -> Result<Value> {
        let indices = op.onnx(
            "Range",
            &[Input::I64(0), (&total).into(), Input::I64(1)],
            &[],
        )?;
        let indices = op.cast(&indices, DataType::Float32)?;
        op.onnx(
            "Mul",
            &[(&indices).into(), Input::Tensor(&self.slopes)],
            &[],
        )
    }

    fn forward_layout(&self, op: &mut OpBuilder<'_>, query: &Value, key: &Value) -> Result<Value> {
        let difference = op.sub(key, query)?;
        let distance = op.unary("Abs", &difference)?;
        let distance = op.cast(&distance, DataType::Float32)?;
        let negative = op.unary("Neg", &distance)?;
        op.onnx(
            "Mul",
            &[(&negative).into(), Input::Tensor(&self.slopes)],
            &[],
        )
    }
}
impl Module for LinearDistanceBias {
    type Inputs = PositionBiasInputs;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: PositionBiasInputs) -> Result<Value> {
        validate(op, &input)?;
        let (query, key) = layout(op, input)?;
        self.forward_layout(op, &query, &key)
    }
}
impl PositionCausalMask {
    pub fn new(slopes: Option<Vec<f32>>) -> Result<Self> {
        Ok(Self {
            bias: slopes.map(LinearDistanceBias::new).transpose()?,
        })
    }
}
impl Module for PositionCausalMask {
    type Inputs = PositionBiasInputs;
    type Outputs = PositionMaskValue;
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        input: PositionBiasInputs,
    ) -> Result<PositionMaskValue> {
        validate(op, &input)?;
        // The widened coordinates and the quadratic mask can be shared only
        // when both SSA inputs and every head coefficient agree.
        let mut signature = b"position_causal/".to_vec();
        signature.extend_from_slice(&op.builder.check(&input.key_positions)?.0.to_le_bytes());
        if let Some(bias) = &self.bias {
            signature.extend_from_slice(&bias.slopes.data);
        }
        let anchor = input.query_positions.clone();
        let (valid, additive) = op.memo_pair(&anchor, signature, |op| {
            let (query, key) = layout(op, input)?;
            let valid = op.onnx("LessOrEqual", &[(&key).into(), (&query).into()], &[])?;
            let masked = if let Some(bias) = &self.bias {
                let bias = bias.forward_layout(op, &query, &key)?;
                PositionMaskValue::restrict_bias(op, bias, Some(&valid))?
            } else {
                valid.clone()
            };
            Ok((valid, masked))
        })?;
        Ok(PositionMaskValue {
            kind: if self.bias.is_some() {
                PositionMaskKind::Additive(additive)
            } else {
                PositionMaskKind::Boolean(valid)
            },
        })
    }
}

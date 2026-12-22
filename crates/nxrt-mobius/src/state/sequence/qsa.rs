//! Graph-local feedback for the QSA pooled table and unfinished raw group.

use super::{ModelSlot, replacement};
use crate::{
    Result,
    builder::{GraphBuilder, Input, OpBuilder, Value},
    state::{Edge, invalid},
};
use nxrt_ir::Attribute;

#[derive(Clone)]
pub(crate) struct QsaIndexHistory {
    pub(crate) pool: PooledKeyTable,
    pub(crate) tail: CompressionTail,
}

#[derive(Clone)]
pub(crate) struct PooledKeyTable(History);

#[derive(Clone)]
pub(crate) struct CompressionTail(History);

#[derive(Clone)]
enum History {
    Declared(Edge<1>),
    External(Value),
}

impl History {
    fn value(&self) -> &Value {
        match self {
            Self::Declared(edge) => &edge.values[0],
            Self::External(value) => value,
        }
    }

    fn check_write(&self, op: &OpBuilder<'_>) -> Result<()> {
        match self {
            Self::Declared(edge) => op.builder.check_write(edge),
            Self::External(value) => op.builder.check(value).map(|_| ()),
        }
    }

    fn successor(&self, value: Value) -> Self {
        match self {
            Self::Declared(edge) => Self::Declared(edge.successor([value])),
            Self::External(_) => Self::External(value),
        }
    }
}

impl QsaIndexHistory {
    pub(crate) fn external(pool: Value, tail: Value) -> Self {
        Self {
            pool: PooledKeyTable::external(pool),
            tail: CompressionTail::external(tail),
        }
    }
}

impl GraphBuilder {
    pub(crate) fn qsa_index_inputs(
        &mut self,
        prefix: &str,
        pool: ModelSlot,
        tail: ModelSlot,
    ) -> Result<QsaIndexHistory> {
        Ok(QsaIndexHistory {
            pool: PooledKeyTable(History::Declared(
                self.declare(replacement(&format!("{prefix}.pooled")), [pool.0])?,
            )),
            tail: CompressionTail(History::Declared(
                self.declare(replacement(&format!("{prefix}.tail")), [tail.0])?,
            )),
        })
    }

    pub(crate) fn qsa_index_outputs(
        &mut self,
        input: &QsaIndexHistory,
        next: &QsaIndexHistory,
    ) -> Result<()> {
        match (&input.pool.0, &next.pool.0, &input.tail.0, &next.tail.0) {
            (
                History::Declared(pool),
                History::Declared(next_pool),
                History::Declared(tail),
                History::Declared(next_tail),
            ) => {
                self.bind(pool, next_pool)?;
                self.bind(tail, next_tail)
            }
            _ => Err(invalid(
                "QSA pooled keys and compression tail must bind the successors of their declared feedback edges",
            )),
        }
    }
}

impl PooledKeyTable {
    pub(crate) fn external(value: Value) -> Self {
        Self(History::External(value))
    }

    pub(crate) fn value(&self) -> &Value {
        self.0.value()
    }

    pub(crate) fn scatter(
        &self,
        op: &mut OpBuilder<'_>,
        indices: &Value,
        keys: &Value,
    ) -> Result<Self> {
        self.0.check_write(op)?;
        let next = op.onnx(
            "ScatterElements",
            &[self.value().into(), indices.into(), keys.into()],
            &[("axis", Attribute::Int(1))],
        )?;
        Ok(Self(self.0.successor(next)))
    }

    pub(crate) fn pad<'a>(
        &'a self,
        op: &mut OpBuilder<'_>,
        pads: &Value,
    ) -> Result<PaddedPooledKeys<'a>> {
        self.0.check_write(op)?;
        let value = op.onnx("Pad", &[self.value().into(), pads.into()], &[])?;
        Ok(PaddedPooledKeys { table: self, value })
    }
}

pub(crate) struct PaddedPooledKeys<'a> {
    table: &'a PooledKeyTable,
    value: Value,
}

impl PaddedPooledKeys<'_> {
    pub(crate) fn value(&self) -> &Value {
        &self.value
    }

    pub(crate) fn replace(
        self,
        op: &mut OpBuilder<'_>,
        valid: &Value,
        replacement: &Value,
    ) -> Result<PooledKeyTable> {
        let next = op.onnx(
            "Where",
            &[valid.into(), replacement.into(), (&self.value).into()],
            &[],
        )?;
        Ok(PooledKeyTable(self.table.0.successor(next)))
    }
}

impl CompressionTail {
    pub(crate) fn external(value: Value) -> Self {
        Self(History::External(value))
    }

    pub(crate) fn value(&self) -> &Value {
        self.0.value()
    }

    pub(crate) fn select(
        &self,
        op: &mut OpBuilder<'_>,
        groups: &Value,
        completed: &Value,
        expand_shape: Option<[&Value; 3]>,
    ) -> Result<Self> {
        self.0.check_write(op)?;
        let axis = [("axis", Attribute::Int(1))];
        let tail = if let Some([batch, group, width]) = expand_shape {
            let indices = op.onnx("Unsqueeze", &[completed.into(), Input::Ints(&[2, 3])], &[])?;
            let one = op.onnx("Identity", &[Input::Ints(&[1])], &[])?;
            let shape = op.onnx(
                "Concat",
                &[batch.into(), (&one).into(), group.into(), width.into()],
                &[("axis", Attribute::Int(0))],
            )?;
            let indices = op.onnx("Expand", &[(&indices).into(), (&shape).into()], &[])?;
            op.onnx("GatherElements", &[groups.into(), (&indices).into()], &axis)?
        } else {
            let index = op.onnx("Squeeze", &[completed.into(), Input::Ints(&[0])], &[])?;
            op.onnx("Gather", &[groups.into(), (&index).into()], &axis)?
        };
        let tail = op.onnx("Squeeze", &[(&tail).into(), Input::Ints(&[1])], &[])?;
        Ok(Self(self.0.successor(tail)))
    }
}

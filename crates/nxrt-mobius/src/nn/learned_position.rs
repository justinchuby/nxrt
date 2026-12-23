//! Original learned absolute positions; IDs are not the KV append clock.
use crate::{
    MobiusError, Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
};
use nxrt_ir::{Attribute, DataType};
#[derive(Clone)]
pub struct LearnedAbsolutePosition {
    table: Parameter,
    rows: i64,
    offset: i64,
}
impl LearnedAbsolutePosition {
    pub fn new(table: Parameter) -> Result<Self> {
        Self::with_index_offset(table, 0)
    }

    pub(crate) fn with_index_offset(table: Parameter, offset: usize) -> Result<Self> {
        table.validate_geometry()?;
        let shape = &table.binding().logical_shape;
        if shape.len() != 2 || shape.contains(&0) {
            return Err(MobiusError::InvalidArgument("learned position table requires original positive [source_context,hidden] geometry; retain all source rows".into()));
        }
        let rows = i64::try_from(shape[0]).map_err(|_| MobiusError::InvalidArgument("learned position table row count exceeds int64; provide a representable source table".into()))?;
        let offset = i64::try_from(offset).ok().filter(|&n| n < rows)
            .ok_or_else(|| MobiusError::InvalidArgument(format!(
                "learned position index offset {offset} must leave at least one usable row in the {rows}-row table; restore the original positional layout"
            )))?;
        Ok(Self {
            table,
            rows,
            offset,
        })
    }
    pub(crate) fn validate_ids(&self, op: &OpBuilder<'_>, ids: &Value) -> Result<()> {
        if !op
            .type_info(ids)?
            .is_some_and(|t| t.dtype == DataType::Int64 && t.rank() == 2)
        {
            return Err(MobiusError::InvalidArgument("learned position IDs require known Int64 [batch,tokens]; supply logical positions, independently of chronological cache positions".into()));
        }
        Ok(())
    }
}
impl Module for LearnedAbsolutePosition {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, ids: Value) -> Result<Value> {
        self.validate_ids(op, &ids)?;
        // Bound before adding the offset so even INT64_MAX maps to Gather's
        // positive out-of-bounds sentinel instead of overflowing.
        let logical_rows = self.rows - self.offset;
        let bounded = if self.offset == 0 {
            ids.clone()
        } else {
            op.onnx("Min", &[Input::Value(&ids), Input::I64(logical_rows)], &[])?
        };
        // Gather permits negative indices; logical positions do not.
        let negative = op.onnx("Less", &[Input::Value(&ids), Input::I64(0)], &[])?;
        let checked = op.onnx(
            "Where",
            &[
                Input::Value(&negative),
                Input::I64(logical_rows),
                Input::Value(&bounded),
            ],
            &[],
        )?;
        let checked = if self.offset == 0 {
            checked
        } else {
            op.onnx(
                "Add",
                &[Input::Value(&checked), Input::I64(self.offset)],
                &[],
            )?
        };
        let table = super::read_parameter(op, &self.table, DataType::Float32)?;
        op.onnx(
            "Gather",
            &[Input::Value(&table), Input::Value(&checked)],
            &[("axis", Attribute::Int(0))],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        builder::{GraphBuilder, Limits},
        component::TensorBinding,
    };
    use nxrt_ir::WeightRef;
    #[test]
    fn absolute_position_preflight_rejects_bad_ids_then_reuses_original_parameter() -> Result<()> {
        let module = LearnedAbsolutePosition::new(Parameter::new(TensorBinding {
            name: "original positional table".into(),
            storage_dtype: DataType::Float32,
            storage_shape: vec![19, 16],
            logical_shape: vec![19, 16],
            packed_format: None,
        }))?;
        let limits = Limits {
            max_nodes: 100,
            max_inline_bytes: 4096,
        };
        let mut graph = GraphBuilder::new(limits);
        let wrong = graph.input("wrong", DataType::Float32, vec![1.into(), 2.into()])?;
        assert!(module.forward(&mut graph.ops(), wrong.clone()).is_err());
        graph.output("probe", &wrong)?;
        let rejected = graph.finish()?;
        assert_eq!(rejected.num_nodes(), 1);
        assert!(rejected.initializers().is_empty());
        let mut graph = GraphBuilder::new(limits);
        let ids = graph.input("ids", DataType::Int64, vec![1.into(), 2.into()])?;
        let first = module.forward(&mut graph.ops(), ids.clone())?;
        let second = module.forward(&mut graph.ops(), ids)?;
        graph.output("first", &first)?;
        graph.output("second", &second)?;
        let built = graph.finish()?;
        assert_eq!(
            built
                .initializers()
                .values()
                .filter(|v| matches!(v, WeightRef::Unresolved { .. }))
                .count(),
            1
        );
        assert!(built.nodes().iter().any(|(_, n)| n.op_type == "Where"));
        Ok(())
    }
}

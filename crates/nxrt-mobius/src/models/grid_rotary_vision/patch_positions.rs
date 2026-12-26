//! Add prepared bilinear taps from a learned position table to packed patches.

use super::{F32, gather, invalid, unsqueeze};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct BilinearPatchPositions {
    pub table: Parameter,
}

impl BilinearPatchPositions {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let binding = self.table.binding();
        let [positions, width] = *binding.logical_shape.as_slice() else {
            return Err(invalid(
                "bilinear patch positions require a [positions, hidden] table",
            ));
        };
        let dtype = binding.storage_dtype;
        if positions == 0 || width == 0 || !matches!(dtype, F32 | DataType::BFloat16) {
            return Err(invalid(
                "bilinear patch positions require a nonempty Float32 or BFloat16 table",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let rows = graph.symbol("packed_patches")?;
        let x = graph.input("patch_hidden_states", dtype, vec![rows, width.into()])?;
        let indices = graph.input("interp_indices", DataType::Int64, vec![rows, 4.into()])?;
        let weights = graph.input("interp_weights", F32, vec![rows, 4.into()])?;
        let out = self.forward(&mut graph.ops(), &x, &indices, &weights)?;
        graph.output("patch_embeddings", &out)?;
        graph.finish()
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        indices: &Value,
        weights: &Value,
    ) -> Result<Value> {
        let dtype = self.table.binding().storage_dtype;
        let table = read_parameter(op, &self.table, F32)?;
        let taps = gather(op, &table, indices.into(), 0)?;
        let weights = unsqueeze(op, weights, &[-1])?;
        let weighted = op.mul(&taps, &weights)?;
        let pos = op.onnx(
            "ReduceSum",
            &[(&weighted).into(), Input::Ints(&[1])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let pos = op.cast(&pos, dtype)?;
        op.add(x, &pos)
    }
}

//! Lowering for ATen embedding ops (ported from `torch-onnx/_torchlib/ops/embedding.py`).

use nxrt_ir::{DataType, ValueId};
use nxrt_mobius::{
    MobiusError,
    functional::{self, EmbeddingOps},
};

use super::{DispatchOutcome, LoweringCtx};
use crate::{builder::IrBuilder, error::Result};

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        "aten.embedding.default" | "aten.embedding_renorm.default"
    )
}

pub fn try_lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Option<DispatchOutcome> {
    if !supports(target) {
        return None;
    }
    Some(lower(ctx, target).into())
}

fn lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<ValueId> {
    // Gather and opset 29 ScatterND both accept the source index width.
    let indices = ctx.tensor_arg("indices", 1)?;
    let indices = ctx.builder.index_tensor(indices);
    match target {
        "aten.embedding.default" => {
            let weight = ctx.tensor_arg("weight", 0)?;
            functional::embedding(ctx.builder, &weight, &indices)
                .map_err(|error| ctx.err(error.to_string()))
        }
        "aten.embedding_renorm.default" => {
            let weight = ctx.tensor_arg("self", 0)?;
            let max_norm = ctx.float_arg("max_norm", 2, None)?;
            let norm_type = ctx.float_arg("norm_type", 3, Some(2.0))?;
            // Preserve the index prefix. Each tuple updates one embedding row.
            let gathered = ctx.builder.gather(weight, indices, 0);
            let axes = ctx.builder.const_i64_vec(&[-1]);
            let norm = if (norm_type - 1.0).abs() < 1e-6 {
                ctx.builder
                    .reduce("ReduceL1", gathered, Some(axes), true, false)
            } else if (norm_type - 2.0).abs() < 1e-6 {
                ctx.builder
                    .reduce("ReduceL2", gathered, Some(axes), true, false)
            } else {
                let abs_w = ctx.builder.abs(gathered);
                let p = ctx
                    .builder
                    .const_scalar(norm_type, ctx.builder.dtype(weight))?;
                let inv_p = ctx
                    .builder
                    .const_scalar(1.0 / norm_type, ctx.builder.dtype(weight))?;
                let pw = ctx.builder.pow(abs_w, p);
                let sum = ctx.builder.reduce("ReduceSum", pw, Some(axes), true, false);
                ctx.builder.pow(sum, inv_p)
            };
            let dt = ctx.builder.dtype(weight);
            let max_n = ctx.builder.const_scalar(max_norm, dt)?;
            let eps = ctx.builder.const_scalar(1e-7, dt)?;
            let denom = ctx.builder.add(norm, eps);
            let scale = ctx.builder.div(max_n, denom);
            let scaled = ctx.builder.mul(gathered, scale);
            let gt = ctx.builder.greater(norm, max_n);
            let renormed = ctx.builder.where_op(gt, scaled, gathered);
            let unsqueezed_idx = ctx.builder.unsqueeze(indices, &[-1]);
            Ok(ctx
                .builder
                .scatter_nd(weight, unsqueezed_idx, renormed, None))
        }
        _ => unreachable!(),
    }
}

impl EmbeddingOps for IrBuilder<'_> {
    type Value = ValueId;

    fn embedding_facts(
        &self,
        value: &ValueId,
    ) -> nxrt_mobius::Result<(Option<usize>, Option<DataType>)> {
        let value = self.graph.try_value(*value).ok_or_else(|| {
            MobiusError::InvalidArgument(format!(
                "embedding value {value:?} is not bound in the current graph; resolve it in the active source scope"
            ))
        })?;
        Ok((value.rank(), value.tensor_dtype()))
    }

    fn embedding_gather(
        &mut self,
        table: &ValueId,
        indices: &ValueId,
        axis: i64,
    ) -> nxrt_mobius::Result<ValueId> {
        Ok(self.gather(*table, *indices, axis))
    }
}

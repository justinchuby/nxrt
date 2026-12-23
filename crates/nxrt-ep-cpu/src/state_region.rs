//! One synchronous, closed FP32 row transition. All attention readers see
//! the same staged successor. The store retains page and publication policy.
use crate::{
    CpuExecutionProvider,
    kernels::sdpa::{SoftmaxExp, try_sdpa_decode_row_accessor},
};
use nxrt_ep_api::{
    EpError, Result,
    state_region::{KvRowDispatch, StateCompiler, StateKernel, StateSupport},
};
use nxrt_ir::state::KvRowRegion;

impl StateCompiler<KvRowRegion> for CpuExecutionProvider {
    fn probe(&self, _: &KvRowRegion) -> StateSupport {
        // The profile itself proves full reads, unit step, batch one,
        // compatible Q/K dimensions, graph coverage and the exact tensor export order.
        StateSupport::Whole
    }

    fn compile(&self, region: &KvRowRegion) -> Result<Box<dyn StateKernel<KvRowRegion>>> {
        Ok(Box::new(RowAttention {
            heads: region.query_heads(),
            readers: region.readers(),
        }))
    }
}

struct RowAttention {
    heads: usize,
    readers: usize,
}

impl StateKernel<KvRowRegion> for RowAttention {
    fn run(&self, call: &mut KvRowDispatch<'_>) -> Result<Vec<Vec<f32>>> {
        let rows = call.rows();
        if rows.region().query_heads() != self.heads || rows.queries().len() != self.readers {
            return Err(EpError::KernelFailed(
                "KV query profile changed, recompile the complete row region".into(),
            ));
        }
        let key_width = rows.key_width();
        let value_width = rows.value_width();
        let group = self.heads / rows.kv_heads();
        let scale = 1.0 / (key_width as f32).sqrt();
        let end = rows.prefix() + 1; // checked by KvPlan::bind
        let history = call.append()?;
        let checked = |row: &[f32], width: usize| {
            if row.len() != width {
                Err(EpError::InvalidTensorView {
                    reason: format!(
                        "KV row width {} differs from bound {width}, discard the candidate and check store geometry",
                        row.len()
                    ),
                })
            } else {
                Ok(())
            }
        };
        let mut outputs = Vec::with_capacity(self.readers);
        for &query in rows.queries() {
            let mut output = vec![0.; rows.context_len()];
            for (head, (q, out)) in query
                .chunks_exact(key_width)
                .zip(output.chunks_exact_mut(value_width))
                .enumerate()
            {
                let kv_head = head / group;
                try_sdpa_decode_row_accessor(
                    q,
                    |position, _| {
                        let row = history.key(kv_head, position)?;
                        checked(row, key_width)?;
                        Ok::<_, EpError>(Some(row))
                    },
                    |position, _| {
                        let row = history.value(kv_head, position)?;
                        checked(row, value_width)?;
                        Ok::<_, EpError>(Some(row))
                    },
                    0,
                    end,
                    scale,
                    None,
                    SoftmaxExp::F64Intermediate,
                    None,
                    out,
                    &mut [],
                )?;
            }
            outputs.push(output);
        }
        Ok(outputs)
    }
}

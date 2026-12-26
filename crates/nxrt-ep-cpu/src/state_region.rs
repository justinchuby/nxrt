//! Synchronous, closed FP32 transitions. All attention readers see
//! the same admitted version. The store retains page and publication policy.
use crate::{
    CpuExecutionProvider,
    kernels::sdpa::{SoftmaxExp, try_sdpa_decode_row_accessor},
};
use nxrt_ep_api::{
    EpError, Result,
    attention_window::AttentionWindow,
    state_region::{
        ConvDispatch, KvRowDispatch, KvRowReader, StateCompiler, StateKernel, StateSupport,
    },
};
use nxrt_ir::state::{ConvRegion, KvRowRegion};

impl StateCompiler<ConvRegion> for CpuExecutionProvider {
    fn probe(&self, _: &ConvRegion) -> StateSupport {
        StateSupport::Whole
    }

    fn compile(&self, _: &ConvRegion) -> Result<Box<dyn StateKernel<ConvRegion>>> {
        Ok(Box::new(ChunkConvolution))
    }
}

struct ChunkConvolution;

impl StateKernel<ConvRegion> for ChunkConvolution {
    fn run(&self, call: &mut ConvDispatch<'_>) -> Result<Vec<f32>> {
        crate::kernels::causal_conv::run_chunk(call)
    }
}

impl StateCompiler<KvRowRegion> for CpuExecutionProvider {
    fn probe(&self, _: &KvRowRegion) -> StateSupport {
        // Every admitted rule is implemented by clipping the logical key
        // interval before applying the optional Boolean input.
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
        let end = rows.read_len();
        let history = call.acquire()?;
        // Reuse score storage across heads and readers. Sparse masks only
        // populate visible entries, and no per-head index list is needed.
        let mut scores = Vec::new();
        let mut outputs = Vec::with_capacity(self.readers);
        for reader in rows.queries() {
            let mut output = vec![0.; rows.context_len()];
            for (index, (q, out)) in reader
                .values
                .chunks_exact(key_width)
                .zip(output.chunks_exact_mut(value_width))
                .enumerate()
            {
                // The flattened row order is [query head, token]. All heads
                // use the same mask for a token, including noncausal reads.
                let kv_head = index / rows.row_count() / group;
                let token = index % rows.row_count();
                let (lo, hi) =
                    AttentionWindow::kv_range(reader.visibility, end, rows.row_count() - token);
                let visibility = reader.mask.map(|mask| {
                    let start = token * end;
                    &mask[start..start + end]
                });
                match visibility {
                    Some(mask) => attend(
                        history,
                        kv_head,
                        q,
                        out,
                        scale,
                        (lo..hi).filter(|&i| mask[i] == 1),
                        &mut scores,
                    )?,
                    None => attend(history, kv_head, q, out, scale, lo..hi, &mut scores)?,
                }
            }
            outputs.push(output);
        }
        Ok(outputs)
    }
}

fn attend(
    history: &dyn KvRowReader,
    kv_head: usize,
    q: &[f32],
    out: &mut [f32],
    scale: f32,
    positions: impl Iterator<Item = usize> + Clone,
    scores: &mut Vec<f32>,
) -> Result<()> {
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
    let value_width = out.len();
    try_sdpa_decode_row_accessor(
        q,
        |position, _| {
            let row = history.key(kv_head, position)?;
            checked(row, q.len())?;
            Ok(Some(row))
        },
        |position, _| {
            let row = history.value(kv_head, position)?;
            checked(row, value_width)?;
            Ok(Some(row))
        },
        positions,
        scale,
        None,
        SoftmaxExp::F64Intermediate,
        None,
        out,
        &mut [],
        scores,
    )
}

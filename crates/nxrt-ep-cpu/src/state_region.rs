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
        // interval and applying optional Boolean visibility or linear bias.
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
        let default_scale = 1.0 / (key_width as f32).sqrt();
        let end = rows.read_len();
        let history = call.acquire()?;
        // Reuse score storage across heads and readers. Sparse masks only
        // populate visible entries, and no per-head index list is needed.
        let mut scores = Vec::new();
        let mut outputs = Vec::with_capacity(self.readers);
        for reader in rows.queries() {
            let scale = reader.options.scale.unwrap_or(default_scale);
            // Decode contiguous padding once per reader. A mask with
            // holes still filters the bounded interval in logical order.
            let span = reader
                .mask
                .filter(|mask| mask.len() == end)
                .and_then(crate::kernels::attention::boolean_span);
            let (first, last) = span.unwrap_or((0, end));
            let mask = reader.mask.filter(|_| span.is_none());
            let mut output = vec![0.; rows.context_len()];
            for (index, (q, out)) in reader
                .values
                .chunks_exact(key_width)
                .zip(output.chunks_exact_mut(value_width))
                .enumerate()
            {
                // The flattened row order is [query head, token]. All heads
                // use the same mask for a token, including noncausal reads.
                let head = index / rows.row_count();
                let kv_head = head / group;
                let token = index % rows.row_count();
                let (lo, hi) = AttentionWindow::kv_range(
                    reader.options.visibility,
                    end,
                    rows.row_count() - token,
                );
                let (lo, hi) = (lo.max(first), hi.min(last));
                let visibility = mask.map(|mask| {
                    let start = if mask.len() == end { 0 } else { token * end };
                    &mask[start..start + end]
                });
                let read = RowRead {
                    history,
                    kv_head,
                    q,
                    out,
                    scale,
                    softcap: reader.options.softcap,
                    key_slope: reader
                        .key_slopes
                        .map(|s| s[if s.len() == 1 { 0 } else { head }]),
                };
                match visibility {
                    Some(mask) => read.attend((lo..hi).filter(|&i| mask[i] == 1), &mut scores)?,
                    None => read.attend(lo..hi, &mut scores)?,
                }
            }
            outputs.push(output);
        }
        Ok(outputs)
    }
}

struct RowRead<'a> {
    history: &'a dyn KvRowReader,
    kv_head: usize,
    q: &'a [f32],
    out: &'a mut [f32],
    scale: f32,
    softcap: Option<f32>,
    key_slope: Option<f32>,
}

impl RowRead<'_> {
    fn attend(
        self,
        positions: impl Iterator<Item = usize> + Clone,
        scores: &mut Vec<f32>,
    ) -> Result<()> {
        let Self {
            history,
            kv_head,
            q,
            out,
            scale,
            softcap,
            key_slope,
        } = self;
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
            softcap,
            key_slope,
            SoftmaxExp::F64Intermediate,
            None,
            out,
            &mut [],
            scores,
        )
    }
}

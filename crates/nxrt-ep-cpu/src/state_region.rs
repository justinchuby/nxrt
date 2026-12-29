//! Synchronous, closed FP32 transitions. All attention readers see
//! the same admitted version. The store retains page and publication policy.
use crate::{
    CpuExecutionProvider,
    kernels::sdpa::{ScoreBias, SoftmaxExp, try_sdpa_decode_row_accessor},
};
use nxrt_ep_api::{
    EpError, Result,
    attention_window::AttentionWindow,
    state_region::{
        ConvDispatch, KvRowDispatch, KvRowReader, StateCompiler, StateKernel, StateSupport,
    },
};
use nxrt_ir::state::{ConvRegion, KvPositionRule, KvRowMask, KvRowRegion, KvScore};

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
        // interval and applying visibility or a score bias in logical order.
        StateSupport::Whole
    }

    fn compile(&self, region: &KvRowRegion) -> Result<Box<dyn StateKernel<KvRowRegion>>> {
        Ok(Box::new(RowAttention {
            heads: region.reader_options().map(|r| r.query_heads).collect(),
        }))
    }
}

struct RowAttention {
    heads: Box<[usize]>,
}

impl StateKernel<KvRowRegion> for RowAttention {
    fn run(&self, call: &mut KvRowDispatch<'_>) -> Result<Vec<Vec<f32>>> {
        let rows = call.rows();
        if self
            .heads
            .iter()
            .copied()
            .ne(rows.queries().iter().map(|r| r.query_heads))
        {
            return Err(EpError::KernelFailed(
                "KV query profile changed, recompile the complete row region".into(),
            ));
        }
        // Even a write with no attention output must acquire its private
        // successor exactly once. No score storage or history read is needed.
        let history = call.acquire()?;
        if self.heads.is_empty() {
            return Ok(Vec::new());
        }
        let key_width = rows.key_width();
        let value_width = rows.value_width();
        let default_scale = 1.0 / (key_width as f32).sqrt();
        let end = rows.read_len();
        // Reuse score storage across heads and readers. Sparse masks only
        // populate visible entries, and no per-head index list is needed.
        let mut scores = Vec::new();
        let mut outputs = Vec::with_capacity(self.heads.len());
        for reader in rows.queries() {
            let group = reader.query_heads / rows.kv_heads();
            let scale = reader.options.scale.unwrap_or(default_scale);
            // Decode contiguous padding once per reader. A mask with
            // holes still filters the bounded interval in logical order.
            let visibility = match reader.score {
                KvScore::Mask(KvRowMask::Boolean(shape, data)) => Some((shape, data)),
                KvScore::Positions { visible, .. }
                | KvScore::Linear { visible, .. }
                | KvScore::Indices { visible, .. } => visible,
                KvScore::Plain | KvScore::Mask(KvRowMask::Additive(..) | KvRowMask::Ranges(_)) => {
                    None
                }
                KvScore::Mask(KvRowMask::Coordinates(..) | KvRowMask::ValidLength(_)) => {
                    return Err(EpError::KernelFailed(
                        "coordinates and lengths require a typed reader control".into(),
                    ));
                }
            };
            let key_range = |remaining| AttentionWindow::reader_range(reader, end, remaining);
            let span = match visibility {
                Some(([1, 1, 1, l], visible)) if l == end => {
                    // The first query has the earliest window start and
                    // the last query aligns with the final key. Older holes
                    // cannot force per-key filtering inside this chunk.
                    let (lo, _) = key_range(reader.count);
                    crate::kernels::attention::boolean_span(
                        visible,
                        lo.min(reader.valid_keys),
                        reader.valid_keys,
                    )
                }
                _ => None,
            };
            let (first, last) = span.unwrap_or((0, end));
            let mut output = vec![0.; reader.context_len];
            let mut normalizers = reader
                .log_normalizer
                .then(|| vec![0.; reader.query_heads * reader.count]);
            for (index, (q, out)) in reader
                .values
                .chunks_exact(key_width)
                .zip(output.chunks_exact_mut(value_width))
                .enumerate()
            {
                // Broadcast on the query head before mapping it to a KV head.
                let head = index / reader.count;
                let kv_head = head / group;
                let token = index % reader.count;
                let (lo, hi) = key_range(reader.count - token);
                let (lo, hi) = (lo.max(first), hi.min(last));
                let range = |[_, h, u, width]: [usize; 4]| {
                    let start = ((if h == 1 { 0 } else { head * u })
                        + if u == 1 { 0 } else { token })
                        * width;
                    start..start + width
                };
                let read = RowRead {
                    history,
                    kv_head,
                    q,
                    out,
                    scale,
                    softcap: reader.options.softcap,
                    log_normalizer: normalizers.as_mut().map(|v| &mut v[index]),
                };
                let keys = lo..hi;
                let bias = match reader.score {
                    KvScore::Mask(KvRowMask::Ranges(mask)) => {
                        let ranges = mask.row(head, token).ok_or_else(|| EpError::KernelFailed(
                            format!("missing range mask for head {head} query {token}, check the bound mask axes")
                        ))?;
                        let first = ranges.partition_point(|r| r.end <= lo);
                        let positions = ranges[first..]
                            .iter()
                            .take_while(|r| r.start < hi)
                            .flat_map(|r| r.start.max(lo)..r.end.min(hi));
                        read.attend(positions, None, &mut scores)?;
                        continue;
                    }
                    KvScore::Positions {
                        keys: positions,
                        rule,
                        ..
                    } => {
                        // The plan proved that the queries are the final U
                        // coordinates. Their numerical order is unconstrained.
                        let query = i32::from_le_bytes(positions[end - reader.count + token]);
                        let bias = if let KvPositionRule::Distance(slopes) = rule {
                            Some(ScoreBias::Distance {
                                keys: positions,
                                query,
                                slope: slopes[if slopes.len() == 1 { 0 } else { head }],
                            })
                        } else {
                            None
                        };
                        // A contiguous padding span already narrowed the range.
                        // For holes intersect padding before loading the coordinate.
                        let keep = visibility
                            .filter(|_| span.is_none())
                            .map(|(shape, bytes)| &bytes[range(shape)]);
                        let visible = keys.filter(|&i| {
                            if keep.is_some_and(|row| row[i] == 0) {
                                return false;
                            }
                            let key = i32::from_le_bytes(positions[i]);
                            rule.allows(query, key)
                        });
                        read.attend(visible, bias, &mut scores)?;
                        continue;
                    }
                    KvScore::Mask(KvRowMask::Additive(shape, data)) => {
                        let row = &data[range(shape)];
                        if let [value] = row {
                            let visible = *value != f32::NEG_INFINITY;
                            read.attend(
                                keys.take(if visible { end } else { 0 }),
                                Some(ScoreBias::Constant(*value)),
                                &mut scores,
                            )?;
                            continue;
                        }
                        // Skip hidden K/V and use the empty-row rule if all keys are hidden.
                        read.attend(
                            keys.filter(|&i| row[i] != f32::NEG_INFINITY),
                            Some(ScoreBias::Additive(row)),
                            &mut scores,
                        )?;
                        continue;
                    }
                    KvScore::Linear { slopes, .. } => Some(ScoreBias::Linear(
                        slopes[if slopes.len() == 1 { 0 } else { head }],
                    )),
                    KvScore::Plain
                    | KvScore::Indices { .. }
                    | KvScore::Mask(
                        KvRowMask::Coordinates(..)
                        | KvRowMask::ValidLength(_)
                        | KvRowMask::Boolean(..),
                    ) => None,
                };
                if let Some((shape, data)) = visibility
                    && span.is_none()
                {
                    let row = &data[range(shape)];
                    if let [keep] = row {
                        read.attend(
                            keys.take(if *keep == 1 { end } else { 0 }),
                            bias,
                            &mut scores,
                        )?;
                    } else {
                        read.attend(keys.filter(|&i| row[i] == 1), bias, &mut scores)?;
                    }
                } else {
                    read.attend(keys, bias, &mut scores)?;
                }
            }
            outputs.push(output);
            outputs.extend(normalizers);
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
    log_normalizer: Option<&'a mut f32>,
}

impl RowRead<'_> {
    fn attend(
        self,
        positions: impl Iterator<Item = usize> + Clone,
        bias: Option<ScoreBias<'_>>,
        scores: &mut Vec<f32>,
    ) -> Result<()> {
        let Self {
            history,
            kv_head,
            q,
            out,
            scale,
            softcap,
            log_normalizer,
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
            bias,
            SoftmaxExp::F64Intermediate,
            None,
            log_normalizer,
            out,
            &mut [],
            scores,
        )
    }
}

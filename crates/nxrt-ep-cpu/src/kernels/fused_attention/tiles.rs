//! Keep each complete softmax row inside one QK -> softmax -> PV tile.
//! The result stays private until every input read has finished, including
//! when the output aliases the last query, key, value or mask.
use super::*;
use crate::kernels::matmul::{MatMulGeometry, MatrixTiles, matmul_geometry_from_shapes};
use crate::strided::{elem_offset, next_index};

// A workspace bound, not a limit on sequence length. Always allow at
// least one complete row. Leave smaller products on the batched path.
pub(super) const SCORE_ELEMENTS: usize = (2 << 20) / size_of::<f32>();

struct Block {
    geometry: MatMulGeometry,
    products: Products,
}

pub(super) struct Tiles {
    rows: usize,
    full: MatMulGeometry,
    tail: Option<Block>,
    output_shape: Vec<usize>,
}

fn batch(shape: &[usize]) -> &[usize] {
    &shape[..shape.len() - 2]
}

impl Tiles {
    pub(super) fn plan(
        backend: crate::backend::CpuBackend,
        q: &[usize],
        kt: &[usize],
        v: &[usize],
        sources: Option<(&TensorView, &TensorView)>,
    ) -> Result<AttentionPlan> {
        let scores = matmul_result_shape(q, kt, "Q·K workspace")?;
        let output = matmul_result_shape(&scores, v, "probabilities·V workspace")?;
        let queries = q[q.len() - 2];
        let depth = q[q.len() - 1];
        let keys = kt[kt.len() - 1];
        let width = v[v.len() - 1];
        if output.contains(&0) {
            let empty = Products {
                score: OperationPlan::EMPTY,
                value: OperationPlan::EMPTY,
            };
            return AttentionPlan::new(empty, None, scores, &output);
        }
        let count = nxrt_ir::checked_numel(&scores).ok_or_else(|| EpError::KernelFailed(
            format!("FusedAttention scores {scores:?} overflow the logical element count, reduce batch or sequence lengths")
        ))?;
        let products = |geom: &MatMulGeometry, p: &[usize], values: &[usize]| -> Result<Products> {
            let score = match sources {
                Some((a, b)) => OperationPlan::dense(a, b, geom, backend)?,
                None => OperationPlan::f32(geom, backend)?,
            };
            Ok(Products {
                score,
                value: OperationPlan::f32_shapes(p, values, backend)?,
            })
        };
        if count <= SCORE_ELEMENTS {
            let gemm = products(&matmul_geometry_from_shapes(q, kt)?, &scores, v)?;
            return AttentionPlan::new(gemm, None, scores, &output);
        }
        let rows = queries.min((SCORE_ELEMENTS / keys).max(1));
        let block = |n| -> Result<Block> {
            let geometry = matmul_geometry_from_shapes(&[n, depth], &[depth, keys])?;
            let products = products(&geometry, &[n, keys], &[keys, width])?;
            Ok(Block { geometry, products })
        };
        let rest = queries % rows;
        let full = block(rows)?;
        let tiles = Self {
            rows,
            full: full.geometry,
            tail: (rest != 0).then(|| block(rest)).transpose()?,
            output_shape: output.clone(),
        };
        AttentionPlan::new(full.products, Some(Box::new(tiles)), scores, &output)
    }

    pub(super) fn tail_products(&self) -> Option<&Products> {
        self.tail.as_ref().map(|b| &b.products)
    }

    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    pub(super) fn run<'a>(
        &self,
        plan: &AttentionPlan,
        inputs: [&TensorView; 3],
        scale: f32,
        mask: Option<MaskPlan<'_>>,
        work: &'a mut BoundAttention<'_>,
    ) -> Result<&'a [f32]> {
        let [q, kt, v] = inputs;
        let queries = q.shape[q.shape.len() - 2];
        let depth = q.shape[q.shape.len() - 1];
        let keys = kt.shape[kt.shape.len() - 1];
        let width = v.shape[v.shape.len() - 1];
        let qk = MatrixTiles::new(q, kt, &self.full)?;
        let values = to_dense_f32_widen("FusedAttention V", v)?;
        let scratch = work.scores.zeroed_prefix(plan.score_len)?;
        let out = work.output.zeroed_prefix(plan.output_len)?;
        let phase = work.phase;

        // Q and K broadcast to the score batch. V can introduce further
        // batch axes. Visit those outputs before recycling the same scores.
        let batches = batch(&self.output_shape);
        let qs = broadcast_effective_strides(batch(q.shape), batches)?;
        let ks = broadcast_effective_strides(batch(kt.shape), batches)?;
        let vs = broadcast_effective_strides(batch(v.shape), batches)?;
        let os = compute_contiguous_strides(batches)?;
        let mut group = vec![1; batches.len()];
        let sb = batch(&plan.scores_shape);
        group[batches.len() - sb.len()..].copy_from_slice(sb);
        let repeats: Vec<_> = group
            .iter()
            .zip(batches)
            .map(|(&g, &b)| if g == 1 { b } else { 1 })
            .collect();
        let mut index = vec![0; batches.len()];
        let mut replica = vec![0; batches.len()];
        let mut first_row = 0;
        loop {
            let q0 = elem_offset(&qs, &index) as usize * queries;
            let k0 = elem_offset(&ks, &index) as usize * keys * depth;
            let v0 = elem_offset(&vs, &index) as usize;
            let o0 = elem_offset(&os, &index) as usize;
            for start in (0..queries).step_by(self.rows) {
                let n = self.rows.min(queries - start);
                let (geometry, products) = if n == self.rows {
                    (&self.full, &plan.products)
                } else {
                    let tail = self.tail.as_ref().expect("planned tail");
                    (&tail.geometry, &tail.products)
                };
                let probs = &mut scratch[..n * keys];
                {
                    // SAFETY: QK and PV have separate, synchronous borrows of
                    // the same phase, disjoint from scores, inputs and output.
                    let mut execution = unsafe { products.score.bind(Some(phase)) }?;
                    qk.run(geometry, (q0 + start) * depth, k0, probs, &mut execution)?;
                }
                scale_mask_softmax_rows(
                    probs,
                    n,
                    keys,
                    scale,
                    mask.map(|m| MaskPlan { first_row, ..m }),
                );
                first_row += n;
                // SAFETY: QK has joined and released this exclusive phase.
                let mut execution = unsafe { products.value.bind(Some(phase)) }?;
                loop {
                    let vi = (v0 + elem_offset(&vs, &replica) as usize) * keys * width;
                    let oi = ((o0 + elem_offset(&os, &replica) as usize) * queries + start) * width;
                    execution.run_f32(
                        probs,
                        &values[vi..vi + keys * width],
                        &mut out[oi..oi + n * width],
                    )?;
                    if !next_index(&repeats, &mut replica) {
                        break;
                    }
                }
            }
            if !next_index(&group, &mut index) {
                break;
            }
        }
        Ok(out)
    }
}

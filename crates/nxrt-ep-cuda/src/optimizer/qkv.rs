use super::*;

pub(super) struct Projection {
    pub(super) activation: ValueId,
    pub(super) weight: ValueId,
    pub(super) scales: ValueId,
    pub(super) zero_points: Option<ValueId>,
    pub(super) n: usize,
    pub(super) k: usize,
}

/// Environment opt-in: set to `1` to enable [`CudaQkvProjectionFusion`].
///
/// The pass is **disabled by default**. An end-to-end A/B on Muse-Glimmer-30B
/// int4 (#872 follow-up) showed the fusion is byte-exact and cuts the captured
/// `MatMulNBits` launch count 417 → 313 (−104 GEMV launches/token), yet decode
/// throughput is flat-to-marginally-worse (47.33 → 47.26 tok/s median). Decode
/// is weight-bandwidth/compute-floor bound, not expensive-dispatch bound, so
/// enabling the fusion by default would ship a (small) regression for no gain.
/// The correct, tested implementation is retained behind this flag for future
/// architectures where the projections are dispatch-bound (e.g. fp16 activations
/// or shapes with a higher launch-latency-to-bandwidth ratio).
pub(super) const QKV_FUSION_ENABLE_ENV: &str = "NXRT_CUDA_ENABLE_QKV_FUSION";

pub(super) fn qkv_fusion_enabled() -> bool {
    crate::bench_tuning::var_os(QKV_FUSION_ENABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

/// Fuse the three per-decoder-layer attention projections (`q_proj`, `k_proj`,
/// `v_proj`) — separate `MatMulNBits` GEMVs that all read the *same*
/// input-normalization activation — into a single wider `MatMulNBits` whose
/// output is demultiplexed by one `Split` back to the original Q/K/V consumers.
///
/// ## Why (the lever this tests)
///
/// Under CUDA-graph capture, decode is dominated by serially issued grid
/// launches. Prior work (#870, #872) showed reducing *cheap* elementwise node
/// count does not help. This pass tests the remaining hypothesis by cutting the
/// count of *expensive* GEMV launches: 3 projection launches/layer become 1
/// (+ one `Split` copy), i.e. −2 `MatMulNBits` launches × 52 layers = −104
/// GEMV launches/token. If tok/s improves, decode is dispatch-bound on the
/// expensive path; if flat/worse, it is weight-bandwidth/compute-floor bound
/// (the three projections read disjoint weights, so fusing cannot reduce bytes).
///
/// ## Result (measured, Muse-Glimmer-30B int4, #872 follow-up)
///
/// The fusion is byte-exact and cuts the captured `MatMulNBits` launch count
/// 417 → 313 (−104 GEMV launches/token, capture stays 1 segment / 0 seams), yet
/// decode throughput is **flat-to-marginally-worse** (47.33 → 47.26 tok/s median
/// over 3 interleaved trials). The three projections read disjoint weights, so
/// fusing cannot cut bytes moved — this is the definitive evidence that decode
/// is weight-bandwidth/compute-floor bound, not expensive-dispatch bound. The
/// pass is therefore **disabled by default** (opt-in via
/// [`QKV_FUSION_ENABLE_ENV`]) and retained for future dispatch-bound shapes.
///
/// ## Byte-exactness
///
/// `MatMulNBits` computes each output column independently from its own weight
/// row / scale / zero-point block, reducing over the shared contraction `K`.
/// Column-concatenating the Q, K, V weight/scale/zero-point initializers along
/// their output (`N`) axis therefore leaves every column's dequant + reduction
/// bit-for-bit identical; the trailing `Split` is a pure copy. Greedy tokens
/// stay byte-identical (verified end-to-end).
///
/// ## Gate (structural + capability, never a specific model's dimensions)
///
/// Fires on a `GroupQueryAttention` whose query/key/value trace back to three
/// distinct `MatMulNBits` GEMVs that (a) share one activation input, (b) share
/// `K`, `block_size` (32) and `bits` (4), (c) hold persistent initializer
/// weights/scales (and either all or none carry an asymmetric zero point), and
/// (d) each feed exactly one consumer and no graph output. Any mismatch leaves
/// the three separate GEMVs untouched.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaQkvProjectionFusion;

pub(super) struct QkvProj {
    pub(super) matmul: NodeId,
    pub(super) out: ValueId,
    pub(super) weight: ValueId,
    pub(super) scales: ValueId,
    pub(super) zero_points: Option<ValueId>,
    pub(super) activation: ValueId,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) block_size: i64,
    pub(super) bits: i64,
}

pub(super) struct QkvFusionPlan {
    pub(super) activation: ValueId,
    pub(super) q: QkvProj,
    pub(super) k: QkvProj,
    pub(super) v: QkvProj,
}

impl OptimizationPass for CudaQkvProjectionFusion {
    fn name(&self) -> &str {
        "CudaQkvProjectionFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if !qkv_fusion_enabled() {
            return Ok(());
        }
        self.fuse_all(graph, ctx)
    }
}

impl CudaQkvProjectionFusion {
    /// Perform the fusion regardless of the [`QKV_FUSION_ENABLE_ENV`] gate.
    /// `run` applies the opt-in gate and then delegates here; tests exercise the
    /// fusion logic directly without mutating process-global environment state.
    pub(super) fn fuse_all(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        let gqa_nodes: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                (node.op_type == "GroupQueryAttention" && node.domain() == MICROSOFT_DOMAIN)
                    .then_some(id)
            })
            .collect();

        let session = MatchSession::new(graph)?;
        let mut plans: Vec<QkvFusionPlan> = Vec::new();
        for gqa_id in gqa_nodes {
            let gqa = graph.node(gqa_id);
            let mut projections = Vec::new();
            for input in gqa.inputs().iter().take(3) {
                let Some(input) = input else { break };
                let Some(matched) = session.match_upstream(
                    &QUANTIZED_PROJECTION,
                    *input,
                    0,
                    12,
                    MatchOptions {
                        budget_scope: MatchBudgetScope::Root,
                        ..Default::default()
                    },
                )?
                else {
                    break;
                };
                projections.push(matched.nodes()[0]);
            }
            let [q_mm, k_mm, v_mm] = projections.as_slice() else {
                continue;
            };
            if let Some(plan) = self.plan_fuse(graph, *q_mm, *k_mm, *v_mm) {
                plans.push(plan);
            }
        }

        let changed = !plans.is_empty();
        for plan in plans {
            self.apply_fuse(graph, ctx, plan)?;
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }

    pub(super) fn plan_fuse(
        &self,
        graph: &Graph,
        q_mm: NodeId,
        k_mm: NodeId,
        v_mm: NodeId,
    ) -> Option<QkvFusionPlan> {
        if q_mm == k_mm
            || q_mm == v_mm
            || k_mm == v_mm
            || [q_mm, k_mm, v_mm].into_iter().any(|id| {
                !supported_projection_revision(graph, id)
                    || graph.node(id).domain() != graph.node(q_mm).domain()
            })
        {
            return None;
        }

        let q = self.eligible_projection(graph, q_mm)?;
        let k = self.eligible_projection(graph, k_mm)?;
        let v = self.eligible_projection(graph, v_mm)?;

        // All three projections must read the same activation and be mutually
        // compatible (shared contraction depth, quantization geometry, and
        // zero-point presence) so their weights concatenate byte-exactly.
        if q.activation != k.activation || q.activation != v.activation {
            return None;
        }
        if q.k != k.k || q.k != v.k {
            return None;
        }
        if q.block_size != k.block_size || q.block_size != v.block_size {
            return None;
        }
        if q.bits != k.bits || q.bits != v.bits {
            return None;
        }
        if q.zero_points.is_some() != k.zero_points.is_some()
            || q.zero_points.is_some() != v.zero_points.is_some()
        {
            return None;
        }
        // Weight/scale (and zero-point) element types must match across the
        // three so the concatenated initializer stays homogeneous.
        if graph.value(q.out).dtype() != graph.value(k.out).dtype()
            || graph.value(q.out).dtype() != graph.value(v.out).dtype()
        {
            return None;
        }
        if graph.initializers().get(&q.scales)?.dtype()
            != graph.initializers().get(&k.scales)?.dtype()
            || graph.initializers().get(&q.scales)?.dtype()
                != graph.initializers().get(&v.scales)?.dtype()
        {
            return None;
        }

        Some(QkvFusionPlan {
            activation: q.activation,
            q,
            k,
            v,
        })
    }

    /// Validate one projection `MatMulNBits` against the capability contract and
    /// return its value ids + geometry, or `None` if it cannot be fused.
    pub(super) fn eligible_projection(&self, graph: &Graph, matmul_id: NodeId) -> Option<QkvProj> {
        let node = graph.try_node(matmul_id)?;
        // `[activation, weight, scales]` plus an optional asymmetric zero point
        // (slot 3). Reject a group index (slot 4) or bias (slot 5).
        let present: Vec<ValueId> = node.input_values().collect();
        if !(present.len() == 3 || present.len() == 4)
            || node.inputs().iter().skip(4).any(Option::is_some)
        {
            return None;
        }
        let zero_points = node.inputs().get(3).copied().flatten();

        let n = node.attr("N").and_then(Attribute::as_int)? as usize;
        let k = node.attr("K").and_then(Attribute::as_int)? as usize;
        let block_size = node.attr("block_size").and_then(Attribute::as_int)?;
        let bits = node.attr("bits").and_then(Attribute::as_int).unwrap_or(4);
        // Match the block-32 / 4-bit form the concatenation reasons about; the
        // byte layout of any other geometry is not assumed here.
        if block_size != GATE_UP_SWIGLU_SUPPORTED_BLOCK_SIZE as i64
            || bits != GATE_UP_SWIGLU_SUPPORTED_BITS
        {
            return None;
        }

        let activation = node.inputs()[0]?;
        let weight = node.inputs()[1]?;
        let scales = node.inputs()[2]?;
        if !graph.initializers().contains_key(&weight)
            || !graph.initializers().contains_key(&scales)
        {
            return None;
        }
        if let Some(zp) = zero_points
            && !graph.initializers().contains_key(&zp)
        {
            return None;
        }

        // The projection output must feed exactly one consumer and not escape as
        // a graph output, so reusing it as a `Split` output is safe.
        let out = node.outputs()[0]?;
        if graph.consumers(out).len() != 1 || graph.value(out).is_graph_output() {
            return None;
        }

        Some(QkvProj {
            matmul: matmul_id,
            out,
            weight,
            scales,
            zero_points,
            activation,
            n,
            k,
            block_size,
            bits,
        })
    }

    pub(super) fn apply_fuse(
        &self,
        graph: &mut Graph,
        ctx: &PassContext,
        plan: QkvFusionPlan,
    ) -> OptimizerResult<()> {
        let QkvFusionPlan {
            activation,
            q,
            k,
            v,
        } = plan;
        let n_total = q.n + k.n + v.n;

        // Concatenate the int4 weight / scale / (zero-point) initializers along
        // their output (`N`) axis. Axis 0 is the outermost, row-major dimension,
        // so an N-axis concatenation is a byte concatenation; each sub-tensor is
        // byte-aligned (`N * n_blocks` even for the zero points), keeping it exact.
        let weight_bytes = self.concat_initializers(graph, ctx, &[q.weight, k.weight, v.weight])?;
        let scale_bytes = self.concat_initializers(graph, ctx, &[q.scales, k.scales, v.scales])?;
        let zero_bytes = match (q.zero_points, k.zero_points, v.zero_points) {
            (Some(qz), Some(kz), Some(vz)) => {
                Some(self.concat_initializers(graph, ctx, &[qz, kz, vz])?)
            }
            _ => None,
        };

        // Fused weight dims: [N_total, n_blocks, blob] cloned from Q (the three
        // share n_blocks/blob because they share K, block_size and bits).
        let q_weight = graph.initializers().get(&q.weight).ok_or_else(|| {
            OptimizerError::Fusion("qkv fusion: missing q weight initializer".into())
        })?;
        let mut weight_dims = q_weight.dims().to_vec();
        let weight_dtype = q_weight.dtype();
        if weight_dims.is_empty() {
            return Err(OptimizerError::Fusion(
                "qkv fusion: scalar weight initializer".into(),
            ));
        }
        weight_dims[0] = n_total;

        let scale_dtype = graph
            .initializers()
            .get(&q.scales)
            .ok_or_else(|| OptimizerError::Fusion("qkv fusion: missing q scales".into()))?
            .dtype();

        let fused_weight = graph.create_value(weight_dtype, static_shape(weight_dims.clone()));
        graph.set_initializer(
            fused_weight,
            WeightRef::Inline(TensorData::from_raw(weight_dtype, weight_dims, weight_bytes).into()),
        );

        let scale_len = scale_bytes.len() / scale_dtype.byte_size().max(1);
        let fused_scales = graph.create_value(scale_dtype, static_shape(vec![scale_len]));
        graph.set_initializer(
            fused_scales,
            WeightRef::Inline(
                TensorData::from_raw(scale_dtype, vec![scale_len], scale_bytes).into(),
            ),
        );

        let fused_zero = zero_bytes.map(|bytes| {
            let value = graph.create_value(DataType::Uint8, static_shape(vec![bytes.len()]));
            graph.set_initializer(
                value,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Uint8, vec![bytes.len()], bytes).into(),
                ),
            );
            value
        });

        // Fused MatMulNBits output: Q's output shape with the trailing (`N`) axis
        // widened to N_total.
        let out_dtype = graph.value(q.out).dtype();
        let mut fused_shape = graph.value(q.out).shape().to_vec();
        match fused_shape.last_mut() {
            Some(dim) => *dim = Dim::Static(n_total),
            None => {
                return Err(OptimizerError::Fusion(
                    "qkv fusion: scalar projection output".into(),
                ));
            }
        }
        let fused_out = graph.create_value(out_dtype, fused_shape);

        // Clone Q's attributes (preserving block_size/bits/accuracy_level/etc.)
        // and widen N.
        let mut attributes = graph.node(q.matmul).attributes.clone();
        attributes.insert("N".into(), Attribute::Int(n_total as i64));
        let version = graph.node(q.matmul).version;

        let mut fused_inputs = vec![Some(activation), Some(fused_weight), Some(fused_scales)];
        if let Some(zero) = fused_zero {
            fused_inputs.push(Some(zero));
        }
        let mut fused_matmul = Node::new(NodeId(0), "MatMulNBits", fused_inputs, vec![fused_out]);
        fused_matmul.set_domain(graph.node(q.matmul).domain());
        fused_matmul.version = version;
        fused_matmul.attributes = attributes;
        graph.insert_node(fused_matmul);

        // Drop the three now-redundant projection GEMVs. Their outputs survive
        // (each still has its downstream consumer) with a cleared producer, so
        // they can be re-attached as the Split outputs below.
        let axis = graph.value(q.out).shape().len() as i64 - 1;
        for proj in [&q, &k, &v] {
            graph.remove_node(proj.matmul);
        }
        // Retire the original per-projection weight/scale/zero-point initializers
        // so they are neither uploaded nor left dangling.
        for proj in [&q, &k, &v] {
            for value in [Some(proj.weight), Some(proj.scales), proj.zero_points]
                .into_iter()
                .flatten()
            {
                graph.remove_initializer(value);
                graph.gc_value_if_orphan(value);
            }
        }

        // One Split demuxes [Q|K|V] back to the original consumer edges.
        let mut split = Node::new(
            NodeId(0),
            "Split",
            vec![Some(fused_out)],
            vec![q.out, k.out, v.out],
        );
        split.attributes.insert("axis".into(), Attribute::Int(axis));
        split.attributes.insert(
            "split".into(),
            Attribute::Ints(vec![q.n as i64, k.n as i64, v.n as i64]),
        );
        graph.insert_node(split);

        Ok(())
    }

    /// Read and byte-concatenate the raw little-endian bytes of several
    /// initializers in order.
    pub(super) fn concat_initializers(
        &self,
        graph: &Graph,
        ctx: &PassContext,
        values: &[ValueId],
    ) -> OptimizerResult<Vec<u8>> {
        let mut out = Vec::new();
        for &value in values {
            let weight = graph.initializers().get(&value).ok_or_else(|| {
                OptimizerError::Fusion("qkv fusion: missing initializer for concat".into())
            })?;
            let bytes = ctx.initializer_bytes(weight).ok_or_else(|| {
                OptimizerError::Fusion("qkv fusion: could not resolve initializer bytes".into())
            })?;
            out.extend_from_slice(bytes);
        }
        Ok(out)
    }
}

use super::*;

impl<'a> TranslationContext<'a> {
    // ---- compiled decode support ---------------------------------------------------------------

    /// True while translating inside the compiled-decode closure trace (see [`Self::rope_dynamic`]).
    #[inline]
    pub fn rope_dynamic(&self) -> bool {
        self.rope_dynamic
    }

    /// True when the compiled-decode trace is for a fixed-capacity shared KV buffer session.
    #[inline]
    pub fn shared_kv(&self) -> bool {
        self.shared_kv
    }

    /// Eager linear scatter has already validated its live slot. Never
    /// bake that slot into a trace or reuse a nested body's input index.
    /// Copy-out checks the actual destination against this direct input.
    pub(crate) fn record_scatter_interval(
        &mut self,
        past: &TensorRef,
        output: &OutRef,
        offset: i64,
        rows: i64,
    ) {
        if self.subgraph_depth == 0
            && !self.is_capturing()
            // Reading a device input's raw Host address can itself
            // materialize the whole cache. Keep device publication separate.
            && !crate::device::enabled()
            && self.plan.scatter_stats.input_name_uses.get(&past.name) == Some(&1)
            && !self.kctx.is_null()
            && past.source == Src::CtxInput
            && self.plan.scatter_stats.can_direct_write_output(output)
        {
            self.record_kv_present(&output.name, offset, rows, past.ctx_index, 0);
        }
    }

    /// Register a shared-buffer KV `present` output for delta copy-out. `offset`/`count` are the new
    /// K/V rows written this step (axis 2 of `[B,kv,cap,hd]`) and `past_ctx_index` is the ctx index
    /// of the matching `past` input (whose buffer `present` should alias). In the EAGER path this
    /// records the live per-run delta (including the `past` pointer) consumed by `copy_out`. In the
    /// COMPILED trace (`rope_dynamic`) `offset` is still the capacity placeholder, so we only remember
    /// `(name, past_ctx_index)` on the plan; the real per-token offset/count/pointer are supplied at
    /// apply time by `try_compiled_decode`. `full_len` is the ORT capacity when the MLX present
    /// holds only the valid prefix (0 when it already has the full capacity).
    pub fn record_kv_present(
        &mut self,
        out_name: &str,
        offset: i64,
        count: i64,
        past_ctx_index: usize,
        full_len: i64,
    ) {
        if self.rope_dynamic {
            if !self.compiled_kv_present.iter().any(|(n, _)| n == out_name) {
                self.compiled_kv_present
                    .push((out_name.to_string(), past_ctx_index));
            }
        } else {
            let alias_ptr = self
                .read_ctx_input(past_ctx_index)
                .map(|(p, _, _)| p as usize)
                .unwrap_or(0);
            self.kv_deltas.insert(
                out_name.to_string(),
                DeltaWrite {
                    axis: 2,
                    offset,
                    count,
                    alias_ptr,
                    full_len,
                },
            );
        }
    }

    /// The live `[1]` int32 `valid_past` array seeded into the compiled shared-buffer trace (see
    /// [`GQA_VALID_PAST_KEY`]). `None` outside the compiled shared-buffer path.
    #[inline]
    pub fn shared_valid_past(&self) -> Option<mlxsys::mlx_array> {
        self.env.get(GQA_VALID_PAST_KEY).copied()
    }

    /// Put this context into the compiled-decode/prefill TRACE mode (`rope_dynamic = true`), recording
    /// whether the session drives a shared KV buffer. Used by the unified core while building the
    /// closure body (replaces the old decode-only `new_trace`). `shape_keyed` marks a prefill trace
    /// (static shapes for the key); `valid_past` is the static valid-past for that key (only used when
    /// `shape_keyed` is set, to statically narrow the shared-buffer attention to the valid prefix).
    pub(crate) fn set_compiled_trace(
        &mut self,
        shared_kv: bool,
        shape_keyed: bool,
        valid_past: i32,
    ) {
        self.rope_dynamic = true;
        self.shared_kv = shared_kv;
        self.compiled_shape_keyed = shape_keyed;
        self.compiled_valid_past = valid_past;
    }

    /// True while translating inside a SHAPE-KEYED compiled (prefill) trace — the shared-buffer
    /// attention can be statically narrowed to the valid prefix. Only meaningful with `rope_dynamic`.
    #[inline]
    pub fn compiled_shape_keyed(&self) -> bool {
        self.compiled_shape_keyed
    }

    /// The static `valid_past` for a shape-keyed compiled (prefill) trace (see `compiled_shape_keyed`).
    #[inline]
    pub fn compiled_valid_past(&self) -> i32 {
        self.compiled_valid_past
    }

    /// Mark this context as a GENERAL compiled-subgraph trace (see [`Self::in_general_trace`]).
    pub(crate) fn capture_deferral(&self) -> Option<CaptureDeferral> {
        self.capture_deferral
    }

    pub(crate) fn set_general_trace(&mut self) {
        self.in_general_trace = true;
    }

    /// Record whether this translation is happening inside a `ShapeMode::ShapeKeyed` compiled
    /// subgraph (`general` or `prefill`) as opposed to a `Shapeless` (decode) one or plain eager
    /// translation. Call once, right after `TranslationContext::new`, from the closure's
    /// `CompiledConfig::shape_mode` (see [`Self::shape_keyed_compile`]).
    pub(crate) fn set_shape_keyed_compile(&mut self, shape_keyed: bool) {
        self.in_compiled_trace = true;
        self.shape_keyed_compile = shape_keyed;
    }

    /// True while translating inside ANY shape-keyed compiled subgraph (general or prefill) — i.e. a
    /// multi-token, matrix-matrix compiled pass, never decode. See the field doc for the distinction
    /// from [`Self::compiled_shape_keyed`] (which is additionally scoped to the RoPE-as-data
    /// shared-buffer narrowing feature).
    #[inline]
    pub fn shape_keyed_compile(&self) -> bool {
        self.shape_keyed_compile
    }

    /// True while tracing the shape-polymorphic token-at-a-time decode closure.
    #[inline]
    pub fn shapeless_compile(&self) -> bool {
        self.in_compiled_trace && !self.shape_keyed_compile
    }

    pub(crate) fn native_attention_decode(&self) -> bool {
        self.plan.native_attention_decode
    }

    /// See [`Plan::narrow_shared_kv`].
    pub(crate) fn narrow_shared_kv(&self) -> bool {
        self.plan.narrow_shared_kv
    }

    pub(crate) fn is_capturing(&self) -> bool {
        self.in_general_trace || self.in_compiled_trace || self.rope_dynamic
    }

    /// Take the shared-buffer KV `present` outputs discovered during the compiled trace, handing them
    /// to the core so it can store them on the traced `CompiledSubgraph` slot. Leaves the list empty.
    pub(crate) fn take_compiled_kv_present(&mut self) -> Vec<(String, usize)> {
        std::mem::take(&mut self.compiled_kv_present)
    }

    pub(crate) fn guard_compiled_workspace(&mut self, partial: mlxsys::mlx_array) {
        self.compiled_workspace_guards.push(partial);
    }

    pub(crate) fn compiled_workspace_guard_count(&self) -> usize {
        self.compiled_workspace_guards.len()
    }

    /// Seed an env binding (the compiled-closure placeholders: dynamic ctx inputs + pre-sliced RoPE
    /// rows). `raw` is a borrowed handle owned by the trace arena.
    pub(crate) fn seed(&mut self, name: String, raw: mlxsys::mlx_array) {
        self.frozen_views.remove(&name);
        self.host_i64.remove(&name);
        self.env.insert(name, raw);
    }

    /// The raw handle bound to `name` in the env, if any (compiled-closure output collection).
    pub(crate) fn env_get(&self, name: &str) -> Option<mlxsys::mlx_array> {
        self.env.get(name).copied()
    }

    /// Translate every node into MLX ops (no eval) and return the cast external boundary outputs as
    /// a fresh vector — the body of a compiled closure trace (decode, prefill, or general). Unlike
    /// [`Self::execute`] this does NOT eval or copy out; the compiled closure defers evaluation to the
    /// single per-step eval. When `contiguous` is set each boundary output is additionally
    /// materialised to row-major contiguous (mirroring [`Self::finish_boundary`]) so a general
    /// static-shape copy-out is a straight typed memcpy; the RoPE/KV paths leave it unset to mirror
    /// the decode trace exactly.
    pub(crate) fn run_trace(
        &mut self,
        ext_outputs: &[OutRef],
        contiguous: bool,
    ) -> Result<VectorArray, MlxError> {
        self.translate_plan_nodes()?;
        // Cast each boundary output to its ORT output dtype so the per-step copy-out is a straight
        // typed memcpy (mirrors `finish_boundary`), and append in the fixed closure output order.
        let mut res = VectorArray::new();
        for o in ext_outputs {
            let a = self
                .env_get(&o.name)
                .ok_or_else(|| format!("MLX: compiled trace missing output {}", o.name))?;
            let casted = if self.direct_written_outputs.contains_key(&o.name) {
                a
            } else {
                let casted = self.boundary_array(o, a)?;
                if contiguous {
                    self.contiguous(casted)?
                } else {
                    casted
                }
            };
            res.append(casted);
        }
        for &partial in &self.compiled_workspace_guards {
            res.append(partial);
        }
        Ok(res)
    }

    /// Only emit operations. Internal region boundaries do not cast, make
    /// contiguous, publish device tensors, evaluate, or copy to ORT.
    pub(crate) fn run_array_trace(&mut self, outputs: &[String]) -> Result<VectorArray, MlxError> {
        self.translate_plan_nodes()?;
        let mut arrays = VectorArray::new();
        for name in outputs {
            arrays.append(
                self.env_get(name).ok_or_else(|| {
                    format!("MLX region trace did not produce live output {name}")
                })?,
            );
        }
        // Keep the existing guard protocol observable. The initial regional
        // adapter declines before publication if any guard is emitted.
        for &guard in &self.compiled_workspace_guards {
            arrays.append(guard);
        }
        Ok(arrays)
    }

    pub(super) fn translate_plan_nodes(&mut self) -> Result<(), MlxError> {
        let nodes = std::mem::take(&mut self.plan.nodes);
        let result = self.translate_nodes(&nodes);
        self.plan.nodes = nodes;
        result
    }

    pub(crate) fn translate_nodes(&mut self, nodes: &[NodeDesc]) -> Result<(), MlxError> {
        for node in nodes {
            crate::registry::translate(self, node)?;
        }
        Ok(())
    }

    pub(crate) fn region_call_context(
        &self,
    ) -> (
        *const ort::OrtApi,
        *mut ort::OrtKernelContext,
        mlxsys::mlx_stream,
        &crate::resources::OperationResources,
        Option<&crate::shadow::ShadowPipeline>,
    ) {
        (
            self.ort_api,
            self.kctx,
            self.stream,
            self.resources,
            self.shadow,
        )
    }

    /// The pre-sliced full-width cos/sin RoPE row placeholder for `cache_name`, reshaped to
    /// `[1,1,S,2*half]` for broadcast over `[B,H,S,2*half]`. Compiled-decode trace only.
    pub fn rope_row_full(
        &mut self,
        cache_name: &str,
        seq: i32,
        half: i32,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let key = rope_row_key(cache_name);
        let row = self
            .env
            .get(&key)
            .copied()
            .ok_or_else(|| format!("MLX: missing RoPE row placeholder for {cache_name}"))?;
        self.reshape(row, &[1, 1, seq, 2 * half])
    }

    /// Constant `[hd,hd]` matrix `M` such that `x @ M == rotate_half(x)` for non-interleaved RoPE,
    /// i.e. `rotate_half([x1,x2]) = [-x2, x1]` with `half = hd/2`. Built once (fp32) and cached on the
    /// plan. Lets the compiled decode graph do rotate-half with a matmul instead of a Slice (which
    /// shapeless `mlx_compile` cannot shape-infer). The caller casts it to the operand dtype.
    pub fn rotate_half_matrix(
        &mut self,
        hd: i32,
        half: i32,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let key = format!("__rope_rotate_half_{hd}");
        self.build_cached(key, crate::resources::Class::Session, |_| {
            let n = (hd as usize) * (hd as usize);
            let mut m = vec![0.0f32; n];
            for i in 0..(half as usize) {
                let hd_u = hd as usize;
                let half_u = half as usize;
                m[(i + half_u) * hd_u + i] = -1.0; // col i (<half) picks -x[i+half]
                m[i * hd_u + (i + half_u)] = 1.0; // col i+half picks  x[i]
            }
            let shp = [hd, hd];
            let arr = Array::from_data(
                m.as_ptr() as *const c_void,
                &shp,
                mlxsys::mlx_dtype__MLX_FLOAT32,
            );
            Ok(arr)
        })
    }

    pub(crate) fn fast_topk_disabled(&self) -> bool {
        self.plan.fast_topk_disabled
    }

    pub(crate) fn mark_used_fast_topk(&mut self) {
        self.used_fast_topk = true;
    }

    pub(crate) fn used_fast_topk(&self) -> bool {
        self.used_fast_topk
    }

    /// Translate every node, cast+collect boundary outputs, one `mlx_eval`, copy each output back
    /// across the ORT boundary. Faithful port of `ExecuteEager`.
    #[cfg(feature = "fusion-ablation")]
    pub(crate) fn record_dispatch(&mut self, rule: nxrt_optimizer::ablation::Fusion) {
        if let Some(proof) = &mut self.plan.proof
            && let Some(crate::trace::PathMark::Fast(kernel)) = &self.path_mark
        {
            proof.dispatch(rule, kernel);
        }
    }

    #[cfg(feature = "fusion-ablation")]
    pub(crate) fn record_capture(&mut self, range: std::ops::Range<usize>) {
        if let Some(proof) = &mut self.plan.proof {
            proof.applied(range);
        }
    }
}

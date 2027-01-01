//! Engine core: the plan description (`NodeDesc`/`TensorRef`/`OutRef`) and the `TranslationContext`
//! a handler uses to Resolve inputs, Bind outputs, and emit MLX ops. It supports eager translation,
//! compiled decode/prefill/general closures, and recursively inlined control-flow subgraphs.

use std::collections::{HashMap, HashSet};
use std::os::raw::c_void;

use crate::mlx::{self, Array, VectorArray};
use crate::shadow::ranges_overlap;
use crate::sys::mlx as mlxsys;
use crate::sys::ort;

mod plan;
pub use plan::*;

/// Per-Compute execution context: builds the MLX graph for one forward pass, evals once, copies out.
/// Handlers receive `&mut TranslationContext` and use Resolve/Bind + the MLX op helpers.
pub struct TranslationContext<'a> {
    resources: &'a crate::resources::OperationResources,
    plan: &'a mut Plan,
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    stream: mlxsys::mlx_stream,
    /// name -> raw handle (borrowed; owned by `arena` or the plan cache).
    env: HashMap<String, mlxsys::mlx_array>,
    float8_formats: HashMap<String, crate::ops::float8::Format>,
    /// Arrays produced during translation. Boundary roots retain their own references before
    /// these handles are released, allowing MLX to recycle intermediates during eager eval.
    arena: Vec<Array>,
    /// Owned or `InputOwner`-retained runtime input arrays stay referenced through eval/shadow
    /// batches and can safely enter quarantine if completion cannot be proven.
    input_arena: Vec<Array>,
    /// Unowned zero-copy `Array::from_data_managed` input wrappers (only populated on unshadowed
    /// synchronous runs). Kept alive across synchronous `eval` + `synchronize`, and never placed
    /// into process-global quarantine.
    unowned_input_arena: Vec<Array>,
    /// Per-translation cast CSE. This is intentionally scoped to one graph build: runtime inputs
    /// must never be retained across Compute calls, while repeated Q/K/V and gate/up projections
    /// should share one explicit activation cast inside the compiled closure.
    astype_cache: HashMap<(usize, u32), mlxsys::mlx_array>,
    /// Fused-handler intermediates shared only within this graph translation.
    temporary_arrays: HashMap<String, mlxsys::mlx_array>,
    shape_stream: Option<mlx::Stream>,
    /// Immutable Cast/Transpose/Identity provenance; runtime data never enters this map.
    frozen_views: HashMap<String, String>,
    /// Path a handler declared for the CURRENT node (fast vs composed); the dispatcher
    /// resets this before each handler and reads it after (see `registry::translate`).
    path_mark: Option<crate::trace::PathMark>,
    /// Cached tracing-enabled gate so `mark_fast`/`mark_composed` are a cheap no-op (and
    /// never allocate a reason string) when tracing is off.
    trace_enabled: bool,
    /// True while translating INSIDE the compiled-decode closure trace. In this mode RoPE uses the
    /// pre-sliced cos/sin ROW placeholders (fed as extra closure inputs) + a matmul rotate-half, so
    /// the graph carries no dynamic Slice (which shapeless `mlx_compile` cannot shape-infer).
    rope_dynamic: bool,
    /// True when the compiled-decode trace is for a fixed-capacity SHARED KV buffer session (GQA
    /// writes the new K/V in place at the valid-past offset and masks the buffer tail). Mirrors
    /// `plan.compiled.shared_kv`; only meaningful while `rope_dynamic` is set.
    shared_kv: bool,
    /// True when the compiled trace is SHAPE-KEYED (prefill) rather than shapeless (decode). In this
    /// mode the query length `S` and `valid_past` are fixed for the shape key, so the shared-buffer
    /// attention can be STATICALLY narrowed to the valid prefix `[0, valid_past+S)` (a static slice +
    /// causal SDPA) instead of masking over the full KV capacity. Only meaningful with `rope_dynamic`.
    compiled_shape_keyed: bool,
    /// The static `valid_past` (number of already-valid KV rows) for a shape-keyed compiled trace —
    /// known per shape key because the `attention_mask` width (= `valid_past + S`) is part of the key.
    /// Only meaningful when `compiled_shape_keyed` is set.
    compiled_valid_past: i32,
    /// Shared-buffer KV `present` outputs (name -> delta) for the EAGER path: only the `count` new
    /// rows at `offset` need copying back (the rest already alias correct `past` rows). Empty on the
    /// growing path so its copy-out stays a full, bit-for-bit-unchanged memcpy.
    kv_deltas: HashMap<String, DeltaWrite>,
    /// Evaluated MLX arrays that must be copied back into mutable ORT input buffers for
    /// side-effecting ops such as PagedAttention's in-place KV-cache update.
    input_writebacks: Vec<InputWriteback>,
    patched_alias_outputs: HashSet<String>,
    /// Aliased KV outputs updated directly on GPU via in-place scatter (`ort_mlx_int8_scatter_kv`),
    /// completed synchronously in `mlx::eval` before returning from `finish_boundary`.
    gpu_scattered_outputs: HashSet<String>,
    /// Lazy attention outputs that own an in-place GPU KV scatter; rooted at `finish_boundary`
    /// so the scatter still executes even if no external output depends on the attention node.
    gpu_scatter_roots: Vec<mlxsys::mlx_array>,
    /// External `GatedDeltaNet` recurrent state outputs written directly into ORT output memory
    /// on GPU (`output_name -> (dst_ptr, byte_len)`). Their MLX boundary outputs are `[1] uint8`
    /// completion sentinels skipped during copy-out and `ShadowPipeline::emit_outputs`.
    direct_written_outputs: HashMap<String, (usize, usize)>,
    /// Destination pointers already claimed by `direct_written_outputs` in this translation.
    direct_written_dst_ptrs: HashSet<usize>,
    borrowed_runtime_inputs: bool,
    /// Unowned host byte ranges wrapped via `Array::from_data_managed` during synchronous
    /// translation, used to verify post-eval outputs do not alias caller memory before
    /// publishing them to `ShadowPipeline`.
    unowned_borrowed_ranges: Vec<(usize, usize)>,
    unowned_borrow_unknown_len: bool,
    /// True while translating inside the GENERAL compiled-subgraph closure trace. In this mode the
    /// dynamic inputs are shapeless tracer placeholders with no host data, so any mid-graph host eval
    /// (`contiguous_eval` — the host-computed Det/NonZero/Unique ops) is illegal and must fail the
    /// trace cleanly so the caller falls back to the eager translator instead of eval-ing a tracer.
    in_general_trace: bool,
    capture_deferral: Option<CaptureDeferral>,
    /// Shared-buffer KV `present` outputs discovered during a COMPILED trace (`rope_dynamic`), as
    /// `(present_output_name, past_input_ctx_index)`. Collected here (not written straight to a plan
    /// slot) so the unified core can hand them to whichever `CompiledSubgraph` slot it is tracing.
    compiled_kv_present: Vec<(String, usize)>,
    /// Lazy partial outputs used for compiled workspace checks.
    compiled_workspace_guards: Vec<mlxsys::mlx_array>,
    /// True while translating inside ANY SHAPE-KEYED compiled subgraph trace (`CompiledConfig::general`
    /// or `CompiledConfig::prefill` — both `ShapeMode::ShapeKeyed`), as opposed to a SHAPELESS decode
    /// trace or plain eager (non-compiled) translation. Set once, unconditionally, from `cfg.shape_mode`
    /// right after `TranslationContext::new` — independent of `compiled_shape_keyed` (which additionally
    /// requires the RoPE-as-data shared-buffer "narrow" detection to have succeeded). Multi-token
    /// matrix-matrix compiled prefill work (M>1) always shows up here; decode (M==1, Shapeless) never
    /// does. Used to gate opt-in fast kernels that must never run during decode.
    shape_keyed_compile: bool,
    /// True only while translating any compiled closure; eager translation leaves this false.
    in_compiled_trace: bool,
    /// Shape templates for a zero-trip Scan are not real body iterations.
    empty_scan_template: bool,
    /// True when this translation emitted the fast Metal TopK kernel (enables eval-time recovery).
    used_fast_topk: bool,
    /// True once external ORT outputs have been published or mutated during this execution.
    outputs_mutated: bool,
    /// Optional session-scoped cross-subgraph GPU shadow pipeline.
    shadow: Option<&'a crate::shadow::ShadowPipeline>,
    /// Shadowed host input tokens consumed during this translation.
    consumed_shadow_tokens: Vec<crate::shadow::ShadowToken>,
    /// Ctx input indices whose shadow tokens were already recorded via `lookup`.
    consumed_shadow_ctx_indices: HashSet<usize>,
    /// Rotary position bounds already verified for `(ctx_index, cache_rows, span)` in this call.
    validated_rotary_bounds: HashSet<(usize, i64, i64)>,
    /// Nesting depth inside `run_subgraph` (top-level plan execution is 0).
    subgraph_depth: usize,
    /// Cached `(ctx_index, base_addr, byte_len)` of every non-null ctx input in this call for
    /// zero-copy direct-write and GPU KV scatter overlap checks (`None` = uncomputed, `Some(None)` =
    /// unsafe/unknown input).
    ctx_input_addr_ranges: Option<Option<Vec<(usize, usize, usize)>>>,
    /// Host-known int64 tensor values propagated across `Shape`/`Size`/`Gather`/`Range` so
    /// `read_ints_eval` avoids synchronous mid-graph MLX evals for shape scalars.
    host_i64: HashMap<String, Vec<i64>>,
    /// Cached `(stream_ctx_addr, is_gpu)` result for `is_gpu_stream`.
    is_gpu_stream_cache: std::cell::Cell<Option<(usize, bool)>>,
}

mod capture;
mod evaluation;
mod execution;
mod input_ownership;
mod primitives;
mod resolve;
mod writeback;
impl<'a> TranslationContext<'a> {
    pub fn new(
        plan: &'a mut Plan,
        ort_api: *const ort::OrtApi,
        kctx: *mut ort::OrtKernelContext,
        stream: mlxsys::mlx_stream,
        resources: &'a crate::resources::OperationResources,
    ) -> Self {
        TranslationContext {
            resources,
            plan,
            ort_api,
            kctx,
            stream,
            env: HashMap::new(),
            float8_formats: HashMap::new(),
            arena: Vec::new(),
            input_arena: Vec::new(),
            unowned_input_arena: Vec::new(),
            astype_cache: HashMap::new(),
            temporary_arrays: HashMap::new(),
            shape_stream: None,
            frozen_views: HashMap::new(),
            path_mark: None,
            trace_enabled: crate::trace::tracer().is_enabled(),
            rope_dynamic: false,
            shared_kv: false,
            compiled_shape_keyed: false,
            compiled_valid_past: 0,
            kv_deltas: HashMap::new(),
            input_writebacks: Vec::new(),
            patched_alias_outputs: HashSet::new(),
            gpu_scattered_outputs: HashSet::new(),
            gpu_scatter_roots: Vec::new(),
            direct_written_outputs: HashMap::new(),
            direct_written_dst_ptrs: HashSet::new(),
            borrowed_runtime_inputs: false,
            unowned_borrowed_ranges: Vec::new(),
            unowned_borrow_unknown_len: false,
            in_general_trace: false,
            capture_deferral: None,
            compiled_kv_present: Vec::new(),
            compiled_workspace_guards: Vec::new(),
            shape_keyed_compile: false,
            in_compiled_trace: false,
            empty_scan_template: false,
            used_fast_topk: false,
            outputs_mutated: false,
            shadow: None,
            consumed_shadow_tokens: Vec::new(),
            consumed_shadow_ctx_indices: HashSet::new(),
            validated_rotary_bounds: HashSet::new(),
            subgraph_depth: 0,
            ctx_input_addr_ranges: None,
            host_i64: HashMap::new(),
            is_gpu_stream_cache: std::cell::Cell::new(None),
        }
    }

    pub(crate) fn is_gpu_stream(&self) -> Result<bool, MlxError> {
        let key = self.stream.ctx as usize;
        if let Some((cached_key, is_gpu)) = self.is_gpu_stream_cache.get()
            && cached_key == key
        {
            return Ok(is_gpu);
        }
        let mut device = unsafe { mlxsys::mlx_device_new() };
        let mut kind = mlxsys::mlx_device_type__MLX_CPU;
        let mut rc = unsafe { mlxsys::mlx_stream_get_device(&mut device, self.stream) };
        if rc == 0 {
            rc = unsafe { mlxsys::mlx_device_get_type(&mut kind, device) };
        }
        unsafe { mlxsys::mlx_device_free(device) };
        if rc != 0 {
            return Err(format!(
                "PagedAttention: cannot inspect MLX stream device (status {rc}); verify MLX runtime and stream initialization"
            ));
        }
        let is_gpu = kind == mlxsys::mlx_device_type__MLX_GPU;
        self.is_gpu_stream_cache.set(Some((key, is_gpu)));
        Ok(is_gpu)
    }

    fn ensure_ctx_input_addr_ranges(&mut self) -> Option<&[(usize, usize, usize)]> {
        if self.ctx_input_addr_ranges.is_none() {
            let api = unsafe { &*self.ort_api };
            let mut out = Vec::with_capacity(self.plan.scatter_stats.ctx_input_indices.len());
            let mut ok = true;
            for &in_idx in &self.plan.scatter_stats.ctx_input_indices {
                let Ok(val) = read_ctx_input_value(self.ort_api, self.kctx, in_idx) else {
                    ok = false;
                    break;
                };
                if val.is_null() {
                    continue;
                }
                let mut is_tensor: std::ffi::c_int = 0;
                if ort_status(
                    api,
                    unsafe { (api.IsTensor.unwrap())(val, &mut is_tensor) },
                    "IsTensor for ctx input ranges",
                )
                .is_err()
                    || is_tensor == 0
                {
                    ok = false;
                    break;
                }
                let Ok((in_ptr, in_shape, in_dtype)) = read_ort_tensor_raw(api, val) else {
                    ok = false;
                    break;
                };
                if in_ptr.is_null() {
                    continue;
                }
                let Some(in_bytes) = checked_tensor_storage_bytes(&in_shape, in_dtype) else {
                    ok = false;
                    break;
                };
                out.push((in_idx, in_ptr as usize, in_bytes));
            }
            self.ctx_input_addr_ranges = Some(if ok { Some(out) } else { None });
        }
        self.ctx_input_addr_ranges
            .as_ref()
            .and_then(|o| o.as_deref())
    }

    pub(crate) fn rotary_bounds_validated(&self, ctx_index: usize, rows: i64, span: i64) -> bool {
        self.validated_rotary_bounds
            .contains(&(ctx_index, rows, span))
    }

    pub(crate) fn mark_rotary_bounds_validated(&mut self, ctx_index: usize, rows: i64, span: i64) {
        self.validated_rotary_bounds.insert((ctx_index, rows, span));
    }

    pub(crate) fn reshaped_boundary_input(&self, name: &str) -> Option<&TensorRef> {
        (self.subgraph_depth == 0)
            .then(|| self.plan.reshaped_boundary_inputs.get(name))
            .flatten()
    }

    pub(crate) fn with_shadow(mut self, shadow: &'a crate::shadow::ShadowPipeline) -> Self {
        self.shadow = Some(shadow);
        self
    }

    pub(crate) fn with_shadow_opt(
        mut self,
        shadow: Option<&'a crate::shadow::ShadowPipeline>,
    ) -> Self {
        self.shadow = shadow;
        self
    }

    fn with_shape_stream<T>(
        &mut self,
        operation: impl FnOnce(&mut Self) -> Result<T, MlxError>,
    ) -> Result<T, MlxError> {
        let saved = self.stream;
        self.stream = self
            .shape_stream
            .get_or_insert_with(mlx::Stream::new_default_cpu)
            .as_raw();
        let result = operation(self);
        self.stream = saved;
        result
    }

    fn host_shape_ops_enabled(&self) -> bool {
        !self.in_compiled_trace && !self.in_general_trace && !self.rope_dynamic
    }

    pub(crate) fn translate_shape_aware(
        &mut self,
        node: &NodeDesc,
        handler: crate::registry::OpHandler,
    ) -> Result<(), MlxError> {
        // Shape-derived integers stay on the host until a GPU consumer needs them.
        // Live payloads and compiled traces retain their existing execution streams.
        let candidate = self.host_shape_ops_enabled()
            && matches!(node.domain.as_str(), "" | "ai.onnx")
            && matches!(
                node.op_type.as_str(),
                "Equal"
                    | "Greater"
                    | "Less"
                    | "GreaterOrEqual"
                    | "LessOrEqual"
                    | "Not"
                    | "And"
                    | "Or"
                    | "Squeeze"
                    | "Unsqueeze"
                    | "Reshape"
                    | "Concat"
                    | "Gather"
                    | "Slice"
                    | "Add"
                    | "Sub"
                    | "Mul"
                    | "Div"
                    | "Cast"
                    | "Identity"
                    | "NonZero"
            )
            && node.inputs.iter().any(|i| i.shape_const)
            && node.inputs.iter().all(|i| {
                i.shape_const || i.constant || matches!(i.source, Src::Absent | Src::Initializer)
            })
            && node.outputs.iter().all(|o| {
                matches!(
                    o.otype,
                    ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
                        | ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                        | ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL
                )
            });
        if candidate {
            let mut small = true;
            for input in &node.inputs {
                if input.source == Src::Absent {
                    continue;
                }
                let a = self.resolve(input)?;
                small &= self.size_of(a) <= 64
                    && matches!(
                        self.dtype_of(a),
                        mlxsys::mlx_dtype__MLX_INT64
                            | mlxsys::mlx_dtype__MLX_INT32
                            | mlxsys::mlx_dtype__MLX_BOOL
                    );
            }
            if small {
                let result = self.with_shape_stream(|ctx| handler(ctx, node));
                if result.is_ok() {
                    self.mark_fast("mlx_cpu_shape");
                }
                return result;
            }
        }
        handler(self, node)
    }

    /// Declare that the current node took its **fused MLX kernel** fast path (green/normal).
    /// `kernel` is the MLX kernel name (e.g. `"mlx_fast_sdpa"`). Cheap no-op when tracing is off.
    #[inline]
    pub fn mark_fast(&mut self, kernel: &'static str) {
        #[cfg(feature = "fusion-ablation")]
        let observe = self.plan.proof.is_some();
        #[cfg(not(feature = "fusion-ablation"))]
        let observe = false;
        if self.trace_enabled || observe {
            self.path_mark = Some(crate::trace::PathMark::Fast(kernel));
        }
    }

    /// Declare that the current node fell back to a slower **composed/generic** path even though
    /// a fused MLX kernel exists — this is flagged prominently in the trace. `reason` explains why
    /// (e.g. `"block_size 16 → dequant+dense matmul"`). Cheap no-op (no string alloc) when tracing
    /// is off.
    #[inline]
    pub fn mark_composed(&mut self, reason: impl Into<String>) {
        if self.trace_enabled {
            self.path_mark = Some(crate::trace::PathMark::Composed(reason.into()));
        }
    }

    /// Clear the per-node path slot before dispatching a handler.
    #[inline]
    pub fn reset_path_mark(&mut self) {
        self.path_mark = None;
    }

    /// Take the path a handler declared for the node just dispatched (see `mark_fast`/`mark_composed`).
    #[inline]
    pub fn take_path_mark(&mut self) -> Option<crate::trace::PathMark> {
        self.path_mark.take()
    }

    #[inline]
    #[allow(dead_code)]
    pub fn stream(&self) -> mlxsys::mlx_stream {
        self.stream
    }

    pub(crate) fn empty_scan_template(&self) -> bool {
        self.empty_scan_template
    }

    /// Register a freshly produced array for teardown at end of run; returns its raw handle.
    pub fn keep(&mut self, a: Array) -> mlxsys::mlx_array {
        let raw = a.as_raw();
        self.arena.push(a);
        raw
    }

    fn keep_input(&mut self, a: Array) -> mlxsys::mlx_array {
        let raw = a.as_raw();
        self.input_arena.push(a);
        raw
    }

    /// Look up a persistent (plan-cached) array by key — the borrowed raw handle if present. Used by
    /// weight-repack handlers (MatMulNBits) to reuse a once-built constant across runs.
    pub fn cache_get(&self, key: &str) -> Option<mlxsys::mlx_array> {
        self.plan.cache.get(key).map(|a| a.as_raw())
    }

    pub fn build_cached(
        &mut self,
        key: String,
        class: crate::resources::Class,
        build: impl FnOnce(&mut Self) -> Result<Array, MlxError>,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        if let Some(array) = self.plan.cache.get(&key) {
            return Ok(array.as_raw());
        }
        let resources = self.resources;
        let array = resources.with_scope(class, || {
            let array = build(self)?;
            let status = unsafe { mlxsys::mlx_array_eval(array.as_raw()) };
            if status != 0 { return Err(format!("MLX: evaluation of persistent cache {key:?} in {class:?} scope failed; check arena capacity and the source tensor")); }
            Ok(array)
        })?;
        let raw = array.as_raw();
        self.plan.cache.insert(key, array);
        Ok(raw)
    }

    /// Emit the per-op trace detail for the node just translated (only when tracing is on).
    ///
    /// Reads each output's shape/dtype/size from the (lazy) bound arrays — shape and dtype
    /// are graph metadata available WITHOUT eval, so the normal (fine-off) path stays fully
    /// fused. When [`fine_enabled`](crate::trace::MlxTracer::fine_enabled) is set, additionally
    /// forces an `mlx_array_eval` of this node's outputs to time it individually — a
    /// GPU-inclusive per-op bar that BREAKS fusion (debug-only, slower).
    pub fn trace_node(
        &mut self,
        _op_type: &str,
        node: &NodeDesc,
        start: Option<std::time::Instant>,
    ) {
        if !self.trace_enabled {
            return;
        }
        let Some(start) = start else {
            return;
        };
        let tr = crate::trace::tracer();

        // Output metadata (shapes / dtype / elements / bytes) — from whatever is materialized.
        let mut out_shapes: Vec<String> = Vec::new();
        let mut dtype = "";
        let mut elements: u64 = 0;
        let mut bytes: u64 = 0;
        for o in &node.outputs {
            if o.name.is_empty() {
                continue;
            }
            if let Some(&raw) = self.env.get(&o.name) {
                // Borrow the handle for metadata; do NOT free it (owned by arena/cache).
                let arr = std::mem::ManuallyDrop::new(Array::from_raw(raw));
                let sh = arr.shape();
                let cnt: u64 = sh.iter().map(|&d| d.max(0) as u64).product();
                out_shapes.push(format!("{sh:?}"));
                dtype = dtype_name(arr.dtype());
                elements += cnt;
                bytes += cnt * arr.itemsize() as u64;
            }
        }
        // Input shapes, best-effort from whatever is already materialized in the env.
        let mut in_shapes: Vec<String> = Vec::new();
        for inp in &node.inputs {
            if inp.name.is_empty() {
                continue;
            }
            if let Some(&raw) = self.env.get(&inp.name) {
                let arr = std::mem::ManuallyDrop::new(Array::from_raw(raw));
                in_shapes.push(format!("{:?}", arr.shape()));
            }
        }
        let out_s = out_shapes.join(";");
        let in_s = in_shapes.join(";");

        // A build-time span with resource metadata. The fused subgraph runs as a single
        // `mlx.eval` (see finish_boundary); per-kernel GPU detail is the Xcode GPU capture.
        tr.record_op_meta(
            node,
            start,
            start.elapsed(),
            &out_s,
            &in_s,
            dtype,
            elements,
            bytes,
        );
    }
}

mod boundary;
pub(crate) use boundary::*;

#[derive(Clone, Copy)]
struct CopyJob {
    src: usize,
    dst: usize,
    len: usize,
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
    fn dispatch_apply_f(
        iterations: usize,
        queue: *mut c_void,
        context: *mut c_void,
        work: unsafe extern "C" fn(*mut c_void, usize),
    );
}

#[cfg(target_os = "macos")]
unsafe extern "C" fn copy_job_worker(ctx: *mut c_void, idx: usize) {
    let job = unsafe { *(ctx as *const CopyJob).add(idx) };
    unsafe {
        std::ptr::copy_nonoverlapping(job.src as *const u8, job.dst as *mut u8, job.len);
    }
}

/// Parallelizes disjoint contiguous output copies on unified memory when total volume is large
/// enough to saturate multiple performance cores (e.g. 48x FP32 SSM states = ~151 MiB per step).
pub(crate) struct PendingCopyBatch {
    jobs: Vec<CopyJob>,
    kept_contigs: Vec<Array>,
    total_bytes: usize,
}

impl PendingCopyBatch {
    pub(crate) fn new() -> Self {
        Self {
            jobs: Vec::new(),
            kept_contigs: Vec::new(),
            total_bytes: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_or_copy(
        &mut self,
        ort_api: *const ort::OrtApi,
        kctx: *mut ort::OrtKernelContext,
        o: &OutRef,
        a: mlxsys::mlx_array,
        delta: Option<DeltaWrite>,
        stream: mlxsys::mlx_stream,
        shadow: Option<&crate::shadow::ShadowPipeline>,
        retain_src: bool,
    ) -> Result<(), MlxError> {
        let raw_arr = std::mem::ManuallyDrop::new(Array::from_raw(a));
        let shape = raw_arr.shape();
        let count: usize = shape.iter().map(|&d| d as usize).product();
        let itemsize = raw_arr.itemsize();
        let prefix = delta.filter(|d| d.axis < shape.len() && d.full_len > shape[d.axis]);
        if let Some(d) = prefix {
            self.finish();
            let contig = crate::shadow::ensure_row_contiguous_array(
                &raw_arr,
                Some(stream),
                shadow,
                retain_src,
            )?;
            let arr: &Array = contig.as_ref().unwrap_or(&raw_arr);
            return copy_out_kv_prefix(ort_api, kctx, o, arr, &shape, d, shadow);
        }
        if publish_device_output(ort_api, kctx, o, &raw_arr)? {
            return Ok(());
        }
        let contig =
            crate::shadow::ensure_row_contiguous_array(&raw_arr, Some(stream), shadow, retain_src)?;
        let arr: &Array = contig.as_ref().unwrap_or(&raw_arr);
        unsafe {
            let api = &*ort_api;
            let mut out: *mut ort::OrtValue = std::ptr::null_mut();
            let st = (api.KernelContext_GetOutput.unwrap())(
                kctx,
                o.ctx_index,
                shape.as_ptr(),
                shape.len(),
                &mut out,
            );
            if !st.is_null() || out.is_null() {
                return Err(format!(
                    "MLX: KernelContext_GetOutput({}) failed",
                    o.ctx_index
                ));
            }
            let mut dst: *mut c_void = std::ptr::null_mut();
            (api.GetTensorMutableData.unwrap())(out, &mut dst);
            let src = arr.data_bytes();
            if src.is_null() || dst.is_null() {
                return Ok(());
            }
            let total_bytes = count.saturating_mul(itemsize);
            let is_in_place_delta = delta.is_some_and(|d| {
                d.count > 0
                    && d.axis < shape.len()
                    && d.alias_ptr != 0
                    && d.alias_ptr == dst as usize
            });
            if let Some(shadow) = shadow
                && total_bytes > 0
            {
                if is_in_place_delta {
                    shadow.materialize_if_present(dst as usize, total_bytes)?;
                } else {
                    shadow.invalidate_overlap(dst as usize, total_bytes)?;
                }
            }
            if src == dst as *const u8 {
                let tr = crate::trace::tracer();
                if tr.active() {
                    tr.record_copyout(false, 0, std::time::Duration::ZERO);
                }
                return Ok(());
            }
            if is_in_place_delta {
                self.finish();
                let d = delta.unwrap();
                let tr = crate::trace::tracer();
                let t0 = tr.active().then(std::time::Instant::now);
                let axis_len = shape[d.axis].max(0) as usize;
                let offset = d.offset.max(0) as usize;
                let n_rows = (d.count as usize).min(axis_len.saturating_sub(offset));
                if n_rows == 0 {
                    return Ok(());
                }
                let outer: usize = shape[..d.axis]
                    .iter()
                    .map(|&x| x as usize)
                    .product::<usize>()
                    .max(1);
                let inner: usize = shape[d.axis + 1..]
                    .iter()
                    .map(|&x| x as usize)
                    .product::<usize>()
                    .max(1);
                let run = n_rows * inner * itemsize;
                let stride = axis_len * inner * itemsize;
                let start = offset * inner * itemsize;
                for o_idx in 0..outer {
                    let byte_off = o_idx * stride + start;
                    std::ptr::copy_nonoverlapping(
                        src.add(byte_off),
                        (dst as *mut u8).add(byte_off),
                        run,
                    );
                }
                if let Some(t0) = t0 {
                    tr.record_copyout(true, (outer * run) as u64, t0.elapsed());
                }
                return Ok(());
            }
            if total_bytes == 0 {
                return Ok(());
            }
            let src_addr = src as usize;
            let dst_addr = dst as usize;
            let disjoint = !ranges_overlap(src_addr, total_bytes, dst_addr, total_bytes)
                && self.jobs.iter().all(|prev| {
                    !ranges_overlap(dst_addr, total_bytes, prev.dst, prev.len)
                        && !ranges_overlap(dst_addr, total_bytes, prev.src, prev.len)
                        && !ranges_overlap(src_addr, total_bytes, prev.dst, prev.len)
                });
            if disjoint {
                if let Some(c) = contig {
                    self.kept_contigs.push(c);
                }
                self.jobs.push(CopyJob {
                    src: src_addr,
                    dst: dst_addr,
                    len: total_bytes,
                });
                self.total_bytes = self.total_bytes.saturating_add(total_bytes);
            } else {
                self.finish();
                let tr = crate::trace::tracer();
                let t0 = tr.active().then(std::time::Instant::now);
                std::ptr::copy(src, dst as *mut u8, total_bytes);
                if let Some(t0) = t0 {
                    tr.record_copyout(false, total_bytes as u64, t0.elapsed());
                }
            }
        }
        Ok(())
    }

    pub(crate) fn finish(&mut self) {
        if self.jobs.is_empty() {
            self.kept_contigs.clear();
            self.total_bytes = 0;
            return;
        }
        let tr = crate::trace::tracer();
        let t0 = tr.active().then(std::time::Instant::now);
        execute_copy_jobs(&self.jobs, self.total_bytes);
        if let Some(t0) = t0 {
            tr.record_copyout(false, self.total_bytes as u64, t0.elapsed());
        }
        self.jobs.clear();
        self.kept_contigs.clear();
        self.total_bytes = 0;
    }
}

impl Drop for PendingCopyBatch {
    fn drop(&mut self) {
        self.finish();
    }
}

fn execute_copy_jobs(jobs: &[CopyJob], total_bytes: usize) {
    const PARALLEL_THRESHOLD: usize = 2 * 1024 * 1024;
    const CHUNK_BYTES: usize = 2 * 1024 * 1024;

    #[cfg(target_os = "macos")]
    if total_bytes >= PARALLEL_THRESHOLD {
        let mut chunks: Vec<CopyJob> = Vec::with_capacity(jobs.len());
        for &job in jobs {
            if job.len <= CHUNK_BYTES {
                chunks.push(job);
            } else {
                let mut off = 0usize;
                while off < job.len {
                    let take = CHUNK_BYTES.min(job.len - off);
                    chunks.push(CopyJob {
                        src: job.src + off,
                        dst: job.dst + off,
                        len: take,
                    });
                    off += take;
                }
            }
        }
        if chunks.len() >= 2 {
            // QOS_CLASS_USER_INTERACTIVE (0x21) targets performance cores for low-latency copy-out.
            unsafe {
                let queue = dispatch_get_global_queue(0x21, 0);
                dispatch_apply_f(
                    chunks.len(),
                    queue,
                    chunks.as_ptr() as *mut c_void,
                    copy_job_worker,
                );
            }
            return;
        }
    }

    let _ = (PARALLEL_THRESHOLD, CHUNK_BYTES, total_bytes);
    for &job in jobs {
        unsafe {
            std::ptr::copy_nonoverlapping(job.src as *const u8, job.dst as *mut u8, job.len);
        }
    }
}

/// Copy out a shared-buffer K/V `present` whose MLX result holds only the valid prefix
/// `[0, prefix)` of the `[.., full_len, ..]` ORT output. The new rows `[offset, offset+count)` are
/// written into the output; when ORT did not alias `present` to `past`, the remaining rows are first
/// copied from `past` (`alias_ptr`), which has the output's full geometry.
fn copy_out_kv_prefix(
    ort_api: *const ort::OrtApi,
    kctx: *mut ort::OrtKernelContext,
    o: &OutRef,
    arr: &Array,
    shape: &[i64],
    d: DeltaWrite,
    shadow: Option<&crate::shadow::ShadowPipeline>,
) -> Result<(), MlxError> {
    let prefix = shape[d.axis] as usize;
    let full = d.full_len as usize;
    let mut out_shape = shape.to_vec();
    out_shape[d.axis] = d.full_len;
    let outer: usize = shape[..d.axis].iter().map(|&x| x as usize).product();
    let inner: usize = shape[d.axis + 1..].iter().map(|&x| x as usize).product();
    let itemsize = arr.itemsize();
    let rows = d.count.max(0) as usize;
    if d.alias_ptr == 0 || d.offset < 0 || rows > prefix || d.offset as usize + rows > full {
        return Err(format!(
            "MLX: K/V present {} holds {prefix} of {full} rows but its past buffer is unavailable or {rows} rows at offset {} do not fit; set ONNXRUNTIME_EP_MLX_NO_KV_PREFIX=1 to copy full caches",
            o.name, d.offset
        ));
    }
    unsafe {
        let api = &*ort_api;
        let mut out: *mut ort::OrtValue = std::ptr::null_mut();
        let st = (api.KernelContext_GetOutput.unwrap())(
            kctx,
            o.ctx_index,
            out_shape.as_ptr(),
            out_shape.len(),
            &mut out,
        );
        if !st.is_null() || out.is_null() {
            return Err(format!(
                "MLX: KernelContext_GetOutput({}) failed for K/V present {} with shape {out_shape:?}",
                o.ctx_index, o.name
            ));
        }
        let mut dst: *mut c_void = std::ptr::null_mut();
        (api.GetTensorMutableData.unwrap())(out, &mut dst);
        let mut src = arr.data_bytes();
        if src.is_null() || dst.is_null() {
            return Ok(());
        }
        let full_len = outer * full * inner * itemsize;
        if let Some(shadow) = shadow
            && full_len > 0
        {
            if d.alias_ptr == dst as usize {
                shadow.materialize_if_present(dst as usize, full_len)?;
            } else {
                shadow.invalidate_overlap(dst as usize, full_len)?;
                shadow.materialize_if_present(d.alias_ptr, full_len)?;
            }
        }
        let tr = crate::trace::tracer();
        let t0 = tr.active().then(std::time::Instant::now);
        // The result may borrow input storage that overlaps the output or past buffer; snapshot it
        // before any output write so the new rows survive.
        let src_len = outer * prefix * inner * itemsize;
        let overlaps =
            |base: usize| (src as usize) < base + full_len && base < src as usize + src_len;
        let snapshot;
        if overlaps(dst as usize) || overlaps(d.alias_ptr) {
            snapshot = std::slice::from_raw_parts(src, src_len).to_vec();
            src = snapshot.as_ptr();
        }
        let mut moved = 0usize;
        if d.alias_ptr != dst as usize {
            moved = outer * full * inner * itemsize;
            std::ptr::copy(d.alias_ptr as *const u8, dst as *mut u8, moved);
        }
        let offset = d.offset as usize;
        // The new rows end the MLX result in both the valid-prefix and new-rows-only layouts.
        let src_row = prefix - rows;
        let run = rows * inner * itemsize;
        for slab in 0..outer {
            std::ptr::copy_nonoverlapping(
                src.add((slab * prefix + src_row) * inner * itemsize),
                (dst as *mut u8).add((slab * full + offset) * inner * itemsize),
                run,
            );
        }
        moved += outer * run;
        if let Some(t0) = t0 {
            tr.record_copyout(d.alias_ptr == dst as usize, moved as u64, t0.elapsed());
        }
    }
    Ok(())
}

fn input_writeback_ranges(
    shape: &[i64],
    itemsize: usize,
    axis: usize,
    rows: &[usize],
) -> Result<Vec<std::ops::Range<usize>>, MlxError> {
    let invalid = || {
        format!(
            "MLX: input writeback rows exceed shape {shape:?} at axis {axis} with {itemsize}-byte elements; check cache geometry and slot mapping"
        )
    };
    if axis >= shape.len() || itemsize == 0 {
        return Err(invalid());
    }
    let dims = shape
        .iter()
        .map(|&dim| usize::try_from(dim).map_err(|_| invalid()))
        .collect::<Result<Vec<_>, _>>()?;
    let row_count = dims[..=axis]
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim))
        .ok_or_else(invalid)?;
    let row_bytes = dims[axis + 1..]
        .iter()
        .try_fold(itemsize, |n, &dim| n.checked_mul(dim))
        .ok_or_else(invalid)?;
    row_count.checked_mul(row_bytes).ok_or_else(invalid)?;
    let mut rows = rows.to_vec();
    rows.sort_unstable();
    rows.dedup();
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
    for row in rows {
        if row >= row_count {
            return Err(invalid());
        }
        if row_bytes == 0 {
            continue;
        }
        let start = row * row_bytes;
        let end = start + row_bytes;
        if let Some(last) = ranges.last_mut()
            && last.end == start
        {
            last.end = end;
        } else {
            ranges.push(start..end);
        }
    }
    Ok(ranges)
}

pub(crate) fn outputs_disjoint_from_unowned(
    outs: &VectorArray,
    ext_len: usize,
    unowned_borrowed_ranges: &[(usize, usize)],
    unowned_borrow_unknown_len: bool,
) -> bool {
    if unowned_borrow_unknown_len {
        return false;
    }
    (0..ext_len).all(|index| {
        let arr = outs.get(index);
        let mut available = false;
        if unsafe { mlxsys::_mlx_array_is_available(&mut available, arr.as_raw()) } != 0
            || !available
        {
            return false;
        }
        let arr_ptr = arr.data_bytes() as usize;
        let arr_bytes = arr.size().saturating_mul(arr.itemsize());
        arr_ptr == 0
            || !unowned_borrowed_ranges.iter().any(|&(b_ptr, b_len)| {
                crate::shadow::ranges_overlap(
                    arr_ptr,
                    arr_bytes.max(1),
                    b_ptr,
                    b_len.saturating_add(1),
                )
            })
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod frozen_view_tests {
    mod publication;
    mod scatter;
    mod subgraph;
    mod views;

    use super::*;
    use crate::mlx::Stream;
    use crate::registry::CompileShapeSafety;

    struct PageAlignedBytes {
        ptr: *mut i8,
        layout: std::alloc::Layout,
    }

    impl PageAlignedBytes {
        fn zeroed(len: usize) -> Self {
            let layout = std::alloc::Layout::from_size_align(len, 16384).expect("valid layout");
            let ptr = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<i8>();
            assert!(!ptr.is_null(), "page-aligned allocation failed");
            Self { ptr, layout }
        }

        fn as_ptr(&self) -> *const i8 {
            self.ptr
        }

        fn as_mut_ptr(&mut self) -> *mut i8 {
            self.ptr
        }

        fn slice(&self) -> &[i8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
        }
    }

    impl Drop for PageAlignedBytes {
        fn drop(&mut self) {
            unsafe { std::alloc::dealloc(self.ptr.cast::<u8>(), self.layout) };
        }
    }

    struct ScatterMockTensor {
        data: *mut c_void,
        shape: Vec<i64>,
        dtype: ort::ONNXTensorElementDataType,
    }

    struct ScatterMockKctx {
        inputs: Vec<ScatterMockTensor>,
        outputs: Vec<ScatterMockTensor>,
    }

    fn scatter_mock_api() -> ort::OrtApi {
        unsafe extern "C" fn get_input(
            context: *const ort::OrtKernelContext,
            index: usize,
            out: *mut *const ort::OrtValue,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let kctx = &*(context as *const ScatterMockKctx);
                *out = (&kctx.inputs[index] as *const ScatterMockTensor).cast();
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn get_output(
            context: *mut ort::OrtKernelContext,
            index: usize,
            _dim_values: *const i64,
            _dim_count: usize,
            out: *mut *mut ort::OrtValue,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let kctx = &mut *(context as *mut ScatterMockKctx);
                *out = (&mut kctx.outputs[index] as *mut ScatterMockTensor).cast();
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn is_tensor(
            _value: *const ort::OrtValue,
            out: *mut std::ffi::c_int,
        ) -> ort::OrtStatusPtr {
            unsafe {
                *out = 1;
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn get_type_and_shape(
            value: *const ort::OrtValue,
            out: *mut *mut ort::OrtTensorTypeAndShapeInfo,
        ) -> ort::OrtStatusPtr {
            unsafe {
                *out = value as *mut ort::OrtTensorTypeAndShapeInfo;
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn get_dims_count(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut usize,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let tensor = &*(info as *const ScatterMockTensor);
                *out = tensor.shape.len();
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn get_dims(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            dim_values: *mut i64,
            dim_values_length: usize,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let tensor = &*(info as *const ScatterMockTensor);
                for (i, &dim) in tensor.shape.iter().take(dim_values_length).enumerate() {
                    *dim_values.add(i) = dim;
                }
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn get_elem_type(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut ort::ONNXTensorElementDataType,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let tensor = &*(info as *const ScatterMockTensor);
                *out = tensor.dtype;
            }
            std::ptr::null_mut()
        }

        unsafe extern "C" fn release_type_and_shape(_info: *mut ort::OrtTensorTypeAndShapeInfo) {}

        unsafe extern "C" fn get_tensor_data(
            value: *const ort::OrtValue,
            out: *mut *const c_void,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let tensor = &*(value as *const ScatterMockTensor);
                *out = tensor.data.cast_const();
            }
            std::ptr::null_mut()
        }

        let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
        api.KernelContext_GetInput = Some(get_input);
        api.KernelContext_GetOutput = Some(get_output);
        api.IsTensor = Some(is_tensor);
        api.GetTensorTypeAndShape = Some(get_type_and_shape);
        api.GetDimensionsCount = Some(get_dims_count);
        api.GetDimensions = Some(get_dims);
        api.GetTensorElementType = Some(get_elem_type);
        api.ReleaseTensorTypeAndShapeInfo = Some(release_type_and_shape);
        api.GetTensorData = Some(get_tensor_data);
        api
    }

    struct TestOrtTensor {
        data: *mut c_void,
        shape: Vec<i64>,
        dtype: ort::ONNXTensorElementDataType,
        byte_len: usize,
    }

    struct TestOrtKctx {
        inputs: Vec<TestOrtTensor>,
        outputs: Vec<TestOrtTensor>,
    }

    fn make_test_ort_api() -> ort::OrtApi {
        unsafe extern "C" fn get_input(
            ctx: *const ort::OrtKernelContext,
            index: usize,
            out: *mut *const ort::OrtValue,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let k = &*(ctx as *const TestOrtKctx);
                *out = (&k.inputs[index] as *const TestOrtTensor).cast();
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_output(
            ctx: *mut ort::OrtKernelContext,
            index: usize,
            dim_values: *const i64,
            dim_count: usize,
            out: *mut *mut ort::OrtValue,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let k = &mut *(ctx as *mut TestOrtKctx);
                let tensor = &mut k.outputs[index];
                tensor.shape = if dim_count == 0 || dim_values.is_null() {
                    Vec::new()
                } else {
                    std::slice::from_raw_parts(dim_values, dim_count).to_vec()
                };
                *out = (tensor as *mut TestOrtTensor).cast();
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn is_tensor(
            _value: *const ort::OrtValue,
            out: *mut std::ffi::c_int,
        ) -> ort::OrtStatusPtr {
            unsafe {
                *out = 1;
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_type_and_shape(
            value: *const ort::OrtValue,
            out: *mut *mut ort::OrtTensorTypeAndShapeInfo,
        ) -> ort::OrtStatusPtr {
            unsafe {
                *out = value as *mut ort::OrtTensorTypeAndShapeInfo;
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_dims_count(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut usize,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let t = &*(info as *const TestOrtTensor);
                *out = t.shape.len();
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_dims(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut i64,
            len: usize,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let t = &*(info as *const TestOrtTensor);
                for (i, &d) in t.shape.iter().take(len).enumerate() {
                    *out.add(i) = d;
                }
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_elem_type(
            info: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut ort::ONNXTensorElementDataType,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let t = &*(info as *const TestOrtTensor);
                *out = t.dtype;
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn release_type_and_shape(_: *mut ort::OrtTensorTypeAndShapeInfo) {}
        unsafe extern "C" fn get_tensor_data(
            value: *const ort::OrtValue,
            out: *mut *const c_void,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let t = &*(value as *const TestOrtTensor);
                *out = t.data as *const c_void;
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_tensor_mutable_data(
            value: *mut ort::OrtValue,
            out: *mut *mut c_void,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let t = &*(value as *const TestOrtTensor);
                *out = t.data;
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_tensor_size_in_bytes(
            value: *const ort::OrtValue,
            out: *mut usize,
        ) -> ort::OrtStatusPtr {
            unsafe {
                let t = &*(value as *const TestOrtTensor);
                *out = t.byte_len;
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn get_tensor_memory_info(
            _value: *const ort::OrtValue,
            out: *mut *const ort::OrtMemoryInfo,
        ) -> ort::OrtStatusPtr {
            unsafe {
                *out = std::ptr::dangling();
            }
            std::ptr::null_mut()
        }
        unsafe extern "C" fn memory_info_get_device_type(
            _info: *const ort::OrtMemoryInfo,
            out: *mut ort::OrtMemoryInfoDeviceType,
        ) {
            unsafe {
                *out = ort::OrtMemoryInfoDeviceType_CPU;
            }
        }

        let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
        api.KernelContext_GetInput = Some(get_input);
        api.KernelContext_GetOutput = Some(get_output);
        api.IsTensor = Some(is_tensor);
        api.GetTensorTypeAndShape = Some(get_type_and_shape);
        api.GetDimensionsCount = Some(get_dims_count);
        api.GetDimensions = Some(get_dims);
        api.GetTensorElementType = Some(get_elem_type);
        api.ReleaseTensorTypeAndShapeInfo = Some(release_type_and_shape);
        api.GetTensorData = Some(get_tensor_data);
        api.GetTensorMutableData = Some(get_tensor_mutable_data);
        api.GetTensorSizeInBytes = Some(get_tensor_size_in_bytes);
        api.GetTensorMemoryInfo = Some(get_tensor_memory_info);
        api.MemoryInfoGetDeviceType = Some(memory_info_get_device_type);
        api
    }

    fn make_varlen_causal_conv_node(extra_state_consumer: bool) -> Vec<NodeDesc> {
        let mut conv = NodeDesc::new(
            "VarlenCausalConvWithState".into(),
            "com.microsoft".into(),
            1,
            CompileShapeSafety::ShapeKeyedOnly {
                reason: "test causal conv",
            },
        );
        conv.inputs = vec![
            TensorRef {
                name: "x".into(),
                source: Src::CtxInput,
                ctx_index: 0,
                constant: false,
                shape_const: false,
                init: None,
            },
            TensorRef {
                name: "w".into(),
                source: Src::CtxInput,
                ctx_index: 1,
                constant: false,
                shape_const: false,
                init: None,
            },
            TensorRef {
                name: "offsets".into(),
                source: Src::CtxInput,
                ctx_index: 2,
                constant: false,
                shape_const: false,
                init: None,
            },
            TensorRef::absent(),
            TensorRef {
                name: "state".into(),
                source: Src::CtxInput,
                ctx_index: 3,
                constant: false,
                shape_const: false,
                init: None,
            },
        ];
        conv.outputs = vec![
            OutRef {
                name: "y".into(),
                external: true,
                ctx_index: 0,
                otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
            },
            OutRef {
                name: "final_state".into(),
                external: true,
                ctx_index: 1,
                otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
            },
        ];
        let mut nodes = vec![conv];
        if extra_state_consumer {
            let mut id = NodeDesc::new(
                "Identity".into(),
                String::new(),
                29,
                CompileShapeSafety::Shapeless,
            );
            id.inputs = vec![TensorRef {
                name: "final_state".into(),
                source: Src::Intermediate,
                ctx_index: 0,
                constant: false,
                shape_const: false,
                init: None,
            }];
            id.outputs = vec![OutRef {
                name: "final_state_copy".into(),
                external: true,
                ctx_index: 2,
                otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
            }];
            nodes.push(id);
        }
        nodes
    }
}

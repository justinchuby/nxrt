use super::*;

/// Where a node input resolves from (mirrors the C++ `Src`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Src {
    CtxInput,
    Initializer,
    Intermediate,
    Absent,
}

pub(super) struct InputWriteback {
    pub(super) destination: *mut c_void,
    pub(super) array: mlxsys::mlx_array,
    pub(super) copies: Vec<(std::ops::Range<usize>, usize)>,
}

/// A constant initializer payload surfaced at compile time (session-owned storage). For a
/// control-flow BODY initializer the bytes are COPIED into `owned` (the subgraph handle is released
/// after the compile-time walk), and `data` points into that owned buffer; for an ordinary
/// compile-time sidecar `owned` may be `None` and `data` borrowed from ORT.
/// Plans retain an owned payload, or metadata-only null data for a real runtime
/// context initializer; no Compile-time borrowed address survives in a plan.
/// String metadata has no raw payload; array resolution must not interpret it as numeric bytes.
#[derive(Clone)]
pub struct InitData {
    pub data: *const c_void,
    pub shape: Vec<i64>,
    pub dtype: ort::ONNXTensorElementDataType,
    /// ORT-reported element count, used to bound typed initializer reads safely.
    pub count: usize,
    /// Owned heap copy or read-only file window, keeping `data` valid.
    #[allow(dead_code)]
    // RAII: backs the `data` pointer above; must outlive it even if not read.
    pub owned: Option<std::sync::Arc<crate::host_bytes::HostBytes>>,
}

pub(crate) fn packed4_signed(dtype: ort::ONNXTensorElementDataType) -> Option<bool> {
    match dtype {
        ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4 => Some(true),
        ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4 => Some(false),
        _ => None,
    }
}

/// Packed storage is never an ordinary MLX tensor of the logical ONNX shape.
pub(crate) struct Packed4 {
    pub data: mlxsys::mlx_array,
    pub shape: Vec<i32>,
    pub signed: bool,
}

/// A single node input reference.
#[derive(Clone)]
pub struct TensorRef {
    pub name: String,
    pub source: Src,
    pub ctx_index: usize,
    /// True when a CtxInput is a hoisted constant initializer (wrapped/cached once).
    pub constant: bool,
    /// True when this tensor's VALUE derives purely from input SHAPES + constants (a `Shape`/`Size`
    /// output, or a deterministic chain over such) — independent of runtime DATA. Such a value is a
    /// genuine constant inside a shape-keyed `mlx_compile` trace (no tracer dependency), so it can be
    /// eval'd mid-trace to feed a static reshape/expand/slice/range target.
    pub shape_const: bool,
    pub init: Option<InitData>,
}

/// A fact is valid only while this Plan retains its immutable bindings. Owned
/// nodes (including fused descriptors) keep their Arc payload alive until the
/// Plan and its memo are dropped; this key never dereferences an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BinaryScaleBindingKey {
    Context(usize),
    Owned {
        owner: usize,
        data: usize,
        dtype: ort::ONNXTensorElementDataType,
        count: usize,
    },
}

impl TensorRef {
    /// Immutable value semantics, distinct from physical initializer ownership.
    pub(crate) fn is_constant_initializer(&self) -> bool {
        self.source == Src::Initializer || (self.source == Src::CtxInput && self.constant)
    }

    pub(crate) fn binary_scale_binding_key(&self) -> Option<BinaryScaleBindingKey> {
        match self.source {
            Src::CtxInput if self.constant => Some(BinaryScaleBindingKey::Context(self.ctx_index)),
            Src::Initializer => {
                let init = self.init.as_ref()?;
                let owned = init.owned.as_ref()?;
                Some(BinaryScaleBindingKey::Owned {
                    owner: std::sync::Arc::as_ptr(owned) as usize,
                    data: init.data as usize,
                    dtype: init.dtype,
                    count: init.count,
                })
            }
            _ => None,
        }
    }

    pub(crate) fn cache_key(&self) -> String {
        if self.source == Src::Initializer
            && let Some(init) = &self.init
            && init.owned.is_some()
        {
            format!("{}\0{:p}", self.name, init.data)
        } else {
            self.name.clone()
        }
    }

    pub fn absent() -> Self {
        TensorRef {
            name: String::new(),
            source: Src::Absent,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        }
    }
}

/// Metadata can originate from the ONNX boundary or an existing MLX array.
/// Keep that representation explicit instead of guessing an inverse dtype map.
pub(crate) enum TensorDtype {
    Onnx(ort::ONNXTensorElementDataType),
    Mlx(mlxsys::mlx_dtype),
}

impl TensorDtype {
    pub(crate) fn matches_onnx(&self, expected: ort::ONNXTensorElementDataType) -> bool {
        match self {
            Self::Onnx(actual) => *actual == expected,
            Self::Mlx(actual) => {
                crate::registry::is_movable(expected) && *actual == mlx_dtype_from_onnx(expected)
            }
        }
    }
}

/// A single node output reference.
#[derive(Clone)]
pub struct OutRef {
    pub name: String,
    /// A subgraph boundary output routed to `KernelContext_GetOutput(ctx_index)`.
    pub external: bool,
    pub ctx_index: usize,
    pub otype: ort::ONNXTensorElementDataType,
}

/// A partial copy-out descriptor for a shared-buffer KV `present` output. In shared-buffer mode
/// `present` is bound to the SAME ORT buffer as `past`, so the rows outside `[offset, offset+count)`
/// on `axis` are already correct (they are last step's `past`); only the `count` newly written rows
/// need to be copied back. This turns the per-token copy-out from O(capacity) into O(new-tokens).
///
/// `alias_ptr` is the ORT `past` input buffer address this `present` is expected to alias. The
/// partial write is applied ONLY when the actual `present` output buffer equals `alias_ptr` — i.e.
/// the runtime really bound `present` onto `past` (share-buffer IoBinding). When they differ (e.g.
/// the op-test harness, or any non-aliasing runtime) the full copy is used, so correctness never
/// depends on an assumption about ORT's binding.
#[derive(Clone, Copy)]
pub struct DeltaWrite {
    pub axis: usize,
    pub offset: i64,
    pub count: i64,
    pub alias_ptr: usize,
    /// ORT output length along `axis` when the MLX result holds only the trailing rows of a
    /// fixed-capacity cache prefix — the whole valid prefix or just the `count` new rows (0 = the
    /// MLX result's own length). Other rows come from `alias_ptr`.
    pub full_len: i64,
}

/// A TENSOR-valued attribute payload (Constant `value`, ConstantOfShape `value`) surfaced at compile
/// time. Raw host bytes are copied into `data` (owned, kept alive for the plan's lifetime) so the
/// handler can materialize an MLX array from it. Mirrors the C++ `CopyScalarAttrs` TENSOR path.
#[derive(Clone)]
#[allow(dead_code)] // Populated for TENSOR-valued attributes; consumed by upcoming handler waves.
pub struct ConstTensor {
    pub data: Vec<u8>,
    pub shape: Vec<i64>,
    pub dtype: ort::ONNXTensorElementDataType,
    pub count: usize,
}

impl ConstTensor {
    /// Raw bytes of a single-element tensor, for one-element attributes such as
    /// `ConstantOfShape`'s `value`. Returns `None` unless the tensor holds exactly one element.
    pub fn single_element_bytes(&self) -> Option<&[u8]> {
        if self.count != 1 || self.data.is_empty() {
            return None;
        }
        Some(self.data.as_slice())
    }
}

/// A control-flow node's body subgraph (If then/else branch, Scan/Loop body), captured recursively so
/// the translator can realize the control flow by translating the body inline. `input_names` /
/// `output_names` are the body graph's FORMAL inputs/outputs (positional). `nodes` are the body's
/// nodes in topological order, whose input TensorRefs already resolve against the body scope with a
/// fall-through to the enclosing scope (implicit inputs). Faithful port of the C++ `SubgraphDesc`.
#[derive(Clone)]
pub struct SubgraphDesc {
    /// Local declarations, including unused/direct-return initializers. These
    /// shadow enclosing names independently of which node operands mention them.
    pub local_initializer_names: Vec<String>,
    pub attr_name: String,
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
    pub nodes: Vec<NodeDesc>,
}

/// One ONNX node with just the metadata the MLX translator needs.
#[derive(Clone)]
pub struct NodeDesc {
    pub node_id: usize,
    pub name: String,
    pub op_type: String,
    pub domain: String,
    pub since_version: i32,
    pub compile_shape_safety: crate::registry::CompileShapeSafety,
    pub ints: HashMap<String, i64>,
    pub floats: HashMap<String, f32>,
    pub int_arrays: HashMap<String, Vec<i64>>,
    pub float_arrays: HashMap<String, Vec<f32>>,
    pub strings: HashMap<String, String>,
    pub string_arrays: HashMap<String, Vec<String>>,
    /// TENSOR-valued attributes (Constant/ConstantOfShape `value`), keyed by attribute name.
    #[allow(dead_code)] // Consumed by upcoming Constant/ConstantOfShape handler waves.
    pub tensors: HashMap<String, ConstTensor>,
    pub inputs: Vec<TensorRef>,
    pub outputs: Vec<OutRef>,
    /// Body subgraphs for a control-flow node (If/Scan/Loop). Empty for every ordinary op.
    pub subgraphs: Vec<SubgraphDesc>,
    /// Process-local dispatch only. Rebind after rewriting a descriptor.
    pub(crate) binding: Option<crate::registry::Binding>,
    /// Recognized DQ operands for a private quantized kernel, never a public ONNX op.
    pub(crate) qdq: Option<Box<crate::ops::qdq::QuantizedMatMul>>,
    /// Diagnostic provenance only. A pre-lowered call did not run discovery.
    #[cfg(feature = "fusion-ablation")]
    pub(crate) lookup_rewrite: bool,
    pub(crate) packed_weight: Option<Box<crate::ops::packed::FusedWeight>>,
    /// Static output column width for `GatedDeltaNet` output 2 (`[B, cols]`), if known.
    pub gdn_updates_cols: Option<i64>,
}

pub(crate) fn schedule_uses(nodes: &[NodeDesc], names: &mut HashSet<String>) {
    for node in nodes {
        node.visit_runtime_dependencies(&mut |input| {
            names.insert(input.name.clone());
        });
    }
    nested_captures(nodes, names);
}

/// Lexical captures are readers even if their only use is in a private
/// descriptor. Local definitions shadow outer names throughout a body.
pub(crate) fn nested_captures(nodes: &[NodeDesc], names: &mut HashSet<String>) {
    for node in nodes {
        for body in &node.subgraphs {
            // Only lexical captures escape a body scope. Local formals,
            // produced values and initializers can shadow outer names, even
            // inside private descriptors or a deeper nested body.
            let mut captures: HashSet<_> = body.output_names.iter().cloned().collect();
            schedule_uses(&body.nodes, &mut captures);
            for name in body.input_names.iter().chain(&body.local_initializer_names) {
                captures.remove(name);
            }
            for inner in &body.nodes {
                for output in &inner.outputs {
                    captures.remove(&output.name);
                }
                inner.visit_runtime_dependencies(&mut |input| {
                    if input.source == Src::Initializer {
                        captures.remove(&input.name);
                    }
                });
            }
            names.extend(captures);
        }
    }
}

impl NodeDesc {
    /// Values actually consumed at runtime, including private fusion metadata.
    /// Certified grouped packed kernels cannot fall back to decoded weights.
    /// Other products retain ordinary inputs because their dense fallback is legal.
    pub(crate) fn visit_runtime_dependencies<'a>(&'a self, visit: &mut dyn FnMut(&'a TensorRef)) {
        for (index, input) in self.inputs.iter().enumerate() {
            if self.packed_weight.is_some() && self.op_type == "GroupedMatMul" && index == 1 {
                continue;
            }
            if input.source != Src::Absent {
                visit(input);
            }
        }
        self.visit_private_dependencies(visit);
    }

    pub(crate) fn visit_private_dependencies<'a>(&'a self, visit: &mut dyn FnMut(&'a TensorRef)) {
        if let Some(pattern) = &self.packed_weight {
            pattern.visit_dependencies(visit);
        }
        if let Some(pattern) = &self.qdq {
            pattern.visit_dependencies(visit);
        }
    }

    /// The mutable counterpart is used only while constructing an independent
    /// capture template: every external physical ref is parameterized together.
    pub(crate) fn visit_runtime_dependencies_mut(&mut self, visit: &mut dyn FnMut(&mut TensorRef)) {
        let strict_packed = self.packed_weight.is_some() && self.op_type == "GroupedMatMul";
        for (index, input) in self.inputs.iter_mut().enumerate() {
            if strict_packed && index == 1 {
                continue;
            }
            if input.source != Src::Absent {
                visit(input);
            }
        }
        if let Some(pattern) = &mut self.packed_weight {
            pattern.visit_dependencies_mut(visit);
        }
        if let Some(pattern) = &mut self.qdq {
            pattern.visit_dependencies_mut(visit);
        }
    }

    pub fn new(
        op_type: String,
        domain: String,
        since_version: i32,
        compile_shape_safety: crate::registry::CompileShapeSafety,
    ) -> Self {
        NodeDesc {
            node_id: 0,
            name: String::new(),
            op_type,
            domain,
            since_version,
            compile_shape_safety,
            ints: HashMap::new(),
            floats: HashMap::new(),
            int_arrays: HashMap::new(),
            float_arrays: HashMap::new(),
            strings: HashMap::new(),
            string_arrays: HashMap::new(),
            tensors: HashMap::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            subgraphs: Vec::new(),
            qdq: None,
            #[cfg(feature = "fusion-ablation")]
            lookup_rewrite: false,
            packed_weight: None,
            binding: None,
            gdn_updates_cols: None,
        }
    }
}

/// A per-token dynamic subgraph input (non-constant `CtxInput`) fed as a compiled-closure argument.
#[derive(Clone)]
pub struct DynInput {
    pub name: String,
    pub ctx_index: usize,
}

/// A distinct RoPE cos/sin cache whose per-step row is pre-sliced OUTSIDE the compiled graph and fed
/// as a synthetic closure input (so the compiled graph never slices a cache at a runtime position —
/// which shapeless `mlx_compile` cannot shape-infer). `key` is the placeholder env key.
#[derive(Clone)]
pub struct SynthRope {
    pub key: String,
    pub cache_name: String,
}

/// Placeholder env key for the pre-sliced cos/sin row of the cache named `cache_name`.
pub fn rope_row_key(cache_name: &str) -> String {
    format!("__rope_row__{cache_name}")
}

/// Placeholder env key for the shared-buffer `valid_past` scalar. In the compiled shared-buffer
/// contract the number of valid past keys (`total_sequence_length - S`) is DATA that advances every
/// step, so it is fed as a live `[1]` int32 closure input (appended after the synth RoPE rows)
/// instead of being resolved from the in-graph `total_sequence_length` — which shapeless compile
/// would freeze at trace time. The GQA op reads it to drive the in-place write offset + causal mask.
pub const GQA_VALID_PAST_KEY: &str = "__gqa_valid_past";

/// Opaque payload handed to the `mlx_closure` trace thunk. Holds the raw pointers the thunk needs to
/// (re)build a `TranslationContext` over the plan for the ONE-TIME shapeless trace: the plan itself
/// (nodes + constant cache), the live ORT api/kernel-context (for constant host reads during the
/// trace), and the mlx stream. `kctx` is refreshed before every apply (only read during the trace).
///
/// It lives in a stable `Box` on the plan (`CompiledSubgraph::payload`) so its address — captured by
/// the base closure at build time — stays valid for the plan's lifetime.
pub struct TracePayload {
    pub resources: *const crate::resources::OperationResources,
    pub plan: *mut Plan,
    pub ort_api: *const ort::OrtApi,
    pub kctx: *mut ort::OrtKernelContext,
    pub stream: mlxsys::mlx_stream,
    /// Session-scoped shadow pipeline borrowed for the duration of one `Compute` callback.
    pub shadow: *const crate::shadow::ShadowPipeline,
    /// Which `CompiledSubgraph` slot on the plan this closure is tracing (so the unified core writes
    /// its discovered schema / transient handles back to the right slot).
    pub slot: Slot,
}

/// Selects one of the plan's `CompiledSubgraph` slots. Each slot carries a distinct [`CompiledConfig`]
/// and its own compiled closure + schema, but shares the ONE core in [`crate::compiled`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Slot {
    /// Decode (`plan.compiled`): shapeless, all decode features.
    Decode,
    /// Prefill (`plan.prefill`): shape-keyed, all decode features (Phase 2).
    Prefill,
    /// General static-shape subgraph (`plan.general`): shape-keyed, no attention.
    General,
}

impl Slot {
    #[inline]
    pub fn get(self, plan: &Plan) -> &CompiledSubgraph {
        match self {
            Slot::Decode => &plan.compiled,
            Slot::Prefill => &plan.prefill,
            Slot::General => &plan.general,
        }
    }
    #[inline]
    pub fn get_mut(self, plan: &mut Plan) -> &mut CompiledSubgraph {
        match self {
            Slot::Decode => &mut plan.compiled,
            Slot::Prefill => &mut plan.prefill,
            Slot::General => &mut plan.general,
        }
    }
}

/// How `mlx_compile` keys the fused closure — the single knob that used to distinguish the two
/// historical fast-path modules.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ShapeMode {
    /// Compile SHAPELESS: a growing/changing input shape never retraces (decode's growing KV length,
    /// which would otherwise recompile every token). One closure serves every step.
    Shapeless,
    /// Compile SHAPE-KEYED: `mlx_compile` keys on the input shapes/dtypes and transparently retraces
    /// (re-invokes the thunk) when they change, so a different shape recompiles rather than
    /// miscomputes (general static-shape subgraphs; prefill's varying query length).
    ShapeKeyed,
}

/// Static configuration selecting how a [`CompiledSubgraph`] traces, compiles, and applies. The two
/// historical fast paths — and the new prefill path — are now expressed as configurations of this
/// ONE core (the point of the unification: one place to trace → compile → cache → apply, with the
/// decode specialisations as composable opt-in features rather than a separate module):
///   * decode  = `{ Shapeless,  kv_alias, rope_as_data, delta_copyout }`
///   * general = `{ ShapeKeyed, contiguous_outputs }`
///   * prefill = `{ ShapeKeyed, kv_alias, rope_as_data, delta_copyout }` (Phase 2)
#[derive(Clone, Copy)]
pub struct CompiledConfig {
    /// Shapeless vs shape-keyed `mlx_compile` (see [`ShapeMode`]).
    pub shape_mode: ShapeMode,
    /// Support a fixed-capacity SHARED KV buffer (`present` aliased onto `past` at a runtime-owned max
    /// length): GQA writes the new K/V in place at a data-driven valid-past offset and masks the
    /// buffer tail, instead of the growing past/present concat. Detected per session at build time.
    pub kv_alias: bool,
    /// Feed the RoPE cos/sin rows (pre-sliced OUTSIDE the graph) and the `valid_past` offset as DATA
    /// closure inputs, and trace RoPE in its slice-free `[hd,hd]` matmul form (`rope_dynamic`), so the
    /// per-step position never bakes into the graph. Requires the decoder GQA shape (RoPE == head_dim).
    pub rope_as_data: bool,
    /// Copy back only the `S` new KV rows of a shared-buffer `present` (O(new-tokens) delta copy-out)
    /// rather than the whole `[B,kv,cap,hd]` buffer.
    pub delta_copyout: bool,
    /// Materialise each boundary output to row-major contiguous in the trace (so a general
    /// static-shape copy-out is a straight typed memcpy). The RoPE/KV paths leave it unset (they mirror
    /// the decode trace exactly).
    pub contiguous_outputs: bool,
}

impl CompiledConfig {
    /// Decode: shapeless (growing KV never retraces) with all decode specialisations on.
    pub const fn decode() -> Self {
        CompiledConfig {
            shape_mode: ShapeMode::Shapeless,
            kv_alias: true,
            rope_as_data: true,
            delta_copyout: true,
            contiguous_outputs: false,
        }
    }
    /// General static-shape subgraph: shape-keyed, no attention/KV specialisation, contiguous outputs.
    pub const fn general() -> Self {
        CompiledConfig {
            shape_mode: ShapeMode::ShapeKeyed,
            kv_alias: false,
            rope_as_data: false,
            delta_copyout: false,
            contiguous_outputs: true,
        }
    }
    /// Prefill (Phase 2): the SAME decoder subgraph as decode with EVERY decode specialisation
    /// (`kv_alias` / `rope_as_data` / `delta_copyout`), but a variable query length S>1. The causal
    /// mask's query-position `arange(0, S)` extent and the KV write width are read as Rust ints during
    /// the trace, so `S` bakes into the graph as a constant — a single shapeless closure traced at one
    /// S would miscompute at another. Shape-keyed compilation retraces per distinct S (re-baking it
    /// correctly) while replaying the fused closure for repeated prompt lengths.
    pub const fn prefill() -> Self {
        CompiledConfig {
            shape_mode: ShapeMode::ShapeKeyed,
            kv_alias: true,
            rope_as_data: true,
            delta_copyout: true,
            contiguous_outputs: false,
        }
    }
}

/// Kind of SSM output eligible for direct GPU writeback into an ORT output tensor.
#[derive(Clone, Copy)]
pub enum DirectOutputKind {
    /// `GatedDeltaNet` output 1 (`present_recurrent`, FP32 `[B, H, V, K]`).
    GdnState,
    /// `GatedDeltaNet` output 2 (`recurrent_capsule`, FP32 `[B, cols]`).
    GdnUpdates { cols: i64 },
    /// `VarlenCausalConvWithState` output 1 (`present_conv`, FP16 `[B, C, L]`).
    ConvState,
    /// `VarlenCausalConvWithState` output 2 (`conv_value`, FP16 `[B, cap, C]`).
    ConvUpdates { cap: i32 },
}

/// Metadata for a packed SSM output eligible for direct GPU writeback
/// into the ORT output tensor (eliminating the host copy-out round-trip).
#[derive(Clone)]
pub struct DirectGdnOutput {
    /// Synthetic `TranslationContext::env` key seeding the wrapped output destination buffer.
    pub key: String,
    /// Output shape/dtype rule and decode-width eligibility.
    pub kind: DirectOutputKind,
    /// ORT ctx input index of the corresponding past state input (`past_recurrent` or `past_conv`).
    pub state_ctx_index: usize,
    /// Optional ORT ctx input index of `cu_seqlens` (cumulative sequence lengths `[B+1] int32`).
    pub offsets_ctx_index: Option<usize>,
    /// External boundary output descriptor for the direct-written output.
    pub output: OutRef,
}

/// Synthetic `TranslationContext::env` key for a direct-write `GatedDeltaNet` state destination.
pub(crate) fn direct_gdn_dst_key(output_name: &str) -> String {
    format!("__mlx_direct_gdn_dst_{output_name}")
}

/// Unified compiled fast-path state: ONE parameterised core (`config`) plus the trace/compile/cache
/// machinery that every mode shares. What used to be the decode-only `CompiledDecode` and the
/// static-shape `GeneralCompiled` structs are now just two [`CompiledConfig`]s of this type (plus the
/// Phase 2 prefill config). The RoPE/KV fields below are only populated when the matching feature
/// flag is set; they stay empty/default for a plain general subgraph. Any doubt at build or apply
/// time flips `valid` off and the caller falls back to the always-correct eager translator.
pub struct CompiledSubgraph {
    /// Static mode + opt-in features (see [`CompiledConfig`]).
    pub config: CompiledConfig,
    /// Kill-switch off and no route-specific compile barrier.
    pub enabled: bool,
    /// Have we tried to build the compiled closure yet? (one-shot; failure => eager forever).
    pub attempted: bool,
    /// Is `closure` usable?
    pub valid: bool,
    /// True if any traced specialization of this closure emitted the fast Metal TopK kernel.
    pub used_fast_topk: bool,
    /// Host decisions baked into the current general trace: control flow and boundary shape values.
    /// MLX's native shape-keyed cache does not observe changes to their data.
    pub host_specialization_key: Option<String>,
    /// Whether this general plan contains static control flow and therefore needs a host-decision
    /// specialization key. False for ordinary graphs, avoiding a full node walk on every call.
    pub control_flow_specialization_enabled: bool,
    /// Boundary parameters read by Reshape/Expand/Slice, checked on EVERY general apply.
    pub boundary_shape_inputs: Vec<usize>,
    /// Stable synthetic shape token per host-value specialization. The token is appended as an
    /// unused closure input so MLX's native shape-keyed cache retains every visited branch/trip
    /// combination and can replay it when execution returns to that decision.
    pub host_specializations: HashMap<String, i32>,
    /// The compiled closure.
    pub closure: Option<crate::mlx::Closure>,
    /// Ordered, de-duplicated dynamic ctx inputs = closure inputs `[0..n)`.
    pub dyn_inputs: Vec<DynInput>,
    /// Direct-write `GatedDeltaNet` recurrent state outputs appended after `dyn_inputs` on
    /// `Slot::General` closures.
    pub direct_gdn_outputs: Vec<DirectGdnOutput>,
    /// External boundary outputs, in closure append order.
    pub ext_outputs: Vec<OutRef>,
    /// Extra partial outputs checked for workspace size before compiled evaluation.
    pub workspace_guards: usize,
    /// Stable payload for the trace thunk (self-referential to the enclosing plan).
    pub payload: Option<Box<TracePayload>>,
    // ---- rope_as_data / kv_alias state (empty/default when those features are off) ----
    /// Pre-sliced RoPE cos/sin row inputs, appended AFTER `dyn_inputs` (`rope_as_data`).
    pub synth_ropes: Vec<SynthRope>,
    /// Ctx input to read the RoPE start (past KV length) from, and its sequence axis (`rope_as_data`).
    pub rope_past_ctx_index: i32,
    pub rope_past_axis: i32,
    /// This session drives a fixed-capacity SHARED KV buffer (detected once at build time; `kv_alias`).
    pub shared_kv: bool,
    /// Ctx index of `attention_mask` — its width gives the valid-keys count used to derive the RoPE
    /// start (valid_past) at apply time in shared-buffer mode. `-1` when not shared / not found.
    pub mask_ctx_index: i32,
    /// Ctx index of GQA `total_sequence_length`; preferred over the mask width when available.
    pub total_seq_ctx_index: i32,
    /// GQA `present` KV outputs (shared-buffer mode) as `(present_output_name, past_input_ctx_index)`;
    /// their copy-out is a delta write of only the `S` new rows (`delta_copyout`).
    pub kv_present_names: Vec<(String, usize)>,
    /// Evaluated dense cross-attention K/V snapshots. Verify each live input before reuse.
    /// Keyed by ORT KernelContext input index; cleared when a new self-attention sequence starts.
    pub(crate) stable_cross_inputs: HashMap<usize, crate::compiled::CrossInput>,
}

impl CompiledSubgraph {
    pub fn new(config: CompiledConfig) -> Self {
        CompiledSubgraph {
            config,
            enabled: false,
            attempted: false,
            valid: false,
            used_fast_topk: false,
            host_specialization_key: None,
            control_flow_specialization_enabled: false,
            boundary_shape_inputs: Vec::new(),
            host_specializations: HashMap::new(),
            closure: None,
            dyn_inputs: Vec::new(),
            direct_gdn_outputs: Vec::new(),
            ext_outputs: Vec::new(),
            workspace_guards: 0,
            payload: None,
            synth_ropes: Vec::new(),
            rope_past_ctx_index: -1,
            rope_past_axis: 2,
            shared_kv: false,
            mask_ctx_index: -1,
            total_seq_ctx_index: -1,
            kv_present_names: Vec::new(),
            stable_cross_inputs: HashMap::new(),
        }
    }
}

/// Persistent per-subgraph MLX state: the topo-ordered nodes plus the persistent cache of
/// wrapped/repacked constant arrays (keyed by name, reused across runs — freed with the plan).
pub struct Plan {
    pub(crate) row_write: Option<Box<crate::host_alias::RowWrite>>,
    pub(crate) immutable_inputs: crate::resources::ImmutableInputCache,
    /// One immutable mathematical fact per binding. Declared before `nodes`
    /// so keys are dropped before the nodes' retained owned payloads.
    pub(crate) binary_scale_facts: HashMap<BinaryScaleBindingKey, bool>,
    pub nodes: Vec<NodeDesc>,
    pub cache: HashMap<String, Array>,
    /// Keeps shared immutable storage alive while per-plan handles may be used or traced.
    pub(crate) shared_initializers:
        Vec<std::sync::Arc<crate::shared_initializers::SharedInitializer>>,
    pub native_attention_decode: bool,
    pub dedicated_decode_stream: bool,
    /// This subgraph carries float64 tensors or computes float64 statistics and must run on an MLX
    /// CPU stream. GetCapability isolates CPU-required nodes from ordinary GPU work.
    pub requires_cpu_stream: bool,
    pub stable_cross_cache_enabled: bool,
    /// Boundary K/V inputs used directly by cross-attention MHA nodes.
    pub stable_cross_ctx_indices: Vec<usize>,
    /// Shared-buffer GQA past/present caches are touched by GQA alone, so attention may read and
    /// rebuild only their valid prefix instead of the whole fixed-capacity buffer.
    pub narrow_shared_kv: bool,
    /// True when any node in this plan (including nested subgraphs) is `PagedAttention`.
    /// Paged KV cache buffers stay zero-copy outside async `ShadowPipeline` batches so large
    /// unregistered caches are neither copied nor exposed to batch quarantine, while freshly
    /// evaluated attention outputs can still be published to `ShadowPipeline` after `mlx::eval`.
    pub has_paged_attention: bool,
    /// True when any node in this plan (including nested subgraphs) is `GatedDeltaNet`.
    /// Recurrent state buffers stay zero-copy outside async `ShadowPipeline` batches (persistent
    /// two-slot VM wraps + direct GPU state writeback), while non-direct outputs are published to
    /// `ShadowPipeline` after synchronous `mlx::eval`.
    pub has_gated_delta_net: bool,
    /// Ctx indices of the GQA past K/V inputs covered by `narrow_shared_kv`.
    pub narrow_kv_inputs: Vec<usize>,
    /// Size bucket of the last valid-prefix decode transients (see `compiled::apply`).
    pub narrow_kv_bucket: usize,
    /// Persistent whole-buffer wraps of the `narrow_kv_inputs` and multi-slot synchronous inputs.
    pub input_wraps: crate::input_wrap::InputWraps,
    /// Persistent two-slot wraps of direct-written `GatedDeltaNet` recurrent state output buffers.
    pub output_wraps: crate::input_wrap::InputWraps,
    /// Compiled-decode fast-path state (shapeless + decode features; see [`CompiledConfig::decode`]).
    pub compiled: CompiledSubgraph,
    /// Compiled-prefill fast-path state (shape-keyed + decode features; see [`CompiledConfig::prefill`]).
    pub prefill: CompiledSubgraph,
    /// General static-shape compiled fast-path state (see [`CompiledConfig::general`]).
    pub general: CompiledSubgraph,
    /// Cold internal array schedule; never an ORT boundary or a second executor.
    #[cfg(feature = "fusion-ablation")]
    pub(crate) proof: Option<Box<crate::fusion::ExecutionProof>>,
    pub(crate) regional: Option<crate::regional::Schedule>,
    /// Set if the custom Metal TopK kernel fails at evaluation time so recovery rebuilds with argsort.
    pub fast_topk_disabled: bool,
    /// Ctx output indices that map directly to root ONNX graph outputs (copied before Compute returns).
    pub(crate) graph_output_ctx_indices: HashSet<usize>,
    /// Downstream fused-cluster consumer count per ctx output index (for shadow lifetime tracking).
    pub(crate) output_consumer_counts: HashMap<usize, usize>,
    /// Ctx input indices produced by another compiled MLX cluster (including metadata-only inputs).
    pub(crate) shadow_consumer_input_indices: Vec<usize>,
    /// Precomputed operand occurrence counts for GPU in-place KV scatter checks (persists even
    /// while `execute()` temporarily takes `self.plan.nodes`).
    pub(crate) scatter_stats: ScatterPlanStats,
    /// Precomputed top-level value-preserving reshape outputs (`output_name -> boundary CtxInput`),
    /// kept available even while `execute()` temporarily takes `self.plan.nodes`.
    pub(crate) reshaped_boundary_inputs: HashMap<String, TensorRef>,
}

#[derive(Default)]
pub(crate) struct ScatterPlanStats {
    pub(super) input_name_uses: HashMap<String, usize>,
    pub(super) ctx_input_uses: HashMap<usize, usize>,
    pub(super) ext_output_ctx_uses: HashMap<usize, usize>,
    pub(super) ctx_input_indices: Vec<usize>,
    pub(super) has_paged_attention: bool,
    pub(super) has_gated_delta_net: bool,
}

impl ScatterPlanStats {
    pub(super) fn from_nodes(nodes: &[NodeDesc]) -> Self {
        fn collect(nodes: &[NodeDesc], stats: &mut ScatterPlanStats, ctx_set: &mut HashSet<usize>) {
            for node in nodes {
                if node.op_type == "PagedAttention" {
                    stats.has_paged_attention = true;
                }
                if node.op_type == "GatedDeltaNet" {
                    stats.has_gated_delta_net = true;
                }
                for input in &node.inputs {
                    if input.source == Src::Absent {
                        continue;
                    }
                    if !input.name.is_empty() {
                        *stats.input_name_uses.entry(input.name.clone()).or_insert(0) += 1;
                    }
                    if input.source == Src::CtxInput {
                        *stats.ctx_input_uses.entry(input.ctx_index).or_insert(0) += 1;
                        ctx_set.insert(input.ctx_index);
                    }
                }
                let mut visit_dep = |dep: &TensorRef| {
                    if dep.source == Src::Absent {
                        return;
                    }
                    if !dep.name.is_empty() {
                        *stats.input_name_uses.entry(dep.name.clone()).or_insert(0) += 1;
                    }
                    if dep.source == Src::CtxInput {
                        *stats.ctx_input_uses.entry(dep.ctx_index).or_insert(0) += 1;
                        ctx_set.insert(dep.ctx_index);
                    }
                };
                if let Some(pattern) = &node.packed_weight {
                    pattern.visit_dependencies(&mut visit_dep);
                }
                if let Some(pattern) = &node.qdq {
                    pattern.visit_dependencies(&mut visit_dep);
                }
                for output in &node.outputs {
                    if output.external {
                        *stats
                            .ext_output_ctx_uses
                            .entry(output.ctx_index)
                            .or_insert(0) += 1;
                    }
                }
                for sub in &node.subgraphs {
                    for out_name in &sub.output_names {
                        if !out_name.is_empty() {
                            *stats.input_name_uses.entry(out_name.clone()).or_insert(0) += 1;
                        }
                    }
                    collect(&sub.nodes, stats, ctx_set);
                }
            }
        }
        let mut stats = Self::default();
        let mut ctx_set = HashSet::new();
        collect(nodes, &mut stats, &mut ctx_set);
        let mut ctx_input_indices: Vec<usize> = ctx_set.into_iter().collect();
        ctx_input_indices.sort_unstable();
        stats.ctx_input_indices = ctx_input_indices;
        stats
    }

    /// True iff `out` is a unique external boundary output with no internal consumers in the
    /// partition (including nested subgraphs), making it safe to replace its in-graph array with a
    /// 1-byte sentinel when a direct Metal kernel writes the real tensor straight into ORT memory.
    pub(crate) fn can_direct_write_output(&self, out: &OutRef) -> bool {
        out.external
            && !out.name.is_empty()
            && self.input_name_uses.get(&out.name).copied().unwrap_or(0) == 0
            && self
                .ext_output_ctx_uses
                .get(&out.ctx_index)
                .copied()
                .unwrap_or(0)
                == 1
    }
}

impl Plan {
    /// Whether ctx input `index` is a GQA past K/V cache fed as a valid-prefix view.
    pub(crate) fn narrow_kv_past(&self, index: usize) -> bool {
        self.narrow_kv_inputs.contains(&index)
    }

    /// True when this plan executes synchronously with zero-copy persistent VM wraps for large
    /// page-aligned host buffers (KV caches and recurrent states) and publishes MLX-owned outputs
    /// to `ShadowPipeline` only after synchronous `mlx::eval`.
    pub(crate) fn uses_synchronous_zero_copy_inputs(&self) -> bool {
        self.has_paged_attention || self.has_gated_delta_net
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        crate::trace::forget_partition(&self.nodes);
    }
}

/// Whether shared-buffer GQA may operate on the valid prefix of its fixed-capacity K/V cache.
/// Requires every non-sliding GQA past cache to be a boundary input read only as that GQA's
/// past K/V, every present K/V to be consumed only outside the partition, no control flow, and
/// host (non-device) tensors, so no other consumer can observe the narrower prefix.
pub(super) fn narrow_shared_kv_inputs(nodes: &[NodeDesc]) -> Vec<usize> {
    if crate::device::enabled()
        || std::env::var_os("ONNXRUNTIME_EP_MLX_NO_KV_PREFIX").is_some_and(|v| v != "0")
        || nodes.iter().any(|n| !n.subgraphs.is_empty())
    {
        return Vec::new();
    }
    let sliding = |n: &NodeDesc| n.ints.get("sliding_window_cache").copied().unwrap_or(0) != 0;
    let mut past = Vec::new();
    let mut present = HashSet::new();
    let mut narrowed = HashSet::new();
    for (index, node) in nodes.iter().enumerate() {
        if node.op_type != "GroupQueryAttention" || sliding(node) || node.inputs.len() < 5 {
            continue;
        }
        if node.inputs[3].source != Src::CtxInput {
            if node.inputs[4].source == Src::CtxInput {
                return Vec::new();
            }
            continue;
        }
        if !crate::ops::attention::gqa_kv_prefix_supported(node)
            || node.inputs[4].source != Src::CtxInput
        {
            return Vec::new();
        }
        past.extend([node.inputs[3].ctx_index, node.inputs[4].ctx_index]);
        present.extend(node.outputs.iter().skip(1).map(|o| o.name.as_str()));
        narrowed.insert(index);
    }
    let exclusive = nodes.iter().enumerate().all(|(index, node)| {
        let gqa = narrowed.contains(&index);
        node.inputs.iter().enumerate().all(|(i, input)| {
            !present.contains(input.name.as_str())
                && ((gqa && (i == 3 || i == 4))
                    || input.source != Src::CtxInput
                    || !past.contains(&input.ctx_index))
        })
    });
    if exclusive { past } else { Vec::new() }
}

pub(crate) fn is_separate_qkv_attention_op(domain: &str, op_type: &str) -> bool {
    op_type == "MultiHeadAttention" || (domain.is_empty() && op_type == "Attention")
}

pub(crate) fn is_separate_qkv_attention(node: &NodeDesc) -> bool {
    is_separate_qkv_attention_op(&node.domain, &node.op_type)
}

pub(crate) fn attention_past_key(node: &NodeDesc) -> Option<&TensorRef> {
    let index = if node.op_type == "MultiHeadAttention" {
        6
    } else if node.domain.is_empty() && node.op_type == "Attention" {
        4
    } else {
        return None;
    };
    node.inputs.get(index)
}

pub(crate) fn attention_cross_kv(node: &NodeDesc) -> Option<(&TensorRef, &TensorRef)> {
    if !is_separate_qkv_attention(node) {
        return None;
    }
    let [key, value] = node.inputs.get(1..3)? else {
        return None;
    };
    (key.source == Src::CtxInput && value.source == Src::CtxInput).then_some((key, value))
}

impl Plan {
    /// Cold declaration for this compiled plan. Reconstructible layout/weight
    /// caches do not change semantics; unaudited value-sensitive cross-Run modes do.
    pub(crate) fn semantic_state(&self) -> (crate::registry::SemanticState, String) {
        use crate::registry::SemanticState;
        if self.native_attention_decode
            || self.narrow_shared_kv
            || !self.narrow_kv_inputs.is_empty()
            || (self.stable_cross_cache_enabled && !self.stable_cross_ctx_indices.is_empty())
            || !self.compiled.stable_cross_inputs.is_empty()
            || !self.prefill.stable_cross_inputs.is_empty()
            || !self.general.stable_cross_inputs.is_empty()
            || [&self.compiled, &self.prefill, &self.general]
                .into_iter()
                .any(|compiled| {
                    compiled.shared_kv
                        || !compiled.kv_present_names.is_empty()
                        || !compiled.synth_ropes.is_empty()
                })
        {
            return (SemanticState::Unknown, "MLX plan uses unaudited cross-Run attention/KV value caches; select a replay contract that owns their semantic state".into());
        }
        fn walk_nodes(nodes: &[NodeDesc]) -> Option<String> {
            for node in nodes {
                // Walk children even when the parent is conservatively Unknown,
                // so a nested RNG never disappears behind a pure outer graph.
                for body in &node.subgraphs {
                    if let Some(cause) = walk_nodes(&body.nodes) {
                        return Some(cause);
                    }
                }
                if crate::registry::semantic_state(node) != SemanticState::Stateless {
                    return Some(format!(
                        "MLX lowering {}::{} at opset {} has no stateless semantic audit; keep an explicit semantic-state owner or reject replay",
                        node.domain, node.op_type, node.since_version
                    ));
                }
            }
            None
        }
        match walk_nodes(&self.nodes) {
            Some(cause) => (SemanticState::Unknown, cause),
            None => (SemanticState::Stateless, String::new()),
        }
    }

    pub fn new(nodes: Vec<NodeDesc>) -> Self {
        let dynamic_ranges: Vec<&NodeDesc> = nodes
            .iter()
            .filter(|node| {
                node.op_type == "Range" && node.inputs.iter().any(|input| !input.constant)
            })
            .collect();
        let dynamic_tiles: Vec<&NodeDesc> = nodes
            .iter()
            .filter(|node| {
                node.op_type == "Tile" && node.inputs.get(1).is_some_and(|input| !input.constant)
            })
            .collect();
        let position_graph = match (dynamic_ranges.as_slice(), dynamic_tiles.as_slice()) {
            ([range], [tile]) => {
                let producer = |name: &str| {
                    nodes
                        .iter()
                        .find(|node| node.outputs.iter().any(|output| output.name == name))
                };
                let limit_is_start_plus_len = producer(&range.inputs[1].name).is_some_and(|add| {
                    add.op_type == "Add"
                        && add
                            .inputs
                            .iter()
                            .any(|input| input.name == range.inputs[0].name)
                });
                let tile_uses_range = producer(&tile.inputs[0].name).is_some_and(|expand| {
                    expand.op_type == "Expand"
                        && expand.inputs.first().is_some_and(|input| {
                            producer(&input.name).is_some_and(|unsqueeze| {
                                unsqueeze.op_type == "Unsqueeze"
                                    && unsqueeze
                                        .inputs
                                        .first()
                                        .is_some_and(|input| input.name == range.outputs[0].name)
                            })
                        })
                });
                let repeats_are_built =
                    producer(&tile.inputs[1].name).is_some_and(|concat| concat.op_type == "Concat");
                range.inputs[2].constant
                    && limit_is_start_plus_len
                    && tile_uses_range
                    && repeats_are_built
            }
            _ => false,
        };
        let optimized_position_graph = match (dynamic_ranges.as_slice(), dynamic_tiles.as_slice()) {
            ([range], [tile]) => {
                let producer = |name: &str| {
                    nodes
                        .iter()
                        .find(|node| node.outputs.iter().any(|output| output.name == name))
                };
                let limit_is_start_plus_len = producer(&range.inputs[1].name).is_some_and(|add| {
                    add.op_type == "Add"
                        && add
                            .inputs
                            .iter()
                            .any(|input| input.name == range.inputs[0].name)
                });
                let tile_uses_range = producer(&tile.inputs[0].name).is_some_and(|unsqueeze| {
                    unsqueeze.op_type == "Unsqueeze"
                        && unsqueeze
                            .inputs
                            .first()
                            .is_some_and(|input| input.name == range.outputs[0].name)
                });
                let repeats_are_built =
                    producer(&tile.inputs[1].name).is_some_and(|concat| concat.op_type == "Concat");
                limit_is_start_plus_len && tile_uses_range && repeats_are_built
            }
            _ => false,
        };
        let has_separate_qkv_attention = nodes.iter().any(is_separate_qkv_attention);
        let native_attention_decode = position_graph
            && nodes.len() > 32
            && has_separate_qkv_attention
            && nodes.iter().any(|node| {
                node.op_type == "MatMulNBits" && node.ints.get("bits").copied().unwrap_or(4) == 8
            });
        let dedicated_decode_stream = (native_attention_decode || optimized_position_graph)
            && nodes.len() > 32
            && has_separate_qkv_attention
            && nodes.iter().any(|node| {
                node.op_type == "MatMulNBits" && node.ints.get("bits").copied().unwrap_or(4) == 8
            });
        let mut stable_cross_ctx_indices = Vec::new();
        for (key, value) in nodes.iter().filter_map(attention_cross_kv) {
            for input in [key, value] {
                if !stable_cross_ctx_indices.contains(&input.ctx_index) {
                    stable_cross_ctx_indices.push(input.ctx_index);
                }
            }
        }
        let has_self_past_reset = nodes.iter().any(|node| {
            attention_past_key(node).is_some_and(|input| input.source == Src::CtxInput)
        });
        if !has_self_past_reset {
            stable_cross_ctx_indices.clear();
        }
        let stable_cross_cache_enabled =
            !std::env::var_os("ONNXRUNTIME_EP_MLX_NO_STABLE_CROSS_CACHE")
                .map(|value| value != "0" && !value.is_empty())
                .unwrap_or(false);
        // Best-effort fp64 detection from descriptors (outputs, initializers, and stash precision).
        // `build_plan` ORs in the authoritative claim-time answer, which also sees
        // input dtypes; this covers the plans built directly in tests and control-flow bodies.
        let requires_cpu_stream = nodes.iter().any(|node| {
            crate::registry::uses_float64_statistics(
                &node.domain,
                &node.op_type,
                node.ints.get("stash_type").copied().unwrap_or(1),
            ) || node
                .outputs
                .iter()
                .any(|o| crate::registry::is_float64(o.otype))
                || node.inputs.iter().any(|i| {
                    i.init
                        .as_ref()
                        .is_some_and(|init| crate::registry::is_float64(init.dtype))
                })
        });
        let narrow_kv_inputs = narrow_shared_kv_inputs(&nodes);
        let scatter_stats = ScatterPlanStats::from_nodes(&nodes);
        let has_paged_attention = scatter_stats.has_paged_attention;
        let has_gated_delta_net = scatter_stats.has_gated_delta_net;
        let mut reshaped_boundary_inputs = HashMap::new();
        for node in &nodes {
            if matches!(node.domain.as_str(), "" | "ai.onnx")
                && matches!(
                    node.op_type.as_str(),
                    "Reshape" | "Squeeze" | "Unsqueeze" | "Flatten" | "Identity"
                )
                && let Some(input) = node.inputs.first().filter(|i| i.source == Src::CtxInput)
            {
                for out in &node.outputs {
                    if !out.name.is_empty() {
                        reshaped_boundary_inputs.insert(out.name.clone(), input.clone());
                    }
                }
            }
        }
        Plan {
            nodes,
            cache: HashMap::new(),
            row_write: None,
            binary_scale_facts: HashMap::new(),
            shared_initializers: Vec::new(),
            immutable_inputs: Default::default(),
            native_attention_decode,
            dedicated_decode_stream: dedicated_decode_stream && !requires_cpu_stream,
            requires_cpu_stream,
            stable_cross_cache_enabled,
            stable_cross_ctx_indices,
            narrow_shared_kv: !narrow_kv_inputs.is_empty(),
            has_paged_attention,
            has_gated_delta_net,
            narrow_kv_inputs,
            narrow_kv_bucket: 0,
            input_wraps: Default::default(),
            output_wraps: Default::default(),
            compiled: CompiledSubgraph::new(CompiledConfig::decode()),
            prefill: CompiledSubgraph::new(CompiledConfig::prefill()),
            general: CompiledSubgraph::new(CompiledConfig::general()),
            #[cfg(feature = "fusion-ablation")]
            proof: None,
            regional: None,
            fast_topk_disabled: false,
            graph_output_ctx_indices: HashSet::new(),
            output_consumer_counts: HashMap::new(),
            shadow_consumer_input_indices: Vec::new(),
            scatter_stats,
            reshaped_boundary_inputs,
        }
    }
}

pub(crate) fn initializer_array(
    input: &TensorRef,
    data: *const c_void,
    shape: &[i32],
    dtype: mlxsys::mlx_dtype,
    retain_for_shadow: bool,
) -> Array {
    if !crate::device::enabled() && !retain_for_shadow {
        return Array::from_data_managed(data, shape, dtype);
    }
    // Lazy device outputs and quarantined shadow batches can outlive the plan that originally
    // owned the initializer, so retain the backing storage (zero-copy) or copy unowned pointers.
    if let Some(storage) = input
        .init
        .as_ref()
        .and_then(|init| init.owned.as_ref())
        .filter(|storage| std::ptr::eq(storage.as_ptr().cast(), data))
    {
        Array::from_owned_data(storage.clone(), shape, dtype)
    } else {
        Array::from_data(data, shape, dtype)
    }
}

/// ONNX tensor element type -> MLX dtype (faithful port of `MlxDtypeFromOnnx`). Unknown types fall
/// back to fp32 so a stray dtype never crashes the wrap.
pub fn mlx_dtype_from_onnx(t: ort::ONNXTensorElementDataType) -> mlxsys::mlx_dtype {
    use ort::*;
    #[allow(non_upper_case_globals)]
    match t {
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => mlxsys::mlx_dtype__MLX_FLOAT32,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => mlxsys::mlx_dtype__MLX_FLOAT16,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 => mlxsys::mlx_dtype__MLX_BFLOAT16,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE => mlxsys::mlx_dtype__MLX_FLOAT64,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 => mlxsys::mlx_dtype__MLX_INT8,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16 => mlxsys::mlx_dtype__MLX_INT16,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 => mlxsys::mlx_dtype__MLX_INT32,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 => mlxsys::mlx_dtype__MLX_INT64,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 => mlxsys::mlx_dtype__MLX_UINT8,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 => mlxsys::mlx_dtype__MLX_UINT16,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32 => mlxsys::mlx_dtype__MLX_UINT32,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64 => mlxsys::mlx_dtype__MLX_UINT64,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL => mlxsys::mlx_dtype__MLX_BOOL,
        _ => mlxsys::mlx_dtype__MLX_FLOAT32,
    }
}

/// A translation/runtime error (mirrors the C++ `MlxError`, caught in `RunPlan`).
pub type MlxError = String;

/// Narrow an ONNX i64 dimension to MLX's 32-bit `int` shape type, erroring on
/// overflow instead of silently wrapping (`as i32`). ONNX shape/dim values are
/// i64; MLX's C ABI uses `const int*` for shapes, so a dimension that does not
/// fit i32 cannot be represented — real tensors never approach this, so this is
/// defense-in-depth against corrupt/absurd dims. Sentinels `-1` (reshape infer)
/// and `0` (copy/allowzero) fit i32 and pass through unchanged.
pub(crate) fn dim_i32(d: i64) -> Result<i32, MlxError> {
    i32::try_from(d).map_err(|_| format!("MLX: dimension {d} does not fit MLX's i32 shape range"))
}

/// Human-readable MLX dtype name for trace Args (e.g. `"float32"`, `"bfloat16"`).
pub fn dtype_name(dt: mlxsys::mlx_dtype) -> &'static str {
    #[allow(non_upper_case_globals)]
    match dt {
        mlxsys::mlx_dtype__MLX_BOOL => "bool",
        mlxsys::mlx_dtype__MLX_UINT8 => "uint8",
        mlxsys::mlx_dtype__MLX_UINT16 => "uint16",
        mlxsys::mlx_dtype__MLX_UINT32 => "uint32",
        mlxsys::mlx_dtype__MLX_UINT64 => "uint64",
        mlxsys::mlx_dtype__MLX_INT8 => "int8",
        mlxsys::mlx_dtype__MLX_INT16 => "int16",
        mlxsys::mlx_dtype__MLX_INT32 => "int32",
        mlxsys::mlx_dtype__MLX_INT64 => "int64",
        mlxsys::mlx_dtype__MLX_FLOAT16 => "float16",
        mlxsys::mlx_dtype__MLX_FLOAT32 => "float32",
        mlxsys::mlx_dtype__MLX_FLOAT64 => "float64",
        mlxsys::mlx_dtype__MLX_BFLOAT16 => "bfloat16",
        mlxsys::mlx_dtype__MLX_COMPLEX64 => "complex64",
        _ => "unknown",
    }
}

/// Raw host bytes for a constant (initializer / constant-ctx-input) tensor, surfaced at translate
/// time so shape/axes/indices operands (Reshape shape, Slice starts/ends/axes/steps, Pad pads, …)
/// can be read as plain host integers. Faithful port of the C++ `HostBytes` / `RawHost`.
pub struct HostBytes {
    pub data: *const c_void,
    #[allow(dead_code)] // Retained for symmetry/debugging; reads use `count`+`dtype`.
    pub shape: Vec<i64>,
    pub count: usize,
    pub dtype: ort::ONNXTensorElementDataType,
}

/// A trace can legitimately require eager Host data for one concrete shape.
/// This is separate from native compilation/device failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CaptureDeferral {
    HostData,
}

/// Query/key/value operands for one SDPA call, as dense contiguous f32 buffers
/// in `BNSH` (`[batch, heads, seq, dim]`) order.
///
/// * `q`  — `[batch, num_heads, q_seq, head_size]`
/// * `k`  — `[batch, num_kv_heads, kv_seq, head_size]`
/// * `v`  — `[batch, num_kv_heads, kv_seq, v_head_size]`
pub struct SdpaTensors<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub batch: usize,
    /// Number of query heads (`Nq`).
    pub num_heads: usize,
    /// Number of key/value heads (`Nkv ≤ Nq`); `Nq` for plain MHA.
    pub num_kv_heads: usize,
    /// Query sequence length (`Sq`).
    pub q_seq: usize,
    /// Total key/value sequence length after any cache concat (`Tk`).
    pub kv_seq: usize,
    /// Q/K head dimension (`Dh`).
    pub head_size: usize,
    /// V head dimension (`Dv`); may differ from `head_size`.
    pub v_head_size: usize,
}

mod storage;
pub(super) use storage::{
    StoragePlan, StorageTensors, can_use_f16_direct_bshd_avx512, can_use_f16_gqa_outer_avx512,
    sdpa_storage_uninit,
};

/// How the score `scale` is applied to the raw `Q·Kᵀ` dot product.
#[derive(Clone, Copy, Debug)]
pub enum ScaleMode {
    /// Multiply the completed dot product by `scale` (ORT folds this into the
    /// GEMM `alpha`; used by MHA and `FusedAttention`).
    PostDot(f32),
    /// Pre-scale each Q and K element by `√scale` before the dot, so extreme
    /// magnitudes can't overflow the accumulation (ORT's `ai.onnx::Attention`).
    SplitSqrt(f32),
}

/// Precision used to evaluate the exponential in the softmax epilogue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoftmaxExp {
    /// Evaluate `exp(score - max)` in f32 (the existing SDPA behavior).
    F32,
    /// Evaluate in f64 and round once to f32 (the GQA decode contract).
    F64Intermediate,
}

impl SoftmaxExp {
    #[inline]
    fn exp(self, value: f32) -> f32 {
        match self {
            Self::F32 => value.exp(),
            Self::F64Intermediate => (value as f64).exp() as f32,
        }
    }
}

/// Fixed SDPA parameters (everything that isn't the Q/K/V data or the
/// bias/mask hooks).
pub struct SdpaConfig {
    /// Score scaling strategy.
    pub scale: ScaleMode,
    /// Optional `softcap · tanh(score / softcap)` logit clamp; `None` disables.
    pub softcap: Option<f32>,
    /// Apply lower-triangular causal masking (with the `past_seq` offset).
    pub causal: bool,
    /// Length of any KV already in the cache, shifting the causal frontier:
    /// key `j` is visible to query `i` iff `j <= past_seq + i`.
    pub past_seq: usize,
    /// Additive fill written into causally-masked positions (`f32::MIN` in ORT).
    pub causal_fill: f32,
}

/// Per-`(batch, head, query, key)` additive attention bias.
///
/// Called once per score; return `0.0` to contribute nothing. Kept as a trait
/// (rather than an `Option<&[f32]>`) so ops with exotic bias broadcasts plug in
/// without the core knowing their layout.
///
/// The `Sync` bound lets the [`sdpa_f32`] fast path share a single `&dyn
/// AttnBias` across the rayon workers that own disjoint `(batch, head)` tiles;
/// every adapter hook here holds only shared `&[f32]`/scalars, so it is `Sync`.
pub trait AttnBias: Sync {
    fn at(&self, b: usize, head: usize, i: usize, j: usize) -> f32;

    /// Upper bound on the visible key prefix across the query range and all heads.
    /// Every later position must receive negative infinity from this bias.
    /// Callers may pass a shortened row to `add_row` when this is smaller
    /// than the physical cache capacity.
    fn key_prefix(&self, capacity: usize, _queries: std::ops::Range<usize>) -> usize {
        capacity
    }

    /// Apply a key row starting at key zero. Adapters may hoist broadcast
    /// indexing and padding limits out of the inner score loop.
    #[cfg(any(target_os = "macos", target_os = "ios", test))]
    fn add_row(&self, b: usize, head: usize, i: usize, row: &mut [f32]) {
        for (j, score) in row.iter_mut().enumerate() {
            *score += self.at(b, head, i, j);
        }
    }

    /// `true` when [`AttnBias::at`] returns `0.0` for every index, letting the
    /// fast paths drop the per-element virtual call entirely.
    fn is_identity(&self) -> bool {
        false
    }
}

/// Per-`(batch, query, key)` additive key mask (head-independent, as in ORT's
/// key-padding masks). Return `0.0` to keep a key, a large negative fill to
/// mask it.
pub trait KeyMask: Sync {
    fn at(&self, b: usize, i: usize, j: usize) -> f32;

    /// `true` when [`KeyMask::at`] returns `0.0` for every index, letting the
    /// fast paths drop the per-element virtual call entirely.
    fn is_identity(&self) -> bool {
        false
    }
}

/// No-op attention bias (contributes `0.0` everywhere).
pub struct NoBias;
impl AttnBias for NoBias {
    #[inline]
    fn at(&self, _b: usize, _head: usize, _i: usize, _j: usize) -> f32 {
        0.0
    }

    #[inline]
    fn is_identity(&self) -> bool {
        true
    }
}

/// No-op key mask (keeps every key).
pub struct NoMask;
impl KeyMask for NoMask {
    #[inline]
    fn at(&self, _b: usize, _i: usize, _j: usize) -> f32 {
        0.0
    }

    #[inline]
    fn is_identity(&self) -> bool {
        true
    }
}

/// Additive attention bias with the contrib-op `(B|1, N|1, S, T)` broadcast:
/// leading batch and head dims may each be `1` (broadcast) or full.
pub struct BroadcastBias<'a> {
    data: &'a [f32],
    dims: [usize; 4],
}

impl<'a> BroadcastBias<'a> {
    /// `dims` is the bias tensor's `[B|1, N|1, S, T]` shape; `data` its
    /// row-major contents.
    pub fn new(data: &'a [f32], dims: [usize; 4]) -> Self {
        Self { data, dims }
    }
}

impl AttnBias for BroadcastBias<'_> {
    #[inline]
    fn at(&self, b: usize, head: usize, i: usize, j: usize) -> f32 {
        let b0 = if self.dims[0] == 1 { 0 } else { b };
        let n0 = if self.dims[1] == 1 { 0 } else { head };
        let off = (((b0 * self.dims[1] + n0) * self.dims[2] + i) * self.dims[3]) + j;
        self.data[off]
    }
}

/// Which point in the per-score pipeline a [`QkCapture`] records.
///
/// `ai.onnx::Attention`'s `qk_matmul_output_mode` selects one of these; MHA and
/// `FusedAttention` capture at [`PreSoftmax`](QkCaptureStage::PreSoftmax).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QkCaptureStage {
    /// Right after the score scale, before softcap (Attention mode `0`).
    PostScale,
    /// After softcap, before bias/mask (Attention mode `1`; identical to
    /// [`PostScale`](QkCaptureStage::PostScale) when softcap is disabled).
    PostSoftcap,
    /// After bias/mask/causal, before softmax (default; MHA/Fused
    /// `qk_matmul_output`, Attention mode `2`).
    PreSoftmax,
    /// After the softmax normalization — i.e. the probabilities (Attention
    /// mode `3`).
    PostSoftmax,
    /// Private reduction of masked scores. Only one scalar per row.
    LogNormalizer,
}

/// Optional QK score capture target for ops that emit `qk_matmul_output`.
///
/// Holds the logits (or, for [`QkCaptureStage::PostSoftmax`], the
/// probabilities) in `[batch, num_heads, q_seq, kv_seq]` order, recorded at the
/// pipeline point named by `stage`. LogNormalizer uses a final extent of 1.
pub struct QkCapture<'a> {
    pub scores: &'a mut [f32],
    pub stage: QkCaptureStage,
}

/// Below this many row x key x head-dimension multiply-accumulates, waking a
/// pool costs more than the attention work itself.
///
/// Measured, not assumed, on the 16-cell `scripts/ort_ab/gen_mha.py` production
/// grid at 1/4/8/16 threads against a same-binary A/A null arm. Sorting every
/// cell by total attention work:
///
/// | total MACs | cell | t=16 vs serial |
/// |---:|---|---:|
/// | 1.05 M | `llama_decode_kv128` | **+71%** |
/// | 1.57 M | `bert_base_decode_kv1024` | **+47%** |
/// | 2.10 M | `llama32x128_kv256` (sweep) | **+37%** |
/// | 8.39 M | `llama_decode_kv1024` | -42% |
/// | 8.39 M | `llama_decode_past1023` | -23% |
/// | 25 M and up | every prefill/encoder cell | -53% to -89% |
///
/// The regressions and the wins do not overlap, and the gap between them is
/// wide, so the constant sits inside it rather than on either edge. What the
/// grid does *not* give is a sharp crossover: nothing production-shaped lands
/// between 2.1 M and 8.4 M, and the synthetic cells generated to fill that gap
/// turned out to be dominated by the BSNH->BNSH transpose rather than by
/// attention, so they measure the wrong thing and are not used here.
///
/// Deliberately ~26x `MIN_PARALLEL_ATTENTION_WORK` in
/// [`crate::kernels::group_query_attention`], which gates the same class of work
/// but on a route that reaches the pool differently; the number here is the one
/// this route's own grid supports, and the two should not be reconciled by
/// assumption.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
const MIN_PARALLEL_SDPA_WORK: usize = 4 * 1024 * 1024;

/// Smallest multiply-accumulate count worth giving a single task, used as the
/// grain floor. The runtime treats it as a floor and takes a coarser grain when
/// there are more rows than lanes, so this only has to exclude splits that could
/// never pay for their own dispatch.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
const MIN_SDPA_WORK_PER_TASK: usize = 64 * 1024;

#[cfg(all(
    test,
    any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")
))]
static SDPA_SIMD_TEST_HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Test counter: incremented when [`sdpa_f32_simd`] actually fans its output
/// rows out, as opposed to running them serially.
///
/// Separate from `SDPA_SIMD_TEST_HITS` so a parity test can assert the parallel
/// path was *exercised*. Without it a routing mistake that quietly reverted to
/// serial would leave every numeric test passing.
///
/// Process-wide rather than thread-local on purpose. A thread-local would be
/// invisible to `scripts/check_dispatch_reachability.py`, which requires an
/// atomic and would therefore stop enforcing that a test reads this at all --
/// that is opting out of the lint, not satisfying it. The race a thread-local
/// would have avoided (one assertion here is an equality, "this shape must
/// *not* have fanned out", which a concurrent test could falsify) is handled
/// instead by `SDPA_FANOUT_TEST_LOCK`, the same way `group_query_attention`
/// handles its counters.
#[cfg(all(
    test,
    any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")
))]
static SDPA_SIMD_TEST_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Test counter: incremented only when the fan-out went through the *decode*
/// pool, as opposed to the task runtime.
///
/// The two routes are separate branches and only one of them runs in an
/// unscoped test, so a single counter cannot tell them apart. Without this the
/// decode branch -- the one #1718 is actually about -- has no coverage at all,
/// and a defect confined to it (an argument swap at the dispatch, say) would
/// leave every other test green.
///
/// Being process-wide also matters here for a second reason:
/// `with_decode_pool_scope` runs its closure on a pool worker, so the increment
/// lands on a different thread from the asserting test.
#[cfg(all(
    test,
    any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")
))]
static SDPA_SIMD_DECODE_TEST_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Serialises every test that asserts on the fan-out counters above.
///
/// Held for the whole body, not just across the call under test: a test that
/// asserts "this shape did *not* fan out" is falsified by any concurrent test
/// that fans out at all, so both arms have to be inside the lock.
#[cfg(all(
    test,
    any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")
))]
static SDPA_FANOUT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(all(
    test,
    any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")
))]
fn sdpa_fanout_test_guard() -> std::sync::MutexGuard<'static, ()> {
    SDPA_FANOUT_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Test counter: incremented when the Accelerate (cblas_sgemm/AMX) SDPA fast
/// path fires on macOS/iOS.
#[cfg(all(test, any(target_os = "macos", target_os = "ios")))]
static SDPA_ACCELERATE_TEST_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Test counter: incremented when the inline NEON decode SDPA path fires
/// (q_seq=1, small per-head work, bypassing Accelerate cblas_sgemm overhead).
#[cfg(all(
    test,
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "ios")
))]
static SDPA_NEON_DECODE_TEST_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub fn sdpa_f32(
    t: &SdpaTensors,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    mask: &dyn KeyMask,
    y: &mut [f32],
    qk: Option<QkCapture>,
) {
    sdpa_f32_into(t, cfg, bias, mask, DenseOutput::Initialized(y), qk);
}

/// Preserve the destination's initialization state until the backend is
/// known. Only a complete overwrite may bypass initialization.
pub(super) enum DenseOutput<'a> {
    Initialized(&'a mut [f32]),
    Fresh(&'a mut [std::mem::MaybeUninit<f32>]),
}

impl<'a> DenseOutput<'a> {
    pub(super) fn initialized(self) -> &'a mut [f32] {
        match self {
            Self::Initialized(y) => y,
            Self::Fresh(y) => {
                y.fill(std::mem::MaybeUninit::new(0.));
                // SAFETY: every element was initialized immediately above.
                unsafe { y.assume_init_mut() }
            }
        }
    }
}

pub(super) fn sdpa_f32_into(
    t: &SdpaTensors,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    mask: &dyn KeyMask,
    y: DenseOutput<'_>,
    qk: Option<QkCapture>,
) {
    // Accelerate (cblas_sgemm) fast path for macOS/iOS: replaces the NEON
    // scalar dot/axpy loops with AMX-backed GEMMs for QK^T and probs·V,
    // scheduled across (batch, head) tiles according to query and KV work.
    //
    // For decode (q_seq=1) with small per-head work, bypass Accelerate and use
    // inline NEON instead. The cblas_sgemm framework call + AMX dispatch setup
    // costs ~2-3µs per invocation, and the Accelerate path makes 2 cblas calls
    // per head tile. When head_size × kv_seq is small, this fixed overhead
    // dominates the actual arithmetic. The threshold below (total per-head
    // element count ≤ 8192) is derived from the crossover point measured across
    // head_size={4,64,128} and kv_seq={32..256}: it depends only on the ratio
    // of cblas call overhead to NEON throughput, both of which scale with the
    // hardware's SIMD width and memory subsystem — properties that are constant
    // across Apple Silicon generations (all share 128-bit NEON, same cache line
    // size, and comparable per-core issue width). The element count threshold
    // is independent of core count, frequency, or AMX generation.
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(miri)))]
    {
        if qk.is_none() && fits_accelerate(t) {
            // Decode with small per-head work: inline NEON beats Accelerate.
            // Threshold: kv_seq × max(head_size, v_head_size) ≤ 8192.
            // At head_size=64, this covers kv_seq ≤ 128; at head_size=128,
            // kv_seq ≤ 64. Beyond this, Accelerate's AMX throughput wins.
            let max_dim = t.head_size.max(t.v_head_size);
            let per_head_elements = t.kv_seq.saturating_mul(max_dim);
            if t.q_seq == 1 && per_head_elements <= 8192 {
                #[cfg(all(test, target_arch = "aarch64"))]
                SDPA_NEON_DECODE_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                sdpa_f32_simd(t, cfg, bias, mask, y.initialized());
                return;
            }
            sdpa_f32_accelerate(t, cfg, bias, mask, y);
            return;
        }
    }
    let y = y.initialized();
    // SIMD path: same semantics as the scalar reference, but `dot_f32` and
    // `axpy_f32` use 4×-unrolled NEON on aarch64 and AVX2+FMA on x86. A
    // `QkCapture` still goes to the scalar reference so captured logits stay
    // bit-identical to the oracle the goldens pin.
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if qk.is_none() {
        sdpa_f32_simd(t, cfg, bias, mask, y);
        return;
    }
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), not(miri)))]
    if qk.is_none() && (cfg!(target_feature = "sse2") || crate::backend::has_simd_x86()) {
        sdpa_f32_simd(t, cfg, bias, mask, y);
        return;
    }
    sdpa_f32_scalar(t, cfg, bias, mask, y, qk);
}

/// Windowed SDPA with one valid key interval per (batch, query) row.
pub(super) fn sdpa_f32_windowed(
    t: &SdpaTensors,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    y: &mut [f32],
    qk: Option<QkCapture>,
    bounds: &[(usize, usize)],
) {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
    if qk.is_none() {
        let simd = cfg!(target_arch = "aarch64");
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let simd = simd || cfg!(target_feature = "sse2") || crate::backend::has_simd_x86();
        let max_width = bounds
            .iter()
            .map(|(start, end)| end - start)
            .max()
            .unwrap_or(0);
        if simd && max_width < t.kv_seq {
            sdpa_f32_simd_impl::<true>(t, cfg, bias, &NoMask, y, bounds, max_width);
            return;
        }
    }
    let _ = bounds;
    sdpa_f32(t, cfg, bias, &NoMask, y, qk);
}

pub fn sdpa_f32_native(
    t: &SdpaTensors,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    mask: &dyn KeyMask,
    y: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    sdpa_f32_simd(t, cfg, bias, mask, y);

    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if cfg!(target_feature = "sse2") || crate::backend::has_simd_x86() {
            sdpa_f32_simd(t, cfg, bias, mask, y);
            return;
        }
        sdpa_f32_scalar(t, cfg, bias, mask, y, None);
    }
}

/// Run one decode query row against the caller-selected KV window `[lo, hi)`.
///
/// The caller retains ownership of GQA-specific causal/sliding-window policy
/// and passes the resulting bounds here. `k` and `v` contain one full KV head
/// with `kv_seq` rows; `q` and `output` are one query/output row.
pub fn sdpa_decode_row(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kv_seq: usize,
    lo: usize,
    hi: usize,
    scale: f32,
    softcap: Option<f32>,
    exp: SoftmaxExp,
    head_sink: Option<f32>,
    output: &mut [f32],
) {
    debug_assert!(lo <= hi && hi <= kv_seq);
    debug_assert_eq!(k.len(), kv_seq * q.len());
    debug_assert_eq!(v.len(), kv_seq * output.len());

    let head_size = q.len();
    let v_head_size = output.len();
    sdpa_decode_row_accessor(
        q,
        |ks| {
            let base = ks * head_size;
            &k[base..base + head_size]
        },
        |ks| {
            let base = ks * v_head_size;
            &v[base..base + v_head_size]
        },
        lo,
        hi,
        scale,
        softcap,
        exp,
        head_sink,
        output,
    );
}

/// [`sdpa_decode_row`] over a KV window `[lo, hi)` where each key/value row is
/// supplied by an accessor closure instead of one contiguous per-head buffer.
///
/// This is the reuse point for **runtime-managed (paged) KV** attention: a paged
/// store can attend directly over its pages by returning each token's K/V row in
/// place, with no per-step concat into a fresh `present` buffer and no output
/// round-trip. `k_row(ks)` must return this KV head's key row for token `ks`
/// (length `q.len()`) and `v_row(ks)` its value row (length `output.len()`).
///
/// The scoring (`dot_f32`, `scale`, optional `softcap`), the f64-intermediate
/// softmax, and the `axpy_f32` value reduction are evaluated in exactly the same
/// operations and order as [`sdpa_decode_row`], so for identical row *values*
/// the output is **bit-for-bit identical** to the contiguous fresh-present path.
///
/// `head_sink`, when `Some`, is a learned per-query-head logit (`GroupQueryAttention`'s
/// `head_sink` input, e.g. DeepSeek-V4/gpt-oss's attention sink) that folds into
/// the softmax `max`/denominator exactly like one extra always-masked-in key
/// with score `head_sink` and zero value contribution: it can raise the row
/// max and always adds `exp(head_sink - max)` to the denominator, but is never
/// multiplied into the `P·V` accumulation. `None` reproduces the pre-sink
/// numerics bit-for-bit (matches the CUDA reference kernel's `head_sink ==
/// nullptr` fast path).
#[allow(clippy::too_many_arguments)]
pub fn sdpa_decode_row_accessor<'a>(
    q: &[f32],
    k_row: impl Fn(usize) -> &'a [f32],
    v_row: impl Fn(usize) -> &'a [f32],
    lo: usize,
    hi: usize,
    scale: f32,
    softcap: Option<f32>,
    exp: SoftmaxExp,
    head_sink: Option<f32>,
    output: &mut [f32],
) {
    let Ok(()) = try_sdpa_decode_row_accessor::<std::convert::Infallible>(
        q,
        |i, _| Ok(Some(k_row(i))),
        |i, _| Ok(Some(v_row(i))),
        lo..hi,
        scale,
        softcap,
        None,
        exp,
        head_sink,
        None,
        output,
        &mut [],
        &mut Vec::new(),
    );
}

/// Additive contribution after score capping, indexed by logical key.
#[derive(Clone, Copy)]
pub enum ScoreBias<'a> {
    Constant(f32),
    Linear(f32),
    Distance {
        keys: &'a [[u8; 4]],
        query: i32,
        slope: f32,
    },
    Additive(&'a [f32]),
}

/// Accessors either lend an FP32 row or fill the shared scratch row. Only
/// one row is live during a dot product or weighted value accumulation.
/// Supply the visible positions in logical order. Both passes replay that
/// order so hidden positions require neither a K/V fetch nor an index array.
#[allow(clippy::too_many_arguments)]
pub fn try_sdpa_decode_row_accessor<'a, E>(
    q: &[f32],
    mut k_row: impl FnMut(usize, &mut [f32]) -> Result<Option<&'a [f32]>, E>,
    mut v_row: impl FnMut(usize, &mut [f32]) -> Result<Option<&'a [f32]>, E>,
    positions: impl Iterator<Item = usize> + Clone,
    scale: f32,
    softcap: Option<f32>,
    bias: Option<ScoreBias<'_>>,
    exp: SoftmaxExp,
    head_sink: Option<f32>,
    log_normalizer: Option<&mut f32>,
    output: &mut [f32],
    scratch: &mut [f32],
    scores: &mut Vec<f32>,
) -> Result<(), E> {
    scores.clear();
    scores.reserve(positions.size_hint().0);
    for ks in positions.clone() {
        let mut score = dot_f32(q, k_row(ks, scratch)?.unwrap_or(scratch));
        score *= scale;
        if let Some(softcap) = softcap {
            score = softcap * (score / softcap).tanh();
        }
        match bias {
            Some(ScoreBias::Constant(value)) => score += value,
            Some(ScoreBias::Linear(slope)) => score += slope * ks as f32,
            Some(ScoreBias::Distance { keys, query, slope }) => {
                score += -(query.abs_diff(i32::from_le_bytes(keys[ks])) as f32) * slope
            }
            Some(ScoreBias::Additive(values)) => score += values[ks],
            None => {}
        }
        scores.push(score);
    }

    let mut max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if let Some(sink) = head_sink {
        max = max.max(sink);
    }
    let mut sum = 0.0f32;
    // Reuse the exponentials. Keep the original FP32 accumulation for
    // context and a wider sum for long reductions only when requested.
    let mut total = 0.0f64;
    for score in scores.iter_mut() {
        *score = exp.exp(*score - max);
        sum += *score;
        if log_normalizer.is_some() {
            total += f64::from(*score);
        }
    }
    if let Some(sink) = head_sink {
        let term = exp.exp(sink - max);
        sum += term;
        total += f64::from(term);
    }
    if let Some(out) = log_normalizer {
        *out = if max.is_finite() {
            (f64::from(max) + total.ln()) as f32
        } else {
            max
        };
    }
    if sum > 0.0 {
        for score in scores.iter_mut() {
            *score /= sum;
        }
    }

    output.fill(0.0);
    for (ks, &probability) in positions.zip(scores.iter()) {
        if probability == 0.0 {
            continue;
        }
        axpy_f32(output, probability, v_row(ks, scratch)?.unwrap_or(scratch));
    }
    Ok(())
}

/// Run **every query head that shares one KV head** against that head's KV
/// window `[lo, hi)` in a single streaming pass — the GQA/MQA decode analogue of
/// [`sdpa_decode_row`].
///
/// # Why this exists
///
/// `sdpa_decode_row` scores one query row against the whole KV window. Calling
/// it once per query head means the *same* K and V bytes are streamed
/// `group = num_heads / kv_num_heads` times per decode step. At M=1 decode the
/// window is a GEMV — arithmetic intensity is ~2 flops per loaded float — so
/// that repeat traffic is the cost: a 7-way group (Qwen2.5-0.5B: 14 query heads
/// over 2 KV heads) reads the KV cache seven times per layer per token.
///
/// This routine keeps `k_row(ks)` / `v_row(ks)` in registers/L1 for the whole
/// group, so the KV cache is streamed **once** per group instead of once per
/// query head. Arithmetic is unchanged; only the loop nesting is inverted.
///
/// # Bit-identity contract
///
/// For query head `g` the operations are, in order, exactly those
/// [`sdpa_decode_row`] performs for that head:
///
/// * the score for key `ks` is `dot_f32(q_g, k_row(ks)) * scale` with the same
///   optional softcap, evaluated with the same [`dot_f32`] accumulation order;
/// * the max / `exp` / sum / normalize sequence runs over that head's own score
///   slice, in ascending `ks` order;
/// * the value reduction accumulates `axpy_f32(out_g, p, v_row(ks))` in
///   ascending `ks` order, skipping `p == 0.0` exactly as the row path does.
///
/// Nothing is summed across heads, so inverting the loop nesting cannot change
/// any rounding. The output is **bit-for-bit identical** to `group` successive
/// [`sdpa_decode_row`] calls; `group_decode_matches_row_decode_bitwise` pins it.
///
/// # Layout
///
/// `q` holds the group's query rows back to back (`group * head_size` floats,
/// query head `g` at `g * head_size`) and `out` the group's output rows
/// (`group * v_head_size` floats). That is exactly the `BHSD` layout of a
/// `q_seq == 1` decode step, so the caller passes sub-slices with no copy.
///
/// `scores` is caller-owned scratch, resized to `group * (hi - lo)`; passing the
/// same buffer across calls keeps the per-call allocation out of the hot loop.
///
/// # Blocking
///
/// Both passes walk the KV window in tiles of [`group_kv_tile`] keys. Within a
/// tile the group loop is *outside* the key loop, so each query head writes (and
/// later reads) a contiguous run of scores rather than striding by `window`, and
/// the tile's K/V rows stay L1-resident across the whole group. Tiling only
/// reorders work between independent query heads, so the bit-identity contract
/// above is unaffected.
/// `head_sink`, when `Some`, is one learned per-query-head logit per group
/// member (`head_sink[g]` for query head `g`); see [`sdpa_decode_row_accessor`]'s
/// doc for the exact softmax-only, no-value-contribution semantics. `None`
/// reproduces the pre-sink numerics bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_decode_group(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kv_seq: usize,
    group: usize,
    head_size: usize,
    v_head_size: usize,
    lo: usize,
    hi: usize,
    scale: f32,
    softcap: Option<f32>,
    exp: SoftmaxExp,
    head_sink: Option<&[f32]>,
    out: &mut [f32],
    scores: &mut Vec<f32>,
) {
    debug_assert!(group >= 1);
    debug_assert!(lo <= hi && hi <= kv_seq);
    debug_assert_eq!(q.len(), group * head_size);
    debug_assert_eq!(out.len(), group * v_head_size);
    debug_assert_eq!(k.len(), kv_seq * head_size);
    debug_assert_eq!(v.len(), kv_seq * v_head_size);
    debug_assert!(head_sink.is_none_or(|sink| sink.len() == group));

    let window = hi - lo;
    scores.clear();
    scores.resize(group * window, 0.0);

    // QK^T: stream each key tile once, score it against all `group` query rows
    // while the tile is still in L1.
    let k_tile = group_kv_tile(head_size);
    for tile in (0..window).step_by(k_tile) {
        let tile_end = (tile + k_tile).min(window);
        for g in 0..group {
            let q_row = &q[g * head_size..(g + 1) * head_size];
            let dst = &mut scores[g * window + tile..g * window + tile_end];
            for (slot, ks) in (lo + tile..lo + tile_end).enumerate() {
                let k_base = ks * head_size;
                let mut score = dot_f32(q_row, &k[k_base..k_base + head_size]);
                score *= scale;
                if let Some(softcap) = softcap {
                    score = softcap * (score / softcap).tanh();
                }
                dst[slot] = score;
            }
        }
    }

    // Softmax per query head, over that head's own contiguous score slice.
    for g in 0..group {
        let row = &mut scores[g * window..(g + 1) * window];
        let mut max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if let Some(sink) = head_sink {
            max = max.max(sink[g]);
        }
        let mut sum = 0.0f32;
        for score in row.iter_mut() {
            *score = exp.exp(*score - max);
            sum += *score;
        }
        if let Some(sink) = head_sink {
            sum += exp.exp(sink[g] - max);
        }
        if sum > 0.0 {
            for score in row.iter_mut() {
                *score /= sum;
            }
        }
    }

    // P·V: stream each value tile once, accumulating into all `group` outputs
    // while the tile is still in L1.
    out.fill(0.0);
    let v_tile = group_kv_tile(v_head_size);
    for tile in (0..window).step_by(v_tile) {
        let tile_end = (tile + v_tile).min(window);
        for g in 0..group {
            let probabilities = &scores[g * window + tile..g * window + tile_end];
            let output = &mut out[g * v_head_size..(g + 1) * v_head_size];
            for (slot, ks) in (lo + tile..lo + tile_end).enumerate() {
                let probability = probabilities[slot];
                if probability == 0.0 {
                    continue;
                }
                let v_base = ks * v_head_size;
                axpy_f32(output, probability, &v[v_base..v_base + v_head_size]);
            }
        }
    }
}

/// Keys per KV tile in [`sdpa_decode_group`], sized so one tile of K (or V) rows
/// is about 16 KiB and therefore stays in L1D while the whole query group reads
/// it. Head sizes are small and few in practice (64/80/96/128/256), so this is
/// a cheap division rather than a tuned table.
#[inline]
fn group_kv_tile(head_size: usize) -> usize {
    const TILE_BYTES: usize = 16 * 1024;
    (TILE_BYTES / (head_size.max(1) * size_of::<f32>())).max(1)
}

/// One chunk's contribution to a flash-decoding (split-KV) softmax reduction.
///
/// `max` is the running maximum score over the chunk's KV sub-window and `sum`
/// is the unnormalized softmax denominator `Σ exp(score - max)` for that chunk;
/// both are accumulated in f64. An empty or fully-masked chunk reports
/// `max = f64::NEG_INFINITY` and `sum = 0.0`. The matching unnormalized
/// weighted-value accumulator is written out-of-band by [`sdpa_decode_partial`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodePartial {
    /// Running maximum score over the chunk (`f64::NEG_INFINITY` when empty).
    pub max: f64,
    /// Chunk-local softmax denominator `Σ exp(score - max)` in f64.
    pub sum: f64,
}

/// Partial flash-decoding reduction over a single KV sub-window `[lo, hi)`.
///
/// Mirrors [`sdpa_decode_row`]'s scoring exactly (same [`dot_f32`], `scale`, and
/// optional `softcap`) but stops **before** the final softmax normalization: it
/// returns this chunk's [`DecodePartial`] (running max and denominator) and
/// writes the unnormalized weighted-value accumulator
/// `o = Σ exp(score - max) · v` into `partial_output` (length = `v` head size).
///
/// The exponential, the denominator, and the value accumulator are all evaluated
/// in f64 so the two-level [`combine_decode_partials`] reduction stays as close
/// to the sequential [`SoftmaxExp::F64Intermediate`] reference as the split
/// reordering allows. Splitting reorders the additions and introduces the online
/// rescale, so the combined result is *not* bit-identical to [`sdpa_decode_row`]
/// — it is held to a tight max-abs-error bar instead (see the kernel tests).
///
/// An empty or fully-masked window (`hi <= lo`) yields
/// `DecodePartial { max: f64::NEG_INFINITY, sum: 0.0 }` and a zeroed
/// `partial_output`; [`combine_decode_partials`] skips such chunks.
pub fn sdpa_decode_partial(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kv_seq: usize,
    lo: usize,
    hi: usize,
    scale: f32,
    softcap: Option<f32>,
    partial_output: &mut [f64],
) -> DecodePartial {
    debug_assert!(lo <= hi && hi <= kv_seq);
    debug_assert_eq!(k.len(), kv_seq * q.len());
    debug_assert_eq!(v.len(), kv_seq * partial_output.len());

    partial_output.fill(0.0);
    if hi <= lo {
        return DecodePartial {
            max: f64::NEG_INFINITY,
            sum: 0.0,
        };
    }

    let mut scores = vec![0.0f32; hi - lo];
    for (i, ks) in (lo..hi).enumerate() {
        let k_base = ks * q.len();
        let mut score = dot_f32(q, &k[k_base..k_base + q.len()]);
        score *= scale;
        if let Some(softcap) = softcap {
            score = softcap * (score / softcap).tanh();
        }
        scores[i] = score;
    }

    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let max_f64 = max as f64;
    let mut sum = 0.0f64;
    for (i, ks) in (lo..hi).enumerate() {
        // Match the reference's f64-intermediate exponential, but keep the
        // weight, denominator, and value accumulation in f64 so the per-chunk
        // partials carry full precision into the online-rescale combine.
        let weight = ((scores[i] as f64) - max_f64).exp();
        sum += weight;
        let v_base = ks * partial_output.len();
        let v_row = &v[v_base..v_base + partial_output.len()];
        for (o, &value) in partial_output.iter_mut().zip(v_row) {
            *o += weight * value as f64;
        }
    }
    DecodePartial { max: max_f64, sum }
}

/// Combine per-chunk [`sdpa_decode_partial`] results into one normalized decode
/// output row using the flash-decoding online-rescale reduction.
///
/// Given chunks with local max `m_j`, denominator `l_j`, and unnormalized value
/// accumulator `o_j`, the global softmax is recovered (in exact arithmetic) as
///
/// ```text
/// M = max_j m_j
/// L = Σ_j exp(m_j - M) · l_j
/// O = Σ_j exp(m_j - M) · o_j
/// output = O / L
/// ```
///
/// The rescale factor `exp(m_j - M) ∈ (0, 1]` re-bases every chunk onto the
/// global maximum before summing — that invariant is what lets the KV windows be
/// reduced independently. All arithmetic is f64; the result rounds to f32 once at
/// the end. `partial_outputs` is chunk-major: chunk `j`'s accumulator occupies
/// `[j * v_head_size, (j + 1) * v_head_size)`.
pub fn combine_decode_partials(
    partials: &[DecodePartial],
    partial_outputs: &[f64],
    v_head_size: usize,
    output: &mut [f32],
) {
    debug_assert_eq!(output.len(), v_head_size);
    debug_assert_eq!(partial_outputs.len(), partials.len() * v_head_size);

    let global_max = partials
        .iter()
        .map(|partial| partial.max)
        .fold(f64::NEG_INFINITY, f64::max);
    if global_max == f64::NEG_INFINITY {
        output.fill(0.0);
        return;
    }

    let mut denominator = 0.0f64;
    let mut accumulator = vec![0.0f64; v_head_size];
    for (chunk, partial) in partials.iter().enumerate() {
        if partial.max == f64::NEG_INFINITY {
            continue;
        }
        let rescale = (partial.max - global_max).exp();
        denominator += rescale * partial.sum;
        let base = chunk * v_head_size;
        let chunk_output = &partial_outputs[base..base + v_head_size];
        for (acc, &value) in accumulator.iter_mut().zip(chunk_output) {
            *acc += rescale * value;
        }
    }

    if denominator > 0.0 {
        let inverse = 1.0 / denominator;
        for (out, &acc) in output.iter_mut().zip(&accumulator) {
            *out = (acc * inverse) as f32;
        }
    } else {
        output.fill(0.0);
    }
}

#[inline]
fn softmax_in_place(scores: &mut [f32], exp: SoftmaxExp) {
    // Fixed-capacity and causal masks often leave a long -inf suffix.
    // Skip only fully masked chunks after all bias and mask operations.
    // Holes, finite fills and NaNs still participate in the reduction.
    let mut end = scores.len();
    while end >= 8 && scores[end - 8..end] == [f32::NEG_INFINITY; 8] {
        end -= 8;
    }
    while end > 0 && scores[end - 1] == f32::NEG_INFINITY {
        end -= 1;
    }
    let (active, masked) = scores.split_at_mut(end);
    masked.fill(0.0);
    // Break the serial maximum dependency on long prefill rows. Starting
    // each lane at -inf preserves the all-masked and NaN cases. Keep
    // the exponential sum in its original order for identical rounding.
    let max = if active.len() >= 32 {
        let (chunks, tail) = active.as_chunks::<8>();
        let mut lanes = [f32::NEG_INFINITY; 8];
        for chunk in chunks {
            for i in 0..8 {
                lanes[i] = lanes[i].max(chunk[i]);
            }
        }
        lanes
            .into_iter()
            .chain(tail.iter().copied())
            .fold(f32::NEG_INFINITY, f32::max)
    } else {
        active.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    };
    if max == f32::NEG_INFINITY {
        active.fill(0.0);
        return;
    }
    let mut sum = 0.0f32;
    for score in active {
        let e = exp.exp(*score - max);
        *score = e;
        sum += e;
    }
    // Normalize the entire row: a NaN denominator must reach the suffix too.
    let inv = 1.0 / sum;
    for score in scores.iter_mut() {
        *score *= inv;
    }
}

/// Dot product using the decode path's AVX2+FMA accumulation order when
/// available, NEON on aarch64, with a scalar fallback on other targets.
#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if crate::backend::has_simd_x86() {
        // SAFETY: `has_simd_x86()` confirms AVX2 + FMA at runtime.
        return unsafe { dot_avx2_fma(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        dot_neon(a, b)
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
    ))]
    {
        assert_eq!(a.len(), b.len());
        let mut sum = 0.;
        let mut i = 0;
        // SAFETY: SSE2 is enabled. Each load covers four elements of both slices.
        unsafe {
            #[cfg(target_arch = "x86")]
            use std::arch::x86::*;
            #[cfg(target_arch = "x86_64")]
            use std::arch::x86_64::*;
            while i + 4 <= a.len() {
                let mut product = [0.; 4];
                _mm_storeu_ps(
                    product.as_mut_ptr(),
                    _mm_mul_ps(
                        _mm_loadu_ps(a.as_ptr().add(i)),
                        _mm_loadu_ps(b.as_ptr().add(i)),
                    ),
                );
                for x in product {
                    sum += x;
                }
                i += 4;
            }
        }
        for j in i..a.len() {
            sum += a[j] * b[j];
        }
        sum
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2"
        )
    )))]
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// AXPY using the decode path's AVX2+FMA accumulation order when available,
/// NEON on aarch64, with a scalar fallback on other targets.
#[inline(always)]
fn axpy_f32(dst: &mut [f32], scalar: f32, src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if crate::backend::has_simd_x86() {
        // SAFETY: `has_simd_x86()` confirms AVX2 + FMA at runtime.
        unsafe { axpy_avx2_fma(dst, scalar, src) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        axpy_neon(dst, scalar, src);
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
    ))]
    {
        assert_eq!(dst.len(), src.len());
        let mut i = 0;
        // SAFETY: SSE2 is enabled and each vector covers four complete lanes.
        unsafe {
            #[cfg(target_arch = "x86")]
            use std::arch::x86::*;
            #[cfg(target_arch = "x86_64")]
            use std::arch::x86_64::*;
            let factor = _mm_set1_ps(scalar);
            while i + 4 <= dst.len() {
                let d = dst.as_mut_ptr().add(i);
                let v = _mm_mul_ps(factor, _mm_loadu_ps(src.as_ptr().add(i)));
                _mm_storeu_ps(d, _mm_add_ps(_mm_loadu_ps(d), v));
                i += 4;
            }
        }
        for j in i..dst.len() {
            dst[j] += scalar * src[j];
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2"
        )
    )))]
    for (d, s) in dst.iter_mut().zip(src) {
        *d += scalar * s;
    }
}

/// NEON 4×-unrolled dot product for aarch64 (ARMv8 baseline).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut acc0 = unsafe { vdupq_n_f32(0.0) };
    let mut acc1 = unsafe { vdupq_n_f32(0.0) };
    let mut acc2 = unsafe { vdupq_n_f32(0.0) };
    let mut acc3 = unsafe { vdupq_n_f32(0.0) };
    let mut j = 0;
    while j + 16 <= n {
        unsafe {
            acc0 = vfmaq_f32(
                acc0,
                vld1q_f32(a.as_ptr().add(j)),
                vld1q_f32(b.as_ptr().add(j)),
            );
            acc1 = vfmaq_f32(
                acc1,
                vld1q_f32(a.as_ptr().add(j + 4)),
                vld1q_f32(b.as_ptr().add(j + 4)),
            );
            acc2 = vfmaq_f32(
                acc2,
                vld1q_f32(a.as_ptr().add(j + 8)),
                vld1q_f32(b.as_ptr().add(j + 8)),
            );
            acc3 = vfmaq_f32(
                acc3,
                vld1q_f32(a.as_ptr().add(j + 12)),
                vld1q_f32(b.as_ptr().add(j + 12)),
            );
        }
        j += 16;
    }
    while j + 4 <= n {
        unsafe {
            acc0 = vfmaq_f32(
                acc0,
                vld1q_f32(a.as_ptr().add(j)),
                vld1q_f32(b.as_ptr().add(j)),
            );
        }
        j += 4;
    }
    let mut sum = unsafe { vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) };
    while j < n {
        sum += a[j] * b[j];
        j += 1;
    }
    sum
}

/// NEON 4×-unrolled AXPY for aarch64: dst[i] += scalar * src[i].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn axpy_neon(dst: &mut [f32], scalar: f32, src: &[f32]) {
    use std::arch::aarch64::*;
    let n = dst.len();
    let vs = unsafe { vdupq_n_f32(scalar) };
    let mut j = 0;
    while j + 16 <= n {
        unsafe {
            let d0 = vld1q_f32(dst.as_ptr().add(j));
            let d1 = vld1q_f32(dst.as_ptr().add(j + 4));
            let d2 = vld1q_f32(dst.as_ptr().add(j + 8));
            let d3 = vld1q_f32(dst.as_ptr().add(j + 12));
            vst1q_f32(
                dst.as_mut_ptr().add(j),
                vfmaq_f32(d0, vs, vld1q_f32(src.as_ptr().add(j))),
            );
            vst1q_f32(
                dst.as_mut_ptr().add(j + 4),
                vfmaq_f32(d1, vs, vld1q_f32(src.as_ptr().add(j + 4))),
            );
            vst1q_f32(
                dst.as_mut_ptr().add(j + 8),
                vfmaq_f32(d2, vs, vld1q_f32(src.as_ptr().add(j + 8))),
            );
            vst1q_f32(
                dst.as_mut_ptr().add(j + 12),
                vfmaq_f32(d3, vs, vld1q_f32(src.as_ptr().add(j + 12))),
            );
        }
        j += 16;
    }
    while j + 4 <= n {
        unsafe {
            let d = vld1q_f32(dst.as_ptr().add(j));
            vst1q_f32(
                dst.as_mut_ptr().add(j),
                vfmaq_f32(d, vs, vld1q_f32(src.as_ptr().add(j))),
            );
        }
        j += 4;
    }
    while j < n {
        dst[j] += scalar * src[j];
        j += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = a.len();
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let chunks16 = n / 16;
        for i in 0..chunks16 {
            let av0 = _mm256_loadu_ps(a_ptr.add(i * 16));
            let bv0 = _mm256_loadu_ps(b_ptr.add(i * 16));
            acc0 = _mm256_fmadd_ps(av0, bv0, acc0);
            let av1 = _mm256_loadu_ps(a_ptr.add(i * 16 + 8));
            let bv1 = _mm256_loadu_ps(b_ptr.add(i * 16 + 8));
            acc1 = _mm256_fmadd_ps(av1, bv1, acc1);
        }
        let mut tail = chunks16 * 16;
        if tail + 8 <= n {
            let av = _mm256_loadu_ps(a_ptr.add(tail));
            let bv = _mm256_loadu_ps(b_ptr.add(tail));
            acc0 = _mm256_fmadd_ps(av, bv, acc0);
            tail += 8;
        }
        let acc = _mm256_add_ps(acc0, acc1);
        let lo = _mm256_extractf128_ps(acc, 0);
        let hi = _mm256_extractf128_ps(acc, 1);
        let v4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(v4);
        let v2 = _mm_add_ps(v4, shuf);
        let shuf2 = _mm_movehl_ps(shuf, v2);
        let v1 = _mm_add_ss(v2, shuf2);
        let mut result = _mm_cvtss_f32(v1);
        for i in tail..n {
            result += *a_ptr.add(i) * *b_ptr.add(i);
        }
        result
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2_fma(dst: &mut [f32], scalar: f32, src: &[f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = dst.len();
    let s = _mm256_set1_ps(scalar);
    let dst_ptr = dst.as_mut_ptr();
    let src_ptr = src.as_ptr();
    unsafe {
        let mut i = 0;
        while i + 8 <= n {
            let d = _mm256_loadu_ps(dst_ptr.add(i));
            let x = _mm256_loadu_ps(src_ptr.add(i));
            _mm256_storeu_ps(dst_ptr.add(i), _mm256_fmadd_ps(s, x, d));
            i += 8;
        }
        while i < n {
            *dst_ptr.add(i) += scalar * *src_ptr.add(i);
            i += 1;
        }
    }
}

/// SIMD-vectorized SDPA — same semantics as the scalar reference, but the
/// inner loops go through [`dot_f32`] and [`axpy_f32`], which dispatch to
/// unrolled NEON on aarch64 and to AVX2+FMA on x86.
///
/// Note this is not merely the scalar reference with wider lanes: the P·V
/// accumulation here walks V row-major and touches each row once, whereas the
/// scalar oracle walks it column-major and re-reads V once per output column.
/// That locality difference is a large part of why this is faster, alongside
/// the vectorization itself.
///
/// The body is arch-neutral: it was written for aarch64 but contains no
/// intrinsics, so the only thing that ever kept it off x86 was its `cfg`.
///
/// Handles all features (GQA, causal, softcap, bias, mask).
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
fn sdpa_f32_simd(
    t: &SdpaTensors,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    mask: &dyn KeyMask,
    y: &mut [f32],
) {
    sdpa_f32_simd_impl::<false>(t, cfg, bias, mask, y, &[], t.kv_seq);
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
fn sdpa_f32_simd_impl<const WINDOWED: bool>(
    t: &SdpaTensors,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    mask: &dyn KeyMask,
    y: &mut [f32],
    bounds: &[(usize, usize)],
    max_width: usize,
) {
    #[cfg(test)]
    SDPA_SIMD_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    let SdpaTensors {
        q,
        k,
        v,
        batch,
        num_heads,
        num_kv_heads,
        q_seq,
        kv_seq,
        head_size,
        v_head_size,
    } = *t;

    debug_assert_eq!(q.len(), batch * num_heads * q_seq * head_size);
    debug_assert_eq!(k.len(), batch * num_kv_heads * kv_seq * head_size);
    debug_assert_eq!(v.len(), batch * num_kv_heads * kv_seq * v_head_size);
    debug_assert_eq!(y.len(), batch * num_heads * q_seq * v_head_size);
    debug_assert!(num_kv_heads > 0 && num_heads.is_multiple_of(num_kv_heads));

    let heads_per_kv = num_heads / num_kv_heads;

    let (post_scale, operand_scale) = match cfg.scale {
        ScaleMode::PostDot(s) => (s, 1.0f32),
        ScaleMode::SplitSqrt(s) => (1.0f32, s.sqrt()),
    };
    let combined_scale = post_scale * operand_scale * operand_scale;

    // `Y` is `[batch, head, q_seq, Dv]`, so the `(b, head, i)` iteration space
    // flattens to one contiguous output row per index and each row is written by
    // exactly one task. Nothing is shared but the read-only operands, so the
    // partition reproduces the serial result bit-for-bit whatever the split.
    let rows = batch * num_heads * q_seq;
    let work_per_row = max_width.saturating_mul(head_size + v_head_size);

    // `v_head_size == 0` is a degenerate but reachable shape -- this route has
    // no non-empty precondition, unlike the Accelerate route -- and it
    // has to stay the no-op it always was. It cannot go through
    // `chunk_runs_mut`, which asserts a non-zero chunk.
    let fan_out = if v_head_size == 0 {
        None
    } else {
        sdpa_rows_per_task(rows, work_per_row)
    };

    let Some(min_rows_per_task) = fan_out else {
        let mut scores = vec![0.0f32; max_width];
        for row in 0..rows {
            let y_base = row * v_head_size;
            sdpa_simd_row::<WINDOWED>(
                row,
                t,
                cfg,
                bias,
                mask,
                combined_scale,
                heads_per_kv,
                &mut scores,
                &mut y[y_base..y_base + v_head_size],
                bounds,
            );
        }
        return;
    };
    // One scratch buffer per worker rather than per row: the score vector is
    // `kv_seq` floats, and at decode-with-long-past shapes that is a
    // multi-kilobyte allocation that would otherwise land in the hot loop once
    // per output row.
    //
    // Taken out of the slot and put back rather than borrowed across the body.
    // A `RefCell` borrow held across `sdpa_simd_row` would panic if this thread
    // ever ran a second row re-entrantly -- which the decode pool explicitly
    // permits, since it degrades a nested dispatch to inline execution. Moving
    // the buffer makes the nested call allocate its own instead of aborting the
    // forward pass.
    let row_body = |row: usize, y_row: &mut [f32]| {
        with_row_scores(|scores| {
            sdpa_simd_row::<WINDOWED>(
                row,
                t,
                cfg,
                bias,
                mask,
                combined_scale,
                heads_per_kv,
                scores,
                y_row,
                bounds,
            );
        });
    };

    // Under an active decode scope the forward runs on the engine thread while
    // the decode pool's workers are resident and spinning; fanning out to any
    // *other* executor there would contend with them for the same cores. This
    // is the same routing rule `GroupQueryAttention` follows, and it keys off
    // which decode scope is active, never off op or model identity.
    if crate::kernels::matmul_nbits::decode_pool_active() {
        crate::kernels::matmul_nbits::decode_parallel_output_row_blocks(
            y,
            v_head_size,
            rows,
            row_body,
        );
        #[cfg(test)]
        {
            SDPA_SIMD_TEST_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            SDPA_SIMD_DECODE_TEST_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        return;
    }
    let backend =
        crate::task_runtime::chunk_runs_mut(y, v_head_size, min_rows_per_task, |first, run| {
            for (offset, y_row) in run.chunks_mut(v_head_size).enumerate() {
                row_body(first + offset, y_row);
            }
        });
    #[cfg(test)]
    if backend != crate::task_runtime::Backend::Serial {
        SDPA_SIMD_TEST_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

/// Largest score buffer kept alive between calls, in `f32` elements.
///
/// **Per-process ceiling: `MAX_RETAINED_ROW_SCORES * 4 B * threads`.** The
/// buffer is thread-local, so a single constant is *not* the exposure -- it is
/// retained once per worker that ever runs this kernel, for the life of the
/// process. At 8192 floats that is 32 KiB per thread: **512 KiB** at the
/// default 16-physical-core budget, **2 MiB** at a 64-thread budget.
///
/// The cap exists because the natural size here is `kv_seq`, which is
/// unbounded -- a 128k-context model would otherwise retain 512 KiB per worker
/// (8 MiB across 16) permanently, having sized it from one long request.
///
/// Above the cap the buffer is dropped instead of retained, so those shapes
/// allocate once per row again. That is deliberate and cheap: a row at
/// `kv_seq > 8192` already costs at least `8192 * (head_size + v_head_size)`
/// MACs, so one allocation is a rounding error against it. Retention only ever
/// mattered for the many-short-rows case, which is prefill, and prefill
/// `kv_seq` is under the cap on every production shape measured.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
const MAX_RETAINED_ROW_SCORES: usize = 8192;

#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
thread_local! {
    /// Softmax scratch for one attention row, reused across rows on this thread.
    ///
    /// Taken out of the slot and put back rather than borrowed across the body.
    /// A `RefCell` borrow held across `sdpa_simd_row` would panic if this thread
    /// ever ran a second row re-entrantly -- which the decode pool explicitly
    /// permits, since it degrades a nested dispatch to inline execution. Moving
    /// the buffer makes the nested call allocate its own instead of aborting the
    /// forward pass.
    static ROW_SCORES: std::cell::Cell<Vec<f32>> = const { std::cell::Cell::new(Vec::new()) };
}

/// Runs `f` with this thread's score scratch, returning it to the slot only if
/// it is still within [`MAX_RETAINED_ROW_SCORES`].
///
/// One scratch per worker rather than per row: the score vector is `kv_seq`
/// floats, and at decode-with-long-past shapes that is a multi-kilobyte
/// allocation that would otherwise land in the hot loop once per output row.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
fn with_row_scores<R>(f: impl FnOnce(&mut Vec<f32>) -> R) -> R {
    let mut scores = ROW_SCORES.with(std::cell::Cell::take);
    let out = f(&mut scores);
    if scores.capacity() <= MAX_RETAINED_ROW_SCORES {
        ROW_SCORES.with(|slot| slot.set(scores));
    }
    out
}

/// Elements this thread currently retains in [`ROW_SCORES`].
#[cfg(all(
    test,
    any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")
))]
fn retained_row_scores() -> usize {
    ROW_SCORES.with(|slot| {
        let scores = slot.take();
        let held = scores.capacity();
        slot.set(scores);
        held
    })
}

/// Smallest number of output rows worth handing to another thread, or `None` to
/// run [`sdpa_f32_simd`] serially.
///
/// Pure, and deliberately blind to which executor will serve the fan-out or how
/// wide it is: grain policy is the part most likely to be wrong, and this way it
/// is testable without threads. It also means calling it cannot *construct* a
/// pool -- asking `task_runtime::width()` here would build the native pool even
/// on the decode route, which does not use it.
///
/// So this answers only "is there enough work to be worth splitting, and at what
/// grain". Whether a split actually happens is the executor's call, and both
/// executors already refuse the degenerate cases:
/// [`crate::task_runtime::plan_tasks`] runs serially at width 1 or when the
/// grain admits fewer than two tasks, and
/// [`crate::kernels::matmul_nbits::decode_parallel_output_row_blocks`] runs
/// inline at one worker or one row.
///
/// `work_per_row` is `kv_seq * (head_size + v_head_size)` — the per-row
/// multiply-accumulate count, counting the `Q·Kᵀ` dot over `head_size` and the
/// `P·V` AXPY over `v_head_size` for each of `kv_seq` keys.
///
/// `rows < 2` is not a threshold but an impossibility: a task is a whole number
/// of rows, so a single row cannot be split however large it is.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
fn sdpa_rows_per_task(rows: usize, work_per_row: usize) -> Option<usize> {
    if rows < 2 || work_per_row == 0 {
        return None;
    }
    if rows.saturating_mul(work_per_row) < MIN_PARALLEL_SDPA_WORK {
        return None;
    }
    Some(MIN_SDPA_WORK_PER_TASK.div_ceil(work_per_row).max(1))
}

/// One output row of [`sdpa_f32_simd`]: `Y[b, head, i, :]` for the flattened
/// row index `row = (b * num_heads + head) * q_seq + i`.
///
/// The body is the serial loop's body, unchanged and in the same order, so the
/// result does not depend on how the rows are partitioned. `scores` is caller-
/// owned scratch, resized on first use and reused for every later row.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn sdpa_simd_row<const WINDOWED: bool>(
    row: usize,
    t: &SdpaTensors,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    mask: &dyn KeyMask,
    combined_scale: f32,
    heads_per_kv: usize,
    scores: &mut Vec<f32>,
    y_row: &mut [f32],
    bounds: &[(usize, usize)],
) {
    let SdpaTensors {
        q,
        k,
        v,
        num_heads,
        num_kv_heads,
        q_seq,
        kv_seq,
        head_size,
        v_head_size,
        ..
    } = *t;

    // `Q` and `Y` share the `[b, head, q_seq, *]` layout, so the flat row index
    // addresses both directly; only the bias/mask hooks and the KV head need the
    // decomposed coordinates.
    let i = row % q_seq;
    let head = (row / q_seq) % num_heads;
    let b = row / (q_seq * num_heads);
    let kv_n = head / heads_per_kv;

    let (begin, end) = if WINDOWED {
        bounds[b * q_seq + i]
    } else {
        (0, kv_seq)
    };
    scores.resize(end - begin, 0.0);

    let q_base = row * head_size;
    let q_slice = &q[q_base..q_base + head_size];

    // scores[j] = combined_scale * dot(Q, K_j) [+softcap] + bias + mask
    for (idx, sc) in scores.iter_mut().enumerate() {
        let j = begin + idx;
        let k_base = ((b * num_kv_heads + kv_n) * kv_seq + j) * head_size;
        let mut s = dot_f32(q_slice, &k[k_base..k_base + head_size]) * combined_scale;
        if let Some(softcap) = cfg.softcap {
            s = softcap * (s / softcap).tanh();
        }
        s += bias.at(b, head, i, j);
        s += mask.at(b, i, j);
        if cfg.causal && (j as i64) > cfg.past_seq as i64 + i as i64 {
            s = cfg.causal_fill;
        }
        *sc = s;
    }

    softmax_in_place(scores, SoftmaxExp::F32);

    // context: Y[i] = sum_j(probs[j] * V[j, :]) via NEON AXPY
    y_row.fill(0.0);
    for (idx, &probability) in scores.iter().enumerate() {
        if probability == 0.0 {
            continue;
        }
        let v_base = ((b * num_kv_heads + kv_n) * kv_seq + begin + idx) * v_head_size;
        axpy_f32(y_row, probability, &v[v_base..v_base + v_head_size]);
    }
}

/// Byte-exact scalar SDPA reference — the oracle the parity goldens pin.
///
/// See the module docs for the exact numerical sequence; it is a bit-for-bit
/// factoring of the standalone MHA loop and is retained unchanged so the
/// tolerance tests (and the fast path) have a fixed reference to check against.
pub fn sdpa_f32_scalar(
    t: &SdpaTensors,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    mask: &dyn KeyMask,
    y: &mut [f32],
    mut qk: Option<QkCapture>,
) {
    let SdpaTensors {
        q,
        k,
        v,
        batch,
        num_heads,
        num_kv_heads,
        q_seq,
        kv_seq,
        head_size,
        v_head_size,
    } = *t;

    debug_assert_eq!(q.len(), batch * num_heads * q_seq * head_size);
    debug_assert_eq!(k.len(), batch * num_kv_heads * kv_seq * head_size);
    debug_assert_eq!(v.len(), batch * num_kv_heads * kv_seq * v_head_size);
    debug_assert_eq!(y.len(), batch * num_heads * q_seq * v_head_size);
    debug_assert!(num_kv_heads > 0 && num_heads.is_multiple_of(num_kv_heads));

    // Query heads per kv head (GQA/MQA sharing factor; 1 for plain MHA).
    let heads_per_kv = num_heads / num_kv_heads;

    // Score-scale placement.
    let (post_scale, operand_scale) = match cfg.scale {
        ScaleMode::PostDot(s) => (s, 1.0f32),
        ScaleMode::SplitSqrt(s) => (1.0f32, s.sqrt()),
    };

    let mut scores = vec![0.0f32; kv_seq];
    for b in 0..batch {
        for n in 0..num_heads {
            let kv_n = n / heads_per_kv;
            for i in 0..q_seq {
                let q_base = ((b * num_heads + n) * q_seq + i) * head_size;
                let cap_base = ((b * num_heads + n) * q_seq + i) * kv_seq;
                // scores[j] = scale·(Q·Kᵀ) [+softcap] + bias + mask [→ causal].
                for (j, sc) in scores.iter_mut().enumerate() {
                    let k_base = ((b * num_kv_heads + kv_n) * kv_seq + j) * head_size;
                    let mut acc = 0.0f32;
                    for p in 0..head_size {
                        acc += (q[q_base + p] * operand_scale) * (k[k_base + p] * operand_scale);
                    }
                    let mut s = acc * post_scale;
                    if let Some(cap) = qk.as_mut()
                        && cap.stage == QkCaptureStage::PostScale
                    {
                        cap.scores[cap_base + j] = s;
                    }
                    if let Some(softcap) = cfg.softcap {
                        s = softcap * (s / softcap).tanh();
                    }
                    if let Some(cap) = qk.as_mut()
                        && cap.stage == QkCaptureStage::PostSoftcap
                    {
                        cap.scores[cap_base + j] = s;
                    }
                    s += bias.at(b, n, i, j);
                    s += mask.at(b, i, j);
                    if cfg.causal && (j as i64) > cfg.past_seq as i64 + i as i64 {
                        s = cfg.causal_fill;
                    }
                    *sc = s;
                }

                if let Some(cap) = qk.as_mut() {
                    match cap.stage {
                        QkCaptureStage::PreSoftmax => {
                            cap.scores[cap_base..cap_base + kv_seq].copy_from_slice(&scores);
                        }
                        QkCaptureStage::LogNormalizer => {
                            // Use the exact reduction of the ordinary tensor path,
                            // including its NaN, infinity and accumulation rules.
                            use super::reduce_ops::{ContiguousReduceOp, reduce_last_axis_slice};
                            cap.scores[(b * num_heads + n) * q_seq + i] = if scores.is_empty() {
                                f32::NEG_INFINITY
                            } else {
                                reduce_last_axis_slice(ContiguousReduceOp::LogSumExp, &scores)
                            };
                        }
                        _ => {}
                    }
                }

                // Numerically-stable softmax (subtract row max, matching ORT's
                // MlasComputeSoftmax and this crate's softmax kernel). A fully
                // masked row (every score `-inf`) yields a zero row rather than
                // NaN — matching ORT's guarded softmax. Fills that stay finite
                // (e.g. MHA's `f32::MIN`) never trigger this branch, so MHA's
                // numerics are unchanged.
                softmax_in_place(&mut scores, SoftmaxExp::F32);

                if let Some(cap) = qk.as_mut()
                    && cap.stage == QkCaptureStage::PostSoftmax
                {
                    cap.scores[cap_base..cap_base + kv_seq].copy_from_slice(&scores);
                }

                // context = probs · V.
                let y_base = ((b * num_heads + n) * q_seq + i) * v_head_size;
                for c in 0..v_head_size {
                    let mut acc = 0.0f32;
                    for (j, &p) in scores.iter().enumerate() {
                        let v_idx = ((b * num_kv_heads + kv_n) * kv_seq + j) * v_head_size + c;
                        acc += p * v[v_idx];
                    }
                    y[y_base + c] = acc;
                }
            }
        }
    }
}

/// A masked score can still propagate NaNs through addition, and zero
/// probability times a nonfinite value is NaN. Keep the original computation
/// if the dot product or its scaling could overflow or an input is nonfinite.
#[cfg(any(target_os = "macos", target_os = "ios", test))]
fn finite_attention_products(t: &SdpaTensors, scale: f32) -> bool {
    // Positive float bit patterns are ordered, including infinities and
    // NaNs above the largest finite value. Integer max allows SIMD reduction.
    let peak = |data: &[f32]| {
        f32::from_bits(
            data.iter()
                .map(|x| x.to_bits() & 0x7fff_ffff)
                .max()
                .unwrap_or(0),
        )
    };
    let q = peak(t.q) as f64;
    let k = peak(t.k) as f64;
    let scale = f64::from(scale.abs());
    // Include unscaled operands and allow room for intermediate rounding.
    scale.is_finite()
        && q.is_finite()
        && k.is_finite()
        && q.max(1.) * k.max(1.) * scale.max(1.) * (t.head_size as f64) < f64::from(f32::MAX) / 2.
        && peak(t.v).is_finite()
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(miri)))]
fn fits_accelerate(t: &SdpaTensors) -> bool {
    t.batch > 0
        && t.num_heads > 0
        && [t.q_seq, t.kv_seq, t.head_size, t.v_head_size]
            .into_iter()
            .all(|dim| dim > 0 && i32::try_from(dim).is_ok())
}

/// A packed BSHD destination interleaves heads at each token. Each worker
/// writes one column group of the full hidden width through SGEMM's ldc.
#[cfg(all(any(target_os = "macos", target_os = "ios"), not(miri)))]
pub(super) fn try_sdpa_bshd(
    t: &SdpaTensors,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    out: &mut [std::mem::MaybeUninit<f32>],
) -> bool {
    if !fits_accelerate(t) || i32::try_from(t.num_heads.saturating_mul(t.v_head_size)).is_err() {
        return false;
    }
    accelerate_products(
        t,
        cfg,
        bias,
        &NoMask,
        DenseOutput::Fresh(out),
        ProductLayout::Bshd,
    );
    true
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[derive(Clone, Copy)]
enum ProductLayout {
    Bhsd,
    #[cfg(not(miri))]
    Bshd,
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn sdpa_f32_accelerate(
    t: &SdpaTensors,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    mask: &dyn KeyMask,
    y: DenseOutput<'_>,
) {
    accelerate_products(t, cfg, bias, mask, y, ProductLayout::Bhsd);
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod apple_blas {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        pub(super) fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }
    pub(super) const CBLAS_ROW_MAJOR: i32 = 101;
    pub(super) const CBLAS_NO_TRANS: i32 = 111;
    pub(super) const CBLAS_TRANS: i32 = 112;
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn accelerate_products(
    t: &SdpaTensors,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    mask: &dyn KeyMask,
    y: DenseOutput<'_>,
    layout: ProductLayout,
) {
    use rayon::prelude::*;

    #[cfg(test)]
    SDPA_ACCELERATE_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    use apple_blas::*;

    let SdpaTensors {
        q,
        k,
        v,
        batch,
        num_heads,
        num_kv_heads,
        q_seq,
        kv_seq,
        head_size,
        v_head_size,
    } = *t;

    debug_assert_eq!(q.len(), batch * num_heads * q_seq * head_size);
    debug_assert_eq!(k.len(), batch * num_kv_heads * kv_seq * head_size);
    debug_assert_eq!(v.len(), batch * num_kv_heads * kv_seq * v_head_size);
    let y_len = match &y {
        DenseOutput::Initialized(v) => v.len(),
        DenseOutput::Fresh(v) => v.len(),
    };
    assert_eq!(
        Some(y_len),
        batch
            .checked_mul(num_heads)
            .and_then(|n| n.checked_mul(q_seq))
            .and_then(|n| n.checked_mul(v_head_size))
    );
    debug_assert!(num_kv_heads > 0 && num_heads.is_multiple_of(num_kv_heads));

    let heads_per_kv = num_heads / num_kv_heads;

    let alpha = match cfg.scale {
        ScaleMode::PostDot(s) => s,
        ScaleMode::SplitSqrt(s) => s,
    };

    // Keep the original K/V head strides. Only shrink the two matrix
    // products and their intermediate score buffer.
    let capacity = kv_seq;
    // Scan the mask once for all heads. Early queries in a causal prompt
    // can omit keys from both products. On Apple Silicon an extra GEMM
    // pair only paid off above roughly 8K skipped scores per head.
    const BLOCK: usize = 64;
    const PAIR_COST: usize = 8192;
    let mut prefixes = Vec::new();
    let mut rows = q_seq;
    let mut kv_seq = capacity;
    if q_seq > 1 && !cfg.causal && mask.is_identity() && cfg.softcap.is_none() {
        let width = |range| bias.key_prefix(capacity, range).clamp(1, capacity);
        // Even removing every key in each full block cannot pay for the
        // extra pairs when the cache is narrow.
        if q_seq <= BLOCK || capacity <= PAIR_COST / BLOCK {
            kv_seq = width(0..q_seq);
        } else {
            prefixes.reserve(q_seq.div_ceil(BLOCK));
            for start in (0..q_seq).step_by(BLOCK) {
                prefixes.push(width(start..(start + BLOCK).min(q_seq)));
            }
            kv_seq = *prefixes.iter().max().unwrap();
            let saved: usize = prefixes
                .iter()
                .enumerate()
                .map(|(i, &w)| (q_seq - i * BLOCK).min(BLOCK) * (kv_seq - w))
                .sum();
            if saved > (prefixes.len() - 1) * PAIR_COST {
                rows = BLOCK;
            }
        }
        if (rows < q_seq || kv_seq < capacity) && !finite_attention_products(t, alpha) {
            rows = q_seq;
            kv_seq = capacity;
        }
    }

    let tile_v = q_seq * v_head_size;
    let total_heads = batch * num_heads;
    let output_stride = match layout {
        ProductLayout::Bhsd => v_head_size,
        #[cfg(not(miri))]
        ProductLayout::Bshd => num_heads * v_head_size,
    };
    let score_count = rows
        .checked_mul(kv_seq)
        .expect("attention score size overflow");
    let head_body = |bh: usize, y_tile: *mut f32| {
        let b = bh / num_heads;
        let n = bh % num_heads;
        let kv_n = n / heads_per_kv;

        let q_off = ((b * num_heads + n) * q_seq) * head_size;
        let k_off = ((b * num_kv_heads + kv_n) * capacity) * head_size;
        let v_off = ((b * num_kv_heads + kv_n) * capacity) * v_head_size;
        let q_tile = &q[q_off..q_off + q_seq * head_size];
        let k_tile = &k[k_off..k_off + kv_seq * head_size];
        let v_tile = &v[v_off..v_off + kv_seq * v_head_size];

        let run_head = |logits: &mut Vec<f32>| {
            logits.clear();
            logits.reserve(score_count);
            for start in (0..q_seq).step_by(rows) {
                let count = rows.min(q_seq - start);
                let kv_seq = if rows == q_seq {
                    kv_seq
                } else {
                    prefixes[start / rows]
                };
                let q_block = &q_tile[start * head_size..(start + count) * head_size];
                logits.clear();
                // SAFETY: Q and K span the dense input tiles above. With beta
                // zero SGEMM initializes all count × kv_seq reserved scores
                // without reading their prior contents. Dimensions fit BLAS i32.
                unsafe {
                    cblas_sgemm(
                        CBLAS_ROW_MAJOR,
                        CBLAS_NO_TRANS,
                        CBLAS_TRANS,
                        count as i32,
                        kv_seq as i32,
                        head_size as i32,
                        alpha,
                        q_block.as_ptr(),
                        head_size as i32,
                        k_tile.as_ptr(),
                        head_size as i32,
                        0.0,
                        logits.as_mut_ptr(),
                        kv_seq as i32,
                    );
                    logits.set_len(count * kv_seq);
                }

                // Per-row epilogue: softcap → bias → mask → causal → softmax.
                for (local, row) in logits.chunks_exact_mut(kv_seq).enumerate() {
                    let i = start + local;
                    if let Some(softcap) = cfg.softcap {
                        for score in &mut *row {
                            *score = softcap * (*score / softcap).tanh();
                        }
                    }
                    if !bias.is_identity() {
                        bias.add_row(b, n, i, row);
                    }
                    if !mask.is_identity() {
                        for (j, score) in row.iter_mut().enumerate() {
                            *score += mask.at(b, i, j);
                        }
                    }
                    if cfg.causal {
                        let end = cfg.past_seq.saturating_add(i).saturating_add(1).min(kv_seq);
                        row[end..].fill(cfg.causal_fill);
                    }

                    softmax_in_place(row, SoftmaxExp::F32);
                }

                // SAFETY: each worker exclusively owns v_head_size adjacent
                // columns per row. These count rows lie within its q_seq rows.
                // beta=0 fully initializes those columns without reading Y.
                unsafe {
                    cblas_sgemm(
                        CBLAS_ROW_MAJOR,
                        CBLAS_NO_TRANS,
                        CBLAS_NO_TRANS,
                        count as i32,
                        v_head_size as i32,
                        kv_seq as i32,
                        1.0,
                        logits.as_ptr(),
                        kv_seq as i32,
                        v_tile.as_ptr(),
                        v_head_size as i32,
                        0.0,
                        y_tile.add(start * output_stride),
                        output_stride as i32,
                    );
                }
            }
        };

        if q_seq == 1 {
            with_row_scores(run_head);
        } else {
            run_head(&mut Vec::new());
        }
    };

    // A single query makes BHSD and BSHD identical contiguous head tiles.
    // Crossing the per-head BLAS threshold does not make a whole call worth
    // waking a second worker pool. Use the SIMD path's aggregate work gate
    // and CPU task runtime, preserving explicit decode scopes below.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
    if q_seq == 1 && !crate::kernels::matmul_nbits::decode_pool_active() {
        let work = kv_seq.saturating_mul(head_size.saturating_add(v_head_size));
        let grain = sdpa_rows_per_task(total_heads, work).unwrap_or(total_heads);
        match y {
            DenseOutput::Initialized(out) => {
                crate::task_runtime::chunks_mut(out, tile_v, grain, |bh, tile| {
                    head_body(bh, tile.as_mut_ptr());
                });
            }
            DenseOutput::Fresh(out) => {
                crate::task_runtime::chunks_mut(out, tile_v, grain, |bh, tile| {
                    head_body(bh, tile.as_mut_ptr().cast());
                });
            }
        }
        return;
    }

    #[cfg(not(miri))]
    if let ProductLayout::Bshd = layout {
        let base = match y {
            DenseOutput::Fresh(out) => out.as_mut_ptr().cast::<f32>(),
            DenseOutput::Initialized(out) => out.as_mut_ptr(),
        };
        let dst = crate::strided::SyncMutPtr(base);
        crate::kernels::matmul_nbits::decode_parallel_index_tasks(total_heads, |bh| {
            let batch_start = (bh / num_heads) * q_seq * output_stride;
            let column = (bh % num_heads) * v_head_size;
            // SAFETY: exact output length was checked above. Different batches
            // have separate slabs and each head owns distinct columns in every
            // row. The synchronous scope joins before the output is released.
            head_body(bh, unsafe { dst.as_ptr().add(batch_start + column) });
        });
        return;
    }

    // The persistent decode pool accepts initialized slices. Keep its
    // existing scheduling and let Rayon write fresh prefill tiles directly.
    if crate::kernels::matmul_nbits::decode_pool_active() {
        crate::kernels::matmul_nbits::decode_parallel_output_row_blocks(
            y.initialized(),
            tile_v,
            total_heads,
            |bh, tile| head_body(bh, tile.as_mut_ptr()),
        );
        return;
    }
    match y {
        DenseOutput::Initialized(out) => out
            .par_chunks_mut(tile_v)
            .enumerate()
            .for_each(|(bh, tile)| head_body(bh, tile.as_mut_ptr())),
        DenseOutput::Fresh(out) => out
            .par_chunks_mut(tile_v)
            .enumerate()
            .for_each(|(bh, tile)| head_body(bh, tile.as_mut_ptr().cast())),
    }
}

#[cfg(test)]
mod tests;

mod dense_inputs_tests;
mod floating_workspace_tests;
use super::*;
use crate::kernels::testutil::PreparedTestKernel;
use crate::test_support::{
    STATUS_ACCESS_VIOLATION, child_status_detail, is_environmental_access_violation_crash,
};

fn with_dense_inputs<R>(
    kernel: &MatMulNBitsKernel,
    packed: &TensorView,
    scales: &TensorView,
    zero_points: Option<&TensorView>,
    groups: Option<&TensorView>,
    consume: impl FnOnce(&mut DenseInputWorkspace<'_, '_>) -> Result<R>,
) -> Result<R> {
    let sources =
        super::dense_inputs::DenseInputSources::new(kernel, packed, scales, zero_points, groups)?;
    let layout = nxrt_ep_api::WorkspaceLayout::new(sources.regions()?)?;
    let mut backing = vec![0u128; layout.bytes().div_ceil(16)];
    let view = (layout.bytes() != 0).then(|| {
        WorkspaceView::new(
            nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
            layout.bytes(),
        )
    });
    // SAFETY: test fixture lends live aligned exclusive Host backing.
    let lanes = unsafe {
        super::super::decoded_projection::ProjectionScratch::bind_layout(
            "test dense input workspace",
            layout,
            view,
        )?
    };
    consume(&mut DenseInputWorkspace::new(&sources, lanes))
}

fn test_dense_weight(
    kernel: &MatMulNBitsKernel,
    packed: &TensorView,
    scales: &TensorView,
    zero_points: Option<&TensorView>,
    groups: Option<&TensorView>,
    can_prepack: bool,
    layout: WeightLayout,
) -> Result<Option<Arc<GrantedWeight>>> {
    with_dense_inputs(kernel, packed, scales, zero_points, groups, |sources| {
        kernel.load_dense_weight(sources, can_prepack, layout)
    })
}

/// Take the dispatch-probe lock for the duration of a test that reads or
/// perturbs a `*_TEST_CALLS` counter. See `DISPATCH_PROBE_LOCK`.
fn lock_dispatch_probe() -> std::sync::MutexGuard<'static, ()> {
    DISPATCH_PROBE_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Keeps the lock complete as tests are added.
///
/// A `Mutex` only serialises threads that take it, so locking the
/// *observers* is worthless unless every concurrent *perturber* locks too.
/// Auditing that by hand is exactly the kind of thing that rots: the
/// original failure was on a lane where `arm64_kai_sdot_direct_enabled()`
/// is on, so tests that merely call `execute` reach a probed route without
/// naming it.
///
/// This walks this module's own source and requires every `#[test]` that
/// can move a probe counter -- directly, or through a helper that does --
/// to take the lock. It is pure text analysis, so it holds on every target
/// including the aarch64 lanes this host cannot execute.
#[test]
fn every_probe_perturbing_test_takes_the_dispatch_lock() {
    const SOURCE: &str = concat!(
        include_str!("execution.rs"),
        "\n",
        include_str!("thread_budget.rs"),
        "\n",
        include_str!("decode_pool.rs"),
        "\n",
        include_str!("packing_kai.rs"),
        "\n",
        include_str!("packing_n16.rs"),
        "\n",
        include_str!("borrowed.rs"),
        "\n",
        include_str!("affine_blocks.rs"),
        "\n",
        include_str!("int4_dot.rs"),
        "\n",
        include_str!("integer_gemv.rs"),
        "\n",
        include_str!("gemv.rs"),
        "\n",
        include_str!("../matmul_nbits.rs"),
        "\n",
        include_str!("tests.rs"),
        include_str!("tests/fixtures.rs"),
        include_str!("tests/references.rs"),
        include_str!("tests/subprocess.rs"),
        include_str!("tests/topology.rs"),
        "\n",
        include_str!("tests/affinity.rs"),
        "\n",
        include_str!("tests/int4.rs"),
        "\n",
        include_str!("tests/floating_workspace_tests.rs"),
        "\n",
        include_str!("tests/parity.rs"),
        "\n",
        include_str!("tests/arithmetic.rs"),
        "\n",
        include_str!("tests/thread_policy.rs"),
        "\n",
        include_str!("tests/int8.rs"),
        "\n",
        include_str!("tests/workspace.rs"),
        "\n",
        include_str!("tests/dot.rs"),
        "\n",
        include_str!("tests/x86_oracle.rs"),
        "\n",
        include_str!("tests/placement.rs"),
        "\n",
        include_str!("tests/dense_inputs_tests.rs"),
        "\n",
        include_str!("tests/decode.rs"),
        "\n",
        include_str!("tests/accuracy.rs"),
        "\n",
        include_str!("tests/prefill.rs"),
        "\n",
        include_str!("tests/retention.rs"),
        "\n",
        include_str!("tests/packing.rs")
    );
    // Entry points that reach a probe counter indirectly, through dispatch
    // rather than by incrementing one themselves. These cannot be derived
    // from a `fetch_add` and so are still named by hand.
    const PERTURBS_INDIRECT: [&str; 2] = [".execute_prepared(", ".execute_in_context("];

    // Every production function that increments a probe counter, derived
    // from the source rather than listed by hand.
    //
    // This was a hand-written list, and it was wrong twice in a row: it
    // named `kai_sdot_matmul_m1` but not `int4_matmul_m1` or
    // `n16_sdot_matmul_m1`, and when those two were added by hand it still
    // missed `n16_sdot_u8_i16_matmul_m1` -- a *second* incrementer of the
    // same counter, which no substring of the first one matches. Each
    // omission was invisible because a perturber only matters once
    // something observes what it perturbs, so the guard stayed green while
    // the hole stayed open.
    //
    // Deriving the set makes that failure mode structural rather than
    // clerical: a new `fetch_add` on a probe counter joins this list by
    // existing.
    let production = SOURCE
        .split_once("\nmod tests;")
        .expect("this module defines `mod tests`")
        .0;
    let mut derived: Vec<String> = Vec::new();
    let mut current_fn: Option<String> = None;
    for line in production.lines() {
        // Strip modifiers before looking for `fn`. Matching only a bare
        // `fn ` would be blind to `pub fn`, `unsafe fn`, `const fn` and
        // friends -- and the SIMD inner kernels next door to the counted
        // functions (`kai_sdot_matmul_m1_neon_dot`,
        // `n16_sdot_matmul_m1_neon_dot`, `n16_sdot_u8_i16_matmul_m1_neon_dot`)
        // are all `unsafe fn`, which makes a counter added inside one of
        // them the natural next mistake. An unrecognised header does not
        // merely drop that site: it charges it to whatever function was
        // last seen, which is worse than missing it because the derived
        // list still looks populated.
        let mut header = line.trim_start();
        while let Some(rest) = [
            "pub(crate) ",
            "pub(super) ",
            "pub ",
            "unsafe ",
            "async ",
            "const ",
            "extern ",
        ]
        .iter()
        .find_map(|kw| header.strip_prefix(kw))
        {
            header = rest;
        }
        if let Some(rest) = header.strip_prefix("fn ") {
            current_fn = Some(
                rest.chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect(),
            );
        }
        let code = line.split_once("//").map_or(line, |(code, _)| code);
        let increments = code.contains("_TEST_CALLS.fetch_add")
            || code.contains("_TEST_HITS.fetch_add")
            || code.contains("_TEST_DISPATCHES.fetch_add");
        if increments {
            let name = current_fn.as_ref().expect(
                "a probe counter is incremented before any recognised `fn` header, so the \
                     header parser is broken and every attribution below it is charged to the \
                     wrong function",
            );
            let pattern = format!("{name}(");
            if !derived.contains(&pattern) {
                derived.push(pattern);
            }
        }
    }
    // Pin the whole set, not a floor. "At least N" tolerates exactly the
    // failure this derivation exists to prevent: one site misattributed to
    // a neighbouring function keeps the count intact while silently
    // guarding the wrong name. If this list needs editing, a probe counter
    // moved -- check that whatever observes it still locks.
    let mut expected: Vec<String> = [
        "execute_with_float_workspace(",
        "try_int8_prefill_gebp(",
        "with_decode_pool_lazy(",
        "parallel_output_rows_repeated(",
        "int4_matmul_m1(",
        "kai_sdot_matmul_m1(",
        "n16_sdot_matmul_m1(",
        "n16_sdot_u8_i16_matmul_m1(",
    ]
    .iter()
    .map(|name| (*name).to_string())
    .collect();
    expected.sort();
    let mut found = derived.clone();
    found.sort();
    assert_eq!(
        found, expected,
        "the set of functions incrementing a dispatch-probe counter changed; each one must \
             stay reachable-checked, so update this list deliberately rather than loosening it"
    );
    let perturb_patterns: Vec<&str> = PERTURBS_INDIRECT
        .iter()
        .copied()
        .chain(derived.iter().map(String::as_str))
        .collect();

    // (name, is_test, body) for every fn declared in the tests module.
    let tests_module = SOURCE
        .split_once("\nmod tests;")
        .expect("this module defines `mod tests`")
        .1;
    let mut functions: Vec<(String, bool, String)> = Vec::new();
    let mut pending_test_attr = false;
    let mut current: Option<(String, bool, String)> = None;
    for line in tests_module.lines() {
        if let Some(rest) = line
            .strip_prefix("fn ")
            .or_else(|| line.strip_prefix("pub(super) fn "))
        {
            if let Some(done) = current.take() {
                functions.push(done);
            }
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            current = Some((name, pending_test_attr, String::new()));
            pending_test_attr = false;
            continue;
        }
        if line.trim() == "#[test]" {
            pending_test_attr = true;
        }
        if let Some((_, _, body)) = current.as_mut() {
            body.push_str(line);
            body.push('\n');
        }
    }
    if let Some(done) = current.take() {
        functions.push(done);
    }
    assert!(
        functions.len() > 100,
        "source walk found only {} functions, so the parser is broken and this test proves \
             nothing",
        functions.len()
    );

    // Match on code only: a body that merely *mentions* `.execute_prepared(` in a
    // comment moves no counter, and forcing it to lock would make this
    // check obstruct unrelated work.
    let code_of = |body: &str| -> String {
        body.lines()
            .map(|line| line.split_once("//").map_or(line, |(code, _)| code))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let bodies: Vec<(String, bool, String)> = functions
        .iter()
        .map(|(name, is_test, body)| (name.clone(), *is_test, code_of(body)))
        .collect();

    // A body perturbs a counter if it calls something that moves one, or
    // if it moves one itself. The call-based half alone would miss a test
    // that pokes a counter directly instead of going through a dispatch
    // function -- two such tests exist, and they happen to lock today, so
    // the gap is latent rather than live. Close it anyway: "happens to be
    // correct" is what the hand-maintained list was.
    let touches_counter_directly = |body: &str| {
        ["_TEST_CALLS", "_TEST_HITS", "_TEST_DISPATCHES"]
            .iter()
            .any(|counter| {
                body.match_indices(counter).any(|(at, _)| {
                    let rest = &body[at..];
                    rest.contains(".fetch_add") || rest.contains(".store(")
                })
            })
    };
    let perturbs = |body: &str| {
        perturb_patterns
            .iter()
            .any(|pattern| body.contains(pattern))
            || touches_counter_directly(body)
    };
    // Helpers reach counters through helpers too, so close the set rather
    // than looking one level deep -- a two-level chain would otherwise slip
    // through exactly the check that is supposed to prevent it.
    let mut perturbing_helpers: Vec<&str> = bodies
        .iter()
        .filter(|(_, is_test, body)| !is_test && perturbs(body))
        .map(|(name, _, _)| name.as_str())
        .collect();
    loop {
        let grown: Vec<&str> = bodies
            .iter()
            .filter(|(name, is_test, body)| {
                !is_test
                    && !perturbing_helpers.contains(&name.as_str())
                    && perturbing_helpers
                        .iter()
                        .any(|helper| body.contains(&format!("{helper}(")))
            })
            .map(|(name, _, _)| name.as_str())
            .collect();
        if grown.is_empty() {
            break;
        }
        perturbing_helpers.extend(grown);
    }
    assert!(
        !perturbing_helpers.is_empty(),
        "no perturbing helpers found, so the helper arm of this check is vacuous"
    );

    let mut unlocked: Vec<&str> = Vec::new();
    let mut checked = 0usize;
    for (name, is_test, body) in &bodies {
        if !is_test {
            continue;
        }
        let reaches = perturbs(body)
            || perturbing_helpers
                .iter()
                .any(|helper| body.contains(&format!("{helper}(")));
        if !reaches {
            continue;
        }
        checked += 1;
        if !body.contains("lock_dispatch_probe()") {
            unlocked.push(name);
        }
    }
    assert!(
        checked > 20,
        "only {checked} perturbing tests found; the detector has stopped matching"
    );
    assert!(
        unlocked.is_empty(),
        "these tests can move a dispatch-probe counter without holding \
             DISPATCH_PROBE_LOCK, so a concurrent reachability test can be handed their \
             dispatch: {unlocked:?}"
    );
}

use crate::CpuExecutionProvider;
use crate::kernels::testutil::Owned;
use nxrt_ep_api::ExecutionProvider;
use nxrt_ir::{Attribute, Graph, NodeId, static_shape};
// Only the MLAS-gated packed-buffer accounting tests build a graph with an
// inline initializer, so these are unused (and `-D warnings` fatal) in the
// portable configuration.

use nxrt_loader::{Model, encode_model_proto};

#[cfg(any(target_os = "macos", target_os = "ios"))]
thread_local! {
    static LEGACY_APPLE_KN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static APPLE_NT_SUCCESSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(super) fn legacy_apple_kn_forced() -> bool {
    LEGACY_APPLE_KN.with(std::cell::Cell::get)
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(super) fn record_apple_nt_success() {
    APPLE_NT_SUCCESSES.with(|calls| calls.set(calls.get() + 1));
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn apple_nt_successes() -> usize {
    APPLE_NT_SUCCESSES.with(std::cell::Cell::get)
}
#[cfg(any(target_os = "macos", target_os = "ios"))]
struct AppleKnDiagnosticScope(bool);
#[cfg(any(target_os = "macos", target_os = "ios"))]
impl AppleKnDiagnosticScope {
    fn new(legacy: bool) -> Self {
        Self(LEGACY_APPLE_KN.with(|flag| flag.replace(legacy)))
    }
}
#[cfg(any(target_os = "macos", target_os = "ios"))]
impl Drop for AppleKnDiagnosticScope {
    fn drop(&mut self) {
        LEGACY_APPLE_KN.with(|flag| flag.set(self.0));
    }
}

#[derive(Clone, Copy)]
struct Int4Acc0RouteProbe {
    symmetric: usize,
    asymmetric: usize,
}

impl Int4Acc0RouteProbe {
    fn start() -> Self {
        Self {
            symmetric: BORROWED_INT4_SYMMETRIC_TEST_CALLS.load(Ordering::Relaxed),
            asymmetric: BORROWED_INT4_ASYMMETRIC_TEST_CALLS.load(Ordering::Relaxed),
        }
    }

    /// `symmetric` selects which borrowed counter proves the branch; the
    /// counters are global and shared with tests running in parallel, hence
    /// the strict-increase (`>`) comparisons rather than exact deltas.
    fn assert_fast_route(self, kernel: &MatMulNBitsKernel, symmetric: bool) {
        assert!(
            cached_dense_weight(kernel).is_none(),
            "constant-weight int4 accuracy_level=0 must not expand the weight to a resident f32 cache (#979)"
        );
        // Footprint, not field-emptiness (#1027). Asserting only that
        // `weight_nk` stays empty passes straight through the accounting
        // bug: the MLAS SQNBit route also leaves `weight_nk` empty while
        // holding a packed buffer ~2x the int4 bytes beside the mapped
        // weight. The memory plan budgets exactly the byte total this
        // function returns, so assert the route's real resident footprint.
        let accounted = planned_nbits_node_retained_bytes(
            kernel.bits,
            kernel.block_size,
            kernel.accuracy_level,
            kernel.n,
            kernel.k,
            !symmetric,
            false,
        );
        // Never the ~8x f32 expansion on either route (#979).
        assert_ne!(
            accounted,
            (kernel.n as u64) * (kernel.k as u64) * 4,
            "int4 accuracy_level=0 must never be accounted as the ~8x resident f32 expansion (#979)"
        );

        let borrowed_ran = if symmetric {
            BORROWED_INT4_SYMMETRIC_TEST_CALLS.load(Ordering::Relaxed) > self.symmetric
        } else {
            BORROWED_INT4_ASYMMETRIC_TEST_CALLS.load(Ordering::Relaxed) > self.asymmetric
        };

        assert!(
            borrowed_ran,
            "int4 accuracy_level=0 must route into the borrowed zero-copy path when MLAS has no kernel for it"
        );
        assert!(
            !prepack_cache_populated(kernel),
            "the borrowed path must borrow the packed inputs instead of building a weight cache (#979)"
        );
        // The borrowed zero-copy path holds no resident side buffer at all.
        assert_eq!(
            accounted, 0,
            "the borrowed zero-copy int4 path must account for no resident side buffer (#979)"
        );
    }
}

/// Reference copy of the PREVIOUS 512-bit int4 unpack (natural-order
/// activation, per-block `unpacklo/unpackhi` deinterleave + `inserti64x4`),
/// kept only in the test module to time the before/after delta of the
/// deinterleaved-activation unpack. Numerically identical to the current
/// kernel; used solely as the "before" baseline in
/// `int4_unpack_before_after_bench`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni,avx512vl")]
unsafe fn int4_dot_row_avx512vnni_old(
    activation: &[i8],
    packed_weight: &[u8],
    scales: &[f32],
    activation_scales: &[f32],
) -> f32 {
    use std::arch::x86_64::*;
    let low_mask = _mm_set1_epi8(0x0f);
    let block_weight = |block: usize| -> __m256i {
        // SAFETY: each block owns 16 packed bytes.
        let packed = unsafe { _mm_loadu_si128(packed_weight.as_ptr().add(block * 16).cast()) };
        let low = _mm_and_si128(packed, low_mask);
        let high = _mm_and_si128(_mm_srli_epi16(packed, 4), low_mask);
        _mm256_set_m128i(_mm_unpackhi_epi8(low, high), _mm_unpacklo_epi8(low, high))
    };
    let block_count = scales.len();
    let ones = _mm512_set1_epi8(1);
    let ones256 = _mm256_set1_epi8(1);
    let mut accumulator = _mm512_setzero_ps();
    for pair in 0..block_count / 2 {
        let b0 = pair * 2;
        let b1 = b0 + 1;
        let weight = _mm512_inserti64x4(
            _mm512_castsi256_si512(block_weight(b0)),
            block_weight(b1),
            1,
        );
        // SAFETY: two contiguous blocks own 64 activation bytes.
        let act = unsafe { _mm512_loadu_si512(activation.as_ptr().add(b0 * 32).cast()) };
        let wdot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), weight, act);
        let asum = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, act);
        let dot = _mm512_sub_epi32(wdot, _mm512_slli_epi32(asum, 3));
        let s0 = scales[b0] * activation_scales[b0];
        let s1 = scales[b1] * activation_scales[b1];
        let scale_vec = _mm512_set_ps(
            s1, s1, s1, s1, s1, s1, s1, s1, s0, s0, s0, s0, s0, s0, s0, s0,
        );
        accumulator = _mm512_add_ps(
            accumulator,
            _mm512_mul_ps(_mm512_cvtepi32_ps(dot), scale_vec),
        );
    }
    let mut value = _mm512_reduce_add_ps(accumulator);
    if block_count % 2 == 1 {
        let block = block_count - 1;
        let weight = block_weight(block);
        // SAFETY: the final block owns 32 activation bytes.
        let act = unsafe { _mm256_loadu_si256(activation.as_ptr().add(block * 32).cast()) };
        let wdot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), weight, act);
        let asum = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ones256, act);
        let dot = _mm256_sub_epi32(wdot, _mm256_slli_epi32(asum, 3));
        let block_scale = scales[block] * activation_scales[block];
        let scaled = _mm256_mul_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(block_scale));
        value += horizontal_sum_f32_256(scaled);
    }
    value
}

#[test]
fn matmulnbits_factory_rejects_external_prepacked_weight_layouts() {
    for packed_layout in [-1, 1, 2] {
        let (mut graph, node) = model_node(&[1, 16], &[1, 1, 8], &[1], None, &[1, 1], 16, 1, 16);
        graph
            .node_mut(node)
            .attributes_mut()
            .insert("weight_prepacked".into(), Attribute::Int(packed_layout));
        let model = Model::new(&graph);
        let error = CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 1)
            .err()
            .expect("external packed layouts must be rejected");
        let message = error.to_string();
        assert!(
            message.contains("must be 0")
                && message.contains(&format!("got {packed_layout}"))
                && message.contains("export standard MatMulNBits weights"),
            "{message}"
        );
    }
}

/// Which persistence policy the SPMD parity child runs under.
#[derive(Clone, Copy)]
enum SpmdParityMode {
    /// `=0`: the flat legacy path (baseline).
    Off,
    /// `=1` or unset: the persistent pool (the default).
    On,
    /// `=auto`: adaptive calibrated mode (warmup routes the fixture through
    /// the pool, so its bytes must still match the flat baseline).
    Adaptive,
}

impl SpmdParityMode {
    fn child_tag(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Adaptive => "auto",
        }
    }
}

fn parity_child_output_mode(mode: SpmdParityMode) -> Vec<u8> {
    let workers = parity_worker_count().to_string();
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command
        .arg("--exact")
        .arg("kernels::matmul_nbits::tests::spmd_real_int4_parity_subprocess")
        .arg("--nocapture")
        .arg("--test-threads=1")
        .env(SPMD_PARITY_CHILD_ENV, mode.child_tag())
        .env(DECODE_THREADS_ENV, &workers)
        .env("RAYON_NUM_THREADS", &workers)
        .env_remove(crate::decode_affinity::DECODE_AFFINITY_ENV);
    match mode {
        SpmdParityMode::On => {
            command.env(crate::decode_spmd::PERSISTENT_POOL_ENV, "1");
        }
        SpmdParityMode::Off => {
            // The OFF child sets `=0` to exercise the flat legacy path against
            // the pool children.
            command.env(crate::decode_spmd::PERSISTENT_POOL_ENV, "0");
        }
        SpmdParityMode::Adaptive => {
            // `=auto`: the adaptive calibrated mode. The pool is built and the
            // warmup step routes the fixture through it, so this exercises the
            // real adaptive entry point end-to-end.
            command.env(crate::decode_spmd::PERSISTENT_POOL_ENV, "auto");
        }
    }
    let persistent = matches!(mode, SpmdParityMode::On);
    let output = command.output().expect("run SPMD parity child process");
    assert!(
        output.status.success(),
        "SPMD parity child failed (persistent={persistent}, workers={workers}, status={}):\nstdout:\n{}\nstderr:\n{}",
        child_status_detail(&output.status),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("child output is UTF-8");
    let encoded = stdout
        .lines()
        .find_map(|line| {
            line.find(SPMD_PARITY_MARKER)
                .map(|index| &line[index + SPMD_PARITY_MARKER.len()..])
        })
        .expect("child emitted parity bytes");
    assert_eq!(encoded.len() % 2, 0);
    encoded
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let pair = std::str::from_utf8(pair).unwrap();
            u8::from_str_radix(pair, 16).unwrap()
        })
        .collect()
}

#[test]
fn spmd_real_int4_parity_subprocess() {
    let _probe = lock_dispatch_probe();
    let Ok(mode) = std::env::var(SPMD_PARITY_CHILD_ENV) else {
        return;
    };
    let persistent = mode == "on";
    let auto = mode == "auto";
    // The `on` (forced) and `auto` children both build the pool; only `off`
    // (`=0`) leaves it unbuilt.
    assert_eq!(
        crate::decode_spmd::pools().is_some(),
        persistent || auto,
        "the forced/auto children must build the persistent pool and the off child must not"
    );
    SPMD_TEST_DISPATCHES.store(0, std::sync::atomic::Ordering::Relaxed);
    let mut bytes = real_int4_decode_fixture_bytes();
    bytes.extend(refused_dense_decode_fixture_bytes());
    bytes.extend(compact_nbits_decode_fixture_bytes());
    if persistent || auto {
        // Forced always dispatches; `auto`'s warmup step routes the fixture's
        // single decode scope through the pool. Either way every real int4 op
        // must have been sharded across the persistent workers.
        assert!(
            SPMD_TEST_DISPATCHES.load(std::sync::atomic::Ordering::Relaxed) >= 6,
            "persistent/auto parity child did not route every real int4 op through SPMD"
        );
    }
    if persistent {
        // Self-verify the odd-worker coverage. On a single-node host the
        // requested (odd) worker count is used verbatim, so the uneven
        // remainder sharding path is genuinely exercised; assert that
        // explicitly to guard against a future clamp silently degrading it.
        // A multi-node host may rebalance/cap the split per node
        // (`split_workers`), so there we rely on the SPMD-routing assert
        // above plus the outer byte-parity check rather than a fixed count.
        let pool = crate::decode_spmd::pools().expect("ON child built the persistent pool");
        if pool.node_count() == 1 {
            let workers = pool.total_workers();
            assert_eq!(
                workers,
                parity_worker_count(),
                "single-node persistent pool must use the requested (unclamped) worker count"
            );
            if workers > 1 {
                assert!(
                    !workers.is_multiple_of(2),
                    "parity must run at an odd worker count to cover uneven row sharding"
                );
            }
        }
    }
    record_child_stage("spmd_parity", "body-complete");
    let encoded: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    println!("{SPMD_PARITY_MARKER}{encoded}");
    quiesce_pools_for_child_exit("spmd_parity");
}

/// The decode widths our published benchmark rows are labelled with.
///
/// [`spmd_real_int4_parity_subprocess`] already asserts requested ==
/// realized, but only ever at [`parity_worker_count`] -- the largest odd
/// count that fits the host, which is 15 on a 16-core box. That is
/// precisely the one width nobody benchmarks. Every `t=1/2/4/8/16` row we
/// publish carries a width label that, until this test, nothing verified:
/// the harness reports the value it *requested* via
/// `NXRT_CPU_DECODE_THREADS`, not the width the pool actually built.
const BENCHMARKED_DECODE_WIDTHS: [usize; 5] = [1, 2, 4, 8, 16];

/// Upper bound on the extra fully-subscribed probe width.
///
/// The probe asks for as many lanes as the process has allowed CPUs so the
/// dispatcher-reservation path is reached, but on a many-core host that
/// would spin up ~one worker per core just to read a count. Above this many
/// allowed CPUs, skip it rather than make it cheap-but-meaningless: a
/// partial request lands back in the no-op branch the probe exists to
/// avoid, which would be coverage in name only.
const SPMD_WIDTH_FULL_SUBSCRIPTION_CAP: usize = 32;

/// Marker prefix for the realized-width child's single report line.
const SPMD_WIDTH_MARKER: &str = "SPMD_REALIZED_WIDTH:";

/// Set on the realized-width child; its value is the requested width, or
/// [`SPMD_WIDTH_CHILD_DEFAULT`] to exercise the *default* resolver instead.
const SPMD_WIDTH_CHILD_ENV: &str = "NXRT_TEST_SPMD_REALIZED_WIDTH_CHILD";

/// Value of [`SPMD_WIDTH_CHILD_ENV`] that means "resolve the width yourself".
///
/// The child applies the exact CPU mask supplied through
/// [`SPMD_WIDTH_CHILD_MASK_ENV`] and then builds the pool with no explicit
/// width. See [`a_default_width_pool_obeys_runtime_masks_and_reservations`].
const SPMD_WIDTH_CHILD_DEFAULT: &str = "default";

/// Exact comma-separated CPU mask the default-width child must apply before
/// it constructs the pool.
const SPMD_WIDTH_CHILD_MASK_ENV: &str = "NXRT_TEST_SPMD_REALIZED_WIDTH_MASK";

/// Marker for a runtime topology premise that this host cannot express.
///
/// Written directly to stderr so it survives libtest capture on a passing
/// test, unlike `eprintln!`.
#[cfg(target_os = "linux")]
const AFFINITY_FIXTURE_SKIP_MARKER: &str = "NXRT_AFFINITY_FIXTURE_SKIPPED:";

/// Set on a realized-width child to make it misreport its own placement.
/// See [`placement_is_honest`] and
/// [`a_pool_that_misreports_its_placement_is_caught_end_to_end`].
const PLACEMENT_DISHONEST_ENV: &str = "NXRT_TEST_PLACEMENT_DISHONEST";

/// Attempts allowed for the realized-width child before a
/// `STATUS_ACCESS_VIOLATION` is treated as a real failure.
const SPMD_WIDTH_CHILD_MAX_ATTEMPTS: u32 = 3;

/// Grep anchor for a consumed environmental retry (#1745).
const ENVIRONMENTAL_RETRY_MARKER: &str = "NXRT_ENV_RETRY:";

/// Record that a bounded retry was consumed, in a way that survives a
/// *passing* test.
///
/// The obvious `eprintln!` does not. libtest captures the `print!`/
/// `eprintln!` family per test thread and replays it only when the test
/// *fails*, so a retry followed by a green run destroys its own evidence —
/// and that is exactly the case needed to estimate the environmental crash
/// rate. Measured, plain `cargo test`, two passing tests: an `eprintln!`
/// marker never appears while a direct `io::stderr()` marker does.
///
/// This matters more than it looks. With `max` attempts and a per-attempt
/// crash probability `p`, a lane only goes red when every attempt faults,
/// so the observed failure rate is `p^max` and the true rate is its
/// `max`th root — an observed 1-in-200 flake implies a per-attempt rate
/// near 17%. Retries do not merely hide the rate, they cube it, so the
/// number has to be recoverable from *green* runs or it is not recoverable
/// at all.
///
/// Best-effort by construction: a diagnostic must never fail a test, so
/// both the write and the flush discard their errors.
///
/// See [`a_consumed_retry_is_recorded_where_a_green_run_can_be_mined`].
fn record_environmental_retry(site: &str, detail: &str, attempt: u32, max: u32) {
    use std::io::Write;
    let mut err = std::io::stderr();
    let _ = writeln!(
        err,
        "{ENVIRONMENTAL_RETRY_MARKER} site={site} {detail} attempt={attempt} max={max}"
    );
    let _ = err.flush();
}

/// Set on the child half of
/// [`a_consumed_retry_is_recorded_where_a_green_run_can_be_mined`].
const RETRY_RECORD_CHILD_ENV: &str = "NXRT_TEST_RETRY_RECORD_CHILD";

/// Emitted by that child through `eprintln!` as the control arm.
const RETRY_RECORD_CAPTURED_CONTROL: &str = "NXRT_ENV_RETRY_CAPTURED_CONTROL:";

/// Child half: emits both forms and then *passes*.
#[test]
fn retry_record_child() {
    if std::env::var_os(RETRY_RECORD_CHILD_ENV).is_none() {
        return;
    }
    // Control arm: the macro form the retry sites used to use.
    eprintln!("{RETRY_RECORD_CAPTURED_CONTROL} control");
    record_environmental_retry("selftest", "case=probe", 1, 3);
}

/// A retry that is followed by a green run must still leave a trace.
///
/// This is the whole point of [`record_environmental_retry`]: the rate we
/// need for #1745 lives in runs that *passed* after retrying, so a record
/// that only survives failure records nothing we can use.
///
/// The child is deliberately spawned **without** `--nocapture`, because
/// capture is the thing under test, and it is asserted to have passed,
/// because libtest replays captured output for a *failing* test and would
/// otherwise hand us a false positive.
///
/// The control arm is what keeps this honest. If libtest ever stopped
/// capturing — or the child were spawned with `--nocapture` by mistake —
/// both markers would survive, the interesting assertion would hold for a
/// reason that has nothing to do with the fix, and the test would be
/// decorative. Asserting the `eprintln!` marker is *absent* means the test
/// fails rather than silently stops proving anything.
#[test]
fn a_consumed_retry_is_recorded_where_a_green_run_can_be_mined() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .arg("--exact")
        .arg("kernels::matmul_nbits::tests::retry_record_child")
        .arg("--test-threads=1")
        // libtest honours `RUST_TEST_NOCAPTURE` as well as `--nocapture`,
        // and `Command` inherits the parent environment. Without this a
        // developer running the suite with `RUST_TEST_NOCAPTURE=1` — a
        // legitimate way to watch test output — would disable capture in
        // the child, let the control marker through, and fail this test for
        // a reason unrelated to the fix. The premise has to be established
        // here rather than inherited.
        .env_remove("RUST_TEST_NOCAPTURE")
        .env(RETRY_RECORD_CHILD_ENV, "1")
        .output()
        .expect("run the retry-record child process");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        output.status.success(),
        "the retry-record child failed (status={}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        child_status_detail(&output.status)
    );
    assert!(
        stdout.contains("1 passed"),
        "the child must have PASSED for this to say anything about a green run; \
             libtest replays captured output on failure:\nstdout:\n{stdout}"
    );
    assert!(
        stderr.contains(ENVIRONMENTAL_RETRY_MARKER),
        "a consumed retry left no trace in a passing child, so the crash rate \
             behind {SPMD_WIDTH_CHILD_MAX_ATTEMPTS} attempts stays unmeasurable \
             (#1745):\nstderr:\n{stderr}"
    );
    assert!(
        !stderr.contains(RETRY_RECORD_CAPTURED_CONTROL)
            && !stdout.contains(RETRY_RECORD_CAPTURED_CONTROL),
        "the `eprintln!` control survived, so libtest is not capturing here and \
             this test proves nothing about surviving capture:\nstdout:\n{stdout}\n\
             stderr:\n{stderr}"
    );
}

/// What a realized-width child observed about the pool it built.
#[derive(Debug)]
struct RealizedWidth {
    requested: usize,
    available: usize,
    allowed: usize,
    nodes: usize,
    /// Compute participants reported by the pool. This includes the
    /// dispatcher only when it owns an inline shard.
    workers: usize,
    /// Resident worker threads spawned by the pool.
    spawned_workers: usize,
    /// Threads consuming CPU while an op is in flight: every spawned
    /// worker plus the inline dispatcher, whether or not it owns a shard.
    active_threads: usize,
    /// Physical cores covered by the worker and dispatcher affinity masks
    /// while a real pool dispatch is in flight.
    #[cfg(target_os = "linux")]
    active_physical_cores: Option<usize>,
    pool_built: bool,
    /// Physical cores covered by the child's allowed cpuset.
    cores: usize,
    /// Whether the workers' **planned** CPUs are on distinct physical cores.
    /// `None` when the pool is unpinned or the topology is unreadable, so
    /// there is no plan to check.
    ///
    /// This is the planner's output, not the machine's: it stays
    /// `Some(true)` on a build whose pinning reports success and does
    /// nothing. `realized` is the one that asks the kernel.
    planned_distinct_cores: Option<bool>,
    /// Which placement policy the child selected, as
    /// [`crate::decode_affinity::CorePlacement::as_str`].
    ///
    /// Reported so the sweep can say what it is measuring instead of
    /// assuming it. An assertion about *where* workers run is an assertion
    /// about this value, and one that does not name it is asserting a
    /// policy it never selected.
    placement_policy: String,
    /// The cpuset the child actually measured, so the parent can predict a
    /// layout for *that* set rather than for whatever it can see itself.
    /// Empty when the child could not read its own affinity.
    allowed_cpus: Vec<usize>,
    /// What the pool's workers *observed* about their own placement, as the
    /// wire code of [`crate::decode_spmd::RealizedPlacement`]. The blind-spot
    /// codes are distinct from `one-per-core`, so an unanswerable child can
    /// never be read as a placed one.
    realized: String,
    /// Whether the placement the pool *reports* is the placement the OS
    /// actually enforced, cross-checked against each worker's own observed
    /// mask. `None` when the question is unanswerable (no affinity query on
    /// this target, partially pinned pool, query failure). See
    /// [`placement_is_honest`].
    placement_honest: Option<bool>,
    /// Whether every worker carries an applied pin. Distinct from
    /// `planned_distinct_cores`, which answers `Some(false)` for a partially
    /// pinned pool and so cannot say whether the cross-check is even
    /// answerable.
    fully_pinned: bool,
    /// Whether every worker could read the affinity actually in force for
    /// it.
    ///
    /// Named for the mechanism it now uses. It was `proc_readable` when the
    /// cross-check scanned `/proc/self/task`; it is a per-thread
    /// `sched_getaffinity` / `GetThreadGroupAffinity` now, and keeping the
    /// old name would have left the parent's escape hatch below checking a
    /// host fact that no longer has anything to do with it.
    worker_masks_readable: bool,
    /// Whether the child successfully applied and read back the exact CPU
    /// mask requested by the parent before constructing the pool.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    affinity_mask_applied: bool,
    /// Attempts the parent consumed to obtain this report. `1` on a clean
    /// run; more means environmental crashes were retried away and this
    /// number is the only in-band trace of them (#1745).
    ///
    /// On non-Linux targets the only *field access* is the Linux invariant
    /// below, which `cfg` strips — and rustc's dead-code analysis
    /// deliberately ignores the derived `Debug` that carries this into every
    /// `{report:?}` assertion message. Without the `allow` the lanes that
    /// actually see this crash (Windows ARM64, Windows x86_64, macOS arm64,
    /// all built with `-D warnings`) fail to compile on a field that exists
    /// to diagnose them.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    attempts: u32,
}

/// Can this process query its own thread affinity at all?
///
/// The parent's independent probe of the *same* capability the child's
/// cross-check depends on. Deliberately not a `/proc` read: the child asks
/// the kernel directly now, and excusing it on the strength of an unrelated
/// host fact would make the escape hatch a place for real failures to hide.
fn parent_cannot_query_its_own_affinity() -> bool {
    crate::decode_affinity::observe_current_thread_cpus()
        .cpus()
        .is_none()
}

/// Encode a realized placement for the child's single marker line.
///
/// Every blind spot gets its own code rather than a shared "unknown": the
/// parent has to be able to say *why* a child could not answer, and a code
/// that lumps "macOS has no affinity query" together with "the query failed
/// on Linux" would let the second hide behind the first's legitimate skip.
fn realized_placement_code(placement: &crate::decode_spmd::RealizedPlacement) -> &'static str {
    use crate::decode_spmd::{PlacementBlindSpot, RealizedPlacement};
    match placement {
        RealizedPlacement::OneWorkerPerPhysicalCore => "one-per-core",
        RealizedPlacement::SharedCore => "shared-core",
        RealizedPlacement::Unpinned => "unpinned",
        RealizedPlacement::Unobservable(PlacementBlindSpot::AffinityQueryUnsupported) => {
            "no-affinity-query"
        }
        RealizedPlacement::Unobservable(PlacementBlindSpot::AffinityQueryFailed) => {
            "affinity-query-failed"
        }
        RealizedPlacement::Unobservable(PlacementBlindSpot::TopologyUndetected) => "no-topology",
    }
}

/// Does the pool's reported placement match the placement in force?
///
/// This is the **policy-neutral** half of the placement contract, and the
/// only half that stays true across a policy change. It asserts nothing
/// about *where* workers should run -- spread, compact, one per core, two
/// per core are all equally acceptable to it. It asserts only that
/// `worker_cpus()`, which is what a benchmark row's placement label is
/// derived from, is not a claim the process failed to carry out.
///
/// That is the exact defect behind #1792: a runtime that reports
/// `realized=16 as_requested` and then runs on eight cores is not making a
/// trade-off, it is wrong -- and it is wrong regardless of which placement
/// policy is the right default.
///
/// `None` when unanswerable: a partially pinned pool has no single
/// placement claim to check (a free worker is schedulable anywhere,
/// including onto a pinned worker's CPU), and a non-Linux or unreadable
/// `/proc` cannot answer at all.
fn placement_is_honest(pool: &crate::decode_spmd::SpmdDecodePools) -> Option<bool> {
    let mut reported = pool.worker_cpus().to_vec();
    // Fault injection, test-only by construction (this whole module is
    // `cfg(test)`). Without it the end-to-end honesty assertion can only
    // ever be observed passing: a real pool on a healthy host is honest,
    // there is no way to ask it to lie, and an assertion never seen to fail
    // is an assertion nobody has shown is connected to anything. This makes
    // the child claim a CPU it is not on, which is exactly the #1792 shape.
    if std::env::var_os(PLACEMENT_DISHONEST_ENV).is_some()
        && let Some(slot) = reported.iter_mut().flatten().next()
    {
        *slot = slot.wrapping_add(1);
    }
    placement_verdict(&reported, pool_observed_affinities(pool))
}

/// The masks the pool's own workers read for themselves, in worker order.
///
/// This replaced a `/proc/self/task` scan filtered on the `comm` prefix
/// `onnx-genai-spmd`, which could not be made correct: `comm` truncates at
/// 15 bytes and that prefix is exactly 15, so every worker of every pool in
/// the process was indistinguishable, and a second pool alive anywhere --
/// another test, a benchmark, a torn-down pool whose threads had not yet
/// exited -- silently joined the sample. Asking each worker to record its
/// own mask removes the ambiguity at the source.
///
/// `None` when any worker could not read its own mask, which keeps
/// "unanswerable" distinct from "wrong".
fn pool_observed_affinities(pool: &crate::decode_spmd::SpmdDecodePools) -> Option<Vec<Vec<usize>>> {
    let placements = pool.worker_placements();
    if placements.is_empty() {
        return None;
    }
    placements
        .iter()
        .map(|placement| placement.observed.cpus().map(<[usize]>::to_vec))
        .collect()
}

/// The policy-neutral half of the placement contract, as a helper so the
/// sweep and the falsification test exercise the *same* assertion rather
/// than two similar-looking ones. A check the negative test does not go
/// through is a check the negative test does not cover.
fn assert_placement_is_honest(report: &RealizedWidth) {
    if let Some(honest) = report.placement_honest {
        assert!(
            honest,
            "requested width {} built a pool whose reported worker CPUs are not the CPUs \
                 the kernel actually enforced, so any placement label derived from \
                 `worker_cpus()` is a claim the process did not carry out ({report:?})",
            report.requested
        );
    }
}
///
/// Split out from the mask collection so the decision itself is testable
/// against synthetic inputs. The interesting cases -- a pin the kernel did
/// not apply, a reported CPU that is not the one in force -- cannot be
/// produced on demand by building a real pool, so a predicate that could
/// only ever be exercised through one would be a predicate nothing proves
/// can return `false`.
///
/// `reported` is `worker_cpus()`: one slot per worker, `None` if unpinned.
/// `observed` is one CPU list per worker thread, in arbitrary order.
fn placement_verdict(
    reported: &[Option<usize>],
    observed: Option<Vec<Vec<usize>>>,
) -> Option<bool> {
    let mut reported: Vec<usize> = {
        let pinned: Vec<usize> = reported.iter().flatten().copied().collect();
        if pinned.len() != reported.len() || pinned.is_empty() {
            return None;
        }
        pinned
    };
    let observed = observed?;
    if observed.len() != reported.len() {
        return None;
    }
    // A pinned thread is confined to exactly one CPU. Anything wider is a
    // pin the kernel did not apply, which is precisely the dishonesty this
    // predicate exists to catch -- so it is `Some(false)`, not `None`.
    let mut actual = Vec::with_capacity(observed.len());
    for list in observed {
        match list.as_slice() {
            [cpu] => actual.push(*cpu),
            _ => return Some(false),
        }
    }
    actual.sort_unstable();
    reported.sort_unstable();
    Some(actual == reported)
}

/// Report the pool this process actually built. The width has to be
/// observed in a child because `pools()` is a process-wide `OnceLock`: the
/// first test to touch it fixes the width for every test after it, so a
/// width sweep is only measurable one process at a time.
#[test]
fn spmd_realized_width_subprocess() {
    let _probe = lock_dispatch_probe();
    let Ok(raw) = std::env::var(SPMD_WIDTH_CHILD_ENV) else {
        return;
    };
    // `requested=0` marks the default-resolver arm in the report line: the
    // parent did not ask for a width, so there is no requested value to
    // echo and the only honest thing to print is "none".
    let (requested, affinity_mask_applied): (usize, bool) = if raw == SPMD_WIDTH_CHILD_DEFAULT {
        #[cfg(target_os = "linux")]
        {
            let raw_mask = std::env::var(SPMD_WIDTH_CHILD_MASK_ENV)
                .expect("the default-width child requires an exact CPU mask");
            let requested_cpus = parse_test_cpu_mask(&raw_mask);
            apply_exact_test_affinity_mask(&requested_cpus);
            (0, true)
        }
        #[cfg(not(target_os = "linux"))]
        {
            panic!(
                "the exact default-width affinity child is unsupported on this target; \
                         its parent test must remain ignored"
            )
        }
    } else {
        (
            raw.parse().expect("the parent passes a decimal width"),
            false,
        )
    };
    // Read *after* any narrowing above, so the report describes the cpuset
    // the pool was actually built on rather than the one inherited.
    let allowed_cpus = crate::decode_affinity::allowed_cpus().unwrap_or_default();
    let allowed = allowed_cpus.len();
    // The set, not just its size. The parent predicts the layout a policy
    // produces by ordering *these* CPUs, so an equal-sized but differently
    // populated cpuset would leave it grading another machine.
    let cpulist = if allowed_cpus.is_empty() {
        "na".to_string()
    } else {
        allowed_cpus
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",")
    };
    // Fails closed on a supported target: silently substituting the logical
    // count for the physical one here would hand the parent an inflated
    // `cores` and make its placement expectation trivially satisfiable.
    let cores = crate::core_topology::require_host_for_placement().map_or(allowed, |topology| {
        topology.physical_cores_within(&allowed_cpus)
    });
    let (
        pool_built,
        workers,
        spawned_workers,
        active_threads,
        active_physical_cores,
        nodes,
        placement,
        honest,
        fully_pinned,
        realized,
        observed_ok,
    ) = match crate::decode_spmd::pools() {
        Some(pool) => {
            let _dispatcher_pin = pool.enter_dispatcher_scope();
            pool.dispatch_index_tasks(pool.total_workers(), &|_| {});
            // Reported separately from `placement`, because
            // `planned_placement_is_one_worker_per_physical_core` answers
            // `Some(false)` for a *partially* pinned pool and so cannot
            // distinguish "every worker pinned, sharing cores" from
            // "some worker's pin failed". Only the latter makes the
            // `/proc` cross-check unanswerable, and the sweep's
            // anti-vacuity guard has to key off exactly that.
            let cpus = pool.worker_cpus();
            let fully_pinned = !cpus.is_empty() && cpus.iter().all(Option::is_some);
            #[cfg(target_os = "linux")]
            let active_physical_cores = active_decode_physical_cores(pool);
            #[cfg(not(target_os = "linux"))]
            let active_physical_cores: Option<usize> = None;
            (
                true,
                pool.total_workers(),
                pool.spawned_workers(),
                pool.spawned_workers() + 1,
                active_physical_cores,
                pool.node_count(),
                pool.planned_placement_is_one_worker_per_physical_core(),
                placement_is_honest(pool),
                fully_pinned,
                realized_placement_code(&pool.realized_placement()),
                pool_observed_affinities(pool).is_some(),
            )
        }
        None => (false, 0, 0, 0, None, 0, None, None, false, "nopool", false),
    };
    #[cfg(target_os = "linux")]
    if affinity_mask_applied {
        assert_eq!(
            crate::decode_affinity::allowed_cpus().as_deref(),
            Some(allowed_cpus.as_slice()),
            "the decode-scope dispatcher pin leaked into subsequent work"
        );
    }
    let tri = |value: Option<bool>| match value {
        Some(true) => "1",
        Some(false) => "0",
        None => "na",
    };
    println!(
        "{SPMD_WIDTH_MARKER}requested={requested} available={} allowed={allowed} \
             nodes={nodes} workers={workers} spawned={spawned_workers} active={active_threads} \
             occupied={} \
             pool={} cores={cores} placement={} honest={} pinned={} proc={} \
             realized={realized} policy={} masked={} cpulist={cpulist}",
        available_parallelism(),
        active_physical_cores.map_or_else(|| "na".to_string(), |count| count.to_string()),
        u8::from(pool_built),
        tri(placement),
        tri(honest),
        u8::from(fully_pinned),
        u8::from(observed_ok),
        crate::decode_affinity::CorePlacement::from_env().as_str(),
        u8::from(affinity_mask_applied)
    );
    quiesce_pools_for_child_exit("spmd_realized_width");
}

/// A misspelled placement must fail before a pool is accepted.
///
/// End-to-end rather than a unit test of the parser, because the two ways
/// this knob can be inert are both outside the parser: reading the wrong
/// variable name, and swallowing the diagnostic. Either one produces a knob
/// a user can set with no error and no effect, which is #1792's shape and
/// the failure `verify_documented_env_vars.py` exists to catch statically.
#[test]
#[cfg_attr(miri, ignore = "spawns a child process")]
fn a_misspelled_placement_fails_loudly_instead_of_falling_back() {
    let width = "2";
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .arg("--exact")
        .arg("kernels::matmul_nbits::tests::spmd_realized_width_subprocess")
        .arg("--nocapture")
        .arg("--test-threads=1")
        .env(SPMD_WIDTH_CHILD_ENV, width)
        .env(DECODE_THREADS_ENV, width)
        .env("RAYON_NUM_THREADS", width)
        .env(crate::decode_spmd::PERSISTENT_POOL_ENV, "1")
        .env(crate::decode_affinity::DECODE_PLACEMENT_ENV, "one-per-core")
        .env_remove(crate::decode_affinity::DECODE_AFFINITY_ENV)
        .env_remove(crate::decode_spmd::DECODE_SCHEDULE_ENV)
        .env_remove(SPMD_PARITY_CHILD_ENV)
        .env_remove(PLACEMENT_DISHONEST_ENV)
        .output()
        .expect("run the misspelled-placement child process");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        !output.status.success(),
        "a misspelled placement silently selected a fallback \
             (status={}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        child_status_detail(&output.status)
    );
    assert!(
        !stdout.contains(SPMD_WIDTH_MARKER),
        "the child reported a usable pool after rejecting its selector:\n{stdout}"
    );
    assert!(
        stderr.contains(crate::decode_affinity::DECODE_PLACEMENT_ENV)
            && stderr.contains("one-per-core")
            && stderr.contains("compact")
            && stderr.contains("spread"),
        "the fatal diagnostic must name the variable, rejected value, and complete menu:\
             \nstderr:\n{stderr}"
    );
}

#[test]
#[cfg_attr(miri, ignore = "spawns a child process")]
fn a_misspelled_affinity_fails_loudly_instead_of_falling_back() {
    let width = "2";
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .arg("--exact")
        .arg("kernels::matmul_nbits::tests::spmd_realized_width_subprocess")
        .arg("--nocapture")
        .arg("--test-threads=1")
        .env(SPMD_WIDTH_CHILD_ENV, width)
        .env(DECODE_THREADS_ENV, width)
        .env("RAYON_NUM_THREADS", width)
        .env(crate::decode_spmd::PERSISTENT_POOL_ENV, "1")
        .env(crate::decode_affinity::DECODE_AFFINITY_ENV, "sideways")
        .env_remove(crate::decode_affinity::DECODE_PLACEMENT_ENV)
        .env_remove(crate::decode_spmd::DECODE_SCHEDULE_ENV)
        .env_remove(SPMD_PARITY_CHILD_ENV)
        .env_remove(PLACEMENT_DISHONEST_ENV)
        .output()
        .expect("run the misspelled-affinity child process");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        !output.status.success(),
        "a misspelled affinity silently selected a fallback \
             (status={}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        child_status_detail(&output.status)
    );
    assert!(
        !stdout.contains(SPMD_WIDTH_MARKER),
        "the child reported a usable pool after rejecting its selector:\n{stdout}"
    );
    assert!(
        stderr.contains(crate::decode_affinity::DECODE_AFFINITY_ENV)
            && stderr.contains("sideways")
            && stderr.contains("off")
            && stderr.contains("compact")
            && stderr.contains("node:<index>")
            && stderr.contains("numa-split"),
        "the fatal diagnostic must name the variable, rejected value, and complete menu:\
             \nstderr:\n{stderr}"
    );
}

/// The code returned when no layout can be predicted at all.
///
/// Deliberately not one of the real codes: a degenerate input must not
/// return the value that happens to make a caller's assertion pass, which
/// is the false-oracle shape this change exists to remove.
const UNPREDICTABLE_PLACEMENT: &str = "unpredictable";

/// The placement the named policy predicts for a `workers`-wide pool on
/// `allowed`, expressed in the same wire codes the child reports.
///
/// Exact rather than approximate, and that matters: `node_shards_with`
/// orders the *whole* allowed set through `order_pin_targets_for` and then
/// caps only the worker *count* (`reserve_single_group_headroom` returns a
/// count, it does not remove CPUs from the list), and the pool pins worker
/// `i` to `cpus[i % len]`. So the first `workers` entries of that ordering
/// are the CPUs the workers actually get.
///
/// Comparing this against `realized` is not circular. The prediction comes
/// from the ordering policy; `realized` comes from each worker reading the
/// affinity mask the kernel is actually enforcing for it. The claim is that
/// those two agree.
fn predicted_placement_code(
    allowed: &[usize],
    topology: &crate::core_topology::CoreTopology,
    policy: crate::decode_affinity::CorePlacement,
    workers: usize,
) -> &'static str {
    let ordered = crate::decode_affinity::order_pin_targets_for(allowed, Some(topology), policy);
    if ordered.is_empty() || workers == 0 {
        return UNPREDICTABLE_PLACEMENT;
    }
    let taken: Vec<usize> = (0..workers).map(|i| ordered[i % ordered.len()]).collect();
    if topology.physical_cores_within(&taken) < workers {
        "shared-core"
    } else {
        "one-per-core"
    }
}

/// The cpuset the child measured, together with the topology, when the
/// parent can still see the same set the child did.
///
/// The child inherits this process's affinity mask, so the two agree by
/// construction. Checking rather than assuming is the point: if they ever
/// diverge, every layout this parent predicts is about a different machine
/// than the one the child measured. The comparison is on the *set*, not on
/// its cardinality -- equal-sized but differently populated cpusets predict
/// different layouts, so a size check would not be the guard this claims to
/// be.
///
/// A divergence is a skip with a printed reason rather than a failure, and
/// that is deliberate. A cgroup resize or a CPU hot-unplug between the
/// child's read and the parent's is an environmental event, not a defect in
/// the code under test, and a red whose cheapest resolution is to delete the
/// check is worse than a stated skip.
fn parent_cpuset_matching(
    report: &RealizedWidth,
) -> Option<(Vec<usize>, &'static crate::core_topology::CoreTopology)> {
    let topology = crate::core_topology::require_host_for_placement()
        .expect("DETECTION_SUPPORTED targets must resolve a topology or panic");
    let allowed = crate::decode_affinity::allowed_cpus().unwrap_or_default();
    if allowed.is_empty() || allowed != report.allowed_cpus {
        eprintln!(
            "skipping the layout prediction: the child measured cpuset {:?} and this \
                 parent now sees {allowed:?}, so the machine changed shape under the test \
                 and any layout predicted here would describe a different one ({report:?})",
            report.allowed_cpus
        );
        return None;
    }
    Some((allowed, topology))
}

const AFFINITY_DEFER_CHILD_ENV: &str = "NXRT_AFFINITY_DEFER_CHILD";
const AFFINITY_DEFER_MARKER: &str = "NXRT_AFFINITY_DEFER=";

/// Child process for the affinity-defer routing tests (Chew #1). Dispatches on
/// the scenario in `AFFINITY_DEFER_CHILD_ENV`; a plain run (var unset) is a
/// no-op so the test is inert in the normal suite. Env is set by the parent
/// *before* the process starts, so `pools()`/`plan_decode_affinity` observe it
/// on their first (and only) evaluation.
#[test]
fn affinity_defer_routing_child() {
    let Ok(scenario) = std::env::var(AFFINITY_DEFER_CHILD_ENV) else {
        return;
    };
    match scenario.as_str() {
        // (a) Adaptive + explicit non-numa-split affinity -> defer to the
        // flat path: the persistent SPMD pool must NOT be built.
        "auto_off" | "auto_node" | "auto_compact" => {
            assert!(
                crate::decode_spmd::pools().is_none(),
                "Adaptive + explicit affinity ({scenario}) must defer to the flat \
                     path and build no persistent SPMD pool"
            );
        }
        // (b) On (default or `=1`) + affinity set -> SPMD still wins.
        "forced_off" => {
            assert!(
                crate::decode_spmd::pools().is_some(),
                "On (default) persistent pool must ignore the affinity defer and build SPMD"
            );
        }
        // (c) Adaptive + malformed affinity -> deferred to flat AND the flat path
        // still surfaces the malformed-value error.
        "auto_malformed" => {
            assert!(
                crate::decode_spmd::pools().is_none(),
                "Adaptive + malformed affinity must defer to the flat path"
            );
            assert!(
                crate::decode_affinity::plan_decode_affinity(4).is_err(),
                "malformed affinity must still surface an error on the deferred flat path"
            );
        }
        other => panic!("unknown affinity-defer scenario `{other}`"),
    }
    record_child_stage("affinity_defer", "body-complete");
    // Through the shared helper so all three pool-building children have one
    // teardown path rather than one that was fixed and two that were not --
    // which is how #1745 came to be reported against the other two. The
    // order here (teardown, then marker) is this child's existing one and is
    // deliberately left alone; see `quiesce_pools_for_child_exit`.
    quiesce_pools_for_child_exit("affinity_defer");
    println!("{AFFINITY_DEFER_MARKER}ok");
}

/// Total attempts allowed for a single affinity-defer child run before we give
/// up and surface a failure. One nominal attempt plus two retries: the
/// environmental crash is rare, so a small bound reliably rides through it
/// without masking a persistent problem.
const AFFINITY_DEFER_CHILD_MAX_ATTEMPTS: u32 = 3;

fn run_affinity_defer_child(scenario: &str, affinity: &str, forced: bool) {
    // Worker/Rayon thread count for the child. The `forced` scenario builds
    // the persistent SPMD pool, spinning up this many busy-waiting workers
    // *inside* an already-spawned child test binary; a hard-coded value
    // (previously `8`) oversubscribes the constrained native Windows ARM64 CI
    // runner and intermittently faults the whole child with an empty-stderr
    // `STATUS_ACCESS_VIOLATION` (0xC0000005) — the same environment-level
    // flaky class PR #111 fixed for `parity_worker_count`. Reuse that helper
    // (largest odd count <= `available_parallelism()`, capped at 15) so the
    // pressure is bounded on small runners while every host still forces a
    // real (>= 1 worker) pool, keeping the affinity-defer assertion meaningful.
    let workers = parity_worker_count().to_string();
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command
        .arg("--exact")
        .arg("kernels::matmul_nbits::tests::affinity_defer_routing_child")
        .arg("--nocapture")
        .arg("--test-threads=1")
        .env(AFFINITY_DEFER_CHILD_ENV, scenario)
        .env(crate::decode_affinity::DECODE_AFFINITY_ENV, affinity)
        .env(DECODE_THREADS_ENV, &workers)
        .env("RAYON_NUM_THREADS", &workers);
    if forced {
        command.env(crate::decode_spmd::PERSISTENT_POOL_ENV, "1");
    } else {
        // Adaptive (`=auto`): with an explicit decode-affinity set (as these
        // scenarios do), Adaptive defers to that request and builds no persistent
        // SPMD pool, routing decode through the flat/affinity path.
        command.env(crate::decode_spmd::PERSISTENT_POOL_ENV, "auto");
    }

    // Bounded retry loop scoped to *exactly* the known environmental crash
    // signature. On weakly-ordered native Windows ARM64 the child process
    // occasionally faults the whole process with `STATUS_ACCESS_VIOLATION`
    // (0xC0000005) and empty stderr during SPMD pool build/teardown — not a
    // Rust panic, not our assertion. We retry only that signature; any real
    // assertion failure (a Rust panic in stderr) still fails fast on the
    // first attempt. On Linux this signature never occurs, so behavior there
    // is unchanged.
    for attempt in 1..=AFFINITY_DEFER_CHILD_MAX_ATTEMPTS {
        let output = command.output().expect("run affinity-defer child process");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);

        if is_environmental_access_violation_crash(
            output.status.success(),
            output.status.code(),
            &stdout,
            &stderr,
            &format!("{AFFINITY_DEFER_MARKER}ok"),
        ) && attempt < AFFINITY_DEFER_CHILD_MAX_ATTEMPTS
        {
            record_environmental_retry(
                "affinity_defer",
                &format!("scenario={scenario}"),
                attempt,
                AFFINITY_DEFER_CHILD_MAX_ATTEMPTS,
            );
            std::thread::sleep(std::time::Duration::from_millis(100));
            continue;
        }

        // Either the child succeeded, it failed for a real (non-signature)
        // reason, or retries are exhausted -- in every case, assert with the
        // same detailed diagnostics as before so a persistent real failure is
        // still surfaced with full scenario/stdout/stderr context.
        assert!(
            output.status.success(),
            "affinity-defer child failed (scenario={scenario}, status={}):\nstdout:\n{stdout}\n\
                 stderr:\n{stderr}",
            child_status_detail(&output.status)
        );
        assert!(
            stdout.contains(&format!("{AFFINITY_DEFER_MARKER}ok")),
            "affinity-defer child did not confirm scenario {scenario}:\n{stdout}"
        );
        return;
    }
}

/// Assert that a decode-shaped flat fan-out is *routed* to the task
/// runtime, reading both widths the decision uses rather than either one.
///
/// `flat_fan_out` reads `wide` (the ambient Rayon width, or the deferred
/// hint) and `lanes` (`task_runtime::width()`, which is the host and cannot
/// be pinned from a test). Pinning only `wide` makes the *verdict* the same
/// on a 4-vCPU runner as on a 32-thread workstation but not the *path*: a
/// wide host returns at `wide <= lanes()`, a narrow one falls through to the
/// `HOT_FAN_OUT_*` test. Asserting the verdict against both observed widths
/// says which one was taken when it ever stops holding.
fn assert_routed_to_the_task_runtime(n: usize, k: usize) {
    let wide = effective_fan_out_width();
    let lanes = crate::task_runtime::width().max(1);
    assert_eq!(
        wide, MIN_ROUTED_FAN_OUT_WIDTH,
        "the fan-out width under test is not the routing width, so this \
             test is measuring the host instead of the policy"
    );
    assert_eq!(
        flat_fan_out(n.saturating_mul(k), 1, || lanes, wide),
        PrefillFanOut::TaskRuntime,
        "a decode-shaped {n}x{k} fan-out at wide={wide} lanes={lanes} was \
             routed to the wide pool"
    );
    // Everything that makes `for_each_range` return `Serial` other than the
    // pool declining a dispatch: an empty range, a forced-serial guard, an
    // already-running task, a host task, or a partition that would not
    // split. All are permanent for the rest of this test, and all are
    // visible without running the fan-out. Ruling them out here is what
    // lets `fan_out_until_dispatched` attribute a later `Serial` to a busy
    // slot by elimination instead of by assumption.
    assert_eq!(
        crate::task_runtime::testing::planned_backend(n, output_chunk_len(n, k)),
        crate::task_runtime::Backend::Native,
        "a {n}x{k} fan-out plans to the serial path before it is even run, \
             so a serial result would say nothing about the pool"
    );
}

/// Run `fan_out` until the task runtime actually publishes a dispatch for
/// it, tolerating the transient decline the pool documents.
///
/// Routing a fan-out to the pool does not oblige the pool to take it:
/// `TaskPool::dispatch` returns `false` -- running the body inline and
/// publishing nothing -- when all `SLOT_COUNT` slots are busy. That is a
/// scheduling outcome, not a routing decision, so asserting a dispatch on a
/// single call asserts something the runtime never promised.
///
/// Not hypothetical: it is how
/// [`parallel_output_rows_dispatches_to_the_task_runtime`] failed the
/// `Fast (Linux x86_64)` lane on #1173 while passing on a 32-thread
/// workstation. Holding all eight slots and running that test's body
/// verbatim reproduces it exactly -- `dispatches +0`, `slot_exhausted +1`,
/// every output row still written correctly. A narrow runner reaches it
/// because these tests install a 16-thread Rayon pool on four cores, and
/// oversubscription is what makes a dispatcher hold its slot long enough
/// for the rest of the suite to take the other seven.
///
/// The verdict comes from [`FLAT_FAN_OUT_TEST_BACKEND`], not from the pool
/// counters. Counters cannot answer this: they are process-global on
/// purpose, so a concurrent test's dispatch can satisfy a delta the caller
/// never earned, and a concurrent test's slot exhaustion can excuse a
/// decline the caller never suffered. `Backend` is per call and per thread,
/// so `Native` means *this* fan-out reached the pool and `None` means it
/// never got as far as the runtime -- a routing failure, reported as one
/// rather than retried.
///
/// Retrying `Serial` is sound because the caller has already eliminated
/// every *permanent* cause of it. `for_each_range` also returns `Serial`
/// for an empty range, a forced-serial guard, a nested task, a host task,
/// and a partition that would not split -- none of which a retry could ever
/// clear -- so [`assert_routed_to_the_task_runtime`] rules all five out up
/// front via `planned_backend`, which answers exactly that question without
/// running anything. What is left is the pool declining a dispatch, and
/// that is transient by construction: a slot is released as soon as its
/// dispatcher returns.
///
/// The bound is wall-clock rather than a retry count because the thing
/// being waited out is a descheduled dispatcher: under the oversubscription
/// that produces the decline at all, one scheduler quantum is milliseconds,
/// while a few dozen declined fan-outs are microseconds. A count alone
/// would expire before the condition it is meant to outlast.
fn fan_out_until_dispatched(what: &str, mut fan_out: impl FnMut()) {
    use crate::task_runtime::Backend;
    const PATIENCE: std::time::Duration = std::time::Duration::from_secs(5);
    let first = crate::task_runtime::testing::counters();
    let deadline = std::time::Instant::now() + PATIENCE;
    let mut attempts = 0u64;
    loop {
        FLAT_FAN_OUT_TEST_BACKEND.with(|cell| cell.set(None));
        fan_out();
        attempts += 1;
        match FLAT_FAN_OUT_TEST_BACKEND.with(Cell::get) {
            Some(Backend::Native) => return,
            Some(Backend::Serial) => {}
            Some(Backend::Host) => panic!(
                "{what} was served by the host pool; this path must not \
                     borrow ORT's threads"
            ),
            None => panic!(
                "{what} never reached the task runtime: it took the wide \
                     Rayon path, a decode pool, or a partition that declined \
                     to split"
            ),
        }
        if std::time::Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let last = crate::task_runtime::testing::counters();
    let declined = last.slot_exhausted - first.slot_exhausted;
    // Report what was observed, not a mechanism. `Serial` has several
    // causes; `assert_routed_to_the_task_runtime` has already ruled out
    // every one of them that lives in `for_each_range`, which leaves
    // `TaskPool::dispatch` returning false -- and that splits again into a
    // busy slot, no workers, or a shut-down pool. Only the first is
    // transient, and only the counter can tell them apart. It is
    // process-wide, so it is evidence here rather than a verdict: over
    // thousands of attempts a pool that never had threads to give is the
    // one case that leaves it completely still.
    let cause = if declined == 0 {
        "and the pool recorded no slot exhaustion at all, which points at a \
             pool with no workers or a shut-down pool rather than a busy one"
    } else {
        "while the pool was recording slot exhaustion, so the slots stayed \
             busy for the whole window"
    };
    panic!(
        "{what}: the task runtime ran {attempts} consecutive fan-outs \
             inline over {PATIENCE:?} {cause} (pool width {}, process-wide \
             slot_exhausted +{declined})",
        crate::task_runtime::testing::pool_width(),
    );
}

mod accuracy;
mod affinity;
mod arithmetic;
mod decode;
mod dot;
mod int4;
mod int8;
mod packing;
mod parity;
mod placement;
mod prefill;
mod retention;
mod thread_policy;
mod workspace;
#[cfg(target_arch = "x86_64")]
mod x86_oracle;

mod fixtures;
use fixtures::*;

mod references;
use references::*;

mod subprocess;
use subprocess::*;

mod topology;
use topology::*;

//! Native CPU execution for schema-resolved ONNX `Einsum`.
//!
//! The equation is parsed exactly once, by [`EinsumShapePlan`], when the
//! shape-specialized kernel is built. Execution consumes only the plan's
//! structural classification and axis maps.

use std::alloc::Layout as AllocationLayout;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};

use nxrt_ep_api::{
    EpError, Kernel, KernelFactory, Result, TensorMetadata, TensorMut, TensorView, ViewOutput,
    WorkspaceLayout, WorkspaceRequirement, WorkspaceView,
};
use nxrt_ir::{
    DataType, EinsumAxis, EinsumBinaryContractionPlan, EinsumContractionPlan,
    EinsumContractionTreePlan, EinsumContractionTreeStep, EinsumDimension, EinsumGenericNativePlan,
    EinsumInput, EinsumOperandPlan, EinsumPermutationPlan, EinsumPlan, EinsumPlannerQuality,
    EinsumPlanningClassification, EinsumSchema, EinsumShapePlan,
    EinsumSupportedContractionTreeCandidate, EinsumUnaryReductionPlan, EinsumValueId, Node, Shape,
    compute_contiguous_strides,
};

use super::{
    check_arity,
    matmul::{MatMulKernel, operation::OperationPlan},
    to_dense_bytes, write_dense_bytes,
};
#[cfg(test)]
use crate::CpuCacheRetention;
use crate::CpuMemoryResources;
use crate::dtype::{NumericElem, to_dense_f32_widen, write_dense, write_dense_f32_narrow};
use crate::strided::{elem_offset, next_index};
use nxrt_ep_ops::arithmetic::ComputeDomain;

/// Diagnostic execution switch used by `benches/einsum.rs` and conformance.
///
/// `generic-native` forces the universal semantic index program and
/// `optimized` permits compatible view/reduction/MatMul/tree routes. `oracle`
/// retains the pre-existing high-precision diagnostic. The value is read only
/// when a kernel is constructed.
pub const EINSUM_MODE_ENV: &str = "NXRT_CPU_EINSUM_MODE";

/// CPU Einsum route policy captured immutably by a compiled kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EinsumExecutionMode {
    /// Preserve compatible native fast paths and use GenericNative as fallback.
    Optimized,
    /// Force the universal index program for every arithmetic expression.
    GenericNative,
    /// High-precision diagnostic retained for benchmark validation.
    Oracle,
}

#[cfg(test)]
type ExecutionMode = EinsumExecutionMode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EinsumRoute {
    ViewCopy,
    Reduction,
    GenericNative,
    OptimizedDp,
    OptimizedHeuristic,
    Oracle,
    MatMulDirect,
    MatMulMaterialized,
    MatMulScalar,
}

impl EinsumRoute {
    fn label(self) -> &'static str {
        match self {
            Self::ViewCopy => "view-copy",
            Self::Reduction => "reduction-native",
            Self::GenericNative => "generic-native",
            Self::OptimizedDp => "optimized-dp",
            Self::OptimizedHeuristic => "optimized-heuristic",
            Self::Oracle => "oracle-diagnostic",
            Self::MatMulDirect => "matmul-direct",
            Self::MatMulMaterialized => "matmul-materialized",
            Self::MatMulScalar => "matmul-scalar",
        }
    }

    const fn telemetry_index(self) -> usize {
        match self {
            Self::ViewCopy => 0,
            Self::Reduction => 1,
            Self::GenericNative => 2,
            Self::OptimizedDp => 3,
            Self::OptimizedHeuristic => 4,
            Self::MatMulDirect => 5,
            Self::MatMulMaterialized => 6,
            Self::MatMulScalar => 7,
            Self::Oracle => 8,
        }
    }
}

const EINSUM_TELEMETRY_ROUTES: usize = 9;
static EINSUM_ROUTE_COUNTS: [AtomicUsize; EINSUM_TELEMETRY_ROUTES] =
    [const { AtomicUsize::new(0) }; EINSUM_TELEMETRY_ROUTES];

/// Reset process-local CPU Einsum route counters.
#[doc(hidden)]
pub fn reset_route_telemetry() {
    for count in &EINSUM_ROUTE_COUNTS {
        count.store(0, Ordering::Relaxed);
    }
}

/// Return the number of successful dispatches for a telemetry route index.
///
/// Indices are `0=view`, `1=reduction`, `2=generic-native`,
/// `3=optimized-dp`, `4=optimized-heuristic`, `5=matmul-direct`,
/// `6=matmul-materialized`, `7=matmul-scalar`, and `8=oracle`.
#[doc(hidden)]
pub fn route_telemetry_count(route: usize) -> usize {
    EINSUM_ROUTE_COUNTS
        .get(route)
        .map_or(0, |count| count.load(Ordering::Relaxed))
}

// Algorithm-selection ceiling, not an allocation grant or a retention budget.
// Larger trees use the lower-memory GenericNative route.
const EINSUM_TREE_WORKSPACE_LIMIT: usize = 32 * 1024 * 1024;

const CONCURRENCY_VIEW: usize = 0;
const CONCURRENCY_REDUCTION: usize = 1;
const CONCURRENCY_MATERIALIZED_GEMM: usize = 2;
const CONCURRENCY_GENERIC: usize = 3;

#[cfg(any(test, feature = "einsum_concurrency_probe"))]
mod concurrency_probe {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Condvar, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    const ROUTES: usize = 4;
    const RENDEZVOUS_TIMEOUT: Duration = Duration::from_secs(10);
    static ARMED_GENERATION: AtomicU64 = AtomicU64::new(0);
    static STATE: OnceLock<(Mutex<State>, Condvar)> = OnceLock::new();

    /// Observe serialized callers, or force two entries to prove that the
    /// probe can detect overlap when its caller's contract permits it.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum ConcurrencyProbeMode {
        Observe,
        Rendezvous,
    }

    struct State {
        generation: u64,
        mode: ConcurrencyProbeMode,
        route: Option<usize>,
        arrivals: usize,
        released: bool,
        completed: bool,
        active: [usize; ROUTES],
        max: [usize; ROUTES],
    }

    fn shared() -> &'static (Mutex<State>, Condvar) {
        STATE.get_or_init(|| {
            (
                Mutex::new(State {
                    generation: 0,
                    mode: ConcurrencyProbeMode::Observe,
                    route: None,
                    arrivals: 0,
                    released: true,
                    completed: false,
                    active: [0; ROUTES],
                    max: [0; ROUTES],
                }),
                Condvar::new(),
            )
        })
    }

    fn lock_state() -> std::sync::MutexGuard<'static, State> {
        shared()
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) struct Entry {
        generation: u64,
        route: usize,
    }

    impl Entry {
        pub(super) fn enter(route: usize) -> Option<Self> {
            let generation = ARMED_GENERATION.load(Ordering::Acquire);
            if generation == 0 {
                return None;
            }

            let (_, ready) = shared();
            let mut state = lock_state();
            if state.generation != generation
                || state.route != Some(route)
                || (state.mode == ConcurrencyProbeMode::Rendezvous && state.released)
            {
                return None;
            }
            state.active[route] += 1;
            state.max[route] = state.max[route].max(state.active[route]);
            state.arrivals += 1;
            ready.notify_all();
            if state.mode == ConcurrencyProbeMode::Observe {
                state.completed = true;
                return Some(Self { generation, route });
            }
            if state.arrivals >= 2 {
                state.completed = true;
                state.released = true;
                ready.notify_all();
            } else {
                let deadline = Instant::now() + RENDEZVOUS_TIMEOUT;
                while state.generation == generation && !state.released {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        state.released = true;
                        ready.notify_all();
                        break;
                    }
                    let (next, timeout) = ready
                        .wait_timeout(state, remaining)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    state = next;
                    if timeout.timed_out() && state.generation == generation && !state.released {
                        state.released = true;
                        ready.notify_all();
                    }
                }
            }
            Some(Self { generation, route })
        }
    }

    impl Drop for Entry {
        fn drop(&mut self) {
            let (_, ready) = shared();
            let mut state = lock_state();
            if state.generation == self.generation && state.active[self.route] != 0 {
                state.active[self.route] -= 1;
                ready.notify_all();
            }
        }
    }

    #[doc(hidden)]
    pub fn begin(route: usize, mode: ConcurrencyProbeMode) -> u64 {
        ARMED_GENERATION.store(0, Ordering::Release);
        let (_, ready) = shared();
        let mut state = lock_state();

        state.released = true;
        ready.notify_all();
        state.generation = state.generation.wrapping_add(1).max(1);
        state.mode = mode;
        state.route = (route < ROUTES).then_some(route);
        state.arrivals = 0;
        state.released = route >= ROUTES;
        state.completed = false;
        state.active = [0; ROUTES];
        state.max = [0; ROUTES];

        let generation = state.generation;
        if state.route.is_some() {
            ARMED_GENERATION.store(generation, Ordering::Release);
            generation
        } else {
            0
        }
    }

    #[doc(hidden)]
    pub fn finish(generation: u64) -> [usize; ROUTES] {
        if generation == 0 {
            return [0; ROUTES];
        }
        let _ =
            ARMED_GENERATION.compare_exchange(generation, 0, Ordering::AcqRel, Ordering::Acquire);
        let (_, ready) = shared();
        let mut state = lock_state();
        if state.generation != generation {
            return [0; ROUTES];
        }

        let mut result = state.max;
        if let Some(route) = state.route
            && !state.completed
        {
            result[route] = 0;
        }

        state.released = true;
        ready.notify_all();
        state.generation = state.generation.wrapping_add(1).max(1);
        state.route = None;
        state.arrivals = 0;
        state.completed = false;
        state.active = [0; ROUTES];
        state.max = [0; ROUTES];
        result
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::sync::mpsc;

        static TEST_LOCK: Mutex<()> = Mutex::new(());

        fn lock_tests() -> std::sync::MutexGuard<'static, ()> {
            TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }

        struct ScopedProbe {
            generation: u64,
        }

        impl ScopedProbe {
            fn new(route: usize) -> Self {
                Self {
                    generation: begin(route, ConcurrencyProbeMode::Rendezvous),
                }
            }

            fn finish(mut self) -> [usize; ROUTES] {
                let generation = std::mem::take(&mut self.generation);
                finish(generation)
            }
        }

        impl Drop for ScopedProbe {
            fn drop(&mut self) {
                let generation = std::mem::take(&mut self.generation);
                let _ = finish(generation);
            }
        }

        #[test]
        fn observation_records_every_serial_entry_and_detects_real_overlap() {
            let _serial = lock_tests();
            let route = super::super::CONCURRENCY_REDUCTION;
            let generation = begin(route, ConcurrencyProbeMode::Observe);
            for _ in 0..4 {
                drop(Entry::enter(route).expect("observation stays armed for every entry"));
            }
            assert_eq!(lock_state().arrivals, 4);
            assert_eq!(finish(generation)[route], 1);
            let generation = begin(route, ConcurrencyProbeMode::Observe);
            let first = Entry::enter(route).unwrap();
            let second = Entry::enter(route).unwrap();
            drop((first, second));
            assert_eq!(
                finish(generation)[route],
                2,
                "positive control must detect genuinely overlapping guards"
            );
        }

        fn wait_for_arrival(generation: u64) {
            let (_, ready) = shared();
            let mut state = lock_state();
            while state.generation == generation && state.arrivals == 0 {
                state = ready
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }

        #[test]
        fn unwind_teardown_wakes_waiter_and_next_probe_starts_cleanly() {
            let _serial = lock_tests();
            let (done_tx, done_rx) = mpsc::channel();
            let unwind = catch_unwind(AssertUnwindSafe(|| {
                let probe = ScopedProbe::new(super::super::CONCURRENCY_REDUCTION);
                let generation = probe.generation;
                std::thread::spawn(move || {
                    let _entry = Entry::enter(super::super::CONCURRENCY_REDUCTION);
                    done_tx.send(()).unwrap();
                });
                wait_for_arrival(generation);
                panic!("deliberate armed-probe unwind");
            }));
            assert!(unwind.is_err());
            done_rx
                .recv_timeout(Duration::from_secs(1))
                .expect("teardown did not wake the blocked probe participant");

            let probe = ScopedProbe::new(super::super::CONCURRENCY_REDUCTION);
            std::thread::scope(|scope| {
                for _ in 0..2 {
                    scope.spawn(|| {
                        let _entry = Entry::enter(super::super::CONCURRENCY_REDUCTION);
                    });
                }
            });
            assert!(probe.finish()[super::super::CONCURRENCY_REDUCTION] >= 2);
        }

        #[test]
        fn finish_is_idempotent_and_recovers_from_state_lock_poisoning() {
            let _serial = lock_tests();
            let _ = catch_unwind(|| {
                let _state = shared().0.lock().unwrap();
                panic!("deliberately poison concurrency probe state");
            });

            let probe = ScopedProbe::new(super::super::CONCURRENCY_MATERIALIZED_GEMM);
            let generation = probe.generation;
            std::thread::scope(|scope| {
                for _ in 0..2 {
                    scope.spawn(|| {
                        let _entry = Entry::enter(super::super::CONCURRENCY_MATERIALIZED_GEMM);
                    });
                }
            });
            assert!(probe.finish()[super::super::CONCURRENCY_MATERIALIZED_GEMM] >= 2);
            assert_eq!(finish(generation), [0; ROUTES]);
            assert_eq!(ARMED_GENERATION.load(Ordering::Acquire), 0);
            let state = lock_state();
            assert_eq!(state.route, None);
            assert_eq!(state.active, [0; ROUTES]);
            assert_eq!(state.max, [0; ROUTES]);
        }

        #[test]
        fn stale_finish_cannot_disarm_a_new_probe() {
            let _serial = lock_tests();
            assert_eq!(
                begin(ROUTES, ConcurrencyProbeMode::Rendezvous),
                0,
                "invalid route must remain disarmed"
            );

            let stale = begin(
                super::super::CONCURRENCY_REDUCTION,
                ConcurrencyProbeMode::Rendezvous,
            );
            let current = begin(
                super::super::CONCURRENCY_MATERIALIZED_GEMM,
                ConcurrencyProbeMode::Rendezvous,
            );
            assert_ne!(stale, current);
            assert_eq!(finish(stale), [0; ROUTES]);
            assert_eq!(ARMED_GENERATION.load(Ordering::Acquire), current);

            let probe = ScopedProbe {
                generation: current,
            };
            std::thread::scope(|scope| {
                for _ in 0..2 {
                    scope.spawn(|| {
                        let _entry = Entry::enter(super::super::CONCURRENCY_MATERIALIZED_GEMM);
                    });
                }
            });
            assert!(probe.finish()[super::super::CONCURRENCY_MATERIALIZED_GEMM] >= 2);
        }

        #[test]
        fn worker_panic_unwinds_owner_and_leaves_probe_disarmed() {
            let _serial = lock_tests();
            let unwind = catch_unwind(AssertUnwindSafe(|| {
                let _probe = ScopedProbe::new(super::super::CONCURRENCY_REDUCTION);
                std::thread::scope(|scope| {
                    let panicking = scope.spawn(|| {
                        let _entry = Entry::enter(super::super::CONCURRENCY_REDUCTION);
                        panic!("deliberate probe worker panic");
                    });
                    let peer = scope.spawn(|| {
                        let _entry = Entry::enter(super::super::CONCURRENCY_REDUCTION);
                    });
                    peer.join().unwrap();
                    panicking.join().unwrap();
                });
            }));
            assert!(unwind.is_err());
            assert_eq!(ARMED_GENERATION.load(Ordering::Acquire), 0);
            let state = lock_state();
            assert_eq!(state.route, None);
            assert_eq!(state.active, [0; ROUTES]);
            assert_eq!(state.max, [0; ROUTES]);
        }
    }
}

#[cfg(any(test, feature = "einsum_concurrency_probe"))]
use concurrency_probe::Entry as ConcurrencyProbeGuard;

#[cfg(not(any(test, feature = "einsum_concurrency_probe")))]
struct ConcurrencyProbeGuard;

#[cfg(not(any(test, feature = "einsum_concurrency_probe")))]
impl ConcurrencyProbeGuard {
    #[inline(always)]
    fn enter(_route: usize) -> Option<Self> {
        None
    }
}

#[cfg(any(test, feature = "einsum_concurrency_probe"))]
#[doc(hidden)]
pub use concurrency_probe::{
    ConcurrencyProbeMode, begin as begin_concurrency_probe, finish as finish_concurrency_probe,
};

/// Shape-specialized CPU Einsum kernel.
pub struct EinsumKernel {
    backend: crate::backend::CpuBackend,
    plan: EinsumShapePlan,
    matmul: MatMulKernel,
    mode: EinsumExecutionMode,
    output_len: usize,
    // Concrete IR choices are compiled facts, indexed by accumulator width
    // (1/2/4/8 bytes). No mutable pool, dtype cache or per-run planning lock.
    tree_choices: [std::result::Result<Option<TreeChoice>, String>; 4],
    flops: Option<u64>,
    last_workspace_bytes: AtomicUsize,
    #[cfg(test)]
    last_route: std::sync::atomic::AtomicU8,
}

/// Factory for [`EinsumKernel`].
pub struct EinsumFactory {
    backend: crate::backend::CpuBackend,
    resources: CpuMemoryResources,
    mode: Option<EinsumExecutionMode>,
    native_dtype_extensions: bool,
}

impl EinsumFactory {
    pub fn new(resources: CpuMemoryResources, backend: crate::backend::CpuBackend) -> Self {
        Self {
            backend,
            resources,
            mode: None,
            native_dtype_extensions: true,
        }
    }

    pub(crate) fn new_with_native_dtype_extensions(
        resources: CpuMemoryResources,
        native_dtype_extensions: bool,
        backend: crate::backend::CpuBackend,
    ) -> Self {
        Self {
            backend,
            resources,
            mode: None,
            native_dtype_extensions,
        }
    }

    /// Construct a factory with an explicit immutable execution policy.
    ///
    /// This avoids process-global environment mutation in conformance and
    /// benchmark adapters while keeping the ordinary provider configuration
    /// compatible with [`EINSUM_MODE_ENV`].
    pub fn with_execution_mode(
        resources: CpuMemoryResources,
        mode: EinsumExecutionMode,
        backend: crate::backend::CpuBackend,
    ) -> Self {
        Self {
            backend,
            resources,
            mode: Some(mode),
            native_dtype_extensions: true,
        }
    }
}

impl Default for EinsumFactory {
    fn default() -> Self {
        Self::new(
            CpuMemoryResources::default(),
            crate::backend::CpuBackend::detect(),
        )
    }
}

impl KernelFactory for EinsumFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[nxrt_ir::Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        if self.native_dtype_extensions {
            unsupported_reason_for_native_opset(node, opset, shapes, input_dtypes)
        } else {
            unsupported_reason_for_opset(node, opset, shapes, input_dtypes)
        }
    }

    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let equation = equation(node)?;
        let input_shape_refs: Vec<_> = input_shapes.iter().map(Vec::as_slice).collect();
        let schema = EinsumSchema::resolve(node.local_opset().unwrap_or(12))
            .map_err(|error| EpError::KernelFailed(format!("Einsum: {error}")))?;
        let plan = EinsumShapePlan::build_for_schema(equation, &input_shape_refs, schema).map_err(
            |error| {
                EpError::KernelFailed(format!(
                    "Einsum: canonical planning failed for `{equation}`: {error}"
                ))
            },
        )?;
        let mode = self.mode.map_or_else(execution_mode, Ok)?;
        let flops = match plan.planning_classification() {
            EinsumPlanningClassification::Gemm(gemm) => gemm_flops(gemm),
            _ => None,
        };
        Ok(Box::new(EinsumKernel::new(
            plan,
            MatMulKernel::new(self.resources.clone(), None, self.backend),
            mode,
            &input_shape_refs,
            flops,
            self.backend,
        )?))
    }
}

fn equation(node: &Node) -> Result<&str> {
    let attribute = node.attr("equation").ok_or_else(|| {
        EpError::KernelFailed(
            "Einsum: missing required string attribute `equation`. HOW: export the node \
             with its ONNX equation attribute."
                .into(),
        )
    })?;
    attribute.as_str().ok_or_else(|| {
        EpError::KernelFailed(
            "Einsum: attribute `equation` must be valid UTF-8 STRING data. HOW: encode an ASCII \
             einsum equation such as `ik,kj->ij`."
                .into(),
        )
    })
}

fn execution_mode() -> Result<EinsumExecutionMode> {
    match std::env::var(EINSUM_MODE_ENV) {
        Ok(value) if value.eq_ignore_ascii_case("oracle") => Ok(EinsumExecutionMode::Oracle),
        Ok(value)
            if value.eq_ignore_ascii_case("generic")
                || value.eq_ignore_ascii_case("generic-native") =>
        {
            Ok(EinsumExecutionMode::GenericNative)
        }
        Ok(value) if value.eq_ignore_ascii_case("optimized") || value.trim().is_empty() => {
            Ok(EinsumExecutionMode::Optimized)
        }
        Ok(value) => Err(EpError::KernelFailed(format!(
            "Einsum: {EINSUM_MODE_ENV}={value:?} is invalid. HOW: use `optimized` (default), \
             `generic-native`, or `oracle` for a high-precision correctness diagnostic."
        ))),
        Err(std::env::VarError::NotPresent) => Ok(EinsumExecutionMode::Optimized),
        Err(std::env::VarError::NotUnicode(_)) => Err(EpError::KernelFailed(format!(
            "Einsum: {EINSUM_MODE_ENV} is not valid UTF-8. HOW: unset it or use `optimized`, \
             `generic-native`, or `oracle`."
        ))),
    }
}

/// Claim-time capability check shared with [`crate::CpuExecutionProvider`].
///
/// Returning the planner's structured rejection before ORT compiles the node
/// lets another CPU provider take legal but not-yet-native general
/// contractions instead of failing session creation after assignment.
pub fn unsupported_reason_for_opset(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
    input_dtypes: &[DataType],
) -> Option<String> {
    unsupported_reason_with_policy(node, opset, shapes, input_dtypes, false)
}

fn unsupported_reason_for_native_opset(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
    input_dtypes: &[DataType],
) -> Option<String> {
    unsupported_reason_with_policy(node, opset, shapes, input_dtypes, true)
}

fn unsupported_reason_with_policy(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
    input_dtypes: &[DataType],
    native_runtime: bool,
) -> Option<String> {
    let equation = match equation(node) {
        Ok(equation) => equation,
        Err(error) => return Some(error.to_string()),
    };
    if shapes.len() != input_dtypes.len() {
        return Some(format!(
            "Einsum `{equation}` received {} input shape(s) but {} input dtype(s); \
             HOW: finish graph type/shape inference before EP placement",
            shapes.len(),
            input_dtypes.len()
        ));
    }
    let inputs: Vec<_> = shapes
        .iter()
        .zip(input_dtypes)
        .map(|(shape, &dtype)| EinsumInput::new(dtype, shape))
        .collect();
    let planned = if native_runtime {
        EinsumPlan::build_for_native_opset(equation, &inputs, opset)
    } else {
        EinsumPlan::build_for_opset(equation, &inputs, opset)
    };
    match planned {
        Ok(_) => None,
        Err(error) => Some(format!(
            "Einsum canonical planning rejected `{equation}`: {error}"
        )),
    }
}

mod planning;

mod execution;

macro_rules! impl_einsum_float32_accumulator {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl EinsumElement for $ty {
                fn write_accumulators(output: &mut TensorMut, data: &[f32]) -> Result<()> {
                    write_dense_f32_narrow("Einsum", output, data)
                }
            }
        )+
    };
}

macro_rules! impl_einsum_integer {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl EinsumElement for $ty {
                fn write_accumulators(output: &mut TensorMut, data: &[$ty]) -> Result<()> {
                    write_dense::<$ty>(output, data)
                }
            }
        )+
    };
}

mod iteration;
use iteration::*;

fn validate_iteration_address_range(
    equation: &str,
    input: &TensorView,
    shape: &[usize],
    strides: &[i128],
) -> Result<()> {
    let (mut minimum, mut maximum) = (0i128, 0i128);
    for (&extent, &stride) in shape.iter().zip(strides) {
        let span = i128::try_from(extent.saturating_sub(1))
            .ok()
            .and_then(|extent| extent.checked_mul(stride))
            .ok_or_else(|| geometry_overflow(equation, "GenericNative address range"))?;
        if span < 0 {
            minimum = minimum
                .checked_add(span)
                .ok_or_else(|| geometry_overflow(equation, "GenericNative minimum address"))?;
        } else {
            maximum = maximum
                .checked_add(span)
                .ok_or_else(|| geometry_overflow(equation, "GenericNative maximum address"))?;
        }
    }
    if minimum < isize::MIN as i128 || maximum > isize::MAX as i128 {
        return Err(geometry_overflow(equation, "GenericNative element address"));
    }
    let element_size = input.dtype.byte_size() as i128;
    let origin = i128::try_from(input.data.0 as usize)
        .ok()
        .and_then(|base| base.checked_add(input.byte_offset as i128))
        .ok_or_else(|| geometry_overflow(equation, "GenericNative byte origin"))?;
    let first = minimum
        .checked_mul(element_size)
        .and_then(|offset| origin.checked_add(offset))
        .ok_or_else(|| geometry_overflow(equation, "GenericNative minimum byte address"))?;
    let end = maximum
        .checked_mul(element_size)
        .and_then(|offset| origin.checked_add(offset))
        .and_then(|last| last.checked_add(element_size))
        .ok_or_else(|| geometry_overflow(equation, "GenericNative maximum byte address"))?;
    if first < 0 || end > usize::MAX as i128 {
        return Err(geometry_overflow(
            equation,
            "GenericNative host pointer range",
        ));
    }
    Ok(())
}

fn decode_row_major(mut linear: usize, shape: &[usize], coordinates: &mut [usize]) {
    debug_assert_eq!(shape.len(), coordinates.len());
    for axis in (0..shape.len()).rev() {
        coordinates[axis] = linear % shape[axis];
        linear /= shape[axis];
    }
}

fn generic_output_tile(reduction_len: usize, operand_count: usize, output_len: usize) -> usize {
    const TARGET_WORK_ITEMS_PER_TILE: usize = 32 * 1024;
    let work_per_output = reduction_len.saturating_mul(operand_count).max(1);
    TARGET_WORK_ITEMS_PER_TILE
        .div_ceil(work_per_output)
        .clamp(1, output_len)
}

fn accumulator_element_size(dtype: DataType) -> usize {
    match dtype {
        DataType::Float16 | DataType::BFloat16 => std::mem::size_of::<f32>(),
        _ => dtype.byte_size(),
    }
}

#[derive(Clone, Debug)]
struct Layout {
    shape: Vec<usize>,
    strides: Vec<i64>,
}

fn unique_operand_layout(input: &TensorView, operand: &EinsumOperandPlan) -> Result<Layout> {
    let mut shape = Vec::with_capacity(operand.unique_axes().len());
    let mut strides = Vec::with_capacity(operand.unique_axes().len());
    for axis in operand.unique_axes() {
        let &first = axis.input_axes().first().ok_or_else(|| {
            EpError::KernelFailed("Einsum canonical operand axis has no physical axis".into())
        })?;
        shape.push(input.shape[first]);
        let stride = axis.input_axes().iter().try_fold(0i64, |sum, &physical| {
            sum.checked_add(input.strides[physical]).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Einsum diagonal stride overflowed for input #{} axis {physical}",
                    operand.input()
                ))
            })
        })?;
        strides.push(stride);
    }
    Ok(Layout { shape, strides })
}

fn permutation_layout(
    input: &TensorView,
    operand: &EinsumOperandPlan,
    permutation: &EinsumPermutationPlan,
) -> Result<Layout> {
    let unique = unique_operand_layout(input, operand)?;
    let mut shape = Vec::with_capacity(permutation.output_to_operand_axis().len());
    let mut strides = Vec::with_capacity(permutation.output_to_operand_axis().len());
    for &axis in permutation.output_to_operand_axis() {
        shape.push(*unique.shape.get(axis).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Einsum `{}` permutation references missing operand axis {axis}",
                permutation.input()
            ))
        })?);
        strides.push(unique.strides[axis]);
    }
    Ok(Layout { shape, strides })
}

fn ordered_operand_layout(
    input: &TensorView,
    operand: &EinsumOperandPlan,
    order: &[Option<usize>],
) -> Result<Layout> {
    let unique = unique_operand_layout(input, operand)?;
    let mut shape = Vec::with_capacity(order.len());
    let mut strides = Vec::with_capacity(order.len());
    for entry in order {
        match entry {
            Some(axis) => {
                shape.push(*unique.shape.get(*axis).ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "Einsum input #{} GEMM order references missing unique axis {axis}",
                        operand.input()
                    ))
                })?);
                strides.push(unique.strides[*axis]);
            }
            None => {
                shape.push(1);
                strides.push(0);
            }
        }
    }
    Ok(Layout { shape, strides })
}

fn collapse_operand_layout(
    ordered: &Layout,
    batch_rank: usize,
    rows_rank: usize,
    columns_rank: usize,
) -> Option<Layout> {
    if ordered.shape.len() != batch_rank + rows_rank + columns_rank {
        return None;
    }
    let (rows, row_stride) = collapse_group(
        &ordered.shape[batch_rank..batch_rank + rows_rank],
        &ordered.strides[batch_rank..batch_rank + rows_rank],
    )?;
    let (columns, column_stride) = collapse_group(
        &ordered.shape[batch_rank + rows_rank..],
        &ordered.strides[batch_rank + rows_rank..],
    )?;
    let mut shape = ordered.shape[..batch_rank].to_vec();
    shape.extend([rows, columns]);
    let mut strides = ordered.strides[..batch_rank].to_vec();
    strides.extend([row_stride, column_stride]);
    Some(Layout { shape, strides })
}

fn collapse_group(shape: &[usize], strides: &[i64]) -> Option<(usize, i64)> {
    if shape.is_empty() {
        return Some((1, 0));
    }
    let extent = shape
        .iter()
        .try_fold(1usize, |value, &dim| value.checked_mul(dim))?;
    if extent == 0 {
        return Some((0, 1));
    }
    let mut base_stride = None;
    let mut inner_extent = 1usize;
    for (&dim, &stride) in shape.iter().zip(strides).rev() {
        if dim <= 1 {
            continue;
        }
        match base_stride {
            None => base_stride = Some(stride),
            Some(base) => {
                let expected = i128::from(base) * i128::try_from(inner_extent).ok()?;
                if expected != i128::from(stride) {
                    return None;
                }
            }
        }
        inner_extent = inner_extent.checked_mul(dim)?;
    }
    Some((extent, base_stride.unwrap_or(0)))
}

fn collapsed_output_layout(
    plan: &EinsumShapePlan,
    gemm: &EinsumContractionPlan,
    output: &TensorMut,
) -> Option<Layout> {
    let canonical_shape = canonical_output_shape(plan, gemm).ok()?;
    let canonical_strides = canonical_output_strides(plan, gemm, output).ok()?;
    collapse_operand_layout(
        &Layout {
            shape: canonical_shape,
            strides: canonical_strides,
        },
        gemm.batch_axes().len(),
        gemm.left_free_axes().len(),
        gemm.right_free_axes().len(),
    )
}

fn canonical_output_shape(
    plan: &EinsumShapePlan,
    gemm: &EinsumContractionPlan,
) -> Result<Vec<usize>> {
    let mut axes = Vec::new();
    axes.extend_from_slice(gemm.batch_axes());
    axes.extend_from_slice(gemm.left_free_axes());
    axes.extend_from_slice(gemm.right_free_axes());
    axes_shape(plan, &axes)
}

fn canonical_output_strides(
    plan: &EinsumShapePlan,
    gemm: &EinsumContractionPlan,
    output: &TensorMut,
) -> Result<Vec<i64>> {
    if gemm.output_permutation().len() != output.shape.len() {
        return Err(EpError::KernelFailed(format!(
            "Einsum `{}` output permutation rank {} does not match output rank {}",
            plan.equation(),
            gemm.output_permutation().len(),
            output.shape.len()
        )));
    }
    let mut canonical = vec![None; gemm.output_permutation().len()];
    for (requested, &canonical_axis) in gemm.output_permutation().iter().enumerate() {
        let slot = canonical.get_mut(canonical_axis).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Einsum `{}` output permutation references canonical axis {canonical_axis}",
                plan.equation()
            ))
        })?;
        if slot.replace(output.strides[requested]).is_some() {
            return Err(EpError::KernelFailed(format!(
                "Einsum `{}` output permutation repeats canonical axis {canonical_axis}",
                plan.equation()
            )));
        }
    }
    canonical
        .into_iter()
        .map(|stride| {
            stride.ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Einsum `{}` output permutation omitted a canonical axis",
                    plan.equation()
                ))
            })
        })
        .collect()
}

fn write_canonical_output(
    plan: &EinsumShapePlan,
    gemm: &EinsumContractionPlan,
    data: &[f32],
    output: &mut TensorMut,
) -> Result<()> {
    let shape = canonical_output_shape(plan, gemm)?;
    let strides = canonical_output_strides(plan, gemm, output)?;
    let mut canonical = TensorMut::new(output.data, output.dtype, &shape, &strides, output.device)
        .with_byte_offset(output.byte_offset);
    write_dense_f32_narrow("Einsum", &mut canonical, data)
}

fn flattened_gemm_shape(batch_shape: &[usize], rows: usize, columns: usize) -> Vec<usize> {
    let mut shape = batch_shape.to_vec();
    shape.extend([rows, columns]);
    shape
}

fn axes_shape(plan: &EinsumShapePlan, axes: &[EinsumAxis]) -> Result<Vec<usize>> {
    axes.iter()
        .map(|axis| {
            plan.logical_axes()
                .iter()
                .find(|logical| logical.axis() == *axis)
                .and_then(|logical| logical.dimension().as_static())
                .ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "Einsum `{}` execution plan has no concrete extent for {axis}",
                        plan.equation()
                    ))
                })
        })
        .collect()
}

fn checked_numel(label: &str, shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |value, &dim| value.checked_mul(dim))
        .ok_or_else(|| EpError::KernelFailed(format!("Einsum {label} element count overflowed")))
}

fn geometry_overflow(equation: &str, target: &str) -> EpError {
    EpError::KernelFailed(format!(
        "Einsum `{equation}` {target} overflowed usize; HOW: use smaller concrete dimensions"
    ))
}

fn gemm_flops(gemm: &EinsumContractionPlan) -> Option<u64> {
    let geometry = gemm.geometry();
    [
        geometry.batch().as_static()?,
        geometry.m().as_static()?,
        geometry.k().as_static()?,
        geometry.n().as_static()?,
        2,
    ]
    .into_iter()
    .try_fold(1u64, |value, factor| {
        value.checked_mul(u64::try_from(factor).ok()?)
    })
}

#[derive(Clone, Copy)]
struct TreeChoice {
    candidate: usize,
    bytes: usize,
}

fn select_tree_choice(
    plan: &EinsumShapePlan,
    tree: &EinsumContractionTreePlan,
    input_shapes: &[&[usize]],
    output_shape: &[usize],
    accumulator_size: usize,
) -> Result<Option<TreeChoice>> {
    if tree.quality() == EinsumPlannerQuality::GenericNativeFallback {
        return Ok(None);
    }
    let Some(concrete) = plan
        .resolve_concrete_contraction_tree(input_shapes, accumulator_size)
        .map_err(|error| {
            EpError::KernelFailed(format!(
                "Einsum `{}` could not resolve its concrete contraction tree: {error}",
                plan.equation()
            ))
        })?
    else {
        return Ok(None);
    };
    let mut candidates = BTreeMap::new();
    for candidate in concrete
        .candidates()
        .iter()
        .filter(|candidate| candidate.cost().is_some())
    {
        let (index, supported) = tree.candidates().iter().enumerate()
            .filter(|(_, structural)| structural.id() == candidate.id())
            .find_map(|(index, structural)| structural.supported().map(|supported| (index, supported)))
            .ok_or_else(|| EpError::KernelFailed(format!(
                "Einsum `{}` concrete candidate `{}` has no supported structural plan; rebuild canonical planning",
                plan.equation(), candidate.id()
            )))?;
        let bytes = contraction_tree_workspace_bytes(
            plan.equation(),
            plan,
            supported,
            output_shape,
            accumulator_size,
        )?;
        candidates.insert(
            candidate.id().clone(),
            TreeChoice {
                candidate: index,
                bytes,
            },
        );
    }
    Ok(concrete
        .preferred_candidate_matching(|candidate| {
            candidates
                .get(candidate.id())
                .is_some_and(|choice| choice.bytes <= EINSUM_TREE_WORKSPACE_LIMIT)
        })
        .and_then(|selected| candidates.get(selected.id()).copied()))
}

/// Caller proves CPU accessibility, exclusive backing for the whole closure,
/// and a lifetime covering all accesses. Layout validation alone is not proof.
unsafe fn with_accumulator<T: Copy, R>(
    workspace: Option<WorkspaceView>,
    len: usize,
    execute: impl FnOnce(&mut [MaybeUninit<T>]) -> Result<R>,
) -> Result<R> {
    let region = AllocationLayout::array::<T>(len).map_err(|_| {
        EpError::KernelFailed(format!(
            "Einsum cannot address {len} accumulator elements of {} bytes; reduce the output shape",
            std::mem::size_of::<T>()
        ))
    })?;
    let [view] = WorkspaceLayout::new([region])?.bind(workspace)?;
    let pointer = if len == 0 {
        std::ptr::NonNull::<MaybeUninit<T>>::dangling().as_ptr()
    } else {
        view.ptr().0.cast::<MaybeUninit<T>>()
    };
    // SAFETY: caller supplies exclusive live backing; checked layout covers len.
    execute(unsafe { std::slice::from_raw_parts_mut(pointer, len) })
}

unsafe fn initialized<T>(storage: &[MaybeUninit<T>]) -> &[T] {
    // SAFETY: caller proves every element has been initialized before reading.
    unsafe { std::slice::from_raw_parts(storage.as_ptr().cast(), storage.len()) }
}

/// The canonical output remains live during packing and compute: these
/// regions add, unlike attention's sequential maximum phase.
struct GemmWorkspacePlan {
    phase: OperationPlan,
    minimum: WorkspaceLayout<2>,
    preferred: WorkspaceLayout<2>,
}
impl GemmWorkspacePlan {
    fn new(len: usize, phase: OperationPlan) -> Result<Self> {
        let accumulator = AllocationLayout::array::<f32>(len).map_err(|_| {
            EpError::KernelFailed(
                "Einsum GEMM accumulator exceeds addressable storage; reduce the output dimensions"
                    .into(),
            )
        })?;
        let requirement = phase.requirement();
        let zero = AllocationLayout::new::<()>();
        let minimum = WorkspaceLayout::new([accumulator, zero])?;
        let preferred = AllocationLayout::from_size_align(
            requirement.capacity.preferred() as usize,
            requirement.alignment,
        )
        .ok()
        .and_then(|region| WorkspaceLayout::new([accumulator, region]).ok())
        .unwrap_or(minimum);
        Ok(Self {
            phase,
            minimum,
            preferred,
        })
    }
    fn requirement(&self) -> WorkspaceRequirement {
        WorkspaceRequirement {
            capacity: nxrt_ep_api::CapacityRange::new(
                self.minimum.bytes() as u64,
                self.preferred.bytes() as u64,
            )
            .expect("GEMM preferred includes accumulator"),
            alignment: self.preferred.alignment().max(self.minimum.alignment()),
            ..WorkspaceRequirement::NONE
        }
    }
    fn layout(&self, workspace: Option<WorkspaceView>) -> WorkspaceLayout<2> {
        if workspace.map_or(0, |v| v.bytes()) >= self.preferred.bytes() {
            self.preferred
        } else {
            self.minimum
        }
    }
    fn selected_bytes(&self, workspace: Option<WorkspaceView>) -> usize {
        self.layout(workspace).bytes()
    }
    fn bind(&self, workspace: Option<WorkspaceView>) -> Result<[WorkspaceView; 2]> {
        self.layout(workspace).bind(workspace)
    }
}

unsafe fn with_zeroed_accumulator<T: Default + Copy, R>(
    workspace: Option<WorkspaceView>,
    len: usize,
    execute: impl FnOnce(&mut [T]) -> Result<R>,
) -> Result<R> {
    // SAFETY: forwards the caller's backing/exclusivity proof.
    unsafe {
        with_accumulator(workspace, len, |storage: &mut [MaybeUninit<T>]| {
            for element in storage.iter_mut() {
                element.write(T::default());
            }
            // Every element now contains a valid initialized T.
            execute(std::slice::from_raw_parts_mut(
                storage.as_mut_ptr().cast(),
                storage.len(),
            ))
        })
    }
}

fn resize_scratch<T: Default>(buffer: &mut Vec<T>, len: usize) -> Result<()> {
    if len > buffer.len() {
        buffer
            .try_reserve_exact(len - buffer.len())
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "Einsum could not reserve {} bytes of typed temporary workspace: {error}",
                    len.saturating_mul(std::mem::size_of::<T>())
                ))
            })?;
    }
    buffer.resize_with(len, T::default);
    Ok(())
}

fn views_may_overlap(input: &TensorView, output: &TensorMut) -> bool {
    fn byte_range(
        base: usize,
        byte_offset: usize,
        shape: &[usize],
        strides: &[i64],
        element_size: usize,
    ) -> Option<(i128, i128)> {
        if checked_numel("alias-check", shape).ok()? == 0 {
            return Some((0, 0));
        }
        let range = nxrt_ir::ViewElementRange::new(shape, strides).ok()??;
        let (minimum, maximum) = (range.minimum(), range.maximum());
        let origin = i128::try_from(base)
            .ok()?
            .checked_add(i128::try_from(byte_offset).ok()?)?;
        let element_size = i128::try_from(element_size).ok()?;
        let start = origin.checked_add(minimum.checked_mul(element_size)?)?;
        let end = origin
            .checked_add(maximum.checked_mul(element_size)?)?
            .checked_add(element_size)?;
        Some((start, end))
    }

    let element_size = input.dtype.byte_size();
    if element_size == 0 || output.dtype.byte_size() != element_size {
        return true;
    }
    let Some(input_range) = byte_range(
        input.data.0 as usize,
        input.byte_offset,
        input.shape,
        input.strides,
        element_size,
    ) else {
        return true;
    };
    let Some(output_range) = byte_range(
        output.data.0 as usize,
        output.byte_offset,
        output.shape,
        output.strides,
        element_size,
    ) else {
        return true;
    };
    input_range.0 < output_range.1 && output_range.0 < input_range.1
}

/// Selected bound phase capacity plus materialized input scratch for the most
/// recent successful dispatch. A bound fallback region may remain untouched;
/// this is not allocation traffic, touched bytes or RSS. `None` means unknown.
#[doc(hidden)]
pub fn benchmark_last_workspace_bytes(kernel: &dyn Kernel) -> Option<usize> {
    let kernel = kernel.as_any().downcast_ref::<EinsumKernel>()?;
    let bytes = kernel.last_workspace_bytes.load(Ordering::Relaxed);
    (bytes != usize::MAX).then_some(bytes)
}

/// Execute one validation dispatch and return the native branch that fired.
///
/// The timed benchmark calls [`Kernel::execute_in_context`]. This probe uses
/// the same dispatcher once before timing so route evidence is observed rather
/// than inferred from the equation or expected layout.
#[doc(hidden)]
pub fn benchmark_execute_route(
    kernel: &dyn Kernel,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    workspace: Option<WorkspaceView>,
) -> Result<Option<&'static str>> {
    let Some(kernel) = kernel.as_any().downcast_ref::<EinsumKernel>() else {
        return Ok(None);
    };
    kernel
        .execute_with_route(inputs, outputs, workspace)
        .map(|route| Some(route.label()))
}

#[cfg(test)]
mod tests;

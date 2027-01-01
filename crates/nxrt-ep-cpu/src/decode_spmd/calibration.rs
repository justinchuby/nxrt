use super::*;

// ---------------------------------------------------------------------------
// Adaptive calibration (opt-in via =auto): pick the pool or the flat path by
// measuring the live decode step both ways, keeping the faster one.
// ---------------------------------------------------------------------------

/// Which decode path a single adaptive-mode decode step should take. Both paths
/// are token-exact, so the choice never changes the emitted tokens -- only how
/// fast the step runs. The flat and pool paths use different floating-point
/// reduction orders, so switching between them can produce different logits under
/// greedy decode. The calibrator freezes the path once committed to avoid
/// mid-generation non-determinism.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AutoPath {
    /// Dispatch this step's projections to the persistent SPMD pool.
    Pool,
    /// Run this step on the flat Rayon decode pool (the safe default under load).
    Flat,
}

/// Decode steps spent on the pool before the first measurement, so the pool's
/// one-time constant weights are prepacked and node-locally first-touched (see
/// [`SpmdDecodePools::place_rows`]) and caches are warm before it is timed.
/// Without this the pool would be measured reading cross-node memory and unfairly
/// lose; it is a handful of steps, amortized over the whole generation.
pub(super) const CALIB_WARMUP_STEPS: u64 = 2;

/// Samples collected per path during a probe. The decision uses the median, so an
/// odd count with a small majority rejects a single load-spike outlier while
/// keeping the probe short (a probe costs `2 * CALIB_PROBE_SAMPLES` real steps,
/// half of them possibly-slower pool steps).
pub(super) const CALIB_PROBE_SAMPLES: usize = 5;

/// Hysteresis margin: the pool is adopted only when its median step time is at
/// least this percent faster than the flat path. Biases toward the flat path (the
/// regression-safe default) and prevents flapping when the two paths are close.
pub(super) const CALIB_SWITCH_MARGIN_PCT: u64 = 8;

/// Samples discarded at the start of each probe block. The persistent pool's
/// worker threads keep spinning for a short while after their last dispatch, so
/// the *first* flat step after a pool step (and vice-versa) is polluted by the
/// other path's threads still winding down. Discarding the transition sample
/// makes each block measure its path in isolation -- critical because measuring
/// flat while pool workers are still hot makes flat look slow and would bias the
/// choice *toward* the pool (the regression). See the block-ordered probe below.
pub(super) const CALIB_PROBE_DISCARD: usize = 1;

/// A probe block is treated as **contended** (a co-tenant burst landed on it, so
/// its median overstates that path's true cost) when its fast-half spread
/// `(median - min) / median` exceeds this percent. Every decode step does the
/// identical M=1 work, so an *uncontended* block -- whether uniformly fast (idle)
/// or uniformly slow (sustained load) -- has a tiny spread; only a transient burst
/// that hits some, but not all, of the block's steps inflates it. Sized above the
/// observed clean-block jitter (flat blocks measured ~1-7%; a burst-poisoned pool
/// block measured ~28%) so sustained load is *not* misread as a burst (it commits
/// flat as before) while a transient burst *is* caught.
pub(super) const CALIB_CONTENDED_SPREAD_PCT: u64 = 15;

/// Maximum times a single recalibration re-collects its probe when a block looks
/// contended before giving up and committing on the (possibly noisy) median. A
/// small bound guarantees the calibrator always commits within a handful of
/// probes -- a genuinely (uniformly) loaded host re-probes at most this many times
/// then correctly commits flat, so re-probing can never loop or sustain overhead.
pub(super) const CALIB_MAX_REPROBES: u32 = 3;

/// The calibration probe measures the two paths in **separate contiguous blocks**
/// (all flat, then all pool) rather than interleaving them, so a just-finished
/// pool step's still-spinning workers never pollute a flat measurement. Flat is
/// measured first, while the pool is quiesced (parked), which is exactly the
/// steady state a committed-flat adaptive run experiences.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CalibPhase {
    /// Warm the pool (prepack + node-local first-touch) before any measurement.
    Warmup,
    /// Collect the flat block, with the pool quiesced (its worker threads parked).
    ProbeFlat,
    /// Collect the pool block.
    ProbePool,
    /// Run the committed path until the recalibration period elapses.
    Committed,
}

/// Runtime calibrate-and-pick state machine for `Adaptive` mode (`=auto`).
///
/// # Why this cannot regress under load
///
/// * The committed path starts as -- and defaults back to -- [`AutoPath::Flat`],
///   today's flat decode path. A host that never lets the pool win keeps running
///   exactly the flat path.
/// * The pool is adopted only when its *measured* median step time beats the flat
///   path's by [`CALIB_SWITCH_MARGIN_PCT`]. Under co-tenant load the spinning
///   pool is slower, so it never clears the bar and the flat path stays committed.
/// * Flat and pool are measured in **separate blocks** (flat first, pool
///   quiesced), with the transition sample discarded ([`CALIB_PROBE_DISCARD`]),
///   so a pool step's still-spinning workers cannot make the flat measurement
///   look slow. (An interleaved probe *did* mis-commit to the pool under load;
///   see `.squad/decisions.md`, Hudson 2026-07-24.)
/// * The only pool work done while the flat path is committed is a bounded probe
///   (`<= CALIB_PROBE_SAMPLES` pool steps during calibration, plus a one-time
///   warmup), so the worst case is a small number of possibly-slower steps during
///   the initial calibration -- never a sustained regression.
/// * A probe block hit by a *transient* co-tenant burst (non-uniform samples --
///   see [`block_contended`]) is discarded and re-collected (bounded by
///   [`CALIB_MAX_REPROBES`]) rather than committed, so a momentary spike on the
///   pool block no longer locks the slower flat path in permanently. A
///   *uniformly* slow block (genuine sustained load) is never flagged, so this
///   only ever avoids acting on unreliable data -- it cannot regress a clean or a
///   steadily-loaded measurement.
///
/// # Path freezing
///
/// Once the calibrator commits to a path (pool or flat), it stays committed
/// permanently. The flat and pool paths use different floating-point reduction
/// orders, so switching mid-generation changes logits and produces different
/// tokens under greedy decode. A host that becomes loaded after commitment will
/// run the (now-suboptimal) pool path for the rest of the session; this is
/// the correct trade-off because deterministic output is more important than
/// adapting to load changes. Use `NXRT_CPU_DECODE_PERSISTENT_POOL=0` to
/// force flat if the host is known to be loaded.
///
/// The decision logic is pure (no threads, no clock; the only env read is an
/// optional `NXRT_CALIB_DEBUG` diagnostic print that never affects the choice), so
/// it is unit-tested deterministically by feeding synthetic per-path samples.
pub(super) struct Calibrator {
    pub(super) phase: CalibPhase,
    pub(super) warmup_left: u64,
    pub(super) discard_left: usize,
    pub(super) pool_ns: Vec<u64>,
    pub(super) flat_ns: Vec<u64>,
    pub(super) committed: AutoPath,
    pub(super) reprobes_left: u32,
}

impl Calibrator {
    pub(super) fn new() -> Self {
        Self {
            phase: CalibPhase::Warmup,
            warmup_left: CALIB_WARMUP_STEPS,
            discard_left: 0,
            pool_ns: Vec::with_capacity(CALIB_PROBE_SAMPLES),
            flat_ns: Vec::with_capacity(CALIB_PROBE_SAMPLES),
            // Default to the flat path: the safe, no-regression baseline that a
            // host which never lets the pool win keeps forever.
            committed: AutoPath::Flat,
            reprobes_left: CALIB_MAX_REPROBES,
        }
    }

    /// The path the next decode step should take. Warmup uses the pool (to place
    /// weights node-locally); the probe runs the flat block then the pool block;
    /// a committed phase returns the committed path.
    pub(super) fn choose(&self) -> AutoPath {
        match self.phase {
            CalibPhase::Warmup | CalibPhase::ProbePool => AutoPath::Pool,
            CalibPhase::ProbeFlat => AutoPath::Flat,
            CalibPhase::Committed => self.committed,
        }
    }

    /// Feed back the measured wall time (nanoseconds) of a step that took `path`.
    pub(super) fn record(&mut self, path: AutoPath, ns: u64) {
        match self.phase {
            CalibPhase::Warmup => {
                self.warmup_left = self.warmup_left.saturating_sub(1);
                if self.warmup_left == 0 {
                    self.enter_flat_probe();
                }
            }
            CalibPhase::ProbeFlat => {
                if path == AutoPath::Flat {
                    self.push_sample_or_discard(ns, true);
                }
                if self.flat_ns.len() >= CALIB_PROBE_SAMPLES {
                    self.enter_pool_probe();
                }
            }
            CalibPhase::ProbePool => {
                if path == AutoPath::Pool {
                    self.push_sample_or_discard(ns, false);
                }
                if self.pool_ns.len() >= CALIB_PROBE_SAMPLES {
                    self.commit_from_samples();
                }
            }
            CalibPhase::Committed => {
                // Path is frozen once committed. The flat and pool paths use
                // different FP reduction orders, so switching mid-generation
                // produces non-deterministic tokens under greedy decode.
            }
        }
    }

    /// Record a sample into the current block, discarding the leading transition
    /// sample(s) so the other path's winding-down threads do not pollute it.
    pub(super) fn push_sample_or_discard(&mut self, ns: u64, flat: bool) {
        if self.discard_left > 0 {
            self.discard_left -= 1;
            return;
        }
        let block = if flat {
            &mut self.flat_ns
        } else {
            &mut self.pool_ns
        };
        if block.len() < CALIB_PROBE_SAMPLES {
            block.push(ns);
        }
    }

    pub(super) fn enter_flat_probe(&mut self) {
        self.phase = CalibPhase::ProbeFlat;
        self.flat_ns.clear();
        self.pool_ns.clear();
        self.discard_left = CALIB_PROBE_DISCARD;
    }

    pub(super) fn enter_pool_probe(&mut self) {
        self.phase = CalibPhase::ProbePool;
        self.discard_left = CALIB_PROBE_DISCARD;
    }

    pub(super) fn commit_from_samples(&mut self) {
        let pool = median_ns(&mut self.pool_ns);
        let flat = median_ns(&mut self.flat_ns);
        // A transient co-tenant burst that lands on part of a probe block inflates
        // that block's median above the path's true cost, which can lock in the
        // wrong path for the whole recalibration period (observed: a burst on the
        // pool block poisoned its median and stuck decode on the flat path for 600
        // steps). When a block looks contended (non-uniform -- see
        // `CALIB_CONTENDED_SPREAD_PCT`) and re-probe budget remains, discard this
        // probe and re-collect rather than commit on unreliable data. A uniformly
        // slow block (genuine sustained load) is NOT flagged, so a loaded host
        // still commits flat exactly as before -- this only ever avoids acting on
        // a burst-poisoned probe, so it cannot regress a clean measurement.
        let contended =
            block_contended(pool, &self.pool_ns) || block_contended(flat, &self.flat_ns);
        if contended && self.reprobes_left > 0 {
            self.reprobes_left -= 1;
            if std::env::var("NXRT_CALIB_DEBUG").is_ok() {
                eprintln!(
                    "NXRT_CALIB: contended probe (pool_median={}us flat_median={}us) -> re-probe ({} left)",
                    pool / 1000,
                    flat / 1000,
                    self.reprobes_left,
                );
            }
            self.enter_flat_probe();
            return;
        }
        // Adopt the pool only when it is at least CALIB_SWITCH_MARGIN_PCT faster:
        // pool <= flat * (100 - margin) / 100. Use u128 so the multiply cannot
        // overflow for pathologically large samples.
        let pool_scaled = u128::from(pool) * 100;
        let flat_scaled = u128::from(flat) * u128::from(100 - CALIB_SWITCH_MARGIN_PCT);
        self.committed = if pool_scaled <= flat_scaled {
            AutoPath::Pool
        } else {
            AutoPath::Flat
        };
        if std::env::var("NXRT_CALIB_DEBUG").is_ok() {
            eprintln!(
                "NXRT_CALIB: pool_median={}us flat_median={}us margin={}% -> {:?} (pool_samples={:?} flat_samples={:?})",
                pool / 1000,
                flat / 1000,
                CALIB_SWITCH_MARGIN_PCT,
                self.committed,
                self.pool_ns.iter().map(|n| n / 1000).collect::<Vec<_>>(),
                self.flat_ns.iter().map(|n| n / 1000).collect::<Vec<_>>(),
            );
        }
        self.phase = CalibPhase::Committed;
        // Path is frozen permanently — no re-probe. See the "Path freezing"
        // section in the struct-level docs.
        self.reprobes_left = CALIB_MAX_REPROBES;
        self.pool_ns.clear();
        self.flat_ns.clear();
    }
}

/// Whether a probe block was contended by a *transient* burst: its fast-half
/// spread `(median - min) / median` exceeds [`CALIB_CONTENDED_SPREAD_PCT`]. Every
/// M=1 decode step does identical work, so an uncontended block -- uniformly fast
/// (idle) or uniformly slow (sustained load) -- has a tiny spread; only a burst
/// that hits some steps but not others pulls the median well above the min. Empty
/// or single-sample blocks are never flagged (no spread to measure). Pure, so the
/// gate is unit-tested without a clock.
pub(super) fn block_contended(median: u64, samples: &[u64]) -> bool {
    let Some(&min) = samples.iter().min() else {
        return false;
    };
    if median <= min {
        return false;
    }
    u128::from(median - min) * 100 > u128::from(median) * u128::from(CALIB_CONTENDED_SPREAD_PCT)
}

/// Median of the samples (upper-middle for an even count). `u64::MAX` for an empty
/// slice so an unmeasured path never looks like the fast choice.
pub(super) fn median_ns(samples: &mut [u64]) -> u64 {
    if samples.is_empty() {
        return u64::MAX;
    }
    samples.sort_unstable();
    samples[samples.len() / 2]
}

pub(super) fn calibrator() -> &'static Mutex<Calibrator> {
    static CALIBRATOR: OnceLock<Mutex<Calibrator>> = OnceLock::new();
    CALIBRATOR.get_or_init(|| Mutex::new(Calibrator::new()))
}

/// The path the next adaptive-mode decode step should take (see [`Calibrator`]).
pub(crate) fn auto_choose_path() -> AutoPath {
    calibrator()
        .lock()
        .map(|calib| calib.choose())
        // A poisoned lock (a panic in a prior decode step) should never change
        // tokens or crash decode -- fall back to the safe flat path.
        .unwrap_or(AutoPath::Flat)
}

/// Feed the measured wall time of an adaptive-mode decode step back to calibration.
pub(crate) fn auto_record_sample(path: AutoPath, elapsed: Duration) {
    let ns = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
    if let Ok(mut calib) = calibrator().lock() {
        calib.record(path, ns);
    }
}

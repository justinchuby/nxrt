//! Pipeline a private activated projection and its consumer over independent
//! rows. Both device programs keep their own constants. Only the two FP16
//! handoffs alternate, under the existing shared surface lease.
use super::*;
use parallel::{Branch, Dispatch, Interval, Worker};
use std::time::Instant;

/// Accumulated host wall times for paired ANE submissions. The intersection
/// of synchronous calls includes driver waits and cannot identify physical
/// engine residency. Worker startup and input staging can overlap.
#[derive(Debug, Clone, Copy, Default)]
pub struct PipelineTiming {
    pub pairs: u64,
    pub wall_ns: u64,
    pub worker_start_ns: u64,
    pub submit_ns: u64,
    pub staging_ns: u64,
    pub producer_ns: u64,
    pub consumer_ns: u64,
    pub overlap_ns: u64,
    pub drain_ns: u64,
}

impl PipelineTiming {
    fn record(&mut self, wall: Interval, stage: Instant, up: Interval, down: Interval) {
        let ns = |a: Instant, b: Instant| b.saturating_duration_since(a).as_nanos() as u64;
        self.pairs += 1;
        self.wall_ns += ns(wall.start, wall.end);
        self.worker_start_ns += ns(wall.start, down.start);
        self.submit_ns += ns(wall.start, stage);
        self.staging_ns += ns(stage, up.start);
        self.producer_ns += ns(up.start, up.end);
        self.consumer_ns += ns(down.start, down.end);
        self.overlap_ns += ns(up.start.max(down.start), up.end.min(down.end));
        self.drain_ns += ns(up.end.max(down.end), wall.end);
    }
}

pub(super) enum FeedForward {
    Stages { hidden: usize },
    Contraction { smaller: usize },
}

impl FeedForward {
    pub(super) fn schedule(&self) -> parallel::Schedule {
        match self {
            Self::Stages { .. } => parallel::Schedule::Pipeline,
            Self::Contraction { .. } => parallel::Schedule::Contraction,
        }
    }
}

impl Profile {
    // Geometry is fixed when the first prompt binds the shared program.
    pub(super) fn feed_forward(self, r: &Region) -> Option<FeedForward> {
        if self.exact_prefill.is_some()
            || self.decode(r)
            || !r
                .n
                .is_multiple_of(ane::DataType::Float32.aligned_row_stride(1))
        {
            return None;
        }
        let hidden = match r.op {
            Operation::Activated {
                hidden: Some(h), ..
            } => h,
            Operation::SwiGlu { hidden, formats } if hidden > MAX_CHANNELS => {
                // Preserve the existing reduction tree. Only a single add
                // can move to the host without regrouping partial sums.
                let mut parts = hidden_slices(hidden, formats[2]);
                let smaller = parts.next()?.len().min(parts.next()?.len());
                return (parts.next().is_none()
                    && r.n <= self.max_program_bytes / 8 / self.tile_rows)
                    .then_some(FeedForward::Contraction { smaller });
            }
            Operation::SwiGlu { hidden, .. } => hidden,
            _ => return None,
        };
        let stride = ane::DataType::Float16.aligned_row_stride(hidden);
        (stride <= self.max_program_bytes / 4 / self.tile_rows)
            .then_some(FeedForward::Stages { hidden })
    }

    pub(super) fn pipeline_saved_us(self, r: &Region) -> f64 {
        self.pipeline_delta_us(r).max(0.)
    }

    // A split bank incurs one extra launch per tile even if the request
    // cannot overlap any work. Preserve that loss until the workload sum.
    pub(super) fn pipeline_delta_us(self, r: &Region) -> f64 {
        let tile = self.tile_rows.get();
        let h = match self.feed_forward(r) {
            Some(FeedForward::Stages { hidden }) => hidden,
            Some(FeedForward::Contraction { smaller }) => {
                let rows = executed_rows(r.rows, tile, false) as f64;
                let saved = 2. * rows * smaller as f64 * (2. * r.k as f64 + r.n as f64)
                    / (self.ane_gflops * 1000.);
                // Conservative across shared consumers. Post RMS needs two
                // reads and an in-place update. Direct publication saves
                // the update and subsequent reread.
                let traffic = 4. * (rows * r.k as f64 + 3. * r.rows as f64 * r.n as f64)
                    / (self.staging_gb_s * 1000.);
                return saved - r.rows.div_ceil(tile) as f64 * self.dispatch_us - traffic;
            }
            None => return 0.,
        };
        let bytes_per_row = ane::DataType::Float16.aligned_row_stride(h) as f64 * 4.;
        let Plan {
            padding, overlap, ..
        } = schedule(r, tile);
        let saved = 2. * h as f64 * overlap as f64 / (self.ane_gflops * 1000.);
        let staging = (r.rows + padding) as f64 * bytes_per_row / (self.staging_gb_s * 1000.);
        // As for output splits, screen for traffic risk without pricing
        // an IOSurface handoff as a host copy in the ranking.
        let gain = saved - r.rows.div_ceil(tile) as f64 * self.dispatch_us;
        if gain > staging { gain } else { gain.min(0.) }
    }
}

pub(super) struct Plan {
    pub counts: tiles::Counts,
    pub narrow_first: bool,
    padding: usize,
    overlap: u128,
}

// A consumer overlaps the next producer. For adjacent widths a >= b,
// min(a * down, b * up) >= min(b * down, a * up) when up >= down.
// Reversing the order is equivalent to swapping the two rates. Score
// runs of identical widths together, factoring out the hidden dimension.
pub(super) fn schedule(r: &Region, tile: usize) -> Plan {
    let up = if matches!(r.op, Operation::SwiGlu { .. }) {
        2 * r.k
    } else {
        r.k
    };
    let narrow_first = up < r.n;
    let (up, down) = (up.max(r.n), up.min(r.n));
    let (counts, padding, overlap) = tiles::schedule_by(r.rows, tile, false, |counts| {
        let mut previous = 0u128;
        let mut overlap = 0;
        for (width, count) in procedure_widths(tile, false).zip(counts) {
            if count == 0 {
                continue;
            }
            let producer = width as u128 * up as u128;
            let consumer = width as u128 * down as u128;
            overlap += previous.min(producer) + (count - 1) as u128 * consumer.min(producer);
            previous = consumer;
        }
        overlap
    });
    Plan {
        counts,
        narrow_first,
        padding,
        overlap,
    }
}

pub(super) struct Pipeline {
    down: [Arc<Branch>; 2],
    worker: Arc<Mutex<Worker>>,
}

impl Pipeline {
    pub(super) fn bind(
        p: &Procedure,
        peer: &ane::Executable,
        buffers: [ane::TensorData; 2],
        output: &ane::TensorData,
        worker: Arc<Mutex<Worker>>,
    ) -> Result<Self> {
        let &[target] = p.executable.target_tensors() else {
            return Err(error(
                "expected one ANE pipeline handoff. Recompile the projection pair",
            ));
        };
        let spec = p.executable.output(target).map_err(error)?;
        for buffer in &buffers {
            spec.validate(buffer).map_err(error)?;
        }
        let down = buffers.map(|input| {
            Arc::new(Branch {
                executable: peer.clone(),
                input,
                outputs: Box::new([output.clone()]),
            })
        });
        Ok(Self { down, worker })
    }

    pub(super) fn buffer(&self, lane: usize) -> &ane::TensorData {
        &self.down[lane].input
    }

    pub(super) fn step(
        &self,
        (index, current): (usize, &Program),
        next: Option<&Program>,
        stage: impl Fn(&Program, usize) -> Result<()>,
        start: usize,
        counters: &Counters,
    ) -> Result<()> {
        // Alternate by invocation, not row offset. Adjacent procedures
        // may have different widths and alias the same two backing stores.
        let lane = index % 2;
        let up = |p: &Program, dst: &ane::TensorData, offset: usize, timed: bool| -> Result<_> {
            let input = timed.then(Instant::now);
            stage(p, offset)?;
            let begin = timed.then(Instant::now);
            parallel::run(&p.procedure.executable, &p.input, std::slice::from_ref(dst))?;
            let span = input
                .zip(begin)
                .map(|(stage, start)| (stage, start..Instant::now()));
            counters.calls.fetch_add(1, Ordering::Relaxed);
            Ok(span)
        };
        if start == 0 {
            up(current, self.buffer(lane), start, false)?;
        }
        if let Some(next) = next {
            let Path::Pipeline(peer) = &next.path else {
                return Err(error(
                    "inconsistent ANE pipeline procedures. Recompile the projection bank",
                ));
            };
            let mut worker = self
                .worker
                .lock()
                .map_err(|_| error("ANE pipeline worker poisoned. Reload the session"))?;
            let timed = counters.timing.get().is_some();
            let begin = timed.then(Instant::now);
            let (producer, consumer) = worker.join_with(&self.down[lane], timed, || {
                up(
                    next,
                    peer.buffer(1 - lane),
                    start + current.procedure.width,
                    timed,
                )
            })?;
            drop(worker);
            if let (Some(start), Some((stage, up)), Some(down)) = (begin, producer, consumer) {
                let end = Instant::now();
                if let Ok(mut timing) = counters.pipeline_timing.lock() {
                    timing.record(start..end, stage, up, down);
                }
            }
            counters.pipeline_pairs.fetch_add(1, Ordering::Relaxed);
        } else {
            self.down[lane].run()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroUsize;

    #[test]
    fn paired_timing_counts_only_intersecting_calls() {
        let t = Instant::now();
        let at = |n| t + std::time::Duration::from_nanos(n);
        let mut timing = PipelineTiming::default();
        timing.record(t..at(100), at(4), at(35)..at(85), at(8)..at(60));
        timing.record(t..at(100), at(3), at(40)..at(90), at(2)..at(35));
        timing.record(t..at(100), at(4), at(20)..at(40), at(10)..at(99));
        assert_eq!(timing.pairs, 3);
        assert_eq!(timing.wall_ns, 300);
        assert_eq!(timing.submit_ns, 11);
        assert_eq!(timing.worker_start_ns, 20);
        assert_eq!(timing.staging_ns, 84);
        assert_eq!(timing.producer_ns, 120);
        assert_eq!(timing.consumer_ns, 174);
        assert_eq!(timing.overlap_ns, 45);
        assert_eq!(timing.drain_ns, 26);
    }

    #[test]
    fn heavier_consumer_starts_on_the_narrow_tile() {
        let mut region = Region {
            rows: 190,
            k: 1024,
            n: 2048,
            op: Operation::Activated {
                format: Format::Q8_0,
                activation: crate::lower::Activation::Gelu,
                bias: false,
                hidden: Some(4096),
            },
        };
        let plan = schedule(&region, 128);
        assert!(plan.narrow_first);
        assert_eq!(plan.counts, [1, 0, 1, 0, 0]);
        assert_eq!(plan.padding, 2);
        assert_eq!(plan.overlap, 128 * 1024);
        std::mem::swap(&mut region.k, &mut region.n);
        let mirrored = schedule(&region, 128);
        assert!(!mirrored.narrow_first);
        assert_eq!(plan.overlap, mirrored.overlap);
        assert_eq!(plan.counts, mirrored.counts);
    }

    #[test]
    #[ignore = "requires Apple Neural Engine and IOSurface access"]
    fn narrow_first_gelu_pair_publishes_the_padded_wide_tail() -> Result<()> {
        // Each output reads GELU of the first feature in its input row.
        // Distinct values across the 64/128 boundary detect stale handoffs.
        const ROWS: usize = 190;
        let mut up = [0u8; 34];
        up[..2].copy_from_slice(&f16::ONE.to_le_bytes());
        up[2] = 1;
        let mut down = [0u8; 64];
        down[..2].copy_from_slice(&f16::ONE.to_le_bytes());
        let banks = [
            nxrt_ir::TensorBytes::from(up.repeat(32)),
            nxrt_ir::TensorBytes::from(down.repeat(64)),
        ];
        let shared = Arc::new(SharedProgram {
            exact_prefill: None,
            banks: banks.clone().into(),
            surfaces: Some(Arc::default()),
            programs: Default::default(),
            pairing: None,
            tile: 128,
            blockwise: false,
            decode: false,
            compiled: Arc::new(CompiledBank {
                split: Some(parallel::Split {
                    schedule: parallel::Schedule::Pipeline,
                    worker: Arc::new(Mutex::new(Worker::new()?)),
                }),
                ..Default::default()
            }),
        });
        let counters = Arc::<Counters>::default();
        let kernel = Projection {
            region_staging: None,
            layouts: Default::default(),
            boundary: Boundary::Plain,
            post: None,
            shared,
            immutable: true,
            counters: counters.clone(),
            region: Region {
                rows: ROWS,
                k: 32,
                n: 64,
                op: Operation::Activated {
                    format: Format::Q8_0,
                    activation: crate::lower::Activation::Gelu,
                    bias: false,
                    hidden: Some(32),
                },
            },
        };
        let mut src = vec![0f32; ROWS * 32];
        for (i, row) in src.chunks_exact_mut(32).enumerate() {
            row[0] = (i % 3) as f32 - 1.;
        }
        let cpu = DeviceId::cpu();
        let x = TensorView::new(
            ep::DevicePtr(src.as_ptr().cast()),
            DataType::Float32,
            &[ROWS, 32],
            &[32, 1],
            cpu,
        );
        let w = TensorView::new(
            ep::DevicePtr(banks[0].as_ptr().cast()),
            DataType::Uint8,
            &[32, 1, 34],
            &[34, 34, 1],
            cpu,
        );
        let v = TensorView::new(
            ep::DevicePtr(banks[1].as_ptr().cast()),
            DataType::Float16,
            &[64, 32],
            &[32, 1],
            cpu,
        );
        let mut out = vec![f32::NAN; ROWS * 64 + 1];
        let y = TensorMut::new(
            ep::DevicePtrMut(out.as_mut_ptr().cast()),
            DataType::Float32,
            &[ROWS, 64],
            &[64, 1],
            cpu,
        );
        kernel.execute(&[x, w, v], &mut [y])?;
        for (i, row) in out.chunks_exact(64).enumerate() {
            let expected = [-0.1586553, 0., 0.8413447][i % 3];
            assert!(row.iter().all(|v| (v - expected).abs() < 0.002), "row {i}");
        }
        assert!(out[ROWS * 64].is_nan());
        assert_eq!(counters.pipeline_pairs(), 1);
        assert_eq!(counters.padding_rows(), 2);
        assert!(counters.pipeline_timing().is_none());
        Ok(())
    }

    #[test]
    fn pipeline_reserves_a_slot_only_for_overlappable_work() -> Result<()> {
        let mut profile = super::super::tests::profile();
        let mut r = Region {
            k: 2048,
            n: 2048,
            rows: 512,
            op: Operation::SwiGlu {
                hidden: 4096,
                formats: [Format::Q4_0; 3],
            },
        };
        assert!(
            profile.pipeline_saved_us(&r) == 0.,
            "decode shares the same bank"
        );
        profile.min_rows = NonZeroUsize::new(2).unwrap();
        assert!(profile.pipeline_saved_us(&r) > 0.);
        let mut cache = LocalCache {
            pending_splits: [nxrt_ir::NodeId(2)].into(),
            ..LocalCache::default()
        };
        let wide = Region {
            op: Operation::Multi(multi::Group::biased(Format::Q4_0, 8192)),
            n: 8192,
            ..r.clone()
        };
        assert!(profile.split_at(&wide).is_some());
        assert!(
            cache
                .reserve_split(profile, nxrt_ir::NodeId(1), &wide, 1)?
                .is_none()
        );
        let slot = cache
            .reserve_split(profile, nxrt_ir::NodeId(2), &r, 1)?
            .unwrap();
        assert!(matches!(slot.schedule, parallel::Schedule::Pipeline));
        assert!(
            cache
                .reserve_split(profile, nxrt_ir::NodeId(2), &r, 1)?
                .is_none()
        );
        assert!(
            Profile {
                max_program_bytes: 128 * 4096 * 4 - 1,
                ..profile
            }
            .pipeline_saved_us(&r)
                == 0.
        );
        assert!(
            Profile {
                dispatch_us: 10000.,
                ..profile
            }
            .pipeline_saved_us(&r)
                == 0.
        );
        for rows in [1, 128, 129] {
            r.rows = rows;
            assert!(profile.pipeline_saved_us(&r) == 0.);
        }
        // 128 + 96 + 64 hides more work than 128 + 128 + 32
        // at the same total padding and launch count.
        r.rows = 257;
        let Plan {
            counts,
            padding,
            overlap,
            narrow_first,
        } = schedule(&r, 128);
        assert!(!narrow_first);
        assert_eq!(counts, [1, 1, 1, 0, 0]);
        assert_eq!(padding, 31);
        assert_eq!(overlap, 224 * r.n as u128);
        assert!(profile.pipeline_saved_us(&r) > 0.);
        // A narrow tail can overlap the preceding consumer without
        // paying for another full-width tile.
        r.rows = 449;
        assert!(profile.pipeline_saved_us(&r) > 0.);
        r.rows = 511;
        assert!(profile.pipeline_saved_us(&r) > 0.);
        r.rows = 512;
        r.op = Operation::SwiGlu {
            hidden: MAX_CHANNELS + 32,
            formats: [Format::Q4_0; 3],
        };
        // Two existing hidden slices can run in parallel even for a
        // single tile. A third slice would change the reduction tree.
        r.rows = 128;
        assert!(profile.pipeline_saved_us(&r) > 0.);
        let mut cache = LocalCache::default();
        let slot = cache
            .reserve_split(profile, nxrt_ir::NodeId(3), &r, 1)?
            .unwrap();
        assert!(matches!(slot.schedule, parallel::Schedule::Contraction));
        assert!(
            cache
                .reserve_split(profile, nxrt_ir::NodeId(4), &r, 1)?
                .is_none()
        );
        assert!(matches!(
            profile.feed_forward(&r),
            Some(FeedForward::Contraction { smaller: 4096 })
        ));
        assert!(
            Profile {
                staging_gb_s: 0.1,
                ..profile
            }
            .pipeline_saved_us(&r)
                == 0.
        );
        assert!(
            Profile {
                max_program_bytes: 8 * 128 * r.n - 1,
                ..profile
            }
            .feed_forward(&r)
            .is_none()
        );
        r.op = Operation::SwiGlu {
            hidden: 2 * MAX_CHANNELS + 32,
            formats: [Format::Q4_0; 3],
        };
        assert!(profile.pipeline_saved_us(&r) == 0.);
        Ok(())
    }

    #[test]
    #[ignore = "requires Apple Neural Engine and IOSurface access"]
    fn contraction_shares_input_and_tracks_serial_and_f64() -> Result<()> {
        const K: usize = 64;
        const H: usize = MAX_CHANNELS + 32;
        let region = Region {
            rows: 96,
            k: K,
            n: K,
            op: Operation::SwiGlu {
                hidden: H,
                formats: [Format::Q4_0; 3],
            },
        };
        let make = |seed: usize| {
            let mut bytes = vec![0u8; K * H / 32 * 18];
            for (i, block) in bytes.chunks_exact_mut(18).enumerate() {
                block[..2].copy_from_slice(&f16::from_f32(0.0078125).to_le_bytes());
                for (j, x) in block[2..].iter_mut().enumerate() {
                    *x = ((i * seed + j * 29 + i / 13) % 256) as u8;
                }
            }
            nxrt_ir::TensorBytes::from(bytes)
        };
        let banks: Arc<[_]> = vec![make(7), make(17), make(23)].into();
        let input = |i: usize| ((i * 37 % 97) as f32 - 48.) / 13.;
        // Independent F64 reference over the original Q4_0 nibbles.
        let dot = |bank: usize, row: usize, x: &[f64]| -> f64 {
            x.iter()
                .enumerate()
                .map(|(j, &v)| {
                    let offset = (row * x.len() + j) / 32 * 18;
                    let pair = banks[bank][offset + 2 + j % 16];
                    let q = if j % 32 < 16 { pair & 15 } else { pair >> 4 };
                    (f64::from(q) - 8.) * v / 128.
                })
                .sum()
        };
        let x: Vec<_> = (0..K).map(|i| f64::from(input(i))).collect();
        let hidden: Vec<_> = (0..H)
            .map(|i| {
                let a = dot(0, i, &x);
                a / (1. + (-a).exp()) * dot(1, i, &x)
            })
            .collect();
        let expected: Vec<_> = (0..K).map(|i| dot(2, i, &hidden) as f32).collect();
        for blockwise in [false, true] {
            let run = |split| -> Result<Vec<f32>> {
                let shared = SharedProgram {
                    banks: banks.clone(),
                    tile: 96,
                    blockwise,
                    decode: false,
                    pairing: None,
                    surfaces: None,
                    programs: Default::default(),
                    exact_prefill: None,
                    compiled: Arc::new(CompiledBank {
                        split,
                        ..Default::default()
                    }),
                };
                let programs = shared.bind_procedures(&region, &Counters::default())?;
                let mut output = Vec::new();
                for p in &programs {
                    for (i, x) in p
                        .input
                        .as_f32_slice_mut()
                        .map_err(error)?
                        .iter_mut()
                        .enumerate()
                    {
                        *x = input(i);
                    }
                    if let Path::Contraction(peer, _) = &p.path {
                        assert_eq!(
                            p.input.as_f32_slice().map_err(error)?.as_ptr(),
                            peer.input.as_f32_slice().map_err(error)?.as_ptr()
                        );
                    }
                    p.run()?;
                    let result = p.outputs[0].as_f32_slice().map_err(error)?;
                    if matches!(p.path, Path::Contraction(..)) {
                        let right = p.outputs[1].as_f32_slice().map_err(error)?;
                        let start = output.len();
                        output.resize(start + result.len(), 0f32);
                        let shape = [output.len()];
                        let mut y = TensorMut::new(
                            ep::DevicePtrMut(output.as_mut_ptr().cast()),
                            DataType::Float32,
                            &shape,
                            &[1],
                            DeviceId::cpu(),
                        );
                        residual::contract(&mut y, start, &result, &right, None)?;
                    } else {
                        output.extend_from_slice(&result);
                    }
                }
                Ok(output)
            };
            let reference = run(None)?;
            let parallel = run(Some(parallel::Split {
                schedule: parallel::Schedule::Contraction,
                worker: Arc::new(Mutex::new(Worker::new()?)),
            }))?;
            assert!(reference.iter().any(|x| x.abs() > 0.001));
            assert_eq!(reference.len(), parallel.len());
            // The serial compiler can fuse the last add into the down
            // projection. Separate FP16 boundaries may differ by rounding.
            for (i, (&a, &b)) in reference.iter().zip(&parallel).enumerate() {
                assert!(
                    (a - b).abs() <= 0.001 * (1. + a.abs()),
                    "element {i}, blockwise={blockwise}: {a} vs {b}"
                );
            }
            for result in [&reference, &parallel] {
                for (&x, &y) in result.iter().zip(&expected) {
                    assert!(
                        (x - y).abs() < 0.004 * (1. + y.abs()),
                        "{x} vs expected {y}"
                    );
                }
            }
        }
        Ok(())
    }
}

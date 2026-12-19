//! Pipeline a private activated projection and its consumer over independent
//! rows. Both device programs keep their own constants. Only the two FP16
//! handoffs alternate, under the existing shared surface lease.
use super::*;
use parallel::{Branch, Dispatch, Worker};
use std::num::NonZeroUsize;

impl Counters {
    /// Extra program counts to benchmark on the same admitted workload.
    /// Space trials evenly up to the smaller of observed parallelism and
    /// free slots. A zero count needs no trial beyond the original run.
    pub fn pipeline_grants(
        &self,
        spare: usize,
        probes: NonZeroUsize,
    ) -> impl Iterator<Item = NonZeroUsize> {
        let limit = spare.min(self.pipeline_candidates());
        let count = probes.get().min(limit);
        (1..=count).filter_map(move |step| {
            NonZeroUsize::new(((step as u128 * limit as u128) / count as u128) as usize)
        })
    }
}

impl Profile {
    pub(super) fn pipeline_fits(self, r: &Region) -> bool {
        let (h, up) = match r.op {
            Operation::Activated {
                hidden: Some(h), ..
            } => (h, r.k),
            // Keep one program for all decode widths and for contractions
            // spanning more than one private hidden bank.
            Operation::SwiGlu { hidden, .. } if hidden <= MAX_CHANNELS && !self.decode(r) => {
                (hidden, 2 * r.k)
            }
            _ => return false,
        };
        let tile = self.tile_rows.get();
        if r.rows <= tile
            // Tail padding must cost no more rows than the unsplit bank.
            || r.rows.checked_next_multiple_of(tile).is_none_or(|padded| padded != executed_rows(r.rows, tile, false))
            || self.exact_prefill.is_some()
            || !r
                .n
                .is_multiple_of(ane::DataType::Float32.aligned_row_stride(1))
        {
            return false;
        }
        let tiles = r.rows.div_ceil(tile) as f64;
        let stride = ane::DataType::Float16.aligned_row_stride(h);
        let bytes = tile as f64 * stride as f64 * 4.;
        let saved = 2. * tile as f64 * h as f64 * up.min(r.n) as f64 / (self.ane_gflops * 1000.);
        // Charge a full write and read at the host staging rate plus one
        // additional launch per tile. The first and last stages cannot overlap.
        bytes <= self.max_program_bytes as f64
            && (tiles - 1.) * saved
                > tiles * (self.dispatch_us + bytes / (self.staging_gb_s * 1000.))
    }
}

pub(super) fn compile(
    g: &ane::Graph,
    x: ane::Tensor,
    y: ane::Tensor,
    out: ane::Tensor,
    width: usize,
    counters: &Counters,
) -> Result<Vec<Arc<Procedure>>> {
    let desc = ane::CompilationDescriptor {
        output_types: Some(vec![ane::DataType::Float16]),
        ..Default::default()
    };
    let failure = |e: ane::Error| {
        if program_capacity_error(&e) {
            counters.program_denials.fetch_add(1, Ordering::Relaxed);
        }
        error(format!(
            "compiling pipelined ANE projections at {width} rows: {e}. Reduce the parallel projection budget or tile width"
        ))
    };
    let executable = g.compile(&[y], &[], Some(&desc)).map_err(failure)?;
    let peer = g.compile(&[out], &[], None).map_err(failure)?;
    let input = executable.input(x).map_err(error)?.clone();
    let output = peer.output(out).map_err(error)?.clone();
    Ok(vec![Arc::new(Procedure {
        width,
        executable,
        peer: Some(peer),
        input,
        outputs: Box::new([output]),
    })])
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

    pub(super) fn step(
        &self,
        p: &Program,
        stage: impl Fn(usize) -> Result<()>,
        start: usize,
        total: usize,
        counters: &Counters,
    ) -> Result<()> {
        let rows = p.procedure.width;
        let lane = (start / rows) % 2;
        let up = |index: usize, offset: usize| -> Result<()> {
            stage(offset)?;
            parallel::run(
                &p.procedure.executable,
                &p.input,
                std::slice::from_ref(&self.down[index].input),
            )?;
            counters.calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        };
        if start == 0 {
            up(lane, start)?;
        }
        let next = start + rows;
        if next < total {
            self.worker
                .lock()
                .map_err(|_| error("ANE pipeline worker poisoned. Reload the session"))?
                .join(&self.down[lane], || up(1 - lane, next))?;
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
    #[test]
    fn grants_are_distinct_and_capped_by_observed_banks_and_spare_programs() {
        let c = Counters::default();
        let trials = |slots, n| {
            c.pipeline_grants(slots, NonZeroUsize::new(n).unwrap())
                .map(NonZeroUsize::get)
                .collect::<Vec<_>>()
        };
        assert!(trials(8, 2).is_empty());
        c.pipeline_candidates.store(7, Ordering::Relaxed);
        assert!(trials(0, 1).is_empty());
        assert_eq!(trials(3, usize::MAX), [1, 2, 3]);
        assert_eq!(trials(usize::MAX, 3), [2, 4, 7]);
        assert_eq!(trials(5, 1), [5]);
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
        assert!(!profile.pipeline_fits(&r), "decode shares the same bank");
        profile.min_rows = NonZeroUsize::new(2).unwrap();
        assert!(profile.pipeline_fits(&r));
        let mut cache = LocalCache {
            pending_pipelines: 1,
            ..LocalCache::default()
        };
        let wide = Region {
            op: Operation::Multi(multi::Group::biased(Format::Q4_0, 8192)),
            n: 8192,
            ..r.clone()
        };
        assert!(profile.split_at(&wide).is_some());
        assert!(cache.reserve_split(profile, &wide, 1)?.is_none());
        let slot = cache.reserve_split(profile, &r, 1)?.unwrap();
        assert!(matches!(slot.schedule, parallel::Schedule::Pipeline));
        assert!(cache.reserve_split(profile, &r, 1)?.is_none());
        assert!(
            !Profile {
                max_program_bytes: 128 * 4096 * 4 - 1,
                ..profile
            }
            .pipeline_fits(&r)
        );
        assert!(
            !Profile {
                dispatch_us: 10000.,
                ..profile
            }
            .pipeline_fits(&r)
        );
        for rows in [1, 128, 257] {
            r.rows = rows;
            assert!(!profile.pipeline_fits(&r));
        }
        r.rows = 511;
        assert!(profile.pipeline_fits(&r));
        r.rows = 512;
        r.op = Operation::SwiGlu {
            hidden: MAX_CHANNELS + 32,
            formats: [Format::Q4_0; 3],
        };
        assert!(!profile.pipeline_fits(&r));
        Ok(())
    }
}

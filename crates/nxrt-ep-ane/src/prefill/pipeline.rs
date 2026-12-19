//! Pipeline a private activated projection and its consumer over independent
//! rows. Both device programs keep their own constants. Only the two FP16
//! handoffs alternate, under the existing shared surface lease.
use super::*;
use parallel::{Branch, Dispatch, Worker};

impl Profile {
    pub(super) fn pipeline_fits(self, r: &Region) -> bool {
        let h = match r.op {
            Operation::Activated {
                hidden: Some(h), ..
            } => h,
            // Keep one program for all decode widths and for contractions
            // spanning more than one private hidden bank.
            Operation::SwiGlu { hidden, .. } if hidden <= MAX_CHANNELS && !self.decode(r) => hidden,
            _ => return false,
        };
        let tile = self.tile_rows.get();
        if r.rows <= tile
            || self.exact_prefill.is_some()
            || !r
                .n
                .is_multiple_of(ane::DataType::Float32.aligned_row_stride(1))
        {
            return false;
        }
        let stride = ane::DataType::Float16.aligned_row_stride(h);
        let bytes_per_row = stride as f64 * 4.;
        if tile as f64 * bytes_per_row > self.max_program_bytes as f64 {
            return false;
        }

        let (_, padding, overlap) = schedule(r, tile);
        let saved = 2. * h as f64 * overlap as f64 / (self.ane_gflops * 1000.);
        let staging = (r.rows + padding) as f64 * bytes_per_row / (self.staging_gb_s * 1000.);
        saved > r.rows.div_ceil(tile) as f64 * self.dispatch_us + staging
    }
}

// Each consumer overlaps only the next producer. Price the same
// descending widths used at dispatch, without walking every tile.
// The hidden dimension is a common factor for both stages.
pub(super) fn schedule(r: &Region, tile: usize) -> (tiles::Counts, usize, u128) {
    let up = if matches!(r.op, Operation::SwiGlu { .. }) {
        2 * r.k
    } else {
        r.k
    };
    tiles::schedule_by(r.rows, tile, false, |counts| {
        let mut previous = 0u128;
        let mut overlap = 0;
        for (width, count) in procedure_widths(tile, false).zip(counts) {
            if count == 0 {
                continue;
            }
            let producer = width as u128 * up as u128;
            let consumer = width as u128 * r.n as u128;
            overlap += previous.min(producer) + (count - 1) as u128 * consumer.min(producer);
            previous = consumer;
        }
        overlap
    })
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
        let up = |p: &Program, dst: &ane::TensorData, offset: usize| -> Result<()> {
            stage(p, offset)?;
            parallel::run(&p.procedure.executable, &p.input, std::slice::from_ref(dst))?;
            counters.calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        };
        if start == 0 {
            up(current, self.buffer(lane), start)?;
        }
        if let Some(next) = next {
            let Path::Pipeline(peer) = &next.path else {
                return Err(error(
                    "inconsistent ANE pipeline procedures. Recompile the projection bank",
                ));
            };
            self.worker
                .lock()
                .map_err(|_| error("ANE pipeline worker poisoned. Reload the session"))?
                .join(&self.down[lane], || {
                    up(next, peer.buffer(1 - lane), start + current.procedure.width)
                })?;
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
        for rows in [1, 128, 129] {
            r.rows = rows;
            assert!(!profile.pipeline_fits(&r));
        }
        // 128 + 96 + 64 hides more work than 128 + 128 + 32
        // at the same total padding and launch count.
        r.rows = 257;
        let (counts, padding, overlap) = schedule(&r, 128);
        assert_eq!(counts, [1, 1, 1, 0, 0]);
        assert_eq!(padding, 31);
        assert_eq!(overlap, 224 * r.n as u128);
        assert!(profile.pipeline_fits(&r));
        // A narrow tail can overlap the preceding consumer without
        // paying for another full-width tile.
        r.rows = 449;
        assert!(profile.pipeline_fits(&r));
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

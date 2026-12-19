//! Pipeline a private activated projection and its consumer over independent
//! rows. Both device programs keep their own constants. Only the two FP16
//! handoffs alternate, under the existing shared surface lease.
use super::*;
use parallel::{Branch, Dispatch, Worker};

impl Profile {
    pub(super) fn static_pipelines(self, graph: &Graph, limit: usize) -> usize {
        graph
            .nodes()
            .values()
            .filter_map(|n| {
                if !self.candidate(graph, n) {
                    return None;
                }
                let x = graph.value(n.inputs().first().copied().flatten()?);
                let shape = nxrt_ir::as_static_shape(x.tensor_shape()?)?;
                let (_, prefix) = shape.split_last()?;
                let r = Region::from_graph(graph, n, nxrt_ir::checked_numel(prefix)?)?;
                (self.pipeline_fits(&r) && self.select(n, &r)).then_some(())
            })
            .take(limit)
            .count()
    }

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
            || !r.rows.is_multiple_of(tile)
            || self.exact_prefill.is_some()
            || !r
                .n
                .is_multiple_of(ane::DataType::Float32.aligned_row_stride(1))
        {
            return false;
        }
        let tiles = (r.rows / tile) as f64;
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
        for rows in [1, 128, 257] {
            r.rows = rows;
            assert!(!profile.pipeline_fits(&r));
        }
        r.rows = 512;
        r.op = Operation::SwiGlu {
            hidden: MAX_CHANNELS + 32,
            formats: [Format::Q4_0; 3],
        };
        assert!(!profile.pipeline_fits(&r));
        Ok(())
    }
}

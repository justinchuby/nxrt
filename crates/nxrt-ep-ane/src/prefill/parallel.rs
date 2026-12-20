//! Bounded intra-request dispatch. Each job owns its bindings, the caller
//! holds the surface lease until both independently loaded programs finish.
use super::*;
use nxrt_ir::NodeId;
use std::{collections::HashSet, time::Instant};
pub(super) type Interval = std::ops::Range<Instant>;

pub(super) trait Dispatch: Send + Sync {
    fn run(&self) -> Result<()>;
}

/// Policy for funding a second program per profitable projection bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectionBudget {
    /// Permit this many additional programs beyond the baseline.
    Extra(usize),
    /// Aim for this many resident programs across one optimized prefill
    /// graph. Baseline projections and distinct attention lanes take priority.
    /// Symbolic attention disables speculative splits. This target neither
    /// evicts baseline work nor reserves system-wide capacity.
    Target(usize),
}

// Each split costs one extra program. Use host staging bandwidth as
// a conservative eligibility check only. The extra traffic stays on
// IOSurfaces, so charging host copy time would skew the ranking against
// wide intermediate activations. Rank the saved work net of launches.
pub(super) fn ranked(mut candidates: Vec<(NodeId, f64)>) -> impl Iterator<Item = (NodeId, f64)> {
    candidates.sort_unstable_by(|(a, x), (b, y)| y.total_cmp(x).then_with(|| a.0.cmp(&b.0)));
    candidates.into_iter()
}

impl Profile {
    // One shared MIL program per projection bank, irrespective of how many
    // procedures it exports. Count tied weights separately to err high.
    pub(super) fn parallel_plan(
        self,
        graph: &Graph,
        budget: ProjectionBudget,
    ) -> (usize, HashSet<NodeId>) {
        let mut baseline = 0;
        let mut candidates = Vec::new();
        let mut attention = std::collections::HashSet::new();
        for n in graph.nodes().values() {
            if matches!(budget, ProjectionBudget::Target(_))
                && self.linear_prefill
                && attention::candidate(graph, n)
            {
                let Some(shapes) = n
                    .input_values()
                    .map(|id| nxrt_ir::as_static_shape(graph.value(id).tensor_shape()?))
                    .collect::<Option<Vec<_>>>()
                else {
                    return (0, HashSet::new());
                };
                if let Some((key, _)) = self.attention_plan(n, &shapes, true)
                    && attention.insert(key)
                {
                    baseline += key.programs();
                }
                continue;
            }
            if !self.candidate(graph, n) {
                continue;
            }
            let region = n.inputs().first().copied().flatten().and_then(|id| {
                let shape = nxrt_ir::as_static_shape(graph.value(id).tensor_shape()?)?;
                let (_, prefix) = shape.split_last()?;
                Region::from_graph(graph, n, nxrt_ir::checked_numel(prefix)?)
            });
            if let Some(r) = region {
                if !self.select(n, &r) {
                    continue;
                }
                if let Some((_, saved)) = self.split_offer(&r) {
                    candidates.push((n.id(), saved));
                }
            }
            // Unknown projection shapes can still bind one bank at runtime.
            baseline += 1;
        }
        let spare = match budget {
            ProjectionBudget::Extra(n) => n,
            ProjectionBudget::Target(n) => n.saturating_sub(baseline),
        };
        (
            spare,
            ranked(candidates).take(spare).map(|(id, _)| id).collect(),
        )
    }
}

impl LocalCache {
    // Called only on a local cache miss while holding the provider lock.
    pub(super) fn reserve_split(
        &mut self,
        profile: Profile,
        node: NodeId,
        region: &Region,
        budget: usize,
    ) -> Result<Option<Split>> {
        if self.split_banks >= budget {
            return Ok(None);
        }
        // Symbolic shapes can claim only the spare capacity after
        // reserving all still-unbound winners from the static graph.
        let reserved = self.pending_splits.remove(&node);
        if !reserved && self.pending_splits.len() >= budget - self.split_banks {
            return Ok(None);
        }
        let Some((schedule, _)) = profile.split_offer(region) else {
            return Ok(None);
        };
        let worker = self.worker()?;
        self.split_banks += 1;
        Ok(Some(Split { schedule, worker }))
    }

    pub(super) fn worker(&mut self) -> Result<Arc<Mutex<Worker>>> {
        if let Some(worker) = &self.worker {
            return Ok(worker.clone());
        }
        Ok(self
            .worker
            .insert(Arc::new(Mutex::new(Worker::new()?)))
            .clone())
    }
}

// One extra worker per provider. The caller runs the other tile. Holding
// the worker lock from send through receive ties each completion to its
// request and avoids reentering a host thread pool under the bank lock.
pub(super) struct Worker {
    submit: std::sync::mpsc::SyncSender<(Arc<dyn Dispatch>, bool)>,
    done: std::sync::mpsc::Receiver<Result<Option<Interval>>>,
}

impl Worker {
    pub(super) fn new() -> Result<Self> {
        use std::sync::mpsc::sync_channel;
        let (submit, jobs) = sync_channel::<(Arc<dyn Dispatch>, bool)>(0);
        let (complete, done) = sync_channel(1);
        std::thread::Builder::new()
            .name("ane-prefill".into())
            .spawn(move || {
                while let Ok((bank, timed)) = jobs.recv() {
                    let start = timed.then(Instant::now);
                    let result = bank.run().map(|()| start.map(|s| s..Instant::now()));
                    if complete.send(result).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| {
                error(format!(
                    "cannot start ANE prefill worker: {e}. Use with_serial_execution()"
                ))
            })?;
        Ok(Self { submit, done })
    }

    pub(super) fn join<T: Dispatch + 'static>(
        &mut self,
        first: &Arc<T>,
        other: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        self.join_with(first, false, other).map(|_| ())
    }

    pub(super) fn join_with<T: Dispatch + 'static, R>(
        &mut self,
        first: &Arc<T>,
        timed: bool,
        other: impl FnOnce() -> Result<R>,
    ) -> Result<(R, Option<Interval>)> {
        let stopped = || {
            error("ANE prefill worker stopped. Reload the session or use with_serial_execution()")
        };
        self.submit
            .send((first.clone(), timed))
            .map_err(|_| stopped())?;
        let result = other();
        // Always drain before either surface can be reused, even on errors.
        let interval = self.done.recv().map_err(|_| stopped())??;
        result.map(|value| (value, interval))
    }
}

#[derive(Clone, Copy)]
pub(super) enum Schedule {
    Outputs(usize),
    Contraction,
    Pipeline,
}

pub(super) struct Split {
    pub schedule: Schedule,
    pub worker: Arc<Mutex<Worker>>,
}

impl Profile {
    // All banks consume the same K and row count. Balance independent
    // output widths without rewriting the externally visible bank order.
    #[cfg(test)]
    pub(super) fn split_at(self, region: &Region) -> Option<usize> {
        match self.split_offer(region)?.0 {
            Schedule::Outputs(cut) => Some(cut),
            Schedule::Pipeline | Schedule::Contraction => None,
        }
    }

    pub(super) fn split_offer(self, region: &Region) -> Option<(Schedule, f64)> {
        if !matches!(region.op, Operation::Multi(_) | Operation::Dense) {
            let saved = self.pipeline_saved_us(region);
            return (saved > 0.).then_some((self.feed_forward(region)?.schedule(), saved));
        };
        let (cut, saved) = if let [n] = region.output_widths() {
            // A biased single matrix has a dense host destination. Both
            // channel slices must have naturally aligned IOSurface rows.
            let alignment = ane::DataType::Float32.aligned_row_stride(1);
            if !n.is_multiple_of(2 * alignment) {
                return None;
            }
            (1, n / 2)
        } else {
            let mut left = 0;
            region
                .output_widths()
                .iter()
                .enumerate()
                .take(region.output_widths().len().saturating_sub(1))
                .map(|(i, &n)| {
                    left += n;
                    (i + 1, left.min(region.n - left))
                })
                .max_by_key(|&(_, saved)| saved)?
        };
        let tile = self.tile_rows.get();
        if region.rows.min(tile) <= 1 {
            return None;
        }
        let launches = region.rows.div_ceil(tile);
        let rows = self.shapes(region).map_or_else(
            || executed_rows(region.rows, tile, false),
            |shapes| region.rows + shapes.schedule(region.rows).1,
        );
        let saved_us =
            2. * rows as f64 * region.k as f64 * saved as f64 / (self.ane_gflops * 1000.);
        // Both engines read the same IOSurface. Use the measured staging
        // bandwidth as a conservative price for the second input traversal.
        let read_us = 4. * rows as f64 * region.k as f64 / (self.staging_gb_s * 1000.);
        let gain = saved_us - launches as f64 * self.dispatch_us;
        (gain > read_us).then_some((Schedule::Outputs(cut), gain))
    }
}

pub(super) struct Branch {
    pub executable: ane::Executable,
    pub input: ane::TensorData,
    pub outputs: Box<[ane::TensorData]>,
}
impl Dispatch for Branch {
    fn run(&self) -> Result<()> {
        run(&self.executable, &self.input, &self.outputs)
    }
}
pub(super) fn run(
    executable: &ane::Executable,
    input: &ane::TensorData,
    outputs: &[ane::TensorData],
) -> Result<()> {
    let mut ports = [&outputs[0]; multi::MAX_BANKS];
    for (port, output) in ports.iter_mut().zip(outputs) {
        *port = output;
    }
    executable
        .run(&[input], Some(&ports[..outputs.len()]), None)
        .map_err(error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_handoff_uses_host_bandwidth_only_as_a_profitability_guard() {
        let mut p = Profile {
            min_rows: std::num::NonZeroUsize::new(2).unwrap(),
            tile_rows: std::num::NonZeroUsize::new(768).unwrap(),
            ..super::super::tests::profile()
        };
        let r = Region {
            k: 1152,
            n: 1152,
            rows: 2304,
            op: Operation::SwiGlu {
                hidden: 4304,
                formats: [Format::Q4_0; 3],
            },
        };
        let gain = p.split_offer(&r).unwrap().1;
        p.staging_gb_s *= 2.;
        assert_eq!(p.split_offer(&r).unwrap().1, gain);
        p.staging_gb_s = 1.;
        assert!(p.split_offer(&r).is_none());
    }

    #[test]
    fn output_split_competes_with_pipeline_across_the_full_prompt() {
        let p = Profile {
            min_rows: std::num::NonZeroUsize::new(2).unwrap(),
            ..super::super::tests::profile()
        };
        let mut r = Region {
            k: 2048,
            n: 8192,
            rows: 128,
            op: Operation::Multi(multi::Group::biased(Format::Q4_0, 8192)),
        };
        let single = p.split_offer(&r).unwrap().1;
        // The extra 32-row tail costs another launch. The padded rows
        // still save compute compared with running the tail unsplit.
        r.rows = 129;
        let tail = p.split_offer(&r).unwrap().1;
        assert!((tail - (1.25 * (single + p.dispatch_us) - 2. * p.dispatch_us)).abs() < 1e-9);
        r.rows = 512;
        let full = p.split_offer(&r).unwrap().1;
        assert_eq!(full, 4. * single);
        r.n = 2048;
        r.op = Operation::SwiGlu {
            hidden: 4096,
            formats: [Format::Q4_0; 3],
        };
        let pipeline = p.split_offer(&r).unwrap().1;
        assert!(single < pipeline && pipeline < full);
        assert_eq!(
            ranked(vec![(NodeId(0), pipeline), (NodeId(1), full)])
                .next()
                .map(|(id, _)| id),
            Some(NodeId(1))
        );
    }
}

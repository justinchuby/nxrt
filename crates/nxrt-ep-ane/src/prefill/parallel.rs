//! Bounded intra-request dispatch. Each job owns its bindings, the caller
//! holds the surface lease until both independently loaded programs finish.
use super::*;

pub(super) trait Dispatch: Send + Sync {
    fn run(&self) -> Result<()>;
}

impl LocalCache {
    // Called only on a local cache miss while holding the provider lock.
    pub(super) fn reserve_split(
        &mut self,
        profile: Profile,
        region: &Region,
        budget: usize,
    ) -> Result<Option<Split>> {
        if self.split_banks >= budget {
            return Ok(None);
        }
        let schedule = if profile.pipeline_fits(region) {
            Schedule::Pipeline
        } else if self.pending_pipelines >= budget - self.split_banks {
            return Ok(None);
        } else if let Some(cut) = profile.split_at(region) {
            Schedule::Outputs(cut)
        } else {
            return Ok(None);
        };
        let worker = self.worker()?;
        if matches!(schedule, Schedule::Pipeline) {
            self.pending_pipelines = self.pending_pipelines.saturating_sub(1);
        }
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
    submit: std::sync::mpsc::SyncSender<Arc<dyn Dispatch>>,
    done: std::sync::mpsc::Receiver<Result<()>>,
}

impl Worker {
    pub(super) fn new() -> Result<Self> {
        use std::sync::mpsc::sync_channel;
        let (submit, jobs) = sync_channel::<Arc<dyn Dispatch>>(0);
        let (complete, done) = sync_channel(1);
        std::thread::Builder::new()
            .name("ane-prefill".into())
            .spawn(move || {
                while let Ok(bank) = jobs.recv() {
                    if complete.send(bank.run()).is_err() {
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
        let stopped = || {
            error("ANE prefill worker stopped. Reload the session or use with_serial_execution()")
        };
        self.submit.send(first.clone()).map_err(|_| stopped())?;
        let result = other();
        // Always drain before either surface can be reused, even on errors.
        self.done.recv().map_err(|_| stopped())??;
        result
    }
}

#[derive(Clone, Copy)]
pub(super) enum Schedule {
    Outputs(usize),
    Pipeline,
}

pub(super) struct Split {
    pub schedule: Schedule,
    pub worker: Arc<Mutex<Worker>>,
}

impl Profile {
    // All banks consume the same K and row count. Balance independent
    // output widths without rewriting the externally visible bank order.
    pub(super) fn split_at(self, region: &Region) -> Option<usize> {
        let Operation::Multi(group) = &region.op else {
            return None;
        };
        let (cut, saved) = if let [n] = group.widths.as_ref() {
            // A biased single matrix has a dense host destination. Both
            // channel slices must have naturally aligned IOSurface rows.
            let alignment = ane::DataType::Float32.aligned_row_stride(1);
            if !n.is_multiple_of(2 * alignment) {
                return None;
            }
            (1, n / 2)
        } else {
            let mut left = 0;
            group
                .widths
                .iter()
                .enumerate()
                .take(group.widths.len().saturating_sub(1))
                .map(|(i, &n)| {
                    left += n;
                    (i + 1, left.min(region.n - left))
                })
                .max_by_key(|&(_, saved)| saved)?
        };
        let rows = region.rows.min(self.tile_rows.get());
        let saved_us =
            2. * rows as f64 * region.k as f64 * saved as f64 / (self.ane_gflops * 1000.);
        // Both engines read the same IOSurface. Use the measured staging
        // bandwidth as a conservative price for the second input traversal.
        let read_us = 4. * rows as f64 * region.k as f64 / (self.staging_gb_s * 1000.);
        (rows > 1 && saved_us > self.dispatch_us + read_us).then_some(cut)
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

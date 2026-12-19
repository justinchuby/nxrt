//! Bounded per-component cache for repeated, independent evaluations.
use super::*;
use std::{num::NonZeroUsize, sync::Arc, time::Duration};

/// One immutable graph specialization per cache. Keep one cache per hot
/// component. Replacing the graph (including via Arc::make_mut) invalidates
/// the entry. No graph hashing or weight traversal on a hit.
#[derive(Default)]
pub struct AneProgramCache {
    entry: Option<(Arc<Graph>, NonZeroUsize, AneReplicas)>,
}

/// Each lane has an independent native model and IOSurfaces. A cloned
/// executable alone would share the native dispatch lock.
pub struct AneReplicas {
    lanes: Vec<Partition>,
}

/// One independent evaluation. Jobs can borrow the same read-only inputs.
pub struct Invocation<'a, 'buf> {
    pub inputs: &'a [TensorView<'buf>],
    pub outputs: &'a mut [TensorMut<'buf>],
}

impl AneProgramCache {
    /// Prepare up to the reported engine count. A cache hit reuses both
    /// programs and surfaces. Failed replacements preserve the previous entry.
    pub fn prepare(
        &mut self,
        graph: &Arc<Graph>,
        requested: NonZeroUsize,
    ) -> Result<&mut AneReplicas> {
        if !self
            .entry
            .as_ref()
            .is_some_and(|(g, n, _)| Arc::ptr_eq(g, graph) && *n == requested)
        {
            let count = requested.min(engine_count()?).get();
            let plan = specialize::plan(graph)?;
            let lanes = (0..count)
                .map(|_| compile(graph, &plan, DataType::Float32))
                .collect::<Result<_>>()?;
            self.entry = Some((graph.clone(), requested, AneReplicas { lanes }));
        }
        Ok(&mut self.entry.as_mut().expect("prepared entry").2)
    }
}
impl AneReplicas {
    /// Loaded concurrent execution slots. macOS selects physical engines.
    pub fn concurrency(&self) -> usize {
        self.lanes.len()
    }

    /// Run independent branches in bounded waves. All caller pointers stay
    /// on this thread. Workers access only staged native resources.
    pub fn execute(&mut self, jobs: &mut [Invocation<'_, '_>]) -> Result<()> {
        self.execute_staggered(jobs, Duration::ZERO)
    }

    /// Space native launches within a wave. Closely spaced submissions can
    /// queue on the same engine. A caller can trade launch latency for better
    /// overlap on long graphs. No delay is paid after the last launch.
    pub fn execute_staggered(
        &mut self,
        jobs: &mut [Invocation<'_, '_>],
        interval: Duration,
    ) -> Result<()> {
        for wave in jobs.chunks_mut(self.concurrency()) {
            let lanes = &self.lanes[..wave.len()];
            let first = lanes[0].stage(wave[0].inputs, wave[0].outputs, None)?;
            if wave.len() == 1 {
                first.run()?;
            } else {
                let shared = Some((wave[0].inputs, lanes[0].feeds.as_slice()));
                let rest = lanes[1..]
                    .iter()
                    .zip(&wave[1..])
                    .map(|(lane, job)| lane.stage(job.inputs, job.outputs, shared))
                    .collect::<Result<Vec<_>>>()?;
                std::thread::scope(|scope| -> Result<()> {
                    let workers = rest
                        .into_iter()
                        .map(|dispatch| {
                            let worker = scope.spawn(move || dispatch.run());
                            if !interval.is_zero() {
                                std::thread::sleep(interval);
                            }
                            worker
                        })
                        .collect::<Vec<_>>();
                    let result = first.run();
                    for worker in workers {
                        worker
                            .join()
                            .map_err(|_| error("ANE dispatch worker panicked"))??;
                    }
                    result
                })?;
            }
            for (lane, job) in lanes.iter().zip(wave.iter_mut()) {
                lane.read(job.outputs)?;
            }
        }
        Ok(())
    }
}

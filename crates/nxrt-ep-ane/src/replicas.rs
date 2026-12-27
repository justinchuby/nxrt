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

/// Lanes share immutable compiled weights and use separate output surfaces.
/// Asynchronous submission releases the model lock before completion.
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
            let first = compile(graph, &plan, DataType::Float32, false)?;
            let mut lanes = vec![first];
            for _ in 1..count {
                lanes.push(bind_partition(
                    graph,
                    &plan,
                    DataType::Float32,
                    lanes[0].program.clone(),
                    InputStorage::ShareWithinWave,
                )?);
            }
            self.entry = Some((graph.clone(), requested, AneReplicas { lanes }));
        }
        Ok(&mut self.entry.as_mut().expect("prepared entry").2)
    }
}
impl AneReplicas {
    #[cfg(test)]
    pub(crate) fn input_surface_count(&self) -> usize {
        self.lanes
            .iter()
            .flat_map(|lane| &lane.feeds)
            .filter(|feed| feed.buffer.get().is_some())
            .count()
    }

    /// Loaded concurrent execution slots. macOS selects physical engines.
    pub fn concurrency(&self) -> usize {
        self.lanes.len()
    }

    /// Run independent branches in bounded waves. All caller pointers stay
    /// on this thread. The device accesses only staged native resources.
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
                let submissions =
                    std::iter::once(first)
                        .chain(rest)
                        .enumerate()
                        .map(|(index, dispatch)| {
                            if index != 0 && !interval.is_zero() {
                                std::thread::sleep(interval);
                            }
                            dispatch.submit()
                        });
                run_wave(submissions, |request| {
                    request
                        .wait()
                        .map(|_| ())
                        .map_err(|e| error(format!("waiting for ANE partition: {e}")))
                })?;
            }
            for (lane, job) in lanes.iter().zip(wave.iter_mut()) {
                lane.read(job.outputs)?;
            }
        }
        Ok(())
    }
}

// Stop submitting on error, but drain all accepted requests before reusing surfaces.
fn run_wave<T>(
    submissions: impl Iterator<Item = Result<T>>,
    mut wait: impl FnMut(T) -> Result<()>,
) -> Result<()> {
    let mut pending = Vec::with_capacity(submissions.size_hint().0);
    let mut result = Ok(());
    for submission in submissions {
        match submission {
            Ok(request) => pending.push(request),
            Err(e) => {
                result = Err(e);
                break;
            }
        }
    }
    for request in pending {
        result = result.and(wait(request));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_wave_drains_every_accepted_request() {
        for failure in [Some(2), None] {
            let mut submitted = Vec::new();
            let mut completed = Vec::new();
            let submissions = (0..4).map(|i| {
                submitted.push(i);
                if Some(i) == failure {
                    Err(error("submit"))
                } else {
                    Ok(i)
                }
            });
            let result = run_wave(submissions, |i| {
                completed.push(i);
                if i == 0 { Err(error("wait")) } else { Ok(()) }
            });
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains(if failure.is_some() { "submit" } else { "wait" })
            );
            assert_eq!(submitted.len(), failure.map_or(4, |i| i + 1));
            assert_eq!(completed, (0..failure.unwrap_or(4)).collect::<Vec<_>>());
        }
    }
}

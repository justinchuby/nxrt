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
        if let Some((cached, limit, replicas)) = &mut self.entry
            && Arc::ptr_eq(cached, graph)
        {
            replicas.resize(requested.min(*limit))?;
        } else {
            let limit = engine_count()?;
            let plan = specialize::plan(graph)?;
            let first = compile(graph, &plan, DataType::Float32, ProgramPolicy::Independent)?;
            let mut replicas = AneReplicas { lanes: vec![first] };
            replicas.resize(requested.min(limit))?;
            self.entry = Some((graph.clone(), limit, replicas));
        }
        Ok(&mut self.entry.as_mut().expect("prepared entry").2)
    }
}
impl AneReplicas {
    // Lane count changes the number of independent IOSurfaces, never the MIL
    // program. Bind every additional lane before publishing the new count.
    fn resize(&mut self, count: NonZeroUsize) -> Result<()> {
        resize_lanes(&mut self.lanes, count, |first| {
            let outputs = first
                .outputs
                .iter()
                .map(|out| {
                    out.spec()
                        .allocate()
                        .map_err(|e| error(format!("output IOSurface {:?}: {e}", out.shape())))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Partition {
                dtype: first.dtype,
                program: first.program.clone(),
                feeds: first
                    .feeds
                    .iter()
                    .map(|feed| Feed::new(feed.binding.clone()))
                    .collect(),
                restore_nan: first.restore_nan.clone(),
                output_shapes: first.output_shapes.clone(),
                outputs,
                arity: first.arity,
            })
        })
    }

    #[cfg(test)]
    pub(crate) fn primary_output_address(&self) -> std::ptr::NonNull<std::ffi::c_void> {
        self.lanes[0].outputs[0].base_address()
    }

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

// Keep the original lanes usable if any new IOSurface cannot be allocated.
fn resize_lanes<T>(
    lanes: &mut Vec<T>,
    count: NonZeroUsize,
    mut bind: impl FnMut(&T) -> Result<T>,
) -> Result<()> {
    let original = lanes.len();
    lanes.truncate(count.get());
    while lanes.len() < count.get() {
        match bind(&lanes[0]) {
            Ok(next) => lanes.push(next),
            Err(e) => {
                lanes.truncate(original);
                return Err(e);
            }
        }
    }
    Ok(())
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
    fn shared_host_inputs_require_the_same_logical_view() {
        use nxrt_ep_api::DevicePtr;
        let data = [0f32; 8];
        let view = |offset, dtype, shape, strides| {
            TensorView::new(
                DevicePtr(data.as_ptr().cast()),
                dtype,
                shape,
                strides,
                DeviceId::cpu(),
            )
            .with_byte_offset(offset)
        };
        let original = view(0, DataType::Float32, &[2], &[2]);
        assert!(same_host_view(
            &original,
            &view(0, DataType::Float32, &[2], &[2])
        ));
        for different in [
            view(4, DataType::Float32, &[2], &[2]),
            view(0, DataType::Float16, &[2], &[2]),
            view(0, DataType::Float32, &[3], &[2]),
            view(0, DataType::Float32, &[2], &[1]),
        ] {
            assert!(!same_host_view(&original, &different));
        }
    }

    #[test]
    fn resizing_preserves_existing_lanes_and_rolls_back_partial_growth() {
        let mut lanes = vec![7, 9];
        let mut calls = 0;
        let result = resize_lanes(&mut lanes, NonZeroUsize::new(4).unwrap(), |primary| {
            assert_eq!(*primary, 7);
            calls += 1;
            if calls == 2 {
                Err(error("allocation failed"))
            } else {
                Ok(11)
            }
        });
        assert!(result.is_err());
        assert_eq!(lanes, [7, 9]);
        for count in [2, 1] {
            resize_lanes(&mut lanes, NonZeroUsize::new(count).unwrap(), |_| {
                panic!("unexpected bind")
            })
            .unwrap();
        }
        assert_eq!(lanes, [7]);
        resize_lanes(&mut lanes, NonZeroUsize::new(2).unwrap(), |primary| {
            Ok(*primary + 1)
        })
        .unwrap();
        assert_eq!(lanes, [7, 8]);
    }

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

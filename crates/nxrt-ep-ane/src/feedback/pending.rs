//! Separate enqueue from completion without borrowing caller memory.
use super::{AneFeedback, AneFeedbackState, Inputs, Lane, Result, TensorMut, TensorView, error};
use std::{sync::Arc, time::Duration};

/// Submitted work owns its input version, unpublished bank and staging lane.
/// A host may cancel the corresponding write ticket immediately. Dropping
/// this object drains the device request and discards the result. Do that
/// outside coordinator locks, or use `discard` to observe completion errors.
#[must_use = "finish or discard the outstanding ANE feedback request"]
pub struct PendingAneFeedback {
    // Fields drop in declaration order. The fence must drain before any
    // bank or staging reference can return to the plan.
    request: Fence,
    _base: AneFeedbackState,
    candidate: AneFeedbackState,
    lane: Arc<Lane>,
    _source_lane: Option<Arc<Lane>>,
}

impl AneFeedback {
    /// Stage ordinary inputs and queue one private transition. On return no
    /// caller-owned input storage is borrowed. Completion can outlive this plan.
    pub fn submit(
        &mut self,
        base: &AneFeedbackState,
        inputs: &[TensorView],
    ) -> Result<PendingAneFeedback> {
        self.enqueue(base, Inputs::Host(inputs), None)
    }

    pub(super) fn enqueue(
        &mut self,
        base: &AneFeedbackState,
        inputs: Inputs<'_>,
        events: Option<&ane::ExecutionDescriptor<'_>>,
    ) -> Result<PendingAneFeedback> {
        let dispatch = self.prepare(base, inputs)?;
        let request = dispatch.program.run_async(&dispatch.inputs, Some(&dispatch.outputs), events)
            .map_err(|e| error(format!(
                "submitting ANE feedback failed: {e}. Check the device and retry from the committed state"
            )))?;
        Ok(PendingAneFeedback {
            request: Fence(Some(request)),
            _base: base.clone(),
            candidate: AneFeedbackState {
                order: Default::default(),
                layout: base.layout.clone(),
                bank: dispatch.bank.clone(),
            },
            lane: dispatch.lane.clone(),
            _source_lane: match inputs {
                Inputs::Host(_) => None,
                Inputs::Resident(source, _) => Some(source.clone()),
            },
        })
    }
}

struct Fence(Option<ane::Submission>);

impl Fence {
    fn drain(&mut self) -> Result<()> {
        if let Some(request) = self.0.take() {
            request.wait().map_err(|e| {
                error(format!(
                    "ANE feedback completion failed: {e}. Discard the attempt and retry from the committed state"
                ))
            })?;
        }
        Ok(())
    }
}

impl Drop for Fence {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}

impl PendingAneFeedback {
    /// Completion can report failure. Only `finish` returns a usable successor.
    pub fn is_finished(&self) -> bool {
        self.request
            .0
            .as_ref()
            .is_none_or(ane::Submission::is_finished)
    }

    /// A timeout keeps all leases intact and the request can still be finished.
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        self.request
            .0
            .as_ref()
            .is_none_or(|r| r.wait_timeout(timeout))
    }

    /// Wait before reading ordinary outputs in graph order. Keep outputs and
    /// the returned version private until the caller's write ticket commits.
    pub fn finish(mut self, outputs: &mut [TensorMut]) -> Result<AneFeedbackState> {
        self.request.drain()?;
        self.lane.validate(outputs, self.candidate.layout.dtype)?;
        self.lane.read(outputs)?;
        Ok(self.candidate)
    }

    pub(super) fn into_resident(mut self) -> Result<(AneFeedbackState, Arc<Lane>)> {
        self.request.drain()?;
        Ok((self.candidate, self.lane))
    }

    /// Wait for completion without reading back or publishing any output.
    pub fn discard(mut self) -> Result<()> {
        self.request.drain()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AneExecutionProvider;
    use nxrt_ep_api::state_region::FeedbackCapacity;
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{DataType::Float16, DeviceId, Graph, Node, NodeId, static_shape};
    use std::{fs::OpenOptions, sync::mpsc};

    #[test]
    fn failed_fence_refuses_candidate_and_returns_leases() {
        use nxrt_ep_api::state_region::FeedbackSubmission;
        failed_fence(|pending| pending.finish(&mut []).err().unwrap());
        failed_fence(|pending| Box::new(pending).complete().err().unwrap());
        failed_fence(|pending| {
            let drain = Box::new(pending)
                .try_into_drain()
                .unwrap_or_else(|_| panic!("expected movable ANE drain"));
            std::thread::spawn(move || drain.discard().unwrap_err())
                .join()
                .unwrap()
        });
    }

    fn failed_fence(retire: impl FnOnce(PendingAneFeedback) -> nxrt_ep_api::EpError) {
        use super::super::{Bank, Layout, free};
        // Exercise the real completion channel without an ANE or hardware fault.
        let result = Arc::new(Default::default());
        let request = ane::Submission::new(Arc::clone(&result), Box::default());
        let layout = Arc::new(Layout {
            native_inputs: Arc::from([]),
            dtype: Float16,
            shapes: vec![],
        });
        let mut banks: [Arc<Bank>; 2] = std::array::from_fn(|_| {
            Arc::new(Bank {
                exported: Default::default(),
                home: layout.clone(),
                fields: vec![],
                grant: None,
            })
        });
        let mut lanes: [Arc<Lane>; 2] = std::array::from_fn(|_| {
            Arc::new(Lane {
                inputs: vec![],
                outputs: vec![],
                grant: None,
            })
        });
        let pending = PendingAneFeedback {
            request: Fence(Some(request)),
            _base: AneFeedbackState {
                order: Default::default(),
                layout: layout.clone(),
                bank: banks[0].clone(),
            },
            candidate: AneFeedbackState {
                order: Default::default(),
                layout,
                bank: banks[1].clone(),
            },
            lane: lanes[0].clone(),
            _source_lane: Some(lanes[1].clone()),
        };
        assert!(!pending.wait_timeout(Duration::ZERO));
        assert!(free(&mut banks).is_none() && free(&mut lanes).is_none());
        result.finish(Err(ane::Error::Synchronization));
        assert!(pending.is_finished());
        assert!(free(&mut banks).is_none() && free(&mut lanes).is_none());
        let message = retire(pending).to_string();
        assert!(
            message.contains("completion failed") && message.contains("synchronization"),
            "{message}"
        );
        assert!(banks.iter_mut().all(|b| Arc::get_mut(b).is_some()));
        assert!(lanes.iter_mut().all(|lane| Arc::get_mut(lane).is_some()));
    }

    #[test]
    #[ignore = "requires Apple Neural Engine and IOSurface shared events"]
    fn delayed_completion_holds_both_banks() -> std::result::Result<(), Box<dyn std::error::Error>>
    {
        let lock = OpenOptions::new()
            .create(true)
            .append(true)
            .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
        lock.lock()?;
        delayed_completion(false)?;
        delayed_completion(true)
    }

    fn delayed_completion(drain: bool) -> std::result::Result<(), Box<dyn std::error::Error>> {
        use nxrt_ep_api::state_region::FeedbackSubmission;
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [x, y] =
            ["x", "y"].map(|name| g.create_named_value(name, Float16, static_shape([1, 16])));
        g.add_input(x);
        g.add_output(y);
        g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
        let books = super::super::funding_tests::Books::new(nxrt_memory_api::DeviceKey::HOST);
        let mut plan = AneExecutionProvider::default()
            .with_feedback_funding(books.funding.clone())?
            .compile_feedback(
                &g,
                &[(0, 0)],
                FeedbackCapacity {
                    banks: 2,
                    lanes: 1,
                    max_buffer_bytes: 1 << 20,
                },
            )?;
        assert_eq!(plan.storage().staging_bytes, 0);
        let bytes = plan.storage().bank_bytes;
        books.check(bytes);
        let mut data = [half::f16::ONE; 16];
        data[0] = half::f16::NEG_ONE;
        let seed = [TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            Float16,
            &[1, 16],
            &[16, 1],
            DeviceId::cpu(),
        )];
        let base = plan.seed(&seed)?;
        let event = ane::SharedEvent::new()?;
        let fence = event.signaled_value() + 1;
        // A watchdog releases the device even on early return or synchronous
        // submission. Only count the test as a pass if the event gated work.
        let (release, receive) = mpsc::channel();
        let signal = event.clone();
        let worker = std::thread::spawn(move || {
            let received = receive.recv_timeout(Duration::from_secs(2)).is_ok();
            signal.set_signaled_value(fence);
            received
        });
        let pending = plan.enqueue(
            &base,
            Inputs::Host(&[]),
            Some(&ane::ExecutionDescriptor {
                wait_events: &[(&event, fence)],
                signal_events: &[],
            }),
        )?;
        drop(base);
        let early = pending.wait_timeout(Duration::from_millis(1));
        let held = plan.seed(&seed).err();
        drop(plan);
        books.check(bytes);
        assert!(!early, "shared event did not delay completion");
        assert!(held.unwrap().to_string().contains("pinned"));
        if drain {
            let completion = Box::new(pending)
                .try_into_drain()
                .unwrap_or_else(|_| panic!("ANE cannot move its completion"));
            let (ready, received) = mpsc::channel();
            let waiter = std::thread::spawn(move || {
                ready.send(completion.wait_timeout(Duration::ZERO)).unwrap();
                completion.discard()
            });
            assert!(!received.recv_timeout(Duration::from_secs(2))?);
            books.check(bytes);
            release.send(())?;
            assert!(worker.join().unwrap());
            waiter.join().unwrap()?;
            books.check(0);
            return Ok(());
        }
        release.send(())?;
        assert!(worker.join().unwrap());
        assert!(pending.wait_timeout(Duration::from_secs(5)));
        let state = pending.finish(&mut [])?;
        books.check(bytes / 2);
        let mut out = [half::f16::NEG_ONE; 16];
        state.read(&mut [TensorMut::new(
            DevicePtrMut(out.as_mut_ptr().cast()),
            Float16,
            &[1, 16],
            &[16, 1],
            DeviceId::cpu(),
        )])?;
        assert_eq!(out[0], half::f16::ZERO);
        assert_eq!(&out[1..], &data[1..]);
        drop(state);
        books.check(0);
        Ok(())
    }
}

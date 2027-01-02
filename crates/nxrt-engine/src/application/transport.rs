//! One ordered input (or atomic bundle), one publication reader and one
//! execution owner. Direct calls need none of these objects. The owner
//! supplies the authoritative outcome after engine reconciliation.
use std::{
    collections::VecDeque,
    num::NonZeroUsize,
    ops::Deref,
    sync::{Arc, Condvar, Mutex, MutexGuard},
    time::{Duration, Instant},
};

/// The driver measures retained payloads, including storage behind views.
/// Item limits bound per-message overhead even for empty payloads.
pub trait Payload {
    fn retained_bytes(&self) -> usize;
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub items: NonZeroUsize,
    pub bytes: NonZeroUsize,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Rejected<T> {
    WouldBlock(T),
    Closed(T),
    Oversized {
        value: T,
        bytes: usize,
        limit: usize,
    },
}

/// High-water marks include outstanding leases. A blocked attempt never
/// consumes credit. Retrying the same packet can count more than once.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct QueueMetrics {
    pub peak_items: usize,
    pub peak_bytes: usize,
    pub blocked_attempts: u64,
    pub accepted: u64,
}

/// Owner-side timings from opening the run. Consumer scheduling and lease
/// release after completion are outside the measured interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunMetrics {
    pub input: QueueMetrics,
    pub output: QueueMetrics,
    pub first_publication: Option<Duration>,
    pub cancellation_to_outcome: Option<Duration>,
}

struct Queue<T> {
    metrics: QueueMetrics,
    limits: Limits,
    pending: VecDeque<(T, usize)>,
    items: usize,
    bytes: usize,
}

impl<T> Queue<T> {
    fn new(limits: Limits) -> Self {
        Self {
            limits,
            metrics: QueueMetrics::default(),
            pending: VecDeque::new(),
            items: 0,
            bytes: 0,
        }
    }

    fn admit(&mut self, value: T, bytes: usize) -> Result<T, Rejected<T>> {
        let limit = self.limits.bytes.get();
        if bytes > limit {
            return Err(Rejected::Oversized {
                value,
                bytes,
                limit,
            });
        }
        if self.items == self.limits.items.get() || bytes > limit - self.bytes {
            self.metrics.blocked_attempts = self.metrics.blocked_attempts.saturating_add(1);
            return Err(Rejected::WouldBlock(value));
        }
        self.pending.reserve(1);
        Ok(value)
    }

    fn enqueue(&mut self, value: T, bytes: usize) {
        self.items += 1;
        self.bytes += bytes;
        self.metrics.accepted = self.metrics.accepted.saturating_add(1);
        self.metrics.peak_bytes = self.metrics.peak_bytes.max(self.bytes);
        self.metrics.peak_items = self.metrics.peak_items.max(self.items);
        self.pending.push_back((value, bytes));
    }

    fn release(&mut self, bytes: usize) {
        self.items -= 1;
        self.bytes -= bytes;
    }
}

/// A lease may outlive all endpoints. Keep the payload charged through its
/// destructor. Never run a payload destructor while holding the queue lock.
pub struct Lease<T> {
    value: T,
    _credit: Credit,
}
enum Direction {
    Input,
    Output,
}
trait ReturnCredit: Send + Sync {
    fn release(&self, direction: &Direction, bytes: usize);
}
impl<I: Send, O: Send, S: Send + Sync> ReturnCredit for Shared<I, O, S> {
    fn release(&self, direction: &Direction, bytes: usize) {
        let mut s = self.lock();
        match direction {
            Direction::Input => s.input.release(bytes),
            Direction::Output => s.output.release(bytes),
        }
        self.wake(&mut s);
    }
}
struct Credit(Arc<dyn ReturnCredit>, Direction, usize);
impl Drop for Credit {
    fn drop(&mut self) {
        self.0.release(&self.1, self.2)
    }
}
impl<T> Deref for Lease<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.value
    }
}

struct State<I, O, S> {
    input: Queue<I>,
    output: Queue<O>,
    finished: bool,
    opened: Instant,
    cancelled_at: Option<Instant>,
    first_publication: Option<Duration>,
    cancellation_to_outcome: Option<Duration>,
    detached: bool,
    outcome: Option<Arc<S>>,
    terminal_deferred: bool,
    epoch: Epoch,
}
impl<I, O, S> State<I, O, S> {
    fn terminal(&self) -> Option<&Arc<S>> {
        if self.terminal_deferred {
            None
        } else {
            self.outcome.as_ref()
        }
    }

    fn publish(&mut self, value: O, bytes: usize) {
        self.output.enqueue(value, bytes);
        self.first_publication
            .get_or_insert_with(|| self.opened.elapsed());
    }
}

struct Shared<I, O, S> {
    state: Mutex<State<I, O, S>>,
    changed: Condvar,
}
impl<I, O, S> Shared<I, O, S> {
    fn lock(&self) -> MutexGuard<'_, State<I, O, S>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn notify_terminal(&self, state: &mut State<I, O, S>) {
        state.cancellation_to_outcome = state.cancelled_at.map(|at| at.elapsed());
        self.wake(state);
    }
    fn wake(&self, state: &mut State<I, O, S>) {
        state.epoch.0 = state.epoch.0.wrapping_add(1);
        self.changed.notify_all();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Epoch(u64);

/// Independently retainable across waits and cancellation.
pub struct Control<I, O, S>(Arc<Shared<I, O, S>>);
impl<I, O, S> Clone for Control<I, O, S> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<I, O, S> Control<I, O, S> {
    /// Capture before trying an operation. Wait only on WouldBlock/Pending.
    pub fn epoch(&self) -> Epoch {
        self.0.lock().epoch
    }
    pub fn wait(&self, observed: Epoch) {
        let _guard = self
            .0
            .changed
            .wait_while(self.0.lock(), |s| {
                s.epoch == observed && s.terminal().is_none()
            })
            .unwrap_or_else(|e| e.into_inner());
    }
    pub fn metrics(&self) -> RunMetrics {
        let s = self.0.lock();
        RunMetrics {
            input: s.input.metrics,
            output: s.output.metrics,
            first_publication: s.first_publication,
            cancellation_to_outcome: s.cancellation_to_outcome,
        }
    }
    pub fn outcome(&self) -> Option<Arc<S>> {
        self.0.lock().terminal().cloned()
    }
    /// Arm before exposing the endpoints. The worker can seal its outcome,
    /// but readers and waiters see it only after the runner releases admission.
    pub(super) fn defer_terminal(&self) -> impl Drop + use<I, O, S> {
        self.0.lock().terminal_deferred = true;
        TerminalGuard(self.0.clone())
    }
    pub fn cancelled(&self) -> bool {
        self.0.lock().cancelled_at.is_some()
    }
    pub fn cancel(&self) {
        let mut s = self.0.lock();
        if s.cancelled_at.is_some() || s.outcome.is_some() {
            return;
        }
        s.cancelled_at = Some(Instant::now());
        let discard = std::mem::take(&mut s.input.pending);
        self.0.wake(&mut s);
        drop(s);
        drop(discard);
    }
}

struct TerminalGuard<I, O, S>(Arc<Shared<I, O, S>>);

impl<I, O, S> Drop for TerminalGuard<I, O, S> {
    fn drop(&mut self) {
        let shared = &self.0;
        let mut s = shared.lock();
        s.terminal_deferred = false;
        if s.outcome.is_some() {
            shared.notify_terminal(&mut s);
        }
    }
}

pub struct Sender<I, O, S> {
    control: Control<I, O, S>,
}
pub struct Reader<I, O, S> {
    control: Control<I, O, S>,
    ended: bool,
}
pub struct Worker<I, O, S> {
    control: Control<I, O, S>,
    abandoned: Option<S>,
}

pub struct Endpoints<I, O, S> {
    pub sender: Sender<I, O, S>,
    pub reader: Reader<I, O, S>,
    pub worker: Worker<I, O, S>,
    pub control: Control<I, O, S>,
}

/// Supply a failed, non-reusable outcome for unexpected worker exit.
pub fn open<I, O, S>(input: Limits, output: Limits, abandoned: S) -> Endpoints<I, O, S> {
    let control = Control(Arc::new(Shared {
        state: Mutex::new(State {
            input: Queue::new(input),
            output: Queue::new(output),
            finished: false,
            opened: Instant::now(),
            cancelled_at: None,
            first_publication: None,
            cancellation_to_outcome: None,
            detached: false,
            outcome: None,
            terminal_deferred: false,
            epoch: Epoch(0),
        }),
        changed: Condvar::new(),
    }));
    Endpoints {
        sender: Sender {
            control: control.clone(),
        },
        reader: Reader {
            control: control.clone(),
            ended: false,
        },
        worker: Worker {
            control: control.clone(),
            abandoned: Some(abandoned),
        },
        control,
    }
}

impl<I, O, S> Sender<I, O, S> {
    pub fn try_send(&mut self, value: I) -> Result<(), Rejected<I>>
    where
        I: Payload,
    {
        let bytes = value.retained_bytes();
        let shared = &self.control.0;
        let mut s = shared.lock();
        if s.finished || s.cancelled_at.is_some() || s.outcome.is_some() {
            return Err(Rejected::Closed(value));
        }
        let value = s.input.admit(value, bytes)?;
        s.input.enqueue(value, bytes);
        shared.wake(&mut s);
        Ok(())
    }
    pub fn finish(&mut self) {
        let shared = &self.control.0;
        let mut s = shared.lock();
        if !s.finished {
            s.finished = true;
            shared.wake(&mut s);
        }
    }
}
impl<I, O, S> Drop for Sender<I, O, S> {
    fn drop(&mut self) {
        if !self.control.0.lock().finished {
            self.control.cancel();
        }
    }
}

pub enum Input<I> {
    Packet(Lease<I>),
    Pending,
    Finished,
    Cancelled,
}

pub enum Delivery<O, S> {
    Publication(Lease<O>),
    Pending,
    Terminal(Arc<S>),
    End,
}

impl<I: Send + 'static, O: Send + 'static, S: Send + Sync + 'static> Worker<I, O, S> {
    pub fn try_input(&mut self) -> Input<I> {
        let shared = self.control.0.clone();
        let mut s = shared.lock();
        if s.cancelled_at.is_some() {
            return Input::Cancelled;
        }
        let Some((value, bytes)) = s.input.pending.pop_front() else {
            return if s.finished {
                Input::Finished
            } else {
                Input::Pending
            };
        };
        drop(s);
        Input::Packet(Lease {
            value,
            _credit: Credit(shared, Direction::Input, bytes),
        })
    }
    /// Check capacity for one complete atomic unit before asking the engine
    /// to commit. The exclusive borrow excludes other publishers. A reader
    /// can only free more capacity. Drop the unit if the engine aborts.
    pub fn stage(&mut self, value: O) -> Result<Staged<'_, I, O, S>, Rejected<O>>
    where
        O: Payload,
    {
        let bytes = value.retained_bytes();
        let mut s = self.control.0.lock();
        if s.cancelled_at.is_some() {
            return Err(Rejected::Closed(value));
        }
        let value = s.output.admit(value, bytes)?;
        drop(s);
        Ok(Staged {
            worker: self,
            value,
            bytes,
        })
    }
    /// Sleep while the reader holds queue credit. Cancellation interrupts
    /// delivery. Irreversible publications must use stage before commit.
    pub(super) fn publish_interruptible(
        &mut self,
        mut value: O,
        label: impl std::fmt::Display,
    ) -> anyhow::Result<std::ops::ControlFlow<()>>
    where
        O: Payload,
    {
        use std::ops::ControlFlow;
        loop {
            let epoch = self.control.epoch();
            match self.try_publish(value) {
                Ok(()) => return Ok(ControlFlow::Continue(())),
                Err(Rejected::Closed(_)) => return Ok(ControlFlow::Break(())),
                Err(Rejected::WouldBlock(v)) => {
                    value = v;
                    self.control.wait(epoch);
                }
                Err(Rejected::Oversized { bytes, limit, .. }) => anyhow::bail!(
                    "{label} needs {bytes} bytes, increase output capacity from {limit}"
                ),
            }
        }
    }

    /// For interruptible delivery only. Reserve irreversible output before
    /// committing the engine turn. Never wait inside an engine lock.
    pub fn try_publish(&mut self, value: O) -> Result<(), Rejected<O>>
    where
        O: Payload,
    {
        let shared = &self.control.0;
        let bytes = value.retained_bytes();
        let mut s = shared.lock();
        if s.cancelled_at.is_some() {
            return Err(Rejected::Closed(value));
        }
        let value = s.output.admit(value, bytes)?;
        s.publish(value, bytes);
        shared.wake(&mut s);
        Ok(())
    }
}
impl<I, O, S> Worker<I, O, S> {
    pub fn control(&self) -> Control<I, O, S> {
        self.control.clone()
    }
    fn settle(&self, outcome: S) {
        let shared = &self.control.0;
        let mut s = shared.lock();
        s.outcome = Some(Arc::new(outcome));
        let discard = std::mem::take(&mut s.input.pending);
        if !s.terminal_deferred {
            shared.notify_terminal(&mut s);
        }
        drop(s);
        drop(discard);
    }
    pub fn complete(mut self, outcome: S) {
        let _fallback = self.abandoned.take();
        self.settle(outcome);
    }
}
impl<I, O, S> Drop for Worker<I, O, S> {
    fn drop(&mut self) {
        if let Some(outcome) = self.abandoned.take() {
            self.settle(outcome);
        }
    }
}

impl<I: Send + 'static, O: Send + 'static, S: Send + Sync + 'static> Reader<I, O, S> {
    pub fn try_next(&mut self) -> Delivery<O, S> {
        if self.ended {
            return Delivery::End;
        }
        let shared = self.control.0.clone();
        let mut s = shared.lock();
        if let Some((value, bytes)) = s.output.pending.pop_front() {
            drop(s);
            return Delivery::Publication(Lease {
                value,
                _credit: Credit(shared, Direction::Output, bytes),
            });
        }
        if let Some(outcome) = s.terminal() {
            self.ended = true;
            return Delivery::Terminal(outcome.clone());
        }
        Delivery::Pending
    }
}
impl<I, O, S> Drop for Reader<I, O, S> {
    fn drop(&mut self) {
        self.control.cancel();
        let mut s = self.control.0.lock();
        s.detached = true;
        let discard = std::mem::take(&mut s.output.pending);
        drop(s);
        drop(discard);
    }
}

#[must_use = "publish after engine commit or drop on abort"]
pub struct Staged<'a, I, O, S> {
    worker: &'a mut Worker<I, O, S>,
    value: O,
    bytes: usize,
}
impl<I, O, S> Staged<'_, I, O, S> {
    /// Cancellation cannot retract a successful engine commit. Detached
    /// readers forfeit delivery, but the outcome still records the cut.
    pub fn committed(self) {
        let shared = &self.worker.control.0;
        let mut s = shared.lock();
        if !s.detached {
            s.publish(self.value, self.bytes);
            shared.wake(&mut s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    type Packet = &'static str;
    impl Payload for Packet {
        fn retained_bytes(&self) -> usize {
            self.len()
        }
    }
    fn limits(items: usize) -> Limits {
        Limits {
            items: items.try_into().unwrap(),
            bytes: 4.try_into().unwrap(),
        }
    }
    fn run() -> Endpoints<Packet, Packet, Packet> {
        open(limits(1), limits(1), "failed")
    }

    #[test]
    fn capacity_includes_leases_and_eof_follows_accepted_packets() {
        let Endpoints {
            mut sender,
            mut reader,
            mut worker,
            control,
        } = run();
        assert_eq!(
            sender.try_send("large"),
            Err(Rejected::Oversized {
                value: "large",
                bytes: 5,
                limit: 4
            })
        );
        sender.try_send("a").unwrap();
        let Input::Packet(a) = worker.try_input() else {
            panic!()
        };
        assert_eq!(*a, "a");
        assert_eq!(sender.try_send("b"), Err(Rejected::WouldBlock("b")));
        let epoch = control.epoch();
        drop(a);
        assert_ne!(epoch, control.epoch());
        control.wait(epoch);
        sender.try_send("b").unwrap();
        sender.finish();
        sender.finish();
        assert_eq!(sender.try_send("c"), Err(Rejected::Closed("c")));
        assert!(matches!(worker.try_input(),Input::Packet(b) if *b=="b"));
        assert!(matches!(worker.try_input(), Input::Finished));
        worker.try_publish("1").unwrap();
        let Delivery::Publication(held) = reader.try_next() else {
            panic!()
        };
        assert!(matches!(worker.stage("2"), Err(Rejected::WouldBlock("2"))));
        worker.complete("ok");
        assert!(matches!(reader.try_next(),Delivery::Terminal(s) if *s=="ok"));
        assert!(matches!(reader.try_next(), Delivery::End));
        drop(reader);
        control.cancel();
        assert!(!control.cancelled());
        assert_eq!(*held, "1");
        let metrics = control.metrics();
        assert_eq!(
            metrics.input,
            QueueMetrics {
                peak_items: 1,
                peak_bytes: 1,
                accepted: 2,
                blocked_attempts: 1,
            }
        );
        assert_eq!(
            metrics.output,
            QueueMetrics {
                accepted: 1,
                ..metrics.input
            }
        );
        assert!(metrics.first_publication.is_some());
        assert!(metrics.cancellation_to_outcome.is_none());
    }

    #[test]
    fn byte_credit_and_aborted_staging() {
        let Endpoints {
            mut sender,
            mut reader,
            mut worker,
            ..
        } = open::<Packet, Packet, _>(limits(3), limits(3), "failure");
        sender.finish();
        drop(worker.stage("1234").unwrap());
        worker.try_publish("abc").unwrap();
        assert_eq!(worker.try_publish("de"), Err(Rejected::WouldBlock("de")));
        worker.try_publish("d").unwrap();
        drop(worker);
        for expected in ["abc", "d"] {
            assert!(matches!(reader.try_next(),Delivery::Publication(v) if *v==expected));
        }
        assert!(matches!(reader.try_next(),Delivery::Terminal(s) if *s=="failure"));
    }

    #[test]
    fn cancellation_wakes_full_duplex_and_preserves_winning_commit() {
        let Endpoints {
            mut sender,
            mut reader,
            mut worker,
            control,
        } = run();
        sender.try_send("a").unwrap();
        let staged = worker.stage("cut").unwrap();
        let epoch = control.epoch();
        let cancel = control.clone();
        let thread = std::thread::spawn(move || {
            cancel.cancel();
            cancel.cancel();
        });
        control.wait(epoch);
        thread.join().unwrap();
        staged.committed();
        assert!(matches!(worker.try_input(), Input::Cancelled));
        assert_eq!(sender.try_send("b"), Err(Rejected::Closed("b")));
        assert_eq!(worker.try_publish("no"), Err(Rejected::Closed("no")));
        worker.complete("cut then cancelled");
        assert_eq!(*control.outcome().unwrap(), "cut then cancelled");
        assert!(matches!(reader.try_next(),Delivery::Publication(v) if *v=="cut"));
        assert!(matches!(reader.try_next(),Delivery::Terminal(s) if *s=="cut then cancelled"));
    }

    #[test]
    fn detached_reader_never_blocks_resolution() {
        let Endpoints {
            mut sender,
            reader,
            mut worker,
            control,
        } = run();
        sender.finish();
        worker.try_publish("full").unwrap();
        drop(reader);
        assert!(control.cancelled());
        worker.complete("cancelled");
        assert_eq!(*control.outcome().unwrap(), "cancelled");
    }

    #[test]
    fn concurrent_capacity_one_preserves_fifo_and_drains_after_finish() {
        let Endpoints {
            mut sender,
            mut reader,
            mut worker,
            control,
        } = run();
        let source = control.clone();
        let producer = std::thread::spawn(move || {
            for value in ["a", "b"].into_iter().cycle().take(1000) {
                loop {
                    let epoch = source.epoch();
                    match sender.try_send(value) {
                        Ok(()) => break,
                        Err(Rejected::WouldBlock(_)) => source.wait(epoch),
                        err => panic!("{err:?}"),
                    }
                }
            }
            sender.finish();
        });
        let owner = control.clone();
        let executor = std::thread::spawn(move || {
            loop {
                let epoch = owner.epoch();
                match worker.try_input() {
                    Input::Pending => owner.wait(epoch),
                    Input::Finished => break,
                    Input::Cancelled => panic!(),
                    Input::Packet(packet) => loop {
                        let epoch = owner.epoch();
                        match worker.try_publish(*packet) {
                            Ok(()) => break,
                            Err(Rejected::WouldBlock(_)) => owner.wait(epoch),
                            err => panic!("{err:?}"),
                        }
                    },
                }
            }
            worker.complete("done");
        });
        let mut received = Vec::new();
        loop {
            let epoch = control.epoch();
            match reader.try_next() {
                Delivery::Pending => control.wait(epoch),
                Delivery::Publication(v) => received.push(*v),
                Delivery::Terminal(s) => {
                    assert_eq!(*s, "done");
                    break;
                }
                Delivery::End => panic!(),
            }
        }
        producer.join().unwrap();
        executor.join().unwrap();
        assert!(
            received
                .into_iter()
                .eq(["a", "b"].into_iter().cycle().take(1000))
        );
    }

    #[test]
    fn abandoned_source_cancels_without_flushing_tail() {
        let Endpoints {
            mut sender,
            mut worker,
            control,
            reader,
        } = run();
        sender.try_send("tail").unwrap();
        drop(sender);
        assert!(matches!(worker.try_input(), Input::Cancelled));
        drop(worker);
        assert_eq!(*control.outcome().unwrap(), "failed");
        drop(reader);
    }
    #[test]
    fn fixed_gain_and_finite_sum_match_all_four_delivery_shapes() {
        // A fake executor binds the gain once. Each packet contributes a
        // delta. Only this contract declares summation a lossless fold.
        #[derive(Debug, Clone, Copy)]
        struct Sample(i32);
        impl Payload for Sample {
            fn retained_bytes(&self) -> usize {
                size_of::<i32>()
            }
        }
        let gain = 3;
        let source = [4, -2, 7];
        let direct = |xs: &[i32]| xs.iter().sum::<i32>() * gain;
        let expected = direct(&source); // direct once -> once, no endpoints
        for (stream_input, stream_output) in [(false, true), (true, false), (true, true)] {
            let Endpoints {
                mut sender,
                mut worker,
                mut reader,
                control,
            } = open::<Sample, Sample, _>(limits(1), limits(1), "abandoned");
            let mut folded = 0;
            let mut sum = 0;
            for fixed in source {
                let value = if stream_input {
                    sender.try_send(Sample(fixed)).unwrap();
                    let Input::Packet(item) = worker.try_input() else {
                        panic!()
                    };
                    item.0
                } else {
                    // The fixed input is already available to the executor.
                    fixed
                };
                let delta = direct(&[value]);
                if stream_output {
                    worker.try_publish(Sample(delta)).unwrap();
                    let Delivery::Publication(item) = reader.try_next() else {
                        panic!()
                    };
                    folded += item.0;
                } else {
                    sum += delta;
                    assert!(matches!(reader.try_next(), Delivery::Pending));
                }
            }
            sender.finish();
            assert!(matches!(worker.try_input(), Input::Finished));
            if !stream_output {
                worker.try_publish(Sample(sum)).unwrap();
            }
            worker.complete("committed");
            if !stream_output {
                let Delivery::Publication(item) = reader.try_next() else {
                    panic!()
                };
                folded = item.0;
            }
            assert_eq!(folded, expected);
            assert!(matches!(reader.try_next(),Delivery::Terminal(s) if *s=="committed"));
            assert!(matches!(reader.try_next(), Delivery::End));
            assert_eq!(
                control.metrics().input.accepted,
                if stream_input { 3 } else { 0 }
            );
            assert_eq!(
                control.metrics().output.accepted,
                if stream_output { 3 } else { 1 }
            );
        }
    }
}

//! A named turn has a single owner and any number of receipt holders.
use nxrt_engine::{
    Engine, GenerateResult, ServingCallbacks, ServingRequest, SessionId, SessionVersion,
    SessionVersionConflict,
};
use std::sync::{Arc, OnceLock};
use tokio::sync::Notify;

/// Worker-side outcome of one named turn, independent of result delivery.
/// A version identifies a boundary, never the tokens or effects that produced it.
#[derive(Debug)]
pub enum TurnOutcome {
    /// Engine execution succeeded. The receiver may still miss the reply.
    Completed {
        version: Option<SessionVersion>,
        token_count: Result<usize, String>,
    },
    /// The owner rejected a stale or foreign base. No other turn's stamp is disclosed.
    Conflict,
    /// The owner still held the starting version after execution failed.
    FailedUnchanged,
    /// Execution failed after the owner advanced, possibly by only a prefix.
    /// Reconcile this boundary before sending more input.
    FailedAfterAdvance {
        version: SessionVersion,
        /// [Engine::session_position] at failure. Even a full token budget
        /// does not prove that the response finished.
        token_count: Result<usize, String>,
    },
    /// A boundary was unavailable or the worker dropped the command without reporting.
    Indeterminate,
}

/// The worker records the outcome before releasing the turn lease. Keep
/// a clone across a possible disconnect. It retains no session or model.
#[derive(Clone)]
pub struct TurnReceipt(Arc<ObservedTurn>);

#[derive(Default)]
struct ObservedTurn {
    outcome: OnceLock<TurnOutcome>,
    ready: Notify,
}

/// The queued command is the sole writer. Receipt clones cannot keep
/// the writer alive after a queue rejection or worker exit.
pub(super) struct TurnObserver {
    expected: Option<SessionVersion>,
    shared: Arc<ObservedTurn>,
}

impl Drop for TurnObserver {
    fn drop(&mut self) {
        self.shared
            .outcome
            .get_or_init(|| TurnOutcome::Indeterminate);
        self.shared.ready.notify_waiters();
    }
}

impl TurnObserver {
    pub(super) fn pair(expected: Option<SessionVersion>) -> (Self, TurnReceipt) {
        let shared = Arc::<ObservedTurn>::default();
        (
            Self {
                expected,
                shared: shared.clone(),
            },
            TurnReceipt(shared),
        )
    }

    pub(super) fn serve(
        &self,
        engine: &mut Engine,
        id: SessionId,
        turn: ServingRequest,
        callbacks: ServingCallbacks<'_>,
    ) -> anyhow::Result<GenerateResult> {
        // The checked path already validates its base under this lease.
        // For an unchecked chat observe the same owner before dispatch.
        let (base, result) = match &self.expected {
            Some(base) => (
                Some(base.clone()),
                engine.serve_at_version(base, turn, callbacks),
            ),
            None => (
                engine.session_version(id).ok(),
                engine.serve(turn, callbacks),
            ),
        };
        let position = || engine.session_token_count(id).map_err(|e| format!("{e:#}"));
        let outcome = match &result {
            Ok(_) => TurnOutcome::Completed {
                version: engine.session_version(id).ok(),
                token_count: position(),
            },
            Err(e) if e.is::<SessionVersionConflict>() => TurnOutcome::Conflict,
            Err(_) => match (base, engine.session_version(id)) {
                (Some(before), Ok(version)) if before == version => TurnOutcome::FailedUnchanged,
                (Some(_), Ok(version)) => TurnOutcome::FailedAfterAdvance {
                    version,
                    token_count: position(),
                },
                _ => TurnOutcome::Indeterminate,
            },
        };
        let _ = self.shared.outcome.set(outcome);
        result
    }
}

impl TurnReceipt {
    /// None while the worker has no terminal observation.
    pub fn outcome(&self) -> Option<&TurnOutcome> {
        self.0.outcome.get()
    }

    /// Await the owner after draining or dropping the stream. Waiting
    /// neither drains the event queue nor grants a new session lease.
    pub async fn wait(&self) -> &TurnOutcome {
        // Register before checking so a concurrent notify_waiters cannot
        // be lost between observing an empty cell and suspending.
        let ready = self.0.ready.notified();
        if let Some(outcome) = self.outcome() {
            return outcome;
        }
        ready.await;
        self.outcome()
            .expect("the sole writer publishes before waking receipts")
    }

    /// Successful execution only. Pair with Finished to consume a result.
    pub fn committed_version(&self) -> Option<SessionVersion> {
        match self.outcome()? {
            TurnOutcome::Completed { version, .. } => version.clone(),
            _ => None,
        }
    }

    /// Logical position of this turn. Read only with its Finished event.
    pub fn committed_token_count(&self) -> anyhow::Result<usize> {
        let Some(TurnOutcome::Completed { token_count, .. }) = self.outcome() else {
            anyhow::bail!(
                "no committed session count available. Wait for this turn's Finished event or reconcile the session after failure"
            );
        };
        token_count.as_ref().copied().map_err(|cause| anyhow::anyhow!(
            "session token count unavailable after commit: {cause}. Reconcile the session before retrying"
        ))
    }
}

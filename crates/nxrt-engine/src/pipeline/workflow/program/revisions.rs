//! In-process transactional publication for the ordered chunks protocol.
use super::*;

pub(super) const CHUNKS: &str = "org.example.chunks@1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RevisionId {
    pub transaction: u64,
    pub lineage: u64,
}

pub struct Update<'a> {
    pub id: RevisionId,
    pub stream: &'a str,
    pub sequence: usize,
    pub mode: Mode,
    pub axis: Option<usize>,
    pub value: Option<&'a Tensor>,
}

/// Reserve a unique transaction and baseline in begin. A successful begin
/// is paired with exactly one infallible terminal notification. Consumers
/// may reject any update, including the last finalize, to abort all streams.
/// A live playback sink without rollback must buffer until commit.
pub trait RevisionSink {
    fn begin(&mut self, id: RevisionId) -> Result<()>;
    fn stage(&mut self, update: Update<'_>) -> Result<()>;
    fn commit(&mut self, id: RevisionId);
    fn abort(&mut self, id: RevisionId);
}

pub(super) struct Delivery<'a> {
    pub id: RevisionId,
    pub sink: &'a mut dyn RevisionSink,
    finished: bool,
}
impl Drop for Delivery<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.sink.abort(self.id);
        }
    }
}
impl Delivery<'_> {
    pub(super) fn commit(mut self) {
        self.finished = true;
        self.sink.commit(self.id);
    }
}

impl ProgramRuntime {
    pub fn run_revising(
        &mut self,
        key: &str,
        inputs: Names<Tensor>,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
        id: RevisionId,
        sink: &mut dyn RevisionSink,
    ) -> Result<Committed> {
        self.resolved.program(key)?;
        ensure!(
            self.resolved.declaration().document().programs[key].publication
                == Publication::ProvisionalRevisions,
            "programs.{key}: use run for a commit-only program"
        );
        sink.begin(id)?;
        let delivery = Delivery {
            id,
            sink,
            finished: false,
        };
        self.execute(
            key,
            None,
            inputs,
            budget,
            cancelled,
            Some(Destination::Revision(delivery)),
        )
    }
}

#[derive(Default)]
pub(super) struct Stream {
    sequence: usize,
    axis: Option<usize>,
    finalized: bool,
}

impl Stream {
    pub fn complete(&self) -> bool {
        self.finalized || self.sequence == 0
    }
    pub fn advance(
        &mut self,
        name: &str,
        mode: Mode,
        axis: Option<usize>,
        value: Option<&Tensor>,
        previous: Option<&Tensor>,
    ) -> Result<usize> {
        ensure!(
            !self.finalized,
            "outputs.{name}: remove the update after finalize"
        );
        match mode {
            Mode::Replace if self.sequence == 0 => {
                ensure!(
                    value.is_some_and(|v| v.shape.contains(&0)),
                    "outputs.{name}: initialize chunks with an empty tensor"
                );
            }
            Mode::Append if self.sequence > 0 => {
                let axis = axis.context("chunk append needs an axis")?;
                ensure!(
                    self.axis.map_or_else(
                        || previous.and_then(|v| v.shape.get(axis)) == Some(&0),
                        |a| a == axis
                    ),
                    "outputs.{name}: append on the same initially empty axis throughout"
                );
                self.axis = Some(axis);
            }
            Mode::Finalize if self.sequence > 0 => self.finalized = true,
            _ => bail!(
                "outputs.{name}: start with an empty replacement, append in order and finalize once"
            ),
        }
        let sequence = self.sequence;
        self.sequence += 1;
        Ok(sequence)
    }
}

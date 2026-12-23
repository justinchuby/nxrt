//! Adapt a private page fork to a synchronous state program. The provider
//! never sees a sequence ID, page table, commit operation or mutable history.
use anyhow::{Result, ensure};
use nxrt_ep_api::{
    EpError,
    state_region::{KvRowDispatch, KvRowReader, KvRowWriter},
};
use nxrt_ir::state::{BoundKvRows, KvRowInputs, KvRowRegion};
use nxrt_kv::{
    KvCacheOps, KvDType, KvError, KvKind, LayerKv, LayerKvDType, LayerTensorConfig, PagedKvCache,
    SequenceId,
};
use nxrt_session::{SessionError, state::StateProgram};
use std::cell::Cell;

mod versions;
pub use versions::{
    BoundPagedBatch, PagedChunk, PagedChunkOutcome, PagedHistory, PagedKvSession, PagedKvStore,
    PagedStepResult, PagedStoreBusy, PendingPagedChunk, PendingPagedStep,
};

pub struct PagedKvStep {
    program: StateProgram<KvRowRegion>,
}

fn geometry(cache: &PagedKvCache) -> Result<LayerTensorConfig> {
    let table = &cache.page_table;
    let [layer] = table.layer_configs.as_slice() else {
        anyhow::bail!("paged KV step requires exactly one layer")
    };
    ensure!(
        layer.validate()
            && table.page_size > 0
            && table.quant_config.as_ref().and_then(|q| q.layer(0))
                == Some(LayerKvDType {
                    key: KvDType::F32,
                    value: KvDType::F32
                }),
        "paged KV step requires positive dimensions and FP32 key and value storage"
    );
    Ok(*layer)
}

impl PagedKvStep {
    pub fn new(program: StateProgram<KvRowRegion>) -> Self {
        Self { program }
    }

    /// Validate the entire binding before allocating a private candidate.
    /// Every context reads the same staged successor. The final two logical
    /// outputs stay paged until explicitly materialized by the caller.
    pub fn stage<'a>(
        &self,
        cache: &'a mut PagedKvCache,
        parent: SequenceId,
        inputs: KvRowInputs<'_>,
    ) -> Result<StagedKvStep<'a>> {
        let layer = geometry(cache)?;
        let p = cache.len(parent)?;
        let rows = self
            .program
            .region()
            .bind(
                p,
                layer.num_kv_heads,
                layer.key_width,
                layer.value_width,
                inputs,
            )
            .map_err(anyhow::Error::msg)?;
        cache.validate_attention_cut(parent, p, 0, 0)?;
        let mut candidate = Candidate::fork(cache, parent, p)?;
        let contexts = self.dispatch(&rows, &mut candidate)?;
        Ok(StagedKvStep {
            candidate,
            contexts,
        })
    }

    fn dispatch(
        &self,
        rows: &BoundKvRows<'_>,
        candidate: &mut Candidate<'_>,
    ) -> Result<Vec<Vec<f32>>> {
        self.program
            .dispatch(KvRowDispatch::new(rows, candidate))
            .map_err(|e| match e {
                // Keep the typed cache error available to pressure/retry policy.
                SessionError::StateProvider {
                    provider,
                    source: EpError::Backend { operation, source },
                    ..
                } if source.is::<KvError>() => {
                    anyhow::Error::new(*source.downcast::<KvError>().expect("checked cache error"))
                        .context(format!("{operation} on {provider}"))
                }
                other => anyhow::Error::new(other),
            })
    }
}

// Only the dispatch sees this writer. Once stage returns, the public
// candidate grants no ability to append again or mutate any backing.
struct Candidate<'a> {
    cache: &'a mut PagedKvCache,
    child: Option<SequenceId>,
    bytes_read: Cell<usize>,
}

impl<'a> Candidate<'a> {
    fn fork(cache: &'a mut PagedKvCache, parent: SequenceId, prefix: usize) -> Result<Self> {
        let child = cache.fork(parent, prefix)?;
        Ok(Self {
            cache,
            child: Some(child),
            bytes_read: Cell::new(0),
        })
    }

    fn commit(mut self) -> SequenceId {
        self.child.take().expect("private live candidate")
    }

    fn sequence(&self) -> SequenceId {
        self.child.expect("private live candidate")
    }

    fn read(&self, kind: KvKind, head: usize, position: usize) -> nxrt_ep_api::Result<&[f32]> {
        let row = self
            .cache
            .head_token_row(self.sequence(), 0, kind, head, position)
            .map_err(|e| EpError::Backend {
                operation: "reading the staged KV row",
                source: Box::new(e),
            })?
            .ok_or_else(|| EpError::InvalidTensorView {
                reason: format!(
                    "cannot borrow FP32 KV head {head} at position {position}, bind an exact FP32 page store"
                ),
            })?;
        self.bytes_read.set(
            self.bytes_read
                .get()
                .saturating_add(std::mem::size_of_val(row)),
        );
        Ok(row)
    }
}

impl KvRowReader for Candidate<'_> {
    fn key(&self, head: usize, position: usize) -> nxrt_ep_api::Result<&[f32]> {
        self.read(KvKind::Key, head, position)
    }
    fn value(&self, head: usize, position: usize) -> nxrt_ep_api::Result<&[f32]> {
        self.read(KvKind::Value, head, position)
    }
}

impl KvRowWriter for Candidate<'_> {
    fn append(&mut self, [key, value]: [&[f32]; 2]) -> nxrt_ep_api::Result<&dyn KvRowReader> {
        self.cache
            .append_token_kv(self.sequence(), &[LayerKv { key, value }])
            .map_err(|e| EpError::Backend {
                operation: "appending a private KV row",
                source: Box::new(e),
            })?;
        Ok(self)
    }
}

impl Drop for Candidate<'_> {
    fn drop(&mut self) {
        if let Some(child) = self.child.take() {
            let _ = self.cache.remove(child);
        }
    }
}

/// Dropping an unpublished candidate releases its private fork. Synchronous
/// dispatch has completed before a candidate is exposed to the caller.
#[must_use]
pub struct StagedKvStep<'a> {
    candidate: Candidate<'a>,
    contexts: Vec<Vec<f32>>,
}
impl StagedKvStep<'_> {
    pub fn contexts(&self) -> &[Vec<f32>] {
        &self.contexts
    }
    /// Logical bytes borrowed for attention. Excludes append, COW and export.
    pub fn bytes_read(&self) -> usize {
        self.candidate.bytes_read.get()
    }
    /// Transfer ownership of the successor to the caller. The caller
    /// explicitly retires the parent when all consumers have finished.
    pub fn commit(self) -> SequenceId {
        self.candidate.commit()
    }
}

//! Adapt a private page fork to a synchronous state program. The provider
//! never sees a sequence ID, page table, commit operation or mutable history.
use anyhow::{Result, ensure};
use nxrt_ep_api::{
    EpError,
    state_region::{KvRowDispatch, KvRowReader, KvRowWriter},
};
use nxrt_ir::state::{BoundKvRows, KvRowInputs, KvRowRegion};
use nxrt_kv::paged_cache::TokenAppend;
use nxrt_kv::{
    KvCacheOps, KvDType, KvError, KvKind, LayerKv, LayerKvDType, LayerTensorConfig, PagedKvCache,
    SequenceId,
};
use nxrt_session::{SessionError, state::StateProgram};
use std::cell::Cell;

mod versions;
pub use versions::{
    BoundPagedBatch, PagedBundle, PagedChunk, PagedChunkOutcome, PagedForkCost, PagedHistory,
    PagedKvSession, PagedKvStore, PagedLayerStep, PagedLayers, PagedReplica, PagedStepResult,
    PagedStoreBusy, PendingPagedChunk, PendingPagedLayers, PendingPagedStep, RecoveredPrefix,
    ReplicaInput, ReplicaLayout, ReplicaRowGroup, ReplicaRowSession, ReplicaView, ReplicaWrites,
    SparsePagedLayers,
};

pub struct PagedKvStep {
    program: StateProgram<KvRowRegion>,
}

/// Contexts and optional masked-score reductions in batch then reader order.
#[derive(Debug, PartialEq)]
pub struct PagedBatchOutputs {
    pub contexts: Vec<Vec<Vec<f32>>>,
    normalizers: Vec<RowNormalizers>,
}

impl PagedBatchOutputs {
    /// Values follow [query head, query position] order within each lane.
    pub fn log_normalizer(&self, lane: usize, reader: usize) -> Option<&[f32]> {
        self.normalizers.get(lane)?.get(reader)
    }
}

/// One token's results in reader order. A masked-score reduction has
/// one FP32 value per query head and never occupies a context index.
#[derive(Default)]
pub struct PagedRowOutputs {
    pub contexts: Vec<Vec<f32>>,
    normalizers: RowNormalizers,
}

#[derive(Debug, Default, PartialEq)]
struct RowNormalizers(Box<[Option<Vec<f32>>]>);

impl RowNormalizers {
    fn get(&self, reader: usize) -> Option<&[f32]> {
        self.0.get(reader)?.as_deref()
    }
}

impl PagedRowOutputs {
    pub fn log_normalizer(&self, reader: usize) -> Option<&[f32]> {
        self.normalizers.get(reader)
    }

    fn split(rows: &BoundKvRows<'_>, mut contexts: Vec<Vec<f32>>) -> Self {
        let queries = rows.queries();
        // Completion validation proved the interleaved order and sizes.
        // Keep the original vector, moving only headers over vacated slots.
        let normalizers = if contexts.len() == queries.len() {
            Box::default()
        } else {
            let mut removed = 0;
            let mut results = Vec::with_capacity(queries.len());
            for (dst, query) in queries.iter().enumerate() {
                contexts.swap(dst, dst + removed);
                results.push(query.log_normalizer.then(|| {
                    removed += 1;
                    std::mem::take(&mut contexts[dst + removed])
                }));
            }
            contexts.truncate(queries.len());
            results.into_boxed_slice()
        };
        Self {
            contexts,
            normalizers: RowNormalizers(normalizers),
        }
    }
}

fn geometries(cache: &PagedKvCache) -> Result<&[LayerTensorConfig]> {
    let table = &cache.page_table;
    ensure!(
        !table.layer_configs().is_empty() && table.page_size() > 0,
        "paged KV needs storage, configure at least one layer and a positive page size"
    );
    for (i, layer) in table.layer_configs().iter().enumerate() {
        ensure!(
            layer.validate(),
            "paged KV layer {i} requires positive dimensions, got {layer:?}"
        );
        let storage = table.quant_config().and_then(|q| q.layer(i));
        ensure!(
            storage
                == Some(LayerKvDType {
                    key: KvDType::F32,
                    value: KvDType::F32
                }),
            "paged KV layer {i} requires FP32 key and value storage, got {storage:?}. Allocate an FP32 pool or select a compatible reader before binding"
        );
    }
    Ok(table.layer_configs())
}

fn geometry(cache: &PagedKvCache) -> Result<LayerTensorConfig> {
    let [layer] = geometries(cache)? else {
        anyhow::bail!("paged KV step requires exactly one layer, use bind_layers for a stack")
    };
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
        ensure!(
            self.program.region().appends(),
            "a paged step requires an append, use InvocationSession to borrow a read-only history"
        );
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
        let outputs = self.dispatch(&rows, &mut candidate)?;
        Ok(StagedKvStep { candidate, outputs })
    }

    fn dispatch(
        &self,
        rows: &BoundKvRows<'_>,
        candidate: &mut Candidate<'_>,
    ) -> Result<PagedRowOutputs> {
        let seq = candidate.sequence();
        let mut token = candidate.cache.begin_token(seq)?;
        let outputs = self.dispatch_layer(rows, &mut token, &candidate.bytes_read)?;
        token.finish()?;
        Ok(outputs)
    }

    fn dispatch_layer(
        &self,
        rows: &BoundKvRows<'_>,
        token: &mut TokenAppend<'_>,
        bytes_read: &Cell<usize>,
    ) -> Result<PagedRowOutputs> {
        let mut writer = LayerWriter { token, bytes_read };
        self.program
            .dispatch(KvRowDispatch::for_append(rows, &mut writer))
            .map(|outputs| PagedRowOutputs::split(rows, outputs))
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
}

struct LayerWriter<'a, 'cache> {
    token: &'a mut TokenAppend<'cache>,
    bytes_read: &'a Cell<usize>,
}

fn checked_row<'a>(
    row: Result<Option<&'a [f32]>, KvError>,
    head: usize,
    position: usize,
    bytes_read: &Cell<usize>,
) -> nxrt_ep_api::Result<&'a [f32]> {
    let row = row.map_err(|e| EpError::Backend {
        operation: "reading a paged KV row",
        source: Box::new(e),
    })?
        .ok_or_else(|| EpError::InvalidTensorView {
            reason: format!(
                "cannot borrow FP32 KV head {head} at position {position}, bind an exact FP32 page store"
            ),
        })?;
    bytes_read.set(bytes_read.get().saturating_add(std::mem::size_of_val(row)));
    Ok(row)
}

impl LayerWriter<'_, '_> {
    fn read(&self, kind: KvKind, head: usize, position: usize) -> nxrt_ep_api::Result<&[f32]> {
        checked_row(
            self.token.head_token_row(kind, head, position),
            head,
            position,
            self.bytes_read,
        )
    }
}

impl KvRowReader for LayerWriter<'_, '_> {
    fn key(&self, head: usize, position: usize) -> nxrt_ep_api::Result<&[f32]> {
        self.read(KvKind::Key, head, position)
    }
    fn value(&self, head: usize, position: usize) -> nxrt_ep_api::Result<&[f32]> {
        self.read(KvKind::Value, head, position)
    }
}

impl KvRowWriter for LayerWriter<'_, '_> {
    fn append(&mut self, [key, value]: [&[f32]; 2]) -> nxrt_ep_api::Result<&dyn KvRowReader> {
        self.token
            .append_layer(LayerKv { key, value })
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
    outputs: PagedRowOutputs,
}
impl StagedKvStep<'_> {
    pub fn contexts(&self) -> &[Vec<f32>] {
        &self.outputs.contexts
    }
    pub fn log_normalizer(&self, reader: usize) -> Option<&[f32]> {
        self.outputs.log_normalizer(reader)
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

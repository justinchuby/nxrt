//! Single-layer bridge from immutable raw results to the existing page pool.
use super::super::{Candidate, LayerWriter, checked_row, geometry};
use super::{PagedHistory, PagedKvStore};
use nxrt_ep_api::state_region::{KvRowReader, KvRowWriter};
use nxrt_ir::{DataType, state::KvHistory};
use nxrt_kv::{KvKind, LayerKv, PagedKvCache, SequenceId};
use nxrt_session::{
    SessionError, Tensor,
    state::{
        ExactKvPrefixes, HostTransferFootprint, KvAppendBatch, KvAppendFootprint, KvBlocks,
        KvExport, KvImport, KvRowAccess, KvRowStore, ProjectedKv, RowAppend, RowRead,
        RowReplacement, StoredKv,
    },
};
use std::{cell::Cell, num::NonZeroUsize};

type Result<T> = std::result::Result<T, SessionError>;

fn failure(error: impl Into<anyhow::Error>) -> SessionError {
    SessionError::Ep(access_error(error))
}

fn access_error(error: impl Into<anyhow::Error>) -> nxrt_ep_api::EpError {
    nxrt_ep_api::EpError::Backend {
        operation: "accessing paged KV history for a raw invocation",
        source: error.into().into_boxed_dyn_error(),
    }
}

fn check(cache: &PagedKvCache, h: KvHistory) -> anyhow::Result<()> {
    let layer = geometry(cache)?;
    anyhow::ensure!(
        h.batch == 1
            && h.heads == layer.num_kv_heads
            && h.key_width == layer.key_width
            && h.value_width == layer.value_width,
        "paged KV history {h:?} requires one lane and exact pool geometry {layer:?}, choose a compatible store"
    );
    Ok(())
}

impl KvRowStore for PagedKvStore {
    fn imported_append_footprint(
        &self,
        h: KvHistory,
        rows: NonZeroUsize,
    ) -> Result<KvAppendFootprint> {
        let loan = self.read().map_err(failure)?;
        check(loan.cache(), h).map_err(failure)?;
        let size = loan.cache().page_table.page_size();
        Ok(Self::append_cost(
            h,
            rows,
            size,
            h.length.div_ceil(size),
            false,
        )?)
    }

    fn supports_replacements(&self) -> bool {
        true
    }

    fn import_footprint(&self, h: KvHistory) -> Result<HostTransferFootprint> {
        let loan = self.read().map_err(failure)?;
        check(&loan, h).map_err(failure)?;
        let rows = loan.page_table.page_size();
        Ok(Self::page_footprint(h, rows, h.length.div_ceil(rows))?)
    }

    fn check_exact_import(&self, history: KvHistory) -> Result<KvImport> {
        let loan = self.read().map_err(failure)?;
        check(loan.cache(), history).map_err(failure)?;
        std::num::NonZeroUsize::new(loan.cache().page_table.page_size())
            .map(KvImport::Blocks)
            .ok_or_else(|| failure(anyhow::anyhow!("KV migration needs a nonzero page size")))
    }

    fn supports_chunks(&self) -> bool {
        true
    }

    fn supports_import_prefixes(&self) -> bool {
        // Import admits only a complete, untrimmed FP32 history.
        true
    }

    fn row_import_access(&self) -> Option<KvRowAccess<'_>> {
        Some(KvRowAccess::pool(&self.0))
    }

    fn import_rows(&self, h: KvHistory, rows: &dyn KvRowReader) -> Result<Box<dyn StoredKv>> {
        let mut loan = self.write().map_err(failure)?;
        let cache = loan.cache();
        check(cache, h).map_err(failure)?;
        let mut child = self.create_history(cache);
        RowScratch::default()
            .gather(
                h,
                0,
                |head, position| {
                    Ok(LayerKv {
                        key: rows.key(head, position)?,
                        value: rows.value(head, position)?,
                    })
                },
                |row| {
                    cache.append_token_kv(child.sequence, &[row])?;
                    Ok(())
                },
            )
            .map_err(failure)?;
        child.length = h.length;
        Ok(Box::new(child))
    }

    fn import_blocks(&self, source: KvBlocks<'_>) -> Result<Box<dyn StoredKv>> {
        let mut child = {
            let mut loan = self.write().map_err(failure)?;
            let cache = loan.cache();
            check(cache, source.history()).map_err(failure)?;
            self.create_history(cache)
        };
        // Owners may use the same pool. Never hold a write loan during
        // source export. Dropping the child retires even a partial import.
        let mut scratch = RowScratch::default();
        source.visit(|block, pair| {
            let mut loan = self.write().map_err(access_error)?;
            scratch
                .append(loan.cache(), child.sequence, block, pair, 0)
                .map_err(access_error)?;
            child.length += block.length;
            Ok(())
        })?;
        Ok(Box::new(child))
    }

    fn import(&self, history: KvHistory, tensors: &[Tensor; 2]) -> Result<Box<dyn StoredKv>> {
        Ok(Box::new(
            self.import_history(history, tensors).map_err(failure)?,
        ))
    }
}

impl PagedKvStore {
    pub(crate) fn append_cost(
        h: KvHistory,
        rows: NonZeroUsize,
        size: usize,
        covered_pages: usize,
        split: bool,
    ) -> nxrt_ep_api::Result<KvAppendFootprint> {
        let end = h.length.checked_add(rows.get()).ok_or_else(|| {
            nxrt_ep_api::EpError::KernelFailed(
                "KV append length overflows, request fewer rows".into(),
            )
        })?;
        let growth = end.div_ceil(size).saturating_sub(covered_pages);
        let pages = growth + usize::from(split);
        let private_bytes = Self::page_footprint(h, size, pages)?.retained_bytes;
        Ok(KvAppendFootprint {
            private_bytes,
            cow_bytes: if split {
                Self::page_footprint(h, size, 1)?.retained_bytes
            } else {
                0
            },
        })
    }

    // Both store factories admit exactly one full-precision layer. Charge
    // occupied pages, including a partial tail, even in a pre-funded pool.
    pub(crate) fn page_footprint(
        h: KvHistory,
        rows: usize,
        pages: usize,
    ) -> nxrt_ep_api::Result<HostTransferFootprint> {
        let overflow = || {
            nxrt_ep_api::EpError::KernelFailed(format!(
                "paged KV import exceeds u64 for {h:?} with {pages} pages of {rows} rows, reduce the history or page size"
            ))
        };
        let row = (h.key_width as u64)
            .checked_add(h.value_width as u64)
            .and_then(|n| n.checked_mul(h.heads as u64))
            .and_then(|n| n.checked_mul(size_of::<f32>() as u64))
            .ok_or_else(overflow)?;
        let retained_bytes = row
            .checked_mul(rows as u64)
            .and_then(|n| n.checked_mul(pages as u64))
            .ok_or_else(overflow)?;
        Ok(HostTransferFootprint {
            retained_bytes,
            // RowScratch borrows single-head rows and reuses one gather row otherwise.
            scratch_bytes: if h.heads > 1 && h.length > 0 { row } else { 0 },
        })
    }

    /// Restore a complete single-layer prefix from contiguous Host FP32
    /// `[1, heads, length, width]` keys and values without replaying the model.
    /// The store copies the rows, so callers may release both source tensors
    /// after return. Wrap the history in a new `StateHandle` for a fresh lineage.
    pub fn import_history(
        &self,
        h: KvHistory,
        tensors: &[Tensor; 2],
    ) -> anyhow::Result<PagedHistory> {
        let mut loan = self.write()?;
        let cache = loan.cache();
        check(cache, h)?;
        let component = |index: usize, width: usize| -> anyhow::Result<&[f32]> {
            let t = &tensors[index];
            let expected = [1, h.heads, h.length, width];
            anyhow::ensure!(
                t.dtype == DataType::Float32 && t.shape == expected,
                "paged KV import component {index} requires FP32 {expected:?}, got {:?} {:?}",
                t.dtype,
                t.shape
            );
            t.try_as_host_bytes()?;
            if h.length == 0 {
                return Ok(&[]);
            }
            t.try_as_slice_f32().ok_or_else(|| {
                anyhow::anyhow!(
                    "paged KV import component {index} requires aligned Host FP32 storage"
                )
            })
        };
        let k = component(0, h.key_width)?;
        let v = component(1, h.value_width)?;
        // Dropping a partial import retires the sequence, even on pressure.
        let mut child = self.create_history(cache);
        RowScratch::default().append(cache, child.sequence, h, [k, v], 0)?;
        child.length = h.length;
        Ok(child)
    }
}

impl ExactKvPrefixes for PagedHistory {
    fn fork_prefix(&self, rows: usize) -> Result<Box<dyn StoredKv>> {
        Ok(Box::new(self.prefix(rows).map_err(failure)?))
    }
}

/// Reuse the gather row across an entire import, even with tiny pages.
#[derive(Default)]
struct RowScratch {
    key: Vec<f32>,
    value: Vec<f32>,
}

impl RowScratch {
    fn append(
        &mut self,
        cache: &mut PagedKvCache,
        sequence: SequenceId,
        h: KvHistory,
        step: [&[f32]; 2],
        start: usize,
    ) -> anyhow::Result<()> {
        self.visit(h, step, start, |row| {
            // This single-layer bridge exposes only length-bounded rows.
            // Keep the same tail ownership rule as singleton dispatch.
            let mut token = cache.begin_row_append(sequence)?;
            token.append_layer(row)?;
            token.finish()?;
            Ok(())
        })
    }

    /// Visit a head-major update in input order. Single rows and single heads
    /// borrow their inputs. A multi-head block gathers one row at a time.
    fn visit(
        &mut self,
        h: KvHistory,
        [k, v]: [&[f32]; 2],
        start: usize,
        mut visit: impl FnMut(LayerKv<'_>) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        if start == h.length {
            return Ok(());
        }
        if h.length == 1 || h.heads == 1 {
            for (key, value) in k
                .chunks_exact(h.heads * h.key_width)
                .zip(v.chunks_exact(h.heads * h.value_width))
                .skip(start)
            {
                visit(LayerKv { key, value })?;
            }
            return Ok(());
        }
        self.gather(
            h,
            start,
            |head, position| {
                let i = head * h.length + position;
                Ok(LayerKv {
                    key: &k[i * h.key_width..(i + 1) * h.key_width],
                    value: &v[i * h.value_width..(i + 1) * h.value_width],
                })
            },
            visit,
        )
    }

    fn gather<'a>(
        &mut self,
        h: KvHistory,
        start: usize,
        mut read: impl FnMut(usize, usize) -> nxrt_ep_api::Result<LayerKv<'a>>,
        mut visit: impl FnMut(LayerKv<'_>) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        if h.heads == 1 {
            for position in start..h.length {
                visit(read(0, position)?)?;
            }
            return Ok(());
        }
        self.key.resize(h.heads * h.key_width, 0.);
        self.value.resize(h.heads * h.value_width, 0.);
        for position in start..h.length {
            for (head, (key, value)) in self
                .key
                .chunks_exact_mut(h.key_width)
                .zip(self.value.chunks_exact_mut(h.value_width))
                .enumerate()
            {
                let row = read(head, position)?;
                anyhow::ensure!(
                    row.key.len() == key.len() && row.value.len() == value.len(),
                    "KV row {position} head {head} has widths {}/{}, supply {}/{} for this pool",
                    row.key.len(),
                    row.value.len(),
                    h.key_width,
                    h.value_width
                );
                key.copy_from_slice(row.key);
                value.copy_from_slice(row.value);
            }
            visit(LayerKv {
                key: &self.key,
                value: &self.value,
            })?;
        }
        Ok(())
    }
}

struct BlockWriter<'a> {
    layer: BorrowedLayer<&'a mut PagedKvCache, &'a Cell<usize>>,
    block: KvHistory,
}
impl KvRowWriter for BlockWriter<'_> {
    fn append(&mut self, step: [&[f32]; 2]) -> nxrt_ep_api::Result<&dyn KvRowReader> {
        RowScratch::default()
            .append(self.layer.cache, self.layer.sequence, self.block, step, 0)
            .map_err(|e| nxrt_ep_api::EpError::Backend {
                operation: "staging a private KV chunk",
                source: e.into_boxed_dyn_error(),
            })?;
        Ok(&self.layer)
    }
}

/// Only an immutable view of the admitted layer is visible to the EP.
struct BorrowedLayer<C, Counter> {
    cache: C,
    sequence: SequenceId,
    bytes_read: Counter,
}
impl<C, Counter> KvRowReader for BorrowedLayer<C, Counter>
where
    C: std::ops::Deref<Target = PagedKvCache>,
    Counter: std::borrow::Borrow<Cell<usize>>,
{
    fn key(&self, head: usize, position: usize) -> nxrt_ep_api::Result<&[f32]> {
        checked_row(
            self.cache
                .head_token_row(self.sequence, 0, KvKind::Key, head, position),
            head,
            position,
            self.bytes_read.borrow(),
        )
    }
    fn value(&self, head: usize, position: usize) -> nxrt_ep_api::Result<&[f32]> {
        checked_row(
            self.cache
                .head_token_row(self.sequence, 0, KvKind::Value, head, position),
            head,
            position,
            self.bytes_read.borrow(),
        )
    }
}
fn invalid_export(error: anyhow::Error) -> SessionError {
    SessionError::UnsupportedExecutionState {
        reason: error.to_string(),
    }
}

impl PagedHistory {
    fn check_export(&self, cache: &PagedKvCache, h: KvHistory) -> anyhow::Result<()> {
        check(cache, h)?;
        let table = &cache.page_table;
        anyhow::ensure!(
            h.length == self.length
                && table.sequence_len(self.sequence) == Some(self.length)
                && table.sequence_start(self.sequence) == Some(0)
                && table.sequence_sink_len(self.sequence) == Some(0),
            "KV export requires a complete untrimmed prefix of {} rows, got {h:?}, restore the full history before projection",
            self.length
        );
        Ok(())
    }
}

impl StoredKv for PagedHistory {
    fn append_footprint<'a>(
        &'a self,
        h: KvHistory,
        rows: NonZeroUsize,
        batch: &mut KvAppendBatch<'a>,
    ) -> Result<KvAppendFootprint> {
        let loan = self.store.read().map_err(failure)?;
        let cache = loan.cache();
        self.check_export(cache, h).map_err(failure)?;
        let table = &cache.page_table;
        let size = table.page_size();
        let split = if h.length.is_multiple_of(size) {
            false
        } else {
            let id = table
                .get_sequence(self.sequence)
                .and_then(|pages| pages.last())
                .ok_or_else(|| {
                    failure(anyhow::anyhow!(
                        "missing KV tail, restore the complete history before pricing an append"
                    ))
                })?;
            cache.row_tail_capacity(self.sequence).map_err(failure)? == 0
                || !batch.first_writer(&self.store.0, u64::from(*id))?
        };
        Ok(PagedKvStore::append_cost(
            h,
            rows,
            size,
            h.length.div_ceil(size),
            split,
        )?)
    }

    fn record_storage<'a>(
        &'a self,
        units: &mut nxrt_session::state::StateStorageUnits<'a>,
    ) -> Result<()> {
        let loan = self.store.read().map_err(failure)?;
        let table = &loan.cache().page_table;
        let ids = table.get_sequence(self.sequence).ok_or_else(|| {
            SessionError::UnsupportedExecutionState {
                reason: "missing paged history, inspect a retained version".into(),
            }
        })?;
        for id in ids {
            let page = table
                .pages()
                .get(id)
                .filter(|p| p.ref_count > 0)
                .ok_or_else(|| SessionError::UnsupportedExecutionState {
                    reason: "missing backing page, inspect a retained version".into(),
                })?;
            units.record(
                &self.store.0,
                u64::from(*id),
                nxrt_session::state::StateUnitBytes {
                    allocated: page.allocated_bytes(),
                    copied_on_write: page.cow_bytes(),
                },
            )?;
        }
        Ok(())
    }

    fn row_loan_access(&self) -> Option<KvRowAccess<'_>> {
        Some(KvRowAccess::pool(&self.store.0))
    }

    fn borrow_rows(&self, h: KvHistory) -> Result<Box<dyn KvRowReader + '_>> {
        let loan = self.store.read().map_err(failure)?;
        self.check_export(&loan, h).map_err(invalid_export)?;
        Ok(Box::new(BorrowedLayer {
            cache: loan,
            sequence: self.sequence,
            // Keep transfer reads out of the provider invocation counter.
            bytes_read: Cell::new(0),
        }))
    }

    fn read(&self, request: RowRead<'_>) -> Result<()> {
        let loan = self.store.read().map_err(failure)?;
        let cache = loan.cache();
        let h = request.history();
        check(cache, h).map_err(failure)?;
        cache
            .validate_attention_cut(self.sequence, h.length, 0, 0)
            .map_err(failure)?;
        request.dispatch(&BorrowedLayer {
            cache,
            sequence: self.sequence,
            bytes_read: &loan.invocation_bytes,
        })
    }

    fn supports_exact_export(&self) -> bool {
        true
    }

    fn exact_prefixes(&self) -> Option<&dyn ExactKvPrefixes> {
        // Raw dispatch admits full-history FP32 layers only.
        Some(self)
    }

    fn supports_range_export(&self) -> bool {
        true
    }

    fn export_into(&self, mut destination: KvExport<'_>) -> Result<()> {
        let loan = self.store.read().map_err(failure)?;
        let cache = loan.cache();
        let h = destination.history();
        self.check_export(cache, h).map_err(invalid_export)?;
        let table = &cache.page_table;
        let pages = table.get_sequence(self.sequence).ok_or_else(|| {
            failure(anyhow::anyhow!(
                "missing page table for {:?}, restore KV before export",
                self.sequence
            ))
        })?;
        // The compact destination stride can span part of either end page.
        // Never expose padding or a sibling's longer tail.
        let range = destination.rows();
        let mut start = range.start;
        while start < range.end {
            let index = start / table.page_size();
            let within = start % table.page_size();
            let page = pages
                .get(index)
                .and_then(|id| table.pages().get(id))
                .ok_or_else(|| {
                    failure(anyhow::anyhow!(
                        "missing KV page {index}, restore the complete history before export"
                    ))
                })?;
            let rows = (table.page_size() - within).min(range.end - start);
            for head in 0..h.heads {
                for (component, (field, width)) in destination
                    .head_mut(0, head)?
                    .into_iter()
                    .zip([h.key_width, h.value_width])
                    .enumerate()
                {
                    let Some(field) = field else { continue };
                    let stride = width * size_of::<f32>();
                    let offset = (start - range.start) * stride;
                    for (row, target) in field[offset..offset + rows * stride]
                        .chunks_exact_mut(stride)
                        .enumerate()
                    {
                        let source = page.head_token_f32(table.page_size(), component, head, within + row)
                            .ok_or_else(|| failure(anyhow::anyhow!("KV page {index} component {component} needs Host FP32 storage, materialize it before export")))?;
                        for (word, value) in target.chunks_exact_mut(size_of::<f32>()).zip(source) {
                            word.copy_from_slice(&value.to_le_bytes());
                        }
                    }
                }
            }
            start += rows;
        }
        Ok(())
    }

    fn check_projected_growth(&self, next: KvHistory) -> Result<()> {
        let loan = self.store.read().map_err(failure)?;
        // No new page is necessary if the result preserves this partial
        // tail and the same space remains free at publication.
        let spare = loan
            .cache()
            .row_tail_capacity(self.sequence)
            .map_err(failure)?;
        if next.length.saturating_sub(self.length) <= spare {
            return Ok(());
        }
        loan.cache().page_table.check_hot_page_budget().map_err(|error| failure(
            anyhow::Error::new(error).context(format!(
                "cannot retain projected KV growth from {} to {} rows, release a page or raise the pool budget",
                self.length, next.length
            ))
        ))
    }

    fn try_extend(&self, projection: ProjectedKv<'_>) -> Result<Option<Box<dyn StoredKv>>> {
        let size = self
            .store
            .read()
            .map_err(failure)?
            .cache()
            .page_table
            .page_size();
        let full = self.length - self.length % size;
        let Some((mut prefix, h, pair)) = projection.verified_prefix_or(self.length, full)? else {
            return Ok(None);
        };
        if prefix == 0 {
            return Ok(None);
        }
        let (Some(k), Some(v)) = (pair[0].try_as_slice_f32(), pair[1].try_as_slice_f32()) else {
            return Ok(None);
        };
        let mut loan = self.store.write().map_err(failure)?;
        let cache = loan.cache();
        check(cache, h).map_err(failure)?;
        // An occupied tail can be rebuilt directly from the result. Avoid
        // copying a whole page just to overwrite its new rows.
        if prefix > full && cache.row_tail_capacity(self.sequence).map_err(failure)? == 0 {
            if full == 0 {
                return Ok(None);
            }
            prefix = full;
        }
        cache
            .validate_attention_cut(self.sequence, prefix, 0, 0)
            .map_err(failure)?;
        let child = Candidate::fork(cache, self.sequence, prefix).map_err(failure)?;
        let seq = child.sequence();
        RowScratch::default()
            .append(child.cache, seq, h, [k, v], prefix)
            .map_err(failure)?;
        Ok(Some(Box::new(PagedHistory {
            store: self.store.clone(),
            sequence: child.commit(),
            length: h.length,
        })))
    }

    fn replace(&self, request: RowReplacement<'_>) -> Result<Box<dyn StoredKv>> {
        let mut loan = self.store.write().map_err(failure)?;
        let cache = loan.cache();
        let h = request.history();
        check(cache, h).map_err(failure)?;
        cache
            .validate_attention_cut(self.sequence, h.length, 0, 0)
            .map_err(failure)?;
        // The child shares every page until its first write. Dropping the
        // candidate rolls back earlier detachments if a later page is full.
        let child = Candidate::fork(cache, self.sequence, h.length).map_err(failure)?;
        let seq = child.sequence();
        let mut slots = request.slots(0).expect("validated single lane");
        let block = KvHistory {
            length: request.row_count(),
            ..h
        };
        RowScratch::default()
            .visit(block, request.updates(), 0, |row| {
                let slot = slots.next().expect("one slot per checked update");
                child.cache.write_token_kv(seq, slot, &[row])?;
                Ok(())
            })
            .map_err(failure)?;
        Ok(Box::new(PagedHistory {
            store: self.store.clone(),
            sequence: child.commit(),
            length: h.length,
        }))
    }

    fn append(&self, request: RowAppend<'_>) -> Result<Box<dyn StoredKv>> {
        let mut loan = self.store.write().map_err(failure)?;
        let (cache, bytes_read) = loan.for_invocation();
        let h = request.history();
        check(cache, h).map_err(failure)?;
        cache
            .validate_attention_cut(self.sequence, h.length, 0, 0)
            .map_err(failure)?;
        let child = Candidate::fork(cache, self.sequence, h.length).map_err(failure)?;
        let seq = child.sequence();
        let count = request.row_count();
        if count == 1 {
            let mut token = child.cache.begin_row_append(seq).map_err(failure)?;
            request.dispatch(&mut LayerWriter {
                token: &mut token,
                bytes_read,
            })?;
            token.finish().map_err(failure)?;
        } else {
            request.dispatch(&mut BlockWriter {
                layer: BorrowedLayer {
                    cache: &mut *child.cache,
                    sequence: seq,
                    bytes_read,
                },
                block: KvHistory { length: count, ..h },
            })?;
        }
        Ok(Box::new(PagedHistory {
            store: self.store.clone(),
            sequence: child.commit(),
            length: h.length + count,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_cpu::CpuExecutionProvider;
    use nxrt_kv::{KvDType, LayerTensorConfig};
    use nxrt_mobius::builder::{GraphBuilder, Limits};
    use nxrt_session::{
        ExecutionProviderOrder,
        state::{
            BoundInvocation, InvocationSession, KvOwner, SlotBinding, SlotRecovery, StateSlots,
        },
    };
    use std::sync::Arc;

    fn writer(slot: &str) -> anyhow::Result<(PagedKvStore, BoundInvocation)> {
        let mut g = GraphBuilder::new(Limits {
            max_nodes: 2,
            max_inline_bytes: 0,
        });
        let a = g.kv_state_input("history")?;
        let shape = vec![1.into(), 1.into(), g.symbol("rows")?, 2.into()];
        let k = g.input("k", DataType::Float32, shape.clone())?;
        let v = g.input("v", DataType::Float32, shape.clone())?;
        let q = g.input("q", DataType::Float32, shape)?;
        let next = a.append(&mut g.ops(), &k, &v)?;
        let y = next.attention(&mut g.ops(), &q, None)?;
        g.output("y", &y)?;
        g.kv_state_output("after", &next)?;
        let store = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
            2,
            KvDType::F32,
            vec![LayerTensorConfig::with_widths(1, 2, 2)],
            8,
        ))?;
        let owner = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
        let program = InvocationSession::new(
            g.finish()?,
            Arc::new(nxrt_loader::WeightStore::new()),
            ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::new()?)),
            &[("history", owner)],
        )?;
        assert!(program.row_provider().is_some());
        Ok((
            store,
            program.bind_slots(&[SlotBinding {
                slot,
                input: "history",
                successor: Some("after"),
            }])?,
        ))
    }

    fn evict_private_page(store: &PagedKvStore) -> anyhow::Result<()> {
        let mut loan = store.write()?;
        let cache = loan.cache();
        let seq = cache
            .page_table
            .sequences
            .keys()
            .copied()
            .find(|&s| cache.page_table.sequence_len(s) == Some(3))
            .unwrap();
        cache.apply_sliding_window(seq, 1)?;
        assert_eq!(cache.retained_range(seq)?, 2..3);
        Ok(())
    }

    #[test]
    fn row_loan_rechecks_the_whole_cut_before_copying() -> anyhow::Result<()> {
        let (pool, producer) = writer("history")?;
        let (other, consumer) = writer("history")?;
        let input = consumer.session().shared_state_input("history")?;
        let allocator = nxrt_session::HostTensorAllocator::standalone();
        let k = Tensor::from_f32(&[1, 1, 3, 2], &[1., 2., 3., 4., 5., 6.])?;
        let v = Tensor::from_f32(&[1, 1, 3, 2], &[6., 5., 4., 3., 2., 1.])?;
        let source = producer
            .session()
            .initial("history", [k.clone(), v.clone()])?;
        let plan = || {
            input
                .plan_migration(&source)
                .map(Option::unwrap)
                .map_err(anyhow::Error::from)
        };

        let pending = plan()?;
        assert_eq!(pending.kv_staging_bytes(), 0);
        let busy = pool.write()?;
        assert!(pending.stage(&allocator).is_err());
        assert_eq!(other.live_page_counts()?, (0, 0));
        drop(busy);

        let reader = other.read()?;
        assert!(plan()?.stage(&allocator).is_err());
        drop(reader);
        // A failed destination write must release the source read loan.
        drop(pool.write()?);
        let moved = plan()?.stage(&allocator)?;
        drop(producer);
        assert_eq!(pool.invocation_bytes_read(), 0);
        let pending = plan()?;
        evict_private_page(&pool)?;
        let err = pending.stage(&allocator).err().expect("incomplete source");
        assert!(err.to_string().contains("untrimmed"), "{err}");
        assert_eq!(other.live_page_counts()?, (2, 0));
        for (actual, expected) in moved.export()?.iter().zip([k, v]) {
            assert_eq!(actual.try_as_host_bytes()?, expected.try_as_host_bytes()?);
        }
        drop(moved);
        assert_eq!(other.live_page_counts()?, (0, 0));
        Ok(())
    }

    #[test]
    fn a_missing_page_invalidates_an_interior_chunk_cut() -> anyhow::Result<()> {
        let (store, mut program) = writer("history")?;
        let head = StateSlots::start(&[("history", program.session().empty("history")?)])?;
        let base = head.version()?;
        let x = Tensor::from_f32(&[1, 1, 3, 2], &[1., 2., 3., 4., 5., 6.])?;
        let feeds = [("k", &x), ("v", &x), ("q", &x)];
        let chunk = program.stage_append_chunk(head.reserve(&base)?, &feeds)?;
        evict_private_page(&store)?;
        let error = chunk.publish(2.try_into()?).err().unwrap();
        assert!(
            matches!(&error, SessionError::SlotRecoveryFailed { slot, step: 1, rows: 2, .. } if slot == "history"),
            "{error}"
        );
        assert_eq!(head.version()?, base);
        assert_eq!(store.live_page_counts()?, (0, 0));
        let cut = program
            .stage_append_chunk(head.reserve(&base)?, &feeds)?
            .publish(2.try_into()?)?;
        assert_eq!(
            cut.get().get("history")?.export()?[0].to_vec_f32(),
            [1., 2., 3., 4.]
        );
        Ok(())
    }

    #[test]
    fn evicted_prefix_aborts_the_entire_recovery_after_the_first_fork() -> anyhow::Result<()> {
        let (left, mut a) = writer("a")?;
        let (right, mut b) = writer("b")?;
        let head = StateSlots::start(&[
            ("a", a.session().empty("history")?),
            ("b", b.session().empty("history")?),
        ])?;
        let base = head.pin()?;
        let x = Tensor::from_f32(&[1, 1, 1, 2], &[2., 3.])?;
        let feeds = [("k", &x), ("v", &x), ("q", &x)];
        let mut attempt = a
            .stage(head.reserve(base.version())?, &feeds)?
            .retain(6.try_into()?)
            .limit_snapshots(0)?;
        for _ in 0..2 {
            attempt = attempt.advance(&mut b, &feeds)?.advance(&mut a, &feeds)?;
        }
        attempt = attempt.advance(&mut b, &feeds)?;
        let cut = 4.try_into()?;
        for slot in ["a", "b"] {
            assert_eq!(
                attempt.recovery(cut, slot)?,
                SlotRecovery::ExactPrefix { rows: 2 }
            );
        }

        // Inject a lost page after planning. Only the unpublished sequence
        // is damaged. Its cursor still covers the requested cut.
        evict_private_page(&right)?;
        let error = attempt
            .publish(cut)
            .err()
            .expect("missing rows must fail closed");
        assert!(
            matches!(&error, SessionError::SlotRecoveryFailed { slot, step: 4, rows: 2, .. } if slot == "b"),
            "{error}"
        );
        let error = anyhow::Error::new(error);
        assert!(
            error.chain().any(|e| matches!(
                e.downcast_ref::<nxrt_kv::KvError>(),
                Some(nxrt_kv::KvError::PositionEvicted { .. })
            )),
            "{error:#}"
        );
        assert_eq!(&head.version()?, base.version());
        assert_eq!(left.live_page_counts()?, (0, 0));
        assert_eq!(right.live_page_counts()?, (0, 0));
        let fresh = a.run(head.reserve(base.version())?, &feeds)?;
        assert_eq!(fresh.state.get().get("a")?.history()?.length, 1);
        assert_eq!(fresh.state.get().get("b")?.history()?.length, 0);
        Ok(())
    }
}

//! Paged KV cache implementation.

use crate::{
    Device, EvictionPolicy, KvCacheOps, KvError, KvKind, SequenceId,
    page_table::{
        KvQuantConfig, KvQuantPolicy, LayerTensorConfig, PageId, PageTable, PageTensorConfig,
    },
};

/// Borrowed per-layer K/V tensors for one token.
///
/// Each buffer has shape `[num_kv_heads, component_width]`.
pub struct LayerKv<'a> {
    pub key: &'a [f32],
    pub value: &'a [f32],
}

/// Materialized K/V tensors for one layer over a sequence.
///
/// Each contiguous buffer has shape `[num_kv_heads, sequence_len, component_width]`.
#[derive(Debug, Clone, PartialEq)]
pub struct MaterializedLayerKv {
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub geometry: LayerTensorConfig,
}

/// Materialized K/V tensors for all layers over a sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct MaterializedKv {
    /// Absolute position of the first *window* token in these tensors.
    ///
    /// With attention sinks (`sink_len > 0`) the buffer holds `sink_len`
    /// pinned tokens at absolute positions `[0, sink_len)` followed by the
    /// window tokens starting at `start_position`; the absolute positions are
    /// therefore discontinuous. Without sinks the buffer is contiguous from
    /// `start_position`.
    pub start_position: usize,
    /// Number of leading attention-sink tokens in the buffer (0 if contiguous).
    pub sink_len: usize,
    pub sequence_len: usize,
    /// Each layer retains its head count and both component widths.
    pub layers: Vec<MaterializedLayerKv>,
}

/// Paged KV cache manager.
#[derive(Clone)]
pub struct PagedKvCache {
    pub page_table: PageTable,
    next_seq_id: SequenceId,
}

/// A logical cut and its physical view. Ending at or inside the pinned
/// prefix discards the entire suffix, so the result is contiguous.
struct RetainedPrefix<'a> {
    pages: &'a [PageId],
    len: usize,
    sink: usize,
    start: usize,
}

impl LayerKv<'_> {
    fn check(
        &self,
        geom: LayerTensorConfig,
        index: usize,
        table: &PageTable,
    ) -> Result<(), KvError> {
        if self.key.len() != geom.f32_len_per_token(KvKind::Key)
            || self.value.len() != geom.f32_len_per_token(KvKind::Value)
        {
            return Err(KvError::InvalidTensorShape(
                "layer key/value length must be num_kv_heads times the corresponding component width",
            ));
        }
        let plan = table
            .quant_config()
            .ok_or(KvError::TensorStorageNotConfigured)?;
        plan.check_conversion(index, geom, self.key, self.value)
    }

    fn write(
        &self,
        page: &mut crate::Page,
        size: usize,
        offset: usize,
        index: usize,
        geom: LayerTensorConfig,
    ) -> Result<(), KvError> {
        for (component, data, width) in [
            (index * 2, self.key, geom.key_width),
            (index * 2 + 1, self.value, geom.value_width),
        ] {
            for (head, row) in data.chunks_exact(width).enumerate() {
                page.write_head_token(size, component, head, offset, row)?;
            }
        }
        Ok(())
    }
}

/// Exclusive reservation of one physical slot. A later layer can depend on
/// an earlier attention result. No sequence length changes until finish.
#[must_use = "finish the whole token or drop to discard the reservation"]
pub struct TokenAppend<'a> {
    cache: &'a mut PagedKvCache,
    seq: SequenceId,
    position: usize,
    index: usize,
    offset: usize,
    old: Option<PageId>,
    page: PageId,
    written: usize,
    finished: bool,
}

impl TokenAppend<'_> {
    pub fn position(&self) -> usize {
        self.position
    }

    pub fn written(&self) -> usize {
        self.written
    }

    pub fn next_geometry(&self) -> Option<LayerTensorConfig> {
        self.cache
            .page_table
            .layer_configs
            .get(self.written)
            .copied()
    }

    pub fn append_layer(&mut self, data: LayerKv<'_>) -> Result<(), KvError> {
        let geom = self.next_geometry().ok_or(KvError::InvalidTensorShape(
            "all layers already written, finish this token before appending another",
        ))?;
        data.check(geom, self.written, &self.cache.page_table)?;
        let table = &mut self.cache.page_table;
        let page = table
            .pages
            .get_mut(&self.page)
            .ok_or(KvError::PageNotFound(self.page))?;
        data.write(page, table.page_size, self.offset, self.written, geom)?;
        self.written += 1;
        Ok(())
    }

    /// Borrow only the last completed layer, including its tentative new row.
    pub fn head_token_row(
        &self,
        kind: KvKind,
        head: usize,
        position: usize,
    ) -> Result<Option<&[f32]>, KvError> {
        let layer = self
            .written
            .checked_sub(1)
            .ok_or(KvError::InvalidTensorShape(
                "append a layer before reading its KV rows",
            ))?;
        if position != self.position {
            return self
                .cache
                .head_token_row(self.seq, layer, kind, head, position);
        }
        let table = &self.cache.page_table;
        if head >= table.layer_configs[layer].num_kv_heads {
            return Err(KvError::InvalidTensorShape(
                "KV head outside the appended layer, check the head count",
            ));
        }
        let component = layer * 2 + usize::from(kind == KvKind::Value);
        let page = table
            .pages
            .get(&self.page)
            .ok_or(KvError::PageNotFound(self.page))?;
        Ok(page.head_token_f32(table.page_size, component, head, self.offset))
    }

    pub fn finish(mut self) -> Result<(), KvError> {
        let table = &mut self.cache.page_table;
        if self.written != table.layer_configs.len() {
            return Err(KvError::InvalidTensorShape(
                "incomplete token, append every declared KV layer before finishing",
            ));
        }
        let page = table
            .pages
            .get_mut(&self.page)
            .ok_or(KvError::PageNotFound(self.page))?;
        // Either the page is private (discard any copied suffix) or we
        // reserved exactly its first unused row under the write loan.
        page.filled = self.offset + 1;
        table.touch(self.page);
        table.set_sequence_len(self.seq, self.position + 1);
        self.finished = true;
        Ok(())
    }
}

impl Drop for TokenAppend<'_> {
    fn drop(&mut self) {
        if self.finished || self.old == Some(self.page) {
            // In-place writes were outside every committed length.
            return;
        }
        let table = &mut self.cache.page_table;
        if let Some(old) = self.old {
            // COW requires another live owner, protected by the cache loan.
            let retained = table.retain(old);
            debug_assert!(retained);
            table.replace_page(self.seq, self.index, old);
        } else if let Some(pages) = table.sequences.get_mut(&self.seq) {
            pages.pop();
        }
        table.free(self.page);
    }
}

impl PagedKvCache {
    pub fn new(page_size: usize, num_gpu_pages: usize) -> Self {
        Self {
            page_table: PageTable::new(page_size, num_gpu_pages),
            next_seq_id: 0,
        }
    }

    pub fn new_with_tensor_config(config: PageTensorConfig, num_gpu_pages: usize) -> Self {
        Self {
            page_table: PageTable::new_with_tensor_config(
                config.page_size,
                num_gpu_pages,
                Some(config),
            ),
            next_seq_id: 0,
        }
    }

    /// Create a tensor cache with a per-layer key/value precision policy.
    pub fn new_with_quant_config(
        config: PageTensorConfig,
        quant_config: KvQuantConfig,
        num_gpu_pages: usize,
    ) -> Result<Self, KvError> {
        Ok(Self {
            page_table: PageTable::new_with_quant_config(
                config.page_size,
                num_gpu_pages,
                config,
                quant_config,
            )?,
            next_seq_id: 0,
        })
    }

    /// Create a tensor cache with **heterogeneous** per-layer KV geometry.
    ///
    /// Each layer declares its head count and K/V widths. All layers
    /// share the token count per page and the storage precision.
    pub fn new_with_layer_tensor_configs(
        page_size: usize,
        dtype: crate::KvDType,
        layer_configs: Vec<LayerTensorConfig>,
        num_gpu_pages: usize,
    ) -> Self {
        Self {
            page_table: PageTable::new_with_layer_configs(
                page_size,
                num_gpu_pages,
                dtype,
                layer_configs,
            ),
            next_seq_id: 0,
        }
    }

    /// Heterogeneous per-layer geometry whose storage is granted by a memory
    /// governor.
    ///
    /// The pool is planned, leased, and only then allocated, so it can never
    /// occupy more than it was granted. A tier with insufficient room refuses
    /// rather than returning a smaller pool: a pool that quietly came back
    /// short would fail later, mid-generation, when mirroring ran dry and pages
    /// claimed KV that was never written.
    pub fn new_leased(
        page_size: usize,
        quant_config: KvQuantConfig,
        layer_configs: Vec<LayerTensorConfig>,
        num_gpu_pages: usize,
        governor: &dyn nxrt_memory_governor::MemoryGovernor,
        tier: nxrt_memory_api::Tier,
        holder: nxrt_memory_governor::HolderId,
    ) -> Result<Self, KvError> {
        Ok(Self {
            page_table: PageTable::new_leased(
                page_size,
                num_gpu_pages,
                quant_config,
                layer_configs,
                governor,
                tier,
                holder,
            )?,
            next_seq_id: 0,
        })
    }

    /// Heterogeneous per-layer geometry with an explicit KV precision policy.
    pub fn new_with_layer_quant_config(
        page_size: usize,
        layer_configs: Vec<LayerTensorConfig>,
        quant_config: KvQuantConfig,
        num_gpu_pages: usize,
    ) -> Result<Self, KvError> {
        Ok(Self {
            page_table: PageTable::new_with_layer_quant_config(
                page_size,
                num_gpu_pages,
                layer_configs,
                quant_config,
            )?,
            next_seq_id: 0,
        })
    }

    /// Apply deployment policy to a uniform source. For distinct source
    /// encodings use [KvQuantConfig::with_policy] and [Self::new_with_quant_config].
    pub fn new_with_quant_policy(
        config: PageTensorConfig,
        policy: &KvQuantPolicy,
        num_gpu_pages: usize,
    ) -> Result<Self, KvError> {
        let quant_config =
            KvQuantConfig::homogeneous(config.dtype, config.num_layers).with_policy(policy)?;
        Self::new_with_quant_config(config, quant_config, num_gpu_pages)
    }

    /// Create a new sequence, returns its ID.
    /// Bytes this pool holds a governor grant for, or `None` if it was built
    /// without one.
    ///
    /// The pool leases its whole capacity at construction, so this is a
    /// constant for the life of the cache rather than a running total. It is
    /// what admission must add back when it asks the ledger how much room is
    /// left for KV: the pool's own grant is not competition for the sequences
    /// that will be served out of it.
    pub fn pool_lease_bytes(&self) -> Option<u64> {
        self.page_table.leased_bytes()
    }

    pub fn create_sequence(&mut self) -> SequenceId {
        let id = self.next_seq_id;
        self.next_seq_id += 1;
        self.page_table.create_sequence(id);
        id
    }

    /// Emit the token-major PagedAttention index tensors for `requests`.
    ///
    /// A read-only view over this cache's page authority; it never allocates,
    /// frees, or mutates pages. See [`crate::PagedIndexPlan::build`] for the
    /// exact contract and typed rejections. The caller must have appended the
    /// query tokens (allocating their pages) before emitting their slots.
    pub fn emit_paged_index_plan(
        &self,
        requests: &[crate::PagedRequest],
    ) -> Result<crate::PagedIndexPlan, KvError> {
        crate::PagedIndexPlan::build(&self.page_table, requests)
    }

    /// Reserve once for a sequential stack of dependent layers. A dropped
    /// reservation releases any new page and restores a shared tail.
    pub fn begin_token(&mut self, seq: SequenceId) -> Result<TokenAppend<'_>, KvError> {
        self.reserve_token(seq, false)
    }

    /// Rows a fork at the current length can append to the existing tail
    /// using [Self::begin_row_append]. Advisory only. Recheck under the
    /// write loan because another branch may have advanced or retired.
    pub fn row_tail_capacity(&self, seq: SequenceId) -> Result<usize, KvError> {
        let prefix = self.prefix_pages(seq, self.len(seq)?)?;
        let size = self.page_table.page_size;
        let offset = prefix.len % size;
        if offset == 0 {
            return Ok(0);
        }
        let id = prefix.pages[prefix.len / size];
        let page = self
            .page_table
            .pages
            .get(&id)
            .ok_or(KvError::PageNotFound(id))?;
        Ok(if Self::can_write_in_place(page, Some(offset)) {
            size - offset
        } else {
            0
        })
    }

    fn can_write_in_place(page: &crate::page_table::Page, append_offset: Option<usize>) -> bool {
        page.ref_count == 1 || append_offset == Some(page.filled)
    }

    /// Append for an owner whose readers observe only logical sequence rows.
    /// The first writer may fill unused space beyond every shared prefix.
    /// Every reader must respect its own length, including after a dropped
    /// reservation. All branches must initialize every layer before
    /// publishing a row. Keep the entire pool on [Self::begin_token] if
    /// consumers use physical snapshots, whole-page replicas, count-only
    /// advances or page identity as a cache key for unused rows.
    pub fn begin_row_append(&mut self, seq: SequenceId) -> Result<TokenAppend<'_>, KvError> {
        self.reserve_token(seq, true)
    }

    fn reserve_token(
        &mut self,
        seq: SequenceId,
        share_tail: bool,
    ) -> Result<TokenAppend<'_>, KvError> {
        if self.page_table.layer_configs.is_empty() {
            return Err(KvError::TensorStorageNotConfigured);
        }
        let position = self.len(seq)?;
        if position == usize::MAX || self.page_table.page_size == 0 {
            return Err(KvError::InvalidTensorShape(
                "token append requires a positive page size and room for one more position",
            ));
        }
        let retained = self.buffer_index(seq, position)?;
        let index = retained / self.page_table.page_size;
        let offset = retained % self.page_table.page_size;
        let old = self
            .page_table
            .get_sequence(seq)
            .and_then(|pages| pages.get(index))
            .copied();
        // The exclusive cache borrow lasts through finish. A sibling that
        // has already advanced makes filled larger than this offset, even
        // after a shorter fork or rewind. A new page still needs admission.
        let page = self.ensure_page_for_write(seq, index, share_tail.then_some(offset))?;
        let token = TokenAppend {
            cache: self,
            seq,
            position,
            index,
            offset,
            old,
            page,
            written: 0,
            finished: false,
        };
        token.cache.page_table.promote_to_hot(page)?;
        Ok(token)
    }

    /// Append one token of per-layer K/V tensors at the sequence tail.
    pub fn append_token_kv(
        &mut self,
        seq: SequenceId,
        layers: &[LayerKv<'_>],
    ) -> Result<usize, KvError> {
        let position = self.len(seq)?;
        self.write_token_kv(seq, position, layers)?;
        Ok(position)
    }

    /// Write one token of per-layer K/V tensors at `position`.
    ///
    /// `position` may be exactly the current sequence length (append) or may
    /// rewrite an existing token. Rewriting a shared page performs page-level
    /// Copy-on-Write before mutation.
    pub fn write_token_kv(
        &mut self,
        seq: SequenceId,
        position: usize,
        layers: &[LayerKv<'_>],
    ) -> Result<(), KvError> {
        if self.page_table.layer_configs.is_empty() {
            return Err(KvError::TensorStorageNotConfigured);
        }
        let page_size = self.page_table.page_size;
        self.validate_layers(layers)?;

        let len = self.len(seq)?;
        let start = self.retained_start(seq)?;
        let sink = self.sink_len(seq)?;
        if position >= sink && position < start {
            return Err(KvError::PositionEvicted {
                position,
                retained_start: start,
            });
        }
        if position > len {
            return Err(KvError::InvalidPosition {
                position,
                length: len,
            });
        }

        let retained_position = self.buffer_index(seq, position)?;
        let page_index = retained_position / self.page_table.page_size;
        let token_offset = retained_position % self.page_table.page_size;
        let page_id = self.ensure_page_for_write(seq, page_index, None)?;
        self.page_table.promote_to_hot(page_id)?;

        {
            let page = self
                .page_table
                .pages
                .get_mut(&page_id)
                .ok_or(KvError::PageNotFound(page_id))?;
            for (layer_idx, layer) in layers.iter().enumerate() {
                layer.write(
                    page,
                    page_size,
                    token_offset,
                    layer_idx,
                    self.page_table.layer_configs[layer_idx],
                )?;
            }
            page.filled = page.filled.max(token_offset + 1);
        }
        self.page_table.touch(page_id);

        if position == len {
            self.page_table.set_sequence_len(seq, len + 1);
        }
        Ok(())
    }

    /// Materialize a sequence's paged K/V data into contiguous per-layer buffers.
    pub fn materialize_sequence(&self, seq: SequenceId) -> Result<MaterializedKv, KvError> {
        self.materialize_sequence_to(seq, self.len(seq)?)
    }

    /// Materialize a sequence's paged K/V as it would look after rewinding to
    /// `end`, without touching the sequence.
    ///
    /// Exists so a caller wanting "rewind, then read" does not have to mutate
    /// first and hope the read succeeds. The alternative was cloning the entire
    /// page pool to rewind a copy, which duplicates every page's storage —
    /// transiently doubling KV memory to answer a question about one sequence.
    ///
    /// A cut through the pinned prefix yields a contiguous prefix. A cut
    /// strictly inside the missing interval requires recovering history first.
    pub fn materialize_sequence_to(
        &self,
        seq: SequenceId,
        end: usize,
    ) -> Result<MaterializedKv, KvError> {
        if self.page_table.layer_configs.is_empty() {
            return Err(KvError::TensorStorageNotConfigured);
        }
        let layer_configs = &self.page_table.layer_configs;
        let page_size = self.page_table.page_size;
        let RetainedPrefix {
            pages,
            len,
            sink,
            start,
        } = self.prefix_pages(seq, end)?;
        let mut layers = layer_configs
            .iter()
            .map(|&geometry| MaterializedLayerKv {
                key: vec![0.0; len * geometry.f32_len_per_token(KvKind::Key)],
                value: vec![0.0; len * geometry.f32_len_per_token(KvKind::Value)],
                geometry,
            })
            .collect::<Vec<_>>();

        for token_pos in 0..len {
            let page_index = token_pos / page_size;
            let token_offset = token_pos % page_size;
            let page_id = pages[page_index];
            let page = self
                .page_table
                .pages
                .get(&page_id)
                .ok_or(KvError::PageNotFound(page_id))?;
            for (layer_idx, layer_out) in layers.iter_mut().enumerate() {
                let geom = layer_out.geometry;
                for (component, data, width) in [
                    (layer_idx * 2, &mut layer_out.key, geom.key_width),
                    (layer_idx * 2 + 1, &mut layer_out.value, geom.value_width),
                ] {
                    for head in 0..geom.num_kv_heads {
                        let start = (head * len + token_pos) * width;
                        for (dim, dst) in data[start..start + width].iter_mut().enumerate() {
                            *dst =
                                page.value_at_slot(page_size, component, head, token_offset, dim)?;
                        }
                    }
                }
            }
        }

        // Per-layer geometry lives on each `MaterializedLayerKv`; the
        // materialized cache no longer carries a uniform num_kv_heads/head_dim.
        Ok(MaterializedKv {
            start_position: start,
            sink_len: sink,
            sequence_len: len,
            layers,
        })
    }

    /// Promote the sequence's pages to HOT, then materialize K/V data.
    pub fn materialize_sequence_promoting(
        &mut self,
        seq: SequenceId,
    ) -> Result<MaterializedKv, KvError> {
        // The retained sequence includes sink pages before any evicted gap.
        self.restore_sequence(seq)?;
        self.materialize_sequence(seq)
    }

    /// Absolute range of the recent window, excluding separate sink pages.
    pub fn retained_range(&self, seq: SequenceId) -> Result<std::ops::Range<usize>, KvError> {
        Ok(self.retained_start(seq)?..self.len(seq)?)
    }

    /// Recent window length. Use [Self::retained_buffer_len] to include sinks.
    pub fn retained_len(&self, seq: SequenceId) -> Result<usize, KvError> {
        let range = self.retained_range(seq)?;
        Ok(range.end - range.start)
    }

    /// Release complete leading pages older than the sliding window,
    /// including any previous sink pages. A wider window cannot restore
    /// rows that have already been evicted.
    ///
    /// The logical sequence length remains absolute, while the retained start
    /// advances by page-sized increments. At most `window_size + page_size - 1`
    /// tokens remain because a partially overlapping page is preserved.
    pub fn apply_sliding_window(
        &mut self,
        seq: SequenceId,
        window_size: usize,
    ) -> Result<usize, KvError> {
        self.apply_sliding_window_with_sinks(seq, window_size, 0)
    }

    /// Sink-aware sliding window: retain a pinned prefix of attention-sink
    /// tokens *and* the most recent `window_size` tokens, evicting the pages in
    /// between (StreamingLLM).
    ///
    /// Sink retention is page-granular: the first `ceil(sink_tokens/page_size)`
    /// pages stay pinned while this policy applies. The retained set is the disjoint
    /// union `[0, sink_len) ∪ [window_start, len)`, stored contiguously as
    /// `[sink pages | window pages]`. With `sink_tokens == 0` this is exactly
    /// [Self::apply_sliding_window]. Returns the number of page references
    /// released. Other branches can still retain those pages.
    ///
    /// Changing either extent requires the requested rows to remain live.
    /// Recover a covering checkpoint before widening across an evicted gap.
    ///
    /// The absolute positions of the two runs are discontinuous; RoPE models
    /// remain correct because each token's positional embedding derives from its
    /// absolute position, not its buffer index. Feeding these
    /// discontinuous positions into a contiguous ORT past/present graph requires
    /// explicit `position_ids` support and is out of scope here — see the crate
    /// docs for the runtime boundary.
    pub fn apply_sliding_window_with_sinks(
        &mut self,
        seq: SequenceId,
        window_size: usize,
        sink_tokens: usize,
    ) -> Result<usize, KvError> {
        if window_size == 0 {
            return Err(KvError::InvalidWindowSize);
        }
        let size = self.page_table.page_size;
        let end = self.len(seq)?;
        let gap = self.evicted_gap(seq, end)?;
        let keep_from = end.saturating_sub(window_size);
        Self::check_row_coverage(&gap, end, sink_tokens.min(end), keep_from)?;

        // Work in absolute page coordinates. The omitted interval can only
        // grow. Removing the old hole maps both newly evicted runs to one
        // contiguous range in the compact table, even when dropping sinks.
        let first = sink_tokens.div_ceil(size);
        let last = keep_from / size;
        if first >= last {
            return Ok(0);
        }
        let old_gap = gap.len() / size;
        let stop = last - old_gap;
        if first == stop {
            return Ok(0);
        }
        let pages = self
            .page_table
            .sequences
            .get_mut(&seq)
            .ok_or(KvError::SequenceNotFound(seq))?;
        if pages.len() < end.div_ceil(size) - old_gap {
            return Err(KvError::InvalidTensorShape(
                "incomplete KV window, restore all retained pages before changing the policy",
            ));
        }

        // Drain in place without allocating an ID list or decoding any rows.
        let mut ids = std::mem::take(pages);
        for id in ids.drain(first..stop) {
            self.page_table.free(id);
        }
        self.page_table.sequences.insert(seq, ids);
        self.page_table.set_sequence_sink_len(seq, first * size);
        self.page_table.set_sequence_start(seq, last * size);
        Ok(stop - first)
    }

    /// Evict pages to free memory. Returns number of pages freed.
    pub fn evict(&mut self, _policy: EvictionPolicy, _target: usize) -> usize {
        match _policy {
            EvictionPolicy::Lru | EvictionPolicy::Priority | EvictionPolicy::LayerAware => {
                let mut evicted = 0;
                for _ in 0.._target {
                    if self.page_table.evict_lru_hot(None).is_ok() {
                        evicted += 1;
                    } else {
                        break;
                    }
                }
                evicted
            }
        }
    }

    /// Promote an entire retained range or leave all prior residencies intact.
    /// Returns the number of distinct pages moved. An oversized range fails
    /// before eviction. Request a smaller range to page through a long history.
    pub fn prefetch(
        &mut self,
        seq: SequenceId,
        start: usize,
        end: usize,
    ) -> Result<usize, KvError> {
        if start > end {
            return Err(KvError::InvalidPosition {
                position: end,
                length: self.len(seq)?,
            });
        }
        // This single run can be in the pinned prefix or the suffix, but
        // cannot cross the gap between them.
        self.validate_attention_cut(seq, end, 0, start)?;
        if start == end {
            return Ok(0);
        }
        let page_size = self.page_table.page_size;
        if page_size == 0 {
            return Err(KvError::InvalidTensorShape("KV page size must be positive"));
        }
        let first_page = self.buffer_index(seq, start)? / page_size;
        let last_page = self.buffer_index(seq, end - 1)? / page_size;
        let pages = self.page_table.get_sequence(seq)
            .ok_or(KvError::SequenceNotFound(seq))?
            .get(first_page..=last_page)
            .ok_or(KvError::InvalidTensorShape(
                "KV prefetch range lacks backing pages, restore the retained history before retrying",
            ))?
            .to_vec();
        self.page_table.restore_pages_to_hot(pages)
    }

    /// Preempt `seq`: evict all pages it exclusively owns from the hot tier to
    /// the cold CPU tier, releasing hot residency without dropping any KV.
    ///
    /// This is the engine-side execution of a scheduler
    /// `ScheduleDecision::preempt` entry. All cold-tier copies are staged
    /// before publication, so [`restore_sequence`](Self::restore_sequence)
    /// brings back byte-identical KV and a preempted-then-restored sequence
    /// decodes the same tokens as if it had never been preempted. Both stores
    /// are host-backed: "hot" and "cold" are declared residencies, not devices,
    /// and they stay that way -- #721 stage 3 is superseded, so no in-crate CUDA
    /// store is coming to make the hot tier device-resident. Returns pages
    /// demoted.
    pub fn preempt_sequence(&mut self, seq: SequenceId) -> Result<usize, KvError> {
        // Validate the sequence exists so a bogus id surfaces as an error
        // rather than a silent no-op.
        self.len(seq)?;
        self.page_table.evict_sequence_to_cold(seq)
    }

    /// Restore `seq`: promote every page backing its retained range back to the
    /// hot tier so decoding can resume. Inverse of
    /// [`preempt_sequence`](Self::preempt_sequence) and the engine-side
    /// execution of a scheduler `ScheduleDecision::swap_in` entry. Returns the
    /// number of pages promoted.
    pub fn restore_sequence(&mut self, seq: SequenceId) -> Result<usize, KvError> {
        self.prefix_pages(seq, self.len(seq)?)?;
        self.page_table.restore_sequence_to_hot(seq)
    }

    /// Number of pages backing `seq` currently resident on the hot tier.
    pub fn sequence_hot_pages(&self, seq: SequenceId) -> usize {
        self.page_table.sequence_hot_pages(seq)
    }

    fn validate_layers(&self, layers: &[LayerKv<'_>]) -> Result<(), KvError> {
        let layer_configs = &self.page_table.layer_configs;
        if layers.len() != layer_configs.len() {
            return Err(KvError::InvalidTensorShape("wrong number of layers"));
        }
        for (index, (layer, geom)) in layers.iter().zip(layer_configs).enumerate() {
            layer.check(*geom, index, &self.page_table)?;
        }
        Ok(())
    }

    fn ensure_page_for_write(
        &mut self,
        seq: SequenceId,
        page_index: usize,
        append_offset: Option<usize>,
    ) -> Result<PageId, KvError> {
        let current_pages = self
            .page_table
            .get_sequence(seq)
            .ok_or(KvError::SequenceNotFound(seq))?;

        if let Some(&page_id) = current_pages.get(page_index) {
            let page = self
                .page_table
                .pages
                .get(&page_id)
                .ok_or(KvError::PageNotFound(page_id))?;
            if Self::can_write_in_place(page, append_offset) {
                self.page_table.promote_to_hot(page_id)?;
                return Ok(page_id);
            }

            let new_page_id = self.page_table.copy_for_write(page_id, Device::Gpu(0))?;
            self.page_table.replace_page(seq, page_index, new_page_id);
            self.page_table.free(page_id);
            return Ok(new_page_id);
        }

        if page_index != current_pages.len() {
            return Err(KvError::InvalidPosition {
                position: page_index * self.page_table.page_size,
                length: current_pages.len() * self.page_table.page_size,
            });
        }

        let page_id =
            self.page_table
                .allocate(Device::Gpu(0))
                .ok_or_else(|| KvError::OutOfMemory {
                    needed: 1,
                    available: self.page_table.free_count(Device::Gpu(0)),
                })?;
        self.page_table.push_page(seq, page_id);
        Ok(page_id)
    }

    fn retained_start(&self, seq: SequenceId) -> Result<usize, KvError> {
        self.page_table
            .sequence_start(seq)
            .ok_or(KvError::SequenceNotFound(seq))
    }

    /// Number of pinned leading attention-sink tokens for `seq` (0 if none).
    fn sink_len(&self, seq: SequenceId) -> Result<usize, KvError> {
        self.page_table
            .sequence_sink_len(seq)
            .ok_or(KvError::SequenceNotFound(seq))
    }

    /// Map an absolute token position (in the retained set) to its index in the
    /// contiguous `[sink pages | window pages]` buffer.
    ///
    /// Positions inside the pinned sink prefix map to themselves; positions in
    /// the window run are shifted so the window follows the sinks. Callers must
    /// ensure `position` is not in the evicted gap `[sink_len, window_start)`.
    fn buffer_index(&self, seq: SequenceId, position: usize) -> Result<usize, KvError> {
        let sink = self.sink_len(seq)?;
        let window_start = self.retained_start(seq)?;
        if position < sink {
            Ok(position)
        } else {
            Ok(sink + (position - window_start))
        }
    }

    /// Number of tokens physically stored in `seq`'s contiguous page buffer:
    /// `sink_len + (len - window_start)`. This is the length of the tensors
    /// returned by [`materialize_sequence`](Self::materialize_sequence).
    pub fn retained_buffer_len(&self, seq: SequenceId) -> Result<usize, KvError> {
        let sink = self.sink_len(seq)?;
        let window_start = self.retained_start(seq)?;
        Ok(sink + (self.len(seq)? - window_start))
    }

    /// Validate the two absolute row runs required at a candidate attention cut.
    /// This proves coverage, not that any other participant can rewind there.
    pub fn validate_attention_cut(
        &self,
        seq: SequenceId,
        cut: usize,
        required_sinks: usize,
        required_window_start: usize,
    ) -> Result<(), KvError> {
        let len = self.len(seq)?;
        if cut > len || required_sinks > cut || required_window_start > cut {
            return Err(KvError::InvalidPosition {
                position: cut.max(required_sinks).max(required_window_start),
                length: len,
            });
        }
        let gap = self.evicted_gap(seq, len)?;
        Self::check_row_coverage(&gap, cut, required_sinks, required_window_start)
    }

    fn evicted_gap(&self, seq: SequenceId, len: usize) -> Result<std::ops::Range<usize>, KvError> {
        let size = self.page_table.page_size;
        if size == 0 {
            return Err(KvError::InvalidTensorShape("KV page size must be positive"));
        }
        let sink = self.sink_len(seq)?;
        let start = self.retained_start(seq)?;
        if sink > start || start > len || !start.is_multiple_of(size) || !sink.is_multiple_of(size)
        {
            return Err(KvError::InvalidTensorShape(
                "KV sink and window boundaries must be ordered, page-aligned and within the sequence",
            ));
        }
        Ok(sink..start)
    }

    fn check_row_coverage(
        gap: &std::ops::Range<usize>,
        cut: usize,
        required_sinks: usize,
        required_window_start: usize,
    ) -> Result<(), KvError> {
        // The middle gap is the only unavailable run below the live cursor.
        // Both required intervals must avoid it, including a rollback window
        // that starts before the gap even if its end is still retained.
        for (start, end) in [(0, required_sinks), (required_window_start, cut)] {
            let first_missing = start.max(gap.start);
            if first_missing < end.min(gap.end) {
                return Err(KvError::PositionEvicted {
                    position: first_missing,
                    retained_start: gap.end,
                });
            }
        }
        Ok(())
    }

    /// Borrow one layer's contiguous f32 K/V row for a single head at absolute
    /// token `position`, reading it **in place** from the owning page.
    ///
    /// This is the runtime-managed (paged) attention read primitive: instead of
    /// materializing the whole sequence into a fresh `present` buffer every
    /// decode step, an attention kernel calls this per attended token to borrow
    /// the persistent page row directly (`num_kv_heads * head_dim` values are
    /// stored as `[head, head_dim]`, so one head's row is `head_dim` contiguous
    /// f32). Returns `None` for a quantized layer component (no contiguous f32
    /// row exists); the caller must then dequantize via
    /// [`materialize_sequence`](Self::materialize_sequence).
    ///
    /// `position` must be a retained, filled token (`retained_start(seq) <=
    /// position < len(seq)`, or a pinned sink); an evicted or out-of-range
    /// position is an error.
    pub fn head_token_row(
        &self,
        seq: SequenceId,
        layer_idx: usize,
        kind: crate::KvKind,
        head: usize,
        position: usize,
    ) -> Result<Option<&[f32]>, KvError> {
        self.resolve_head_row(seq, layer_idx, kind, head, position, None)
    }

    /// Borrow FP32 rows in place. Decode any other representation into the
    /// caller's single reusable head row and return None.
    pub fn read_head_row(
        &self,
        seq: SequenceId,
        layer_idx: usize,
        kind: crate::KvKind,
        head: usize,
        position: usize,
        scratch: &mut [f32],
    ) -> Result<Option<&[f32]>, KvError> {
        self.resolve_head_row(seq, layer_idx, kind, head, position, Some(scratch))
    }

    fn resolve_head_row(
        &self,
        seq: SequenceId,
        layer_idx: usize,
        kind: crate::KvKind,
        head: usize,
        position: usize,
        scratch: Option<&mut [f32]>,
    ) -> Result<Option<&[f32]>, KvError> {
        if self.page_table.layer_configs.is_empty() {
            return Err(KvError::TensorStorageNotConfigured);
        }
        let len = self.len(seq)?;
        if position >= len {
            return Err(KvError::InvalidPosition {
                position,
                length: len,
            });
        }
        let start = self.retained_start(seq)?;
        let sink = self.sink_len(seq)?;
        if position >= sink && position < start {
            return Err(KvError::PositionEvicted {
                position,
                retained_start: start,
            });
        }
        let geom = *self
            .page_table
            .layer_configs
            .get(layer_idx)
            .ok_or(KvError::SequenceNotFound(seq))?;
        let page_size = self.page_table.page_size;
        let buffer_index = self.buffer_index(seq, position)?;
        let page_index = buffer_index / page_size;
        let token_offset = buffer_index % page_size;
        let pages = self
            .page_table
            .get_sequence(seq)
            .ok_or(KvError::SequenceNotFound(seq))?;
        let page_id = *pages.get(page_index).ok_or(KvError::InvalidPosition {
            position,
            length: len,
        })?;
        let page = self
            .page_table
            .pages
            .get(&page_id)
            .ok_or(KvError::PageNotFound(page_id))?;
        let component = layer_idx * 2 + if kind == crate::KvKind::Key { 0 } else { 1 };
        if head >= geom.num_kv_heads
            || scratch
                .as_ref()
                .is_some_and(|v| v.len() != geom.width(kind))
        {
            return Err(KvError::InvalidTensorShape(
                "KV head or scratch width mismatch",
            ));
        }
        let row = page.head_token_f32(page_size, component, head, token_offset);
        if row.is_none()
            && let Some(dst) = scratch
        {
            for (dim, value) in dst.iter_mut().enumerate() {
                *value = page.value_at_slot(page_size, component, head, token_offset, dim)?;
            }
        }
        Ok(row)
    }

    /// Validate that `seq` can rewind to `position` without mutating page state.
    pub fn validate_rewind_to(&self, seq: SequenceId, position: usize) -> Result<(), KvError> {
        self.prefix_pages(seq, position).map(|_| ())
    }

    /// Validate a fork against the same physical cut as a rewind.
    pub fn validate_fork(&self, source: SequenceId, position: usize) -> Result<(), KvError> {
        self.prefix_pages(source, position).map(|_| ())
    }

    fn prefix_pages(
        &self,
        seq: SequenceId,
        position: usize,
    ) -> Result<RetainedPrefix<'_>, KvError> {
        let length = self.len(seq)?;
        if position > length {
            return Err(KvError::InvalidPosition { position, length });
        }
        let page_size = self.page_table.page_size;
        let gap = self.evicted_gap(seq, length)?;
        let (sink, start) = (gap.start, gap.end);
        let (sink, start) = if position <= sink {
            (0, 0)
        } else if position < start {
            return Err(KvError::PositionEvicted {
                position,
                retained_start: start,
            });
        } else {
            (sink, start)
        };
        let len = sink + (position - start);
        let pages = self.page_table.get_sequence(seq)
            .ok_or(KvError::SequenceNotFound(seq))?
            .get(..len.div_ceil(page_size))
            .ok_or(KvError::InvalidTensorShape(
                "KV page list is too short for this cut, restore the complete prefix before retrying",
            ))?;
        Ok(RetainedPrefix {
            pages,
            len,
            sink,
            start,
        })
    }
}

impl KvCacheOps for PagedKvCache {
    fn rewind_to(&mut self, seq: SequenceId, position: usize) -> Result<(), KvError> {
        let RetainedPrefix {
            pages,
            len: retained_position,
            sink,
            start,
        } = self.prefix_pages(seq, position)?;
        let pages_needed = pages.len();
        let page_size = self.page_table.page_size;

        let pages = self
            .page_table
            .sequences
            .get_mut(&seq)
            .ok_or(KvError::SequenceNotFound(seq))?;
        // Only copy the discarded IDs. A short rewind can retain thousands
        // of shared pages and often stays within the current tail.
        let removed = pages.split_off(pages_needed);
        for page_id in removed {
            self.page_table.free(page_id);
        }
        if retained_position > 0 {
            let last_offset = (retained_position - 1) % page_size + 1;
            if let Some(&last_page_id) = self.page_table.sequences.get(&seq).and_then(|p| p.last())
                && let Some(page) = self.page_table.pages.get_mut(&last_page_id)
                // A shorter logical view cannot invalidate initialized rows
                // that a sibling may still export to a device replica.
                && page.ref_count == 1
            {
                page.filled = last_offset;
            }
        }
        self.page_table.set_sequence_len(seq, position);

        self.page_table.set_sequence_sink_len(seq, sink);
        self.page_table.set_sequence_start(seq, start);
        Ok(())
    }

    fn fork(&mut self, source: SequenceId, position: usize) -> Result<SequenceId, KvError> {
        let RetainedPrefix {
            pages: prefix,
            len: retained,
            sink,
            start: retained_start,
        } = self.prefix_pages(source, position)?;
        let page_size = self.page_table.page_size;
        // Move the ID vector into the child. Leave room for the next slot at
        // a full page boundary so the first append need not copy it again.
        let mut child_pages = Vec::with_capacity(
            prefix.len() + usize::from(retained != 0 && retained.is_multiple_of(page_size)),
        );
        child_pages.extend_from_slice(prefix);

        // Publish a branch only after it owns every page of the cut.
        for (index, &page) in child_pages.iter().enumerate() {
            if !self.page_table.retain(page) {
                for &previous in &child_pages[..index] {
                    self.page_table.free(previous);
                }
                return Err(KvError::PageRetainFailed { seq: source, page });
            }
        }
        // A discarded longer branch can leave a stale high-water mark.
        // Once the pending fork and its source are the only references at
        // the same cut, the unused suffix is available for a fresh attempt.
        let tail = retained % page_size;
        if tail != 0
            && self.page_table.sequence_len(source) == Some(position)
            && let Some(page) = child_pages
                .last()
                .and_then(|id| self.page_table.pages.get_mut(id))
            && page.ref_count == 2
            && page.filled > tail
        {
            page.filled = tail;
        }
        let new_seq = self.create_sequence();
        self.page_table.set_sequence_start(new_seq, retained_start);
        self.page_table.set_sequence_sink_len(new_seq, sink);
        self.page_table.sequences.insert(new_seq, child_pages);
        self.page_table.set_sequence_len(new_seq, position);

        Ok(new_seq)
    }

    fn append(&mut self, seq: SequenceId, num_tokens: usize) -> Result<(), KvError> {
        let length = self.len(seq)?;
        if num_tokens != 0
            && self
                .page_table
                .quant_config()
                .is_some_and(KvQuantConfig::has_bounds)
        {
            return Err(KvError::InvalidTensorShape(
                "count-only append cannot check KV error bounds, use append_token_kv or begin_token",
            ));
        }
        let page_size = self.page_table.page_size;
        for position in length..length + num_tokens {
            let retained_position = self.buffer_index(seq, position)?;
            let page_index = retained_position / page_size;
            let token_offset = retained_position % page_size;
            let page_id = self.ensure_page_for_write(seq, page_index, None)?;
            self.page_table.promote_to_hot(page_id)?;
            if let Some(page) = self.page_table.pages.get_mut(&page_id) {
                page.filled = page.filled.max(token_offset + 1);
            }
        }
        self.page_table.set_sequence_len(seq, length + num_tokens);
        Ok(())
    }

    fn len(&self, seq: SequenceId) -> Result<usize, KvError> {
        self.page_table
            .sequence_len(seq)
            .ok_or(KvError::SequenceNotFound(seq))
    }

    fn sequence_bytes(&self, seq: SequenceId) -> Result<u64, KvError> {
        let pages = self
            .page_table
            .get_sequence(seq)
            .ok_or(KvError::SequenceNotFound(seq))?;
        Ok((pages.len() as u64).saturating_mul(self.page_table.bytes_per_page()))
    }

    fn resident_bytes(&self) -> u64 {
        self.page_table.resident_bytes()
    }

    fn leased_bytes(&self) -> Option<u64> {
        self.page_table.leased_bytes()
    }

    fn view(&self) -> crate::KvViewKind {
        // Pages are scattered host buffers today. Virtual contiguity, which
        // would let a backend that needs one flat range read them without a
        // copy, is not built yet -- so claiming it here would be a promise the
        // store cannot keep.
        crate::KvViewKind::Paged
    }

    fn remove(&mut self, seq: SequenceId) -> Result<(), KvError> {
        let pages = self.page_table.remove_sequence(seq);
        for page_id in pages {
            self.page_table.free(page_id);
        }
        Ok(())
    }
}

#[cfg(test)]
mod error_bound_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DevicePageSpan, HostPageStoreView, HostPageStoreViewMut, KvPageStore, KvPageStoreFactory,
        PageStoreLayout,
    };
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    };

    #[derive(Debug)]
    struct ToggleCopyFactory {
        max_padding: u64,
        fail_copy: Arc<AtomicBool>,
    }

    impl KvPageStoreFactory for ToggleCopyFactory {
        fn allocation_bytes(&self, _residency: Device, layout: PageStoreLayout) -> u64 {
            layout.host_allocated_bytes() + self.max_padding
        }

        fn create(
            &self,
            residency: Device,
            layout: PageStoreLayout,
        ) -> Result<Box<dyn KvPageStore>, KvError> {
            Ok(Box::new(ToggleCopyStore {
                padding: vec![0; if residency == Device::Cpu { 64 } else { 0 }],
                residency,
                data: vec![0.0; layout.f32_len],
                quantized_data: vec![0; layout.int8_len],
                f16_data: vec![half::f16::ZERO; layout.f16_len],
                fp8_data: vec![0; layout.fp8_len],
                quant_scales: vec![1.0; layout.scale_len],
                fail_copy: Arc::clone(&self.fail_copy),
            }))
        }
    }

    #[derive(Debug, Clone)]
    struct ToggleCopyStore {
        padding: Vec<u8>,
        residency: Device,
        data: Vec<f32>,
        quantized_data: Vec<i8>,
        f16_data: Vec<half::f16>,
        fp8_data: Vec<u8>,
        quant_scales: Vec<f32>,
        fail_copy: Arc<AtomicBool>,
    }

    impl KvPageStore for ToggleCopyStore {
        fn residency(&self) -> Device {
            self.residency
        }

        fn allocated_bytes(&self) -> u64 {
            (self.padding.len()
                + self.data.len() * std::mem::size_of::<f32>()
                + self.quantized_data.len()
                + self.f16_data.len() * std::mem::size_of::<half::f16>()
                + self.fp8_data.len()
                + self.quant_scales.len() * std::mem::size_of::<f32>()) as u64
        }

        fn reset_storage(&mut self) {
            self.data.fill(0.0);
            self.quantized_data.fill(0);
            self.f16_data.fill(half::f16::ZERO);
            self.fp8_data.fill(0);
            self.quant_scales.fill(1.0);
        }

        fn host_view(&self) -> Option<HostPageStoreView<'_>> {
            Some(HostPageStoreView {
                data: &self.data,
                quantized_data: &self.quantized_data,
                f16_data: &self.f16_data,
                fp8_data: &self.fp8_data,
                quant_scales: &self.quant_scales,
            })
        }

        fn host_view_mut(&mut self) -> Option<HostPageStoreViewMut<'_>> {
            Some(HostPageStoreViewMut {
                data: &mut self.data,
                quantized_data: &mut self.quantized_data,
                f16_data: &mut self.f16_data,
                fp8_data: &mut self.fp8_data,
                quant_scales: &mut self.quant_scales,
            })
        }

        fn device_span(&self) -> Option<DevicePageSpan> {
            None
        }

        fn copy_to(&self, target: &mut dyn KvPageStore) -> Result<PageStoreLayout, KvError> {
            if self.fail_copy.load(Ordering::Relaxed) {
                return Err(KvError::PageStoreCopyUnsupported {
                    from: self.residency,
                    to: target.residency(),
                });
            }
            target.copy_from_host(self.host_view().unwrap())
        }

        fn copy_from_host(
            &mut self,
            source: HostPageStoreView<'_>,
        ) -> Result<PageStoreLayout, KvError> {
            self.data.copy_from_slice(source.data);
            self.quantized_data.copy_from_slice(source.quantized_data);
            self.f16_data.copy_from_slice(source.f16_data);
            self.fp8_data.copy_from_slice(source.fp8_data);
            self.quant_scales.copy_from_slice(source.quant_scales);
            Ok(source.layout())
        }

        fn clone_store(&self) -> Box<dyn KvPageStore> {
            Box::new(self.clone())
        }
    }

    #[derive(Debug)]
    struct LeaseTrackedFactory {
        ledger: Arc<nxrt_memory_governor::LeaseLedger>,
        observed_copy_used: Arc<AtomicU64>,
        observed_snapshot_drop_used: Arc<AtomicU64>,
        fail_copy: Arc<AtomicBool>,
    }

    impl KvPageStoreFactory for LeaseTrackedFactory {
        fn allocation_bytes(&self, _residency: Device, layout: PageStoreLayout) -> u64 {
            layout.host_allocated_bytes()
        }

        fn create(
            &self,
            residency: Device,
            layout: PageStoreLayout,
        ) -> Result<Box<dyn KvPageStore>, KvError> {
            Ok(Box::new(LeaseTrackedStore {
                residency,
                data: vec![0.0; layout.f32_len],
                quantized_data: vec![0; layout.int8_len],
                f16_data: vec![half::f16::ZERO; layout.f16_len],
                fp8_data: vec![0; layout.fp8_len],
                quant_scales: vec![1.0; layout.scale_len],
                ledger: Arc::clone(&self.ledger),
                observed_copy_used: Arc::clone(&self.observed_copy_used),
                observed_snapshot_drop_used: Arc::clone(&self.observed_snapshot_drop_used),
                fail_copy: Arc::clone(&self.fail_copy),
                snapshot: false,
            }))
        }
    }

    #[derive(Debug)]
    struct LeaseTrackedStore {
        residency: Device,
        data: Vec<f32>,
        quantized_data: Vec<i8>,
        f16_data: Vec<half::f16>,
        fp8_data: Vec<u8>,
        quant_scales: Vec<f32>,
        ledger: Arc<nxrt_memory_governor::LeaseLedger>,
        observed_copy_used: Arc<AtomicU64>,
        observed_snapshot_drop_used: Arc<AtomicU64>,
        fail_copy: Arc<AtomicBool>,
        snapshot: bool,
    }

    impl Drop for LeaseTrackedStore {
        fn drop(&mut self) {
            if self.snapshot {
                self.observed_snapshot_drop_used.store(
                    self.ledger.used(nxrt_memory_api::Tier::Host),
                    Ordering::Relaxed,
                );
            }
        }
    }

    impl KvPageStore for LeaseTrackedStore {
        fn residency(&self) -> Device {
            self.residency
        }

        fn allocated_bytes(&self) -> u64 {
            (self.data.len() * std::mem::size_of::<f32>()
                + self.quantized_data.len()
                + self.f16_data.len() * std::mem::size_of::<half::f16>()
                + self.fp8_data.len()
                + self.quant_scales.len() * std::mem::size_of::<f32>()) as u64
        }

        fn reset_storage(&mut self) {
            self.data.fill(0.0);
            self.quantized_data.fill(0);
            self.f16_data.fill(half::f16::ZERO);
            self.fp8_data.fill(0);
            self.quant_scales.fill(1.0);
        }

        fn host_view(&self) -> Option<HostPageStoreView<'_>> {
            Some(HostPageStoreView {
                data: &self.data,
                quantized_data: &self.quantized_data,
                f16_data: &self.f16_data,
                fp8_data: &self.fp8_data,
                quant_scales: &self.quant_scales,
            })
        }

        fn host_view_mut(&mut self) -> Option<HostPageStoreViewMut<'_>> {
            Some(HostPageStoreViewMut {
                data: &mut self.data,
                quantized_data: &mut self.quantized_data,
                f16_data: &mut self.f16_data,
                fp8_data: &mut self.fp8_data,
                quant_scales: &mut self.quant_scales,
            })
        }

        fn device_span(&self) -> Option<DevicePageSpan> {
            None
        }

        fn copy_to(&self, target: &mut dyn KvPageStore) -> Result<PageStoreLayout, KvError> {
            self.observed_copy_used.store(
                self.ledger.used(nxrt_memory_api::Tier::Host),
                Ordering::Relaxed,
            );
            // Simulate a backend that reports failure after writing the bytes.
            let receipt = target.copy_from_host(self.host_view().unwrap())?;
            if self.fail_copy.load(Ordering::Relaxed) {
                return Err(KvError::PageStoreCopyUnsupported {
                    from: self.residency,
                    to: target.residency(),
                });
            }
            Ok(receipt)
        }

        fn copy_from_host(
            &mut self,
            source: HostPageStoreView<'_>,
        ) -> Result<PageStoreLayout, KvError> {
            self.data.copy_from_slice(source.data);
            self.quantized_data.copy_from_slice(source.quantized_data);
            self.f16_data.copy_from_slice(source.f16_data);
            self.fp8_data.copy_from_slice(source.fp8_data);
            self.quant_scales.copy_from_slice(source.quant_scales);
            Ok(source.layout())
        }

        fn clone_store(&self) -> Box<dyn KvPageStore> {
            Box::new(Self {
                residency: self.residency,
                data: self.data.clone(),
                quantized_data: self.quantized_data.clone(),
                f16_data: self.f16_data.clone(),
                fp8_data: self.fp8_data.clone(),
                quant_scales: self.quant_scales.clone(),
                ledger: Arc::clone(&self.ledger),
                observed_copy_used: Arc::clone(&self.observed_copy_used),
                observed_snapshot_drop_used: Arc::clone(&self.observed_snapshot_drop_used),
                fail_copy: Arc::clone(&self.fail_copy),
                snapshot: true,
            })
        }
    }
    use crate::{
        KvComponentPolicy, KvDType, KvKind, KvQuantAxis, KvQuantPolicy, LayerPrecisionRule,
        PageTensorConfig,
    };

    fn config() -> PageTensorConfig {
        PageTensorConfig {
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 3,
            page_size: 2,
            dtype: KvDType::F32,
        }
    }

    fn layers(base: f32) -> Vec<(Vec<f32>, Vec<f32>)> {
        (0..2)
            .map(|layer| {
                let key = (0..6)
                    .map(|i| base + layer as f32 * 100.0 + i as f32)
                    .collect();
                let value = (0..6)
                    .map(|i| base + layer as f32 * 100.0 + 50.0 + i as f32)
                    .collect();
                (key, value)
            })
            .collect()
    }

    fn borrowed_layers(data: &[(Vec<f32>, Vec<f32>)]) -> Vec<LayerKv<'_>> {
        data.iter()
            .map(|(key, value)| LayerKv { key, value })
            .collect()
    }

    fn small_config(dtype: KvDType) -> PageTensorConfig {
        PageTensorConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 4,
            page_size: 1,
            dtype,
        }
    }

    fn two_head_config(dtype: KvDType) -> PageTensorConfig {
        PageTensorConfig {
            num_layers: 1,
            num_kv_heads: 2,
            head_dim: 4,
            page_size: 1,
            dtype,
        }
    }

    fn small_layers(values: [f32; 4]) -> Vec<(Vec<f32>, Vec<f32>)> {
        vec![(values.to_vec(), values.map(|value| value + 10.0).to_vec())]
    }

    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (idx, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let diff = (actual - expected).abs();
            assert!(
                diff <= tolerance,
                "idx {idx}: actual {actual}, expected {expected}, diff {diff}, tolerance {tolerance}"
            );
        }
    }

    /// Two layers with different geometry: sliding-style (head_dim 8) and
    /// full-style (head_dim 16), also with different `num_kv_heads`.
    fn heterogeneous_layer_configs() -> Vec<LayerTensorConfig> {
        vec![LayerTensorConfig::new(2, 8), LayerTensorConfig::new(3, 16)]
    }

    /// Build one token of per-layer K/V for `heterogeneous_layer_configs`,
    /// filling each scalar with a deterministic, per-(token, layer, index) value.
    fn hetero_token(configs: &[LayerTensorConfig], token: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
        configs
            .iter()
            .enumerate()
            .map(|(layer, geom)| {
                let per_layer = geom.f32_len_per_token(KvKind::Key);
                let key = (0..per_layer)
                    .map(|i| (token * 1000 + layer * 100 + i) as f32)
                    .collect::<Vec<f32>>();
                let value = (0..geom.f32_len_per_token(KvKind::Value))
                    .map(|i| (token * 1000 + layer * 100 + i) as f32 + 500.)
                    .collect();
                (key, value)
            })
            .collect()
    }

    /// Expected head-major `[num_kv_heads, num_tokens, head_dim]` per-layer
    /// buffer for a set of input tokens (key selects .0, value selects .1).
    fn expected_head_major(
        configs: &[LayerTensorConfig],
        tokens: &[Vec<(Vec<f32>, Vec<f32>)>],
        layer: usize,
        want_value: bool,
    ) -> Vec<f32> {
        let geom = configs[layer];
        let width = geom.width(if want_value {
            KvKind::Value
        } else {
            KvKind::Key
        });
        let num_tokens = tokens.len();
        let mut out = vec![0.0; geom.num_kv_heads * num_tokens * width];
        for (t, token) in tokens.iter().enumerate() {
            let (key, value) = &token[layer];
            let src = if want_value { value } else { key };
            for head in 0..geom.num_kv_heads {
                for dim in 0..width {
                    let dst = (head * num_tokens + t) * width + dim;
                    out[dst] = src[head * width + dim];
                }
            }
        }
        out
    }

    fn asymmetric_layers() -> Vec<LayerTensorConfig> {
        vec![
            LayerTensorConfig::with_widths(2, 3, 5),
            LayerTensorConfig::with_widths(3, 4, 2),
        ]
    }

    #[test]
    fn logical_tail_appends_share_unused_rows_and_split_on_conflict() -> Result<(), KvError> {
        let configs = asymmetric_layers();
        let mut cache =
            PagedKvCache::new_with_layer_tensor_configs(4, KvDType::F32, configs.clone(), 3);
        let meter = Arc::new(crate::KvTelemetry::default());
        cache.page_table.attach_telemetry(meter.clone());
        let parent = cache.create_sequence();
        let first = hetero_token(&configs, 0);
        let next = hetero_token(&configs, 1);
        let other = hetero_token(&configs, 2);
        cache.append_token_kv(parent, &borrowed_layers(&first))?;
        let seed = cache.materialize_sequence(parent)?;
        let child = cache.fork(parent, 1)?;
        let sibling = cache.fork(parent, 1)?;
        assert_eq!(cache.row_tail_capacity(parent)?, 3);
        let mut partial = cache.begin_row_append(child)?;
        partial.append_layer(borrowed_layers(&other).remove(0))?;
        assert!(partial.finish().is_err());
        assert_eq!(cache.materialize_sequence(child)?, seed);
        let append = |cache: &mut PagedKvCache, seq, data: &[_]| -> Result<(), KvError> {
            let mut token = cache.begin_row_append(seq)?;
            for layer in borrowed_layers(data) {
                token.append_layer(layer)?;
            }
            token.finish()
        };
        append(&mut cache, child, &next)?;
        append(&mut cache, child, &other)?;
        assert_eq!(cache.page_table.live_page_counts(), (1, 1));
        assert_eq!(meter.page_traffic().cow_bytes, 0);
        assert!(cache.head_token_row(parent, 0, KvKind::Key, 0, 1).is_err());
        assert_eq!(cache.row_tail_capacity(parent)?, 0);
        assert_eq!(cache.row_tail_capacity(child)?, 1);
        let advanced = cache.materialize_sequence(child)?;
        append(&mut cache, sibling, &other)?;
        let branch = cache.fork(sibling, 2)?;
        append(&mut cache, branch, &next)?;
        assert_eq!(meter.page_traffic().cow_pages, 1);
        assert_eq!(
            meter.page_traffic().cow_bytes,
            cache.page_table.bytes_per_page()
        );
        assert_eq!(cache.materialize_sequence(child)?, advanced);
        assert_eq!(cache.materialize_sequence(parent)?, seed);
        assert_eq!(
            cache
                .head_token_row(sibling, 0, KvKind::Key, 0, 1)?
                .unwrap(),
            &other[0].0[..3]
        );
        assert_eq!(
            cache.head_token_row(branch, 0, KvKind::Key, 0, 2)?.unwrap(),
            &next[0].0[..3]
        );
        // Rewinding with the longer pin alive never exposes its rows for reuse.
        cache.rewind_to(branch, 1)?;
        append(&mut cache, branch, &first)?;
        assert_eq!(meter.page_traffic().cow_pages, 2);
        assert_eq!(
            cache
                .head_token_row(sibling, 0, KvKind::Key, 0, 1)?
                .unwrap(),
            &other[0].0[..3]
        );
        Ok(())
    }

    #[test]
    fn dependent_layers_reserve_one_slot_and_abort_without_detaching_the_prefix() {
        let configs = asymmetric_layers();
        let mut cache =
            PagedKvCache::new_with_layer_tensor_configs(2, KvDType::F32, configs.clone(), 3);
        let parent = cache.create_sequence();
        let first = hetero_token(&configs, 0);
        let next = hetero_token(&configs, 1);
        let last = hetero_token(&configs, 2);
        cache
            .append_token_kv(parent, &borrowed_layers(&first))
            .unwrap();
        let child = cache.fork(parent, 1).unwrap();
        let original = cache.materialize_sequence(parent).unwrap();
        let pages = cache.page_table.get_sequence(parent).unwrap().to_vec();
        let mut token = cache.begin_token(child).unwrap();
        assert_eq!(token.position(), 1);
        assert!(token.head_token_row(KvKind::Key, 0, 0).is_err());
        token
            .append_layer(borrowed_layers(&next).remove(0))
            .unwrap();
        assert_eq!(
            token.head_token_row(KvKind::Value, 1, 1).unwrap().unwrap(),
            &next[0].1[5..]
        );
        assert!(token.head_token_row(KvKind::Key, 2, 1).is_err());
        assert!(token.head_token_row(KvKind::Key, 0, 2).is_err());
        assert!(
            token
                .append_layer(borrowed_layers(&next).remove(0))
                .is_err()
        );
        assert!(token.finish().is_err());
        assert_eq!(cache.page_table.get_sequence(child).unwrap(), pages);
        assert_eq!(cache.page_table.live_page_counts(), (1, 1));
        assert_eq!(cache.materialize_sequence(child).unwrap(), original);

        let mut token = cache.begin_token(child).unwrap();
        for (index, data) in borrowed_layers(&last).into_iter().enumerate() {
            assert_eq!(token.next_geometry(), Some(configs[index]));
            token.append_layer(data).unwrap();
            let width = configs[index].key_width;
            assert_eq!(
                token.head_token_row(KvKind::Key, 0, 0).unwrap().unwrap(),
                &first[index].0[..width]
            );
            assert_eq!(
                token.head_token_row(KvKind::Key, 0, 1).unwrap().unwrap(),
                &last[index].0[..width]
            );
        }
        assert_eq!(token.next_geometry(), None);
        token.finish().unwrap();
        assert_eq!(cache.len(child).unwrap(), 2);
        assert_eq!(cache.page_table.live_page_counts(), (2, 0));
        assert_eq!(cache.materialize_sequence(parent).unwrap(), original);
        let expected = cache.materialize_sequence(child).unwrap();
        let mut token = cache.begin_token(child).unwrap();
        token
            .append_layer(borrowed_layers(&next).remove(0))
            .unwrap();
        drop(token);
        assert_eq!(cache.page_table.live_page_counts(), (2, 0));
        assert_eq!(cache.materialize_sequence(child).unwrap(), expected);
        cache
            .append_token_kv(parent, &borrowed_layers(&last))
            .unwrap();
        assert_eq!(cache.materialize_sequence(parent).unwrap(), expected);
    }

    #[test]
    fn asymmetric_pages_isolate_tail_append_overwrite_and_rewind() {
        let configs = asymmetric_layers();
        let mut cache =
            PagedKvCache::new_with_layer_tensor_configs(2, KvDType::F32, configs.clone(), 6);
        assert_eq!(
            cache.page_table.pool_bytes(),
            2 * 6 * 4 * (2 * (3 + 5) + 3 * (4 + 2))
        );
        let seq = cache.create_sequence();
        let tokens = (0..5)
            .map(|t| hetero_token(&configs, t))
            .collect::<Vec<_>>();
        for token in &tokens[..3] {
            cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
        }
        let child = cache.fork(seq, 3).unwrap();
        let live = cache.page_table.live_page_counts();
        let mut swapped = borrowed_layers(&tokens[3]);
        swapped[1] = LayerKv {
            key: &tokens[3][1].1,
            value: &tokens[3][1].0,
        };
        assert!(matches!(
            cache.write_token_kv(child, 0, &swapped),
            Err(KvError::InvalidTensorShape(_))
        ));
        assert_eq!(cache.page_table.live_page_counts(), live);
        cache
            .append_token_kv(child, &borrowed_layers(&tokens[3]))
            .unwrap();
        cache
            .write_token_kv(child, 0, &borrowed_layers(&tokens[3]))
            .unwrap();
        cache.rewind_to(child, 3).unwrap();
        cache
            .append_token_kv(child, &borrowed_layers(&tokens[4]))
            .unwrap();
        for (id, indices) in [(seq, vec![0, 1, 2]), (child, vec![3, 1, 2, 4])] {
            let expected = indices
                .into_iter()
                .map(|i: usize| tokens[i].clone())
                .collect::<Vec<_>>();
            let dense = cache.materialize_sequence(id).unwrap();
            for (i, geom) in configs.iter().enumerate() {
                assert_eq!(&dense.layers[i].geometry, geom);
                assert_eq!(
                    dense.layers[i].key,
                    expected_head_major(&configs, &expected, i, false)
                );
                assert_eq!(
                    dense.layers[i].value,
                    expected_head_major(&configs, &expected, i, true)
                );
            }
        }
    }

    #[test]
    fn asymmetric_mixed_precision_rows_use_their_own_strides_and_scales() {
        let configs = asymmetric_layers();
        let quant = crate::KvQuantConfig::paired(KvDType::F16, KvDType::Int8, configs.len());
        // Each head has FP16 keys, int8 values and one FP32 value scale per token.
        let bytes = 2 * 4 * (2 * (3 * 2 + 5 + 4) + 3 * (4 * 2 + 2 + 4));
        assert_eq!(
            crate::PageTable::planned_pool_bytes(2, 4, &configs, Some(&quant)),
            bytes
        );
        let mut cache =
            PagedKvCache::new_with_layer_quant_config(2, configs.clone(), quant, 4).unwrap();
        assert_eq!(cache.page_table.pool_bytes(), bytes);
        let seq = cache.create_sequence();
        for t in [0, 1, 0] {
            cache
                .append_token_kv(seq, &borrowed_layers(&hetero_token(&configs, t)))
                .unwrap();
        }
        assert!(matches!(
            cache.read_head_row(seq, 0, KvKind::Value, 0, 0, &mut [0.; 3]),
            Err(KvError::InvalidTensorShape(_))
        ));
        let dense = cache.materialize_sequence(seq).unwrap();
        for (pos, t) in [0, 1, 0].into_iter().enumerate() {
            let token = hetero_token(&configs, t);
            for (i, geom) in configs.iter().enumerate() {
                let layer = &dense.layers[i];
                for (kind, input, output, tolerance) in [
                    (KvKind::Key, &token[i].0, &layer.key, 0.),
                    (KvKind::Value, &token[i].1, &layer.value, 7.),
                ] {
                    let width = geom.width(kind);
                    let mut row = vec![0.; width];
                    for (head, expected) in input.chunks_exact(width).enumerate() {
                        assert!(
                            cache
                                .read_head_row(seq, i, kind, head, pos, &mut row)
                                .unwrap()
                                .is_none()
                        );
                        assert_close(&row, expected, tolerance);
                        let offset = (head * 3 + pos) * width;
                        assert_eq!(row, output[offset..offset + width]);
                    }
                }
            }
        }
    }

    #[test]
    fn heterogeneous_per_layer_geometry_round_trips_within_a_page() {
        let configs = heterogeneous_layer_configs();
        let mut cache =
            PagedKvCache::new_with_layer_tensor_configs(4, KvDType::F32, configs.clone(), 8);
        let seq = cache.create_sequence();
        let token = hetero_token(&configs, 0);
        cache
            .append_token_kv(seq, &borrowed_layers(&token))
            .unwrap();

        let materialized = cache.materialize_sequence(seq).unwrap();
        assert_eq!(materialized.sequence_len, 1);
        assert_eq!(materialized.layers.len(), 2);

        // Per-layer geometry is carried on each layer, not uniformly.
        assert_eq!(
            materialized.layers[0].geometry,
            LayerTensorConfig::new(2, 8)
        );
        assert_eq!(
            materialized.layers[1].geometry,
            LayerTensorConfig::new(3, 16)
        );

        // Per-layer byte correctness: buffer lengths follow each layer's own
        // geometry (num_kv_heads * seq_len * head_dim), not a uniform value.
        assert_eq!(materialized.layers[0].key.len(), 2 * 8);
        assert_eq!(materialized.layers[1].key.len(), 3 * 16);
        assert_eq!(&materialized.layers[0].key, &token[0].0);
        assert_eq!(&materialized.layers[0].value, &token[0].1);
        assert_eq!(&materialized.layers[1].key, &token[1].0);
        assert_eq!(&materialized.layers[1].value, &token[1].1);
    }

    #[test]
    fn heterogeneous_per_layer_geometry_round_trips_across_page_boundaries() {
        let configs = heterogeneous_layer_configs();
        // page_size 2 with 3 tokens forces a second page.
        let mut cache =
            PagedKvCache::new_with_layer_tensor_configs(2, KvDType::F32, configs.clone(), 8);
        let seq = cache.create_sequence();
        let tokens = (0..3)
            .map(|t| hetero_token(&configs, t))
            .collect::<Vec<_>>();
        for token in &tokens {
            cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
        }
        assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 2);

        let materialized = cache.materialize_sequence(seq).unwrap();
        assert_eq!(materialized.sequence_len, 3);
        for layer in 0..configs.len() {
            let geom = configs[layer];
            assert_eq!(materialized.layers[layer].geometry, geom);
            assert_eq!(
                materialized.layers[layer].key.len(),
                geom.num_kv_heads * 3 * geom.key_width
            );
            assert_eq!(
                materialized.layers[layer].key,
                expected_head_major(&configs, &tokens, layer, false)
            );
            assert_eq!(
                materialized.layers[layer].value,
                expected_head_major(&configs, &tokens, layer, true)
            );
        }
    }

    #[test]
    fn heterogeneous_quantized_per_layer_geometry_round_trips_within_tolerance() {
        let configs = heterogeneous_layer_configs();
        let mut cache = PagedKvCache::new_with_layer_quant_config(
            2,
            configs.clone(),
            crate::KvQuantConfig::homogeneous(KvDType::Fp8E4M3Fn, configs.len()),
            8,
        )
        .unwrap();
        let seq = cache.create_sequence();
        let tokens = (0..3)
            .map(|t| hetero_token(&configs, t))
            .collect::<Vec<_>>();
        for token in &tokens {
            cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
        }

        let materialized = cache.materialize_sequence(seq).unwrap();
        assert_eq!(materialized.layers.len(), configs.len());
        for (layer, dense) in materialized.layers.iter().enumerate() {
            let expected_k = expected_head_major(&configs, &tokens, layer, false);
            let expected_v = expected_head_major(&configs, &tokens, layer, true);
            // FP8 is lossy; assert within a relative tolerance of the max value.
            let tolerance = expected_k.iter().cloned().fold(0.0_f32, f32::max) * 0.1;
            assert_close(&dense.key, &expected_k, tolerance);
            assert_close(&dense.value, &expected_v, tolerance);
        }
    }

    #[test]
    fn heterogeneous_write_rejects_wrong_per_layer_length() {
        let configs = heterogeneous_layer_configs();
        let mut cache =
            PagedKvCache::new_with_layer_tensor_configs(2, KvDType::F32, configs.clone(), 8);
        let seq = cache.create_sequence();
        // Layer 1 expects 48 scalars (3 heads * 16); give it a layer-0-sized
        // buffer (16) to prove per-layer validation, not a uniform check.
        let mut token = hetero_token(&configs, 0);
        token[1].0.truncate(16);
        token[1].1.truncate(16);
        assert!(matches!(
            cache.append_token_kv(seq, &borrowed_layers(&token)),
            Err(KvError::InvalidTensorShape(_))
        ));
    }

    #[test]
    fn page_tensor_write_read_round_trip() {
        let mut cache = PagedKvCache::new_with_tensor_config(config(), 4);
        let seq = cache.create_sequence();
        let token = layers(10.0);

        assert_eq!(
            cache
                .append_token_kv(seq, &borrowed_layers(&token))
                .unwrap(),
            0
        );

        let materialized = cache.materialize_sequence(seq).unwrap();
        assert_eq!(materialized.sequence_len, 1);
        assert_eq!(materialized.layers.len(), 2);
        for (layer_idx, (expected_k, expected_v)) in token.iter().enumerate() {
            assert_eq!(&materialized.layers[layer_idx].key, expected_k);
            assert_eq!(&materialized.layers[layer_idx].value, expected_v);
        }
    }

    #[test]
    fn append_across_page_boundaries_materializes_in_order() {
        let mut cache = PagedKvCache::new_with_tensor_config(config(), 4);
        let seq = cache.create_sequence();
        let all = [layers(0.0), layers(1000.0), layers(2000.0)];
        for token in &all {
            cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
        }

        assert_eq!(cache.len(seq).unwrap(), 3);
        assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 2);
        let materialized = cache.materialize_sequence(seq).unwrap();
        for layer_idx in 0..2 {
            let mut expected_k = Vec::new();
            let mut expected_v = Vec::new();
            for head in 0..2 {
                for token in &all {
                    expected_k.extend_from_slice(&token[layer_idx].0[head * 3..head * 3 + 3]);
                    expected_v.extend_from_slice(&token[layer_idx].1[head * 3..head * 3 + 3]);
                }
            }

            assert_eq!(materialized.layers[layer_idx].key, expected_k);
            assert_eq!(materialized.layers[layer_idx].value, expected_v);
        }
    }

    #[test]
    fn sliding_window_evicts_leading_pages_and_preserves_absolute_positions() {
        let mut cache = PagedKvCache::new_with_tensor_config(config(), 8);
        let seq = cache.create_sequence();
        for position in 0..9 {
            let token = layers(position as f32 * 1000.0);
            cache
                .append_token_kv(seq, &borrowed_layers(&token))
                .unwrap();
        }

        assert_eq!(cache.apply_sliding_window(seq, 3).unwrap(), 3);
        assert_eq!(cache.len(seq).unwrap(), 9);
        assert_eq!(cache.retained_range(seq).unwrap(), 6..9);
        assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 2);

        for position in 9..11 {
            let token = layers(position as f32 * 1000.0);
            assert_eq!(
                cache
                    .append_token_kv(seq, &borrowed_layers(&token))
                    .unwrap(),
                position
            );
            cache.apply_sliding_window(seq, 3).unwrap();
        }

        assert_eq!(cache.len(seq).unwrap(), 11);
        assert_eq!(cache.retained_range(seq).unwrap(), 8..11);
        assert!(matches!(
            cache.rewind_to(seq, 7),
            Err(KvError::PositionEvicted {
                position: 7,
                retained_start: 8
            })
        ));
        cache.rewind_to(seq, 10).unwrap();
        assert_eq!(cache.retained_range(seq).unwrap(), 8..10);

        let materialized = cache.materialize_sequence(seq).unwrap();
        assert_eq!(materialized.start_position, 8);
        assert_eq!(materialized.sequence_len, 2);
        for layer_idx in 0..2 {
            let expected = [layers(8000.0), layers(9000.0)];
            let mut expected_k = Vec::new();
            let mut expected_v = Vec::new();
            for head in 0..2 {
                for token in &expected {
                    expected_k.extend_from_slice(&token[layer_idx].0[head * 3..head * 3 + 3]);
                    expected_v.extend_from_slice(&token[layer_idx].1[head * 3..head * 3 + 3]);
                }
            }
            assert_eq!(materialized.layers[layer_idx].key, expected_k);
            assert_eq!(materialized.layers[layer_idx].value, expected_v);
        }
    }

    fn assert_materialized_order(cache: &PagedKvCache, seq: SequenceId, order: &[f32]) {
        let materialized = cache.materialize_sequence(seq).unwrap();
        assert_eq!(materialized.sequence_len, order.len());
        for layer_idx in 0..2 {
            let expected = order.iter().map(|base| layers(*base)).collect::<Vec<_>>();
            let mut expected_k = Vec::new();
            let mut expected_v = Vec::new();
            for head in 0..2 {
                for token in &expected {
                    expected_k.extend_from_slice(&token[layer_idx].0[head * 3..head * 3 + 3]);
                    expected_v.extend_from_slice(&token[layer_idx].1[head * 3..head * 3 + 3]);
                }
            }
            assert_eq!(materialized.layers[layer_idx].key, expected_k);
            assert_eq!(materialized.layers[layer_idx].value, expected_v);
        }
    }

    #[test]
    fn sliding_window_with_sinks_pins_prefix_and_evicts_middle() {
        // page_size = 2; sink_tokens = 2 (one pinned sink page); window = 3.
        let mut cache = PagedKvCache::new_with_tensor_config(config(), 16);
        let seq = cache.create_sequence();
        for position in 0..9 {
            let token = layers(position as f32 * 1000.0);
            cache
                .append_token_kv(seq, &borrowed_layers(&token))
                .unwrap();
        }

        // keep_from = 6, sink pinned = [0,2), window = [6,9): evict pages [2,4),[4,6).
        assert_eq!(cache.apply_sliding_window_with_sinks(seq, 3, 2).unwrap(), 2);
        assert_eq!(cache.len(seq).unwrap(), 9);
        assert_eq!(cache.page_table.sequence_sink_len(seq), Some(2));
        assert_eq!(cache.retained_start(seq).unwrap(), 6);
        assert_eq!(cache.retained_buffer_len(seq).unwrap(), 5);
        assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 3);
        let m = cache.materialize_sequence(seq).unwrap();
        assert_eq!(m.sink_len, 2);
        assert_eq!(m.start_position, 6);
        // Contiguous buffer holds sinks [0,1] followed by window [6,7,8].
        assert_materialized_order(&cache, seq, &[0.0, 1000.0, 6000.0, 7000.0, 8000.0]);

        // Roll forward: sinks stay pinned, window slides.
        for position in 9..13 {
            let token = layers(position as f32 * 1000.0);
            assert_eq!(
                cache
                    .append_token_kv(seq, &borrowed_layers(&token))
                    .unwrap(),
                position
            );
            cache.apply_sliding_window_with_sinks(seq, 3, 2).unwrap();
        }
        // len = 13, keep_from = 10 -> window_start = 10, sinks still [0,2).
        assert_eq!(cache.len(seq).unwrap(), 13);
        assert_eq!(cache.page_table.sequence_sink_len(seq), Some(2));
        assert_eq!(cache.retained_start(seq).unwrap(), 10);
        assert_materialized_order(&cache, seq, &[0.0, 1000.0, 10000.0, 11000.0, 12000.0]);

        // Rewind inside the window preserves the pinned sinks.
        cache.rewind_to(seq, 12).unwrap();
        assert_eq!(cache.len(seq).unwrap(), 12);
        assert_eq!(cache.page_table.sequence_sink_len(seq), Some(2));
        assert_materialized_order(&cache, seq, &[0.0, 1000.0, 10000.0, 11000.0]);

        // Positions in the evicted gap are rejected.
        assert!(matches!(
            cache.rewind_to(seq, 5),
            Err(KvError::PositionEvicted { position: 5, .. })
        ));
    }

    #[test]
    fn rewind_into_sink_discards_window_and_resets_gap_bookkeeping() {
        // page_size=2; sink_tokens=2 (1 pinned sink page); window=3.
        // After sinks activate the retained set is [0,2) ∪ [keep_from, len).
        // Rewinding to a position inside the sink prefix (<2) must:
        //   - discard all window pages,
        //   - truncate the sink pages to what is needed,
        //   - reset sink_len and retained_start to 0 (plain contiguous prefix).
        let mut cache = PagedKvCache::new_with_tensor_config(config(), 16);
        let seq = cache.create_sequence();
        for position in 0..10 {
            let token = layers(position as f32 * 1000.0);
            cache
                .append_token_kv(seq, &borrowed_layers(&token))
                .unwrap();
        }
        // len=10, keep_from=7 → sinks=[0,2), window=[6,10) (page-aligned).
        cache.apply_sliding_window_with_sinks(seq, 3, 2).unwrap();
        assert_eq!(cache.page_table.sequence_sink_len(seq), Some(2));
        let retained_start = cache.retained_start(seq).unwrap();
        cache
            .validate_attention_cut(seq, 10, 2, retained_start)
            .unwrap();
        assert!(matches!(
            cache.validate_attention_cut(seq, 10, 3, retained_start),
            Err(KvError::PositionEvicted { position: 2, .. })
        ));
        assert!(matches!(
            cache.validate_attention_cut(seq, 9, 2, retained_start - 1),
            Err(KvError::PositionEvicted { .. })
        ));
        cache.validate_attention_cut(seq, 2, 2, 2).unwrap();
        assert!(
            retained_start > 2,
            "gap must be open for the test to be meaningful"
        );

        // Positions in the evicted gap are still rejected.
        assert!(matches!(
            cache.rewind_to(seq, 4),
            Err(KvError::PositionEvicted { position: 4, .. })
        ));

        // Rewind to position 1 (inside sink prefix).
        cache.rewind_to(seq, 1).unwrap();
        // Length is now 1.
        assert_eq!(cache.len(seq).unwrap(), 1);
        // sink_len and retained_start reset: no gap, plain contiguous prefix.
        assert_eq!(cache.page_table.sequence_sink_len(seq), Some(0));
        assert_eq!(cache.retained_start(seq).unwrap(), 0);
        // Only the first page (which covers positions 0 and 1) remains; the
        // window pages were freed.
        assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 1);
        // Materialized buffer holds exactly token 0.
        let m = cache.materialize_sequence(seq).unwrap();
        assert_eq!(m.sink_len, 0);
        assert_eq!(m.start_position, 0);
        assert_eq!(m.sequence_len, 1);
        assert_materialized_order(&cache, seq, &[0.0]);

        // After rewind the sequence is usable as a normal contiguous prefix:
        // appending a token and materializing produces two tokens.
        let token = layers(99000.0);
        cache
            .append_token_kv(seq, &borrowed_layers(&token))
            .unwrap();
        assert_eq!(cache.len(seq).unwrap(), 2);
        assert_materialized_order(&cache, seq, &[0.0, 99000.0]);
    }

    #[test]
    fn changing_window_policy_keeps_absolute_rows_and_forked_scales() -> Result<(), KvError> {
        let mut cache = PagedKvCache::new_with_layer_quant_config(
            2,
            config().to_layer_configs(),
            KvQuantConfig::paired(KvDType::Int8, KvDType::Fp8E4M3Fn, 2),
            12,
        )?;
        let parent = cache.create_sequence();
        for i in 0..13 {
            cache.append_token_kv(parent, &borrowed_layers(&layers(i as f32 * 123.4)))?;
        }
        let child = cache.fork(parent, 13)?;
        let original = cache.materialize_sequence(parent)?;
        let ids = cache.page_table.get_sequence(parent).unwrap().to_vec();
        assert_eq!(cache.apply_sliding_window_with_sinks(child, 5, 3)?, 2);
        let saved = cache.materialize_sequence(child)?;
        for (window, sinks, missing) in [(5, 5, 4), (6, 2, 7)] {
            assert!(matches!(
                cache.apply_sliding_window_with_sinks(child, window, sinks),
                Err(KvError::PositionEvicted { position, .. }) if position == missing
            ));
            assert_eq!(cache.materialize_sequence(child)?, saved);
            assert_eq!(cache.page_table.live_page_counts(), (7, 5));
        }
        // Drop the second sink page and advance the window by one page.
        assert_eq!(cache.apply_sliding_window_with_sinks(child, 3, 1)?, 2);
        assert_eq!(
            cache.page_table.get_sequence(child).unwrap(),
            [ids[0], ids[5], ids[6]]
        );
        assert_eq!(cache.apply_sliding_window(child, 3)?, 1);
        assert_eq!(cache.page_table.get_sequence(child).unwrap(), &ids[5..]);
        assert_eq!(cache.page_table.live_page_counts(), (7, 2));
        let tail = cache.materialize_sequence(child)?;
        assert_eq!(
            (tail.sink_len, tail.start_position, tail.sequence_len),
            (0, 10, 3)
        );
        for (actual, all) in tail.layers.iter().zip(&original.layers) {
            for (got, full) in [(&actual.key, &all.key), (&actual.value, &all.value)] {
                for (kept, rows) in got.chunks_exact(9).zip(full.chunks_exact(39)) {
                    assert_eq!(kept, &rows[30..]);
                }
            }
        }
        // A tail page cannot be reinterpreted as the original prefix.
        assert!(matches!(
            cache.apply_sliding_window_with_sinks(child, 3, 1),
            Err(KvError::PositionEvicted { position: 0, .. })
        ));
        assert_eq!(
            cache.append_token_kv(child, &borrowed_layers(&layers(9000.)))?,
            13
        );
        assert_eq!(cache.page_table.live_page_counts(), (8, 1));
        assert_eq!(cache.materialize_sequence(parent)?, original);
        cache.remove(parent)?;
        cache.remove(child)?;
        assert_eq!(cache.page_table.live_page_counts(), (0, 0));
        Ok(())
    }

    #[test]
    fn sink_only_cuts_fork_and_rewind_as_contiguous_prefixes() -> Result<(), KvError> {
        let mut cache = PagedKvCache::new_with_tensor_config(config(), 16);
        let root = cache.create_sequence();
        for i in 0..10 {
            cache.append_token_kv(root, &borrowed_layers(&layers(i as f32)))?;
        }
        cache.apply_sliding_window_with_sinks(root, 3, 3)?;
        let saved = cache.materialize_sequence(root)?;
        assert_eq!((saved.sink_len, saved.start_position), (4, 6));
        for cut in 0..=4 {
            cache.validate_attention_cut(root, cut, cut, cut)?;
            cache.validate_fork(root, cut)?;
            let a = cache.fork(root, cut)?;
            let b = cache.fork(root, 10)?;
            cache.validate_rewind_to(b, cut)?;
            cache.rewind_to(b, cut)?;
            let view = cache.materialize_sequence(a)?;
            assert_eq!(
                (view.sink_len, view.start_position, view.sequence_len),
                (0, 0, cut)
            );
            assert_eq!(cache.materialize_sequence(b)?, view);
            assert_eq!(cache.materialize_sequence_to(root, cut)?, view);
            let mut order: Vec<_> = (0..cut).map(|i| i as f32).collect();
            order.push(99.);
            cache.append_token_kv(a, &borrowed_layers(&layers(99.)))?;
            assert_materialized_order(&cache, a, &order);
            assert_eq!(cache.materialize_sequence(root)?, saved);
            cache.remove(a)?;
            cache.remove(b)?;
        }
        assert!(matches!(
            cache.fork(root, 5),
            Err(KvError::PositionEvicted { .. })
        ));
        assert!(matches!(
            cache.rewind_to(root, 5),
            Err(KvError::PositionEvicted { .. })
        ));
        assert_eq!(cache.materialize_sequence(root)?, saved);
        Ok(())
    }

    #[test]
    fn window_transitions_match_full_page_intersections() -> Result<(), KvError> {
        let policies = [1, 3, 7, usize::MAX].into_iter().flat_map(|window| {
            [0, 1, 3, 5, usize::MAX]
                .into_iter()
                .map(move |sinks| (window, sinks))
        });
        for size in 1..=5 {
            for end in [0usize, 1, 6, 13] {
                let mut cache = PagedKvCache::new(size, 16);
                let root = cache.create_sequence();
                cache.append(root, end)?;
                let ids = cache.page_table.get_sequence(root).unwrap().to_vec();
                // Independent oracle over the original absolute token ranges.
                let select = |window, sinks: usize| {
                    ids.iter()
                        .copied()
                        .enumerate()
                        .filter_map(|(i, id)| {
                            (i * size < sinks.min(end)
                                || (i + 1) * size > end.saturating_sub(window))
                            .then_some(id)
                        })
                        .collect::<Vec<_>>()
                };
                for (window, sinks) in policies.clone() {
                    let parent = cache.fork(root, end)?;
                    cache.apply_sliding_window_with_sinks(parent, window, sinks)?;
                    let old = select(window, sinks);
                    assert_eq!(cache.page_table.get_sequence(parent).unwrap(), old);
                    let original = (cache.sink_len(parent)?, cache.retained_start(parent)?);
                    for (window, sinks) in policies.clone() {
                        let child = cache.fork(parent, end)?;
                        let expected = select(window, sinks);
                        let result = cache.apply_sliding_window_with_sinks(child, window, sinks);
                        if expected.iter().all(|id| old.contains(id)) {
                            assert_eq!(result?, old.len() - expected.len());
                            assert_eq!(cache.page_table.get_sequence(child).unwrap(), expected);
                            let missing = (ids.len() - expected.len()) * size;
                            assert_eq!(cache.retained_buffer_len(child)?, end - missing);
                            if missing > 0 {
                                assert_eq!(
                                    cache.retained_start(child)?,
                                    end.saturating_sub(window) / size * size
                                );
                            }
                        } else {
                            assert!(matches!(result, Err(KvError::PositionEvicted { .. })));
                            assert_eq!(cache.page_table.get_sequence(child).unwrap(), old);
                            assert_eq!(
                                (cache.sink_len(child)?, cache.retained_start(child)?),
                                original
                            );
                        }
                        cache.remove(child)?;
                    }
                    cache.remove(parent)?;
                }
                assert_eq!(cache.page_table.live_page_counts(), (ids.len(), 0));
            }
        }
        Ok(())
    }

    #[test]
    fn sliding_window_with_zero_sinks_matches_plain_window() {
        let mut plain = PagedKvCache::new_with_tensor_config(config(), 16);
        let mut sunk = PagedKvCache::new_with_tensor_config(config(), 16);
        let a = plain.create_sequence();
        let b = sunk.create_sequence();
        for position in 0..9 {
            let token = layers(position as f32 * 1000.0);
            plain.append_token_kv(a, &borrowed_layers(&token)).unwrap();
            sunk.append_token_kv(b, &borrowed_layers(&token)).unwrap();
        }
        assert_eq!(
            plain.apply_sliding_window(a, 3).unwrap(),
            sunk.apply_sliding_window_with_sinks(b, 3, 0).unwrap(),
        );
        assert_eq!(sunk.page_table.sequence_sink_len(b), Some(0));
        assert_eq!(
            plain.retained_range(a).unwrap(),
            sunk.retained_range(b).unwrap()
        );
        assert_eq!(
            plain.materialize_sequence(a).unwrap(),
            sunk.materialize_sequence(b).unwrap()
        );
    }

    #[test]
    fn sliding_window_with_sinks_no_gap_when_window_covers_sequence() {
        let mut cache = PagedKvCache::new_with_tensor_config(config(), 16);
        let seq = cache.create_sequence();
        for position in 0..4 {
            let token = layers(position as f32 * 1000.0);
            cache
                .append_token_kv(seq, &borrowed_layers(&token))
                .unwrap();
        }
        // window (4) + sinks cover the whole 4-token sequence: no eviction, no gap.
        assert_eq!(cache.apply_sliding_window_with_sinks(seq, 4, 2).unwrap(), 0);
        assert_eq!(cache.page_table.sequence_sink_len(seq), Some(0));
        assert_eq!(cache.retained_start(seq).unwrap(), 0);
        assert_materialized_order(&cache, seq, &[0.0, 1000.0, 2000.0, 3000.0]);
    }

    #[test]
    fn sliding_window_with_zero_window_is_rejected() {
        let mut cache = PagedKvCache::new_with_tensor_config(config(), 16);
        let seq = cache.create_sequence();
        cache
            .append_token_kv(seq, &borrowed_layers(&layers(0.0)))
            .unwrap();
        assert!(matches!(
            cache.apply_sliding_window_with_sinks(seq, 0, 2),
            Err(KvError::InvalidWindowSize)
        ));
    }

    #[test]
    fn cache_without_sliding_window_retains_full_sequence() {
        let mut cache = PagedKvCache::new(2, 4);
        let seq = cache.create_sequence();
        cache.append(seq, 7).unwrap();

        assert_eq!(cache.len(seq).unwrap(), 7);
        assert_eq!(cache.retained_range(seq).unwrap(), 0..7);
        assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 4);
    }

    #[test]
    fn rewind_truncates_pages_and_sequence_length() {
        let mut cache = PagedKvCache::new_with_tensor_config(config(), 4);
        let seq = cache.create_sequence();
        for i in 0..3 {
            let token = layers(i as f32 * 10.0);
            cache
                .append_token_kv(seq, &borrowed_layers(&token))
                .unwrap();
        }

        cache.rewind_to(seq, 1).unwrap();

        assert_eq!(cache.len(seq).unwrap(), 1);
        assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 1);
        assert_eq!(cache.page_table.free_count(Device::Gpu(0)), 3);
        let materialized = cache.materialize_sequence(seq).unwrap();
        assert_eq!(materialized.sequence_len, 1);
    }

    #[test]
    fn count_append_len_and_rewind_still_work() {
        let mut cache = PagedKvCache::new(4, 4);
        let seq = cache.create_sequence();
        cache.append(seq, 5).unwrap();
        assert_eq!(cache.len(seq).unwrap(), 5);
        assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 2);
        cache.rewind_to(seq, 4).unwrap();
        assert_eq!(cache.len(seq).unwrap(), 4);
        assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 1);
    }

    #[test]
    fn rewind_preserves_initialized_rows_until_the_tail_is_exclusive() {
        let mut cache = PagedKvCache::new(4, 2);
        let owner = cache.create_sequence();
        cache.append(owner, 7).unwrap();
        let tail = cache.page_table.get_sequence(owner).unwrap()[1];
        let child = cache.fork(owner, 7).unwrap();
        cache.rewind_to(child, 6).unwrap();
        assert_eq!(cache.len(child).unwrap(), 6);
        assert_eq!(cache.len(owner).unwrap(), 7);
        assert_eq!(cache.page_table.pages[&tail].filled, 3);
        assert_eq!(cache.page_table.live_page_counts(), (2, 2));

        cache.remove(owner).unwrap();
        cache.rewind_to(child, 5).unwrap();
        assert_eq!(cache.page_table.pages[&tail].filled, 1);
        cache.append(child, 1).unwrap();
        assert_eq!(cache.page_table.pages[&tail].filled, 2);
        assert_eq!(cache.page_table.live_page_counts(), (2, 0));
    }

    #[test]
    fn zero_page_size_rejects_even_an_empty_cut_without_dividing_by_zero() {
        let mut cache = PagedKvCache::new(0, 0);
        let seq = cache.create_sequence();
        assert!(
            cache
                .fork(seq, 0)
                .unwrap_err()
                .to_string()
                .contains("page size must be positive")
        );
        assert!(cache.rewind_to(seq, 0).is_err());
        assert!(cache.apply_sliding_window(seq, 1).is_err());
        assert!(cache.apply_sliding_window_with_sinks(seq, 1, 1).is_err());
    }

    #[test]
    fn failed_fork_releases_the_acquired_prefix_before_publication() -> Result<(), KvError> {
        let mut cache = PagedKvCache::new(2, 4);
        let root = cache.create_sequence();
        cache.append(root, 6)?;
        let ids = cache.page_table.get_sequence(root).unwrap().to_vec();
        let tail = ids[2];
        let next = cache.next_seq_id;
        cache.page_table.pages.get_mut(&tail).unwrap().ref_count = u32::MAX;
        assert!(matches!(cache.fork(root, 6),
            Err(KvError::PageRetainFailed { seq, page }) if seq == root && page == tail));
        assert_eq!(cache.next_seq_id, next);
        assert_eq!(cache.page_table.sequences.len(), 1);
        assert_eq!(cache.page_table.pages[&tail].ref_count, u32::MAX);
        cache.page_table.pages.get_mut(&tail).unwrap().ref_count = 1;
        assert_eq!(cache.page_table.live_page_counts(), (3, 0));
        let retained = cache.fork(root, 6)?;
        cache.rewind_to(root, 0)?;
        assert_eq!(cache.page_table.get_sequence(retained).unwrap(), ids);
        cache.remove(retained)?;
        assert_eq!(cache.page_table.live_page_counts(), (0, 0));
        Ok(())
    }

    #[test]
    fn malformed_window_boundaries_are_rejected_before_page_arithmetic() -> Result<(), KvError> {
        let mut cache = PagedKvCache::new(2, 4);
        let seq = cache.create_sequence();
        cache.append(seq, 6)?;
        for (sink, start) in [(4, 2), (0, 8), (0, 3), (1, 4)] {
            cache.page_table.set_sequence_start(seq, start);
            cache.page_table.set_sequence_sink_len(seq, sink);
            assert!(matches!(
                cache.apply_sliding_window(seq, 1),
                Err(KvError::InvalidTensorShape(_))
            ));
            assert!(cache.validate_attention_cut(seq, 6, 0, 5).is_err());
            assert!(cache.fork(seq, 6).is_err());
            assert!(cache.rewind_to(seq, 0).is_err());
            assert_eq!(cache.page_table.live_page_counts(), (3, 0));
            assert_eq!(cache.len(seq)?, 6);
        }
        Ok(())
    }

    #[test]
    fn incomplete_prefix_is_rejected_before_a_fork_or_rewind() {
        let mut cache = PagedKvCache::new(4, 2);
        let seq = cache.create_sequence();
        cache.append(seq, 6).unwrap();
        let tail = cache
            .page_table
            .sequences
            .get_mut(&seq)
            .unwrap()
            .pop()
            .unwrap();
        let next = cache.next_seq_id;
        assert!(cache.apply_sliding_window(seq, 2).is_err());
        assert_eq!(cache.retained_start(seq).unwrap(), 0);
        let error = cache.validate_fork(seq, 5).unwrap_err();
        assert!(error.to_string().contains("restore the complete prefix"));
        assert!(cache.fork(seq, 5).is_err());
        assert!(cache.validate_rewind_to(seq, 5).is_err());
        assert!(cache.rewind_to(seq, 5).is_err());
        assert_eq!(cache.next_seq_id, next);
        assert_eq!(cache.page_table.live_page_counts(), (2, 0));
        assert_eq!(cache.len(seq).unwrap(), 6);
        cache.page_table.push_page(seq, tail);
        cache.validate_fork(seq, 5).unwrap();
        cache.validate_rewind_to(seq, 5).unwrap();
    }

    #[test]
    fn append_after_fork_copies_shared_partial_page() {
        let mut cache = PagedKvCache::new(4, 4);
        let seq = cache.create_sequence();
        cache.append(seq, 2).unwrap();
        let original_page = cache.page_table.get_sequence(seq).unwrap()[0];

        let forked = cache.fork(seq, 2).unwrap();
        cache.append(forked, 1).unwrap();

        let forked_page = cache.page_table.get_sequence(forked).unwrap()[0];
        assert_ne!(original_page, forked_page);
        assert_eq!(cache.page_table.pages[&original_page].ref_count, 1);
        assert_eq!(cache.page_table.pages[&forked_page].ref_count, 1);
        assert_eq!(cache.len(seq).unwrap(), 2);
        assert_eq!(cache.len(forked).unwrap(), 3);
    }

    fn padded_cache(
        pages: usize,
        budget: u64,
    ) -> (PagedKvCache, Arc<nxrt_memory_governor::LeaseLedger>) {
        use nxrt_memory_api::Tier;
        use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};

        let ledger = LeaseLedger::new(0, budget, 0);
        let governor = LedgerGovernor::new(Arc::clone(&ledger));
        let cache = PagedKvCache::new_leased(
            2,
            KvQuantConfig::homogeneous(KvDType::F32, 1),
            vec![LayerTensorConfig::new(1, 4)],
            pages,
            &governor,
            Tier::Host,
            HolderId::new(110),
        )
        .unwrap();
        (cache, ledger)
    }

    #[test]
    fn promotion_pressure_keeps_both_residencies_and_releases_staging() {
        use nxrt_memory_api::Tier;
        // Each page needs 64 bytes. Two existing pages plus one replacement
        // fit. Reserving both replacements misses the budget by one byte.
        let (mut cache, ledger) = padded_cache(1, 4 * 64 - 1);
        let seq = cache.create_sequence();
        let peer = cache.create_sequence();
        for target in [seq, peer] {
            cache
                .append_token_kv(target, &borrowed_layers(&small_layers([1., 2., 3., 4.])))
                .unwrap();
        }
        let before = cache.materialize_sequence(seq).unwrap();
        let evicted = cache.page_table.stats().hot_evictions;
        for _ in 0..2 {
            assert!(matches!(
                cache.prefetch(seq, 0, 1),
                Err(KvError::MigrationPressure(_))
            ));
            assert_eq!(cache.sequence_hot_pages(seq), 0);
            assert_eq!(cache.sequence_hot_pages(peer), 1);
            assert_eq!(cache.page_table.stats().hot_evictions, evicted);
            assert_eq!(ledger.used(Tier::Host), 128);
        }
        cache.remove(peer).unwrap();
        assert_eq!(cache.prefetch(seq, 0, 1).unwrap(), 1);
        assert_eq!(cache.materialize_sequence(seq).unwrap(), before);
        assert_eq!(ledger.used(Tier::Host), 128);
    }

    #[test]
    fn padded_batch_one_byte_short_releases_staging_and_keeps_both_sources() {
        use nxrt_memory_api::Tier;
        let (mut cache, ledger) = padded_cache(2, 128 + 2 * 128 - 1);
        let source = cache.create_sequence();
        for _ in 0..4 {
            cache
                .append_token_kv(source, &borrowed_layers(&small_layers([1., 2., 3., 4.])))
                .unwrap();
        }
        let table = &mut cache.page_table;
        let meter = Arc::new(crate::KvTelemetry::default());
        table.attach_telemetry(meter.clone());
        table.set_migration_factory(Arc::new(ToggleCopyFactory {
            max_padding: 64,
            fail_copy: Arc::new(AtomicBool::new(false)),
        }));
        assert!(matches!(
            table.evict_sequence_to_cold(source),
            Err(KvError::MigrationPressure(_))
        ));
        assert_eq!(table.sequence_hot_pages(source), 2);
        assert_eq!(meter.page_traffic().migration_pages, 1);
        assert_eq!(meter.page_traffic().peak_store_bytes, 256);
        assert_eq!(meter.page_traffic().store_bytes, 128);
        assert_eq!(table.leased_bytes(), Some(128));
        assert_eq!(ledger.used(Tier::Host), 128);
        table.set_migration_factory(Arc::new(crate::HostPageStoreFactory));
        assert_eq!(table.evict_sequence_to_cold(source).unwrap(), 2);
        assert_eq!(ledger.used(Tier::Host), 128);
    }

    #[test]
    fn padded_migrations_keep_exact_grants_for_the_installed_backing() {
        use nxrt_memory_api::Tier;
        // Two 64-byte hot stores. CPU adds 64 bytes of padding per store.
        let (mut cache, ledger) = padded_cache(2, 512);
        let source = cache.create_sequence();
        for _ in 0..4 {
            cache
                .append_token_kv(source, &borrowed_layers(&small_layers([1., 2., 3., 4.])))
                .unwrap();
        }
        let table = &mut cache.page_table;
        let id = table.get_sequence(source).unwrap()[0];
        let meter = Arc::new(crate::KvTelemetry::default());
        table.attach_telemetry(meter.clone());
        let factory = |max_padding| {
            Arc::new(ToggleCopyFactory {
                max_padding,
                fail_copy: Arc::new(AtomicBool::new(false)),
            })
        };
        // A conservative estimate must release the unused allowance.
        table.set_migration_factory(factory(80));
        assert_eq!(
            table.migrate_page(id, Device::Cpu).unwrap().bytes_copied,
            64
        );
        assert_eq!(table.pool_bytes(), 192);
        assert_eq!(table.leased_bytes(), Some(192));
        assert_eq!(ledger.used(Tier::Host), 192);
        table.migrate_page(id, Device::Gpu(0)).unwrap();
        assert_eq!(ledger.used(Tier::Host), 128);
        for _ in 0..3 {
            assert_eq!(table.evict_sequence_to_cold(source).unwrap(), 2);
            assert_eq!(ledger.used(Tier::Host), 256);
            assert_eq!(table.leased_bytes(), Some(table.pool_bytes()));
            assert_eq!(table.restore_sequence_to_hot(source).unwrap(), 2);
            assert_eq!(table.leased_bytes(), Some(128));
            assert_eq!(ledger.used(Tier::Host), 128);
        }
        table.set_migration_factory(factory(63));
        let before = meter.page_traffic();
        let err = table.migrate_page(id, Device::Cpu).unwrap_err();
        assert!(err.to_string().contains("allocation_bytes"), "{err}");
        assert_eq!(meter.page_traffic().migration_pages, before.migration_pages);
        assert_eq!(table.sequence_hot_pages(source), 2);
        assert_eq!(ledger.used(Tier::Host), 128);
        drop(cache);
        assert_eq!(ledger.used(Tier::Host), 0);
    }

    #[test]
    fn failed_cow_copy_rolls_back_allocation_without_capacity_loss() {
        use nxrt_memory_api::Tier;
        let (mut cache, ledger) = padded_cache(3, 512);
        let source = cache.create_sequence();
        cache
            .append_token_kv(
                source,
                &borrowed_layers(&small_layers([1.0, 2.0, 3.0, 4.0])),
            )
            .unwrap();
        let forked = cache.fork(source, 1).unwrap();
        let shared_page = cache.page_table.get_sequence(source).unwrap()[0];
        let fail_copy = Arc::new(AtomicBool::new(false));
        cache
            .page_table
            .set_migration_factory(Arc::new(ToggleCopyFactory {
                max_padding: 64,
                fail_copy: Arc::clone(&fail_copy),
            }));
        cache
            .page_table
            .migrate_page(shared_page, Device::Gpu(1))
            .unwrap();
        for values in [[9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]] {
            let unrelated = cache.create_sequence();
            cache
                .append_token_kv(unrelated, &borrowed_layers(&small_layers(values)))
                .unwrap();
        }

        cache.page_table.touch(shared_page);
        fail_copy.store(true, Ordering::Relaxed);

        let free_before = cache.page_table.free_count(Device::Gpu(0));
        let refs_before = cache.page_table.pages[&shared_page].ref_count;
        let resident_before = cache.resident_bytes();
        let stats_before = cache.page_table.stats();
        let hot_before = cache.page_table.hot_used_count();
        let residency_before = cache
            .page_table
            .pages
            .iter()
            .map(|(page_id, page)| (*page_id, page.residency()))
            .collect::<std::collections::HashMap<_, _>>();
        let meter = Arc::new(crate::KvTelemetry::default());
        cache.page_table.attach_telemetry(meter.clone());
        let bytes = cache.page_table.pool_bytes() / 3;
        for attempt in 1..=4 {
            assert!(
                cache
                    .append_token_kv(
                        forked,
                        &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
                    )
                    .is_err()
            );
            assert_eq!(cache.page_table.free_count(Device::Gpu(0)), free_before);
            assert_eq!(cache.page_table.pages[&shared_page].ref_count, refs_before);
            assert_eq!(cache.resident_bytes(), resident_before);
            assert_eq!(cache.page_table.stats(), stats_before);
            assert_eq!(cache.page_table.hot_used_count(), hot_before);
            assert_eq!(
                cache
                    .page_table
                    .pages
                    .iter()
                    .map(|(page_id, page)| (*page_id, page.residency()))
                    .collect::<std::collections::HashMap<_, _>>(),
                residency_before
            );
            assert_eq!(cache.len(forked).unwrap(), 1);
            // Restoring metadata cannot undo an already copied eviction.
            let traffic = meter.page_traffic();
            assert_eq!(traffic.cow_pages, 0);
            assert_eq!(traffic.cow_bytes, 0);
            assert_eq!(traffic.migration_pages, attempt);
            assert_eq!(traffic.migration_bytes, attempt * bytes);
            assert_eq!(traffic.snapshot_pages, attempt);
            assert_eq!(traffic.snapshot_bytes, attempt * bytes);
            assert_eq!(traffic.store_bytes, cache.page_table.pool_bytes());
            assert_eq!(traffic.peak_store_bytes, 5 * bytes + 64);
            assert_eq!(ledger.used(Tier::Host), 3 * bytes);
        }

        fail_copy.store(false, Ordering::Relaxed);
        cache
            .append_token_kv(
                forked,
                &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
            )
            .unwrap();
        assert_eq!(meter.page_traffic().cow_bytes, bytes);
        assert_eq!(meter.page_traffic().store_bytes, 4 * bytes + 64);
        assert_eq!(meter.page_traffic().peak_store_bytes, 5 * bytes + 64);
        assert_eq!(ledger.used(Tier::Host), 4 * bytes + 64);
        assert_eq!(cache.len(forked).unwrap(), 2);
        assert_eq!(cache.page_table.pages[&shared_page].ref_count, 1);
    }

    #[test]
    fn full_budget_refuses_cow_snapshot_before_allocation() {
        use nxrt_memory_api::Tier;
        use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};

        let config = PageTensorConfig {
            page_size: 2,
            ..small_config(KvDType::F32)
        };
        let layer_configs = vec![LayerTensorConfig::new(config.num_kv_heads, config.head_dim)];
        let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
        let pool_bytes = PageTable::planned_pool_bytes(2, 1, &layer_configs, Some(&quant));
        let ledger = LeaseLedger::new(0, pool_bytes, 0);
        let governor = LedgerGovernor::new(Arc::clone(&ledger));
        let mut cache = PagedKvCache::new_leased(
            2,
            quant,
            layer_configs,
            1,
            &governor,
            Tier::Host,
            HolderId::new(99),
        )
        .unwrap();
        let source = cache.create_sequence();
        cache
            .append_token_kv(
                source,
                &borrowed_layers(&small_layers([1.0, 2.0, 3.0, 4.0])),
            )
            .unwrap();
        let forked = cache.fork(source, 1).unwrap();
        let shared = cache.page_table.get_sequence(source).unwrap()[0];
        let free_before = cache.page_table.free_count(Device::Gpu(0));
        let stats_before = cache.page_table.stats();
        let resident_before = cache.resident_bytes();

        assert!(matches!(
            cache.append_token_kv(
                forked,
                &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
            ),
            Err(KvError::MigrationPressure(_))
        ));
        assert_eq!(governor.used(Tier::Host), pool_bytes);
        assert_eq!(cache.page_table.free_count(Device::Gpu(0)), free_before);
        assert_eq!(cache.page_table.stats(), stats_before);
        assert_eq!(cache.resident_bytes(), resident_before);
        assert_eq!(cache.page_table.pages[&shared].ref_count, 2);
        assert_eq!(cache.len(forked).unwrap(), 1);
    }

    #[test]
    fn full_budget_with_free_host_page_splits_without_rollback_storage() {
        use nxrt_memory_api::Tier;
        use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};

        let config = PageTensorConfig {
            page_size: 2,
            ..small_config(KvDType::F32)
        };
        let layer_configs = vec![LayerTensorConfig::new(config.num_kv_heads, config.head_dim)];
        let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
        let pool_bytes = PageTable::planned_pool_bytes(2, 2, &layer_configs, Some(&quant));
        let ledger = LeaseLedger::new(0, pool_bytes, 0);
        let governor = LedgerGovernor::new(Arc::clone(&ledger));
        let mut cache = PagedKvCache::new_leased(
            2,
            quant,
            layer_configs,
            2,
            &governor,
            Tier::Host,
            HolderId::new(100),
        )
        .unwrap();
        let source = cache.create_sequence();
        cache
            .append_token_kv(
                source,
                &borrowed_layers(&small_layers([1.0, 2.0, 3.0, 4.0])),
            )
            .unwrap();
        let forked = cache.fork(source, 1).unwrap();
        let shared = cache.page_table.get_sequence(source).unwrap()[0];
        let free_before = cache.page_table.free_count(Device::Gpu(0));
        let stats_before = cache.page_table.stats();
        let resident_before = cache.resident_bytes();
        let meter = Arc::new(crate::KvTelemetry::default());
        cache.page_table.attach_telemetry(meter.clone());
        cache
            .append_token_kv(
                forked,
                &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
            )
            .unwrap();
        let traffic = meter.page_traffic();
        assert_eq!(traffic.cow_pages, 1);
        assert_eq!(traffic.cow_bytes, pool_bytes / 2);
        assert_eq!(traffic.snapshot_pages, 0);
        assert_eq!(traffic.peak_store_bytes, pool_bytes);
        assert_eq!(ledger.used(Tier::Host), pool_bytes);
        assert_eq!(cache.page_table.free_count(Device::Gpu(0)), free_before - 1);
        assert_eq!(
            cache.page_table.stats().allocations,
            stats_before.allocations + 1
        );
        assert_eq!(cache.resident_bytes(), resident_before + pool_bytes / 2);
        assert_eq!(cache.page_table.pages[&shared].ref_count, 1);
        assert_eq!(
            cache.materialize_sequence(source).unwrap().layers[0].key,
            [1., 2., 3., 4.]
        );
        assert_eq!(
            cache.materialize_sequence(forked).unwrap().layers[0].value,
            [11., 12., 13., 14., 15., 16., 17., 18.]
        );
        drop(cache);
        assert_eq!(ledger.used(Tier::Host), 0);
    }

    fn governed_tracked_cow(
        fail_copy: bool,
    ) -> (
        PagedKvCache,
        SequenceId,
        Arc<nxrt_memory_governor::LeaseLedger>,
        u64,
        Arc<AtomicU64>,
        Arc<AtomicU64>,
    ) {
        use nxrt_memory_api::Tier;
        use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};

        let config = PageTensorConfig {
            page_size: 2,
            ..small_config(KvDType::F32)
        };
        let layer_configs = vec![LayerTensorConfig::new(config.num_kv_heads, config.head_dim)];
        let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
        let pool_bytes = PageTable::planned_pool_bytes(2, 2, &layer_configs, Some(&quant));
        let page_bytes = pool_bytes / 2;
        // Permit only the reusable destination's rollback snapshot.
        let ledger = LeaseLedger::new(0, pool_bytes + page_bytes, 0);
        let governor = LedgerGovernor::new(Arc::clone(&ledger));
        let mut cache = PagedKvCache::new_leased(
            2,
            quant,
            layer_configs,
            2,
            &governor,
            Tier::Host,
            HolderId::new(101),
        )
        .unwrap();
        let source = cache.create_sequence();
        cache
            .append_token_kv(
                source,
                &borrowed_layers(&small_layers([1.0, 2.0, 3.0, 4.0])),
            )
            .unwrap();
        let forked = cache.fork(source, 1).unwrap();
        let shared = cache.page_table.get_sequence(source).unwrap()[0];
        let observed_copy = Arc::new(AtomicU64::new(0));
        let observed_drop = Arc::new(AtomicU64::new(0));
        let fail = Arc::new(AtomicBool::new(false));
        cache
            .page_table
            .set_migration_factory(Arc::new(LeaseTrackedFactory {
                ledger: Arc::clone(&ledger),
                observed_copy_used: Arc::clone(&observed_copy),
                observed_snapshot_drop_used: Arc::clone(&observed_drop),
                fail_copy: Arc::clone(&fail),
            }));
        cache
            .page_table
            .migrate_page(shared, Device::Gpu(1))
            .unwrap();
        observed_copy.store(0, Ordering::Relaxed);
        observed_drop.store(0, Ordering::Relaxed);
        fail.store(fail_copy, Ordering::Relaxed);
        (
            cache,
            forked,
            ledger,
            pool_bytes,
            observed_copy,
            observed_drop,
        )
    }

    #[test]
    fn cow_borrows_the_source_with_only_one_rollback_page_of_headroom() {
        use nxrt_memory_api::Tier;

        let (mut cache, forked, ledger, baseline, observed_copy, observed_drop) =
            governed_tracked_cow(false);
        cache
            .append_token_kv(
                forked,
                &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
            )
            .unwrap();
        assert_eq!(
            observed_copy.load(Ordering::Relaxed),
            baseline + baseline / 2
        );
        assert_eq!(observed_drop.load(Ordering::Relaxed), 0);
        assert_eq!(cache.pool_lease_bytes(), Some(baseline));
        assert_eq!(ledger.used(Tier::Host), baseline);
    }

    #[test]
    fn cow_holds_credit_until_the_displaced_free_page_snapshot_drops() {
        use nxrt_memory_api::Tier;
        let (mut cache, forked, ledger, baseline, _, observed_drop) = governed_tracked_cow(false);
        // Route the free destination through the tracking factory as well.
        let target = cache.page_table.allocate(Device::Gpu(0)).unwrap();
        cache
            .page_table
            .migrate_page(target, Device::Gpu(1))
            .unwrap();
        cache
            .page_table
            .migrate_page(target, Device::Gpu(0))
            .unwrap();
        cache.page_table.free(target);
        assert_eq!(observed_drop.load(Ordering::Relaxed), 0);
        cache
            .append_token_kv(forked, &borrowed_layers(&small_layers([5., 6., 7., 8.])))
            .unwrap();
        assert_eq!(cache.page_table.get_sequence(forked).unwrap(), &[target]);
        assert_eq!(
            observed_drop.load(Ordering::Relaxed),
            baseline + baseline / 2
        );
        assert_eq!(ledger.used(Tier::Host), baseline);
        let full = cache.materialize_sequence(forked).unwrap();
        assert_eq!(full.layers[0].key, [1., 2., 3., 4., 5., 6., 7., 8.]);
        assert_eq!(
            full.layers[0].value,
            [11., 12., 13., 14., 15., 16., 17., 18.]
        );
    }

    #[test]
    fn failed_cow_keeps_the_borrowed_source_and_releases_rollback_credit() {
        use nxrt_memory_api::Tier;

        let (mut cache, forked, ledger, baseline, observed_copy, observed_drop) =
            governed_tracked_cow(true);
        let shared = cache.page_table.get_sequence(forked).unwrap()[0];
        let free = *cache
            .page_table
            .pages
            .keys()
            .find(|&&p| p != shared)
            .unwrap();
        let generation = cache.page_table.pages[&free].allocation_generation();
        assert!(matches!(
            cache.append_token_kv(
                forked,
                &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
            ),
            Err(KvError::PageStoreCopyUnsupported { .. })
        ));
        let restored = &cache.page_table.pages[&free];
        assert_eq!(restored.allocation_generation(), generation);
        assert_eq!(restored.ref_count, 0);
        assert!(restored.host_view().unwrap().data.iter().all(|&x| x == 0.));
        assert_eq!(cache.page_table.pages[&shared].ref_count, 2);
        assert_eq!(
            cache.materialize_sequence(forked).unwrap().layers[0].key,
            [1., 2., 3., 4.]
        );
        assert_eq!(
            observed_copy.load(Ordering::Relaxed),
            baseline + baseline / 2
        );
        assert_eq!(observed_drop.load(Ordering::Relaxed), 0);
        assert_eq!(ledger.used(Tier::Host), baseline);
        assert_eq!(cache.len(forked).unwrap(), 1);
    }

    #[test]
    fn cow_pressure_refusal_happens_before_tracked_snapshot_clone() {
        use nxrt_memory_api::Tier;

        let (mut cache, forked, ledger, baseline, observed_copy, observed_drop) =
            governed_tracked_cow(false);
        ledger.set_limit(Tier::Host, baseline + baseline / 2 - 1);

        assert!(matches!(
            cache.append_token_kv(
                forked,
                &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
            ),
            Err(KvError::MigrationPressure(_))
        ));
        assert_eq!(observed_copy.load(Ordering::Relaxed), 0);
        assert_eq!(observed_drop.load(Ordering::Relaxed), 0);
        assert_eq!(ledger.used(Tier::Host), baseline);
        assert_eq!(cache.len(forked).unwrap(), 1);
    }

    #[test]
    fn boundary_appends_charge_each_new_page_until_pool_drop() {
        use nxrt_memory_api::Tier;
        use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};

        // One hot slot. Each new backing needs a lasting grant, plus
        // temporary space for the previous page's migration.
        let bytes = 2 * 4 * size_of::<f32>() as u64;
        let ledger = LeaseLedger::new(0, bytes * 4, 0);
        let governor = LedgerGovernor::new(Arc::clone(&ledger));
        let mut cache = PagedKvCache::new_leased(
            1,
            KvQuantConfig::homogeneous(KvDType::F32, 1),
            vec![LayerTensorConfig::new(1, 4)],
            1,
            &governor,
            Tier::Host,
            HolderId::new(104),
        )
        .unwrap();
        let seq = cache.create_sequence();
        let data = small_layers([1., 2., 3., 4.]);
        let rows = borrowed_layers(&data);
        for count in 1..=3 {
            cache.append_token_kv(seq, &rows).unwrap();
            assert_eq!(cache.page_table.pool_bytes(), bytes * count);
            assert_eq!(cache.pool_lease_bytes(), Some(bytes * count));
            assert_eq!(ledger.used(Tier::Host), bytes * count);
        }
        let stats = cache.page_table.stats();
        assert!(matches!(
            cache.append_token_kv(seq, &rows),
            Err(KvError::OutOfMemory { .. })
        ));
        assert_eq!(cache.len(seq).unwrap(), 3);
        assert_eq!(cache.page_table.stats().hot_evictions, stats.hot_evictions);
        assert_eq!(
            cache.page_table.stats().allocation_failures,
            stats.allocation_failures + 1
        );
        assert_eq!(cache.page_table.pool_bytes(), bytes * 3);
        assert_eq!(ledger.used(Tier::Host), bytes * 3);

        // Moving the victim separately releases its temporary credit.
        // The last page can now be admitted without a concurrent migration.
        cache.page_table.evict_lru_hot(None).unwrap();
        cache.append_token_kv(seq, &rows).unwrap();
        assert_eq!(cache.pool_lease_bytes(), Some(bytes * 4));
        assert_eq!(ledger.used(Tier::Host), bytes * 4);
        assert!(cache.append_token_kv(seq, &rows).is_err());
        assert_eq!(cache.len(seq).unwrap(), 4);
        assert_eq!(cache.page_table.pool_bytes(), bytes * 4);

        // Even at the hard limit an existing free slot needs no new grant.
        cache.remove(seq).unwrap();
        let other = cache.create_sequence();
        cache.append_token_kv(other, &rows).unwrap();
        assert_eq!(cache.page_table.total_pages(), 4);
        assert_eq!(ledger.used(Tier::Host), bytes * 4);
        drop(cache);
        assert_eq!(ledger.used(Tier::Host), 0);
    }

    #[test]
    fn cow_persistent_growth_is_absorbed_into_pool_lease() {
        use nxrt_memory_api::Tier;
        use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};

        let config = PageTensorConfig {
            page_size: 2,
            ..small_config(KvDType::F32)
        };
        let layer_configs = vec![LayerTensorConfig::new(config.num_kv_heads, config.head_dim)];
        let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
        let page_bytes = PageTable::planned_pool_bytes(2, 1, &layer_configs, Some(&quant));
        let ledger = LeaseLedger::new(0, page_bytes * 5, 0);
        let governor = LedgerGovernor::new(Arc::clone(&ledger));
        let mut cache = PagedKvCache::new_leased(
            2,
            quant,
            layer_configs,
            1,
            &governor,
            Tier::Host,
            HolderId::new(102),
        )
        .unwrap();
        let source = cache.create_sequence();
        cache
            .append_token_kv(
                source,
                &borrowed_layers(&small_layers([1.0, 2.0, 3.0, 4.0])),
            )
            .unwrap();
        let forked = cache.fork(source, 1).unwrap();

        cache
            .append_token_kv(
                forked,
                &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
            )
            .unwrap();

        assert_eq!(cache.pool_lease_bytes(), Some(page_bytes * 2));
        assert_eq!(ledger.used(Tier::Host), page_bytes * 2);
        assert_eq!(cache.page_table.total_pages(), 2);
    }

    #[test]
    fn repeated_cow_growth_accumulates_exact_persistent_pool_bytes() {
        use nxrt_memory_api::Tier;
        use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};

        const GROWTHS: usize = 3;
        let config = PageTensorConfig {
            page_size: 4,
            ..small_config(KvDType::F32)
        };
        let layer_configs = vec![LayerTensorConfig::new(config.num_kv_heads, config.head_dim)];
        let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
        let page_bytes = PageTable::planned_pool_bytes(4, 1, &layer_configs, Some(&quant));
        let ledger = LeaseLedger::new(0, page_bytes * (GROWTHS as u64 + 4), 0);
        let governor = LedgerGovernor::new(Arc::clone(&ledger));
        let mut cache = PagedKvCache::new_leased(
            4,
            quant,
            layer_configs,
            1,
            &governor,
            Tier::Host,
            HolderId::new(103),
        )
        .unwrap();
        let source = cache.create_sequence();
        cache
            .append_token_kv(
                source,
                &borrowed_layers(&small_layers([1.0, 2.0, 3.0, 4.0])),
            )
            .unwrap();
        let forks = (0..GROWTHS)
            .map(|_| cache.fork(source, 1).unwrap())
            .collect::<Vec<_>>();

        for (index, forked) in forks.into_iter().enumerate() {
            cache
                .append_token_kv(
                    forked,
                    &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
                )
                .unwrap();
            let expected = page_bytes * (index as u64 + 2);
            assert_eq!(cache.pool_lease_bytes(), Some(expected));
            assert_eq!(ledger.used(Tier::Host), expected);
        }
    }

    #[test]
    fn failed_cow_growth_releases_persistent_preflight_after_page_drop() {
        use nxrt_memory_api::Tier;
        use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};

        let config = PageTensorConfig {
            page_size: 2,
            ..small_config(KvDType::F32)
        };
        let layer_configs = vec![LayerTensorConfig::new(config.num_kv_heads, config.head_dim)];
        let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
        let page_bytes = PageTable::planned_pool_bytes(2, 1, &layer_configs, Some(&quant));
        let ledger = LeaseLedger::new(0, page_bytes * 5, 0);
        let governor = LedgerGovernor::new(Arc::clone(&ledger));
        let mut cache = PagedKvCache::new_leased(
            2,
            quant,
            layer_configs,
            1,
            &governor,
            Tier::Host,
            HolderId::new(104),
        )
        .unwrap();
        let source = cache.create_sequence();
        cache
            .append_token_kv(
                source,
                &borrowed_layers(&small_layers([1.0, 2.0, 3.0, 4.0])),
            )
            .unwrap();
        let forked = cache.fork(source, 1).unwrap();
        let shared = cache.page_table.get_sequence(source).unwrap()[0];
        let observed_copy = Arc::new(AtomicU64::new(0));
        let observed_drop = Arc::new(AtomicU64::new(0));
        let fail = Arc::new(AtomicBool::new(false));
        cache
            .page_table
            .set_migration_factory(Arc::new(LeaseTrackedFactory {
                ledger: Arc::clone(&ledger),
                observed_copy_used: observed_copy,
                observed_snapshot_drop_used: observed_drop,
                fail_copy: Arc::clone(&fail),
            }));
        cache
            .page_table
            .migrate_page(shared, Device::Gpu(1))
            .unwrap();
        fail.store(true, Ordering::Relaxed);

        assert!(
            cache
                .append_token_kv(
                    forked,
                    &borrowed_layers(&small_layers([5.0, 6.0, 7.0, 8.0])),
                )
                .is_err()
        );
        assert_eq!(cache.pool_lease_bytes(), Some(page_bytes));
        assert_eq!(ledger.used(Tier::Host), page_bytes);
        assert_eq!(cache.page_table.total_pages(), 1);
        assert_eq!(cache.len(forked).unwrap(), 1);
    }

    #[test]
    fn tiered_eviction_moves_lru_hot_page_to_cold_and_preserves_f32_data() {
        let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::F32), 2);
        let seq = cache.create_sequence();
        let t0 = small_layers([1.0, 2.0, 3.0, 4.0]);
        let t1 = small_layers([5.0, 6.0, 7.0, 8.0]);
        let t2 = small_layers([9.0, 10.0, 11.0, 12.0]);

        cache.append_token_kv(seq, &borrowed_layers(&t0)).unwrap();
        cache.append_token_kv(seq, &borrowed_layers(&t1)).unwrap();
        let first_page = cache.page_table.get_sequence(seq).unwrap()[0];
        assert_eq!(cache.page_table.hot_used_count(), 2);

        cache.append_token_kv(seq, &borrowed_layers(&t2)).unwrap();

        assert_eq!(cache.page_table.pages[&first_page].residency(), Device::Cpu);
        assert_eq!(cache.page_table.hot_used_count(), 2);
        let materialized = cache.materialize_sequence(seq).unwrap();
        assert_eq!(
            materialized.layers[0].key,
            [
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0
            ]
        );
        assert_eq!(
            materialized.layers[0].value,
            [
                11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0
            ]
        );
    }

    #[test]
    fn tiered_prefetch_promotes_cold_page_and_evicts_another_lru_hot_page() {
        let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::F32), 2);
        let seq = cache.create_sequence();
        for base in [1.0, 5.0, 9.0] {
            let token = small_layers([base, base + 1.0, base + 2.0, base + 3.0]);
            cache
                .append_token_kv(seq, &borrowed_layers(&token))
                .unwrap();
        }
        let pages = cache.page_table.get_sequence(seq).unwrap().to_vec();
        assert_eq!(cache.page_table.pages[&pages[0]].residency(), Device::Cpu);
        assert_eq!(cache.prefetch(seq, 0, 1).unwrap(), 1);

        assert_eq!(
            cache.page_table.pages[&pages[0]].residency(),
            Device::Gpu(0)
        );
        assert_eq!(cache.page_table.hot_used_count(), 2);
        assert!(
            pages[1..]
                .iter()
                .any(|page_id| cache.page_table.pages[page_id].residency() == Device::Cpu)
        );
    }

    #[test]
    fn prefetch_requires_the_whole_range_to_fit_and_be_backed() {
        let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::F32), 2);
        let seq = cache.create_sequence();
        cache.append(seq, 3).unwrap();
        let pages = cache.page_table.get_sequence(seq).unwrap().to_vec();
        let evictions = cache.page_table.stats().hot_evictions;
        assert!(matches!(
            cache.prefetch(seq, 0, 3),
            Err(KvError::OutOfMemory {
                needed: 3,
                available: 2
            })
        ));
        assert_eq!(cache.page_table.stats().hot_evictions, evictions);
        assert_eq!(cache.page_table.pages[&pages[0]].residency(), Device::Cpu);
        // Page one is older than page two but belongs to the requested range.
        assert_eq!(cache.prefetch(seq, 0, 2).unwrap(), 1);
        assert_eq!(cache.page_table.pages[&pages[2]].residency(), Device::Cpu);
        assert_eq!(cache.prefetch(seq, 0, 2).unwrap(), 0);
        assert_eq!(cache.page_table.evict_lru_hot(None).unwrap(), pages[0]);
        cache.page_table.sequences.get_mut(&seq).unwrap().pop();
        assert!(matches!(
            cache.materialize_sequence_promoting(seq),
            Err(KvError::InvalidTensorShape(_))
        ));
        assert!(matches!(
            cache.materialize_sequence(seq),
            Err(KvError::InvalidTensorShape(_))
        ));
        assert!(matches!(
            cache.prefetch(seq, 2, 3),
            Err(KvError::InvalidTensorShape(_))
        ));
    }

    #[test]
    fn prefetch_includes_pinned_sinks_and_rejects_the_evicted_gap() {
        let mut cache = PagedKvCache::new_with_tensor_config(config(), 5);
        let seq = cache.create_sequence();
        for i in 0..9 {
            cache
                .append_token_kv(seq, &borrowed_layers(&layers(i as f32)))
                .unwrap();
        }
        cache.apply_sliding_window_with_sinks(seq, 3, 2).unwrap();
        let expected = cache.materialize_sequence(seq).unwrap();
        assert_eq!(cache.preempt_sequence(seq).unwrap(), 3);
        assert!(matches!(
            cache.prefetch(seq, 1, 7),
            Err(KvError::PositionEvicted {
                position: 2,
                retained_start: 6
            })
        ));
        assert_eq!(cache.sequence_hot_pages(seq), 0);
        assert_eq!(cache.prefetch(seq, 0, 2).unwrap(), 1);
        assert_eq!(cache.preempt_sequence(seq).unwrap(), 1);
        assert_eq!(cache.materialize_sequence_promoting(seq).unwrap(), expected);
        assert_eq!(cache.sequence_hot_pages(seq), 3);
    }

    #[test]
    fn tiered_lru_evicts_least_recently_accessed_hot_page() {
        let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::F32), 2);
        let seq = cache.create_sequence();
        let t0 = small_layers([1.0, 1.1, 1.2, 1.3]);
        let t1 = small_layers([2.0, 2.1, 2.2, 2.3]);
        let t2 = small_layers([3.0, 3.1, 3.2, 3.3]);
        cache.append_token_kv(seq, &borrowed_layers(&t0)).unwrap();
        cache.append_token_kv(seq, &borrowed_layers(&t1)).unwrap();
        let pages = cache.page_table.get_sequence(seq).unwrap().to_vec();

        cache.write_token_kv(seq, 0, &borrowed_layers(&t0)).unwrap();
        cache.append_token_kv(seq, &borrowed_layers(&t2)).unwrap();

        assert_eq!(
            cache.page_table.pages[&pages[0]].residency(),
            Device::Gpu(0)
        );
        assert_eq!(cache.page_table.pages[&pages[1]].residency(), Device::Cpu);
    }

    #[test]
    fn half_pages_store_two_bytes_per_element_without_scales() {
        let config = small_config(KvDType::F16);
        let mut cache = PagedKvCache::new_with_tensor_config(config, 2);
        let seq = cache.create_sequence();
        let token = small_layers([1.0003, -0.003, 0.75, 65504.]);
        cache
            .append_token_kv(seq, &borrowed_layers(&token))
            .unwrap();
        let page = &cache.page_table.pages[&cache.page_table.get_sequence(seq).unwrap()[0]];
        let view = page.host_view().unwrap();
        assert!(view.data.is_empty() && view.quant_scales.is_empty());
        assert_eq!(view.f16_data.len(), config.f32_len_per_page());
        assert_eq!(page.allocated_bytes(), 2 * config.f32_len_per_page() as u64);
        let materialized = cache.materialize_sequence(seq).unwrap();
        let rounded = |v: &[f32]| {
            v.iter()
                .map(|&x| half::f16::from_f32(x).to_f32())
                .collect::<Vec<_>>()
        };
        for (layer, (key, value)) in materialized.layers.iter().zip(&token) {
            assert_eq!(layer.key, rounded(key));
            assert_eq!(layer.value, rounded(value));
        }
    }

    #[test]
    fn int8_quantize_dequantize_round_trip_is_within_tolerance() {
        let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::Int8), 2);
        let seq = cache.create_sequence();
        let token = small_layers([-1.0, -0.25, 0.25, 1.0]);

        cache
            .append_token_kv(seq, &borrowed_layers(&token))
            .unwrap();

        let page_id = cache.page_table.get_sequence(seq).unwrap()[0];
        let page = &cache.page_table.pages[&page_id];
        let storage = page.host_view().expect("host store");
        assert!(storage.data.is_empty());
        assert_eq!(
            storage.quantized_data.len(),
            small_config(KvDType::Int8).f32_len_per_page()
        );
        let materialized = cache.materialize_sequence(seq).unwrap();
        assert_close(&materialized.layers[0].key, &token[0].0, 0.05);
        assert_close(&materialized.layers[0].value, &token[0].1, 0.05);
    }

    #[test]
    fn fp8_e4m3fn_round_trip_uses_per_component_head_scales() {
        let config = two_head_config(KvDType::Fp8E4M3Fn);
        let mut cache = PagedKvCache::new_with_tensor_config(config, 1);
        let seq = cache.create_sequence();
        let token = vec![(
            vec![-1.0, -0.3, 0.3, 1.0, -100.0, -30.0, 30.0, 100.0],
            vec![-2.0, -0.6, 0.6, 2.0, -200.0, -60.0, 60.0, 200.0],
        )];

        cache
            .append_token_kv(seq, &borrowed_layers(&token))
            .unwrap();

        let page_id = cache.page_table.get_sequence(seq).unwrap()[0];
        let page = &cache.page_table.pages[&page_id];
        let storage = page.host_view().expect("host store");
        assert!(storage.data.is_empty());
        assert!(storage.quantized_data.is_empty());
        assert_eq!(storage.fp8_data.len(), config.f32_len_per_page());
        assert_eq!(storage.quant_scales.len(), 4);
        assert_close(
            storage.quant_scales,
            &[1.0 / 448.0, 100.0 / 448.0, 2.0 / 448.0, 200.0 / 448.0],
            1.0e-7,
        );

        let materialized = cache.materialize_sequence(seq).unwrap();
        assert_close(
            &materialized.layers[0].key,
            &[
                -1.0,
                -0.285_714_3,
                0.285_714_3,
                1.0,
                -100.0,
                -28.571_43,
                28.571_43,
                100.0,
            ],
            1.0e-5,
        );
        assert_close(
            &materialized.layers[0].value,
            &[
                -2.0,
                -0.571_428_6,
                0.571_428_6,
                2.0,
                -200.0,
                -57.142_86,
                57.142_86,
                200.0,
            ],
            1.0e-5,
        );
    }

    #[test]
    fn fp8_e5m2_round_trip_is_within_format_error_bound() {
        let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::Fp8E5M2), 1);
        let seq = cache.create_sequence();
        let token = small_layers([-1.0, -0.3, 0.3, 1.0]);

        cache
            .append_token_kv(seq, &borrowed_layers(&token))
            .unwrap();

        let materialized = cache.materialize_sequence(seq).unwrap();
        assert_close(
            &materialized.layers[0].key,
            &[-1.0, -0.285_714_3, 0.285_714_3, 1.0],
            1.0e-6,
        );
        assert_close(
            &materialized.layers[0].value,
            &[9.428_572, 9.428_572, 11.0, 11.0],
            1.0e-5,
        );
    }

    #[test]
    fn scaled_kv_keeps_finite_extremes_through_fork_and_restore() {
        let tiny = f32::from_bits(1);
        let small = [0., tiny, -tiny, 0.];
        let large = [0., f32::MAX, -f32::MAX, 0.];
        for dtype in [KvDType::Int8, KvDType::Fp8E4M3Fn, KvDType::Fp8E5M2] {
            let config = PageTensorConfig {
                page_size: 2,
                ..small_config(dtype)
            };
            let mut cache = PagedKvCache::new_with_tensor_config(config, 3);
            let seq = cache.create_sequence();
            let row = LayerKv {
                key: &small,
                value: &large,
            };
            cache.append_token_kv(seq, &[row]).unwrap();
            let child = cache.fork(seq, 1).unwrap();
            cache
                .append_token_kv(
                    child,
                    &[LayerKv {
                        key: &large,
                        value: &small,
                    }],
                )
                .unwrap();
            assert_eq!(cache.preempt_sequence(child).unwrap(), 1);
            assert_eq!(cache.restore_sequence(child).unwrap(), 1);
            let page = cache.page_table.get_sequence(child).unwrap()[0];
            let view = cache.page_table.pages()[&page].host_view().unwrap();
            assert!(
                view.quant_scales.iter().all(|s| s.is_finite() && *s > 0.),
                "{dtype:?}: {:?}",
                view.quant_scales
            );
            let parent = cache.materialize_sequence(seq).unwrap();
            let restored = cache.materialize_sequence(child).unwrap();
            let before = &parent.layers[0];
            let after = &restored.layers[0];
            assert_eq!(before.key, small, "{dtype:?}");
            assert_eq!(after.key[..4], before.key);
            assert_eq!(after.value[..4], before.value);
            assert_eq!(after.value[4..], small);
            assert_eq!(after.key[4..], before.value);
            // At the largest finite input a scale can round up. Moving it
            // down one representable step must still preserve the peak.
            for (&actual, expected) in before.value.iter().zip(large) {
                assert!(
                    actual.is_finite()
                        && (actual - expected).abs() <= expected.abs() * f32::EPSILON,
                    "{dtype:?} reconstructed {expected} as {actual}"
                );
            }
        }
    }

    #[test]
    fn precision_floors_preserve_range_and_mantissa_across_page_moves() {
        let config = small_config(KvDType::F16);
        let policy = KvQuantPolicy {
            key: KvComponentPolicy {
                per_layer: vec![LayerPrecisionRule {
                    layers: vec![-1],
                    min_precision: KvDType::BF16,
                }],
                ..Default::default()
            },
            ..Default::default()
        };
        let mut cache = PagedKvCache::new_with_quant_policy(config, &policy, 2).unwrap();
        let seq = cache.create_sequence();
        // The first value needs more mantissa than BF16. The second
        // exceeds the finite range of F16. Both are exactly representable in F32.
        let key = [1.000_976_6, 131_072., -1.000_976_6, -131_072.];
        let value = [0.1, 0.2, 0.3, 0.4];
        cache
            .append_token_kv(
                seq,
                &[LayerKv {
                    key: &key,
                    value: &value,
                }],
            )
            .unwrap();
        assert_eq!(cache.preempt_sequence(seq).unwrap(), 1);
        assert_eq!(cache.restore_sequence(seq).unwrap(), 1);
        let restored = cache.materialize_sequence(seq).unwrap();
        assert_eq!(restored.layers[0].key, key);
        assert_eq!(
            restored.layers[0].value,
            value.map(|v| half::f16::from_f32(v).to_f32())
        );
        assert_eq!(cache.page_table.bytes_per_page(), 4 * (4 + 2));
    }

    #[test]
    fn precision_floors_preserve_mixed_sources_unless_explicitly_replaced() {
        use KvDType::*;
        let source = KvQuantConfig::paired(BF16, Fp8E4M3FnUnit, 2);
        assert_eq!(
            source
                .clone()
                .with_policy(&KvQuantPolicy::default())
                .unwrap(),
            source
        );
        let policy = KvQuantPolicy {
            key: KvComponentPolicy {
                default: Some((Int8, crate::KvErrorBound::EXACT)),
                per_layer: vec![LayerPrecisionRule {
                    layers: vec![-1],
                    min_precision: F32,
                }],
            },
            ..Default::default()
        };
        let plan = source.with_policy(&policy).unwrap();
        assert_eq!(
            plan.layer(0).unwrap(),
            crate::LayerKvDType {
                key: Int8,
                value: Fp8E4M3FnUnit
            }
        );
        assert_eq!(
            plan.layer(1).unwrap(),
            crate::LayerKvDType {
                key: F32,
                value: Fp8E4M3FnUnit
            }
        );
    }

    #[test]
    fn precision_floors_are_independent_of_order_and_scale_convention() {
        use KvDType::*;
        let resolve = |first, second| {
            let policy = KvQuantPolicy {
                key: KvComponentPolicy {
                    per_layer: [first, second]
                        .into_iter()
                        .map(|min_precision| LayerPrecisionRule {
                            layers: vec![0],
                            min_precision,
                        })
                        .collect(),
                    ..Default::default()
                },
                ..Default::default()
            };
            KvQuantConfig::homogeneous(Fp8E4M3FnUnit, 1)
                .with_policy(&policy)
                .unwrap()
                .layer(0)
                .unwrap()
        };
        for (a, b, expected) in [
            (F16, BF16, F32),
            (Fp8E4M3FnUnit, Fp8E4M3Fn, F32),
            (Fp8E5M2, Fp8E4M3Fn, F32),
            (Fp8E4M3FnUnit, F16, F16),
            (BF16, BF16, BF16),
        ] {
            let resolved = resolve(a, b);
            assert_eq!(resolved, resolve(b, a), "{a:?} and {b:?}");
            assert_eq!(resolved.key, expected);
            assert_eq!(resolved.value, Fp8E4M3FnUnit);
        }
    }

    #[test]
    fn runtime_precision_policy_honors_overrides_and_high_precision_layers() {
        let policy = KvQuantPolicy {
            key: KvComponentPolicy {
                default: Some((KvDType::Fp8E5M2, crate::KvErrorBound::EXACT)),
                per_layer: vec![LayerPrecisionRule {
                    layers: vec![1],
                    min_precision: KvDType::F32,
                }],
            },
            value: KvComponentPolicy::default(),
            high_precision_layers: vec![0, -1],
            quantization_axis: KvQuantAxis::PerToken,
        };

        let quant = KvQuantConfig::homogeneous(KvDType::Fp8E4M3Fn, 4)
            .with_policy(&policy)
            .unwrap();
        assert_eq!(
            quant.layer(0),
            Some(crate::LayerKvDType {
                key: KvDType::F32,
                value: KvDType::F32,
            })
        );
        assert_eq!(
            quant.layer(1),
            Some(crate::LayerKvDType {
                key: KvDType::F32,
                value: KvDType::Fp8E4M3Fn,
            })
        );
        assert_eq!(
            quant.layer(2),
            Some(crate::LayerKvDType {
                key: KvDType::Fp8E5M2,
                value: KvDType::Fp8E4M3Fn,
            })
        );
        assert_eq!(
            quant.layer(3),
            Some(crate::LayerKvDType {
                key: KvDType::F32,
                value: KvDType::F32,
            })
        );
        assert_eq!(
            KvDType::from_metadata_name("float16").unwrap(),
            KvDType::F16
        );
    }

    #[test]
    fn high_precision_layer_storage_bypasses_fp8_quantization() {
        let config = PageTensorConfig {
            num_layers: 2,
            num_kv_heads: 1,
            head_dim: 4,
            page_size: 1,
            dtype: KvDType::Fp8E4M3Fn,
        };
        let policy = KvQuantPolicy {
            high_precision_layers: vec![1],
            ..KvQuantPolicy::default()
        };
        let mut cache = PagedKvCache::new_with_quant_policy(config, &policy, 1).unwrap();
        let seq = cache.create_sequence();
        let token = vec![
            (vec![0.1, 0.2, 0.3, 0.4], vec![1.1, 1.2, 1.3, 1.4]),
            (vec![10.1, 10.2, 10.3, 10.4], vec![11.1, 11.2, 11.3, 11.4]),
        ];

        cache
            .append_token_kv(seq, &borrowed_layers(&token))
            .unwrap();

        let page_id = cache.page_table.get_sequence(seq).unwrap()[0];
        let page = &cache.page_table.pages[&page_id];
        let storage = page.host_view().expect("host store");
        assert_eq!(storage.data.len(), 8);
        assert_eq!(storage.fp8_data.len(), 8);
        let materialized = cache.materialize_sequence(seq).unwrap();
        assert_eq!(materialized.layers[1].key, token[1].0);
        assert_eq!(materialized.layers[1].value, token[1].1);
        assert_close(&materialized.layers[0].key, &token[0].0, 0.025);
        assert_close(&materialized.layers[0].value, &token[0].1, 0.1);
    }

    #[test]
    fn int8_quantized_append_materialize_across_pages() {
        let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::Int8), 1);
        let seq = cache.create_sequence();
        let tokens = [
            small_layers([0.0, 0.2, 0.4, 0.6]),
            small_layers([0.8, 1.0, 1.2, 1.4]),
        ];
        for token in &tokens {
            cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
        }

        let pages = cache.page_table.get_sequence(seq).unwrap();
        assert_eq!(pages.len(), 2);
        assert!(
            pages
                .iter()
                .any(|id| cache.page_table.pages[id].residency() == Device::Cpu)
        );
        let materialized = cache.materialize_sequence(seq).unwrap();
        let expected_key = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4];
        let expected_value = [10.0, 10.2, 10.4, 10.6, 10.8, 11.0, 11.2, 11.4];
        assert_close(&materialized.layers[0].key, &expected_key, 0.05);
        assert_close(&materialized.layers[0].value, &expected_value, 0.05);
    }

    fn full_page_config(dtype: KvDType, page_size: usize) -> PageTensorConfig {
        PageTensorConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 4,
            page_size,
            dtype,
        }
    }

    /// Sixteen tokens whose per-token magnitude spans six orders of magnitude.
    /// Token 0 deliberately carries `1.061` in its first channel — the value Chew
    /// showed drifting under the old dequantize-whole-page / requantize-whole-page
    /// append. With a single page-wide scale driven by the largest token, token 0
    /// collapses toward zero (~100% error); per-token scales keep it exact.
    fn spread_magnitude_tokens() -> Vec<Vec<(Vec<f32>, Vec<f32>)>> {
        (0..16)
            .map(|i| {
                let magnitude = if i == 0 { 1.061 } else { 2.0_f32.powi(i + 6) };
                let key = vec![
                    magnitude,
                    magnitude * 0.9,
                    -magnitude * 0.8,
                    magnitude * 0.95,
                ];
                let value = vec![
                    magnitude * 1.1,
                    -magnitude,
                    magnitude * 0.85,
                    magnitude * 0.7,
                ];
                vec![(key, value)]
            })
            .collect()
    }

    fn assert_relative_error_bounded(actual: &[f32], expected: &[f32], max_relative: f32) {
        assert_eq!(actual.len(), expected.len());
        for (idx, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let relative = if *expected == 0.0 {
                actual.abs()
            } else {
                (actual - expected).abs() / expected.abs()
            };
            assert!(
                relative <= max_relative,
                "idx {idx}: actual {actual}, expected {expected}, relative {relative}, bound {max_relative}"
            );
        }
    }

    /// Regression test for the fp8 page-scaling bug: filling a whole multi-token
    /// page must not requantize tokens that were already stored. This is the test
    /// the previous `page_size = 1` fp8 tests could never exercise.
    #[test]
    fn fp8_full_page_never_requantizes_previously_stored_tokens() {
        let config = full_page_config(KvDType::Fp8E4M3Fn, 16);
        let mut cache = PagedKvCache::new_with_tensor_config(config, 2);
        let seq = cache.create_sequence();
        let tokens = spread_magnitude_tokens();
        for token in &tokens {
            cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
        }
        // A single physical page holds the entire sequence.
        assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 1);
        let materialized = cache.materialize_sequence(seq).unwrap();

        // Every entry stays within a single E4M3 round-trip (3 mantissa bits ->
        // <=6.25% per normal value); the old code drove token 0 to ~33% error.
        let mut expected_key = Vec::new();
        let mut expected_value = Vec::new();
        for token in &tokens {
            expected_key.extend_from_slice(&token[0].0);
            expected_value.extend_from_slice(&token[0].1);
        }
        assert_relative_error_bounded(&materialized.layers[0].key, &expected_key, 0.07);
        assert_relative_error_bounded(&materialized.layers[0].value, &expected_value, 0.07);

        // Token 0's `1.061` is preserved, not the 1.41143 the old design produced.
        assert!((materialized.layers[0].key[0] - 1.061).abs() < 0.07);

        // Stronger invariant: a stored token is byte-identical whether or not
        // later tokens were appended, proving stored data is never touched again.
        let mut isolated = PagedKvCache::new_with_tensor_config(config, 2);
        let iso_seq = isolated.create_sequence();
        isolated
            .append_token_kv(iso_seq, &borrowed_layers(&tokens[0]))
            .unwrap();
        let iso = isolated.materialize_sequence(iso_seq).unwrap();
        assert_eq!(
            &materialized.layers[0].key[0..4],
            iso.layers[0].key.as_slice()
        );
        assert_eq!(
            &materialized.layers[0].value[0..4],
            iso.layers[0].value.as_slice()
        );
    }

    /// Same invariant for the int8 path: a full multi-token page keeps every
    /// entry within its per-token error bound and never rewrites stored tokens.
    #[test]
    fn int8_full_page_error_is_bounded_and_stable() {
        let config = full_page_config(KvDType::Int8, 8);
        let mut cache = PagedKvCache::new_with_tensor_config(config, 2);
        let seq = cache.create_sequence();
        let tokens: Vec<_> = (0..8)
            .map(|i| {
                let magnitude = if i == 0 { 1.0 } else { 2.0_f32.powi(i + 8) };
                vec![(
                    vec![
                        magnitude,
                        magnitude * 0.9,
                        -magnitude * 0.8,
                        magnitude * 0.95,
                    ],
                    vec![
                        magnitude * 1.1,
                        -magnitude,
                        magnitude * 0.85,
                        magnitude * 0.7,
                    ],
                )]
            })
            .collect();
        for token in &tokens {
            cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
        }
        assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 1);
        let materialized = cache.materialize_sequence(seq).unwrap();

        let mut expected_key = Vec::new();
        for token in &tokens {
            expected_key.extend_from_slice(&token[0].0);
        }
        // int8 keeps ~7 bits of precision per token -> <1% per entry.
        assert_relative_error_bounded(&materialized.layers[0].key, &expected_key, 0.01);

        let mut isolated = PagedKvCache::new_with_tensor_config(config, 2);
        let iso_seq = isolated.create_sequence();
        isolated
            .append_token_kv(iso_seq, &borrowed_layers(&tokens[0]))
            .unwrap();
        let iso = isolated.materialize_sequence(iso_seq).unwrap();
        assert_eq!(
            &materialized.layers[0].key[0..4],
            iso.layers[0].key.as_slice()
        );
    }

    #[test]
    fn runtime_policy_rejects_per_channel_quantization_axis() {
        let per_channel = KvQuantPolicy {
            quantization_axis: KvQuantAxis::PerChannel,
            ..KvQuantPolicy::default()
        };
        assert!(matches!(
            KvQuantConfig::homogeneous(KvDType::Fp8E4M3Fn, 2).with_policy(&per_channel),
            Err(KvError::UnsupportedQuantizationAxis(axis)) if axis == "per_channel"
        ));

        // per_token, which is the default, remains accepted.
        let per_token = KvQuantPolicy::default();
        assert!(
            KvQuantConfig::homogeneous(KvDType::Fp8E4M3Fn, 2)
                .with_policy(&per_token)
                .is_ok()
        );
    }

    #[test]
    fn tensor_write_rejects_unconfigured_invalid_shape_and_position() {
        let mut unconfigured = PagedKvCache::new(2, 1);
        let seq = unconfigured.create_sequence();
        let token = layers(0.0);
        assert!(matches!(
            unconfigured.append_token_kv(seq, &borrowed_layers(&token)),
            Err(KvError::TensorStorageNotConfigured)
        ));

        let mut cache = PagedKvCache::new_with_tensor_config(config(), 2);
        let seq = cache.create_sequence();
        let missing_layer = &borrowed_layers(&token)[..1];
        assert!(matches!(
            cache.append_token_kv(seq, missing_layer),
            Err(KvError::InvalidTensorShape("wrong number of layers"))
        ));

        let malformed = vec![
            LayerKv {
                key: &[1.0],
                value: &[1.0],
            },
            LayerKv {
                key: &[1.0],
                value: &[1.0],
            },
        ];
        assert!(matches!(
            cache.append_token_kv(seq, &malformed),
            Err(KvError::InvalidTensorShape(_))
        ));
        assert!(matches!(
            cache.write_token_kv(seq, 1, &borrowed_layers(&token)),
            Err(KvError::InvalidPosition {
                position: 1,
                length: 0
            })
        ));
    }

    #[test]
    fn int8_rewrite_after_fork_is_copy_on_write() {
        let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::Int8), 2);
        let source = cache.create_sequence();
        let original = small_layers([-1.0, -0.5, 0.5, 1.0]);
        cache
            .append_token_kv(source, &borrowed_layers(&original))
            .unwrap();
        let forked = cache.fork(source, 1).unwrap();
        let replacement = small_layers([2.0, 3.0, 4.0, 5.0]);

        cache
            .write_token_kv(forked, 0, &borrowed_layers(&replacement))
            .unwrap();

        let source_page = cache.page_table.get_sequence(source).unwrap()[0];
        let forked_page = cache.page_table.get_sequence(forked).unwrap()[0];
        assert_ne!(source_page, forked_page);
        assert_close(
            &cache.materialize_sequence(source).unwrap().layers[0].key,
            &original[0].0,
            0.05,
        );
        assert_close(
            &cache.materialize_sequence(forked).unwrap().layers[0].key,
            &replacement[0].0,
            0.05,
        );
    }

    #[test]
    fn eviction_and_prefetch_cover_empty_and_invalid_ranges() {
        for policy in [
            EvictionPolicy::Lru,
            EvictionPolicy::Priority,
            EvictionPolicy::LayerAware,
        ] {
            let mut cache = PagedKvCache::new(1, 2);
            let seq = cache.create_sequence();
            cache.append(seq, 2).unwrap();
            assert_eq!(cache.evict(policy, 3), 2);
        }

        let mut cache = PagedKvCache::new(2, 1);
        let seq = cache.create_sequence();
        cache.append(seq, 1).unwrap();
        assert_eq!(cache.prefetch(seq, 1, 1).unwrap(), 0);
        assert!(matches!(
            cache.prefetch(seq, 1, 0),
            Err(KvError::InvalidPosition {
                position: 0,
                length: 1
            })
        ));
        assert!(matches!(
            cache.prefetch(seq, 0, 2),
            Err(KvError::InvalidPosition {
                position: 2,
                length: 1
            })
        ));
    }

    #[test]
    fn preempt_then_restore_keeps_kv_bit_identical() {
        let configs = heterogeneous_layer_configs();
        // page_size 2 with 5 tokens spans multiple pages, so preemption must
        // move every backing page — not just the tail.
        let mut cache =
            PagedKvCache::new_with_layer_tensor_configs(2, KvDType::F32, configs.clone(), 8);
        let seq = cache.create_sequence();
        let tokens = (0..5)
            .map(|t| hetero_token(&configs, t))
            .collect::<Vec<_>>();
        for token in &tokens {
            cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
        }
        let before = cache.materialize_sequence(seq).unwrap();
        let page_count = cache.page_table.get_sequence(seq).unwrap().len();
        assert!(page_count > 1, "test should exercise multiple pages");
        assert_eq!(cache.sequence_hot_pages(seq), page_count);

        // Preempt: every exclusively-owned page leaves the hot tier.
        let demoted = cache.preempt_sequence(seq).unwrap();
        assert_eq!(demoted, page_count);
        assert_eq!(cache.sequence_hot_pages(seq), 0);

        // KV is fully readable while cold and byte-identical to before.
        let while_cold = cache.materialize_sequence(seq).unwrap();
        assert_eq!(while_cold, before);

        // Restore: pages return to the hot tier, KV still byte-identical.
        let promoted = cache.restore_sequence(seq).unwrap();
        assert_eq!(promoted, page_count);
        assert_eq!(cache.sequence_hot_pages(seq), page_count);
        let after = cache.materialize_sequence(seq).unwrap();
        assert_eq!(after, before);

        let mut uninterrupted =
            PagedKvCache::new_with_layer_tensor_configs(2, KvDType::F32, configs.clone(), 8);
        let reference = uninterrupted.create_sequence();
        let next = hetero_token(&configs, tokens.len());
        for token in tokens.iter().chain(std::iter::once(&next)) {
            uninterrupted
                .append_token_kv(reference, &borrowed_layers(token))
                .unwrap();
        }
        cache.append_token_kv(seq, &borrowed_layers(&next)).unwrap();
        assert_eq!(
            cache.materialize_sequence(seq).unwrap(),
            uninterrupted.materialize_sequence(reference).unwrap()
        );
    }

    #[test]
    fn preempt_leaves_shared_prefix_pages_resident() {
        let configs = heterogeneous_layer_configs();
        let mut cache =
            PagedKvCache::new_with_layer_tensor_configs(2, KvDType::F32, configs.clone(), 8);
        let seq = cache.create_sequence();
        for token in (0..4).map(|t| hetero_token(&configs, t)) {
            cache
                .append_token_kv(seq, &borrowed_layers(&token))
                .unwrap();
        }
        // Pin the first page as if it were a retained shared prefix.
        let shared_page = cache.page_table.get_sequence(seq).unwrap()[0];
        assert!(cache.page_table.retain(shared_page));

        let hot_before = cache.sequence_hot_pages(seq);
        let demoted = cache.preempt_sequence(seq).unwrap();
        // The shared page stays resident; only the exclusively-owned pages move.
        assert_eq!(demoted, hot_before - 1);
        assert!(matches!(
            cache
                .page_table
                .pages
                .get(&shared_page)
                .unwrap()
                .residency(),
            Device::Gpu(_)
        ));
    }

    #[test]
    fn preempt_and_restore_are_noops_for_empty_sequence() {
        let mut cache = PagedKvCache::new(2, 4);
        let seq = cache.create_sequence();
        assert_eq!(cache.preempt_sequence(seq).unwrap(), 0);
        assert_eq!(cache.restore_sequence(seq).unwrap(), 0);
    }

    #[test]
    fn preempt_unknown_sequence_errors() {
        let mut cache = PagedKvCache::new(2, 4);
        assert!(matches!(
            cache.preempt_sequence(999),
            Err(KvError::SequenceNotFound(999))
        ));
    }

    #[test]
    fn head_token_row_borrows_pages_in_place_across_boundaries() {
        // config(): 2 layers, 2 kv heads, head_dim 3, page_size 2. Appending 5
        // tokens spans 3 pages, so this crosses page boundaries.
        let mut cache = PagedKvCache::new_with_tensor_config(config(), 8);
        let seq = cache.create_sequence();
        for token in 0..5u32 {
            let data = layers(token as f32);
            cache.append_token_kv(seq, &borrowed_layers(&data)).unwrap();
        }

        // Every (layer, kind, head, position) row must equal the value that was
        // written, and must match the materialized dense tensors element for
        // element (the accessor is the zero-copy equivalent of materialize).
        let materialized = cache.materialize_sequence(seq).unwrap();
        assert_eq!(materialized.layers.len(), 2);
        for (layer_idx, geom) in materialized.layers.iter().enumerate() {
            for (kind, dense) in [(KvKind::Key, &geom.key), (KvKind::Value, &geom.value)] {
                let width = geom.geometry.width(kind);
                for head in 0..geom.geometry.num_kv_heads {
                    for position in 0..5 {
                        let row = cache
                            .head_token_row(seq, layer_idx, kind, head, position)
                            .unwrap()
                            .expect("f32 cache yields a contiguous row");
                        let base = (head * 5 + position) * width;
                        assert_eq!(
                            row,
                            &dense[base..base + width],
                            "layer {layer_idx} {kind:?} head {head} pos {position}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn head_token_row_rejects_out_of_range_and_quantized() {
        let mut cache = PagedKvCache::new_with_tensor_config(config(), 8);
        let seq = cache.create_sequence();
        let data = layers(1.0);
        cache.append_token_kv(seq, &borrowed_layers(&data)).unwrap();

        // Position at/after the sequence length is out of range.
        assert!(matches!(
            cache.head_token_row(seq, 0, KvKind::Key, 0, 1),
            Err(KvError::InvalidPosition { position: 1, .. })
        ));

        // A quantized (fp8) component has no contiguous f32 row to borrow.
        let mut quant = PagedKvCache::new_with_layer_quant_config(
            2,
            vec![LayerTensorConfig::new(1, 4)],
            crate::page_table::KvQuantConfig::homogeneous(KvDType::Fp8E4M3Fn, 1),
            8,
        )
        .unwrap();
        let qseq = quant.create_sequence();
        quant
            .append_token_kv(
                qseq,
                &[LayerKv {
                    key: &[1.0, 2.0, 3.0, 4.0],
                    value: &[5.0, 6.0, 7.0, 8.0],
                }],
            )
            .unwrap();
        assert!(
            quant
                .head_token_row(qseq, 0, KvKind::Key, 0, 0)
                .unwrap()
                .is_none(),
            "quantized component must report no borrowable f32 row"
        );
    }
}

#[cfg(test)]
mod accounting_contract_tests {
    use super::*;
    use crate::{KvCacheOps, KvViewKind};

    fn configs(layers: usize) -> Vec<crate::LayerTensorConfig> {
        (0..layers)
            .map(|_| crate::LayerTensorConfig::new(2, 32))
            .collect()
    }

    fn cache() -> PagedKvCache {
        PagedKvCache::new_with_layer_tensor_configs(4, crate::KvDType::F32, configs(2), 32)
    }

    /// Summing per-sequence bytes is **not** the store's footprint.
    ///
    /// A forked sequence shares its prefix pages, and `sequence_bytes` counts a
    /// shared page in full for each holder because that is what the sequence
    /// would need on its own. Anything that adds those numbers up to decide how
    /// much memory is in use will over-count -- which is how a budget starts
    /// describing memory that was never allocated. `resident_bytes` counts each
    /// page once and is the number to compare against a lease.
    #[test]
    fn sharing_makes_attributed_bytes_exceed_what_is_actually_resident() {
        let mut cache = cache();
        let base = cache.create_sequence();
        cache.append(base, 8).expect("pool has capacity");
        let resident_before = cache.resident_bytes();

        let forked = cache.fork(base, 8).expect("fork at the full length");

        let attributed = cache.sequence_bytes(base).expect("base exists")
            + cache.sequence_bytes(forked).expect("fork exists");
        let resident_after = cache.resident_bytes();

        assert_eq!(
            resident_after, resident_before,
            "a copy-on-write fork allocated new pages before anything diverged"
        );
        assert!(
            attributed > resident_after,
            "expected attributed bytes ({attributed}) to exceed resident bytes \
             ({resident_after}) once two sequences share pages; if these are equal the \
             fork did not actually share and the test is no longer testing sharing"
        );
        assert_eq!(
            attributed,
            resident_after * 2,
            "both sequences reference the same pages, so attribution should be exactly double"
        );
    }

    /// Resident bytes never exceed what the pool allocated, or the lease is a lie.
    #[test]
    fn resident_bytes_never_exceed_the_pool() {
        let mut cache = cache();
        let mut sequences = Vec::new();
        for _ in 0..6 {
            let seq = cache.create_sequence();
            cache.append(seq, 8).expect("pool has capacity");
            sequences.push(seq);
        }
        assert!(
            cache.resident_bytes() <= cache.page_table.pool_bytes(),
            "resident {} exceeds pool {}",
            cache.resident_bytes(),
            cache.page_table.pool_bytes()
        );
    }

    /// Removing a sequence returns its pages to the pool's free bytes.
    #[test]
    fn removing_a_sequence_frees_its_resident_bytes() {
        let mut cache = cache();
        let empty = cache.resident_bytes();
        let seq = cache.create_sequence();
        cache.append(seq, 8).expect("pool has capacity");
        assert!(cache.resident_bytes() > empty, "append occupied no pages");

        cache.remove(seq).expect("sequence exists");
        assert_eq!(
            cache.resident_bytes(),
            empty,
            "removing a sequence left its pages referenced"
        );
        assert!(
            cache.sequence_bytes(seq).is_err(),
            "a removed sequence still reports bytes"
        );
    }

    /// The store reports the view it can actually provide.
    ///
    /// Claiming `VirtuallyContiguous` before the mapping exists would let a
    /// backend that needs one flat range bind scattered pages.
    #[test]
    fn a_paged_store_does_not_claim_contiguity_it_cannot_provide() {
        assert_eq!(cache().view(), KvViewKind::Paged);
    }
}

#[cfg(test)]
mod materialize_to_tests {
    use super::*;
    use crate::KvCacheOps;

    fn configs() -> Vec<crate::LayerTensorConfig> {
        vec![crate::LayerTensorConfig::new(2, 4)]
    }

    fn filled_cache(tokens: usize) -> (PagedKvCache, SequenceId) {
        let mut cache =
            PagedKvCache::new_with_layer_tensor_configs(4, crate::KvDType::F32, configs(), 16);
        let seq = cache.create_sequence();
        for token in 0..tokens {
            let key: Vec<f32> = (0..8).map(|i| (token * 100 + i) as f32).collect();
            let value: Vec<f32> = (0..8).map(|i| (token * 100 + i) as f32 + 0.5).collect();
            cache
                .append_token_kv(
                    seq,
                    &[LayerKv {
                        key: &key,
                        value: &value,
                    }],
                )
                .expect("pool has capacity");
        }
        (cache, seq)
    }

    /// Reading at a rewind target must equal rewinding and then reading.
    ///
    /// This is what lets the ORT rewind path drop its whole-pool clone: the
    /// clone existed only so the rewind could be applied to a copy before the
    /// read. If these two ever disagree, that swap silently changes what the
    /// decoder is handed after a rewind.
    #[test]
    fn materializing_at_a_target_equals_rewinding_first_then_materializing() {
        for target in [1usize, 3, 5, 8] {
            let (ahead, seq) = filled_cache(8);
            let read_first = ahead
                .materialize_sequence_to(seq, target)
                .expect("target is within the sequence");

            let (mut rewound, seq2) = filled_cache(8);
            rewound.rewind_to(seq2, target).expect("target is valid");
            let rewind_first = rewound
                .materialize_sequence(seq2)
                .expect("rewound sequence materializes");

            assert_eq!(
                read_first.sequence_len, rewind_first.sequence_len,
                "target {target}: lengths differ"
            );
            assert_eq!(
                read_first.layers[0].key, rewind_first.layers[0].key,
                "target {target}: key data differs"
            );
            assert_eq!(
                read_first.layers[0].value, rewind_first.layers[0].value,
                "target {target}: value data differs"
            );
        }
    }

    /// Reading past the end is refused rather than returning zeros.
    #[test]
    fn materializing_beyond_the_sequence_is_refused() {
        let (cache, seq) = filled_cache(4);
        let error = cache
            .materialize_sequence_to(seq, 5)
            .expect_err("5 exceeds a 4 token sequence");
        assert!(
            matches!(
                error,
                KvError::InvalidPosition {
                    position: 5,
                    length: 4
                }
            ),
            "unexpected error: {error}"
        );
    }

    /// A refused read leaves the sequence exactly as it was.
    ///
    /// This is the guarantee the clone was providing, so it has to survive the
    /// clone's removal.
    #[test]
    fn a_refused_read_does_not_disturb_the_sequence() {
        let (cache, seq) = filled_cache(4);
        let before = cache.len(seq).expect("sequence exists");
        let _ = cache.materialize_sequence_to(seq, 99);
        assert_eq!(
            cache.len(seq).expect("sequence exists"),
            before,
            "a refused read changed the sequence length"
        );
    }

    #[test]
    fn read_across_sink_and_window_boundaries_matches_original_rows() -> Result<(), KvError> {
        let (mut cache, seq) = filled_cache(16);
        let before = cache.materialize_sequence_to(seq, 3)?;
        cache.apply_sliding_window_with_sinks(seq, 4, 4)?;
        let saved = cache.materialize_sequence(seq)?;
        assert_eq!(cache.materialize_sequence_to(seq, 3)?, before);
        assert!(matches!(
            cache.materialize_sequence_to(seq, 5),
            Err(KvError::PositionEvicted { .. })
        ));
        assert_eq!(cache.materialize_sequence(seq)?, saved);
        Ok(())
    }

    /// Delegating at the sequence's own length is never refused.
    ///
    /// `materialize_sequence` forwards with `end = len(seq)`, so the new bounds
    /// checks must be unreachable there or existing callers would start failing.
    #[test]
    fn materializing_a_whole_sequence_is_never_refused_by_the_new_bounds() {
        let (mut cache, seq) = filled_cache(16);
        cache
            .apply_sliding_window_with_sinks(seq, 4, 4)
            .expect("window applies");
        cache
            .materialize_sequence(seq)
            .expect("a whole-sequence read must still work with a window applied");
    }
}

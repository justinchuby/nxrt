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
        governor: &dyn nxrt_memory_governor::MemoryAuthority,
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
mod tests;

#[cfg(test)]
mod accounting_contract_tests;

#[cfg(test)]
mod materialize_to_tests;

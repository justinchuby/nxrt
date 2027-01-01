use super::*;

impl SpmdDecodePools {
    /// Split `n` output rows across the node groups proportionally to their
    /// worker counts (contiguous, non-overlapping, last node absorbs the
    /// remainder), matching [`crate::decode_numa`] so weight placement and
    /// compute dispatch always line up.
    pub(super) fn node_row_lengths(&self, n: usize) -> smallvec::SmallVec<usize, 8> {
        let node_count = self.node_worker_counts.len();
        let mut lengths = smallvec::SmallVec::with_capacity(node_count);
        let mut assigned = 0;
        for (position, &node_workers) in self.node_worker_counts.iter().enumerate() {
            let rows = if position + 1 == node_count {
                n - assigned
            } else {
                n.saturating_mul(node_workers) / self.total_workers
            };
            assigned += rows;
            lengths.push(rows);
        }
        lengths
    }

    /// Contiguous `(start, len)` output-row segment for each global worker index,
    /// node-major: a node's rows are split evenly across that node's workers.
    ///
    /// The **canonical** table, before any [`CHUNK_PERMUTATION_ENV`] relabeling.
    /// Alignment is computed on this order (see
    /// [`Self::worker_row_segments_aligned`]) so that permuting cannot change
    /// which boundaries exist, only who receives them.
    pub(super) fn worker_row_segments_canonical(
        &self,
        n: usize,
    ) -> smallvec::SmallVec<(usize, usize), 64> {
        let node_lengths = self.node_row_lengths(n);
        let mut segments = smallvec::SmallVec::with_capacity(self.total_workers);
        let mut node_start = 0;
        for (&node_len, &node_workers) in node_lengths.iter().zip(&self.node_worker_counts) {
            let base = node_len / node_workers;
            let remainder = node_len % node_workers;
            let mut offset = node_start;
            for worker in 0..node_workers {
                let len = base + usize::from(worker < remainder);
                segments.push((offset, len));
                offset += len;
            }
            node_start += node_len;
        }
        segments
    }

    /// Relabel `segments` in place so lane `i` receives the chunk the configured
    /// [`ChunkPermutation`] names, permuting **within each node group only**.
    ///
    /// Node-local by construction: the loop walks one node's worker range at a
    /// time, so a row range never migrates to a different node and
    /// [`Self::place_rows`] still first-touches it on its owner. Because the
    /// permutation only reorders existing entries, the segment *set* -- and
    /// therefore coverage of `0..n` and the numerics -- is unchanged.
    pub(super) fn permute_segments(&self, segments: &mut [(usize, usize)]) {
        if self.chunk_permutation.is_identity() || segments.len() <= 1 {
            return;
        }
        let mut base = 0;
        for &count in &self.node_worker_counts {
            let end = (base + count).min(segments.len());
            if end > base + 1 {
                self.chunk_permutation
                    .apply_in_place(&mut segments[base..end]);
            }
            base = end;
        }
    }

    /// [`Self::worker_row_segments_canonical`] with the configured chunk
    /// permutation applied. This is what dispatch and `place_rows` both read, so
    /// a lane touches and computes the same rows.
    pub(super) fn worker_row_segments(&self, n: usize) -> smallvec::SmallVec<(usize, usize), 64> {
        let mut segments = self.worker_row_segments_canonical(n);
        self.permute_segments(&mut segments);
        segments
    }

    /// [`Self::worker_row_segments`] with every interior boundary snapped to a
    /// multiple of `align`. The per-worker split is computed exactly as the
    /// unaligned version (so node-major ordering and weight placement still line
    /// up), then each cumulative boundary except the final `n` is rounded to the
    /// nearest multiple of `align`, kept monotonic and in `[0, n]`. The result
    /// still covers `0..n` exactly once; a boundary collision can leave a worker
    /// with a zero-length segment (it simply runs no work), which the dispatch
    /// and shard-build paths already tolerate.
    ///
    /// `align <= 1` is the identity (returns the unaligned segments): callers
    /// whose per-column arithmetic is partition-independent pass `1`.
    pub(super) fn worker_row_segments_aligned(
        &self,
        n: usize,
        align: usize,
    ) -> smallvec::SmallVec<(usize, usize), 64> {
        let base = self.worker_row_segments_canonical(n);
        if align <= 1 {
            let mut base = base;
            self.permute_segments(&mut base);
            return base;
        }
        let mut segments = smallvec::SmallVec::with_capacity(base.len());
        let mut prev_boundary = 0;
        let mut cumulative = 0;
        let last = base.len().saturating_sub(1);
        for (index, &(_, len)) in base.iter().enumerate() {
            cumulative += len;
            let boundary = if index == last {
                // The final boundary is always `n`, even when `n` is not a
                // multiple of `align`: the last shard's start is aligned, so its
                // trailing partial N-tile matches the full-width call's tail.
                n
            } else {
                // Round the ideal cumulative boundary to the nearest multiple of
                // `align`, staying monotonic and within bounds.
                let rounded = ((cumulative + align / 2) / align) * align;
                rounded.clamp(prev_boundary, n)
            };
            segments.push((prev_boundary, boundary - prev_boundary));
            prev_boundary = boundary;
        }
        // Applied *after* alignment, deliberately: permuting first would change
        // which cumulative boundaries get rounded and so change the segment set
        // rather than only its assignment.
        self.permute_segments(&mut segments);
        segments
    }

    pub(super) fn work_stealing_tile_plan(
        &self,
        n: usize,
        align: usize,
        tiles_per_worker: usize,
    ) -> (usize, usize) {
        let align = align.max(1);
        let min_tile = MIN_STEAL_OUTPUTS_PER_TASK.div_ceil(align) * align;
        let max_by_size = n.div_ceil(min_tile).max(1);
        let target = self
            .total_workers
            .saturating_mul(tiles_per_worker)
            .max(1)
            .min(max_by_size)
            .min(n);
        (align, target)
    }

    #[inline]
    pub(super) fn work_stealing_tile_end(
        n: usize,
        align: usize,
        target: usize,
        index: usize,
    ) -> usize {
        if index + 1 >= target {
            n
        } else {
            let ideal = n.saturating_mul(index + 1).div_ceil(target);
            let rounded = ((ideal + align / 2) / align) * align;
            rounded.min(n)
        }
    }

    #[inline]
    pub(super) fn work_stealing_tile_range(
        n: usize,
        align: usize,
        target: usize,
        index: usize,
    ) -> (usize, usize) {
        let start = if index == 0 {
            0
        } else {
            Self::work_stealing_tile_end(n, align, target, index - 1)
        };
        let end = Self::work_stealing_tile_end(n, align, target, index);
        (start, end - start)
    }

    pub(super) fn effective_steal_tiles_per_worker(&self) -> usize {
        #[cfg(test)]
        if let Some(forced) = TEST_STEAL_TILES_PER_WORKER.with(std::cell::Cell::get) {
            return forced;
        }
        self.default_steal_tiles_per_worker()
    }

    pub(super) fn work_stealing_segments_aligned(
        &self,
        n: usize,
        align: usize,
    ) -> smallvec::SmallVec<(usize, usize), 64> {
        self.work_stealing_segments_with_tiles(n, align, self.effective_steal_tiles_per_worker())
    }

    /// The tile table for `tiles_per_worker` tiles per lane.
    ///
    /// Split out from [`Self::work_stealing_segments_aligned`] so the grain is
    /// reachable as an argument: the process-global `OnceLock` behind the
    /// override latches on first read, so a test that wants a specific grain
    /// cannot get one through the env and would otherwise have to re-implement
    /// the arithmetic it is meant to be checking.
    pub(super) fn work_stealing_segments_with_tiles(
        &self,
        n: usize,
        align: usize,
        tiles_per_worker: usize,
    ) -> smallvec::SmallVec<(usize, usize), 64> {
        if n == 0 {
            return smallvec::SmallVec::from([(0, 0)]);
        }
        let (align, target) = self.work_stealing_tile_plan(n, align, tiles_per_worker);
        // A shortcut, not a semantic: at `target <= total_workers` the loop
        // below reproduces the fixed split anyway (mutation-checked). It is kept
        // because it also preserves the chunk permutation the fixed split
        // applies, which the loop does not.
        if target <= self.total_workers {
            return self.worker_row_segments_aligned(n, align);
        }
        let mut segments = smallvec::SmallVec::with_capacity(target);
        for index in 0..target {
            segments.push(Self::work_stealing_tile_range(n, align, target, index));
        }
        segments
    }

    pub(super) fn output_segments_aligned(
        &self,
        n: usize,
        align: usize,
    ) -> smallvec::SmallVec<(usize, usize), 64> {
        if self.uses_work_stealing() {
            self.work_stealing_segments_aligned(n, align)
        } else {
            self.worker_row_segments_aligned(n, align)
        }
    }

    /// Shard `result`'s output rows across the workers and run `compute` on each
    /// worker's contiguous slice under one lightweight barrier.
    ///
    /// `compute(output_start, outputs)` fills the rows
    /// `output_start .. output_start + outputs.len()` -- the same closure the
    /// flat path hands to `par_chunks_mut`, so the arithmetic is identical.
    /// Tiny ops (below the flat path's parallelization threshold) run serially
    /// on the dispatcher, so the same set of ops parallelize as before.
    ///
    /// The serial threshold is sized from [`Self::total_workers`], the executor
    /// that will actually run the fan-out, and *not* from the ambient Rayon
    /// width -- this pool is not a Rayon pool. See [`output_chunk_len_for`].
    pub fn dispatch_output_rows<F>(&self, result: &mut [f32], k: usize, compute: &F)
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        self.dispatch_output_rows_worker_indexed(result, k, &|_, start, output| {
            compute(start, output)
        });
    }

    pub(crate) fn output_scratch_slots(&self, n: usize, k: usize) -> usize {
        if self.total_workers <= 1 || output_chunk_len_for(self.total_workers, n, k) >= n {
            1
        } else {
            self.total_workers
        }
    }

    /// One K-value slot per executing worker, independent of logical tile count.
    /// The complete exclusive loan is checked before any compute callback.
    pub(crate) fn dispatch_output_rows_with_scratch<F>(
        &self,
        result: &mut [f32],
        k: usize,
        scratch: &mut [f32],
        compute: &F,
    ) -> nxrt_ep_api::Result<()>
    where
        F: Fn(usize, &mut [f32], &mut [f32]) -> nxrt_ep_api::Result<()> + Sync,
    {
        let slots = crate::scoped_scratch::ScratchSlots::new(
            "SPMD decoded output",
            scratch,
            k,
            self.output_scratch_slots(result.len(), k),
        )?;
        let failure = crate::scoped_scratch::DispatchFailure::new();
        self.dispatch_output_rows_worker_indexed(result, k, &|worker, start, output| {
            // SAFETY: native fixed/stealing callbacks use the unique global
            // worker id. Each worker executes callbacks sequentially and
            // dispatch joins all callbacks before returning.
            failure.record(unsafe {
                slots.with_slot(worker, |scratch| compute(start, output, scratch))
            });
        });
        failure.finish()
    }

    pub(super) fn dispatch_output_rows_worker_indexed<F>(
        &self,
        result: &mut [f32],
        k: usize,
        compute: &F,
    ) where
        F: Fn(usize, usize, &mut [f32]) + Sync,
    {
        if self.output_scratch_slots(result.len(), k) == 1 {
            compute(0, 0, result);
            return;
        }
        if self.uses_work_stealing() {
            self.dispatch_rows_work_stealing(result, 1, compute);
        } else {
            self.dispatch_rows_across_workers(result, compute);
        }
    }

    /// Public view of the contiguous `(start, len)` output-column segment each
    /// global worker owns when a length-`n` GEMV output is sharded across the
    /// pool. Callers that pre-partition a weight along N use the same boundaries
    /// as dispatch, including when a native GEMV has a serial shape gate.
    ///
    /// `align` preserves whole kernel tiles inside each shard. Kernels whose
    /// per-column result is partition-independent can use `align = 1`; kernels
    /// with boundary-sensitive tiling require their actual tile alignment.
    pub fn output_column_segments(&self, n: usize, align: usize) -> Vec<(usize, usize)> {
        self.output_segments_aligned(n, align).into_vec()
    }

    /// Like [`Self::dispatch_output_rows`], but hands each worker its global
    /// index alongside its output slice and always dispatches across the pool
    /// (no serial-threshold short-circuit), so a caller can select the matching
    /// pre-partitioned weight shard (`compute(global_index, output_start,
    /// outputs)`). `result.len()` must equal `n` passed to
    /// [`Self::output_column_segments`], and `align` must match so the dispatch
    /// segments line up byte-for-byte with the caller's pre-built shards; each
    /// worker writes only its own segment, so the concatenated result is
    /// bit-identical to the single-worker path.
    pub fn dispatch_output_rows_indexed<T: Send, F>(
        &self,
        result: &mut [T],
        align: usize,
        compute: &F,
    ) where
        F: Fn(usize, usize, &mut [T]) + Sync,
    {
        let n = result.len();
        let segments = self.output_segments_aligned(n, align);
        let table = RowTable {
            base: result.as_mut_ptr(),
            segments: &segments,
        };
        let table = &table;
        if self.uses_work_stealing() {
            let next = AtomicUsize::new(0);
            let next = &next;

            let job = move |_global_index: usize| loop {
                let task_index = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(start, len)) = table.segments.get(task_index) else {
                    break;
                };
                if len == 0 {
                    continue;
                }
                // SAFETY: dynamic segments are disjoint, in-bounds column ranges;
                // each task index is claimed once by exactly one worker.
                let outputs = unsafe { std::slice::from_raw_parts_mut(table.base.add(start), len) };
                compute(task_index, start, outputs);
            };
            self.dispatch(&job);
            return;
        }
        let job = move |global_index: usize| {
            let (start, len) = table.segments[global_index];
            if len == 0 {
                return;
            }
            // SAFETY: `worker_row_segments` produces disjoint, in-bounds column
            // ranges covering `0..n` exactly once, so each worker's slice never
            // aliases another's.
            let outputs = unsafe { std::slice::from_raw_parts_mut(table.base.add(start), len) };
            compute(global_index, start, outputs);
        };
        self.dispatch(&job);
    }

    /// Shard `result`'s `num_rows` fixed-width rows (each `row_len` elements)
    /// across the resident workers and run `compute(row_index, row_slice)` on
    /// each whole row under one lightweight barrier.
    ///
    /// Unlike [`Self::dispatch_output_rows`] (which shards a GEMV's scalar output
    /// rows), this keeps every `row_len`-element row intact on a single worker,
    /// so a caller whose per-row closure needs the full contiguous row (e.g. an
    /// attention head's output vector) can run on the persistent decode pool
    /// instead of a second, contending thread pool. Rows are handed out
    /// contiguously, so concatenating the per-worker slices reproduces the
    /// single-threaded result bit-for-bit (each row is independent).
    pub fn dispatch_output_row_blocks<F>(
        &self,
        result: &mut [f32],
        row_len: usize,
        num_rows: usize,
        compute: &F,
    ) where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        debug_assert_eq!(result.len(), row_len.saturating_mul(num_rows));
        if self.total_workers <= 1 || num_rows <= 1 || row_len == 0 {
            for row in 0..num_rows {
                compute(row, &mut result[row * row_len..(row + 1) * row_len]);
            }
            return;
        }
        let segments = self.worker_row_segments(num_rows);
        let table = RowBlockTable {
            base: result.as_mut_ptr(),
            row_len,
            segments: &segments,
        };
        let table = &table;
        let job = move |global_index: usize| {
            let (start, len) = table.segments[global_index];
            for row in start..start + len {
                // SAFETY: `worker_row_segments` produces disjoint, in-bounds row
                // ranges covering `0..num_rows` exactly once, so each worker's
                // `[row*row_len, (row+1)*row_len)` slice never aliases another's.
                let slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        table.base.add(row * table.row_len),
                        table.row_len,
                    )
                };
                compute(row, slice);
            }
        };
        self.dispatch(&job);
    }

    /// Run `num_tasks` independent subtasks across the resident workers under one
    /// lightweight barrier: each worker runs a contiguous range of task indices
    /// and invokes `compute(task_index)` for each.
    ///
    /// Unlike [`Self::dispatch_output_row_blocks`] this partitions only the
    /// *index space*, not a shared result buffer — the caller's closure is
    /// responsible for writing disjoint scratch per task index (flash-decoding
    /// writes one `(max, sum, value-accumulator)` partial per task). The
    /// contiguous, non-overlapping partition is exactly
    /// [`Self::worker_row_segments`], so every index in `0..num_tasks` runs on
    /// exactly one worker, once.
    pub fn dispatch_index_tasks<F>(&self, num_tasks: usize, compute: &F)
    where
        F: Fn(usize) + Sync,
    {
        if self.total_workers <= 1 || num_tasks <= 1 {
            for task in 0..num_tasks {
                compute(task);
            }
            return;
        }
        let segments = self.worker_row_segments(num_tasks);
        let segments = &segments;
        let job = move |global_index: usize| {
            let (start, len) = segments[global_index];
            for task in start..start + len {
                compute(task);
            }
        };
        self.dispatch(&job);
    }

    /// Invoke `compute(worker_index)` once on each of the first `max_workers`
    /// resident workers (clamped to `self.total_workers`) under one barrier,
    /// without constructing a segment table.
    ///
    /// Intended for callers that distribute work through their own atomic
    /// cursor so steady-state dispatch remains allocation-free at any worker
    /// count (including pools wider than 64 lanes).
    pub fn dispatch_workers<F>(&self, max_workers: usize, compute: &F)
    where
        F: Fn(usize) + Sync,
    {
        let active = max_workers.min(self.total_workers);
        if active == 0 {
            return;
        }
        if active == 1 {
            compute(0);
            return;
        }
        let job = move |global_index: usize| {
            if global_index < active {
                compute(global_index);
            }
        };
        self.dispatch(&job);
    }

    /// Broadcast the output-row shards to every worker under one barrier,
    /// unconditionally (no serial-threshold check). The public
    /// [`Self::dispatch_output_rows`] applies the threshold before calling this;
    /// tests exercise the multi-worker path directly through it.
    pub(super) fn dispatch_rows_across_workers<F>(&self, result: &mut [f32], compute: &F)
    where
        F: Fn(usize, usize, &mut [f32]) + Sync,
    {
        let n = result.len();
        let segments = self.worker_row_segments(n);
        let table = RowTable {
            base: result.as_mut_ptr(),
            segments: &segments,
        };
        // Bind a reference so the `move` closure captures the whole `RowTable`
        // (which carries the manual `Sync` impl) rather than its raw pointer
        // field individually (disjoint capture does not reach through a
        // reference).
        let table = &table;
        let job = move |global_index: usize| {
            let (start, len) = table.segments[global_index];
            if len == 0 {
                return;
            }
            // SAFETY: `worker_row_segments` produces disjoint, in-bounds row
            // ranges covering `0..n` exactly once, and each worker touches only
            // its own segment, so these mutable slices never alias.
            let outputs = unsafe { std::slice::from_raw_parts_mut(table.base.add(start), len) };
            compute(global_index, start, outputs);
        };
        self.dispatch(&job);
    }

    pub(super) fn dispatch_rows_work_stealing<F>(
        &self,
        result: &mut [f32],
        align: usize,
        compute: &F,
    ) where
        F: Fn(usize, usize, &mut [f32]) + Sync,
    {
        let n = result.len();
        if n == 0 {
            return;
        }
        let (eff_align, target) =
            self.work_stealing_tile_plan(n, align, self.effective_steal_tiles_per_worker());
        if target <= self.total_workers {
            let segments = self.worker_row_segments_aligned(n, eff_align);
            let table = RowTable {
                base: result.as_mut_ptr(),
                segments: &segments,
            };
            let table = &table;
            let next = AtomicUsize::new(0);
            let next = &next;
            let job = move |global_index: usize| loop {
                let task_index = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(start, len)) = table.segments.get(task_index) else {
                    break;
                };
                if len == 0 {
                    continue;
                }
                // SAFETY: each dynamic tile is a disjoint, in-bounds row range, and
                // the atomic cursor hands every tile to exactly one worker.
                let outputs = unsafe { std::slice::from_raw_parts_mut(table.base.add(start), len) };
                compute(global_index, start, outputs);
            };
            self.dispatch(&job);
            return;
        }
        // Compute tile ranges on the fly in O(1) without allocating a tile table.
        let table = RowTable {
            base: result.as_mut_ptr(),
            segments: &[],
        };
        let table = &table;
        let next = AtomicUsize::new(0);
        let next = &next;
        let job = move |global_index: usize| loop {
            let task_index = next.fetch_add(1, Ordering::Relaxed);
            if task_index >= target {
                break;
            }
            let (start, len) = Self::work_stealing_tile_range(n, eff_align, target, task_index);
            if len == 0 {
                continue;
            }
            // SAFETY: `work_stealing_tile_range` produces monotonically ordered,
            // disjoint, in-bounds ranges covering `0..n`, and the atomic cursor
            // hands every `task_index` in `0..target` to at most one worker.
            let outputs = unsafe { std::slice::from_raw_parts_mut(table.base.add(start), len) };
            compute(global_index, start, outputs);
        };
        self.dispatch(&job);
    }

    /// Copy `src` into a fresh buffer whose per-node row shards are first-touched
    /// on their owning node, so each worker later streams node-local memory.
    ///
    /// `src` is a row-major `[n, stride]` weight component; the row split matches
    /// [`Self::worker_row_segments`] exactly so it lines up with dispatch.
    pub fn place_rows<T: Copy + Send + Sync>(&self, src: &[T], n: usize) -> Vec<T> {
        if n == 0 || src.is_empty() || self.total_workers <= 1 {
            return src.to_vec();
        }
        let stride = src.len() / n;
        debug_assert_eq!(stride * n, src.len());
        let mut dst: Vec<T> = Vec::with_capacity(src.len());
        // Leave the buffer uninitialized on purpose: zero-filling here would
        // fault every page onto the dispatcher's node, defeating the node-local
        // first-touch performed by the pinned workers below.
        // SAFETY: `T: Copy` has no `Drop`, capacity is exactly `src.len()`, and
        // every element is overwritten by the per-worker `copy_from_slice`
        // (`worker_row_segments` covers `0..n` exactly once) before the buffer is
        // read.
        #[allow(clippy::uninit_vec)]
        unsafe {
            dst.set_len(src.len());
        }
        let segments = self.worker_row_segments(n);
        let table = CopyTable {
            dst: dst.as_mut_ptr(),
            src: src.as_ptr(),
            stride,
            segments: &segments,
        };
        // Capture the whole `CopyTable` (manual `Sync`) rather than its raw
        // pointer fields individually.
        let table = &table;
        let job = move |global_index: usize| {
            let (start, len) = table.segments[global_index];
            if len == 0 {
                return;
            }
            // SAFETY: disjoint, in-bounds `[start, start+len)` row ranges (in
            // units of `stride`), covering every row exactly once; the pinned
            // worker's write faults these destination pages onto its own node.
            unsafe {
                let dst = table.dst.add(start * table.stride);
                let src = table.src.add(start * table.stride);
                std::ptr::copy_nonoverlapping(src, dst, len * table.stride);
            }
        };
        self.dispatch(&job);
        dst
    }
}

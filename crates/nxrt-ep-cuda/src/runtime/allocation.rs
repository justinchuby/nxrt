use super::*;

impl CudaRuntime {
    /// Allocate `bytes` (>= 1) of device memory, returning the raw device
    /// pointer. Binds the context first.
    #[track_caller]
    pub fn alloc_raw(&self, bytes: usize) -> Result<CUdeviceptr> {
        let requested = bytes.max(1);
        self.alloc_raw_in_class(requested, raw_pool_size_class(requested))
    }

    #[track_caller]
    pub(super) fn alloc_raw_in_class(&self, requested: usize, class: usize) -> Result<CUdeviceptr> {
        let location = std::panic::Location::caller();
        self.bind()?;
        if let Some(ptr) = self.take_pooled(class) {
            self.raw_pool_hits.fetch_add(1, Ordering::Relaxed);
            self.raw_allocation_profile
                .record(location, requested, class, true);
            return Ok(ptr);
        }
        // Past the pool: this path makes a real `cuMemAlloc`, which
        // synchronizes the device and would invalidate a CUDA graph capture
        // running on another thread. Pool hits returned above take no lock, so
        // decode's steady state stays entirely off the gate.
        let _section = capture_gate::synchronizing_section();
        self.require_eager_resource_preparation(format_args!(
            "device allocation of {requested} bytes (pool class {class})"
        ))?;
        // SAFETY: `malloc_sync` returns a fresh device allocation on the current
        // (bound) context; we own it and free it exactly once via `free_raw`.
        let mut allocated = unsafe { cudarc::driver::result::malloc_sync(class) };
        if allocated.is_err() {
            // Pooled blocks are device memory this runtime is holding back from
            // everyone else. Releasing them before reporting out-of-memory is
            // what keeps a pool from behaving like a leak under pressure.
            self.drain_raw_pool();
            // SAFETY: as above.
            allocated = unsafe { cudarc::driver::result::malloc_sync(class) };
        }
        let ptr = allocated.map_err(|e| driver_err("cuMemAlloc", e))?;
        self.raw_pool_classes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(ptr, class);
        self.allocations.fetch_add(1, Ordering::Relaxed);
        self.raw_allocation_profile
            .record(location, requested, class, false);
        Ok(ptr)
    }

    /// Blocks `alloc_raw` served from the pool instead of the driver.
    pub fn raw_pool_hits(&self) -> u64 {
        self.raw_pool_hits.load(Ordering::Relaxed)
    }

    /// Device bytes currently held in the `alloc_raw` pool.
    pub fn raw_pool_retained_bytes(&self) -> u64 {
        self.raw_pool_retained.load(Ordering::Relaxed)
    }

    pub(super) fn take_pooled(&self, class: usize) -> Option<CUdeviceptr> {
        let mut pool = self.raw_pool.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = pool.get_mut(&class)?.pop()?;
        self.raw_pool_retained
            .fetch_sub(class as u64, Ordering::Relaxed);
        Some(ptr)
    }

    /// Hold a freed block for reuse, or report that the cap leaves no room.
    pub(super) fn retain_pooled(&self, ptr: CUdeviceptr) -> bool {
        let limit = raw_pool_limit_bytes();
        if limit == 0 {
            return false;
        }
        let Some(class) = self
            .raw_pool_classes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&ptr)
            .copied()
        else {
            // Not ours to pool: an allocation made before this runtime tracked
            // classes, or a double free the caller is responsible for.
            return false;
        };
        let class_bytes = class as u64;
        // Reserve before inserting, so two threads cannot both claim the last
        // of the budget.
        if self
            .raw_pool_retained
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
                (held + class_bytes <= limit).then_some(held + class_bytes)
            })
            .is_err()
        {
            return false;
        }
        self.raw_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(class)
            .or_default()
            .push(ptr);
        true
    }

    /// Return every pooled block to the driver.
    pub(super) fn drain_raw_pool(&self) {
        let drained: Vec<CUdeviceptr> = {
            let mut pool = self.raw_pool.lock().unwrap_or_else(|e| e.into_inner());
            let mut drained = Vec::new();
            for (class, blocks) in pool.drain() {
                self.raw_pool_retained
                    .fetch_sub((class as u64) * blocks.len() as u64, Ordering::Relaxed);
                drained.extend(blocks);
            }
            drained
        };
        // Draining the pool issues one real `cuMemFree` per block; see
        // `alloc_raw`.
        let _section = capture_gate::synchronizing_section();
        let mut classes = self
            .raw_pool_classes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for ptr in drained {
            classes.remove(&ptr);
            // SAFETY: every pooled block came from `malloc_sync` on this
            // runtime's context and is freed exactly once — it was removed from
            // the pool here, so `free_raw` cannot also free it.
            if unsafe { cudarc::driver::result::free_sync(ptr) }.is_ok() {
                self.frees.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[cfg(feature = "gpu-tests")]
    pub fn test_drain_raw_pool(&self) {
        self.drain_raw_pool();
    }

    /// Free a device pointer previously returned by [`CudaRuntime::alloc_raw`].
    ///
    /// # Safety
    /// `ptr` must have come from this runtime's `alloc_raw` and not been freed.
    pub unsafe fn free_raw(&self, ptr: CUdeviceptr) -> Result<()> {
        self.bind()?;
        // A pooled free deliberately does not count here. `frees` exists to
        // report driver calls — a `cuMemFree` during graph capture invalidates
        // the capture — and retaining a block makes no driver call at all, so
        // counting it would report a capture hazard that did not happen.
        if self.retain_pooled(ptr) {
            return Ok(());
        }
        // A real `cuMemFree` follows; see `alloc_raw`.
        let _section = capture_gate::synchronizing_section();
        self.raw_pool_classes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&ptr);
        // SAFETY: caller upholds the single-free contract.
        unsafe { cudarc::driver::result::free_sync(ptr) }
            .map_err(|e| driver_err("cuMemFree", e))?;
        self.frees.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

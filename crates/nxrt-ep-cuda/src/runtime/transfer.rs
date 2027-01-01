use super::*;

impl CudaRuntime {
    /// Copy `src` host → device (H2D), completing before return.
    ///
    /// The EP compute stream is non-blocking, so CUDA's legacy-default-stream
    /// semantics do not order `cuMemcpyHtoD` against kernels using `dst`.
    /// Retiring prior compute before the copy prevents an overwrite racing a
    /// previous user. Synchronizing the default stream afterwards proves the
    /// final DMA reached `dst`; the host wait is required for pageable memory
    /// because `cuMemcpyHtoD` may return after staging while DMA is still in
    /// flight. A later consumer is submitted only after that completion.
    /// Async prefetch uses [`CudaRuntime::htod_async`] on the dedicated transfer
    /// stream with explicit copy/compute fences instead.
    ///
    /// # Safety
    /// `dst` is a live device allocation of at least `src.len()` bytes.
    pub unsafe fn htod(&self, src: &[u8], dst: CUdeviceptr) -> Result<()> {
        self.bind()?;
        let _section = capture_gate::synchronizing_section();
        if self.is_capturing()? {
            return Err(EpError::KernelFailed(
                "cuda_ep: synchronous H2D upload is illegal during CUDA graph capture; \
                 warm the host data before capture or use htod_async with an explicit fence"
                    .into(),
            ));
        }
        self.stream.synchronize().map_err(|e| {
            driver_err(
                "cuStreamSynchronize(compute) before synchronous cuMemcpyHtoD",
                e,
            )
        })?;
        // SAFETY: bound context; `dst` covers `src.len()` bytes per the contract.
        let copy = unsafe { cudarc::driver::result::memcpy_htod_sync(dst, src) }
            .map_err(|e| driver_err("cuMemcpyHtoD", e));
        track_legacy_upload(&self.legacy_upload_unsettled, copy)?;
        // SAFETY: a null CUstream selects the current context's legacy default
        // stream. Calling the raw API avoids constructing an allocating Arc
        // wrapper on every request-boundary validation reset.
        let completion =
            unsafe { cudarc::driver::result::stream::synchronize(std::ptr::null_mut()) }.map_err(
                |e| {
                    driver_err(
                        "cuStreamSynchronize(default) after synchronous cuMemcpyHtoD",
                        e,
                    )
                },
            );
        track_legacy_upload(&self.legacy_upload_unsettled, completion)?;
        self.host_to_device_copies.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Copy `dst.len()` bytes device → host (D2H). `src` must be large enough.
    ///
    /// # Safety
    /// `src` is a live device allocation of at least `dst.len()` bytes.
    pub unsafe fn dtoh(&self, dst: &mut [u8], src: CUdeviceptr) -> Result<()> {
        // SAFETY: `MaybeUninit<u8>` is `repr(transparent)` over `u8`, and
        // `dtoh_uninit` writes every byte of `dst` before returning `Ok(())`.
        let len = dst.len();
        let uninit = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<std::mem::MaybeUninit<u8>>(),
                len,
            )
        };
        unsafe { self.dtoh_uninit(uninit, src) }
    }

    /// Copy `dst.len()` bytes device → potentially uninitialized host memory
    /// without an extra host zero-fill pass.
    ///
    /// # Safety
    /// `src` must be a live device allocation of at least `dst.len()` bytes.
    pub unsafe fn dtoh_uninit(
        &self,
        dst: &mut [std::mem::MaybeUninit<u8>],
        src: CUdeviceptr,
    ) -> Result<()> {
        self.bind()?;
        // A stream drain plus a synchronous copy on the null stream; see
        // `alloc_raw`.
        let _section = capture_gate::synchronizing_section();
        // Kernels enqueue work on the EP's dedicated non-default stream. Wait
        // before issuing the synchronous driver copy so the host never observes
        // bytes that were still being produced on that stream.
        self.force_synchronize()?;
        // SAFETY: bound context; `src` covers `dst.len()` bytes per the contract,
        // and `memcpy_dtoh_sync` is generic over `T` and writes all `dst` bytes.
        unsafe { cudarc::driver::result::memcpy_dtoh_sync(dst, src) }
            .map_err(|e| driver_err("cuMemcpyDtoH", e))?;
        self.device_to_host_copies.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Copy `bytes` device → device (D2D), completing before return.
    ///
    /// CUDA's default-stream cuMemcpyDtoD can return before the device
    /// finishes the copy. Queue on the producer's compute stream and wait
    /// for that stream *after* submission. This orders prior writes and
    /// permits immediate reuse of either endpoint on success.
    /// See <https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html>.
    ///
    /// # Safety
    /// Both pointers are live allocations of at least `bytes` bytes.
    pub unsafe fn dtod(&self, src: CUdeviceptr, dst: CUdeviceptr, bytes: usize) -> Result<()> {
        self.bind()?;
        let _section = capture_gate::synchronizing_section();
        if self.is_capturing()? {
            return Err(EpError::KernelFailed(
                "cuda_ep: synchronous D2D copy is illegal during CUDA graph capture. Copy before capture or use dtod_async with an explicit fence".into(),
            ));
        }
        // SAFETY: the caller guarantees live endpoints. Drain even after a
        // submission error, which may report an earlier asynchronous failure.
        let submitted = unsafe { self.enqueue_dtod(src, dst, bytes) };
        self.force_synchronize()?;
        submitted
    }

    /// Enqueue a device → device copy on the EP stream.
    ///
    /// # Safety
    /// Both pointers are live allocations of at least `bytes` bytes and remain
    /// live until the stream has completed the copy.
    pub unsafe fn dtod_async(
        &self,
        src: CUdeviceptr,
        dst: CUdeviceptr,
        bytes: usize,
    ) -> Result<()> {
        self.bind()?;
        // SAFETY: the caller owns both endpoints through stream completion.
        unsafe { self.enqueue_dtod(src, dst, bytes) }
    }

    // SAFETY: the context is bound and both endpoints stay live through completion.
    pub(super) unsafe fn enqueue_dtod(
        &self,
        src: CUdeviceptr,
        dst: CUdeviceptr,
        bytes: usize,
    ) -> Result<()> {
        // SAFETY: bound context; both endpoints cover `bytes` and the runtime
        // owns the stream on which the copy is ordered.
        unsafe {
            cudarc::driver::result::memcpy_dtod_async(dst, src, bytes, self.stream.cu_stream())
        }
        .map_err(|e| driver_err("cuMemcpyDtoDAsync", e))
    }

    // ── Phase-4 compute/transfer overlap: async H2D prefetch primitives ──────
    //
    // These build the EP-side *mechanism* the executor's double-buffering
    // *strategy* drives: a stream-ordered host→device copy on the dedicated
    // `copy_stream`, plus completion events that order the compute stream after a
    // transfer (`compute_wait_fence`) and — for double-buffer reuse — the copy
    // stream after a prior consumer (`copy_wait_fence`). No primitive blocks the
    // host; ordering is entirely through CUDA events so a prefetch of the next
    // expert's weights overlaps the current wave's kernels.

    /// Release queues must fence the legacy default stream after a failed
    /// synchronous upload. This is not a completion witness and is never reset
    /// within the same runtime/context.
    pub(crate) fn legacy_upload_release_latch(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.legacy_upload_unsettled)
    }

    pub(crate) fn deferred_release_fences(
        &self,
    ) -> nxrt_cuda_memory::deferred_release::CudaStreamFences {
        nxrt_cuda_memory::deferred_release::CudaStreamFences::from_streams(
            self.cuda_context(),
            Arc::clone(self.stream()),
            Arc::clone(self.copy_stream()),
            self.legacy_upload_release_latch(),
        )
    }

    /// Enqueue an asynchronous host → device copy of `src` on the dedicated
    /// transfer stream (not the compute stream), so it overlaps compute.
    /// For genuine overlap `src` should be page-locked (pinned) host memory —
    /// see [`CudaRuntime::alloc_pinned`]; a pageable `src` still copies correctly
    /// but the driver may stage it synchronously.
    ///
    /// # Safety
    /// `dst` is a live device allocation of at least `src.len()` bytes and `src`
    /// must remain valid and unmoved until the transfer completes (order a
    /// consumer after it with [`CudaRuntime::record_copy_fence`] +
    /// [`CudaRuntime::compute_wait_fence`], or drain with [`CudaRuntime::sync_copy_stream`]).
    pub unsafe fn htod_async(&self, src: &[u8], dst: CUdeviceptr) -> Result<()> {
        self.bind()?;
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: bound context; `dst` covers `src.len()` bytes per the contract,
        // and the copy is ordered on the runtime-owned transfer stream.
        unsafe { cudarc::driver::result::memcpy_htod_async(dst, src, self.copy_stream.cu_stream()) }
            .map_err(|e| driver_err("cuMemcpyHtoDAsync", e))
    }

    /// Measure one host-to-device copy with CUDA events on the transfer stream.
    ///
    /// The span is: record start event, enqueue `cuMemcpyHtoDAsync`, record end
    /// event, then synchronize the end event before calling `cuEventElapsedTime`.
    /// This **does block the host** until the DMA completes; use only on paths
    /// where honest attribution is more important than preserving overlap.
    ///
    /// Returns the elapsed milliseconds alongside a [`CopyCompleted`] witness.
    /// Because the end event is host-synchronized before this returns, the
    /// witness is proof — usable by a caller — that the copy's DMA read of `src`
    /// has *finished* (not merely been enqueued). The pinned-staging pool
    /// requires this witness before a source buffer may be reused, so a future
    /// switch to a non-blocking copy will fail to compile at the reuse site
    /// rather than silently corrupt weights.
    ///
    /// # Safety
    /// `dst` must cover at least `src.len()` bytes in this runtime's current
    /// CUDA context and must remain valid until this function returns.
    pub unsafe fn htod_async_elapsed_ms(
        &self,
        src: &[u8],
        dst: CUdeviceptr,
    ) -> std::result::Result<(f32, CopyCompleted), HtodAsyncElapsedError> {
        self.bind().map_err(|error| HtodAsyncElapsedError {
            detail: error.to_string(),
            completion: FailedHtodCompletion::NotSubmitted,
        })?;
        if src.is_empty() {
            return Ok((0.0, CopyCompleted::new()));
        }
        let start = self
            .context
            .new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(|error| HtodAsyncElapsedError {
                detail: driver_err("cuEventCreate(start)", error).to_string(),
                completion: FailedHtodCompletion::NotSubmitted,
            })?;
        let end = self
            .context
            .new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(|error| HtodAsyncElapsedError {
                detail: driver_err("cuEventCreate(end)", error).to_string(),
                completion: FailedHtodCompletion::NotSubmitted,
            })?;
        start
            .record(&self.copy_stream)
            .map_err(|error| HtodAsyncElapsedError {
                detail: driver_err("cuEventRecord(start)", error).to_string(),
                completion: FailedHtodCompletion::NotSubmitted,
            })?;
        // SAFETY: caller guarantees `dst` covers `src.len()` bytes. The source
        // must remain live until `end.elapsed_ms` returns, which this method
        // enforces by synchronizing the end event before returning.
        unsafe {
            cudarc::driver::result::memcpy_htod_async(dst, src, self.copy_stream.cu_stream())
        }
        .map_err(|error| HtodAsyncElapsedError {
            detail: driver_err("cuMemcpyHtoDAsync", error).to_string(),
            completion: FailedHtodCompletion::NotSubmitted,
        })?;
        if let Err(error) = end.record(&self.copy_stream) {
            return Err(self.settle_submitted_htod_failure(driver_err("cuEventRecord(end)", error)));
        }
        // `elapsed_ms` host-synchronizes the end event (cudarc `Event::elapsed_ms`
        // calls `end.synchronize()`), so on return the copy is complete on the
        // host timeline — which is exactly what `CopyCompleted` attests.
        let elapsed_ms = match start.elapsed_ms(&end) {
            Ok(elapsed_ms) => elapsed_ms,
            Err(error) => {
                return Err(
                    self.settle_submitted_htod_failure(driver_err("cuEventElapsedTime", error))
                );
            }
        };
        self.async_host_to_device_copies
            .fetch_add(1, Ordering::Relaxed);
        Ok((elapsed_ms, CopyCompleted::new()))
    }

    pub(super) fn settle_submitted_htod_failure(&self, error: EpError) -> HtodAsyncElapsedError {
        let Some(_section) = capture_gate::synchronizing_section() else {
            return classify_submitted_htod_failure(
                error.to_string(),
                Err(
                    "the copy failed on the active capture thread; synchronization was deferred \
                     to preserve capture"
                        .into(),
                ),
            );
        };
        classify_submitted_htod_failure(
            error.to_string(),
            self.copy_stream
                .synchronize()
                .map_err(|sync_error| sync_error.to_string()),
        )
    }

    /// Enqueue an asynchronous device → device copy on the transfer stream, so
    /// it overlaps compute the same way [`CudaRuntime::htod_async`] does. Used by
    /// [`copy_async`](nxrt_ep_api::ExecutionProvider::copy_async) when the
    /// source already resides on-device.
    ///
    /// # Safety
    /// Both pointers are live allocations of at least `bytes` bytes and remain
    /// live until the transfer stream completes the copy (order with a fence).
    pub unsafe fn dtod_async_on_copy_stream(
        &self,
        src: CUdeviceptr,
        dst: CUdeviceptr,
        bytes: usize,
    ) -> Result<()> {
        self.bind()?;
        if bytes == 0 {
            return Ok(());
        }

        // SAFETY: bound context; both endpoints cover `bytes` and the copy is
        // ordered on the runtime-owned transfer stream.
        unsafe {
            cudarc::driver::result::memcpy_dtod_async(dst, src, bytes, self.copy_stream.cu_stream())
        }
        .map_err(|e| driver_err("cuMemcpyDtoDAsync", e))
    }
}

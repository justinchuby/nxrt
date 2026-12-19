//! Native-only pin of an exact, fully mapped allocation range.

use super::*;
use std::{
    collections::VecDeque,
    sync::{Mutex, atomic::Ordering},
    thread::JoinHandle,
    time::Duration,
};

/// Receipts passed to the query are ordered by granule, not by checkout.
/// The plugin rechecks coverage and pins every receipt before returning.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NativeDenseRequestV1 {
    pub scope: NativeMappedScopeV1,
    pub allocation: u64,
    pub generation: u64,
    pub offset: u64,
    pub bytes: u64,
    pub alignment: usize,
}

/// Private transport value. The public tensor never exposes this address.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NativeDensePinV1 {
    pub token: u64,
    pub address: *mut c_void,
}

type Pin = unsafe extern "C" fn(
    *mut c_void,
    *mut nxrt_ort_sys::OrtEpFactory,
    *const NativeDenseRequestV1,
    *const u64,
    usize,
    *mut NativeDensePinV1,
) -> i32;
type Unpin = unsafe extern "C" fn(*mut c_void, u64);
pub type NativeDenseTask = unsafe extern "C" fn(*mut c_void);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NativeDenseV1 {
    pub pin: Option<Pin>,
    pub unpin: Option<Unpin>,
    /// Run exactly once on this thread while excluding capture, or refuse
    /// without calling the task. The context is borrowed for this call only.
    pub with_execution:
        Option<unsafe extern "C" fn(*mut c_void, *mut c_void, NativeDenseTask) -> i32>,
    /// On success owns the task context and invokes it exactly once under
    /// capture exclusion. On refusal the caller still owns it.
    pub retire: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, NativeDenseTask) -> i32>,
}

impl NativeDenseV1 {
    pub(super) fn is_valid(self) -> bool {
        let present = self.pin.is_some();
        [
            self.unpin.is_some(),
            self.with_execution.is_some(),
            self.retire.is_some(),
        ]
        .into_iter()
        .all(|other| other == present)
    }
}

/// Moves the exact provider receipts into the binding, including across
/// asynchronous failure. Drop is allowed only after the invocation fence
/// (or for an untouched output); quarantine retains the entire owner.
pub(in crate::abi) struct DenseOwner {
    binding: Arc<Binding>,
    token: u64,
    unpin: Unpin,
    receipts: Vec<u64>,
}

impl Drop for DenseOwner {
    fn drop(&mut self) {
        // Unpin before disposal. If a provider does not prove disposal, its
        // registered pool retains the original physical charge.
        unsafe { (self.unpin)(self.binding.context, self.token) };
        self.binding.retire_dense_receipts(&mut self.receipts);
    }
}

impl Binding {
    pub(super) fn retire_dense_receipts(self: &Arc<Self>, receipts: &mut Vec<u64>) {
        if receipts.is_empty() {
            return;
        }
        self.released_dense
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .append(receipts);
        let binding = Box::new(Arc::clone(self));
        let raw = Box::into_raw(binding).cast();
        let retire = self.dense.retire.expect("validated dense retirement slot");
        // SAFETY: provider owns `raw` on success; the callback uses only the
        // Send binding, not the thread-local tensor or its compiled plan.
        if unsafe { retire(self.context, raw, retire_dense) } != 0 {
            schedule_retry(unsafe { *Box::from_raw(raw.cast::<Arc<Binding>>()) });
        }
    }
}

unsafe extern "C" fn retire_dense(raw: *mut c_void) {
    let binding = unsafe { *Box::from_raw(raw.cast::<Arc<Binding>>()) };
    contain_panic(move || {
        match contain_panic(|| NativeMappedCheckout(Arc::clone(&binding)).drain_dense(false)) {
            Some(Ok(())) => {}
            Some(Err(_)) => schedule_retry(binding),
            None => retain_failed_retirement(binding, "settlement panicked"),
        }
    });
}

fn contain_panic<T>(run: impl FnOnce() -> T) -> Option<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(value) => Some(value),
        Err(payload) => {
            let _payload = std::mem::ManuallyDrop::new(payload);
            None
        }
    }
}

fn schedule_retry(binding: Arc<Binding>) {
    if binding.dense_retry_queued.swap(true, Ordering::AcqRel) {
        return;
    }
    let mut queue = RETRIES.lock().unwrap_or_else(|p| p.into_inner());
    queue.pending.push_back(binding);
    if queue.running {
        return;
    }
    match std::thread::Builder::new()
        .name("nxrt-dense-retirement".into())
        .spawn(retry_retirements)
    {
        Ok(worker) => {
            queue.worker = Some(worker);
            queue.running = true;
        }
        Err(error) => {
            let pending = std::mem::take(&mut queue.pending);
            drop(queue);
            for binding in pending {
                retain_failed_retirement(binding, &error);
            }
        }
    }
}

struct RetryQueue {
    pending: VecDeque<Arc<Binding>>,
    worker: Option<JoinHandle<()>>,
    running: bool,
}

static RETRIES: Mutex<RetryQueue> = Mutex::new(RetryQueue {
    pending: VecDeque::new(),
    worker: None,
    running: false,
});

fn retain_failed_retirement(binding: Arc<Binding>, reason: impl std::fmt::Display) {
    let _retained = std::mem::ManuallyDrop::new(binding);
    use std::io::Write;
    let _ = writeln!(
        std::io::stderr().lock(),
        "Native dense retirement: {reason}; exact backing remains charged, restart the process"
    );
}

fn retry_retirements() {
    loop {
        let batch = {
            let mut queue = RETRIES.lock().unwrap_or_else(|p| p.into_inner());
            if queue.pending.is_empty() {
                queue.running = false;
                return;
            }
            std::mem::take(&mut queue.pending)
        };
        let mut pending = VecDeque::new();
        for binding in batch {
            let outcome =
                contain_panic(|| NativeMappedCheckout(Arc::clone(&binding)).drain_dense(true));
            match outcome {
                Some(Ok(())) => {
                    if contain_panic(|| drop(binding)).is_none() {
                        use std::io::Write;
                        let _ = writeln!(
                            std::io::stderr().lock(),
                            "Native dense retirement: registration teardown panicked after settlement"
                        );
                    }
                }
                Some(Err(_)) => pending.push_back(binding),
                None => retain_failed_retirement(binding, "settlement panicked"),
            }
        }
        if !pending.is_empty() {
            RETRIES
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .pending
                .append(&mut pending);
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

#[cfg(test)]
pub(super) fn join_idle_retirement_worker() -> bool {
    let worker = {
        let mut queue = RETRIES.lock().unwrap();
        if queue.running {
            return false;
        }
        queue.worker.take()
    };
    if let Some(worker) = worker {
        worker.join().unwrap();
    }
    true
}

impl DenseOwner {
    pub(in crate::abi) fn execution(&self) -> NativeMappedCheckout {
        NativeMappedCheckout(Arc::clone(&self.binding))
    }
}

impl NativeMappedCheckout {
    pub(in crate::abi) fn with_execution<T>(&self, run: impl FnOnce() -> Result<T>) -> Result<T> {
        fn invoke<T, F: FnOnce() -> Result<T>>(binding: &Binding, run: F) -> Result<T> {
            struct Call<T, F> {
                run: Option<F>,
                result: Option<Result<T>>,
            }
            unsafe extern "C" fn execute<T, F: FnOnce() -> Result<T>>(raw: *mut c_void) {
                let call = unsafe { &mut *raw.cast::<Call<T, F>>() };
                if let Some(run) = call.run.take() {
                    call.result = Some(contain_panic(run).unwrap_or_else(|| {
                        Err(failure(
                            "execute dense binding",
                            "borrowed invocation panicked",
                        ))
                    }));
                }
            }
            let mut call = Call {
                run: Some(run),
                result: None,
            };
            let guard = binding
                .dense
                .with_execution
                .expect("validated execution slot");
            let status = unsafe { guard(binding.context, (&raw mut call).cast(), execute::<T, F>) };
            if status != 0 {
                return Err(status_error(
                    "execute dense binding outside CUDA capture; retry after capture ends",
                    status,
                ));
            }
            call.result.ok_or_else(|| {
                failure(
                    "execute dense binding",
                    "provider did not run the guarded invocation",
                )
            })?
        }
        invoke(&self.0, run)
    }
}

impl NativeMappedCheckout {
    pub(in crate::abi) fn acquire_dense(
        &self,
        factory: *mut nxrt_ort_sys::OrtEpFactory,
        granule: NativeBatchGranuleV1,
        bytes: usize,
        alignment: usize,
        receipts: &mut Vec<NativeBatchOwner>,
    ) -> Result<(DenseOwner, *mut c_void)> {
        let binding = &*self.0;
        let (Some(pin), Some(unpin)) = (binding.dense.pin, binding.dense.unpin) else {
            return Err(failure(
                "acquire dense backing",
                "the enrolled factory does not support dense ownership",
            ));
        };
        let granule_bytes = binding.pool.handle_bytes();
        if factory.is_null()
            || bytes == 0
            || !alignment.is_power_of_two()
            || !granule.offset.is_multiple_of(granule_bytes)
            || granule.offset.checked_add(bytes as u64).is_none()
            || receipts.len() as u64 != (bytes as u64).div_ceil(granule_bytes)
        {
            return Err(failure(
                "acquire dense backing",
                "supply all receipts covering exactly the dense port extent",
            ));
        }
        let _operation = binding.batch_operation.try_lock().map_err(|_| {
            failure(
                "acquire dense backing",
                "a batch operation is using the pool; retry",
            )
        })?;
        let exact = self.0.dense_receipts(granule, receipts)?;
        let request = NativeDenseRequestV1 {
            scope: binding.scope,
            allocation: granule.allocation,
            generation: granule.generation,
            offset: granule.offset,
            bytes: bytes as u64,
            alignment,
        };
        let mut out = NativeDensePinV1::default();
        let status = unsafe {
            pin(
                binding.context,
                factory,
                &request,
                exact.as_ptr(),
                exact.len(),
                &mut out,
            )
        };
        if status != 0
            || out.token == 0
            || out.address.is_null()
            || !out.address.addr().is_multiple_of(alignment)
        {
            if out.token != 0 {
                unsafe { unpin(binding.context, out.token) };
            }
            return Err(failure(
                "acquire dense backing",
                "the configured factory did not pin the complete mapped extent; check ownership and port geometry",
            ));
        }
        receipts.clear();
        Ok((
            DenseOwner {
                binding: Arc::clone(&self.0),
                token: out.token,
                unpin,
                receipts: exact,
            },
            out.address,
        ))
    }

    pub(super) fn drain_released_dense_backing(&self) -> Result<()> {
        self.drain_dense(false)?;
        if self.0.dense_unproved.load(Ordering::Acquire) {
            return Err(failure(
                "close dense backing",
                "provider could not prove terminal disposal; retained backing remains charged",
            ));
        }
        Ok(())
    }

    fn drain_dense(&self, worker: bool) -> Result<()> {
        if self.0.dense.retire.is_none() {
            return Ok(());
        }
        let _operation = match self.0.batch_operation.try_lock() {
            Ok(operation) => operation,
            Err(std::sync::TryLockError::WouldBlock) => {
                return Err(failure(
                    "dispose dense backing",
                    "pool operation is busy; retry",
                ));
            }
            Err(std::sync::TryLockError::Poisoned(_)) => {
                self.0.dense_unproved.store(true, Ordering::Release);
                self.0
                    .released_dense
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .clear();
                retain_failed_retirement(Arc::clone(&self.0), "pool operation was poisoned");
                return Ok(());
            }
        };
        let mut pending = std::mem::take(
            &mut *self
                .0
                .released_dense
                .lock()
                .unwrap_or_else(|p| p.into_inner()),
        );
        let mut first_error = None;
        pending.retain(|receipt| {
            match self.settle_batch_owner_locked(*receipt, false) {
                Ok(Some(_)) => false,
                Ok(None) => {
                    first_error.get_or_insert_with(|| failure("dispose dense backing", "provider has not proved release; retry after outstanding Device work completes"));
                    true
                }
                Err(error) => {
                    // An explicit Pending status is retryable. Other outcomes
                    // are terminal with unproved ownership kept by the governor.
                    self.0.dense_unproved.store(true, Ordering::Release);
                    use std::io::Write;
                    let _ = writeln!(std::io::stderr().lock(), "{error}; exact unproved backing stays charged");
                    false
                }
            }
        });
        let mut queued = self
            .0
            .released_dense
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        queued.append(&mut pending);
        if worker && queued.is_empty() {
            // Both append and drain are excluded here. A public drain cannot
            // hide a concurrent receipt in its local worklist as we go idle.
            self.0.dense_retry_queued.store(false, Ordering::Release);
        }
        if !queued.is_empty() {
            return Err(first_error.unwrap_or_else(|| {
                failure(
                    "dispose dense backing",
                    "more backing was retired during settlement; retry",
                )
            }));
        }
        Ok(())
    }
}

//! A refusal belongs to the whole invocation, including requests rejected
//! before a particular allocator or retained slot can be selected.
use super::*;
use std::cell::OnceCell;

pub(in crate::abi) struct DeviceWorkspace {
    pub(in crate::abi) loans: RefCell<DeviceScratch>,
    // Outside the loan borrow so even a reentrant refusal is observable.
    refusal: OnceCell<String>,
}

impl DeviceWorkspace {
    pub(in crate::abi) fn new(loans: DeviceScratch) -> Self {
        Self {
            loans: RefCell::new(loans),
            refusal: OnceCell::new(),
        }
    }

    /// # Safety
    /// A non-null result pointer must be writable for this callback. The
    /// adapter clears it before invoking us, including on failure.
    pub(in crate::abi) unsafe fn request(
        &self,
        info: *const ort::OrtMemoryInfo,
        bytes: usize,
        retained: Option<(usize, i32)>,
        out: *mut *mut c_void,
    ) -> Result<()> {
        self.check_refusal()?;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if out.is_null() {
                return Err(kernel_error("Device scratch needs a writable allocation result"));
            }
            let mut loans = self.loans.try_borrow_mut().map_err(|_| kernel_error(
                "Device scratch allocation is already active; do not reenter the callback",
            ))?;
            loans.allocate(info, bytes, retained)
        })).unwrap_or_else(|_| Err(kernel_error(
            "Device scratch allocation panicked; discard this invocation and inspect the allocator",
        )));
        let address = result.inspect_err(|error| {
            let _ = self.refusal.set(error.to_string());
        })?;
        // An allocator callback may have ignored a nested rejection.
        self.check_refusal()?;
        // SAFETY: the caller supplies a live result slot, checked above.
        unsafe { out.write(address) };
        Ok(())
    }

    fn check_refusal(&self) -> Result<()> {
        if let Some(reason) = self.refusal.get() {
            return Err(kernel_error(format!(
                "Device scratch request failed; discard this invocation and correct the binding. {reason}"
            )));
        }
        Ok(())
    }

    pub(super) fn require_complete(&self) -> Result<()> {
        self.check_refusal()?;
        if let ScratchBacking::Replay(replay) = &self.loans.borrow().backing {
            replay.require_complete()?;
        }
        Ok(())
    }
}

impl DeviceScratch {
    #[cfg(test)]
    pub(super) fn empty_for_test() -> Self {
        Self {
            info: memory_info::host_cpu_memory_info(),
            live: HashSet::new(),
            backing: ScratchBacking::Borrowed(bound::DispatchScratch::new(Vec::new())),
        }
    }

    fn allocate(
        &mut self,
        info: *const ort::OrtMemoryInfo,
        bytes: usize,
        retained: Option<(usize, i32)>,
    ) -> Result<*mut c_void> {
        if info.is_null()
            || memory_info::identity(info)
                .is_none_or(|identity| Some(identity) != memory_info::identity(self.info))
        {
            return Err(kernel_error(
                "scratch memory descriptor differs from the registered device; request scratch on this invocation's device",
            ));
        }
        match (&mut self.backing, retained) {
            (ScratchBacking::Replay(replay), Some((slot, dtype))) => {
                replay.take(slot, dtype, bytes, &mut self.live)
            }
            (ScratchBacking::Replay(_), None) => Err(kernel_error(
                "retained Device scratch must name its compiled slot and dtype; use the active Native replay scratch callback",
            )),
            (_, Some(_)) => Err(kernel_error(
                "no retained scratch authorizes this Compute call; use a prepared replay slot",
            )),
            (ScratchBacking::Borrowed(loans), None) => loans.allocate(bytes),
            (ScratchBacking::Dynamic(scratch), None) => {
                scratch.allocate(self.info, bytes, &mut self.live)
            }
        }
    }
}

#[test]
fn invalid_descriptor_blocks_later_requests_only_for_this_invocation() {
    let info = memory_info::host_cpu_memory_info();
    let workspace = || DeviceWorkspace::new(DeviceScratch::empty_for_test());
    let first = workspace();
    let mut out = ptr::null_mut();
    // SAFETY: out is writable. The missing descriptor is rejected before use.
    let invalid = unsafe { first.request(ptr::null(), 1, None, &mut out) }.unwrap_err();
    assert!(invalid.to_string().contains("memory descriptor"));
    // SAFETY: both pointers are valid through this request.
    let retry = unsafe { first.request(info, 1, None, &mut out) }.unwrap_err();
    assert!(retry.to_string().contains("memory descriptor"));
    assert!(out.is_null());
    assert!(first.require_complete().is_err());
    let next = workspace();
    next.require_complete().unwrap();
    // SAFETY: the descriptor is live and a null destination must be rejected.
    let invalid = unsafe { next.request(info, 1, None, ptr::null_mut()) }.unwrap_err();
    assert!(invalid.to_string().contains("writable allocation result"));
    assert!(next.require_complete().is_err());
}

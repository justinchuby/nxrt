//! A single real CUDA granule explicitly funded by a Native host. The pool
//! does not enter the ordinary pool registry or own a second physical lease.

use super::*;
use crate::release::block_bytes;

mod batch;
pub use batch::{ColdBatchInput, ColdBatchOutcome, ColdHandle, ColdRelease};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Empty,
    Owned,
    Unknown,
}

#[derive(Debug)]
pub enum ColdPoolOutcome {
    Applied {
        mapped_bytes: u64,
    },
    RolledBack(CommitFailure),
    Retained {
        mapped_bytes: u64,
        failure: CommitFailure,
    },
    Unknown,
}

/// One reserved CUDA granule, with the same physical pool and VMM rollback
/// machinery as ordinary arenas. No device pointer escapes this cold scope.
pub struct NativeColdCudaPool {
    backing: Option<ColdBacking>,
    state: State,
}

struct ColdBacking {
    backing: CudaVirtualBacking,
    reservation: CudaReservation,
}

impl NativeColdCudaPool {
    /// Reserve virtual address space without acquiring a physical handle or
    /// installing an ordinary standing lease.
    ///
    /// # Safety
    /// For dynamically loaded code, the caller must keep this image
    /// resident through deferred cleanup, which can run after capture.
    pub unsafe fn reserve(ordinal: u32) -> Result<Self, VirtualMemoryError> {
        unsafe { Self::reserve_granules(ordinal, 1) }
    }

    /// # Safety
    /// Same code residency requirement as [`Self::reserve`].
    pub unsafe fn reserve_granules(ordinal: u32, count: usize) -> Result<Self, VirtualMemoryError> {
        Self::reserve_in_context(ordinal, count, None)
    }

    /// Reserve the funded backing in the configured consumer's exact context.
    ///
    /// # Safety
    /// Same code residency requirement as [`Self::reserve`].
    pub unsafe fn reserve_for_compute(
        context: Arc<CudaContext>,
        count: usize,
    ) -> Result<Self, VirtualMemoryError> {
        let ordinal = u32::try_from(context.ordinal())
            .map_err(|error| bootstrap_error(format!("invalid CUDA context device: {error}")))?;
        Self::reserve_in_context(ordinal, count, Some(context))
    }

    fn reserve_in_context(
        ordinal: u32,
        count: usize,
        context: Option<Arc<CudaContext>>,
    ) -> Result<Self, VirtualMemoryError> {
        if !(1..=nxrt_memory_governor::MAX_MAPPED_BATCH_GRANULES).contains(&count) {
            return Err(bootstrap_error("invalid bounded CUDA granule count".into()));
        }
        let _section =
            crate::capture_gate::try_synchronizing_outside_capture().ok_or_else(|| {
                bootstrap_error("retry the cold reservation after CUDA graph capture".into())
            })?;
        let device_ordinal = i32::try_from(ordinal).map_err(|error| {
            bootstrap_error(format!("invalid CUDA device ordinal {ordinal}: {error}"))
        })?;
        CudaVirtualBacking::check("cuInit", unsafe { cu::cuInit(0) })?;
        let _restore = preserve_current()?;
        let context = match context {
            Some(context) => context,
            None => CudaContext::new(ordinal as usize).map_err(|error| {
                bootstrap_error(format!("could not open CUDA context: {error}"))
            })?,
        };
        let context_identity = physical_pool_context_identity(&context).map_err(bootstrap_error)?;
        let granularity = allocation_granularity(device_ordinal);
        let pool = Arc::new(PhysicalHandlePool {
            context,
            context_identity,
            device_ordinal,
            location: PhysicalLocation::Device {
                ordinal: device_ordinal,
            },
            granularity,
            // This private tag never leaves the isolated backing; host
            // enrollment uses the exact Native factory/pool generation.
            authority: MemoryAuthorityId::new(nxrt_memory_api::DeviceKey::device(ordinal)),
            max_retained_bytes: 0,
            host_funded_cold: true,
            authority_gate: Arc::new(RwLock::new(())),
            state: Mutex::new(PoolState {
                available: Vec::new(),
                quarantined: Vec::new(),
                lease: None,
                pending_lease_shrink: 0,
                shared: HashMap::new(),
            }),
            lease_checkout: Mutex::new(()),
            counters: Arc::new(PoolCounters::default()),
            context_terminated: AtomicBool::new(false),
        });
        let backing = CudaVirtualBacking::with_physical_pool(pool);
        let bytes = granularity
            .checked_mul(count)
            .ok_or_else(|| bootstrap_error("bounded CUDA reservation size overflow".into()))?;
        let reservation = backing.reserve(bytes)?;
        Ok(Self {
            backing: Some(ColdBacking {
                backing,
                reservation,
            }),
            state: State::Empty,
        })
    }

    pub fn handle_bytes(&self) -> u64 {
        self.backing
            .as_ref()
            .expect("live cold backing")
            .backing
            .granularity() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.state == State::Empty
    }

    pub fn accepts_batch(&self) -> bool {
        self.state != State::Unknown
    }

    /// # Safety
    /// The caller pins the exact live mapped handles and hides this address
    /// behind a scoped compute binding.
    pub unsafe fn mapped_address(
        &self,
        offset: usize,
        bytes: usize,
    ) -> Option<*mut std::ffi::c_void> {
        let backing = self.backing.as_ref()?;
        let reservation = &backing.reservation;
        let end = offset.checked_add(bytes)?;
        if self.state == State::Unknown
            || reservation.unknown_commit
            || end > reservation.len
            || bytes == 0
        {
            return None;
        }
        let granule = backing.backing.granularity();
        if (offset / granule..end.div_ceil(granule)).any(|index| {
            !reservation
                .blocks
                .iter()
                .any(|block| block.offset == index * granule)
        }) {
            return None;
        }
        let address = usize::try_from(reservation.base)
            .ok()?
            .checked_add(offset)?;
        Some(std::ptr::without_provenance_mut(address))
    }

    /// # Safety
    /// The caller must consume a one-shot host grant against the standing
    /// lease enrolled for *this* pool before entering. The host must retain
    /// that charge until the outcome and ordered disposal justify refunding it.
    pub unsafe fn commit_funded(&mut self) -> ColdPoolOutcome {
        if !self.is_empty() {
            return ColdPoolOutcome::Unknown;
        }
        let Some(_section) = crate::capture_gate::try_synchronizing_outside_capture() else {
            return ColdPoolOutcome::RolledBack(CommitFailure::clean(bootstrap_error(
                "retry the cold checkout after CUDA graph capture".into(),
            )));
        };
        let _restore = match preserve_current() {
            Ok(restore) => restore,
            Err(error) => return ColdPoolOutcome::RolledBack(CommitFailure::clean(error)),
        };
        let ColdBacking {
            backing,
            reservation,
        } = self.backing.as_mut().expect("live cold backing");
        let pool = backing.physical_pool().expect("cold pool construction");
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let checkout = pool.create_charged_handle().map_err(CommitFailure::clean)?;
            backing.map_pooled_checkouts(reservation, pool, &[0], &[checkout])
        }));
        match result {
            Ok(Ok(())) => {
                self.state = State::Owned;
                ColdPoolOutcome::Applied {
                    mapped_bytes: self.handle_bytes(),
                }
            }
            Ok(Err(failure)) if failure.unwound_cleanly() => ColdPoolOutcome::RolledBack(failure),
            Ok(Err(failure)) => {
                self.state = State::Owned;
                ColdPoolOutcome::Retained {
                    mapped_bytes: block_bytes(&failure.residual_mapped),
                    failure,
                }
            }
            Err(payload) => {
                std::mem::forget(payload);
                self.retain_unknown();
                ColdPoolOutcome::Unknown
            }
        }
    }

    /// Retire the exclusive handle only when VMM release has proved both
    /// unmapping and disposal. A quarantined unmapped handle is not retried.
    pub fn try_dispose(&mut self) -> bool {
        if self.state == State::Unknown {
            return false;
        }
        let Some(_section) = crate::capture_gate::try_synchronizing_outside_capture() else {
            return false;
        };
        let Ok(_restore) = preserve_current() else {
            return false;
        };
        let ColdBacking {
            backing,
            reservation,
        } = self.backing.as_mut().expect("live cold backing");
        let blocks = reservation.mapped_blocks().to_vec();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            backing.release_blocks_reporting(reservation, blocks)
        }));
        let report = match result {
            Ok(report) => report,
            Err(payload) => {
                std::mem::forget(payload);
                self.retain_unknown();
                return false;
            }
        };
        let complete = report.is_complete()
            && backing
                .physical_pool()
                .expect("cold pool construction")
                .stats()
                .snapshot()
                .total_owned_bytes
                == 0;
        if complete {
            self.state = State::Empty;
        }
        complete
    }

    fn retain_unknown(&mut self) {
        self.state = State::Unknown;
        self.backing
            .as_mut()
            .expect("live cold backing")
            .reservation
            .retain_unknown_commit();
    }
}

impl Drop for NativeColdCudaPool {
    fn drop(&mut self) {
        if !self.is_empty() {
            self.retain_unknown();
        }
        let backing = self.backing.take().expect("live cold backing");
        crate::capture_gate::defer_for_pending_capture(move || {
            let Ok(_restore) = preserve_current() else {
                std::mem::forget(backing);
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "Native CUDA cold pool: retaining the reservation because teardown could not preserve the current CUDA context"
                );
                return;
            };
            drop(backing);
        });
    }
}

fn bootstrap_error(reason: String) -> VirtualMemoryError {
    VirtualMemoryError::Os {
        operation: "reserving an unfunded Native CUDA pool",
        reason,
        code: 0,
    }
}

fn preserve_current() -> Result<RestoreCurrentCudaContext, VirtualMemoryError> {
    let mut previous = std::ptr::null_mut();
    CudaVirtualBacking::check("cuCtxGetCurrent", unsafe {
        cu::cuCtxGetCurrent(&mut previous)
    })?;
    Ok(RestoreCurrentCudaContext(previous))
}

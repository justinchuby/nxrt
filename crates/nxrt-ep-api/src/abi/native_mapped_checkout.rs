//! Optional Native-only exchange for one cold physical-pool checkout.
//! Neither a GovernedDeviceV1 lease nor a buffer address proves pool enrollment.

use crate::{EpError, Result};
use nxrt_memory_api::BindingResource;
use nxrt_memory_governor::{
    MappedPoolCheckout, MappedPoolOutcome, MappedPoolOwnerId, MappedPoolRelease,
    RegisteredMappedPool,
};
use std::{ffi::c_void, mem::size_of, sync::Arc};
mod batch;
pub(super) use batch::UnboundDenseBatch;
#[cfg(test)]
pub(super) use batch::tests::DenseFixture;
pub use batch::{
    BATCH_CACHE_REFUSED_UNCHANGED, BATCH_RELEASE_RETAINED_UNMAPPED, MAX_MAPPED_BATCH_GRANULES,
    NativeBatchCompletionV1, NativeBatchGranuleV1, NativeBatchItemV1, NativeBatchOwner,
    NativeBatchResult, NativeBatchSnapshotV1, NativeBatchV1,
};

pub const NATIVE_MAPPED_CHECKOUT_V1_SYMBOL: &[u8] = b"nxrt_ep_query_native_mapped_checkout_v1\0";
pub const NATIVE_MAPPED_CHECKOUT_V1_VERSION: u32 = 1;
pub const CHECKOUT_UNSUPPORTED: i32 = 1;
pub const OWNER_RELEASE_PENDING: i32 = 1;
pub const CREATE_CUDA_COLD_POOL_SYMBOL: &[u8] = b"nxrt_ep_create_cuda_cold_pool_v1\0";
pub const ENROLL_CUDA_COLD_POOL_SYMBOL: &[u8] = b"nxrt_ep_enroll_cuda_cold_pool_v1\0";
pub const RELEASE_CUDA_COLD_POOL_SYMBOL: &[u8] = b"nxrt_ep_release_cuda_cold_pool_v1\0";

/// Provider-issued generation stamps. A host must first prove that this exact
/// provider scope uses its registered standing pool lease; equal stamps alone
/// cannot prove enrollment.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeMappedScopeV1 {
    pub factory_generation: u64,
    pub pool_generation: u64,
    pub context_generation: u64,
    pub authority_generation: u64,
}

impl NativeMappedScopeV1 {
    fn is_valid(self) -> bool {
        self.factory_generation != 0
            && self.pool_generation != 0
            && self.context_generation != 0
            && self.authority_generation != 0
    }
}

/// Opaque allocation identity, not a device address.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeMappedRequestV1 {
    pub allocation: u64,
    pub allocation_generation: u64,
    pub offset: u64,
    pub bytes: u64,
}

/// Cold bootstrap owns an unfunded virtual reservation. The provider cannot
/// expose a checkout table until this exact scope is enrolled by the host.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CudaColdPoolBootstrapV1 {
    pub struct_size: u32,
    pub version: u32,
    pub factory: *mut c_void,
    pub scope: NativeMappedScopeV1,
    pub request: NativeMappedRequestV1,
    /// Requested and accepted virtual extent in physical granules.
    pub granules: usize,
    /// Optional configured compute factory. Borrowed for creation only.
    pub compute_factory: *mut nxrt_ort_sys::OrtEpFactory,
}

impl CudaColdPoolBootstrapV1 {
    pub fn query() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            version: NATIVE_MAPPED_CHECKOUT_V1_VERSION,
            factory: std::ptr::null_mut(),
            scope: NativeMappedScopeV1::default(),
            request: NativeMappedRequestV1::default(),
            granules: 1,
            compute_factory: std::ptr::null_mut(),
        }
    }
}

pub type CreateCudaColdPoolV1 = unsafe extern "C" fn(u32, u64, *mut CudaColdPoolBootstrapV1) -> i32;
pub type EnrollCudaColdPoolV1 =
    unsafe extern "C" fn(*mut c_void, *const NativeMappedScopeV1) -> i32;
pub type ReleaseCudaColdPoolV1 = unsafe extern "C" fn(*mut c_void, *const NativeMappedScopeV1);

mod cuda_cold_pool;
pub use cuda_cold_pool::CudaHostFundedColdPool;
mod dense;
pub(super) use dense::DenseOwner;
pub use dense::{NativeDensePinV1, NativeDenseRequestV1, NativeDenseTask, NativeDenseV1};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeMappedSnapshotV1 {
    pub scope: NativeMappedScopeV1,
    pub nonce: u64,
    pub mapped_upper_bound: u64,
}

/// An applied or retained checkout must report its exact physical owner
/// receipt separately from mapped bytes. Rollback proves no physical owner
/// survived. A failed transport or invalid record means unknown ownership.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeMappedCompletionV1 {
    pub outcome: u32,
    pub reserved: u32,
    pub mapped_bytes: u64,
    pub physical_receipt: u64,
}

pub const CHECKOUT_APPLIED: u32 = 1;
pub const CHECKOUT_ROLLED_BACK: u32 = 2;
pub const CHECKOUT_RETAINED: u32 = 3;
pub const CHECKOUT_UNKNOWN: u32 = 4;

type Snapshot = unsafe extern "C" fn(
    *mut c_void,
    *const NativeMappedRequestV1,
    *mut NativeMappedSnapshotV1,
) -> i32;
type Claim = unsafe extern "C" fn(*mut c_void, *const NativeMappedSnapshotV1, *mut u64) -> i32;
type Run = unsafe extern "C" fn(*mut c_void, u64, *mut NativeMappedCompletionV1) -> i32;
type Unpin = unsafe extern "C" fn(*mut c_void, u64);
type Dispose = unsafe extern "C" fn(*mut c_void, u64) -> i32;

/// Native-only table. `snapshot` describes a single cold granule and returns
/// without holding a provider lock; `claim` atomically revalidates that cold
/// miss and pins the same allocation and pool before any provider mapping
/// work. Nonzero `claim` status leaves the pin zero. Each `run` consumes the
/// claim's right to run once and uses only the already-funded physical
/// checkout, never an ordinary reservation or a different pool.
/// `unpin` frees only the plan pin. `dispose` queues or observes release
/// idempotently for that receipt and returns zero only after ordered unmapping
/// and exact physical disposal; pending or unknown completion never implies
/// disposal. Callbacks are thread-safe and may not unwind.
/// The caller supplies initialized, aligned inputs and aligned writable,
/// non-aliasing output slots for the duration of the call; outputs need not
/// be initialized. The bootstrap/query header is initialized by the caller.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NativeMappedCheckoutApiV1 {
    pub struct_size: u32,
    pub version: u32,
    pub scope: NativeMappedScopeV1,
    pub context: *mut c_void,
    pub snapshot: Option<Snapshot>,
    pub claim: Option<Claim>,
    pub run: Option<Run>,
    pub unpin: Option<Unpin>,
    pub dispose: Option<Dispose>,
    /// Optional bounded-batch slots in this unshipped Native table. Ordinary
    /// V1 and ORT tables do not carry these slots.
    pub batch: NativeBatchV1,
    pub dense: NativeDenseV1,
}

impl NativeMappedCheckoutApiV1 {
    pub fn query() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            version: NATIVE_MAPPED_CHECKOUT_V1_VERSION,
            scope: NativeMappedScopeV1::default(),
            context: std::ptr::null_mut(),
            snapshot: None,
            claim: None,
            run: None,
            unpin: None,
            dispose: None,
            batch: NativeBatchV1::default(),
            dense: NativeDenseV1::default(),
        }
    }
}

/// Query from the selected Native factory only. This symbol is independent
/// of the ORT/V1 extension table. Neither peer may retain `out`.
pub type QueryNativeMappedCheckoutV1 =
    unsafe extern "C" fn(*mut c_void, *mut NativeMappedCheckoutApiV1) -> i32;

struct Binding {
    scope: NativeMappedScopeV1,
    context: *mut c_void,
    snapshot: Snapshot,
    claim: Claim,
    run: Run,
    unpin: Unpin,
    dispose: Dispose,
    pool: Arc<RegisteredMappedPool>,
    batch: NativeBatchV1,
    dense: NativeDenseV1,
    batch_owners: std::sync::Mutex<batch::BatchOwners>,
    released_dense: std::sync::Mutex<Vec<u64>>,
    dense_retry_queued: std::sync::atomic::AtomicBool,
    dense_unproved: std::sync::atomic::AtomicBool,
    last_claimed_batch: std::sync::atomic::AtomicU64,
    batch_operation: std::sync::Mutex<()>,
}

// SAFETY: negotiation requires a retained provider for the context and a
// thread-safe vtable; the provider synchronizes its opaque instance.
unsafe impl Send for Binding {}
unsafe impl Sync for Binding {}

/// Host coordinator for the cold-checkout extension. Absence of the optional
/// extension is not authorization to use an ordinary V1 lease for lending.
pub struct NativeMappedCheckout(Arc<Binding>);

impl NativeMappedCheckout {
    /// # Safety
    /// `factory` and `query` must belong to the same live Native instance.
    /// `provider` pins the library and callback context through final disposal.
    /// The caller must have enrolled `scope` on `pool` before any physical
    /// acquisition, and verified that its actual standing lease is the only
    /// source of charge for this checkout. Do not construct that proof from a
    /// V1 factory, raw address or matching device ordinal.
    pub unsafe fn negotiate(
        factory: *mut c_void,
        query: Option<QueryNativeMappedCheckoutV1>,
        scope: NativeMappedScopeV1,
        pool: Arc<RegisteredMappedPool>,
        provider: Arc<dyn BindingResource>,
    ) -> Result<Option<Self>> {
        let Some(query) = query else { return Ok(None) };
        if factory.is_null() || !scope.is_valid() {
            return Err(failure(
                "negotiate",
                "a live factory and enrolled pool generation are required",
            ));
        }
        let mut table = NativeMappedCheckoutApiV1::query();
        let status = unsafe { query(factory, &mut table) };
        if status == CHECKOUT_UNSUPPORTED {
            return Ok(None);
        }
        if status != 0 {
            return Err(status_error("negotiate", status));
        }
        if table.version != NATIVE_MAPPED_CHECKOUT_V1_VERSION
            || table.struct_size != size_of::<NativeMappedCheckoutApiV1>() as u32
            || table.scope != scope
            || table.context.is_null()
        {
            return Err(failure(
                "negotiate",
                "version, table size, or exact enrolled scope did not match",
            ));
        }
        if !table.batch.is_valid()
            || !table.dense.is_valid()
            || (table.dense.pin.is_some() && table.batch.snapshot.is_none())
        {
            return Err(failure(
                "negotiate",
                "supply complete optional batch and dense tables; dense ownership requires bounded batches",
            ));
        }
        let (Some(snapshot), Some(claim), Some(run), Some(unpin), Some(dispose)) = (
            table.snapshot,
            table.claim,
            table.run,
            table.unpin,
            table.dispose,
        ) else {
            return Err(failure(
                "negotiate",
                "the Native pool checkout table is incomplete",
            ));
        };
        pool.pin_backing_owner(provider).map_err(host_error)?;
        Ok(Some(Self(Arc::new(Binding {
            scope,
            context: table.context,
            snapshot,
            claim,
            run,
            unpin,
            dispose,
            pool,
            batch: table.batch,
            dense: table.dense,
            batch_owners: Default::default(),
            released_dense: Default::default(),
            dense_retry_queued: Default::default(),
            dense_unproved: Default::default(),
            last_claimed_batch: Default::default(),
            batch_operation: Default::default(),
        }))))
    }

    pub fn checkout(&self, request: NativeMappedRequestV1) -> Result<NativeMappedResult> {
        if self.0.batch.snapshot.is_some() {
            return Err(failure(
                "checkout",
                "use the bounded batch path for this enrolled scope",
            ));
        }
        if request.allocation == 0
            || request.allocation_generation == 0
            || request.bytes == 0
            || request.offset.checked_add(request.bytes).is_none()
        {
            return Err(failure(
                "snapshot",
                "provide a live allocation generation and an addressable nonempty range",
            ));
        }
        let binding = &*self.0;
        let mut snapshot = NativeMappedSnapshotV1::default();
        let status = unsafe { (binding.snapshot)(binding.context, &request, &mut snapshot) };
        if status != 0 {
            return Err(status_error("snapshot", status));
        }
        if snapshot.scope != binding.scope
            || snapshot.nonce == 0
            || snapshot.mapped_upper_bound != binding.pool.handle_bytes()
            || request.bytes > snapshot.mapped_upper_bound
        {
            return Err(failure(
                "snapshot",
                "the provider did not return a single cold granule in the enrolled scope",
            ));
        }
        // The snapshot callback is over and holds no provider lock. Reclaim
        // is allowed to change or retire the snapshot before we claim it.
        let grant = binding
            .pool
            .prepare(snapshot.mapped_upper_bound)
            .map_err(host_error)?;
        let mut pin = 0;
        let status = unsafe { (binding.claim)(binding.context, &snapshot, &mut pin) };
        if status != 0 || pin == 0 {
            if pin != 0 {
                unsafe { (binding.unpin)(binding.context, pin) };
            }
            binding.pool.cancel(grant).map_err(host_error)?;
            if status == 0 {
                return Err(failure(
                    "revalidate checkout",
                    "the provider succeeded without pinning the operation",
                ));
            }
            return Err(status_error("revalidate checkout", status));
        }
        let pin = CheckoutPin { binding, pin };
        let mut evidence = NativeMappedCompletionV1::default();
        let settled = unsafe {
            binding.pool.checkout(grant, MappedPoolCheckout::New, || {
                let status = (binding.run)(binding.context, pin.pin, &mut evidence);
                decode(status, evidence)
            })
        }
        .map_err(host_error)?;
        Ok(NativeMappedResult {
            outcome: settled.outcome,
            owner: settled.owner.map(|id| NativeMappedOwner {
                binding: Arc::clone(&self.0),
                owner: Some(id),
                receipt: (settled.outcome != MappedPoolOutcome::Unknown)
                    .then_some(evidence.physical_receipt),
            }),
        })
    }
}

struct CheckoutPin<'a> {
    binding: &'a Binding,
    pin: u64,
}

impl Drop for CheckoutPin<'_> {
    fn drop(&mut self) {
        unsafe { (self.binding.unpin)(self.binding.context, self.pin) };
    }
}

/// Outcome and separate physical owner from the same negotiated checkout.
pub struct NativeMappedResult {
    pub outcome: MappedPoolOutcome,
    pub owner: Option<NativeMappedOwner>,
}

/// Keeps the exact host charge and provider image pinned across delayed
/// release. Neither dropping an output tensor nor dropping this receipt
/// provides proof that physical ownership ended.
pub struct NativeMappedOwner {
    binding: Arc<Binding>,
    owner: Option<MappedPoolOwnerId>,
    receipt: Option<u64>,
}

impl NativeMappedOwner {
    /// Returns false if the provider has not yet proved terminal disposal.
    /// Unknown checkout completion cannot be turned into a release here.
    pub fn try_dispose(&mut self) -> Result<bool> {
        let Some(owner) = self.owner else {
            return Ok(true);
        };
        let receipt = self.receipt.ok_or_else(|| {
            failure("dispose", "checkout completion is unknown; retain the pool and require a terminal context witness")
        })?;
        let status = unsafe { (self.binding.dispose)(self.binding.context, receipt) };
        let release = if status == 0 {
            MappedPoolRelease::Disposed
        } else {
            MappedPoolRelease::Unproven
        };
        if status == 0 {
            // Once the provider reports disposal never replay the physical
            // teardown, even if the host cannot settle its own books.
            self.receipt = None;
        }
        unsafe { self.binding.pool.release(owner, release) }.map_err(host_error)?;
        match status {
            0 => {
                self.owner = None;
                Ok(true)
            }
            OWNER_RELEASE_PENDING => Ok(false),
            _ => Err(status_error("dispose", status)),
        }
    }
}

fn decode(status: i32, evidence: NativeMappedCompletionV1) -> MappedPoolOutcome {
    if status != 0 || evidence.reserved != 0 {
        return MappedPoolOutcome::Unknown;
    }
    match (
        evidence.outcome,
        evidence.physical_receipt,
        evidence.mapped_bytes,
    ) {
        (CHECKOUT_ROLLED_BACK, 0, 0) => MappedPoolOutcome::RolledBack,
        (CHECKOUT_APPLIED, owner, mapped_bytes) if owner != 0 => {
            MappedPoolOutcome::Applied { mapped_bytes }
        }
        (CHECKOUT_RETAINED, owner, mapped_bytes) if owner != 0 => {
            MappedPoolOutcome::Retained { mapped_bytes }
        }
        _ => MappedPoolOutcome::Unknown,
    }
}

fn failure(operation: &str, detail: &str) -> EpError {
    EpError::KernelFailed(format!("Native mapped checkout {operation}: {detail}"))
}

fn status_error(operation: &str, status: i32) -> EpError {
    failure(
        operation,
        &format!(
            "provider status {status}; use an active enrolled pool and current allocation generation"
        ),
    )
}

fn host_error(source: nxrt_memory_governor::AllocationTransactionError) -> EpError {
    EpError::Backend {
        operation: "coordinate Native mapped checkout",
        source: Box::new(source),
    }
}

#[cfg(test)]
#[path = "native_mapped_checkout_tests.rs"]
mod tests;

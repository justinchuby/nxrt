use super::*;

impl CudaVmmAllocator {
    /// Reserve `capacity` bytes of device address space, accounting against a
    /// ledger of this allocator's own.
    ///
    /// # Why this exists
    ///
    /// The arena has to be in place before anything allocates, and on the
    /// native path everything allocates while the session loads -- which is
    /// before the engine's governor reaches the execution provider. An arena
    /// built at adoption time is installed at the one moment after which
    /// nothing will ask it for memory, which is what #659 measured as
    /// `committed 0 B`.
    ///
    /// So it starts with a private ledger sized to the device, and
    /// [`adopt_governor`] moves the claim to the real one once it arrives.
    /// Allocations before adoption are unguarded, which is exactly what
    /// `cuMemAlloc` did in that window, so nothing is lost by it.
    ///
    /// [`adopt_governor`]: Self::adopt_governor
    pub fn detached(
        context: Arc<CudaContext>,
        device: DeviceKey,
        device_ordinal: i32,
        capacity: usize,
        holder: HolderId,
        role: MemoryRole,
    ) -> Result<Self, MemoryError> {
        // Sized to the reservation rather than to the device: this ledger is
        // bookkeeping until the real one arrives, and a limit it could refuse
        // at would refuse allocations `cuMemAlloc` would have served.
        let private = nxrt_memory_governor::MemoryLedger::new(
            nxrt_memory_governor::LeaseLedger::new(u64::MAX, 0, 0),
        );
        Self::build(
            VmmConstruction {
                context,
                device,
                device_ordinal,
                capacity,
                holder,
                role,
                pool_bytes: None,
                physical_pool: None,
                teardown_synchronizer: None,
                reservation_queue: None,
            },
            &private,
        )
    }

    /// Construct a standalone arena with a unique device authority.
    ///
    /// Unlike [`detached`](Self::detached), this follows the production pool
    /// option. The private authority keeps independent providers isolated while
    /// allowing all reservations within one provider to share physical handles.
    pub fn standalone(
        context: Arc<CudaContext>,
        device: DeviceKey,
        device_ordinal: i32,
        capacity: usize,
        holder: HolderId,
        role: MemoryRole,
    ) -> Result<Self, MemoryError> {
        let private = nxrt_memory_governor::MemoryLedger::new(
            nxrt_memory_governor::LeaseLedger::new_for_device(device, u64::MAX, 0, 0),
        );
        Self::build(
            VmmConstruction {
                context,
                device,
                device_ordinal,
                capacity,
                holder,
                role,
                pool_bytes: physical_handle_pool_bytes(),
                physical_pool: None,
                teardown_synchronizer: None,
                reservation_queue: None,
            },
            &private,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn standalone_with_teardown_synchronizer(
        context: Arc<CudaContext>,
        device: DeviceKey,
        device_ordinal: i32,
        capacity: usize,
        holder: HolderId,
        role: MemoryRole,
        teardown_synchronizer: crate::virtual_memory::TeardownSynchronizer,
        default_pool_bytes: Option<usize>,
    ) -> Result<Self, MemoryError> {
        let private = nxrt_memory_governor::MemoryLedger::new(
            nxrt_memory_governor::LeaseLedger::new_for_device(device, u64::MAX, 0, 0),
        );
        Self::build(
            VmmConstruction {
                context,
                device,
                device_ordinal,
                capacity,
                holder,
                role,
                pool_bytes: physical_handle_pool_bytes().or(default_pool_bytes),
                physical_pool: None,
                teardown_synchronizer: Some(teardown_synchronizer),
                reservation_queue: None,
            },
            &private,
        )
    }

    /// Construct a standalone arena whose reservation teardown is owned by a
    /// deferred queue.
    ///
    /// This is the production standalone path: no reservation `Drop` anywhere
    /// under this arena synchronizes a stream, because teardown is handed to
    /// `reservation_queue` as a ticket and executed once the queue observes the
    /// completion of the work that could still read the range.
    #[allow(clippy::too_many_arguments)]
    pub fn standalone_with_reservation_queue(
        context: Arc<CudaContext>,
        device: DeviceKey,
        device_ordinal: i32,
        capacity: usize,
        holder: HolderId,
        role: MemoryRole,
        reservation_queue: Arc<dyn crate::virtual_memory::DeferredReservationQueue>,
        default_pool_bytes: Option<usize>,
    ) -> Result<Self, MemoryError> {
        let private = nxrt_memory_governor::MemoryLedger::new(
            nxrt_memory_governor::LeaseLedger::new_for_device(device, u64::MAX, 0, 0),
        );
        Self::build(
            VmmConstruction {
                context,
                device,
                device_ordinal,
                capacity,
                holder,
                role,
                pool_bytes: physical_handle_pool_bytes().or(default_pool_bytes),
                physical_pool: None,
                teardown_synchronizer: None,
                reservation_queue: Some(reservation_queue),
            },
            &private,
        )
    }

    /// Move this arena's claim onto `governor`, reporting what was recorded.
    ///
    /// The bytes are already committed and mapped, so adoption records an
    /// accomplished fact rather than asking for permission. If a third-party
    /// governor keeps the compatibility default and refuses, the arena keeps
    /// its private claim and records a visible accounting fault instead of
    /// failing a load that can otherwise run.
    pub fn adopt_governor(&self, governor: &dyn MemoryAuthority, holder: HolderId) -> VmmAdoption {
        if let Some(pool) = self.backing.physical_pool() {
            let owned = pool.stats().snapshot().total_owned_bytes;
            return if pool.authority() == governor.authority_id(Tier::Device) {
                VmmAdoption {
                    recorded_bytes: 0,
                    unaccounted_bytes: 0,
                }
            } else {
                GLOBAL_UNACCOUNTED_COMMITTED_BYTES.fetch_add(owned, Ordering::Relaxed);
                VmmAdoption {
                    recorded_bytes: 0,
                    unaccounted_bytes: owned,
                }
            };
        }
        let mut arena = self.lock();
        let Arena { spans, lease, .. } = &mut *arena;
        let adoption = spans.adopt_nonpooled_lease(lease, governor, holder);
        GLOBAL_UNACCOUNTED_COMMITTED_BYTES.fetch_add(adoption.unaccounted_bytes, Ordering::Relaxed);
        adoption
    }

    /// Reserve `capacity` bytes of device address space to allocate from.
    ///
    /// `capacity` costs nothing but address space, so it should be the largest
    /// the arena could ever need rather than a guess at what it will use --
    /// running out of *reservation* is a hard failure, whereas leaving it
    /// unmapped is free. Physical memory is taken granule by granule as
    /// allocations land, and each granule is leased from `governor` before it
    /// is mapped.
    pub fn new(
        context: Arc<CudaContext>,
        device: DeviceKey,
        device_ordinal: i32,
        capacity: usize,
        governor: &dyn MemoryAuthority,
        holder: HolderId,
        role: MemoryRole,
    ) -> Result<Self, MemoryError> {
        Self::build(
            VmmConstruction {
                context,
                device,
                device_ordinal,
                capacity,
                holder,
                role,
                pool_bytes: physical_handle_pool_bytes(),
                physical_pool: None,
                teardown_synchronizer: None,
                reservation_queue: None,
            },
            governor,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_teardown_synchronizer(
        context: Arc<CudaContext>,
        device: DeviceKey,
        device_ordinal: i32,
        capacity: usize,
        governor: &dyn MemoryAuthority,
        holder: HolderId,
        role: MemoryRole,
        teardown_synchronizer: crate::virtual_memory::TeardownSynchronizer,
        default_pool_bytes: Option<usize>,
    ) -> Result<Self, MemoryError> {
        Self::build(
            VmmConstruction {
                context,
                device,
                device_ordinal,
                capacity,
                holder,
                role,
                pool_bytes: physical_handle_pool_bytes().or(default_pool_bytes),
                physical_pool: None,
                teardown_synchronizer: Some(teardown_synchronizer),
                reservation_queue: None,
            },
            governor,
        )
    }

    /// Construct a governed arena whose reservation teardown is owned by a
    /// deferred queue. The production governed path.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_reservation_queue(
        context: Arc<CudaContext>,
        device: DeviceKey,
        device_ordinal: i32,
        capacity: usize,
        governor: &dyn MemoryAuthority,
        holder: HolderId,
        role: MemoryRole,
        reservation_queue: Arc<dyn crate::virtual_memory::DeferredReservationQueue>,
        default_pool_bytes: Option<usize>,
    ) -> Result<Self, MemoryError> {
        Self::build(
            VmmConstruction {
                context,
                device,
                device_ordinal,
                capacity,
                holder,
                role,
                pool_bytes: physical_handle_pool_bytes().or(default_pool_bytes),
                physical_pool: None,
                teardown_synchronizer: None,
                reservation_queue: Some(reservation_queue),
            },
            governor,
        )
    }

    /// Construct a governed reservation over an existing authority-owned
    /// device pool.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_physical_pool_and_reservation_queue(
        context: Arc<CudaContext>,
        device: DeviceKey,
        device_ordinal: i32,
        capacity: usize,
        governor: &dyn MemoryAuthority,
        holder: HolderId,
        role: MemoryRole,
        physical_pool: Arc<PhysicalHandlePool>,
        reservation_queue: Arc<dyn crate::virtual_memory::DeferredReservationQueue>,
    ) -> Result<Self, MemoryError> {
        Self::build(
            VmmConstruction {
                context,
                device,
                device_ordinal,
                capacity,
                holder,
                role,
                pool_bytes: None,
                physical_pool: Some(physical_pool),
                teardown_synchronizer: None,
                reservation_queue: Some(reservation_queue),
            },
            governor,
        )
    }

    pub(super) fn build(
        construction: VmmConstruction,
        governor: &dyn MemoryAuthority,
    ) -> Result<Self, MemoryError> {
        let VmmConstruction {
            context,
            device,
            device_ordinal,
            capacity,
            holder,
            role,
            pool_bytes,
            physical_pool,
            teardown_synchronizer,
            reservation_queue,
        } = construction;
        let backing = if let Some(pool) = physical_pool {
            if pool.authority() != governor.authority_id(Tier::Device) {
                return Err(MemoryError::InvalidRequest {
                    tier: Tier::Device.name(),
                    requested: 0,
                    reason: "the supplied physical pool belongs to a different memory authority",
                });
            }
            if pool.device_ordinal_pub() != device_ordinal
                || pool.location()
                    != (PhysicalLocation::Device {
                        ordinal: device_ordinal,
                    })
                || device != DeviceKey::device(device_ordinal as u32)
            {
                return Err(MemoryError::InvalidRequest {
                    tier: Tier::Device.name(),
                    requested: capacity as u64,
                    reason: "the supplied physical pool does not match the allocator device",
                });
            }
            CudaVirtualBacking::with_physical_pool(pool)
        } else if let Some(pool_bytes) = pool_bytes {
            let pool = PhysicalHandlePool::get_or_create(
                context,
                device_ordinal,
                pool_bytes,
                governor,
                holder,
                role,
            )?;
            CudaVirtualBacking::with_physical_pool(pool)
        } else {
            CudaVirtualBacking::new(context, device_ordinal)
        };
        let backing = match teardown_synchronizer {
            Some(synchronizer) => backing.with_teardown_synchronizer(synchronizer),
            None => backing,
        };
        let backing = match reservation_queue {
            Some(queue) => backing.with_reservation_queue(queue),
            None => backing,
        };
        let granularity = backing.granularity();
        // Unreachable from the CUDA provider: `CudaVirtualBacking::granularity`
        // resolves through `allocation_granularity`, which substitutes 2 MiB
        // for a driver refusal or a reported zero. It is kept for `ReservationBacking`
        // implementations that do report zero. The init-time capability
        // detector for CUDA is the `reserve` call below.
        if granularity == 0 {
            return Err(invalid(
                capacity,
                String::from("CUDA reported a zero allocation granularity"),
            ));
        }
        let capacity = round_up(granularity, capacity.max(granularity));
        let reservation = backing
            .reserve(capacity)
            .map_err(|error| invalid(capacity, format!("cuMemAddressReserve: {error}")))?;

        let arena = Arena {
            reservation,
            spans: Spans::new(granularity, capacity),
            lease: governor.reserve(Tier::Device, 0, role, holder)?,
            mapped_owner: None,
        };
        // After the last fallible step: an arena that failed to build has no
        // `Drop` to take these back off the books.
        GLOBAL_RESERVED_BYTES.fetch_add(capacity as u64, Ordering::Relaxed);

        Ok(Self {
            backing,
            arena: Mutex::new(arena),
            holder,
            role,
            device,
            capture_depth: AtomicU64::new(0),
        })
    }
}

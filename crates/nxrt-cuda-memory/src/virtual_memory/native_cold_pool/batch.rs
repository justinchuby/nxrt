use super::*;

/// Physical identity local to CUDA; the C boundary exports a distinct,
/// non-repeating receipt for each transition of this handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColdHandle(cu::CUmemGenericAllocationHandle);

#[derive(Clone, Copy, Debug)]
pub enum ColdBatchInput {
    Cached { offset: usize, handle: ColdHandle },
    New { offset: usize },
}

impl ColdBatchInput {
    fn offset(self) -> usize {
        match self {
            Self::Cached { offset, .. } | Self::New { offset } => offset,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum ColdBatchOutcome {
    Mapped(ColdHandle),
    Cached(ColdHandle),
    NotAcquired,
    Disposed,
    RetainedMapped(ColdHandle),
    RetainedUnmapped,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColdRelease {
    Complete,
    Pending,
    Retained,
    RetainedUnmapped,
    CacheRefused,
}

impl NativeColdCudaPool {
    /// Map only new or cached backing. Existing mappings are excluded from
    /// this operation and its rollback.
    ///
    /// # Safety
    /// `items` was revalidated under this pool's exact one-shot host grant,
    /// and each `New` entry was prepaid on its standing lease.
    pub unsafe fn commit_funded_batch(
        &mut self,
        items: &[ColdBatchInput],
    ) -> Vec<ColdBatchOutcome> {
        if items.is_empty() {
            return Vec::new();
        }
        if self.state == State::Unknown {
            return vec![ColdBatchOutcome::Unknown; items.len()];
        }
        let untouched = || {
            items
                .iter()
                .map(|item| match *item {
                    ColdBatchInput::Cached { handle, .. } => ColdBatchOutcome::Cached(handle),
                    ColdBatchInput::New { .. } => ColdBatchOutcome::NotAcquired,
                })
                .collect()
        };
        let Some(_section) = crate::capture_gate::try_synchronizing_outside_capture() else {
            return untouched();
        };
        let Ok(_restore) = preserve_current() else {
            return untouched();
        };
        let ColdBacking {
            backing,
            reservation,
        } = self.backing.as_mut().expect("live cold backing");
        let pool = backing.physical_pool().expect("cold pool construction");
        if backing.bind("committing a Native CUDA batch").is_err() {
            return untouched();
        }
        let offsets: Vec<_> = items.iter().map(|item| item.offset()).collect();
        let mut unique_offsets = std::collections::HashSet::new();
        let mut unique_handles = std::collections::HashSet::new();
        {
            let cached = pool.lock();
            if items.len() > nxrt_memory_governor::MAX_MAPPED_BATCH_GRANULES
                || items.iter().any(|item| {
                    let offset = item.offset();
                    !offset.is_multiple_of(pool.granularity)
                        || offset.checked_add(pool.granularity).is_none_or(|end| end > reservation.len)
                        || !unique_offsets.insert(offset)
                        || reservation.blocks.iter().any(|block| block.offset == offset)
                        || matches!(*item, ColdBatchInput::Cached { handle, .. }
                            if !unique_handles.insert(handle.0) || !cached.available.contains(&handle.0))
                })
            {
                return vec![ColdBatchOutcome::Unknown; items.len()];
            }
        }
        let mut checkouts = Vec::with_capacity(items.len());
        let operation = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for item in items {
                match *item {
                    ColdBatchInput::New { .. } => match pool.create_charged_handle() {
                        Ok(checkout) => checkouts.push(checkout),
                        Err(error) => {
                            let mut failure = CommitFailure::clean(error);
                            rollback_pooled_checkouts(
                                pool,
                                &offsets,
                                &checkouts,
                                &mut failure.residual_unmapped,
                            );
                            return Err(failure);
                        }
                    },
                    ColdBatchInput::Cached { handle, .. } => {
                        let mut state = pool.lock();
                        let index = state
                            .available
                            .iter()
                            .position(|&item| item == handle.0)
                            .expect("validated, exclusive cached handle");
                        state.available.swap_remove(index);
                        pool.counters
                            .pooled_unmapped_bytes
                            .fetch_sub(pool.granularity as u64, Ordering::AcqRel);
                        pool.counters.pool_hits.fetch_add(1, Ordering::Relaxed);
                        checkouts.push(CheckedOutHandle {
                            handle: handle.0,
                            created: false,
                        });
                    }
                }
            }
            backing.map_pooled_checkouts(reservation, pool, &offsets, &checkouts)
        }));
        let result = match operation {
            Ok(Ok(())) => checkouts
                .iter()
                .map(|checkout| ColdBatchOutcome::Mapped(ColdHandle(checkout.handle)))
                .collect(),
            Ok(Err(failure)) => {
                let mut stderr = std::io::stderr().lock();
                let _ = writeln!(stderr, "Native CUDA batch: {failure}");
                classify_rollback(items, &checkouts, &failure)
            }
            Err(payload) => {
                std::mem::forget(payload);
                self.retain_unknown();
                return vec![ColdBatchOutcome::Unknown; items.len()];
            }
        };
        self.state = if pool.counters.total_owned_bytes.load(Ordering::Acquire) == 0 {
            State::Empty
        } else {
            State::Owned
        };
        result
    }

    /// No device pointer leaves the cold pool; a published owner identifies
    /// its exact mapped block. An arena rollback orphan can only be disposed.
    /// # Safety
    /// The caller must present the exact live receipt incarnation for this
    /// handle and ensure no device work can still read its mapping.
    pub unsafe fn settle_batch_handle(
        &mut self,
        offset: Option<usize>,
        handle: ColdHandle,
        cache: bool,
    ) -> ColdRelease {
        if cache && self.state == State::Unknown {
            return ColdRelease::CacheRefused;
        }
        let Some(_section) = crate::capture_gate::try_synchronizing_outside_capture() else {
            return ColdRelease::Pending;
        };
        let Ok(_restore) = preserve_current() else {
            return ColdRelease::Pending;
        };
        let ColdBacking {
            backing,
            reservation,
        } = self.backing.as_mut().expect("live cold backing");
        let pool = backing.physical_pool().expect("cold pool construction");
        if backing.bind("settling a Native CUDA pool handle").is_err() {
            return ColdRelease::Pending;
        }
        if let Some(offset) = offset {
            let Some(block) = reservation
                .blocks
                .iter()
                .find(|b| b.offset == offset && b.handle == handle.0)
                .copied()
            else {
                return ColdRelease::Retained;
            };
            if cache {
                let driver = CudaReleaseDriver {
                    backing,
                    base: reservation.base,
                };
                if driver.unmap(&[block]).is_err() {
                    return ColdRelease::Pending;
                }
                reservation.blocks.retain(|b| *b != block);
                pool.cache_unmapped_cold(handle.0, true);
                return ColdRelease::Complete;
            }
            let report = backing.release_blocks_reporting(reservation, vec![block]);
            if !report.still_mapped.is_empty() {
                return ColdRelease::Pending;
            }
            if !report.unmapped_handle_owned.is_empty() {
                return ColdRelease::RetainedUnmapped;
            }
        } else {
            let mut state = pool.lock();
            let Some(index) = state.available.iter().position(|&item| item == handle.0) else {
                return ColdRelease::Retained;
            };
            state.available.swap_remove(index);
            drop(state);
            pool.counters
                .pooled_unmapped_bytes
                .fetch_sub(pool.granularity as u64, Ordering::AcqRel);
            if !pool.return_after_unmap(handle.0, false).is_settled() {
                return ColdRelease::RetainedUnmapped;
            }
        }
        if self.state != State::Unknown
            && pool.counters.total_owned_bytes.load(Ordering::Acquire) == 0
        {
            self.state = State::Empty;
        }
        ColdRelease::Complete
    }
}

fn classify_rollback(
    items: &[ColdBatchInput],
    checkouts: &[CheckedOutHandle],
    failure: &CommitFailure,
) -> Vec<ColdBatchOutcome> {
    items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let Some(checkout) = checkouts.get(index) else {
                return match *item {
                    ColdBatchInput::Cached { handle, .. } => ColdBatchOutcome::Cached(handle),
                    ColdBatchInput::New { .. } => ColdBatchOutcome::NotAcquired,
                };
            };
            let handle = ColdHandle(checkout.handle);
            let matches =
                |block: &MappedBlock| block.offset == item.offset() && block.handle == handle.0;
            if failure.residual_mapped.iter().any(matches) {
                ColdBatchOutcome::RetainedMapped(handle)
            } else if failure.residual_unmapped.iter().any(matches) {
                ColdBatchOutcome::RetainedUnmapped
            } else if checkout.created {
                ColdBatchOutcome::Disposed
            } else {
                ColdBatchOutcome::Cached(handle)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_batch_rollback_keeps_the_exact_handle_and_mapping_axes() {
        let items = [
            ColdBatchInput::Cached {
                offset: 0,
                handle: ColdHandle(1),
            },
            ColdBatchInput::New { offset: 8 },
            ColdBatchInput::New { offset: 16 },
            ColdBatchInput::New { offset: 24 },
            ColdBatchInput::New { offset: 32 },
        ];
        let checkouts = [
            CheckedOutHandle {
                handle: 1,
                created: false,
            },
            CheckedOutHandle {
                handle: 2,
                created: true,
            },
            CheckedOutHandle {
                handle: 3,
                created: true,
            },
            CheckedOutHandle {
                handle: 4,
                created: true,
            },
        ];
        let mut failed = CommitFailure::clean(bootstrap_error("injected map failure".into()));
        failed.residual_mapped.push(MappedBlock::new(8, 8, 2));
        failed.residual_unmapped.push(MappedBlock::new(16, 8, 3));
        let report = classify_rollback(&items, &checkouts, &failed);
        assert!(matches!(
            report.as_slice(),
            [
                ColdBatchOutcome::Cached(ColdHandle(1)),
                ColdBatchOutcome::RetainedMapped(ColdHandle(2)),
                ColdBatchOutcome::RetainedUnmapped,
                ColdBatchOutcome::Disposed,
                ColdBatchOutcome::NotAcquired,
            ]
        ));
    }
}

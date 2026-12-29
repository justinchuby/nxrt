//! Price one append per selected KV pin, without touching the payload.
//! The caller describes the workload. The store owns layout and aliasing.
use super::*;

/// Incremental Host backing for one nonempty append with the parent
/// retained. Excludes graph tensors, scratch, replicas and allocator
/// overhead. A forecast is neither a reservation nor permission to write.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvAppendFootprint {
    /// New backing, including unused capacity and any split destination.
    pub private_bytes: u64,
    /// Payload copied on divergence. Already covered by the destination.
    pub cow_bytes: u64,
}

/// One comparison of writes whose results live together. Each shared
/// tail can accommodate at most one first writer. Discard after an error
/// or before pricing another candidate. No persistent pool IDs escape.
#[derive(Default)]
pub struct KvAppendBatch<'a> {
    tails: HashSet<(usize, u64)>,
    owners: std::marker::PhantomData<&'a ()>,
}

impl<'a> KvAppendBatch<'a> {
    /// For store implementations. Call only for an otherwise writable
    /// tail. Use the same live allocation and index for every alias.
    pub fn first_writer<T>(&mut self, owner: &'a Arc<T>, index: u64) -> Result<bool> {
        self.tails.try_reserve(1).map_err(|_| {
            rejected("cannot track shared KV tails, compare fewer writes at once".into())
        })?;
        Ok(self.tails.insert((Arc::as_ptr(owner) as usize, index)))
    }

    /// Price the next append to this exact version. Repeated pins denote
    /// separate writers. For a migrating slot price the fresh destination
    /// with [StateMigration::kv_append_footprint] instead.
    pub fn estimate(
        &mut self,
        pin: &'a StateValue,
        rows: NonZeroUsize,
    ) -> Result<KvAppendFootprint> {
        let kv = pin.kv()?;
        let next = kv.owner.after_append(kv.history, rows)?;
        match &kv.backing {
            Backing::Dense(_) => dense(next),
            Backing::Stored { value, .. } => value.append_footprint(kv.history, rows, self),
        }
    }
}

fn dense(next: KvHistory) -> Result<KvAppendFootprint> {
    Ok(KvAppendFootprint {
        private_bytes: kv_export_bytes(next)? as u64,
        cow_bytes: 0,
    })
}

impl KvOwner {
    fn after_append(&self, h: KvHistory, rows: NonZeroUsize) -> Result<KvHistory> {
        let length = h.length.checked_add(rows.get())
            .filter(|&n| n <= self.capacity().get())
            .ok_or_else(|| rejected(format!(
                "cannot append {rows} rows to {} at KV capacity {}, reduce the append or use a larger owner",
                h.length, self.capacity()
            )))?;
        Ok(KvHistory { length, ..h })
    }

    pub(in crate::state::invoke) fn imported_append_footprint(
        &self,
        h: KvHistory,
        rows: NonZeroUsize,
    ) -> Result<KvAppendFootprint> {
        let next = self.after_append(h, rows)?;
        match &self.0.store {
            Some(store) => store.imported_append_footprint(h, rows),
            None => dense(next),
        }
    }
}

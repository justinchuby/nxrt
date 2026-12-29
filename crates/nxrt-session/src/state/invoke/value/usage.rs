//! Count backing shared by the selected pins without exposing allocation
//! identities or walking unrelated histories in their pools.
use super::*;

/// Payload reachable from an explicit set of state references. A unit is
/// one page, bank, dense field or append chunk. Excludes idle pool capacity,
/// allocator overhead, workflow maps, temporary buffers and device replicas.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateStorageUsage {
    /// Total bytes an explicit Host export of each value would produce.
    pub logical_bytes: u64,
    /// Sum of backing bytes for every reference, including padding.
    pub referenced_bytes: u64,
    /// Union of the selected backing units, counting each once.
    pub unique_bytes: u64,
    /// Subset of unique bytes reached by at least two references.
    pub shared_bytes: u64,
    pub unique_units: usize,
    pub shared_units: usize,
}

/// A store contributes only the units reachable from its borrowed pin.
/// The caller never receives addresses, page IDs or the identity map.
pub struct StateStorageUnits<'a> {
    seen: HashMap<(usize, u64), (u64, bool)>,
    usage: StateStorageUsage,
    // Keys cannot outlive any of the owners that supplied them.
    owners: std::marker::PhantomData<&'a ()>,
}

fn add(total: &mut u64, bytes: u64) -> Result<()> {
    *total = total.checked_add(bytes).ok_or_else(|| {
        rejected("state storage exceeds u64 bytes, inspect fewer branches together".into())
    })?;
    Ok(())
}

impl<'a> StateStorageUnits<'a> {
    /// Use the same live pool authority for every pin sharing its pages.
    /// Each index must name a stable unit with a fixed size for the borrow.
    /// Report each unit once per value. A dedicated bank can use index zero.
    pub fn record<T>(&mut self, owner: &'a Arc<T>, index: u64, bytes: u64) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let key = (Arc::as_ptr(owner) as usize, index);
        let usage = &mut self.usage;
        add(&mut usage.referenced_bytes, bytes)?;
        if let Some((size, shared)) = self.seen.get_mut(&key) {
            if *size != bytes {
                return Err(rejected(format!(
                    "one state storage unit reported both {size} and {bytes} bytes, check the store's backing identities"
                )));
            }
            if !*shared {
                *shared = true;
                usage.shared_units += 1;
                add(&mut usage.shared_bytes, bytes)?;
            }
        } else {
            self.seen.try_reserve(1).map_err(|_| {
                rejected("cannot track state storage units, inspect fewer branches together".into())
            })?;
            self.seen.insert(key, (bytes, false));
            add(&mut usage.unique_bytes, bytes)?;
        }
        Ok(())
    }
}

impl StateStorageUsage {
    /// Count every supplied reference, even when multiple branches still
    /// hold the identical snapshot. No persistent pins or payload exports.
    pub fn measure<'a>(values: impl IntoIterator<Item = &'a StateValue>) -> Result<Self> {
        let mut units = StateStorageUnits {
            seen: HashMap::new(),
            usage: Self::default(),
            owners: std::marker::PhantomData,
        };
        for value in values {
            add(&mut units.usage.logical_bytes, value.export_bytes()? as u64)?;
            value.record_storage(&mut units)?;
        }
        units.usage.unique_units = units.seen.len();
        Ok(units.usage)
    }

    /// Additional backing an independent copy of every reference would
    /// require at the same capacity. This is not a cumulative traffic count.
    pub fn saved_bytes(&self) -> u64 {
        self.referenced_bytes.saturating_sub(self.unique_bytes)
    }
}

impl StateValue {
    pub(super) fn record_storage<'a>(&'a self, units: &mut StateStorageUnits<'a>) -> Result<()> {
        let fields: &[Tensor] = match self.0.as_ref() {
            Snapshot::Kv(kv) => match &kv.backing {
                Backing::Stored { value, .. } => return value.record_storage(units),
                Backing::Dense(pair) => pair.as_slice(),
            },
            Snapshot::Bundle(_, fields) => fields,
            Snapshot::Segments(parts) => return parts.record_storage(units),
        };
        for (index, field) in fields.iter().enumerate() {
            units.record(
                &self.0,
                index as u64,
                field.try_as_host_bytes()?.len() as u64,
            )?;
        }
        Ok(())
    }
}

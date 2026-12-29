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
    /// Unique live units initialized by a nonempty copy-on-write split.
    pub cow_units: usize,
    /// Payload copied to initialize those units. Count each split once
    /// while its destination remains selected. Excludes ordinary imports,
    /// exports, tier moves and retired copies. Do not add to unique_bytes.
    pub cow_bytes: u64,
}

/// Compare the live selection with the union of live and saved references.
/// Outside owners may retain any of these units after the selection drops.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateStorageRetention {
    /// The first set of references alone.
    pub live: StateStorageUsage,
    /// Both sets of references together, including their shared storage.
    pub combined: StateStorageUsage,
}

impl StateStorageRetention {
    /// Backing reachable only through the additional references in this query.
    pub fn additional_bytes(&self) -> u64 {
        self.combined
            .unique_bytes
            .saturating_sub(self.live.unique_bytes)
    }

    /// Units reachable only through the additional references in this query.
    pub fn additional_units(&self) -> usize {
        self.combined
            .unique_units
            .saturating_sub(self.live.unique_units)
    }
}

/// Describe one live allocation in a storage query. Use the same values
/// for every alias, even when the pins expose different logical lengths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateUnitBytes {
    /// Current capacity in bytes, including padding.
    pub allocated: u64,
    /// Bytes copied from the original allocation on a write conflict.
    /// Zero for fresh units, including those filled by tensor import.
    pub copied_on_write: u64,
}

/// A store contributes only the units reachable from its borrowed pin.
/// The caller never receives addresses, page IDs or the identity map.
#[derive(Default)]
pub struct StateStorageUnits<'a> {
    seen: HashMap<(usize, u64), (StateUnitBytes, bool)>,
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
    fn include(
        &mut self,
        values: impl IntoIterator<Item = &'a StateValue>,
    ) -> Result<StateStorageUsage> {
        for value in values {
            add(&mut self.usage.logical_bytes, value.export_bytes()? as u64)?;
            value.record_storage(self)?;
        }
        self.usage.unique_units = self.seen.len();
        Ok(self.usage)
    }

    /// Use the same live pool authority for every pin sharing its pages.
    /// Each index must name a stable unit with a fixed size for the borrow.
    /// Report each unit once per value. A dedicated bank can use index zero.
    pub fn record<T>(&mut self, owner: &'a Arc<T>, index: u64, unit: StateUnitBytes) -> Result<()> {
        let bytes = unit.allocated;
        if bytes == 0 && unit.copied_on_write == 0 {
            return Ok(());
        }
        let key = (Arc::as_ptr(owner) as usize, index);
        let usage = &mut self.usage;
        add(&mut usage.referenced_bytes, bytes)?;
        if let Some((previous, shared)) = self.seen.get_mut(&key) {
            if *previous != unit {
                return Err(rejected(format!(
                    "one state storage unit reported both {previous:?} and {unit:?}, check the store's backing identities and copy counts"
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
            self.seen.insert(key, (unit, false));
            add(&mut usage.unique_bytes, bytes)?;
            if unit.copied_on_write != 0 {
                usage.cow_units += 1;
                add(&mut usage.cow_bytes, unit.copied_on_write)?;
            }
        }
        Ok(())
    }
}

impl StateStorageUsage {
    /// Count every supplied reference, even when multiple branches still
    /// hold the identical snapshot. No persistent pins or payload exports.
    pub fn measure<'a>(values: impl IntoIterator<Item = &'a StateValue>) -> Result<Self> {
        StateStorageUnits::default().include(values)
    }

    /// Visit each reference once, preserving backing identities across both
    /// sets. Shared pages and banks contribute only once to the union.
    pub fn measure_retention<'a>(
        live: impl IntoIterator<Item = &'a StateValue>,
        saved: impl IntoIterator<Item = &'a StateValue>,
    ) -> Result<StateStorageRetention> {
        let mut units = StateStorageUnits::default();
        Ok(StateStorageRetention {
            live: units.include(live)?,
            combined: units.include(saved)?,
        })
    }

    /// Walk saved pins in caller priority order. Return the first label
    /// whose inclusion would exceed the additional backing budget relative
    /// to `live`. To keep groups whole, give consecutive pins in a group
    /// the same label and exclude the entire first over-budget group.
    /// Stops at that pin. This neither reserves storage nor drops any pin.
    pub fn first_over_budget<'a, K>(
        live: impl IntoIterator<Item = &'a StateValue>,
        saved: impl IntoIterator<Item = (K, &'a StateValue)>,
        max_additional_bytes: u64,
    ) -> Result<Option<K>> {
        let mut units = StateStorageUnits::default();
        let live = units.include(live)?;
        for (label, pin) in saved {
            let combined = units.include([pin])?;
            let retention = StateStorageRetention { live, combined };
            if retention.additional_bytes() > max_additional_bytes {
                return Ok(Some(label));
            }
        }
        Ok(None)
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
                StateUnitBytes {
                    allocated: field.try_as_host_bytes()?.len() as u64,
                    copied_on_write: 0,
                },
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_must_agree_on_the_copy_that_created_the_unit() -> Result<()> {
        let owner = Arc::new(());
        let mut units = StateStorageUnits::default();
        let copy = StateUnitBytes {
            allocated: 128,
            copied_on_write: 32,
        };
        units.record(&owner, 0, copy)?;
        units.record(&owner, 0, copy)?;
        assert_eq!((units.usage.cow_units, units.usage.cow_bytes), (1, 32));
        assert_eq!(
            (units.usage.shared_units, units.usage.shared_bytes),
            (1, 128)
        );
        let changed = StateUnitBytes {
            copied_on_write: 16,
            ..copy
        };
        let err = units.record(&owner, 0, changed).unwrap_err();
        assert!(err.to_string().contains("copy counts"), "{err}");
        Ok(())
    }
}

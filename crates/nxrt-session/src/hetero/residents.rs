//! Resolve each physical realization once, when the region program is built.
//! Only the small position table scales with the number of planned ports.
//! The execution context needs payload storage for simultaneously live values.
use super::*;
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RegionSlot(pub(super) usize);

/// A contiguous Native boundary has one logical span, even when it has
/// several physical realizations. An empty value reserves one byte but
/// transfers none. Opaque Device values keep their provider-owned layout.
#[derive(Clone)]
pub(super) struct BoundaryLayout {
    pub(super) dtype: DataType,
    pub(super) shape: Vec<usize>,
    pub(super) bytes: usize,
    pub(super) allocation: std::alloc::Layout,
}

impl BoundaryLayout {
    pub(super) fn storage(dtype: DataType, shape: &[usize]) -> Option<(usize, std::alloc::Layout)> {
        let bytes = nxrt_ir::checked_expected_bytes(dtype, shape)?;
        let alignment = TensorLayout::contiguous().alignment;
        let allocation = std::alloc::Layout::from_size_align(bytes.max(1), alignment).ok()?;
        Some((bytes, allocation))
    }

    pub(super) fn new(dtype: DataType, shape: Vec<usize>) -> Result<Self> {
        let Some((bytes, allocation)) = Self::storage(dtype, &shape) else {
            return Err(SessionError::shape_overflow(
                "heterogeneous boundary value".into(),
                shape,
            ));
        };
        Ok(Self {
            dtype,
            shape,
            bytes,
            allocation,
        })
    }
}

/// Parallel to the resident slots. Only immutable program metadata crosses
/// execution contexts. A transfer shares the layout, never the allocation.
#[derive(Default)]
pub(super) struct BoundaryLayouts(Box<[Option<Arc<BoundaryLayout>>]>);

impl BoundaryLayouts {
    pub(super) fn plan(
        graph: &Graph,
        partitions: &[Partition],
        steps: &[RegionStep],
        count: usize,
    ) -> Result<Self> {
        if !steps
            .iter()
            .any(|step| matches!(step.runner, RegionTarget::Native(_)))
        {
            return Ok(Self::default());
        }
        let mut slots = vec![None; count];
        let layout = |value| {
            let shape = static_region_value_shape(graph, value)?;
            BoundaryLayout::new(graph.value(value).dtype(), shape).map(Arc::new)
        };
        for (step, partition) in steps.iter().zip(partitions) {
            if !matches!(step.runner, RegionTarget::Native(_)) {
                continue;
            }
            for input in &step.input_feeds {
                if let InputSource::Materialize { source, .. } = input.source {
                    // A Device producer first needs a Host layout at readback.
                    if slots[source.0].is_none() {
                        slots[source.0] = Some(layout(input.value)?);
                    }
                    slots[input.slot.0] = slots[source.0].clone();
                }
            }
            for (&value, slot) in partition.outputs.iter().zip(&step.output_slots) {
                if graph.value(value).dtype() != DataType::String {
                    slots[slot.0] = Some(layout(value)?);
                }
            }
        }
        Ok(Self(slots.into_boxed_slice()))
    }

    pub(super) fn planned(&self, slot: RegionSlot) -> Option<&Arc<BoundaryLayout>> {
        self.0.get(slot.0)?.as_ref()
    }

    pub(super) fn get(&self, slot: RegionSlot) -> Result<&BoundaryLayout> {
        self.planned(slot).map(Arc::as_ref).ok_or_else(|| {
            SessionError::Internal(format!(
                "no fixed layout for Native boundary slot {}. Rebuild the region plan",
                slot.0
            ))
        })
    }
}

struct PlannedSlot {
    slot: RegionSlot,
    realized: bool,
}

#[derive(Default)]
pub(super) struct RegionSlots(HashMap<(ValueId, EpId), PlannedSlot>);

impl RegionSlots {
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    fn entry(&mut self, value: ValueId, owner: EpId) -> &mut PlannedSlot {
        let slot = RegionSlot(self.len());
        self.0.entry((value, owner)).or_insert(PlannedSlot {
            slot,
            realized: false,
        })
    }

    pub(super) fn bind(&mut self, value: ValueId, owner: EpId) -> (RegionSlot, bool) {
        let entry = self.entry(value, owner);
        let fresh = !entry.realized;
        entry.realized = true;
        (entry.slot, fresh)
    }

    // A borrowed Host feed neither reserves nor consumes a Device upload
    // even if the same EP also has compiled Device regions.
    pub(super) fn external(
        &mut self,
        value: ValueId,
        owner: EpId,
        upload: bool,
    ) -> (RegionSlot, InputSource) {
        let entry = self.entry(value, owner);
        let reuse = upload && entry.realized;
        entry.realized |= upload;
        (
            entry.slot,
            if reuse {
                InputSource::Resident(None)
            } else {
                InputSource::External
            },
        )
    }

    pub(super) fn outputs(&mut self, values: &[ValueId], owner: EpId) -> Box<[RegionSlot]> {
        values
            .iter()
            .map(|&value| self.bind(value, owner).0)
            .collect()
    }

    pub(super) fn get(&self, value: ValueId, owner: EpId) -> Result<RegionSlot> {
        self.0.get(&(value, owner)).filter(|entry| entry.realized).map(|entry|entry.slot).ok_or_else(|| SessionError::Internal(format!(
            "missing output slot for value #{} on EpId({}). Check the selected region boundaries",
            value.0, owner.0
        )))
    }
}

#[derive(Default)]
pub(super) struct RegionValues {
    positions: Vec<Option<NonZeroUsize>>,
    live: Vec<(RegionSlot, RegionValue)>,
}

/// The only state that can move with a session between calls.
#[derive(Default)]
pub(super) struct ResidentScratch(RegionValues);

// SAFETY: the private field is constructed only empty. take() moves the
// table out before any insert, and park() drops all remaining values on
// the calling thread before storing it. No live Device handle can cross
// threads here, including during error recovery or unwinding.
unsafe impl Send for ResidentScratch {}

impl ResidentScratch {
    pub(super) fn take(&mut self, count: usize) -> RegionValues {
        let mut values = std::mem::take(&mut self.0);
        values.start(count);
        values
    }

    pub(super) fn park(&mut self, mut values: RegionValues) {
        drop(values.drain());
        self.0 = values;
    }

    #[cfg(test)]
    pub(super) fn empty_capacity(&self) -> (usize, usize) {
        assert!(self.0.live.is_empty());
        assert!(self.0.positions.iter().all(Option::is_none));
        (self.0.positions.capacity(), self.0.live.capacity())
    }
}

/// Live routed payload sampled before each completed batch retires its inputs.
/// Counts each resident slot, including copies and outputs. Aliased slots can
/// share storage. This measures logical liveness, not allocation size or RSS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionBoundaryMemoryStats {
    /// Maximum sum of known payload sizes at any sample.
    pub peak_bytes: usize,
    /// False if private ports, strings or overflow prevent exact accounting.
    pub complete: bool,
}

#[derive(Default)]
pub(crate) struct BoundaryTracker {
    pub(super) current: Option<RegionBoundaryMemoryStats>,
    pub(crate) last: Option<RegionBoundaryMemoryStats>,
}

impl RegionValues {
    pub(super) fn sample(
        &self,
        layouts: &BoundaryLayouts,
        batch: CompletedBatch,
        tracker: &mut BoundaryTracker,
    ) {
        let stats = tracker.current.get_or_insert(RegionBoundaryMemoryStats {
            peak_bytes: 0,
            complete: true,
        });
        stats.complete &= matches!(batch, CompletedBatch::Ordinary(_));
        let mut bytes = 0usize;
        for (slot, value) in &self.live {
            let size = match value {
                RegionValue::Buffer(buffer) => layouts
                    .planned(*slot)
                    .map_or_else(|| buffer.buffer().len(), |layout| layout.bytes),
                RegionValue::Opaque(tensor) => tensor.byte_len(),
                RegionValue::Readback(Some(port)) => port.buffer().len(),
                RegionValue::Readback(None) => continue, // moved to a Native slot
                RegionValue::Strings(_) | RegionValue::FixedOutput { .. } => {
                    stats.complete = false;
                    continue;
                }
            };
            bytes = bytes.checked_add(size).unwrap_or_else(|| {
                stats.complete = false;
                usize::MAX
            });
        }
        stats.peak_bytes = stats.peak_bytes.max(bytes);
    }

    pub(super) fn start(&mut self, count: usize) {
        debug_assert!(self.live.is_empty());
        self.positions.resize(count, None);
    }

    fn index(&self, slot: RegionSlot) -> Option<usize> {
        Some(self.positions[slot.0]?.get() - 1)
    }

    pub(super) fn get(&self, slot: RegionSlot) -> Option<&RegionValue> {
        Some(&self.live[self.index(slot)?].1)
    }

    pub(super) fn get_mut(&mut self, slot: RegionSlot) -> Option<&mut RegionValue> {
        let index = self.index(slot)?;
        Some(&mut self.live[index].1)
    }

    pub(super) fn pair_mut(
        &mut self,
        source: RegionSlot,
        target: RegionSlot,
    ) -> Option<(&mut RegionValue, &mut RegionValue)> {
        let indices = [self.index(source)?, self.index(target)?];
        let [(_, source), (_, target)] = self.live.get_disjoint_mut(indices).ok()?;
        Some((source, target))
    }

    pub(super) fn insert(&mut self, slot: RegionSlot, value: RegionValue) -> Result<()> {
        let position = &mut self.positions[slot.0];
        if position.is_some() {
            return Err(SessionError::Internal(format!(
                "region slot {} already holds a live value. Check the region's producers and transfer schedule",
                slot.0
            )));
        }
        self.live.push((slot, value));
        *position = NonZeroUsize::new(self.live.len());
        Ok(())
    }

    pub(super) fn remove(&mut self, slot: RegionSlot) -> Option<RegionValue> {
        let position = self.positions[slot.0].take()?;
        let index = position.get() - 1;
        let (_, value) = self.live.swap_remove(index);
        if let Some((moved, _)) = self.live.get(index) {
            self.positions[moved.0] = Some(position);
        }
        Some(value)
    }

    pub(super) fn drain(&mut self) -> impl Iterator<Item = (RegionSlot, RegionValue)> + '_ {
        // Invalidate every entry even if release fails partway through the drain.
        for (slot, _) in &self.live {
            self.positions[slot.0] = None;
        }
        self.live.drain(..)
    }
}

#[test]
fn borrowing_an_external_feed_does_not_claim_an_upload() {
    let mut slots = RegionSlots::default();
    let mut feed = |upload| slots.external(ValueId(7), EpId(3), upload);
    assert!(matches!(feed(false).1, InputSource::External));
    let (slot, source) = feed(true);
    assert!(matches!(source, InputSource::External));
    assert!(matches!(feed(false).1, InputSource::External));
    let (reuse, source) = feed(true);
    assert_eq!(slot, reuse);
    assert!(matches!(source, InputSource::Resident(_)));
}

#[test]
fn sparse_lifetimes_repair_moved_slots_and_clear_on_partial_drain() {
    let mut values = RegionValues::default();
    let output = |output| RegionValue::FixedOutput {
        sequence_start: 0,
        call: 0,
        output,
    };
    let [a, b, c] = [RegionSlot(0), RegionSlot(9999), RegionSlot(23)];
    values.start(10000);
    values.insert(a, output(0)).unwrap();
    values.insert(b, output(1)).unwrap();
    let mut tracker = BoundaryTracker::default();
    values.sample(
        &BoundaryLayouts::default(),
        CompletedBatch::Ordinary(1),
        &mut tracker,
    );
    assert!(!tracker.current.unwrap().complete);
    assert!(values.insert(b, output(2)).is_err());
    assert!(values.pair_mut(b, b).is_none());
    assert!(values.pair_mut(a, b).is_some());
    values.remove(a).unwrap();
    assert!(matches!(
        values.get(b),
        Some(RegionValue::FixedOutput { output: 1, .. })
    ));
    values.insert(c, output(3)).unwrap();
    let capacity = values.live.capacity();
    assert!(capacity < values.positions.len());
    values.drain().next().unwrap();
    values.start(10000);
    assert_eq!(values.live.capacity(), capacity);
    for slot in [a, b, c] {
        assert!(values.get(slot).is_none());
        values.insert(slot, output(4)).unwrap();
    }
}

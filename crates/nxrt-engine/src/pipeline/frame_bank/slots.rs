use anyhow::{Context, Result, ensure};
use std::{collections::BTreeMap, num::NonZeroUsize};

/// Physical placement for logical object/frame pairs in one bank version.
/// Keep this alongside the bank in committed metadata. The caller owns eviction.
#[derive(Clone)]
pub struct FrameBankSlots {
    capacity: NonZeroUsize,
    entries: BTreeMap<(usize, usize), Placement>,
    next_order: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameHistoryKind {
    Conditioning,
    Tracked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacedFrame {
    pub frame: usize,
    pub slot: usize,
    pub kind: FrameHistoryKind,
}

#[derive(Clone, Copy)]
struct Placement {
    slot: usize,
    kind: FrameHistoryKind,
    order: usize,
}

impl FrameBankSlots {
    pub fn new(capacity: NonZeroUsize) -> Self {
        Self {
            capacity,
            entries: BTreeMap::new(),
            next_order: 0,
        }
    }

    pub fn slot(&self, object: usize, frame: usize) -> Option<usize> {
        self.entries.get(&(object, frame)).map(|entry| entry.slot)
    }

    /// One object's committed history in insertion order, including promoted
    /// conditioning frames. Other objects' slots are never included.
    pub fn object_history(&self, object: usize) -> impl ExactSizeIterator<Item = PlacedFrame> {
        let mut frames = self
            .entries
            .range((object, 0)..=(object, usize::MAX))
            .map(|(&(_, frame), placement)| (frame, *placement))
            .collect::<Vec<_>>();
        frames.sort_unstable_by_key(|(_, placement)| placement.order);
        frames.into_iter().map(|(frame, placement)| PlacedFrame {
            frame,
            slot: placement.slot,
            kind: placement.kind,
        })
    }

    /// Release all placements for a retired object in a private candidate.
    pub fn remove_object(&mut self, object: usize) {
        self.entries.retain(|&(id, _), _| id != object);
    }

    /// Release a single explicitly evicted frame in a private candidate.
    pub fn remove_frame(&mut self, object: usize, frame: usize) {
        self.entries.remove(&(object, frame));
    }

    /// Reclaim ordinary history strictly before a caller-proven cutoff.
    /// Conditioning frames and other objects are unchanged.
    pub fn evict_tracked_before(&mut self, object: usize, cutoff: usize) {
        self.entries.retain(|&(id, frame), entry| {
            id != object || frame >= cutoff || entry.kind != FrameHistoryKind::Tracked
        });
    }

    /// Reuse an existing placement or assign the lowest free slot.
    /// Call this on a private candidate and publish it with matching writes.
    pub fn place(&mut self, object: usize, frame: usize, kind: FrameHistoryKind) -> Result<usize> {
        let key = (object, frame);
        let existing = self.entries.get(&key).copied();
        if let Some(entry) = existing.filter(|entry| entry.kind == kind) {
            return Ok(entry.slot);
        }
        let capacity = self.capacity.get();
        ensure!(
            existing.is_some() || self.entries.len() < capacity,
            "frame bank has no free slot for object {object}, frame {frame} (capacity {capacity}); evict a retained frame or use a larger bank"
        );
        let order = self.next_order;
        let next_order = order.checked_add(1).context(
            "frame bank exhausted history insertion order; start a fresh tracking session",
        )?;
        let slot = existing.map_or_else(
            || {
                // With n occupied slots, the first free slot is in 0..=n.
                let mut used = vec![false; self.entries.len()];
                for entry in self.entries.values() {
                    if let Some(occupied) = used.get_mut(entry.slot) {
                        *occupied = true;
                    }
                }
                used.iter()
                    .position(|occupied| !occupied)
                    .unwrap_or(used.len())
            },
            |entry| entry.slot,
        );
        self.entries.insert(key, Placement { slot, kind, order });
        self.next_order = next_order;
        Ok(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use FrameHistoryKind::{Conditioning, Tracked};

    #[test]
    fn frame_bank_slots_reuse_explicit_evictions_without_changing_old_versions() {
        let mut prior = FrameBankSlots::new(NonZeroUsize::new(3).unwrap());
        assert_eq!(prior.place(7, 9, Tracked).unwrap(), 0);
        assert_eq!(prior.place(8, 9, Tracked).unwrap(), 1);
        assert_eq!(prior.place(7, 10, Conditioning).unwrap(), 2);
        let mut next = prior.clone();
        assert_eq!(next.place(8, 9, Tracked).unwrap(), 1);
        let error = next.place(9, 10, Tracked).unwrap_err().to_string();
        assert!(error.contains("object 9, frame 10") && error.contains("capacity 3"));
        assert_eq!(next.slot(9, 10), None);
        next.remove_frame(8, 9);
        assert_eq!(next.place(9, 10, Tracked).unwrap(), 1);
        next.remove_object(7);
        assert_eq!(next.slot(7, 9), None);
        assert_eq!(next.slot(7, 10), None);
        assert_eq!(next.place(8, 11, Tracked).unwrap(), 0);
        assert_eq!(prior.slot(7, 9), Some(0));
        assert_eq!(prior.slot(8, 9), Some(1));
        assert_eq!(prior.slot(9, 10), None);
    }

    #[test]
    fn frame_bank_history_retains_promoted_frames_and_isolates_objects() {
        let mut slots = FrameBankSlots::new(NonZeroUsize::new(4).unwrap());
        slots.place(4, 7, Tracked).unwrap();
        slots.place(4, 1, Conditioning).unwrap();
        slots.place(4, 3, Tracked).unwrap();
        slots.place(5, 3, Tracked).unwrap();
        let prior = slots.clone();
        assert_eq!(slots.place(4, 7, Conditioning).unwrap(), 0);
        slots.evict_tracked_before(4, 8);
        assert_eq!(
            slots.object_history(4).collect::<Vec<_>>(),
            [
                PlacedFrame {
                    frame: 1,
                    slot: 1,
                    kind: Conditioning
                },
                PlacedFrame {
                    frame: 7,
                    slot: 0,
                    kind: Conditioning
                },
            ]
        );
        assert_eq!(slots.slot(5, 3), Some(3));
        assert_eq!(slots.place(6, 8, Conditioning).unwrap(), 2);
        assert_eq!(prior.object_history(4).next().unwrap().kind, Tracked);
        assert_eq!(prior.slot(4, 3), Some(2));
    }
}

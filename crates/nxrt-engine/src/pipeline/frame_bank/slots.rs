use anyhow::{Result, ensure};
use std::{collections::BTreeMap, num::NonZeroUsize};

/// Physical placement for logical object/frame pairs in one bank version.
/// Keep this alongside the bank in committed metadata. The caller owns eviction.
#[derive(Clone)]
pub struct FrameBankSlots {
    capacity: NonZeroUsize,
    entries: BTreeMap<(usize, usize), usize>,
}

impl FrameBankSlots {
    pub fn new(capacity: NonZeroUsize) -> Self {
        Self {
            capacity,
            entries: BTreeMap::new(),
        }
    }

    pub fn slot(&self, object: usize, frame: usize) -> Option<usize> {
        self.entries.get(&(object, frame)).copied()
    }

    /// Release all placements for a retired object in a private candidate.
    pub fn remove_object(&mut self, object: usize) {
        self.entries.retain(|&(id, _), _| id != object);
    }

    /// Release a single explicitly evicted frame in a private candidate.
    pub fn remove_frame(&mut self, object: usize, frame: usize) {
        self.entries.remove(&(object, frame));
    }

    /// Reuse an existing placement or assign the lowest free slot.
    /// Call this on a private candidate and publish it with matching writes.
    pub fn place(&mut self, object: usize, frame: usize) -> Result<usize> {
        let key = (object, frame);
        if let Some(&slot) = self.entries.get(&key) {
            return Ok(slot);
        }
        let capacity = self.capacity.get();
        ensure!(
            self.entries.len() < capacity,
            "frame bank has no free slot for object {object}, frame {frame} (capacity {capacity}); evict a retained frame or use a larger bank"
        );
        // With n occupied slots, the first free slot is in 0..=n.
        let mut used = vec![false; self.entries.len()];
        for &slot in self.entries.values() {
            if let Some(occupied) = used.get_mut(slot) {
                *occupied = true;
            }
        }
        let slot = used
            .iter()
            .position(|occupied| !occupied)
            .unwrap_or(used.len());
        self.entries.insert(key, slot);
        Ok(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_bank_slots_reuse_explicit_evictions_without_changing_old_versions() {
        let mut prior = FrameBankSlots::new(NonZeroUsize::new(3).unwrap());
        assert_eq!(prior.place(7, 9).unwrap(), 0);
        assert_eq!(prior.place(8, 9).unwrap(), 1);
        assert_eq!(prior.place(7, 10).unwrap(), 2);
        let mut next = prior.clone();
        assert_eq!(next.place(8, 9).unwrap(), 1);
        let error = next.place(9, 10).unwrap_err().to_string();
        assert!(error.contains("object 9, frame 10") && error.contains("capacity 3"));
        assert_eq!(next.slot(9, 10), None);
        next.remove_frame(8, 9);
        assert_eq!(next.place(9, 10).unwrap(), 1);
        next.remove_object(7);
        assert_eq!(next.slot(7, 9), None);
        assert_eq!(next.slot(7, 10), None);
        assert_eq!(next.place(8, 11).unwrap(), 0);
        assert_eq!(prior.slot(7, 9), Some(0));
        assert_eq!(prior.slot(8, 9), Some(1));
        assert_eq!(prior.slot(9, 10), None);
    }
}

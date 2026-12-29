//! Compressed radix index over verified prefix keys. The caller defines the
//! isolation scope and the semantic inputs in each key. A hit is a candidate.
//! The caller must still validate the saved state and its recoverable cut.
//!
//! One edge covers an entire unbranched token span. Arena links keep lookup,
//! eviction and destruction independent of the thread stack, even with one
//! checkpoint per token. Physical pages remain owned by the page table.

use crate::{TokenId, page_table::PageId, page_table::PageTable};
use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefixMatch {
    pub matched_tokens: usize,
    pub page_ids: Vec<PageId>,
}

type NodeId = usize;
const ROOT: NodeId = 0;

/// Longest-prefix index local to one sharing scope.
pub struct PrefixCache {
    nodes: Vec<TrieNode>,
    free: Vec<NodeId>,
    clock: u64,
}

#[derive(Default)]
struct TrieNode {
    parent: NodeId,
    // Incoming edge, empty only at the root or in a vacant slot.
    label: Box<[TokenId]>,
    children: HashMap<TokenId, NodeId>,
    page_ids: Vec<PageId>,
    snapshot: Option<Arc<dyn Any + Send + Sync>>,
    ref_count: usize,
    last_access: u64,
}

impl PrefixCache {
    pub fn new() -> Self {
        Self {
            nodes: vec![TrieNode::default()],
            free: Vec::new(),
            clock: 0,
        }
    }

    /// Find the longest cached page list without acquiring references.
    pub fn lookup(&self, tokens: &[TokenId]) -> (usize, Vec<PageId>) {
        self.longest(&[], tokens, |node| !node.page_ids.is_empty())
            .map(|(depth, id)| (depth, self.nodes[id].page_ids.clone()))
            .unwrap_or_default()
    }

    /// Index externally managed pages without changing refcounts. The owner
    /// accounts for replacement and removal. Use a separate index for pages
    /// retained by [Self::insert_pages]. An active borrow pins its entry.
    pub fn insert(&mut self, tokens: &[TokenId], page_ids: &[PageId]) {
        if tokens.is_empty() || page_ids.is_empty() {
            return;
        }
        let id = self.entry(tokens);
        if self.nodes[id].ref_count == 0 {
            self.nodes[id].page_ids = page_ids.to_vec();
        }
    }

    /// Retain one cache reference per page. Return the actual installed
    /// mapping. A live borrower releases by key, so replacement must wait
    /// until the last borrower releases that mapping.
    pub fn insert_pages(
        &mut self,
        tokens: &[TokenId],
        page_ids: &[PageId],
        page_table: &mut PageTable,
    ) -> PrefixMatch {
        // A stale page must never be revived from the allocator's free
        // list. Validate the full replacement before acquiring references.
        if tokens.is_empty()
            || page_ids.is_empty()
            || page_ids.iter().any(|id| {
                page_table
                    .pages
                    .get(id)
                    .is_none_or(|page| page.ref_count == 0)
            })
        {
            return PrefixMatch::default();
        }
        let id = self.entry(tokens);
        let node = &mut self.nodes[id];
        if node.ref_count == 0 && node.page_ids != page_ids {
            // Overlapping generations must never transiently free a page.
            for &page in page_ids {
                page_table.retain(page);
            }
            for &page in &node.page_ids {
                page_table.free(page);
            }
            node.page_ids = page_ids.to_vec();
        }
        PrefixMatch {
            matched_tokens: tokens.len(),
            page_ids: node.page_ids.clone(),
        }
    }

    /// The snapshot owns its memory lease. An external pin survives eviction.
    pub fn insert_snapshot<T: Any + Send + Sync>(
        &mut self,
        tokens: &[TokenId],
        snapshot: Arc<T>,
    ) -> PrefixMatch {
        if tokens.is_empty() {
            return PrefixMatch::default();
        }
        let id = self.entry(tokens);
        let node = &mut self.nodes[id];
        node.snapshot = Some(snapshot);
        PrefixMatch {
            matched_tokens: tokens.len(),
            page_ids: node.page_ids.clone(),
        }
    }

    /// Find the longest complete prefix carrying the requested snapshot type.
    pub fn lookup_snapshot<T: Any + Send + Sync>(
        &mut self,
        tokens: &[TokenId],
    ) -> Option<(usize, Arc<T>)> {
        self.lookup_snapshot_parts(&[], tokens)
    }

    /// Search the concatenation of two borrowed slices without copying the
    /// prompt. The matched length counts both slices. The split is not a
    /// namespace boundary, so callers framing a scope must check that the
    /// match covers the entire header and the expected payload.
    pub fn lookup_snapshot_parts<T: Any + Send + Sync>(
        &mut self,
        first: &[TokenId],
        second: &[TokenId],
    ) -> Option<(usize, Arc<T>)> {
        let (depth, id) = self.longest(first, second, |node| {
            node.snapshot.as_ref().is_some_and(|s| s.is::<T>())
        })?;
        self.touch(id);
        let snapshot = self.nodes[id].snapshot.as_ref()?;
        Some((depth, snapshot.clone().downcast::<T>().ok()?))
    }

    /// Acquire a sequence reference per page. Pair with [Self::release_shared].
    pub fn lookup_shared(&mut self, tokens: &[TokenId], page_table: &mut PageTable) -> PrefixMatch {
        let Some((depth, id)) = self.longest(&[], tokens, |node| !node.page_ids.is_empty()) else {
            return PrefixMatch::default();
        };
        self.touch(id);
        let node = &mut self.nodes[id];
        node.ref_count += 1;
        for &page in &node.page_ids {
            page_table.retain(page);
        }
        PrefixMatch {
            matched_tokens: depth,
            page_ids: node.page_ids.clone(),
        }
    }

    /// Release a previously shared prefix returned by [Self::lookup_shared].
    pub fn release_shared(
        &mut self,
        tokens: &[TokenId],
        matched_tokens: usize,
        page_table: &mut PageTable,
    ) -> Vec<PageId> {
        let Some(id) = tokens.get(..matched_tokens).and_then(|key| self.exact(key)) else {
            return Vec::new();
        };
        let node = &mut self.nodes[id];
        if node.ref_count == 0 {
            return Vec::new();
        }
        node.ref_count -= 1;
        for &page in &node.page_ids {
            page_table.free(page);
        }
        node.page_ids.clone()
    }

    /// Evict inactive prefixes in access order until enough references are released.
    pub fn evict_lru(&mut self, target_pages: usize, page_table: &mut PageTable) -> Vec<PageId> {
        let mut released = Vec::new();
        if target_pages == 0 {
            return released;
        }
        let mut victims: Vec<_> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.ref_count == 0 && !n.page_ids.is_empty())
            .map(|(id, n)| (n.last_access, id))
            .collect();
        victims.sort_unstable();
        for (_, id) in victims {
            let pages = self.detach(id);
            for &page in &pages {
                page_table.free(page);
            }
            page_table.note_prefix_eviction(pages.len() as u64);
            released.extend(pages);
            if released.len() >= target_pages {
                break;
            }
        }
        released
    }

    /// Release idle snapshots of one type in LRU order under byte pressure.
    /// The owner supplies the charge that dropping the last handle refunds.
    /// A borrowed entry or an externally shared snapshot stays discoverable.
    /// A zero charge leaves the entry alone. The caller must recheck admission.
    pub fn reclaim_idle_snapshots<T: Any + Send + Sync>(
        &mut self,
        want: u64,
        charge: impl Fn(&T) -> u64,
    ) -> u64 {
        if want == 0 {
            return 0;
        }
        let mut victims: Vec<_> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| {
                node.ref_count == 0 && node.snapshot.as_ref().is_some_and(|s| s.is::<T>())
            })
            .map(|(id, node)| (node.last_access, id))
            .collect();
        victims.sort_unstable();
        let mut released = 0u64;
        for (_, id) in victims {
            let slot = &mut self.nodes[id].snapshot;
            // Uniqueness rules out concurrent upgrades as well as strong pins.
            let Some(value) = slot
                .as_mut()
                .and_then(Arc::get_mut)
                .and_then(|s| s.downcast_ref::<T>())
            else {
                continue;
            };
            let bytes = charge(value);
            if bytes == 0 {
                continue;
            }
            *slot = None;
            self.prune(id);
            released = released.saturating_add(bytes);
            if released >= want {
                break;
            }
        }
        released
    }

    /// Evict the least recently used inactive snapshot.
    pub fn evict_lru_snapshot(&mut self) -> bool {
        let Some((id, _)) = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.ref_count == 0 && n.snapshot.is_some())
            .min_by_key(|(_, n)| n.last_access)
        else {
            return false;
        };
        self.nodes[id].snapshot = None;
        self.prune(id);
        true
    }

    /// Detach an exact inactive prefix. The caller owns page accounting.
    pub fn remove(&mut self, tokens: &[TokenId]) -> Vec<PageId> {
        let Some(id) = self.exact(tokens) else {
            return Vec::new();
        };
        if self.nodes[id].ref_count != 0 {
            return Vec::new();
        }
        self.detach(id)
    }

    /// Logical token positions in the trie, counting shared spans once.
    pub fn len(&self) -> usize {
        self.nodes.iter().map(|n| n.label.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes[ROOT].children.is_empty()
    }

    fn touch(&mut self, id: NodeId) {
        self.clock += 1;
        self.nodes[id].last_access = self.clock;
    }

    fn exact(&self, tokens: &[TokenId]) -> Option<NodeId> {
        self.longest(&[], tokens, |_| true)
            .filter(|(depth, _)| *depth == tokens.len())
            .map(|(_, id)| id)
    }

    fn longest(
        &self,
        mut first: &[TokenId],
        mut second: &[TokenId],
        accepts: impl Fn(&TrieNode) -> bool,
    ) -> Option<(usize, NodeId)> {
        let mut id = ROOT;
        let mut depth = 0;
        let mut best = None;
        loop {
            let node = &self.nodes[id];
            if accepts(node) {
                best = Some((depth, id));
            }
            let next = first.first().or_else(|| second.first());
            let Some(&child) = next.and_then(|token| node.children.get(token)) else {
                break;
            };
            // A compressed edge can straddle the join. Advance only after
            // both fragments match, never accepting an incomplete edge.
            let label = self.nodes[child].label.as_ref();
            let suffix = if first.is_empty() {
                label
            } else {
                let (left, right) = label.split_at(first.len().min(label.len()));
                let Some(rest) = first.strip_prefix(left) else {
                    break;
                };
                first = rest;
                right
            };
            let Some(rest) = second.strip_prefix(suffix) else {
                break;
            };
            second = rest;
            depth += label.len();
            id = child;
        }
        best
    }

    fn link(&mut self, parent: NodeId, label: &[TokenId]) -> NodeId {
        let id = self.free.pop().unwrap_or_else(|| {
            self.nodes.push(TrieNode::default());
            self.nodes.len() - 1
        });
        self.nodes[id].parent = parent;
        self.nodes[id].label = label.into();
        self.nodes[parent].children.insert(label[0], id);
        id
    }

    fn entry(&mut self, mut rest: &[TokenId]) -> NodeId {
        let mut id = ROOT;
        while let Some(first) = rest.first() {
            let Some(&child) = self.nodes[id].children.get(first) else {
                id = self.link(id, rest);
                break;
            };
            let edge = &self.nodes[child].label;
            let common = edge.iter().zip(rest).take_while(|(a, b)| a == b).count();
            if common == edge.len() {
                id = child;
            } else {
                // Split inside an edge. Keep the old endpoint, all its
                // descendants and every active borrow at their original IDs.
                let suffix: Box<[_]> = edge[common..].into();
                id = self.link(id, &rest[..common]);
                self.nodes[id].children.insert(suffix[0], child);
                self.nodes[child].parent = id;
                self.nodes[child].label = suffix;
            }
            rest = &rest[common..];
        }
        self.touch(id);
        id
    }

    fn detach(&mut self, id: NodeId) -> Vec<PageId> {
        let pages = std::mem::take(&mut self.nodes[id].page_ids);
        self.nodes[id].snapshot = None;
        self.prune(id);
        pages
    }

    // Retire only empty endpoints. A surviving child keeps its ID, including
    // when it also appears later in the same LRU eviction batch.
    fn prune(&mut self, mut id: NodeId) {
        while id != ROOT {
            let node = &self.nodes[id];
            if !node.page_ids.is_empty() || node.snapshot.is_some() || node.children.len() > 1 {
                break;
            }
            let node = std::mem::take(&mut self.nodes[id]);
            self.free.push(id);
            let parent = node.parent;
            let first = node.label[0];
            if let Some(&child) = node.children.values().next() {
                let mut label = node.label.into_vec();
                label.extend_from_slice(&self.nodes[child].label);
                self.nodes[child].label = label.into_boxed_slice();
                self.nodes[child].parent = parent;
                self.nodes[parent].children.insert(first, child);
                break;
            }
            self.nodes[parent].children.remove(&first);
            id = parent;
        }
    }
}

impl Default for PrefixCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, PageTable};

    fn page_table() -> PageTable {
        PageTable::new(2, 8)
    }

    #[test]
    fn radix_split_key_matches_contiguous_lookup_across_compressed_edges() {
        let mut cache = PrefixCache::new();
        let key = [1, 2, 3, 4, 5, 6, 7, 8];
        cache.insert_snapshot(&key[..3], Arc::new(3u32));
        cache.insert_snapshot(&key[..5], Arc::new(5u64));
        cache.insert_snapshot(&key, Arc::new(8u32));
        cache.insert_snapshot(&[1, 2, 3, 4, 9], Arc::new(9u32));
        for (query, expected) in [
            (&key[..], Some(8)),
            (&key[..7], Some(3)),
            (&key[..2], None),
            (&[1, 2, 3, 4, 9, 0], Some(5)),
            (&[1, 2, 3, 4, 5, 6, 0], Some(3)),
            (&[1, 0, 3, 4, 5], None),
        ] {
            let hit = cache.lookup_snapshot::<u32>(query);
            assert_eq!(hit.as_ref().map(|(depth, _)| *depth), expected);
            for split in 0..=query.len() {
                let (a, b) = query.split_at(split);
                assert_eq!(cache.lookup_snapshot_parts::<u32>(a, b), hit);
            }
        }
    }

    #[test]
    fn radix_long_history_splits_only_at_checkpoints_and_divergences() {
        // Exercise eviction and destruction on a small stack. An uncompressed
        // token chain would also retain every discarded branch here.
        std::thread::Builder::new()
            .stack_size(512 * 1024)
            .spawn(|| {
                let mut cache = PrefixCache::new();
                let mut key = vec![7; 32768];
                cache.insert_snapshot(&key, Arc::new(1u32));
                assert_eq!(cache.nodes.len(), 2);
                let cut = key.len() - 19;
                cache.insert_snapshot(&key[..cut], Arc::new(2u32));
                for turn in 1..=100 {
                    key[cut + 1] = turn + 10;
                    assert_eq!(cache.lookup_snapshot::<u32>(&key).unwrap().0, cut);
                    cache.insert_snapshot(&key, Arc::new(turn));
                    assert_eq!(*cache.lookup_snapshot::<u32>(&key).unwrap().1, turn);
                    assert_eq!(cache.len(), key.len() + 18);
                    assert!(cache.evict_lru_snapshot());
                    assert_eq!(cache.len(), key.len());
                    assert_eq!(cache.nodes.len(), 5);
                }
                cache.remove(&key[..cut]);
                assert_eq!(cache.nodes[ROOT].children.len(), 1);
                assert_eq!(cache.nodes.len() - cache.free.len(), 2);
                assert_eq!(cache.lookup_snapshot::<u32>(&key).unwrap().0, key.len());
                cache.remove(&key);
                assert!(cache.is_empty());
                assert_eq!(cache.len(), 0);
                // A dense checkpoint chain cannot compress. Its drop must still
                // use constant stack space.
                for depth in 1..=2048 {
                    cache.insert_snapshot(&key[..depth], Arc::new(depth));
                }
                assert_eq!(cache.len(), 2048);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn radix_overlap_reclaims_ancestors_and_children_in_one_batch() {
        let mut cache = PrefixCache::new();
        let mut table = page_table();
        let p = table.allocate(Device::Gpu(0)).unwrap();
        for key in [&[1, 2][..], &[1, 2, 3, 4], &[1, 2, 3, 5], &[1]] {
            cache.insert_pages(key, &[p], &mut table);
        }
        assert_eq!(cache.evict_lru(4, &mut table), [p; 4]);
        assert_eq!(table.pages[&p].ref_count, 1);
        assert!(cache.is_empty());
    }

    #[test]
    fn radix_pressure_skips_pinned_and_foreign_snapshots_and_stops_at_budget() {
        let mut cache = PrefixCache::new();
        let pin = Arc::new(1u64);
        cache.insert_snapshot(&[1], Arc::clone(&pin));
        cache.insert_snapshot(&[1, 2], Arc::new(10u64));
        cache.insert_snapshot(&[1, 2, 3], Arc::new(20u64));
        cache.insert_snapshot(&[1, 2, 3, 4], Arc::new(30u64));
        cache.insert_snapshot(&[1, 2, 3, 4, 5], Arc::new(40u64));
        cache.insert_snapshot(&[1, 2, 3, 4, 5, 6], Arc::new(50u32));
        // Touch the first idle entry. Reclaim the next two adjacent
        // ancestors while keeping the more recent child addressable.
        drop(cache.lookup_snapshot::<u64>(&[1, 2]).unwrap());
        assert_eq!(cache.reclaim_idle_snapshots(0, |n: &u64| *n), 0);
        assert_eq!(cache.reclaim_idle_snapshots(21, |n: &u64| *n), 50);
        assert_eq!(cache.lookup_snapshot::<u64>(&[1, 2, 3, 4]).unwrap().0, 2);
        assert_eq!(cache.lookup_snapshot::<u64>(&[1, 2, 3, 4, 5]).unwrap().0, 5);
        assert_eq!(cache.reclaim_idle_snapshots(u64::MAX, |n: &u64| *n), 50);
        assert_eq!(cache.reclaim_idle_snapshots(u64::MAX, |n: &u64| *n), 0);
        assert!(cache.lookup_snapshot::<u64>(&[1]).is_some());
        drop(pin);
        assert_eq!(cache.reclaim_idle_snapshots(u64::MAX, |n: &u64| *n), 1);
        assert_eq!(
            cache.reclaim_idle_snapshots(u64::MAX, |n: &u32| u64::from(*n)),
            50
        );
        assert!(cache.is_empty());
    }

    #[test]
    fn radix_snapshot_eviction_unlinks_keys_and_keeps_external_pins() {
        let mut cache = PrefixCache::new();
        cache.insert_snapshot(&[1, 2], Arc::new(42u32));
        cache.insert_snapshot(&[1, 2, 3, 4], Arc::new("unrelated"));
        let (matched, pin) = cache.lookup_snapshot::<u32>(&[1, 2, 3, 4]).unwrap();
        assert_eq!(matched, 2);
        assert!(cache.evict_lru_snapshot());
        assert_eq!(cache.len(), 2);
        assert!(cache.evict_lru_snapshot());
        assert!(cache.is_empty());
        assert_eq!(*pin, 42);
        assert_eq!(Arc::strong_count(&pin), 1);
    }

    #[test]
    fn radix_page_replacement_preserves_the_borrowed_generation() {
        let mut table = page_table();
        let first = table.allocate(Device::Gpu(0)).unwrap();
        let second = table.allocate(Device::Gpu(0)).unwrap();
        let mut cache = PrefixCache::new();
        let key = [4, 3, 2];
        cache.insert_pages(&key, &[first], &mut table);
        cache.insert_pages(&key, &[first], &mut table);
        assert_eq!(table.pages[&first].ref_count, 2);
        let retired = table.allocate(Device::Gpu(0)).unwrap();
        table.free(retired);
        for invalid in [retired, PageId::MAX] {
            assert_eq!(
                cache.insert_pages(&key, &[second, invalid], &mut table),
                PrefixMatch::default()
            );
            assert_eq!(table.pages[&second].ref_count, 1);
            assert_eq!(cache.lookup(&key), (key.len(), vec![first]));
        }
        let active = cache.lookup_shared(&key, &mut table);
        assert_eq!(cache.insert_pages(&key, &[second], &mut table), active);
        assert!(cache.remove(&key).is_empty());
        assert_eq!(cache.release_shared(&key, 3, &mut table), [first]);
        cache.insert_pages(&key, &[second], &mut table);
        assert_eq!(table.pages[&first].ref_count, 1);
        assert_eq!(table.pages[&second].ref_count, 2);
        assert_eq!(cache.evict_lru(1, &mut table), [second]);
        assert_eq!(table.pages[&second].ref_count, 1);
        assert!(cache.is_empty());
    }

    #[test]
    fn prefix_insert_lookup_partial_and_full_match() {
        let mut cache = PrefixCache::new();
        cache.insert(&[1, 2, 3], &[10, 11]);
        cache.insert(&[1, 2, 3, 4, 5], &[10, 11, 12]);

        assert_eq!(cache.lookup(&[1, 2]), (0, Vec::new()));
        assert_eq!(cache.lookup(&[1, 2, 3, 9]), (3, vec![10, 11]));
        assert_eq!(cache.lookup(&[1, 2, 3, 4, 5]), (5, vec![10, 11, 12]));
    }

    #[test]
    fn lookup_shared_increments_and_release_decrements_page_refs() {
        let mut table = page_table();
        let p0 = table.allocate(Device::Gpu(0)).unwrap();
        let p1 = table.allocate(Device::Gpu(0)).unwrap();
        assert_eq!(table.pages[&p0].ref_count, 1);

        let mut cache = PrefixCache::new();
        cache.insert_pages(&[42, 43], &[p0, p1], &mut table);
        assert_eq!(table.pages[&p0].ref_count, 2); // sequence + prefix cache

        let matched = cache.lookup_shared(&[42, 43, 99], &mut table);
        assert_eq!(matched.matched_tokens, 2);
        assert_eq!(matched.page_ids, vec![p0, p1]);
        assert_eq!(table.pages[&p0].ref_count, 3); // plus shared sequence

        let released = cache.release_shared(&[42, 43, 99], matched.matched_tokens, &mut table);
        assert_eq!(released, vec![p0, p1]);
        assert_eq!(table.pages[&p0].ref_count, 2);
    }

    #[test]
    fn eviction_skips_active_refs_and_releases_lru_pages() {
        let mut table = page_table();
        let p0 = table.allocate(Device::Gpu(0)).unwrap();
        let p1 = table.allocate(Device::Gpu(0)).unwrap();
        let p2 = table.allocate(Device::Gpu(0)).unwrap();
        let mut cache = PrefixCache::new();
        cache.insert_pages(&[1], &[p0], &mut table);
        cache.insert_pages(&[2], &[p1], &mut table);
        cache.insert_pages(&[3], &[p2], &mut table);
        let active = cache.lookup_shared(&[1], &mut table);
        assert_eq!(active.page_ids, vec![p0]);

        let evicted = cache.evict_lru(2, &mut table);

        assert_eq!(evicted, vec![p1, p2]);
        assert_eq!(table.pages[&p0].ref_count, 3);
        assert_eq!(table.pages[&p1].ref_count, 1);
        assert_eq!(table.pages[&p2].ref_count, 1);
        assert_eq!(cache.lookup(&[2]), (0, Vec::new()));
        assert_eq!(cache.lookup(&[3]), (0, Vec::new()));
    }

    #[test]
    fn release_and_eviction_are_safe_for_missing_or_active_entries() {
        let mut table = page_table();
        let page = table.allocate(Device::Gpu(0)).unwrap();
        let mut cache = PrefixCache::new();
        cache.insert_pages(&[7, 8], &[page], &mut table);

        assert!(cache.release_shared(&[7, 8], 0, &mut table).is_empty());
        assert!(cache.release_shared(&[7], 2, &mut table).is_empty());
        assert!(cache.release_shared(&[9, 9], 2, &mut table).is_empty());

        let matched = cache.lookup_shared(&[7, 8], &mut table);
        assert_eq!(cache.evict_lru(1, &mut table), Vec::<PageId>::new());
        assert_eq!(
            cache.release_shared(&[7, 8], matched.matched_tokens, &mut table),
            vec![page]
        );
        assert_eq!(cache.evict_lru(1, &mut table), vec![page]);
        assert!(cache.evict_lru(1, &mut table).is_empty());
    }

    #[test]
    fn snapshots_are_looked_up_at_the_longest_semantic_prefix() {
        let mut cache = PrefixCache::new();
        cache.insert_snapshot(&[1, 2], Arc::new(String::from("system")));
        cache.insert_snapshot(&[1, 2, 3, 4], Arc::new(String::from("fork")));

        let (matched, snapshot) = cache
            .lookup_snapshot::<String>(&[1, 2, 3, 4, 99])
            .expect("snapshot hit");

        assert_eq!(matched, 4);
        assert_eq!(snapshot.as_str(), "fork");
    }

    #[test]
    fn interleaved_prefix_borrow_release_and_eviction_stress() {
        const PREFIX_COUNT: usize = 1024;
        const LOOKUP_ROUNDS: usize = 128;

        fn prefix(index: usize) -> [TokenId; 3] {
            [
                7,
                (index / 256) as TokenId + 10,
                (index % 256) as TokenId + 100,
            ]
        }

        let mut table = PageTable::new(1, PREFIX_COUNT);
        let pages = (0..PREFIX_COUNT)
            .map(|_| {
                table
                    .allocate(Device::Gpu(0))
                    .expect("stress pool has room")
            })
            .collect::<Vec<_>>();
        let mut cache = PrefixCache::new();
        for (index, &page) in pages.iter().enumerate() {
            cache.insert_pages(&prefix(index), &[page], &mut table);
            assert_eq!(table.pages[&page].ref_count, 2);
        }

        // EngineDriver serializes logical requests through this same mutation
        // path. Exercise more than 100k interleaved borrower lifetimes.
        for round in 0..LOOKUP_ROUNDS {
            for (index, &page) in pages.iter().enumerate() {
                let mut query = prefix(index).to_vec();
                query.push(10_000 + round as TokenId);
                let matched = cache.lookup_shared(&query, &mut table);
                assert_eq!(matched.matched_tokens, 3);
                assert_eq!(matched.page_ids, vec![page]);
                assert_eq!(table.pages[&page].ref_count, 3);
                assert_eq!(
                    cache.release_shared(&query, matched.matched_tokens, &mut table),
                    vec![page]
                );
                assert_eq!(table.pages[&page].ref_count, 2);
            }
        }

        // Keep one quarter of the prefixes borrowed while LRU reclaims every
        // inactive entry, then release and reclaim the remainder.
        let mut active = Vec::new();
        for index in (0..PREFIX_COUNT).step_by(4) {
            let query = prefix(index).to_vec();
            let matched = cache.lookup_shared(&query, &mut table);
            active.push((query, matched.matched_tokens, pages[index]));
        }
        let evicted = cache.evict_lru(PREFIX_COUNT, &mut table);
        assert_eq!(evicted.len(), PREFIX_COUNT - active.len());
        for &(ref query, matched_tokens, page) in &active {
            assert_eq!(table.pages[&page].ref_count, 3);
            cache.release_shared(query, matched_tokens, &mut table);
            assert_eq!(table.pages[&page].ref_count, 2);
        }
        assert_eq!(
            cache.evict_lru(PREFIX_COUNT, &mut table).len(),
            active.len()
        );
        assert!(pages.iter().all(|page| table.pages[page].ref_count == 1));
    }
}

#[cfg(test)]
mod eviction_stats_tests {
    use super::*;
    use crate::Device;

    #[test]
    fn reclaiming_a_cached_prefix_is_counted_as_an_eviction() {
        let mut table = PageTable::new(16, 8);
        let pages: Vec<PageId> = (0..3)
            .map(|_| table.allocate(Device::Gpu(0)).expect("pool has room"))
            .collect();
        let mut cache = PrefixCache::new();
        cache.insert(&[1, 2, 3], &pages);
        let before = table.stats().prefix_evictions;

        let released = cache.evict_lru(3, &mut table);

        assert_eq!(released.len(), pages.len());
        assert_eq!(
            table.stats().prefix_evictions - before,
            pages.len() as u64,
            "pages reclaimed from the prefix cache must be distinguishable from ordinary frees"
        );
    }
}

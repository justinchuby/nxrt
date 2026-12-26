use super::{
    video_association::Sam3VideoAssociation, video_detections::read_video_policy,
    video_update::Sam3VideoNewObject,
};
use crate::ImportOptions;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

#[derive(Deserialize)]
struct Config {
    hotstart_delay: Option<usize>,
    hotstart_unmatch_thresh: Option<usize>,
    hotstart_dup_thresh: Option<usize>,
    suppress_unmatched_only_within_hotstart: Option<bool>,
    init_trk_keep_alive: Option<i64>,
    min_trk_keep_alive: Option<i64>,
    max_trk_keep_alive: Option<i64>,
    decrease_trk_keep_alive_for_empty_masklets: Option<bool>,
}

pub struct Sam3VideoLifecycle {
    delay: usize,
    unmatched: usize,
    duplicate: usize,
    suppress_outside_hotstart: bool,
    initial: i64,
    min: i64,
    max: i64,
    decrease_empty: bool,
}

#[derive(Clone, Default)]
pub struct Sam3VideoLifecycleState {
    tracks: BTreeMap<usize, Track>,
    overlaps: BTreeMap<(usize, usize), usize>,
}

#[derive(Clone)]
struct Track {
    first_frame: usize,
    keep_alive: i64,
    misses: usize,
}

impl Sam3VideoLifecycleState {
    pub(super) fn active_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.tracks.keys().copied()
    }
}

pub struct Sam3VideoLifecycleUpdate {
    pub next: Sam3VideoLifecycleState,
    pub removed: BTreeSet<usize>,
    pub suppressed: BTreeSet<usize>,
}

/// Import the parent model's keep-alive and hotstart policy.
pub fn import_sam3_video_lifecycle(
    directory: &Path,
    options: ImportOptions,
) -> Result<Sam3VideoLifecycle> {
    let config: Config = read_video_policy(directory, options)?;
    let policy = Sam3VideoLifecycle {
        delay: config.hotstart_delay.unwrap_or(15),
        unmatched: config.hotstart_unmatch_thresh.unwrap_or(8),
        duplicate: config.hotstart_dup_thresh.unwrap_or(8),
        suppress_outside_hotstart: !config
            .suppress_unmatched_only_within_hotstart
            .unwrap_or(true),
        initial: config.init_trk_keep_alive.unwrap_or(30),
        min: config.min_trk_keep_alive.unwrap_or(-1),
        max: config.max_trk_keep_alive.unwrap_or(30),
        decrease_empty: config
            .decrease_trk_keep_alive_for_empty_masklets
            .unwrap_or(false),
    };
    ensure!(
        policy.min <= policy.initial && policy.initial <= policy.max,
        "init_trk_keep_alive must lie between min_trk_keep_alive and max_trk_keep_alive"
    );
    ensure!(
        policy.delay == 0 || (policy.unmatched <= policy.delay && policy.duplicate <= policy.delay),
        "hotstart_unmatch_thresh and hotstart_dup_thresh must not exceed enabled hotstart_delay"
    );
    Ok(policy)
}

impl Sam3VideoLifecycle {
    /// Advance caller-owned lifecycle metadata without writing frame memory.
    /// For an independent replay or branch, supply the corresponding prior
    /// snapshot. Streaming accumulates counters but does not remove or suppress.
    pub fn advance(
        &self,
        prior: &Sam3VideoLifecycleState,
        frame: usize,
        reverse: bool,
        streaming: bool,
        association: &Sam3VideoAssociation,
        new_objects: &[Sam3VideoNewObject],
    ) -> Result<Sam3VideoLifecycleUpdate> {
        let mut next = prior.clone();
        let matched: BTreeSet<_> = association
            .matched_tracks
            .iter()
            .flatten()
            .copied()
            .collect();
        let unmatched: BTreeSet<_> = association.unmatched_tracks.iter().copied().collect();
        let empty: BTreeSet<_> = association.empty_tracks.iter().copied().collect();
        for &id in matched.iter().chain(&unmatched).chain(&empty) {
            ensure!(
                prior.tracks.contains_key(&id),
                "association references inactive object {id}; use association and lifecycle snapshots from the same frame"
            );
        }
        for object in new_objects {
            let id = object.object_id;
            ensure!(
                !next.tracks.contains_key(&id),
                "new object {id} is already active; use the frame admission plan"
            );
            next.tracks.insert(
                id,
                Track {
                    first_frame: frame,
                    keep_alive: self.initial,
                    misses: 0,
                },
            );
        }
        for id in &matched {
            let track = next.tracks.get_mut(id).context("missing matched track")?;
            track.keep_alive = track.keep_alive.saturating_add(1).min(self.max);
        }
        for id in &unmatched {
            let track = next.tracks.get_mut(id).context("missing unmatched track")?;
            track.misses = track.misses.saturating_add(1);
            track.keep_alive = track.keep_alive.saturating_sub(1).max(self.min);
        }
        if self.decrease_empty {
            for id in &empty {
                let track = next.tracks.get_mut(id).context("missing empty track")?;
                track.keep_alive = track.keep_alive.saturating_sub(1).max(self.min);
            }
        }
        for group in &association.matched_tracks {
            let Some(&first) = group.iter().min_by_key(|&&id| {
                let start = next.tracks[&id].first_frame;
                if reverse { usize::MAX - start } else { start }
            }) else {
                continue;
            };
            for &id in group.iter().filter(|&&id| id != first) {
                let count = next.overlaps.entry((first, id)).or_default();
                *count = count.saturating_add(1);
            }
        }
        let mut removed = BTreeSet::new();
        let mut suppressed = BTreeSet::new();
        if !streaming {
            let in_hotstart = |start: usize| {
                let age = if reverse {
                    start.checked_sub(frame)
                } else {
                    frame.checked_sub(start)
                };
                age.is_some_and(|age| age < self.delay)
            };
            for (&id, track) in &next.tracks {
                if track.misses > 0
                    && track.misses >= self.unmatched
                    && in_hotstart(track.first_frame)
                {
                    removed.insert(id);
                } else if track.misses > 0
                    && track.keep_alive <= 0
                    && self.suppress_outside_hotstart
                {
                    suppressed.insert(id);
                }
            }
            for (&(_, id), &count) in &next.overlaps {
                if count >= self.duplicate && in_hotstart(next.tracks[&id].first_frame) {
                    removed.insert(id);
                    suppressed.remove(&id);
                }
            }
            next.tracks.retain(|id, _| !removed.contains(id));
            next.overlaps.retain(|&(_, id), _| !removed.contains(&id));
        }
        Ok(Sam3VideoLifecycleUpdate {
            next,
            removed,
            suppressed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn association(
        matches: &[&[usize]],
        unmatched: &[usize],
        empty: &[usize],
    ) -> Sam3VideoAssociation {
        Sam3VideoAssociation {
            new_detections: Vec::new(),
            matched_tracks: matches.iter().map(|group| group.to_vec()).collect(),
            unmatched_tracks: unmatched.to_vec(),
            empty_tracks: empty.to_vec(),
            reconditioning_candidates: BTreeMap::new(),
        }
    }

    #[test]
    fn sam3_video_lifecycle_keeps_streaming_and_reverse_branches_independent() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{
            "model_type":"sam3_video","hotstart_delay":3,"hotstart_unmatch_thresh":2,
            "hotstart_dup_thresh":2,"init_trk_keep_alive":1,"max_trk_keep_alive":2,
            "suppress_unmatched_only_within_hotstart":false,
            "decrease_trk_keep_alive_for_empty_masklets":true
        }"#,
        )
        .unwrap();
        let policy = import_sam3_video_lifecycle(dir.path(), ImportOptions::default()).unwrap();
        let initial = Sam3VideoLifecycleState::default();
        let admission = |id| Sam3VideoNewObject {
            object_id: id,
            detection_index: id,
            prompt_id: 0,
        };
        let no_matches = association(&[], &[], &[]);
        let parent = policy
            .advance(&initial, 10, true, false, &no_matches, &[admission(0)])
            .unwrap()
            .next;
        let parent = policy
            .advance(&parent, 9, true, false, &no_matches, &[admission(1)])
            .unwrap()
            .next;
        let overlaps = association(&[&[1, 0], &[1, 0]], &[], &[]);
        let offline = policy
            .advance(&parent, 8, true, false, &overlaps, &[])
            .unwrap();
        assert_eq!(offline.removed, BTreeSet::from([1]));
        let streaming = policy
            .advance(&parent, 8, true, true, &overlaps, &[])
            .unwrap();
        assert!(streaming.removed.is_empty());
        assert!(streaming.suppressed.is_empty());

        let miss = association(&[], &[1], &[0]);
        let update = policy.advance(&parent, 8, true, false, &miss, &[]).unwrap();
        assert!(update.removed.is_empty());
        assert_eq!(update.suppressed, BTreeSet::from([1]));
        let early = policy
            .advance(&update.next, 7, true, false, &miss, &[])
            .unwrap();
        assert_eq!(early.removed, BTreeSet::from([1]));
        let late = policy
            .advance(&update.next, 6, true, false, &miss, &[])
            .unwrap();
        assert!(late.removed.is_empty());
        assert_eq!(late.suppressed, BTreeSet::from([1]));
        assert!(
            policy
                .advance(&offline.next, 7, true, false, &miss, &[])
                .is_err()
        );
    }
}

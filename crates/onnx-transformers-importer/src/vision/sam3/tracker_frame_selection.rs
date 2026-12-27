use super::tracker_memory::read_video_config;
use crate::ImportOptions;
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::{collections::BTreeMap, num::NonZeroUsize, path::Path};

#[derive(Deserialize)]
struct Config {
    num_maskmem: Option<NonZeroUsize>,
    max_cond_frame_num: Option<i64>,
    max_object_pointers_in_encoder: Option<NonZeroUsize>,
    enable_temporal_pos_encoding_for_object_pointers: Option<bool>,
}

/// A committed frame and its slot in the caller's typed frame bank.
#[derive(Clone, Copy, Debug)]
pub struct Sam3TrackerStoredFrame {
    pub frame: usize,
    pub slot: i64,
}

#[derive(Debug, PartialEq)]
pub struct Sam3TrackerFrameSelection {
    pub read_slots: Vec<i64>,
    pub relative_offsets: Vec<i64>,
    pub read_pointer_slots: Vec<i64>,
    pub normalized_temporal_offsets: Option<Vec<f32>>,
}

pub struct Sam3TrackerFrameSelector {
    conditioning_limit: Option<usize>,
    recent_memory: usize,
    pointer_window: usize,
    temporal_pointer_positions: bool,
}

/// Resolve the inference-time Tracker Video frame selection policy from config.
pub fn import_sam3_tracker_frame_selector(
    directory: &Path,
    options: ImportOptions,
) -> Result<Sam3TrackerFrameSelector> {
    let config: Config = read_video_config(directory, options)?;
    let conditioning_limit = match config.max_cond_frame_num.unwrap_or(4) {
        -1 => None,
        n @ 2.. => Some(usize::try_from(n).context("max_cond_frame_num exceeds host usize")?),
        n => {
            bail!("unsupported max_cond_frame_num={n}; use -1 or at least two conditioning frames")
        }
    };
    Ok(Sam3TrackerFrameSelector {
        conditioning_limit,
        recent_memory: config.num_maskmem.map_or(7, NonZeroUsize::get) - 1,
        pointer_window: config
            .max_object_pointers_in_encoder
            .map_or(16, NonZeroUsize::get),
        temporal_pointer_positions: config
            .enable_temporal_pos_encoding_for_object_pointers
            .unwrap_or(true),
    })
}

impl Sam3TrackerFrameSelector {
    /// Ordinary tracked frames strictly older than this cutoff can be evicted
    /// before `next_frame`, provided the stream will only advance forward.
    /// Conditioning frames never qualify: even old ones can supply pointers.
    pub fn forward_stream_eviction_cutoff(&self, next_frame: usize) -> usize {
        let retained_distance = self.recent_memory.max(self.pointer_window - 1);
        next_frame.saturating_sub(retained_distance)
    }

    /// Plan reads for one object's tracking step. Keep conditioning frames in
    /// insertion order for stable ties. Use `None` for a streaming video and
    /// `Some(total_frames)` for a finite video. The initial conditioning frame
    /// bypasses this selector and uses the model's no-memory path.
    pub fn select(
        &self,
        current: usize,
        reverse: bool,
        total_frames: Option<NonZeroUsize>,
        conditioning: &[Sam3TrackerStoredFrame],
        tracked: &[Sam3TrackerStoredFrame],
    ) -> Result<Sam3TrackerFrameSelection> {
        let total_frames = total_frames.map(NonZeroUsize::get);
        ensure!(
            total_frames.is_none_or(|count| current < count),
            "current frame {current} is outside the video; supply a valid frame index"
        );
        ensure!(
            !conditioning.is_empty(),
            "tracker propagation requires at least one committed conditioning frame"
        );
        let index = |frames: &[Sam3TrackerStoredFrame]| {
            let mut index = BTreeMap::new();
            for entry in frames {
                ensure!(
                    entry.slot >= 0 && total_frames.is_none_or(|count| entry.frame < count),
                    "stored tracker frame {} has an invalid slot {} or lies outside the video",
                    entry.frame,
                    entry.slot
                );
                ensure!(
                    index.insert(entry.frame, entry.slot).is_none(),
                    "tracker frame {} occurs twice in one history; provide one committed slot per frame",
                    entry.frame
                );
            }

            Ok::<_, anyhow::Error>(index)
        };
        let mut unselected = index(conditioning)?;
        let tracked = index(tracked)?;
        let mut selected = Vec::new();
        if let Some(limit) = self
            .conditioning_limit
            .filter(|&limit| conditioning.len() > limit)
        {
            let before = unselected
                .range(..current)
                .next_back()
                .map(|(&frame, _)| frame);
            let after = unselected.range(current..).next().map(|(&frame, _)| frame);
            for frame in before.into_iter().chain(after) {
                let slot = unselected
                    .remove(&frame)
                    .context("selected conditioning frame is missing from the indexed history")?;
                selected.push(slot);
            }
            let mut remaining = conditioning
                .iter()
                .filter(|entry| unselected.contains_key(&entry.frame))
                .collect::<Vec<_>>();
            remaining.sort_by_key(|entry| entry.frame.abs_diff(current));
            for entry in remaining.into_iter().take(limit - selected.len()) {
                unselected.remove(&entry.frame);
                selected.push(entry.slot);
            }
        } else {
            selected.extend(conditioning.iter().map(|entry| entry.slot));
            unselected.clear();
        }
        let mut relative_offsets = vec![0; selected.len()];
        let distance = |frame: usize| {
            if reverse {
                frame.checked_sub(current)
            } else {
                current.checked_sub(frame)
            }
        };
        let mut recent = unselected;
        recent.extend(tracked.iter().map(|(&frame, &slot)| (frame, slot)));
        let mut recent = recent
            .into_iter()
            .filter_map(|(frame, slot)| {
                distance(frame)
                    .filter(|&n| n > 0 && n <= self.recent_memory)
                    .map(|n| (slot, n))
            })
            .collect::<Vec<_>>();
        recent.sort_unstable_by_key(|&(_, offset)| std::cmp::Reverse(offset));
        for (slot, offset) in recent {
            selected.push(slot);
            relative_offsets
                .push(i64::try_from(offset).context("tracker memory frame offset exceeds Int64")?);
        }
        let pointer_window =
            total_frames.map_or(self.pointer_window, |count| count.min(self.pointer_window));
        let mut pointers = conditioning
            .iter()
            .filter_map(|entry| distance(entry.frame).map(|offset| (entry.slot, offset)))
            .collect::<Vec<_>>();
        let mut recent_pointers = tracked
            .iter()
            .filter_map(|(&frame, &slot)| {
                distance(frame)
                    .filter(|&n| n > 0 && n < pointer_window)
                    .map(|n| (slot, n))
            })
            .collect::<Vec<_>>();
        recent_pointers.sort_unstable_by_key(|&(_, offset)| offset);
        pointers.extend(recent_pointers);
        ensure!(
            !self.temporal_pointer_positions || pointer_window > 1 || pointers.is_empty(),
            "tracker pointer positions require a window of at least two frames; bypass memory attention for an initial frame or disable temporal pointer positions"
        );
        Ok(Sam3TrackerFrameSelection {
            read_slots: selected,
            relative_offsets,
            read_pointer_slots: pointers.iter().map(|&(slot, _)| slot).collect(),
            normalized_temporal_offsets: self.temporal_pointer_positions.then(|| {
                pointers
                    .iter()
                    .map(|&(_, offset)| offset as f32 / (pointer_window - 1) as f32)
                    .collect()
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_eviction_keeps_the_full_spatial_and_pointer_read_windows() {
        let conditioning = [Sam3TrackerStoredFrame { frame: 0, slot: 0 }];
        let tracked = (1..8)
            .map(|frame| Sam3TrackerStoredFrame {
                frame,
                slot: frame as i64,
            })
            .collect::<Vec<_>>();
        for (recent_memory, pointer_window, expected_cutoff) in [(2, 6, 3), (5, 2, 3), (0, 1, 8)] {
            let selector = Sam3TrackerFrameSelector {
                conditioning_limit: None,
                recent_memory,
                pointer_window,
                temporal_pointer_positions: false,
            };
            let cutoff = selector.forward_stream_eviction_cutoff(8);
            assert_eq!(cutoff, expected_cutoff);
            assert_eq!(selector.forward_stream_eviction_cutoff(0), 0);
            let retained = &tracked[tracked.partition_point(|entry| entry.frame < cutoff)..];
            for current in 8..=15 {
                let full = selector
                    .select(current, false, None, &conditioning, &tracked)
                    .unwrap();
                let bounded = selector
                    .select(current, false, None, &conditioning, retained)
                    .unwrap();
                assert_eq!(full, bounded, "next frame {current}");
                assert!(bounded.read_pointer_slots.contains(&0));
            }
        }
    }
}

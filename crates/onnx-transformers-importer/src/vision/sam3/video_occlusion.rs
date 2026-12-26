use super::{
    video_association::Sam3VideoAssociationTrack,
    video_detections::{mask_overlap, read_video_policy},
};
use crate::ImportOptions;
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
    path::Path,
};

#[derive(Deserialize)]
struct Config {
    suppress_overlapping_based_on_recent_occlusion_threshold: Option<f32>,
}

pub struct Sam3VideoOcclusionPolicy {
    threshold: f32,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Sam3VideoOcclusionUpdate {
    /// Replace these tracks' mask logits with `-10` before encoding memory.
    pub suppressed: BTreeSet<usize>,
    /// Last occluded frame per currently supplied object. Absence means never occluded.
    pub last_occluded: BTreeMap<usize, usize>,
}

/// Import overlap suppression based on prior occlusions within a prompt group.
pub fn import_sam3_video_occlusion_policy(
    directory: &Path,
    options: ImportOptions,
) -> Result<Sam3VideoOcclusionPolicy> {
    let config: Config = read_video_policy(directory, options)?;
    let threshold = config
        .suppress_overlapping_based_on_recent_occlusion_threshold
        .unwrap_or(0.7);
    ensure!(
        (0. ..=1.).contains(&threshold),
        "suppress_overlapping_based_on_recent_occlusion_threshold={threshold} must be in [0, 1]"
    );
    Ok(Sam3VideoOcclusionPolicy { threshold })
}

impl Sam3VideoOcclusionPolicy {
    /// Compare overlapping masks against the prior snapshot, not against other
    /// decisions made on this frame. Unknown or tied occlusion times do not
    /// decide a pair. Hotstart removal is handled by the lifecycle policy.
    pub fn advance(
        &self,
        frame: usize,
        reverse: bool,
        tracks: &[Sam3VideoAssociationTrack<'_>],
        pixels: NonZeroUsize,
        prior: &BTreeMap<usize, usize>,
    ) -> Result<Sam3VideoOcclusionUpdate> {
        let mut seen = BTreeSet::new();
        for track in tracks {
            ensure!(
                seen.insert(track.object_id),
                "duplicate object {} in occlusion inputs; pass one mask per track",
                track.object_id
            );
            ensure!(
                track.mask_logits.len() == pixels.get(),
                "object {} has {} mask logits; pass {} logits on the common raster",
                track.object_id,
                track.mask_logits.len(),
                pixels
            );
        }
        let mut suppressed = BTreeSet::new();
        for (i, a) in tracks.iter().enumerate() {
            let Some(&a_time) = prior.get(&a.object_id) else {
                continue;
            };
            for b in &tracks[i + 1..] {
                if a.prompt_id != b.prompt_id {
                    continue;
                }
                let Some(&b_time) = prior.get(&b.object_id) else {
                    continue;
                };
                if a_time != b_time && mask_overlap(a.mask_logits, b.mask_logits) >= self.threshold
                {
                    suppressed.insert(if (a_time > b_time) != reverse {
                        a.object_id
                    } else {
                        b.object_id
                    });
                }
            }
        }
        let last_occluded = tracks
            .iter()
            .filter_map(|track| {
                let id = track.object_id;
                if suppressed.contains(&id) || !track.mask_logits.iter().any(|&x| x > 0.) {
                    Some((id, frame))
                } else {
                    prior.get(&id).map(|&time| (id, time))
                }
            })
            .collect();
        Ok(Sam3VideoOcclusionUpdate {
            suppressed,
            last_occluded,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sam3_video_occlusion_uses_prior_times_and_prompt_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"model_type":"sam3_video","suppress_overlapping_based_on_recent_occlusion_threshold":0.5}"#).unwrap();
        let policy =
            import_sam3_video_occlusion_policy(dir.path(), ImportOptions::default()).unwrap();
        let full = [1., 1.];
        let half = [1., 0.];
        let empty = [0., -1.];
        let tracks = [
            Sam3VideoAssociationTrack {
                object_id: 1,
                prompt_id: 0,
                mask_logits: &full,
            },
            Sam3VideoAssociationTrack {
                object_id: 2,
                prompt_id: 0,
                mask_logits: &half,
            },
            Sam3VideoAssociationTrack {
                object_id: 3,
                prompt_id: 1,
                mask_logits: &full,
            },
            Sam3VideoAssociationTrack {
                object_id: 4,
                prompt_id: 0,
                mask_logits: &half,
            },
            Sam3VideoAssociationTrack {
                object_id: 5,
                prompt_id: 0,
                mask_logits: &empty,
            },
        ];
        let prior = BTreeMap::from([(1, 2), (2, 3), (3, 4), (9, 1)]);
        let pixels = NonZeroUsize::new(2).unwrap();
        let forward = policy.advance(5, false, &tracks, pixels, &prior).unwrap();
        assert_eq!(forward.suppressed, BTreeSet::from([2]));
        assert_eq!(
            forward.last_occluded,
            BTreeMap::from([(1, 2), (2, 5), (3, 4), (5, 5)])
        );
        let reverse = policy.advance(1, true, &tracks, pixels, &prior).unwrap();
        assert_eq!(reverse.suppressed, BTreeSet::from([1]));
        assert_eq!(reverse.last_occluded[&1], 1);
        assert!(
            policy
                .advance(5, false, &tracks, NonZeroUsize::MIN, &prior)
                .is_err()
        );
    }
}

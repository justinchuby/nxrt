use super::video_detections::{mask_overlap, read_video_policy};
use crate::ImportOptions;
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{collections::BTreeMap, num::NonZeroUsize, path::Path};

#[derive(Deserialize)]
struct Config {
    assoc_iou_thresh: Option<f32>,
    trk_assoc_iou_thresh: Option<f32>,
    new_det_thresh: Option<f32>,
    high_conf_thresh: Option<f32>,
    high_iou_thresh: Option<f32>,
}

pub struct Sam3VideoAssociator {
    detection_iou: f32,
    track_iou: f32,
    new_score: f32,
    high_score: f32,
    high_iou: f32,
}

pub struct Sam3VideoAssociationDetection<'a> {
    pub prompt_id: usize,
    pub score: f32,
    pub mask_logits: &'a [f32],
}

pub struct Sam3VideoAssociationTrack<'a> {
    pub object_id: usize,
    pub prompt_id: usize,
    pub mask_logits: &'a [f32],
}

#[derive(Debug, PartialEq, Eq)]
pub struct Sam3VideoAssociation {
    /// Indices in the supplied detection order.
    pub new_detections: Vec<usize>,
    pub unmatched_tracks: Vec<usize>,
    /// One list of object IDs per detection, in the supplied track order.
    pub matched_tracks: Vec<Vec<usize>>,
    /// Object ID to the last qualifying detection that picked it as best track.
    pub reconditioning_candidates: BTreeMap<usize, usize>,
    pub empty_tracks: Vec<usize>,
}

pub fn import_sam3_video_associator(
    directory: &Path,
    options: ImportOptions,
) -> Result<Sam3VideoAssociator> {
    let config: Config = read_video_policy(directory, options)?;
    let policy = Sam3VideoAssociator {
        detection_iou: config.assoc_iou_thresh.unwrap_or(0.1),
        track_iou: config.trk_assoc_iou_thresh.unwrap_or(0.5),
        new_score: config.new_det_thresh.unwrap_or(0.7),
        high_score: config.high_conf_thresh.unwrap_or(0.8),
        high_iou: config.high_iou_thresh.unwrap_or(0.8),
    };
    for (field, value) in [
        ("assoc_iou_thresh", policy.detection_iou),
        ("trk_assoc_iou_thresh", policy.track_iou),
        ("new_det_thresh", policy.new_score),
        ("high_conf_thresh", policy.high_score),
        ("high_iou_thresh", policy.high_iou),
    ] {
        ensure!(
            (0. ..=1.).contains(&value),
            "{field}={value} must be in [0, 1]"
        );
    }
    Ok(policy)
}

impl Sam3VideoAssociator {
    /// Compare positive-logit masks on a common raster. Association is
    /// many-to-one and restricted to detections and tracks of the same prompt.
    /// This computes candidates only; no object or frame state is mutated.
    pub fn associate(
        &self,
        detections: &[Sam3VideoAssociationDetection<'_>],
        tracks: &[Sam3VideoAssociationTrack<'_>],
        pixels: NonZeroUsize,
    ) -> Result<Sam3VideoAssociation> {
        let pixels = pixels.get();
        for (i, detection) in detections.iter().enumerate() {
            ensure!(
                detection.mask_logits.len() == pixels && (0. ..=1.).contains(&detection.score),
                "detection {i} needs {pixels} mask logits and a probability in [0, 1]; got {} logits and score {}",
                detection.mask_logits.len(),
                detection.score
            );
        }
        let mut ids = std::collections::BTreeSet::new();
        for track in tracks {
            ensure!(
                track.mask_logits.len() == pixels,
                "track {} needs {pixels} mask logits on the detection raster; got {}",
                track.object_id,
                track.mask_logits.len()
            );
            ensure!(
                ids.insert(track.object_id),
                "track {} occurs twice; provide one mask per object",
                track.object_id
            );
        }
        let mut result = Sam3VideoAssociation {
            new_detections: Vec::new(),
            unmatched_tracks: Vec::new(),
            matched_tracks: Vec::with_capacity(detections.len()),
            reconditioning_candidates: BTreeMap::new(),
            empty_tracks: Vec::new(),
        };
        let mut track_matches = vec![false; tracks.len()];
        for (i, detection) in detections.iter().enumerate() {
            let mut matched = Vec::new();
            let mut best = None;
            for (j, track) in tracks.iter().enumerate() {
                if track.prompt_id != detection.prompt_id {
                    continue;
                }
                let iou = mask_overlap(detection.mask_logits, track.mask_logits);
                track_matches[j] |= iou >= self.track_iou;
                if iou >= self.detection_iou {
                    matched.push(track.object_id);
                }
                if best.is_none_or(|(_, maximum)| iou > maximum) {
                    best = Some((track.object_id, iou));
                }
            }
            if tracks.is_empty() || (matched.is_empty() && detection.score >= self.new_score) {
                result.new_detections.push(i);
            } else if detection.score >= self.high_score
                && let Some((object, iou)) = best
                && iou >= self.high_iou
            {
                result.reconditioning_candidates.insert(object, i);
            }
            result.matched_tracks.push(matched);
        }
        for (track, matched) in tracks.iter().zip(track_matches) {
            if !track.mask_logits.iter().any(|&value| value > 0.) {
                result.empty_tracks.push(track.object_id);
            } else if !matched {
                result.unmatched_tracks.push(track.object_id);
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sam3_video_association_keeps_asymmetric_thresholds_and_prompt_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"sam3_video"}"#,
        )
        .unwrap();
        let policy = import_sam3_video_associator(dir.path(), ImportOptions::default()).unwrap();
        let pixels = NonZeroUsize::new(4).unwrap();
        let a = [1., 1., 0., 0.];
        let b = [1., 0., 1., 0.];
        let c = [0., 0., 0., 1.];
        let empty = [0.; 4];
        let track = |object_id, prompt_id, mask_logits| Sam3VideoAssociationTrack {
            object_id,
            prompt_id,
            mask_logits,
        };
        let detection = |prompt_id, score, mask_logits| Sam3VideoAssociationDetection {
            prompt_id,
            score,
            mask_logits,
        };
        let tracks = [
            track(11, 0, &a),
            track(12, 0, &b),
            track(13, 1, &a),
            track(14, 0, &empty),
        ];
        let detections = [
            detection(0, 0.95, &a),
            detection(0, 0.8, &a),
            detection(1, 0.7, &c),
            detection(1, 0.69, &c),
        ];
        let actual = policy.associate(&detections, &tracks, pixels).unwrap();
        assert_eq!(
            actual,
            Sam3VideoAssociation {
                new_detections: vec![2],
                unmatched_tracks: vec![12, 13],
                matched_tracks: vec![vec![11, 12], vec![11, 12], vec![], vec![]],
                reconditioning_candidates: BTreeMap::from([(11, 1)]),
                empty_tracks: vec![14],
            }
        );
        assert_eq!(
            policy
                .associate(&detections, &[], pixels)
                .unwrap()
                .new_detections,
            [0, 1, 2, 3]
        );
        assert_eq!(
            policy
                .associate(&[], &tracks, pixels)
                .unwrap()
                .unmatched_tracks,
            [11, 12, 13]
        );
        assert!(
            policy
                .associate(&detections, &tracks, NonZeroUsize::MIN)
                .is_err()
        );
    }
}

use super::{
    video_association::{Sam3VideoAssociation, Sam3VideoAssociationDetection},
    video_detections::read_video_policy,
};
use crate::ImportOptions;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path};

#[derive(Deserialize)]
struct Config {
    max_num_objects: Option<usize>,
    recondition_every_nth_frame: Option<usize>,
    recondition_on_trk_masks: Option<bool>,
    high_conf_thresh: Option<f32>,
}

pub struct Sam3VideoUpdatePlanner {
    max_objects: usize,
    interval: usize,
    use_track_mask: bool,
    high_confidence: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sam3VideoNewObject {
    pub object_id: usize,
    pub detection_index: usize,
    pub prompt_id: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sam3VideoReconditioningMask {
    /// Keep the tracker mask in memory; the matching detection supplies frame output.
    Track(usize),
    /// Threshold the detection's logits at 0.5 before using it as an override.
    Detection(usize),
}

#[derive(Debug, PartialEq, Eq)]
pub struct Sam3VideoUpdatePlan {
    pub new_objects: Vec<Sam3VideoNewObject>,
    pub dropped_detections: usize,
    pub recondition: BTreeMap<usize, Sam3VideoReconditioningMask>,
}

/// Resolve object admission and periodic reconditioning policy.
pub fn import_sam3_video_update_planner(
    directory: &Path,
    options: ImportOptions,
) -> Result<Sam3VideoUpdatePlanner> {
    let config: Config = read_video_policy(directory, options)?;
    let high_confidence = config.high_conf_thresh.unwrap_or(0.8);
    ensure!(
        (0. ..=1.).contains(&high_confidence),
        "high_conf_thresh={high_confidence} must be in [0, 1]"
    );
    Ok(Sam3VideoUpdatePlanner {
        max_objects: config.max_num_objects.unwrap_or(10_000),
        interval: config.recondition_every_nth_frame.unwrap_or(16),
        use_track_mask: config.recondition_on_trk_masks.unwrap_or(true),
        high_confidence,
    })
}

impl Sam3VideoUpdatePlanner {
    /// Plan updates from one frame's association. Supply active object IDs
    /// mapped to raw tracker scores and the greatest object ID ever assigned.
    /// IDs start at zero when `last_object_id` is `None`.
    pub fn plan(
        &self,
        frame: usize,
        last_object_id: Option<usize>,
        tracker_scores: &BTreeMap<usize, f32>,
        detections: &[Sam3VideoAssociationDetection<'_>],
        association: &Sam3VideoAssociation,
    ) -> Result<Sam3VideoUpdatePlan> {
        ensure!(
            tracker_scores
                .last_key_value()
                .is_none_or(|(&id, _)| last_object_id.is_some_and(|last| last >= id)),
            "last_object_id must cover all active tracks; pass the greatest previously allocated object ID"
        );
        let mut pending = Vec::new();
        let mut indices = std::collections::BTreeSet::new();
        for &index in &association.new_detections {
            let detection = detections.get(index).with_context(|| {
                format!("new detection index {index} is out of bounds; use the detections passed to association")
            })?;
            ensure!(
                indices.insert(index),
                "new detection index {index} occurs twice; use one association result per frame"
            );
            ensure!(
                (0. ..=1.).contains(&detection.score),
                "detection {index} needs a probability in [0, 1]"
            );
            pending.push((index, detection));
        }
        let slots = self.max_objects.saturating_sub(tracker_scores.len());
        let dropped_detections = pending.len().saturating_sub(slots);
        if dropped_detections > 0 {
            pending.sort_by(|(ia, a), (ib, b)| b.score.total_cmp(&a.score).then(ia.cmp(ib)));
            pending.truncate(slots);
        }
        let mut next = last_object_id;
        let mut new_objects = Vec::with_capacity(pending.len());
        for (detection_index, detection) in pending {
            let object_id = match next {
                Some(id) => id
                    .checked_add(1)
                    .context("SAM3 Video exhausted object IDs; start a fresh tracking session")?,
                None => 0,
            };
            new_objects.push(Sam3VideoNewObject {
                object_id,
                detection_index,
                prompt_id: detection.prompt_id,
            });
            next = Some(object_id);
        }
        let mut recondition = BTreeMap::new();
        if self.interval > 0 && frame.is_multiple_of(self.interval) {
            for (&object, &index) in &association.reconditioning_candidates {
                let score = tracker_scores.get(&object).with_context(|| {
                    format!("reconditioning object {object} is not an active track; use scores from the same frame")
                })?;
                ensure!(
                    index < detections.len(),
                    "reconditioning detection index {index} is out of bounds"
                );
                ensure!(
                    !score.is_nan(),
                    "tracker score for object {object} must not be NaN"
                );
                if *score > self.high_confidence {
                    let source = if self.use_track_mask {
                        Sam3VideoReconditioningMask::Track(index)
                    } else {
                        Sam3VideoReconditioningMask::Detection(index)
                    };
                    recondition.insert(object, source);
                }
            }
        }
        Ok(Sam3VideoUpdatePlan {
            new_objects,
            dropped_detections,
            recondition,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sam3_video_plan_caps_new_tracks_and_schedules_high_confidence_reconditioning() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"sam3_video","max_num_objects":4,"recondition_every_nth_frame":2,"recondition_on_trk_masks":false}"#,
        ).unwrap();
        let planner =
            import_sam3_video_update_planner(dir.path(), ImportOptions::default()).unwrap();
        let detections = [0.5, 0.95, 0.95, 0.99]
            .into_iter()
            .enumerate()
            .map(|(prompt_id, score)| Sam3VideoAssociationDetection {
                prompt_id,
                score,
                mask_logits: &[1.],
            })
            .collect::<Vec<_>>();
        let scores = BTreeMap::from([(3, 0.8), (4, 0.81)]);
        let association = Sam3VideoAssociation {
            new_detections: vec![0, 2, 1],
            unmatched_tracks: vec![],
            matched_tracks: vec![vec![], vec![], vec![], vec![3, 4]],
            reconditioning_candidates: BTreeMap::from([(3, 3), (4, 3)]),
            empty_tracks: vec![],
        };
        let plan = planner
            .plan(2, Some(9), &scores, &detections, &association)
            .unwrap();
        assert_eq!(
            plan.new_objects,
            [
                Sam3VideoNewObject {
                    object_id: 10,
                    detection_index: 1,
                    prompt_id: 1
                },
                Sam3VideoNewObject {
                    object_id: 11,
                    detection_index: 2,
                    prompt_id: 2
                },
            ]
        );
        assert_eq!(plan.dropped_detections, 1);
        assert_eq!(
            plan.recondition,
            BTreeMap::from([(4, Sam3VideoReconditioningMask::Detection(3))])
        );
        assert!(
            planner
                .plan(3, Some(9), &scores, &detections, &association)
                .unwrap()
                .recondition
                .is_empty()
        );
        assert!(
            planner
                .plan(2, Some(usize::MAX), &scores, &detections, &association)
                .is_err()
        );
    }
}

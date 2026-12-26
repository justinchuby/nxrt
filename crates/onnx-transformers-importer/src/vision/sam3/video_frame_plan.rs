use super::{
    video_association::{
        Sam3VideoAssociationDetection, Sam3VideoAssociationTrack, Sam3VideoAssociator,
        import_sam3_video_associator,
    },
    video_lifecycle::{Sam3VideoLifecycle, Sam3VideoLifecycleState, import_sam3_video_lifecycle},
    video_occlusion::{Sam3VideoOcclusionPolicy, import_sam3_video_occlusion_policy},
    video_update::{Sam3VideoUpdatePlan, Sam3VideoUpdatePlanner, import_sam3_video_update_planner},
};
use crate::ImportOptions;
use anyhow::{Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
    path::Path,
};

pub struct Sam3VideoFramePlanner {
    association: Sam3VideoAssociator,
    update: Sam3VideoUpdatePlanner,
    lifecycle: Sam3VideoLifecycle,
    occlusion: Sam3VideoOcclusionPolicy,
}

/// Host metadata for one committed trajectory. Keep this alongside the
/// matching frame-bank versions and publish them together.
#[derive(Clone, Default)]
pub struct Sam3VideoFrameState {
    lifecycle: Sam3VideoLifecycleState,
    last_occluded: BTreeMap<usize, usize>,
    last_object_id: Option<usize>,
}

pub struct Sam3VideoFrame<'a> {
    pub index: usize,
    pub reverse: bool,
    pub streaming: bool,
    pub pixels: NonZeroUsize,
    pub detections: &'a [Sam3VideoAssociationDetection<'a>],
    pub tracks: &'a [Sam3VideoAssociationTrack<'a>],
    pub tracker_scores: &'a BTreeMap<usize, f32>,
}

pub struct Sam3VideoFramePlan {
    pub next: Sam3VideoFrameState,
    pub update: Sam3VideoUpdatePlan,
    pub removed: BTreeSet<usize>,
    /// Omit these tracks from frame output; this is distinct from memory suppression.
    pub hidden: BTreeSet<usize>,
    /// Replace these tracks' mask logits with `-10` before encoding memory.
    pub suppress_memory_masks: BTreeSet<usize>,
}

pub fn import_sam3_video_frame_planner(
    directory: &Path,
    options: ImportOptions,
) -> Result<Sam3VideoFramePlanner> {
    Ok(Sam3VideoFramePlanner {
        association: import_sam3_video_associator(directory, options)?,
        update: import_sam3_video_update_planner(directory, options)?,
        lifecycle: import_sam3_video_lifecycle(directory, options)?,
        occlusion: import_sam3_video_occlusion_policy(directory, options)?,
    })
}

impl Sam3VideoFramePlanner {
    /// Plan one frame from filtered detections and propagated tracker masks.
    /// Does not run graphs, buffer frames, or write memory.
    pub fn plan(
        &self,
        prior: &Sam3VideoFrameState,
        frame: Sam3VideoFrame<'_>,
    ) -> Result<Sam3VideoFramePlan> {
        let ids = frame
            .tracks
            .iter()
            .map(|track| track.object_id)
            .collect::<BTreeSet<_>>();
        ensure!(
            ids.iter().copied().eq(prior.lifecycle.active_ids())
                && ids.iter().copied().eq(frame.tracker_scores.keys().copied()),
            "frame masks and tracker scores must cover exactly the committed active object IDs"
        );
        let association =
            self.association
                .associate(frame.detections, frame.tracks, frame.pixels)?;
        let mut update = self.update.plan(
            frame.index,
            prior.last_object_id,
            frame.tracker_scores,
            frame.detections,
            &association,
        )?;
        let lifecycle = self.lifecycle.advance(
            &prior.lifecycle,
            frame.index,
            frame.reverse,
            frame.streaming,
            &association,
            &update.new_objects,
        )?;
        update
            .recondition
            .retain(|object, _| !lifecycle.removed.contains(object));
        let remaining = frame
            .tracks
            .iter()
            .filter(|track| !lifecycle.removed.contains(&track.object_id))
            .map(|track| Sam3VideoAssociationTrack { ..*track })
            .collect::<Vec<_>>();
        let occlusion = self.occlusion.advance(
            frame.index,
            frame.reverse,
            &remaining,
            frame.pixels,
            &prior.last_occluded,
        )?;
        Ok(Sam3VideoFramePlan {
            next: Sam3VideoFrameState {
                lifecycle: lifecycle.next,
                last_occluded: occlusion.last_occluded,
                last_object_id: update
                    .new_objects
                    .last()
                    .map(|object| object.object_id)
                    .or(prior.last_object_id),
            },
            update,
            removed: lifecycle.removed,
            hidden: lifecycle.suppressed,
            suppress_memory_masks: occlusion.suppressed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sam3_video_frame_plan_replays_and_keeps_output_hiding_separate() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{
                "model_type":"sam3_video","hotstart_delay":0,"init_trk_keep_alive":1,
                "suppress_unmatched_only_within_hotstart":false,"recondition_every_nth_frame":1
            }"#,
        )
        .unwrap();
        let planner =
            import_sam3_video_frame_planner(dir.path(), ImportOptions::default()).unwrap();
        let zero = Sam3VideoFrameState::default();
        let detections = [Sam3VideoAssociationDetection {
            prompt_id: 7,
            score: 0.95,
            mask_logits: &[1.],
        }];
        let empty = BTreeMap::new();
        let input = Sam3VideoFrame {
            index: 0,
            reverse: false,
            streaming: false,
            pixels: NonZeroUsize::MIN,
            detections: &detections,
            tracks: &[],
            tracker_scores: &empty,
        };
        let first = planner.plan(&zero, input).unwrap();
        assert_eq!(first.update.new_objects[0].object_id, 0);
        let scores = BTreeMap::from([(0, 2.)]);
        let tracks = [Sam3VideoAssociationTrack {
            object_id: 0,
            prompt_id: 7,
            mask_logits: &[1.],
        }];
        let second = |detections| Sam3VideoFrame {
            index: 1,
            reverse: false,
            streaming: false,
            pixels: NonZeroUsize::MIN,
            detections,
            tracks: &tracks,
            tracker_scores: &scores,
        };
        let missed = planner.plan(&first.next, second(&[])).unwrap();
        assert_eq!(missed.hidden, BTreeSet::from([0]));
        assert!(missed.suppress_memory_masks.is_empty());
        assert!(missed.removed.is_empty());
        let matched = planner.plan(&first.next, second(&detections)).unwrap();
        assert!(matched.hidden.is_empty());
        assert!(matched.update.recondition.contains_key(&0));
        assert!(planner.plan(&zero, second(&[])).is_err());
    }
}

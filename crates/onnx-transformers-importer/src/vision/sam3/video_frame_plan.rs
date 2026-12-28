use super::{
    tracker_frame_selection::{
        Sam3TrackerFrameSelection, Sam3TrackerFrameSelector, Sam3TrackerStoredFrame,
    },
    video_association::{
        Sam3VideoAssociationDetection, Sam3VideoAssociationTrack, Sam3VideoAssociator,
        import_sam3_video_associator,
    },
    video_detections::read_video_policy,
    video_lifecycle::{Sam3VideoLifecycle, Sam3VideoLifecycleState, import_sam3_video_lifecycle},
    video_mask_cleanup,
    video_memory_masks::prepare_sam3_video_memory_masks,
    video_occlusion::{Sam3VideoOcclusionPolicy, import_sam3_video_occlusion_policy},
    video_results::Sam3VideoObjectScore,
    video_update::{
        Sam3VideoNewObject, Sam3VideoReconditioningMask, Sam3VideoUpdatePlan,
        Sam3VideoUpdatePlanner, import_sam3_video_update_planner,
    },
};
use crate::ImportOptions;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
    path::Path,
};

pub struct Sam3VideoFramePlanner {
    association: Sam3VideoAssociator,
    update: Sam3VideoUpdatePlanner,
    lifecycle: Sam3VideoLifecycle,
    occlusion: Sam3VideoOcclusionPolicy,
    mask_side: NonZeroUsize,
    mask_pixels: NonZeroUsize,
    fill_hole_area: usize,
}

/// Host metadata for one committed trajectory. Keep this alongside the
/// matching frame-bank versions and publish them together.
#[derive(Clone, Default)]
pub struct Sam3VideoFrameState {
    lifecycle: Sam3VideoLifecycleState,
    last_occluded: BTreeMap<usize, usize>,
    last_object_id: Option<usize>,
    detections: BTreeMap<usize, AdmissionScore>,
}

#[derive(Clone, Copy)]
struct AdmissionScore {
    prompt_id: usize,
    probability: f32,
}

impl Sam3VideoFrameState {
    /// Active object and prompt IDs in ascending object order.
    pub fn active_objects(&self) -> impl ExactSizeIterator<Item = (usize, usize)> + '_ {
        self.detections
            .iter()
            .map(|(&id, score)| (id, score.prompt_id))
    }

    /// Select one history per active object, in prediction order. The caller
    /// supplies the conditioning and tracked placements from the same pinned
    /// version as this state. Shared-bank slots must not cross object boundaries.
    pub fn select_histories(
        &self,
        selector: &Sam3TrackerFrameSelector,
        frame: usize,
        reverse: bool,
        total_frames: Option<NonZeroUsize>,
        mut history: impl FnMut(
            usize,
        )
            -> Result<(Vec<Sam3TrackerStoredFrame>, Vec<Sam3TrackerStoredFrame>)>,
    ) -> Result<Vec<(usize, Sam3TrackerFrameSelection)>> {
        let mut owners = BTreeMap::new();
        self.active_objects()
            .map(|(object, _)| {
                let (conditioning, tracked) = history(object)
                    .with_context(|| format!("read pinned history for SAM3 Video object {object}"))?;
                for entry in conditioning.iter().chain(&tracked) {
                    if let Some(other) = owners.insert(entry.slot, object) {
                        ensure!(
                            other == object,
                            "SAM3 Video objects {other} and {object} share frame-bank slot {}; use distinct committed placements",
                            entry.slot
                        );
                    }
                }
                let selection = selector.select(frame, reverse, total_frames, &conditioning, &tracked)
                    .with_context(|| format!("select history for SAM3 Video object {object} at frame {frame}"))?;
                Ok((object, selection))
            })
            .collect()
    }
}

/// Raw selected low-resolution mask and score logit for a continuing object.
#[derive(Clone, Copy)]
pub struct Sam3VideoTrackPrediction<'a> {
    pub object_id: usize,
    pub mask_logits: &'a [f32],
    pub score_logit: f32,
}

/// Inputs from detector filtering and tracker prediction for one frame.
pub struct Sam3VideoFrameObservation<'a> {
    pub index: usize,
    pub reverse: bool,
    pub streaming: bool,
    pub mask_shape: [usize; 2],
    pub detections: &'a [Sam3VideoAssociationDetection<'a>],
    pub predictions: &'a [Sam3VideoTrackPrediction<'a>],
}

/// Tensor-independent work for one transaction. The caller owns slot placement
/// and only publishes `plan.next` if its graph writes all succeed.
pub struct Sam3VideoPreparedUpdate {
    pub plan: Sam3VideoFramePlan,
    pub memory: Sam3VideoMemoryBatch,
    pub initialization: Vec<(Sam3VideoNewObject, Vec<f32>)>,
    pub visible: BTreeMap<usize, Vec<f32>>,
}

pub struct Sam3VideoFrame<'a> {
    pub index: usize,
    pub reverse: bool,
    pub streaming: bool,
    /// Common native detector and selected tracker raster, in height-width order.
    pub mask_shape: [usize; 2],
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
    output_scores: Vec<Sam3VideoObjectScore>,
    mask_pixels: NonZeroUsize,
}

pub struct Sam3VideoMemoryBatch {
    /// Existing objects in the supplied tracker order, excluding removed tracks.
    pub object_ids: Vec<usize>,
    /// Object-major logits, one raster per object.
    pub mask_logits: Vec<f32>,
    pub object_score_logits: Vec<f32>,
    /// Mark these memory entries as conditioning frames when committing them.
    pub reconditioned: BTreeSet<usize>,
}

impl Sam3VideoFramePlan {
    /// Scores and prompt IDs for visible rows, in the same object-ID order as
    /// [`Sam3VideoFramePlanner::output_masks`]. New objects have no tracker score.
    pub fn output_scores(&self) -> impl ExactSizeIterator<Item = Sam3VideoObjectScore> + '_ {
        self.output_scores.iter().copied()
    }

    fn expected_track_ids(&self) -> BTreeSet<usize> {
        let mut expected: BTreeSet<_> = self.next.lifecycle.active_ids().collect();
        for object in &self.update.new_objects {
            expected.remove(&object.object_id);
        }
        expected.extend(self.removed.iter().copied());
        expected
    }

    /// Prepare a memory-encoder batch from the same tracks and detections
    /// passed to the planner. Newly admitted objects use external-mask
    /// initialization separately; hidden existing tracks still encode memory.
    pub fn prepare_memory(
        &self,
        tracks: &[Sam3VideoAssociationTrack<'_>],
        detections: &[Sam3VideoAssociationDetection<'_>],
    ) -> Result<Sam3VideoMemoryBatch> {
        let pixels = self.mask_pixels;
        let mut expected = self.expected_track_ids();
        let mut object_ids = Vec::new();
        let mut prompt_ids = Vec::new();
        let mut mask_logits = Vec::new();
        let mut reconditioned = BTreeSet::new();
        for track in tracks {
            let id = track.object_id;
            ensure!(
                expected.remove(&id),
                "unexpected or duplicate memory track {id}; use the tracker inputs passed to the frame planner"
            );
            if self.removed.contains(&id) {
                continue;
            }
            ensure!(
                track.mask_logits.len() == pixels.get(),
                "track {id} has {} logits; expected {pixels} on the common memory raster",
                track.mask_logits.len()
            );
            object_ids.push(id);
            prompt_ids.push(track.prompt_id);
            let mask = match self.update.recondition.get(&id) {
                Some(Sam3VideoReconditioningMask::Detection(index)) => {
                    let detection = detections.get(*index)
                        .with_context(|| format!("missing reconditioning detection {index} for track {id}; use the detections passed to the planner"))?;
                    ensure!(
                        detection.prompt_id == track.prompt_id
                            && detection.mask_logits.len() == pixels.get(),
                        "reconditioning detection {index} must share track {id}'s prompt and {pixels}-pixel raster"
                    );
                    ensure!(
                        detection.mask_logits.iter().all(|x| !x.is_nan()),
                        "reconditioning detection {index} contains NaN mask logits"
                    );
                    reconditioned.insert(id);
                    mask_logits.extend(
                        detection
                            .mask_logits
                            .iter()
                            .map(|&x| detection_mask_pixel(x)),
                    );
                    continue;
                }
                Some(Sam3VideoReconditioningMask::Track(_)) => {
                    reconditioned.insert(id);
                    // Reconditioning captures the original track mask before occlusion suppression.
                    track.mask_logits
                }
                None if self.suppress_memory_masks.contains(&id) => {
                    mask_logits.extend(std::iter::repeat_n(-10., pixels.get()));
                    continue;
                }
                None => track.mask_logits,
            };
            mask_logits.extend_from_slice(mask);
        }
        ensure!(
            expected.is_empty(),
            "memory batch is missing planned track IDs {expected:?}"
        );
        let object_score_logits =
            prepare_sam3_video_memory_masks(&mut mask_logits, &prompt_ids, pixels)?;
        Ok(Sam3VideoMemoryBatch {
            object_ids,
            mask_logits,
            object_score_logits,
            reconditioned,
        })
    }
}

pub fn import_sam3_video_frame_planner(
    directory: &Path,
    options: ImportOptions,
) -> Result<Sam3VideoFramePlanner> {
    #[derive(Deserialize)]
    struct MaskGeometry {
        low_res_mask_size: Option<NonZeroUsize>,
        fill_hole_area: Option<usize>,
    }
    let geometry: MaskGeometry = read_video_policy(directory, options)?;
    let mask_side = geometry
        .low_res_mask_size
        .unwrap_or(NonZeroUsize::new(288).unwrap());
    let mask_pixels = mask_side
        .checked_mul(mask_side)
        .with_context(|| format!("SAM3 Video low_res_mask_size={mask_side} overflows the mask area; use the original checkpoint geometry"))?;
    Ok(Sam3VideoFramePlanner {
        association: import_sam3_video_associator(directory, options)?,
        update: import_sam3_video_update_planner(directory, options)?,
        lifecycle: import_sam3_video_lifecycle(directory, options)?,
        occlusion: import_sam3_video_occlusion_policy(directory, options)?,
        mask_side,
        mask_pixels,
        fill_hole_area: geometry.fill_hole_area.unwrap_or(16),
    })
}

impl Sam3VideoFramePlanner {
    /// Clean propagated masks, resolve committed prompt identities, then prepare
    /// memory rows, new-object masks and visible output from the same frame plan.
    pub fn prepare_update(
        &self,
        prior: &Sam3VideoFrameState,
        observation: Sam3VideoFrameObservation<'_>,
    ) -> Result<Sam3VideoPreparedUpdate> {
        let pixels = self.association_pixels(observation.mask_shape)?.get();
        let mut scores = BTreeMap::new();
        let mut cleaned = Vec::with_capacity(observation.predictions.len());
        for prediction in observation.predictions {
            let id = prediction.object_id;
            let admission = prior.detections.get(&id).with_context(|| {
                format!(
                    "prediction for object {id} has no committed track; predict only active objects"
                )
            })?;
            ensure!(
                scores.insert(id, prediction.score_logit).is_none(),
                "duplicate prediction for object {id}; provide one selected mask per active track"
            );
            ensure!(
                prediction.mask_logits.len() == pixels
                    && prediction.mask_logits.iter().all(|value| !value.is_nan()),
                "propagated mask for object {id} has {} logits; supply {pixels} non-NaN logits on the common raster",
                prediction.mask_logits.len()
            );
            let mut mask = prediction.mask_logits.to_vec();
            video_mask_cleanup::clean(&mut mask, self.mask_side.get(), self.fill_hole_area);
            cleaned.push((id, admission.prompt_id, mask));
        }
        let tracks = cleaned
            .iter()
            .map(|(id, prompt, mask)| Sam3VideoAssociationTrack {
                object_id: *id,
                prompt_id: *prompt,
                mask_logits: mask,
            })
            .collect::<Vec<_>>();
        let plan = self.plan(
            prior,
            Sam3VideoFrame {
                index: observation.index,
                reverse: observation.reverse,
                streaming: observation.streaming,
                mask_shape: observation.mask_shape,
                detections: observation.detections,
                tracks: &tracks,
                tracker_scores: &scores,
            },
        )?;
        let memory = plan.prepare_memory(&tracks, observation.detections)?;
        let initialization = self.initialization_masks(&plan, observation.detections)?;
        let visible = self
            .output_masks(&plan, &tracks, observation.detections)?
            .into_iter()
            .map(|(id, mask)| (id, mask.into_owned()))
            .collect();
        Ok(Sam3VideoPreparedUpdate {
            plan,
            memory,
            initialization,
            visible,
        })
    }

    /// Build the portable mask projection from the tracker raster to source pixels.
    /// Feed `[objects, 1, H, W]` visible logits and Int64 `[height, width]`
    /// from the frame's original size, not the detector's resized input size.
    pub fn build_output_mask_projection(
        &self,
        limits: nxrt_mobius::builder::Limits,
    ) -> Result<nxrt_ir::Graph> {
        nxrt_mobius::models::spatial_mask_projection::build([self.mask_side; 2], limits)
            .context("build the SAM3 Video output mask projection")
    }

    /// Prepare the new objects' external mask inputs in admission order.
    /// Threshold the original detector logits at 0.5 before any output cleanup.
    pub fn initialization_masks(
        &self,
        plan: &Sam3VideoFramePlan,
        detections: &[Sam3VideoAssociationDetection<'_>],
    ) -> Result<Vec<(Sam3VideoNewObject, Vec<f32>)>> {
        let shape = [self.mask_side.get(); 2];
        plan.update
            .new_objects
            .iter()
            .map(|&object| {
                let mask =
                    planned_detection_mask(detections, object.detection_index, object.prompt_id)?;
                self.validate_low_res_mask(shape, mask).with_context(|| {
                    format!(
                        "validate initialization mask for object {}",
                        object.object_id
                    )
                })?;
                Ok((
                    object,
                    mask.iter().copied().map(detection_mask_pixel).collect(),
                ))
            })
            .collect()
    }

    /// Prepare visible low-resolution masks from the inputs to `plan`.
    /// Existing track masks must already have passed propagated-mask cleanup.
    /// Memory suppression does not change visible masks. A reconditioned
    /// object uses its original matched detection even when memory keeps the track.
    pub fn output_masks<'a>(
        &self,
        plan: &Sam3VideoFramePlan,
        tracks: &[Sam3VideoAssociationTrack<'a>],
        detections: &[Sam3VideoAssociationDetection<'a>],
    ) -> Result<BTreeMap<usize, Cow<'a, [f32]>>> {
        let mut expected = plan.expected_track_ids();
        let shape = [self.mask_side.get(); 2];
        let mut masks = BTreeMap::new();
        for track in tracks {
            let id = track.object_id;
            ensure!(
                expected.remove(&id),
                "unexpected or duplicate output track {id}; use the tracker inputs passed to the frame planner"
            );
            if plan.removed.contains(&id) || plan.hidden.contains(&id) {
                continue;
            }
            let mask = match plan.update.recondition.get(&id).copied() {
                Some(
                    Sam3VideoReconditioningMask::Track(index)
                    | Sam3VideoReconditioningMask::Detection(index),
                ) => planned_detection_mask(detections, index, track.prompt_id)?,
                None => track.mask_logits,
            };
            self.validate_low_res_mask(shape, mask)
                .with_context(|| format!("validate output mask for track {id}"))?;
            masks.insert(id, Cow::Borrowed(mask));
        }
        ensure!(
            expected.is_empty(),
            "output masks are missing planned track IDs {expected:?}"
        );
        for object in &plan.update.new_objects {
            if !plan.hidden.contains(&object.object_id) && !plan.removed.contains(&object.object_id)
            {
                let mut mask =
                    planned_detection_mask(detections, object.detection_index, object.prompt_id)?
                        .to_vec();
                self.clean_low_res_mask(shape, &mut mask).with_context(|| {
                    format!("clean output mask for new object {}", object.object_id)
                })?;
                masks.insert(object.object_id, Cow::Owned(mask));
            }
        }
        Ok(masks)
    }

    /// Remove small holes and sprinkles from a propagated mask before
    /// association, or from a new detector mask when constructing frame output.
    /// Detection filtering and external-mask initialization use unmodified logits.
    pub fn clean_low_res_mask(&self, shape: [usize; 2], mask: &mut [f32]) -> Result<()> {
        self.validate_low_res_mask(shape, mask)?;
        video_mask_cleanup::clean(mask, self.mask_side.get(), self.fill_hole_area);
        Ok(())
    }

    fn validate_low_res_mask(&self, shape: [usize; 2], mask: &[f32]) -> Result<()> {
        let pixels = self.association_pixels(shape)?.get();
        ensure!(
            mask.len() == pixels && mask.iter().all(|value| !value.is_nan()),
            "SAM3 Video expects {pixels} non-NaN logits for {shape:?}, received {} values; pass one complete low-resolution mask",
            mask.len()
        );
        Ok(())
    }

    /// Validate the common low-resolution detector/selected-tracker raster.
    /// Association uses native low-resolution logits, not upscaled masks.
    pub fn association_pixels(&self, [height, width]: [usize; 2]) -> Result<NonZeroUsize> {
        let side = self.mask_side.get();
        ensure!(
            [height, width] == [side, side],
            "SAM3 Video association expects {side}x{side} low-resolution masks from low_res_mask_size, got {height}x{width}; bind detector masks or selected tracker logits from the matching checkpoint, not resized output masks"
        );
        Ok(self.mask_pixels)
    }

    /// Plan one frame from filtered detections and propagated tracker masks.
    /// Does not run graphs, buffer frames, or write memory.
    pub fn plan(
        &self,
        prior: &Sam3VideoFrameState,
        frame: Sam3VideoFrame<'_>,
    ) -> Result<Sam3VideoFramePlan> {
        let pixels = self.association_pixels(frame.mask_shape)?;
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
        for track in frame.tracks {
            let id = track.object_id;
            let admitted = prior.detections.get(&id)
                .with_context(|| format!("track {id} has no committed detection score; continue from the previous frame state"))?;
            ensure!(
                track.prompt_id == admitted.prompt_id,
                "track {id} was admitted under prompt {}, not {}; use the committed prompt ID",
                admitted.prompt_id,
                track.prompt_id
            );
            ensure!(
                !frame.tracker_scores[&id].is_nan(),
                "tracker score for object {id} is NaN; supply valid frame predictions"
            );
        }
        let association = self
            .association
            .associate(frame.detections, frame.tracks, pixels)?;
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
            pixels,
            &prior.last_occluded,
        )?;
        let mut detections = prior.detections.clone();
        detections.retain(|object, _| !lifecycle.removed.contains(object));
        for object in &update.new_objects {
            detections.insert(
                object.object_id,
                AdmissionScore {
                    prompt_id: object.prompt_id,
                    probability: frame.detections[object.detection_index].score,
                },
            );
        }
        let output_scores = detections
            .iter()
            .filter_map(|(&object_id, admission)| {
                if lifecycle.suppressed.contains(&object_id) {
                    return None;
                }
                let tracker_probability = frame
                    .tracker_scores
                    .get(&object_id)
                    .map_or(0., |&logit| 1. / (1. + (-logit).exp()));
                Some(Sam3VideoObjectScore {
                    object_id,
                    prompt_id: admission.prompt_id,
                    detection_probability: admission.probability,
                    tracker_probability,
                })
            })
            .collect();
        Ok(Sam3VideoFramePlan {
            next: Sam3VideoFrameState {
                lifecycle: lifecycle.next,
                last_occluded: occlusion.last_occluded,
                last_object_id: update
                    .new_objects
                    .last()
                    .map(|object| object.object_id)
                    .or(prior.last_object_id),
                detections,
            },
            update,
            removed: lifecycle.removed,
            hidden: lifecycle.suppressed,
            suppress_memory_masks: occlusion.suppressed,
            output_scores,
            mask_pixels: pixels,
        })
    }
}

fn planned_detection_mask<'a>(
    detections: &[Sam3VideoAssociationDetection<'a>],
    index: usize,
    prompt: usize,
) -> Result<&'a [f32]> {
    let detection = detections.get(index).with_context(|| {
        format!("missing planned detection {index}; supply the detections used to plan this frame")
    })?;
    ensure!(
        detection.prompt_id == prompt,
        "planned detection {index} belongs to prompt {}, expected {prompt}; preserve detector order",
        detection.prompt_id
    );
    Ok(detection.mask_logits)
}

fn detection_mask_pixel(logit: f32) -> f32 {
    if logit >= 0.5 { 1. } else { 0. }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sam3_video_prepare_update_rejects_duplicate_active_predictions() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"sam3_video","low_res_mask_size":2}"#,
        )
        .unwrap();
        let planner =
            import_sam3_video_frame_planner(dir.path(), ImportOptions::default()).unwrap();
        let detections = [Sam3VideoAssociationDetection {
            prompt_id: 9,
            score: 0.95,
            mask_logits: &[1.; 4],
        }];
        let admitted = planner
            .prepare_update(
                &Default::default(),
                Sam3VideoFrameObservation {
                    index: 0,
                    reverse: false,
                    streaming: true,
                    mask_shape: [2, 2],
                    detections: &detections,
                    predictions: &[],
                },
            )
            .unwrap();
        assert!(admitted.plan.next.active_objects().eq([(0, 9)]));
        let prediction = Sam3VideoTrackPrediction {
            object_id: 0,
            mask_logits: &[1.; 4],
            score_logit: 2.,
        };
        let error = planner
            .prepare_update(
                &admitted.plan.next,
                Sam3VideoFrameObservation {
                    index: 1,
                    reverse: false,
                    streaming: true,
                    mask_shape: [2, 2],
                    detections: &[],
                    predictions: &[prediction, prediction],
                },
            )
            .err()
            .expect("duplicate predictions must not enter association");
        assert!(
            error
                .to_string()
                .contains("duplicate prediction for object 0")
        );
    }

    #[test]
    fn sam3_video_output_projection_resizes_logits_before_thresholding() {
        use nxrt_session::{InferenceSession, Tensor};
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"sam3_video","low_res_mask_size":2}"#,
        )
        .unwrap();
        let planner =
            import_sam3_video_frame_planner(dir.path(), ImportOptions::default()).unwrap();
        let graph = planner
            .build_output_mask_projection(ImportOptions::default().graph_limits)
            .unwrap();
        let mut session = InferenceSession::from_graph(graph).unwrap();
        let masks = Tensor::from_f32(&[2, 1, 2, 2], &[-3., 1., 0., 2., 0., 0., 0., 0.]).unwrap();
        for (shape, expected) in [
            (
                [3, 5],
                &[
                    0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    0, 0, 0, 0,
                ][..],
            ),
            ([1, 3], &[0, 0, 1, 0, 0, 0][..]),
        ] {
            let size = Tensor::from_i64(&[2], &shape).unwrap();
            let output = session
                .run(&[("mask_logits", &masks), ("output_size", &size)])
                .unwrap();
            assert_eq!(
                output[0].shape,
                [2, 1, shape[0] as usize, shape[1] as usize]
            );
            assert_eq!(output[0].dtype, nxrt_ir::DataType::Bool);
            assert_eq!(output[0].as_bytes(), expected);
        }
    }

    #[test]
    fn sam3_video_cleanup_uses_eight_neighbors_and_preserves_tiny_objects() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        let planner = |area| {
            std::fs::write(
                &config,
                format!(
                    r#"{{"model_type":"sam3_video","low_res_mask_size":7,"fill_hole_area":{area}}}"#
                ),
            )
            .unwrap();
            import_sam3_video_frame_planner(dir.path(), ImportOptions::default()).unwrap()
        };
        let mut input = [-2.; 49];
        for row in input.chunks_exact_mut(7).take(4) {
            row[..4].fill(2.);
        }
        input[8] = 0.;
        input[16] = -1.;
        input[35] = 3.;
        input[43] = 4.;
        input[48] = 5.;

        let mut one = input;
        planner(1).clean_low_res_mask([7, 7], &mut one).unwrap();
        let mut expected = input;
        expected[48] = -0.1;
        assert_eq!(one, expected);
        let mut two = input;
        let cleanup = planner(2);
        cleanup.clean_low_res_mask([7, 7], &mut two).unwrap();
        expected[8] = 0.1;
        expected[16] = 0.1;
        expected[35] = -0.1;
        expected[43] = -0.1;
        assert_eq!(two, expected);

        let mut tiny = [-2.; 49];
        tiny[0] = 2.;
        cleanup.clean_low_res_mask([7, 7], &mut tiny).unwrap();
        assert_eq!(tiny[0], 2.);
        let mut disabled = input;
        planner(0)
            .clean_low_res_mask([7, 7], &mut disabled)
            .unwrap();
        assert_eq!(disabled, input);
        tiny[0] = f32::NAN;
        assert!(cleanup.clean_low_res_mask([7, 7], &mut tiny).is_err());
        assert!(tiny[0].is_nan());
    }

    #[test]
    fn sam3_video_frame_plan_replays_and_keeps_output_hiding_separate() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{
                "model_type":"sam3_video","low_res_mask_size":2,"fill_hole_area":1,"hotstart_delay":0,"init_trk_keep_alive":1,
                "suppress_unmatched_only_within_hotstart":false,"recondition_every_nth_frame":1
            }"#,
        )
        .unwrap();
        let planner =
            import_sam3_video_frame_planner(dir.path(), ImportOptions::default()).unwrap();
        assert_eq!(planner.association_pixels([2, 2]).unwrap().get(), 4);
        let error = planner.association_pixels([1, 4]).unwrap_err().to_string();
        assert!(
            error.contains("expects 2x2") && error.contains("got 1x4"),
            "{error}"
        );
        let zero = Sam3VideoFrameState::default();
        let detections = [Sam3VideoAssociationDetection {
            prompt_id: 7,
            score: 0.95,
            mask_logits: &[0.5, 0.49, 2., 0.],
        }];
        let empty = BTreeMap::new();
        let input = Sam3VideoFrame {
            index: 0,
            reverse: false,
            streaming: false,
            mask_shape: [2, 2],
            detections: &detections,
            tracks: &[],
            tracker_scores: &empty,
        };
        let first = planner.plan(&zero, input).unwrap();
        assert_eq!(first.update.new_objects[0].object_id, 0);
        let score = first.output_scores().next().unwrap();
        assert_eq!((score.object_id, score.prompt_id), (0, 7));
        assert_eq!(
            (score.detection_probability, score.tracker_probability),
            (0.95, 0.)
        );
        let masks = planner.output_masks(&first, &[], &detections).unwrap();
        assert_eq!(masks[&0].as_ref(), &[0.5, 0.49, 2., 0.1]);
        assert_eq!(detections[0].mask_logits[3], 0.);
        let seeds = planner.initialization_masks(&first, &detections).unwrap();
        assert_eq!(seeds, [(first.update.new_objects[0], vec![1., 0., 1., 0.])]);
        assert!(planner.initialization_masks(&first, &[]).is_err());
        let scores = BTreeMap::from([(0, 2.)]);
        let tracks = [Sam3VideoAssociationTrack {
            object_id: 0,
            prompt_id: 7,
            mask_logits: &[2., 3., 4., 0.],
        }];
        let second = |detections| Sam3VideoFrame {
            index: 1,
            reverse: false,
            streaming: false,
            mask_shape: [2, 2],
            detections,
            tracks: &tracks,
            tracker_scores: &scores,
        };
        let mut transposed = second(&detections);
        transposed.mask_shape = [1, 4];
        let error = planner
            .plan(&first.next, transposed)
            .err()
            .expect("equal pixel counts do not establish raster alignment");
        assert!(error.to_string().contains("expects 2x2"));
        let missed = planner.plan(&first.next, second(&[])).unwrap();
        assert_eq!(missed.hidden, BTreeSet::from([0]));
        assert!(missed.suppress_memory_masks.is_empty());
        assert!(missed.removed.is_empty());
        assert_eq!(missed.output_scores().len(), 0);
        assert!(
            planner
                .output_masks(&missed, &tracks, &[])
                .unwrap()
                .is_empty()
        );
        let rescored = [Sam3VideoAssociationDetection {
            prompt_id: 7,
            score: 0.99,
            mask_logits: detections[0].mask_logits,
        }];
        let matched = planner.plan(&first.next, second(&rescored)).unwrap();
        let score = matched.output_scores().next().unwrap();
        assert_eq!(score.detection_probability, 0.95);
        assert!((score.tracker_probability - 0.880797).abs() < 1e-6);
        assert!(matched.hidden.is_empty());
        assert_eq!(
            matched.update.recondition[&0],
            Sam3VideoReconditioningMask::Track(0)
        );
        let output = planner
            .output_masks(&matched, &tracks, &detections)
            .unwrap();
        assert_eq!(output[&0].as_ref(), detections[0].mask_logits);
        assert!(matches!(output[&0], Cow::Borrowed(_)));
        assert_eq!(
            matched
                .prepare_memory(&tracks, &detections)
                .unwrap()
                .mask_logits,
            tracks[0].mask_logits
        );
        assert!(planner.output_masks(&matched, &[], &detections).is_err());
        assert!(planner.plan(&zero, second(&[])).is_err());
    }

    #[test]
    fn sam3_video_frame_plan_wires_mask_sources_to_surviving_object_rows() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"sam3_video","low_res_mask_size":2,"recondition_on_trk_masks":false,"high_iou_thresh":0.5,
                "recondition_every_nth_frame":1,"hotstart_delay":2,"hotstart_dup_thresh":2,
                "hotstart_unmatch_thresh":1}"#,
        )
        .unwrap();
        let planner =
            import_sam3_video_frame_planner(dir.path(), ImportOptions::default()).unwrap();
        let detections = [
            Sam3VideoAssociationDetection {
                prompt_id: 7,
                score: 0.95,
                mask_logits: &[0.75, 0.25, 0.75, 0.25],
            },
            Sam3VideoAssociationDetection {
                prompt_id: 8,
                score: 0.95,
                mask_logits: &[1.; 4],
            },
            Sam3VideoAssociationDetection {
                prompt_id: 9,
                score: 0.95,
                mask_logits: &[1.; 4],
            },
        ];
        let first = planner
            .plan(
                &Sam3VideoFrameState::default(),
                Sam3VideoFrame {
                    index: 0,
                    reverse: false,
                    streaming: false,
                    mask_shape: [2, 2],
                    detections: &detections,
                    tracks: &[],
                    tracker_scores: &BTreeMap::new(),
                },
            )
            .unwrap();
        let tracks = [
            Sam3VideoAssociationTrack {
                object_id: 2,
                prompt_id: 9,
                mask_logits: &[0., -1., 0., -1.],
            },
            Sam3VideoAssociationTrack {
                object_id: 1,
                prompt_id: 8,
                mask_logits: &[2., 3., 2., 3.],
            },
            Sam3VideoAssociationTrack {
                object_id: 0,
                prompt_id: 7,
                mask_logits: &[2., 3., 2., 3.],
            },
        ];
        let mut plan = planner
            .plan(
                &first.next,
                Sam3VideoFrame {
                    index: 1,
                    reverse: false,
                    streaming: false,
                    mask_shape: [2, 2],
                    detections: &detections[..1],
                    tracks: &tracks,
                    tracker_scores: &BTreeMap::from([(0, 2.), (1, 2.), (2, 2.)]),
                },
            )
            .unwrap();
        assert_eq!(plan.removed, BTreeSet::from([1]));
        plan.suppress_memory_masks.insert(0);
        let batch = plan.prepare_memory(&tracks, &detections[..1]).unwrap();
        assert_eq!(batch.object_ids, [2, 0]);
        assert_eq!(batch.mask_logits, [0., -1., 0., -1., 1., 0., 1., 0.]);
        assert_eq!(batch.object_score_logits, [-10., 10.]);
        assert_eq!(batch.reconditioned, BTreeSet::from([0]));
        assert!(plan.prepare_memory(&tracks[1..], &detections[..1]).is_err());
    }
}

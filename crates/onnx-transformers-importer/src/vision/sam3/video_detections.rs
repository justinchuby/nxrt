use super::{pyramid::check_config, video_association::Sam3VideoAssociationDetection};
use crate::{ImportOptions, resolver::checkpoint_identity, vision::vision_config};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{collections::BTreeSet, num::NonZeroUsize, path::Path};

#[derive(Deserialize)]
struct Config {
    score_threshold_detection: Option<f32>,
    det_nms_thresh: Option<f32>,
}

/// Postprocessing for a single frame and a single prompt.
pub struct Sam3VideoDetectionFilter {
    score_threshold: f32,
    nms_threshold: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sam3VideoDetection {
    pub query: usize,
    pub score: f32,
}

/// One accepted detector query and its borrowed input to the frame planner.
pub struct Sam3VideoSelectedMask<'a> {
    /// Original detector query, also indexing the matching box.
    pub query: usize,
    pub detection: Sam3VideoAssociationDetection<'a>,
}

/// One prompt's detector logits on the common detector raster.
#[derive(Clone, Copy)]
pub struct Sam3VideoPromptDetections<'a> {
    pub prompt_id: usize,
    pub class_logits: &'a [f32],
    pub presence_logit: f32,
    pub mask_logits: &'a [f32],
}

/// Read the score and mask overlap thresholds from a SAM3 Video checkpoint.
pub fn import_sam3_video_detection_filter(
    directory: &Path,
    options: ImportOptions,
) -> Result<Sam3VideoDetectionFilter> {
    let config: Config = read_video_policy(directory, options)?;
    let score_threshold = config.score_threshold_detection.unwrap_or(0.5);
    let nms_threshold = config.det_nms_thresh.unwrap_or(0.1);
    ensure!(
        (0. ..=1.).contains(&score_threshold),
        "score_threshold_detection={score_threshold} must be in [0, 1]"
    );
    ensure!(
        nms_threshold.is_finite() && nms_threshold <= 1.,
        "det_nms_thresh={nms_threshold} must be finite and at most one; use zero to disable suppression"
    );
    Ok(Sam3VideoDetectionFilter {
        score_threshold,
        nms_threshold,
    })
}

pub(super) fn read_video_policy<T: serde::de::DeserializeOwned>(
    directory: &Path,
    options: ImportOptions,
) -> Result<T> {
    let bytes = vision_config(directory, options)?;
    ensure!(
        checkpoint_identity(&bytes)?.model_type == "sam3_video",
        "SAM3 Video tracking policy requires a Sam3VideoModel checkpoint"
    );
    let config: serde_json::Value =
        serde_json::from_slice(&bytes).context("read SAM3 Video detection filter config")?;
    check_config(&config, "sam3_video", "Sam3VideoModel")?;
    serde_json::from_value(config).context("read SAM3 Video tracking policy")
}

impl Sam3VideoDetectionFilter {
    /// Merge a frame's accepted queries in prompt request order, then detector
    /// query order. Suppression never crosses prompt boundaries.
    pub fn select_prompts<'a>(
        &self,
        prompts: &[Sam3VideoPromptDetections<'a>],
        pixels: NonZeroUsize,
    ) -> Result<Vec<Sam3VideoSelectedMask<'a>>> {
        let mut ids = BTreeSet::new();
        let mut selected = Vec::new();
        for prompt in prompts {
            ensure!(
                ids.insert(prompt.prompt_id),
                "duplicate SAM3 Video detector prompt {}; supply one result per prompt for this frame",
                prompt.prompt_id
            );
            selected.extend(self.select_for_prompt(
                prompt.prompt_id,
                prompt.class_logits,
                prompt.presence_logit,
                prompt.mask_logits,
                pixels,
            )?);
        }
        Ok(selected)
    }

    /// Select one prompt's detector outputs for frame association. Keep the
    /// detector raster for NMS. If the tracker uses a different association
    /// raster, align the accepted masks afterwards, without changing their order.
    pub fn select_for_prompt<'a>(
        &self,
        prompt_id: usize,
        class_logits: &[f32],
        presence_logit: f32,
        mask_logits: &'a [f32],
        pixels: NonZeroUsize,
    ) -> Result<Vec<Sam3VideoSelectedMask<'a>>> {
        let selected = self
            .select(class_logits, presence_logit, mask_logits, pixels)
            .with_context(|| format!("filter SAM3 detector outputs for prompt {prompt_id}"))?;
        Ok(selected
            .into_iter()
            .map(|Sam3VideoDetection { query, score }| {
                let width = pixels.get();
                let raster = &mask_logits[query * width..(query + 1) * width];
                Sam3VideoSelectedMask {
                    query,
                    detection: Sam3VideoAssociationDetection {
                        prompt_id,
                        score,
                        mask_logits: raster,
                    },
                }
            })
            .collect())
    }

    /// Return accepted queries in original detector order. `mask_logits` is
    /// flattened query-major, with `pixels` raster values per query. NMS
    /// visits greatest scores first, breaking ties by earlier query index.
    pub fn select(
        &self,
        class_logits: &[f32],
        presence_logit: f32,
        mask_logits: &[f32],
        pixels: NonZeroUsize,
    ) -> Result<Vec<Sam3VideoDetection>> {
        let pixels = pixels.get();
        ensure!(
            class_logits.len().checked_mul(pixels) == Some(mask_logits.len()),
            "expected {} detector masks with {pixels} pixels each, got {} mask logits; pass one frame and one prompt",
            class_logits.len(),
            mask_logits.len()
        );
        ensure!(
            !presence_logit.is_nan() && class_logits.iter().all(|x| !x.is_nan()),
            "detector class and presence logits must not contain NaN; check the detector outputs"
        );
        let sigmoid = |x: f32| 1. / (1. + (-x).exp());
        let presence = sigmoid(presence_logit);
        let mut candidates = class_logits
            .iter()
            .enumerate()
            .filter_map(|(query, &logit)| {
                let score = sigmoid(logit) * presence;
                (score > self.score_threshold).then_some(Sam3VideoDetection { query, score })
            })
            .collect::<Vec<_>>();
        let mask = |query| &mask_logits[query * pixels..(query + 1) * pixels];
        for candidate in &candidates {
            ensure!(
                mask(candidate.query).iter().all(|value| !value.is_nan()),
                "SAM3 detector query {} has NaN mask logits; supply valid detector outputs before tracking",
                candidate.query
            );
        }
        if self.nms_threshold <= 0. || candidates.len() < 2 {
            return Ok(candidates);
        }
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.query.cmp(&b.query)));
        let mut kept: Vec<Sam3VideoDetection> = Vec::new();
        for candidate in candidates {
            let raster = mask(candidate.query);
            if !kept
                .iter()
                .any(|prior| mask_overlap(raster, mask(prior.query)) > self.nms_threshold)
            {
                kept.push(candidate);
            }
        }
        kept.sort_unstable_by_key(|detection| detection.query);
        Ok(kept)
    }
}

pub(super) fn mask_overlap(a: &[f32], b: &[f32]) -> f32 {
    let (mut intersection, mut union) = (0usize, 0usize);
    for (&a, &b) in a.iter().zip(b) {
        let (a, b) = (a > 0., b > 0.);
        intersection += usize::from(a && b);
        union += usize::from(a || b);
    }
    intersection as f32 / union.max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sam3_video_prompt_batches_preserve_provenance_and_suppress_only_within_each_prompt() {
        let filter = Sam3VideoDetectionFilter {
            score_threshold: 0.5,
            nms_threshold: 0.5,
        };
        let mask = [1.; 8];
        let input = |prompt_id, logits| Sam3VideoPromptDetections {
            prompt_id,
            class_logits: logits,
            presence_logit: 8.,
            mask_logits: &mask,
        };
        let pixels = NonZeroUsize::new(4).unwrap();
        let first = input(12, &[1., 2.]);
        let second = input(4, &[2., 1.]);
        let selected = filter.select_prompts(&[first, second], pixels).unwrap();
        assert_eq!(
            selected
                .iter()
                .map(|query| (query.detection.prompt_id, query.query))
                .collect::<Vec<_>>(),
            [(12, 1), (4, 0)]
        );
        assert!(std::ptr::eq(selected[0].detection.mask_logits, &mask[4..]));
        assert!(std::ptr::eq(selected[1].detection.mask_logits, &mask[..4]));
        let duplicate = filter
            .select_prompts(&[first, first], pixels)
            .err()
            .unwrap();
        assert!(
            duplicate
                .to_string()
                .contains("duplicate SAM3 Video detector prompt 12")
        );
        assert!(filter.select_prompts(&[], pixels).unwrap().is_empty());
    }

    #[test]
    fn sam3_video_filter_suppresses_by_mask_overlap_but_returns_query_order() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"sam3_video","score_threshold_detection":0.25,"det_nms_thresh":0.5}"#,
        )
        .unwrap();
        let filter =
            import_sam3_video_detection_filter(dir.path(), ImportOptions::default()).unwrap();
        let logits = [1., 2., 2., 3., 0., 4., 4.];
        let masks = [
            1., 1., 0., -1., // suppressed by query 1
            1., 1., 0., 0., 1., 1., 0., 0., // tied duplicate
            0., 0., 1., 1., 0., 1., 0., 0., // exact score threshold
            0., 0., 0., 0., 0., 0., 0., 0., // empty union does not suppress
        ];
        let pixels = NonZeroUsize::new(4).unwrap();
        let accepted = filter.select(&logits, 0., &masks, pixels).unwrap();
        assert_eq!(
            accepted.iter().map(|d| d.query).collect::<Vec<_>>(),
            [1, 3, 5, 6]
        );
        assert!((accepted[0].score - 0.44039854).abs() < 1e-6);
        assert!(
            filter
                .select(&logits, f32::NEG_INFINITY, &masks, pixels)
                .unwrap()
                .is_empty()
        );
        assert!(filter.select(&logits, 0., &masks[..27], pixels).is_err());
        let mut malformed = masks;
        malformed[0] = f32::NAN;
        let error = filter
            .select_for_prompt(7, &logits, 0., &malformed, pixels)
            .err()
            .expect("even a query that would be suppressed cannot enter NMS with a NaN mask");
        let error = format!("{error:#}");
        assert!(
            error.contains("prompt 7") && error.contains("query 0"),
            "{error}"
        );
        let filter = Sam3VideoDetectionFilter {
            nms_threshold: 0.,
            ..filter
        };
        let accepted = filter.select(&logits, 0., &masks, pixels).unwrap();
        assert_eq!(
            accepted.iter().map(|d| d.query).collect::<Vec<_>>(),
            [0, 1, 2, 3, 5, 6]
        );
    }
}

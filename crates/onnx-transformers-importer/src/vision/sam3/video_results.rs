use anyhow::{Context, Result, ensure};
use std::{collections::BTreeMap, num::NonZeroUsize};

/// Metadata aligned with one row of the projected Boolean mask tensor.
#[derive(Clone, Copy)]
pub struct Sam3VideoObjectScore {
    pub object_id: usize,
    pub prompt_id: usize,
    pub detection_probability: f32,
    /// The current tracker probability, or zero for an object without one.
    pub tracker_probability: f32,
}

/// One visible object, with an inclusive pixel box from before overlap resolution.
#[derive(Debug, PartialEq)]
pub struct Sam3VideoObjectResult {
    pub object_id: usize,
    pub prompt_id: usize,
    pub score: f32,
    pub box_xyxy: [usize; 4],
    /// Row in the caller's updated mask buffer.
    pub mask_row: usize,
}

/// Assemble frame results from projected visible masks. Drop initially empty
/// rows and measure boxes before resolving overlap. Update the binary masks
/// in place; overlapping claims compete by tracker probability within each
/// prompt, breaking ties by object ID. Return results in object ID order.
pub fn finish_sam3_video_results(
    [height, width]: [NonZeroUsize; 2],
    masks: &mut [u8],
    objects: &[Sam3VideoObjectScore],
) -> Result<Vec<Sam3VideoObjectResult>> {
    let width = width.get();
    let pixels = height.get().checked_mul(width)
        .context("SAM3 Video output frame area exceeds the platform size limit; use smaller frame dimensions")?;
    ensure!(
        objects.len().checked_mul(pixels) == Some(masks.len()),
        "SAM3 Video got {} output mask bytes for {} objects with {pixels} pixels each; supply one binary mask row per object",
        masks.len(),
        objects.len()
    );
    ensure!(
        masks.iter().all(|&value| value <= 1),
        "SAM3 Video output masks must contain only 0 and 1; threshold projected logits before assembling results"
    );
    let mut rows = (0..objects.len()).collect::<Vec<_>>();
    rows.sort_unstable_by_key(|&row| objects[row].object_id);
    for pair in rows.windows(2) {
        let id = objects[pair[0]].object_id;
        ensure!(
            id != objects[pair[1]].object_id,
            "duplicate SAM3 Video output object {id}; supply one row per object"
        );
    }
    let mut visible = Vec::new();
    for row in rows {
        let object = objects[row];
        ensure!(
            (0. ..=1.).contains(&object.detection_probability)
                && (0. ..=1.).contains(&object.tracker_probability),
            "SAM3 Video object {} has detection/tracker scores {}/{}; supply probabilities in [0, 1]",
            object.object_id,
            object.detection_probability,
            object.tracker_probability
        );
        let mut bounds = None::<[usize; 4]>;
        for (pixel, &active) in masks[row * pixels..(row + 1) * pixels].iter().enumerate() {
            if active != 0 {
                let (x, y) = (pixel % width, pixel / width);
                let b = bounds.get_or_insert([x, y, x, y]);
                *b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
            }
        }
        if let Some(box_xyxy) = bounds {
            visible.push(Sam3VideoObjectResult {
                object_id: object.object_id,
                prompt_id: object.prompt_id,
                score: object.detection_probability,
                box_xyxy,
                mask_row: row,
            });
        }
    }
    if visible.len() > 1 {
        resolve_overlap(masks, pixels, objects, &visible);
    }
    Ok(visible)
}

fn resolve_overlap(
    masks: &mut [u8],
    pixels: usize,
    objects: &[Sam3VideoObjectScore],
    visible: &[Sam3VideoObjectResult],
) {
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for result in visible {
        groups
            .entry(result.prompt_id)
            .or_default()
            .push(result.mask_row);
    }
    let mut claimed = Vec::new();
    for rows in groups.values_mut() {
        if let [row] = rows.as_slice() {
            if objects[*row].tracker_probability == 0. {
                masks[*row * pixels..(*row + 1) * pixels].fill(0);
            }
            continue;
        }
        rows.sort_by(|&a, &b| {
            objects[b]
                .tracker_probability
                .total_cmp(&objects[a].tracker_probability)
        });
        claimed.resize(pixels, false);
        claimed.fill(false);
        for &row in rows.iter() {
            let mask = &mut masks[row * pixels..(row + 1) * pixels];
            if objects[row].tracker_probability == 0. {
                mask.fill(0);
                continue;
            }
            for (active, occupied) in mask.iter_mut().zip(&mut claimed) {
                if *occupied {
                    *active = 0;
                } else if *active != 0 {
                    *occupied = true;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sam3_video_frame_results_keep_pre_overlap_boxes_and_prompt_local_winners() {
        let size = [NonZeroUsize::new(2).unwrap(), NonZeroUsize::new(3).unwrap()];
        let object = |object_id, prompt_id, tracker_probability| Sam3VideoObjectScore {
            object_id,
            prompt_id,
            detection_probability: 0.85,
            tracker_probability,
        };
        let mut masks = [
            1, 1, 0, 0, 0, 0, // equal-score track 8 loses x=1 to earlier ID
            0, 1, 0, 0, 0, 0, // different prompt retains shared pixel
            0, 1, 1, 0, 0, 0, // ID 2 wins x=1
            0, 0, 0, 0, 0, 0, // empty before overlap, so no result
            0, 0, 0, 0, 0, 1, // zero tracker score, box remains
            0, 0, 1, 0, 0, 0, // higher tracker score wins x=2
        ];
        let retained = finish_sam3_video_results(
            size,
            &mut masks,
            &[
                object(8, 1, 0.5),
                object(5, 2, 0.3),
                object(2, 1, 0.5),
                object(9, 1, 1.),
                object(3, 3, 0.),
                object(7, 1, 0.9),
            ],
        )
        .unwrap();
        assert_eq!(
            retained
                .iter()
                .map(|r| (r.object_id, r.prompt_id, r.box_xyxy, r.mask_row))
                .collect::<Vec<_>>(),
            [
                (2, 1, [1, 0, 2, 0], 2),
                (3, 3, [2, 1, 2, 1], 4),
                (5, 2, [1, 0, 1, 0], 1),
                (7, 1, [2, 0, 2, 0], 5),
                (8, 1, [0, 0, 1, 0], 0)
            ]
        );
        assert!(retained.iter().all(|row| row.score == 0.85));
        assert_eq!(
            masks,
            [
                1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 1, 0, 0, 0,
            ]
        );
        let mut single = [0, 1, 0, 0, 0, 0];
        assert_eq!(
            finish_sam3_video_results(size, &mut single, &[object(0, 0, 0.)])
                .unwrap()
                .len(),
            1
        );
        assert_eq!(single, [0, 1, 0, 0, 0, 0]);
    }
}

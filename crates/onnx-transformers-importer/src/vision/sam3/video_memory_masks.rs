use anyhow::{Result, ensure};
use std::{collections::BTreeMap, num::NonZeroUsize};

/// Prepare the parent video model's post-reconditioning masks for memory
/// encoding. `mask_logits` is mutable, object-major, with one raster per
/// prompt ID. Pixel winners measure retained area only: masks passing the
/// 30% threshold retain all their original logits. Returns one presence
/// logit per object, in input order, for the encoder's `[objects, 1]` input.
pub fn prepare_sam3_video_memory_masks(
    mask_logits: &mut [f32],
    prompt_ids: &[usize],
    pixels: NonZeroUsize,
) -> Result<Vec<f32>> {
    let pixels = pixels.get();
    ensure!(
        prompt_ids.len().checked_mul(pixels) == Some(mask_logits.len()),
        "SAM3 Video needs {} masks with {pixels} logits each, got {} logits; supply one common raster per prompt ID",
        prompt_ids.len(),
        mask_logits.len()
    );
    ensure!(
        mask_logits.iter().all(|value| !value.is_nan()),
        "SAM3 Video memory mask logits contain NaN; check the tracker and reconditioning outputs"
    );

    let mut groups = BTreeMap::<usize, Vec<usize>>::new();
    for (object, &prompt) in prompt_ids.iter().enumerate() {
        groups.entry(prompt).or_default().push(object);
    }
    let mut scores = vec![-10.; prompt_ids.len()];
    let mut retained_area = vec![0; prompt_ids.len()];
    for group in groups.values() {
        if group.len() > 1 {
            for pixel in 0..pixels {
                let mut winner = group[0];
                for &object in &group[1..] {
                    if mask_logits[object * pixels + pixel] > mask_logits[winner * pixels + pixel] {
                        winner = object;
                    }
                }
                retained_area[winner] += usize::from(mask_logits[winner * pixels + pixel] > 0.);
            }
        }
        for &object in group {
            let mask = &mut mask_logits[object * pixels..(object + 1) * pixels];
            let area = mask.iter().filter(|&&x| x > 0.).count();
            if group.len() > 1 && (retained_area[object] as f32 / area.max(1) as f32) < 0.3 {
                mask.iter_mut().for_each(|x| *x = x.min(-10.));
            } else if area > 0 {
                scores[object] = 10.;
            }
        }
    }
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sam3_video_memory_masks_use_pixel_winners_only_to_measure_shrinkage() {
        let mut masks = [
            [2., 2., 2., 2., 2., 2., 2., 0., 0., 0.],
            [1.; 10],
            [1., 1., 1., 1., 1., 1., 1., -12., 0., 0.],
            [3.; 10],
            [-1.; 10],
        ]
        .concat();
        let scores = prepare_sam3_video_memory_masks(
            &mut masks,
            &[7, 7, 7, 9, 11],
            NonZeroUsize::new(10).unwrap(),
        )
        .unwrap();
        assert_eq!(scores, [10., 10., -10., 10., -10.]);
        assert_eq!(masks[10..20], [1.; 10]); // Exactly 30%, including original overlaps.
        assert_eq!(
            masks[20..30],
            [-10., -10., -10., -10., -10., -10., -10., -12., -10., -10.]
        );
        assert_eq!(masks[30..40], [3.; 10]);
        assert_eq!(masks[40..], [-1.; 10]);
        let mut invalid = [1., f32::NAN];
        assert!(prepare_sam3_video_memory_masks(&mut invalid, &[7, 7], NonZeroUsize::MIN).is_err());
        assert_eq!(invalid[0], 1.);
    }
}

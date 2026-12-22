use anyhow::{Context, ensure};
use std::{borrow::Cow, num::NonZeroUsize};

use super::{
    Interpolation, MAX_IMAGE_PIXELS, Normalization,
    decode::ImageDecodeBudget,
    program::{ValueOp, validate_image_dimensions},
    transform::{normalize_tile, pixel_area_dimensions, resize_rgb},
};

/// One encoded image and its aligned, no-padding resize. The bytes cannot be
/// replaced after planning; callers can admit the grid before decoding pixels.
pub struct PlannedEncodedImage<'a> {
    bytes: Cow<'a, [u8]>,
    grid: ImageGridPlan,
}

impl<'a> PlannedEncodedImage<'a> {
    pub fn for_pixel_area_resize(
        bytes: &'a [u8],
        max_encoded_bytes: NonZeroUsize,
        patch_size: usize,
        merge_size: usize,
        min_pixels: usize,
        max_pixels: usize,
    ) -> anyhow::Result<Self> {
        Self::for_pixel_area_resize_with_bytes(
            Cow::Borrowed(bytes),
            max_encoded_bytes,
            patch_size,
            merge_size,
            min_pixels,
            max_pixels,
        )
    }

    /// Plan owned or borrowed bytes without copying them.
    pub fn for_pixel_area_resize_with_bytes(
        bytes: Cow<'a, [u8]>,
        max_encoded_bytes: NonZeroUsize,
        patch_size: usize,
        merge_size: usize,
        min_pixels: usize,
        max_pixels: usize,
    ) -> anyhow::Result<Self> {
        ensure!(
            !bytes.is_empty() && bytes.len() <= max_encoded_bytes.get(),
            "encoded image needs {} bytes, outside its nonempty {}-byte input budget; supply a smaller complete file",
            bytes.len(),
            max_encoded_bytes.get(),
        );
        ensure!(
            min_pixels > 0 && min_pixels <= max_pixels && max_pixels <= MAX_IMAGE_PIXELS,
            "planned image pixel area {min_pixels}..={max_pixels} must be nonempty and within 1..={MAX_IMAGE_PIXELS}; use a supported pixel range",
        );
        let source = ImageDecodeBudget::new().dimensions(&bytes)?;
        let grid = ImageGridPlan::for_pixel_area_resize(
            source, patch_size, merge_size, min_pixels, max_pixels,
        )?;
        Ok(Self { bytes, grid })
    }

    /// Plan an aspect-preserving stretch to at most `max_units` grid units.
    pub fn for_aspect_preserving_units(
        bytes: Cow<'a, [u8]>,
        max_encoded_bytes: NonZeroUsize,
        patch_size: usize,
        merge_size: usize,
        max_units: usize,
    ) -> anyhow::Result<Self> {
        ensure!(
            !bytes.is_empty() && bytes.len() <= max_encoded_bytes.get(),
            "encoded image needs {} bytes, outside its nonempty {}-byte input budget; supply a smaller complete file",
            bytes.len(),
            max_encoded_bytes.get(),
        );
        let source = ImageDecodeBudget::new().dimensions(&bytes)?;
        let grid =
            ImageGridPlan::for_aspect_preserving_units(source, patch_size, merge_size, max_units)?;
        Ok(Self { bytes, grid })
    }

    pub fn grid(&self) -> ImageGridPlan {
        self.grid
    }

    /// Decode this image into a single RGB Float32 NCHW tensor at the plan's
    /// exact pixel dimensions, with no crop, tiling, padding, or second resize.
    pub fn into_nchw(
        self,
        interpolation: Interpolation,
        normalization: &Normalization,
    ) -> anyhow::Result<([usize; 4], Vec<f32>)> {
        let decoded = ImageDecodeBudget::new().decode(&self.bytes, 0)?;
        let rgb = decoded.to_rgb8();
        self.grid.rgb24_into_nchw(
            rgb.width(),
            rgb.height(),
            rgb.into_raw(),
            interpolation,
            normalization,
        )
    }
}
/// Returns `(rows, cols)` units exactly as llama.cpp b13581
/// `muse_glimmer_grid_size` and transformers' aspect-preserving resize choose.
fn aspect_preserving_units(width: u32, height: u32, unit: usize, max: usize) -> (usize, usize) {
    let mut rows = f64::from(height) / unit as f64;
    let mut cols = f64::from(width) / unit as f64;
    let ratio = if rows > 0. { cols / rows } else { 1. };
    if rows * cols > max as f64 {
        rows = (max as f64 / ratio).sqrt();
        cols = rows * ratio;
    }
    let target = f64::from(height) / f64::from(width);
    let mut best: Option<(usize, usize, f64)> = None;
    for r in [rows.floor(), rows.ceil()] {
        for c in [cols.floor(), cols.ceil()] {
            let (r, c) = (r as usize, c as usize);
            if r < 1 || c < 1 || r.saturating_mul(c) > max {
                continue;
            }
            let distance = (r as f64 / c as f64 - target).abs();
            if best.is_none_or(|(br, bc, bd)| distance < bd || (distance == bd && r * c > br * bc))
            {
                best = Some((r, c, distance));
            }
        }
    }
    best.map_or_else(
        || {
            (
                (rows.round() as usize).max(1),
                (cols.round() as usize).max(1),
            )
        },
        |(r, c, _)| (r, c),
    )
}

/// Spatial geometry of one resized image, before any temporal packing or padding.
///
/// Pixel and grid dimensions are ordered `(width, height)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageGridPlan {
    pixels: (u32, u32),
    patches: (usize, usize),
    merged: (usize, usize),
}

impl ImageGridPlan {
    /// Fit without padding: cap the longest edge, then round each edge up to a
    /// whole merge group. The declared edge limit must itself be aligned.
    pub fn for_longest_edge_resize(
        source_pixels: (u32, u32),
        patch_size: usize,
        merge_size: usize,
        max_edge: u32,
    ) -> anyhow::Result<Self> {
        let (width, height) = source_pixels;
        validate_image_dimensions(width, height, "source image grid")?;
        let alignment = patch_size
            .checked_mul(merge_size)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .context(
                "longest-edge resize requires a positive patch/merge alignment within uint32",
            )?;
        ensure!(
            max_edge > 0 && max_edge.is_multiple_of(alignment),
            "longest-edge limit {max_edge} must be a positive multiple of the {alignment}-pixel patch/merge alignment"
        );
        let longest = u64::from(width.max(height));
        let scale = longest.min(u64::from(max_edge));
        let alignment = u64::from(alignment);
        let align =
            |n: u32| ((u64::from(n) * scale).div_ceil(longest * alignment) * alignment) as u32;
        Self::from_resized_dimensions((align(width), align(height)), patch_size, merge_size)
    }

    /// Transformers' `get_aspect_ratio_preserving_size`: choose a whole grid of
    /// `patch_size * merge_size` pixel units with at most `max_units` units
    /// whose height/width ratio is closest to the source (ties prefer more
    /// units), then stretch without padding. `merge_size` is every spatial
    /// grouping applied after patchification, including any temporal pooling.
    pub fn for_aspect_preserving_units(
        source_pixels: (u32, u32),
        patch_size: usize,
        merge_size: usize,
        max_units: usize,
    ) -> anyhow::Result<Self> {
        let (width, height) = source_pixels;
        validate_image_dimensions(width, height, "source image grid")?;
        let unit = patch_size
            .checked_mul(merge_size)
            .filter(|&n| n > 0)
            .context("aspect-preserving grid requires positive patch and merge sizes")?;
        ensure!(
            max_units > 0 && max_units <= MAX_IMAGE_PIXELS / (unit * unit).max(1),
            "aspect-preserving grid needs 1..={} {unit}-pixel units, got {max_units}; lower the token budget",
            MAX_IMAGE_PIXELS / (unit * unit).max(1)
        );
        let (rows, cols) = aspect_preserving_units(width, height, unit, max_units);
        let pixel = |n: usize| {
            u32::try_from(n * unit).context("aspect-preserving grid edge exceeds uint32")
        };
        Self::from_resized_dimensions((pixel(cols)?, pixel(rows)?), patch_size, merge_size)
    }

    /// Validate already-resolved pixels against the projector's spatial layout.
    pub fn from_resized_dimensions(
        pixels: (u32, u32),
        patch_size: usize,
        merge_size: usize,
    ) -> anyhow::Result<Self> {
        let (width, height) = pixels;
        validate_image_dimensions(width, height, "resized image grid")?;
        ensure!(
            patch_size > 0,
            "image grid patch_size must be greater than zero"
        );
        ensure!(
            merge_size > 0,
            "image grid merge_size must be greater than zero"
        );
        let (width, height) = (width as usize, height as usize);
        ensure!(
            width.is_multiple_of(patch_size) && height.is_multiple_of(patch_size),
            "image dimensions {width}x{height} are not divisible by declared patch_size {patch_size}; align both pixel dimensions before patchification"
        );
        let (patches_w, patches_h) = (width / patch_size, height / patch_size);
        ensure!(
            patches_w.is_multiple_of(merge_size) && patches_h.is_multiple_of(merge_size),
            "image patch grid {patches_w}x{patches_h} is not divisible by merge_size {merge_size}; resize to whole spatial merge groups"
        );
        Ok(Self {
            pixels,
            patches: (patches_w, patches_h),
            merged: (patches_w / merge_size, patches_h / merge_size),
        })
    }

    /// Resolve the existing pixel-area resize with alignment derived from the
    /// patch and merge sizes. Attention windows do not change this alignment.
    pub fn for_pixel_area_resize(
        source_pixels: (u32, u32),
        patch_size: usize,
        merge_size: usize,
        min_pixels: usize,
        max_pixels: usize,
    ) -> anyhow::Result<Self> {
        let (width, height) = source_pixels;
        validate_image_dimensions(width, height, "source image grid")?;
        ensure!(
            patch_size > 0 && merge_size > 0,
            "image grid requires positive patch_size and merge_size; got {patch_size} and {merge_size}"
        );
        ensure!(
            min_pixels > 0 && min_pixels <= max_pixels && min_pixels <= MAX_IMAGE_PIXELS,
            "image grid requires 0 < min_pixels <= max_pixels and min_pixels <= {MAX_IMAGE_PIXELS}; got {min_pixels} and {max_pixels}"
        );
        let alignment = patch_size.checked_mul(merge_size).with_context(|| {
            format!("image grid alignment overflows for patch_size {patch_size} and merge_size {merge_size}; reduce either size")
        })?;
        let pixel_limit = max_pixels.min(MAX_IMAGE_PIXELS);
        ensure!(
            alignment <= pixel_limit / alignment,
            "image grid alignment {alignment} cannot fit a single merge group within the {pixel_limit}-pixel limit; use a larger pixel budget or smaller patch/merge sizes"
        );
        let area = |(width, height)| u64::from(width) * u64::from(height);
        let original = pixel_area_dimensions(width, height, min_pixels, max_pixels, alignment)?;
        // A tighter resize budget can round down to a different grid below the minimum.
        let pixels = if max_pixels > pixel_limit && area(original) > pixel_limit as u64 {
            pixel_area_dimensions(width, height, min_pixels, pixel_limit, alignment)?
        } else {
            original
        };
        let area = area(pixels);
        ensure!(
            (min_pixels as u64..=pixel_limit as u64).contains(&area),
            "image grid aligned resize of {width}x{height} produced {}x{} ({area} pixels), outside {min_pixels}..={pixel_limit}; adjust the pixel budget or resize the source image",
            pixels.0,
            pixels.1
        );
        Self::from_resized_dimensions(pixels, patch_size, merge_size)
    }

    /// Resize one packed RGB24 frame to this plan's exact pixels and return a
    /// single normalized Float32 NCHW tensor, without crop or padding.
    pub fn rgb24_into_nchw(
        &self,
        width: u32,
        height: u32,
        rgb: Vec<u8>,
        interpolation: Interpolation,
        normalization: &Normalization,
    ) -> anyhow::Result<([usize; 4], Vec<f32>)> {
        validate_image_dimensions(width, height, "source RGB24 frame")?;
        let operations = match *normalization {
            Normalization::ZeroToOne => vec![ValueOp::Divide(255.0)],
            Normalization::MeanStd { mean, std } => {
                ensure!(
                    mean.into_iter().all(f32::is_finite)
                        && std.into_iter().all(|n| n.is_finite() && n > 0.0),
                    "planned image normalization requires finite RGB means and positive finite standard deviations"
                );
                vec![ValueOp::Divide(255.0), ValueOp::Normalize { mean, std }]
            }
        };
        let expected = width as usize * height as usize * super::CHANNELS;
        ensure!(
            rgb.len() == expected,
            "RGB24 frame {width}x{height} needs {expected} bytes, got {}; supply complete packed RGB rows",
            rgb.len()
        );
        let source = image::RgbImage::from_raw(width, height, rgb)
            .context("RGB24 frame buffer does not match its declared dimensions")?;
        let (out_width, out_height) = self.pixels;
        let resized = resize_rgb(&source, out_width, out_height, interpolation)?;
        let (out_width, out_height) = (out_width as usize, out_height as usize);
        let pixels = normalize_tile(&resized, out_width, out_height, &operations)?;
        Ok(([1, super::CHANNELS, out_height, out_width], pixels))
    }
    pub fn pixel_dimensions(&self) -> (u32, u32) {
        self.pixels
    }

    pub fn patch_grid(&self) -> (usize, usize) {
        self.patches
    }

    pub fn patch_count(&self) -> usize {
        // Grid products cannot exceed the validated pixel area.
        self.patches.0 * self.patches.1
    }

    pub fn merged_grid(&self) -> (usize, usize) {
        self.merged
    }

    /// Number of projector feature rows for this image's spatial grid.
    pub fn merged_feature_count(&self) -> usize {
        self.merged.0 * self.merged.1
    }
}

#[cfg(test)]
mod aspect_tests {
    use super::ImageGridPlan;

    fn plan(source: (u32, u32), merge: usize, max: usize) -> ((u32, u32), usize) {
        let grid = ImageGridPlan::for_aspect_preserving_units(source, 14, merge, max).unwrap();
        (grid.pixel_dimensions(), grid.merged_feature_count())
    }

    #[test]
    fn aspect_preserving_units_match_oracle_choices() {
        // Exact fit for the 224x168 fixture: image (unit 28) and pooled video pair (unit 56).
        assert_eq!(plan((224, 168), 2, 1024), ((224, 168), 48));
        assert_eq!(plan((224, 168), 4, 256), ((224, 168), 12));
        // Over budget: rescale to sqrt(max / ratio) rows, here an exact 16x64 grid.
        assert_eq!(plan((4000, 1000), 2, 1024), ((1792, 448), 1024));
        // Equal aspect distance prefers more units: 3.57 -> 4x4, not 3x3.
        assert_eq!(plan((100, 100), 2, 1024), ((112, 112), 16));
        // A sub-unit edge clamps to one unit and the ratio picks the wider column count.
        assert_eq!(plan((10_000, 10), 2, 1024), ((10_024, 28), 358));
        // Budget bounds are enforced, never exceeded.
        assert!(ImageGridPlan::for_aspect_preserving_units((64, 64), 14, 2, 0).is_err());
        let (_, tokens) = plan((3000, 2000), 2, 1024);
        assert!(tokens <= 1024);
    }
}

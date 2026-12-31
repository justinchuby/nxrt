use anyhow::Context;
use image::{DynamicImage, Rgb, RgbImage, imageops::FilterType};

use super::{
    CHANNELS, ImagePreprocessConfig, Interpolation, ResizeMode,
    program::{DynamicResize, ValueOp, checked_image_elements, validate_image_dimensions},
};

pub(super) fn resize_image(
    image: &DynamicImage,
    config: &ImagePreprocessConfig,
    dynamic_resize: Option<&DynamicResize>,
) -> anyhow::Result<RgbImage> {
    let (width, height) = match dynamic_resize {
        Some(DynamicResize::PixelArea {
            min_pixels,
            max_pixels,
            size_multiple,
            adjust_aspect,
        }) => pixel_area_size(
            image.width(),
            image.height(),
            *min_pixels,
            *max_pixels,
            *size_multiple,
            *adjust_aspect,
        )?,
        Some(DynamicResize::PatchBudget {
            patch_size,
            max_patches,
            pooling_kernel_size,
        }) => patch_budget_size(
            image.width(),
            image.height(),
            *patch_size,
            *max_patches,
            *pooling_kernel_size,
        )?,
        Some(DynamicResize::LongestEdgeOpenCv { .. }) => {
            anyhow::bail!(
                "OpenCV float resize cannot produce an RGB8 tile; use the unpadded float preprocessing path"
            )
        }
        None => (config.width, config.height),
    };
    resize_image_to(image, config, width, height)
}

fn pixel_area_size(
    width: u32,
    height: u32,
    min_pixels: usize,
    max_pixels: usize,
    multiple: usize,
    adjust_aspect: bool,
) -> anyhow::Result<(u32, u32)> {
    let (width, height) = if adjust_aspect {
        adjusted_pixel_area_dimensions(width, height, min_pixels, max_pixels, multiple)?
    } else {
        pixel_area_dimensions(width, height, min_pixels, max_pixels, multiple)?
    };
    validate_image_dimensions(width, height, "pixel_area resize")?;
    Ok((width, height))
}

pub(super) fn adjusted_pixel_area_dimensions(
    width: u32,
    height: u32,
    min_pixels: usize,
    max_pixels: usize,
    multiple: usize,
) -> anyhow::Result<(u32, u32)> {
    anyhow::ensure!(
        width > 0 && height > 0 && multiple > 0,
        "pixel_area_adjust_aspect requires positive image dimensions and size_multiple"
    );
    let short = width.min(height);
    let long = width.max(height);
    let multiple =
        u32::try_from(multiple).context("pixel_area_adjust_aspect size_multiple exceeds u32")?;
    let (short, long) = if short < multiple {
        (
            multiple,
            (f64::from(multiple) / f64::from(short) * f64::from(long)).round_ties_even(),
        )
    } else {
        (short, f64::from(long.min(short.saturating_mul(200))))
    };
    let (width, height) = if width >= height {
        (long, f64::from(short))
    } else {
        (f64::from(short), long)
    };
    let factor = f64::from(multiple);
    let area = width * height;
    let mut w = (width / factor).round_ties_even();
    let mut h = (height / factor).round_ties_even();
    if w * h * factor * factor > max_pixels as f64 {
        let beta = (area / max_pixels as f64).sqrt();
        w = (width / beta / factor).floor();
        h = (height / beta / factor).floor();
    } else if w * h * factor * factor < min_pixels as f64 {
        let beta = (min_pixels as f64 / area).sqrt();
        w = (width * beta / factor).ceil();
        h = (height * beta / factor).ceil();
    }
    let checked = |units: f64| -> anyhow::Result<u32> {
        let size = units * factor;
        anyhow::ensure!(
            size >= 1. && size <= f64::from(u32::MAX),
            "pixel_area_adjust_aspect cannot resize to {size} pixels on an axis; choose a less extreme aspect ratio or a different pixel budget"
        );
        Ok(size as u32)
    };
    Ok((checked(w)?, checked(h)?))
}

pub(super) fn pixel_area_dimensions(
    width: u32,
    height: u32,
    min_pixels: usize,
    max_pixels: usize,
    multiple: usize,
) -> anyhow::Result<(u32, u32)> {
    let aspect = width.max(height) as f64 / width.min(height) as f64;
    if aspect > 200.0 {
        anyhow::bail!("pixel_area resize requires absolute aspect ratio <= 200, got {aspect}");
    }
    let multiple = u32::try_from(multiple).context("pixel_area size_multiple is too large")?;
    let mut resized_height = round_to_multiple_ties_even(height, multiple);
    let mut resized_width = round_to_multiple_ties_even(width, multiple);
    let area = u64::from(resized_width) * u64::from(resized_height);
    if area > max_pixels as u64 {
        let beta = ((u64::from(width) * u64::from(height)) as f64 / max_pixels as f64).sqrt();
        resized_height =
            ((height as f64 / beta / multiple as f64).floor() as u32).max(1) * multiple;
        resized_width = ((width as f64 / beta / multiple as f64).floor() as u32).max(1) * multiple;
    } else if area < min_pixels as u64 {
        let beta = (min_pixels as f64 / (u64::from(width) * u64::from(height)) as f64).sqrt();
        resized_height = ((height as f64 * beta / multiple as f64).ceil() as u32).max(1) * multiple;
        resized_width = ((width as f64 * beta / multiple as f64).ceil() as u32).max(1) * multiple;
    }
    Ok((resized_width, resized_height))
}

pub(super) fn round_to_multiple_ties_even(value: u32, multiple: u32) -> u32 {
    let quotient = value / multiple;
    let remainder = value % multiple;
    let rounded = match remainder.cmp(&(multiple - remainder)) {
        std::cmp::Ordering::Less => quotient,
        std::cmp::Ordering::Greater => quotient + 1,
        std::cmp::Ordering::Equal if quotient.is_multiple_of(2) => quotient,
        std::cmp::Ordering::Equal => quotient + 1,
    };
    rounded.saturating_mul(multiple)
}

fn patch_budget_size(
    width: u32,
    height: u32,
    patch_size: usize,
    max_patches: usize,
    pooling_kernel_size: usize,
) -> anyhow::Result<(u32, u32)> {
    let target_pixels = max_patches
        .checked_mul(patch_size)
        .and_then(|value| value.checked_mul(patch_size))
        .context("patch-budget target pixel count overflowed")?;
    let factor = (target_pixels as f64 / (u64::from(width) * u64::from(height)) as f64).sqrt();
    let side_multiple = patch_size
        .checked_mul(pooling_kernel_size)
        .context("patch-budget size multiple overflowed")?;
    let mut target_height =
        (height as f64 * factor / side_multiple as f64).floor() as usize * side_multiple;
    let mut target_width =
        (width as f64 * factor / side_multiple as f64).floor() as usize * side_multiple;
    if target_height == 0 && target_width == 0 {
        anyhow::bail!(
            "patch-budget resize for {width}x{height} rounded both dimensions to zero at size multiple {side_multiple}"
        );
    }
    let pooled_patch_count = pooling_kernel_size
        .checked_mul(pooling_kernel_size)
        .context("patch-budget pooling area overflowed")?;
    let max_side_length = max_patches
        .checked_div(pooled_patch_count)
        .and_then(|value| value.checked_mul(side_multiple))
        .context("patch-budget maximum side length overflowed")?;
    if target_height == 0 {
        target_height = side_multiple;
        target_width = ((width / height) as usize)
            .saturating_mul(side_multiple)
            .min(max_side_length);
    } else if target_width == 0 {
        target_width = side_multiple;
        target_height = ((height / width) as usize)
            .saturating_mul(side_multiple)
            .min(max_side_length);
    }
    if target_height
        .checked_mul(target_width)
        .is_none_or(|pixels| pixels > target_pixels)
    {
        anyhow::bail!(
            "patch-budget resize {target_width}x{target_height} exceeds max_patches {max_patches} at patch_size {patch_size}"
        );
    }
    let target_width = u32::try_from(target_width).context("patch-budget width is too large")?;
    let target_height = u32::try_from(target_height).context("patch-budget height is too large")?;
    validate_image_dimensions(target_width, target_height, "patch-budget resize")?;
    Ok((target_width, target_height))
}

pub(super) fn resize_rgb(
    rgb: &RgbImage,
    width: u32,
    height: u32,
    interpolation: Interpolation,
) -> anyhow::Result<RgbImage> {
    validate_image_dimensions(width, height, "resized image")?;
    if interpolation == Interpolation::BilinearFloatAntialias {
        return resize_bilinear_float(rgb, width, height);
    }
    if interpolation == Interpolation::BilinearUint8Antialias {
        return super::pillow::resize(
            rgb,
            width,
            height,
            super::pillow::PillowFilter::BilinearUint8,
        );
    }
    if interpolation == Interpolation::PillowBicubic {
        return super::pillow::resize(rgb, width, height, super::pillow::PillowFilter::Bicubic);
    }
    if interpolation == Interpolation::PillowLanczos {
        return super::pillow::resize(rgb, width, height, super::pillow::PillowFilter::Lanczos);
    }
    let filter = match interpolation {
        Interpolation::PillowBicubic
        | Interpolation::PillowLanczos
        | Interpolation::BilinearFloatAntialias
        | Interpolation::BilinearUint8Antialias => {
            unreachable!("handled above")
        }
        Interpolation::Bicubic => FilterType::CatmullRom,
        Interpolation::Bilinear => FilterType::Triangle,
        Interpolation::Lanczos3 => FilterType::Lanczos3,
    };
    Ok(image::imageops::resize(rgb, width, height, filter))
}

fn resize_bilinear_float(rgb: &RgbImage, width: u32, height: u32) -> anyhow::Result<RgbImage> {
    fn weights(input: u32, output: u32, index: u32) -> (u32, Vec<f32>) {
        let scale = input as f32 / output as f32;
        let support = scale.max(1.);
        let center = (index as f32 + 0.5) * scale;
        let start = ((center - support + 0.5) as u32).min(input - 1);
        let end = ((center + support + 0.5) as u32).min(input);
        let inv_support = support.recip();
        let mut weights: Vec<_> = (start..end)
            .map(|i| (1. - ((i as f32 - center + 0.5) * inv_support).abs()).max(0.))
            .collect();
        let sum = weights.iter().sum::<f32>();
        for weight in &mut weights {
            *weight /= sum;
        }
        (start, weights)
    }

    anyhow::ensure!(
        rgb.width() > 0 && rgb.height() > 0,
        "bilinear_float_antialias requires a nonempty source image"
    );
    validate_image_dimensions(width, rgb.height(), "bilinear Float32 intermediate")?;
    let elements = checked_image_elements(
        width as usize,
        rgb.height() as usize,
        "bilinear Float32 intermediate",
    )?;
    let stride = width as usize * 3;
    let mut horizontal = vec![0.; elements];
    for x in 0..width {
        let (start, weights) = weights(rgb.width(), width, x);
        for (y, row) in horizontal.chunks_exact_mut(stride).enumerate() {
            let offset = x as usize * 3;
            for (i, &weight) in weights.iter().enumerate() {
                let pixel = rgb.get_pixel(start + i as u32, y as u32);
                for c in 0..3 {
                    row[offset + c] += f32::from(pixel[c]) * weight;
                }
            }
        }
    }
    let mut output = RgbImage::new(width, height);
    for y in 0..height {
        let (start, weights) = weights(rgb.height(), height, y);
        for x in 0..width {
            let mut pixel = [0.; 3];
            for (i, &weight) in weights.iter().enumerate() {
                let offset = (start as usize + i) * stride + x as usize * 3;
                for c in 0..3 {
                    pixel[c] += horizontal[offset + c] * weight;
                }
            }
            output.put_pixel(
                x,
                y,
                Rgb(pixel.map(|v| v.round_ties_even().clamp(0., 255.) as u8)),
            );
        }
    }
    Ok(output)
}

pub(super) fn resize_image_to(
    image: &DynamicImage,
    config: &ImagePreprocessConfig,
    width: u32,
    height: u32,
) -> anyhow::Result<RgbImage> {
    validate_image_dimensions(width, height, "resized image")?;
    let rgb = image.to_rgb8();
    render(
        rgb,
        width,
        height,
        config.resize_mode,
        config.interpolation,
        config.resize_pad_rgb,
    )
}

/// Geometry for oriented, tightly packed sRGB8 images. Both policies use
/// bilinear sampling, nearest integer sizes and floor-centered offsets.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum CanvasPolicy {
    CenterCrop,
    Letterbox { pad_rgb: [u8; 3] },
}

impl CanvasPolicy {
    pub fn apply(
        self,
        pixels: &[u8],
        source: [u32; 2],
        target: [u32; 2],
    ) -> anyhow::Result<Vec<u8>> {
        let [w, h] = source;
        validate_image_dimensions(w, h, "packed RGB source")?;
        let [width, height] = target;
        validate_image_dimensions(width, height, "RGB canvas")?;
        anyhow::ensure!(
            pixels.len() == checked_image_elements(w as usize, h as usize, "packed RGB")?,
            "expected packed RGB8 rows for {w}x{h}, got {} bytes",
            pixels.len()
        );
        let rgb =
            RgbImage::from_raw(w, h, pixels.to_vec()).context("check packed RGB8 dimensions")?;
        let (mode, pad) = match self {
            Self::CenterCrop => (ResizeMode::ShortestEdgeCenterCrop, [0; 3]),
            Self::Letterbox { pad_rgb } => (ResizeMode::LongestEdgePad, pad_rgb),
        };
        Ok(render(rgb, width, height, mode, Interpolation::Bilinear, pad)?.into_raw())
    }
}

fn render(
    rgb: RgbImage,
    width: u32,
    height: u32,
    mode: ResizeMode,
    interpolation: Interpolation,
    pad: [u8; 3],
) -> anyhow::Result<RgbImage> {
    match mode {
        ResizeMode::Fixed | ResizeMode::PixelArea | ResizeMode::PatchBudget => {
            resize_rgb(&rgb, width, height, interpolation)
        }
        ResizeMode::ShortestEdgeCenterCrop => {
            let scale =
                (width as f64 / rgb.width() as f64).max(height as f64 / rgb.height() as f64);
            let resized_width = ((rgb.width() as f64 * scale).round() as u32).max(width);
            let resized_height = ((rgb.height() as f64 * scale).round() as u32).max(height);
            validate_image_dimensions(
                resized_width,
                resized_height,
                "center-crop intermediate image",
            )?;
            let resized = resize_rgb(&rgb, resized_width, resized_height, interpolation)?;
            Ok(image::imageops::crop_imm(
                &resized,
                (resized_width - width) / 2,
                (resized_height - height) / 2,
                width,
                height,
            )
            .to_image())
        }
        ResizeMode::LongestEdgePad | ResizeMode::LongestEdgePadCeil => {
            let scale =
                (width as f64 / rgb.width() as f64).min(height as f64 / rgb.height() as f64);
            let (resized_width, resized_height) = if mode == ResizeMode::LongestEdgePadCeil {
                // PAD_CEIL declares float32 scale and floor centered offsets.
                let scale =
                    (width as f32 / rgb.width() as f32).min(height as f32 / rgb.height() as f32);
                (
                    ((rgb.width() as f32 * scale).ceil() as u32).clamp(1, width),
                    ((rgb.height() as f32 * scale).ceil() as u32).clamp(1, height),
                )
            } else {
                (
                    ((rgb.width() as f64 * scale).round() as u32).clamp(1, width),
                    ((rgb.height() as f64 * scale).round() as u32).clamp(1, height),
                )
            };
            let resized = resize_rgb(&rgb, resized_width, resized_height, interpolation)?;
            let mut padded = RgbImage::from_pixel(width, height, Rgb(pad));
            image::imageops::replace(
                &mut padded,
                &resized,
                i64::from((width - resized_width) / 2),
                i64::from((height - resized_height) / 2),
            );
            Ok(padded)
        }
    }
}

pub(super) fn normalize_tile(
    image: &RgbImage,
    width: usize,
    height: usize,
    operations: &[ValueOp],
) -> anyhow::Result<Vec<f32>> {
    let element_count = checked_image_elements(width, height, "normalized image tile")?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(element_count)
        .context("failed to allocate normalized image tile")?;
    for channel in 0..CHANNELS {
        values.extend(
            image
                .pixels()
                .map(|pixel| apply_value_ops(f32::from(pixel[channel]), channel, operations)),
        );
    }

    Ok(values)
}

pub(super) fn apply_value_ops(input: f32, channel: usize, operations: &[ValueOp]) -> f32 {
    operations
        .iter()
        .fold(input, |value, operation| match operation {
            ValueOp::Divide(divisor) => value / divisor,
            ValueOp::Rescale(scale) => value * scale,
            ValueOp::Normalize { mean, std } => (value - mean[channel]) / std[channel],
        })
}

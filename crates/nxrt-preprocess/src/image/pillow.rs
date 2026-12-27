//! Pillow-compatible uint8 bicubic (a=-0.5) and Lanczos (a=3) antialiased
//! resampling. Separable passes round and clamp to uint8 independently, using
//! normalized signed 22-bit coefficients. These are deliberately distinct from
//! the `image` crate's CatmullRom and Lanczos3 filters.
use super::program::validate_image_dimensions;
use image::{Rgb, RgbImage};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PillowFilter {
    BilinearUint8,
    Bicubic,
    Lanczos,
}

impl PillowFilter {
    fn support(self) -> f64 {
        match self {
            Self::BilinearUint8 => 1.,
            Self::Bicubic => 2.,
            Self::Lanczos => 3.,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::BilinearUint8 => "bilinear_uint8_antialias",
            Self::Bicubic => "pillow_bicubic",
            Self::Lanczos => "pillow_lanczos",
        }
    }

    fn weight(self, x: f64) -> f64 {
        match self {
            Self::BilinearUint8 => (1. - x.abs()).max(0.),
            Self::Bicubic => {
                let x = x.abs();
                if x < 1. {
                    (1.5 * x - 2.5) * x * x + 1.
                } else if x < 2. {
                    (((x - 5.) * x + 8.) * x - 4.) * -0.5
                } else {
                    0.
                }
            }
            Self::Lanczos => {
                fn sinc(x: f64) -> f64 {
                    if x == 0. {
                        1.
                    } else {
                        let x = x * std::f64::consts::PI;
                        x.sin() / x
                    }
                }
                if (-3. ..3.).contains(&x) {
                    sinc(x) * sinc(x / 3.)
                } else {
                    0.
                }
            }
        }
    }
}

fn coefficients(
    filter: PillowFilter,
    input: u32,
    output: u32,
    index: u32,
) -> anyhow::Result<(u32, Vec<f64>)> {
    let scale = f64::from(input) / f64::from(output);
    let filter_scale = scale.max(1.);
    let center = (f64::from(index) + 0.5) * scale;
    let support = filter.support() * filter_scale;
    // Rust float-to-integer truncation matches Pillow's C cast here.
    let first = ((center - support + 0.5) as i64).max(0) as u32;
    let end = ((center + support + 0.5) as i64).min(i64::from(input)) as u32;
    let mut weights = Vec::new();
    weights.try_reserve_exact((end - first) as usize)?;
    let sum = (first..end)
        .map(|n| filter.weight((f64::from(n) - center + 0.5) / filter_scale))
        .sum::<f64>();
    anyhow::ensure!(
        sum.is_finite() && sum != 0.,
        "{} resize has invalid coefficient sum for source {input}, target {output}, pixel {index}",
        filter.name()
    );
    for n in first..end {
        weights.push(filter.weight((f64::from(n) - center + 0.5) / filter_scale) / sum);
    }
    Ok((first, weights))
}
fn axis_precision(filter: PillowFilter, input: u32, output: u32) -> anyhow::Result<u32> {
    if filter != PillowFilter::BilinearUint8 {
        return Ok(22);
    }
    let mut max = 0.0f64;
    for i in 0..output {
        let (_, weights) = coefficients(filter, input, output, i)?;
        max = weights.into_iter().fold(max, f64::max);
    }
    Ok((0..22)
        .find(|&bits| (max * f64::from(1 << (bits + 1)) + 0.5) as i32 >= 1 << 15)
        .unwrap_or(22))
}

fn quantize(weight: f64, precision: u32) -> i64 {
    (weight * f64::from(1 << precision) + if weight < 0. { -0.5 } else { 0.5 }) as i64
}

fn pixel(sum: i64, precision: u32) -> u8 {
    (sum >> precision).clamp(0, 255) as u8
}
pub(super) fn resize(
    source: &RgbImage,
    width: u32,
    height: u32,
    filter: PillowFilter,
) -> anyhow::Result<RgbImage> {
    let name = filter.name();
    validate_image_dimensions(width, height, name)?;
    validate_image_dimensions(width, source.height(), name)?;
    let x_precision = axis_precision(filter, source.width(), width)?;
    let y_precision = axis_precision(filter, source.height(), height)?;
    let mut horizontal = RgbImage::new(width, source.height());
    for x in 0..width {
        let (first, weights) = coefficients(filter, source.width(), width, x)?;
        let weights = weights
            .into_iter()
            .map(|w| quantize(w, x_precision))
            .collect::<Vec<_>>();
        for y in 0..source.height() {
            let mut sums = [1i64 << (x_precision - 1); 3];
            for (offset, &weight) in weights.iter().enumerate() {
                let input = source.get_pixel(first + offset as u32, y);
                for c in 0..3 {
                    sums[c] += i64::from(input[c]) * weight;
                }
            }
            horizontal.put_pixel(x, y, Rgb(sums.map(|sum| pixel(sum, x_precision))));
        }
    }
    let mut result = RgbImage::new(width, height);
    for y in 0..height {
        let (first, weights) = coefficients(filter, source.height(), height, y)?;
        let weights = weights
            .into_iter()
            .map(|w| quantize(w, y_precision))
            .collect::<Vec<_>>();
        for x in 0..width {
            let mut sums = [1i64 << (y_precision - 1); 3];
            for (offset, &weight) in weights.iter().enumerate() {
                let input = horizontal.get_pixel(x, first + offset as u32);
                for c in 0..3 {
                    sums[c] += i64::from(input[c]) * weight;
                }
            }
            result.put_pixel(x, y, Rgb(sums.map(|sum| pixel(sum, y_precision))));
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixels(image: &RgbImage) -> Vec<[u8; 3]> {
        image.pixels().map(|p| p.0).collect()
    }

    #[test]
    fn lanczos_matches_pillow_13() {
        // Expected values from Pillow 13.0.0 `Image.resize(size, Image.LANCZOS)`.
        let ramp = RgbImage::from_fn(7, 1, |x, _| {
            Rgb([(x * 40) as u8, 255 - (x * 40) as u8, 128])
        });
        let down = resize(&ramp, 3, 1, PillowFilter::Lanczos).unwrap();
        assert_eq!(
            pixels(&down),
            [[26, 229, 128], [120, 135, 128], [214, 41, 128]]
        );
        assert_eq!(resize(&ramp, 7, 1, PillowFilter::Lanczos).unwrap(), ramp);

        let source = RgbImage::from_fn(5, 4, |x, y| {
            Rgb([
                ((x * 53 + y * 31) % 256) as u8,
                ((x * 17 + y * 91) % 256) as u8,
                ((x * x * 7 + y * 3) % 256) as u8,
            ])
        });
        let up = resize(&source, 8, 6, PillowFilter::Lanczos).unwrap();
        #[rustfmt::skip]
        let expected = [
            [0, 0, 0], [14, 0, 1], [55, 12, 8], [90, 24, 20], [119, 32, 35], [153, 44, 59], [189, 57, 96], [206, 63, 116],
            [10, 28, 1], [28, 33, 2], [69, 46, 9], [104, 58, 21], [129, 66, 36], [165, 78, 60], [223, 91, 97], [255, 97, 117],
            [33, 119, 4], [53, 125, 5], [94, 138, 12], [128, 150, 24], [160, 158, 39], [194, 170, 63], [212, 183, 100], [217, 189, 120],
            [52, 191, 5], [72, 197, 6], [113, 210, 13], [141, 222, 25], [196, 230, 40], [222, 242, 64], [114, 255, 101], [30, 255, 121],
            [78, 97, 8], [97, 103, 9], [138, 116, 16], [165, 128, 28], [227, 136, 43], [247, 148, 67], [103, 161, 104], [0, 167, 124],
            [91, 0, 9], [111, 4, 10], [152, 17, 17], [179, 29, 29], [237, 37, 44], [255, 49, 68], [137, 62, 105], [37, 68, 125],
        ];
        assert_eq!(pixels(&up), expected);
    }
}

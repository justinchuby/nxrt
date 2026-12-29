//! Regular global-grid feature transforms. The graph consumes channels in
//! field, frame, level order, followed by one future plane per forcing.
use anyhow::{Result, ensure};
use nxrt_metadata::schema::{FieldSource, GridField};
use std::f32::consts::TAU;

/// A scalar for a global forcing or a row at east longitudes [0, 360).
pub fn clock(source: FieldSource, seconds: i64, width: usize) -> Result<Vec<f32>> {
    let year = (seconds as f64 / 86400. / 365.24219).rem_euclid(1.) as f32 * TAU;
    let day = seconds.rem_euclid(86400) as f64 / 86400.;
    Ok(match source {
        FieldSource::YearSin => vec![year.sin()],
        FieldSource::YearCos => vec![year.cos()],
        FieldSource::LocalDaySin | FieldSource::LocalDayCos => (0..width)
            .map(|x| {
                let angle = (day + x as f64 / width as f64).rem_euclid(1.) as f32 * TAU;
                if source == FieldSource::LocalDaySin {
                    angle.sin()
                } else {
                    angle.cos()
                }
            })
            .collect(),
        _ => anyhow::bail!("clock requires a periodic field source"),
    })
}

/// Normalize one frame directly into the writable FP32 host tensor. A
/// longitude strip (or scalar) repeats without a broadcast temporary.
pub fn pack(field: &GridField, values: &[f32], dst: &mut [u8]) -> Result<()> {
    let n = field.scale.len();
    ensure!(
        n > 0
            && field.mean.len() == n
            && !values.is_empty()
            && values.len().is_multiple_of(n)
            && dst.len() >= size_of_val(values)
            && dst.len().is_multiple_of(size_of_val(values))
            && (n == 1 || dst.len() == size_of_val(values)),
        "invalid frame size for {}",
        field.name
    );
    let (frame, rest) = dst.split_at_mut(size_of_val(values));
    let plane = values.len() / n;
    for (level, (src, out)) in values
        .chunks_exact(plane)
        .zip(frame.chunks_exact_mut(plane * 4))
        .enumerate()
    {
        let mean = field.mean[level];
        let scale = field.scale[level];
        for (&value, bytes) in src.iter().zip(out.chunks_exact_mut(4)) {
            let x = if value.is_nan() {
                field.fill.unwrap_or(value)
            } else {
                value
            };
            bytes.copy_from_slice(&((x - mean) / scale).to_le_bytes());
        }
    }
    for row in rest.chunks_exact_mut(frame.len()) {
        row.copy_from_slice(frame);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clock_and_broadcast() -> Result<()> {
        let day = clock(FieldSource::LocalDaySin, -21600, 4)?;
        for (a, b) in day.iter().zip([-1., 0., 1., 0.]) {
            assert!((a - b).abs() < 1e-6);
        }
        let f = GridField {
            name: "x".into(),
            source: FieldSource::History,
            mean: vec![4.],
            scale: vec![2.],
            fill: Some(8.),
        };
        let mut dst = [0; 16];
        pack(&f, &[f32::NAN, 2.], &mut dst)?;
        assert_eq!(
            dst.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect::<Vec<_>>(),
            [2., -1., 2., -1.]
        );
        Ok(())
    }
}

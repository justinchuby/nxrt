use super::*;

/// Inclusive per-element tolerance for a requested storage conversion.
/// Measured against the submitted f32 value, independently for K and V.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KvErrorBound {
    absolute: f32,
    relative: f32,
}

// Construction excludes NaNs.
impl Eq for KvErrorBound {}

impl KvErrorBound {
    /// Accept only exactly representable finite values on conversion.
    pub const EXACT: Self = Self {
        absolute: 0.,
        relative: 0.,
    };

    /// Require |restored - input| <= absolute + relative * |input|.
    pub fn new(absolute: f32, relative: f32) -> Result<Self, KvError> {
        if !absolute.is_finite() || !relative.is_finite() || absolute < 0. || relative < 0. {
            return Err(KvError::InvalidQuantizationConfig(format!(
                "KV error bounds must be finite and nonnegative, got absolute {absolute} and relative {relative}"
            )));
        }
        Ok(Self { absolute, relative })
    }

    pub fn absolute(self) -> f32 {
        self.absolute
    }

    pub fn relative(self) -> f32 {
        self.relative
    }
}

impl KvQuantConfig {
    /// Check the complete layer before taking mutable page storage.
    /// Unmodified source plans skip all row scans.
    pub(crate) fn check_conversion(
        &self,
        layer: usize,
        geom: LayerTensorConfig,
        key: &[f32],
        value: &[f32],
    ) -> Result<(), KvError> {
        if !self.has_bounds() {
            return Ok(());
        }
        for (kind, data) in [(KvKind::Key, key), (KvKind::Value, value)] {
            let Some(bound) = self.error_bound(kind) else {
                continue;
            };
            let dtype = self.dtype(layer, kind);
            if dtype == KvDType::F32 {
                continue;
            }
            for (head, row) in data.chunks_exact(geom.width(kind)).enumerate() {
                if let Some(channel) = bound.first_violation(dtype, row) {
                    return Err(KvError::QuantizationBoundExceeded {
                        layer,
                        kind,
                        head,
                        channel,
                        dtype,
                        bound,
                    });
                }
            }
        }
        Ok(())
    }
}

impl KvErrorBound {
    fn first_violation(self, dtype: KvDType, row: &[f32]) -> Option<usize> {
        let scale = dtype.row_scale(row);
        row.iter().position(|&input| {
            if !input.is_finite() {
                return true;
            }
            let restored = match dtype {
                KvDType::F32 => input,
                KvDType::F16 => half::f16::from_f32(input).to_f32(),
                KvDType::BF16 => half::bf16::from_f32(input).to_f32(),
                KvDType::Int8 => f32::from(encode_int8(input, scale)) * scale,
                KvDType::Fp8E4M3FnUnit | KvDType::Fp8E4M3Fn | KvDType::Fp8E5M2 => {
                    let format = dtype.fp8_format().expect("FP8 codec");
                    decode_fp8(encode_fp8(input / scale, format), format) * scale
                }
            };
            // Compare in f64 so finite f32 values cannot overflow either
            // the subtraction or the relative allowance.
            let input = f64::from(input);
            !restored.is_finite()
                || (f64::from(restored) - input).abs()
                    > f64::from(self.absolute) + f64::from(self.relative) * input.abs()
        })
    }
}

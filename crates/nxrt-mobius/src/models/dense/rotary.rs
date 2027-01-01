use super::*;

#[derive(Clone)]
pub struct Rotary {
    pub(super) frequencies: TensorData,
    pub(super) factors: Option<Parameter>,
    pub(super) cos_sin_scale: f32,
    pub(super) scale: f32,
    pub(super) width: i64,
    pub(super) layout: RotaryLayout,
    pub(super) sections: Option<RotarySections>,
}

#[derive(Clone, Copy)]
pub(super) enum RotarySections {
    Contiguous([usize; 3]),
    Interleaved([usize; 3]),
}

pub(super) fn fits_interleaved_lanes(sections: [usize; 3], half: usize) -> bool {
    sections[1] <= half.saturating_add(1) / 3 && sections[2] <= half / 3
}

impl Rotary {
    /// Shared stride-three multimodal coordinates for non-cached attention.
    pub(crate) fn interleaved(width: usize, base: f64, sections: [usize; 3]) -> Result<Self> {
        let half = width / 2;
        if sections.into_iter().try_fold(0usize, usize::checked_add) != Some(half)
            || !fits_interleaved_lanes(sections, half)
        {
            return Err(invalid(
                "interleaved rotary sections",
                "expected frequency pairs fitting the temporal, height and width lanes",
            ));
        }
        let mut rotary = Self::new(width, base, 1., RotaryLayout::SplitHalves, None, 1.)?;
        rotary.sections = Some(RotarySections::Interleaved(sections));
        Ok(rotary)
    }
    pub fn new(
        width: usize,
        base: f64,
        scale: f32,
        layout: RotaryLayout,
        factors: Option<Parameter>,
        cos_sin_scale: f32,
    ) -> Result<Self> {
        Self::with_frequency_map(width, base, scale, layout, factors, cos_sin_scale, |_, f| f)
    }

    pub(crate) fn new_wavelength_ramp(
        width: usize,
        base: f64,
        scale: f32,
        layout: RotaryLayout,
        ramp: WavelengthRamp,
        cos_sin_scale: f32,
    ) -> Result<Self> {
        Self::with_frequency_map(width, base, scale, layout, None, cos_sin_scale, |_, f| {
            ramp.apply(f)
        })
    }

    /// Rotate the first fraction of split-half frequency pairs using the full
    /// head width for frequency progression; the remaining pairs do not rotate.
    pub fn new_proportional(width: usize, base: f64, factor: f32, fraction: f64) -> Result<Self> {
        if !fraction.is_finite()
            || !(0. ..=1.).contains(&fraction)
            || !factor.is_finite()
            || factor <= 0.
        {
            return Err(invalid(
                "proportional rotary geometry",
                format!(
                    "fraction {fraction} must be in [0, 1] and factor {factor} must be finite and positive"
                ),
            ));
        }
        let active = (width as f64 * fraction) as usize / 2;
        Self::with_frequency_map(
            width,
            base,
            1.,
            RotaryLayout::SplitHalves,
            None,
            1.,
            |i, freq| {
                if i < active {
                    freq / f64::from(factor)
                } else {
                    0.
                }
            },
        )
    }

    pub(super) fn with_frequency_map(
        width: usize,
        base: f64,
        scale: f32,
        layout: RotaryLayout,
        factors: Option<Parameter>,
        cos_sin_scale: f32,
        map: impl Fn(usize, f64) -> f64,
    ) -> Result<Self> {
        if !(width > 0
            && width.is_multiple_of(2)
            && i64::try_from(width).is_ok()
            && base.is_finite()
            && base > 0.
            && scale.is_finite()
            && scale > 0.
            && cos_sin_scale.is_finite()
            && cos_sin_scale > 0.)
        {
            return Err(invalid(
                "rotary geometry",
                format!(
                    "width {width}, base {base:?}, frequency scale {scale:?}, cos/sin amplitude {cos_sin_scale:?}: require a positive even int64 width and finite positive base/scale/amplitude"
                ),
            ));
        }
        if let Some(p) = &factors {
            p.validate_geometry()?;
            require(
                "rotary factors",
                p.binding().logical_shape == [width / 2],
                "original rotary factor count must match the consuming prefix",
            )?;
        }
        let mut frequencies = Vec::new();
        frequencies
            .try_reserve_exact((width / 2).checked_mul(4).ok_or_else(|| {
                invalid(
                    "rotary constants",
                    "frequency byte extent overflows the platform",
                )
            })?)
            .map_err(|e| {
                invalid(
                    "rotary constants",
                    format!("allocate bounded numeric scratch: {e}"),
                )
            })?;
        frequencies.extend(
            (0..width / 2).flat_map(|f| {
                (map(f, base.powf(-2. * f as f64 / width as f64)) as f32).to_le_bytes()
            }),
        );
        Ok(Self {
            frequencies: TensorData::from_raw(DataType::Float32, vec![width / 2], frequencies),
            factors,
            cos_sin_scale,
            scale,
            width: width as i64,
            layout,
            sections: None,
        })
    }
    pub(crate) fn new_yarn(
        width: usize,
        base: f64,
        factor: f32,
        yarn: (usize, f32, f32, f32),
        layout: RotaryLayout,
    ) -> Result<Self> {
        Self::new_yarn_with_range(
            width,
            base,
            factor,
            yarn,
            layout,
            YarnCorrectionRange::FrequencyBands,
        )
    }

    pub(super) fn new_yarn_with_range(
        width: usize,
        base: f64,
        factor: f32,
        yarn: (usize, f32, f32, f32),
        layout: RotaryLayout,
        correction_range: YarnCorrectionRange,
    ) -> Result<Self> {
        let (orig_ctx, beta_fast, beta_slow, cos_sin_scale) = yarn;
        if !(width > 0
            && width.is_multiple_of(2)
            && i64::try_from(width).is_ok()
            && base.is_finite()
            && base > 1.
            && factor.is_finite()
            && factor > 0.
            && orig_ctx > 0
            && beta_fast.is_finite()
            && beta_slow.is_finite()
            && cos_sin_scale.is_finite()
            && cos_sin_scale > 0.)
        {
            return Err(invalid(
                "rotary yarn geometry",
                format!(
                    "width {width}, base {base:?}, factor {factor:?}, orig_ctx {orig_ctx}, beta_fast {beta_fast:?}, beta_slow {beta_slow:?}, cos_sin_scale {cos_sin_scale:?}"
                ),
            ));
        }
        let half = width / 2;
        let corr_dim = |n_rot: f64| -> f64 {
            (width as f64) * ((orig_ctx as f64) / (n_rot * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corr_dim(f64::from(beta_fast)).floor().max(0.0);
        let upper = match correction_range {
            YarnCorrectionRange::FrequencyBands => half - 1,
            YarnCorrectionRange::RotaryFeatures => width - 1,
        };
        let high = corr_dim(f64::from(beta_slow)).ceil().min(upper as f64);
        let denom = if (high - low).abs() < 0.001 {
            0.001
        } else {
            high - low
        };
        let mut frequencies = Vec::with_capacity(half * 4);
        let factor_f64 = f64::from(factor);
        for i in 0..half {
            let freq_base = base.powf(-2.0 * (i as f64) / (width as f64));
            let ramp = (((i as f64) - low) / denom).clamp(0.0, 1.0);
            let freq = (freq_base / factor_f64) * ramp + freq_base * (1.0 - ramp);
            frequencies.extend_from_slice(&(freq as f32).to_le_bytes());
        }
        Ok(Self {
            frequencies: TensorData::from_raw(DataType::Float32, vec![half], frequencies),
            factors: None,
            cos_sin_scale,
            // Factor is already baked into the per-dimension YaRN frequencies.
            scale: 1.0,
            width: width as i64,
            layout,
            sections: None,
        })
    }
    /// Rotate a query and key with the same positions and frequency policy.
    /// Each operand supplies its own head count. Positions are explicit graph
    /// values, independent of cache length and state ownership.
    pub fn rotate_pair(
        &self,
        op: &mut OpBuilder<'_>,
        positions: &Value,
        (query, query_heads): (&Value, usize),
        (key, key_heads): (&Value, usize),
    ) -> Result<(Value, Value)> {
        for heads in [query_heads, key_heads] {
            if heads == 0 || i64::try_from(heads).is_err() {
                return Err(invalid(
                    "rotary head count",
                    format!("received {heads}, supply a positive Int64 count for each operand"),
                ));
            }
        }
        let (cos, sin) = self.phases(op, positions)?;
        Ok((
            self.rotate(op, query, &cos, &sin, query_heads)?,
            self.rotate(op, key, &cos, &sin, key_heads)?,
        ))
    }

    pub(crate) fn phases(
        &self,
        op: &mut OpBuilder<'_>,
        positions: &Value,
    ) -> Result<(Value, Value)> {
        let mut key = Vec::with_capacity(64 + self.frequencies.data.len());
        key.extend_from_slice(b"rotary_phases\0");
        key.extend_from_slice(&self.scale.to_bits().to_le_bytes());
        key.extend_from_slice(&self.cos_sin_scale.to_bits().to_le_bytes());
        key.extend_from_slice(&(self.frequencies.data.len() as u64).to_le_bytes());
        key.extend_from_slice(&self.frequencies.data);
        if let Some(factors) = &self.factors {
            let b = factors.binding();
            key.push(1);
            key.extend_from_slice(&(b.name.len() as u64).to_le_bytes());
            key.extend_from_slice(b.name.as_bytes());
            key.extend_from_slice(&(b.storage_dtype as u32).to_le_bytes());
            key.extend_from_slice(&(b.storage_shape.len() as u64).to_le_bytes());
            for &dim in &b.storage_shape {
                key.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            key.extend_from_slice(&(b.logical_shape.len() as u64).to_le_bytes());
            for &dim in &b.logical_shape {
                key.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            match &b.packed_format {
                Some(fmt) => {
                    key.push(1);
                    key.extend_from_slice(&(fmt.len() as u64).to_le_bytes());
                    key.extend_from_slice(fmt.as_bytes());
                }
                None => key.push(0),
            }
        } else {
            key.push(0);
        }
        if let Some(sections) = self.sections {
            let (tag, sections) = match sections {
                RotarySections::Contiguous(sections) => (1, sections),
                RotarySections::Interleaved(sections) => (2, sections),
            };
            key.push(tag);
            for section in sections {
                key.extend_from_slice(&section.to_le_bytes());
            }
        }

        op.memo_pair(positions, key, |op| {
            // Different frequency tables may share the same position column.
            let mut position_key = b"rotary_positions".to_vec();
            position_key.extend_from_slice(&self.scale.to_bits().to_le_bytes());
            let interleaved = matches!(self.sections, Some(RotarySections::Interleaved(_)));
            position_key.push(u8::from(interleaved));
            let (scaled, column) = op.memo_pair(positions, position_key, |op| {
                let positions = op.float_positions(positions)?;
                let scaled = if self.scale == 1.0 {
                    positions
                } else {
                    op.onnx(
                        "Div",
                        &[Input::Value(&positions), Input::F32(self.scale)],
                        &[],
                    )?
                };
                let column = if interleaved {
                    scaled.clone()
                } else {
                    op.onnx("Unsqueeze", &[(&scaled).into(), Input::Ints(&[-1])], &[])?
                };
                Ok((scaled, column))
            })?;
            let frequencies = |op: &mut OpBuilder<'_>| {
                let base = op.constant(&self.frequencies)?;
                match &self.factors {
                    Some(factors) => {
                        let factors = nn::read_parameter(op, factors, DataType::Float32)?;
                        // Different position blocks can use the same scaled frequencies.
                        let mut key = b"rotary.factored_frequencies".to_vec();
                        key.extend_from_slice(&self.frequencies.data);
                        op.memo_value(&factors, key, |op| op.div(&base, &factors))
                    }
                    None => Ok(base),
                }
            };
            let angles = if let Some(RotarySections::Interleaved([_, h, w])) = self.sections {
                let axes = (0..self.width as usize / 2)
                    .map(|lane| match lane % 3 {
                        1 if lane / 3 < h => 1,
                        2 if lane / 3 < w => 2,
                        _ => 0,
                    })
                    .collect::<Vec<i64>>();
                let by_lane = op.onnx(
                    "Gather",
                    &[(&scaled).into(), Input::Ints(&axes)],
                    &[("axis", Attribute::Int(0))],
                )?;
                let by_lane = op.transpose(&by_lane, &[1, 2, 0])?;
                let frequencies = frequencies(op)?;
                op.mul(&by_lane, &frequencies)?
            } else {
                if let Some(RotarySections::Contiguous(sections)) = self.sections {
                    let factored = self.factors.as_ref().map(|_| frequencies(op)).transpose()?;
                    let mut start = 0;
                    let mut bands = Vec::new();
                    for (axis, pairs) in sections.into_iter().enumerate() {
                        if pairs == 0 {
                            continue;
                        }
                        let position = op.onnx(
                            "Gather",
                            &[(&column).into(), Input::I64(axis as i64)],
                            &[("axis", Attribute::Int(0))],
                        )?;
                        let end = start + pairs;
                        let frequency = if let Some(factored) = &factored {
                            op.onnx(
                                "Slice",
                                &[
                                    factored.into(),
                                    Input::Ints(&[start as i64]),
                                    Input::Ints(&[end as i64]),
                                ],
                                &[],
                            )?
                        } else {
                            // The bands are known at graph construction, so their geometry
                            // need not be recovered from Device Slice operands at runtime.
                            let data = &self.frequencies.data
                                [start * size_of::<f32>()..end * size_of::<f32>()];
                            op.constant(&TensorData::from_raw(
                                DataType::Float32,
                                vec![pairs],
                                data.to_vec(),
                            ))?
                        };
                        bands.push(op.mul(&position, &frequency)?);
                        start = end;
                    }
                    let inputs = bands.iter().map(Input::Value).collect::<Vec<_>>();
                    op.onnx("Concat", &inputs, &[("axis", Attribute::Int(-1))])?
                } else {
                    let frequencies = frequencies(op)?;
                    op.mul(&column, &frequencies)?
                }
            };
            let mut cos = op.unary("Cos", &angles)?;
            let mut sin = op.unary("Sin", &angles)?;
            if self.cos_sin_scale != 1. {
                cos = op.onnx(
                    "Mul",
                    &[Input::Value(&cos), Input::F32(self.cos_sin_scale)],
                    &[],
                )?;
                sin = op.onnx(
                    "Mul",
                    &[Input::Value(&sin), Input::F32(self.cos_sin_scale)],
                    &[],
                )?;
            }
            Ok((cos, sin))
        })
    }
    pub(crate) fn rotate(
        &self,
        op: &mut OpBuilder<'_>,
        value: &Value,
        cos: &Value,
        sin: &Value,
        heads: usize,
    ) -> Result<Value> {
        Self::apply_phases(op, value, cos, sin, heads, self.width, self.layout)
    }

    pub(crate) fn apply_phases(
        op: &mut OpBuilder<'_>,
        value: &Value,
        cos: &Value,
        sin: &Value,
        heads: usize,
        width: i64,
        layout: RotaryLayout,
    ) -> Result<Value> {
        op.onnx(
            "RotaryEmbedding",
            &[Input::Value(value), Input::Value(cos), Input::Value(sin)],
            &[
                ("num_heads", Attribute::Int(heads as i64)),
                ("rotary_embedding_dim", Attribute::Int(width)),
                ("interleaved", Attribute::Int(layout.interleaved())),
            ],
        )
    }
}

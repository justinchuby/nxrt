//! Raster patches with class or caption conditioning.
use super::{TimeFeatures, invalid, policy::concatenate_dims, unsqueeze};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    models::spatial_prompt_encoder::PromptAttention,
    nn::{Activation, LayerNorm, Linear, Mlp, read_parameter, split_last},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};
const F: DataType = DataType::Float32;
pub(super) fn modulate<const N: usize>(
    op: &mut OpBuilder<'_>,
    linear: &Linear,
    conditioning: &Value,
    width: usize,
) -> Result<[Value; N]> {
    let y = linear.forward(op, conditioning.clone())?;
    let y = unsqueeze(op, &y, &[1])?;
    split_last(op, &y, &[width; N])?
        .try_into()
        .map_err(|_| invalid("unexpected modulation width"))
}

/// Select only the modulation slots the readout consumes. Keep the packed
/// source projection intact and validate its full width before slicing.
pub(super) fn selected_modulation<const N: usize>(
    op: &mut OpBuilder<'_>,
    linear: &Linear,
    conditioning: &Value,
    width: usize,
    total: usize,
    slots: [usize; N],
) -> Result<[Value; N]> {
    if width == 0
        || width.checked_mul(total) != Some(linear.output_width())
        || slots.iter().any(|&s| s >= total)
        || i64::try_from(linear.output_width()).is_err()
    {
        return Err(invalid("invalid packed modulation width or slot"));
    }
    let y = linear.forward(op, conditioning.clone())?;
    let y = unsqueeze(op, &y, &[1])?;
    slots
        .into_iter()
        .map(|s| super::flow::slice_axis(op, &y, (s * width) as i64, ((s + 1) * width) as i64, -1))
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| invalid("unexpected modulation count"))
}

pub(super) fn affine(
    op: &mut OpBuilder<'_>,
    x: &Value,
    shift: &Value,
    scale: &Value,
    epsilon: f32,
) -> Result<Value> {
    let x = LayerNorm::without_affine(epsilon, F)?.forward(op, x.clone())?;
    shifted_scale(op, &x, shift, scale)
}
pub(super) fn shifted_scale(
    op: &mut OpBuilder<'_>,
    x: &Value,
    shift: &Value,
    scale: &Value,
) -> Result<Value> {
    let factor = op.memo_value(scale, b"patch.scale_plus_one".to_vec(), |op| {
        op.onnx("Add", &[scale.into(), Input::F32(1.)], &[])
    })?;
    let y = op.mul(x, &factor)?;
    op.add(&y, shift)
}

pub(super) fn residual(op: &mut OpBuilder<'_>, x: &Value, gate: &Value, y: Value) -> Result<Value> {
    let delta = op.mul(gate, &y)?;
    op.add(x, &delta)
}

pub mod joint;
pub mod joy;
pub mod linear;
pub mod packed;
mod rotary;
pub mod video;
pub mod world;
use rotary::VolumeRotation;

#[derive(Clone)]
pub enum PatchPositions {
    None,
    /// Positions are applied to attention after patch projection.
    Rotary,
    /// A square position bank, cropped about the center of the raster.
    Cropped {
        side: usize,
        bank: Parameter,
        origin: [usize; 2],
    },
    Spatial {
        /// Training grid side in patches, independent of the requested raster.
        base_size: usize,
        interpolation: f32,
    },
    /// All frames share one attention sequence. Axes are time, height, width.
    Volume {
        frames: usize,
        scales: [f32; 3],
    },
}

/// Project non-overlapping NCHW patches in raster order.
pub struct PatchGrid {
    pub batch: usize,
    pub channels: usize,
    pub extent: [usize; 2],
    pub patch: usize,
    pub width: usize,
    pub positions: PatchPositions,
    pub kernel: Parameter,
    pub bias: Parameter,
}

fn temporal_bank(op: &mut OpBuilder<'_>, frames: usize, width: usize) -> Result<Value> {
    let bytes = frames
        .checked_mul(width)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| invalid("temporal position size overflow"))?;
    op.check_inline_budget(bytes)?;
    op.constant(&TensorData::from_raw(
        F,
        vec![1, 1, frames, width],
        position_bank(frames, width, 1.),
    ))
}

fn position_bank(count: usize, width: usize, scale: f32) -> Vec<u8> {
    position_bank_at(count, width, |i| i as f32 / scale)
}

fn position_bank_at(count: usize, width: usize, position: impl Fn(usize) -> f32) -> Vec<u8> {
    let stride = width * 4;
    let mut bank = vec![0u8; count * stride];
    for i in 0..width / 2 {
        let freq = 10000f64.powf(-(i as f64) / (width / 2) as f64);
        for (coordinate, row) in bank.chunks_exact_mut(stride).enumerate() {
            let x = position(coordinate);
            let (sin, cos) = (f64::from(x) * freq).sin_cos();
            for (j, v) in [(i, sin), (i + width / 2, cos)] {
                row[4 * j..4 * j + 4].copy_from_slice(&(v as f32).to_le_bytes());
            }
        }
    }
    bank
}

fn spatial_positions(
    [rows, columns]: [usize; 2],
    d: usize,
    base_size: usize,
    interpolation: f32,
    bytes: usize,
) -> Vec<u8> {
    // Project each axis onto the training grid before interpolation.
    // Equal extents share a bank. Width precedes height in each patch.
    let stride = d / 2 * 4;
    let axis = |length: usize| {
        let ratio = length as f32 / base_size as f32;
        position_bank_at(length, d / 2, |i| i as f32 / ratio / interpolation)
    };
    let vertical = axis(rows);
    let horizontal = (columns != rows).then(|| axis(columns));
    let horizontal = horizontal.as_ref().unwrap_or(&vertical);
    let mut data = Vec::with_capacity(bytes);
    for y in vertical.chunks_exact(stride) {
        for x in horizontal.chunks_exact(stride) {
            data.extend_from_slice(x);
            data.extend_from_slice(y);
        }
    }
    data
}

#[test]
fn rectangular_positions_use_training_coordinates_in_raster_order() {
    // Six training patches per axis, interpolation scale two.
    let data = spatial_positions([2, 3], 4, 6, 2., 2 * 3 * 4 * 4);
    assert_eq!(data.len(), 96);
    for (i, row) in data.chunks_exact(16).enumerate() {
        let x = (i % 3) as f32;
        let y = (i / 3) as f32 * 1.5;
        for (v, expected) in row
            .chunks_exact(4)
            .zip([x.sin(), x.cos(), y.sin(), y.cos()])
        {
            assert!((f32::from_le_bytes(v.try_into().unwrap()) - expected).abs() < 1e-6);
        }
    }
}

/// Centering conventions differ when a crop and its bank have opposite parity.
#[derive(Clone, Copy)]
pub enum CropAlignment {
    /// Divide the spare space equally, rounding the origin down.
    Margin,
    /// Align the central patch of each axis to the central bank cell.
    Cell,
}

impl PatchGrid {
    /// Crop learned positions once per request in their original storage type.
    /// The workflow checks the patch alignment and bank bounds before this stage.
    pub fn cropped_positions(&self, limits: Limits, alignment: CropAlignment) -> Result<Graph> {
        let PatchPositions::Cropped { side, bank, .. } = &self.positions else {
            return Err(invalid("expected a learned position bank"));
        };
        let side = i64::try_from(*side).map_err(|_| invalid("position bank overflow"))?;
        let d = self.width as i64;
        let mut g = GraphBuilder::new(limits);
        let dims = vec![
            g.symbol("batch")?,
            self.channels.into(),
            g.symbol("height")?,
            g.symbol("width")?,
        ];
        let latent = g.input("latent", F, dims)?;
        let op = &mut g.ops();
        let shape = op.shape(&latent)?;
        let grid = self.patch_shape(op, &shape)?;
        let start = match alignment {
            CropAlignment::Margin => {
                let margin = op.onnx("Sub", &[Input::I64(side), (&grid).into()], &[])?;
                op.onnx("Div", &[(&margin).into(), Input::I64(2)], &[])?
            }
            CropAlignment::Cell => {
                let half = op.onnx("Div", &[(&grid).into(), Input::I64(2)], &[])?;
                op.onnx("Sub", &[Input::I64(side / 2), (&half).into()], &[])?
            }
        };
        let end = op.add(&start, &grid)?;
        let positions = Self::crop(op, bank, side, d, (&start).into(), (&end).into())?;
        g.output("positions", &positions)?;
        g.finish()
    }

    fn crop(
        op: &mut OpBuilder<'_>,
        bank: &Parameter,
        side: i64,
        d: i64,
        start: Input<'_>,
        end: Input<'_>,
    ) -> Result<Value> {
        let pos = read_parameter(op, bank, bank.binding().storage_dtype)?;
        let mut key = b"patch.position_grid".to_vec();
        key.extend_from_slice(&side.to_le_bytes());
        key.extend_from_slice(&d.to_le_bytes());
        let pos = op.memo_value(&pos, key, |op| op.reshape_to(&pos, &[1, side, side, d]))?;
        let pos = op.onnx(
            "Slice",
            &[(&pos).into(), start, end, Input::Ints(&[1, 2])],
            &[],
        )?;
        let pos = op.reshape_to(&pos, &[1, -1, d])?;
        op.cast(&pos, F)
    }

    pub(super) fn embed_positions(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        positions: Option<Value>,
    ) -> Result<(Value, Option<Value>)> {
        Ok(if let Some(pos) = positions {
            let shape = op.shape(&x)?;
            let projection = self.projection(op)?;
            let y = self.project_rows(op, &projection, x, -1)?;
            (op.add(&y, &pos)?, Some(shape))
        } else {
            (self.embed(op, x)?, None)
        })
    }

    // Build separable sine/cosine banks once per request, after the schedule
    // validates pixel and patch bounds. Only the shape of the noise is used.
    fn position_graph(&self, limits: Limits, frames: Option<usize>) -> Result<Graph> {
        let PatchPositions::Spatial {
            base_size,
            interpolation,
        } = self.positions
        else {
            return Err(invalid("expected spatial positions"));
        };
        let mut g = GraphBuilder::new(limits);
        let mut dims = vec![
            g.symbol("batch")?,
            self.channels.into(),
            g.symbol("height")?,
            g.symbol("width")?,
        ];
        if frames.is_some() {
            dims.insert(2, g.symbol("frames")?);
        }
        let x = g.input("latent", F, dims)?;
        let mut op = g.ops();
        let width = self.width / 4;
        op.check_inline_budget(width * 4)?;
        let data = (0..width)
            .flat_map(|i| (10000f64.powf(-(i as f64) / width as f64) as f32).to_le_bytes())
            .collect();
        let freq = op.constant(&TensorData::from_raw(F, vec![width], data))?;
        let shape = op.shape(&x)?;
        let grid = self.patch_shape(&mut op, &shape)?;
        let target = concatenate_dims(
            &mut op,
            &[(&grid).into(), Input::Ints(&[(self.width / 2) as i64])],
        )?;
        let mut axis = |index: i64| -> Result<Value> {
            let length = op.onnx("Gather", &[(&grid).into(), Input::I64(index)], &[])?;
            let coord = op.onnx(
                "Range",
                &[Input::I64(0), (&length).into(), Input::I64(1)],
                &[],
            )?;
            let coord = op.cast(&coord, F)?;
            let size = op.cast(&length, F)?;
            let ratio = op.onnx("Div", &[(&size).into(), Input::F32(base_size as f32)], &[])?;
            let pos = op.div(&coord, &ratio)?;
            let pos = op.onnx("Div", &[(&pos).into(), Input::F32(interpolation)], &[])?;
            let pos = unsqueeze(&mut op, &pos, &[1])?;
            let phase = op.mul(&pos, &freq)?;
            let sin = op.unary("Sin", &phase)?;
            let cos = op.unary("Cos", &phase)?;
            let bank = op.onnx(
                "Concat",
                &[(&sin).into(), (&cos).into()],
                &[("axis", Attribute::Int(1))],
            )?;
            let bank = unsqueeze(&mut op, &bank, &[1 - index])?;
            op.onnx("Expand", &[(&bank).into(), (&target).into()], &[])
        };
        let x = axis(1)?;
        let y = axis(0)?;
        let xy = op.onnx(
            "Concat",
            &[(&x).into(), (&y).into()],
            &[("axis", Attribute::Int(2))],
        )?;
        let pos = op.reshape_to(&xy, &[1, -1, self.width as i64])?;
        if let Some(capacity) = frames {
            // The sinusoidal bank uses absolute frame indices. A single frame
            // bypasses the temporal offset in the reference transformer.
            let bank = temporal_bank(&mut op, capacity, self.width)?;
            let count = op.onnx("Gather", &[(&shape).into(), Input::Ints(&[2])], &[])?;
            let prefix = op.onnx(
                "Slice",
                &[
                    (&bank).into(),
                    Input::Ints(&[0]),
                    (&count).into(),
                    Input::Ints(&[2]),
                ],
                &[],
            )?;
            let multiple = op.onnx("Greater", &[(&count).into(), Input::I64(1)], &[])?;
            let positions = op.onnx(
                "Where",
                &[(&multiple).into(), (&prefix).into(), Input::F32(0.)],
                &[],
            )?;
            g.output("temporal_positions", &positions)?;
        }
        g.output("positions", &pos)?;
        g.finish()
    }

    fn patch_shape(&self, op: &mut OpBuilder<'_>, shape: &Value) -> Result<Value> {
        let hw = op.onnx(
            "Slice",
            &[shape.into(), Input::Ints(&[-2]), Input::Ints(&[i64::MAX])],
            &[],
        )?;
        op.onnx("Div", &[(&hw).into(), Input::I64(self.patch as i64)], &[])
    }

    pub(super) fn restore_spatial(
        &self,
        op: &mut OpBuilder<'_>,
        rows: Value,
        shape: &Value,
    ) -> Result<Value> {
        let grid = self.patch_shape(op, shape)?;
        let p = self.patch as i64;
        let target = concatenate_dims(
            op,
            &[
                Input::Ints(&[0]),
                (&grid).into(),
                Input::Ints(&[p, p, self.channels as i64]),
            ],
        )?;
        let y = op.reshape(&rows, &target)?;
        let y = op.transpose(&y, &[0, 5, 1, 3, 2, 4])?;
        op.reshape(&y, shape)
    }

    pub(super) fn embed(&self, op: &mut OpBuilder<'_>, sample: Value) -> Result<Value> {
        let [rows, columns] = self.extent.map(|n| n / self.patch);
        let projection = self.projection(op)?;
        let y = self.project_grid(op, &projection, sample, rows * columns)?;
        let count = rows * columns;
        let d = self.width;
        if let PatchPositions::Cropped { side, bank, origin } = &self.positions {
            let side = *side;
            let [top, left] = *origin;
            if rows > side
                || columns > side
                || top > side - rows
                || left > side - columns
                || side > i64::MAX as usize
            {
                return Err(invalid("patch grid exceeds the position table"));
            }

            let pos = Self::crop(
                op,
                bank,
                side as i64,
                d as i64,
                Input::Ints(&[top as i64, left as i64]),
                Input::Ints(&[(top + rows) as i64, (left + columns) as i64]),
            )?;
            return op.add(&y, &pos);
        }
        let PatchPositions::Spatial {
            base_size,
            interpolation,
        } = self.positions
        else {
            return Ok(y);
        };
        let bytes = count
            .checked_mul(d)
            .and_then(|n| n.checked_mul(4))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| invalid("patch position cache overflow"))?;
        op.check_inline_budget(bytes)?;
        let data = spatial_positions([rows, columns], d, base_size, interpolation, bytes);
        let pos = op.constant(&TensorData::from_raw(F, vec![1, count, d], data))?;
        op.add(&y, &pos)
    }
    pub(super) fn projection(&self, op: &mut OpBuilder<'_>) -> Result<[Value; 2]> {
        self.patch_projection(op, false)
    }
    pub(super) fn patch_projection(
        &self,
        op: &mut OpBuilder<'_>,
        channels_last: bool,
    ) -> Result<[Value; 2]> {
        let d = self.width;
        let kernel = read_parameter(op, &self.kernel, F)?;
        // A flattened [out, channel * patch_h * patch_w] projection
        // already has OIHW order. Reshape the weight instead of transposing
        // and materializing every input patch.
        let kernel = if self.kernel.binding().logical_shape.len() == 2 {
            let p = self.patch as i64;
            if channels_last {
                let hwc = op.reshape_to(&kernel, &[d as i64, p, p, self.channels as i64])?;
                op.transpose(&hwc, &[0, 3, 1, 2])?
            } else {
                op.reshape_to(&kernel, &[d as i64, self.channels as i64, p, p])?
            }
        } else {
            kernel
        };
        let bias = read_parameter(op, &self.bias, F)?;
        Ok([kernel, bias])
    }
    pub(super) fn project_grid(
        &self,
        op: &mut OpBuilder<'_>,
        projection: &[Value; 2],
        sample: Value,
        count: usize,
    ) -> Result<Value> {
        self.project_rows(op, projection, sample, count as i64)
    }
    fn project_rows(
        &self,
        op: &mut OpBuilder<'_>,
        [kernel, bias]: &[Value; 2],
        sample: Value,
        count: i64,
    ) -> Result<Value> {
        let d = self.width;
        let y = op.onnx(
            "Conv",
            &[(&sample).into(), kernel.into(), bias.into()],
            &[("strides", Attribute::Ints(vec![self.patch as i64; 2]))],
        )?;
        let y = op.reshape_to(&y, &[0, d as i64, count])?;
        let y = op.transpose(&y, &[0, 2, 1])?;
        Ok(y)
    }

    pub(super) fn restore(
        &self,
        op: &mut OpBuilder<'_>,
        rows: Value,
        channels: usize,
    ) -> Result<Value> {
        restore_patches(op, rows, channels, self.extent, self.patch)
    }
}
pub(super) fn restore_patches(
    op: &mut OpBuilder<'_>,
    rows: Value,
    channels: usize,
    extent: [usize; 2],
    patch: usize,
) -> Result<Value> {
    let [h, w] = extent.map(|n| n as i64);
    let p = patch as i64;

    let c = channels as i64;
    let y = op.reshape_to(&rows, &[0, h / p, w / p, p, p, c])?;
    let y = op.transpose(&y, &[0, 5, 1, 3, 2, 4])?;
    op.reshape_to(&y, &[0, c, h, w])
}

pub struct PatchBlock {
    pub attention: PromptAttention,
    pub mlp: Mlp,
}
pub struct LabelBlock {
    pub time: Mlp,
    pub classes: Parameter,
    pub modulation: Linear,
}
pub struct CaptionBlock {
    pub table: Parameter,
    pub attention: PromptAttention,
}
pub struct TemporalBlocks {
    pub frames: usize,
    pub layers: Vec<(PatchBlock, Parameter)>,
}

pub enum PatchConditioning {
    Labels {
        layers: Vec<LabelBlock>,
        output: Linear,
    },
    Caption {
        tokens: usize,
        masked: bool,
        channels: usize,
        projection: Mlp,
        time: Box<Mlp>,
        modulation: Linear,
        layers: Vec<CaptionBlock>,
        temporal: Option<TemporalBlocks>,
        output: Parameter,
    },
}
pub struct PatchTransformer {
    pub grid: PatchGrid,
    pub heads: usize,
    pub epsilon: f32,
    pub blocks: Vec<PatchBlock>,
    pub conditioning: PatchConditioning,
    pub output: Linear,
}

pub(super) fn table<const N: usize>(
    op: &mut OpBuilder<'_>,
    param: &Parameter,
    rows: &Value,
    d: usize,
    video: bool,
) -> Result<[Value; N]> {
    let dtype = op.type_info(rows)?.map_or(F, |info| info.dtype);
    let p = read_parameter(op, param, dtype)?;
    let y = op.add(rows, &p)?;
    let width = (N * d) as i64;
    let y = if video {
        op.reshape_to(&y, &[0, 1, 1, width])?
    } else {
        // A leading patch axis carries independent timesteps for conditioned clips.
        op.reshape_to(&y, &[0, -1, width])?
    };
    split_last(op, &y, &[d; N])?
        .try_into()
        .map_err(|_| invalid("invalid modulation table"))
}

impl PatchTransformer {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        self.build_output(limits, false, false)
    }

    /// For fixed-variance samplers, expose only the prediction channels.
    /// A doubled projection interleaves prediction and variance per pixel.
    pub fn build_noise_prediction(&self, limits: Limits) -> Result<Graph> {
        self.build_output(limits, true, false)
    }

    /// A variable-resolution image predictor and its once-per-request positions.
    pub fn build_spatial_prediction(&self, limits: Limits) -> Result<(Graph, Graph)> {
        let graph = self.build_output(limits, true, true)?;
        let frames = match &self.conditioning {
            PatchConditioning::Caption { temporal, .. } => temporal.as_ref().map(|v| v.frames),
            _ => None,
        };
        Ok((graph, self.grid.position_graph(limits, frames)?))
    }

    fn build_output(&self, limits: Limits, noise_only: bool, spatial: bool) -> Result<Graph> {
        let grid = &self.grid;
        let d = grid.width;
        let b = grid.batch;
        let n = self.blocks.len();
        let bad = || invalid("invalid patch geometry or conditioning layer count");
        let [h, w] = grid.extent;
        if [b, d, h, w, grid.patch, grid.channels, self.heads, n].contains(&0)
            || !d.is_multiple_of(self.heads)
            || !h.is_multiple_of(grid.patch)
            || !w.is_multiple_of(grid.patch)
        {
            return Err(bad());
        }
        let area = grid.patch.checked_mul(grid.patch).ok_or_else(bad)?;
        let channels = self.output.output_width() / area;
        if channels == 0
            || !self.output.output_width().is_multiple_of(area)
            || self.output.input_width() != d
        {
            return Err(bad());
        }
        let check = |dims: &[usize]| {
            dims.iter()
                .try_fold(4usize, |n, &d| n.checked_mul(d))
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or_else(bad)
        };
        let temporal = match &self.conditioning {
            PatchConditioning::Caption { temporal, .. } => temporal.as_ref(),
            _ => None,
        };
        let (frames, rotation) = match grid.positions {
            PatchPositions::Spatial {
                base_size,
                interpolation,
            } if base_size > 0
                && d.is_multiple_of(4)
                && interpolation.is_finite()
                && interpolation > 0. =>
            {
                (temporal.map_or(1, |v| v.frames), None)
            }
            PatchPositions::Volume { frames, scales }
                if temporal.is_none()
                    && matches!(self.conditioning, PatchConditioning::Caption { .. }) =>
            {
                (frames, Some(scales))
            }
            _ => return Err(bad()),
        };
        let video = rotation.is_some() || temporal.is_some();
        if frames == 0 || temporal.is_some_and(|v| v.layers.len() != n) {
            return Err(bad());
        }
        check(&[b, frames, h, w, grid.channels.max(channels)])?;
        let [rows, columns] = grid.extent.map(|n| n / grid.patch);
        check(&[b, frames, rows, columns, d, 6])?;
        let patches = if spatial { -1 } else { (rows * columns) as i64 };
        if let PatchConditioning::Caption {
            tokens, channels, ..
        } = &self.conditioning
        {
            check(&[b, *tokens, (*channels).max(d)])?;
        }
        let mut g = GraphBuilder::new(limits);
        let batch = if spatial {
            g.symbol("batch")?
        } else {
            b.into()
        };
        let mut shape = vec![batch, grid.channels.into(), h.into(), w.into()];
        let positions = if spatial {
            if rotation.is_some() {
                return Err(bad());
            }
            shape[2] = g.symbol("height")?;
            shape[3] = g.symbol("width")?;
            let patches = g.symbol("patches")?;
            Some(g.input("positions", F, vec![1usize.into(), patches, d.into()])?)
        } else {
            None
        };
        let temporal_positions = if video && spatial {
            let t = g.symbol("frames")?;
            shape.insert(2, t);
            Some(g.input(
                "temporal_positions",
                F,
                vec![1usize.into(), 1usize.into(), t, d.into()],
            )?)
        } else {
            if video {
                shape.insert(2, frames.into());
            }
            None
        };
        let x = g.input("sample", F, shape)?;
        let t = g.input("timestep", F, vec![batch])?;
        let caption_tokens = if spatial {
            Some(g.symbol("caption_tokens")?)
        } else {
            None
        };
        let (input, frequency_shift) = match &self.conditioning {
            PatchConditioning::Labels { layers, .. } if layers.len() == n => {
                (g.input("class_labels", DataType::Int64, vec![batch])?, 1.)
            }
            PatchConditioning::Caption {
                layers,
                tokens,
                channels,
                ..
            } if layers.len() == n && *tokens > 0 && *channels > 0 => (
                g.input(
                    "encoder_hidden_states",
                    F,
                    vec![
                        batch,
                        caption_tokens.unwrap_or_else(|| (*tokens).into()),
                        (*channels).into(),
                    ],
                )?,
                0.,
            ),
            _ => return Err(bad()),
        };
        let mask = if let PatchConditioning::Caption {
            masked: true,
            tokens,
            ..
        } = &self.conditioning
        {
            Some(g.input(
                "encoder_attention_mask",
                F,
                vec![batch, caption_tokens.unwrap_or_else(|| (*tokens).into())],
            )?)
        } else {
            None
        };
        let op = &mut g.ops();
        let mask = mask
            .map(|mask| -> Result<_> { caption_bias(op, &mask) })
            .transpose()?;
        let rotation = rotation
            .map(|scales| {
                VolumeRotation::new(
                    op,
                    b,
                    [frames, rows, columns],
                    rotary::Coordinates::Interpolated(scales),
                    self.heads,
                    d / self.heads,
                )
            })
            .transpose()?;
        let temporal_positions = if !spatial && temporal.is_some() && frames > 1 {
            Some(temporal_bank(op, frames, d)?)
        } else {
            temporal_positions
        };
        let frame_batch = (b * frames) as i64;
        let mut clip_shape = None;
        let x = if video {
            let x = op.transpose(&x, &[0, 2, 1, 3, 4])?;
            if spatial {
                clip_shape = Some(op.shape(&x)?);
                let hw = op.onnx("Shape", &[(&x).into()], &[("start", Attribute::Int(-2))])?;
                let dims = concatenate_dims(
                    op,
                    &[Input::Ints(&[-1, grid.channels as i64]), (&hw).into()],
                )?;
                op.reshape(&x, &dims)?
            } else {
                op.reshape_to(&x, &[-1, grid.channels as i64, h as i64, w as i64])?
            }
        } else {
            x
        };
        let (mut x, restore) = grid.embed_positions(op, x, positions)?;
        // Restore [batch, frames, patches, width] from the actual projection.
        // The same row shape folds the two leading axes for spatial attention.
        let mut spatial_rows = None;
        let mut temporal_rows = None;
        if temporal.is_some() {
            if spatial {
                spatial_rows = Some(op.shape(&x)?);
                let clip = clip_shape.as_ref().ok_or_else(bad)?;
                let extent = op.onnx(
                    "Slice",
                    &[clip.into(), Input::Ints(&[0]), Input::Ints(&[2])],
                    &[],
                )?;
                let dims = concatenate_dims(op, &[(&extent).into(), Input::Ints(&[-1, d as i64])])?;
                x = op.reshape(&x, &dims)?;
                let time = op.onnx("Gather", &[clip.into(), Input::Ints(&[1])], &[])?;
                temporal_rows = Some(concatenate_dims(
                    op,
                    &[Input::Ints(&[-1]), (&time).into(), Input::Ints(&[d as i64])],
                )?);
            } else {
                x = op.reshape_to(&x, &[b as i64, frames as i64, patches, d as i64])?;
            }
        } else if video {
            x = op.reshape_to(&x, &[b as i64, -1, d as i64])?;
        }
        let features = TimeFeatures {
            width: 256,
            frequency_shift,
            max_period: 10000.,
            cosine_first: true,
        }
        .forward(op, t)?;
        let mut finish = None;
        let shared = if let PatchConditioning::Caption {
            projection,
            time,
            modulation,
            output,
            ..
        } = &self.conditioning
        {
            let caption = projection.forward(op, input.clone())?;
            let emb = time.forward(op, features.clone())?;
            let rows = unsqueeze(op, &emb, &[1])?;
            finish = Some(table::<2>(op, output, &rows, d, false)?);
            let activated = Activation::Silu.forward(op, emb)?;
            let values = modulation.forward(op, activated)?;
            Some((caption, op.reshape_to(&values, &[0, 6, d as i64])?))
        } else {
            None
        };
        let heads = self.heads as i64;
        for (index, block) in self.blocks.iter().enumerate() {
            let (params, eps, cross) = match (&self.conditioning, &shared) {
                (PatchConditioning::Labels { layers, output }, None) => {
                    let layer = &layers[index];
                    let time = layer.time.forward(op, features.clone())?;
                    let classes = read_parameter(op, &layer.classes, F)?;
                    let labels = op.onnx("Gather", &[(&classes).into(), (&input).into()], &[])?;
                    let emb = op.add(&time, &labels)?;
                    let emb = Activation::Silu.forward(op, emb)?;
                    if index == 0 {
                        finish = Some(modulate(op, output, &emb, d)?);
                    }
                    (modulate::<6>(op, &layer.modulation, &emb, d)?, 1e-6, None)
                }
                (PatchConditioning::Caption { layers, .. }, Some((caption, rows))) => {
                    let layer = &layers[index];
                    (
                        table(op, &layer.table, rows, d, temporal.is_some())?,
                        self.epsilon,
                        Some((&layer.attention, caption)),
                    )
                }
                _ => return Err(bad()),
            };
            let spatial = BlockLayout {
                heads,
                width: d as i64,
                dynamic_rows: spatial_rows.as_ref(),
                attention_rows: [frame_batch, patches],
                video: temporal.is_some(),
                rotation: rotation.as_ref(),
                mask: mask.as_ref(),
                epsilon: self.epsilon,
            };
            x = spatial.apply(op, block, x, params, eps, cross)?;
            if let (Some(video), Some((_, rows))) = (temporal, &shared) {
                let (block, table_weight) = &video.layers[index];
                let params = table(op, table_weight, rows, d, true)?;
                x = op.transpose(&x, &[0, 2, 1, 3])?;
                if index == 0
                    && let Some(positions) = &temporal_positions
                {
                    x = op.add(&x, positions)?;
                }
                let axis = BlockLayout {
                    dynamic_rows: temporal_rows.as_ref(),
                    attention_rows: [-1, frames as i64],
                    ..spatial
                };
                x = axis.apply(op, block, x, params, self.epsilon, None)?;
                x = op.transpose(&x, &[0, 2, 1, 3])?;
            }
        }
        if temporal.is_some() {
            x = op.reshape_to(&x, &[0, -1, d as i64])?;
        }
        let [shift, scale] = finish.ok_or_else(bad)?;
        let x = affine(op, &x, &shift, &scale, 1e-6)?;
        let y = self.output.forward(op, x)?;
        let y = if let Some(rows) = spatial_rows {
            let axes = op.onnx(
                "Slice",
                &[(&rows).into(), Input::Ints(&[0]), Input::Ints(&[2])],
                &[],
            )?;
            let dims = concatenate_dims(
                op,
                &[
                    (&axes).into(),
                    Input::Ints(&[self.output.output_width() as i64]),
                ],
            )?;
            op.reshape(&y, &dims)?
        } else if video {
            op.reshape_to(
                &y,
                &[frame_batch, patches, self.output.output_width() as i64],
            )?
        } else {
            y
        };
        let (y, channels) = if noise_only && channels != grid.channels {
            if grid.channels.checked_mul(2) != Some(channels) {
                return Err(bad());
            }
            // Drop the variance before permuting patches into image order.
            let pixels = op.reshape_to(&y, &[0, -1, channels as i64])?;
            let values = op.onnx(
                "Slice",
                &[
                    (&pixels).into(),
                    Input::Ints(&[0]),
                    Input::Ints(&[grid.channels as i64]),
                    Input::Ints(&[2]),
                ],
                &[],
            )?;
            (values, grid.channels)
        } else {
            (y, channels)
        };
        let y = if let Some(shape) = restore {
            grid.restore_spatial(op, y, &shape)?
        } else {
            grid.restore(op, y, channels)?
        };
        let y = if video {
            let y = if let Some(shape) = clip_shape {
                op.reshape(&y, &shape)?
            } else {
                op.reshape_to(
                    &y,
                    &[b as i64, frames as i64, channels as i64, h as i64, w as i64],
                )?
            };
            op.transpose(&y, &[0, 2, 1, 3, 4])?
        } else {
            y
        };
        g.output("noise_pred", &y)?;
        g.finish()
    }
}

// Video rows keep [batch, groups, sequence, width] between attention calls.
// Modulation broadcasts across groups without expanding per-video tensors.
struct BlockLayout<'a> {
    rotation: Option<&'a VolumeRotation>,
    mask: Option<&'a Value>,
    heads: i64,
    width: i64,
    dynamic_rows: Option<&'a Value>,
    attention_rows: [i64; 2],
    video: bool,
    epsilon: f32,
}
impl BlockLayout<'_> {
    fn apply(
        &self,
        op: &mut OpBuilder<'_>,
        block: &PatchBlock,
        mut x: Value,
        params: [Value; 6],
        attention_eps: f32,
        cross: Option<(&PromptAttention, &Value)>,
    ) -> Result<Value> {
        let shape = if self.video {
            Some(op.shape(&x)?)
        } else {
            None
        };
        let [shift, scale, gate, ff_shift, ff_scale, ff_gate] = params;
        let norm = affine(op, &x, &shift, &scale, attention_eps)?;
        let norm = if let Some(rows) = self.dynamic_rows {
            op.reshape(&norm, rows)?
        } else if self.video {
            op.reshape_to(
                &norm,
                &[self.attention_rows[0], self.attention_rows[1], self.width],
            )?
        } else {
            norm
        };
        let y = block.attention.with_positions(
            op,
            [&norm, &norm, &norm],
            self.heads,
            None,
            |op, x| match self.rotation {
                Some(rot) => rot.apply(op, x),
                None => Ok(x),
            },
        )?;
        let y = if let Some(shape) = &shape {
            op.reshape(&y, shape)?
        } else {
            y
        };
        x = residual(op, &x, &gate, y)?;
        if let Some((attention, text)) = cross {
            // Fold all frame queries together so the caption keys and values are projected once.
            let queries = if self.video {
                op.reshape_to(&x, &[0, -1, self.width])?
            } else {
                x.clone()
            };
            let y = attention.forward(op, [&queries, text, text], self.heads, self.mask)?;
            let y = if let Some(shape) = &shape {
                op.reshape(&y, shape)?
            } else {
                y
            };
            x = op.add(&x, &y)?;
        }
        let norm = affine(op, &x, &ff_shift, &ff_scale, self.epsilon)?;
        let y = block.mlp.forward(op, norm)?;
        residual(op, &x, &ff_gate, y)
    }
}

fn caption_bias(op: &mut OpBuilder<'_>, mask: &Value) -> Result<Value> {
    let delta = op.onnx("Sub", &[mask.into(), Input::F32(1.)], &[])?;
    let bias = op.onnx("Mul", &[(&delta).into(), Input::F32(10000.)], &[])?;
    unsqueeze(op, &bias, &[1, 2])
}

fn flat_time(op: &mut OpBuilder<'_>, time: &Value) -> Result<Value> {
    op.memo_value(time, b"patch.flat_time".to_vec(), |op| {
        op.reshape_to(time, &[-1])
    })
}

/// Shared six-way block modulation and final affine parameters. Per-patch
/// timesteps flatten for the sinusoid projection, then recover the batch axis.
fn patch_time(
    op: &mut OpBuilder<'_>,
    time: Value,
    guidance: Option<(&Mlp, Value)>,
    patch_batch: Option<usize>,
    embedding: &Mlp,
    modulation: &Linear,
    output_table: &Parameter,
) -> Result<([Value; 2], Value, Value)> {
    let d = modulation.input_width();
    let per_patch = patch_batch.is_some();
    let b = patch_batch.unwrap_or(1);
    let features = TimeFeatures {
        width: 256,
        frequency_shift: 0.,
        max_period: 10000.,
        cosine_first: true,
    };
    let encode = |op: &mut OpBuilder<'_>, input: Value| -> Result<Value> {
        let input = if per_patch {
            flat_time(op, &input)?
        } else {
            input
        };
        features.forward(op, input)
    };
    let t = encode(op, time)?;
    let mut emb = embedding.forward(op, t.clone())?;
    if let Some((m, input)) = guidance {
        let f = encode(op, input)?;
        let y = m.forward(op, f)?;
        emb = op.add(&emb, &y)?;
    }
    let rows = if per_patch {
        op.reshape_to(&emb, &[b as i64, -1, 1, d as i64])?
    } else {
        unsqueeze(op, &emb, &[1])?
    };
    let [shift, scale] = table(op, output_table, &rows, d, false)?;
    let emb = Activation::Silu.forward(op, emb)?;
    let params = modulation.forward(op, emb)?;
    let params = if per_patch {
        op.reshape_to(&params, &[b as i64, -1, 6, d as i64])?
    } else {
        op.reshape_to(&params, &[0, 6, d as i64])?
    };
    Ok(([shift, scale], params, t))
}

fn attention(
    op: &mut OpBuilder<'_>,
    [q, k, v]: [Value; 3],
    heads: usize,
    mask: Option<&Value>,
) -> Result<Value> {
    use crate::functional::{SdpaLayout, SdpaOptions, sdpa};
    let heads = heads as i64;
    sdpa(
        op,
        &q,
        &k,
        &v,
        SdpaOptions {
            layout: SdpaLayout::Packed {
                query_heads: heads,
                kv_heads: heads,
            },
            mask,
            scale: None,
            right_aligned_causal: None,
        },
    )
}

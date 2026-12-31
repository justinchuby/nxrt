//! Full-volume group normalization, replicated edges and frame-causal attention.
use super::*;
use crate::{
    functional::{SdpaLayout, SdpaOptions, sdpa},
    models::spatial_prompt_encoder::PromptAttention,
};

impl VolumeFilter {
    fn replicated(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        x: &Value,
    ) -> Result<Value> {
        let x = op.onnx(
            "Pad",
            &[
                x.into(),
                Input::Ints(&[2, 1, 1, 0, 1, 1]),
                Input::Missing,
                Input::Ints(&[2, 3, 4]),
            ],
            &[("mode", Attribute::String(b"edge".to_vec()))],
        )?;
        self.apply(op, ctx, &x, false)
    }
}

pub struct GroupedResidual {
    pub layers: [(usize, GroupNorm, VolumeFilter); 2],
    pub shortcut: Option<VolumeFilter>,
}
impl GroupedResidual {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        mut x: Value,
    ) -> Result<Value> {
        let skip = match &self.shortcut {
            Some(filter) => filter.apply(op, ctx, &x, false)?,
            None => x.clone(),
        };
        for (channels, norm, filter) in &self.layers {
            let y = norm.forward(op, ctx, &x, *channels)?;
            let y = Activation::Silu.forward(op, y)?;
            x = filter.replicated(op, ctx, &y)?;
        }
        op.add(&x, &skip)
    }
}

pub struct GroupedStage {
    pub blocks: Vec<GroupedResidual>,
    pub upsample: Option<VolumeFilter>,
    pub double_time: bool,
}

pub struct GroupedDecoder {
    pub post_quant: VolumeFilter,
    pub input: VolumeFilter,
    pub mid: [GroupedResidual; 2],
    pub attention: Option<(GroupNorm, PromptAttention)>,
    pub stages: Vec<GroupedStage>,
    pub norm: GroupNorm,
    pub output: VolumeFilter,
}

// All queries in a frame see that frame and all earlier ones. Project once
// and use prefix slices so no quadratic visibility matrix is materialized.
fn attend(
    op: &mut OpBuilder<'_>,
    ctx: &SpatialContext<'_>,
    x: &Value,
    extent: [i64; 3],
    channels: usize,
    norm: &GroupNorm,
    attention: &PromptAttention,
) -> Result<Value> {
    let [frames, h, w] = extent;
    let pixels = h
        .checked_mul(w)
        .ok_or_else(|| invalid("frame area overflow"))?;
    let seq = pixels
        .checked_mul(frames)
        .ok_or_else(|| invalid("video length overflow"))?;
    let c = i64::try_from(channels).map_err(|_| invalid("video width overflow"))?;
    let y = norm.forward(op, ctx, x, channels)?;
    let y = op.reshape_to(&y, &[1, c, seq])?;
    let y = op.transpose(&y, &[0, 2, 1])?;
    let y = if frames == 1 {
        attention.forward(op, [&y, &y, &y], 1, None)?
    } else {
        let q = attention.query.forward(op, y.clone())?;
        let k = attention.key.forward(op, y.clone())?;
        let v = attention.value.forward(op, y)?;
        let mut outputs = Vec::new();
        for i in 0..frames {
            let end = (i + 1) * pixels;
            let query = slice_axis(op, &q, i * pixels, end, 1)?;
            let prefix = |op: &mut OpBuilder<'_>, v: &Value| {
                if end == seq {
                    Ok(v.clone())
                } else {
                    slice_axis(op, v, 0, end, 1)
                }
            };
            let key = prefix(op, &k)?;
            let value = prefix(op, &v)?;
            outputs.push(sdpa(
                op,
                &query,
                &key,
                &value,
                SdpaOptions {
                    layout: SdpaLayout::Packed {
                        query_heads: 1,
                        kv_heads: 1,
                    },
                    mask: None,
                    scale: None,
                    right_aligned_causal: None,
                },
            )?);
        }
        let full = op.onnx(
            "Concat",
            &outputs.iter().map(Input::from).collect::<Vec<_>>(),
            &[("axis", Attribute::Int(1))],
        )?;
        attention.output.forward(op, full)?
    };
    let y = op.transpose(&y, &[0, 2, 1])?;
    let y = op.reshape_to(&y, &[1, c, frames, h, w])?;
    op.add(x, &y)
}

impl GroupedDecoder {
    /// Decode overlapping windows. Each starts with one context frame and
    /// shares one expanded interval with its predecessor.
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        latent: &Value,
        extent: [i64; 3],
        stride: i64,
    ) -> Result<Value> {
        let [frames, h, w] = extent;
        if !(1..=i64::MAX - 2).contains(&stride) {
            return Err(invalid("invalid temporal window stride"));
        }
        if frames <= stride + 1 {
            return self.window(op, ctx, latent, extent);
        }
        let scale = self
            .stages
            .iter()
            .filter(|s| s.double_time && s.upsample.is_some())
            .try_fold(1i64, |n, _| n.checked_mul(2))
            .ok_or_else(|| invalid("temporal expansion overflow"))?;
        (frames - 1)
            .checked_mul(scale)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| invalid("decoded length overflow"))?;
        let retained = stride
            .checked_mul(scale)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| invalid("temporal window overflow"))?;
        let mut parts = Vec::new();
        let mut tail = None;
        let mut start = 0;
        // A terminal one-frame tile contributes nothing after context removal.
        while start < frames - 1 {
            let len = (frames - start).min(stride + 2);
            let clip = if len == frames {
                latent.clone()
            } else {
                slice_axis(op, latent, start, start + len, 2)?
            };
            let decoded = self.window(op, ctx, &clip, [len, h, w])?;
            let end = 1 + (len - 1) * scale;
            let keep = end.min(retained);
            if let Some(previous) = tail.take() {
                let overlap = slice_axis(op, &decoded, 1, scale + 1, 2)?;
                parts.push(blend(op, &previous, &overlap, scale)?);
                if keep > scale + 1 {
                    parts.push(slice_axis(op, &decoded, scale + 1, keep, 2)?);
                }
            } else {
                parts.push(slice_axis(op, &decoded, 0, keep, 2)?);
            }
            if end > keep {
                tail = Some(slice_axis(op, &decoded, keep, end, 2)?);
            } else {
                break;
            }
            start += stride;
        }
        op.onnx(
            "Concat",
            &parts.iter().map(Input::from).collect::<Vec<_>>(),
            &[("axis", Attribute::Int(2))],
        )
    }

    fn window(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        latent: &Value,
        extent: [i64; 3],
    ) -> Result<Value> {
        if extent.iter().any(|&n| n <= 0) || self.stages.is_empty() {
            return Err(invalid("expected positive volume and decoder stages"));
        }
        let mut frames = extent[0];
        let x = self.post_quant.apply(op, ctx, latent, false)?;
        let x = self.input.replicated(op, ctx, &x)?;
        let mut x = self.mid[0].forward(op, ctx, x)?;
        if let Some((norm, attention)) = &self.attention {
            x = attend(
                op,
                ctx,
                &x,
                extent,
                self.mid[1].layers[0].0,
                norm,
                attention,
            )?;
        }
        x = self.mid[1].forward(op, ctx, x)?;
        let mut width = self.mid[1].layers[1].0;
        for stage in &self.stages {
            for block in &stage.blocks {
                width = block.layers[1].0;
                x = block.forward(op, ctx, x)?;
            }
            if let Some(filter) = &stage.upsample {
                x = enlarge_clip(op, &x, frames, stage.double_time, true)?;
                if stage.double_time {
                    frames = frames
                        .checked_add(frames - 1)
                        .ok_or_else(|| invalid("frame count overflow"))?;
                }
                x = filter.replicated(op, ctx, &x)?;
            }
        }
        let x = self.norm.forward(op, ctx, &x, width)?;
        let x = Activation::Silu.forward(op, x)?;
        self.output.replicated(op, ctx, &x)
    }
}

fn blend(op: &mut OpBuilder<'_>, previous: &Value, current: &Value, count: i64) -> Result<Value> {
    let n = usize::try_from(count).map_err(|_| invalid("invalid overlap"))?;
    op.check_inline_budget(
        n.checked_mul(4)
            .ok_or_else(|| invalid("overlap size overflow"))?,
    )?;
    let weights = TensorData::from_raw(
        DataType::Float32,
        vec![n, 1, 1],
        (0..n)
            .flat_map(|v| (v as f32 / n as f32).to_le_bytes())
            .collect(),
    );
    let weight = op.constant(&weights)?;
    let delta = op.sub(current, previous)?;
    let change = op.mul(&delta, &weight)?;
    op.add(previous, &change)
}

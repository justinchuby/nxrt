//! Per-frame flow-map conditioning and nonuniform causal chunks.
use super::*;

pub struct DualTime {
    pub delta: TimeEmbedding,
    pub difference: bool,
    pub gate: f32,
    pub history: Option<History>,
}
pub struct History {
    pub chunks: Vec<usize>,
    pub full_limit: usize,
    pub projection: Option<[Parameter; 2]>,
    /// Match one cache-prefill plus inference call in a single graph.
    pub last_only: bool,
}
pub(super) struct Schedule {
    pub compressed: usize,
    pub ends: Vec<i64>,
    pub padding: i64,
    pub output_frames: usize,
}
impl DualTime {
    pub(super) fn schedule(&self, [f, h, w]: [usize; 3]) -> Result<Schedule> {
        let bad = || invalid("invalid compressed video partition");
        if !self.gate.is_finite() {
            return Err(bad());
        }
        let Some(history) = &self.history else {
            return Ok(Schedule {
                compressed: 0,
                ends: vec![(f * h * w) as i64],
                padding: 0,
                output_frames: f,
            });
        };
        let chunks = &history.chunks;
        if chunks.contains(&0)
            || chunks.iter().try_fold(0usize, |s, &n| s.checked_add(n)) != Some(f)
            || history.full_limit == 0
        {
            return Err(bad());
        }
        let split = chunks.len().saturating_sub(history.full_limit);
        let compressed = chunks[..split].iter().sum();
        if (compressed > 0) != history.projection.is_some()
            || compressed > 0 && (!h.is_multiple_of(2) || !w.is_multiple_of(2))
        {
            return Err(bad());
        }
        let mut end = 0;
        let ends = chunks
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                end += n * h * w / if i < split { 4 } else { 1 };
                end as i64
            })
            .collect();
        let (output_frames, padding) = if history.last_only {
            let last = *chunks.last().ok_or_else(bad)?;
            // Unmasked inference pads all three projections to a query multiple
            // of 128. Zero keys still participate in the softmax denominator.
            (last, ((128 - last * h * w % 128) % 128) as i64)
        } else {
            (f - compressed, 0)
        };
        Ok(Schedule {
            compressed,
            ends,
            padding,
            output_frames,
        })
    }
    pub(super) fn condition(
        &self,
        op: &mut OpBuilder<'_>,
        model: &VideoTransformer,
        t: Value,
        r: Value,
        compressed: usize,
    ) -> Result<(Value, Value)> {
        let d = model.output.input_width() as i64;
        let b = model.batch as i64;
        let f = model.extent[0];
        let t = op.reshape_to(&t, &[-1])?;
        let r = op.reshape_to(&r, &[-1])?;
        let delta = if self.difference {
            op.onnx("Sub", &[(&t).into(), (&r).into()], &[])?
        } else {
            r
        };
        let time = model.time.forward(op, t)?;
        let delta = self.delta.forward(op, delta)?;
        let a = op.onnx("Mul", &[(&time).into(), Input::F32(1. - self.gate)], &[])?;
        let bpart = op.onnx("Mul", &[(&delta).into(), Input::F32(self.gate)], &[])?;
        let time = op.add(&a, &bpart)?;
        let active = Activation::Silu.forward(op, time.clone())?;
        let params = model.modulation.forward(op, active)?;
        // Compute both MLPs and the six-way projection once per frame.
        if compressed == 0 {
            return Ok((
                op.reshape_to(&time, &[b, f as i64, 1, d])?,
                op.reshape_to(&params, &[b, f as i64, 6, d])?,
            ));
        }
        // One group spans a compressed frame or a quarter of a full frame.
        let n = compressed + (f - compressed) * 4;
        op.check_inline_budget(
            n.checked_mul(8)
                .ok_or_else(|| invalid("frame index size overflow"))?,
        )?;
        let ids = (0..f)
            .flat_map(|i| std::iter::repeat_n(i as i64, if i < compressed { 1 } else { 4 }))
            .collect::<Vec<_>>();
        let mut gather = |x: &Value, count| {
            let x = op.reshape_to(x, &[b, f as i64, count, d])?;
            op.onnx(
                "Gather",
                &[(&x).into(), Input::Ints(&ids)],
                &[("axis", Attribute::Int(1))],
            )
        };
        Ok((gather(&time, 1)?, gather(&params, 6)?))
    }
}

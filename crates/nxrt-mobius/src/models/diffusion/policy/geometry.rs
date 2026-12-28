//! Bounded pixel requests for spatial latent diffusion.
use super::*;
use crate::state::RngDistribution;

#[derive(Clone, Copy)]
pub enum ImageBatch {
    Fixed,
    SharedPrompt(usize),
    PromptPairs(usize),
}

impl ImageBatch {
    pub fn dynamic(self) -> bool {
        !matches!(self, Self::Fixed)
    }

    pub fn limit(self) -> Option<usize> {
        match self {
            Self::Fixed => None,
            Self::SharedPrompt(n) | Self::PromptPairs(n) => Some(n),
        }
    }
}

#[derive(Clone, Copy)]
pub struct ImageGeometry {
    pub batch: ImageBatch,
    pub channels: usize,
    pub patch: std::num::NonZeroUsize,
    pub expansion: usize,
    pub max_pixels: usize,
    pub time_id_rows: Option<usize>,
}

impl ImageGeometry {
    // Check each divisor before use. Bounding the product through division
    // avoids overflow even for INT64_MAX requests and zero-sized noise.
    fn checked(
        self,
        op: &mut OpBuilder<'_>,
        b: &Value,
        h: &Value,
        w: &Value,
    ) -> Result<(Value, Value, Value)> {
        let area = self
            .expansion
            .checked_mul(self.expansion)
            .filter(|&n| n > 0 && self.channels > 0)
            .ok_or_else(|| invalid("invalid image expansion or channel count"))?;
        let limit = (self.max_pixels.min(isize::MAX as usize / 12) / area)
            .min(isize::MAX as usize / 4 / self.channels);
        if limit == 0 {
            return Err(invalid("pixel budget cannot fit a latent cell"));
        }
        let cap = self.batch.limit().unwrap_or(limit).min(limit);
        let valid = op.onnx("Greater", &[b.into(), Input::I64(0)], &[])?;
        let small = op.onnx("LessOrEqual", &[b.into(), Input::I64(cap as i64)], &[])?;
        let valid = op.onnx("And", &[(&valid).into(), (&small).into()], &[])?;
        let safe_b = op.onnx("Where", &[(&valid).into(), b.into(), Input::I64(1)], &[])?;
        let per_image = op.onnx("Div", &[Input::I64(limit as i64), (&safe_b).into()], &[])?;
        let positive = op.onnx("Greater", &[h.into(), Input::I64(0)], &[])?;
        let safe_h = op.onnx("Where", &[(&positive).into(), h.into(), Input::I64(1)], &[])?;
        let bound = op.onnx("Div", &[(&per_image).into(), (&safe_h).into()], &[])?;
        let pos_w = op.onnx("Greater", &[w.into(), Input::I64(0)], &[])?;
        let within = op.onnx("LessOrEqual", &[w.into(), (&bound).into()], &[])?;
        let valid = op.onnx("And", &[(&valid).into(), (&positive).into()], &[])?;
        let valid = op.onnx("And", &[(&valid).into(), (&pos_w).into()], &[])?;
        let valid = op.onnx("And", &[(&valid).into(), (&within).into()], &[])?;
        let mut valid = valid;
        if self.patch.get() > 1 {
            let patch =
                i64::try_from(self.patch.get()).map_err(|_| invalid("patch extent overflow"))?;
            for side in [h, w] {
                let rem = op.onnx("Mod", &[side.into(), Input::I64(patch)], &[])?;
                let aligned = op.onnx("Equal", &[(&rem).into(), Input::I64(0)], &[])?;
                valid = op.onnx("And", &[(&valid).into(), (&aligned).into()], &[])?;
            }
        }
        let guard = valid_index(op, &valid)?;
        Ok((op.add(b, &guard)?, op.add(h, &guard)?, op.add(w, &guard)?))
    }

    /// Build one draw with no full-size template tensor.
    pub fn draw(self, limits: Limits) -> Result<Graph> {
        let (c, f) = (self.channels as i64, self.expansion as i64);
        let mut g = GraphBuilder::new(limits);
        let batch = g.input("batch", DataType::Int64, vec![])?;
        let batch = if matches!(self.batch, ImageBatch::PromptPairs(_)) {
            let supplied = g.input("batch_present", DataType::Bool, vec![])?;
            let (ids, second) = prompt_rows(&mut g, self.time_id_rows.is_some())?;
            prompt_batch(&mut g.ops(), &ids, second.as_ref(), &batch, Some(&supplied))?.0
        } else {
            batch
        };
        let seed = g.input("seed", DataType::Uint64, vec![])?;
        let height = g.input("height", DataType::Int64, vec![])?;
        let width = g.input("width", DataType::Int64, vec![])?;
        let mut op = g.ops();
        let mut axis = |pixels: &Value| -> Result<Value> {
            let cells = op.onnx("Div", &[pixels.into(), Input::I64(f)], &[])?;
            let restored = op.onnx("Mul", &[(&cells).into(), Input::I64(f)], &[])?;
            let aligned = op.onnx("Equal", &[pixels.into(), (&restored).into()], &[])?;
            let guard = valid_index(&mut op, &aligned)?;
            op.add(&cells, &guard)
        };
        let h = axis(&height)?;
        let w = axis(&width)?;
        let (b, h, w) = self.checked(&mut op, &batch, &h, &w)?;
        let area = op.mul(&h, &w)?;
        let cells = op.mul(&b, &area)?;
        let size = op.onnx("Mul", &[(&cells).into(), Input::I64(c)], &[])?;
        let b = op.reshape_to(&b, &[1])?;
        let h = op.reshape_to(&h, &[1])?;
        let w = op.reshape_to(&w, &[1])?;
        let shape = concatenate_dims(
            &mut op,
            &[(&b).into(), Input::Ints(&[c]), (&h).into(), (&w).into()],
        )?;
        let root = op.philox_root(&seed)?;
        let (noise, _) = op.philox_draw_sized(&root, &shape, &size, RngDistribution::Normal)?;
        g.output("samples", &noise)?;
        g.finish()
    }

    pub(super) fn check(
        self,
        g: &mut GraphBuilder,
        latent: &Value,
        steps: &Value,
    ) -> Result<(Value, Option<Value>)> {
        let f = self.expansion as i64;
        let shape = g.ops().shape(latent)?;
        let b = column(&mut g.ops(), &shape, 0)?;
        let h = column(&mut g.ops(), &shape, 2)?;
        let w = column(&mut g.ops(), &shape, 3)?;
        let (b, h, w) = self.checked(&mut g.ops(), &b, &h, &w)?;
        let mut axis = |name: &str, side: &Value, factor: i64| -> Result<Value> {
            let pixels = g.input(name, DataType::Int64, vec![])?;
            let supplied = g.input(&format!("{name}_present"), DataType::Bool, vec![])?;
            let mut op = g.ops();
            let actual = op.onnx("Mul", &[side.into(), Input::I64(factor)], &[])?;
            let requested = op.onnx(
                "Where",
                &[(&supplied).into(), (&pixels).into(), (&actual).into()],
                &[],
            )?;
            let equal = op.onnx("Equal", &[(&actual).into(), (&requested).into()], &[])?;
            let guard = valid_index(&mut op, &equal)?;
            op.add(&actual, &guard)
        };
        let height = axis("height", &h, f)?;
        let width = axis("width", &w, f)?;
        if self.batch.dynamic() {
            let actual = axis("batch", &b, 1)?;
            g.output("actual_batch", &actual)?;
        }
        let mut op = g.ops();
        let valid = op.onnx("Greater", &[(&height).into(), Input::I64(0)], &[])?;
        let ok = op.onnx("Greater", &[(&width).into(), Input::I64(0)], &[])?;
        let valid = op.onnx("And", &[(&valid).into(), (&ok).into()], &[])?;
        let checked = op.onnx(
            "Where",
            &[(&valid).into(), steps.into(), Input::I64(0)],
            &[],
        )?;
        let Some(rows) = self.time_id_rows else {
            return Ok((checked, None));
        };
        let h = op.reshape_to(&height, &[1])?;
        let w = op.reshape_to(&width, &[1])?;
        let row = concatenate_dims(
            &mut op,
            &[
                (&h).into(),
                (&w).into(),
                Input::Ints(&[0, 0]),
                (&h).into(),
                (&w).into(),
            ],
        )?;
        let row = op.cast(&row, F)?;
        let ids = op.onnx(
            "Expand",
            &[(&row).into(), Input::Ints(&[rows as i64, 6])],
            &[],
        )?;
        Ok((checked, Some(ids)))
    }
}

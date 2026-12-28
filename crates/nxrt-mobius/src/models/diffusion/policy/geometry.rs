//! Bounded pixel requests for spatial latent diffusion.
use super::*;
use crate::state::RngDistribution;

#[derive(Clone, Copy)]
pub struct ImageGeometry {
    pub batch: usize,
    pub channels: usize,
    pub expansion: usize,
    pub max_pixels: usize,
    pub time_id_rows: Option<usize>,
}

impl ImageGeometry {
    fn bounds(self) -> Result<(i64, i64, i64, i64)> {
        let [b, c, f] = [self.batch, self.channels, self.expansion];
        let Some(area) = b
            .checked_mul(f)
            .and_then(|n| n.checked_mul(f))
            .filter(|&n| n > 0)
        else {
            return Err(invalid("invalid image expansion or batch"));
        };
        let elements = b
            .checked_mul(c)
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("invalid latent channels"))?;
        let limit = (self.max_pixels.min(isize::MAX as usize / 12) / area)
            .min(isize::MAX as usize / 4 / elements);
        if limit == 0 {
            return Err(invalid("pixel budget cannot fit a latent cell"));
        }
        Ok((b as i64, c as i64, f as i64, limit as i64))
    }

    // Validate each axis before any product. Divide the budget by a
    // nonzero height so even INT64_MAX requests fail without wrapping.
    fn checked(self, op: &mut OpBuilder<'_>, h: &Value, w: &Value) -> Result<(Value, Value)> {
        let (_, _, _, limit) = self.bounds()?;
        let positive = op.onnx("Greater", &[h.into(), Input::I64(0)], &[])?;
        let safe_h = op.onnx("Where", &[(&positive).into(), h.into(), Input::I64(1)], &[])?;
        let bound = op.onnx("Div", &[Input::I64(limit), (&safe_h).into()], &[])?;
        let pos_w = op.onnx("Greater", &[w.into(), Input::I64(0)], &[])?;
        let within = op.onnx("LessOrEqual", &[w.into(), (&bound).into()], &[])?;
        let valid = op.onnx("And", &[(&positive).into(), (&pos_w).into()], &[])?;
        let valid = op.onnx("And", &[(&valid).into(), (&within).into()], &[])?;
        let guard = valid_index(op, &valid)?;
        Ok((op.add(h, &guard)?, op.add(w, &guard)?))
    }

    /// Build one draw with no full-size template tensor.
    pub fn draw(self, limits: Limits) -> Result<Graph> {
        let (b, c, f, _) = self.bounds()?;
        let mut g = GraphBuilder::new(limits);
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
        let (h, w) = self.checked(&mut op, &h, &w)?;
        let area = op.mul(&h, &w)?;
        let size = op.onnx("Mul", &[(&area).into(), Input::I64(b * c)], &[])?;
        let h = op.reshape_to(&h, &[1])?;
        let w = op.reshape_to(&w, &[1])?;
        let shape = concatenate_dims(&mut op, &[Input::Ints(&[b, c]), (&h).into(), (&w).into()])?;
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
        let (_, _, f, _) = self.bounds()?;
        let shape = g.ops().shape(latent)?;
        let h = column(&mut g.ops(), &shape, 2)?;
        let w = column(&mut g.ops(), &shape, 3)?;
        let (h, w) = self.checked(&mut g.ops(), &h, &w)?;
        let mut axis = |name: &str, side: &Value| -> Result<Value> {
            let pixels = g.input(name, DataType::Int64, vec![])?;
            let supplied = g.input(&format!("{name}_present"), DataType::Bool, vec![])?;
            let mut op = g.ops();
            let actual = op.onnx("Mul", &[side.into(), Input::I64(f)], &[])?;
            let requested = op.onnx(
                "Where",
                &[(&supplied).into(), (&pixels).into(), (&actual).into()],
                &[],
            )?;
            let equal = op.onnx("Equal", &[(&actual).into(), (&requested).into()], &[])?;
            let guard = valid_index(&mut op, &equal)?;
            op.add(&actual, &guard)
        };
        let height = axis("height", &h)?;
        let width = axis("width", &w)?;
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

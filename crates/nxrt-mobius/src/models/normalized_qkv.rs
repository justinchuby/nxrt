//! Biasless QKV projections with per-head offset RMS normalization.
use super::dense::{Rotary, RotaryLayout, WavelengthRamp};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    models::grid_rotary_vision::round_source,
    nn::{Linear, Projection3, ProjectionValues, RmsNorm},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub struct NormalizedQkv {
    projection: Projection3,
    query_norm: RmsNorm,
    key_norm: RmsNorm,
    head_width: i64,
    dtype: DataType,
}

pub struct SplitRotary {
    rotary: Rotary,
    width: i64,
}

impl SplitRotary {
    pub(super) fn width(&self) -> usize {
        self.width as usize
    }

    pub(super) fn fits(&self, head_width: usize) -> bool {
        usize::try_from(self.width).is_ok_and(|width| width <= head_width)
    }

    pub fn new(width: NonZeroUsize, theta: f64, ramp: Option<WavelengthRamp>) -> Result<Self> {
        let w = width.get();
        let rotary = if let Some(ramp) = ramp {
            Rotary::new_wavelength_ramp(w, theta, 1., RotaryLayout::SplitHalves, ramp, 1.)?
        } else {
            Rotary::new(w, theta, 1., RotaryLayout::SplitHalves, None, 1.)?
        };
        Ok(Self {
            rotary,
            width: i64::try_from(w).map_err(|_| {
                MobiusError::InvalidArgument("split rotary width exceeds Int64".into())
            })?,
        })
    }

    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        p: ProjectionValues,
        positions: &Value,
        dtype: DataType,
    ) -> Result<ProjectionValues> {
        let (cos, sin) = self.rotary.phases(op, positions)?;
        let mut phase = |x: Value| {
            op.memo_value(&x, format!("rotary/round/{dtype:?}").into_bytes(), |op| {
                round_source(op, x.clone(), dtype)
            })
        };
        let cos = phase(cos)?;
        let sin = phase(sin)?;
        let (cos, sin) = op.rotary_head_views(&cos, &sin)?;
        let mut rotate = |x: Value| {
            let x = op.cast(&x, DataType::Float32)?;
            let slice = |op: &mut OpBuilder<'_>, start, end| {
                op.onnx(
                    "Slice",
                    &[
                        (&x).into(),
                        Input::Ints(&[start]),
                        Input::Ints(&[end]),
                        Input::Ints(&[-1]),
                    ],
                    &[],
                )
            };
            let half = self.width / 2;
            let left = slice(op, 0, half)?;
            let right = slice(op, half, self.width)?;
            let tail = slice(op, self.width, i64::MAX)?;
            let mut product = |a: &Value, b: &Value| {
                let x = op.mul(a, b)?;
                round_source(op, x, dtype)
            };
            let lc = product(&left, &cos)?;
            let rs = product(&right, &sin)?;
            let rc = product(&right, &cos)?;
            let ls = product(&left, &sin)?;
            let left = op.sub(&lc, &rs)?;
            let right = op.add(&rc, &ls)?;
            let x = op.onnx(
                "Concat",
                &[(&left).into(), (&right).into(), (&tail).into()],
                &[("axis", Attribute::Int(-1))],
            )?;
            op.cast(&x, dtype)
        };
        Ok(ProjectionValues {
            query: rotate(p.query)?,
            key: rotate(p.key)?,
            value: p.value,
        })
    }
}

impl NormalizedQkv {
    pub(super) fn input_width(&self) -> usize {
        self.projection.input_width()
    }

    pub(super) fn check_attention_geometry(
        &self,
        heads: usize,
        kv_heads: usize,
        width: usize,
        dtype: DataType,
    ) -> bool {
        i64::try_from(width).ok() == Some(self.head_width)
            && self.dtype == dtype
            && heads
                .checked_mul(width)
                .zip(kv_heads.checked_mul(width))
                .is_some_and(|(q, kv)| self.projection.output_widths() == [q, kv, kv])
    }

    pub fn new(
        weights: [Parameter; 3],
        scales: [Parameter; 2],
        head_width: NonZeroUsize,
        epsilon: f32,
        scale_offset: f32,
        dtype: DataType,
    ) -> Result<Self> {
        let [q, k, v] = weights;
        let [qn, kn] = scales;
        let projection = Projection3::separate(
            Linear::new(q, None, dtype)?,
            Linear::new(k, None, dtype)?,
            Linear::new(v, None, dtype)?,
        )?;
        let [q, k, v] = projection.output_widths();
        let width = head_width.get();
        if q == 0
            || k == 0
            || i64::try_from(width).is_err()
            || !q.is_multiple_of(width)
            || !k.is_multiple_of(width)
            || k != v
            || !(q / width).is_multiple_of(k / width)
            || qn.binding().logical_shape != [width]
            || kn.binding().logical_shape != [width]
        {
            return Err(MobiusError::InvalidArgument(
                "normalized QKV requires compatible grouped head widths and a scale per head lane"
                    .into(),
            ));
        }
        let norm = |scale| {
            RmsNorm::new(scale, epsilon, DataType::Float32)?.with_scale_offset(scale_offset)
        };
        Ok(Self {
            projection,
            query_norm: norm(qn)?,
            key_norm: norm(kn)?,
            head_width: width as i64,
            dtype,
        })
    }

    pub fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<ProjectionValues> {
        let p = self.projection.forward(op, x)?;
        let mut normalize = |x: Value, norm: &RmsNorm| {
            let x = op.reshape_to(&x, &[0, 0, -1, self.head_width])?;
            let x = op.cast(&x, DataType::Float32)?;
            let x = norm.forward(op, x)?;
            op.cast(&x, self.dtype)
        };
        let query = normalize(p.query, &self.query_norm)?;
        let key = normalize(p.key, &self.key_norm)?;
        let value = op.reshape_to(&p.value, &[0, 0, -1, self.head_width])?;
        Ok(ProjectionValues { query, key, value })
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        self.build_graph(None, limits)
    }

    pub fn build_with_rotary(&self, rotary: &SplitRotary, limits: Limits) -> Result<Graph> {
        if rotary.width > self.head_width {
            return Err(MobiusError::InvalidArgument(
                "split rotary width exceeds projected head width".into(),
            ));
        }
        self.build_graph(Some(rotary), limits)
    }

    fn build_graph(&self, rotary: Option<&SplitRotary>, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let tokens = graph.symbol("tokens")?;
        let x = graph.input(
            "hidden_states",
            self.dtype,
            vec![batch, tokens, self.projection.input_width().into()],
        )?;
        let positions = rotary
            .map(|_| graph.input("position_ids", DataType::Int64, vec![batch, tokens]))
            .transpose()?;
        let op = &mut graph.ops();
        let p = self.forward(op, x)?;
        let p = if let Some((rotary, positions)) = rotary.zip(positions) {
            rotary.forward(op, p, &positions, self.dtype)?
        } else {
            p
        };
        graph.output("query", &p.query)?;
        graph.output("key", &p.key)?;
        graph.output("value", &p.value)?;
        graph.finish()
    }
}

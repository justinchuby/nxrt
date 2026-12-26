//! Biasless QKV projections with per-head offset RMS normalization.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Linear, Projection3, ProjectionValues, RmsNorm},
};
use nxrt_ir::{DataType, Graph};
use std::num::NonZeroUsize;

pub struct NormalizedQkv {
    projection: Projection3,
    query_norm: RmsNorm,
    key_norm: RmsNorm,
    head_width: i64,
    dtype: DataType,
}

impl NormalizedQkv {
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
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let tokens = graph.symbol("tokens")?;
        let x = graph.input(
            "hidden_states",
            self.dtype,
            vec![batch, tokens, self.projection.input_width().into()],
        )?;
        let p = self.forward(&mut graph.ops(), x)?;
        graph.output("query", &p.query)?;
        graph.output("key", &p.key)?;
        graph.output("value", &p.value)?;
        graph.finish()
    }
}

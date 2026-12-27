//! Portable FP32 tensor policies for first-order denoising.
//! The frontend supplies schedule rows [model_time, input_scale, state_gain,
//! estimate_gain]. Each step reads the unscaled state. No sampler runs in the host.
use super::invalid;
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Value},
};
use nxrt_ir::{Attribute, DataType, Dim, Graph};

const F: DataType = DataType::Float32;

#[derive(Clone, Copy)]
pub enum LatentShape {
    Spatial {
        batch: usize,
        channels: usize,
        height: usize,
        width: usize,
    },
    Packed {
        batch: usize,
        sequence: usize,
        width: usize,
    },
}

impl LatentShape {
    fn extents(self, duplicate: bool) -> Result<Vec<usize>> {
        let mut shape = match self {
            Self::Spatial {
                batch,
                channels,
                height,
                width,
            } => vec![batch, channels, height, width],
            Self::Packed {
                batch,
                sequence,
                width,
            } => vec![batch, sequence, width],
        };
        if duplicate {
            shape[0] = shape[0]
                .checked_mul(2)
                .ok_or_else(|| invalid("guidance batch overflow"))?;
        }
        let n = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| invalid("latent size overflow"))?;
        if n == 0 || n > isize::MAX as usize / 4 {
            return Err(invalid(
                "provide positive latent extents fitting FP32 storage",
            ));
        }
        Ok(shape)
    }
    fn dims(self, duplicate: bool) -> Result<Vec<Dim>> {
        Ok(self
            .extents(duplicate)?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    /// Scale and optionally duplicate the batch. A training timestep can be fractional.
    pub fn prepare(self, limits: Limits, guided: bool, dtype: DataType) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let state = g.input("state", F, self.dims(false)?)?;
        let row = schedule_row(&mut g)?;
        let mut op = g.ops();
        let t = column(&mut op, &row, 0)?;
        let scale = column(&mut op, &row, 1)?;
        let scaled = op.mul(&state, &scale)?;
        let sample = op.cast(&scaled, check_dtype(dtype)?)?;
        let x = if guided {
            op.onnx(
                "Concat",
                &[(&sample).into(), (&sample).into()],
                &[("axis", Attribute::Int(0))],
            )?
        } else {
            sample
        };
        let rows =
            i64::try_from(self.extents(guided)?[0]).map_err(|_| invalid("invalid model batch"))?;
        let time = op.onnx("Expand", &[(&t).into(), Input::Ints(&[rows])], &[])?;
        g.output("sample", &x)?;
        g.output("timestep", &time)?;
        g.finish()
    }

    /// Predictions are ordered as all negative rows then all positive rows.
    pub fn guidance(self, limits: Limits, dtype: DataType) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let pred = g.input("prediction", check_dtype(dtype)?, self.dims(true)?)?;
        let scale = g.input("guidance_scale", F, vec![])?;
        let mut op = g.ops();
        let p = op.cast(&pred, F)?;
        let parts = op.onnx_multi(
            "Split",
            2,
            &[(&p).into()],
            &[
                ("axis", Attribute::Int(0)),
                ("num_outputs", Attribute::Int(2)),
            ],
        )?;
        let diff = op.sub(&parts[1], &parts[0])?;
        let delta = op.mul(&diff, &scale)?;
        let estimate = op.add(&parts[0], &delta)?;
        g.output("estimate", &estimate)?;
        g.finish()
    }

    /// onnx-genai.solver-step@1. For an unguided call use the prediction dtype.
    pub fn solver(self, limits: Limits, estimate_type: DataType) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let shape = self.dims(false)?;
        let x = g.input("state", F, shape.clone())?;
        let dx = g.input("estimate", check_dtype(estimate_type)?, shape)?;
        let row = schedule_row(&mut g)?;
        let mut op = g.ops();
        let a = column(&mut op, &row, 2)?;
        let b = column(&mut op, &row, 3)?;
        let state = op.mul(&x, &a)?;
        let estimate = op.cast(&dx, F)?;
        let update = op.mul(&estimate, &b)?;
        let next = op.add(&state, &update)?;
        g.output("next_state", &next)?;
        g.finish()
    }
}

fn check_dtype(dtype: DataType) -> Result<DataType> {
    if matches!(
        dtype,
        DataType::Float16 | DataType::BFloat16 | DataType::Float32
    ) {
        Ok(dtype)
    } else {
        Err(invalid("expected floating denoiser precision"))
    }
}

fn schedule_row(g: &mut GraphBuilder) -> Result<Value> {
    let n = g.symbol("steps")?;
    let step = g.input("step", DataType::Int64, vec![])?;
    let table = g.input("schedule", F, vec![n, 4.into()])?;
    g.ops()
        .onnx("Gather", &[(&table).into(), (&step).into()], &[])
}
fn column(op: &mut OpBuilder<'_>, row: &Value, index: i64) -> Result<Value> {
    op.onnx("Gather", &[row.into(), Input::I64(index)], &[])
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_session::{InferenceSession, Tensor};
    use std::sync::Arc;
    const LIMITS: Limits = Limits {
        max_nodes: 32,
        max_inline_bytes: 256,
    };
    fn session(g: Graph) -> InferenceSession {
        InferenceSession::builder()
            .model_graph(g, Arc::new(nxrt_loader::WeightStore::new()))
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap()
    }
    #[test]
    fn scheduled_guidance_preserves_batch_and_unscaled_state() {
        let profile = LatentShape::Spatial {
            batch: 2,
            channels: 1,
            height: 1,
            width: 2,
        };
        let mut prep = session(profile.prepare(LIMITS, true, F).unwrap());
        let mut cfg = session(profile.guidance(LIMITS, F).unwrap());
        let mut solver = session(profile.solver(LIMITS, F).unwrap());
        let state = Tensor::from_f32(&[2, 1, 1, 2], &[2., 4., 6., 8.]).unwrap();
        let step = Tensor::from_i64(&[], &[1]).unwrap();
        let table = Tensor::from_f32(&[2, 4], &[99., 1., 1., -1., 23.5, 0.5, 1.5, -0.25]).unwrap();
        let out = prep
            .run(&[("state", &state), ("step", &step), ("schedule", &table)])
            .unwrap();
        assert_eq!(out[0].shape, [4, 1, 1, 2]);
        assert_eq!(out[0].to_vec_f32(), [1., 2., 3., 4., 1., 2., 3., 4.]);
        assert_eq!(out[1].to_vec_f32(), [23.5; 4]);
        let p = Tensor::from_f32(&[4, 1, 1, 2], &[0., 1., 2., 3., 2., 3., 6., 7.]).unwrap();
        let scale = Tensor::from_f32(&[], &[2.]).unwrap();
        let estimate = cfg
            .run(&[("prediction", &p), ("guidance_scale", &scale)])
            .unwrap();
        assert_eq!(estimate[0].to_vec_f32(), [4., 5., 10., 11.]);
        let y = solver
            .run(&[
                ("state", &state),
                ("estimate", &estimate[0]),
                ("step", &step),
                ("schedule", &table),
            ])
            .unwrap();
        assert_eq!(y[0].shape, [2, 1, 1, 2]);
        assert_eq!(y[0].to_vec_f32(), [2., 4.75, 6.5, 9.25]);
    }
    #[test]
    fn packed_unguided_flow_keeps_one_batch() {
        let profile = LatentShape::Packed {
            batch: 1,
            sequence: 2,
            width: 2,
        };
        let state = Tensor::from_f32(&[1, 2, 2], &[1., 2., 3., 4.]).unwrap();
        let step = Tensor::from_i64(&[], &[0]).unwrap();
        let table = Tensor::from_f32(&[1, 4], &[0.75, 1., 1., -0.5]).unwrap();
        let out = session(profile.prepare(LIMITS, false, F).unwrap())
            .run(&[("state", &state), ("step", &step), ("schedule", &table)])
            .unwrap();
        assert_eq!(out[0].shape, [1, 2, 2]);
        assert_eq!(out[1].to_vec_f32(), [0.75]);
        let y = session(profile.solver(LIMITS, F).unwrap())
            .run(&[
                ("state", &state),
                ("estimate", &out[0]),
                ("step", &step),
                ("schedule", &table),
            ])
            .unwrap();
        assert_eq!(y[0].to_vec_f32(), [0.5, 1., 1.5, 2.]);
        assert!(
            LatentShape::Packed {
                batch: usize::MAX,
                sequence: 1,
                width: 1
            }
            .guidance(LIMITS, F)
            .is_err()
        );
    }
}

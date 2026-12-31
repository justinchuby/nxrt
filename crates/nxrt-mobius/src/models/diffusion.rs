//! Source-neutral conditioning modules for spatial and transformer denoisers.
mod attention;
pub mod cascade;
pub mod conditioned_pyramid;
pub use attention::{ContextBlock, EncoderContext, RasterProjection, SpatialTransformer};
mod residual;
use super::absolute_seq2seq::unsqueeze;
use crate::{
    MobiusError, Result,
    builder::{Module, OpBuilder, Value},
    nn::{Activation, Linear},
};
use nxrt_ir::{Attribute, DataType, TensorData};
pub use residual::{GroupNorm, ResidualBlock, ResidualConvs, SpatialContext};

fn invalid(reason: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("diffusion conditioning: {reason}"))
}

/// Store a single copy of each phase table, independent of batch size.
fn phase_tables(
    op: &mut OpBuilder<'_>,
    dtype: DataType,
    batch: usize,
    sequence: usize,
    width: usize,
    [cos, sin]: [Vec<u8>; 2],
) -> Result<[Value; 2]> {
    use crate::builder::Input;
    let mut cache = |bytes| -> Result<Value> {
        let tensor = TensorData::from_raw(DataType::Float32, vec![1, sequence, width / 2], bytes);
        let v = op.constant(&tensor)?;
        let v = op.cast(&v, dtype)?;
        if batch == 1 {
            return Ok(v);
        }
        op.onnx(
            "Expand",
            &[
                (&v).into(),
                Input::Ints(&[batch as i64, sequence as i64, (width / 2) as i64]),
            ],
            &[],
        )
    };
    Ok([cache(cos)?, cache(sin)?])
}

/// Project FP32 coordinates [batch] to a bank of sinusoidal features.
/// Coordinates are actual noise levels or timesteps, independent of loop indices.
pub struct TimeFeatures {
    pub width: usize,
    pub frequency_shift: f32,
    pub max_period: f32,
    pub cosine_first: bool,
}

impl Module for TimeFeatures {
    type Inputs = Value;
    type Outputs = Value;

    fn forward(&self, op: &mut OpBuilder<'_>, timestep: Value) -> Result<Value> {
        if !op
            .type_info(&timestep)?
            .is_some_and(|info| info.dtype == DataType::Float32 && info.shape.len() == 1)
        {
            return Err(invalid(
                "expected one Float32 noise coordinate per batch row; supply a rank-one tensor",
            ));
        }
        let half = self.width / 2;
        let denominator = half as f32 - self.frequency_shift;
        if half == 0
            || !self.width.is_multiple_of(2)
            || !denominator.is_finite()
            || denominator <= 0.0
            || !self.max_period.is_finite()
            || self.max_period <= 1.0
        {
            return Err(invalid(format!(
                "expected positive even width, finite shift below half width and period above one, got {}, {} and {}; check the time embedding profile",
                self.width, self.frequency_shift, self.max_period
            )));
        }
        // The token refiner and the denoiser can consume the same noise
        // coordinate. Share the bank only for an identical Fourier profile.
        let mut key = b"diffusion/time/".to_vec();
        key.extend_from_slice(&self.width.to_le_bytes());
        key.extend_from_slice(&self.frequency_shift.to_le_bytes());
        key.extend_from_slice(&self.max_period.to_le_bytes());
        key.push(u8::from(self.cosine_first));
        let (_, features) = op.memo_pair(&timestep, key, |op| {
            op.check_inline_budget(half.checked_mul(size_of::<f32>()).ok_or_else(|| {
                invalid("frequency byte count overflow; reduce the time embedding width")
            })?)?;
            let decay = -self.max_period.ln();
            let bytes = (0..half)
                .flat_map(|index| (decay * index as f32 / denominator).exp().to_le_bytes())
                .collect();
            let frequencies =
                op.constant(&TensorData::from_raw(DataType::Float32, vec![half], bytes))?;
            let t = op.memo_value(&timestep, b"time.column".to_vec(), |op| {
                unsqueeze(op, &timestep, &[1])
            })?;
            let phase = op.mul(&t, &frequencies)?;
            let sin = op.unary("Sin", &phase)?;
            let cos = op.unary("Cos", &phase)?;
            let (a, b) = if self.cosine_first {
                (cos, sin)
            } else {
                (sin, cos)
            };
            let features = op.onnx(
                "Concat",
                &[(&a).into(), (&b).into()],
                &[("axis", Attribute::Int(1))],
            )?;
            Ok((phase, features))
        })?;
        Ok(features)
    }
}

/// Project the feature bank into the residual conditioning width.
pub struct TimeEmbedding {
    pub features: TimeFeatures,
    pub input: Linear,
    pub output: Linear,
    pub dtype: DataType,
}
impl Module for TimeEmbedding {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, timestep: Value) -> Result<Value> {
        if self.input.input_width() != self.features.width
            || self.input.output_width() != self.output.input_width()
        {
            return Err(invalid(
                "time embedding projections do not join; check frequency width and both original matrices",
            ));
        }
        let features = self.features.forward(op, timestep)?;
        let features = op.position_cast(&features, self.dtype)?;
        let hidden = self.input.forward(op, features)?;
        let activated = Activation::Silu.forward(op, hidden)?;
        self.output.forward(op, activated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{GraphBuilder, Limits};
    use nxrt_session::{InferenceSession, Tensor};
    use std::sync::Arc;

    fn build(features: TimeFeatures, max_inline_bytes: usize) -> Result<nxrt_ir::Graph> {
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 32,
            max_inline_bytes,
        });
        let batch = graph.symbol("batch")?;
        let x = graph.input("time", DataType::Float32, vec![batch])?;
        let embedding = features.forward(&mut graph.ops(), x)?;
        graph.output("features", &embedding)?;
        graph.finish()
    }

    #[test]
    fn time_features_match_batched_fractional_reference() {
        // diffusers 0.35.2 get_timestep_embedding, PyTorch 2.8.0 CPU.
        for (cosine_first, frequency_shift, reference) in [
            (
                true,
                0.,
                [
                    0.98024267, -0.8205595, 0.9305076, 0.99929696, -0.1977988, -0.5715611,
                    0.36627254, 0.03749121,
                ],
            ),
            (
                false,
                1.,
                [
                    -0.1977988,
                    0.98561865,
                    0.08070344,
                    0.00374999,
                    0.98024267,
                    -0.16898473,
                    0.99673814,
                    0.99999297,
                ],
            ),
        ] {
            let graph = build(
                TimeFeatures {
                    width: 8,
                    max_period: 10_000.,
                    cosine_first,
                    frequency_shift,
                },
                256,
            )
            .unwrap();
            let mut session = InferenceSession::builder()
                .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
                .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
                .build()
                .unwrap();
            let input = Tensor::from_f32(&[2], &[0., 37.5]).unwrap();
            let out = session.run(&[("time", &input)]).unwrap();
            assert_eq!(out[0].shape, [2, 8]);
            let values = out[0].to_vec_f32();
            for (i, &x) in values[..8].iter().enumerate() {
                assert_eq!(x, if (i < 4) == cosine_first { 1. } else { 0. });
            }
            for (&x, y) in values[8..].iter().zip(reference) {
                assert!((x - y).abs() < 2e-6, "actual {x}, expected {y}");
            }
        }
    }

    #[test]
    fn time_mlp_keeps_original_half_matrices_and_uses_transposed_gemm() -> Result<()> {
        use crate::{builder::Parameter, component::TensorBinding};
        let linear = |name: &str, dims: Vec<usize>| {
            Linear::new(
                Parameter::new(TensorBinding {
                    name: name.into(),
                    storage_dtype: DataType::Float16,
                    storage_shape: dims.clone(),
                    logical_shape: dims,
                    packed_format: None,
                }),
                None,
                DataType::Float16,
            )
        };
        let module = TimeEmbedding {
            features: TimeFeatures {
                width: 8,
                frequency_shift: 0.,
                max_period: 10000.,
                cosine_first: true,
            },
            input: linear("up", vec![16, 8])?,
            output: linear("down", vec![12, 16])?,
            dtype: DataType::Float16,
        };
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 32,
            max_inline_bytes: 256,
        });
        let t = graph.input("t", DataType::Float32, vec![2.into()])?;
        let y = module.forward(&mut graph.ops(), t)?;
        graph.output("time_embedding", &y)?;
        let graph = graph.finish()?;
        let linear: Vec<_> = graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Gemm")
            .collect();
        assert_eq!(linear.len(), 2);
        assert!(
            linear
                .iter()
                .all(|n| n.attr("transB").and_then(Attribute::as_int) == Some(1))
        );
        assert!(
            !graph
                .nodes()
                .values()
                .any(|n| matches!(n.op_type.as_str(), "Transpose" | "MatMul"))
        );
        Ok(())
    }

    #[test]
    fn invalid_frequency_geometry_and_budgets_fail_before_allocation() {
        for (width, frequency_shift, max_period) in [
            (0, 0., 10000.),
            (7, 0., 10000.),
            (8, 4., 10000.),
            (8, 0., f32::NAN),
            (usize::MAX - 1, 0., 10000.),
            (512, 0., 10000.),
        ] {
            assert!(
                build(
                    TimeFeatures {
                        width,
                        frequency_shift,
                        max_period,
                        cosine_first: true
                    },
                    128
                )
                .is_err()
            );
        }
    }
}

mod temporal;
pub use attention::MotionTransformer;
pub use temporal::{TemporalAttention, TemporalBlock, TemporalResidual};
pub mod flow;
pub mod policy;
#[cfg(test)]
mod spatial_tests;

mod unet;
pub use unet::{
    ClipLayout, ConditionalUnet, ConditionedLayer, ControlEmbedding, ControlNet, ResolutionStage,
    UnetAttention, UnetEncoder,
};

mod decoder;
pub mod volume;
pub use decoder::{DecoderStage, EncoderStage, LatentDecoder, LatentEncoder};
pub mod audio;
pub mod patch;
pub mod waveform;

/// Project then optionally normalize across the complete packed width.
pub struct StreamAttention {
    pub projection: super::spatial_prompt_encoder::PromptAttention,
    pub norms: Option<[crate::nn::RmsNorm; 2]>,
}

impl StreamAttention {
    fn project(&self, op: &mut OpBuilder<'_>, x: Value, source: Value) -> Result<[Value; 3]> {
        let p = &self.projection;
        let mut q = p.query.forward(op, x)?;
        let mut k = p.key.forward(op, source.clone())?;
        let v = p.value.forward(op, source)?;
        // These norms span all heads before the split.
        if let Some([qn, kn]) = &self.norms {
            q = qn.forward(op, q)?;
            k = kn.forward(op, k)?;
        }
        Ok([q, k, v])
    }
}

use crate::functional::{SdpaLayout, SdpaOptions, sdpa_with_window};
fn attend(
    op: &mut OpBuilder<'_>,
    q: &Value,
    k: &Value,
    v: &Value,
    heads: usize,
    kv: usize,
    window: Option<[usize; 2]>,
) -> Result<Value> {
    sdpa_with_window(
        op,
        q,
        k,
        v,
        SdpaOptions {
            layout: SdpaLayout::Packed {
                query_heads: heads as i64,
                kv_heads: kv as i64,
            },
            mask: None,
            scale: None,
            right_aligned_causal: None,
        },
        window,
    )
}

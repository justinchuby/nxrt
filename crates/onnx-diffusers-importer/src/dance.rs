//! Unconditional audio has no text tower, tokenizer or latent autoencoder.
use super::*;
use nxrt_ir::{Attribute, DataType};
use nxrt_loader::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::{GraphBuilder, Input, Limits as GraphLimits, OpBuilder, Value as Tensor},
    models::{
        diffusion::{
            GroupNorm, SpatialContext,
            waveform::{WaveConv, WaveResidual, resample},
        },
        spatial_prompt_encoder::PromptAttention,
    },
};
use spatial::{Bindings, SourceProfile};
use std::sync::Arc;

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct Config {
    _class_name: String,
    _diffusers_version: Option<String>,
    block_out_channels: Vec<usize>,
    down_block_types: Vec<String>,
    up_block_types: Vec<String>,
    mid_block_type: String,
    sample_rate: usize,
    sample_size: usize,
    in_channels: usize,
    out_channels: usize,
    extra_in_channels: usize,
    flip_sin_to_cos: bool,
    time_embedding_type: String,
    use_timestep_embedding: bool,
    freq_shift: Option<f64>,
    downsample_each_block: Option<bool>,
    out_block_type: Option<String>,
    #[serde(rename = "norm_num_groups")]
    _groups: Option<usize>,
    #[serde(rename = "act_fn")]
    _activation: Option<String>,
    #[serde(rename = "layers_per_block")]
    _layers: Option<usize>,
}
impl SourceProfile for Config {}

#[derive(Debug)]
pub struct DanceDiffusion {
    unet: Component,
    config: Config,
}

pub fn inspect_dance_diffusion(root: &Path, limits: Limits) -> Result<DanceDiffusion> {
    let (unet, scheduler) = read_unet_pair(
        root,
        limits,
        "DanceDiffusionPipeline",
        "UNet1DModel",
        "IPNDMScheduler",
    )?;
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Solver {
        _class_name: String,
        _diffusers_version: Option<String>,
        num_train_timesteps: usize,
        trained_betas: Option<Value>,
    }
    let solver: Solver =
        serde_json::from_value(scheduler.config).context("scheduler/scheduler_config.json")?;
    ensure!(
        solver.num_train_timesteps > 0 && solver.trained_betas.is_none(),
        "IPNDM requires positive training length and analytic betas"
    );
    let c: Config = serde_json::from_value(unet.config.clone()).context("unet/config.json")?;
    let n = c.block_out_channels.len();
    ensure!(
        (1..=20).contains(&n)
            && c.down_block_types.len() == n
            && c.up_block_types.len() == n
            && c.mid_block_type == "UNetMidBlock1D",
        "unet/config.json requires paired waveform stages and UNetMidBlock1D"
    );
    ensure!(
        c.sample_rate > 0
            && (1..=64).contains(&c.in_channels)
            && c.in_channels == c.out_channels
            && c.sample_size.is_multiple_of(1 << n)
            && c.sample_size >> n >= 3
            && c.sample_size <= i32::MAX as usize,
        "invalid sample rate, channels or sample_size for {n} downsamplers. Supply equal audio widths and at least three bottleneck samples"
    );
    ensure!(
        c.extra_in_channels == 16
            && c.time_embedding_type == "fourier"
            && !c.use_timestep_embedding
            && c.out_block_type.is_none()
            && !c.downsample_each_block.unwrap_or(false)
            && c.freq_shift.unwrap_or_default() == 0.,
        "expected direct 16-channel Fourier conditioning and waveform output"
    );
    for (i, &width) in c.block_out_channels.iter().enumerate() {
        let down = c.down_block_types[i].as_str();
        let up = c.up_block_types[n - 1 - i].as_str();
        ensure!(
            width > 0
                && width <= 65536
                && if i == 0 {
                    down == "DownBlock1DNoSkip" && up == "UpBlock1DNoSkip"
                } else {
                    matches!(down, "DownBlock1D" | "AttnDownBlock1D")
                        && matches!(up, "UpBlock1D" | "AttnUpBlock1D")
                },
            "invalid waveform level {i}: {down}/{up} with {width} channels"
        );
    }
    Ok(DanceDiffusion { unet, config: c })
}

impl DanceDiffusion {
    pub fn sample_rate(&self) -> usize {
        self.config.sample_rate
    }
    pub fn sample_size(&self) -> usize {
        self.config.sample_size
    }
    pub fn channels(&self) -> usize {
        self.config.in_channels
    }

    pub(super) fn alignment(&self) -> usize {
        1 << self.config.block_out_channels.len()
    }

    pub fn import_unet(
        &self,
        weight_limits: WeightLimits,
        limits: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        self.build_unet(weight_limits, limits, admission, false)
    }

    pub(super) fn build_unet(
        &self,
        weight_limits: WeightLimits,
        limits: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
        dynamic: bool,
    ) -> Result<ComponentGraph> {
        let inspected = self
            .unet
            .inspect_weights(Role::Denoiser, None, weight_limits)?;
        let b = Bindings::new(&self.config, &inspected)?;
        ensure!(
            b.dtype == DataType::Float32,
            "waveform reference graph requires original F32 weights"
        );
        let mut g = GraphBuilder::new(limits);
        let samples = if dynamic {
            g.symbol("padded_samples")?
        } else {
            self.sample_size().into()
        };
        let sample = g.input(
            "sample",
            b.dtype,
            vec![1.into(), self.channels().into(), samples],
        )?;
        let time = g.input("time", b.dtype, vec![])?;
        let out = b.wave(&mut g.ops(), &sample, &time, dynamic)?;
        g.output("prediction", &out)?;
        b.finish(g.finish()?, inspected, admission)
    }
}

impl Bindings<'_, Config> {
    fn wave(
        &self,
        op: &mut OpBuilder<'_>,
        sample: &Tensor,
        t: &Tensor,
        dynamic: bool,
    ) -> Result<Tensor> {
        let c = self.config;
        let freq = op.parameter(&self.parameter("time_proj.weight".into(), &[8])?)?;
        let phase = op.mul(t, &freq)?;
        let phase = op.onnx(
            "Mul",
            &[(&phase).into(), Input::F32(std::f32::consts::TAU)],
            &[],
        )?;
        let sin = op.unary("Sin", &phase)?;
        let cos = op.unary("Cos", &phase)?;
        let cat = |op: &mut OpBuilder<'_>, x: &Tensor, y: &Tensor, axis| {
            op.onnx(
                "Concat",
                &[x.into(), y.into()],
                &[("axis", Attribute::Int(axis))],
            )
        };
        let (a, b) = if c.flip_sin_to_cos {
            (&cos, &sin)
        } else {
            (&sin, &cos)
        };
        let emb = cat(op, a, b, 0)?;
        let emb = op.onnx("Reshape", &[(&emb).into(), Input::Ints(&[1, 16, 1])], &[])?;
        let emb = if dynamic {
            let length = op.onnx("Shape", &[sample.into()], &[("start", Attribute::Int(2))])?;
            let target = op.onnx(
                "Concat",
                &[Input::Ints(&[1, 16]), (&length).into()],
                &[("axis", Attribute::Int(0))],
            )?;
            op.onnx("Expand", &[(&emb).into(), (&target).into()], &[])?
        } else {
            op.onnx(
                "Expand",
                &[(&emb).into(), Input::Ints(&[1, 16, c.sample_size as i64])],
                &[],
            )?
        };
        let mut x = cat(op, sample, &emb, 1)?;
        let mut ch = c.in_channels + c.extra_in_channels;
        let mut skips = Vec::new();
        let filter = |op: &mut OpBuilder<'_>, x: &Tensor, n: &str, ch, up| -> Result<_> {
            let side = if up { "up" } else { "down" };
            Ok(resample(
                op,
                x,
                &self.parameter(format!("{n}.{side}.kernel"), &[8])?,
                ch,
                up,
            )?)
        };
        for (i, &out) in c.block_out_channels.iter().enumerate() {
            let n = format!("down_blocks.{i}");
            if i > 0 {
                x = filter(op, &x, &n, ch, false)?;
            }
            x = self.wave_stack(
                op,
                x,
                &n,
                [ch, out, out],
                c.down_block_types[i].starts_with("Attn"),
                false,
            )?;
            skips.push(x.clone());
            ch = out;
        }
        x = filter(op, &x, "mid_block", ch, false)?;
        x = self.wave_stack(op, x, "mid_block", [ch, ch, ch], true, false)?;
        x = filter(op, &x, "mid_block", ch, true)?;
        for (i, skip) in skips.into_iter().rev().enumerate() {
            let n = format!("up_blocks.{i}");
            let level = c.block_out_channels.len() - 1 - i;
            let out = if level == 0 {
                c.out_channels
            } else {
                c.block_out_channels[level - 1]
            };
            x = cat(op, &x, &skip, 1)?;
            x = self.wave_stack(
                op,
                x,
                &n,
                [2 * ch, ch, out],
                c.up_block_types[i].starts_with("Attn"),
                level == 0,
            )?;
            if level != 0 {
                x = filter(op, &x, &n, out, true)?;
            }
            ch = out;
        }
        Ok(x)
    }

    fn wave_stack(
        &self,
        op: &mut OpBuilder<'_>,
        mut x: Tensor,
        stage: &str,
        [mut input, mid, out]: [usize; 3],
        attn: bool,
        last: bool,
    ) -> Result<Tensor> {
        let ctx = SpatialContext {
            tensors: &self.tensors,
            dtype: self.dtype,
        };
        let count = if stage == "mid_block" { 6 } else { 3 };
        for i in 0..count {
            let n = format!("{stage}.resnets.{i}");
            let width = if i + 1 == count { out } else { mid };
            let conv = |name: &str, shape: [usize; 3], bias: bool| -> Result<WaveConv> {
                Ok(WaveConv {
                    weight: self.parameter(format!("{n}.{name}.weight"), &shape)?,
                    bias: bias
                        .then(|| self.parameter(format!("{n}.{name}.bias"), &shape[..1]))
                        .transpose()?,
                })
            };
            let norm = |name: &str| GroupNorm {
                scale: format!("{name}.weight"),
                bias: format!("{name}.bias"),
                groups: 1,
                epsilon: 1e-5,
            };
            let attention = if attn {
                let a = format!("{stage}.attentions.{i}");
                let linear = |key| self.linear(&format!("{a}.{key}"), width, width, true);
                Some((
                    norm(&format!("{a}.group_norm")),
                    PromptAttention {
                        query: linear("query")?,
                        key: linear("key")?,
                        value: linear("value")?,
                        output: linear("proj_attn")?,
                    },
                    width / 32,
                ))
            } else {
                None
            };
            x = WaveResidual {
                projection: (input != width)
                    .then(|| conv("conv_skip", [width, input, 1], false))
                    .transpose()?,
                first: conv("conv_1", [mid, input, 5], true)?,
                first_norm: norm(&format!("{n}.group_norm_1")),
                second: conv("conv_2", [width, mid, 5], true)?,
                second_norm: (!(last && i + 1 == count))
                    .then(|| norm(&format!("{n}.group_norm_2"))),
                attention,
            }
            .forward(op, &ctx, &x)?;
            input = width;
        }
        Ok(x)
    }
}

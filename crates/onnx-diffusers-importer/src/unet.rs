//! Bind an original conditional UNet checkpoint to a portable prediction graph.
use super::*;
use crate::spatial::port_cast;
use nxrt_ir::{Attribute, DataType, Graph};
use nxrt_loader::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::{GraphBuilder, Limits as GraphLimits, Module},
    models::diffusion::*,
    nn::Activation,
};
use std::sync::Arc;
mod audio;
mod cascade;
pub use cascade::StableCascade;
mod kandinsky;
mod lite;
pub use audio::AudioUnet;
pub use kandinsky::Kandinsky3;
pub use lite::DreamLite;
mod bind;
mod config;
mod control;
use crate::spatial::{Bindings, SpatialProfile};
use config::Config;

pub type UnetGraph = ComponentGraph;
impl Config {
    fn video_profile(&self) -> Option<VideoUnet> {
        self.motion
            .as_ref()
            .map(|m| m.geometry)
            .or_else(|| self.temporal.as_ref().map(|t| t.geometry))
    }
}
impl crate::spatial::SourceProfile for Config {
    fn compute_dtype(&self, stored: DataType) -> DataType {
        if self.lite.is_some()
            || self.audio.is_some()
            || self
                .video_profile()
                .is_some_and(|v| matches!(v.compute, VideoCompute::Float32))
        {
            DataType::Float32
        } else {
            stored
        }
    }
}
impl SpatialProfile for Config {
    fn groups(&self) -> usize {
        self.groups
    }
    fn epsilon(&self) -> f32 {
        self.eps
    }
    fn time_width(&self) -> Option<usize> {
        Some(self.time)
    }
}

fn features(width: usize) -> TimeFeatures {
    TimeFeatures {
        width,
        frequency_shift: 0.,
        max_period: 10000.,
        cosine_first: true,
    }
}

impl Inventory {
    /// Build and validate before mapping the original files. The caller supplies
    /// one timestep per sample and precomputed text encoder states.
    pub fn import_unet(
        &self,
        variant: Option<&str>,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<UnetGraph> {
        self.unet_with_layout(variant, limits, budget, admission, None, None)
    }

    pub(super) fn unet_with_layout(
        &self,
        variant: Option<&str>,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
        layout: Option<[std::num::NonZeroUsize; 2]>,
        ports: Option<DataType>,
    ) -> Result<UnetGraph> {
        let mut config = Config::parse(self).context("unet/config.json")?;
        config.frame_layout = layout;
        let inspected = self.inspect_weights(Role::Denoiser, variant, limits)?;
        let bindings = Bindings::new(&config, &inspected)?;
        let graph = bindings.graph(budget, ports.unwrap_or(bindings.dtype))?;
        bindings.finish(graph, inspected, admission)
    }
}

impl Bindings<'_, Config> {
    fn text_time(
        &self,
        g: &mut GraphBuilder,
        b: nxrt_ir::Dim,
        ports: DataType,
    ) -> Result<Option<nxrt_mobius::builder::Value>> {
        let c = self.config;
        let dtype = self.dtype;
        Ok(if let Some((dim, pooled)) = c.extra {
            let p = g.input("text_embeds", ports, vec![b, pooled.into()])?;
            let ids = g.input("time_ids", DataType::Float32, vec![b, 6.into()])?;
            let mut op = g.ops();
            let p = port_cast(&mut op, p, ports, dtype)?;
            let flat = op.reshape_to(&ids, &[-1])?;
            let f = features(dim).forward(&mut op, flat)?;
            let rows = op.reshape_to(&f, &[-1, i64::try_from(6 * dim)?])?;
            let rows = op.cast(&rows, dtype)?;
            let joined = op.onnx(
                "Concat",
                &[(&p).into(), (&rows).into()],
                &[("axis", Attribute::Int(1))],
            )?;
            let proj = self
                .linear("add_embedding.linear_1", pooled + 6 * dim, c.time, true)?
                .forward(&mut op, joined)?;
            let active = Activation::Silu.forward(&mut op, proj)?;
            Some(
                self.linear("add_embedding.linear_2", c.time, c.time, true)?
                    .forward(&mut op, active)?,
            )
        } else {
            None
        })
    }
    fn graph(&self, budget: GraphLimits, ports: DataType) -> Result<Graph> {
        self.prediction_graph(budget, ports, false)
    }

    fn prediction_graph(
        &self,
        budget: GraphLimits,
        ports: DataType,
        controlled: bool,
    ) -> Result<Graph> {
        let model = self.model()?;
        let c = self.config;
        let dtype = self.dtype;
        let mut g = GraphBuilder::new(budget);
        let b = if let Some([groups, frames]) = c.frame_layout {
            groups
                .get()
                .checked_mul(frames.get())
                .context("video batch overflow")?
                .into()
        } else {
            g.symbol("batch")?
        };
        let h = g.symbol("height")?;
        let w = g.symbol("width")?;

        let x = g.input("sample", ports, vec![b, c.channels.into(), h, w])?;
        let t = g.input("timestep", DataType::Float32, vec![b])?;
        let text = if let Some(cross) = c.cross {
            let seq = g.symbol("sequence")?;
            Some(g.input("encoder_hidden_states", ports, vec![b, seq, cross.into()])?)
        } else {
            None
        };
        let extra = self.text_time(&mut g, b, ports)?;
        // Keep the scheduler and text towers independent of checkpoint storage.
        let x = port_cast(&mut g.ops(), x, ports, dtype)?;
        let text = text
            .map(|v| port_cast(&mut g.ops(), v, ports, dtype))
            .transpose()?;
        let ctx = SpatialContext {
            tensors: &self.tensors,
            dtype,
        };
        let residuals = controlled
            .then(|| control::ports(&mut g, c, dtype, b, h, w))
            .transpose()?;
        let context = text.as_ref().map(EncoderContext::from);
        let out = model.forward_conditioned(
            &mut g.ops(),
            &ctx,
            &x,
            t,
            context.as_slice(),
            extra.as_ref(),
            residuals.as_deref(),
        )?;
        let out = port_cast(&mut g.ops(), out, dtype, ports)?;
        g.output("noise_pred", &out)?;
        Ok(g.finish()?)
    }
}

pub(super) fn pixel(
    component: &Component,
    size: [usize; 2],
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<(UnetGraph, std::num::NonZeroUsize)> {
    let config = Config::pixel(&component.config).context("unet/config.json")?;
    let alignment = std::num::NonZeroUsize::new(1 << (config.widths.len() - 1))
        .context("invalid UNet resolution count")?;
    ensure!(
        size.iter().all(|axis| axis.is_multiple_of(alignment.get())),
        "sample_size {size:?} must divide evenly across UNet downsampling levels"
    );
    let inspected = component.inspect_weights(Role::Denoiser, None, limits)?;
    let bindings = Bindings::new(&config, &inspected)?;
    let model = bindings.finish(
        bindings.graph(budget, bindings.dtype)?,
        inspected,
        admission,
    )?;
    Ok((model, alignment))
}

fn check_geometry(dims: &[usize]) -> Result<()> {
    ensure!(
        dims.iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .is_some_and(|n| n > 0 && i64::try_from(n).is_ok()),
        "invalid U-Net dimensions {dims:?}"
    );
    Ok(())
}

/// Internal arithmetic for a video U-Net. Graph ports remain FP32.
#[derive(Clone, Copy)]
pub enum VideoCompute {
    /// Use the original tensor precision throughout the denoiser.
    Checkpoint,
    /// Promote weights at graph execution for FP32 inference.
    Float32,
}

/// Fixed clip geometry. The motion model accepts per-frame encoder states.
#[derive(Clone, Copy)]
pub struct VideoUnet {
    pub compute: VideoCompute,
    pub batch: usize,
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub tokens: usize,
}
#[derive(Clone, Copy, PartialEq)]
enum VideoLayout {
    Clip,
    FrameBatch,
    DynamicFrames,
}

impl VideoUnet {
    pub fn import_motion(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<UnetGraph> {
        let source = Component::read(dir.into(), Role::Denoiser, "UNetMotionModel".into(), config)?;
        self.build(source, limits, budget, admission, VideoLayout::Clip)
    }

    pub(crate) fn motion_frames(
        self,
        dir: &Path,
        options: &TokenPipelineOptions,
        admission: Arc<dyn ExternalMappingAdmission>,
        inventory: &Inventory,
        dynamic: bool,
    ) -> Result<(UnetGraph, usize)> {
        let source = Component::read_one_of(
            dir.into(),
            Role::Denoiser,
            &["UNetMotionModel", "MotionAdapter"],
            options.config_limits,
        )?;
        let limits = options.weight_limits;
        let (config, weights) = if source.class == "MotionAdapter" {
            let config = Config::with_adapter(inventory, &source.config, self)?;
            let base = inventory.inspect_weights(Role::Denoiser, None, limits)?;
            let adapter = source.inspect_weights(Role::Denoiser, None, limits)?;
            for (set, temporal) in [(&base, false), (&adapter, true)] {
                for (key, _) in set.tensors() {
                    ensure!(
                        key.contains(".motion_modules.") == temporal,
                        "unexpected tensor {key} in {}, check UNet and MotionAdapter ownership",
                        if temporal {
                            "MotionAdapter"
                        } else {
                            "base UNet"
                        }
                    );
                }
            }
            (config, base.join_disjoint(adapter)?)
        } else {
            let config = Config::motion(&source.config, self, inventory)?;
            ensure!(
                config.output_channels == config.channels,
                "motion output channels must match the base VAE"
            );
            (
                config,
                source.inspect_weights(Role::Denoiser, None, limits)?,
            )
        };
        let capacity = config
            .motion
            .as_ref()
            .context("missing motion blocks")?
            .capacity
            .min(4096);
        let layout = if dynamic {
            VideoLayout::DynamicFrames
        } else {
            VideoLayout::FrameBatch
        };
        Ok((
            self.build_bound(config, weights, options.graph_limits, admission, layout)?,
            capacity,
        ))
    }
    /// Image-conditioned video with per-clip context and additional time IDs.
    pub fn import_spatio_temporal(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<UnetGraph> {
        let source = Component::read(
            dir.into(),
            Role::Denoiser,
            "UNetSpatioTemporalConditionModel".into(),
            config,
        )?;
        self.build(source, limits, budget, admission, VideoLayout::Clip)
    }
    fn build(
        self,
        source: Component,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
        layout: VideoLayout,
    ) -> Result<UnetGraph> {
        ensure!((1..=65536).contains(&self.frames), "invalid frame count");
        let c = Config::video(&source.config, self)?;
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        self.build_bound(c, inspected, budget, admission, layout)
    }

    fn build_bound(
        self,
        c: Config,
        inspected: nxrt_loader::InspectedSafeTensors,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
        layout: VideoLayout,
    ) -> Result<UnetGraph> {
        let Self {
            batch,
            frames,
            height,
            width,
            tokens,
            ..
        } = self;
        let cross = c.cross.context("missing context width")?;
        check_geometry(&[
            batch,
            frames,
            height,
            width,
            c.channels.max(c.output_channels),
        ])?;
        check_geometry(&[batch, frames, tokens, cross])?;
        let bindings = Bindings::new(&c, &inspected)?;
        let dtype = bindings.dtype;
        let mut g = GraphBuilder::new(budget);
        let svd = c.temporal.is_some();
        let [first, second] = if svd {
            [frames, c.channels]
        } else {
            [c.channels, frames]
        };
        let flat = layout != VideoLayout::Clip;
        let dynamic = layout == VideoLayout::DynamicFrames;
        let rows = if dynamic {
            g.symbol("frame_rows")?
        } else if flat {
            (batch * frames).into()
        } else {
            batch.into()
        };
        let dims = if dynamic {
            vec![
                rows,
                c.channels.into(),
                g.symbol("height")?,
                g.symbol("width")?,
            ]
        } else if flat {
            vec![rows, c.channels.into(), height.into(), width.into()]
        } else {
            vec![
                rows,
                first.into(),
                second.into(),
                height.into(),
                width.into(),
            ]
        };
        let sample = g.input("sample", DataType::Float32, dims)?;
        // SDXL text-time conditioning has one row per frame and guidance
        // group. Broadcast the shared noise timestep before adding those rows.
        let shared_step = dynamic || c.extra.is_some();
        let times = if dynamic {
            g.symbol("frames")?
        } else if shared_step {
            frames.into()
        } else {
            rows
        };
        let step = g.input("timestep", DataType::Float32, vec![times])?;
        let contexts = if flat || svd {
            rows
        } else {
            (batch * frames).into()
        };
        let text = g.input(
            "encoder_hidden_states",
            DataType::Float32,
            vec![contexts, tokens.into(), cross.into()],
        )?;
        let mut model = bindings.model()?;
        if shared_step {
            model.clips = Some(ClipLayout::SharedStep);
        }
        let extra = if let Some(time) = &c.temporal {
            Some(bindings.time_ids(&mut g, "added_time_ids", batch, time.dim, time.ids)?)
        } else {
            bindings.text_time(&mut g, rows, DataType::Float32)?
        };
        let mut op = g.ops();
        // Keep the public clip and conditioning ports in FP32.
        let sample = op.cast(&sample, dtype)?;
        let text = op.cast(&text, dtype)?;
        // The spatial scheduler repeats a scalar time across the frame batch.
        // Motion blocks take one time per clip and expand it internally.
        let step = if flat && !shared_step {
            use nxrt_mobius::builder::Input;
            let times = op.reshape_to(&step, &[batch as i64, frames as i64])?;
            op.onnx(
                "Gather",
                &[(&times).into(), Input::I64(0)],
                &[("axis", Attribute::Int(1))],
            )?
        } else {
            step
        };
        let x = if flat {
            sample
        } else {
            let clip = if svd {
                sample
            } else {
                op.transpose(&sample, &[0, 2, 1, 3, 4])?
            };
            op.reshape_to(&clip, &[-1, c.channels as i64, height as i64, width as i64])?
        };
        let ctx = SpatialContext {
            tensors: &bindings.tensors,
            dtype,
        };
        let out = model.forward(&mut op, &ctx, &x, step, Some(&text), extra.as_ref())?;
        let out = if flat {
            out
        } else {
            let out = op.reshape_to(
                &out,
                &[
                    batch as i64,
                    frames as i64,
                    c.output_channels as i64,
                    height as i64,
                    width as i64,
                ],
            )?;
            if svd {
                out
            } else {
                op.transpose(&out, &[0, 2, 1, 3, 4])?
            }
        };
        let out = op.cast(&out, DataType::Float32)?;
        g.output("noise_pred", &out)?;
        bindings.finish(g.finish()?, inspected, admission)
    }
}

fn masked_context(
    g: &mut GraphBuilder,
    suffix: &str,
    batch: usize,
    tokens: usize,
    width: usize,
) -> Result<(nxrt_mobius::builder::Value, nxrt_mobius::builder::Value)> {
    use nxrt_mobius::builder::Input;
    let dtype = DataType::Float32;
    let states = g.input(
        &format!("encoder_hidden_states{suffix}"),
        dtype,
        vec![batch.into(), tokens.into(), width.into()],
    )?;
    let mask = g.input(
        &format!("encoder_attention_mask{suffix}"),
        dtype,
        vec![batch.into(), tokens.into()],
    )?;
    let mut op = g.ops();
    let discard = op.onnx("Sub", &[Input::F32(1.), (&mask).into()], &[])?;
    let bias = op.onnx("Mul", &[(&discard).into(), Input::F32(-10000.)], &[])?;
    let bias = op.reshape_to(&bias, &[batch as i64, 1, 1, tokens as i64])?;

    Ok((states, bias))
}
impl Bindings<'_, Config> {
    fn time_ids(
        &self,
        g: &mut GraphBuilder,
        name: &str,
        batch: usize,
        dim: usize,
        count: usize,
    ) -> Result<nxrt_mobius::builder::Value> {
        let ids = g.input(name, DataType::Float32, vec![batch.into(), count.into()])?;
        let mut op = g.ops();
        let ids = op.reshape_to(&ids, &[-1])?;
        let encoded = features(dim).forward(&mut op, ids)?;
        let d = dim * count;
        let rows = op.reshape_to(&encoded, &[batch as i64, d as i64])?;
        let rows = op.cast(&rows, self.dtype)?;
        let width = self.config.time;
        let hidden = self
            .linear("add_embedding.linear_1", d, width, true)?
            .forward(&mut op, rows)?;
        let y = Activation::Silu.forward(&mut op, hidden)?;
        Ok(self
            .linear("add_embedding.linear_2", width, width, true)?
            .forward(&mut op, y)?)
    }
}

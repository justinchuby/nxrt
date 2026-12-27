//! Bind an original conditional UNet checkpoint to a portable prediction graph.
use super::*;
use nxrt_ir::{Attribute, DataType, Graph};
use nxrt_loader::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::{GraphBuilder, Limits as GraphLimits, Module},
    models::diffusion::*,
    nn::Activation,
};
use std::sync::Arc;
mod bind;
mod config;
use crate::spatial::{Bindings, SpatialProfile};
use config::Config;

pub type UnetGraph = ComponentGraph;
impl crate::spatial::SourceProfile for Config {}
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
        self.unet_with_layout(variant, limits, budget, admission, None)
    }

    pub(super) fn unet_with_layout(
        &self,
        variant: Option<&str>,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
        layout: Option<[std::num::NonZeroUsize; 2]>,
    ) -> Result<UnetGraph> {
        let mut config = Config::parse(self).context("unet/config.json")?;
        config.frame_layout = layout;
        let inspected = self.inspect_weights(Role::Denoiser, variant, limits)?;
        let bindings = Bindings::new(&config, &inspected)?;
        let graph = bindings.graph(budget)?;
        bindings.finish(graph, inspected, admission)
    }
}

impl Bindings<'_, Config> {
    fn graph(&self, budget: GraphLimits) -> Result<Graph> {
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

        let x = g.input("sample", dtype, vec![b, c.channels.into(), h, w])?;
        let t = g.input("timestep", DataType::Float32, vec![b])?;
        let text = if let Some(cross) = c.cross {
            let seq = g.symbol("sequence")?;
            Some(g.input("encoder_hidden_states", dtype, vec![b, seq, cross.into()])?)
        } else {
            None
        };
        let extra = if let Some((dim, pooled)) = c.extra {
            let p = g.input("text_embeds", dtype, vec![b, pooled.into()])?;
            let ids = g.input("time_ids", DataType::Float32, vec![b, 6.into()])?;
            let mut op = g.ops();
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
        };
        let ctx = SpatialContext {
            tensors: &self.tensors,
            dtype,
        };
        let out = model.forward(&mut g.ops(), &ctx, &x, t, text.as_ref(), extra.as_ref())?;
        g.output("noise_pred", &out)?;
        Ok(g.finish()?)
    }
}

pub(super) fn pixel(
    component: &Component,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<UnetGraph> {
    let config = Config::pixel(&component.config).context("unet/config.json")?;
    let size = component.dimension("sample_size")?;
    ensure!(
        size.is_multiple_of(1 << (config.widths.len() - 1)),
        "sample_size {size} must divide evenly across UNet downsampling levels"
    );
    let inspected = component.inspect_weights(Role::Denoiser, None, limits)?;
    let bindings = Bindings::new(&config, &inspected)?;
    bindings.finish(bindings.graph(budget)?, inspected, admission)
}

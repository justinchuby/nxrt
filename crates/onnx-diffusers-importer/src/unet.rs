//! Bind an original conditional UNet checkpoint to a portable prediction graph.
use super::*;
use nxrt_ir::{Attribute, DataType, Graph, WeightRef};
use nxrt_loader::{AdmittedSafeTensors, ExternalMappingAdmission};
use nxrt_mobius::{
    builder::{GraphBuilder, Limits as GraphLimits, Module},
    component::TensorBinding,
    models::diffusion::*,
    nn::{Activation, Linear},
};
use std::sync::Arc;
mod bind;
mod config;
use bind::Bindings;
use config::Config;

pub struct UnetGraph {
    pub graph: Graph,
    pub weights: AdmittedSafeTensors,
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
        let config = Config::parse(self).context("unet/config.json")?;
        let inspected = self.inspect_weights(Role::Denoiser, variant, limits)?;
        let dtype = inspected.tensors().next().context("empty UNet")?.1.dtype;
        ensure!(
            matches!(
                dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            ),
            "unsupported UNet dtype {dtype:?}"
        );
        let mut tensors = BTreeMap::new();
        for (name, t) in inspected.tensors() {
            ensure!(
                t.dtype == dtype,
                "mixed UNet precision at {name}, expected {dtype:?}"
            );
            tensors.insert(
                name.to_owned(),
                TensorBinding {
                    name: name.to_owned(),
                    storage_dtype: dtype,
                    storage_shape: t.shape.clone(),
                    logical_shape: t.shape.clone(),
                    packed_format: None,
                },
            );
        }
        let bindings = Bindings {
            config: &config,
            tensors,
            dtype,
        };
        let graph = bindings.graph(budget)?;
        let used = graph
            .initializers()
            .values()
            .filter(|w| matches!(w, WeightRef::Unresolved { .. }))
            .count();
        ensure!(
            used == bindings.tensors.len(),
            "UNet consumed {used} of {} tensors, check for incompatible or extra parameters",
            bindings.tensors.len()
        );
        Ok(UnetGraph {
            graph,
            weights: inspected.admit(admission)?,
        })
    }
}

impl Bindings<'_> {
    fn graph(&self, budget: GraphLimits) -> Result<Graph> {
        let model = self.model()?;
        let c = self.config;
        let dtype = self.dtype;
        let mut g = GraphBuilder::new(budget);
        let b = g.symbol("batch")?;
        let h = g.symbol("height")?;
        let w = g.symbol("width")?;
        let seq = g.symbol("sequence")?;
        let x = g.input("sample", dtype, vec![b, c.channels.into(), h, w])?;
        let t = g.input("timestep", DataType::Float32, vec![b])?;
        let text = g.input("encoder_hidden_states", dtype, vec![b, seq, c.cross.into()])?;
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
        let out = model.forward(&mut g.ops(), &ctx, &x, t, &text, extra.as_ref())?;
        g.output("noise_pred", &out)?;
        Ok(g.finish()?)
    }
}

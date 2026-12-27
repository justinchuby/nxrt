//! Bind a packed joint flow transformer to an immutable source.
use super::*;
use crate::spatial::{Bindings, SourceProfile};
use nxrt_ir::DataType;
use nxrt_loader::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::Limits as GraphLimits,
    models::diffusion::{TimeEmbedding, TimeFeatures, flow::*},
    nn::RmsNorm,
};
use std::sync::Arc;

#[derive(Clone, Copy)]
pub struct FlowGeometry {
    pub batch: usize,
    pub text_tokens: usize,
    /// Number of 2x2 patches vertically.
    pub rows: usize,
    pub columns: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    patch_size: usize,
    in_channels: usize,
    out_channels: Option<usize>,
    num_layers: usize,
    num_single_layers: usize,
    attention_head_dim: usize,
    num_attention_heads: usize,
    joint_attention_dim: usize,
    pooled_projection_dim: Option<usize>,
    time_theta: Option<f32>,
    rope_theta: Option<f64>,
    text_encoder_dim: Option<usize>,
    guidance_embeds: bool,
    axes_dims_rope: [usize; 3],
}
impl SourceProfile for Config {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl Inventory {
    /// Model time is a normalized sigma. Embedded guidance, if present, is
    /// a per-row input. It does not duplicate the classifier-free batch.
    pub fn import_flow_transformer(
        &self,
        geometry: FlowGeometry,
        variant: Option<&str>,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        ensure!(
            self.pipeline == Pipeline::FluxPipeline,
            "expected a packed FLUX pipeline"
        );
        let source = self
            .components
            .get(&Role::Denoiser)
            .context("missing transformer")?;
        ensure!(
            source.class == "FluxTransformer2DModel",
            "expected a FLUX transformer"
        );
        source.packed_flow(geometry, variant, limits, budget, admission)
    }
}

/// Packed image denoisers with external prompt embeddings and raw scheduler time.
#[derive(Clone, Copy)]
pub enum BriaModel {
    Bria,
    Fibo,
}

impl BriaModel {
    /// Read a standalone transformer directory. FIBO also requires
    /// text_encoder_layers [dual + single, batch, tokens, text_encoder_dim].
    pub fn import(
        self,
        dir: &Path,
        geometry: FlowGeometry,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let class = match self {
            Self::Bria => "BriaTransformer2DModel",
            Self::Fibo => "BriaFiboTransformer2DModel",
        };
        Component::read(dir.into(), Role::Denoiser, class.into(), config)?
            .packed_flow(geometry, None, limits, budget, admission)
    }
}
impl Component {
    fn packed_flow(
        &self,
        geometry: FlowGeometry,
        variant: Option<&str>,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let c: Config =
            serde_json::from_value(self.config.clone()).context("transformer/config.json")?;
        ensure!(
            c._class_name == self.class
                && c.patch_size == 1
                && c.out_channels.unwrap_or(c.in_channels) == c.in_channels
                && c.in_channels > 0,
            "unsupported flow transformer patch or channel geometry"
        );
        ensure!(
            (1..=256).contains(&c.num_layers) && (1..=256).contains(&c.num_single_layers),
            "expected 1..=256 dual and single blocks"
        );
        ensure!(
            c.axes_dims_rope
                .iter()
                .all(|&n| n > 0 && n.is_multiple_of(2))
                && c.axes_dims_rope
                    .iter()
                    .try_fold(0usize, |acc, &d| acc.checked_add(d))
                    == Some(c.attention_head_dim),
            "invalid rotary axis widths"
        );
        let width = c
            .attention_head_dim
            .checked_mul(c.num_attention_heads)
            .filter(|&w| (1..=65536).contains(&w))
            .context("invalid flow hidden width")?;
        let valid = match c._class_name.as_str() {
            "FluxTransformer2DModel" => {
                c.pooled_projection_dim.is_some_and(|n| n > 0)
                    && c.time_theta.is_none()
                    && c.rope_theta.is_none()
                    && c.text_encoder_dim.is_none()
            }
            "BriaTransformer2DModel" => {
                !c.guidance_embeds
                    && c.text_encoder_dim.is_none()
                    && c.pooled_projection_dim.is_none()
            }
            "BriaFiboTransformer2DModel" => {
                !c.guidance_embeds
                    && c.text_encoder_dim.is_some_and(|n| n > 0)
                    && c.pooled_projection_dim.is_none()
            }
            _ => false,
        };
        ensure!(valid, "unsupported flow conditioning");
        let inspected = self.inspect_weights(Role::Denoiser, variant, limits)?;
        let bindings = Bindings::new(&c, &inspected)?;
        let graph = bindings.model(geometry, width)?.build(budget)?;
        bindings.finish(graph, inspected, admission)
    }
}

impl Bindings<'_, Config> {
    fn model(&self, g: FlowGeometry, d: usize) -> Result<FlowTransformer> {
        let c = self.config;
        let linear = |name: &str, i, o| self.linear(name, i, o, true);
        let embed = |name: &str| -> Result<_> {
            let prefix = if c.pooled_projection_dim.is_some() {
                "time_text_embed"
            } else {
                "time_embed"
            };
            let stem = format!("{prefix}.{name}_embedder");
            Ok(TimeEmbedding {
                features: TimeFeatures {
                    width: 256,
                    frequency_shift: 0.,
                    max_period: c.time_theta.unwrap_or(10000.),
                    cosine_first: true,
                },
                input: linear(&format!("{stem}.linear_1"), 256, d)?,
                output: linear(&format!("{stem}.linear_2"), d, d)?,
                dtype: self.dtype,
            })
        };
        let stream = |stem: &str, text: bool| -> Result<_> {
            let projection = |axis: &str| {
                let key = if text {
                    format!("add_{axis}_proj")
                } else {
                    format!("to_{axis}")
                };
                linear(&format!("{stem}.attn.{key}"), d, d)
            };
            let norm = |axis: &str| -> Result<_> {
                let prefix = if text { "norm_added" } else { "norm" };
                let param = self.parameter(
                    format!("{stem}.attn.{prefix}_{axis}.weight"),
                    &[c.attention_head_dim],
                )?;
                Ok(RmsNorm::new(param, 1e-6, self.dtype)?)
            };
            Ok(AttentionStream {
                query: projection("q")?,
                key: projection("k")?,
                value: projection("v")?,
                query_norm: norm("q")?,
                key_norm: norm("k")?,
            })
        };
        let dual = (0..c.num_layers)
            .map(|index| {
                let stem = format!("transformer_blocks.{index}");
                let branch = |text: bool| -> Result<_> {
                    let (suffix, out) = if text {
                        ("_context", "to_add_out")
                    } else {
                        ("", "to_out.0")
                    };
                    Ok(DualStream {
                        modulation: linear(&format!("{stem}.norm1{suffix}.linear"), d, 6 * d)?,
                        attention: stream(&stem, text)?,
                        output: linear(&format!("{stem}.attn.{out}"), d, d)?,
                        up: linear(&format!("{stem}.ff{suffix}.net.0.proj"), d, 4 * d)?,
                        down: linear(&format!("{stem}.ff{suffix}.net.2"), 4 * d, d)?,
                    })
                };
                Ok(DualBlock {
                    text: branch(true)?,
                    image: branch(false)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let single = (0..c.num_single_layers)
            .map(|index| {
                let stem = format!("single_transformer_blocks.{index}");
                Ok(SingleBlock {
                    modulation: linear(&format!("{stem}.norm.linear"), d, 3 * d)?,
                    attention: stream(&stem, false)?,
                    up: linear(&format!("{stem}.proj_mlp"), d, 4 * d)?,
                    output: linear(&format!("{stem}.proj_out"), 5 * d, d)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(FlowTransformer {
            grid: JointGrid {
                batch: g.batch,
                text: g.text_tokens,
                rows: g.rows,
                columns: g.columns,
                heads: c.num_attention_heads,
                axes: c.axes_dims_rope,
            },
            image: linear("x_embedder", c.in_channels, d)?,
            text: linear("context_embedder", c.joint_attention_dim, d)?,
            time: embed("timestep")?,
            guidance: c.guidance_embeds.then(|| embed("guidance")).transpose()?,
            rotary_base: c.rope_theta.unwrap_or(10000.),
            conditioning: if let Some(pooled) = c.pooled_projection_dim {
                FlowConditioning::Pooled([
                    linear("time_text_embed.text_embedder.linear_1", pooled, d)?,
                    linear("time_text_embed.text_embedder.linear_2", d, d)?,
                ])
            } else {
                let captions = match c.text_encoder_dim {
                    Some(dim) => (0..dual.len() + single.len())
                        .map(|i| {
                            self.linear(
                                &format!("caption_projection.{i}.linear"),
                                dim,
                                d / 2,
                                false,
                            )
                        })
                        .collect::<Result<Vec<_>>>()?,
                    None => Vec::new(),
                };
                FlowConditioning::RawTime { captions }
            },
            dual,
            single,
            final_modulation: linear("norm_out.linear", d, 2 * d)?,
            output: linear("proj_out", d, c.in_channels)?,
        })
    }
}

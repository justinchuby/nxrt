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
    pooled_projection_dim: usize,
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
        let c: Config =
            serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
        ensure!(
            c._class_name == "FluxTransformer2DModel"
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
            let stem = format!("time_text_embed.{name}_embedder");
            Ok(TimeEmbedding {
                features: TimeFeatures {
                    width: 256,
                    frequency_shift: 0.,
                    max_period: 10000.,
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
            pooled: [
                linear(
                    "time_text_embed.text_embedder.linear_1",
                    c.pooled_projection_dim,
                    d,
                )?,
                linear("time_text_embed.text_embedder.linear_2", d, d)?,
            ],
            dual,
            single,
            final_modulation: linear("norm_out.linear", d, 2 * d)?,
            output: linear("proj_out", d, c.in_channels)?,
        })
    }
}

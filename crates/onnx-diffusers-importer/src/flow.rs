//! Bind a packed joint flow transformer to an immutable source.
use super::*;
use crate::spatial::{Bindings, SourceProfile};
use nxrt_ir::{DataType, Graph};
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
    /// Number of packed tokens or patches vertically.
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
    guidance_embeds: Option<bool>,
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
        source.packed_flow(
            PackedImageModel::Flux,
            geometry,
            variant,
            limits,
            budget,
            admission,
        )
    }
}

/// Packed image denoisers with external prompt embeddings and model-specific time units.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PackedImageModel {
    Flux,
    Bria,
    Fibo,
    /// Normalized sigma. Supply exactly the padded text length used for image offsets.
    LongCat,
    /// Normalized sigma and unnormalized text features.
    Ovis,
    /// Centered target patches with independent text and image streams.
    QwenImage,
    /// Full joint prediction with a causal text prefix before target rows.
    QwenImage21,
}

impl PackedImageModel {
    pub(super) fn class(self) -> &'static str {
        match self {
            Self::Flux => "FluxTransformer2DModel",
            Self::Bria => "BriaTransformer2DModel",
            Self::Fibo => "BriaFiboTransformer2DModel",
            Self::LongCat => "LongCatImageTransformer2DModel",
            Self::QwenImage => "QwenImageTransformer2DModel",
            Self::QwenImage21 => "QwenImage21Transformer2DModel",
            Self::Ovis => "OvisImageTransformer2DModel",
        }
    }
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
        let source = Component::read(dir.into(), Role::Denoiser, self.class().into(), config)?;
        if matches!(self, Self::QwenImage | Self::QwenImage21) {
            source.qwen_flow(self, geometry, limits, budget, admission)
        } else {
            source.packed_flow(self, geometry, None, limits, budget, admission)
        }
    }
}
impl Component {
    fn packed_flow(
        &self,
        kind: PackedImageModel,
        geometry: FlowGeometry,
        variant: Option<&str>,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        self.build_flow(kind, geometry, variant, limits, admission, |model| {
            Ok((model.build(budget)?, ()))
        })
        .map(|(graph, ())| graph)
    }

    pub(super) fn build_flow<T>(
        &self,
        kind: PackedImageModel,
        geometry: FlowGeometry,
        variant: Option<&str>,
        limits: WeightLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
        build: impl FnOnce(FlowTransformer) -> Result<(Graph, T)>,
    ) -> Result<(ComponentGraph, T)> {
        let c: Config =
            serde_json::from_value(self.config.clone()).context("transformer/config.json")?;
        ensure!(
            c._class_name == self.class
                && self.class == kind.class()
                && c.patch_size == 1
                && c.out_channels.unwrap_or(c.in_channels) == c.in_channels
                && c.in_channels > 0,
            "unsupported flow transformer patch or channel geometry"
        );
        ensure!(
            (1..=256).contains(&c.num_layers) && (1..=256).contains(&c.num_single_layers),
            "expected 1..=256 dual and single blocks"
        );
        let width = hidden_width(
            c.axes_dims_rope,
            c.attention_head_dim,
            c.num_attention_heads,
        )?;
        use PackedImageModel::*;
        let standard =
            c.time_theta.is_none() && c.rope_theta.is_none() && c.text_encoder_dim.is_none();
        let valid = match kind {
            QwenImage | QwenImage21 => false,
            Flux => {
                standard
                    && c.pooled_projection_dim.is_some_and(|n| n > 0)
                    && c.guidance_embeds.is_some()
            }
            Bria | Fibo => {
                c.guidance_embeds == Some(false)
                    && c.pooled_projection_dim.is_none()
                    && (if kind == Fibo {
                        c.text_encoder_dim.is_some_and(|n| n > 0)
                    } else {
                        c.text_encoder_dim.is_none()
                    })
            }
            LongCat | Ovis => {
                standard
                    && !c.guidance_embeds.unwrap_or(false)
                    && (kind == LongCat || c.pooled_projection_dim.is_none())
            }
        };
        ensure!(valid, "unsupported flow conditioning");
        let inspected = self.inspect_weights(Role::Denoiser, variant, limits)?;
        let bindings = Bindings::new(&c, &inspected)?;
        let (graph, extra) = build(bindings.model(geometry, width, kind)?)?;
        Ok((bindings.finish(graph, inspected, admission)?, extra))
    }
}

impl Bindings<'_, Config> {
    fn model(&self, g: FlowGeometry, d: usize, kind: PackedImageModel) -> Result<FlowTransformer> {
        let c = self.config;
        let linear = |name: &str, i, o| self.linear(name, i, o, true);
        use PackedImageModel::*;
        let embed = |name: &str| -> Result<_> {
            let prefix = match kind {
                Flux => "time_text_embed.",
                Ovis => "",
                _ => "time_embed.",
            };
            let stem = format!("{prefix}{name}_embedder");
            self.flow_time(&stem, d, c.time_theta.unwrap_or(10000.), true)
        };
        let (activation, expanded) = if kind == Ovis {
            (FlowActivation::SwiGlu, 8 * d)
        } else {
            (FlowActivation::GeluTanh, 4 * d)
        };
        let (dual, single) = self.flow_blocks(
            [c.num_layers, c.num_single_layers],
            d,
            c.attention_head_dim,
            expanded,
            |key, chunks| linear(key, d, chunks * d),
        )?;
        Ok(FlowTransformer {
            activation,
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
            guidance: c
                .guidance_embeds
                .unwrap_or(false)
                .then(|| embed("guidance"))
                .transpose()?,
            rotary_base: c.rope_theta.unwrap_or(10000.),
            positions: if kind == LongCat {
                JointPositions::SequentialModalities
            } else if kind == Ovis {
                JointPositions::DiagonalText
            } else {
                JointPositions::StationaryText
            },
            conditioning: if matches!(kind, LongCat | Ovis) {
                let text_norm = if kind == Ovis {
                    Some(RmsNorm::new(
                        self.parameter(
                            "context_embedder_norm.weight".to_string(),
                            &[c.joint_attention_dim],
                        )?,
                        1e-6,
                        self.dtype,
                    )?)
                } else {
                    None
                };
                FlowConditioning::Sigma { text_norm }
            } else if let Some(pooled) = c.pooled_projection_dim {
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

mod qwen;
type FlowBlocks<M> = (Vec<DualBlock<M>>, Vec<SingleBlock<M>>);

fn hidden_width<const N: usize>(axes: [usize; N], head: usize, heads: usize) -> Result<usize> {
    ensure!(
        axes.iter().all(|&n| n > 0 && n.is_multiple_of(2))
            && axes.iter().try_fold(0usize, |acc, &d| acc.checked_add(d)) == Some(head),
        "invalid rotary axis widths"
    );
    let width = head
        .checked_mul(heads)
        .filter(|&w| (1..=65536).contains(&w))
        .context("invalid flow hidden width")?;
    Ok(width)
}
impl<C: SourceProfile> Bindings<'_, C> {
    fn flow_blocks<M>(
        &self,
        depth: [usize; 2],
        d: usize,
        head: usize,
        expanded: usize,
        modulation: impl Fn(&str, usize) -> Result<M>,
    ) -> Result<FlowBlocks<M>> {
        let linear = |name: &str, i, o| self.linear(name, i, o, true);
        let stream = |stem: &str, text: bool| {
            self.flow_stream(&format!("{stem}.attn"), text, d, head, Some(1e-6), true)
        };
        let dual = (0..depth[0])
            .map(|index| {
                let stem = format!("transformer_blocks.{index}");
                let branch = |text: bool| -> Result<_> {
                    self.dual_stream(&stem, text, d, expanded, &modulation, stream(&stem, text)?)
                };
                Ok(DualBlock {
                    text: branch(true)?,
                    image: branch(false)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let single = (0..depth[1])
            .map(|index| {
                let stem = format!("single_transformer_blocks.{index}");
                Ok(SingleBlock {
                    modulation: modulation(&format!("{stem}.norm.linear"), 3)?,
                    attention: stream(&stem, false)?,
                    up: linear(&format!("{stem}.proj_mlp"), d, expanded)?,
                    output: linear(&format!("{stem}.proj_out"), 5 * d, d)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((dual, single))
    }
    fn dual_stream<M>(
        &self,
        stem: &str,
        text: bool,
        d: usize,
        expanded: usize,
        modulation: impl Fn(&str, usize) -> Result<M>,
        attention: AttentionStream,
    ) -> Result<DualStream<M>> {
        let linear = |name: &str, i, o| self.linear(name, i, o, true);
        let (suffix, out) = if text {
            ("_context", "to_add_out")
        } else {
            ("", "to_out.0")
        };
        Ok(DualStream {
            modulation: modulation(&format!("{stem}.norm1{suffix}.linear"), 6)?,
            attention,
            output: linear(&format!("{stem}.attn.{out}"), d, d)?,
            up: linear(&format!("{stem}.ff{suffix}.net.0.proj"), d, expanded)?,
            down: linear(&format!("{stem}.ff{suffix}.net.2"), 4 * d, d)?,
        })
    }
    fn flow_time(&self, stem: &str, d: usize, period: f32, bias: bool) -> Result<TimeEmbedding> {
        self.flow_time_features(stem, d, period, bias, 256)
    }
    fn flow_time_features(
        &self,
        stem: &str,
        d: usize,
        period: f32,
        bias: bool,
        width: usize,
    ) -> Result<TimeEmbedding> {
        Ok(TimeEmbedding {
            features: TimeFeatures {
                width,
                frequency_shift: 0.,
                max_period: period,
                cosine_first: true,
            },
            input: self.linear(&format!("{stem}.linear_1"), width, d, bias)?,
            output: self.linear(&format!("{stem}.linear_2"), d, d, bias)?,
            dtype: self.dtype,
        })
    }
    fn affine_norm(&self, key: &str, width: usize, eps: f32) -> Result<nxrt_mobius::nn::LayerNorm> {
        Ok(nxrt_mobius::nn::LayerNorm::new(
            self.parameter(format!("{key}.weight"), &[width])?,
            Some(self.parameter(format!("{key}.bias"), &[width])?),
            eps,
            self.dtype,
        )?)
    }
    pub(crate) fn flow_stream(
        &self,
        stem: &str,
        text: bool,
        d: usize,
        head: usize,
        eps: Option<f32>,
        bias: bool,
    ) -> Result<AttentionStream> {
        self.projected_stream(stem, text, [d, d], head, eps, bias)
    }
    fn projected_stream(
        &self,
        stem: &str,
        text: bool,
        [input, d]: [usize; 2],
        head: usize,
        eps: Option<f32>,
        bias: bool,
    ) -> Result<AttentionStream> {
        let projection = |axis: &str| {
            let key = if text {
                format!("add_{axis}_proj")
            } else {
                format!("to_{axis}")
            };
            self.linear(&format!("{stem}.{key}"), input, d, bias)
        };
        let norm = |axis: &str, eps| -> Result<_> {
            let prefix = if text { "norm_added" } else { "norm" };
            let param = self.parameter(format!("{stem}.{prefix}_{axis}.weight"), &[head])?;
            Ok(RmsNorm::new(param, eps, self.dtype)?)
        };
        Ok(AttentionStream {
            query: projection("q")?,
            key: projection("k")?,
            value: projection("v")?,
            norms: match eps {
                Some(e) => Some(HeadNorm::Rms([norm("q", e)?, norm("k", e)?])),
                None => None,
            },
        })
    }
}

pub mod sd3;

pub mod aura;
pub mod chroma;
pub mod fibo2;
pub mod flux2;
pub mod joint_video;
pub mod lumina;
mod refiners;
pub mod zimage;

use nxrt_mobius::models::diffusion::patch::{PatchGrid, PatchPositions};
enum PatchStorage {
    Convolution {
        projection: &'static str,
        bank: &'static str,
    },
    Flattened,
}
impl<C: SourceProfile> Bindings<'_, C> {
    fn cropped_grid(
        &self,
        g: FlowGeometry,
        channels: usize,
        p: usize,
        d: usize,
        side: usize,
        storage: PatchStorage,
    ) -> Result<PatchGrid> {
        let FlowGeometry {
            batch,
            text_tokens,
            rows,
            columns,
        } = g;
        ensure!(
            (1..=64).contains(&p)
                && (1..=65536).contains(&side)
                && rows > 0
                && columns > 0
                && rows <= side
                && columns <= side
                && batch > 0
                && text_tokens > 0,
            "expected complete patches within the stored position grid"
        );
        let (shape, origin, projection, bank) = match storage {
            PatchStorage::Convolution { projection, bank } => (
                vec![d, channels, p, p],
                [(side - rows) / 2, (side - columns) / 2],
                projection,
                bank,
            ),
            PatchStorage::Flattened => (
                vec![d, channels * p * p],
                [side / 2 - rows / 2, side / 2 - columns / 2],
                "pos_embed.proj",
                "pos_embed.pos_embed",
            ),
        };
        Ok(PatchGrid {
            batch,
            channels,
            extent: [rows * p, columns * p],
            patch: p,
            width: d,
            positions: PatchPositions::Cropped {
                side,
                origin,
                bank: self.parameter(bank.into(), &[1, side * side, d])?,
            },
            kernel: self.parameter(format!("{projection}.weight"), &shape)?,
            bias: self.parameter(format!("{projection}.bias"), &[d])?,
        })
    }
}
pub mod ernie;
pub mod hidream;
pub mod hunyuan_dit;
pub mod ideogram;
pub mod krea;
pub mod nucleus;
pub mod omnigen;
pub mod prior;
pub mod prx;

pub mod cosmos;
pub mod cosmos3;
pub mod mochi;

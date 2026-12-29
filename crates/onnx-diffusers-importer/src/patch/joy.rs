//! JoyImage dense and per-sample packed editing profiles.
use super::*;
use nxrt_mobius::{
    models::diffusion::{flow::HeadNorm, patch::joy::*},
    nn::RmsNorm,
};

pub enum JoyImage {
    Edit {
        batch: usize,
        items: Option<usize>,
        extent: [usize; 3],
        text_tokens: usize,
    },
    Plus {
        capacity: usize,
        grids: Vec<Vec<[usize; 3]>>,
        text_tokens: usize,
        masked: bool,
    },
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    patch_size: [usize; 3],
    in_channels: usize,
    out_channels: Option<usize>,
    hidden_size: usize,
    num_attention_heads: usize,
    text_dim: usize,
    mlp_width_ratio: f64,
    num_layers: usize,
    rope_dim_list: Option<[usize; 3]>,
    rope_type: String,
    theta: f64,
}
impl SourceProfile for Config {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl JoyImage {
    pub fn import(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let class = match self {
            Self::Edit { .. } => "JoyImageEditTransformer3DModel",
            Self::Plus { .. } => "JoyImageEditPlusTransformer3DModel",
        };
        let source = Component::read(dir.into(), Role::Denoiser, class.into(), config)?;
        let c: Config =
            serde_json::from_value(source.config.clone()).context("JoyImage configuration")?;
        let d = c.hidden_size;
        let heads = c.num_attention_heads;
        let channels = c.in_channels;
        let out = c.out_channels.unwrap_or(channels);
        let inner = (d as f64 * c.mlp_width_ratio) as usize;
        let patch = c.patch_size;
        ensure!(
            (1..=65536).contains(&d)
                && heads > 0
                && d.is_multiple_of(heads)
                && (1..=256).contains(&c.num_layers)
                && (1..=1048576).contains(&inner)
                && ![channels, out, c.text_dim].contains(&0)
                && !patch.contains(&0)
                && matches!(c.rope_type.as_str(), "rope" | "mrope")
                && c.theta.is_finite()
                && c.theta > 1.,
            "unsupported JoyImage configuration"
        );
        let head = d / heads;
        let axes = c.rope_dim_list.unwrap_or([head / 3; 3]);
        ensure!(
            axes.iter()
                .all(|&n| n > 0 && n.is_multiple_of(2) && n <= head)
                && axes.iter().sum::<usize>() == head,
            "invalid JoyImage rotary axes"
        );
        let (layout, text_tokens) = match self {
            Self::Edit {
                batch,
                items,
                extent,
                text_tokens,
            } => (
                EditLayout::Dense {
                    batch,
                    items,
                    extent,
                    rotate_text: c.rope_type == "mrope",
                },
                text_tokens,
            ),
            Self::Plus {
                capacity,
                grids,
                text_tokens,
                masked,
            } => (
                EditLayout::Packed {
                    capacity,
                    grids,
                    masked,
                },
                text_tokens,
            ),
        };
        let output = patch
            .into_iter()
            .try_fold(out, usize::checked_mul)
            .context("JoyImage projection overflow")?;
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let layers = (0..c.num_layers)
            .map(|i| -> Result<_> {
                let stream = |prefix: &str| -> Result<_> {
                    let root = format!("double_blocks.{i}");
                    let attn = format!("{root}.attn.{prefix}_attn");
                    let norm = |k| -> Result<_> {
                        Ok(RmsNorm::new(
                            b.parameter(format!("{attn}_{k}_norm.weight"), &[head])?,
                            1e-6,
                            b.dtype,
                        )?)
                    };
                    let ff = format!("{root}.{prefix}_mlp.net");
                    Ok(Stream {
                        table: b
                            .parameter(format!("{root}.{prefix}_mod.modulate_table"), &[1, 6, d])?,
                        qkv: b.linear(&format!("{attn}_qkv"), d, d * 3, true)?,
                        norms: HeadNorm::Rms([norm("q")?, norm("k")?]),
                        projection: b.linear(&format!("{attn}_proj"), d, d, true)?,
                        ff: Mlp::new(
                            b.linear(&format!("{ff}.0.proj"), d, inner, true)?,
                            b.linear(&format!("{ff}.2"), inner, d, true)?,
                            Activation::GeluTanh,
                        )?,
                    })
                };
                Ok([stream("img")?, stream("txt")?])
            })
            .collect::<Result<_>>()?;
        let [pt, ph, pw] = patch;
        let graph = Editor {
            layout,
            channels,
            out,
            patch,
            text_tokens,
            heads,
            axes,
            theta: c.theta,
            input: [
                b.parameter("img_in.weight".into(), &[d, channels, pt, ph, pw])?,
                b.parameter("img_in.bias".into(), &[d])?,
            ],
            time: embedding_projection(
                &b,
                "condition_embedder.time_embedder",
                256,
                d,
                Activation::Silu,
            )?,
            modulation: b.linear("condition_embedder.time_proj", d, d * 6, true)?,
            caption: embedding_projection(
                &b,
                "condition_embedder.text_embedder",
                c.text_dim,
                d,
                Activation::GeluTanh,
            )?,
            layers,
            output: b.linear("proj_out", d, output, true)?,
        }
        .build(budget)?;
        let last = format!("double_blocks.{}", c.num_layers - 1);
        b.finish_without_text_update(
            graph,
            inspected,
            admission,
            [
                format!("{last}.attn.txt_attn_proj"),
                format!("{last}.txt_mlp.net.0.proj"),
                format!("{last}.txt_mlp.net.2"),
            ],
        )
    }
}

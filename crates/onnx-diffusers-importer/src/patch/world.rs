//! Sana WM prediction with latent-grid Plücker conditioning.
use super::*;
use nxrt_mobius::{
    models::diffusion::patch::{linear::GatedSpatialConv, world::*},
    nn::RmsNorm,
};

pub struct SanaWorld {
    pub batch: usize,
    pub extent: [usize; 3],
    pub text_tokens: usize,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    in_channels: usize,
    num_layers: usize,
    hidden_size: usize,
    num_attention_heads: usize,
    patch_size: [usize; 3],
    softmax_every_n: usize,
    linear_head_dim: usize,
    ffn_type: String,
    t_kernel_size: usize,
    conv_kernel_size: usize,
    k_conv_only: bool,
    pos_embed_type: String,
    qk_norm: bool,
    cross_norm: bool,
    y_norm: bool,
    cam_attn_compress: usize,
    #[serde(rename = "init_cam_from_base")]
    _init_cam_from_base: Option<bool>,
    use_chunk_plucker_post_attn: bool,
    chunk_plucker_channels: usize,
    chunk_plucker_post_attn_blocks: i64,
    #[serde(rename = "fp32_attention")]
    _fp32_attention: Option<bool>,
    #[serde(rename = "image_size")]
    _image_size: Option<usize>,
    caption_channels: usize,
    mlp_ratio: f64,
    mlp_acts: [Option<String>; 3],
    use_pe: bool,
    learn_sigma: bool,
    pred_sigma: bool,
    #[serde(rename = "mixed_precision")]
    _mixed_precision: Option<String>,
}
impl Config {
    fn softmax(&self, i: usize) -> bool {
        self.softmax_every_n > 0 && (i + 1).is_multiple_of(self.softmax_every_n)
    }
}
impl SourceProfile for Config {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
    fn skip(&self, name: &str) -> bool {
        // With only chunk_plucker supplied, the separate raw-ray branch is inactive.
        if matches!(
            name,
            "raymap_embedder.proj.weight" | "raymap_embedder.proj.bias"
        ) {
            return true;
        }
        let mut parts = name.split('.');
        let (Some("blocks"), Some(index), Some("attn"), Some(key)) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return false;
        };
        let Some(i) = index.parse::<usize>().ok().filter(|i| *i < self.num_layers) else {
            return false;
        };
        matches!(
            key,
            "recall_gate"
                | "q_proj_cam"
                | "k_proj_cam"
                | "v_proj_cam"
                | "out_proj_cam"
                | "q_norm_cam"
                | "k_norm_cam"
                | "conv_k_cam"
        ) || (self.softmax(i) && matches!(key, "A_log" | "dt_bias" | "beta_proj" | "gate_proj"))
    }
}
impl SanaWorld {
    pub fn import(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let source = Component::read(
            dir.into(),
            Role::Denoiser,
            "SanaWMTransformer3DModel".into(),
            config,
        )?;
        let c: Config = serde_json::from_value(source.config.clone()).context("Sana WM config")?;
        let d = c.hidden_size;
        let hidden = (d as f64 * c.mlp_ratio) as usize;
        let [pt, ph, pw] = c.patch_size;
        ensure!(
            (1..=256).contains(&c.num_layers)
                && (1..=65536).contains(&d)
                && (1..=262144).contains(&hidden)
                && c.linear_head_dim >= 8
                && c.linear_head_dim.is_multiple_of(4)
                && d.is_multiple_of(c.linear_head_dim)
                && c.num_attention_heads > 0
                && d.is_multiple_of(c.num_attention_heads)
                && pt == 1
                && ph > 0
                && pw > 0
                && (pw.is_multiple_of(2) || ph == 1 && pw == 1)
                && c.use_pe
                && c.pos_embed_type == "wan_rope"
                && c.ffn_type == "GLUMBConvTemp"
                && c.t_kernel_size == 3
                && c.mlp_acts.each_ref().map(|a| a.as_deref())
                    == [Some("silu"), Some("silu"), None]
                && c.qk_norm
                && c.cross_norm
                && c.y_norm
                && c.k_conv_only
                && (1..=1024).contains(&c.conv_kernel_size)
                && c.cam_attn_compress == 1
                && c.use_chunk_plucker_post_attn
                && c.chunk_plucker_post_attn_blocks != 0
                && !c.learn_sigma
                && !c.pred_sigma,
            "unsupported Sana WM attention, camera or patch geometry"
        );
        let heads = d / c.linear_head_dim;
        let output = ph
            .checked_mul(pw)
            .and_then(|n| n.checked_mul(c.in_channels))
            .context("output width overflow")?;
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let pair = |name: &str, shape: &[usize]| -> Result<_> {
            Ok([
                b.parameter(format!("{name}.weight"), shape)?,
                b.parameter(format!("{name}.bias"), &shape[..1])?,
            ])
        };
        let norm = |name: &str, eps| -> Result<_> {
            Ok(RmsNorm::new(
                b.parameter(format!("{name}.weight"), &[d])?,
                eps,
                b.dtype,
            )?)
        };
        let layers = (0..c.num_layers)
            .map(|i| -> Result<_> {
                let n = format!("blocks.{i}");
                let linear = |k: &str, out| b.linear(&format!("{n}.{k}"), d, out, true);
                let norms = |k: &str, eps| -> Result<_> {
                    Ok([
                        norm(&format!("{n}.{k}.q_norm"), eps)?,
                        norm(&format!("{n}.{k}.k_norm"), eps)?,
                    ])
                };
                let delta = if c.softmax(i) {
                    None
                } else {
                    Some(Delta {
                        key_filter: b.parameter(
                            format!("{n}.attn.conv_k.weight"),
                            &[d, 1, c.conv_kernel_size],
                        )?,
                        beta: linear("attn.beta_proj", heads)?,
                        gate: linear("attn.gate_proj", heads)?,
                        dt: b.parameter(format!("{n}.attn.dt_bias"), &[heads])?,
                        log_rate: b.parameter(format!("{n}.attn.A_log"), &[heads])?,
                    })
                };
                let use_camera = c.chunk_plucker_post_attn_blocks < 0
                    || (i as i64) < c.chunk_plucker_post_attn_blocks;
                Ok(WorldLayer {
                    table: b.parameter(format!("{n}.scale_shift_table"), &[6, d])?,
                    delta,
                    qkv: b.linear(&format!("{n}.attn.qkv"), d, 3 * d, false)?,
                    norms: norms("attn", 1e-5)?,
                    gate: linear("attn.output_gate", d)?,
                    projection: linear("attn.proj", d)?,
                    camera: use_camera.then(|| linear("plucker_proj", d)).transpose()?,
                    query: linear("cross_attn.q_linear", d)?,
                    kv: linear("cross_attn.kv_linear", 2 * d)?,
                    cross_norms: norms("cross_attn", 1e-6)?,
                    cross_output: linear("cross_attn.proj", d)?,
                    ff: GatedSpatialConv {
                        expand: pair(
                            &format!("{n}.mlp.inverted_conv.conv"),
                            &[hidden * 2, d, 1, 1],
                        )?,
                        depthwise: pair(
                            &format!("{n}.mlp.depth_conv.conv"),
                            &[hidden * 2, 1, 3, 3],
                        )?,
                        point: b.parameter(
                            format!("{n}.mlp.point_conv.conv.weight"),
                            &[d, hidden, 1, 1],
                        )?,
                        temporal: Some(
                            b.parameter(format!("{n}.mlp.t_conv.weight"), &[d, d, 3, 1])?,
                        ),
                    },
                })
            })
            .collect::<Result<_>>()?;
        let graph = WorldVideo {
            batch: self.batch,
            extent: self.extent,
            patch: c.patch_size,
            channels: c.in_channels,
            camera_channels: c.chunk_plucker_channels,
            tokens: self.text_tokens,
            caption_channels: c.caption_channels,
            heads,
            cross_heads: c.num_attention_heads,
            input: pair("x_embedder.proj", &[d, c.in_channels, pt, ph, pw])?,
            camera: pair(
                "plucker_embedder.proj",
                &[d, c.chunk_plucker_channels, pt, ph, pw],
            )?,
            caption: Mlp::new(
                b.linear("y_embedder.y_proj.fc1", c.caption_channels, d, true)?,
                b.linear("y_embedder.y_proj.fc2", d, d, true)?,
                Activation::GeluTanh,
            )?,
            caption_norm: norm("attention_y_norm", 1e-5)?,
            time: embedding_projection(&b, "t_embedder", 256, d, Activation::Silu)?,
            modulation: b.linear("t_block.1", d, 6 * d, true)?,
            layers,
            output_table: b.parameter("final_layer.scale_shift_table".into(), &[2, d])?,
            output: b.linear("final_layer.linear", d, output, true)?,
        }
        .build(budget)?;
        // A single frame never reads an earlier state. The layer bindings
        // above still validate the decay branch, even when no scan uses it.
        let omitted = (0..c.num_layers)
            .filter(|&i| self.extent[0] == 1 && !c.softmax(i))
            .flat_map(|i| {
                ["gate_proj.weight", "gate_proj.bias", "dt_bias", "A_log"]
                    .map(|key| format!("blocks.{i}.attn.{key}"))
            });
        b.finish_omitting(graph, inspected, admission, omitted)
    }
}

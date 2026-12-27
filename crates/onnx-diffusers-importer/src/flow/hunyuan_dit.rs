//! HunyuanDiT dual-encoder prediction.
use super::*;
use nxrt_mobius::{
    models::diffusion::patch::{PatchGrid, PatchPositions},
    nn::{Activation, LayerNorm, Mlp},
};
use skip::{SkipBlock, SkipDenoiser};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    num_attention_heads: usize,
    attention_head_dim: usize,
    in_channels: usize,
    patch_size: usize,
    activation_fn: String,
    sample_size: usize,
    hidden_size: usize,
    num_layers: usize,
    mlp_ratio: f64,
    learn_sigma: bool,
    cross_attention_dim: usize,
    norm_type: String,
    cross_attention_dim_t5: usize,
    pooled_projection_dim: usize,
    text_len: usize,
    text_len_t5: usize,
    use_style_cond_and_image_meta_size: bool,
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

/// Import one prediction at the requested batch, latent height and latent width.
pub fn import_hunyuan_dit(
    dir: &Path,
    [batch, h, w]: [usize; 3],
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let source = Component::read(
        dir.into(),
        Role::Denoiser,
        "HunyuanDiT2DModel".into(),
        config,
    )?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let d = c.hidden_size;
    let p = c.patch_size;
    let head = c.attention_head_dim;
    let text = c.cross_attention_dim;
    let t5 = c.cross_attention_dim_t5;
    let pool = c.pooled_projection_dim;
    let styled = c.use_style_cond_and_image_meta_size;
    ensure!(
        [
            batch,
            h,
            w,
            d,
            c.sample_size,
            c.in_channels,
            text,
            t5,
            pool,
            c.text_len,
            c.text_len_t5
        ]
        .iter()
        .all(|n| (1..=65536).contains(n))
            && (1..=64).contains(&p)
            && h.is_multiple_of(p)
            && w.is_multiple_of(p)
            && head.checked_mul(c.num_attention_heads) == Some(d)
            && head.is_multiple_of(4)
            && t5.is_multiple_of(8),
        "invalid HunyuanDiT latent grid or feature dimensions"
    );
    let hidden = d as f64 * c.mlp_ratio;
    ensure!(
        (1.0..=262144.).contains(&hidden)
            && (2..=256).contains(&c.num_layers)
            && c.num_layers.is_multiple_of(2)
            && c.activation_fn == "gelu-approximate"
            && c.norm_type == "layer_norm",
        "unsupported HunyuanDiT block configuration"
    );
    let ff = hidden as usize;
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let linear = |n: &str, i, o| b.linear(n, i, o, true);
    let norm = |n: &str, width| -> Result<_> {
        Ok(LayerNorm::new(
            b.parameter(format!("{n}.weight"), &[width])?,
            Some(b.parameter(format!("{n}.bias"), &[width])?),
            1e-6,
            b.dtype,
        )?)
    };
    let attention = |n: &str, kv| -> Result<_> {
        Ok(CaptionAttention {
            stream: AttentionStream {
                query: linear(&format!("{n}.to_q"), d, d)?,
                key: linear(&format!("{n}.to_k"), kv, d)?,
                value: linear(&format!("{n}.to_v"), kv, d)?,
                norms: Some(HeadNorm::PerHead(Box::new([
                    norm(&format!("{n}.norm_q"), head)?,
                    norm(&format!("{n}.norm_k"), head)?,
                ]))),
            },
            output: linear(&format!("{n}.to_out.0"), d, d)?,
        })
    };
    let blocks = (0..c.num_layers)
        .map(|i| {
            let n = format!("blocks.{i}");
            Ok(SkipBlock {
                skip: if i > c.num_layers / 2 {
                    Some((
                        norm(&format!("{n}.skip_norm"), 2 * d)?,
                        linear(&format!("{n}.skip_linear"), 2 * d, d)?,
                    ))
                } else {
                    None
                },
                norms: [
                    norm(&format!("{n}.norm1.norm"), d)?,
                    norm(&format!("{n}.norm2"), d)?,
                    norm(&format!("{n}.norm3"), d)?,
                ],
                shift: linear(&format!("{n}.norm1.linear"), d, d)?,
                image: attention(&format!("{n}.attn1"), d)?,
                text: attention(&format!("{n}.attn2"), text)?,
                ff: Mlp::new(
                    linear(&format!("{n}.ff.net.0.proj"), d, ff)?,
                    linear(&format!("{n}.ff.net.2"), ff, d)?,
                    Activation::GeluTanh,
                )?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let projection = |n: &str, i, m, o| -> Result<_> {
        Ok(Mlp::new(
            linear(&format!("{n}.linear_1"), i, m)?,
            linear(&format!("{n}.linear_2"), m, o)?,
            Activation::Silu,
        )?)
    };
    let pooled = |k: &str, o| linear(&format!("time_extra_emb.pooler.{k}_proj"), t5, o);
    let graph = SkipDenoiser {
        image: PatchGrid {
            batch,
            channels: c.in_channels,
            extent: [h, w],
            patch: p,
            width: d,
            positions: PatchPositions::Rotary,
            kernel: b.parameter("pos_embed.proj.weight".into(), &[d, c.in_channels, p, p])?,
            bias: b.parameter("pos_embed.proj.bias".into(), &[d])?,
        },
        heads: c.num_attention_heads,
        lengths: [c.text_len, c.text_len_t5],
        padding: b.parameter(
            "text_embedding_padding".into(),
            &[c.text_len + c.text_len_t5, text],
        )?,
        text: projection("text_embedder", t5, 4 * t5, text)?,
        pool_positions: b.parameter(
            "time_extra_emb.pooler.positional_embedding".into(),
            &[c.text_len_t5 + 1, t5],
        )?,
        pool: CaptionAttention {
            stream: AttentionStream {
                query: pooled("q", t5)?,
                key: pooled("k", t5)?,
                value: pooled("v", t5)?,
                norms: None,
            },
            output: pooled("c", pool)?,
        },
        style: styled
            .then(|| b.parameter("time_extra_emb.style_embedder.weight".into(), &[1, d]))
            .transpose()?,
        time: b.flow_time("time_extra_emb.timestep_embedder", d, 10000., true)?,
        extra: projection(
            "time_extra_emb.extra_embedder",
            pool + if styled { 1536 + d } else { 0 },
            4 * d,
            d,
        )?,
        blocks,
        modulation: linear("norm_out.linear", d, 2 * d)?,
        output: linear(
            "proj_out",
            d,
            p * p * c.in_channels * if c.learn_sigma { 2 } else { 1 },
        )?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}

//! Mochi latent video prediction with a masked T5 pooler.
use super::*;
use joint_video::VideoGeometry;
use learned_video::{LastContext, LearnedVideo, Pool, Stream};
use refined::Projection;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _name_or_path: Option<String>,
    _diffusers_version: Option<String>,
    patch_size: usize,
    in_channels: usize,
    out_channels: Option<usize>,
    num_layers: usize,
    attention_head_dim: usize,
    num_attention_heads: usize,
    pooled_projection_dim: usize,
    qk_norm: String,
    text_embed_dim: usize,
    time_embed_dim: usize,
    activation_fn: String,
    max_sequence_length: usize,
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

/// Build a prediction from NCTHW latents and masked caption features.
pub fn import_mochi(
    dir: &Path,
    g: VideoGeometry,
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let source = Component::read(
        dir.into(),
        Role::Denoiser,
        "MochiTransformer3DModel".into(),
        config,
    )?;
    let c: Snapshot = serde_json::from_value(source.config.clone()).context("Mochi config")?;
    let p = c.patch_size;
    let [frames, h, w] = g.extent;
    let head = c.attention_head_dim;
    let heads = c.num_attention_heads;
    let d = hidden_width([head], head, heads)?;
    let t = c.text_embed_dim;
    let context = c.pooled_projection_dim;
    let out = c.out_channels.unwrap_or(c.in_channels);
    ensure!(
        (1..=64).contains(&p)
            && (1..=256).contains(&c.num_layers)
            && h.is_multiple_of(p)
            && w.is_multiple_of(p)
            && g.text_tokens <= c.max_sequence_length
            && t.is_multiple_of(8)
            && c.time_embed_dim.is_multiple_of(2)
            && c.qk_norm == "rms_norm"
            && c.activation_fn == "swiglu"
            && [
                frames,
                h,
                w,
                g.text_tokens,
                g.batch,
                c.in_channels,
                out,
                t,
                context,
                c.time_embed_dim
            ]
            .iter()
            .all(|v| (1..=65536).contains(v)),
        "invalid Mochi dimensions or unsupported activation or normalization"
    );
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let mut b = Bindings::new(&c, &inspected)?;
    let last = c.num_layers - 1;
    let n = format!("transformer_blocks.{last}");
    // The final text queries only feed discarded caption outputs.
    for (key, shape) in [
        ("add_q_proj", &[d, context][..]),
        ("norm_added_q", &[head][..]),
    ] {
        let key = format!("{n}.attn1.{key}.weight");
        b.parameter(key.clone(), shape)?;
        b.tensors.remove(&key);
    }
    let linear = |key: &str, i, o| b.linear(key, i, o, true);
    let stream = |i: usize, text: bool| -> Result<Stream> {
        let stem = format!("transformer_blocks.{i}");
        let suffix = if text { "_context" } else { "" };
        let width = if text { context } else { d };
        let ff = width * 8 / 3;
        let attn = format!("{stem}.attn1");
        let output = if text { "to_add_out" } else { "to_out.0" };
        Ok(Stream {
            modulation: linear(&format!("{stem}.norm1{suffix}.linear"), d, 4 * width)?,
            projection: Projection {
                stream: b.projected_stream(&attn, text, [width, d], head, Some(1e-5), false)?,
                output: linear(&format!("{attn}.{output}"), d, width)?,
            },
            up: b.linear(
                &format!("{stem}.ff{suffix}.net.0.proj"),
                width,
                2 * ff,
                false,
            )?,
            down: b.linear(&format!("{stem}.ff{suffix}.net.2"), ff, width, false)?,
        })
    };
    let graph = LearnedVideo {
        image: PatchGrid {
            batch: g.batch,
            channels: c.in_channels,
            extent: [h, w],
            patch: p,
            width: d,
            positions: PatchPositions::Rotary,
            kernel: b.parameter("patch_embed.proj.weight".into(), &[d, c.in_channels, p, p])?,
            bias: b.parameter("patch_embed.proj.bias".into(), &[d])?,
        },
        frames,
        tokens: g.text_tokens,
        heads,
        frequencies: b.parameter("pos_frequencies".into(), &[3, heads, head / 2])?,
        pool: Pool {
            query: linear("time_embed.pooler.to_q", t, t)?,
            kv: linear("time_embed.pooler.to_kv", t, 2 * t)?,
            output: linear("time_embed.pooler.to_out", t, d)?,
        },
        time: b.flow_time_features(
            "time_embed.timestep_embedder",
            d,
            10000.,
            true,
            c.time_embed_dim,
        )?,
        text: linear("time_embed.caption_proj", t, context)?,
        blocks: (0..last)
            .map(|i| Ok((stream(i, false)?, stream(i, true)?)))
            .collect::<Result<_>>()?,
        last: (
            stream(last, false)?,
            LastContext {
                modulation: linear(&format!("{n}.norm1_context.linear_1"), d, context)?,
                key: b.linear(&format!("{n}.attn1.add_k_proj"), context, d, false)?,
                value: b.linear(&format!("{n}.attn1.add_v_proj"), context, d, false)?,
                norm: RmsNorm::new(
                    b.parameter(format!("{n}.attn1.norm_added_k.weight"), &[head])?,
                    1e-5,
                    b.dtype,
                )?,
            },
        ),
        final_modulation: linear("norm_out.linear", d, 2 * d)?,
        output: linear("proj_out", d, p * p * out)?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}

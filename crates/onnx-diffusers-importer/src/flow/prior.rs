//! CLIP-space prediction-token prior.
use super::*;
use nxrt_mobius::models::diffusion::flow::prior::{EmbeddingPrior, PriorBlock};
use nxrt_mobius::nn::{Activation, Mlp};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    num_attention_heads: usize,
    attention_head_dim: usize,
    num_layers: usize,
    embedding_dim: usize,
    num_embeddings: usize,
    additional_embeddings: usize,
    dropout: f64,
    time_embed_act_fn: String,
    norm_in_type: Option<String>,
    embedding_proj_norm_type: Option<String>,
    encoder_hid_proj_type: Option<String>,
    added_emb_type: Option<String>,
    time_embed_dim: Option<usize>,
    embedding_proj_dim: Option<usize>,
    clip_embed_dim: Option<usize>,
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

#[derive(Clone, Copy)]
pub struct PriorOptions {
    pub batch: usize,
    /// Include a text mask input and causal attention. Omitting the
    /// upstream mask selects bidirectional attention over all rows.
    pub masked: bool,
}

/// Build a single embedding prediction with a learned prediction token.
pub fn import_prior(
    dir: &Path,
    options: PriorOptions,
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let source = Component::read(
        dir.into(),
        Role::Denoiser,
        "PriorTransformer".into(),
        config,
    )?;
    let c: Snapshot = serde_json::from_value(source.config.clone()).context("prior/config.json")?;
    let head = c.attention_head_dim;
    let d = head
        .checked_mul(c.num_attention_heads)
        .filter(|d| (1..=65536).contains(d) && d.is_multiple_of(2))
        .context("invalid prior attention width")?;
    let e = c.embedding_dim;
    let t = c.num_embeddings;
    let proj = c.embedding_proj_dim.unwrap_or(e);
    let out = c.clip_embed_dim.unwrap_or(e);
    let time = c.time_embed_dim.unwrap_or(d);
    ensure!(
        [options.batch, e, proj, out, time]
            .iter()
            .all(|n| (1..=65536).contains(n))
            && (1..=4096).contains(&t)
            && (1..=256).contains(&c.num_layers),
        "invalid prior dimensions"
    );
    ensure!(
        c.additional_embeddings == 4
            && c.added_emb_type.as_deref() == Some("prd")
            && c.encoder_hid_proj_type.as_deref() == Some("linear")
            && c.time_embed_act_fn == "silu"
            && (0.0..=1.0).contains(&c.dropout)
            && [&c.norm_in_type, &c.embedding_proj_norm_type]
                .iter()
                .all(|v| matches!(v.as_deref(), None | Some("layer"))),
        "expected a linear text projection, SiLU time embedding, optional LayerNorm and prediction token"
    );
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let linear = |n: &str, i, o| b.linear(n, i, o, true);
    let norm = |n: &str, width| b.affine_norm(n, width, 1e-5);
    let blocks = (0..c.num_layers)
        .map(|i| {
            let n = format!("transformer_blocks.{i}");
            Ok(PriorBlock {
                norm: norm(&format!("{n}.norm1"), d)?,
                attention: CaptionAttention {
                    stream: b.flow_stream(&format!("{n}.attn1"), false, d, head, None, true)?,
                    output: linear(&format!("{n}.attn1.to_out.0"), d, d)?,
                },
                ff_norm: norm(&format!("{n}.norm3"), d)?,
                ff: Mlp::new(
                    linear(&format!("{n}.ff.net.0.proj"), d, 4 * d)?,
                    linear(&format!("{n}.ff.net.2"), 4 * d, d)?,
                    Activation::GeluErf,
                )?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let graph = EmbeddingPrior {
        batch: options.batch,
        tokens: t,
        heads: c.num_attention_heads,
        masked: options.masked,
        text: linear("encoder_hidden_states_proj", e, d)?,
        projected_norm: c
            .embedding_proj_norm_type
            .as_ref()
            .map(|_| norm("embedding_proj_norm", proj))
            .transpose()?,
        projected: linear("embedding_proj", proj, d)?,
        time: TimeEmbedding {
            features: TimeFeatures {
                width: d,
                frequency_shift: 0.,
                max_period: 10000.,
                cosine_first: true,
            },
            input: linear("time_embedding.linear_1", d, time)?,
            output: linear("time_embedding.linear_2", time, d)?,
            dtype: b.dtype,
        },
        sample: linear("proj_in", e, d)?,
        prediction: b.parameter("prd_embedding".into(), &[1, 1, d])?,
        positions: b.parameter("positional_embedding".into(), &[1, t + 4, d])?,
        input_norm: c
            .norm_in_type
            .as_ref()
            .map(|_| norm("norm_in", d))
            .transpose()?,
        blocks,
        norm: norm("norm_out", d)?,
        output: linear("proj_to_clip_embeddings", d, out)?,
        mean: b.parameter("clip_mean".into(), &[1, out])?,
        std: b.parameter("clip_std".into(), &[1, out])?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}

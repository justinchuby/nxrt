//! Packed Ideogram generation and reference editing.
use super::*;
use refined::packed::PackedRefiner;
use refiners::RefinerWeights;

#[derive(Clone, Copy)]
pub enum Ideogram {
    V4,
    V46 { reference_tokens: usize },
}

#[derive(Clone, Copy)]
pub struct IdeogramOptions {
    pub model: Ideogram,
    pub batch: usize,
    pub text_tokens: usize,
    pub image_tokens: usize,
    pub segmented: bool,
    pub token_time: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _name_or_path: Option<String>,
    _diffusers_version: Option<String>,
    in_channels: usize,
    ref_in_channels: Option<usize>,
    num_layers: usize,
    attention_head_dim: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    adaln_dim: usize,
    llm_features_dim: usize,
    rope_theta: f32,
    mrope_section: [usize; 3],
    norm_eps: f32,
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

/// Project compact text, optional reference and target streams before packing.
pub fn import_ideogram(
    dir: &Path,
    options: IdeogramOptions,
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let (class, refs) = match options.model {
        Ideogram::V4 => ("Ideogram4Transformer2DModel", 0),
        Ideogram::V46 { reference_tokens } => ("Ideogram46Transformer2DModel", reference_tokens),
    };
    let source = Component::read(dir.into(), Role::Denoiser, class.into(), config)?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let head = c.attention_head_dim;
    let d = head
        .checked_mul(c.num_attention_heads)
        .filter(|d| (4..=65536).contains(d) && head.is_multiple_of(2))
        .context("invalid Ideogram head geometry")?;
    let a = c.adaln_dim;
    let text = c.llm_features_dim;
    ensure!(
        matches!(options.model, Ideogram::V46 { .. }) == c.ref_in_channels.is_some()
            && refs <= 262144
            && [
                c.in_channels,
                c.ref_in_channels.unwrap_or(1),
                c.intermediate_size,
                a,
                text,
                options.batch,
                options.text_tokens,
                options.image_tokens
            ]
            .iter()
            .all(|x| (1..=262144).contains(x))
            && (1..=256).contains(&c.num_layers),
        "invalid Ideogram stream dimensions or model version"
    );
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let mut b = Bindings::new(&c, &inspected)?;
    let reference = if let Some(width) = c.ref_in_channels {
        let layer = b.linear("ref_latent_proj", width, d, true)?;
        if refs == 0 {
            // Validate even in generation mode, then omit the unused projection.
            b.tensors.remove("ref_latent_proj.weight");
            b.tensors.remove("ref_latent_proj.bias");
            None
        } else {
            Some(layer)
        }
    } else {
        None
    };
    let r = RefinerWeights {
        b: &b,
        d,
        head,
        ff: c.intermediate_size,
        eps: c.norm_eps,
        qk_eps: Some(1e-5),
    };
    let linear = |key: &str, i, o| b.linear(key, i, o, true);
    let blocks = (0..c.num_layers)
        .map(|i| {
            let n = format!("layers.{i}");
            let layer = linear(&format!("{n}.adaln_modulation"), a, 4 * d)?;
            r.with_modulation(&n, Some(layer), None)
        })
        .collect::<Result<Vec<_>>>()?;
    let graph = PackedRefiner {
        batch: options.batch,
        lengths: [options.text_tokens, refs, options.image_tokens],
        segmented: options.segmented,
        token_time: options.token_time,
        heads: c.num_attention_heads,
        sections: c.mrope_section,
        base: c.rope_theta,
        image: linear("input_proj", c.in_channels, d)?,
        text_norm: RmsNorm::new(
            b.parameter("llm_cond_norm.weight".into(), &[text])?,
            1e-6,
            b.dtype,
        )?,
        text: linear("llm_cond_proj", text, d)?,
        reference,
        image_indicator: b.parameter("embed_image_indicator.weight".into(), &[2, d])?,
        reference_indicator: c
            .ref_in_channels
            .map(|_| b.parameter("reference_latent_indicator.weight".into(), &[2, d]))
            .transpose()?,
        time: TimeEmbedding {
            features: TimeFeatures {
                width: d,
                frequency_shift: 1.,
                max_period: 10000.,
                cosine_first: false,
            },
            input: linear("t_embedding.mlp_in", d, d)?,
            output: linear("t_embedding.mlp_out", d, d)?,
            dtype: b.dtype,
        },
        condition: linear("adaln_proj", d, a)?,
        blocks,
        modulation: linear("final_layer.adaln_modulation", a, d)?,
        output: linear("final_layer.linear", d, c.in_channels)?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}

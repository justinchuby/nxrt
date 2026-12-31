use super::*;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConditionConfig {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    hidden_size: usize,
    intermediate_size: usize,
    num_lyric_encoder_hidden_layers: usize,
    num_timbre_encoder_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    text_hidden_dim: usize,
    timbre_hidden_dim: usize,
    attention_bias: bool,
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<f32>,
    layer_types: Option<Vec<Layer>>,
    sliding_window: usize,
    rms_norm_eps: f32,
    rope_theta: f64,
}
impl SourceProfile for ConditionConfig {}

pub(crate) fn conditions(
    dir: &Path,
    config: Limits,
    weights: WeightLimits,
    limits: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
    reference_frames: usize,
) -> Result<ComponentGraph> {
    let source = Component::read(
        dir.into(),
        Role::Denoiser,
        "AceStepConditionEncoder".into(),
        config,
    )?;
    let c: ConditionConfig =
        serde_json::from_value(source.config.clone()).context("condition_encoder/config.json")?;
    let d = c.hidden_size;
    let heads = c.num_attention_heads;
    let kv_heads = c.num_key_value_heads;
    let head = c.head_dim;
    let lyrics = c.num_lyric_encoder_hidden_layers;
    let timbre = c.num_timbre_encoder_hidden_layers;
    ensure!(
        (1..=65536).contains(&d)
            && heads.checked_mul(head) == Some(d)
            && head.is_multiple_of(2)
            && kv_heads > 0
            && heads.is_multiple_of(kv_heads)
            && c.intermediate_size > 0
            && c.text_hidden_dim > 0
            && c.timbre_hidden_dim > 0
            && c.sliding_window > 0
            && c.rms_norm_eps.is_finite()
            && c.rms_norm_eps > 0.
            && c.rope_theta.is_finite()
            && c.rope_theta > 1.,
        "invalid condition_encoder widths or grouped attention geometry, restore the original config"
    );
    ensure!(
        (1..=256).contains(&lyrics)
            && (1..=256).contains(&timbre)
            && c.layer_types.as_ref().is_none_or(|l| l.len() == lyrics),
        "expected a nonempty condition_encoder layer schedule matching the lyric encoder"
    );
    let inspected = source.inspect_weights(Role::Denoiser, None, weights)?;
    let b = Bindings::new(&c, &inspected)?;
    let shared = LayerBindings {
        b: &b,
        d,
        ff: c.intermediate_size,
        head,
        kv_heads,
        eps: c.rms_norm_eps,
        bias: c.attention_bias,
    };
    let tower = |name: &str, width, count, schedule: Option<&[Layer]>| -> Result<_> {
        let blocks = (0..count)
            .map(|i| {
                let n = format!("{name}.layers.{i}");
                Ok(ConditionBlock {
                    input_norm: shared.norm(&format!("{n}.input_layernorm"), d)?,
                    attention: shared.attention(&format!("{n}.self_attn"))?,
                    mlp_norm: shared.norm(&format!("{n}.post_attention_layernorm"), d)?,
                    mlp: shared.mlp(&n)?,
                    windowed: schedule.map_or(i % 2 == 0, |layers| {
                        matches!(layers[i], Layer::SlidingAttention)
                    }),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ConditionTower {
            input: b.linear(&format!("{name}.embed_tokens"), width, d, true)?,
            blocks,
            norm: shared.norm(&format!("{name}.norm"), d)?,
        })
    };
    let capacity = *b
        .tensors
        .get("silence_latent")
        .and_then(|t| t.logical_shape.get(1))
        .context("expected a silence_latent bank with a frame axis")?;
    let model = AudioConditions {
        heads,
        kv_heads,
        head_dim: head,
        theta: c.rope_theta,
        window: c.sliding_window,
        dtype: b.dtype,
        caption: b.linear("text_projector", c.text_hidden_dim, d, false)?,
        lyric: tower(
            "lyric_encoder",
            c.text_hidden_dim,
            lyrics,
            c.layer_types.as_deref(),
        )?,
        timbre: tower("timbre_encoder", c.timbre_hidden_dim, timbre, None)?,
        silence: b.parameter("silence_latent".into(), &[1, capacity, c.timbre_hidden_dim])?,
        reference_frames,
    };
    // The Turbo path has no CFG branch. The timbre encoder pools its first
    // frame directly without prepending the stored special token.
    let omitted = ["null_condition_emb", "timbre_encoder.special_token"];
    for key in omitted {
        b.parameter(key.into(), &[1, 1, d])?;
    }
    b.finish_omitting(
        model.build(limits)?,
        inspected,
        admission,
        omitted.map(String::from),
    )
}

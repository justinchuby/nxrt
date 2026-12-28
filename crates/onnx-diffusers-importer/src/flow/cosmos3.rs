//! One packed text prefix with contiguous vision, sound and action spans.
use super::*;
use adaptive_video::ClipGrid;
use nxrt_mobius::nn::{Activation, GatedMlp, Mlp, ProjectionPair};
use pathways::{Action, DomainProjection, FeedForward, Layer, PackedFlow, Pathway, Sound};
use refined::Projection;
use refiners::RefinerWeights;
#[derive(Clone, Copy)]
pub struct ActionSequence {
    pub tokens: usize,
    pub domain: usize,
}
pub struct Cosmos3 {
    pub text_tokens: usize,
    pub extent: [usize; 3],
    /// Clean latent frames, excluded from timestep inputs and output prediction.
    pub condition_frames: Vec<usize>,
    pub sound_tokens: Option<usize>,
    pub action: Option<ActionSequence>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    attention_bias: bool,
    head_dim: usize,
    hidden_size: usize,
    intermediate_size: usize,
    latent_channel: usize,
    latent_patch_size: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    num_key_value_heads: usize,
    patch_latent_dim: usize,
    rms_norm_eps: f32,
    rope_theta: f64,
    rope_axes_dim: Option<[usize; 3]>,
    rope_scaling: Option<serde_json::Value>,
    action_dim: Option<usize>,
    action_gen: bool,
    num_embodiment_domains: usize,
    sound_dim: Option<usize>,
    sound_gen: bool,
    timestep_scale: f32,
    vocab_size: usize,
    hidden_act: String,
    qk_norm_for_text: bool,
    use_und_k_norm_for_gen: bool,
    // Training and upstream coordinate-generation options. Position IDs are explicit.
    #[serde(rename = "attention_dropout")]
    _dropout: Option<f64>,
    #[serde(rename = "dtype")]
    _dtype: Option<String>,
    #[serde(rename = "base_fps")]
    _fps: Option<usize>,
    #[serde(rename = "enable_fps_modulation")]
    _fps_mod: Option<bool>,
    #[serde(rename = "sound_latent_fps")]
    _sound_fps: Option<f64>,
    #[serde(rename = "unified_3d_mrope_reset_spatial_ids")]
    _reset: Option<bool>,
    #[serde(rename = "unified_3d_mrope_temporal_modality_margin")]
    _margin: Option<usize>,
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl RefinerWeights<'_, Snapshot> {
    fn pathway(&self, i: usize, generation: bool) -> Result<Pathway> {
        let c = self.b.config;
        let n = format!("layers.{i}");
        let suffix = if generation { "_moe_gen" } else { "" };
        let stem = format!("{n}.self_attn");
        let proj = |name: &str, input, output| {
            self.b
                .linear(&format!("{stem}.{name}"), input, output, c.attention_bias)
        };
        let q = self.head * c.num_attention_heads;
        let kv = self.head * c.num_key_value_heads;
        let names = if generation {
            [
                "add_q_proj",
                "add_k_proj",
                "add_v_proj",
                "to_add_out",
                "norm_added",
            ]
        } else {
            ["to_q", "to_k", "to_v", "to_out", "norm"]
        };
        let d = self.d;
        let norm = |k: &str| self.norm(&format!("{stem}.{}_{k}", names[4]), self.head);
        let stream = AttentionStream {
            query: proj(names[0], d, q)?,
            key: proj(names[1], d, kv)?,
            value: proj(names[2], d, kv)?,
            norms: if generation || c.qk_norm_for_text {
                Some(HeadNorm::Rms([norm("q")?, norm("k")?]))
            } else {
                None
            },
        };
        let mlp = |key: &str, input, output| {
            self.b
                .linear(&format!("{n}.mlp{suffix}.{key}_proj"), input, output, false)
        };
        let up = mlp("up", d, self.ff)?;
        let down = mlp("down", self.ff, d)?;
        let ff = match c.hidden_act.as_str() {
            "relu2" => FeedForward::Plain(Mlp::new(up, down, Activation::ReluSquared)?),
            "silu" => FeedForward::Gated(Box::new(GatedMlp::new(
                ProjectionPair::separate(mlp("gate", d, self.ff)?, up)?,
                down,
                Activation::Silu,
            )?)),
            _ => anyhow::bail!("unsupported Cosmos 3 activation"),
        };
        Ok(Pathway {
            input: self.norm(&format!("{n}.input_layernorm{suffix}"), d)?,
            attention: Projection {
                stream,
                output: proj(names[3], q, d)?,
            },
            post: self.norm(&format!("{n}.post_attention_layernorm{suffix}"), d)?,
            ff,
        })
    }
}
impl Cosmos3 {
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
            "Cosmos3OmniTransformer".into(),
            config,
        )?;
        let c: Snapshot =
            serde_json::from_value(source.config.clone()).context("Cosmos 3 config")?;
        let p = c.latent_patch_size;
        let d = c.hidden_size;
        let head = c.head_dim;
        let heads = c.num_attention_heads;
        let kv = c.num_key_value_heads;
        let [frames, h, w] = self.extent;
        let valid = |v: usize| (1..=1048576).contains(&v);
        ensure!(
            (1..=64).contains(&p)
                && (1..=256).contains(&c.num_hidden_layers)
                && [
                    self.text_tokens,
                    frames,
                    h,
                    w,
                    c.latent_channel,
                    d,
                    c.intermediate_size,
                    c.vocab_size,
                    head,
                    heads,
                    kv
                ]
                .into_iter()
                .all(valid)
                && head.is_multiple_of(2)
                && heads.is_multiple_of(kv)
                && heads * head <= 1048576
                && c.patch_latent_dim == p * p * c.latent_channel
                && c.timestep_scale > 0.
                && c.timestep_scale.is_finite(),
            "invalid Cosmos 3 geometry or timestep scale"
        );
        let axes = match c.rope_axes_dim {
            Some(v) => v,
            None => match c.rope_scaling.as_ref().and_then(|s| s.get("mrope_section")) {
                Some(v) => serde_json::from_value(v.clone())?,
                None => [24, 20, 20],
            },
        };
        ensure!(
            self.sound_tokens.is_none_or(|t| valid(t) && c.sound_gen)
                && self.action.is_none_or(|a| valid(a.tokens)
                    && c.action_gen
                    && a.domain < c.num_embodiment_domains),
            "invalid or unavailable modality"
        );
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let mut b = Bindings::new(&c, &inspected)?;
        let r = RefinerWeights {
            b: &b,
            d,
            head,
            ff: c.intermediate_size,
            eps: c.rms_norm_eps,
            qk_eps: None,
        };
        let layers = (0..c.num_hidden_layers)
            .map(|i| {
                Ok(Layer {
                    text: r.pathway(i, false)?,
                    generation: r.pathway(i, true)?,
                    prefix_norm: (c.use_und_k_norm_for_gen && !c.qk_norm_for_text)
                        .then(|| r.norm(&format!("layers.{i}.self_attn.k_norm_und_for_gen"), head))
                        .transpose()?,
                })
            })
            .collect::<Result<_>>()?;
        let sound = if c.sound_gen {
            let dim = c
                .sound_dim
                .filter(|&v| valid(v))
                .context("missing sound width")?;
            let sound = Sound {
                tokens: self.sound_tokens.unwrap_or(0),
                input: b.linear("audio_proj_in", dim, d, true)?,
                output: b.linear("audio_proj_out", d, dim, true)?,
                embedding: b.parameter("audio_modality_embed".into(), &[d])?,
            };
            self.sound_tokens.map(|_| sound)
        } else {
            None
        };
        let action = if c.action_gen {
            let width = c
                .action_dim
                .filter(|&v| valid(v))
                .context("missing action width")?;
            let domains = c.num_embodiment_domains;
            ensure!(valid(domains), "invalid domain count");
            let proj = |name: &str, o| -> Result<_> {
                Ok(DomainProjection {
                    bank: b.parameter(
                        format!("action_proj_{name}.fc.weight"),
                        &[domains, d * width],
                    )?,
                    bias: b.parameter(format!("action_proj_{name}.bias.weight"), &[domains, o])?,
                })
            };
            let input = proj("in", d)?;
            let output = proj("out", width)?;
            let embedding = b.parameter("action_modality_embed".into(), &[d])?;
            self.action.map(|a| Action {
                tokens: a.tokens,
                domain: a.domain,
                width,
                input,
                output,
                embedding,
            })
        } else {
            None
        };
        let graph = PackedFlow {
            grid: ClipGrid {
                batch: 1,
                extent: [frames, h.div_ceil(p) * p, w.div_ceil(p) * p],
                patch: [1, p, p],
            },
            crop: [h, w],
            condition_frames: self.condition_frames,
            text_tokens: self.text_tokens,
            embedding: b.parameter("embed_tokens.weight".into(), &[c.vocab_size, d])?,
            input: b.linear("proj_in", c.patch_latent_dim, d, true)?,
            output: b.linear("proj_out", d, c.patch_latent_dim, true)?,
            time: b.flow_time_features("time_embedder", d, 10000., true, 256)?,
            scale: c.timestep_scale,
            heads,
            head,
            axes,
            base: c.rope_theta,
            layers,
            norm: r.norm("norm_moe_gen", d)?,
            sound,
            action,
        }
        .build(budget)?;
        // Validate the unused text head and retire only the known inactive
        // parameters. Unknown tensors must still fail the usage check.
        b.parameter("lm_head.weight".into(), &[c.vocab_size, d])?;
        b.parameter("norm.weight".into(), &[d])?;
        for k in ["lm_head.weight", "norm.weight"] {
            b.tensors.remove(k);
        }
        let last = format!("layers.{}", c.num_hidden_layers - 1);
        for key in [
            "self_attn.to_q",
            "self_attn.to_out",
            "post_attention_layernorm",
            "mlp.up_proj",
            "mlp.down_proj",
        ] {
            b.tensors.remove(&format!("{last}.{key}.weight"));
            if c.attention_bias && matches!(key, "self_attn.to_q" | "self_attn.to_out") {
                b.tensors.remove(&format!("{last}.{key}.bias"));
            }
        }
        if c.qk_norm_for_text {
            b.tensors.remove(&format!("{last}.self_attn.norm_q.weight"));
        }
        if c.hidden_act == "silu" {
            b.tensors.remove(&format!("{last}.mlp.gate_proj.weight"));
        }
        if c.sound_gen && self.sound_tokens.is_none() {
            b.tensors.remove("audio_modality_embed");
            for n in ["in", "out"] {
                for k in ["weight", "bias"] {
                    b.tensors.remove(&format!("audio_proj_{n}.{k}"));
                }
            }
        }
        if c.action_gen && self.action.is_none() {
            b.tensors.remove("action_modality_embed");
            for n in ["in", "out"] {
                for k in ["fc", "bias"] {
                    b.tensors.remove(&format!("action_proj_{n}.{k}.weight"));
                }
            }
        }
        b.finish(graph, inspected, admission)
    }
}

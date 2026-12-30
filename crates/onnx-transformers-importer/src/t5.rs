use crate::{
    CONFIG, ImportOptions, Roles, config::declared_dtype, open_checkpoint_layout,
    read_checkpoint_metadata, registry, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    component::LinearWeights,
    models::{
        dense::{NormalizationKind, QkvWeights},
        encoder::{
            BuiltEncoderModel, BuiltT5DecoderModel, EncoderDefinition, EncoderFfn, EncoderHead,
            EncoderLayerDefinition, EncoderNormPlacement, EncoderPooling, EncoderPosEncoding,
            EncoderQkNorm, EncoderRequestPorts, NonCausalEncoder, NormSpec, T5CrossDecoderLayer,
            T5DecoderDefinition, T5DecoderOptions,
        },
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const SHARED: &str = "shared.weight";
const HEAD: &str = "lm_head.weight";

pub struct ImportedEncoderDecoderCheckpoint {
    pub encoder: BuiltEncoderModel,
    pub decoder: BuiltT5DecoderModel,
    pub encoder_weights: Arc<WeightStore>,
    pub decoder_weights: Arc<WeightStore>,
}

pub(crate) type PreparedEncoderDecoder =
    Box<dyn FnOnce(&AdmittedSafeTensors) -> Result<(EncoderDefinition, T5DecoderOptions)>>;

/// Build an encoder and cached decoder from one admitted checkpoint.
/// The encoder accepts `input_ids` and `attention_mask`; forward that mask as
/// `encoder_attention_mask` to the decoder along with `encoder_hidden_states`.
/// The batch-one decoder expects unpadded target tokens and carries self-attention KV.
pub fn import_encoder_decoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEncoderDecoderCheckpoint> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = resolver::checkpoint_identity(&bytes)?;
    let prepare = registry::encoder_decoder(&identity.model_type).with_context(|| {
        format!(
            "model_type {:?} is not a supported encoder-decoder checkpoint",
            identity.model_type
        )
    })?;
    let resolve = prepare(&bytes, options.context_limit)?;
    let source = open_source(directory, admission.clone(), None)?;
    let (definition, decoder_options) = resolve(&source)?;
    let module = NonCausalEncoder::new(definition, options.graph_limits.max_inline_bytes)
        .context("construct the Mobius encoder-decoder; check source roles and geometry")?;
    let ImportedT5Encoder {
        encoder,
        encoder_weights,
    } = build_encoder(
        &module,
        &options,
        &source,
        admission.clone(),
        Some(NonZeroUsize::MIN),
    )?;
    let mut decoder = module.build_t5_decoder_with_options(
        options.context_limit,
        options.graph_limits,
        decoder_options,
    )?;
    let (graph, decoder_weights) = crate::bind_component(
        "decoder",
        crate::ComponentArtifact::from_parts(decoder.graph, decoder.state_groups),
        &source,
        admission,
    )?;
    (decoder.graph, decoder.state_groups) = graph.into_parts();
    Ok(ImportedEncoderDecoderCheckpoint {
        encoder,
        decoder,
        encoder_weights,
        decoder_weights,
    })
}

pub struct ImportedT5Encoder {
    pub encoder: BuiltEncoderModel,
    pub encoder_weights: Arc<WeightStore>,
}

/// Import a standalone T5EncoderModel or UMT5EncoderModel with explicit token and attention mask inputs.
/// Supply a context limit when the source does not bound relative positions.
pub fn import_t5_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedT5Encoder> {
    import_t5_encoder_batch(directory, admission, options, NonZeroUsize::MIN)
}

/// Build a T5 encoder for independent prompts. None selects a symbolic batch.
pub fn import_t5_encoder_batch(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    batch: impl Into<Option<NonZeroUsize>>,
) -> Result<ImportedT5Encoder> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let (resolve, dtype) = prepare_family(&bytes, options.context_limit, Family::Encoder)?;
    let source = open_source(directory, admission.clone(), dtype)?;
    let (definition, _) = resolve(&source)?;
    let module = NonCausalEncoder::new(definition, options.graph_limits.max_inline_bytes)?;
    build_encoder(&module, &options, &source, admission, batch.into())
}

fn open_source(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    dtype: Option<DataType>,
) -> Result<AdmittedSafeTensors> {
    let fallback = match dtype {
        Some(DataType::Float16) => Some((
            "model.fp16.safetensors",
            "model.safetensors.index.fp16.json",
        )),
        Some(DataType::BFloat16) => Some((
            "model.bf16.safetensors",
            "model.safetensors.index.bf16.json",
        )),
        _ => None,
    };
    let source = open_checkpoint_layout(directory, admission, fallback)?;
    ensure!(
        source.tensors().count() <= 16_384,
        "T5 checkpoint exceeds the 16384-tensor limit; select a supported model"
    );
    Ok(source)
}

fn build_encoder(
    module: &NonCausalEncoder,
    options: &ImportOptions,
    source: &AdmittedSafeTensors,
    admission: Arc<dyn ExternalMappingAdmission>,
    batch: Option<NonZeroUsize>,
) -> Result<ImportedT5Encoder> {
    let mut encoder = module.build_token_batch(
        batch,
        EncoderRequestPorts {
            attention_mask: true,
            ..EncoderRequestPorts::default()
        },
        options.context_limit,
        options.graph_limits,
    )?;
    let (graph, encoder_weights) = crate::bind_component(
        "encoder",
        crate::ComponentArtifact::from_graph(encoder.graph),
        source,
        admission,
    )?;
    encoder.graph = graph.into_parts().0;
    Ok(ImportedT5Encoder {
        encoder,
        encoder_weights,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct T5Config {
    model_type: String,
    scalable_attention: Option<bool>,
    architectures: Option<Vec<String>>,
    d_model: usize,
    d_kv: usize,
    d_ff: usize,
    num_heads: usize,
    num_layers: usize,
    num_decoder_layers: Option<usize>,
    vocab_size: usize,
    #[serde(alias = "max_position_embeddings")]
    n_positions: Option<NonZeroUsize>,
    relative_attention_num_buckets: Option<usize>,
    relative_attention_max_distance: Option<usize>,
    layer_norm_epsilon: f32,
    feed_forward_proj: Option<String>,
    dense_act_fn: Option<String>,
    is_gated_act: Option<bool>,
    is_encoder_decoder: Option<bool>,
    is_decoder: Option<bool>,
    tie_word_embeddings: Option<bool>,
    scale_decoder_outputs: Option<bool>,
    decoder_start_token_id: Option<u32>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "dropout_rate")]
    _dropout_rate: Option<IgnoredAny>,
    #[serde(rename = "initializer_factor")]
    _initializer_factor: Option<IgnoredAny>,
    #[serde(rename = "output_past")]
    _output_past: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
    #[serde(rename = "task_specific_params")]
    _task_specific_params: Option<IgnoredAny>,
    #[serde(rename = "classifier_dropout")]
    _classifier_dropout: Option<IgnoredAny>,
    #[serde(rename = "gradient_checkpointing")]
    _gradient_checkpointing: Option<bool>,
    #[serde(rename = "tokenizer_class")]
    _tokenizer_class: Option<IgnoredAny>,
}

#[derive(Clone, Copy)]
enum Family {
    Encoder,
    T5,
    Mt5,
}

#[derive(Clone, Copy)]
enum FeedForward {
    Relu,
    GatedGelu,
}

struct T5Profile {
    context: usize,
    decoder_layers: usize,
    buckets: usize,
    distance: usize,
    projection_width: usize,
    feed_forward: FeedForward,
    scale_decoder_outputs: bool,
}

pub(crate) fn prepare(
    bytes: &[u8],
    context_limit: Option<NonZeroUsize>,
) -> Result<PreparedEncoderDecoder> {
    prepare_family(bytes, context_limit, Family::T5).map(|(resolve, _)| resolve)
}

pub(crate) fn prepare_mt5(
    bytes: &[u8],
    context_limit: Option<NonZeroUsize>,
) -> Result<PreparedEncoderDecoder> {
    prepare_family(bytes, context_limit, Family::Mt5).map(|(resolve, _)| resolve)
}

fn prepare_family(
    bytes: &[u8],
    context_limit: Option<NonZeroUsize>,
    family: Family,
) -> Result<(PreparedEncoderDecoder, Option<DataType>)> {
    let config: T5Config = serde_json::from_slice(bytes)
        .context("read T5 config.json; supply the original data-only T5 encoder-decoder config")?;
    // UMT5 checkpoints with scalable attention bind a separate relative
    // position bias table for every encoder layer.
    if let Some(enabled) = config.scalable_attention {
        ensure!(
            matches!(family, Family::Encoder) && config.model_type == "umt5" && enabled,
            "expected scalable_attention=true on a standalone UMT5 encoder"
        );
    }
    let (class, default_ffn, scale_decoder_outputs) = match family {
        Family::Encoder => {
            ensure!(
                config.architectures.is_some(),
                "expected a standalone T5 or UMT5 encoder architecture"
            );
            match config.model_type.as_str() {
                "t5" => ("T5EncoderModel", "relu", false),
                "umt5" => ("UMT5EncoderModel", "gated-gelu", false),
                other => anyhow::bail!("unsupported standalone T5 encoder model_type {other:?}"),
            }
        }
        Family::T5 => {
            ensure!(
                !(config.tie_word_embeddings == Some(false)
                    && config.scale_decoder_outputs == Some(true)),
                "T5 tie_word_embeddings=false conflicts with scale_decoder_outputs=true; restore the original scaling declaration"
            );
            // T5's legacy flag governs scaling, not whether the checkpoint loader may tie a missing head.
            let scale = config
                .scale_decoder_outputs
                .unwrap_or(config.tie_word_embeddings != Some(false));
            ("T5ForConditionalGeneration", "relu", scale)
        }
        Family::Mt5 => {
            ensure!(
                config.scale_decoder_outputs.is_none(),
                "mT5 always uses unscaled logits and does not declare scale_decoder_outputs; restore its original config"
            );
            ("MT5ForConditionalGeneration", "gated-gelu", false)
        }
    };
    ensure!(
        config
            .architectures
            .as_ref()
            .is_none_or(|classes| classes.as_slice() == [class])
            && (matches!(family, Family::Encoder) || config.is_encoder_decoder.unwrap_or(true))
            && !config.is_decoder.unwrap_or(false),
        "model_type {:?} requires the {class} architecture",
        config.model_type,
    );
    let (feed_forward, source_activation, gated) =
        match config.feed_forward_proj.as_deref().unwrap_or(default_ffn) {
            "relu" => (FeedForward::Relu, "relu", false),
            "gated-gelu" => (FeedForward::GatedGelu, "gelu_new", true),
            other => anyhow::bail!(
                "unsupported T5 feed_forward_proj={other:?}; supply a relu or gated-gelu checkpoint"
            ),
        };
    ensure!(
        config
            .dense_act_fn
            .as_deref()
            .is_none_or(|act| act == source_activation)
            && config.is_gated_act.is_none_or(|value| value == gated),
        "T5 dense_act_fn={:?} or is_gated_act={:?} disagrees with feed_forward_proj={:?}; restore the derived fields ({source_activation:?}, {gated})",
        config.dense_act_fn,
        config.is_gated_act,
        config.feed_forward_proj
    );
    let decoder_layers = config.num_decoder_layers.unwrap_or(config.num_layers);
    for (field, value) in [
        ("d_model", config.d_model),
        ("d_kv", config.d_kv),
        ("d_ff", config.d_ff),
        ("num_heads", config.num_heads),
        ("num_layers", config.num_layers),
        ("num_decoder_layers", decoder_layers),
        ("vocab_size", config.vocab_size),
    ] {
        ensure!(
            value > 0 && i64::try_from(value).is_ok(),
            "T5 {field}={value} must be positive and fit ONNX Int64"
        );
    }
    ensure!(
        config.num_layers <= 512 && decoder_layers <= 512,
        "T5 encoder and decoder layer counts must each be at most 512"
    );
    ensure!(
        config.layer_norm_epsilon.is_finite() && config.layer_norm_epsilon > 0.,
        "layer_norm_epsilon={} must be finite and positive for T5 RMSNorm",
        config.layer_norm_epsilon
    );
    ensure!(
        config
            .decoder_start_token_id
            .is_none_or(|id| (id as usize) < config.vocab_size),
        "decoder_start_token_id {:?} is outside vocab_size={}; restore the original T5 start token",
        config.decoder_start_token_id,
        config.vocab_size
    );
    let buckets = config.relative_attention_num_buckets.unwrap_or(32);
    let distance = config.relative_attention_max_distance.unwrap_or(128);
    ensure!(
        buckets >= 4
            && buckets.is_multiple_of(2)
            && distance as f32 > (buckets / 2) as f32
            && i64::try_from(buckets).is_ok()
            && i64::try_from(distance).is_ok(),
        "relative_attention_num_buckets={buckets} must be even and at least 4, and relative_attention_max_distance={distance} must exceed half the bucket count; restore the original T5 bias geometry"
    );
    let projection_width = config.num_heads.checked_mul(config.d_kv)
        .filter(|&width| i64::try_from(width).is_ok())
        .context("T5 num_heads * d_kv overflows the projection width; restore the original attention geometry")?;
    let context = config
        .n_positions
        .or(context_limit)
        .context(
            "T5 config does not declare n_positions; provide an explicit import context_limit",
        )?
        .get();
    ensure!(
        i64::try_from(context).is_ok(),
        "T5 context {context} must fit ONNX Int64"
    );
    let profile = T5Profile {
        context,
        decoder_layers,
        buckets,
        distance,
        projection_width,
        feed_forward,
        scale_decoder_outputs,
    };
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    Ok((
        Box::new(move |source| {
            definition(
                config,
                profile,
                dtype,
                source,
                matches!(family, Family::Encoder),
            )
        }),
        dtype,
    ))
}

fn definition(
    config: T5Config,
    profile: T5Profile,
    dtype: Option<DataType>,
    set: &AdmittedSafeTensors,
    encoder_only: bool,
) -> Result<(EncoderDefinition, T5DecoderOptions)> {
    let mut roles = Roles::new(set, SHARED, dtype)?;
    let hidden = config.d_model;
    let vocab = config.vocab_size;
    let width = profile.projection_width;
    let embedding = roles.take(SHARED, &[vocab, hidden])?;
    let mut head = embedding.clone();
    for alias in [
        "encoder.embed_tokens.weight",
        "decoder.embed_tokens.weight",
        HEAD,
    ] {
        if (encoder_only && alias != "encoder.embed_tokens.weight")
            || !roles.source.contains_key(alias)
        {
            continue;
        }
        let binding = roles.take(alias, &[vocab, hidden])?;
        if set.tensor_bytes(alias) == set.tensor_bytes(SHARED) {
            roles.bindings.remove(alias);
        } else if alias == HEAD && !profile.scale_decoder_outputs {
            head = binding;
        } else {
            anyhow::bail!(
                "T5 tied tensor {alias:?} differs from {SHARED}; restore the original tied checkpoint"
            );
        }
    }
    let encoder_bias = roles.take(
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
        &[profile.buckets, config.num_heads],
    )?;
    let norm = |roles: &mut Roles<'_>, stem: &str| -> Result<NormSpec> {
        Ok(NormSpec {
            kind: NormalizationKind::Rms,
            weight: roles.take(&format!("{stem}.weight"), &[hidden])?,
            bias: None,
            epsilon: config.layer_norm_epsilon,
        })
    };
    let projection = |roles: &mut Roles<'_>, stem: &str| roles.linear(stem, width, hidden, false);
    let qkv = |roles: &mut Roles<'_>, stem: &str| -> Result<QkvWeights> {
        Ok(QkvWeights::Separate {
            query: projection(roles, &format!("{stem}.q"))?,
            key: projection(roles, &format!("{stem}.k"))?,
            value: projection(roles, &format!("{stem}.v"))?,
        })
    };
    let ffn = |roles: &mut Roles<'_>, stem: &str| -> Result<EncoderFfn> {
        let down = roles.linear(&format!("{stem}.wo"), hidden, config.d_ff, false)?;
        Ok(match profile.feed_forward {
            FeedForward::Relu => EncoderFfn::Plain {
                up: roles.linear(&format!("{stem}.wi"), config.d_ff, hidden, false)?,
                down,
                activation: Activation::Relu,
            },
            FeedForward::GatedGelu => EncoderFfn::Gated {
                gate: roles.linear(&format!("{stem}.wi_0"), config.d_ff, hidden, false)?,
                up: roles.linear(&format!("{stem}.wi_1"), config.d_ff, hidden, false)?,
                down,
                activation: Activation::GeluTanh,
            },
        })
    };
    let mut layers = Vec::with_capacity(config.num_layers);
    for i in 0..config.num_layers {
        let block = format!("encoder.block.{i}");
        layers.push(
            EncoderLayerDefinition {
                heads: config.num_heads,
                kv_heads: config.num_heads,
                head_width: config.d_kv,
                attention_scale: 1.,
                qkv: qkv(&mut roles, &format!("{block}.layer.0.SelfAttention"))?,
                qk_norm: EncoderQkNorm::None,
                attn_out: roles.linear(
                    &format!("{block}.layer.0.SelfAttention.o"),
                    hidden,
                    width,
                    false,
                )?,
                positional: EncoderPosEncoding::T5RelativeBias {
                    table: if config.model_type == "umt5" && i != 0 {
                        roles.take(
                            &format!(
                                "{block}.layer.0.SelfAttention.relative_attention_bias.weight"
                            ),
                            &[profile.buckets, config.num_heads],
                        )?
                    } else {
                        encoder_bias.clone()
                    },
                    num_buckets: profile.buckets,
                    max_distance: profile.distance,
                },
                symmetric_window: None,
                attn_norm: Some(norm(&mut roles, &format!("{block}.layer.0.layer_norm"))?),
                attn_post_norm: None,
                attn_norm_2: None,
                ffn_norm: Some(norm(&mut roles, &format!("{block}.layer.1.layer_norm"))?),
                ffn_post_norm: None,
                ffn_pre_dwconv: None,
                ffn: ffn(&mut roles, &format!("{block}.layer.1.DenseReluDense"))?,
                per_layer_embed: None,
            }
            .into(),
        );
    }
    let output_norm = norm(&mut roles, "encoder.final_layer_norm")?;
    let t5_decoder = if encoder_only {
        None
    } else {
        let decoder_bias = roles.take(
            "decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
            &[profile.buckets, config.num_heads],
        )?;
        let mut decoder_layers = Vec::with_capacity(profile.decoder_layers);
        for i in 0..profile.decoder_layers {
            let block = format!("decoder.block.{i}");
            let self_attn = format!("{block}.layer.0.SelfAttention");
            let cross = format!("{block}.layer.1.EncDecAttention");
            decoder_layers.push(T5CrossDecoderLayer {
                self_norm: norm(&mut roles, &format!("{block}.layer.0.layer_norm"))?,
                self_qkv: qkv(&mut roles, &self_attn)?,
                self_o: roles.linear(&format!("{self_attn}.o"), hidden, width, false)?,
                self_q_norm: None,
                self_k_norm: None,
                self_rel_bias: Some(decoder_bias.clone()),
                cross_norm: norm(&mut roles, &format!("{block}.layer.1.layer_norm"))?,
                cross_q: projection(&mut roles, &format!("{cross}.q"))?,
                cross_k: projection(&mut roles, &format!("{cross}.k"))?,
                cross_v: projection(&mut roles, &format!("{cross}.v"))?,
                cross_o: roles.linear(&format!("{cross}.o"), hidden, width, false)?,
                cross_q_norm: None,
                cross_k_norm: None,
                ffn_norm: norm(&mut roles, &format!("{block}.layer.2.layer_norm"))?,
                ffn: ffn(&mut roles, &format!("{block}.layer.2.DenseReluDense"))?,
            });
        }
        let decoder_norm = norm(&mut roles, "decoder.final_layer_norm")?;
        let decoder = T5DecoderDefinition {
            heads: config.num_heads,
            kv_heads: config.num_heads,
            cross_kv_heads: config.num_heads,
            head_width: config.d_kv,
            attention_scale: 1.,
            self_rope: None,
            num_buckets: profile.buckets,
            max_distance: profile.distance,
            epsilon: config.layer_norm_epsilon,
            layers: decoder_layers,
            output_norm: decoder_norm,
            output: LinearWeights {
                weight: head,
                bias: None,
                scale: None,
            },
            output_vocab: vocab,
            decoder_start_token_id: config.decoder_start_token_id,
        };
        Some(decoder)
    };
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!("unexpected T5 tensor {name:?}; restore the original encoder-decoder layout");
    }
    Ok((
        EncoderDefinition {
            arch: config.model_type,
            hidden,
            context: profile.context,
            input_vocab: vocab,
            embedding,
            embedding_scale: 1.,
            token_embd_proj: None,
            token_types: None,
            position_embedding: None,
            mask_embeddings: false,
            first_layer_convolution: None,
            embedding_norm: None,
            norm_placement: EncoderNormPlacement::PreNorm,
            per_layer_input: None,
            layers,
            final_norm: Some(output_norm),
            head: EncoderHead::HiddenStates {
                projections: Vec::new(),
                output_dim: hidden,
            },
            pooling: EncoderPooling::None,
            t5_decoder,
            tensors: roles.bindings,
        },
        T5DecoderOptions {
            encoder_attention_mask: true,
            logits_gain: profile
                .scale_decoder_outputs
                .then(|| (hidden as f32).sqrt().recip()),
        },
    ))
}

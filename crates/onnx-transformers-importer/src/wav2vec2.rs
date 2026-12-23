//! Evaluation-only base waveform model from Transformers
//! 7c10499824af65dad91c0f7e0122ab6282d5994c.
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::waveform_transformer_encoder::{
        AffineNorm, Ports, PositionConv, StemConv, StemNorm, TransformerLayer,
        WaveformTransformerEncoder,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{path::Path, sync::Arc};

pub use nxrt_mobius::models::waveform_transformer_encoder::WaveformGeometry;

pub(crate) const REGISTRATION: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new("wav2vec2")
        .with_explicit_component("import_wav2vec2_checkpoint");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveformMask {
    /// Omit the mask input. All input samples and resulting frames participate.
    Unmasked,
    /// Require Int64 `attention_mask` with the same `[batch, samples]` shape
    /// as `input_values`. Rows are a prefix of ones followed by zeros and must
    /// have at least `geometry.receptive_field()` ones.
    RightPadded,
}

/// Float32 mono waveform input `[batch, samples]`, after checkpoint-appropriate
/// audio preprocessing. Batch is nonempty and the input width must be at least
/// `geometry.minimum_samples(batch)`. Mask mode selects the graph input schema.
///
/// Outputs, in order: Float32 `last_hidden_state` `[batch, frames, hidden_size]`
/// and Float32 `extract_features` `[batch, frames, conv_dim[-1]]` (normalized,
/// not linearly projected). Both have `geometry.frames(samples)` frames,
/// including padded queries when present. No logits or text decoding.
pub struct ImportedWav2Vec2 {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub geometry: WaveformGeometry,
}

/// Import the original local SafeTensors for an eval-mode `Wav2Vec2Model`.
/// Audio resampling, input normalization, and validation of the documented
/// waveform and padding geometry are the caller's responsibility. The waveform
/// padding mask is distinct from training/SpecAugment `mask_time_indices`,
/// which this component does not take.
pub fn import_wav2vec2_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
) -> Result<ImportedWav2Vec2> {
    ensure!(
        options.context_limit.is_none(),
        "Wav2Vec2 waveform import does not take a text context_limit; omit that option"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let define = prepare(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let definition = define(&source)?;
    let (graph, geometry) = definition.build(
        options.graph_limits,
        Ports {
            waveform: "input_values",
            attention_mask: (mask == WaveformMask::RightPadded).then_some("attention_mask"),
            hidden: "last_hidden_state",
            features: "extract_features",
        },
    )?;
    let (component, weights) = bind_component(
        "Wav2Vec2 waveform features",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedWav2Vec2 {
        graph: component.into_parts().0,
        weights,
        geometry,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Vec<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    hidden_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    intermediate_size: Option<usize>,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    feat_extract_norm: Option<String>,
    feat_extract_activation: Option<String>,
    conv_dim: Option<Vec<usize>>,
    conv_stride: Option<Vec<usize>>,
    conv_kernel: Option<Vec<usize>>,
    conv_bias: Option<bool>,
    num_feat_extract_layers: Option<usize>,
    num_conv_pos_embeddings: Option<usize>,
    num_conv_pos_embedding_groups: Option<usize>,
    do_stable_layer_norm: Option<bool>,
    add_adapter: Option<bool>,
    adapter_attn_dim: Option<usize>,
    output_hidden_states: Option<bool>,
    output_attentions: Option<bool>,
    is_decoder: Option<bool>,
    is_encoder_decoder: Option<bool>,
    add_cross_attention: Option<bool>,
    mask_time_prob: Option<f32>,
    mask_feature_prob: Option<f32>,
    // Training-only, inactive heads, and metadata do not affect base eval.
    #[serde(rename = "activation_dropout")]
    _activation_dropout: Option<IgnoredAny>,
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout")]
    _hidden_dropout: Option<IgnoredAny>,
    #[serde(rename = "feat_proj_dropout")]
    _feat_proj_dropout: Option<IgnoredAny>,
    #[serde(rename = "feat_quantizer_dropout")]
    _feat_quantizer_dropout: Option<IgnoredAny>,
    #[serde(rename = "final_dropout")]
    _final_dropout: Option<IgnoredAny>,
    #[serde(rename = "layerdrop")]
    _layerdrop: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "apply_spec_augment")]
    _apply_spec_augment: Option<IgnoredAny>,
    #[serde(rename = "mask_time_length")]
    _mask_time_length: Option<IgnoredAny>,
    #[serde(rename = "mask_time_min_masks")]
    _mask_time_min_masks: Option<IgnoredAny>,
    #[serde(rename = "mask_feature_length")]
    _mask_feature_length: Option<IgnoredAny>,
    #[serde(rename = "mask_feature_min_masks")]
    _mask_feature_min_masks: Option<IgnoredAny>,
    #[serde(rename = "num_codevectors_per_group")]
    _num_codevectors_per_group: Option<IgnoredAny>,
    #[serde(rename = "num_codevector_groups")]
    _num_codevector_groups: Option<IgnoredAny>,
    #[serde(rename = "contrastive_logits_temperature")]
    _contrastive_logits_temperature: Option<IgnoredAny>,
    #[serde(rename = "num_negatives")]
    _num_negatives: Option<IgnoredAny>,
    #[serde(rename = "codevector_dim")]
    _codevector_dim: Option<IgnoredAny>,
    #[serde(rename = "proj_codevector_dim")]
    _proj_codevector_dim: Option<IgnoredAny>,
    #[serde(rename = "diversity_loss_weight")]
    _diversity_loss_weight: Option<IgnoredAny>,
    #[serde(rename = "ctc_loss_reduction")]
    _ctc_loss_reduction: Option<IgnoredAny>,
    #[serde(rename = "ctc_zero_infinity")]
    _ctc_zero_infinity: Option<IgnoredAny>,
    #[serde(rename = "use_weighted_layer_sum")]
    _use_weighted_layer_sum: Option<IgnoredAny>,
    #[serde(rename = "classifier_proj_size")]
    _classifier_proj_size: Option<IgnoredAny>,
    #[serde(rename = "tdnn_dim")]
    _tdnn_dim: Option<IgnoredAny>,
    #[serde(rename = "tdnn_kernel")]
    _tdnn_kernel: Option<IgnoredAny>,
    #[serde(rename = "tdnn_dilation")]
    _tdnn_dilation: Option<IgnoredAny>,
    #[serde(rename = "xvector_output_dim")]
    _xvector_output_dim: Option<IgnoredAny>,
    #[serde(rename = "adapter_kernel_size")]
    _adapter_kernel_size: Option<IgnoredAny>,
    #[serde(rename = "adapter_stride")]
    _adapter_stride: Option<IgnoredAny>,
    #[serde(rename = "num_adapter_layers")]
    _num_adapter_layers: Option<IgnoredAny>,
    #[serde(rename = "output_hidden_size")]
    _output_hidden_size: Option<IgnoredAny>,
    #[serde(rename = "vocab_size")]
    _vocab_size: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "tokenizer_class")]
    _tokenizer_class: Option<IgnoredAny>,
    #[serde(rename = "id2label")]
    _id2label: Option<IgnoredAny>,
    #[serde(rename = "label2id")]
    _label2id: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

fn activation(field: &str, value: Option<&str>) -> Result<Activation> {
    Ok(match value.unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        value => anyhow::bail!(
            "Wav2Vec2 {field}={value:?} is unsupported; supply original GELU or ReLU configuration"
        ),
    })
}

pub(crate) fn prepare(
    bytes: &[u8],
) -> Result<impl FnOnce(&AdmittedSafeTensors) -> Result<WaveformTransformerEncoder>> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read Wav2Vec2 config.json; supply the original data-only base-model config")?;
    ensure!(
        c.model_type == "wav2vec2"
            && matches!(c.architectures.as_slice(), [name] if name == "Wav2Vec2Model"),
        "Wav2Vec2 waveform import requires model_type=wav2vec2 and architectures=[Wav2Vec2Model]; got {:?} {:?}. Use original base weights, not a CTC or other task checkpoint",
        c.model_type,
        c.architectures
    );
    for (field, enabled) in [
        ("do_stable_layer_norm", c.do_stable_layer_norm),
        ("add_adapter", c.add_adapter),
        ("is_decoder", c.is_decoder),
        ("is_encoder_decoder", c.is_encoder_decoder),
        ("add_cross_attention", c.add_cross_attention),
        ("output_hidden_states", c.output_hidden_states),
        ("output_attentions", c.output_attentions),
    ] {
        ensure!(
            enabled != Some(true),
            "Wav2Vec2 {field}=true is unsupported; use a standard post-norm base encoder that returns only its final hidden state and normalized features"
        );
    }
    ensure!(
        c.adapter_attn_dim.is_none(),
        "Wav2Vec2 adapter_attn_dim={:?} is unsupported; use adapter-free base weights",
        c.adapter_attn_dim
    );
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "Wav2Vec2 checkpoint dtype {dtype:?} is unsupported; supply original Float32 weights with an explicit dtype declaration, without retyping them"
    );
    let stem_activation = activation(
        "feat_extract_activation",
        c.feat_extract_activation.as_deref(),
    )?;
    let ffn_activation = activation("hidden_act", c.hidden_act.as_deref())?;
    let all_layer_norm = match c.feat_extract_norm.as_deref().unwrap_or("group") {
        "group" => false,
        "layer" => true,
        norm => anyhow::bail!(
            "Wav2Vec2 feat_extract_norm={norm:?} is unsupported; supply original group or layer normalization"
        ),
    };
    let hidden = c.hidden_size.unwrap_or(768);
    let heads = c.num_attention_heads.unwrap_or(12);
    let intermediate = c.intermediate_size.unwrap_or(3072);
    let layer_count = c.num_hidden_layers.unwrap_or(12);
    let epsilon = c.layer_norm_eps.unwrap_or(1e-5);
    let conv_dim = c.conv_dim.unwrap_or_else(|| vec![512; 7]);
    let conv_stride = c.conv_stride.unwrap_or_else(|| vec![5, 2, 2, 2, 2, 2, 2]);
    let conv_kernel = c.conv_kernel.unwrap_or_else(|| vec![10, 3, 3, 3, 3, 2, 2]);
    let conv_bias = c.conv_bias.unwrap_or(false);
    let pos_kernel = c.num_conv_pos_embeddings.unwrap_or(128);
    let pos_groups = c.num_conv_pos_embedding_groups.unwrap_or(16);
    let positive_i64 = |n: usize| n > 0 && i64::try_from(n).is_ok();
    ensure!(
        (1..=32).contains(&conv_dim.len())
            && conv_dim.len() == conv_stride.len()
            && conv_dim.len() == conv_kernel.len()
            && c.num_feat_extract_layers
                .is_none_or(|n| n == conv_dim.len())
            && conv_dim
                .iter()
                .chain(&conv_stride)
                .chain(&conv_kernel)
                .copied()
                .all(positive_i64),
        "Wav2Vec2 conv_dim={conv_dim:?}, conv_stride={conv_stride:?}, conv_kernel={conv_kernel:?}, num_feat_extract_layers={:?} must describe 1 to 32 matching convolutions with positive Int64 geometry",
        c.num_feat_extract_layers
    );
    ensure!(
        positive_i64(hidden)
            && positive_i64(intermediate)
            && (1..=128).contains(&layer_count)
            && heads > 0
            && hidden.is_multiple_of(heads)
            && positive_i64(pos_kernel)
            && pos_groups > 0
            && hidden.is_multiple_of(pos_groups),
        "Wav2Vec2 invalid encoder dimensions: hidden_size={hidden}, num_attention_heads={heads}, intermediate_size={intermediate}, num_hidden_layers={layer_count}, num_conv_pos_embeddings={pos_kernel}, num_conv_pos_embedding_groups={pos_groups}; supply positive Int64 geometry with dividing head/group counts and 1 to 128 Transformer layers"
    );
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "Wav2Vec2 layer_norm_eps={epsilon} must be finite and positive; restore the original epsilon"
    );
    let mask_time = c.mask_time_prob.unwrap_or(0.05);
    let mask_feature = c.mask_feature_prob.unwrap_or(0.);
    ensure!(
        (0. ..=1.).contains(&mask_time) && (0. ..=1.).contains(&mask_feature),
        "Wav2Vec2 mask_time_prob={mask_time}, mask_feature_prob={mask_feature} must be valid probabilities"
    );
    Ok(move |set: &AdmittedSafeTensors| {
        let mut roles = Roles {
            source: set.tensors().collect(),
            bindings: Default::default(),
            dtype: DataType::Float32,
        };
        let mut stem = Vec::with_capacity(conv_dim.len());
        let mut channels = 1;
        for (i, ((output, kernel), stride)) in conv_dim
            .into_iter()
            .zip(conv_kernel)
            .zip(conv_stride)
            .enumerate()
        {
            let root = format!("feature_extractor.conv_layers.{i}");
            let weight = roles.take(&format!("{root}.conv.weight"), &[output, channels, kernel])?;
            let bias = conv_bias
                .then(|| roles.take(&format!("{root}.conv.bias"), &[output]))
                .transpose()?;
            // The individual extractor norms use the PyTorch module default,
            // not the configurable feature-projection/encoder epsilon.
            let path = format!("{root}.layer_norm");
            let norm = if all_layer_norm {
                StemNorm::AcrossChannels(norm(&mut roles, &path, output, 1e-5)?)
            } else if i == 0 {
                StemNorm::AcrossTime(norm(&mut roles, &path, output, 1e-5)?)
            } else {
                StemNorm::None
            };
            stem.push(StemConv {
                weight,
                bias,
                stride,
                norm,
            });
            channels = output;
        }
        let feature_norm = norm(
            &mut roles,
            "feature_projection.layer_norm",
            channels,
            epsilon,
        )?;
        let feature_projection =
            roles.linear("feature_projection.projection", hidden, channels, true)?;
        let pos = "encoder.pos_conv_embed.conv";
        let modern = [
            format!("{pos}.parametrizations.weight.original0"),
            format!("{pos}.parametrizations.weight.original1"),
        ];
        let legacy = [format!("{pos}.weight_g"), format!("{pos}.weight_v")];
        let [magnitude, direction] = match (
            modern
                .iter()
                .any(|key| roles.source.contains_key(key.as_str())),
            legacy
                .iter()
                .any(|key| roles.source.contains_key(key.as_str())),
        ) {
            (true, false) => modern,
            (false, true) => legacy,
            _ => anyhow::bail!(
                "Wav2Vec2 {pos} requires one original weight-normalized pair (parametrizations.weight.original0/original1 or weight_g/weight_v), not a mixed or folded convolution"
            ),
        };
        let position = PositionConv {
            magnitude: roles.take(&magnitude, &[1, 1, pos_kernel])?,
            direction: roles.take(&direction, &[hidden, hidden / pos_groups, pos_kernel])?,
            bias: roles.take(&format!("{pos}.bias"), &[hidden])?,
            groups: pos_groups,
        };
        let input_norm = norm(&mut roles, "encoder.layer_norm", hidden, epsilon)?;
        let mut layers = Vec::with_capacity(layer_count);
        for i in 0..layer_count {
            let path = |role| format!("encoder.layers.{i}.{role}");
            layers.push(TransformerLayer {
                query: roles.linear(&path("attention.q_proj"), hidden, hidden, true)?,
                key: roles.linear(&path("attention.k_proj"), hidden, hidden, true)?,
                value: roles.linear(&path("attention.v_proj"), hidden, hidden, true)?,
                output: roles.linear(&path("attention.out_proj"), hidden, hidden, true)?,
                attention_norm: norm(&mut roles, &path("layer_norm"), hidden, epsilon)?,
                expand: roles.linear(
                    &path("feed_forward.intermediate_dense"),
                    intermediate,
                    hidden,
                    true,
                )?,
                contract: roles.linear(
                    &path("feed_forward.output_dense"),
                    hidden,
                    intermediate,
                    true,
                )?,
                output_norm: norm(&mut roles, &path("final_layer_norm"), hidden, epsilon)?,
            });
        }
        // The base source creates this parameter when either probability is
        // positive. Eval without explicitly supplied mask_time_indices never reads it.
        if mask_time > 0. || mask_feature > 0. {
            roles.take("masked_spec_embed", &[hidden])?;
            roles.bindings.remove("masked_spec_embed");
        }
        ensure!(
            roles.source.is_empty(),
            "unexpected Wav2Vec2 checkpoint tensor {:?}; supply only original Wav2Vec2Model parameters",
            roles.source.keys().next()
        );
        Ok(WaveformTransformerEncoder {
            stem,
            stem_activation,
            feature_norm,
            feature_projection,
            position,
            input_norm,
            heads,
            layers,
            ffn_activation,
            tensors: roles.bindings,
        })
    })
}

fn norm(roles: &mut Roles<'_>, path: &str, width: usize, epsilon: f32) -> Result<AffineNorm> {
    Ok(AffineNorm {
        scale: roles.take(&format!("{path}.weight"), &[width])?,
        bias: roles.take(&format!("{path}.bias"), &[width])?,
        epsilon,
    })
}

use super::{PreparedVision, Size, VisionKind, label_rows, layer_norm, square_patch_grid};
use crate::{Roles, config::declared_dtype};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::clip::{
        AttentionWeights, ClassTokenPlacement, ClassifierPooling, ClipDefinition, FfnWeights,
        LayerWeights, PositionEmbeddingKind, VisionProjector, VisionRotary,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    image_size: Size,
    patch_size: Size,
    num_channels: Option<usize>,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    mlp_ratio: Option<f64>,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    qkv_bias: Option<bool>,
    use_swiglu_ffn: Option<bool>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "_out_features")]
    _out_features: Option<IgnoredAny>,
    #[serde(rename = "_out_indices")]
    _out_indices: Option<IgnoredAny>,
    #[serde(rename = "apply_layernorm")]
    _apply_layernorm: Option<IgnoredAny>,
    #[serde(rename = "attention_probs_dropout_prob")]
    _attention_probs_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "drop_path_rate")]
    _drop_path_rate: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "layerscale_value")]
    _layerscale_value: Option<IgnoredAny>,
    #[serde(rename = "reshape_hidden_states")]
    _reshape_hidden_states: Option<IgnoredAny>,
    #[serde(rename = "stage_names")]
    _stage_names: Option<IgnoredAny>,
    #[serde(rename = "use_mask_token")]
    _use_mask_token: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

struct Geometry {
    image: usize,
    patch: usize,
    positions: usize,
    inner: usize,
    classifier_labels: Option<usize>,
    epsilon: f32,
    activation: Activation,
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    let c: Config = serde_json::from_slice(bytes).context(
        "read DINOv2 config.json; supply the original data-only DINOv2 checkpoint config",
    )?;
    let classifier = match c.architectures.as_deref() {
        None => kind == VisionKind::Classification,
        Some([name]) if name == "Dinov2Model" => false,
        Some([name]) if name == "Dinov2ForImageClassification" => true,
        _ => anyhow::bail!(
            "DINOv2 import supports Dinov2Model or Dinov2ForImageClassification; got {:?}",
            c.architectures
        ),
    };
    ensure!(
        classifier || kind == VisionKind::Features,
        "DINOv2 classification requires a Dinov2ForImageClassification checkpoint; use the feature importer for Dinov2Model"
    );
    ensure!(
        c.use_swiglu_ffn != Some(true),
        "DINOv2 use_swiglu_ffn=true is unsupported; supply an original GELU MLP checkpoint"
    );
    let (image, patch, positions) =
        square_patch_grid("DINOv2", &c.image_size, &c.patch_size, c.num_channels)?;
    let inner = c.hidden_size as f64 * c.mlp_ratio.unwrap_or(4.);
    ensure!(
        (1..=512).contains(&c.num_hidden_layers)
            && c.hidden_size > 0
            && c.num_attention_heads > 0
            && c.hidden_size.is_multiple_of(c.num_attention_heads)
            && (1. ..i64::MAX as f64).contains(&inner)
            && i64::try_from(c.hidden_size).is_ok(),
        "invalid DINOv2 geometry: hidden {}, heads {}, MLP extent {inner}, layers {}; restore a positive head-divisible shape with at most 512 layers",
        c.hidden_size,
        c.num_attention_heads,
        c.num_hidden_layers
    );
    let classifier_labels = classifier
        .then(|| {
            label_rows(
                "DINOv2",
                c.num_labels,
                c.id2label.as_ref(),
                c.label2id.as_ref(),
            )
        })
        .transpose()?;
    let epsilon = c.layer_norm_eps.unwrap_or(1e-6);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "DINOv2 layer_norm_eps must be finite and positive; restore the original epsilon"
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        value => anyhow::bail!(
            "DINOv2 hidden_act={value:?} is unsupported; use the original GELU checkpoint"
        ),
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let geometry = Geometry {
        image,
        patch,
        positions,
        inner: inner as usize,
        classifier_labels,
        epsilon,
        activation,
    };
    Ok(Box::new(move |source| {
        definition(c, geometry, dtype, kind, source)
    }))
}

fn definition(
    c: Config,
    g: Geometry,
    dtype: Option<DataType>,
    kind: VisionKind,
    source: &AdmittedSafeTensors,
) -> Result<ClipDefinition> {
    const WORDS: &str = "embeddings.patch_embeddings.projection.weight";
    ensure!(
        source.tensors().count() <= 16_384,
        "DINOv2 checkpoint exceeds the 16384-tensor limit; select a supported model"
    );
    let prefixed = format!("dinov2.{WORDS}");
    let bare = source.tensors().any(|(name, _)| name == WORDS);
    let has_prefix = source.tensors().any(|(name, _)| name == prefixed);
    ensure!(
        bare != has_prefix,
        "DINOv2 requires exactly one original patch key ({WORDS} or {prefixed}); restore a single vision namespace"
    );
    let prefix = if bare { "" } else { "dinov2." };
    let key = |role: &str| format!("{prefix}{role}");
    let hidden = c.hidden_size;
    let mut roles = Roles::new(source, &key(WORDS), dtype)?;
    let patch_weight = roles.take(&key(WORDS), &[hidden, 3, g.patch, g.patch])?;
    let patch_bias = roles.take(
        &key("embeddings.patch_embeddings.projection.bias"),
        &[hidden],
    )?;
    let cls = roles.take(&key("embeddings.cls_token"), &[1, 1, hidden])?;
    let positions = roles.take(
        &key("embeddings.position_embeddings"),
        &[1, g.positions, hidden],
    )?;
    let mask_token = key("embeddings.mask_token");
    if roles.source.contains_key(mask_token.as_str()) {
        roles.take(&mask_token, &[1, hidden])?;
        roles.bindings.remove(&mask_token);
    }
    let final_norm = layer_norm(&mut roles, &key("layernorm"), hidden)?;
    let mut projector = VisionProjector::EncoderTokens;
    if let Some(labels) = g.classifier_labels {
        let pooled = hidden
            .checked_mul(2)
            .context("DINOv2 CLS-plus-mean width overflows; restore the original hidden size")?;
        let projection = roles.linear("classifier", labels, pooled, true)?;
        if kind == VisionKind::Classification {
            projector = VisionProjector::Classifier {
                pooling: ClassifierPooling::ClassAndMeanPatches,
                projection,
            };
        } else {
            roles.bindings.remove(&projection.weight);
            if let Some(bias) = projection.bias {
                roles.bindings.remove(&bias);
            }
        }
    }
    let current = roles
        .source
        .contains_key(key("encoder.layer.0.attention.q_proj.weight").as_str());
    let (qkv, output) = if current {
        (
            ["attention.q_proj", "attention.k_proj", "attention.v_proj"],
            "attention.o_proj",
        )
    } else {
        (
            [
                "attention.attention.query",
                "attention.attention.key",
                "attention.attention.value",
            ],
            "attention.output.dense",
        )
    };
    let mut layers = Vec::with_capacity(c.num_hidden_layers);
    for index in 0..c.num_hidden_layers {
        let path = |role| key(&format!("encoder.layer.{index}.{role}"));
        let [q, k, v] = qkv;
        let bias = c.qkv_bias.unwrap_or(true);
        layers.push(LayerWeights {
            norm1: layer_norm(&mut roles, &path("norm1"), hidden)?,
            attention: AttentionWeights::Separate {
                query: roles.linear(&path(q), hidden, hidden, bias)?,
                key: roles.linear(&path(k), hidden, hidden, bias)?,
                value: roles.linear(&path(v), hidden, hidden, bias)?,
            },
            q_norm: None,
            k_norm: None,
            attention_output: roles.linear(&path(output), hidden, hidden, true)?,
            attention_post_norm: None,
            ffn_post_norm: None,
            ls1: Some(roles.take(&path("layer_scale1.lambda1"), &[hidden])?),
            norm2: layer_norm(&mut roles, &path("norm2"), hidden)?,
            ffn: FfnWeights::TwoLayer {
                up: roles.linear(&path("mlp.fc1"), g.inner, hidden, true)?,
                down: roles.linear(&path("mlp.fc2"), hidden, g.inner, true)?,
                activation: g.activation,
            },
            ls2: Some(roles.take(&path("layer_scale2.lambda1"), &[hidden])?),
        });
    }
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected DINOv2 tensor {name:?}; restore one original unmasked DINOv2 namespace and the declared head"
        );
    }
    Ok(ClipDefinition {
        bounds: BTreeMap::new(),
        normalize_values: false,
        image_size: g.image,
        patch_size: g.patch,
        hidden,
        heads: c.num_attention_heads,
        feed_forward: g.inner,
        epsilon: g.epsilon,
        projector_epsilon: g.epsilon,
        input_scale_bias: None,
        kq_scale: None,
        feature_tap: None,
        feature_layers: vec![],
        patch_weight,
        patch_weight_temporal: None,
        patch_bias: Some(patch_bias),
        class_token: ClassTokenPlacement::Prefix(cls),
        positions: PositionEmbeddingKind::Table1D {
            key: positions,
            resize_2d: false,
        },
        rotary: VisionRotary::None,
        pre_norm: None,
        post_norm: Some(final_norm),
        layers,
        projector,
        declared_projection: if kind == VisionKind::Features {
            Some(hidden)
        } else {
            g.classifier_labels
        },
        tensors: roles.bindings,
        allowed_extra_prefixes: vec![],
        row_break: None,
    })
}

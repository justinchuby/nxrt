use crate::{Roles, config::declared_dtype, vision::PreparedVisionClassifier};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::clip::{
        AttentionWeights, ClassTokenPlacement, ClipDefinition, FfnWeights, LayerWeights, NormKind,
        NormWeights, PositionEmbeddingKind, VisionProjector, VisionRotary,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

const PATCH: &str = "vit.embeddings.patch_embeddings.projection";

#[derive(Deserialize)]
#[serde(untagged)]
enum Size {
    Square(usize),
    Pair([usize; 2]),
}

impl Size {
    fn square(&self, field: &str) -> Result<usize> {
        let n = match *self {
            Self::Square(n) => n,
            Self::Pair([h, w]) => {
                ensure!(
                    h == w,
                    "ViT {field}={h}x{w} is not square; supply the original square RGB profile"
                );
                h
            }
        };
        ensure!(
            n > 0 && i64::try_from(n).is_ok(),
            "ViT {field}={n} must be positive and fit ONNX Int64; restore the original size"
        );
        Ok(n)
    }
}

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
    intermediate_size: usize,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    qkv_bias: Option<bool>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attention_probs_dropout_prob")]
    _attention_probs_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "encoder_stride")]
    _encoder_stride: Option<IgnoredAny>,
    #[serde(rename = "pooler_act")]
    _pooler_act: Option<IgnoredAny>,
    #[serde(rename = "pooler_output_size")]
    _pooler_output_size: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

struct Geometry {
    image: usize,
    patch: usize,
    positions: usize,
    labels: usize,
    epsilon: f32,
    activation: Activation,
}

pub(crate) fn prepare(bytes: &[u8]) -> Result<PreparedVisionClassifier> {
    let c: Config = serde_json::from_slice(bytes).context(
        "read ViT config.json; supply the original data-only ViTForImageClassification config",
    )?;
    ensure!(
        c.architectures
            .as_ref()
            .is_none_or(|names| names.as_slice() == ["ViTForImageClassification"]),
        "ViT image classification requires ViTForImageClassification; got {:?}",
        c.architectures
    );
    let image = c.image_size.square("image_size")?;
    let patch = c.patch_size.square("patch_size")?;
    ensure!(
        c.num_channels.unwrap_or(3) == 3 && image.is_multiple_of(patch),
        "ViT requires a square three-channel image divisible by the patch size; got image {image}, patch {patch}, channels {:?}",
        c.num_channels
    );
    let positions = (image / patch)
        .checked_pow(2)
        .and_then(|n| n.checked_add(1))
        .filter(|&n| i64::try_from(n).is_ok())
        .context(
            "ViT patch grid and class token exceed ONNX Int64; restore the original image geometry",
        )?;
    ensure!(
        (1..=512).contains(&c.num_hidden_layers)
            && c.hidden_size > 0
            && c.num_attention_heads > 0
            && c.hidden_size.is_multiple_of(c.num_attention_heads)
            && c.intermediate_size > 0
            && i64::try_from(c.hidden_size).is_ok()
            && i64::try_from(c.intermediate_size).is_ok(),
        "invalid ViT geometry: hidden {}, heads {}, MLP {}, layers {}; restore a positive head-divisible shape with at most 512 layers",
        c.hidden_size,
        c.num_attention_heads,
        c.intermediate_size,
        c.num_hidden_layers
    );
    let labels = c
        .num_labels
        .or_else(|| c.id2label.as_ref().map(BTreeMap::len))
        .unwrap_or(2);
    ensure!(
        labels > 0
            && i64::try_from(labels).is_ok()
            && c.id2label
                .as_ref()
                .is_none_or(|map| map.keys().copied().eq(0..labels))
            && c.label2id
                .as_ref()
                .is_none_or(|map| map.iter().all(|(name, &id)| {
                    id < labels
                        && c.id2label
                            .as_ref()
                            .is_none_or(|reverse| reverse.get(&id) == Some(name))
                })),
        "ViT label metadata must describe {labels} positive contiguous classifier rows; restore the original label indices"
    );
    let epsilon = c.layer_norm_eps.unwrap_or(1e-12);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "ViT layer_norm_eps must be finite and positive; restore the original epsilon"
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        value => anyhow::bail!(
            "ViT hidden_act={value:?} is unsupported; supply the original GELU checkpoint"
        ),
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let geometry = Geometry {
        image,
        patch,
        positions,
        labels,
        epsilon,
        activation,
    };
    Ok(Box::new(move |source| {
        definition(c, geometry, dtype, source)
    }))
}

struct LayerRoles {
    root: &'static str,
    qkv: [&'static str; 3],
    o: &'static str,
    up: &'static str,
    down: &'static str,
}

const LEGACY: LayerRoles = LayerRoles {
    root: "vit.encoder.layer",
    qkv: [
        "attention.attention.query",
        "attention.attention.key",
        "attention.attention.value",
    ],
    o: "attention.output.dense",
    up: "intermediate.dense",
    down: "output.dense",
};
const CURRENT: LayerRoles = LayerRoles {
    root: "vit.layers",
    qkv: ["attention.q_proj", "attention.k_proj", "attention.v_proj"],
    o: "attention.o_proj",
    up: "mlp.fc1",
    down: "mlp.fc2",
};

fn definition(
    c: Config,
    g: Geometry,
    dtype: Option<DataType>,
    source: &AdmittedSafeTensors,
) -> Result<ClipDefinition> {
    ensure!(
        source.tensors().count() <= 16_384,
        "ViT checkpoint exceeds the 16384-tensor limit; select a supported model"
    );
    let hidden = c.hidden_size;
    let mut roles = Roles::new(source, &format!("{PATCH}.weight"), dtype)?;
    let patch_weight = roles.take(&format!("{PATCH}.weight"), &[hidden, 3, g.patch, g.patch])?;
    let patch_bias = roles.take(&format!("{PATCH}.bias"), &[hidden])?;
    let class_token = roles.take("vit.embeddings.cls_token", &[1, 1, hidden])?;
    let positions = roles.take(
        "vit.embeddings.position_embeddings",
        &[1, g.positions, hidden],
    )?;
    let norm = |roles: &mut Roles<'_>, stem: &str| -> Result<_> {
        Ok(NormWeights {
            scale: roles.take(&format!("{stem}.weight"), &[hidden])?,
            bias: Some(roles.take(&format!("{stem}.bias"), &[hidden])?),
            kind: NormKind::LayerNorm,
        })
    };
    let final_norm = norm(&mut roles, "vit.layernorm")?;
    let classifier = roles.linear("classifier", g.labels, hidden, true)?;
    let spec = if roles
        .source
        .contains_key("vit.layers.0.layernorm_before.weight")
    {
        CURRENT
    } else {
        LEGACY
    };
    let mut layers = Vec::with_capacity(c.num_hidden_layers);
    for index in 0..c.num_hidden_layers {
        let path = |name| format!("{}.{index}.{name}", spec.root);
        let [q, k, v] = spec.qkv;
        let bias = c.qkv_bias.unwrap_or(true);
        layers.push(LayerWeights {
            norm1: norm(&mut roles, &path("layernorm_before"))?,
            attention: AttentionWeights::Separate {
                query: roles.linear(&path(q), hidden, hidden, bias)?,
                key: roles.linear(&path(k), hidden, hidden, bias)?,
                value: roles.linear(&path(v), hidden, hidden, bias)?,
            },
            q_norm: None,
            k_norm: None,
            attention_output: roles.linear(&path(spec.o), hidden, hidden, true)?,
            attention_post_norm: None,
            ffn_post_norm: None,
            ls1: None,
            norm2: norm(&mut roles, &path("layernorm_after"))?,
            ffn: FfnWeights::TwoLayer {
                up: roles.linear(&path(spec.up), c.intermediate_size, hidden, true)?,
                down: roles.linear(&path(spec.down), hidden, c.intermediate_size, true)?,
                activation: g.activation,
            },
            ls2: None,
        });
    }
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected ViT classifier tensor {name:?}; restore one original ViT classification namespace without pretraining-only tensors"
        );
    }
    Ok(ClipDefinition {
        bounds: BTreeMap::new(),
        normalize_values: false,
        image_size: g.image,
        patch_size: g.patch,
        hidden,
        heads: c.num_attention_heads,
        feed_forward: c.intermediate_size,
        epsilon: g.epsilon,
        projector_epsilon: g.epsilon,
        input_scale_bias: None,
        kq_scale: None,
        feature_tap: None,
        feature_layers: vec![],
        patch_weight,
        patch_weight_temporal: None,
        patch_bias: Some(patch_bias),
        class_token: ClassTokenPlacement::Prefix(class_token),
        positions: PositionEmbeddingKind::Table1D {
            key: positions,
            resize_2d: false,
        },
        rotary: VisionRotary::None,
        pre_norm: None,
        post_norm: Some(final_norm),
        layers,
        projector: VisionProjector::ClassTokenLinear(classifier),
        declared_projection: Some(g.labels),
        tensors: roles.bindings,
        allowed_extra_prefixes: vec![],
        row_break: None,
    })
}

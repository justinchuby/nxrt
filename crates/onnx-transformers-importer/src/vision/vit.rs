use super::{
    PreparedVision, Size, VisionDefinition, VisionKind, label_rows, layer_norm, square_patch_grid,
};
use crate::{Roles, config::declared_dtype};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::clip::{
        AttentionWeights, ClassTokenPlacement, ClassifierPooling, ClipDefinition,
        ExtraTokenPositions, FfnWeights, LayerWeights, PositionEmbeddingKind, VisionProjector,
        VisionRotary,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

const PATCH: &str = "embeddings.patch_embeddings.projection";

#[derive(Clone, Copy)]
struct Profile {
    name: &'static str,
    prefix: &'static str,
    base: &'static str,
    classifier: &'static str,
    teacher: Option<&'static str>,
    prefix_tokens: PrefixTokens,
    pooling: ClassifierPooling,
    epsilon: f32,
}

#[derive(Clone, Copy)]
enum PrefixTokens {
    None,
    Class,
    ClassAndPositioned(&'static str),
}

impl PrefixTokens {
    fn len(self) -> usize {
        match self {
            Self::None => 0,
            Self::Class => 1,
            Self::ClassAndPositioned(_) => 2,
        }
    }

    fn bind(
        self,
        roles: &mut Roles<'_>,
        key: impl Fn(&str) -> String,
        hidden: usize,
    ) -> Result<ClassTokenPlacement> {
        let mut class = || roles.take(&key("embeddings.cls_token"), &[1, 1, hidden]);
        Ok(match self {
            Self::None => ClassTokenPlacement::None,
            Self::Class => ClassTokenPlacement::Prefix(class()?),
            Self::ClassAndPositioned(extra) => ClassTokenPlacement::PrefixWithExtra {
                class: class()?,
                extra: roles.take(&key(extra), &[1, 1, hidden])?,
                positions: ExtraTokenPositions::Included,
            },
        })
    }
}

const VIT: Profile = Profile {
    name: "ViT",
    prefix: "vit",
    base: "ViTModel",
    classifier: "ViTForImageClassification",
    teacher: None,
    prefix_tokens: PrefixTokens::Class,
    pooling: ClassifierPooling::ClassToken,
    epsilon: 1e-12,
};
const MSN: Profile = Profile {
    name: "ViT-MSN",
    prefix: "vit",
    base: "ViTMSNModel",
    classifier: "ViTMSNForImageClassification",
    teacher: None,
    prefix_tokens: PrefixTokens::Class,
    pooling: ClassifierPooling::ClassToken,
    epsilon: 1e-6,
};
const DEIT: Profile = Profile {
    name: "DeiT",
    prefix: "deit",
    base: "DeiTModel",
    classifier: "DeiTForImageClassification",
    teacher: Some("DeiTForImageClassificationWithTeacher"),
    prefix_tokens: PrefixTokens::ClassAndPositioned("embeddings.distillation_token"),
    pooling: ClassifierPooling::ClassToken,
    epsilon: 1e-12,
};
const IJEPA: Profile = Profile {
    name: "I-JEPA",
    prefix: "ijepa",
    base: "IJepaModel",
    classifier: "IJepaForImageClassification",
    teacher: None,
    prefix_tokens: PrefixTokens::None,
    pooling: ClassifierPooling::MeanPatches,
    epsilon: 1e-12,
};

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
    // Older I-JEPA configs record the training ratio; the layers use intermediate_size.
    #[serde(rename = "mlp_ratio")]
    _mlp_ratio: Option<IgnoredAny>,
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
    pooler_output_size: Option<usize>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

struct Geometry {
    image: usize,
    patch: usize,
    positions: usize,
    head: Option<Head>,
    epsilon: f32,
    activation: Activation,
}

enum Head {
    Single(usize),
    PrefixPair(usize),
}

impl Head {
    fn omit(&self, roles: &mut Roles<'_>, hidden: usize) -> Result<()> {
        let (stems, labels): (&[_], _) = match *self {
            Self::Single(labels) => (&["classifier"], labels),
            Self::PrefixPair(labels) => (&["cls_classifier", "distillation_classifier"], labels),
        };
        for stem in stems {
            roles.omit(&format!("{stem}.weight"), &[labels, hidden])?;
            roles.omit(&format!("{stem}.bias"), &[labels])?;
        }
        Ok(())
    }

    fn bind(
        &self,
        roles: &mut Roles<'_>,
        hidden: usize,
        pooling: ClassifierPooling,
    ) -> Result<(VisionProjector, usize)> {
        Ok(match *self {
            Self::Single(labels) => (
                VisionProjector::Classifier {
                    pooling,
                    projection: roles.linear("classifier", labels, hidden, true)?,
                },
                labels,
            ),
            Self::PrefixPair(labels) => (
                VisionProjector::PrefixPairClassifier {
                    first: roles.linear("cls_classifier", labels, hidden, true)?,
                    second: roles.linear("distillation_classifier", labels, hidden, true)?,
                },
                labels,
            ),
        })
    }
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    prepare_profile(bytes, kind, VIT)
}

pub(crate) fn prepare_msn(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    prepare_profile(bytes, kind, MSN)
}

pub(crate) fn prepare_deit(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    prepare_profile(bytes, kind, DEIT)
}

pub(crate) fn prepare_ijepa(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    prepare_profile(bytes, kind, IJEPA)
}

fn prepare_profile(bytes: &[u8], kind: VisionKind, profile: Profile) -> Result<PreparedVision> {
    let c: Config = serde_json::from_slice(bytes).with_context(|| {
        format!(
            "read {} config.json; supply the original data-only config",
            profile.name
        )
    })?;
    let head: Option<fn(usize) -> Head> = match c.architectures.as_deref() {
        None if kind == VisionKind::Features => None,
        Some([name]) if name == profile.base => None,
        None => Some(Head::Single),
        Some([name]) if name == profile.classifier => Some(Head::Single),
        Some([name]) if profile.teacher == Some(name.as_str()) => Some(Head::PrefixPair),
        _ => anyhow::bail!(
            "{} import requires {} or {}{}; got {:?}",
            profile.name,
            profile.base,
            profile.classifier,
            profile
                .teacher
                .map_or(String::new(), |name| format!(" or {name}")),
            c.architectures
        ),
    };
    ensure!(
        head.is_some() || kind == VisionKind::Features,
        "{} classification requires {}; use the feature importer for {}",
        profile.name,
        profile.classifier,
        profile.base
    );
    let (image, patch, positions) = square_patch_grid(
        profile.name,
        &c.image_size,
        &c.patch_size,
        c.num_channels,
        profile.prefix_tokens.len(),
    )?;
    ensure!(
        (1..=512).contains(&c.num_hidden_layers)
            && c.hidden_size > 0
            && c.num_attention_heads > 0
            && c.hidden_size.is_multiple_of(c.num_attention_heads)
            && c.intermediate_size > 0
            && i64::try_from(c.hidden_size).is_ok()
            && i64::try_from(c.intermediate_size).is_ok(),
        "invalid {} geometry: hidden {}, heads {}, MLP {}, layers {}; restore a positive head-divisible shape with at most 512 layers",
        profile.name,
        c.hidden_size,
        c.num_attention_heads,
        c.intermediate_size,
        c.num_hidden_layers
    );
    let head = head
        .map(|head| {
            label_rows(
                profile.name,
                c.num_labels,
                c.id2label.as_ref(),
                c.label2id.as_ref(),
            )
            .map(head)
        })
        .transpose()?;
    let epsilon = c.layer_norm_eps.unwrap_or(profile.epsilon);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "{} layer_norm_eps must be finite and positive; restore the original epsilon",
        profile.name
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        value => anyhow::bail!(
            "{} hidden_act={value:?} is unsupported; supply the original GELU checkpoint",
            profile.name
        ),
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let geometry = Geometry {
        image,
        patch,
        positions,
        head,
        epsilon,
        activation,
    };
    Ok(Box::new(move |source| {
        definition(c, geometry, dtype, kind, profile, source)
            .map(|d| VisionDefinition::Transformer(Box::new(d)))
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
    root: "encoder.layer",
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
    root: "layers",
    qkv: ["attention.q_proj", "attention.k_proj", "attention.v_proj"],
    o: "attention.o_proj",
    up: "mlp.fc1",
    down: "mlp.fc2",
};

fn definition(
    c: Config,
    g: Geometry,
    dtype: Option<DataType>,
    kind: VisionKind,
    profile: Profile,
    source: &AdmittedSafeTensors,
) -> Result<ClipDefinition> {
    ensure!(
        source.tensors().count() <= 16_384,
        "{} checkpoint exceeds the 16384-tensor limit; select a supported model",
        profile.name
    );
    let hidden = c.hidden_size;
    let patch_name = format!("{PATCH}.weight");
    let prefixed = format!("{}.{patch_name}", profile.prefix);
    let bare = source.tensors().any(|(name, _)| name == patch_name);
    let has_prefix = source.tensors().any(|(name, _)| name == prefixed);
    ensure!(
        bare != has_prefix,
        "{} requires one original patch key ({patch_name} or {prefixed}); restore a single vision namespace",
        profile.name
    );
    let key = |role: &str| {
        if bare {
            role.to_owned()
        } else {
            format!("{}.{role}", profile.prefix)
        }
    };
    let mut roles = Roles::new(source, &key(&patch_name), dtype)?;
    let patch_weight = roles.take(&key(&patch_name), &[hidden, 3, g.patch, g.patch])?;
    let patch_bias = roles.take(&key(&format!("{PATCH}.bias")), &[hidden])?;
    let class_token = profile.prefix_tokens.bind(&mut roles, key, hidden)?;
    let positions = roles.take(
        &key("embeddings.position_embeddings"),
        &[1, g.positions, hidden],
    )?;
    let final_norm = layer_norm(&mut roles, &key("layernorm"), hidden)?;
    roles.omit(&key("embeddings.mask_token"), &[1, 1, hidden])?;
    let (projector, projected) = match kind {
        VisionKind::Features => {
            let width = c.pooler_output_size.unwrap_or(hidden);
            roles.omit(&key("pooler.dense.weight"), &[width, hidden])?;
            roles.omit(&key("pooler.dense.bias"), &[width])?;
            if let Some(head) = &g.head {
                head.omit(&mut roles, hidden)?;
            }
            (VisionProjector::EncoderTokens, hidden)
        }
        VisionKind::Classification => g.head.as_ref()
            .with_context(|| format!("{} classification is missing its label geometry; supply the original classifier config", profile.name))?
            .bind(&mut roles, hidden, profile.pooling)?,
    };
    let spec = if roles
        .source
        .contains_key(key("layers.0.layernorm_before.weight").as_str())
    {
        CURRENT
    } else {
        LEGACY
    };
    let mut layers = Vec::with_capacity(c.num_hidden_layers);
    for index in 0..c.num_hidden_layers {
        let path = |name| key(&format!("{}.{index}.{name}", spec.root));
        let [q, k, v] = spec.qkv;
        let bias = c.qkv_bias.unwrap_or(true);
        layers.push(LayerWeights {
            norm1: layer_norm(&mut roles, &path("layernorm_before"), hidden)?,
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
            norm2: layer_norm(&mut roles, &path("layernorm_after"), hidden)?,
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
            "unexpected {} tensor {name:?}; restore one original vision namespace without pretraining-only tensors",
            profile.name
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
        class_token,
        positions: PositionEmbeddingKind::Table1D {
            key: positions,
            resize_2d: false,
        },
        rotary: VisionRotary::None,
        pre_norm: None,
        post_norm: Some(final_norm),
        layers,
        projector,
        declared_projection: Some(projected),
        tensors: roles.bindings,
        allowed_extra_prefixes: vec![],
        row_break: None,
    })
}

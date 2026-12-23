use super::{PreparedVision, Size, VisionDefinition, VisionKind, label_rows, square_patch_grid};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::relative_bias_vision::{
        AffineNormWeights, FixedGrid, Pooling, RelativeBiasBlock, RelativeBiasOutput,
        RelativeBiasVision,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

pub(crate) const BEIT: FamilyRegistration = FamilyRegistration::new(BEIT_SOURCE.model_type)
    .with_vision(|bytes, kind| prepare(bytes, kind, BEIT_SOURCE));
pub(crate) const DATA2VEC_VISION: FamilyRegistration =
    FamilyRegistration::new(DATA2VEC_SOURCE.model_type)
        .with_vision(|bytes, kind| prepare(bytes, kind, DATA2VEC_SOURCE));

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Vec<String>,
    image_size: Size,
    patch_size: usize,
    num_channels: Option<usize>,
    hidden_size: usize,
    num_attention_heads: usize,
    head_dim: Option<usize>,
    num_hidden_layers: usize,
    intermediate_size: usize,
    layer_norm_eps: Option<f32>,
    hidden_act: Option<String>,
    layer_scale_init_value: Option<f64>,
    use_mean_pooling: Option<bool>,
    use_absolute_position_embeddings: Option<bool>,
    use_relative_position_bias: Option<bool>,
    use_shared_relative_position_bias: Option<bool>,
    use_mask_token: Option<bool>,
    is_decoder: Option<bool>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
    pruned_heads: Option<BTreeMap<usize, Vec<usize>>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    // Training and backbone metadata do not affect inference logits.
    #[serde(rename = "attention_probs_dropout_prob")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout: Option<IgnoredAny>,
    #[serde(rename = "drop_path_rate")]
    _drop_path: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer: Option<IgnoredAny>,
    vocab_size: Option<usize>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<IgnoredAny>,
    #[serde(rename = "pool_scales")]
    _pool_scales: Option<IgnoredAny>,
    #[serde(rename = "use_auxiliary_head")]
    _use_auxiliary_head: Option<IgnoredAny>,
    #[serde(rename = "auxiliary_loss_weight")]
    _auxiliary_loss_weight: Option<IgnoredAny>,
    #[serde(rename = "auxiliary_channels")]
    _auxiliary_channels: Option<IgnoredAny>,
    #[serde(rename = "auxiliary_num_convs")]
    _auxiliary_num_convs: Option<IgnoredAny>,
    #[serde(rename = "auxiliary_concat_input")]
    _auxiliary_concat_input: Option<IgnoredAny>,
    #[serde(rename = "semantic_loss_ignore_index")]
    _semantic_loss_ignore_index: Option<IgnoredAny>,
    #[serde(rename = "add_fpn")]
    _add_fpn: Option<IgnoredAny>,
    #[serde(rename = "reshape_hidden_states")]
    _reshape_hidden_states: Option<IgnoredAny>,
    #[serde(rename = "out_features", alias = "_out_features")]
    _out_features: Option<IgnoredAny>,
    #[serde(rename = "out_indices", alias = "_out_indices")]
    _out_indices: Option<IgnoredAny>,
    #[serde(rename = "segmentation_indices")]
    _segmentation_indices: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
}

fn prepare(bytes: &[u8], kind: VisionKind, source: SourceProfile) -> Result<PreparedVision> {
    let task = match kind {
        VisionKind::Classification => Task::Classification,
        VisionKind::Features => Task::Features,
    };
    prepare_task(bytes, task, source)
}

pub(super) fn prepare_masked_beit(bytes: &[u8]) -> Result<PreparedVision> {
    prepare_task(bytes, Task::MaskedTokens, BEIT_SOURCE)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Task {
    Classification,
    Features,
    MaskedTokens,
}

fn prepare_task(bytes: &[u8], task: Task, source: SourceProfile) -> Result<PreparedVision> {
    let family = source.family;
    let c: Config = serde_json::from_slice(bytes).with_context(|| {
        format!("read {family} config.json; supply the original data-only vision config")
    })?;
    let classifier = c.architectures == [source.classifier];
    let base = c.architectures == [source.encoder];
    let masked = task == Task::MaskedTokens;
    let expected_architecture = match task {
        Task::Features => format!("{} or {}", source.encoder, source.classifier),
        Task::Classification => source.classifier.to_owned(),
        Task::MaskedTokens => "BeitForMaskedImageModeling".into(),
    };
    let admissible = match task {
        Task::Features => base || classifier,
        Task::Classification => classifier,
        Task::MaskedTokens => c.architectures == [expected_architecture.as_str()],
    };
    ensure!(
        c.model_type == source.model_type && admissible,
        "{family} import requires model_type={} with {expected_architecture}; got {:?} {:?}",
        source.model_type,
        c.model_type,
        c.architectures
    );
    ensure!(
        task != Task::Classification || !c.use_mask_token.unwrap_or(false),
        "{family} use_mask_token=true is outside the unmasked classification profile; supply an original classifier without a mask token"
    );
    ensure!(
        !masked || c.use_mask_token == Some(true),
        "BEiT masked image modeling requires use_mask_token=true; restore the original pretraining config and learned mask token"
    );
    ensure!(
        !c.is_decoder.unwrap_or(false),
        "{family} is_decoder=true is outside the bidirectional vision profile; restore the original encoder config"
    );
    ensure!(
        !c.output_attentions.unwrap_or(false) && !c.output_hidden_states.unwrap_or(false),
        "{family} output_attentions and intermediate output_hidden_states are unsupported; disable optional encoder outputs"
    );
    ensure!(
        c.pruned_heads.as_ref().is_none_or(BTreeMap::is_empty),
        "{family} pruned_heads is unsupported; supply an original unpruned checkpoint"
    );
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "{family} config dtype {dtype:?} is unsupported: this profile requires explicit Float32 and original Float32 weights for matching attention and pooling computation"
    );
    let (image, patch, _) = square_patch_grid(
        family,
        &c.image_size,
        &Size::Scalar(c.patch_size),
        c.num_channels,
        1,
    )?;
    ensure!(
        (1..=512).contains(&c.num_hidden_layers)
            && c.intermediate_size > 0
            && i64::try_from(c.intermediate_size).is_ok(),
        "{family} needs 1–512 layers and a positive Int64 intermediate_size; got layers {}, intermediate_size {}",
        c.num_hidden_layers,
        c.intermediate_size
    );
    let head_dim = if let Some(width) = c.head_dim {
        ensure!(
            source.explicit_head_dim,
            "{family} derives head width from hidden_size and num_attention_heads and does not use head_dim={width}; restore the original config"
        );
        width
    } else {
        ensure!(
            c.num_attention_heads > 0 && c.hidden_size.is_multiple_of(c.num_attention_heads),
            "{family} hidden_size {} must divide into num_attention_heads {} without an explicit head_dim",
            c.hidden_size,
            c.num_attention_heads
        );
        c.hidden_size / c.num_attention_heads
    };
    let grid = FixedGrid::new(
        image,
        patch,
        c.num_channels.unwrap_or(3),
        c.hidden_size,
        c.num_attention_heads,
        head_dim,
    )?;
    let labels = classifier
        .then(|| {
            label_rows(
                family,
                c.num_labels,
                c.id2label.as_ref(),
                c.label2id.as_ref(),
            )
        })
        .transpose()?;
    let epsilon = c.layer_norm_eps.unwrap_or(1e-12);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "{family} layer_norm_eps={epsilon} must be finite and positive; restore the original epsilon"
    );
    let scale_init = c.layer_scale_init_value.unwrap_or(0.1);
    ensure!(
        scale_init.is_finite(),
        "{family} layer_scale_init_value={scale_init} must be finite; restore the original config"
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        other => anyhow::bail!(
            "{family} hidden_act={other:?} is unsupported; supply an original GELU checkpoint"
        ),
    };
    let (output, tokens, width) = match (task, labels) {
        (Task::Features, labels) => (
            SourceOutput::Features {
                classifier_labels: labels,
            },
            Some(grid.tokens()),
            c.hidden_size,
        ),
        (Task::Classification, Some(labels)) => {
            (SourceOutput::Classification(labels), None, labels)
        }
        (Task::Classification, None) => anyhow::bail!(
            "{family} classification requires a checkpoint with an original classifier head"
        ),
        (Task::MaskedTokens, _) => {
            let vocabulary = c.vocab_size.unwrap_or(8192);
            ensure!(
                vocabulary > 0 && i64::try_from(vocabulary).is_ok(),
                "BEiT vocab_size={vocabulary} must be a positive Int64 visual vocabulary; restore the original config"
            );
            (
                SourceOutput::MaskedTokens(vocabulary),
                Some(grid.tokens() - 1),
                vocabulary,
            )
        }
    };
    let geometry = Geometry {
        patch,
        grid,
        output,
        epsilon,
        activation,
        layer_scale: scale_init > 0.,
    };
    Ok(Box::new(move |weights| {
        let model = definition(c, geometry, source, weights)?;
        Ok(VisionDefinition::from_builder(move |limits| {
            let graph = model.build(limits)?;
            Ok(super::VisionGeometry::projected(
                graph,
                (image, image),
                tokens,
                width,
            ))
        }))
    }))
}

#[derive(Clone, Copy)]
struct SourceProfile {
    family: &'static str,
    model_type: &'static str,
    encoder: &'static str,
    classifier: &'static str,
    root: &'static str,
    layouts: &'static [Names],
    explicit_head_dim: bool,
}

const BEIT_SOURCE: SourceProfile = SourceProfile {
    family: "BEiT",
    model_type: "beit",
    encoder: "BeitModel",
    classifier: "BeitForImageClassification",
    root: "beit",
    layouts: &[CURRENT, LEGACY],
    explicit_head_dim: true,
};

const DATA2VEC_SOURCE: SourceProfile = SourceProfile {
    family: "Data2Vec Vision",
    model_type: "data2vec-vision",
    encoder: "Data2VecVisionModel",
    classifier: "Data2VecVisionForImageClassification",
    root: "data2vec_vision",
    layouts: &[LEGACY],
    explicit_head_dim: false,
};

struct Geometry {
    patch: usize,
    grid: FixedGrid,
    output: SourceOutput,
    epsilon: f32,
    activation: Activation,
    layer_scale: bool,
}

#[derive(Clone, Copy)]
enum SourceOutput {
    Classification(usize),
    Features { classifier_labels: Option<usize> },
    MaskedTokens(usize),
}

impl SourceOutput {
    fn wrapped_backbone(self) -> bool {
        match self {
            Self::Classification(_) | Self::MaskedTokens(_) => true,
            Self::Features { classifier_labels } => classifier_labels.is_some(),
        }
    }
}

struct Names {
    layers: &'static str,
    attention: [&'static str; 4],
    feed_forward: [&'static str; 2],
    shared_bias: &'static str,
    local_bias: &'static str,
}

const CURRENT: Names = Names {
    layers: "layers",
    attention: [
        "attention.q_proj",
        "attention.k_proj",
        "attention.v_proj",
        "attention.o_proj",
    ],
    feed_forward: ["mlp.fc1", "mlp.fc2"],
    shared_bias: "shared_position_bias",
    local_bias: "relative_position_bias",
};

const LEGACY: Names = Names {
    layers: "encoder.layer",
    attention: [
        "attention.attention.query",
        "attention.attention.key",
        "attention.attention.value",
        "attention.output.dense",
    ],
    feed_forward: ["intermediate.dense", "output.dense"],
    shared_bias: "encoder.relative_position_bias",
    local_bias: "attention.attention.relative_position_bias",
};

fn norm(roles: &mut Roles<'_>, stem: &str, hidden: usize) -> Result<AffineNormWeights> {
    Ok(AffineNormWeights {
        scale: roles.take(&format!("{stem}.weight"), &[hidden])?,
        bias: roles.take(&format!("{stem}.bias"), &[hidden])?,
    })
}

fn unused_norm(roles: &mut Roles<'_>, stem: &str, hidden: usize, required: bool) -> Result<()> {
    if required
        || roles.source.contains_key(format!("{stem}.weight").as_str())
        || roles.source.contains_key(format!("{stem}.bias").as_str())
    {
        let pair = norm(roles, stem, hidden)?;
        roles.bindings.remove(&pair.scale);
        roles.bindings.remove(&pair.bias);
    }
    Ok(())
}

fn bias_table(roles: &mut Roles<'_>, stem: &str, grid: &FixedGrid, heads: usize) -> Result<String> {
    let table = roles.take(
        &format!("{stem}.relative_position_bias_table"),
        &[grid.table_rows(), heads],
    )?;
    // Older checkpoints persisted the derived index. The pinned source ignores
    // this buffer and regenerates it from the actual patch grid.
    let index = format!("{stem}.relative_position_index");
    if let Some(tensor) = roles.source.remove(index.as_str()) {
        ensure!(
            tensor.dtype == DataType::Int64 && tensor.shape == [grid.tokens(), grid.tokens()],
            "legacy relative-bias buffer {index:?} must have original Int64 shape [{0}, {0}]; restore the checkpoint's derived buffer",
            grid.tokens()
        );
    }
    Ok(table)
}

fn definition(
    c: Config,
    g: Geometry,
    profile: SourceProfile,
    source: &AdmittedSafeTensors,
) -> Result<RelativeBiasVision> {
    let family = profile.family;
    ensure!(
        source.tensors().count() <= 16_384,
        "{family} checkpoint exceeds the 16384-tensor limit; select a smaller original checkpoint"
    );
    let name = |role: &str| {
        if g.output.wrapped_backbone() {
            format!("{}.{role}", profile.root)
        } else {
            role.to_owned()
        }
    };
    let patch = name("embeddings.patch_embeddings.projection");
    let mut roles = Roles::new(source, &format!("{patch}.weight"), Some(DataType::Float32))?;
    let mut layouts = profile.layouts.iter().filter(|layout| {
        roles
            .source
            .contains_key(name(&format!("{}.0.layernorm_before.weight", layout.layers)).as_str())
    });
    let matching = layouts.next().filter(|_| layouts.next().is_none());
    let names = matching.with_context(|| {
        let expected = profile.layouts.iter().map(|layout| name(layout.layers)).collect::<Vec<_>>();
        format!("{family} requires exactly one original layer namespace from {expected:?}; restore the full unmixed checkpoint")
    })?;
    let hidden = c.hidden_size;
    let attn = g.grid.attention_width();
    let patch_weight = roles.take(&format!("{patch}.weight"), &[hidden, 3, g.patch, g.patch])?;
    let patch_bias = roles.take(&format!("{patch}.bias"), &[hidden])?;
    let class_token = roles.take(&name("embeddings.cls_token"), &[1, 1, hidden])?;
    if matches!(g.output, SourceOutput::Features { .. }) && c.use_mask_token.unwrap_or(false) {
        roles.omit(&name("embeddings.mask_token"), &[1, 1, hidden])?;
    }
    let absolute_positions = c
        .use_absolute_position_embeddings
        .unwrap_or(false)
        .then(|| {
            roles.take(
                &name("embeddings.position_embeddings"),
                &[1, g.grid.tokens(), hidden],
            )
        })
        .transpose()?;
    let shared_bias = c
        .use_shared_relative_position_bias
        .unwrap_or(false)
        .then(|| {
            bias_table(
                &mut roles,
                &name(names.shared_bias),
                &g.grid,
                c.num_attention_heads,
            )
        })
        .transpose()?;
    let mean = c.use_mean_pooling.unwrap_or(true);
    let output = match g.output {
        SourceOutput::Classification(labels) => {
            let pooling = if mean {
                Pooling::MeanPatches(norm(&mut roles, &name("pooler.layernorm"), hidden)?)
            } else {
                Pooling::ClassToken(norm(&mut roles, &name("layernorm"), hidden)?)
            };
            let classifier = roles.linear("classifier", labels, hidden, true)?;
            RelativeBiasOutput::Classifier {
                pooling,
                classifier,
                labels,
            }
        }
        SourceOutput::Features { classifier_labels } => {
            if let Some(labels) = classifier_labels {
                let classifier = roles.linear("classifier", labels, hidden, true)?;
                roles.bindings.remove(&classifier.weight);
                if let Some(name) = classifier.bias {
                    roles.bindings.remove(&name);
                }
            }
            let final_norm = if mean {
                unused_norm(
                    &mut roles,
                    &name("pooler.layernorm"),
                    hidden,
                    classifier_labels.is_some(),
                )?;
                None
            } else {
                Some(norm(&mut roles, &name("layernorm"), hidden)?)
            };
            RelativeBiasOutput::Features { final_norm }
        }
        SourceOutput::MaskedTokens(vocabulary) => RelativeBiasOutput::MaskedTokens {
            mask_token: roles.take(&name("embeddings.mask_token"), &[1, 1, hidden])?,
            final_norm: (!mean)
                .then(|| norm(&mut roles, &name("layernorm"), hidden))
                .transpose()?,
            head_norm: norm(&mut roles, "layernorm", hidden)?,
            head: roles.linear("lm_head", vocabulary, hidden, true)?,
            vocabulary,
        },
    };
    let [query, key, value, attention_output] = names.attention;
    let [up, down] = names.feed_forward;
    let mut blocks = Vec::with_capacity(c.num_hidden_layers);
    for i in 0..c.num_hidden_layers {
        let base = name(&format!("{}.{i}", names.layers));
        let path = |role: &str| format!("{base}.{role}");
        blocks.push(RelativeBiasBlock {
            before_attention: norm(&mut roles, &path("layernorm_before"), hidden)?,
            query: roles.linear(&path(query), attn, hidden, true)?,
            key: roles.linear(&path(key), attn, hidden, false)?,
            value: roles.linear(&path(value), attn, hidden, true)?,
            attention_output: roles.linear(&path(attention_output), hidden, attn, true)?,
            local_bias: c
                .use_relative_position_bias
                .unwrap_or(false)
                .then(|| {
                    bias_table(
                        &mut roles,
                        &path(names.local_bias),
                        &g.grid,
                        c.num_attention_heads,
                    )
                })
                .transpose()?,
            before_mlp: norm(&mut roles, &path("layernorm_after"), hidden)?,
            up: roles.linear(&path(up), c.intermediate_size, hidden, true)?,
            down: roles.linear(&path(down), hidden, c.intermediate_size, true)?,
            residual_scales: if g.layer_scale {
                Some([
                    roles.take(&path("lambda_1"), &[hidden])?,
                    roles.take(&path("lambda_2"), &[hidden])?,
                ])
            } else {
                None
            },
        });
    }
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected {family} tensor {name:?}; restore the unmixed weights and matching bias, layer-scale and pooling config"
        );
    }
    Ok(RelativeBiasVision {
        grid: g.grid,
        patch_weight,
        patch_bias,
        class_token,
        absolute_positions,
        shared_bias,
        blocks,
        intermediate: c.intermediate_size,
        activation: g.activation,
        epsilon: g.epsilon,
        output,
        tensors: roles.bindings,
    })
}

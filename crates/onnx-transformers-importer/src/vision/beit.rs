use super::{PreparedVision, Size, VisionDefinition, VisionKind, label_rows, square_patch_grid};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::relative_bias_vision::{
        AffineNormWeights, FixedGrid, Pooling, RelativeBiasBlock, RelativeBiasVision,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("beit").with_vision(prepare);

const PATCH: &str = "beit.embeddings.patch_embeddings.projection";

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
    #[serde(rename = "vocab_size")]
    _vocab_size: Option<IgnoredAny>,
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

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    ensure!(
        kind == VisionKind::Classification,
        "BEiT import exposes classifier logits only; use the image classification importer"
    );
    let c: Config = serde_json::from_slice(bytes)
        .context("read BEiT config.json; supply the original data-only classifier config")?;
    ensure!(
        c.model_type == "beit"
            && matches!(c.architectures.as_slice(), [name] if name == "BeitForImageClassification"),
        "BEiT import requires model_type=beit with architecture BeitForImageClassification; got {:?} {:?}",
        c.model_type,
        c.architectures
    );
    ensure!(
        !c.use_mask_token.unwrap_or(false),
        "BEiT use_mask_token=true is outside the unmasked classification profile; supply an original classifier without a mask token"
    );
    ensure!(
        !c.output_attentions.unwrap_or(false) && !c.output_hidden_states.unwrap_or(false),
        "BEiT output_attentions and output_hidden_states are unsupported; use a logits-only classifier config"
    );
    ensure!(
        c.pruned_heads.as_ref().is_none_or(BTreeMap::is_empty),
        "BEiT pruned_heads is unsupported; supply an original unpruned classifier"
    );
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "BEiT config dtype {dtype:?} is unsupported: this profile requires explicit Float32 and original Float32 weights for matching attention and pooling computation"
    );
    let (image, patch, _) = square_patch_grid(
        "BEiT",
        &c.image_size,
        &Size::Scalar(c.patch_size),
        c.num_channels,
        1,
    )?;
    ensure!(
        (1..=512).contains(&c.num_hidden_layers)
            && c.intermediate_size > 0
            && i64::try_from(c.intermediate_size).is_ok(),
        "BEiT needs 1–512 layers and a positive Int64 intermediate_size; got layers {}, intermediate_size {}",
        c.num_hidden_layers,
        c.intermediate_size
    );
    let head_dim = if let Some(width) = c.head_dim {
        width
    } else {
        ensure!(
            c.num_attention_heads > 0 && c.hidden_size.is_multiple_of(c.num_attention_heads),
            "BEiT hidden_size {} must divide into num_attention_heads {} without an explicit head_dim",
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
    let labels = label_rows(
        "BEiT",
        c.num_labels,
        c.id2label.as_ref(),
        c.label2id.as_ref(),
    )?;
    let epsilon = c.layer_norm_eps.unwrap_or(1e-12);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "BEiT layer_norm_eps={epsilon} must be finite and positive; restore the original epsilon"
    );
    let scale_init = c.layer_scale_init_value.unwrap_or(0.1);
    ensure!(
        scale_init.is_finite(),
        "BEiT layer_scale_init_value={scale_init} must be finite; restore the original config"
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        other => anyhow::bail!(
            "BEiT hidden_act={other:?} is unsupported; supply an original GELU classifier"
        ),
    };
    let geometry = Geometry {
        patch,
        grid,
        labels,
        epsilon,
        activation,
        layer_scale: scale_init > 0.,
    };
    Ok(Box::new(move |source| {
        let model = definition(c, geometry, source)?;
        Ok(VisionDefinition::from_builder(move |limits| {
            let (graph, dims, labels) = model.build(limits)?;
            Ok(super::VisionGeometry::projected(graph, dims, None, labels))
        }))
    }))
}

struct Geometry {
    patch: usize,
    grid: FixedGrid,
    labels: usize,
    epsilon: f32,
    activation: Activation,
    layer_scale: bool,
}

struct Names {
    layers: &'static str,
    attention: [&'static str; 4],
    feed_forward: [&'static str; 2],
    shared_bias: &'static str,
    local_bias: &'static str,
}

const CURRENT: Names = Names {
    layers: "beit.layers",
    attention: [
        "attention.q_proj",
        "attention.k_proj",
        "attention.v_proj",
        "attention.o_proj",
    ],
    feed_forward: ["mlp.fc1", "mlp.fc2"],
    shared_bias: "beit.shared_position_bias",
    local_bias: "relative_position_bias",
};

const LEGACY: Names = Names {
    layers: "beit.encoder.layer",
    attention: [
        "attention.attention.query",
        "attention.attention.key",
        "attention.attention.value",
        "attention.output.dense",
    ],
    feed_forward: ["intermediate.dense", "output.dense"],
    shared_bias: "beit.encoder.relative_position_bias",
    local_bias: "attention.attention.relative_position_bias",
};

fn norm(roles: &mut Roles<'_>, stem: &str, hidden: usize) -> Result<AffineNormWeights> {
    Ok(AffineNormWeights {
        scale: roles.take(&format!("{stem}.weight"), &[hidden])?,
        bias: roles.take(&format!("{stem}.bias"), &[hidden])?,
    })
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
            "BEiT legacy buffer {index:?} must have original Int64 shape [{0}, {0}]; restore the checkpoint's derived buffer",
            grid.tokens()
        );
    }
    Ok(table)
}

fn definition(c: Config, g: Geometry, source: &AdmittedSafeTensors) -> Result<RelativeBiasVision> {
    ensure!(
        source.tensors().count() <= 16_384,
        "BEiT checkpoint exceeds the 16384-tensor limit; select a supported classifier"
    );
    let mut roles = Roles::new(source, &format!("{PATCH}.weight"), Some(DataType::Float32))?;
    let (current, legacy) = (
        roles
            .source
            .contains_key("beit.layers.0.layernorm_before.weight"),
        roles
            .source
            .contains_key("beit.encoder.layer.0.layernorm_before.weight"),
    );
    let names = match (current, legacy) {
        (true, false) => CURRENT,
        (false, true) => LEGACY,
        _ => anyhow::bail!(
            "BEiT requires one original layer namespace, beit.layers or beit.encoder.layer; restore the full unmixed classifier checkpoint"
        ),
    };
    let hidden = c.hidden_size;
    let attn = g.grid.attention_width();
    let patch_weight = roles.take(&format!("{PATCH}.weight"), &[hidden, 3, g.patch, g.patch])?;
    let patch_bias = roles.take(&format!("{PATCH}.bias"), &[hidden])?;
    let class_token = roles.take("beit.embeddings.cls_token", &[1, 1, hidden])?;
    let absolute_positions = c
        .use_absolute_position_embeddings
        .unwrap_or(false)
        .then(|| {
            roles.take(
                "beit.embeddings.position_embeddings",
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
                names.shared_bias,
                &g.grid,
                c.num_attention_heads,
            )
        })
        .transpose()?;
    let pooling = if c.use_mean_pooling.unwrap_or(true) {
        Pooling::MeanPatches(norm(&mut roles, "beit.pooler.layernorm", hidden)?)
    } else {
        Pooling::ClassToken(norm(&mut roles, "beit.layernorm", hidden)?)
    };
    let classifier = roles.linear("classifier", g.labels, hidden, true)?;
    let [query, key, value, output] = names.attention;
    let [up, down] = names.feed_forward;
    let mut blocks = Vec::with_capacity(c.num_hidden_layers);
    for i in 0..c.num_hidden_layers {
        let path = |role: &str| format!("{}.{i}.{role}", names.layers);
        blocks.push(RelativeBiasBlock {
            before_attention: norm(&mut roles, &path("layernorm_before"), hidden)?,
            query: roles.linear(&path(query), attn, hidden, true)?,
            key: roles.linear(&path(key), attn, hidden, false)?,
            value: roles.linear(&path(value), attn, hidden, true)?,
            attention_output: roles.linear(&path(output), hidden, attn, true)?,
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
            "unexpected BEiT tensor {name:?}; restore the unmixed classifier weights and matching bias, layer-scale and pooling config"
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
        pooling,
        classifier,
        labels: g.labels,
        tensors: roles.bindings,
    })
}

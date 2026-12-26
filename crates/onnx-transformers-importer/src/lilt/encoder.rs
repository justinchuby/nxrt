use super::{Architecture, Config, linear, model_roles, read_config};
use crate::config::label_rows;
use crate::{ComponentArtifact, ImportOptions, Roles, bind_component, open_checkpoint_weights};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::shared_score_encoder::{
        DocumentReadout, ScoreStream, SharedScoreEncoder, SharedScoreLayer,
    },
    nn::{Activation, Mlp},
};
use serde::Deserialize;
use std::{collections::BTreeMap, num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct EncoderConfig {
    intermediate_size: NonZeroUsize,
    num_hidden_layers: NonZeroUsize,
    num_attention_heads: NonZeroUsize,
    hidden_act: Option<String>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
}

pub struct ImportedLilt {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub max_sequence_length: usize,
}

/// Import an original Float32 LiLT base, classification, or extractive QA checkpoint.
/// Inputs are the same as the embedding component, plus a binary Int64
/// `attention_mask` of shape `[batch, sequence]` (one for visible keys).
pub fn import_lilt_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedLilt> {
    let (cfg, bytes) = read_config(directory)?;
    let encoder: EncoderConfig =
        serde_json::from_slice(&bytes).context("read LiLT attention and task geometry")?;
    let (pad, context) = cfg.context()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles = model_roles(&source)?;
    let embeddings = cfg.bind(&source, &mut roles, pad)?;
    let hidden = cfg.hidden_size.get();
    let inner = encoder.intermediate_size.get();
    let shrink = cfg.shrink();
    let width = hidden / shrink;
    let layout_inner = inner / shrink;
    let heads = encoder.num_attention_heads;
    ensure!(
        width.is_multiple_of(heads.get()) && layout_inner > 0,
        "LiLT num_attention_heads={heads} must divide the layout width {width}, and intermediate_size={inner} must leave a positive layout MLP width after shrinking by {shrink}"
    );
    let activation = match encoder.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        other => anyhow::bail!(
            "LiLT hidden_act={other:?} is unsupported; use gelu, gelu_new, gelu_pytorch_tanh, relu, or silu"
        ),
    };
    let layers = (0..encoder.num_hidden_layers.get())
        .map(|index| {
            let mut stream = |prefix, width, inner| {
                bind_stream(&cfg, &mut roles, index, prefix, width, inner, activation)
            };
            Ok(SharedScoreLayer {
                text: stream("", hidden, inner)?,
                layout: stream("layout_", width, layout_inner)?,
            })
        })
        .collect::<Result<_>>()?;
    let labels = || {
        label_rows(
            "LiLT",
            encoder.num_labels,
            encoder.id2label.as_ref(),
            encoder.label2id.as_ref(),
        )
    };
    let data = Some(DataType::Float32);
    let readout = match cfg.architecture()? {
        Architecture::Base => DocumentReadout::Features {
            pooler: linear(&mut roles, "pooler.dense", hidden, hidden)?,
        },
        Architecture::Sequence => {
            let mut head = Roles::in_namespace(&source, "classifier.", "dense.weight", data)?;
            DocumentReadout::SequenceClassification {
                dense: linear(&mut head, "dense", hidden, hidden)?,
                output: linear(&mut head, "out_proj", labels()?, hidden)?,
            }
        }
        Architecture::Token => DocumentReadout::TokenClassification(linear(
            &mut Roles::new(&source, "classifier.weight", data)?,
            "classifier",
            labels()?,
            hidden,
        )?),
        Architecture::Qa => {
            let count = labels()?;
            ensure!(
                count == 2,
                "LiLT extractive QA requires two start/end labels; config declares {count}"
            );
            DocumentReadout::ExtractiveQa(linear(
                &mut Roles::new(&source, "qa_outputs.weight", data)?,
                "qa_outputs",
                count,
                hidden,
            )?)
        }
    };
    if let Some(role) = roles
        .source
        .keys()
        .find(|role| role.starts_with("encoder.") || role.starts_with("pooler."))
    {
        anyhow::bail!(
            "unexpected LiLT encoder or pooler tensor {role:?}; restore the weights matching the declared architecture and layer count"
        );
    }
    let graph = SharedScoreEncoder {
        embeddings,
        heads,
        layers,
        readout,
    }
    .build(options.graph_limits)
    .context("build the LiLT shared-score encoder and checkpoint readout")?;
    let (artifact, weights) = bind_component(
        "lilt",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedLilt {
        graph: artifact.into_parts().0,
        weights,
        max_sequence_length: options
            .context_limit
            .map_or(context, |n| n.get().min(context)),
    })
}

fn bind_stream(
    cfg: &Config,
    roles: &mut Roles<'_>,
    index: usize,
    prefix: &str,
    width: usize,
    inner: usize,
    activation: Activation,
) -> Result<ScoreStream> {
    let stem = format!("encoder.layer.{index}");
    let qkv = |role| format!("{stem}.attention.self.{prefix}{role}");
    let attention = format!("{stem}.attention.{prefix}output");
    let output = format!("{stem}.{prefix}output");
    Ok(ScoreStream {
        query: linear(roles, &qkv("query"), width, width)?,
        key: linear(roles, &qkv("key"), width, width)?,
        value: linear(roles, &qkv("value"), width, width)?,
        projection: linear(roles, &format!("{attention}.dense"), width, width)?,
        attention_norm: cfg.norm(roles, &format!("{attention}.LayerNorm"), width)?,
        mlp: Mlp::new(
            linear(
                roles,
                &format!("{stem}.{prefix}intermediate.dense"),
                inner,
                width,
            )?,
            linear(roles, &format!("{output}.dense"), width, inner)?,
            activation,
        )?,
        output_norm: cfg.norm(roles, &format!("{output}.LayerNorm"), width)?,
    })
}

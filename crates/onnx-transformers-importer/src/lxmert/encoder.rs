use super::{Config, bind_embeddings, layer_norm, linear, read_config, region_roles};
use crate::{ComponentArtifact, ImportOptions, Roles, bind_component, open_checkpoint_weights};
use anyhow::{Context, Result, ensure};
use nxrt_ir::Graph;
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::coupled_region_encoder::{
        CoupledRegionBlock, CoupledRegionEncoder, PostNormAttention, PostNormBlock,
    },
    nn::{Activation, Mlp},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
pub(super) struct EncoderConfig {
    vocab_size: Option<NonZeroUsize>,
    max_position_embeddings: Option<NonZeroUsize>,
    type_vocab_size: Option<NonZeroUsize>,
    intermediate_size: Option<NonZeroUsize>,
    num_attention_heads: Option<NonZeroUsize>,
    l_layers: Option<usize>,
    r_layers: Option<usize>,
    x_layers: Option<usize>,
    hidden_act: Option<String>,
}

pub struct ImportedLxmertEncoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub max_sequence_length: usize,
    pub visual_feat_dim: usize,
    pub visual_pos_dim: usize,
}

/// Import LXMERT's base encoder and pooler, without task heads.
/// Feed prepared Float32 regions and boxes plus Int64 text IDs, token types,
/// and binary text and visual attention masks (one for visible keys).
pub fn import_lxmert_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedLxmertEncoder> {
    let (common, bytes) = read_config(directory)?;
    let config: EncoderConfig = serde_json::from_slice(&bytes)
        .context("read the LXMERT language and cross-attention geometry")?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let encoder = config.bind(&common, &source)?;
    let graph = encoder
        .build(options.graph_limits)
        .context("build LXMERT language–vision encoding")?;
    let (artifact, weights) = bind_component(
        "lxmert_encoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    let positions = config.positions();
    let (_, visual_feat_dim, visual_pos_dim) = common.geometry();
    Ok(ImportedLxmertEncoder {
        graph: artifact.into_parts().0,
        weights,
        visual_feat_dim,
        visual_pos_dim,
        max_sequence_length: options
            .context_limit
            .map_or(positions, |n| n.get().min(positions)),
    })
}

impl EncoderConfig {
    pub(super) fn vocab(&self) -> usize {
        self.vocab_size.map_or(30522, NonZeroUsize::get)
    }

    pub(super) fn activation(&self) -> Result<Activation> {
        Ok(match self.hidden_act.as_deref().unwrap_or("gelu") {
            "gelu" => Activation::GeluErf,
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            "relu" => Activation::Relu,
            "silu" | "swish" => Activation::Silu,
            other => anyhow::bail!(
                "LXMERT hidden_act={other:?} is unsupported; use a GELU, ReLU, or SiLU checkpoint"
            ),
        })
    }

    pub(super) fn positions(&self) -> usize {
        self.max_position_embeddings.map_or(512, NonZeroUsize::get)
    }

    pub(super) fn bind(
        &self,
        common: &Config,
        source: &AdmittedSafeTensors,
    ) -> Result<CoupledRegionEncoder> {
        let (hidden, features, boxes) = common.geometry();
        let vocab = self.vocab();
        let positions = self.positions();
        let segments = self.type_vocab_size.map_or(2, NonZeroUsize::get);
        let intermediate = self.intermediate_size.map_or(3072, NonZeroUsize::get);
        let heads = self
            .num_attention_heads
            .unwrap_or(NonZeroUsize::new(12).unwrap());
        ensure!(
            [vocab, positions, segments, intermediate]
                .into_iter()
                .all(|n| i64::try_from(n).is_ok())
                && hidden.is_multiple_of(heads.get()),
            "LXMERT needs Int64-sized tables and num_attention_heads={heads} dividing hidden_size={hidden}"
        );
        let [l, r, x] = [
            self.l_layers.unwrap_or(9),
            self.r_layers.unwrap_or(5),
            self.x_layers.unwrap_or(5),
        ];
        ensure!(
            l.saturating_add(r).saturating_add(x) <= 512,
            "LXMERT l_layers={l}, r_layers={r}, x_layers={x} exceed the 512-block import limit"
        );
        let activation = self.activation()?;
        let mut roles = region_roles(source)?;
        let region = bind_embeddings(&mut roles, hidden, features, boxes)?;
        let words = roles.take_parameter("embeddings.word_embeddings.weight", &[vocab, hidden])?;
        let position_table = roles.take_parameter(
            "embeddings.position_embeddings.weight",
            &[positions, hidden],
        )?;
        roles.omit_position_ids(source, "embeddings.position_ids", positions)?;
        let types = roles.take_parameter(
            "embeddings.token_type_embeddings.weight",
            &[segments, hidden],
        )?;
        let text_norm = layer_norm(&mut roles, "embeddings.LayerNorm", hidden)?;
        let pooler = linear(&mut roles, "pooler.dense", hidden, hidden)?;
        let attention = |roles: &mut Roles<'_>, stem: &str, name| -> Result<_> {
            let projection = |kind| format!("{stem}.{name}.{kind}");
            Ok(PostNormAttention {
                query: linear(roles, &projection("query"), hidden, hidden)?,
                key: linear(roles, &projection("key"), hidden, hidden)?,
                value: linear(roles, &projection("value"), hidden, hidden)?,
                output: linear(roles, &format!("{stem}.output.dense"), hidden, hidden)?,
                norm: layer_norm(roles, &format!("{stem}.output.LayerNorm"), hidden)?,
            })
        };
        let block = |roles: &mut Roles<'_>, root: &str, att, up, down| -> Result<_> {
            Ok(PostNormBlock {
                attention: attention(roles, &format!("{root}.{att}"), "self")?,
                mlp: Mlp::new(
                    linear(roles, &format!("{root}.{up}.dense"), intermediate, hidden)?,
                    linear(roles, &format!("{root}.{down}.dense"), hidden, intermediate)?,
                    activation,
                )?,
                norm: layer_norm(roles, &format!("{root}.{down}.LayerNorm"), hidden)?,
            })
        };
        let text = (0..l)
            .map(|i| {
                block(
                    &mut roles,
                    &format!("encoder.layer.{i}"),
                    "attention",
                    "intermediate",
                    "output",
                )
            })
            .collect::<Result<_>>()?;
        let vision = (0..r)
            .map(|i| {
                block(
                    &mut roles,
                    &format!("encoder.r_layers.{i}"),
                    "attention",
                    "intermediate",
                    "output",
                )
            })
            .collect::<Result<_>>()?;
        let cross = (0..x)
            .map(|i| {
                let root = format!("encoder.x_layers.{i}");
                Ok(CoupledRegionBlock {
                    cross: attention(&mut roles, &format!("{root}.visual_attention"), "att")?,
                    text: block(
                        &mut roles,
                        &root,
                        "lang_self_att",
                        "lang_inter",
                        "lang_output",
                    )?,
                    vision: block(
                        &mut roles,
                        &root,
                        "visn_self_att",
                        "visn_inter",
                        "visn_output",
                    )?,
                })
            })
            .collect::<Result<_>>()?;
        if let Some(role) = roles.source.keys().find(|role| {
            ["encoder.", "embeddings.", "pooler."]
                .iter()
                .any(|p| role.starts_with(p))
        }) {
            anyhow::bail!(
                "unexpected LXMERT encoder tensor {role:?}; restore the weights matching the configured encoder"
            );
        }
        Ok(CoupledRegionEncoder {
            words,
            positions: position_table,
            segments: types,
            text_norm,
            regions: region,
            heads,
            text,
            vision,
            cross,
            pooler,
        })
    }
}

use crate::Roles;
use anyhow::{Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::{
        dense::{NormalizationKind, QkvWeights, RotaryLayout},
        encoder::{
            EmbeddingProjectionOrder, EncoderDefinition, EncoderEmbeddingProjection, EncoderFfn,
            EncoderHead, EncoderLayer, EncoderLayerDefinition, EncoderNormPlacement,
            EncoderPooling, EncoderPosEncoding, EncoderQkNorm, FourierEncoderLayer, NormSpec,
        },
    },
    nn::Activation,
};

/// Source roles for an absolute-position encoder with post-residual LayerNorm.
pub(super) struct LayerRoles {
    pub root: &'static str,
    pub query: &'static str,
    pub key: &'static str,
    pub value: &'static str,
    pub attention_output: &'static str,
    pub attention_norm: &'static str,
    pub ffn_up: &'static str,
    pub ffn_down: &'static str,
    pub ffn_norm: &'static str,
}

pub(super) const BERT_LAYERS: LayerRoles = LayerRoles {
    root: "encoder.layer",
    query: "attention.self.query",
    key: "attention.self.key",
    value: "attention.self.value",
    attention_output: "attention.output.dense",
    attention_norm: "attention.output.LayerNorm",
    ffn_up: "intermediate.dense",
    ffn_down: "output.dense",
    ffn_norm: "output.LayerNorm",
};

#[derive(Clone, Copy)]
pub(super) enum LayerLayout<'a> {
    Attention { roles: &'a LayerRoles, heads: usize },
    Fourier,
}

#[derive(Clone, Copy)]
pub(super) struct SharedLayerGroups {
    pub groups: usize,
    pub inner: usize,
    pub inner_role: &'static str,
}

pub(super) struct SharedRelativeBias {
    pub table: &'static str,
    pub buckets: usize,
    pub max_distance: usize,
}

#[derive(Default)]
pub(super) enum PositionEncoding {
    #[default]
    Learned,
    LearnedWithRelativeBias(SharedRelativeBias),
    RotaryTable {
        table: &'static str,
        layout: RotaryLayout,
        rotate_value: bool,
    },
}

#[derive(Clone, Copy, Default)]
pub(super) enum AbsoluteNormalization {
    #[default]
    PostResidual,
    PreResidual {
        embedding: Option<&'static str>,
        final_norm: &'static str,
    },
}

#[derive(Clone, Copy, Default)]
pub(super) enum LayerNormNames {
    #[default]
    Canonical,
    BertLegacy,
}

impl LayerNormNames {
    pub(super) fn select(self, roles: &Roles<'_>, stem: &str) -> Result<[String; 2]> {
        let canonical = [format!("{stem}.weight"), format!("{stem}.bias")];
        if matches!(self, Self::BertLegacy) {
            let legacy = [format!("{stem}.gamma"), format!("{stem}.beta")];
            let found = |name: &String| roles.source.contains_key(name.as_str());
            if legacy.iter().any(found) {
                ensure!(
                    legacy.iter().all(found) && !canonical.iter().any(found),
                    "BERT LayerNorm {stem:?} must have one complete affine pair (gamma/beta or weight/bias), not mixed or duplicate keys; restore the original tensors"
                );
                return Ok(legacy);
            }
        }
        Ok(canonical)
    }
}

pub(super) struct AbsoluteEncoder {
    pub namespace: &'static str,
    pub weight_prefix: &'static str,
    pub hidden: usize,
    pub embedding_projection: Option<(usize, &'static str)>,
    pub intermediate: usize,
    pub layers: usize,
    pub shared_groups: Option<SharedLayerGroups>,
    pub vocab: usize,
    pub positions: usize,
    pub context: usize,
    pub token_types: Option<usize>,
    pub position_encoding: PositionEncoding,
    pub normalization: AbsoluteNormalization,
    pub norm_names: LayerNormNames,
    pub epsilon: f32,
    pub activation: Activation,
}

impl AbsoluteEncoder {
    pub(super) fn embedding_width(&self) -> usize {
        self.embedding_projection
            .map_or(self.hidden, |(width, _)| width)
    }

    pub(super) fn definition(
        &self,
        set: &AdmittedSafeTensors,
        dtype: Option<DataType>,
        layout: LayerLayout<'_>,
        bind_head: impl FnOnce(&mut Roles<'_>, &str, &str) -> Result<EncoderHead>,
    ) -> Result<EncoderDefinition> {
        const WORDS: &str = "embeddings.word_embeddings.weight";
        let prefixed_words = format!("{}.{WORDS}", self.weight_prefix);
        let bare = set.tensors().any(|(name, _)| name == WORDS);
        let prefixed = set.tensors().any(|(name, _)| name == prefixed_words);
        ensure!(
            bare != prefixed,
            "{} requires exactly one original embedding key ({WORDS} or {prefixed_words}); restore a single encoder namespace",
            self.namespace
        );
        let prefix = if prefixed { self.weight_prefix } else { "" };
        let key = |role: &str| qualified(prefix, role);
        let mut roles = Roles::new(set, &key(WORDS), dtype)?;
        let hidden = self.hidden;
        let (root, geometry) = match layout {
            LayerLayout::Attention { roles, heads } => {
                ensure!(
                    heads > 0 && hidden > 0 && hidden.is_multiple_of(heads),
                    "{} hidden width {hidden} must divide evenly into {heads} positive attention heads",
                    self.namespace
                );
                (roles.root, Some((roles, heads, hidden / heads)))
            }
            LayerLayout::Fourier => {
                ensure!(
                    self.shared_groups.is_none()
                        && matches!(self.normalization, AbsoluteNormalization::PostResidual),
                    "{} Fourier encoder requires distinct layers and post-residual normalization",
                    self.namespace
                );
                ("encoder.layer", None)
            }
        };
        let intermediate = self.intermediate;
        let embedding_width = self.embedding_width();
        let embedding = roles.take(&key(WORDS), &[self.vocab, embedding_width])?;
        let token_types = self
            .token_types
            .map(|count| {
                roles.take(
                    &key("embeddings.token_type_embeddings.weight"),
                    &[count, embedding_width],
                )
            })
            .transpose()?;
        let position = if matches!(self.position_encoding, PositionEncoding::RotaryTable { .. }) {
            None
        } else {
            Some(roles.take(
                &key("embeddings.position_embeddings.weight"),
                &[self.positions, embedding_width],
            )?)
        };
        omit_position_ids(
            &mut roles,
            set,
            &key("embeddings.position_ids"),
            self.positions,
        )?;
        let positional = match &self.position_encoding {
            PositionEncoding::Learned => EncoderPosEncoding::None,
            PositionEncoding::LearnedWithRelativeBias(bias) => {
                let (_, heads, _) = geometry.ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} relative bias requires an attention layer layout",
                        self.namespace
                    )
                })?;
                EncoderPosEncoding::T5RelativeBias {
                    table: roles.take(&key(bias.table), &[bias.buckets, heads])?,
                    num_buckets: bias.buckets,
                    max_distance: bias.max_distance,
                }
            }
            PositionEncoding::RotaryTable {
                table,
                layout,
                rotate_value,
            } => {
                let (_, _, head_width) = geometry.ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} rotary phases require an attention layer layout",
                        self.namespace
                    )
                })?;
                EncoderPosEncoding::RotaryTable {
                    table: roles.take(&key(table), &[self.positions, head_width])?,
                    layout: *layout,
                    rotate_value: *rotate_value,
                }
            }
        };
        let norm = |roles: &mut Roles<'_>, path: &str, width| -> Result<NormSpec> {
            let [scale, bias] = self.norm_names.select(roles, path)?;
            Ok(NormSpec {
                kind: NormalizationKind::Layer,
                weight: roles.take(&scale, &[width])?,
                bias: Some(roles.take(&bias, &[width])?),
                epsilon: self.epsilon,
            })
        };
        let (pre_norm, embedding_role, final_role) = match self.normalization {
            AbsoluteNormalization::PostResidual => (false, Some("embeddings.LayerNorm"), None),
            AbsoluteNormalization::PreResidual {
                embedding,
                final_norm,
            } => (true, embedding, Some(final_norm)),
        };
        let embedding_norm = embedding_role
            .map(|role| norm(&mut roles, &key(role), embedding_width))
            .transpose()?;
        let final_norm = final_role
            .map(|role| norm(&mut roles, &key(role), hidden))
            .transpose()?;
        let place = |norm| {
            if pre_norm {
                (Some(norm), None)
            } else {
                (None, Some(norm))
            }
        };
        let token_embd_proj = self
            .embedding_projection
            .map(|(width, name)| {
                roles
                    .linear(&key(name), hidden, width, true)
                    .map(|weights| EncoderEmbeddingProjection {
                        input_width: width,
                        weights,
                        order: EmbeddingProjectionOrder::NormalizeThenProject,
                    })
            })
            .transpose()?;
        let physical_count = self
            .shared_groups
            .map_or(self.layers, |s| s.groups * s.inner);
        let mut physical_layers = Vec::with_capacity(physical_count);
        for index in 0..physical_count {
            let stem = match self.shared_groups {
                Some(s) => key(&format!(
                    "{}.{}.{}.{}",
                    root,
                    index / s.inner,
                    s.inner_role,
                    index % s.inner
                )),
                None => key(&format!("{root}.{index}")),
            };
            let path = |role: &str| format!("{stem}.{role}");
            let Some((layer, heads, head_width)) = geometry else {
                physical_layers.push(EncoderLayer::Fourier(Box::new(FourierEncoderLayer {
                    mix_norm: norm(&mut roles, &path("fourier.output.LayerNorm"), hidden)?,
                    up: roles.linear(&path("intermediate.dense"), intermediate, hidden, true)?,
                    down: roles.linear(&path("output.dense"), hidden, intermediate, true)?,
                    activation: self.activation,
                    output_norm: norm(&mut roles, &path("output.LayerNorm"), hidden)?,
                })));
                continue;
            };
            let (attn_norm, attn_post_norm) =
                place(norm(&mut roles, &path(layer.attention_norm), hidden)?);
            let (ffn_norm, ffn_post_norm) = place(norm(&mut roles, &path(layer.ffn_norm), hidden)?);
            physical_layers.push(
                EncoderLayerDefinition {
                    heads,
                    kv_heads: heads,
                    head_width,
                    attention_scale: (head_width as f32).sqrt().recip(),
                    qkv: QkvWeights::Separate {
                        query: roles.linear(&path(layer.query), hidden, hidden, true)?,
                        key: roles.linear(&path(layer.key), hidden, hidden, true)?,
                        value: roles.linear(&path(layer.value), hidden, hidden, true)?,
                    },
                    qk_norm: EncoderQkNorm::None,
                    attn_out: roles.linear(&path(layer.attention_output), hidden, hidden, true)?,
                    positional: positional.clone(),
                    symmetric_window: None,
                    attn_norm,
                    attn_post_norm,
                    attn_norm_2: None,
                    ffn_norm,
                    ffn_post_norm,
                    ffn_pre_dwconv: None,
                    ffn: EncoderFfn::Plain {
                        up: roles.linear(&path(layer.ffn_up), intermediate, hidden, true)?,
                        down: roles.linear(&path(layer.ffn_down), hidden, intermediate, true)?,
                        activation: self.activation,
                    },
                    per_layer_embed: None,
                }
                .into(),
            );
        }
        let layers = match self.shared_groups {
            Some(s) => (0..self.layers)
                .flat_map(|depth| {
                    let group = depth * s.groups / self.layers;
                    physical_layers[group * s.inner..(group + 1) * s.inner]
                        .iter()
                        .cloned()
                })
                .collect(),
            None => physical_layers,
        };
        let head = bind_head(&mut roles, prefix, &embedding)?;
        if let Some(name) = roles.source.keys().next() {
            anyhow::bail!(
                "unexpected {} tensor {name:?}; restore the exact declared encoder and recognized task head",
                self.namespace
            );
        }
        Ok(EncoderDefinition {
            arch: self.namespace.into(),
            hidden,
            context: self.context,
            input_vocab: self.vocab,
            embedding,
            embedding_scale: 1.,
            token_embd_proj,
            token_types,
            position_embedding: position,
            embedding_norm,
            mask_embeddings: false,
            norm_placement: if pre_norm {
                EncoderNormPlacement::PreNorm
            } else {
                EncoderNormPlacement::PostNorm
            },
            per_layer_input: None,
            layers,
            first_layer_convolution: None,
            final_norm,
            head,
            pooling: EncoderPooling::None,
            t5_decoder: None,
            tensors: roles.bindings,
        })
    }
}

pub(super) fn hidden_states_head(hidden: usize) -> EncoderHead {
    EncoderHead::HiddenStates {
        projections: Vec::new(),
        output_dim: hidden,
    }
}

pub(super) fn qualified(prefix: &str, role: &str) -> String {
    if prefix.is_empty() {
        role.to_owned()
    } else {
        format!("{prefix}.{role}")
    }
}

pub(super) fn omit(roles: &mut Roles<'_>, name: &str, shape: &[usize]) -> Result<()> {
    roles.omit(name, shape)
}

pub(super) fn omit_position_ids(
    roles: &mut Roles<'_>,
    source: &AdmittedSafeTensors,
    name: &str,
    positions: usize,
) -> Result<()> {
    if let Some(tensor) = roles.source.remove(name) {
        ensure!(
            tensor.dtype == DataType::Int64 && tensor.shape == [1, positions],
            "legacy position buffer {name:?} must have original Int64 shape [1, {positions}]; restore the checkpoint's canonical buffer"
        );
        let bytes = source.tensor_bytes(name).ok_or_else(|| {
            anyhow::anyhow!("missing mapped bytes for {name:?}; restore the checkpoint's original position buffer")
        })?;
        ensure!(
            bytes
                .chunks_exact(8)
                .enumerate()
                .all(|(i, value)| value == (i as i64).to_le_bytes()),
            "legacy position buffer {name:?} is not the canonical sequence; restore the original positions"
        );
    }
    Ok(())
}

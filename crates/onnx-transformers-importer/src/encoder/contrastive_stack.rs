use crate::{Roles, absolute_seq2seq::norm};
use anyhow::Result;
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::absolute_seq2seq::{
        AbsolutePositions, AbsoluteSequence, AttentionWeights, EncoderStack, Seq2SeqLayer,
        StackNormalization, TokenInput,
    },
    nn::Activation,
};

pub(super) const TOKENS: &str = "embeddings.token_embedding.weight";

pub(super) struct PreNormText {
    pub(super) vocab: usize,
    pub(super) hidden: usize,
    pub(super) intermediate: usize,
    pub(super) heads: usize,
    pub(super) layers: usize,
    pub(super) positions: usize,
    pub(super) epsilon: f32,
    pub(super) activation: Activation,
}

impl PreNormText {
    pub(super) fn bind<'a>(
        &self,
        source: &'a AdmittedSafeTensors,
        prefix: &str,
    ) -> Result<(EncoderStack, Roles<'a>)> {
        self.bind_typed(source, prefix, DataType::Float32)
    }
    pub(super) fn bind_typed<'a>(
        &self,
        source: &'a AdmittedSafeTensors,
        prefix: &str,
        dtype: DataType,
    ) -> Result<(EncoderStack, Roles<'a>)> {
        let name = |role: &str| format!("{prefix}{role}");
        let hidden = self.hidden;
        let mut roles = Roles::new(source, &name(TOKENS), Some(dtype))?;
        let embedding = roles.take(&name(TOKENS), &[self.vocab, hidden])?;
        let position = roles.take(
            &name("embeddings.position_embedding.weight"),
            &[self.positions, hidden],
        )?;
        roles.omit_position_ids(source, &name("embeddings.position_ids"), self.positions)?;
        let output = norm(&mut roles, &name("final_layer_norm"), hidden)?;
        let layers =
            bind_pre_norm_layers(&mut roles, prefix, self.layers, hidden, self.intermediate)?;
        Ok((
            EncoderStack {
                input: TokenInput {
                    embedding,
                    positions: AbsolutePositions::Table {
                        weight: position,
                        offset: 0,
                    },
                    embedding_norm: None,
                    heads: self.heads,
                    stack_norm: StackNormalization::PreResidual { output },
                },
                layers,
            },
            roles,
        ))
    }

    pub(super) fn finish(&self, roles: Roles<'_>) -> AbsoluteSequence {
        AbsoluteSequence {
            hidden: self.hidden,
            embedding_scale: 1.,
            norm_epsilon: self.epsilon,
            activation: self.activation,
            tensors: roles.bindings,
        }
    }
}

pub(crate) fn bind_pre_norm_layers(
    roles: &mut Roles<'_>,
    prefix: &str,
    count: usize,
    hidden: usize,
    intermediate: usize,
) -> Result<Vec<Seq2SeqLayer>> {
    bind_pre_norm_layers_at(
        roles,
        &format!("{prefix}encoder.layers"),
        0..count,
        hidden,
        intermediate,
    )
}

pub(super) fn bind_pre_norm_layers_at(
    roles: &mut Roles<'_>,
    layers: &str,
    indices: std::ops::Range<usize>,
    hidden: usize,
    intermediate: usize,
) -> Result<Vec<Seq2SeqLayer>> {
    indices
        .map(|i| {
            let key = |role| format!("{layers}.{i}.{role}");
            Ok(Seq2SeqLayer {
                self_attention: AttentionWeights {
                    query: roles.linear(&key("self_attn.q_proj"), hidden, hidden, true)?,
                    key: roles.linear(&key("self_attn.k_proj"), hidden, hidden, true)?,
                    value: roles.linear(&key("self_attn.v_proj"), hidden, hidden, true)?,
                    output: roles.linear(&key("self_attn.out_proj"), hidden, hidden, true)?,
                    norm: norm(roles, &key("layer_norm1"), hidden)?,
                },
                expand: roles.linear(&key("mlp.fc1"), intermediate, hidden, true)?,
                contract: roles.linear(&key("mlp.fc2"), hidden, intermediate, true)?,
                ffn_norm: norm(roles, &key("layer_norm2"), hidden)?,
            })
        })
        .collect()
}

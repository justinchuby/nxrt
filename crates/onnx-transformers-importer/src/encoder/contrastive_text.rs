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
        let name = |role: &str| format!("{prefix}{role}");
        let hidden = self.hidden;
        let mut roles = Roles::new(source, &name(TOKENS), Some(DataType::Float32))?;
        let embedding = roles.take(&name(TOKENS), &[self.vocab, hidden])?;
        let position = roles.take(
            &name("embeddings.position_embedding.weight"),
            &[self.positions, hidden],
        )?;
        roles.omit_position_ids(source, &name("embeddings.position_ids"), self.positions)?;
        let output = norm(&mut roles, &name("final_layer_norm"), hidden)?;
        let mut layers = Vec::with_capacity(self.layers);
        for i in 0..self.layers {
            let key = |role| name(&format!("encoder.layers.{i}.{role}"));
            layers.push(Seq2SeqLayer {
                self_attention: AttentionWeights {
                    query: roles.linear(&key("self_attn.q_proj"), hidden, hidden, true)?,
                    key: roles.linear(&key("self_attn.k_proj"), hidden, hidden, true)?,
                    value: roles.linear(&key("self_attn.v_proj"), hidden, hidden, true)?,
                    output: roles.linear(&key("self_attn.out_proj"), hidden, hidden, true)?,
                    norm: norm(&mut roles, &key("layer_norm1"), hidden)?,
                },
                expand: roles.linear(&key("mlp.fc1"), self.intermediate, hidden, true)?,
                contract: roles.linear(&key("mlp.fc2"), hidden, self.intermediate, true)?,
                ffn_norm: norm(&mut roles, &key("layer_norm2"), hidden)?,
            });
        }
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

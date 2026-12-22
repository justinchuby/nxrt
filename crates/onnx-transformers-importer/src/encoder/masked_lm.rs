use super::absolute::{AbsoluteEncoder, omit};
use crate::Roles;
use anyhow::{Context, Result, ensure};
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    component::LinearWeights,
    models::{
        dense::NormalizationKind,
        encoder::{EncoderHead, MaskedLanguageHead, NormSpec},
    },
    nn::Activation,
};

pub(super) struct MaskedLmRoles {
    pub transform: &'static str,
    pub norm: &'static str,
    pub decoder_weight: &'static str,
    pub decoder_biases: &'static [&'static str],
}

impl MaskedLmRoles {
    pub(super) fn omit(&self, roles: &mut Roles<'_>, encoder: &AbsoluteEncoder) -> Result<()> {
        let hidden = encoder.hidden;
        omit(
            roles,
            &format!("{}.weight", self.transform),
            &[hidden, hidden],
        )?;
        omit(roles, &format!("{}.bias", self.transform), &[hidden])?;
        omit(roles, &format!("{}.weight", self.norm), &[hidden])?;
        omit(roles, &format!("{}.bias", self.norm), &[hidden])?;
        omit(roles, self.decoder_weight, &[encoder.vocab, hidden])?;
        for &name in self.decoder_biases {
            omit(roles, name, &[encoder.vocab])?;
        }
        Ok(())
    }

    pub(super) fn bind(
        &self,
        roles: &mut Roles<'_>,
        source: &AdmittedSafeTensors,
        encoder: &AbsoluteEncoder,
        embedding: &str,
        tied: bool,
        activation: Activation,
    ) -> Result<EncoderHead> {
        let hidden = encoder.hidden;
        let vocab = encoder.vocab;
        let transform = roles.linear(self.transform, hidden, hidden, true)?;
        let norm = NormSpec {
            kind: NormalizationKind::Layer,
            weight: roles.take(&format!("{}.weight", self.norm), &[hidden])?,
            bias: Some(roles.take(&format!("{}.bias", self.norm), &[hidden])?),
            epsilon: encoder.epsilon,
        };
        let weight = if tied {
            if roles.source.contains_key(self.decoder_weight) {
                roles.take(self.decoder_weight, &[vocab, hidden])?;
                ensure!(
                    source.tensor_bytes(self.decoder_weight) == source.tensor_bytes(embedding),
                    "tie_word_embeddings=true but explicit {:?} differs from {embedding:?}; restore the original tied checkpoint",
                    self.decoder_weight
                );
                roles.bindings.remove(self.decoder_weight);
            }
            embedding.to_owned()
        } else {
            roles.take(self.decoder_weight, &[vocab, hidden])?
        };
        let mut bias = None::<String>;
        for &name in self.decoder_biases {
            if !roles.source.contains_key(name) {
                continue;
            }
            let key = roles.take(name, &[vocab])?;
            if let Some(original) = &bias {
                ensure!(
                    source.tensor_bytes(original) == source.tensor_bytes(name),
                    "masked-language decoder bias aliases {original:?} and {name:?} differ; restore their original identical tensor bytes"
                );
                roles.bindings.remove(name);
            } else {
                bias = Some(key);
            }
        }
        let bias = bias.with_context(|| {
            format!(
                "missing masked-language decoder bias; restore one original tensor from {:?}",
                self.decoder_biases
            )
        })?;
        Ok(EncoderHead::MaskedLanguageModel(Box::new(
            MaskedLanguageHead {
                transform,
                activation,
                norm,
                decoder: LinearWeights {
                    weight,
                    bias: Some(bias),
                    scale: None,
                },
                vocab_size: vocab,
            },
        )))
    }
}

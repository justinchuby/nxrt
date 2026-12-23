use super::absolute::{AbsoluteEncoder, LayerNormNames, omit};
use crate::Roles;
use anyhow::{Context, Result, ensure};
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    component::LinearWeights,
    models::{
        dense::NormalizationKind,
        encoder::{EncoderHead, MaskedLanguageHead, NormSpec, PredictionTransform},
    },
    nn::Activation,
};

pub(super) struct MaskedLmRoles {
    pub transform: &'static str,
    pub norm: &'static str,
    pub decoder_weight: &'static str,
    pub decoder_biases: &'static [&'static str],
}

pub(super) const BERT_HEAD: MaskedLmRoles = MaskedLmRoles {
    transform: "cls.predictions.transform.dense",
    norm: "cls.predictions.transform.LayerNorm",
    decoder_weight: "cls.predictions.decoder.weight",
    decoder_biases: &["cls.predictions.bias", "cls.predictions.decoder.bias"],
};

#[derive(Clone, Copy)]
pub(super) struct MaskedLmGeometry {
    pub hidden: usize,
    pub width: usize,
    pub vocab: usize,
    pub epsilon: f32,
    pub transform_bias: bool,
    pub norm_bias: bool,
    pub norm_names: LayerNormNames,
    pub decoder_bias: bool,
}

impl From<&AbsoluteEncoder> for MaskedLmGeometry {
    fn from(encoder: &AbsoluteEncoder) -> Self {
        Self {
            hidden: encoder.hidden,
            width: encoder.embedding_width(),
            vocab: encoder.vocab,
            epsilon: encoder.epsilon,
            transform_bias: true,
            norm_bias: true,
            norm_names: encoder.norm_names,
            decoder_bias: true,
        }
    }
}

impl MaskedLmRoles {
    pub(super) fn omit(
        &self,
        roles: &mut Roles<'_>,
        encoder: impl Into<MaskedLmGeometry>,
    ) -> Result<()> {
        let encoder = encoder.into();
        self.omit_transform(roles, encoder)?;
        omit(roles, self.decoder_weight, &[encoder.vocab, encoder.width])?;
        if encoder.decoder_bias {
            for &name in self.decoder_biases {
                omit(roles, name, &[encoder.vocab])?;
            }
        }
        Ok(())
    }

    pub(super) fn omit_transform(
        &self,
        roles: &mut Roles<'_>,
        encoder: MaskedLmGeometry,
    ) -> Result<()> {
        let width = encoder.width;
        omit(
            roles,
            &format!("{}.weight", self.transform),
            &[width, encoder.hidden],
        )?;
        if encoder.transform_bias {
            omit(roles, &format!("{}.bias", self.transform), &[width])?;
        }
        let [scale, bias] = encoder.norm_names.select(roles, self.norm)?;
        omit(roles, &scale, &[width])?;
        if encoder.norm_bias {
            omit(roles, &bias, &[width])?;
        }
        Ok(())
    }

    pub(super) fn bind_transform(
        &self,
        roles: &mut Roles<'_>,
        encoder: MaskedLmGeometry,
        activation: Activation,
    ) -> Result<PredictionTransform> {
        let width = encoder.width;
        let [scale, bias] = encoder.norm_names.select(roles, self.norm)?;
        Ok(PredictionTransform {
            dense: roles.linear(
                self.transform,
                width,
                encoder.hidden,
                encoder.transform_bias,
            )?,
            activation,
            norm: NormSpec {
                kind: NormalizationKind::Layer,
                weight: roles.take(&scale, &[width])?,
                bias: encoder
                    .norm_bias
                    .then(|| roles.take(&bias, &[width]))
                    .transpose()?,
                epsilon: encoder.epsilon,
            },
        })
    }

    pub(super) fn bind(
        &self,
        roles: &mut Roles<'_>,
        source: &AdmittedSafeTensors,
        encoder: impl Into<MaskedLmGeometry>,
        embedding: &str,
        tied: bool,
        activation: Activation,
    ) -> Result<EncoderHead> {
        self.bind_head(roles, source, encoder, embedding, tied, activation)
            .map(|head| EncoderHead::MaskedLanguageModel(Box::new(head)))
    }

    pub(super) fn bind_head(
        &self,
        roles: &mut Roles<'_>,
        source: &AdmittedSafeTensors,
        encoder: impl Into<MaskedLmGeometry>,
        embedding: &str,
        tied: bool,
        activation: Activation,
    ) -> Result<MaskedLanguageHead> {
        let encoder = encoder.into();
        let width = encoder.width;
        let vocab = encoder.vocab;
        let transform = self.bind_transform(roles, encoder, activation)?;
        let weight = if tied {
            if roles.source.contains_key(self.decoder_weight) {
                roles.take(self.decoder_weight, &[vocab, width])?;
                ensure!(
                    source.tensor_bytes(self.decoder_weight) == source.tensor_bytes(embedding),
                    "tie_word_embeddings=true but explicit {:?} differs from {embedding:?}; restore the original tied checkpoint",
                    self.decoder_weight
                );
                roles.bindings.remove(self.decoder_weight);
            }
            embedding.to_owned()
        } else {
            roles.take(self.decoder_weight, &[vocab, width])?
        };
        let bias = if encoder.decoder_bias {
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
            Some(bias.with_context(|| {
                format!(
                    "missing masked-language decoder bias; restore one original tensor from {:?}",
                    self.decoder_biases
                )
            })?)
        } else {
            None
        };
        Ok(MaskedLanguageHead {
            transform,
            decoder: LinearWeights {
                weight,
                bias,
                scale: None,
            },
            vocab_size: vocab,
        })
    }
}

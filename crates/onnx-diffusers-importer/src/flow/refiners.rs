//! Shared source contracts for RMS-normalized image and caption refiners.
use super::*;
use nxrt_mobius::nn::{Activation, GatedMlp, ProjectionPair};
use refined::{Injection, Projection, Refiner};

pub(super) struct RefinerWeights<'a, C> {
    pub b: &'a Bindings<'a, C>,
    pub d: usize,
    pub head: usize,
    pub ff: usize,
    pub eps: f32,
    pub qk_eps: Option<f32>,
}
impl<C: SourceProfile> RefinerWeights<'_, C> {
    pub fn norm(&self, key: &str, w: usize) -> Result<RmsNorm> {
        Ok(RmsNorm::new(
            self.b.parameter(format!("{key}.weight"), &[w])?,
            self.eps,
            self.b.dtype,
        )?)
    }
    pub fn proj(&self, n: &str, kv: usize) -> Result<Projection> {
        self.grouped_proj(n, kv, self.d)
    }
    pub fn grouped_proj(&self, n: &str, kv: usize, kv_width: usize) -> Result<Projection> {
        let d = self.d;
        let layer = |key: &str, i| self.b.linear(&format!("{n}.{key}"), i, d, false);
        let norm = |k: &str, eps| -> Result<_> {
            Ok(RmsNorm::new(
                self.b
                    .parameter(format!("{n}.norm_{k}.weight"), &[self.head])?,
                eps,
                self.b.dtype,
            )?)
        };
        Ok(Projection {
            stream: AttentionStream {
                query: layer("to_q", d)?,
                key: self.b.linear(&format!("{n}.to_k"), kv, kv_width, false)?,
                value: self.b.linear(&format!("{n}.to_v"), kv, kv_width, false)?,
                norms: match self.qk_eps {
                    Some(e) => Some(HeadNorm::Rms([norm("q", e)?, norm("k", e)?])),
                    None => None,
                },
            },
            output: layer("to_out.0", d)?,
        })
    }
    pub fn mlp(&self, n: &str) -> Result<GatedMlp> {
        self.gated_projections(&format!("{n}.w"))
    }
    pub fn gated_projections(&self, prefix: &str) -> Result<GatedMlp> {
        let up = |k| {
            self.b
                .linear(&format!("{prefix}{k}"), self.d, self.ff, false)
        };
        Ok(GatedMlp::new(
            ProjectionPair::separate(up(1)?, up(3)?)?,
            self.b
                .linear(&format!("{prefix}2"), self.ff, self.d, false)?,
            Activation::Silu,
        )?)
    }
    pub fn block(
        &self,
        n: &str,
        modulated: bool,
        injection: Option<(usize, usize)>,
    ) -> Result<Refiner> {
        let d = self.d;
        let modulation = modulated
            .then(|| {
                self.b
                    .linear(&format!("{n}.adaLN_modulation.0"), d.min(256), 4 * d, true)
            })
            .transpose()?;
        self.with_modulation(n, modulation, injection)
    }
    pub fn with_modulation(
        &self,
        n: &str,
        modulation: Option<nxrt_mobius::nn::Linear>,
        injection: Option<(usize, usize)>,
    ) -> Result<Refiner> {
        let d = self.d;
        let norms = |stem: &str| -> Result<_> {
            Ok([
                self.norm(&format!("{n}.{stem}_norm1"), d)?,
                self.norm(&format!("{n}.{stem}_norm2"), d)?,
            ])
        };
        Ok(Refiner {
            modulation,
            attention: self.proj(&format!("{n}.attention"), d)?,
            attn_norm: norms("attention")?,
            ff_norm: norms("ffn")?,
            mlp: self.mlp(&format!("{n}.feed_forward"))?,
            injection: injection
                .map(|(bundle, cap)| -> Result<_> {
                    Ok(Box::new(Injection {
                        bundle,
                        norm: norms("cross_attn")?,
                        attention: self.proj(&format!("{n}.cross_attention"), cap)?,
                        gate: self.b.parameter(format!("{n}.cross_attn_gate"), &[1])?,
                    }))
                })
                .transpose()?,
        })
    }
    pub fn time(&self) -> Result<TimeEmbedding> {
        Ok(TimeEmbedding {
            features: TimeFeatures {
                width: 256,
                frequency_shift: 0.,
                max_period: 10000.,
                cosine_first: true,
            },
            input: self.b.linear("t_embedder.mlp.0", 256, 1024, true)?,
            output: self
                .b
                .linear("t_embedder.mlp.2", 1024, self.d.min(256), true)?,
            dtype: self.b.dtype,
        })
    }
}

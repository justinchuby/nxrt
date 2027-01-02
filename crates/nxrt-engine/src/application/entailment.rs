//! Three-way textual entailment. Tokenizer post-processing owns separators,
//! segment IDs and the attention mask. Class order belongs to the package.
use super::{
    ApplicationIo, Input, TensorModel,
    classification::{Ranking, rank, softmax},
};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::TensorDimension::{Fixed, Symbol};
use nxrt_model_io::TokenizerProgram;
use nxrt_session::Tensor;
use serde::{Deserialize, Serialize};

pub const ID: &str = "pkg.nxrt.text.entailment";
pub(crate) const CONTRACT: &str = "pkg.nxrt.text.entailment@1";

#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Label {
    Entailment,
    Neutral,
    Contradiction,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EntailmentInterface {
    pub tokenizer: String,
    pub max_tokens: usize,
    pub max_utf8_bytes: usize,
    ids: String,
    mask: Option<String>,
    segments: Option<String>,
    logits: String,
    labels: [Label; 3],
}

impl EntailmentInterface {
    pub(super) fn read(
        parameters: Option<&nxrt_metadata::program::Parameters>,
        io: &ApplicationIo,
    ) -> Result<Self> {
        let b: Self = serde_json::from_value(serde_json::to_value(parameters)?)
            .context("bind the pair tokenizer, sequence ports, limits and class order")?;
        ensure!(
            b.max_tokens > 0 && b.max_utf8_bytes > 0 && !b.tokenizer.is_empty(),
            "choose a pair tokenizer and positive token and UTF-8 byte limits"
        );
        ensure!(
            [Label::Entailment, Label::Neutral, Label::Contradiction]
                .iter()
                .all(|l| b.labels.contains(l)),
            "declare entailment, neutral and contradiction exactly once in model order, got {:?}",
            b.labels
        );
        let mut seen = std::collections::BTreeSet::new();
        for key in std::iter::once(&b.ids)
            .chain(b.mask.iter())
            .chain(b.segments.iter())
        {
            ensure!(
                seen.insert(key),
                "bind each pair feature to a different port, repeated {key:?}"
            );
            let Some(Input::Tensor {
                port,
                required: true,
                ..
            }) = io.inputs.get(key)
            else {
                anyhow::bail!("bind pair feature {key:?} to a required tensor input")
            };
            ensure!(
                port.dtype == "int64" && matches!(port.shape.as_slice(), [Fixed(1), Symbol(_)]),
                "declare {key:?} as int64 [1,sequence], got {port:?}"
            );
        }
        ensure!(
            seen.len() == io.inputs.len(),
            "bind all pair inputs {:?} as IDs, mask or segments",
            io.inputs.keys()
        );
        let out = io
            .outputs
            .get(&b.logits)
            .with_context(|| format!("bind entailment logits {:?} to an output", b.logits))?;
        ensure!(
            out.dtype == "float32" && out.shape == [Fixed(1), Fixed(3)],
            "declare three float32 logits [1,3], got {out:?}"
        );
        Ok(b)
    }

    pub(super) fn bind(
        self,
        doc: &str,
        prepare: impl FnOnce() -> Result<TensorModel>,
    ) -> Result<EntailmentModel> {
        let tokenizer = TokenizerProgram::from_bytes(doc.as_bytes()).map_err(|e| {
            anyhow::anyhow!(
                "load pair tokenizer {:?}: {e}, supply a valid tokenizer document",
                self.tokenizer
            )
        })?;
        Ok(EntailmentModel {
            io: self,
            tokenizer,
            model: prepare()?,
        })
    }

    fn project(&self, values: &[f32]) -> Result<Entailment> {
        ensure!(
            values.len() == 3,
            "expected three entailment logits, got {}",
            values.len()
        );
        let mut logits = [0.; 3];
        for (&value, label) in values.iter().zip(self.labels) {
            logits[match label {
                Label::Entailment => 0,
                Label::Neutral => 1,
                Label::Contradiction => 2,
            }] = value;
        }
        let probabilities = softmax(&logits)?;
        Ok(Entailment {
            entailment_logit: logits[0],
            entailment: probabilities[0],
            neutral: probabilities[1],
            contradiction: probabilities[2],
        })
    }
}

#[derive(Debug)]
pub struct Entailment {
    /// Unnormalized score, e.g. for comparing alternative hypotheses.
    pub entailment_logit: f32,
    pub entailment: f32,
    pub neutral: f32,
    pub contradiction: f32,
}

pub struct EntailmentModel {
    io: EntailmentInterface,
    tokenizer: TokenizerProgram,
    model: TensorModel,
}

/// Rank competing hypotheses for a single premise. Pair probabilities are
/// conditional on different pairs, so use the unnormalized entailment logits.
pub fn rank_hypotheses(rows: &[Entailment]) -> Result<Ranking> {
    rank(
        &rows
            .iter()
            .map(|row| row.entailment_logit)
            .collect::<Vec<_>>(),
    )
}

fn rank_outputs(logits: &Tensor, outputs: &[&str]) -> Result<Vec<Tensor>> {
    ensure!(
        matches!(
            outputs,
            ["indices"]
                | ["probabilities"]
                | ["indices", "probabilities"]
                | ["probabilities", "indices"]
        ),
        "request indices or probabilities once each for competing hypotheses"
    );
    ensure!(
        logits.shape.len() == 1 && logits.dtype == nxrt_ir::DataType::Float32,
        "supply entailment_logits as a float32 vector, got {:?} {:?}",
        logits.dtype,
        logits.shape
    );
    let result = rank(
        logits
            .try_as_slice_f32()
            .context("provide contiguous entailment_logits on the host")?,
    )?;
    outputs
        .iter()
        .map(|&key| {
            Ok(if key == "indices" {
                Tensor::from_i64(&logits.shape, &result.indices)?
            } else {
                Tensor::from_f32(&logits.shape, &result.probabilities)?
            })
        })
        .collect()
}

impl EntailmentModel {
    pub fn interface(&self) -> &EntailmentInterface {
        &self.io
    }
    pub fn compare(&mut self, premise: &str, hypothesis: &str) -> Result<Entailment> {
        let b = &self.io;
        for (name, t) in [("premise", premise), ("hypothesis", hypothesis)] {
            ensure!(
                !t.trim().is_empty() && t.len() <= b.max_utf8_bytes,
                "provide nonblank {name} within {} UTF-8 bytes, got {}",
                b.max_utf8_bytes,
                t.len()
            );
        }
        let encoded = self
            .tokenizer
            .encode_pair(premise, hypothesis, true)
            .map_err(|e| {
                anyhow::anyhow!("encode text pair: {e}, check the tokenizer pair template")
            })?;
        let size = encoded.get_ids().len();
        ensure!(
            (1..=b.max_tokens).contains(&size),
            "pair encoded to {size} tokens, supply 1 to {} including separators",
            b.max_tokens
        );
        let shape = [1, size];
        let ids = encoded
            .get_ids()
            .iter()
            .copied()
            .map(i64::from)
            .collect::<Vec<_>>();
        let mut inputs = vec![(b.ids.as_str(), Tensor::from_i64(&shape, &ids)?)];
        if let Some(key) = &b.mask {
            inputs.push((key, Tensor::from_i64(&shape, &encoded.attention_mask())?))
        }
        if let Some(key) = &b.segments {
            inputs.push((key, Tensor::from_i64(&shape, &encoded.type_ids())?))
        }
        let refs = inputs.iter().map(|(k, t)| (*k, t)).collect::<Vec<_>>();
        let row = self
            .model
            .run(&refs, &[&b.logits])?
            .pop()
            .context("pair workflow omitted logits, check emit conditions")?;
        ensure!(
            row.shape == [1, 3],
            "expected three logits [1,3], got {:?}",
            row.shape
        );
        b.project(
            row.try_as_slice_f32()
                .context("provide contiguous float32 pair logits on the host")?,
        )
    }

    pub fn run(&mut self, inputs: &[(&str, &Tensor)], outputs: &[&str]) -> Result<Vec<Tensor>> {
        // Keep individual pair calls as cancellation boundaries. The caller
        // can reuse completed comparisons without rerunning their tokenizer.
        if let [("entailment_logits", values)] = inputs {
            return rank_outputs(values, outputs);
        }
        let (a, b) = match inputs {
            [("premise", a), ("hypothesis", b)] | [("hypothesis", b), ("premise", a)] => (*a, *b),
            _ => anyhow::bail!(
                "provide premise and hypothesis exactly once as UTF-8 vectors, or a single entailment_logits vector"
            ),
        };
        ensure!(
            matches!(
                outputs,
                ["probabilities"]
                    | ["entailment_logit"]
                    | ["probabilities", "entailment_logit"]
                    | ["entailment_logit", "probabilities"]
            ),
            "request probabilities or entailment_logit once each"
        );
        fn text(t: &Tensor) -> Result<&str> {
            ensure!(
                t.dtype == nxrt_ir::DataType::Uint8 && t.shape.len() == 1,
                "provide a rank-one uint8 text vector, got {:?} {:?}",
                t.dtype,
                t.shape
            );
            std::str::from_utf8(t.try_as_host_bytes()?).context("supply valid UTF-8 text")
        }
        let v = self.compare(
            text(a).context("read premise")?,
            text(b).context("read hypothesis")?,
        )?;
        outputs
            .iter()
            .map(|&k| {
                Ok(if k == "probabilities" {
                    Tensor::from_f32(&[3], &[v.entailment, v.neutral, v.contradiction])?
                } else {
                    Tensor::from_f32(&[1], &[v.entailment_logit])?
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn competing_hypotheses_rank_raw_logits_and_preserve_ties() -> Result<()> {
        let rows = [999., 1000., 1000.].map(|entailment_logit| Entailment {
            entailment_logit,
            entailment: 1.,
            neutral: 0.,
            contradiction: 0.,
        });
        let ranking = rank_hypotheses(&rows)?;
        assert_eq!(ranking.indices, [1, 2, 0]);
        assert!((ranking.probabilities[0] - 0.4223188).abs() < 1e-6);
        let logits = Tensor::from_f32(&[3], &[999., 1000., 1000.])?;
        let outputs = rank_outputs(&logits, &["probabilities", "indices"])?;
        assert_eq!(
            outputs[0].try_as_slice_f32(),
            Some(ranking.probabilities.as_slice())
        );
        assert_eq!(
            outputs[1].try_as_host_bytes()?,
            Tensor::from_i64(&[3], &ranking.indices)?.try_as_host_bytes()?
        );
        assert!(rank_hypotheses(&[]).is_err());
        assert!(rank_outputs(&logits, &["indices", "indices"]).is_err());
        assert!(rank_outputs(&Tensor::from_f32(&[1], &[f32::NAN])?, &["indices"]).is_err());
        assert!(rank_outputs(&Tensor::from_f32(&[1, 1], &[0.])?, &["indices"]).is_err());
        Ok(())
    }

    #[test]
    fn reorder_before_projection_and_reject_invalid_logits() -> Result<()> {
        let io: EntailmentInterface = serde_json::from_value(
            serde_json::json!({"tokenizer":"pair.json","ids":"words","logits":"score","labels":["neutral","contradiction","entailment"],"max_tokens":24,"max_utf8_bytes":64}),
        )?;
        let result = io.project(&[999., -1000., 1000.])?;
        assert_eq!(result.entailment_logit, 1000.);
        assert!((result.entailment - 0.7310586).abs() < 1e-6);
        assert_eq!(result.contradiction, 0.);
        assert!(io.project(&[0., f32::NAN, 1.]).is_err());
        Ok(())
    }
}

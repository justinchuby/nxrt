//! Single-row ORT reference for the fixed-length decode benchmarks.
//! Only the explicit reference arm opens an ORT session.
use anyhow::{Context, Result, bail, ensure};
use nxrt_engine::{
    GeneratePrompt, GenerateRequest, ProcessorAllocationScope, ProcessorContext,
    logits::{MinPProcessor, ProcessorChain, TemperatureProcessor, TopKProcessor, TopPProcessor},
    sampling::{sample_categorical, sample_greedy},
};
use nxrt_model_io::{ModelDirectory, Tokenizer};
use nxrt_ort::{SessionOptions, decode::ReferenceSession};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::path::Path;

pub struct ReferenceDecoder {
    session: ReferenceSession,
    tokenizer: Tokenizer,
    // The last sampled token has not been forwarded yet.
    history: Vec<u32>,
}

pub struct ReferenceResult {
    pub token_ids: Vec<u32>,
    pub text: String,
    pub prompt_tokens: usize,
}

impl ReferenceDecoder {
    pub fn open(path: &Path, threads: Option<i32>) -> Result<Self> {
        let directory = ModelDirectory::load(path)?;
        let tokenizer = directory.tokenizer_asset.load()?;
        let metadata = directory
            .metadata_path
            .as_deref()
            .map(nxrt_metadata::load_metadata)
            .transpose()?;
        let io = metadata.as_ref().and_then(|m| m.decoder_io());

        let mut options = SessionOptions::default();
        if let Some(n) = threads {
            options = options.with_intra_op_threads(n);
        }
        let session = ReferenceSession::open(&directory.model_path, io, options)?;
        Ok(Self {
            session,
            tokenizer,
            history: Vec::new(),
        })
    }

    pub fn generate(
        &mut self,
        request: &GenerateRequest,
        reuse: bool,
        mut on_token: impl FnMut(),
    ) -> Result<ReferenceResult> {
        let o = &request.options;
        ensure!(
            !o.stop_on_eos && o.max_new_tokens > 0,
            "reference requires fixed positive generation length"
        );
        let prompt = match &request.prompt {
            GeneratePrompt::Text(text) => self.tokenizer.encode(text)?,
            GeneratePrompt::TokenIds(ids) => ids.clone(),
            _ => bail!("reference expects a single prompt"),
        };
        ensure!(!prompt.is_empty(), "empty prompt");
        // Compare token IDs after rendering the entire conversation. Templates and
        // tokenizer boundaries can change at the join, so a text suffix is unsafe.
        let keep = if reuse {
            self.history
                .iter()
                .zip(&prompt)
                .take_while(|(a, b)| a == b)
                .count()
                .min(prompt.len() - 1)
        } else {
            0
        };
        self.history.clear();
        self.session.rewind(keep)?;
        let mut input = prompt[keep..]
            .iter()
            .copied()
            .map(i64::from)
            .collect::<Vec<_>>();
        let mut token_ids = Vec::new();
        let mut chain =
            ProcessorChain::new(ProcessorAllocationScope::standalone(1024 * 1024 * 1024));
        if !o.greedy {
            if o.temperature != 1.0 {
                chain.add(Box::new(TemperatureProcessor {
                    temperature: o.temperature,
                    dynamic: None,
                }));
            }
            if o.top_k > 0 {
                chain.add(Box::new(TopKProcessor { top_k: o.top_k }));
            }
            if o.top_p < 1.0 {
                chain.add(Box::new(TopPProcessor { top_p: o.top_p }));
            }
            if o.min_p > 0.0 {
                chain.add(Box::new(MinPProcessor { min_p: o.min_p }));
            }
        }
        let mut rng = o
            .seed
            .map(StdRng::seed_from_u64)
            .unwrap_or_else(StdRng::from_os_rng);
        for step in 0..o.max_new_tokens {
            let value = self.session.forward(&input)?;
            let width = usize::try_from(*value.shape().last().context("no vocabulary dimension")?)?;
            let mut all = value.to_vec_f32_lossy()?;
            ensure!(
                width > 0 && !all.is_empty() && all.len().is_multiple_of(width),
                "invalid logits shape"
            );
            let logits = all
                .rchunks_exact_mut(width)
                .next()
                .context("empty logits")?;
            let token = if o.greedy {
                sample_greedy(logits)
            } else {
                chain.process(
                    logits,
                    &ProcessorContext {
                        prompt_tokens: &prompt,
                        generated_tokens: &token_ids,
                        generated_text: "",
                        step,
                    },
                )?;
                sample_categorical(logits, rng.random())
            };
            token_ids.push(token);
            on_token();
            input.clear();
            input.push(i64::from(token));
        }
        self.history.clone_from(&prompt);
        self.history
            .extend_from_slice(&token_ids[..token_ids.len() - 1]);
        Ok(ReferenceResult {
            text: self.tokenizer.decode(&token_ids)?,
            token_ids,
            prompt_tokens: prompt.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a real ORT reference library"]
    fn reference_append_matches_cold_replay() -> Result<()> {
        let mut decoder = ReferenceDecoder::open(&crate::fixture_path("tiny-llm"), Some(1))?;
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2]));
        request.options.stop_on_eos = false;
        request.options.greedy = true;
        request.options.max_new_tokens = 3;
        let first = decoder.generate(&request, false, || {})?;
        let mut full = vec![1, 2];
        full.extend(first.token_ids);
        full.extend([3, 4]);
        request.prompt = GeneratePrompt::TokenIds(full);
        let appended = decoder.generate(&request, true, || {})?;
        assert_eq!(
            appended.token_ids,
            decoder.generate(&request, false, || {})?.token_ids
        );
        Ok(())
    }
}

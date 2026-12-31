//! Greedy text snapshots for causal tensor programs with explicit feedback.
//! Every run gets its own history. Tokens and logits stay on the owner.
use super::{
    ApplicationIo, Input, NoInput, StreamOutcome, StreamRequest, StreamRun,
    transport::{self, Limits, Payload, Rejected, Worker},
};
use crate::managed::{ManagedEntrypoint, ManagedLoadOptions, ManagedWorkflow};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::TensorDimension::{Fixed, Symbol};
use nxrt_model_io::{InspectedPackage, TokenizationOptions, Tokenizer, Value};
use serde::{Deserialize, Serialize};
use std::{
    num::NonZeroUsize,
    time::{Duration, Instant},
};

pub const ID: &str = "pkg.nxrt.text.generate";

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompletionInterface {
    tokenizer: String,
    add_special: bool,
    parse_special: bool,
    ids: String,
    mask: Option<String>,
    positions: Option<String>,
    logits: String,
    feedback: Feedback,
    sampling: Sampling,
    pub max_rows: usize,
    #[serde(skip_deserializing)]
    pub vocabulary: usize,
    #[serde(skip_deserializing)]
    pub stop: Vec<u32>,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Feedback {
    MatchingZero,
}

// This mobile driver supports only an explicit greedy selection with no stages.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sampling {
    select: Selection,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Selection {
    Greedy,
}

impl CompletionInterface {
    pub(super) fn read(m: &nxrt_metadata::InferenceMetadata, io: &ApplicationIo) -> Result<Self> {
        let ext = m
            .extensions
            .get(ID)
            .context("supply a text generation extension")?;
        ensure!(
            ext.version == "1",
            "unsupported text generation version {:?}, use version 1",
            ext.version
        );
        let mut b: Self = serde_json::from_value(serde_json::to_value(&ext.config)?)
            .context("bind tokenizer options, sequence ports, row limit and sampling.select (this driver supports only greedy without stages)")?;
        let facts = m
            .package
            .as_ref()
            .and_then(|p| p.tokenizer.as_ref())
            .context("declare package.tokenizer vocabulary and stop IDs")?;
        b.vocabulary = facts
            .vocab_size
            .context("declare package.tokenizer.vocab_size")?;
        if let Some(t) = &facts.special_tokens {
            b.stop = t.eos_token_id.clone()
        }
        ensure!(
            b.vocabulary > 0
                && b.vocabulary <= u32::MAX as usize
                && b.stop.iter().all(|&v| (v as usize) < b.vocabulary)
                && !b.tokenizer.is_empty()
                && (1..=i64::MAX as usize).contains(&b.max_rows),
            "supply a tokenizer, positive max_rows, valid vocabulary size and in-range stop IDs"
        );
        let mut direct = std::collections::BTreeSet::new();
        for key in std::iter::once(&b.ids).chain(&b.mask).chain(&b.positions) {
            let Some(Input::Tensor {
                port,
                required: true,
                ..
            }) = io.inputs.get(key)
            else {
                anyhow::bail!("bind {key:?} to a required sequence tensor")
            };
            ensure!(
                direct.insert(key)
                    && !io.outputs.contains_key(key)
                    && port.dtype == "int64"
                    && matches!(port.shape.as_slice(), [Fixed(1), Symbol(_)]),
                "bind {key:?} to a distinct int64 [1,sequence] input without a matching output"
            );
        }
        for (k, v) in &io.inputs {
            if direct.contains(k) {
                continue;
            }
            let Some(out) = io.outputs.get(k) else {
                anyhow::bail!("bind {k:?} as a sequence feature or declare matching feedback")
            };
            ensure!(
                k != &b.logits
                    && matches!(v,Input::Tensor{port,required:true,..} if port.dtype==out.dtype && port.shape.len()==out.shape.len()),
                "supply compatible matching feedback for {k:?}"
            );
        }
        let out = io
            .outputs
            .get(&b.logits)
            .with_context(|| format!("declare logits output {:?}", b.logits))?;
        ensure!(
            out.dtype == "float32"
                && matches!(out.shape.as_slice(),[Fixed(1),_,Fixed(n)] if *n==b.vocabulary as i64),
            "declare float32 logits [1,sequence,{}], got {out:?}",
            b.vocabulary
        );
        Ok(b)
    }
    pub(super) fn bind(
        self,
        source: InspectedPackage,
        options: ManagedLoadOptions,
    ) -> Result<CompletionModel> {
        let text = source.text_artifact(&self.tokenizer, "completion tokenizer")?;
        let tokenizer = Tokenizer::from_json_bytes(text.as_bytes(), &self.tokenizer)?;
        ensure!(
            tokenizer.contiguous_token_id_prefix_len() >= self.vocabulary,
            "completion head needs {} contiguous token IDs, supply its paired tokenizer",
            self.vocabulary
        );
        let program = ManagedWorkflow::bind_inspected_group(
            source,
            &[ManagedEntrypoint::new(None)],
            options,
        )?
        .pop()
        .context("bind the root completion workflow")?;
        Ok(CompletionModel {
            program,
            tokenizer,
            io: self,
        })
    }
}
pub struct CompletionModel {
    io: CompletionInterface,
    tokenizer: Tokenizer,
    program: ManagedWorkflow,
}
impl CompletionModel {
    pub fn interface(&self) -> &CompletionInterface {
        &self.io
    }
}

pub struct Completion {
    pub prompt: String,
    pub max_prompt_tokens: NonZeroUsize,
    pub max_new_tokens: NonZeroUsize,
    pub output: Limits,
}

#[derive(Debug)]
pub struct Snapshot {
    pub text: String,
    pub token: u32,
    pub stop: bool,
    pub changed: bool,
    pub rows: usize,
    pub feedback_bytes: usize,
    pub elapsed: Duration,
}
impl Payload for Snapshot {
    fn retained_bytes(&self) -> usize {
        self.text.capacity()
    }
}
type Owner = Worker<NoInput, Snapshot, StreamOutcome>;
impl StreamRequest for Completion {
    type Input = NoInput;
    type Model = CompletionModel;
    type Outcome = StreamOutcome;
    type Output = Snapshot;
    fn open<'a>(
        &'a self,
        model: &'a mut CompletionModel,
    ) -> Result<(StreamRun<Self>, impl FnOnce() + 'a)> {
        let b = &model.io;
        let sequence = model.tokenizer.encode_with_options(
            &self.prompt,
            TokenizationOptions {
                add_special: b.add_special,
                parse_special: b.parse_special,
            },
        )?;
        ensure!(
            (1..=self.max_prompt_tokens.get()).contains(&sequence.len())
                && sequence.iter().all(|&id| (id as usize) < b.vocabulary),
            "prompt has {} tokens, supply 1 to {} tokens within the selected vocabulary",
            sequence.len(),
            self.max_prompt_tokens
        );
        ensure!(
            sequence
                .len()
                .checked_add(self.max_new_tokens.get() - 1)
                .is_some_and(|n| n <= b.max_rows),
            "requested {} prompt and {} generated tokens exceed {} decoder rows, reduce the prompt or generation limit",
            sequence.len(),
            self.max_new_tokens,
            b.max_rows
        );
        let mut ports = transport::open(
            self.output,
            self.output,
            StreamOutcome::Failed(anyhow::anyhow!("text worker stopped, reopen the model")),
        );
        ports.sender.finish();
        Ok(StreamRun::bind(ports, move |mut worker| {
            let result = self
                .drive(model, sequence, &mut worker)
                .unwrap_or_else(StreamOutcome::Failed);
            worker.complete(result);
        }))
    }
}

impl Completion {
    fn drive(
        &self,
        model: &mut CompletionModel,
        mut sequence: Vec<u32>,
        owner: &mut Owner,
    ) -> Result<StreamOutcome> {
        let control = owner.control();
        let b = &model.io;
        let mut state = model.program.start_program()?;
        let mut carry = model.program.initial_feedback()?;
        let keys = carry.keys().cloned().collect::<Vec<_>>();
        let mut previous = model.tokenizer.decode(&sequence)?;
        let mut offset = 0;
        for _ in 0..self.max_new_tokens.get() {
            if control.cancelled() {
                return Ok(StreamOutcome::Cancelled);
            }
            let rows = sequence.len();
            let mut feeds = std::mem::take(&mut carry);
            let start = if keys.is_empty() { 0 } else { offset };
            let ids = sequence[start..]
                .iter()
                .copied()
                .map(i64::from)
                .collect::<Vec<_>>();
            let shape = [1, ids.len() as i64];
            feeds.insert(b.ids.clone(), Value::from_slice_i64(&ids, &shape)?);
            if let Some(k) = &b.positions {
                feeds.insert(
                    k.clone(),
                    Value::from_slice_i64(
                        &(start as i64..rows as i64).collect::<Vec<_>>(),
                        &shape,
                    )?,
                );
            }
            if let Some(k) = &b.mask {
                feeds.insert(
                    k.clone(),
                    Value::from_slice_i64(&vec![1; rows], &[1, rows as i64])?,
                );
            }
            let clock = Instant::now();
            let mut result = model.program.run_program(&mut state, feeds)?.into_tensors();
            let elapsed = clock.elapsed();
            let logits = result
                .remove(&b.logits)
                .with_context(|| format!("missing {:?}, check decoder emit step", b.logits))?;
            ensure!(
                matches!(logits.shape(),[1,n,c] if (*n==1 || *n==shape[1]) && *c==b.vocabulary as i64),
                "expected final-row or per-token logits over {} classes, got {:?}",
                b.vocabulary,
                logits.shape()
            );
            ensure!(
                logits
                    .as_slice_f32()?
                    .iter()
                    .rev()
                    .take(b.vocabulary)
                    .all(|x| x.is_finite()),
                "decoder returned nonfinite final logits, check the model and precision"
            );
            let token = logits.argmax_last_row()?;
            let stop = b.stop.contains(&token);
            let mut feedback_bytes = 0usize;
            for key in &keys {
                let value = result
                    .remove(key)
                    .with_context(|| format!("missing feedback {key:?}, emit every step"))?;
                feedback_bytes = feedback_bytes
                    .checked_add(value.as_raw_bytes()?.len())
                    .context("feedback size overflow, reduce the row limit")?;
                carry.insert(key.clone(), value);
            }
            offset = rows;
            if !stop {
                sequence.push(token)
            }
            let text = model.tokenizer.decode(&sequence)?;
            ensure!(
                text.len() <= self.output.bytes.get(),
                "text snapshot requires {} bytes, raise the {} byte output limit",
                text.len(),
                self.output.bytes
            );
            let changed = text != previous;
            previous.clone_from(&text);
            let mut step = Snapshot {
                text,
                changed,
                stop,
                token,
                rows,
                feedback_bytes,
                elapsed,
            };
            loop {
                let epoch = control.epoch();
                match owner.try_publish(step) {
                    Ok(()) => break,
                    Err(Rejected::Closed(_)) => return Ok(StreamOutcome::Cancelled),
                    Err(Rejected::WouldBlock(value)) => {
                        step = value;
                        control.wait(epoch)
                    }
                    Err(Rejected::Oversized { bytes, limit, .. }) => anyhow::bail!(
                        "text snapshot retains {bytes} bytes, increase output capacity from {limit}"
                    ),
                }
            }
            if stop {
                break;
            }
        }
        Ok(StreamOutcome::Completed)
    }
}

#[cfg(test)]
mod selection_tests {
    use super::*;

    #[test]
    fn mobile_generation_rejects_unsupported_selection_before_execution() {
        assert_eq!(ID, "pkg.nxrt.text.generate");
        assert!(serde_json::from_str::<Sampling>(r#"{"select":"greedy"}"#).is_ok());
        for invalid in [
            r#"{"select":"categorical"}"#,
            r#"{"select":"greedy","stages":[{"top_k":3}]}"#,
            r#"{}"#,
        ] {
            assert!(
                serde_json::from_str::<Sampling>(invalid).is_err(),
                "{invalid}"
            );
        }
    }
}

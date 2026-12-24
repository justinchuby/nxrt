//! Greedy chat v1. The caller chooses limits. The package
//! supplies the mapping to one token transition and the stop set.
use super::{ManagedLoadOptions, ManagedWorkflow, ManagedWorkflowState};
use crate::{
    GenerateOptions, GenerationBoundary, GenerationControl, ProcessorAllocationScope,
    pipeline::{CommittedStreamingQuantum, CompletedStreamingResponse, StreamingGenerationControl},
    tokenization::TokenTextDecoder,
};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::task_profiles::ChatContract;
use nxrt_model_io::{ChatAssets, ChatMessage, ChatTemplate, TemplateLimits, Tokenizer, Value};
use std::{num::NonZeroUsize, path::Path};

/// Independent host budgets for prompt rendering and decoded output.
#[derive(Clone, Copy, Debug)]
pub struct ChatLimits {
    pub template: TemplateLimits,
    pub reply_bytes: NonZeroUsize,
}

pub struct ManagedChat {
    scope: ProcessorAllocationScope,
    workflow: ManagedWorkflow,
    contract: ChatContract,
    template: ChatTemplate,
    tokenizer: Tokenizer,
    limits: ChatLimits,
    capacity: usize,
}

/// Returned only after the entire response has committed. The state includes
/// the prompt and every emitted token. A predicted stop token is not fed back.
pub struct ChatReply {
    pub text: String,
    pub prompt_tokens: usize,
    pub tokens: Vec<u32>,
    pub stopped_on_eos: bool,
    pub state: ManagedWorkflowState,
}

impl ManagedChat {
    pub fn open_package(
        root: &Path,
        profile: Option<&str>,
        options: ManagedLoadOptions,
        limits: ChatLimits,
    ) -> Result<Self> {
        let ChatAssets {
            program,
            root: source,
            contract,
            template,
        } = ChatAssets::load(root, profile, &options.limits)
            .with_context(|| format!("load chat profile {profile:?} from {}", root.display()))?;
        let tokenizer = program
            .shared_tokenizer
            .clone()
            .context("chat profile requires a tokenizer")?;
        let capacity = options.capacity.get();
        let scope = options.scope.clone();
        let workflow = ManagedWorkflow::bind_package(program, source, options)?;
        // A chat request must be able to create private state with no outside inputs.
        workflow
            .start(&[])
            .context("chat requires self-contained initial state")?;
        Ok(Self {
            scope,
            workflow,
            contract,
            template,
            tokenizer,
            limits,
            capacity,
        })
    }

    pub fn supports_streaming(&self) -> bool {
        self.contract.streaming
    }

    /// Each request owns a fresh worker. Intermediate token transitions are
    /// local to this call. Only the final successful result escapes.
    pub fn complete(
        &mut self,
        messages: &[ChatMessage],
        max_tokens: NonZeroUsize,
        control: &GenerationControl,
    ) -> Result<ChatReply> {
        let reply = self.generate(messages, max_tokens, control, |_| Ok(()))?;
        control.require_commit()?;
        control.finish_commit();
        Ok(reply)
    }

    /// Publish only committed, nonempty text. A delivery failure ends this
    /// request. Previously delivered text cannot be retracted. No state
    /// escapes until the caller receives the terminal receipt.
    pub fn stream(
        &mut self,
        messages: &[ChatMessage],
        max_tokens: NonZeroUsize,
        authority: &StreamingGenerationControl,
        mut deliver: impl FnMut(CommittedStreamingQuantum, &str) -> Result<()>,
    ) -> Result<(CompletedStreamingResponse, ChatReply)> {
        ensure!(
            self.supports_streaming(),
            "chat profile {:?} does not declare streaming",
            self.contract.profile
        );
        // Close on all errors, including an unwinding sink. Once finish_response wins, cancellation
        // is a no-op and cannot invalidate the terminal receipt.
        struct CloseOnDrop<'a>(&'a StreamingGenerationControl);
        impl Drop for CloseOnDrop<'_> {
            fn drop(&mut self) {
                self.0.cancel();
            }
        }
        let _close = CloseOnDrop(authority);
        let reply = self.generate(
            messages,
            max_tokens,
            authority.generation_control(),
            |delta| {
                let gate = authority.begin_quantum()?;
                let receipt = gate.begin_commit()?.finish();
                deliver(receipt, delta)
            },
        )?;
        Ok((authority.finish_response()?, reply))
    }

    fn generate(
        &mut self,
        messages: &[ChatMessage],
        max_tokens: NonZeroUsize,
        control: &GenerationControl,
        mut publish: impl FnMut(&str) -> Result<()>,
    ) -> Result<ChatReply> {
        control.check(GenerationBoundary::BeforeWorkflowNode)?;
        ensure!(!messages.is_empty(), "chat needs at least one message");
        for message in messages {
            message.content.plain_text()?;
            ensure!(
                !matches!(message.role, nxrt_model_io::ChatRole::Tool)
                    && message.tool_calls.is_none()
                    && message.tool_call_id.is_none(),
                "chat v1 accepts text messages without tool calls"
            );
        }
        let rendered = self.template.render_with_limited_kwargs(
            messages,
            None,
            true,
            None,
            &Default::default(),
            self.limits.template,
        )?;
        let prompt = self
            .tokenizer
            .encode_with_options(&rendered, Default::default())?;
        ensure!(
            !prompt.is_empty(),
            "chat template {} produced no prompt tokens",
            self.contract.template
        );
        let prompt_tokens = prompt.len();
        ensure!(
            prompt_tokens
                .checked_add(max_tokens.get())
                .is_some_and(|n| n <= self.capacity),
            "prompt ({prompt_tokens}) plus max_tokens ({max_tokens}) exceeds capacity {}, shorten the request or raise the host limit",
            self.capacity
        );

        let options = GenerateOptions {
            max_new_tokens: max_tokens.get(),
            max_constraint_bytes: self.limits.reply_bytes.get(),
            ..Default::default()
        };
        let mut decoder = TokenTextDecoder::prepared(&self.tokenizer, &options, &self.scope)?;
        let mut text = String::new();
        let limit = self.limits.reply_bytes.get();
        let mut append = |delta: String| -> Result<()> {
            if delta.is_empty() {
                return Ok(());
            }
            ensure!(
                delta.len() <= limit - text.len(),
                "chat reply exceeds {limit} bytes"
            );
            text.try_reserve(delta.len())?;
            text.push_str(&delta);
            publish(&delta)
        };
        let mut state = self.workflow.start(&[])?;
        let mut iter = prompt.into_iter();
        let last = iter.next_back().context("missing final prompt token")?;
        for token in iter {
            self.advance(&mut state, token, control)?;
        }
        let mut logits = self.advance(&mut state, last, control)?;
        let mut tokens = Vec::new();
        let mut stopped_on_eos = false;
        for _ in 0..max_tokens.get() {
            control.check(GenerationBoundary::AfterDecoderForward)?;
            let token = logits.argmax_last_row()?;
            if self.contract.eos.contains(&token) {
                stopped_on_eos = true;
                break;
            }
            drop(logits);
            tokens.push(token);
            logits = self.advance(&mut state, token, control)?;
            append(decoder.step(&self.tokenizer, token)?)?;
        }
        append(decoder.finish(&self.tokenizer)?)?;
        Ok(ChatReply {
            text,
            prompt_tokens,
            tokens,
            stopped_on_eos,
            state,
        })
    }

    fn advance(
        &mut self,
        state: &mut ManagedWorkflowState,
        token: u32,
        control: &GenerationControl,
    ) -> Result<Value> {
        control.check(GenerationBoundary::BeforeWorkflowNode)?;
        ensure!(
            (token as usize) < self.contract.vocabulary,
            "chat token {token} outside vocabulary 0..{}",
            self.contract.vocabulary
        );
        let ids = Value::from_slice_i64(&[i64::from(token)], &[1, 1])?;
        // A turn owns its commit gate but observes the request throughout
        // graph execution. Only the final reply may commit the outer gate.
        let parent = control.clone();
        let outputs = self.workflow.run_tensors_controlled(
            state,
            [(self.contract.application_input.clone(), ids)].into(),
            GenerationControl::from_cancellation_probe(move || parent.cancellation_requested()),
        )?;
        let name = &self.contract.logits;
        let row = outputs.into_tensors().remove(name).with_context(|| {
            format!(
                "chat profile {} did not produce logits output {name:?}",
                self.contract.profile
            )
        })?;
        ensure!(
            row.is_host_accessible()
                && row.shape().last().copied() == Some(self.contract.vocabulary as i64)
                && row.numel() == self.contract.vocabulary,
            "chat output {name:?} needs one Host row of {} scores, got {:?}",
            self.contract.vocabulary,
            row.shape()
        );
        Ok(row)
    }
}

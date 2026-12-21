//! One explicit CPU audio span, prepared independently of the decoder owner.
use super::{
    MAX_ENCODED_MEDIA_BYTES,
    positions::{MropeCursor, MropeSpan},
    windowed_image::{cpu_session, windowed_kv_bytes_per_row, windowed_kv_peak},
};
use anyhow::{Context, ensure};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_loader::{KeyedWeightFile, OnnxLoadLimits};
use nxrt_mobius::gguf::{
    BuiltModel,
    audio_mmproj::{Qwen2aWindowInput, Qwen2aWindowRecipe},
};
use nxrt_model_io::{Tokenizer, Value};
use nxrt_preprocess::audio::{AudioDecodeLimits, AudioProgram, AudioTensorData};
use nxrt_session::Tensor;
use std::{num::NonZeroUsize, sync::Arc};

pub(crate) struct WindowedAudioWorker {
    recipe: Qwen2aWindowRecipe,
    program: AudioProgram,
    weights: Vec<KeyedWeightFile>,
    tokens: [crate::TokenId; 3],
    input_vocab: usize,
    context: NonZeroUsize,
    peak_kv_bytes: NonZeroUsize,
    kv_bytes_per_row: usize,
    load_limits: OnnxLoadLimits,
    decode_limits: AudioDecodeLimits,
}

pub(crate) struct AudioTurn<'a> {
    worker: &'a WindowedAudioWorker,
    input: Qwen2aWindowInput<'a>,
    insertion: usize,
}

impl WindowedAudioWorker {
    pub(crate) fn new(
        recipe: Qwen2aWindowRecipe,
        weights: Vec<KeyedWeightFile>,
        tokens: [crate::TokenId; 3],
        tokenizer: &Tokenizer,
        built: &BuiltModel,
        peak_kv_bytes: NonZeroUsize,
        config: &crate::EngineConfig,
    ) -> anyhow::Result<Self> {
        ensure!(
            built.decoder.sequence_source == Some(nxrt_metadata::SequenceInputKind::InputsEmbeds)
                && recipe.output_width() == built.input_embedding.logical_shape[1],
            "single-window audio projector width {} must match the admitted InputsEmbeds decoder width {}; select the matching original projector",
            recipe.output_width(),
            built.input_embedding.logical_shape[1],
        );
        let inventory = tokenizer.token_id_inventory();
        let added_tokens = tokenizer.inner().get_added_tokens_decoder();
        ensure!(
            tokens[0] != tokens[1]
                && tokens[0] != tokens[2]
                && tokens[1] != tokens[2]
                && tokens.iter().all(|&id| {
                    (id as usize) < built.input_vocab
                        && inventory.contains(id)
                        && added_tokens.get(&id).is_some_and(|token| token.special)
                }),
            "single-window audio thinker IDs {tokens:?} must name three distinct original decoder special tokens within the embedding table"
        );
        Ok(Self {
            program: AudioProgram::from_program(&recipe.preprocessing())
                .context("compile the original single-window audio preprocessing contract")?,
            recipe,
            weights,
            tokens,
            input_vocab: built.input_vocab,
            context: NonZeroUsize::new(built.max_sequence_length)
                .context("single-window audio decoder requires a positive physical context")?,
            peak_kv_bytes,
            kv_bytes_per_row: windowed_kv_bytes_per_row(built)?,
            load_limits: config.onnx_load_limits,
            decode_limits: config.audio_decode_limits,
        })
    }

    pub(crate) fn peak_kv_bytes(&self) -> NonZeroUsize {
        self.peak_kv_bytes
    }

    pub(crate) fn plan<'a>(
        &'a self,
        request: &mut crate::GenerateRequest,
        encoded: &[u8],
        insertion: usize,
        tokenizer: &Tokenizer,
        retained_host_bytes: u64,
        host_headroom: u64,
    ) -> anyhow::Result<(usize, AudioTurn<'a>)> {
        let crate::GeneratePrompt::TokenIds(tokens) = &request.prompt else {
            anyhow::bail!(
                "single-window audio requires pretokenized text and its original audio delimiters"
            );
        };
        let [open, placeholder, close] = self.tokens;
        ensure!(
            insertion > 0
                && insertion < tokens.len()
                && tokens[insertion - 1] == open
                && tokens[insertion] == close
                && tokens.iter().enumerate().all(|(i, &id)| {
                    (id as usize) < self.input_vocab
                        && tokenizer.token_id_inventory().contains(id)
                        && id != placeholder
                        && (id != open || i + 1 == insertion)
                        && (id != close || i == insertion)
                }),
            "single-window audio insertion {insertion} requires exactly the decoder's opener {open} and closer {close}, without placeholder {placeholder} or unknown token IDs"
        );
        ensure!(
            !encoded.is_empty() && encoded.len() <= MAX_ENCODED_MEDIA_BYTES,
            "single-window audio needs 1..={MAX_ENCODED_MEDIA_BYTES} encoded bytes, got {}; shorten the recording",
            encoded.len()
        );
        let results = self
            .program
            .run(&[encoded], self.decode_limits.within_host(host_headroom)?)
            .context("decode and preprocess the bounded original single-window audio input")?;
        let [mel, samples, length, mask] = results.as_slice() else {
            anyhow::bail!(
                "single-window audio preprocessing must return mel, sample count, valid length and mask"
            );
        };
        let (
            AudioTensorData::Fp32(values),
            AudioTensorData::Int64(samples),
            AudioTensorData::Int64(length),
            AudioTensorData::Int64(mask_values),
        ) = (&mel.data, &samples.data, &length.data, &mask.data)
        else {
            anyhow::bail!("single-window audio preprocessing returned incompatible dtypes");
        };
        let ([samples], [length]) = (samples.as_slice(), length.as_slice()) else {
            anyhow::bail!(
                "single-window audio preprocessing needs exactly one sample and frame length"
            );
        };
        let input = self.recipe.bind_input(
            &mel.shape,
            values,
            *samples,
            *length,
            &mask.shape,
            mask_values,
        )?;
        let rows = tokens
            .len()
            .checked_add(input.projected_frames())
            .context("single-window audio prompt exceeds addressable physical rows")?;
        let context = request
            .options
            .effective_context_limit(None, Some(self.context.get()))
            .context("single-window audio decoder has no physical context limit")?;
        let remaining = context.checked_sub(rows).filter(|&n| n > 0).ok_or(
            crate::ContextLimitError::ExceededPrompt {
                maximum: context,
                prompt_tokens: rows,
            },
        )?;
        request.options.max_context = Some(context);
        request.options.max_new_tokens = request.options.max_new_tokens.min(remaining);
        let requested = windowed_kv_peak(
            rows,
            request.options.max_new_tokens,
            self.kv_bytes_per_row,
            retained_host_bytes,
        )?;
        ensure!(
            requested <= self.peak_kv_bytes.get() as u64,
            "single-window audio needs {requested} bytes including {retained_host_bytes} retained rollback bytes, above its {}-byte Host KV limit; shorten the prompt or output",
            self.peak_kv_bytes
        );
        Ok((
            rows,
            AudioTurn {
                worker: self,
                input,
                insertion,
            },
        ))
    }
}

impl AudioTurn<'_> {
    pub(crate) fn project(&self, cpu: &Arc<CpuExecutionProvider>) -> anyhow::Result<Tensor> {
        let built = self.input.build_projector()?;
        let features = Tensor::from_f32(&self.input.shape(), self.input.values())?;
        let mut session = cpu_session(
            built.model.artifact.graph,
            self.worker.weights.clone(),
            cpu,
            self.worker.load_limits,
        )
        .context("load the originally keyed single-window CPU audio projector")?;
        let outputs = session
            .run(&[("input_features", &features)])
            .context("execute the single-window CPU audio projector")?;
        let [output] = <[Tensor; 1]>::try_from(outputs).map_err(|outputs: Vec<Tensor>| {
            anyhow::anyhow!(
                "single-window audio projector must return exactly one tensor, got {}; use the matching audio graph",
                outputs.len()
            )
        })?;
        Ok(output)
    }

    pub(crate) fn bind(
        &self,
        output: Tensor,
        request: &mut crate::PipelineGenerateRequest,
    ) -> anyhow::Result<()> {
        let expected = [
            self.input.projected_frames(),
            self.worker.recipe.output_width(),
        ];
        ensure!(
            output.dtype == nxrt_ir::DataType::Float32 && output.shape == expected,
            "single-window audio projector returned {:?} {:?}; admitted Float32 output is {expected:?}; use the matching audio graph",
            output.dtype,
            output.shape
        );
        let values = output.try_as_slice_f32().context(
            "single-window CPU audio projector must return a readable Host Float32 tensor",
        )?;
        ensure!(
            values.iter().all(|value| value.is_finite()),
            "single-window audio projector returned nonfinite features; use a valid recording and matching projector"
        );
        let crate::GeneratePrompt::TokenIds(tokens) = &request.request.prompt else {
            anyhow::bail!("admitted audio turn lost its pretokenized prompt");
        };
        let context = request
            .request
            .options
            .max_context
            .and_then(NonZeroUsize::new)
            .context("admitted audio turn lost its physical context limit")?;
        let observed =
            NonZeroUsize::new(output.shape[0]).context("audio projector returned no rows")?;
        let spans = [
            MropeSpan::Text(
                NonZeroUsize::new(self.insertion).context("missing text before audio")?,
            ),
            MropeSpan::ProjectedAudio(observed),
            MropeSpan::Text(
                NonZeroUsize::new(tokens.len() - self.insertion)
                    .context("missing text after audio")?,
            ),
        ];
        let positions = MropeCursor::default().append(&spans, context)?;
        positions.admit_prefill(
            tokens.len(),
            observed.get(),
            request.request.options.max_new_tokens,
            context,
        )?;
        let features =
            crate::pipeline::native_tensor_to_value("windowed_audio", "audio_features", output)?;
        request.inputs.extend([
            ("audio.features".into(), features),
            (
                "audio.insert_at".into(),
                Value::from_slice_i64(&[i64::try_from(self.insertion)?], &[1])?,
            ),
            (
                "audio.positions".into(),
                Value::from_slice_i64(
                    positions.ids(),
                    &[3, 1, i64::try_from(positions.shape()[2])?],
                )?,
            ),
            (
                "audio.initial_rotary".into(),
                Value::from_slice_i64(&[positions.continuation().next_rotary_position()], &[1])?,
            ),
        ]);
        Ok(())
    }
}

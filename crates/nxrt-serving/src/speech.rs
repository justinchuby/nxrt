use std::{fs, path::Path, sync::Arc};

use anyhow::{Context, bail};
use nxrt_engine::application::text::PromptProcessor;

pub const TEXT_ASSEMBLY_ABI: &str = "onnx-genai.text-assembly";

/// A resolved speech capability: the single text-assembly prompt processor
/// bound to the single workflow audio output that serving will encode.
///
/// The pair is resolved once at load time; buffered-only outputs cannot be
/// silently promoted to a raw streaming contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechOutputDelivery {
    Buffered,
    RawStreaming,
    BufferedAndStreaming,
}

#[derive(Debug, Clone)]
pub struct SpeechCapability {
    pub processor: Arc<PromptProcessor>,
    /// Name of the workflow output that serving encodes for this model.
    pub audio_output: String,
    pub delivery: SpeechOutputDelivery,
}

pub fn load_speech_prompt_processor(
    model_dir: &Path,
    workflow: &nxrt_metadata::WorkflowSpec,
) -> anyhow::Result<Option<Arc<PromptProcessor>>> {
    let adapters = workflow
        .components
        .iter()
        .filter(|(_, component)| {
            component
                .contract
                .as_ref()
                .is_some_and(|contract| contract.id == TEXT_ASSEMBLY_ABI)
        })
        .collect::<Vec<_>>();
    let component = match adapters.as_slice() {
        [] => return Ok(None),
        [(_, component)] => *component,
        many => {
            let names = many
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            bail!(
                "workflow declares {} components implementing the {TEXT_ASSEMBLY_ABI} contract ({names}); exactly one is required for speech synthesis",
                many.len()
            );
        }
    };
    let nxrt_metadata::ComponentImplementation::Adapter {
        artifact: Some(artifact),
        ..
    } = &component.implementation
    else {
        bail!("text-assembly adapter must declare an artifact");
    };
    let path = model_dir.join(artifact);
    let bytes = fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
    let processor = PromptProcessor::parse(&bytes)
        .with_context(|| format!("failed to parse {}", path.display()))?;
    Ok(Some(Arc::new(processor)))
}

mod sampling;
use crate::{prompt::InputError, registry::ModelHandle, types::AudioSpeechRequest};
use nxrt_engine::{GenerateOptions, GeneratePrompt, GenerateRequest};
pub use sampling::SpeechSampling;

pub fn validate_delivery(
    request: &AudioSpeechRequest,
    format: nxrt_engine::AudioOutputFormat,
) -> Result<(), InputError> {
    if request.stream && matches!(format, nxrt_engine::AudioOutputFormat::Wav) {
        return Err(InputError::invalid_request(
            "stream=true requires raw pcm (or Native pcm16); WAV streaming is not supported",
        ));
    }
    Ok(())
}
/// Resolve the workflow output and prepare guidance rows for the admitted speech model.
fn prepare_speech(
    handle: &ModelHandle,
    request: &AudioSpeechRequest,
    format: nxrt_engine::AudioOutputFormat,
    sampling: SpeechSampling,
) -> Result<(GenerateRequest, String), InputError> {
    validate_delivery(request, format)?;
    let capability = handle.speech.as_ref().ok_or_else(|| {
        InputError::invalid_request(format!(
            "model '{}' does not declare both a text-assembly adapter and compatible buffered PCM16 WAV output or raw streaming PCM output",
            handle.id
        ))
    })?;
    if request.stream && capability.delivery == crate::speech::SpeechOutputDelivery::Buffered {
        return Err(InputError::invalid_request(format!(
            "model '{}' output '{}' is buffered-only; stream=true requires a declared raw streaming PCM output",
            handle.id, capability.audio_output
        )));
    }
    if capability.delivery == crate::speech::SpeechOutputDelivery::RawStreaming
        && matches!(format, nxrt_engine::AudioOutputFormat::Wav)
    {
        return Err(InputError::invalid_request(format!(
            "model '{}' output '{}' declares raw PCM only; choose pcm (or Native pcm16), not wav",
            handle.id, capability.audio_output
        )));
    }
    let processor = &capability.processor;
    let prompt = if request.raw_prompt {
        if !request.instructions.is_empty() {
            return Err(InputError::invalid_request(
                "raw_prompt=true bypasses text assembly; omit instructions or supply the complete assembled prompt as input",
            ));
        }
        request.input.clone()
    } else {
        processor
            .assemble(&request.input, &request.instructions)
            .map_err(|error| {
                InputError::invalid_request(format!("invalid speech input: {error:#}"))
            })?
    };
    let token_ids = handle.tokenizer.encode(&prompt).map_err(|error| {
        InputError::invalid_request(format!("failed to tokenize speech input: {error}"))
    })?;
    if token_ids.len() > processor.max_input_tokens {
        return Err(InputError::invalid_request(format!(
            "speech prompt contains {} tokens, exceeding the declared maximum of {}",
            token_ids.len(),
            processor.max_input_tokens
        )));
    }
    let token_rows = processor.token_rows(token_ids).map_err(|error| {
        InputError::invalid_request(format!("invalid speech guidance rows: {error:#}"))
    })?;
    let output_units = processor
        .output_units(request.max_output_units)
        .map_err(|e| InputError::invalid_request(e.to_string()))?;
    let prompt = if request.stream {
        let [row]: [Vec<u32>; 1] = token_rows.try_into().map_err(|rows: Vec<Vec<u32>>| {
            InputError::invalid_request(format!(
                "stream=true speech requires exactly one guidance row, got {}; use stream=false for multi-row guidance",
                rows.len()
            ))
        })?;
        GeneratePrompt::TokenIds(row)
    } else {
        GeneratePrompt::TokenRows(token_rows)
    };
    let mut generation = GenerateRequest {
        prompt,
        options: GenerateOptions {
            max_new_tokens: output_units.saturating_add(processor.state_advance_units),
            max_context: handle.model_max_context,
            ..GenerateOptions::default()
        },
    };
    sampling.apply(&mut generation.options);
    Ok((generation, capability.audio_output.clone()))
}

/// Delivery mode selected from the request and the loaded speech capability.
#[allow(
    clippy::large_enum_variant,
    reason = "one response per request, moved directly to the transport without an extra allocation"
)]
pub enum Speech {
    Buffered(nxrt_engine::EncodedAudio),
    Stream(crate::driver::DriverSpeechStream),
    /// Windows of a single committed response, each carrying its Host admission.
    Windows(
        nxrt_engine::pipeline::AudioStreamFormat,
        Vec<nxrt_engine::pipeline::PcmWindow>,
    ),
}

/// Submit prepared guidance to the model owner. For a stream, await admission
/// and the first committed PCM batch before publishing success to a client.
pub async fn synthesize(
    resident: &crate::registry::LoadedModel,
    request: AudioSpeechRequest,
    format: nxrt_engine::AudioOutputFormat,
    sampling: SpeechSampling,
) -> Result<Speech, crate::media_input::TaskError> {
    let handle = match resident {
        crate::registry::LoadedModel::Engine(handle) => handle,
        crate::registry::LoadedModel::Program(handle) => {
            return handle.driver.render(request, format, sampling).await;
        }
    };
    let (generation, audio_output) = prepare_speech(handle, &request, format, sampling)?;
    if request.stream {
        return handle
            .engine
            .stream_speech(generation, audio_output, format)
            .await
            .map(Speech::Stream)
            .map_err(crate::media_input::TaskError::submit);
    }
    handle
        .engine
        .synthesize_speech(generation, audio_output, format)
        .await
        .map(Speech::Buffered)
        .map_err(crate::media_input::TaskError::submit)
}

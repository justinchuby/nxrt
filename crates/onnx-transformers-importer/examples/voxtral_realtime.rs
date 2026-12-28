use anyhow::{Context, Result, ensure};
use half::bf16;
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_metadata::{DecoderStateGroup, ShapeRecurrence};
use nxrt_model_io::tokenizer::TekkenDecoder;
use nxrt_preprocess::audio::{
    AnalysisFrameCount, AnalysisWindow, AudioDecodeLimits, CenterPadding, LogMelConfig,
    LogMelExtractor, MelLogarithm, SpectrumProjection, WindowFunction, WindowSampling,
    decode_audio,
};
use nxrt_session::{InferenceSession, Tensor, cpu_allocator};
use onnx_transformers_importer::{
    ImportOptions, import_voxtral_realtime_audio_checkpoint, import_voxtral_realtime_input_profile,
    import_voxtral_realtime_text_checkpoint,
};
use std::{
    fs::File,
    io::{self, Read, Write},
    num::NonZeroUsize,
    path::Path,
    sync::Arc,
};

#[path = "support/voxtral_pcm.rs"]
mod voxtral_pcm;

#[derive(Debug)]
struct MappingLimit;

impl nxrt_memory_api::source_mapping::ExternalMappingAdmission for MappingLimit {
    fn reserve(
        &self,
        path: &Path,
        bytes: u64,
    ) -> std::result::Result<
        Box<dyn nxrt_memory_api::source_mapping::ExternalMappingLease>,
        Box<dyn std::error::Error + Send + Sync>,
    > {
        if bytes > 10 * 1024 * 1024 * 1024 {
            return Err(format!(
                "{} exceeds the 10 GiB per-file mapping limit; use a smaller shard",
                path.display()
            )
            .into());
        }
        Ok(Box::new(()))
    }
}

struct Stage {
    session: InferenceSession,
    feedback: Vec<(String, usize, Tensor)>,
}

impl Stage {
    fn new(
        graph: Graph,
        groups: Vec<DecoderStateGroup>,
        weights: Arc<WeightStore>,
    ) -> Result<Self> {
        let mut feedback = Vec::new();
        for port in groups.into_iter().flat_map(|group| group.ports) {
            let input = graph
                .inputs()
                .iter()
                .map(|&id| graph.value(id))
                .find(|v| v.name.as_deref() == Some(&port.input))
                .with_context(|| format!("missing feedback input {}", port.input))?;
            let output = graph
                .outputs()
                .iter()
                .position(|&id| graph.value(id).name.as_deref() == Some(&port.output))
                .with_context(|| format!("missing feedback output {}", port.output))?;
            let axis = match port.recurrence {
                ShapeRecurrence::Growing { axis, .. } | ShapeRecurrence::Bounded { axis, .. } => {
                    Some(axis)
                }
                ShapeRecurrence::Invariant => None,
            };
            let shape = input
                .tensor_shape()
                .context("feedback input needs a ranked shape")?
                .iter()
                .enumerate()
                .map(|(i, dim)| {
                    dim.as_static()
                        .or_else(|| (axis == Some(i)).then_some(0))
                        .with_context(|| {
                            format!("cannot seed {} axis {i} for a single stream", port.input)
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            let dtype = input
                .tensor_dtype()
                .context("feedback input needs a tensor type")?;
            feedback.push((port.input, output, Tensor::zeros(dtype, shape)?));
        }
        let session = InferenceSession::builder()
            .model_graph(graph, weights)
            .execution_provider(cpu_allocator())
            .build()?;
        Ok(Self { session, feedback })
    }

    fn run(&mut self, input: &[(&str, &Tensor)]) -> Result<Tensor> {
        let mut bindings = input.to_vec();
        bindings.extend(
            self.feedback
                .iter()
                .map(|(name, _, tensor)| (name.as_str(), tensor)),
        );
        let outputs = self.session.run(&bindings)?;
        for (_, output, tensor) in &mut self.feedback {
            *tensor = outputs[*output].clone();
        }
        Ok(outputs
            .into_iter()
            .next()
            .context("graph returned no primary output")?)
    }
}

fn stream_token(output: &mut impl Write, token: i64) -> Result<()> {
    writeln!(output, "{token}").context("write Voxtral token to stdout")?;
    output.flush().context("flush Voxtral token to stdout")
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let (checkpoint, clip, text, stream) = match args.as_slice() {
        [checkpoint, clip] => (checkpoint, clip, false, false),
        [checkpoint, clip, flag] if flag == "--text" => (checkpoint, clip, true, false),
        [checkpoint, clip, flag] if flag == "--stream-tokens" => (checkpoint, clip, false, true),
        _ => anyhow::bail!(
            "usage: voxtral_realtime CHECKPOINT_DIRECTORY (AUDIO_FILE|-) [--text|--stream-tokens]; '-' reads mono PCM16LE at the checkpoint rate"
        ),
    };
    let root = Path::new(checkpoint);
    let profile = import_voxtral_realtime_input_profile(root)?;
    let tokenizer = if text {
        let path = root.join("tekken.json");
        let mut bytes = Vec::new();
        let limit = 32 * 1024 * 1024;
        File::open(&path)
            .with_context(|| format!("open {}; supply the original Tekken asset", path.display()))?
            .take(limit + 1)
            .read_to_end(&mut bytes)
            .with_context(|| format!("read {}; check checkpoint access", path.display()))?;
        ensure!(
            bytes.len() as u64 <= limit,
            "Tekken asset exceeds 32 MiB; supply the original v7 tokenizer"
        );
        Some(TekkenDecoder::from_json_bytes(&bytes)?)
    } else {
        None
    };
    let source: Box<dyn Iterator<Item = Result<f32>>> = if clip == "-" {
        Box::new(voxtral_pcm::pcm16(io::stdin().lock()))
    } else {
        let mut bytes = Vec::new();
        let limit = 8 * 1024 * 1024;
        File::open(clip)
            .with_context(|| format!("open audio file {clip:?}"))?
            .take(limit + 1)
            .read_to_end(&mut bytes)
            .with_context(|| format!("read audio file {clip:?}"))?;
        ensure!(
            bytes.len() as u64 <= limit,
            "audio file exceeds 8 MiB; split it into shorter clips"
        );
        let audio = decode_audio(
            &bytes,
            AudioDecodeLimits {
                max_decoded_bytes: NonZeroUsize::new(4 * 1024 * 1024).unwrap(),
                ..AudioDecodeLimits::APPLICATION_POLICY
            },
        )?;
        ensure!(
            audio.sample_rate == profile.sample_rate,
            "audio is {} Hz; resample to {} Hz before running this example",
            audio.sample_rate,
            profile.sample_rate
        );
        ensure!(!audio.samples.is_empty(), "audio has no samples");
        ensure!(
            audio.samples.len() <= profile.sample_rate as usize * 30,
            "audio exceeds 30 seconds; split the clip"
        );
        Box::new(audio.samples.into_iter().map(Ok))
    };
    let mut windows = voxtral_pcm::Windows::new(&profile, source)?;
    let padding = &profile.padding;
    let prefix = windows.prefill_frames() / profile.mel_frames_per_token;
    let mut tokens = vec![padding.streaming_pad_id; prefix];
    tokens[0] = padding.bos_id;
    let delay = Tensor::from_i64(&[], &[i64::try_from(padding.delay_tokens)?])?;
    let cfg = LogMelConfig {
        projection: SpectrumProjection::Power,
        logarithm: MelLogarithm::default(),
        center_padding: CenterPadding::Reflect,
        frame_count: AnalysisFrameCount::HopFloor,
        window: AnalysisWindow {
            function: WindowFunction::Hann,
            sampling: WindowSampling::Periodic,
        },
        n_mels: profile.mel_bins,
        sample_rate: profile.sample_rate,
        n_fft: profile.fft_length,
        hop_length: profile.hop_length,
        win_length: profile.fft_length,
    };
    let centered = LogMelExtractor::from_config(cfg)?;
    let uncentered = LogMelExtractor::from_config(LogMelConfig {
        center_padding: CenterPadding::None,
        frame_count: AnalysisFrameCount::CompleteWindows,
        ..cfg
    })?;
    let admission = Arc::new(MappingLimit);
    let options = ImportOptions::default();
    let (artifact, weights) =
        import_voxtral_realtime_audio_checkpoint(root, admission.clone(), options)?;
    let (graph, groups) = artifact.into_parts();
    let mut encoder = Stage::new(graph, groups, weights)?;
    let (artifact, weights) = import_voxtral_realtime_text_checkpoint(root, admission, options)?;
    let (graph, groups) = artifact.into_parts();
    let mut decoder = Stage::new(graph, groups, weights)?;
    let mut position = 0usize;
    let mut generated = Vec::new();
    while let Some((first, pcm)) = windows.next()? {
        let extractor = if first { &centered } else { &uncentered };
        let mel = match profile.log_reference {
            Some(reference) => {
                extractor.extract_with_log_reference(&pcm, profile.sample_rate, reference)?
            }
            None => extractor.extract(&pcm, profile.sample_rate)?,
        };
        let frames = profile.mel_frames_per_token;
        ensure!(
            mel.n_frames == tokens.len() * frames,
            "Voxtral audio and text rows disagree at position {position}"
        );
        let bytes = mel
            .data
            .iter()
            .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
            .collect::<Vec<_>>();
        let input = Tensor::from_raw(
            DataType::BFloat16,
            vec![1, profile.mel_bins, tokens.len(), frames],
            &bytes,
        )?;
        let offset = Tensor::from_i64(&[], &[i64::try_from(position * (frames / 2))?])?;
        let projected = encoder.run(&[("input_features", &input), ("position_offset", &offset)])?;
        let positions = (position..position + tokens.len())
            .map(i64::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let positions = Tensor::from_i64(&[1, tokens.len()], &positions)?;
        let ids = Tensor::from_i64(&[1, tokens.len()], &tokens)?;
        let logits = decoder.run(&[
            ("input_ids", &ids),
            ("position_ids", &positions),
            ("num_delay_tokens", &delay),
            ("audio_embeds", &projected),
        ])?;
        position += tokens.len();
        let [1, _, vocab] = *logits.shape.as_slice() else {
            anyhow::bail!("expected one Voxtral logit batch, got {:?}", logits.shape);
        };
        ensure!(
            vocab > 0 && logits.dtype == DataType::BFloat16,
            "example requires BF16 Voxtral logits"
        );
        let row = logits
            .as_bytes()
            .rchunks_exact(vocab * 2)
            .next()
            .context("missing Voxtral logits")?;
        let mut best = (0, f32::NEG_INFINITY);
        for (id, bytes) in row.chunks_exact(2).enumerate() {
            let score = bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
            ensure!(
                score.is_finite(),
                "nonfinite logit for token {id} at position {position}"
            );
            if score > best.1 {
                best = (id, score);
            }
        }
        let token = i64::try_from(best.0)?;
        if stream {
            stream_token(&mut io::stdout().lock(), token)?;
        } else {
            generated.push(token);
        }
        tokens.clear();
        tokens.push(token);
    }
    if let Some(tokenizer) = tokenizer {
        println!("{}", tokenizer.decode(&generated)?);
    } else if !stream {
        println!("{}", serde_json::to_string(&generated)?);
    }
    Ok(())
}

#[cfg(test)]
mod output_tests {
    use super::*;

    #[test]
    fn streamed_token_records_are_flushed_individually() {
        #[derive(Default)]
        struct RecordingWriter {
            bytes: Vec<u8>,
            boundaries: Vec<usize>,
        }
        impl Write for RecordingWriter {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.bytes.extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                self.boundaries.push(self.bytes.len());
                Ok(())
            }
        }
        let mut output = RecordingWriter::default();
        stream_token(&mut output, 32).unwrap();
        stream_token(&mut output, 1531).unwrap();
        assert_eq!(output.bytes, b"32\n1531\n");
        assert_eq!(output.boundaries, [3, 8]);
    }
}
fn main() -> Result<()> {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(run)?
        .join()
        .map_err(|_| anyhow::anyhow!("Voxtral Realtime worker panicked"))?
}

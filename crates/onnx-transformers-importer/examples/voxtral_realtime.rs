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
use std::{fs::File, io::Read, num::NonZeroUsize, path::Path, sync::Arc};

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

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let (checkpoint, clip, text) = match args.as_slice() {
        [checkpoint, clip] => (checkpoint, clip, false),
        [checkpoint, clip, flag] if flag == "--text" => (checkpoint, clip, true),
        _ => anyhow::bail!("usage: voxtral_realtime CHECKPOINT_DIRECTORY AUDIO_FILE [--text]"),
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
    let mut bytes = Vec::new();
    let limit = 8 * 1024 * 1024;
    File::open(clip)
        .with_context(|| format!("open audio file {clip:?}"))?
        .take(limit + 1)
        .read_to_end(&mut bytes)?;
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
    let samples = NonZeroUsize::new(audio.samples.len()).context("audio has no samples")?;
    ensure!(
        samples.get() <= profile.sample_rate as usize * 30,
        "audio exceeds 30 seconds; split the clip"
    );
    let plan = profile.streaming_plan()?;
    let end = profile.streaming_end(samples)?;
    let padded_samples = samples
        .get()
        .checked_add(end.right_samples)
        .context("Voxtral padded audio length overflows")?;
    ensure!(
        padded_samples
            .checked_add(plan.left_samples)
            .is_some_and(|total| total <= 1_048_576)
            && profile.mel_bins <= 256
            && profile.fft_length <= 2048,
        "Voxtral processor exceeds the example's PCM or feature geometry limits; use the original checkpoint processor"
    );
    let padding = profile.padding;
    let prefix = plan.first_mel_frames / profile.mel_frames_per_token;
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
    let mut source = audio.samples;
    source.resize(padded_samples, 0.);
    let mut first = vec![0.; plan.left_samples];
    first.extend_from_slice(&source[..plan.first_samples]);
    let mut position = 0usize;
    let mut generated = Vec::new();
    for step in 0..=end.continuation_count {
        let (extractor, pcm) = if step == 0 {
            (&centered, first.as_slice())
        } else {
            let range = plan.continuation_range(step - 1)?;
            (
                &uncentered,
                &source[range.start..range.end - profile.hop_length],
            )
        };
        let mel = match profile.log_reference {
            Some(reference) => {
                extractor.extract_with_log_reference(pcm, profile.sample_rate, reference)?
            }
            None => extractor.extract(pcm, profile.sample_rate)?,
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
        generated.push(token);
        tokens.clear();
        tokens.push(token);
    }
    if let Some(tokenizer) = tokenizer {
        println!("{}", tokenizer.decode(&generated)?);
    } else {
        println!("{}", serde_json::to_string(&generated)?);
    }
    Ok(())
}

fn main() -> Result<()> {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(run)?
        .join()
        .map_err(|_| anyhow::anyhow!("Voxtral Realtime worker panicked"))?
}

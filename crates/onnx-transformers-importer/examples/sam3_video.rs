//! Forward-only SAM3 Video over an ordered list of encoded images.
use anyhow::{Context, Result, anyhow, ensure};
use nxrt_engine::pipeline::frame_bank::{
    ExternalMaskFrameInitializer, FrameBankRuntime, FrameBankSlots, FrameDetector, FrameHistory,
    FrameHistoryKind, FrameMaskProjector, FrameMemoryEncoder, FramePromptEncoder, FramePropagation,
    FrameUpdatePlan, FrameUpdateRuntime, PreprocessedTrackingFrameRequest, PropagatedFrameUpdate,
    PyramidFrameDetector, TrackingFrameRuntime, TrackingFrameVision,
};
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_model_io::Tokenizer;
use nxrt_preprocess::{
    image::{ImagePreprocessor, ImageTensorBundle},
    video_input::{FfmpegVideoDecoder, SampledVideo, VideoDecodeLimits},
};
use nxrt_session::{
    ExecutionProviderOrder, InferenceSession, Tensor, cpu_allocator,
    state::{BundleOwner, InvocationSession},
};
use onnx_transformers_importer::{
    ImportOptions, ImportedSam3TrackerVideoComponents, ImportedSam3VideoParent,
    Sam3TrackerSparsePrompts, Sam3TrackerStoredFrame, Sam3VideoFrameObservation,
    Sam3VideoFrameState, Sam3VideoPromptDetections, Sam3VideoTrackPrediction,
    finish_sam3_video_results, import_sam3_video_parent,
};
use std::{
    fs::File,
    io::Read,
    num::{NonZeroU32, NonZeroUsize},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

#[derive(Debug)]
struct MappingBudget {
    remaining: Arc<AtomicU64>,
}

#[derive(Debug)]
struct MappingGrant(Arc<AtomicU64>, u64);

impl Drop for MappingGrant {
    fn drop(&mut self) {
        self.0.fetch_add(self.1, Ordering::Relaxed);
    }
}

impl ExternalMappingAdmission for MappingBudget {
    fn reserve(
        &self,
        path: &Path,
        bytes: u64,
    ) -> std::result::Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>>
    {
        self.remaining
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| left.checked_sub(bytes))
            .map_err(|left| anyhow!(
                "mapping {} needs {bytes} bytes with {left} remaining; raise the mapping budget",
                path.display()
            ))?;
        Ok(Box::new(MappingGrant(self.remaining.clone(), bytes)))
    }
}

#[derive(Clone)]
struct History {
    policy: Sam3VideoFrameState,
    slots: FrameBankSlots,
}

impl History {
    fn placements(
        &self,
        object: usize,
    ) -> Result<(Vec<Sam3TrackerStoredFrame>, Vec<Sam3TrackerStoredFrame>)> {
        let mut conditioning = Vec::new();
        let mut tracked = Vec::new();
        for entry in self.slots.object_history(object) {
            let frame = Sam3TrackerStoredFrame {
                frame: entry.frame,
                slot: i64::try_from(entry.slot)?,
            };
            match entry.kind {
                FrameHistoryKind::Conditioning => conditioning.push(frame),
                FrameHistoryKind::Tracked => tracked.push(frame),
            }
        }
        Ok((conditioning, tracked))
    }
}

fn main() -> Result<()> {
    // Debug graph assembly moves several prepared sessions between stack frames.
    std::thread::Builder::new()
        .name("sam3-video".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(run)
        .context("start the SAM3 Video worker")?
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

fn encode_prompt(checkpoint: &Path, text: &str) -> Result<(Vec<i64>, Vec<bool>)> {
    ensure!(!text.trim().is_empty(), "SAM3 Video text prompt is empty");
    const MAX_TOKENIZER_BYTES: u64 = 64 * 1024 * 1024;
    let path = checkpoint.join("tokenizer.json");
    let mut bytes = Vec::new();
    File::open(&path)
        .with_context(|| {
            format!(
                "open {}; supply the checkpoint tokenizer.json or pass token IDs",
                path.display()
            )
        })?
        .take(MAX_TOKENIZER_BYTES + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("read SAM3 Video tokenizer at {}", path.display()))?;
    ensure!(
        bytes.len() as u64 <= MAX_TOKENIZER_BYTES,
        "SAM3 Video tokenizer exceeds {MAX_TOKENIZER_BYTES} bytes; provide the original tokenizer.json or pass token IDs"
    );
    let tokenizer = Tokenizer::from_json_bytes(&bytes, &path.display().to_string())?;
    let encoding = tokenizer.inner().encode(text, true).map_err(|error| {
        anyhow!(
            "encode the SAM3 Video prompt with {}: {error}",
            path.display()
        )
    })?;
    let tokens = encoding
        .get_ids()
        .iter()
        .copied()
        .map(i64::from)
        .collect::<Vec<_>>();
    let mask = encoding.attention_mask();
    ensure!(
        tokens.len() == mask.len()
            && mask.contains(&1)
            && mask.iter().all(|&value| matches!(value, 0 | 1)),
        "SAM3 Video tokenizer must emit one binary attention flag per token with at least one kept token"
    );
    Ok((tokens, mask.into_iter().map(|value| value != 0).collect()))
}

fn read_bounded(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)
        .with_context(|| format!("open input {}", path.display()))?
        .take(u64::try_from(max_bytes)?.saturating_add(1))
        .read_to_end(&mut bytes)
        .with_context(|| format!("read input {}", path.display()))?;
    ensure!(
        bytes.len() <= max_bytes,
        "input {} exceeds {max_bytes} encoded bytes; use a smaller file",
        path.display()
    );
    Ok(bytes)
}

fn run() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let checkpoint = args.next().context(
        "usage: sam3_video CHECKPOINT MAPPING_BYTES BANK_SLOTS SEED_BYTES OUTPUT_PIXELS (TOKEN_IDS | --text PROMPT) (FRAME... | --video FFMPEG_BIN SAMPLE_COUNT CLIP)",
    )?;
    let mut next = |name: &str| -> Result<String> {
        args.next()
            .with_context(|| format!("missing {name}"))?
            .into_string()
            .map_err(|_| anyhow!("{name} must be valid UTF-8"))
    };
    let mapping_bytes = next("MAPPING_BYTES")?
        .parse::<u64>()
        .context("MAPPING_BYTES must be an integer")?;
    let capacity = next("BANK_SLOTS")?
        .parse::<NonZeroUsize>()
        .context("BANK_SLOTS must be positive")?;
    let seed_bytes = next("SEED_BYTES")?
        .parse::<NonZeroUsize>()
        .context("SEED_BYTES must be positive")?;
    let output_pixels = next("OUTPUT_PIXELS")?
        .parse::<NonZeroUsize>()
        .context("OUTPUT_PIXELS must be positive")?;
    let prompt_arg = next("TOKEN_IDS or --text")?;
    let (tokens, keep) = if prompt_arg == "--text" {
        encode_prompt(Path::new(&checkpoint), &next("PROMPT")?)?
    } else {
        let tokens = prompt_arg
            .split(',')
            .map(str::parse::<i64>)
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("TOKEN_IDS must be comma-separated Int64 IDs or use --text PROMPT")?;
        let keep = vec![true; tokens.len()];
        (tokens, keep)
    };
    let mut frames = args.peekable();
    let clip = if frames.peek().is_some_and(|arg| arg == "--video") {
        frames.next();
        let directory = frames
            .next()
            .context("--video needs an FFmpeg bin directory")?;
        let count = frames
            .next()
            .context("--video needs a fixed sample count")?;
        let count = count
            .to_str()
            .context("SAMPLE_COUNT must be UTF-8")?
            .parse::<NonZeroU32>()
            .context("SAMPLE_COUNT must be a positive integer")?;
        let path = frames
            .next()
            .context("--video needs one encoded clip path")?;
        ensure!(frames.next().is_none(), "--video accepts only one clip");
        Some((directory, count, path))
    } else {
        ensure!(
            frames.peek().is_some(),
            "supply at least one encoded frame after the prompt"
        );
        None
    };

    let options = ImportOptions::default();
    let ImportedSam3VideoParent {
        frame_program,
        prompt,
        detector_vision,
        detector_head,
        detection_filter,
        tracker,
        external_mask,
        planner,
    } = import_sam3_video_parent(
        Path::new(&checkpoint),
        Arc::new(MappingBudget {
            remaining: Arc::new(AtomicU64::new(mapping_bytes)),
        }),
        capacity,
        Sam3TrackerSparsePrompts::Points,
        false,
        options,
    )?;
    let [channels, height, width] = detector_vision.image_shape;
    let shape = [1, channels, height, width].map(i64::try_from);
    let [n, c, h, w] = shape;
    let preprocessor =
        ImagePreprocessor::from_input_and_program(&[n?, c?, h?, w?], &frame_program)?;
    let session = |graph, weights| {
        InferenceSession::builder()
            .model_graph(graph, weights)
            .execution_provider(cpu_allocator())
            .build()
            .context("build SAM3 video inference session")
    };
    ensure!(
        tokens.len() <= prompt.max_sequence_length
            && tokens
                .iter()
                .all(|&id| { usize::try_from(id).is_ok_and(|id| id < prompt.vocab_size) }),
        "prompt tokens exceed the checkpoint's context or vocabulary; shorten the prompt or use this detector's tokenizer"
    );
    let prompt = FramePromptEncoder::new(session(prompt.graph, prompt.weights)?, "pooler_output")?
        .encode(0, &tokens, &keep)?;
    let detector = PyramidFrameDetector::new(
        session(detector_vision.graph, detector_vision.weights)?,
        FrameDetector::new(session(detector_head.graph, detector_head.weights)?)?,
        detector_head.skip_levels,
    )?;
    let ImportedSam3TrackerVideoComponents {
        vision,
        propagation_masks,
        readout,
        predicted_memory,
        attention,
        attention_without_pointers,
        pointer_packing,
        reader,
        writer,
        selector,
        ..
    } = tracker;
    let memory = FrameMemoryEncoder::new(session(
        predicted_memory.graph.clone(),
        predicted_memory.weights.clone(),
    )?)?;
    let initialize = ExternalMaskFrameInitializer::new(
        session(external_mask.graph, external_mask.weights)?,
        session(predicted_memory.graph, predicted_memory.weights)?,
    )?;
    let propagation = FramePropagation::new(
        session(pointer_packing.graph, pointer_packing.weights)?,
        session(attention.graph, attention.weights)?,
        session(
            attention_without_pointers.graph,
            attention_without_pointers.weights,
        )?,
        session(propagation_masks.graph, propagation_masks.weights)?,
        session(readout.graph, readout.weights)?,
    )?;
    let mut runtime = TrackingFrameRuntime::new(
        TrackingFrameVision::new(session(vision.graph, vision.weights)?, detector)?,
        FrameUpdateRuntime::new(propagation, memory, initialize),
    );
    let owner = BundleOwner::new();
    let native = |graph, weights| {
        InvocationSession::new(
            graph,
            weights,
            ExecutionProviderOrder::new(cpu_allocator()),
            &[("prior_frames", owner.clone())],
        )
        .context("build SAM3 frame bank session")
    };
    let mut bank = FrameBankRuntime::new_zeroed(
        native(reader.graph, reader.weights)?,
        native(writer.graph, writer.weights)?,
        NonZeroUsize::MIN,
        seed_bytes,
        History {
            policy: Sam3VideoFrameState::default(),
            slots: FrameBankSlots::new(capacity),
        },
    )?;
    let mut projector = FrameMaskProjector::new(
        InferenceSession::from_graph(planner.build_output_mask_projection(options.graph_limits)?)?,
        output_pixels,
    )?;
    let prompts = [prompt.as_prompt()];
    let inputs: Box<dyn Iterator<Item = Result<(String, ImageTensorBundle)>>> =
        if let Some((directory, count, path)) = clip {
            let limits = VideoDecodeLimits::default();
            let decoder = FfmpegVideoDecoder::from_directory(Path::new(&directory), limits)?;
            let bytes = read_bounded(Path::new(&path), limits.max_encoded_bytes)?;
            let video = decoder
                .decode_uniform_frame_count(&bytes, count)
                .with_context(|| format!("sample clip {}", Path::new(&path).display()))?;
            let info = video.info;
            let preprocessor = &preprocessor;
            Box::new(
                video
                    .indices
                    .into_iter()
                    .zip(video.frames)
                    .map(move |(index, rgb)| {
                        let source = format!("{} source frame {index}", Path::new(&path).display());
                        let bundle = preprocessor
                            .preprocess_sampled_video_frames(SampledVideo {
                                info,
                                indices: vec![index],
                                frames: vec![rgb],
                            })
                            .with_context(|| format!("preprocess {source}"))?;
                        Ok((source, bundle))
                    }),
            )
        } else {
            let preprocessor = &preprocessor;
            Box::new(frames.map(move |path| {
                let path = Path::new(&path);
                let image = read_bounded(path, 64 * 1024 * 1024)?;
                let source = path.display().to_string();
                let bundle = preprocessor
                    .preprocess_encoded([image])
                    .with_context(|| format!("preprocess {source}"))?;
                Ok((source, bundle))
            }))
        };
    for (frame, item) in inputs.enumerate() {
        let (source, bundle) = item?;
        let pin = bank.pin()?;
        let prior = pin.get().metadata();
        let selections = prior
            .policy
            .select_histories(&selector, frame, false, None, |id| prior.placements(id))?;
        let histories = selections
            .iter()
            .map(|(_, selection)| FrameHistory {
                slots: &selection.read_slots,
                relative_offsets: &selection.relative_offsets,
                pointer_slots: &selection.read_pointer_slots,
                normalized_pointer_offsets: selection.normalized_temporal_offsets.as_deref(),
            })
            .collect();
        let (_, objects) = runtime.run_preprocessed(
            &mut bank,
            PreprocessedTrackingFrameRequest { expected_version: pin.version(), bundle: &bundle, prompts: &prompts, histories },
            |prior, prepared, predictions, size| {
                let [(prompt_id, detected)] = prepared.detections.as_slice() else {
                    anyhow::bail!("SAM3 sample expects one detector prompt per frame");
                };
                let [1, _, height, width] = detected.mask_logits.shape.as_slice() else {
                    anyhow::bail!("detector returned an invalid mask raster");
                };
                let shape = [*height, *width];
                let area = planner.association_pixels(shape)?;
                let pixels = area.get();
                let masks = detected.mask_logits.to_vec_f32();
                let classes = detected.class_logits.to_vec_f32();
                let detected = detection_filter.select_prompts(&[Sam3VideoPromptDetections {
                    prompt_id: *prompt_id, class_logits: &classes,
                    presence_logit: detected.presence_logits.to_vec_f32()[0], mask_logits: &masks,
                }], area)?;
                let detections = detected.into_iter().map(|row| row.detection).collect::<Vec<_>>();
                for prediction in predictions {
                    ensure!(prediction.selected_mask_logits.shape == [1, 1, *height, *width]
                        && prediction.object_score_logits.shape == [1, 1, 1],
                        "selected tracker mask or object score does not match the detector raster {shape:?}");
                }
                let masks = predictions.iter().map(|p| p.selected_mask_logits.to_vec_f32()).collect::<Vec<_>>();
                let observations = selections.iter().zip(predictions).zip(&masks).map(|(((id, _), p), mask)| {
                    Sam3VideoTrackPrediction { object_id: *id, mask_logits: mask, score_logit: p.object_score_logits.to_vec_f32()[0] }
                }).collect::<Vec<_>>();
                let work = planner.prepare_update(&prior.policy, Sam3VideoFrameObservation {
                    index: frame, reverse: false, streaming: true, mask_shape: shape,
                    detections: &detections, predictions: &observations,
                })?;
                let mut slots = prior.slots.clone();
                for &id in &work.plan.removed { slots.remove_object(id); }
                let cutoff = selector.forward_stream_eviction_cutoff(frame);
                let mut propagated = Vec::new();
                for (row, &id) in work.memory.object_ids.iter().enumerate() {
                    let index = selections.binary_search_by_key(&id, |(id, _)| *id)
                        .map_err(|_| anyhow!("no propagated prediction for object {id}"))?;
                    slots.evict_tracked_before(id, cutoff);
                    let kind = if work.memory.reconditioned.contains(&id) { FrameHistoryKind::Conditioning } else { FrameHistoryKind::Tracked };
                    propagated.push(PropagatedFrameUpdate {
                        prediction_index: index, slot: slots.place(id, frame, kind)?,
                        mask_logits: Tensor::from_f32(&[1, 1, *height, *width], &work.memory.mask_logits[row * pixels..(row + 1) * pixels])?,
                        object_score_logits: Tensor::from_f32(&[1, 1], &work.memory.object_score_logits[row..row + 1])?,
                    });
                }
                let mut external_masks = Vec::new();
                for (object, mask) in work.initialization {
                    let slot = slots.place(object.object_id, frame, FrameHistoryKind::Conditioning)?;
                    external_masks.push(prepared.external_update(slot, Tensor::from_f32(&[1, 1, *height, *width], &mask)?));
                }
                let scores = work.plan.output_scores().collect::<Vec<_>>();
                ensure!(work.visible.keys().copied().eq(scores.iter().map(|row| row.object_id)),
                    "SAM3 visible mask and score object IDs are misaligned");
                let logits = work.visible.into_values().flatten().collect::<Vec<_>>();
                let mut binary = projector.project(&Tensor::from_f32(&[scores.len(), 1, *height, *width], &logits)?, size)?
                    .try_as_host_bytes()?.to_vec();
                let results = finish_sam3_video_results(size, &mut binary, &scores)?;
                Ok((FrameUpdatePlan { propagated, external_masks, metadata: History { policy: work.plan.next, slots } }, results))
            },
        ).with_context(|| format!("track frame {frame} ({source})"))?;
        println!("frame {frame}: {objects:?}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_prompt_preserves_tokenizer_special_tokens_and_padding_mask() {
        let checkpoint = tempfile::tempdir().unwrap();
        std::fs::write(
            checkpoint.path().join("tokenizer.json"),
            r#"{
                "version":"1.0",
                "padding":{"strategy":{"Fixed":4},"direction":"Right","pad_to_multiple_of":null,
                    "pad_id":0,"pad_type_id":0,"pad_token":"[PAD]"},
                "model":{"type":"WordLevel","vocab":{"[PAD]":0,"cat":1,"[SEP]":2,"[CLS]":3},"unk_token":"[PAD]"},
                "post_processor":{"type":"BertProcessing","sep":["[SEP]",2],"cls":["[CLS]",3]}
            }"#,
        )
        .unwrap();
        assert_eq!(
            encode_prompt(checkpoint.path(), "cat").unwrap(),
            (vec![3, 1, 2, 0], vec![true, true, true, false])
        );
        assert!(encode_prompt(checkpoint.path(), " ").is_err());
    }
}

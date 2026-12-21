//! Muse Glimmer 1.5 images and encoded videos for the paired 1D-position
//! InputsEmbeds decoder.
//!
//! Each image and each ordered video frame pair is projected by a graph
//! compiled for its planned rectangle, following llama.cpp b13581. The first
//! media row through the last media row form one contiguous embedding block;
//! timestamps, separators and delimiters inside that block are embedded with
//! the decoder's own token table, so the ordinary splice and sequential
//! positions reproduce the expanded prompt exactly.
use super::windowed_image::{cpu_session, run_one};
use anyhow::{Context, ensure};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::DataType;
use nxrt_loader::{KeyedWeightFile, OnnxLoadLimits};
use nxrt_mobius::gguf::{BuiltModel, clip::ResolvedMuseGlimmerVision};
use nxrt_model_io::{
    ChatMessage, ChatRole, ChatTemplate, TemplateContent, TemplateContentPart, TemplateLimits,
    TokenizationOptions, Tokenizer, Value,
};
use nxrt_preprocess::{
    image::{ImageGridPlan, Interpolation, Normalization, PlannedEncodedImage},
    video_input::{
        EvenLinspaceSampling, FfmpegVideoDecoder, VideoDecodeLimits, muse_pair_timestamp,
    },
};
use nxrt_session::Tensor;
use std::{borrow::Cow, num::NonZeroUsize, sync::Arc};

/// Scores and softmax workspace budget for one projector graph. Dense global
/// layers over the default 1024-token (4096-patch) image need about 1 GiB of
/// Float32 scores per tensor; this admits the default with headroom and
/// rejects larger requested grids before compiling.
pub const MUSE_ATTENTION_BYTES: usize = 4 << 30;

const IMAGE_MARKER: &str = "<|patch|>";
const VIDEO_MARKER: &str = "<|video|>";
const FRAME_SEPARATOR: &str = "<|vid_frame_separator|>";

/// One encoded media attachment, in prompt order.
#[derive(Clone, Debug)]
pub enum MuseMediaInput {
    Image(Vec<u8>),
    Video(Vec<u8>),
}

impl MuseMediaInput {
    fn kind(&self) -> &'static str {
        match self {
            Self::Image(_) => "image",
            Self::Video(_) => "video",
        }
    }
}

/// Rendered Muse chat prompt bound to its exact prepared model. Typed media
/// slots remain as the template's `<|patch|>`/`<|video|>` markers until the
/// Engine expands them.
pub struct PreparedMuseChatPrompt {
    pub(crate) model: Arc<crate::PreparedModel>,
    pub(crate) tokens: Vec<crate::TokenId>,
    pub(crate) slots: Vec<&'static str>,
    pub(crate) rendered: String,
}

impl PreparedMuseChatPrompt {
    pub fn token_ids(&self) -> &[crate::TokenId] {
        &self.tokens
    }

    pub fn rendered(&self) -> &str {
        &self.rendered
    }

    /// Media kinds (`"image"`/`"video"`) in the order their bytes must be supplied.
    pub fn media_kinds(&self) -> &[&'static str] {
        &self.slots
    }
}

/// Media bytes or prompt geometry outside the Muse request contract.
#[derive(Debug, thiserror::Error)]
#[error("{source:#}")]
pub struct InvalidMuseMedia {
    #[source]
    source: anyhow::Error,
}

fn invalid(source: anyhow::Error) -> anyhow::Error {
    InvalidMuseMedia { source }.into()
}

#[derive(Clone, Copy, Debug)]
struct MuseTokens {
    image_marker: u32,
    video_marker: u32,
    image_start: u32,
    image_end: u32,
    video_start: u32,
    video_end: u32,
}

pub(crate) struct MuseMediaWorker {
    vision: ResolvedMuseGlimmerVision,
    weights: Vec<KeyedWeightFile>,
    text_embedding: nxrt_ir::Graph,
    decoder_weights: Vec<KeyedWeightFile>,
    tokens: MuseTokens,
    width: usize,
    input_vocab: usize,
    context: NonZeroUsize,
    load_limits: OnnxLoadLimits,
    video: Option<FfmpegVideoDecoder>,
}

enum Segment {
    Text(Vec<u32>),
    Rows { item: usize, pair: usize },
}

enum PlannedMedia {
    Image {
        pixels: (usize, usize),
        rows: usize,
        shape: [usize; 4],
        values: Vec<f32>,
    },
    Video {
        pixels: (usize, usize),
        rows: usize,
        /// One `[2, 3, H, W]` tensor per ordered pair.
        pairs: Vec<Vec<f32>>,
    },
}

impl PlannedMedia {
    fn rows(&self) -> usize {
        match self {
            Self::Image { rows, .. } | Self::Video { rows, .. } => *rows,
        }
    }
}

/// One admitted Muse turn: planned pixels and the interior of the feature block.
pub(crate) struct MuseTurn<'a> {
    worker: &'a MuseMediaWorker,
    media: Vec<PlannedMedia>,
    interior: Vec<Segment>,
    insertion: usize,
    block_rows: usize,
}

impl MuseMediaWorker {
    pub(crate) fn new(
        group: &nxrt_loader::AdmittedGgufGroup<'_>,
        tokenizer: &Tokenizer,
        built: &BuiltModel,
        decoder_weights: Vec<KeyedWeightFile>,
        config: &crate::EngineConfig,
    ) -> anyhow::Result<Self> {
        let options = nxrt_mobius::gguf::clip::BuildOptions {
            max_layers: config.onnx_load_limits.expanded_nodes.get(),
            max_tensors: config.gguf_import.max_fact_values.get(),
            max_nodes: config.onnx_load_limits.expanded_nodes.get(),
            max_inline_bytes: config.gguf_import.graph_bytes.get(),
        };
        let vision = nxrt_mobius::gguf::clip::resolve_muse_glimmer(&group.index().index, options)?;
        ensure!(
            built.decoder.sequence_source == Some(nxrt_metadata::SequenceInputKind::InputsEmbeds),
            "Muse Glimmer media requires the paired InputsEmbeds decoder; load the decoder together with its mmproj"
        );
        let width = built.input_embedding.logical_shape[1];
        let token = |name: &str| {
            let id = tokenizer.inner().token_to_id(name).with_context(|| {
                format!("Muse Glimmer media requires decoder token {name:?}; select the matching 1.5 decoder GGUF")
            })?;
            ensure!(
                (id as usize) < built.input_vocab,
                "Muse Glimmer token {name:?} has ID {id} outside the {}-row embedding table; select the matching decoder",
                built.input_vocab
            );
            Ok(id)
        };
        let tokens = MuseTokens {
            image_marker: token(IMAGE_MARKER)?,
            video_marker: token(VIDEO_MARKER)?,
            image_start: token("<|image_start|>")?,
            image_end: token("<|image_end|>")?,
            video_start: token("<|vid_start|>")?,
            video_end: token("<|vid_end|>")?,
        };
        token(FRAME_SEPARATOR)?;
        let text_embedding = build_text_embedding(
            built.input_embedding.clone(),
            nxrt_mobius::builder::Limits {
                max_nodes: config.onnx_load_limits.expanded_nodes.get(),
                max_inline_bytes: config.gguf_import.graph_bytes.get(),
            },
        )?;
        let video = config
            .video_codec_dir
            .as_deref()
            .map(|dir| {
                let mut limits = VideoDecodeLimits::default();
                limits.max_sampled_frames = vision.contract.video_max_frames;
                FfmpegVideoDecoder::from_directory(dir, limits)
            })
            .transpose()?;
        Ok(Self {
            vision,
            weights: group.keyed_files(),
            text_embedding,
            decoder_weights,
            tokens,
            width,
            input_vocab: built.input_vocab,
            context: NonZeroUsize::new(built.max_sequence_length)
                .context("Muse Glimmer decoder requires a positive physical context")?,
            load_limits: config.onnx_load_limits,
            video,
        })
    }

    /// Render the original template and verify each typed slot produced
    /// exactly its own marker token.
    pub(crate) fn prepare_chat_prompt(
        &self,
        template: &ChatTemplate,
        tokenizer: &Tokenizer,
        messages: &[ChatMessage],
        limits: TemplateLimits,
    ) -> anyhow::Result<(Vec<crate::TokenId>, Vec<&'static str>, String)> {
        let mut slots = Vec::new();
        for message in messages {
            ensure!(
                matches!(
                    message.role,
                    ChatRole::System | ChatRole::User | ChatRole::Assistant
                ),
                "Muse Glimmer media chat accepts system, user and assistant messages; remove tool messages"
            );
            if let TemplateContent::Parts(parts) = &message.content {
                for part in parts {
                    match part {
                        TemplateContentPart::Text { .. } => {}
                        TemplateContentPart::Image => {
                            ensure!(
                                message.role == ChatRole::User,
                                "Muse Glimmer media must be attached to user messages"
                            );
                            slots.push("image");
                        }
                        TemplateContentPart::Video {} => {
                            ensure!(
                                message.role == ChatRole::User,
                                "Muse Glimmer media must be attached to user messages"
                            );
                            slots.push("video");
                        }
                        _ => anyhow::bail!(
                            "Muse Glimmer media chat accepts text, image and video parts; remove audio, tool or raw marker parts"
                        ),
                    }
                }
            }
        }
        let rendered = template.render_with_limited_kwargs(
            messages,
            None,
            true,
            None,
            &Default::default(),
            limits,
        )?;
        let tokens = tokenizer.encode_with_options(
            &rendered,
            TokenizationOptions {
                add_special: false,
                parse_special: true,
            },
        )?;
        let markers = tokens
            .iter()
            .filter_map(|&id| self.marker_kind(id))
            .collect::<Vec<_>>();
        ensure!(
            markers == slots,
            "the original Muse template emitted media markers {markers:?} for typed slots {slots:?}; remove literal markers from text and use the original template"
        );
        Ok((tokens, slots, rendered))
    }

    fn marker_kind(&self, id: u32) -> Option<&'static str> {
        if id == self.tokens.image_marker {
            Some("image")
        } else if id == self.tokens.video_marker {
            Some("video")
        } else {
            None
        }
    }

    fn image_budget(&self) -> usize {
        self.vision.contract.image_max_tokens
    }

    fn plan_image(&self, bytes: &[u8]) -> anyhow::Result<PlannedMedia> {
        let planned = PlannedEncodedImage::for_aspect_preserving_units(
            Cow::Borrowed(bytes),
            NonZeroUsize::new(super::MAX_ENCODED_MEDIA_BYTES).expect("positive media ceiling"),
            self.vision.patch_size(),
            self.vision.spatial_merge(),
            self.image_budget(),
        )?;
        let grid = planned.grid();
        let (w, h) = grid.pixel_dimensions();
        let rows = grid.merged_feature_count();
        let (shape, values) =
            planned.into_nchw(Interpolation::PillowLanczos, &self.normalization())?;
        Ok(PlannedMedia::Image {
            pixels: (w as usize, h as usize),
            rows,
            shape,
            values,
        })
    }

    fn normalization(&self) -> Normalization {
        Normalization::MeanStd {
            mean: self.vision.mean,
            std: self.vision.std,
        }
    }

    fn plan_video(
        &self,
        bytes: &[u8],
        tokenizer: &Tokenizer,
    ) -> anyhow::Result<(PlannedMedia, Vec<Vec<u32>>)> {
        let decoder = self.video.as_ref().context(
            "video input needs FFmpeg; start the server or CLI with --video-codec-dir pointing at a directory containing ffmpeg and ffprobe (FFmpeg 5.1 or newer)",
        )?;
        let sampling = EvenLinspaceSampling {
            sample_fps: self.vision.contract.video_sample_fps,
            max_frames: u32::try_from(self.vision.contract.video_max_frames)?,
        };
        let sampled =
            decoder.decode_sampled(bytes, |info| sampling.indices(info.frame_count, info.fps))?;
        let info = sampled.info;
        let grid = ImageGridPlan::for_aspect_preserving_units(
            (info.width, info.height),
            self.vision.patch_size(),
            self.vision.spatial_merge() * self.vision.video_pool(),
            self.vision.contract.video_max_pair_tokens,
        )?;
        let (w, h) = grid.pixel_dimensions();
        let norm = self.normalization();
        let mut frames = sampled
            .frames
            .into_iter()
            .map(|rgb| {
                grid.rgb24_into_nchw(
                    info.width,
                    info.height,
                    rgb,
                    Interpolation::PillowLanczos,
                    &norm,
                )
                .map(|(_, values)| values)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        if frames.len() % 2 == 1 {
            // A lone last frame is paired with itself, as llama.cpp b13581 does.
            let last = frames.last().cloned().context("video produced no frames")?;
            frames.push(last);
        }
        let mut labels = Vec::new();
        let mut pairs = Vec::new();
        for (pair, chunk) in frames.chunks_exact(2).enumerate() {
            let label = muse_pair_timestamp(
                sampled.indices[pair * 2],
                info.fps,
                pair == 0,
                FRAME_SEPARATOR,
            );
            labels.push(tokenizer.encode_with_options(
                &label,
                TokenizationOptions {
                    add_special: false,
                    parse_special: true,
                },
            )?);
            pairs.push([chunk[0].as_slice(), chunk[1].as_slice()].concat());
        }
        Ok((
            PlannedMedia::Video {
                pixels: (w as usize, h as usize),
                rows: grid.merged_feature_count(),
                pairs,
            },
            labels,
        ))
    }

    /// Plan every media slot in prompt order, replace the prompt with its
    /// text outside the feature block and return the physical prompt rows.
    pub(crate) fn plan<'a>(
        &'a self,
        request: &mut crate::GenerateRequest,
        media: &[MuseMediaInput],
        tokenizer: &Tokenizer,
        reserve_output: bool,
    ) -> anyhow::Result<(usize, MuseTurn<'a>)> {
        let crate::GeneratePrompt::TokenIds(tokens) = &request.prompt else {
            anyhow::bail!(
                "Muse Glimmer media requires the pretokenized prompt rendered by its original template"
            );
        };
        let markers = tokens
            .iter()
            .enumerate()
            .filter_map(|(i, &id)| self.marker_kind(id).map(|kind| (i, kind)))
            .collect::<Vec<_>>();
        let kinds = markers.iter().map(|&(_, kind)| kind).collect::<Vec<_>>();
        let supplied = media.iter().map(MuseMediaInput::kind).collect::<Vec<_>>();
        ensure!(
            kinds == supplied,
            "prompt media markers {kinds:?} do not match the supplied media {supplied:?}; supply one attachment per typed slot in order"
        );
        for &id in tokens.iter() {
            ensure!(
                (id as usize) < self.input_vocab,
                "prompt token {id} is outside the decoder's {}-row embedding table; use the model tokenizer",
                self.input_vocab
            );
        }
        let mut segments = Vec::new();
        let mut planned = Vec::with_capacity(media.len());
        let mut text = Vec::new();
        let mut cursor = 0;
        for (item, (&(at, _), input)) in markers.iter().zip(media).enumerate() {
            text.extend_from_slice(&tokens[cursor..at]);
            cursor = at + 1;
            match input {
                MuseMediaInput::Image(bytes) => {
                    let image = self
                        .plan_image(bytes)
                        .with_context(|| format!("plan image attachment {item}"))
                        .map_err(invalid)?;
                    text.push(self.tokens.image_start);
                    segments.push(Segment::Text(std::mem::take(&mut text)));
                    segments.push(Segment::Rows { item, pair: 0 });
                    text.push(self.tokens.image_end);
                    planned.push(image);
                }
                MuseMediaInput::Video(bytes) => {
                    let (video, labels) = self
                        .plan_video(bytes, tokenizer)
                        .with_context(|| format!("decode and plan video attachment {item}"))
                        .map_err(invalid)?;
                    text.push(self.tokens.video_start);
                    for (pair, label) in labels.into_iter().enumerate() {
                        text.extend(label);
                        segments.push(Segment::Text(std::mem::take(&mut text)));
                        segments.push(Segment::Rows { item, pair });
                    }
                    text.push(self.tokens.video_end);
                    planned.push(video);
                }
            }
        }
        text.extend_from_slice(&tokens[cursor..]);
        segments.push(Segment::Text(text));

        // segments = Text, Rows, Text, Rows, ..., Text. The first and last text
        // segments stay ordinary prompt tokens; everything between is the block.
        let mut segments = segments.into_iter();
        let Some(Segment::Text(prefix)) = segments.next() else {
            unreachable!("segments start with text")
        };
        let mut interior = segments.collect::<Vec<_>>();
        // Text-only turns have no block: every token stays in the prefix.
        let suffix = match interior.pop() {
            Some(Segment::Text(suffix)) => suffix,
            None => Vec::new(),
            Some(Segment::Rows { .. }) => unreachable!("segments end with text"),
        };
        let mut block_rows = 0usize;
        for segment in &interior {
            block_rows = block_rows
                .checked_add(match segment {
                    Segment::Text(ids) => ids.len(),
                    Segment::Rows { item, .. } => planned[*item].rows(),
                })
                .context("Muse media block rows overflow")?;
        }
        let insertion = prefix.len();
        let rows = insertion
            .checked_add(suffix.len())
            .and_then(|n| n.checked_add(block_rows))
            .context("Muse media prompt rows overflow")?;
        ensure!(
            !suffix.is_empty() || block_rows > 0 || insertion > 0,
            "Muse prompt is empty; add text"
        );
        let context = request
            .options
            .effective_context_limit(None, Some(self.context.get()))
            .context("Muse decoder has no physical context limit")?;
        let remaining = context.checked_sub(rows).filter(|&n| n > 0).ok_or(
            crate::ContextLimitError::ExceededPrompt {
                maximum: context,
                prompt_tokens: rows,
            },
        )?;
        if reserve_output && request.options.max_new_tokens > remaining {
            return Err(invalid(anyhow::anyhow!(
                "Muse media prompt has {rows} positions, leaving {remaining} of {context} for generation; lower the requested {} output tokens, shorten the video or use fewer attachments",
                request.options.max_new_tokens
            )));
        }
        request.options.max_context = Some(context);
        request.options.max_new_tokens = request.options.max_new_tokens.min(remaining);
        request.prompt = crate::GeneratePrompt::TokenIds([prefix, suffix].concat());
        Ok((
            rows,
            MuseTurn {
                worker: self,
                media: planned,
                interior,
                insertion,
                block_rows,
            },
        ))
    }
}

impl MuseTurn<'_> {
    pub(crate) fn has_media(&self) -> bool {
        !self.media.is_empty()
    }

    /// Project every attachment and assemble the contiguous feature block.
    pub(crate) fn project(
        &self,
        cpu: &Arc<CpuExecutionProvider>,
        request: &mut crate::PipelineGenerateRequest,
    ) -> anyhow::Result<()> {
        let worker = self.worker;
        let width = worker.width;
        let mut projected: Vec<Vec<Vec<f32>>> = Vec::with_capacity(self.media.len());
        for media in &self.media {
            projected.push(match media {
                PlannedMedia::Image {
                    pixels,
                    rows,
                    shape,
                    values,
                } => {
                    let built = worker.vision.build_image(*pixels, MUSE_ATTENTION_BYTES)?;
                    let mut session = self.load(built, *rows, cpu)?;
                    let input = Tensor::from_f32(shape, values)?;
                    vec![self.run(&mut session, &input, *rows)?]
                }
                PlannedMedia::Video {
                    pixels,
                    rows,
                    pairs,
                } => {
                    let built = worker
                        .vision
                        .build_video_pair(*pixels, MUSE_ATTENTION_BYTES)?;
                    let mut session = self.load(built, *rows, cpu)?;
                    let shape = [2, 3, pixels.1, pixels.0];
                    pairs
                        .iter()
                        .map(|pair| {
                            let input = Tensor::from_f32(&shape, pair)?;
                            self.run(&mut session, &input, *rows)
                        })
                        .collect::<anyhow::Result<Vec<_>>>()?
                }
            });
        }
        let text = self
            .interior
            .iter()
            .filter_map(|segment| match segment {
                Segment::Text(ids) => Some(ids.as_slice()),
                Segment::Rows { .. } => None,
            })
            .flatten()
            .map(|&id| i64::from(id))
            .collect::<Vec<_>>();
        let text_rows = if text.is_empty() {
            Vec::new()
        } else {
            let mut session = cpu_session(
                worker.text_embedding.clone(),
                worker.decoder_weights.clone(),
                cpu,
                worker.load_limits,
            )
            .context("load the decoder token table for in-block Muse text")?;
            let ids = Tensor::from_i64(&[1, text.len()], &text)?;
            let output = run_one(&mut session, &[("token_ids", &ids)], "inputs_embeds")?;
            ensure!(
                output.dtype == DataType::Float32 && output.shape == [1, text.len(), width],
                "decoder token table returned {:?} {:?}; expected Float32 [1, {}, {width}]",
                output.dtype,
                output.shape,
                text.len()
            );
            output
                .try_as_slice_f32()
                .context("decoder token table must return Host Float32 rows")?
                .to_vec()
        };
        let mut block = Vec::with_capacity(self.block_rows * width);
        let mut text_cursor = 0;
        for segment in &self.interior {
            match segment {
                Segment::Text(ids) => {
                    let end = text_cursor + ids.len() * width;
                    block.extend_from_slice(&text_rows[text_cursor..end]);
                    text_cursor = end;
                }
                Segment::Rows { item, pair } => block.extend_from_slice(&projected[*item][*pair]),
            }
        }
        ensure!(
            block.len() == self.block_rows * width,
            "assembled Muse feature block has {} values, expected {} rows of width {width}",
            block.len(),
            self.block_rows
        );
        let features = if self.block_rows == 0 {
            Tensor::zeros(DataType::Float32, vec![0, width])?
        } else {
            Tensor::from_f32(&[self.block_rows, width], &block)?
        };
        let features =
            crate::pipeline::native_tensor_to_value("muse_media", "image_features", features)?;
        request.inputs.extend([
            ("image.features".into(), features),
            (
                "image.insert_at".into(),
                Value::from_slice_i64(&[i64::try_from(self.insertion)?], &[1])?,
            ),
        ]);
        Ok(())
    }

    fn load(
        &self,
        built: nxrt_mobius::models::clip::BuiltClip,
        rows: usize,
        cpu: &Arc<CpuExecutionProvider>,
    ) -> anyhow::Result<nxrt_session::InferenceSession> {
        ensure!(
            built.patch_rows == rows && built.projected_width == self.worker.width,
            "Muse projector emits [{}, {}] but the planned grid and decoder need [{rows}, {}]; use the matching 1.5 companion",
            built.patch_rows,
            built.projected_width,
            self.worker.width
        );
        cpu_session(
            built.artifact.graph,
            self.worker.weights.clone(),
            cpu,
            self.worker.load_limits,
        )
        .context("load the exact-rectangle Muse CPU projector")
    }

    fn run(
        &self,
        session: &mut nxrt_session::InferenceSession,
        input: &Tensor,
        rows: usize,
    ) -> anyhow::Result<Vec<f32>> {
        let output = run_one(session, &[("pixel_values", input)], "image_features")?;
        let width = self.worker.width;
        ensure!(
            output.dtype == DataType::Float32 && output.shape == [rows, width],
            "Muse projector returned {:?} {:?}; the planned grid requires Float32 [{rows}, {width}]",
            output.dtype,
            output.shape
        );
        let values = output
            .try_as_slice_f32()
            .context("Muse projector must return Host Float32 features")?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "Muse projector returned nonfinite features; use a valid attachment and the matching projector"
        );
        Ok(values.to_vec())
    }
}

fn build_text_embedding(
    table: nxrt_mobius::component::TensorBinding,
    limits: nxrt_mobius::builder::Limits,
) -> anyhow::Result<nxrt_ir::Graph> {
    use nxrt_mobius::{
        builder::{GraphBuilder, Module, Parameter},
        models::embedding::TokenEmbedding,
    };
    let mut graph = GraphBuilder::new(limits);
    let rows = graph.symbol("text_tokens")?;
    let ids = graph.input("token_ids", DataType::Int64, vec![1.into(), rows])?;
    let mut op = graph.ops();
    let embeddings = TokenEmbedding::new(Parameter::new(table))?.forward(&mut op, ids)?;
    graph.output("inputs_embeds", &embeddings)?;
    Ok(graph.finish()?)
}

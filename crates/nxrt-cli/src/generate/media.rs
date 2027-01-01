//! Bind media requests to declared workflow controls and encode the selected output.
use super::{GenerateArgs, ProfileArgs, RunProfile, decode_backend_name, load_config};
use anyhow::{Context, Result, ensure};
use nxrt_engine::{Engine, GeneratePrompt, GenerateRequest, PipelineGenerateRequest};
use nxrt_metadata::{
    RuntimeInputRole as Role, SemanticInputRole, TensorDimension as Dim, WorkflowInputSource,
    WorkflowOutputRole, WorkflowSpec,
};
use nxrt_model_io::{DataType, Value};
use std::{
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Debug, clap::Args, Default)]
pub(crate) struct MediaArgs {
    /// Write one PNG, ordered PNGs, a video (.mp4 with --fps), or a PCM16 WAV.
    #[arg(long, value_name="PATH", conflicts_with_all=["stream","images","videos","audio","max_new_tokens","max_context","temperature","top_p","top_k","greedy","no_greedy","stop","raw"])]
    pub(super) output: Option<PathBuf>,
    /// One shared class ID or a comma-separated ID per image.
    #[arg(long, requires="output", value_delimiter=',', value_parser=clap::value_parser!(i64).range(0..))]
    class_label: Vec<i64>,
    /// RGB control map, such as Canny edges or depth. Repeat for a batch.
    #[arg(long, requires = "output", value_name = "PATH")]
    control_image: Vec<PathBuf>,
    /// Strength of the control residuals. Defaults to the package setting.
    #[arg(long, requires = "control_image")]
    control_scale: Option<f32>,
    /// Grayscale inpainting mask. White selects pixels for repainting.
    #[arg(long, requires = "source_image", value_name = "PATH")]
    mask_image: Vec<PathBuf>,
    /// RGB edit input. Repeat for a batch of equal-sized images.
    #[arg(long, requires = "output", value_name = "PATH")]
    source_image: Vec<PathBuf>,
    /// Scaled NCHW source_latent in an FP32 SafeTensors file for latent editing.
    #[arg(
        long,
        requires = "output",
        conflicts_with = "source_image",
        value_name = "PATH"
    )]
    source_latent: Option<PathBuf>,
    /// Edit denoising strength in (0, 1]. Defaults to the package setting.
    #[arg(long, requires = "output")]
    strength: Option<f32>,
    /// Negative text for workflows with negative prompt rows.
    #[arg(long, requires = "output")]
    negative_prompt: Option<String>,
    /// Supply an FP32 SafeTensors tensor named noise instead of a seed.
    #[arg(
        long,
        requires = "output",
        conflicts_with = "seed",
        value_name = "PATH"
    )]
    noise: Option<PathBuf>,
    /// Request-local unsigned 64-bit seed.
    #[arg(long, requires = "output")]
    seed: Option<u64>,
    /// First sample per channel of the requested audio window (zero-based).
    #[arg(long, requires="output",value_parser=clap::value_parser!(i64).range(0..))]
    start_sample: Option<i64>,
    /// Number of output samples per audio channel.
    #[arg(long, requires="output",value_parser=clap::value_parser!(i64).range(1..))]
    audio_samples: Option<i64>,
    /// Duration in seconds, rounded down to whole samples at the package rate.
    #[arg(long, requires = "output", conflicts_with = "audio_samples")]
    audio_seconds: Option<f64>,
    /// Sampling steps. Defaults to the package setting.
    #[arg(long, requires="output", value_parser=clap::value_parser!(i64).range(1..))]
    steps: Option<i64>,
    /// Finite guidance value for guidance-enabled packages.
    #[arg(long, requires = "output")]
    guidance_scale: Option<f32>,
    /// Requested padded T5 length for packages exposing a text sequence control.
    #[arg(long, requires="output", value_parser=clap::value_parser!(i64).range(1..))]
    t5_tokens: Option<i64>,
    /// Number of ordered frames for a video workflow.
    #[arg(long, requires="output", conflicts_with="batch", value_parser=clap::value_parser!(i64).range(1..))]
    frames: Option<i64>,
    /// Uniformly select this many frames for decoding from the generated clip.
    #[arg(long, requires="output", conflicts_with="batch", value_parser=clap::value_parser!(i64).range(2..))]
    output_frames: Option<i64>,
    /// Maximum selected frames per spatial decoder call on supported video packages.
    #[arg(long, requires="output", value_parser=clap::value_parser!(i64).range(1..))]
    decode_batch_size: Option<i64>,
    /// Playback frames per second for MP4 output only. Does not change sampling.
    #[arg(long, requires = "output")]
    fps: Option<f32>,
    /// Number of images to generate together.
    #[arg(long, requires="output", value_parser=clap::value_parser!(i64).range(1..))]
    batch: Option<i64>,
    /// Width in pixels. Must match fixed output geometry when declared.
    #[arg(long, requires="output", value_parser=clap::value_parser!(i64).range(1..))]
    width: Option<i64>,
    /// Height in pixels. Must match fixed output geometry when declared.
    #[arg(long, requires="output", value_parser=clap::value_parser!(i64).range(1..))]
    height: Option<i64>,
}

fn read_media_tensor(
    path: &Path,
    key: &str,
    flag: &str,
    contract: &nxrt_metadata::TensorContract,
) -> Result<Value> {
    let tensor = nxrt_model_io::read_safetensors_input(
        std::fs::File::open(path).with_context(|| format!("open {flag} {}", path.display()))?,
        key,
        contract,
        256 * 1024 * 1024,
    )
    .with_context(|| format!("load {flag} {}", path.display()))?;
    let samples = tensor.as_slice_f32()?;
    ensure!(
        !samples.is_empty() && samples.iter().all(|x| x.is_finite()),
        "{flag} requires nonempty finite FP32 values"
    );
    Ok(tensor)
}

fn control<'a>(
    spec: &'a WorkflowSpec,
    role: impl Into<Option<Role>>,
    alias: &str,
) -> Result<Option<&'a str>> {
    let role = role.into();
    let mut matches = spec.inputs.iter().filter(|(_, input)| match &input.role {
        SemanticInputRole::Runtime {
            role: candidate, ..
        } => role.as_ref() == Some(candidate),
        SemanticInputRole::Opaque => {
            matches!(&input.source, WorkflowInputSource::Application {name} if name == alias)
        }
    });
    let found = matches.next().map(|(name, _)| name.as_str());
    ensure!(
        matches.next().is_none(),
        "ambiguous workflow input for {alias}"
    );
    Ok(found)
}

fn source_pixels(paths: &[PathBuf], grayscale: bool) -> Result<Value> {
    use nxrt_preprocess::image::{
        ImagePreprocessor, ImageTensorData, MAX_IMAGE_COUNT, encoded_image_dimensions,
    };
    use std::io::Read;
    ensure!(
        (1..=MAX_IMAGE_COUNT).contains(&paths.len()),
        "expected 1..={MAX_IMAGE_COUNT} source images"
    );
    let mut remaining = 128 * 1024 * 1024_u64;
    let mut encoded = Vec::with_capacity(paths.len());
    let mut size = None;
    for path in paths {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .with_context(|| format!("opening {}", path.display()))?
            .take(remaining + 1)
            .read_to_end(&mut bytes)?;
        remaining = remaining
            .checked_sub(bytes.len() as u64)
            .context("encoded source images exceed 128 MiB in total")?;
        let dims = encoded_image_dimensions(&bytes)
            .with_context(|| format!("reading {}", path.display()))?;
        ensure!(
            *size.get_or_insert(dims) == dims,
            "all source images must have the same dimensions"
        );
        encoded.push(bytes);
    }
    let (width, height) = size.context("missing source image")?;
    let mut shape = [paths.len() as i64, 3, i64::from(height), i64::from(width)];
    let bundle = ImagePreprocessor::from_input(&shape)?.preprocess_encoded(encoded)?;
    let pixels = bundle
        .tensors
        .into_iter()
        .find(|t| t.content == "pixels")
        .context("missing RGB pixels")?;
    ensure!(pixels.shape == shape, "unexpected source image shape");
    let ImageTensorData::Fp32(mut data) = pixels.data else {
        anyhow::bail!("expected float32 RGB pixels")
    };
    if grayscale {
        // Compact the grayscale planes in place, before handing the batch to Engine.
        let area = data.len() / paths.len() / 3;
        for b in 0..paths.len() {
            let start = 3 * b * area;
            for i in 0..area {
                let pixel = start + i;
                let r = data[pixel];
                ensure!(
                    r == data[pixel + area] && r == data[pixel + 2 * area],
                    "--mask-image requires a grayscale mask"
                );
                data[b * area + i] = r;
            }
        }
        shape[1] = 1;
        data.truncate(paths.len() * area);
    }
    Ok(Value::from_vec_f32(data, &shape)?)
}

impl MediaArgs {
    fn samples(&self, rate: Option<u32>) -> Result<Option<i64>> {
        let Some(seconds) = self.audio_seconds else {
            return Ok(self.audio_samples);
        };
        let rate = rate.context("--audio-seconds requires a declared audio sample rate")?;
        let n = (seconds * f64::from(rate)).floor();
        ensure!(
            n >= 1. && n < i64::MAX as f64,
            "--audio-seconds must yield a positive INT64 sample count"
        );
        Ok(Some(n as i64))
    }

    fn sampling_inputs(
        &self,
        audio: Option<&nxrt_metadata::program::audio::Audio>,
        noise_shape: Option<&[Dim]>,
        conditioned: bool,
    ) -> Result<nxrt_engine::application::Inputs> {
        use nxrt_engine::application::{Argument, Inputs, Tensor};
        ensure!(
            (conditioned
                || (self.negative_prompt.is_none()
                    && self.t5_tokens.is_none()
                    && self.start_sample.is_none()))
                && self.decode_batch_size.is_none(),
            "unsupported media controls for the selected sampling program"
        );
        let samples = if let Some(format) = audio {
            ensure!(
                self.width.is_none() && self.height.is_none() && self.batch.is_none(),
                "omit --width, --height and --batch for waveform output"
            );
            self.samples(Some(
                format
                    .source_sample_rate_hz
                    .unwrap_or(format.sample_rate_hz)
                    .get(),
            ))?
        } else {
            ensure!(
                self.audio_samples.is_none() && self.audio_seconds.is_none(),
                "audio length requires a waveform output"
            );
            None
        };
        let mut inputs = Inputs::new();
        if let Some(path) = &self.noise {
            let shape = noise_shape.context("select a program with a noise input for --noise")?;
            let contract = nxrt_metadata::TensorContract::new("float32", shape.to_vec());
            let noise = read_media_tensor(path, "noise", "--noise", &contract)?;
            let shape = noise
                .shape()
                .iter()
                .copied()
                .map(usize::try_from)
                .collect::<Result<Vec<_>, _>>()?;
            let data = noise.as_slice_f32()?;
            inputs.insert(
                "noise".into(),
                Argument::Tensor(Tensor::from_f32(&shape, data)?),
            );
        } else {
            let seed = self.seed.context("provide --seed or --noise")?;
            inputs.insert(
                "seed".into(),
                Argument::Tensor(Tensor::from_raw(
                    DataType::Uint64,
                    vec![],
                    &seed.to_le_bytes(),
                )?),
            );
        }
        for (key, n) in [
            ("steps", self.steps),
            ("start_sample", self.start_sample),
            ("t5_tokens", self.t5_tokens),
            ("audio_samples", samples),
            ("width", self.width),
            ("height", self.height),
            ("batch", self.batch.or(self.frames)),
            ("output_frames", self.output_frames),
        ] {
            if let Some(n) = n {
                inputs.insert(key.into(), Argument::Tensor(Tensor::from_i64(&[], &[n])?));
            }
        }
        if let Some(scale) = self.guidance_scale {
            ensure!(scale.is_finite(), "--guidance-scale must be finite");
            inputs.insert(
                "guidance_scale".into(),
                Argument::Tensor(Tensor::from_f32(&[], &[scale])?),
            );
        }
        if !self.class_label.is_empty() {
            inputs.insert(
                "class_labels".into(),
                Argument::Tensor(Tensor::from_i64(
                    &[self.class_label.len()],
                    &self.class_label,
                )?),
            );
        }
        if let Some(scale) = self.control_scale {
            ensure!(scale.is_finite(), "--control-scale requires a finite value");
            inputs.insert(
                "control_scale".into(),
                Argument::Tensor(Tensor::from_f32(&[], &[scale])?),
            );
        }
        if let Some(strength) = self.strength {
            ensure!(
                strength > 0.0 && strength <= 1.0,
                "--strength must be in (0, 1]"
            );
            inputs.insert(
                "strength".into(),
                Argument::Tensor(Tensor::from_f32(&[], &[strength])?),
            );
        }
        Ok(inputs)
    }

    fn bind(
        &self,
        spec: &WorkflowSpec,
        shape: &[Dim],
        prompt: GeneratePrompt,
    ) -> Result<PipelineGenerateRequest> {
        let mut request = PipelineGenerateRequest::new(GenerateRequest::new(prompt));
        if let Some(text) = &self.negative_prompt {
            request = request.with_negative_prompt(text);
        }
        for (path, key, flag) in [
            (&self.noise, "noise", "--noise"),
            (&self.source_latent, "source_latent", "--source-latent"),
        ] {
            let declared = control(spec, None, key)?;
            let Some(path) = path else {
                ensure!(
                    !declared.is_some_and(|name| spec.inputs[name].required),
                    "workflow requires {flag}"
                );
                continue;
            };
            let name = declared.with_context(|| format!("workflow does not accept {flag}"))?;
            let tensor = read_media_tensor(path, key, flag, &spec.inputs[name].contract)?;
            request = request.with_input(name, tensor);
        }
        if let Some(name) = control(spec, None, "class_labels")? {
            ensure!(
                !self.class_label.is_empty(),
                "workflow requires --class-label with one class ID or one per image"
            );
            request = request.with_input(
                name,
                Value::from_slice_i64(
                    &self.class_label,
                    &[i64::try_from(self.class_label.len())?],
                )?,
            );
        } else {
            ensure!(
                self.class_label.is_empty(),
                "workflow does not accept --class-label"
            );
        }
        if let Some(seed) = self.seed {
            let name =
                control(spec, Role::Seed, "seed")?.context("workflow does not accept --seed")?;
            request = request.with_input(
                name,
                Value::from_raw_bytes(seed.to_le_bytes().to_vec(), &[], DataType::Uint64)?,
            );
        }
        if let Some(strength) = self.strength {
            ensure!(
                strength > 0.0 && strength <= 1.0,
                "--strength must be in (0, 1]"
            );
            let name =
                control(spec, None, "strength")?.context("workflow does not accept --strength")?;
            request = request.with_input(name, Value::from_slice_f32(&[strength], &[])?);
        }
        for (paths, key, flag, grayscale) in [
            (&self.source_image, "source_image", "--source-image", false),
            (
                &self.control_image,
                "control_image",
                "--control-image",
                false,
            ),
            (&self.mask_image, "mask", "--mask-image", true),
        ] {
            let port = control(spec, None, key)?;
            if paths.is_empty() {
                ensure!(
                    !port.is_some_and(|name| spec.inputs[name].required),
                    "workflow requires {flag}"
                );
            } else {
                let name = port.with_context(|| format!("workflow does not accept {flag}"))?;
                request = request.with_input(name, source_pixels(paths, grayscale)?);
            }
        }
        if let Some(scale) = self.control_scale {
            ensure!(scale.is_finite(), "--control-scale requires a finite value");
            let name = control(spec, None, "control_scale")?
                .context("workflow does not accept --control-scale")?;
            request = request.with_input(name, Value::from_slice_f32(&[scale], &[])?);
        }
        if let Some(scale) = self.guidance_scale {
            ensure!(scale.is_finite(), "--guidance-scale must be finite");
            let name = control(spec, Role::GuidanceScale, "guidance_scale")?
                .context("workflow does not accept --guidance-scale")?;
            request = request.with_input(name, Value::from_slice_f32(&[scale], &[])?);
        }
        let (batch, h, w) = match shape {
            [b, Dim::Fixed(3), h, w] | [b, h, w, Dim::Fixed(3)] => (Some(b), Some(h), Some(w)),
            _ => (None, None, None),
        };
        for (role, key, value, dimension) in [
            (Some(Role::MaxIterations), "steps", self.steps, None),
            (
                Some(Role::TextSequenceLength),
                "t5_tokens",
                self.t5_tokens,
                None,
            ),
            (
                Some(Role::BatchSize),
                "batch",
                self.batch.or(self.frames),
                batch,
            ),
            (Some(Role::Height), "height", self.height, h),
            (Some(Role::Width), "width", self.width, w),
            (None, "output_frames", self.output_frames, None),
            (None, "decode_batch_size", self.decode_batch_size, None),
            (None, "start_sample", self.start_sample, None),
        ] {
            let Some(value) = value else { continue };
            if let Some(Dim::Fixed(n)) = dimension {
                ensure!(value == *n, "workflow fixes {key} at {n}, got {value}");
            }
            if let Some(name) = control(spec, role, key)? {
                request = request.with_input(name, Value::from_slice_i64(&[value], &[])?);
            } else {
                ensure!(
                    matches!(dimension, Some(Dim::Fixed(_))),
                    "workflow does not accept --{}",
                    key.replace('_', "-")
                );
            }
        }
        Ok(request)
    }
}

fn media_output(spec: &WorkflowSpec) -> Result<(&str, &nxrt_metadata::WorkflowOutput)> {
    let mut outputs = spec.outputs.iter().filter(|(_, port)| {
        matches!(
            port.role,
            WorkflowOutputRole::Image | WorkflowOutputRole::Video | WorkflowOutputRole::Audio
        )
    });
    let (name, port) = outputs
        .next()
        .context("workflow declares no image, video or audio output")?;
    ensure!(
        outputs.next().is_none(),
        "workflow declares multiple media outputs"
    );
    Ok((name, port))
}

fn media_prompt(text: Option<String>, conditioned: bool) -> Result<GeneratePrompt> {
    match (text, conditioned) {
        (Some(text), true) => Ok(GeneratePrompt::Text(text)),
        (None, false) => Ok(GeneratePrompt::TokenIds(Vec::new())),
        (None, true) => anyhow::bail!("workflow requires a prompt, supply PROMPT or --prompt"),
        (Some(_), false) => anyhow::bail!("workflow has no text conditioning, omit the prompt"),
    }
}

pub(super) fn render(
    model: &Path,
    args: &GenerateArgs,
    prompt: Option<String>,
    path: &Path,
    profiling: &ProfileArgs,
    mut profile: RunProfile,
) -> Result<()> {
    ensure!(
        !path.try_exists()?,
        "refusing to overwrite {}",
        path.display()
    );
    let start = Instant::now();
    let config = load_config(args)?;
    if let Some(inspection) = nxrt_model_io::program::Inspection::discover(
        model,
        Default::default(),
        &config.onnx_load_limits,
    )? {
        use nxrt_engine::application::{ApplicationModel, TensorEntry};
        let port_shape = |app: &ApplicationModel, key: &str| match app.io().inputs.get(key) {
            Some(nxrt_engine::application::Input::Tensor { port, .. }) => Some(port.shape.clone()),
            _ => None,
        };
        let options = &args.media_generation;
        let interfaces = &inspection.declaration().document().interfaces;
        let source = if options.noise.is_some() {
            "supplied"
        } else {
            "seeded"
        };
        let named = args
            .workflow
            .as_ref()
            .map(|name| format!("{name}_{source}"));
        let entry = match (args.workflow.as_deref(), named.as_deref()) {
            (Some(key), Some(peer))
                if !interfaces.contains_key(key) && interfaces.contains_key(peer) =>
            {
                peer
            }
            (Some(key), _) => key,
            _ => source,
        };
        let view = inspection
            .declaration()
            .document()
            .interfaces
            .get(entry)
            .with_context(|| {
                format!("select a media interface with --workflow, missing {entry}")
            })?;
        let program = view
            .program
            .clone()
            .context("select a single media program")?;
        let audio = view.contract.as_deref() == Some(nxrt_metadata::program::audio::CONTRACT);
        let exposes = |key: &str| {
            view.outputs
                .as_ref()
                .is_some_and(|outputs| outputs.contains_key(key))
        };
        let video = exposes("rgb_tchw_01");
        ensure!(
            audio || (video ^ exposes("rgb_nchw_01")),
            "projection {entry} must expose one RGB image batch or ordered video"
        );
        let fps = playback_rate(path, video, options.fps)?;
        ensure!(
            !video || options.batch.is_none(),
            "a video contains ordered frames, omit --batch"
        );
        ensure!(
            video || (options.frames.is_none() && options.output_frames.is_none()),
            "frame controls require video output"
        );
        let adapters: Vec<_> = interfaces
            .iter()
            .filter(|(_, v)| {
                v.program.as_ref() == Some(&program)
                    && v.contract.as_deref() == Some(nxrt_metadata::program::prompts::CONTRACT)
            })
            .map(|(key, _)| key.clone())
            .collect();
        let prompt = media_prompt(prompt, !adapters.is_empty())?;
        let target = if audio {
            TensorEntry::Program(program)
        } else {
            TensorEntry::Projection(entry.into())
        };
        let mut app = ApplicationModel::prepare_program(inspection, config, Some(target))?;
        let delivery = audio.then(|| app.audio(entry)).transpose()?;
        if let Some(audio) = &delivery {
            ensure!(
                audio.output_format() == nxrt_engine::AudioOutputFormat::Wav,
                "--output requires a buffered PCM16 WAV interface"
            );
        }
        let mut inputs = options.sampling_inputs(
            delivery.as_ref().map(|a| a.format()),
            port_shape(&app, "noise").as_deref(),
            !adapters.is_empty(),
        )?;
        if let GeneratePrompt::Text(text) = prompt {
            for key in adapters {
                for (name, arg) in app
                    .prompts(&key)?
                    .encode(&text, options.negative_prompt.as_deref())?
                {
                    ensure!(
                        inputs.insert(name.clone(), arg).is_none(),
                        "ambiguous prompt binding for {name}"
                    );
                }
            }
        }
        let mut add_source = |name: &str, tensor: Value| -> Result<()> {
            use nxrt_engine::application::{Argument, Tensor};
            let shape = tensor
                .shape()
                .iter()
                .copied()
                .map(usize::try_from)
                .collect::<Result<Vec<_>, _>>()?;
            inputs.insert(
                name.into(),
                Argument::Tensor(Tensor::from_f32(&shape, tensor.as_slice_f32()?)?),
            );
            Ok(())
        };
        if let Some(path) = &options.source_latent {
            let shape = port_shape(&app, "source_latent")
                .context("select a latent edit program for --source-latent")?;
            let contract = nxrt_metadata::TensorContract::new("float32", shape);
            add_source(
                "source_latent",
                read_media_tensor(path, "source_latent", "--source-latent", &contract)?,
            )?;
        }
        for (paths, key, flag, gray) in [
            (
                &options.source_image,
                "source_image",
                "--source-image",
                false,
            ),
            (
                &options.control_image,
                "control_image",
                "--control-image",
                false,
            ),
            (&options.mask_image, "mask", "--mask-image", true),
        ] {
            if !paths.is_empty() {
                ensure!(
                    app.io().inputs.contains_key(key),
                    "{entry} does not accept {flag}, select an interface with a {key} input"
                );
                add_source(key, source_pixels(paths, gray)?)?;
            }
        }
        profile.phase("model load", start.elapsed());
        let start = Instant::now();
        if audio {
            let wav = app.render_audio(entry, inputs).with_context(||{
                let duration=match (options.audio_samples,options.audio_seconds){
                    (Some(n),_)=>format!("--audio-samples {n}"),
                    (_,Some(n))=>format!("--audio-seconds {n}"),
                    _=>"the default audio length".into(),
                };
                format!("render {entry} with {duration}, check the package sample limit and noise alignment")
            })?;
            profile.phase("program", start.elapsed());
            std::fs::File::create_new(path)?.write_all(&wav.bytes)?;
            return profiling.emit(&mut profile);
        }
        let result = app.run(inputs)?;
        profile.phase("program", start.elapsed());
        let key = if video { "rgb_tchw_01" } else { "rgb_nchw_01" };
        let rgb = result
            .get(key)
            .with_context(|| format!("projection {entry} omitted {key}"))?;
        let shape = rgb
            .shape
            .iter()
            .copied()
            .map(i64::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let values = rgb.try_as_slice_f32().context("expected FP32 RGB output")?;
        let range = nxrt_metadata::PixelValueRange::ZeroToOne;
        if let Some(fps) = fps {
            write_mp4(path, &shape, values, range, fps)?;
        } else {
            write_rgb(path, shape, values, range, video)?;
        }
        return profiling.emit(&mut profile);
    }
    let mut engine = Engine::from_dir(model, config)?;
    profile.execution_provider = engine.execution_provider_status();
    profile.decode_backend = Some(decode_backend_name(engine.decode_backend()).to_string());
    profile.phase("model load", start.elapsed());
    let assets = engine.models()?;
    let spec = assets
        .directory
        .spec
        .selected_workflow(args.workflow.as_deref())
        .map_err(anyhow::Error::msg)?
        .program;
    let (name, port) = media_output(spec)?;
    let name = name.to_owned();
    let video = port.role == WorkflowOutputRole::Video;
    let range = if port.role == WorkflowOutputRole::Audio {
        ensure!(
            nxrt_engine::pipeline::buffered_pcm16_wav_output_names(spec).contains(&name),
            "--output requires a buffered PCM16 WAV audio contract"
        );
        None
    } else {
        Some(
            port.value_range
                .context("visual output lacks a pixel range")?,
        )
    };
    let conditioned = assets
        .directory
        .preprocessing
        .as_ref()
        .is_some_and(|p| !p.text.is_empty());
    ensure!(
        !spec
            .inputs
            .values()
            .any(|input| matches!(input.source, WorkflowInputSource::Request)
                && matches!(
                    input.role,
                    SemanticInputRole::Runtime {
                        role: Role::PromptTokens | Role::PromptText,
                        ..
                    }
                )),
        "media generation requires packaged text preprocessing for prompt inputs"
    );
    let prompt = media_prompt(prompt, conditioned)?;
    let options = &args.media_generation;
    ensure!(
        !video || options.batch.is_none(),
        "a video contains ordered frames, omit --batch"
    );
    ensure!(
        options.negative_prompt.is_none() || assets.negative_prompt_inputs().next().is_some(),
        "workflow does not accept --negative-prompt"
    );
    ensure!(
        video
            || (options.frames.is_none()
                && options.output_frames.is_none()
                && options.decode_batch_size.is_none()),
        "--frames, --output-frames and --decode-batch-size require video output"
    );
    ensure!(
        options.start_sample.is_none() || port.role == WorkflowOutputRole::Audio,
        "--start-sample requires an audio output"
    );
    let fps = playback_rate(path, video, options.fps)?;
    let mut request = options.bind(spec, &port.contract.shape, prompt)?;
    if let Some(n) = options.samples(port.media.as_ref().and_then(|m| m.sample_rate_hz))? {
        ensure!(
            port.role == WorkflowOutputRole::Audio,
            "audio length requires an audio output"
        );
        let name = control(spec, None, "audio_samples")?
            .context("workflow does not accept an audio length")?;
        request = request.with_input(name, Value::from_slice_i64(&[n], &[])?);
    }
    let start = Instant::now();
    let outputs = engine.run_named_pipeline_outputs(args.workflow.as_deref(), request)?;
    profile.phase("workflow", start.elapsed());
    if let Some(range) = range {
        let image = outputs
            .aggregate(&name)
            .context("workflow returned no materialized pixels")?;
        if let Some(rate) = fps {
            write_video(path, image, range, rate)?;
        } else {
            write_images(path, image, range, video)?;
        }
    } else {
        let wav =
            engine.encode_audio_output(&outputs, &name, nxrt_engine::AudioOutputFormat::Wav)?;
        std::fs::File::create_new(path)?.write_all(&wav.bytes)?;
    }
    profiling.emit(&mut profile)?;
    Ok(())
}

fn playback_rate(path: &Path, video: bool, fps: Option<f32>) -> Result<Option<f32>> {
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
    {
        ensure!(video, "MP4 requires a video workflow output");
        let rate = fps.context("specify --fps for MP4 playback")?;
        ensure!(
            (0.1..=240.).contains(&rate),
            "--fps must be between 0.1 and 240"
        );
        Ok(Some(rate))
    } else {
        ensure!(fps.is_none(), "--fps requires an .mp4 output path");
        Ok(None)
    }
}

fn write_video(
    path: &Path,
    image: &Value,
    range: nxrt_metadata::PixelValueRange,
    fps: f32,
) -> Result<()> {
    write_mp4(path, image.shape(), image.as_slice_f32()?, range, fps)
}
fn write_mp4(
    path: &Path,
    shape: &[i64],
    values: &[f32],
    range: nxrt_metadata::PixelValueRange,
    fps: f32,
) -> Result<()> {
    use nxrt_preprocess::video::{extract_rgb_frames, mux_mp4};
    ensure!(
        matches!(shape, [_, 3, _, _] | [1, _, _, _, _]),
        "expected one video clip, got {shape:?}"
    );
    let frames = extract_rgb_frames(values, shape, range)?;
    let bytes = mux_mp4(&frames, fps, None)?;
    std::fs::File::create_new(path)?.write_all(&bytes)?;
    Ok(())
}

fn write_images(
    path: &Path,
    image: &Value,
    range: nxrt_metadata::PixelValueRange,
    video: bool,
) -> Result<()> {
    write_rgb(
        path,
        image.shape().to_vec(),
        image.as_slice_f32()?,
        range,
        video,
    )
}
fn write_rgb(
    path: &Path,
    mut shape: Vec<i64>,
    values: &[f32],
    range: nxrt_metadata::PixelValueRange,
    video: bool,
) -> Result<()> {
    let count = usize::try_from(*shape.first().context("missing image batch axis")?)?;
    ensure!(
        count > 0 && !values.is_empty() && values.len().is_multiple_of(count),
        "invalid image batch {shape:?}"
    );
    shape[0] = 1;
    let directory = video || count > 1;
    if directory {
        std::fs::create_dir(path)?;
    }
    for (index, row) in values.chunks_exact(values.len() / count).enumerate() {
        let png = nxrt_preprocess::video::encode_rgb_tensor_png(row, &shape, range)?;
        let file = if !directory {
            path.to_owned()
        } else {
            path.join(format!("{index:04}.png"))
        };
        std::fs::File::create_new(file)?.write_all(&png)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_metadata::{LiteralValue, ScalarValue, TensorContract, WorkflowBuilder};

    #[test]
    fn waveform_inputs_use_source_rate_and_latent_channels() -> Result<()> {
        use nxrt_engine::application::Argument;
        let format = nxrt_metadata::program::audio::Audio {
            output: "samples".into(),
            container: nxrt_metadata::MediaContainer::Wav,
            encoding: nxrt_metadata::MediaEncoding::PcmS16Le,
            channels: 1.try_into()?,
            sample_rate_hz: 16000.try_into()?,
            source_sample_rate_hz: Some(8000.try_into()?),
            delivery: nxrt_metadata::MediaDelivery::Buffered,
            prevent_clipping: false,
        };
        let root = tempfile::tempdir()?;
        let path = root.path().join("noise.safetensors");
        let header = br#"{"noise":{"dtype":"F32","shape":[1,2,8],"data_offsets":[0,64]}}"#;
        std::fs::write(
            &path,
            [
                (header.len() as u64).to_le_bytes().as_slice(),
                header,
                &[0; 64],
            ]
            .concat(),
        )?;
        let mut args = MediaArgs {
            noise: Some(path),
            audio_seconds: Some(0.001),
            ..Default::default()
        };
        let shape = [Dim::Fixed(1), Dim::Fixed(2), Dim::Fixed(8)];
        let inputs = args.sampling_inputs(Some(&format), Some(&shape), false)?;
        assert!(matches!(&inputs["audio_samples"],Argument::Tensor(t) if t.to_vec_i64()==[8]));
        assert!(matches!(&inputs["noise"],Argument::Tensor(t) if t.shape==[1,2,8]));
        assert!(args.sampling_inputs(None, None, false).is_err());
        args.width = Some(4);
        assert!(
            args.sampling_inputs(Some(&format), Some(&shape), false)
                .is_err()
        );
        Ok(())
    }
    #[test]
    fn image_projection_binds_only_explicit_controls() -> Result<()> {
        use nxrt_engine::application::Argument;
        let mut args = MediaArgs::default();
        assert!(args.sampling_inputs(None, None, false).is_err());
        args.seed = Some(u64::MAX);
        args.height = Some(6);
        let inputs = args.sampling_inputs(None, None, false)?;
        assert_eq!(inputs.len(), 2);
        assert!(
            matches!(&inputs["seed"],Argument::Tensor(t) if t.dtype==DataType::Uint64 && t.shape.is_empty())
        );
        assert!(
            matches!(&inputs["height"],Argument::Tensor(t) if t.dtype==DataType::Int64 && t.shape.is_empty())
        );
        args.control_scale = Some(f32::NAN);
        assert!(args.sampling_inputs(None, None, true).is_err());
        args.control_scale = Some(0.0);
        assert!(
            args.sampling_inputs(None, None, true)?
                .contains_key("control_scale")
        );
        args.control_scale = None;
        args.class_label = vec![2, 7];
        args.guidance_scale = Some(2.5);
        let labels = args.sampling_inputs(None, None, false)?;
        assert!(
            matches!(&labels["class_labels"], Argument::Tensor(t) if t.dtype == DataType::Int64 && t.shape == [2])
        );
        assert!(labels.contains_key("guidance_scale"));
        args.class_label.clear();
        args.frames = Some(5);
        args.output_frames = Some(2);
        args.strength = Some(0.5);
        let edit = args.sampling_inputs(None, None, true)?;
        for key in ["batch", "output_frames", "strength"] {
            assert!(edit.contains_key(key));
        }
        args.strength = Some(0.0);
        assert!(args.sampling_inputs(None, None, true).is_err());
        args.strength = None;
        args.audio_samples = Some(4);
        assert!(args.sampling_inputs(None, None, false).is_err());
        Ok(())
    }
    #[test]
    fn explicit_noise_resolves_alias_and_excludes_seed() -> Result<()> {
        use clap::Parser;
        let argv = [
            "nxrt",
            "generate",
            "./model",
            "--output",
            "out.png",
            "--noise",
            "sample.safetensors",
        ];
        crate::Cli::try_parse_from(argv)?;
        assert!(crate::Cli::try_parse_from(argv.into_iter().chain(["--seed", "42"])).is_err());
        let root = tempfile::tempdir()?;
        let path = root.path().join("sample.safetensors");
        let args = MediaArgs {
            noise: Some(path.clone()),
            ..Default::default()
        };
        let workflow = WorkflowBuilder::new()
            .application_input(
                "latent_input",
                "noise",
                TensorContract::new("float32", [1, 1, 2].map(Dim::Fixed)),
            )
            .build_unexpanded();
        let bind = |spec: &WorkflowSpec| args.bind(spec, &[], GeneratePrompt::Text(String::new()));
        assert!(bind(&WorkflowBuilder::new().build_unexpanded()).is_err());
        let header = br#"{"noise":{"dtype":"F32","shape":[1,1,2],"data_offsets":[0,8]}}"#;
        for last in [f32::NAN, f32::INFINITY, -0.25] {
            let mut file = std::fs::File::create(&path)?;
            file.write_all(&(header.len() as u64).to_le_bytes())?;
            file.write_all(header)?;
            file.write_all(&1.0_f32.to_le_bytes())?;
            file.write_all(&last.to_le_bytes())?;
            if last.is_finite() {
                let request = bind(&workflow)?;
                assert_eq!(request.inputs["latent_input"].as_slice_f32()?, &[1.0, last]);
                assert_eq!(request.inputs.len(), 1);
            } else {
                assert!(bind(&workflow).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn latent_source_binds_independently_of_the_noise_seed() -> Result<()> {
        use clap::Parser;
        let argv = [
            "nxrt",
            "generate",
            "./model",
            "--workflow",
            "latent2image",
            "--output",
            "out.png",
            "--source-latent",
            "latent.safetensors",
            "--seed",
            "7",
        ];
        crate::Cli::try_parse_from(argv)?;
        assert!(
            crate::Cli::try_parse_from(argv.into_iter().chain(["--source-image", "in.png"]))
                .is_err()
        );
        let root = tempfile::tempdir()?;
        let path = root.path().join("latent.safetensors");
        let header = br#"{"source_latent":{"dtype":"F32","shape":[1,1,1,1],"data_offsets":[0,4]}}"#;
        let mut file = std::fs::File::create(&path)?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(header)?;
        file.write_all(&(-0.125f32).to_le_bytes())?;
        let workflow = WorkflowBuilder::new()
            .application_input(
                "clean",
                "source_latent",
                TensorContract::new("float32", [1; 4].map(Dim::Fixed)),
            )
            .application_input("key", "seed", TensorContract::new("uint64", []))
            .build_unexpanded();
        let mut args = MediaArgs {
            seed: Some(7),
            ..Default::default()
        };
        let prompt = || GeneratePrompt::TokenIds(vec![]);
        assert!(args.bind(&workflow, &[], prompt()).is_err());
        args.source_latent = Some(path);
        let req = args.bind(&workflow, &[], prompt())?;
        assert_eq!(req.inputs["clean"].as_slice_f32()?, &[-0.125]);
        assert!(req.inputs.contains_key("key"));
        Ok(())
    }

    #[test]
    fn duration_uses_declared_rate_and_rejects_unrepresentable_samples() -> Result<()> {
        let mut args = MediaArgs {
            audio_seconds: Some(0.12501),
            ..Default::default()
        };
        assert_eq!(args.samples(Some(16000))?, Some(2000));
        assert_eq!(args.samples(Some(48000))?, Some(6000));
        assert!(args.samples(None).is_err());
        for seconds in [0., -1., 1e-8, f64::NAN, f64::INFINITY, f64::MAX] {
            args.audio_seconds = Some(seconds);
            assert!(args.samples(Some(16000)).is_err());
        }
        Ok(())
    }

    #[test]
    fn media_role_and_prompt_are_independent_of_output_names() -> Result<()> {
        let mut spec = WorkflowBuilder::new()
            .output(
                "image",
                WorkflowOutputRole::Video,
                TensorContract::new("float32", []),
            )
            .build_unexpanded();
        assert_eq!(media_output(&spec)?.1.role, WorkflowOutputRole::Video);
        let mut audio = spec.outputs["image"].clone();
        audio.role = WorkflowOutputRole::Audio;
        spec.outputs.insert("samples".into(), audio);
        assert!(media_output(&spec).is_err());
        spec.outputs.remove("image");
        assert_eq!(media_output(&spec)?.0, "samples");
        assert!(media_prompt(None, true).is_err());
        assert!(media_prompt(Some(String::new()), false).is_err());
        assert!(
            matches!(media_prompt(None,false)?,GeneratePrompt::TokenIds(ids) if ids.is_empty())
        );
        assert!(matches!(
            media_prompt(Some(String::new()), true)?,
            GeneratePrompt::Text(_)
        ));
        Ok(())
    }

    #[test]
    fn mp4_requires_video_and_explicit_playback_rate() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("clip.MP4");
        for rate in [None, Some(f32::NAN), Some(0.), Some(241.)] {
            assert!(playback_rate(&path, true, rate).is_err());
        }
        assert!(playback_rate(&path, false, Some(12.)).is_err());
        assert!(playback_rate(root.path(), true, Some(12.)).is_err());
        let rate = playback_rate(&path, true, Some(12.5))?.unwrap();
        let pixels = Value::from_slice_f32(&[0.; 24], &[2, 3, 2, 2])?;
        let range = nxrt_metadata::PixelValueRange::ZeroToOne;
        write_video(&path, &pixels, range, rate)?;
        let bytes = std::fs::read(&path)?;
        assert_eq!(&bytes[4..8], b"ftyp");
        let mdhd = bytes.windows(4).position(|w| w == b"mdhd").unwrap();
        assert_eq!(&bytes[mdhd + 16..mdhd + 20], &12500u32.to_be_bytes());
        assert_eq!(&bytes[mdhd + 20..mdhd + 24], &2000u32.to_be_bytes());
        assert!(write_video(&path, &pixels, range, rate).is_err());
        Ok(())
    }

    #[test]
    fn video_defaults_to_an_ordered_frame_directory() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("frames");
        let pixels = Value::from_slice_f32(&[0., 1., 0.], &[1, 3, 1, 1])?;
        write_images(
            &path,
            &pixels,
            nxrt_metadata::PixelValueRange::ZeroToOne,
            true,
        )?;
        assert!(path.join("0000.png").is_file());
        Ok(())
    }

    #[test]
    fn writes_separate_batch_images_without_overwriting() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("images");
        let pixels = Value::from_slice_f32(&[0., 0., 0., 1., 1., 1.], &[2, 3, 1, 1])?;
        let range = nxrt_metadata::PixelValueRange::ZeroToOne;
        write_images(&path, &pixels, range, false)?;
        let first = std::fs::read(path.join("0000.png"))?;
        let second = std::fs::read(path.join("0001.png"))?;
        assert!(first.starts_with(b"\x89PNG") && second.starts_with(b"\x89PNG"));
        assert_ne!(first, second);
        assert!(write_images(&path, &pixels, range, false).is_err());
        Ok(())
    }

    #[test]
    fn edit_inputs_preserve_batch_layout_and_use_application_names() -> Result<()> {
        let root = tempfile::tempdir()?;
        let first = root.path().join("first.png");
        let second = root.path().join("second.png");
        image::RgbImage::from_fn(4, 2, |x, y| image::Rgb([x as u8 * 80, y as u8 * 255, 0]))
            .save(&first)?;
        image::RgbImage::from_pixel(4, 2, image::Rgb([0, 0, 255])).save(&second)?;
        let workflow = WorkflowBuilder::new()
            .application_input(
                "rgb",
                "source_image",
                TensorContract::new("float32", [2, 3, 2, 4].map(Dim::Fixed)),
            )
            .application_input("amount", "strength", TensorContract::new("float32", []))
            .build_unexpanded();
        assert!(
            MediaArgs::default()
                .bind(&workflow, &[], GeneratePrompt::Text(String::new()))
                .is_err()
        );
        let mut args = MediaArgs {
            source_image: vec![first, second.clone()],
            ..Default::default()
        };
        let text = || GeneratePrompt::Text(String::new());
        assert!(
            args.bind(&WorkflowBuilder::new().build_unexpanded(), &[], text())
                .is_err()
        );
        let req = args.bind(&workflow, &[], text())?;
        assert!(!req.inputs.contains_key("amount"));
        assert_eq!(req.inputs["rgb"].shape(), &[2, 3, 2, 4]);
        let data = req.inputs["rgb"].to_vec_f32()?;
        assert!((data[3] - 240.0 / 255.0).abs() < 1e-6);
        assert_eq!(&data[8..16], &[0., 0., 0., 0., 1., 1., 1., 1.]);
        assert_eq!(&data[40..], &[1.; 8]);
        for invalid in [0., f32::NAN, 1.01] {
            args.strength = Some(invalid);
            assert!(args.bind(&workflow, &[], text()).is_err());
        }
        args.strength = Some(0.75);
        assert_eq!(
            args.bind(&workflow, &[], text())?.inputs["amount"].to_vec_f32()?,
            [0.75]
        );
        image::RgbImage::new(2, 4).save(second)?;
        assert!(args.bind(&workflow, &[], text()).is_err());
        Ok(())
    }

    #[test]
    fn control_and_mask_images_use_declared_inputs() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("map.png");
        image::GrayImage::from_fn(2, 1, |x, _| image::Luma([(x * 255) as u8])).save(&path)?;
        let prompt = || GeneratePrompt::Text(String::new());
        let rgb = || TensorContract::new("float32", [1, 3, 1, 2].map(Dim::Fixed));
        let spec = WorkflowBuilder::new()
            .application_input("map", "control_image", rgb())
            .application_input("gain", "control_scale", TensorContract::new("float32", []))
            .build_unexpanded();
        let mut args = MediaArgs {
            control_image: vec![path.clone()],
            control_scale: Some(0.25),
            ..Default::default()
        };
        let req = args.bind(&spec, &[], prompt())?;
        assert_eq!(req.inputs["map"].to_vec_f32()?, [0., 1., 0., 1., 0., 1.]);
        assert_eq!(req.inputs["gain"].to_vec_f32()?, [0.25]);
        args.control_scale = Some(f32::NAN);
        assert!(args.bind(&spec, &[], prompt()).is_err());
        let spec = WorkflowBuilder::new()
            .application_input("source", "source_image", rgb())
            .application_input(
                "selection",
                "mask",
                TensorContract::new("float32", [1, 1, 1, 2].map(Dim::Fixed)),
            )
            .build_unexpanded();
        let args = MediaArgs {
            source_image: vec![path.clone()],
            mask_image: vec![path],
            ..Default::default()
        };
        let req = args.bind(&spec, &[], prompt())?;
        assert_eq!(req.inputs["selection"].shape(), &[1, 1, 1, 2]);
        assert_eq!(req.inputs["selection"].to_vec_f32()?, [0., 1.]);
        Ok(())
    }

    #[test]
    fn class_labels_bind_by_application_alias() -> Result<()> {
        let workflow = WorkflowBuilder::new()
            .application_input(
                "classes",
                "class_labels",
                TensorContract::new("int64", [Dim::Symbol("n".into())]),
            )
            .build_unexpanded();
        let shape = [2, 3, 8, 8].map(Dim::Fixed);
        let empty = || GeneratePrompt::TokenIds(vec![]);
        let mut args = MediaArgs::default();
        assert!(args.bind(&workflow, &shape, empty()).is_err());
        args.class_label = vec![5, 3];
        let req = args.bind(&workflow, &shape, empty())?;
        assert_eq!(req.inputs["classes"].to_vec_i64()?, [5, 3]);
        assert!(
            args.bind(&WorkflowBuilder::new().build_unexpanded(), &shape, empty())
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn bind_roles_and_reject_frozen_or_unknown_overrides() -> Result<()> {
        let workflow = WorkflowBuilder::new()
            .application_control(
                "iterations",
                "n",
                TensorContract::new("int64", []),
                Role::MaxIterations,
                LiteralValue::Scalar(ScalarValue::Integer(4)),
            )
            .application_control(
                "count",
                "images",
                TensorContract::new("int64", []),
                Role::BatchSize,
                LiteralValue::Scalar(ScalarValue::Integer(1)),
            )
            .application_control(
                "context_width",
                "context_width",
                TensorContract::new("int64", []),
                Role::TextSequenceLength,
                LiteralValue::Scalar(ScalarValue::Integer(64)),
            )
            .application_input("offset", "start_sample", TensorContract::new("int64", []))
            .application_input(
                "chunk",
                "decode_batch_size",
                TensorContract::new("int64", []),
            )
            .application_input("kept", "output_frames", TensorContract::new("int64", []))
            .application_input("key", "seed", TensorContract::new("uint64", []))
            .build_unexpanded();
        let shape = [1, 3, 128, 192].map(Dim::Fixed);
        let mut args = MediaArgs {
            width: Some(192),
            height: Some(128),
            steps: Some(2),
            seed: Some(u64::MAX),
            ..Default::default()
        };
        let text = || GeneratePrompt::Text(String::new());
        let req = args.bind(&workflow, &shape, text())?;
        assert_eq!(req.inputs.len(), 2);
        assert_eq!(req.inputs["iterations"].to_vec_i64()?, [2]);
        assert_eq!(req.inputs["key"].as_raw_bytes()?, &u64::MAX.to_le_bytes());
        args.start_sample = Some(123);
        assert_eq!(
            args.bind(&workflow, &shape, text())?.inputs["offset"].to_vec_i64()?,
            [123]
        );
        args.start_sample = None;
        args.t5_tokens = Some(32);
        assert_eq!(
            args.bind(&workflow, &shape, text())?.inputs["context_width"].to_vec_i64()?,
            [32]
        );
        args.batch = Some(2);
        assert!(args.bind(&workflow, &shape, text()).is_err());
        let mut variable = shape.clone();
        variable[0] = Dim::Symbol("images".into());
        let request = args.bind(&workflow, &variable, text())?;
        assert_eq!(request.inputs["count"].to_vec_i64()?, [2]);
        args.batch = None;
        args.frames = Some(5);
        args.output_frames = Some(3);
        args.decode_batch_size = Some(2);
        let request = args.bind(&workflow, &variable, text())?;
        assert_eq!(request.inputs["count"].to_vec_i64()?, [5]);
        assert_eq!(request.inputs["kept"].to_vec_i64()?, [3]);
        assert_eq!(request.inputs["chunk"].to_vec_i64()?, [2]);
        args.decode_batch_size = None;
        args.output_frames = None;
        args.frames = None;
        args.width = Some(128);
        assert!(args.bind(&workflow, &shape, text()).is_err());
        args.width = None;
        args.guidance_scale = Some(2.);
        assert!(args.bind(&workflow, &shape, text()).is_err());
        args.guidance_scale = Some(f32::NAN);
        assert!(args.bind(&workflow, &shape, text()).is_err());
        assert!(
            MediaArgs::default()
                .bind(&workflow, &shape, text())?
                .inputs
                .is_empty()
        );
        Ok(())
    }
}

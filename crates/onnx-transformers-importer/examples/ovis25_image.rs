use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_model_io::{TokenizationOptions, Tokenizer};
use nxrt_preprocess::image::{ImagePreprocessor, ImageTensorData};
use nxrt_session::{InferenceSession, Tensor, cpu_allocator};
use onnx_transformers_importer::{
    ImportOptions, import_ovis25_transformers_image_program,
    import_ovis25_transformers_text_checkpoint,
    import_ovis25_transformers_vision_embeddings_checkpoint,
    prepare_ovis25_transformers_prompt_ids,
};
use std::{fs::File, io::Read, num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Debug)]
struct MappingLimit;

impl ExternalMappingAdmission for MappingLimit {
    fn reserve(
        &self,
        path: &Path,
        bytes: u64,
    ) -> std::result::Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>>
    {
        if bytes > 5 * 1024 * 1024 * 1024 {
            return Err(format!(
                "{} exceeds the 5 GiB per-shard limit; use a smaller checkpoint",
                path.display()
            )
            .into());
        }
        Ok(Box::new(()))
    }
}

fn read(path: &Path, limit: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)
        .with_context(|| format!("open {}; check the input path", path.display()))?
        .take(u64::try_from(limit)? + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("read {}; check file access", path.display()))?;
    ensure!(
        bytes.len() <= limit,
        "{} exceeds the {limit}-byte input limit",
        path.display()
    );
    Ok(bytes)
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [root, image, prompt, steps] = args.as_slice() else {
        anyhow::bail!("usage: ovis25_image CHECKPOINT_DIRECTORY IMAGE RENDERED_PROMPT_FILE STEPS");
    };
    let steps: NonZeroUsize = steps
        .to_str()
        .context("STEPS must be a positive integer")?
        .parse()
        .context("STEPS must be a positive integer")?;
    ensure!(
        steps.get() <= 32,
        "STEPS exceeds 32; request a shorter continuation"
    );
    let root = Path::new(root);
    let prompt = String::from_utf8(read(Path::new(prompt), 64 * 1024)?)
        .context("rendered prompt file must be UTF-8")?;
    let tokenizer = Tokenizer::from_json_bytes(
        &read(&root.join("tokenizer.json"), 16 * 1024 * 1024)?,
        "Ovis2.5 checkpoint tokenizer",
    )?;
    let program = import_ovis25_transformers_image_program(root)?;
    let preprocess = ImagePreprocessor::from_input_and_program(&[-1, -1], &program)?;
    let media = preprocess.preprocess_encoded([read(Path::new(image), 8 * 1024 * 1024)?])?;
    let patches = media
        .tensor("pixel_values")
        .context("missing Ovis image patches")?;
    let grids = media
        .tensor("image_grid_thw")
        .context("missing Ovis image grid")?;
    let (ImageTensorData::Fp32(pixels), ImageTensorData::Int64(grid)) =
        (&patches.data, &grids.data)
    else {
        anyhow::bail!("unexpected Ovis preprocessing output types");
    };
    let grid: [i64; 3] = grid
        .as_slice()
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected one Ovis image grid"))?;
    let [rows, width] = patches.shape.as_slice() else {
        anyhow::bail!("expected rank-two Ovis patches");
    };
    let shape = [usize::try_from(*rows)?, usize::try_from(*width)?];
    let rows = shape[0];
    let raw_ids = tokenizer
        .encode_with_options(&prompt, TokenizationOptions::default())?
        .into_iter()
        .map(i64::from)
        .collect::<Vec<_>>();
    let mut ids = prepare_ovis25_transformers_prompt_ids(
        root,
        &raw_ids,
        &[grid],
        &[],
        NonZeroUsize::new(1024).unwrap(),
    )?;
    let admission = Arc::new(MappingLimit);
    let opts = ImportOptions::default();
    let image = {
        let model =
            import_ovis25_transformers_vision_embeddings_checkpoint(root, admission.clone(), opts)?;
        let plan = model.prepare_inputs(shape, &[grid], 32 * 1024 * 1024, 16 * 1024 * 1024)?;
        let mut session = InferenceSession::builder()
            .model_graph(model.graph, model.weights)
            .execution_provider(cpu_allocator())
            .build()?;
        let mut feeds = vec![
            ("pixel_values", Tensor::from_f32(&shape, pixels)?),
            (
                "interp_indices",
                Tensor::from_i64(&[rows, 16], plan.taps.indices.as_flattened())?,
            ),
            (
                "interp_weights",
                Tensor::from_f32(&[rows, 16], plan.taps.weights.as_flattened())?,
            ),
            (
                "position_yx",
                Tensor::from_i64(&[rows, 2], plan.encoder.position_yx.as_flattened())?,
            ),
            (
                "frame_ids",
                Tensor::from_i64(&[rows], &plan.encoder.frame_ids)?,
            ),
        ];
        if let Some(window_ids) = plan.encoder.window_ids {
            feeds.push(("window_ids", Tensor::from_i64(&[rows], &window_ids)?));
        }
        let output = session.run(
            &feeds
                .iter()
                .map(|(name, tensor)| (*name, tensor))
                .collect::<Vec<_>>(),
        )?;
        output
            .into_iter()
            .nth(2)
            .context("missing Ovis projected image features")?
    };
    let [_, hidden] = *image.shape.as_slice() else {
        anyhow::bail!("expected rank-two Ovis projected rows");
    };
    let empty = Tensor::zeros(image.dtype, vec![0, hidden])?;
    let text = import_ovis25_transformers_text_checkpoint(root, admission, opts)?;
    let mut prompt = InferenceSession::builder()
        .model_graph(text.embeddings, text.embedding_weights)
        .execution_provider(cpu_allocator())
        .build()?;
    let model = text.decoder.model;
    let mut cache = Vec::new();
    for group in &model.decoder.state_groups {
        for port in &group.ports {
            let input = model
                .graph
                .inputs()
                .iter()
                .map(|&id| model.graph.value(id))
                .find(|input| input.name.as_deref() == Some(port.input.as_str()))
                .context("missing Ovis KV input")?;
            let output = model
                .graph
                .outputs()
                .iter()
                .position(|&id| model.graph.value(id).name.as_deref() == Some(port.output.as_str()))
                .context("missing Ovis KV output")?;
            let shape = input
                .tensor_shape()
                .context("missing Ovis KV shape")?
                .iter()
                .enumerate()
                .map(|(axis, dim)| {
                    dim.as_static()
                        .or_else(|| match axis {
                            0 => Some(1),
                            2 => Some(0),
                            _ => None,
                        })
                        .context("unknown Ovis KV seed extent")
                })
                .collect::<Result<Vec<_>>>()?;
            cache.push((
                port.input.clone(),
                output,
                Tensor::zeros(
                    input.tensor_dtype().context("missing Ovis KV dtype")?,
                    shape,
                )?,
            ));
        }
    }
    ensure!(!cache.is_empty(), "Ovis decoder declares no KV feedback");
    let mut decoder = InferenceSession::builder()
        .model_graph(model.graph, text.decoder.weights)
        .execution_provider(cpu_allocator())
        .build()?;
    let mut generated = Vec::new();
    let mut position = 0;
    for step in 0..steps.get() {
        let len = ids.len();
        let token_input = Tensor::from_i64(&[1, len], &ids)?;
        let embeddings = prompt.run(&[
            ("input_ids", &token_input),
            ("image_features", if step == 0 { &image } else { &empty }),
            ("video_features", &empty),
        ])?;
        let positions = (position..position + len)
            .map(i64::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let positions = Tensor::from_i64(&[1, len], &positions)?;
        let mut feeds = vec![
            ("inputs_embeds", &embeddings[0]),
            ("position_ids", &positions),
        ];
        feeds.extend(
            cache
                .iter()
                .map(|(name, _, tensor)| (name.as_str(), tensor)),
        );
        let output = decoder.run(&feeds)?;
        let [1, _, vocab] = *output[0].shape.as_slice() else {
            anyhow::bail!("unexpected Ovis logits shape");
        };
        ensure!(
            vocab > 0 && output[0].dtype == DataType::Float32,
            "expected Float32 Ovis logits"
        );
        let logits = output[0].to_vec_f32();
        let row = logits
            .rchunks_exact(vocab)
            .next()
            .context("missing Ovis text logits")?;
        ensure!(
            row.iter().all(|v| v.is_finite()),
            "Ovis produced nonfinite logits; check the checkpoint and image"
        );
        let token = row
            .iter()
            .enumerate()
            .fold(0, |i, (j, v)| if *v > row[i] { j } else { i });
        let token = i64::try_from(token)?;
        generated.push(token);
        for (_, index, value) in &mut cache {
            *value = output[*index].clone();
        }
        position += len;
        ids = vec![token];
    }
    println!("{}", serde_json::to_string(&generated)?);
    Ok(())
}

fn main() -> Result<()> {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(run)?
        .join()
        .map_err(|_| anyhow::anyhow!("Ovis image generation worker panicked"))?
}

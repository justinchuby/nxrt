use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_model_io::Tokenizer;
use nxrt_preprocess::audio::{AudioDecodeLimits, AudioProgram, AudioTensorData};
use nxrt_session::{InferenceSession, Tensor, cpu_allocator};
use onnx_transformers_importer::{
    ImportOptions, import_parakeet_ctc_checkpoint, import_parakeet_preprocessing,
};
use std::{
    fs::File,
    io::Read,
    num::NonZeroUsize,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

#[derive(Debug)]
struct MappingBudget(Arc<AtomicU64>);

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
        self.0
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| left.checked_sub(bytes))
            .map_err(|left| anyhow::anyhow!(
                "mapping {} needs {bytes} bytes with {left} remaining; use a smaller checkpoint",
                path.display()
            ))?;
        Ok(Box::new(MappingGrant(self.0.clone(), bytes)))
    }
}

fn read_bounded(path: &Path, limit: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)
        .with_context(|| format!("open {}; check the input path", path.display()))?
        .take(u64::try_from(limit)? + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("read {}; check that the file is accessible", path.display()))?;
    ensure!(
        bytes.len() <= limit,
        "{} exceeds the {limit}-byte input limit",
        path.display()
    );
    Ok(bytes)
}

fn greedy(logits: &Tensor, mask: &Tensor, blank: usize) -> Result<Vec<u32>> {
    let [1, frames, classes] = *logits.shape.as_slice() else {
        anyhow::bail!(
            "expected one CTC logit row [1, frames, classes], got {:?}",
            logits.shape
        );
    };
    ensure!(
        blank < classes
            && logits.dtype == DataType::Float32
            && mask.shape == [1, frames]
            && mask.dtype == DataType::Int32,
        "invalid Parakeet logits, blank ID, or output mask; use the original CTC graph"
    );
    let mut tokens = Vec::new();
    let mut previous = None;
    let mut padding = false;
    let values = logits.to_vec_f32();
    for (frame, (row, valid)) in values
        .chunks_exact(classes)
        .zip(mask.as_bytes().chunks_exact(4))
        .enumerate()
    {
        match i32::from_le_bytes(valid.try_into()?) {
            0 => {
                padding = true;
                continue;
            }
            1 if !padding => {}
            _ => anyhow::bail!(
                "CTC mask frame {frame} breaks the valid prefix; check the encoder mask"
            ),
        }
        let mut best = (0, f32::NEG_INFINITY);
        for (id, &score) in row.iter().enumerate() {
            ensure!(
                score.is_finite(),
                "CTC logit at frame {frame}, class {id} is nonfinite; check the input and checkpoint"
            );
            if score > best.1 {
                best = (id, score);
            }
        }
        if best.0 != blank && previous != Some(best.0) {
            tokens.push(u32::try_from(best.0)?);
        }
        previous = Some(best.0);
    }
    Ok(tokens)
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [checkpoint, clip] = args.as_slice() else {
        anyhow::bail!("usage: parakeet_ctc CHECKPOINT_DIRECTORY AUDIO_FILE");
    };
    let checkpoint = Path::new(checkpoint);
    let waveform = read_bounded(Path::new(clip), 8 * 1024 * 1024)?;
    let recipe = import_parakeet_preprocessing(checkpoint)?;
    let limits = AudioDecodeLimits {
        max_decoded_bytes: NonZeroUsize::new(4 * 1024 * 1024).unwrap(),
        ..AudioDecodeLimits::APPLICATION_POLICY
    };
    let features = AudioProgram::from_program(&recipe)?.run(&[&waveform], limits)?;
    let [mel, valid] = features.as_slice() else {
        anyhow::bail!("expected Parakeet mel features and their validity mask");
    };
    let [1, bins, frames] = mel.shape.as_slice() else {
        anyhow::bail!("expected one mel-major row, got {:?}", mel.shape);
    };
    let (bins, frames) = (usize::try_from(*bins)?, usize::try_from(*frames)?);
    ensure!(
        frames <= 3000,
        "Parakeet input has {frames} frames; split it into clips of at most 3000 frames"
    );
    let (AudioTensorData::Fp32(mel), AudioTensorData::Int64(valid)) = (&mel.data, &valid.data)
    else {
        anyhow::bail!("unexpected Parakeet preprocessing output types");
    };
    ensure!(
        bins.checked_mul(frames) == Some(mel.len())
            && valid.len() == frames
            && valid.iter().all(|&value| matches!(value, 0 | 1)),
        "Parakeet preprocessing returned inconsistent feature or validity data; check the processor recipe"
    );
    let prepared: Vec<_> = (0..frames)
        .flat_map(|frame| (0..bins).map(move |bin| mel[bin * frames + frame]))
        .collect();
    let input = Tensor::from_f32(&[1, frames, bins], &prepared)?;
    let mask = valid
        .iter()
        .map(|&value| u8::from(value == 1))
        .collect::<Vec<_>>();
    let mask = Tensor::from_raw(DataType::Bool, vec![1, frames], &mask)?;
    let tokenizer_path = checkpoint.join("tokenizer.json");
    let tokenizer = Tokenizer::from_json_bytes(
        &read_bounded(&tokenizer_path, 16 * 1024 * 1024)?,
        &tokenizer_path.display().to_string(),
    )?;
    let admission = MappingBudget(Arc::new(AtomicU64::new(4 * 1024 * 1024 * 1024)));
    let imported =
        import_parakeet_ctc_checkpoint(checkpoint, Arc::new(admission), ImportOptions::default())?;
    let mut session = InferenceSession::builder()
        .model_graph(imported.graph, imported.weights)
        .execution_provider(cpu_allocator())
        .build()?;
    let outputs = session.run(&[("input_features", &input), ("attention_mask", &mask)])?;
    let [logits, mask] = outputs.as_slice() else {
        anyhow::bail!("expected Parakeet CTC logits and their output mask");
    };
    println!(
        "{}",
        tokenizer.decode(&greedy(logits, mask, imported.blank_token_id)?)?
    );
    Ok(())
}

fn main() -> Result<()> {
    std::thread::Builder::new()
        .name("parakeet-ctc".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(run)
        .context("start the Parakeet CTC worker")?
        .join()
        .map_err(|_| anyhow::anyhow!("Parakeet CTC worker panicked"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_collapses_before_removing_blanks_and_ignores_padding() {
        let logits = Tensor::from_f32(
            &[1, 6, 2],
            &[2., 0., 2., 0., 0., 2., 2., 0., 0., 2., f32::NAN, 1.],
        )
        .unwrap();
        let make_mask = |values: [i32; 6]| {
            Tensor::from_raw(
                DataType::Int32,
                vec![1, 6],
                &values
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        assert_eq!(
            greedy(&logits, &make_mask([1, 1, 1, 1, 0, 0]), 1).unwrap(),
            [0, 0]
        );
        assert!(
            greedy(&logits, &make_mask([1, 1, 0, 1, 0, 0]), 1)
                .unwrap_err()
                .to_string()
                .contains("valid prefix")
        );
    }
}

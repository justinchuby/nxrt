use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_model_io::Tokenizer;
use nxrt_preprocess::audio::{AudioDecodeLimits, AudioProgram, AudioTensorData};
use nxrt_session::Tensor;
use onnx_transformers_importer::import_parakeet_preprocessing;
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

pub fn mapping_admission() -> Arc<dyn ExternalMappingAdmission> {
    Arc::new(MappingBudget(Arc::new(AtomicU64::new(
        4 * 1024 * 1024 * 1024,
    ))))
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

pub fn tokenizer(checkpoint: &Path) -> Result<Tokenizer> {
    let path = checkpoint.join("tokenizer.json");
    Ok(Tokenizer::from_json_bytes(
        &read_bounded(&path, 16 * 1024 * 1024)?,
        &path.display().to_string(),
    )?)
}

pub fn preprocess(checkpoint: &Path, clip: &Path) -> Result<(Tensor, Tensor)> {
    let waveform = read_bounded(clip, 8 * 1024 * 1024)?;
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
    Ok((input, mask))
}

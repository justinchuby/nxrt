//! Compare top-k log probabilities without sharing the Native reduction.
#[path = "reference.rs"]
mod reference;
use anyhow::{Context, Result, ensure};
use nxrt_engine::{Engine, EngineConfig, GenerateRequest, NativeDecodeDevice};
use std::path::Path;

pub struct Observation {
    pub token_ids: Vec<u32>,
    pub top: Vec<Vec<(u32, f32)>>,
}

pub fn generate(
    dir: &Path,
    native: Option<NativeDecodeDevice>,
    request: GenerateRequest,
) -> Result<Observation> {
    if let Some(device) = native {
        let mut engine = Engine::from_dir(
            dir,
            EngineConfig {
                native_device: Some(device),
                ..Default::default()
            },
        )?;
        let result = engine.generate(request)?;
        let top = result
            .logprobs
            .iter()
            .flat_map(|scores| scores.iter().map(|row| row.top().iter().collect()))
            .collect();
        return Ok(Observation {
            token_ids: result.token_ids.to_vec(),
            top,
        });
    }
    let mut top = Vec::new();
    let count = request.options.top_logprobs.unwrap_or(0);
    let token_ids = reference::Oracle::open(dir)?.greedy(
        request.prompt,
        request.options.max_new_tokens,
        |value| {
            if count == 0 {
                return Ok(());
            }
            let width = usize::try_from(
                *value
                    .shape()
                    .last()
                    .context("missing vocabulary dimension")?,
            )?;
            let data = value.to_vec_f32_lossy()?;
            ensure!(
                width > 0 && data.len().is_multiple_of(width),
                "invalid logits"
            );
            let row = data.rchunks_exact(width).next().context("missing logits")?;
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let normalizer = row
                .iter()
                .map(|&x| f64::from(x - max).exp())
                .sum::<f64>()
                .ln() as f32;
            let mut ranked = row
                .iter()
                .enumerate()
                .map(|(i, x)| (i as u32, x - max - normalizer))
                .collect::<Vec<_>>();
            ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            ranked.truncate(count);
            top.push(ranked);
            Ok(())
        },
    )?;
    Ok(Observation { token_ids, top })
}

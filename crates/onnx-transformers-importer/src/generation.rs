//! Resolve local causal generation defaults before portable assembly.
use super::{CONFIG, read_checkpoint_metadata};
use anyhow::{Context, Result, ensure};
use nxrt_mobius::assembly::program::DecoderAssets;
use serde::Deserialize;
use serde_json::json;
use std::path::Path;

#[derive(Deserialize)]
#[serde(untagged)]
enum Stops {
    One(u32),
    Many(Vec<u32>),
}
#[derive(Deserialize)]
struct Defaults {
    eos_token_id: Option<Stops>,
    do_sample: Option<bool>,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    repetition_penalty: Option<f32>,
    num_beams: Option<usize>,
}
pub(super) fn assets(directory: &Path) -> Result<DecoderAssets> {
    let read = |name: &str| -> Result<Defaults> {
        serde_json::from_slice(&read_checkpoint_metadata(directory, name, 1024 * 1024)?)
            .with_context(|| format!("read generation settings in {name}"))
    };
    let settings = "generation_config.json";
    let mut c = read(CONFIG)?;
    if directory.join(settings).try_exists()? {
        let override_config = read(settings)?;
        c = Defaults {
            eos_token_id: override_config.eos_token_id.or(c.eos_token_id),
            ..override_config
        };
    }
    let stop_ids = match c
        .eos_token_id
        .context("declare eos_token_id in the generation or model configuration")?
    {
        Stops::One(id) => vec![id],
        Stops::Many(ids) => ids,
    };
    ensure!(
        c.num_beams.unwrap_or(1) == 1,
        "beam generation requires a separate driver"
    );
    let mut stages = Vec::new();
    if let Some(r) = c.repetition_penalty {
        ensure!(r.is_finite() && r > 0., "invalid repetition_penalty");
        stages.push(json!({"penalties":{"repetition":r,"frequency":0,"presence":0}}));
    }
    let select = if c.do_sample.unwrap_or(false) {
        let t = c.temperature.unwrap_or(1.);
        let p = c.top_p.unwrap_or(1.);
        ensure!(
            t.is_finite() && t > 0. && (0.0..=1.).contains(&p),
            "supply positive sampling temperature and top_p in [0,1]"
        );
        stages.extend([
            json!({"temperature":t}),
            json!({"top_k":c.top_k.unwrap_or(50)}),
            json!({"top_p":p}),
        ]);
        "categorical"
    } else {
        "greedy"
    };
    let tokenizer = read_checkpoint_metadata(directory, "tokenizer.json", 128 * 1024 * 1024)
        .context("include tokenizer.json for package generation, or export only the graph")?;
    Ok(DecoderAssets {
        tokenizer: tokenizer.into(),
        stop_ids,
        add_special: true,
        parse_special: true,
        sampling: json!({"select":select,"stages":stages}),
    })
}

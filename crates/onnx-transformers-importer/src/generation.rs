//! Resolve local causal generation defaults before portable assembly.
use super::{CONFIG, read_checkpoint_metadata};
use anyhow::{Context, Result, ensure};
use nxrt_mobius::assembly::program::{DecoderAssets, DecoderChat};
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
        chat: chat(directory)?,
        tokenizer: tokenizer.into(),
        stop_ids,
        add_special: true,
        parse_special: true,
        sampling: json!({"select":select,"stages":stages}),
    })
}

/// Read only confined checkpoint members. Separate files override embedded
/// templates, as in the directory reader.
fn chat(directory: &Path) -> Result<Option<DecoderChat>> {
    use serde_json::Value;
    let read = |name: &str| -> Result<Option<String>> {
        if !directory.join(name).try_exists()? {
            return Ok(None);
        }
        let bytes = read_checkpoint_metadata(directory, name, 4 * 1024 * 1024)?;
        Ok(Some(
            String::from_utf8(bytes).with_context(|| format!("use UTF-8 for {name}"))?,
        ))
    };
    let config: Value = read("tokenizer_config.json")?
        .map(|s| serde_json::from_str(&s))
        .transpose()
        .context("parse tokenizer_config.json for chat export")?
        .unwrap_or(Value::Null);
    ensure!(
        config.is_null() || config.is_object(),
        "tokenizer_config.json must contain an object"
    );
    let base = read("chat_template.jinja")?;
    let named = read("chat_templates/default.jinja")?;
    ensure!(
        base.is_none() || named.is_none(),
        "duplicate default chat template, keep one of chat_template.jinja and chat_templates/default.jinja"
    );
    let mut template = base.or(named);
    let mut tool_template = read("chat_templates/tool_use.jinja")?;
    if template.is_none() && tool_template.is_none() {
        let invalid = "tokenizer_config.json chat_template needs a Jinja string or named default/tool_use sources";
        let mut named = std::collections::BTreeMap::new();
        match &config["chat_template"] {
            Value::Null => return Ok(None),
            Value::String(text) if text.is_empty() => return Ok(None),
            Value::String(text) => template = Some(text.clone()),
            Value::Object(map) => {
                for (name, source) in map {
                    ensure!(!name.trim().is_empty(), "{invalid}");
                    named.insert(name.as_str(), source.as_str().context(invalid)?);
                }
            }
            Value::Array(entries) => {
                for entry in entries {
                    let name = entry["name"].as_str().context(invalid)?;
                    ensure!(!name.trim().is_empty(), "{invalid}");
                    let source = entry["template"].as_str().context(invalid)?;
                    ensure!(
                        named.insert(name, source).is_none(),
                        "duplicate chat_template {name:?}, supply one source per name"
                    );
                }
            }
            _ => anyhow::bail!("{invalid}"),
        }
        if template.is_none() {
            template = named.get("default").map(|s| s.to_string());
            tool_template = named.get("tool_use").map(|s| s.to_string());
            ensure!(template.is_some() || tool_template.is_some(), "{invalid}");
        }
    }
    let boundary = |name: &str| -> Result<Option<String>> {
        let value = &config[name];
        if value.is_null() {
            return Ok(None);
        }
        let text = value
            .as_str()
            .or_else(|| value["content"].as_str())
            .with_context(|| {
                format!("tokenizer_config.json {name}: supply a string or token content")
            })?;
        Ok(Some(text.to_owned()))
    };
    Ok(Some(DecoderChat {
        template: template
            .or_else(|| tool_template.clone())
            .context("supply a default chat template")?,
        tool_template,
        bos_token: boundary("bos_token")?,
        eos_token: boundary("eos_token")?,
    }))
}

#[test]
fn chat_members_are_explicit_and_override_embedded_defaults() -> Result<()> {
    let root = tempfile::tempdir()?;
    let dir = root.path();
    assert!(chat(dir)?.is_none());
    let config = dir.join("tokenizer_config.json");
    std::fs::write(
        &config,
        json!({"chat_template": [
            {"name":"default", "template":"a"}, {"name":"default", "template":"b"}
        ]})
        .to_string(),
    )?;
    assert!(chat(dir).err().unwrap().to_string().contains("duplicate"));
    std::fs::write(
        &config,
        json!({"chat_template":"embedded", "eos_token":{"content":"end"}}).to_string(),
    )?;
    assert_eq!(chat(dir)?.unwrap().template, "embedded");
    std::fs::create_dir(dir.join("chat_templates"))?;
    std::fs::write(dir.join("chat_templates/default.jinja"), "standalone")?;
    std::fs::write(dir.join("chat_templates/tool_use.jinja"), "tools")?;
    let selected = chat(dir)?.unwrap();
    assert_eq!(selected.template, "standalone");
    assert_eq!(selected.tool_template.as_deref(), Some("tools"));
    assert_eq!(selected.eos_token.as_deref(), Some("end"));
    std::fs::write(dir.join("chat_template.jinja"), "ambiguous")?;
    assert!(chat(dir).err().unwrap().to_string().contains("duplicate"));
    Ok(())
}

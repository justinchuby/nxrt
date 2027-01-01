//! Only a recognized contract gives a parameter the meaning of a file.
//! These projections read its resource fields independently of driver availability.
use super::{check::error, *};
use crate::MetadataError;
use serde::de::value::MapDeserializer;

#[derive(Deserialize)]
struct GenerationFiles {
    tokenizer: String,
    chat: Option<generation::Chat>,
}
#[derive(Deserialize)]
struct SpeculationFiles {
    vocabulary: Option<Mapping>,
    shared_weight: Option<String>,
}
#[derive(Deserialize)]
struct Mapping {
    artifact: Option<String>,
}
#[derive(Deserialize)]
struct Tokenizer {
    tokenizer: String,
}
#[derive(Deserialize)]
struct TextAssembly {
    tokenizer: String,
    processor: String,
}
#[derive(Deserialize)]
struct Tokens {
    tokens: String,
}
#[derive(Deserialize)]
struct Characters {
    vocabulary: String,
}
#[derive(Deserialize)]
struct Classifier {
    labels: Option<Labels>,
}
#[derive(Deserialize)]
struct Labels {
    path: String,
}
#[derive(Deserialize)]
struct Speech {
    tokenizer: String,
    alignment: Option<Tokenizer>,
}
#[derive(Deserialize)]
struct TokenPolicy {
    tokenizer: TokenizerFiles,
}
#[derive(Deserialize)]
struct TokenizerFiles {
    artifacts: Vec<File>,
}
#[derive(Deserialize)]
struct File {
    location: String,
}
#[derive(Deserialize)]
struct Overlay {
    artifacts: Names<Adapter>,
}
#[derive(Deserialize)]
struct Adapter {
    weights: Vec<Weight>,
}
#[derive(Deserialize)]
struct Weight {
    location: String,
    config_location: Option<String>,
}

pub(super) fn decode<T: serde::de::DeserializeOwned>(
    p: &Parameters,
    field: &str,
) -> Result<T, MetadataError> {
    T::deserialize(MapDeserializer::<_, serde_json::Error>::new(
        p.iter().map(|(k, v)| (k.as_str(), v)),
    ))
    .map_err(|e| {
        error(format!(
            "{field}: supply the contract's asset parameters ({e})"
        ))
    })
}

pub(super) fn collect(doc: &Document) -> Result<Names<String>, MetadataError> {
    let mut files = Names::new();
    let mut add = |name: String, field: String| -> Result<(), MetadataError> {
        if !crate::schema::is_package_artifact_path(&name) {
            return Err(error(format!(
                "{field}: use a package-relative asset path without traversal, got {name:?}"
            )));
        }
        files.entry(name).or_insert(field);
        Ok(())
    };
    let empty = Parameters::new();
    for (key, view) in &doc.interfaces {
        let p = view.parameters.as_ref().unwrap_or(&empty);
        let field = format!("interfaces.{key}.parameters");
        match view.contract.as_deref() {
            Some(SPECULATION) => {
                let files = decode::<SpeculationFiles>(p, &field)?;
                if let Some(mapping) = files.vocabulary.and_then(|v| v.artifact) {
                    add(mapping, format!("{field}.vocabulary.artifact"))?;
                }
                if let Some(weight) = files.shared_weight {
                    add(weight, format!("{field}.shared_weight"))?;
                }
            }
            Some(generation::CONTRACT) => {
                let files = decode::<GenerationFiles>(p, &field)?;
                add(files.tokenizer, format!("{field}.tokenizer"))?;
                if let Some(chat) = files.chat {
                    add(chat.template, format!("{field}.chat.template"))?;
                    if let Some(tool) = chat.tool_template {
                        add(tool, format!("{field}.chat.tool_template"))?;
                    }
                }
            }
            Some(prompts::CONTRACT) => {
                add(
                    decode::<Tokenizer>(p, &field)?.tokenizer,
                    format!("{field}.tokenizer"),
                )?;
            }
            Some("pkg.nxrt.text.assembly@1") => {
                let files = decode::<TextAssembly>(p, &field)?;
                add(files.tokenizer, format!("{field}.tokenizer"))?;
                add(files.processor, format!("{field}.processor"))?;
            }
            Some(text_decision::CONTRACT) => {
                let binding = decode::<text_decision::TextDecision>(p, &field)?;
                binding.validate(view, &doc.programs, &field)?;
                add(binding.tokenizer, format!("{field}.tokenizer"))?;
            }
            Some(embedding::CONTRACT) => {
                let binding = decode::<embedding::Embedding>(p, &field)?;
                binding.validate(doc, view, &field)?;
                add(binding.tokenizer, format!("{field}.tokenizer"))?;
            }
            Some("pkg.nxrt.text.entailment@1") => {
                add(
                    decode::<Tokenizer>(p, &field)?.tokenizer,
                    format!("{field}.tokenizer"),
                )?;
            }
            Some("pkg.nxrt.speech.ctc@1" | "pkg.nxrt.speech.transducer@1") => {
                add(
                    decode::<Tokens>(p, &field)?.tokens,
                    format!("{field}.tokens"),
                )?;
            }
            Some("pkg.nxrt.synthesis.characters@1") => {
                add(
                    decode::<Characters>(p, &field)?.vocabulary,
                    format!("{field}.vocabulary"),
                )?;
            }
            Some("pkg.nxrt.classification@1") => {
                if let Some(labels) = decode::<Classifier>(p, &field)?.labels {
                    add(labels.path, format!("{field}.labels.path"))?;
                }
            }
            Some("pkg.nxrt.speech.encoder_decoder@1") => {
                let speech = decode::<Speech>(p, &field)?;
                add(speech.tokenizer, format!("{field}.tokenizer"))?;
                if let Some(alignment) = speech.alignment {
                    add(alignment.tokenizer, format!("{field}.alignment.tokenizer"))?;
                }
            }
            Some(endpoints::TOOLS) => add(
                endpoints::tools(doc, view, p, &field)?,
                format!("{field}.tokenizer"),
            )?,
            Some(endpoints::DECISION_SET) => {
                for (i, file) in endpoints::decision(doc, view, p, &field)?
                    .artifacts
                    .into_iter()
                    .enumerate()
                {
                    add(
                        file.location,
                        format!("{field}.tokenizer.artifacts[{i}].location"),
                    )?;
                }
            }
            _ => {}
        }
    }
    for (key, component) in &doc.components {
        let Component::Host {
            host, parameters, ..
        } = component
        else {
            continue;
        };
        let field = format!("components.{key}.parameters");
        match host.as_str() {
            "onnx-genai.token-policy@1.0" => {
                let policy = decode::<TokenPolicy>(parameters, &field)?;
                for (i, file) in policy.tokenizer.artifacts.into_iter().enumerate() {
                    add(
                        file.location,
                        format!("{field}.tokenizer.artifacts[{i}].location"),
                    )?;
                }
            }
            "pkg.nxrt.adapter_overlay@1" => {
                for (id, adapter) in decode::<Overlay>(parameters, &field)?.artifacts {
                    for (i, w) in adapter.weights.into_iter().enumerate() {
                        let path = format!("{field}.artifacts.{id}.weights[{i}]");
                        add(w.location, format!("{path}.location"))?;
                        if let Some(config) = w.config_location {
                            add(config, format!("{path}.config_location"))?;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(files)
}

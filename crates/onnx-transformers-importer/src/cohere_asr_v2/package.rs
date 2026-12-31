//! Assemble a single audio epoch and its repeatable token step.
use super::*;
use nxrt_metadata::transcription::paired;
use nxrt_metadata::{MetadataBuilder, WorkflowBuilder, schema::*};
use nxrt_mobius::{
    assembly::{ModelArtifact, ModelAssembly, tensor_contract},
    models::normalized_cross_decoder::DecoderMemory,
};
use std::collections::BTreeMap;

/// Import original weights without a precision conversion. The root program
/// initializes a fresh audio epoch. "decode" borrows its immutable KV slots.
pub fn import_cohere_asr_v2_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ModelArtifact<WeightStore>> {
    let config = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let processor = read_checkpoint_metadata(directory, "processor_config.json", 1024 * 1024)?;
    let generation = read_checkpoint_metadata(directory, "generation_config.json", 1024 * 1024)?;
    let tokenizer = read_checkpoint_metadata(directory, "tokenizer.json", 32 * 1024 * 1024)?;
    let alignment = read_checkpoint_metadata(
        directory,
        "alignment_tokenizer/tokenizer.json",
        32 * 1024 * 1024,
    )?;
    let (facts, profile) = contract(
        &config,
        &processor,
        &generation,
        &tokenizer,
        &alignment,
        options.context_limit,
    )?;
    let ((decoder, dw), layers) = decoder::import_decoder(
        directory,
        admission.clone(),
        options,
        DecoderMemory::Prepared,
    )?;
    let (encoder, ew) = encoder::import_encoder(
        directory,
        admission,
        ImportOptions {
            context_limit: None,
            ..options
        },
        encoder::EncoderTask::Paired(&layers),
    )?;
    use nxrt_mobius::models::normalized_cross_decoder::build_kv_commit;
    #[derive(Deserialize)]
    struct Geometry {
        num_attention_heads: NonZeroUsize,
        num_key_value_heads: NonZeroUsize,
        head_dim: NonZeroUsize,
        num_hidden_layers: NonZeroUsize,
    }
    #[derive(Deserialize)]
    struct Layout {
        decoder_config: Geometry,
    }
    let g = serde_json::from_slice::<Layout>(&config)?.decoder_config;
    let memory = build_kv_commit(
        g.num_hidden_layers,
        g.num_attention_heads,
        g.head_dim,
        options.graph_limits,
    )?;
    let append = build_kv_commit(
        g.num_hidden_layers,
        g.num_key_value_heads,
        g.head_dim,
        options.graph_limits,
    )?;
    let mut encode = program(
        "encoder",
        &encoder,
        "prepare",
        memory.graph(),
        layers.len(),
        false,
    )?;
    let mut decode = program(
        "decoder",
        decoder.graph(),
        "append",
        append.graph(),
        layers.len(),
        true,
    )?;
    encode
        .components
        .extend(std::mem::take(&mut decode.components));
    profile
        .validate_programs(
            &encode,
            &decode,
            facts
                .vocab_size
                .context("speech tokenizer needs a vocabulary")?,
        )
        .map_err(anyhow::Error::msg)?;
    let metadata = MetadataBuilder::new()
        .workflow(encode)
        .additional_workflow("decode", decode)
        .package(PackageFacts {
            tokenizer: Some(facts),
            ..Default::default()
        })
        .ignorable_extension(
            paired::ID,
            paired::VERSION,
            serde_json::from_value(serde_json::to_value(profile)?)?,
        )
        .build()?;
    Ok(ModelAssembly::new(
        "encoder",
        ComponentArtifact::from_graph(encoder),
        ew.clone(),
    )
    .component("prepare", memory, ew)?
    .component("append", append, dw.clone())?
    .component("decoder", decoder, dw)?
    .asset("tokenizer.json", tokenizer.into())?
    .asset("alignment_tokenizer.json", alignment.into())?
    .metadata(metadata)?
    .finish()?)
}

fn program(
    id: &str,
    graph: &Graph,
    writer: &str,
    commit: &Graph,
    depth: usize,
    decode: bool,
) -> Result<WorkflowSpec> {
    let mut builder = WorkflowBuilder::new();
    let mut ports = ComponentPorts::default();
    let mut writes = ComponentPorts::default();
    let mut rows = BTreeMap::new();
    for &key in commit.inputs() {
        let value = commit.value(key);
        if value
            .declared_type
            .as_ref()
            .and_then(|t| t.opaque_type())
            .is_some()
        {
            continue;
        }
        let name = value.name.clone().context("unnamed commit input")?;
        let contract = tensor_contract(commit, key, BatchLayout::RequestAligned { axis: 0 })?;
        writes.inputs.insert(name.clone(), contract);
        rows.insert(name.clone(), format!("out.{name}"));
    }
    let mut inputs = BTreeMap::new();
    let mut outputs = BTreeMap::new();
    for (input, ids) in [(true, graph.inputs()), (false, graph.outputs())] {
        for &key in ids {
            let value = graph.value(key);
            if value
                .declared_type
                .as_ref()
                .and_then(|t| t.opaque_type())
                .is_some()
            {
                continue;
            }
            let name = value
                .name
                .clone()
                .context("speech workflow requires named graph ports")?;
            let contract = tensor_contract(graph, key, BatchLayout::RequestAligned { axis: 0 })?;
            if input {
                builder = builder.application_input(&name, &name, contract.clone());
                ports.inputs.insert(name.clone(), contract);
                inputs.insert(name.clone(), name);
            } else {
                if !rows.contains_key(&name) {
                    builder = builder.output(&name, WorkflowOutputRole::Tensor, contract.clone());
                }
                ports.outputs.insert(name.clone(), contract);
                outputs.insert(name.clone(), format!("out.{name}"));
            }
        }
    }
    let slots = |group: &str, write: bool| {
        let slots = (0..depth)
            .map(|i| {
                let mut bindings = BTreeMap::new();
                if decode {
                    bindings.insert(
                        id.into(),
                        OpaquePortBinding {
                            input: format!("{group}.{i}"),
                            successor: None,
                        },
                    );
                }
                if write {
                    bindings.insert(
                        writer.into(),
                        OpaquePortBinding {
                            input: format!("prior.{i}"),
                            successor: Some(format!("next.{i}")),
                        },
                    );
                }
                (
                    format!("{group}.{i}"),
                    OpaqueStateSlot {
                        value_type: QualifiedOpaqueType {
                            domain: nxrt_ir::state::DOMAIN.into(),
                            name: "KVCache".into(),
                        },
                        initializer: if write {
                            SlotInitializer::Empty
                        } else {
                            SlotInitializer::Required
                        },
                        bindings,
                    },
                )
            })
            .collect();
        StateGroupContract::new(OpaqueStateBinding { slots })
    };
    builder = builder.slot_group("audio", slots("memory", !decode));
    if decode {
        builder = builder.slot_group("text", slots("history", true));
    }
    builder = builder
        .onnx_component(id, format!("{id}.onnx"), ports)
        .onnx_component(writer, format!("{writer}.onnx"), writes)
        .invoke(id, inputs, outputs.clone())
        .invoke(writer, rows.clone(), Default::default());
    for (name, value) in outputs {
        if !rows.contains_key(&name) {
            builder = builder.emit(name, value, WorkflowEmitMode::Replace);
        }
    }
    Ok(builder.build()?)
}

#[derive(Deserialize)]
struct Vocabulary {
    model: Bpe,
}
#[derive(Deserialize)]
struct Bpe {
    r#type: String,
    vocab: BTreeMap<String, u32>,
}

fn contract(
    config: &[u8],
    processor: &[u8],
    generation: &[u8],
    tokenizer: &[u8],
    alignment: &[u8],
    limit: Option<NonZeroUsize>,
) -> Result<(TokenizerFacts, paired::Profile)> {
    use serde_json::{Value, json};
    let cfg: Value = serde_json::from_slice(config)?;
    let p: Value = serde_json::from_slice(processor)?;
    let g: Value = serde_json::from_slice(generation)?;
    let text = serde_json::from_slice::<Vocabulary>(tokenizer)
        .context("restore tokenizer.json BPE vocabulary")?
        .model;
    let align = serde_json::from_slice::<Vocabulary>(alignment)
        .context("restore alignment_tokenizer/tokenizer.json BPE vocabulary")?
        .model;
    let classes = cfg["decoder_config"]["vocab_size"]
        .as_u64()
        .context("declare decoder vocab_size")?;
    let width = cfg["alignment_head_config"]["vocab_size"]
        .as_u64()
        .context("declare alignment vocab_size")?;
    let blank = *align
        .vocab
        .get("▁")
        .context("alignment tokenizer is missing the word-start blank")?;
    ensure!(
        text.r#type == "BPE"
            && align.r#type == "BPE"
            && [&text, &align].iter().all(|v| v
                .vocab
                .values()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                == v.vocab.len())
            && text.vocab.len() as u64 == classes
            && text.vocab.values().all(|&x| u64::from(x) < classes)
            && u64::from(blank) + 1 == width
            && align.vocab.values().all(|&x| x <= blank),
        "restore matching text and alignment BPE inventories for their logit widths"
    );
    let id = |s: &str| {
        text.vocab
            .get(s)
            .copied()
            .with_context(|| format!("restore missing prompt token {s:?} in tokenizer.json"))
    };
    let eos = id("<|endoftext|>")?;
    let bos = id("<|startoftranscript|>")?;
    let pad = id("<pad>")?;
    let prefix = [id("▁")?, id("<|startofcontext|>")?, bos, id("<|pnc|>")?];
    for (name, expected) in [
        ("eos_token_id", eos),
        ("bos_token_id", bos),
        ("pad_token_id", pad),
        ("decoder_start_token_id", prefix[0]),
    ] {
        ensure!(
            cfg[name] == expected && g[name] == expected,
            "restore {name}={expected} in config.json and generation_config.json"
        );
    }
    ensure!(
        p["prompt_template"]
            == json!([
                "▁",
                "<|startofcontext|>",
                "<|startoftranscript|>",
                "<|pnc|>",
                "<|{transcript_mode}|>",
                "<|{language}|>"
            ])
            && p["processor_class"] == "CohereAsrV2Processor",
        "restore the supported v2 processor and prompt_template"
    );
    let features = &p["feature_extractor"];
    ensure!(
        cfg["dtype"] == "bfloat16"
            && features["feature_extractor_type"] == "CohereAsrFeatureExtractor"
            && features["padding_side"] == "right"
            && features["padding_value"] == 0.0
            && features["return_attention_mask"] == true,
        "expected the BF16 speech frontend with right zero padding and attention mask"
    );
    ensure!(
        g.get("do_sample").is_none_or(|x| x == false) && g.get("num_beams").is_none_or(|x| x == 1),
        "paired transcription currently supports greedy generation"
    );
    ensure!(
        features["feature_size"] == cfg["encoder_config"]["num_mel_bins"]
            && p["subsampling_factor"] == cfg["encoder_config"]["subsampling_factor"],
        "processor mel width and subsampling factor must match encoder_config"
    );
    let choices = |name: &str| -> Result<BTreeMap<String, u32>> {
        let values: Vec<String> =
            serde_json::from_value(p["prompt_slots"][name]["values"].clone())?;
        let mut map = BTreeMap::new();
        for v in values {
            ensure!(
                !v.is_empty() && map.insert(v.clone(), id(&format!("<|{v}|>"))?).is_none(),
                "supply distinct nonempty {name} choices"
            );
        }
        ensure!(!map.is_empty(), "declare {name} choices");
        Ok(map)
    };
    let languages = choices("language")?;
    let modes = choices("transcript_mode")?;
    let auto = p["prompt_slots"]["language"]["auto"]
        .as_str()
        .context("declare automatic language token")?;
    let default = p["prompt_slots"]["transcript_mode"]["default"]
        .as_str()
        .context("declare default transcript mode")?;
    ensure!(
        modes.contains_key(default),
        "default transcript mode {default} must be a declared choice"
    );
    let capacity = cfg["decoder_config"]["max_position_embeddings"]
        .as_u64()
        .context("supply decoder capacity")?
        .min(limit.map_or(u64::MAX, |n| n.get() as u64));
    let max_length = g["max_length"]
        .as_u64()
        .context("declare max_length in generation_config.json")?
        .min(capacity);
    ensure!(
        max_length > 6,
        "max_length must allow generation after the six prompt tokens"
    );
    // Only source-neutral signal processing semantics travel with the package.
    // Deliberately disable stochastic dither for deterministic re-encoding.
    let profile = paired::Profile {
        frontend: paired::Frontend {
            feature_size: serde_json::from_value(features["feature_size"].clone())?,
            sampling_rate: serde_json::from_value(features["sampling_rate"].clone())?,
            n_fft: serde_json::from_value(features["n_fft"].clone())?,
            win_length: serde_json::from_value(features["win_length"].clone())?,
            hop_length: serde_json::from_value(features["hop_length"].clone())?,
            preemphasis: serde_json::from_value(features["preemphasis"].clone())?,
            max_audio_clip_s: serde_json::from_value(features["max_audio_clip_s"].clone())?,
            overlap_chunk_second: serde_json::from_value(features["overlap_chunk_second"].clone())?,
            analysis: paired::ANALYSIS.into(),
            normalization: paired::NORMALIZATION.into(),
            dither: 0.,
        },
        subsampling_factor: serde_json::from_value(p["subsampling_factor"].clone())?,
        prompt_prefix: prefix,
        languages,
        auto_language: id(&format!("<|{auto}|>"))?,
        modes,
        default_mode: default.into(),
        no_speech: id("<|nospeech|>")?,
        max_length: max_length.try_into()?,
        context_capacity: capacity.try_into()?,
        decode_program: "decode".into(),
        alignment: paired::Alignment {
            component: "encoder".into(),
            tokenizer: "alignment_tokenizer.json".into(),
            blank,
            classes: width.try_into()?,
            window_frames: serde_json::from_value(p["word_boundary_window_frames"].clone())?,
            penalty: serde_json::from_value(p["word_boundary_penalty"].clone())?,
            min_duration_frames: serde_json::from_value(
                p["word_boundary_min_duration_frames"].clone(),
            )?,
        },
        epoch: paired::Epoch::Slots {
            immutable_group: "audio".into(),
            append_group: "text".into(),
            mask: "output_attention_mask".into(),
        },
    };
    profile
        .validate(text.vocab.len(), eos)
        .map_err(anyhow::Error::msg)?;
    Ok((
        TokenizerFacts {
            algorithm: Some("bpe".into()),
            vocab_size: Some(text.vocab.len()),
            byte_level: false,
            artifacts: vec![
                TokenizerArtifact {
                    location: "tokenizer.json".into(),
                    format: Default::default(),
                },
                TokenizerArtifact {
                    location: profile.alignment.tokenizer.clone(),
                    format: Default::default(),
                },
            ],
            special_tokens: Some(TokenFacts {
                pad_token_id: Some(pad),
                bos_token_id: Some(bos),
                eos_token_id: vec![eos],
                ..Default::default()
            }),
        },
        profile,
    ))
}

pub(super) fn export(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    graph_limits: nxrt_mobius::builder::Limits,
    _: &[u8],
    target: crate::ExportTarget<'_>,
) -> Result<crate::CheckpointExport> {
    ensure!(
        matches!(target, crate::ExportTarget::Package(_)),
        "Cohere ASR v2 needs encoder, decoder and state programs together. Use --package-dir or import individual components explicitly"
    );
    Ok(crate::CheckpointExport::Assembly(Box::new(
        import_cohere_asr_v2_checkpoint(
            directory,
            admission,
            ImportOptions {
                graph_limits,
                ..Default::default()
            },
        )?,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn prompt_and_alignment_are_bound_to_their_own_vocabularies() -> Result<()> {
        let mut cfg = json!({"dtype":"bfloat16","encoder_config":{"num_mel_bins":128,"subsampling_factor":8},"decoder_config":{"vocab_size":10,"max_position_embeddings":4096},"alignment_head_config":{"vocab_size":3}});
        let generation = json!({"bos_token_id":4,"eos_token_id":3,"pad_token_id":2,"decoder_start_token_id":0,"max_length":512});
        for k in [
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "decoder_start_token_id",
        ] {
            cfg[k] = generation[k].clone();
        }
        let mut proc = json!({
        "processor_class":"CohereAsrV2Processor","subsampling_factor":8,"word_boundary_window_frames":48,"word_boundary_penalty":0.05,"word_boundary_min_duration_frames":6,
        "prompt_template":["▁","<|startofcontext|>","<|startoftranscript|>","<|pnc|>","<|{transcript_mode}|>","<|{language}|>"],
        "prompt_slots":{"language":{"values":["ja"],"auto":"unklang"},"transcript_mode":{"values":["clean"],"default":"clean"}},
        "feature_extractor":{"feature_extractor_type":"CohereAsrFeatureExtractor","feature_size":128,"n_fft":512,"win_length":400,"hop_length":160,"padding_side":"right","padding_value":0.0,"return_attention_mask":true,"preemphasis":0.97,"sampling_rate":16000,"max_audio_clip_s":35,"overlap_chunk_second":5}
        });
        let text = json!({"model":{"type":"BPE","vocab":{"▁":0,"<|nospeech|>":1,"<pad>":2,"<|endoftext|>":3,"<|startoftranscript|>":4,"<|pnc|>":5,"<|clean|>":6,"<|startofcontext|>":7,"<|ja|>":8,"<|unklang|>":9}}});
        let mut align = json!({"model":{"type":"BPE","vocab":{"a":0,"b":1,"▁":2}}});
        let admit = |proc: &serde_json::Value, align: &serde_json::Value, limit| {
            contract(
                &serde_json::to_vec(&cfg)?,
                &serde_json::to_vec(proc)?,
                &serde_json::to_vec(&generation)?,
                &serde_json::to_vec(&text)?,
                &serde_json::to_vec(align)?,
                NonZeroUsize::new(limit),
            )
        };
        let (_, p) = admit(&proc, &align, 64)?;
        assert_eq!(p.prompt_prefix, [0, 7, 4, 5]);
        assert_eq!(p.languages["ja"], 8);
        assert_eq!(p.max_length, 64);
        assert_eq!(p.required_capacity(), 438);
        assert_eq!(p.alignment.blank, 2);
        assert!(admit(&proc, &align, 6).is_err());
        proc["feature_extractor"]["sampling_rate"] = json!(0);
        assert!(admit(&proc, &align, 64).is_err());
        proc["feature_extractor"]["sampling_rate"] = json!(16000);
        align["model"]["vocab"]["▁"] = json!(1);
        assert!(admit(&proc, &align, 64).is_err());
        Ok(())
    }
}

//! Compile the declared tokenizer assets. Tokenization stays at the application boundary.
mod sentencepiece;
use super::*;
use serde_json::json;
use std::collections::BTreeSet;

fn token<'a>(cfg: &'a Value, key: &str) -> Result<&'a str> {
    let v = &cfg[key];
    v.as_str()
        .or_else(|| v["content"].as_str())
        .with_context(|| format!("expected a {key} token string or AddedToken"))
}

fn clip(root: &Path, cfg: &Value, limits: Limits, vocab_size: u64) -> Result<(Value, u32, String)> {
    ensure!(
        cfg["do_lower_case"] == true && cfg["add_prefix_space"] == false,
        "expected lowercase CLIP byte BPE without a prefix space"
    );
    let serialized = root.join("tokenizer.json");
    let mut backend = if cfg["backend"] == "tokenizers" || !root.join("vocab.json").try_exists()? {
        Some(read_json::<Value>(&serialized, limits)?)
    } else {
        None
    };
    let vocab: BTreeMap<String, u32> = if let Some(doc) = &mut backend {
        ensure!(doc["model"]["type"] == "BPE", "expected CLIP byte BPE");
        serde_json::from_value(doc["model"]["vocab"].take()).context("invalid CLIP vocabulary")?
    } else {
        read_json(&root.join("vocab.json"), limits)?
    };
    let ids = vocab.values().copied().collect::<BTreeSet<_>>();
    ensure!(
        vocab.len() == ids.len()
            && ids.last().is_some_and(|&id| u64::from(id) < vocab_size)
            && ids.iter().copied().eq(0..u32::try_from(ids.len())?),
        "CLIP token ids must be contiguous and fit the embedding table"
    );
    let bos = token(cfg, "bos_token")?;
    let eos = token(cfg, "eos_token")?;
    let pad = token(cfg, "pad_token")?;
    ensure!(
        bos == "<|startoftext|>" && eos == "<|endoftext|>" && token(cfg, "unk_token")? == eos,
        "unsupported CLIP special token profile"
    );
    let id = |key: &str| {
        vocab
            .get(key)
            .copied()
            .with_context(|| format!("missing CLIP token {key}"))
    };
    let (start, end, padding) = (id(bos)?, id(eos)?, id(pad)?);
    let check_pair = |a: &str, b: &str| -> Result<()> {
        ensure!(
            vocab.contains_key(a)
                && vocab.contains_key(b)
                && vocab.contains_key(&format!("{a}{b}")),
            "merge pair {a:?} {b:?} disagrees with the CLIP vocabulary"
        );
        Ok(())
    };
    if let Some(mut doc) = backend {
        let processor = &doc["post_processor"];
        ensure!(
            processor["type"] == "RobertaProcessing"
                && processor["cls"] == json!([bos, start])
                && processor["sep"] == json!([eos, end])
                && doc["model"]["unk_token"] == eos
                && doc["model"]["end_of_word_suffix"] == "</w>"
                && doc["model"]["dropout"].is_null(),
            "unsupported CLIP BPE or special token processing"
        );
        for item in doc["added_tokens"]
            .as_array()
            .context("expected CLIP added tokens")?
        {
            let word = item["content"]
                .as_str()
                .context("invalid CLIP added token")?;
            ensure!(
                item["id"].as_u64() == Some(u64::from(id(word)?)),
                "inconsistent CLIP added token ID"
            );
        }
        for pair in doc["model"]["merges"]
            .as_array()
            .context("expected CLIP BPE merges")?
        {
            let (a, b) = if let Some(line) = pair.as_str() {
                line.split_once(' ').context("expected a CLIP merge pair")?
            } else {
                let Some([Value::String(a), Value::String(b)]) = pair.as_array().map(Vec::as_slice)
                else {
                    bail!("expected a CLIP merge pair")
                };
                (a.as_str(), b.as_str())
            };
            check_pair(a, b)?;
        }
        doc["model"]["vocab"] = serde_json::to_value(vocab)?;
        return Ok((doc, padding, pad.to_owned()));
    }
    let raw = read_bytes(&root.join("merges.txt"), limits)?;
    let mut lines = std::str::from_utf8(&raw)?.lines();
    ensure!(
        lines.next() == Some("#version: 0.2"),
        "unsupported CLIP merge table version"
    );
    let mut merges = Vec::new();
    for line in lines.filter(|l| !l.is_empty()) {
        let (a, b) = line.split_once(' ').context("expected a CLIP merge pair")?;
        check_pair(a, b)?;
        merges.push([a, b]);
    }
    let special = |(word, id)| json!({"id":id,"content":word,"single_word":false,"lstrip":false,"rstrip":false,"normalized":true,"special":true});
    let mut added = vec![special((bos, start)), special((eos, end))];
    if pad != eos && pad != bos {
        added.push(special((pad, padding)));
    }
    let doc = json!({
        "version":"1.0","added_tokens":added,
        "normalizer":{"type":"Sequence","normalizers":[{"type":"NFC"},{"type":"Replace","pattern":{"Regex":r"\s+"},"content":" "},{"type":"Lowercase"}]},
        "pre_tokenizer":{"type":"Sequence","pretokenizers":[
            {"type":"Split","pattern":{"Regex":r"'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"},"behavior":"Removed","invert":true},
            {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}]},
        "post_processor":{"type":"RobertaProcessing","sep":[eos,end],"cls":[bos,start],"trim_offsets":false,"add_prefix_space":false},
        "decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},
        "model":{"type":"BPE","dropout":null,"unk_token":eos,"continuing_subword_prefix":"","end_of_word_suffix":"</w>","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":vocab,"merges":merges}
    });
    Ok((doc, padding, pad.to_owned()))
}

pub(super) const T5_EOS: i64 = 1;

fn validate_t5<'a>(doc: &Value, config: &'a Value, vocab: u64) -> Result<&'a str> {
    let table = doc["model"]["vocab"]
        .as_array()
        .context("expected T5 unigram vocabulary")?;
    let pad = token(config, "pad_token")?;
    let eos = token(config, "eos_token")?;
    let processor = &doc["post_processor"];
    ensure!(
        table.get(T5_EOS as usize).is_some_and(|v| v[0] == eos)
            && processor["single"]
                == json!([
                    {"Sequence":{"id":"A","type_id":0}},
                    {"SpecialToken":{"id":eos,"type_id":0}}
                ])
            && processor["special_tokens"][eos]["ids"] == json!([T5_EOS])
            && processor["special_tokens"][eos]["tokens"] == json!([eos])
            && doc["model"]["type"] == "Unigram"
            && table.len() as u64 <= vocab
            && table.first().is_some_and(|v| v[0] == pad)
            && doc["post_processor"]["type"] == "TemplateProcessing"
            && doc["added_tokens"].as_array().is_some_and(|items| items
                .iter()
                .all(|x| x["id"].as_u64().is_some_and(|id| id < vocab))),
        "incompatible T5 tokenizer or vocabulary"
    );
    Ok(pad)
}

/// Bind the tokenizer to a request input independently of its package path.
pub(super) struct PromptTokenizer {
    pub file: &'static str,
    pub input: &'static str,
    pub component: &'static str,
    pub unigram: bool,
    pub vocab: usize,
    pub bytes: Vec<u8>,
}

impl Inventory {
    pub(super) fn tokenizers(
        &self,
        options: &TokenPipelineOptions,
    ) -> Result<Vec<PromptTokenizer>> {
        let limits = options.config_limits;
        let mut assets = Vec::new();
        for (role, encoder, file) in [
            (Role::Tokenizer, Role::TextEncoder, "tokenizer.json"),
            (
                Role::SecondTokenizer,
                Role::SecondTextEncoder,
                "tokenizer_2.json",
            ),
        ] {
            let Some(component) = self.components.get(&role) else {
                continue;
            };
            let root = component
                .config_path
                .parent()
                .context("missing tokenizer directory")?;
            let config = &component.config;
            let tower = &self.components[&encoder];
            let vocab = tower.dimension("vocab_size")?;
            let flow = role == Role::SecondTokenizer && self.pipeline == Pipeline::FluxPipeline;
            let length = if flow {
                options.t5_tokens.context("missing T5 context")?.get()
            } else {
                usize::try_from(tower.dimension("max_position_embeddings")?)?
            };
            let (input, component) = if role == Role::Tokenizer {
                ("input_ids", "clip")
            } else {
                ("input_ids_2", if flow { "t5" } else { "clip2" })
            };
            assets.push(PromptTokenizer {
                file,
                input,
                component,
                unigram: flow,
                vocab: usize::try_from(vocab)?,
                bytes: tokenizer_bytes(
                    root,
                    config,
                    limits,
                    vocab,
                    length,
                    if flow {
                        TokenizerMode::T5
                    } else {
                        TokenizerMode::Clip
                    },
                )?,
            });
        }
        Ok(assets)
    }
}

#[test]
fn t5_requires_trailing_eos_and_in_range_ids() -> Result<()> {
    let config = json!({"pad_token":"<pad>", "eos_token":"</s>"});
    let mut doc = json!({
        "model":{"type":"Unigram","vocab":[["<pad>",0],["</s>",0],["<unk>",0]]},
        "post_processor":{"type":"TemplateProcessing",
            "single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],
            "special_tokens":{"</s>":{"ids":[1],"tokens":["</s>"]}}},
        "added_tokens":[{"id":3}]
    });
    assert_eq!(validate_t5(&doc, &config, 4)?, "<pad>");
    assert!(validate_t5(&doc, &config, 3).is_err());
    doc["post_processor"]["special_tokens"]["</s>"]["ids"] = json!([2]);
    assert!(validate_t5(&doc, &config, 4).is_err());
    doc["post_processor"]["special_tokens"]["</s>"]["ids"] = json!([1]);
    doc["post_processor"]["single"]
        .as_array_mut()
        .unwrap()
        .reverse();
    assert!(validate_t5(&doc, &config, 4).is_err());
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TokenizerMode {
    Clip,
    T5,
    LowercaseT5,
}

pub(super) fn tokenizer_bytes(
    root: &Path,
    config: &Value,
    limits: Limits,
    vocab: u64,
    length: usize,
    mode: TokenizerMode,
) -> Result<Vec<u8>> {
    ensure!(
        (2..=1_048_576).contains(&length)
            && (config["model_max_length"]
                .as_u64()
                .is_some_and(|n| n >= length as u64)
                // Transformers uses int(1e30) for an unspecified context.
                // Never use that sentinel as a tensor dimension.
                || (mode!=TokenizerMode::Clip && config["model_max_length"].as_f64()==Some(1e30))),
        "tokenizer context is shorter than the requested input"
    );
    let (mut doc, pad_id, pad_token) = if mode != TokenizerMode::Clip {
        let serialized = root.join("tokenizer.json");
        let mut doc: Value = match fs::symlink_metadata(&serialized) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                sentencepiece::read(root, config, limits, vocab)?
            }
            _ => read_json(&serialized, limits)?,
        };
        // Transformers reconstructs a T5 Unigram backend with a word-boundary
        // marker even when the serialized backend omits its pre-tokenizer.
        // Preserve explicit preprocessing and legacy raw tokenizer exports.
        if config["backend"] == "tokenizers"
            && doc["pre_tokenizer"].is_null()
            && doc["normalizer"].is_null()
            && config["add_prefix_space"] != false
        {
            doc["pre_tokenizer"] = json!({"type":"Sequence","pretokenizers":[
                {"type":"WhitespaceSplit"},
                {"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true}
            ]});
        }
        // Match Diffusers clean_caption=False before the tokenizer's own normalizer.
        if mode == TokenizerMode::LowercaseT5 {
            let mut sequence = vec![
                json!({"type":"Lowercase"}),
                json!({"type":"Strip","strip_left":true,"strip_right":true}),
            ];
            if !doc["normalizer"].is_null() {
                sequence.push(doc["normalizer"].take());
            }
            doc["normalizer"] = json!({"type":"Sequence","normalizers":sequence});
        }
        let pad = validate_t5(&doc, config, vocab)?;
        (doc, 0, pad.to_owned())
    } else {
        clip(root, config, limits, vocab)?
    };
    doc["truncation"] =
        json!({"direction":"Right","max_length":length,"strategy":"LongestFirst","stride":0});
    doc["padding"] = json!({"strategy":{"Fixed":length},"direction":"Right","pad_to_multiple_of":null,"pad_id":pad_id,"pad_type_id":0,"pad_token":pad_token});
    Ok(serde_json::to_vec(&doc)?)
}

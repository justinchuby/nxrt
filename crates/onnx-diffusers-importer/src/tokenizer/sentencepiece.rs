//! Legacy T5 snapshots carry a SentencePiece ModelProto in place of tokenizer.json.
//! Translate the supported Unigram profile once, at package construction.
use super::*;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use prost::Message;

// Fields used from sentencepiece_model.proto. Training corpus and optimization
// parameters have no role in encoding.
#[derive(Message)]
struct Model {
    #[prost(message, repeated, tag = "1")]
    pieces: Vec<Piece>,
    #[prost(message, optional, tag = "2")]
    trainer: Option<Trainer>,
    #[prost(message, optional, tag = "3")]
    normalizer: Option<Normalizer>,
}
#[derive(Message)]
struct Piece {
    #[prost(string, tag = "1")]
    piece: String,
    #[prost(float, tag = "2")]
    score: f32,
    #[prost(int32, optional, tag = "3", default = "1")]
    kind: Option<i32>,
}
#[derive(Message)]
struct Trainer {
    #[prost(int32, optional, tag = "3", default = "1")]
    model_type: Option<i32>,
    #[prost(bool, tag = "24")]
    whitespace_suffix: bool,
    #[prost(bool, tag = "35")]
    byte_fallback: bool,
}
#[derive(Message)]
struct Normalizer {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(bytes, tag = "2")]
    chars: Vec<u8>,
    #[prost(bool, optional, tag = "3", default = "true")]
    prefix: Option<bool>,
    #[prost(bool, optional, tag = "4", default = "true")]
    collapse: Option<bool>,
    #[prost(bool, optional, tag = "5", default = "true")]
    escape: Option<bool>,
}

// The tokenizer indexes a double-array trie with a byte XOR, then uses
// leaf values as UTF-8 offsets. Check both before serializing untrusted data.
fn charsmap(bytes: &[u8]) -> Result<String> {
    let (header, data) = bytes
        .split_first_chunk::<4>()
        .context("missing normalization header")?;
    let n = u32::from_le_bytes(*header) as usize;
    ensure!(
        n > 0 && n.is_multiple_of(256 * 4) && n < data.len(),
        "invalid normalization trie size"
    );
    let (table, strings) = data.split_at(n);
    let text = std::str::from_utf8(strings)?;
    ensure!(text.ends_with('\0'), "unterminated normalization strings");
    let units = table.as_chunks::<4>().0;
    for (i, word) in units.iter().enumerate() {
        let v = u32::from_le_bytes(*word);
        if v >> 31 != 0 {
            ensure!(i != 0, "invalid root");
            continue;
        }
        // Bit 9 selects a byte offset or a 256-entry block offset.
        let offset = (v >> 10) << if v & 512 == 0 { 0 } else { 8 };
        let pos = i ^ offset as usize;
        let target = units
            .get(pos)
            .context("normalization trie offset outside table")?;
        if v & 256 != 0 {
            let leaf = u32::from_le_bytes(*target);
            let start = (leaf & 0x7fff_ffff) as usize;
            ensure!(
                leaf >> 31 == 1 && start < text.len() && text.is_char_boundary(start),
                "invalid normalization string offset"
            );
        }
    }
    Ok(STANDARD.encode(bytes))
}

pub(super) fn read(root: &Path, config: &Value, limits: Limits, vocab: u64) -> Result<Value> {
    ensure!(
        config["tokenizer_class"] == "T5Tokenizer"
            && ["legacy", "add_prefix_space"]
                .iter()
                .all(|key| config.get(key).is_none_or(|v| v == true))
            && config
                .get("sp_model_kwargs")
                .is_none_or(|v| v.as_object().is_some_and(|m| m.is_empty())),
        "expected deterministic legacy T5Tokenizer with a dummy prefix"
    );
    let bytes = read_bytes(&root.join("spiece.model"), limits)?;
    let model = Model::decode(bytes.as_slice()).context("invalid spiece.model")?;
    let trainer = model.trainer.context("missing SentencePiece trainer")?;
    let norm = model
        .normalizer
        .context("missing SentencePiece normalizer")?;
    ensure!(
        trainer.model_type() == 1
            && !trainer.whitespace_suffix
            && !trainer.byte_fallback
            && norm.prefix()
            && norm.collapse()
            && norm.escape(),
        "expected T5 Unigram with standard whitespace handling"
    );
    let normalizer = match norm.name.as_str() {
        "identity" if norm.chars.is_empty() => Value::Null,
        "nmt_nfkc" => json!({"type":"Precompiled","precompiled_charsmap":charsmap(&norm.chars)?}),
        _ => bail!("unsupported SentencePiece normalizer {}", norm.name),
    };
    let count = model.pieces.len();
    let extras = config["extra_ids"]
        .as_u64()
        .context("expected T5 extra_ids")?;
    ensure!(
        count >= 3
            && (count as u64)
                .checked_add(extras)
                .is_some_and(|total| total <= vocab && u32::try_from(total).is_ok()),
        "T5 vocabulary exceeds embeddings"
    );
    let specials = [
        token(config, "pad_token")?,
        token(config, "eos_token")?,
        token(config, "unk_token")?,
    ];
    let mut seen = BTreeSet::new();
    let mut table = Vec::with_capacity(count);
    for (i, p) in model.pieces.iter().enumerate() {
        let kind = match i {
            0 | 1 => 3,
            2 => 2,
            _ => 1,
        };
        ensure!(
            p.kind() == kind
                && p.score.is_finite()
                && !p.piece.is_empty()
                && seen.insert(p.piece.as_str())
                && specials.get(i).is_none_or(|s| *s == p.piece),
            "invalid T5 piece at {i}"
        );
        table.push(json!([p.piece, p.score]));
    }
    let mut added = vec![];
    let declared = config["added_tokens_decoder"]
        .as_object()
        .context("missing T5 added_tokens_decoder")?;
    ensure!(
        declared.len() as u64 == 3 + extras,
        "unexpected T5 added tokens"
    );
    for i in (0..3).chain(count..count + usize::try_from(extras)?) {
        let mut entry = declared
            .get(&i.to_string())
            .context("missing T5 special token")?
            .clone();
        let content = entry["content"]
            .as_str()
            .context("missing T5 special token text")?;
        ensure!(
            entry["special"] == true && entry["normalized"] == false,
            "expected unnormalized T5 special token"
        );
        if i < count {
            ensure!(content == specials[i], "T5 special token mismatch");
        } else {
            ensure!(
                content == format!("<extra_id_{}>", extras - 1 - (i - count) as u64)
                    && !seen.contains(content),
                "invalid T5 sentinel order"
            );
            table.push(json!([content, 0.]));
        }
        entry["id"] = json!(i);
        added.push(entry);
    }
    let eos = specials[1];
    let end = json!({"SpecialToken":{"id":eos,"type_id":0}});
    let a = json!({"Sequence":{"id":"A","type_id":0}});
    let space =
        json!({"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true});
    Ok(json!({
        "version":"1.0","added_tokens":added,"normalizer":normalizer,
        "pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"WhitespaceSplit"},space]},
        "post_processor":{"type":"TemplateProcessing","single":[a,end],"pair":[a,end,{"Sequence":{"id":"B","type_id":0}},end],
            "special_tokens":{(eos):{"id":eos,"ids":[1],"tokens":[eos]}}},
        "decoder":space,"model":{"type":"Unigram","unk_id":2,"vocab":table,"byte_fallback":false}
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_t5_ids_and_invalid_profiles() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("spiece.model");
        let words = ["<pad>", "</s>", "<unk>", "▁hello", "▁world", "▁東京", "▁"];
        let mut model = Model {
            pieces: words
                .iter()
                .enumerate()
                .map(|(i, s)| Piece {
                    piece: s.to_string(),
                    score: -(i as f32),
                    kind: Some([3, 3, 2, 1, 1, 1, 1][i]),
                })
                .collect(),
            trainer: Some(Trainer::default()),
            normalizer: Some(Normalizer {
                name: "identity".into(),
                ..Default::default()
            }),
        };
        let mut cfg = json!({"model_max_length":12,"tokenizer_class":"T5Tokenizer","pad_token":"<pad>","eos_token":"</s>","unk_token":"<unk>","extra_ids":2,"added_tokens_decoder":{}});
        for (id, content) in [
            (0, "<pad>"),
            (1, "</s>"),
            (2, "<unk>"),
            (7, "<extra_id_1>"),
            (8, "<extra_id_0>"),
        ] {
            cfg["added_tokens_decoder"][id.to_string()] = json!({"content":content,"special":true,"normalized":false,"single_word":false,"lstrip":false,"rstrip":false});
        }
        let compile = |cfg: &Value| {
            tokenizer_bytes(
                dir.path(),
                cfg,
                Limits::default(),
                9,
                6,
                TokenizerMode::LowercaseT5,
            )
        };
        fs::write(&path, model.encode_to_vec())?;
        let t = nxrt_model_io::Tokenizer::from_json_bytes(&compile(&cfg)?, "spiece.model")?;
        assert_eq!(t.encode_i64(" HELLO  world 東京 ")?, [3, 4, 5, 1, 0, 0]);
        assert_eq!(
            t.encode_i64("hello <extra_id_1> world")?,
            [3, 7, 4, 1, 0, 0]
        );
        assert_eq!(t.encode_i64("")?, [1, 0, 0, 0, 0, 0]);
        let serialized = dir.path().join("tokenizer.json");
        fs::write(&serialized, b"invalid")?;
        assert!(
            compile(&cfg).is_err(),
            "never bypass malformed tokenizer.json"
        );
        fs::remove_file(serialized)?;
        let mut swapped = cfg.clone();
        swapped["added_tokens_decoder"]["7"]["content"] = json!("<extra_id_0>");
        assert!(compile(&swapped).is_err());
        model.trainer.as_mut().unwrap().model_type = Some(2);
        fs::write(&path, model.encode_to_vec())?;
        assert!(compile(&cfg).is_err());
        model.pieces[3].score = f32::NAN;
        model.trainer = Some(Trainer::default());
        fs::write(&path, model.encode_to_vec())?;
        assert!(compile(&cfg).is_err());
        fs::write(&path, [0xff])?;
        assert!(compile(&cfg).is_err());
        Ok(())
    }

    #[test]
    fn normalization_table_requires_bounded_nodes_and_utf8_offsets() {
        let mut b = 1024u32.to_le_bytes().to_vec();
        b.resize(1028, 0);
        b.extend_from_slice("é\0".as_bytes());
        assert!(charsmap(&b).is_ok());
        b[4..8].copy_from_slice(&(256u32 << 10).to_le_bytes());
        assert!(charsmap(&b).is_err());
        b[4..8].copy_from_slice(&((1u32 << 10) | 256).to_le_bytes());
        b[8..12].copy_from_slice(&0x80000001u32.to_le_bytes());
        assert!(charsmap(&b).is_err());
        b[8..12].copy_from_slice(&0x80000000u32.to_le_bytes());
        assert!(charsmap(&b).is_ok());
        assert!(charsmap(&b[..14]).is_err());
    }
}

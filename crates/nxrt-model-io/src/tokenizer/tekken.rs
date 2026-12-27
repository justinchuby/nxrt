use super::base64;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;

#[derive(Deserialize)]
struct Asset {
    config: Config,
    vocab: Vec<Entry>,
}

#[derive(Deserialize)]
struct Config {
    version: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

#[derive(Deserialize)]
struct Entry {
    rank: usize,
    token_bytes: String,
}

/// Decode the original Tekken v7 byte vocabulary, omitting special tokens.
/// This is a decoder, not an encoder or a chat-template implementation.
pub struct TekkenDecoder {
    specials: usize,
    pieces: Vec<Vec<u8>>,
}

impl TekkenDecoder {
    /// Parse a caller-bounded original `tekken.json` asset.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let Asset { config, vocab } =
            serde_json::from_slice(bytes).context("read the original Tekken tokenizer JSON")?;
        ensure!(
            config.version == "v7",
            "Tekken decode supports v7, got {:?}; supply the original v7 tokenizer",
            config.version
        );
        let text_count = config.default_vocab_size
            .checked_sub(config.default_num_special_tokens)
            .filter(|&count| count > 0 && count <= vocab.len())
            .context("Tekken tokenizer has inconsistent vocabulary and special-token counts; restore the original tokenizer")?;
        let mut pieces = vec![Vec::new(); text_count];
        for entry in vocab {
            if entry.rank >= text_count {
                continue;
            }
            let slot = &mut pieces[entry.rank];
            ensure!(
                slot.is_empty(),
                "duplicate Tekken rank {}; restore the original tokenizer",
                entry.rank
            );
            *slot = base64::decode(&entry.token_bytes).with_context(|| {
                format!(
                    "decode Tekken rank {} base64; restore the original tokenizer",
                    entry.rank
                )
            })?;
            ensure!(
                !slot.is_empty(),
                "empty Tekken rank {}; restore the original tokenizer",
                entry.rank
            );
        }
        if let Some(rank) = pieces.iter().position(Vec::is_empty) {
            anyhow::bail!("missing Tekken rank {rank}; restore the original tokenizer");
        }
        Ok(Self {
            specials: config.default_num_special_tokens,
            pieces,
        })
    }

    /// Decode byte runs independently at special-token boundaries, replacing
    /// malformed UTF-8 just as the reference decoder does.
    pub fn decode(&self, ids: &[i64]) -> Result<String> {
        let mut text = String::new();
        let mut run = Vec::new();
        for &id in ids {
            let index = usize::try_from(id).with_context(|| {
                format!("invalid Tekken token ID {id}; check the decoder vocabulary")
            })?;
            let Some(rank) = index.checked_sub(self.specials) else {
                text.push_str(&String::from_utf8_lossy(&run));
                run.clear();
                continue;
            };
            let bytes = self.pieces.get(rank)
                .with_context(|| format!("Tekken token ID {id} is outside the active vocabulary; use the tokenizer from the same checkpoint"))?;
            run.extend_from_slice(bytes);
        }
        text.push_str(&String::from_utf8_lossy(&run));
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn asset() -> Value {
        json!({
            "config": {"version":"v7", "default_vocab_size":5, "default_num_special_tokens":2},
            "vocab": [
                {"rank":1, "token_bytes":"qQ=="},
                {"rank":0, "token_bytes":"ww=="},
                {"rank":2, "token_bytes":"IQ=="},
                {"rank":3, "token_bytes":"WA=="}
            ]
        })
    }

    #[test]
    fn decode_joins_text_pieces_but_not_across_special_tokens() {
        let decoder =
            TekkenDecoder::from_json_bytes(&serde_json::to_vec(&asset()).unwrap()).unwrap();
        assert_eq!(decoder.decode(&[0, 2, 3, 1, 4]).unwrap(), "\u{e9}!");
        assert_eq!(decoder.decode(&[2, 1, 3]).unwrap(), "\u{fffd}\u{fffd}");
        for id in [-1, 5] {
            assert!(decoder.decode(&[id]).is_err());
        }
    }

    #[test]
    fn invalid_active_rank_fails_at_admission() {
        let mut asset = asset();
        asset["vocab"][1]["rank"] = json!(1);
        let error = TekkenDecoder::from_json_bytes(&serde_json::to_vec(&asset).unwrap())
            .err()
            .unwrap();
        assert!(error.to_string().contains("duplicate Tekken rank 1"));
    }
}

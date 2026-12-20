//! Stock ORT comparison arm. Never use Engine to produce reference logits.
use anyhow::{Result, ensure};
use nxrt_model_io::{ModelDirectory, Tokenizer};
use nxrt_ort::decode::ReferenceSession;
use std::path::Path;

pub struct Oracle {
    pub session: ReferenceSession,
    pub tokenizer: Tokenizer,
}
impl Oracle {
    pub fn open(dir: &Path) -> Result<Self> {
        let model = ModelDirectory::load(dir)?;
        let metadata = model
            .metadata_path
            .as_deref()
            .map(nxrt_metadata::load_metadata)
            .transpose()?;
        let session = ReferenceSession::open(
            &model.model_path,
            metadata.as_ref().and_then(|m| m.decoder_io()),
            Default::default(),
        )?;
        Ok(Self {
            session,
            tokenizer: model.tokenizer_asset.load()?,
        })
    }

    pub fn greedy(
        &mut self,
        prompt: nxrt_engine::GeneratePrompt,
        count: usize,
        mut observe: impl FnMut(&nxrt_model_io::Value) -> Result<()>,
    ) -> Result<Vec<u32>> {
        let tokens = match prompt {
            nxrt_engine::GeneratePrompt::Text(text) => self.tokenizer.encode(&text)?,
            nxrt_engine::GeneratePrompt::TokenIds(ids) => ids,
            _ => anyhow::bail!("single-row greedy oracle"),
        };
        ensure!(!tokens.is_empty(), "oracle requires a nonempty prompt");
        self.session.rewind(0)?;
        let mut input = tokens.into_iter().map(i64::from).collect::<Vec<_>>();
        let mut output = Vec::with_capacity(count);
        for _ in 0..count {
            let logits = self.session.forward(&input)?;
            let token = logits.argmax_last_row()?;
            observe(&logits)?;
            output.push(token);
            input.clear();
            input.push(token.into());
        }
        Ok(output)
    }
}

//! Execute an explicitly bound token-row program and reduce its committed output.
use super::{ApplicationModel, TensorEntry, TensorModel};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::program::embedding::{CONTRACT, Embedding};
use nxrt_model_io::Tokenizer;
use nxrt_session::Tensor;

pub const ID: &str = "pkg.nxrt.text.embedding";

pub struct EmbeddingModel {
    io: Embedding,
    tokenizer: Tokenizer,
    model: TensorModel,
}

impl EmbeddingModel {
    pub(super) fn bind(
        io: Embedding,
        tokenizer: Tokenizer,
        prepare: impl FnOnce() -> Result<TensorModel>,
    ) -> Result<Self> {
        Ok(Self {
            io,
            tokenizer,
            model: prepare()?,
        })
    }

    pub fn from_product(
        product: &nxrt_model_io::program::Product,
        config: crate::EngineConfig,
        key: &str,
    ) -> Result<Self> {
        ensure!(
            !config.disabled_workflow_drivers.contains(CONTRACT),
            "{CONTRACT} is disabled"
        );
        let doc = product
            .metadata()
            .context("supply a checked program package")?
            .declaration()
            .document();
        let view = doc
            .interfaces
            .get(key)
            .with_context(|| format!("unknown interface {key}"))?;
        ensure!(
            view.contract.as_deref() == Some(CONTRACT),
            "{key} must select {CONTRACT}"
        );
        let entry =
            TensorEntry::Program(view.program.clone().context("bind an embedding program")?);
        let io: Embedding = serde_json::from_value(serde_json::to_value(&view.parameters)?)?;
        let tokenizer = nxrt_model_io::program::embedding_tokenizer(product, &io)?;
        Self::bind(io, tokenizer, || {
            ApplicationModel::from_product(product, config, Some(entry)).map(TensorModel)
        })
    }

    pub fn interface(&self) -> &Embedding {
        &self.io
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        if self.io.add_special {
            Ok(self.tokenizer.encode(text)?)
        } else {
            Ok(self.tokenizer.encode_with_options(
                text,
                nxrt_model_io::TokenizationOptions {
                    add_special: false,
                    ..Default::default()
                },
            )?)
        }
    }

    pub fn embed_text(&mut self, text: &str) -> Result<Vec<f32>> {
        self.embed(&self.tokenize(text)?)
    }

    pub fn embed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let io = &self.io;
        ensure!(
            (1..=io.max_tokens).contains(&ids.len()),
            "supply 1..={} embedding tokens, got {}",
            io.max_tokens,
            ids.len()
        );
        ensure!(
            ids.iter().all(|&id| u64::from(id) < io.input_vocab as u64),
            "embedding token exceeds {} input rows",
            io.input_vocab
        );
        let ids = ids.iter().copied().map(i64::from).collect::<Vec<_>>();
        let input = Tensor::from_i64(&[1, ids.len()], &ids)?;
        let rows = self
            .model
            .run(&[(&io.ids, &input)], &[&io.hidden])?
            .pop()
            .context("embedding program omitted token rows")?;
        ensure!(
            matches!(rows.shape.as_slice(), [1, n, _] if *n == ids.len()),
            "expected one hidden row per token, got {:?}",
            rows.shape
        );
        crate::embedding::pool_hidden_states(
            rows.try_as_slice_f32()
                .context("provide contiguous float32 hidden rows on the host")?,
            ids.len(),
            rows.shape[2],
            io.pooling.into(),
            io.normalize,
        )
    }

    pub(super) fn run(
        &mut self,
        inputs: &[(&str, &Tensor)],
        outputs: &[&str],
    ) -> Result<Vec<Tensor>> {
        let [("text", text)] = inputs else {
            anyhow::bail!("provide one text input")
        };
        ensure!(
            outputs == ["embedding"]
                && text.dtype == nxrt_ir::DataType::Uint8
                && text.shape.len() == 1,
            "provide a UTF-8 uint8 vector and request embedding"
        );
        let data = self.embed_text(std::str::from_utf8(text.try_as_host_bytes()?)?)?;
        Ok(vec![Tensor::from_f32(&[data.len()], &data)?])
    }
}

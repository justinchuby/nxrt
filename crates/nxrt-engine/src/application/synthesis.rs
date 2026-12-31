//! Character synthesis with interleaved blanks, a token validity mask and
//! mono PCM. The package declares the alphabet, mapping and sample clock.
use super::{ApplicationIo, Input, TensorModel};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::TensorDimension::{Fixed, Symbol};
use nxrt_session::Tensor;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const ID: &str = "pkg.nxrt.synthesis.characters";

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SynthesisInterface {
    #[serde(skip_serializing)]
    ids: String,
    #[serde(skip_serializing)]
    mask: String,
    #[serde(skip_serializing)]
    waveform: String,
    #[serde(skip_serializing)]
    pub(super) vocabulary: String,
    #[serde(skip_serializing)]
    blank: i64,
    pub alphabet: String,
    pub separators: String,
    pub lowercase_ascii: bool,
    pub max_utf8_bytes: usize,
    pub sample_rate: u32,
    pub(super) private_nodes: bool,
}

impl SynthesisInterface {
    pub(super) fn read(
        metadata: &nxrt_metadata::InferenceMetadata,
        io: &ApplicationIo,
    ) -> Result<Self> {
        let ext = metadata
            .extensions
            .get(ID)
            .context("declare the character synthesis extension")?;
        ensure!(
            ext.version == "1",
            "unsupported synthesis version {:?}, select version 1",
            ext.version
        );
        let config: Self = serde_json::from_value(serde_json::to_value(&ext.config)?)
            .context("check character synthesis fields")?;
        ensure!(
            config.sample_rate > 0
                && config.max_utf8_bytes > 0
                && config.blank >= 0
                && !config.alphabet.is_empty()
                && !config.vocabulary.is_empty()
                && config
                    .alphabet
                    .chars()
                    .all(|c| !config.separators.contains(c)),
            "declare positive sample rate and text limit, vocabulary, nonnegative blank and disjoint alphabet and separators"
        );
        ensure!(
            io.inputs.len() == 2 && config.ids != config.mask,
            "bind distinct token and validity mask inputs"
        );
        let port = |key: &str| -> Result<_> {
            let Some(Input::Tensor {
                port,
                required: true,
                ..
            }) = io.inputs.get(key)
            else {
                anyhow::bail!("bind {key:?} to a required token tensor")
            };
            ensure!(
                port.dtype == "int64" && matches!(&port.shape[..], [Fixed(1), Symbol(_)]),
                "expected int64 [1,sequence] for {key:?}"
            );
            Ok(&port.shape)
        };
        ensure!(
            port(&config.ids)? == port(&config.mask)?,
            "use the same sequence dimension for tokens and mask"
        );
        let out = io
            .outputs
            .get(&config.waveform)
            .context("bind waveform to the mono output")?;
        ensure!(
            out.dtype == "float32" && matches!(&out.shape[..], [Fixed(1), _]),
            "expected float32 [1,samples] waveform"
        );
        Ok(config)
    }

    fn encode(&self, text: &str, table: &BTreeMap<char, i64>) -> Result<Vec<i64>> {
        ensure!(
            text.len() <= self.max_utf8_bytes,
            "synthesis text exceeds {} UTF-8 bytes, shorten the phrase",
            self.max_utf8_bytes
        );
        let mut ids = vec![self.blank];
        let mut started = false;
        let mut space = false;
        let mut letter = false;
        let mut append = |c: char| -> Result<()> {
            let id = *table
                .get(&c)
                .context("missing character mapping, verify the declared vocabulary")?;
            ensure!(
                id >= 0,
                "negative vocabulary index, verify character mappings"
            );
            ids.extend([id, self.blank]);
            Ok(())
        };
        for c in text.chars() {
            let c = if self.lowercase_ascii {
                c.to_ascii_lowercase()
            } else {
                c
            };
            if self.separators.contains(c) {
                space = started;
                continue;
            }
            ensure!(
                self.alphabet.contains(c),
                "unsupported synthesis character, use the declared alphabet and punctuation"
            );
            letter |= c.is_alphabetic();
            if space {
                append(' ')?;
                space = false;
            }
            append(c)?;
            started = true;
        }
        ensure!(
            letter,
            "supply at least one letter from the synthesis alphabet"
        );
        Ok(ids)
    }
}

pub struct Synthesizer {
    pub(super) model: TensorModel,
    pub(super) io: SynthesisInterface,
    pub(super) table: BTreeMap<char, i64>,
}

pub struct Waveform {
    pub samples: Tensor,
    pub sample_rate: u32,
}

impl Synthesizer {
    pub fn interface(&self) -> &SynthesisInterface {
        &self.io
    }
    pub fn synthesize(&mut self, text: &str) -> Result<Waveform> {
        let ids = self.io.encode(text, &self.table)?;
        let shape = [1, ids.len()];
        let tokens = Tensor::from_i64(&shape, &ids)?;
        let mask = Tensor::from_i64(&shape, &vec![1; ids.len()])?;
        let samples = self
            .model
            .run(
                &[(&self.io.ids, &tokens), (&self.io.mask, &mask)],
                &[&self.io.waveform],
            )?
            .pop()
            .context("missing declared waveform")?;
        ensure!(
            samples.dtype == nxrt_ir::DataType::Float32
                && matches!(&samples.shape[..],[1,n] if *n>0)
                && samples
                    .try_as_slice_f32()
                    .is_some_and(|data| data.iter().all(|x| x.is_finite())),
            "expected a nonempty mono waveform with finite host float32 samples, check the waveform binding"
        );
        Ok(Waveform {
            samples,
            sample_rate: self.io.sample_rate,
        })
    }

    pub fn run(&mut self, inputs: &[(&str, &Tensor)], outputs: &[&str]) -> Result<Vec<Tensor>> {
        let [("text", input)] = inputs else {
            anyhow::bail!("supply text as one UTF-8 byte vector")
        };
        ensure!(
            input.dtype == nxrt_ir::DataType::Uint8
                && input.shape.len() == 1
                && input.shape[0] <= self.io.max_utf8_bytes,
            "supply text as a uint8 vector of at most {} UTF-8 bytes",
            self.io.max_utf8_bytes
        );
        ensure!(
            matches!(
                outputs,
                ["samples"] | ["samples", "sample_rate"] | ["sample_rate", "samples"]
            ),
            "request samples and optionally sample_rate"
        );
        let text = std::str::from_utf8(input.try_as_host_bytes()?)
            .context("provide valid UTF-8 synthesis text")?;
        let wave = self.synthesize(text)?;
        let mut result = vec![wave.samples];
        if outputs.len() == 2 {
            result.insert(
                usize::from(outputs[0] == "samples"),
                Tensor::from_i64(&[1], &[wave.sample_rate.into()])?,
            );
        }
        Ok(result)
    }
}

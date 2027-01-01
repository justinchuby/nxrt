//! Assemble application text into a program input. This driver does not
//! implement a tensor step or infer tokenization from graph port names.
use super::{ApplicationIo, Input, TensorModel};
use anyhow::{Context, Result, bail, ensure};
use nxrt_metadata::TensorDimension::{Fixed, Symbol};
use nxrt_model_io::TokenizerProgram;
use nxrt_session::Tensor;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const ID: &str = "pkg.nxrt.text.assembly";
pub const CONTRACT: &str = "pkg.nxrt.text.assembly@1";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptProcessor {
    pub max_input_tokens: usize,
    pub max_output_units: usize,
    #[serde(default)]
    pub state_advance_units: usize,
    segments: Vec<TextSegment>,
    #[serde(default)]
    guidance_rows: Option<GuidanceRows>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct GuidanceRows {
    unconditional_token_id: u32,
    replace_from: usize,
    preserve_trailing: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct TextSegment {
    #[serde(default)]
    literal: Option<String>,
    #[serde(default)]
    field: Option<TextField>,
    #[serde(default)]
    transforms: Vec<TextTransform>,
    #[serde(default)]
    required: bool,
    #[serde(default)]
    forbidden: Vec<String>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum TextField {
    Input,
    Instructions,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum TextTransform {
    RewriteDelimitedTags { open: String, close: String },
    StripMarkdown,
    KeepLeadingBracketTags,
    Replace { from: String, to: String },
    LowercaseBracketTags,
    CollapseNewlines,
    Prefix { value: String },
}

impl PromptProcessor {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let processor: Self =
            serde_json::from_slice(bytes).context("parse text-assembly processor JSON")?;
        ensure!(
            processor.max_input_tokens > 0 && processor.max_output_units > 0,
            "text-assembly limits must be greater than zero"
        );
        ensure!(
            processor
                .max_output_units
                .checked_add(processor.state_advance_units)
                .is_some(),
            "text-assembly output and state unit limits overflow"
        );
        ensure!(
            !processor.segments.is_empty(),
            "text-assembly requires at least one segment"
        );
        for (index, segment) in processor.segments.iter().enumerate() {
            ensure!(
                segment.literal.is_some() != segment.field.is_some(),
                "segments[{index}]: declare exactly one of literal or field"
            );
        }
        if let Some(g) = &processor.guidance_rows {
            ensure!(
                g.replace_from
                    .checked_add(g.preserve_trailing)
                    .is_some_and(|n| n <= processor.max_input_tokens),
                "guidance_rows: replacement bounds exceed max_input_tokens"
            );
        }
        Ok(processor)
    }

    /// Request admission in workflow units, independent of encoded bytes.
    pub fn output_units(&self, requested: Option<usize>) -> Result<usize> {
        let units = requested.unwrap_or(self.max_output_units);
        ensure!(
            (1..=self.max_output_units).contains(&units),
            "max_output_units must be between 1 and {}",
            self.max_output_units
        );
        Ok(units)
    }

    pub fn assemble(&self, input: &str, instructions: &str) -> anyhow::Result<String> {
        self.assemble_bounded(input, instructions, usize::MAX)
    }

    fn assemble_bounded(&self, input: &str, instructions: &str, limit: usize) -> Result<String> {
        let mut prompt = String::new();
        let mut append = |part: &str| -> Result<()> {
            ensure!(
                part.len() <= limit - prompt.len(),
                "assembled prompt exceeds {limit} UTF-8 bytes"
            );
            prompt.push_str(part);
            Ok(())
        };
        for segment in &self.segments {
            match (&segment.literal, segment.field) {
                (Some(literal), None) => append(literal)?,
                (None, Some(field)) => {
                    let mut value = match field {
                        TextField::Input => input.to_string(),
                        TextField::Instructions => instructions.to_string(),
                    };
                    for transform in &segment.transforms {
                        value = transform.apply(value, limit)?;
                        ensure!(
                            value.len() <= limit,
                            "transformed field exceeds {limit} UTF-8 bytes"
                        );
                    }
                    let name = match field {
                        TextField::Input => "input",
                        TextField::Instructions => "instructions",
                    };
                    if segment.required && value.trim().is_empty() {
                        bail!(
                            "the speech processor requires nonempty {name}. Supply text in the {name} field"
                        );
                    }
                    if let Some(marker) = segment
                        .forbidden
                        .iter()
                        .find(|m| value.contains(m.as_str()))
                    {
                        bail!(
                            "speech {name} contains reserved delimiter {marker:?}. Remove it before retrying"
                        );
                    }
                    append(&value)?;
                }
                _ => bail!("text-assembly segment must declare exactly one of literal or field"),
            }
        }
        Ok(prompt)
    }

    pub fn token_rows(&self, tokens: Vec<u32>) -> anyhow::Result<Vec<Vec<u32>>> {
        let Some(guidance) = &self.guidance_rows else {
            return Ok(vec![tokens]);
        };
        anyhow::ensure!(
            guidance
                .replace_from
                .checked_add(guidance.preserve_trailing)
                .is_some_and(|n| n <= tokens.len()),
            "tokenized prompt is too short for the declared guidance-row replacement"
        );
        let mut unconditional = tokens.clone();
        let end = unconditional.len() - guidance.preserve_trailing;
        unconditional[guidance.replace_from..end].fill(guidance.unconditional_token_id);
        Ok(vec![tokens, unconditional])
    }
}

impl TextTransform {
    fn apply(&self, value: String, limit: usize) -> anyhow::Result<String> {
        match self {
            Self::RewriteDelimitedTags { open, close } => {
                let pattern = format!("{}(.*?){}", regex::escape(open), regex::escape(close));
                let regex = Regex::new(&pattern)?;
                Ok(regex
                    .replace_all(&value, |captures: &regex::Captures<'_>| {
                        let inner = captures[1].trim();
                        let mut parts = inner.splitn(2, char::is_whitespace);
                        let head = parts.next().unwrap_or_default();
                        parts.next().map_or_else(
                            || head.to_string(),
                            |tail| format!("{head} is {}", tail.trim()),
                        )
                    })
                    .into_owned())
            }
            Self::StripMarkdown => strip_markdown(&value),
            Self::KeepLeadingBracketTags => {
                let tags = Regex::new(r"^[ \t]*((?:\[[^\]]+\][ \t]*)+)")?;
                Ok(value
                    .split('\n')
                    .map(|line| {
                        tags.captures(line).map_or_else(
                            || line.to_string(),
                            |capture| capture[1].trim().to_string(),
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n"))
            }
            Self::Replace { from, to } => {
                if to.len() > from.len() {
                    let available = limit.saturating_sub(value.len());
                    ensure!(
                        value.matches(from.as_str()).count() <= available / (to.len() - from.len()),
                        "replacement exceeds {limit} UTF-8 bytes"
                    );
                }
                Ok(value.replace(from, to))
            }
            Self::LowercaseBracketTags => {
                let tags = Regex::new(r"\[([^\]]+)\]")?;
                Ok(tags
                    .replace_all(&value, |captures: &regex::Captures<'_>| {
                        format!("[{}]", captures[1].to_lowercase())
                    })
                    .into_owned())
            }
            Self::CollapseNewlines => Ok(Regex::new(r"\n{2,}")?
                .replace_all(&value, "\n")
                .into_owned()),
            Self::Prefix { value: prefix } => {
                ensure!(
                    prefix.len() <= limit.saturating_sub(value.len()),
                    "prefix exceeds {limit} UTF-8 bytes"
                );
                Ok(format!("{prefix}{value}"))
            }
        }
    }
}

fn strip_markdown(value: &str) -> anyhow::Result<String> {
    let heading = Regex::new(r"^\s{0,3}#{1,6}\s+")?;
    let bullet = Regex::new(r"^\s*[*+-]\s+")?;
    let bold = Regex::new(r"\*\*([^*]+)\*\*")?;
    let italic = Regex::new(r"(?m)(?P<prefix>^|[^*])\*(?P<text>[^*\n]+)\*(?P<suffix>[^*]|$)")?;
    let rule = Regex::new(r"^\s*[-*_]{3,}\s*$")?;
    let lines = value
        .split('\n')
        .map(|line| {
            let line = heading.replace(line, "");
            let line = bullet.replace(&line, "");
            let mut line = line.into_owned();
            loop {
                let updated = bold.replace_all(&line, "$1").into_owned();
                if updated == line {
                    break;
                }
                line = updated;
            }
            italic
                .replace_all(&line, "${prefix}${text}${suffix}")
                .trim_end()
                .to_string()
        })
        .filter(|line| !rule.is_match(line))
        .collect::<Vec<_>>()
        .join("\n");
    Ok(lines.replace("• ", "").replace("    ", ""))
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TextInterface {
    pub tokens: String,
    pub tokenizer: String,
    pub processor: String,
    pub add_special_tokens: bool,
    pub max_utf8_bytes: usize,
    /// Execution requirement derived from the selected program, never a prompt parameter.
    #[serde(skip_deserializing)]
    pub publication: nxrt_metadata::program::Publication,
    #[serde(skip)]
    fixed_rows: Option<usize>,
}

impl TextInterface {
    pub(super) fn read(
        parameters: Option<&nxrt_metadata::program::Parameters>,
        io: &ApplicationIo,
    ) -> Result<Self> {
        let mut binding: Self = serde_json::from_value(serde_json::to_value(parameters)?).context(
            "bind token input, processor, tokenizer, special token policy and text size",
        )?;
        ensure!(
            binding.max_utf8_bytes > 0,
            "max_utf8_bytes must be positive"
        );
        let Some(Input::Tensor {
            port,
            required: true,
            ..
        }) = io.inputs.get(&binding.tokens)
        else {
            bail!("tokens: bind a required input, got {:?}", binding.tokens)
        };
        ensure!(
            io.inputs.len() == 1
                && port.dtype == "int64"
                && matches!(&port.shape[..], [Fixed(1 | 2) | Symbol(_), Symbol(_)]),
            "tokens: bind one required int64 [rows, sequence] input with a dynamic sequence"
        );
        if let Fixed(n) = port.shape[0] {
            binding.fixed_rows = Some(n as usize);
        }
        Ok(binding)
    }

    fn frontend(self, assembly: &super::ProgramAssembly) -> Result<Arc<TextFrontend>> {
        let assets = assembly.product.assets();
        let processor = PromptProcessor::parse(
            assets
                .get(&self.processor)
                .with_context(|| format!("include text processor {:?}", self.processor))?
                .as_slice(),
        )
        .with_context(|| format!("check text processor {:?}", self.processor))?;
        let bytes = assets
            .get(&self.tokenizer)
            .with_context(|| format!("include tokenizer {:?}", self.tokenizer))?
            .as_slice();
        #[derive(Deserialize)]
        struct Options {
            truncation: Option<serde::de::IgnoredAny>,
            padding: Option<serde::de::IgnoredAny>,
        }
        let options: Options = serde_json::from_slice(bytes).context("read tokenizer settings")?;
        ensure!(
            options.truncation.is_none() && options.padding.is_none(),
            "tokenizer {:?}: disable truncation and padding for variable-length token rows",
            self.tokenizer
        );
        let tokenizer = TokenizerProgram::from_bytes(bytes)
            .map_err(|e| anyhow::anyhow!("read tokenizer {:?}: {e}", self.tokenizer))?;
        if let Some(g) = &processor.guidance_rows {
            ensure!(
                tokenizer.id_to_token(g.unconditional_token_id).is_some(),
                "guidance_rows.unconditional_token_id {} is outside the tokenizer",
                g.unconditional_token_id
            );
        }
        if let Some(count) = self.fixed_rows {
            let rows = if processor.guidance_rows.is_some() {
                2
            } else {
                1
            };
            ensure!(
                count == rows,
                "tokens: processor supplies {rows} rows, check guidance_rows and the input shape"
            );
        }
        Ok(Arc::new(TextFrontend {
            binding: self,
            processor,
            tokenizer,
        }))
    }
}

struct TextFrontend {
    binding: TextInterface,
    processor: PromptProcessor,
    tokenizer: TokenizerProgram,
}

/// One text interface assembled once for independent execution owners.
pub struct TextWorkerFactory {
    frontend: Arc<TextFrontend>,
    workers: super::ProgramWorkers,
}

impl TextWorkerFactory {
    pub(super) fn new(
        binding: TextInterface,
        assembly: super::ProgramAssembly,
        target: super::TensorEntry,
    ) -> Result<Self> {
        Ok(Self {
            frontend: binding.frontend(&assembly)?,
            workers: super::ProgramWorkers::new(assembly, target),
        })
    }

    /// Fund an owner's external serving metadata from the same domain as its sessions.
    pub fn allocation_scope(&self) -> Result<crate::ProcessorAllocationScope> {
        let resources = &self.workers.resources;
        crate::ProcessorAllocationScope::external_host(
            Arc::new(resources.memory().clone()),
            &resources.allocation_registry(),
        )
    }

    pub fn resources(&self) -> Arc<crate::EngineResources> {
        self.workers.resources.clone()
    }
    pub fn weight_stats(&self) -> nxrt_session::SharedWeightGroupStats {
        self.workers.weights.stats()
    }

    /// Create and use each worker on its own execution thread.
    pub fn build_worker(&self) -> Result<TextModel> {
        Ok(TextModel {
            frontend: self.frontend.clone(),
            model: self.workers.build()?,
        })
    }
}

/// Preassembled text skips segment transforms only. Both forms apply the
/// package tokenizer, guidance policy and request limits.
#[derive(Debug, Clone)]
pub enum Prompt<S> {
    Fields { input: S, instructions: S },
    Assembled(S),
}

/// Borrow strings for direct execution or own them across a worker boundary.
#[derive(Debug, Clone)]
pub struct AudioRender<S = String> {
    pub prompt: Prompt<S>,
    pub interface: S,
    pub max_bytes: usize,
    pub max_output_units: Option<usize>,
}

impl<S> AudioRender<S> {
    pub fn new(input: S, instructions: S, interface: S, max_bytes: usize) -> Self {
        Self {
            prompt: Prompt::Fields {
                input,
                instructions,
            },
            interface,
            max_bytes,
            max_output_units: None,
        }
    }
}

/// One prepared text interface and its underlying tensor program.
pub struct TextModel {
    frontend: Arc<TextFrontend>,
    model: TensorModel,
}

impl TextModel {
    pub(super) fn new(
        binding: TextInterface,
        assembly: super::ProgramAssembly,
        target: super::TensorEntry,
    ) -> Result<Self> {
        Ok(Self {
            frontend: binding.frontend(&assembly)?,
            model: assembly.tensors(target)?,
        })
    }
    /// Assemble the request and produce all conditional and guidance rows.
    pub fn encode(&self, input: &str, instructions: &str) -> Result<Tensor> {
        self.encode_prompt(&Prompt::Fields {
            input,
            instructions,
        })
    }

    fn encode_prompt<S: AsRef<str>>(&self, prompt: &Prompt<S>) -> Result<Tensor> {
        let limit = self.frontend.binding.max_utf8_bytes;
        let assembled;
        let text = match prompt {
            Prompt::Fields {
                input,
                instructions,
            } => {
                let (input, instructions) = (input.as_ref(), instructions.as_ref());
                ensure!(
                    input.len().saturating_add(instructions.len()) <= limit,
                    "input and instructions exceed {limit} UTF-8 bytes"
                );
                assembled = self
                    .frontend
                    .processor
                    .assemble_bounded(input, instructions, limit)?;
                assembled.as_str()
            }
            Prompt::Assembled(value) => {
                let text = value.as_ref();
                ensure!(
                    text.len() <= limit,
                    "assembled prompt exceeds {limit} UTF-8 bytes"
                );
                text
            }
        };
        let encoding = self
            .frontend
            .tokenizer
            .encode(text, self.frontend.binding.add_special_tokens)
            .map_err(|e| anyhow::anyhow!("encode assembled text: {e}"))?;
        let ids = encoding.get_ids();
        ensure!(
            (1..=self.frontend.processor.max_input_tokens).contains(&ids.len()),
            "assembled prompt contains {} tokens, expected 1 to {}",
            ids.len(),
            self.frontend.processor.max_input_tokens
        );
        let rows = self.frontend.processor.token_rows(ids.to_vec())?;
        let shape = [rows.len(), ids.len()];
        let values = rows
            .into_iter()
            .flatten()
            .map(i64::from)
            .collect::<Vec<_>>();
        Ok(Tensor::from_i64(&shape, &values)?)
    }

    pub fn run(
        &mut self,
        input: &str,
        instructions: &str,
        outputs: &[&str],
    ) -> Result<Vec<Tensor>> {
        self.model.validate_outputs(outputs)?;
        let tokens = self.encode(input, instructions)?;
        self.model
            .run(&[(&self.frontend.binding.tokens, &tokens)], outputs)
    }

    /// Stage a text program's revisions with a transactional consumer.
    /// An irreversible consumer must defer playback until the sink commits.
    pub fn call_revising<S: AsRef<str>>(
        &mut self,
        prompt: Prompt<S>,
        budget: crate::pipeline::program::Budget,
        cancelled: &dyn Fn() -> bool,
        id: crate::pipeline::program::RevisionId,
        sink: &mut dyn crate::pipeline::program::RevisionSink,
    ) -> Result<crate::pipeline::program::Committed> {
        ensure!(
            self.frontend.binding.publication
                == nxrt_metadata::program::Publication::ProvisionalRevisions,
            "select a text program with provisional_revisions"
        );
        let tokens = self
            .encode_prompt(&prompt)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        self.model.0.call_revising(
            std::collections::BTreeMap::from([(self.frontend.binding.tokens.clone(), tokens)]),
            budget,
            cancelled,
            id,
            sink,
        )
    }

    /// One emission can stage at most one update per executed instruction.
    pub fn revision_budget(&self) -> Result<crate::pipeline::program::Budget> {
        let super::Backend::Program(owner) = &self.model.0.backend else {
            bail!("select a v3 text program")
        };
        let mut budget = owner.finite_budget();
        budget.events = budget.instructions;
        Ok(budget)
    }

    /// Return raw PCM windows only after all outputs commit. Encoding or
    /// admission failure on any append aborts the entire response.
    pub fn render_pcm<S: AsRef<str>>(
        &mut self,
        request: AudioRender<S>,
        budget: crate::pipeline::program::Budget,
        cancelled: &dyn Fn() -> bool,
        id: crate::pipeline::program::RevisionId,
    ) -> Result<(
        crate::pipeline::AudioStreamFormat,
        Vec<crate::pipeline::PcmWindow>,
    )> {
        let audio = self.audio(request.interface.as_ref())?;
        self.frontend
            .processor
            .output_units(request.max_output_units)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        let super::Backend::Program(owner) = &self.model.0.backend else {
            bail!("select a v3 text program")
        };
        let scope = crate::ProcessorAllocationScope::external_host(
            Arc::new(owner.resources.memory().clone()),
            &owner.resources.allocation_registry(),
        )?;
        audio.commit_windows(&scope, request.max_bytes, |sink| {
            self.call_revising(request.prompt, budget, cancelled, id, sink)?;
            Ok(())
        })
    }

    /// Select an audio delivery contract only for this program.
    pub fn audio(&self, key: &str) -> Result<crate::pipeline::ProgramAudio> {
        self.model.0.audio(key)
    }

    /// Render one buffered response using a named format on the same program.
    pub fn render_audio<S: AsRef<str>>(
        &mut self,
        request: AudioRender<S>,
    ) -> Result<crate::EncodedAudio> {
        let interface = request.interface.as_ref();
        let audio = self.audio(interface)?;
        self.frontend
            .processor
            .output_units(request.max_output_units)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        ensure!(
            audio.format().delivery == nxrt_metadata::MediaDelivery::Buffered,
            "interfaces.{interface}: select buffered audio"
        );
        let tokens = self
            .encode_prompt(&request.prompt)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        let waveform = self
            .model
            .run(
                &[(&self.frontend.binding.tokens, &tokens)],
                &[&audio.format().output],
            )?
            .pop()
            .context("missing audio output")?;
        audio.encode_buffered(&waveform, request.max_bytes)
    }

    pub(super) fn dynamic(
        &mut self,
        inputs: &[(&str, &Tensor)],
        outputs: &[&str],
    ) -> Result<Vec<Tensor>> {
        let mut input = None;
        let mut instructions = None;
        for &(name, value) in inputs {
            let field = match name {
                "input" => &mut input,
                "instructions" => &mut instructions,
                _ => bail!("unknown text field {name:?}, supply input and optional instructions"),
            };
            ensure!(field.is_none(), "duplicate text field {name:?}");
            ensure!(
                value.dtype == nxrt_ir::DataType::Uint8 && value.shape.len() == 1,
                "{name}: supply a rank-one uint8 vector"
            );
            *field = Some(
                std::str::from_utf8(value.try_as_host_bytes()?)
                    .with_context(|| format!("{name}: supply UTF-8 text"))?,
            );
        }
        self.run(
            input.context("supply input text")?,
            instructions.unwrap_or(""),
            outputs,
        )
    }
}

/// Fixed-width token inputs for a selected tensor program.
pub struct PromptEncoder {
    binding: nxrt_metadata::program::prompts::PromptRows,
    paired: bool,
    width: usize,
    tokenizer: TokenizerProgram,
}

impl super::ApplicationModel {
    /// Encode one prompt across the selected adapters, rejecting collisions with
    /// caller inputs and other adapters before dispatching any graph.
    pub fn encode_prompts(
        &self,
        adapters: &[String],
        prompt: &str,
        negative: Option<&str>,
        mut inputs: super::Inputs,
    ) -> Result<super::Inputs> {
        ensure!(!adapters.is_empty(), "select at least one prompt adapter");
        for key in adapters {
            for (name, arg) in self.prompts(key)?.encode(prompt, negative)? {
                ensure!(
                    inputs.insert(name.clone(), arg).is_none(),
                    "interfaces.{key}: prompt input {name} conflicts with explicit tokens or another prompt binding"
                );
            }
        }
        Ok(inputs)
    }

    /// Resolve a prompt adapter without requiring it for raw tensor calls.
    pub fn prompts(&self, key: &str) -> Result<PromptEncoder> {
        let super::Backend::Program(owner) = &self.backend else {
            bail!("select a V3 prompt program")
        };
        let package = owner.runtime.package();
        package
            .interfaces()
            .get(key)
            .with_context(|| format!("interfaces.{key}: select a prompt adapter"))?
            .as_ref()
            .map_err(Clone::clone)?;
        let doc = package.declaration().document();
        let view = &doc.interfaces[key];
        let (mut binding, [rows, width]) =
            nxrt_metadata::program::prompts::PromptRows::bind(view, &doc.programs)?;
        let program = view.program.as_ref().context("select a prompt program")?;
        if let super::PublicPlan::Tensor {
            entry: super::TensorEntry::Projection(projection),
            ..
        } = &owner.plan
        {
            let projected = package.projection(projection)?.0;
            ensure!(
                projected.program.as_ref() == Some(program),
                "prompt adapter belongs to another program"
            );
            let alias = |port: &str| -> Result<String> {
                let mut keys = projected
                    .inputs
                    .iter()
                    .flatten()
                    .filter(|(_, target)| target.as_str() == port);
                let (name, _) = keys.next().with_context(|| {
                    format!("projection {projection} must expose prompt input {port}")
                })?;
                ensure!(
                    keys.next().is_none(),
                    "projection {projection} has ambiguous aliases for {port}"
                );
                Ok(name.clone())
            };
            binding.tokens = alias(&binding.tokens)?;
            binding.negative_present =
                binding.negative_present.as_deref().map(alias).transpose()?;
        } else {
            owner.authorize(&super::TensorEntry::Program(program.clone()))?;
        }
        let bytes = owner.prompts.get(key).with_context(|| {
            format!(
                "interfaces.{key}: enable prompt rows and include {:?}",
                binding.tokenizer
            )
        })?;
        let tokenizer = TokenizerProgram::from_bytes(bytes.as_slice())
            .map_err(|e| anyhow::anyhow!("interfaces.{key}: parse tokenizer: {e}"))?;
        Ok(PromptEncoder {
            paired: rows == 2,
            binding,
            width: width.try_into()?,
            tokenizer,
        })
    }
}

impl PromptEncoder {
    pub fn encode(&self, prompt: &str, negative: Option<&str>) -> Result<super::Inputs> {
        use super::Argument;
        let mut ids = Vec::new();
        ensure!(
            self.paired || negative.is_none(),
            "single-row prompt does not accept negative text"
        );
        for row in self
            .paired
            .then_some(negative.unwrap_or_default())
            .into_iter()
            .chain([prompt])
        {
            let encoded = self
                .tokenizer
                .encode(row, true)
                .map_err(|e| anyhow::anyhow!("encode prompt row: {e}"))?;
            ensure!(
                encoded.get_ids().len() == self.width,
                "tokenizer produced {} tokens, expected a padded row of {}",
                encoded.get_ids().len(),
                self.width
            );
            ids.extend(encoded.get_ids().iter().copied().map(i64::from));
        }
        let mut args = super::Inputs::new();
        let rows = if self.paired { 2 } else { 1 };
        args.insert(
            self.binding.tokens.clone(),
            Argument::Tensor(Tensor::from_i64(&[rows, self.width], &ids)?),
        );
        if let Some(flag) = &self.binding.negative_present {
            args.insert(
                flag.clone(),
                Argument::Tensor(Tensor::from_raw(
                    nxrt_ir::DataType::Bool,
                    vec![],
                    &[u8::from(negative.is_some())],
                )?),
            );
        }
        Ok(args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_limit_covers_intermediate_expansion_and_literals() -> Result<()> {
        let p = PromptProcessor::parse(
            br#"{"max_input_tokens":8,"max_output_units":1,
          "segments":[{"field":"input","transforms":[{"kind":"replace","from":"a","to":"aaa"},
          {"kind":"prefix","value":"+"}]},{"literal":"!"}]}"#,
        )?;
        for limit in [5, 6, 7] {
            assert!(p.assemble_bounded("aa", "", limit).is_err());
        }
        assert_eq!(p.assemble_bounded("aa", "", 8)?, "+aaaaaa!");
        Ok(())
    }

    #[test]
    fn required_fields_reject_empty_text_and_embedded_separators() {
        let p: PromptProcessor = serde_json::from_str(r#"{
          "max_input_tokens":256,"max_output_units":64,
          "segments":[{"field":"input","required":true,"forbidden":["<sep>"]},
                      {"literal":"<sep>"},{"field":"instructions","required":true,"forbidden":["<sep>"]}]
        }"#).unwrap();
        assert_eq!(p.assemble("piano", "春天").unwrap(), "piano<sep>春天");
        for (a, b, field) in [
            ("piano", "  ", "instructions"),
            ("", "lyrics", "input"),
            ("a<sep>b", "c", "input"),
            ("a", "b<sep>", "instructions"),
        ] {
            assert!(p.assemble(a, b).unwrap_err().to_string().contains(field));
        }
    }

    #[test]
    fn config_driven_program_reproduces_caption_and_lyrics_contract() {
        let processor: PromptProcessor = serde_json::from_str(
            r#"{
              "max_input_tokens": 5000,
              "max_output_units": 9000,
              "state_advance_units": 1,
              "guidance_rows": {
                "unconditional_token_id": 151654,
                "replace_from": 1,
                "preserve_trailing": 2
              },
              "segments": [
                {"literal":"<c>"},
                {"field":"instructions","transforms":[
                  {"kind":"rewrite_delimited_tags","open":"<|","close":"|>"},
                  {"kind":"strip_markdown"},
                  {"kind":"collapse_newlines"}
                ]},
                {"literal":"</c><l>"},
                {"field":"input","transforms":[
                  {"kind":"keep_leading_bracket_tags"},
                  {"kind":"replace","from":"] ","to":"]\n"},
                  {"kind":"replace","from":" [","to":"\n["},
                  {"kind":"replace","from":" ^ ","to":"\n"},
                  {"kind":"lowercase_bracket_tags"},
                  {"kind":"prefix","value":"[start]\n"}
                ]},
                {"literal":"</l>"}
              ]
            }"#,
        )
        .expect("processor");
        let prompt = processor
            .assemble(
                "[VERSE] text discarded\nHello [CHORUS]\nWorld",
                "## Genre\n<|BPM 96|>\n\n**Warm**",
            )
            .expect("assembly");
        assert_eq!(
            prompt,
            "<c>Genre\nBPM is 96\nWarm</c><l>[start]\n[verse]\nHello\n[chorus]\nWorld</l>"
        );
        let rows = processor
            .token_rows(vec![10, 11, 12, 13, 14])
            .expect("guidance rows");
        assert_eq!(
            rows,
            vec![vec![10, 11, 12, 13, 14], vec![10, 151654, 151654, 13, 14]]
        );
        assert_eq!(processor.state_advance_units, 1);
    }
}

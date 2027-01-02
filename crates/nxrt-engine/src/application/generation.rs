//! Request-local token generation over a tensor program. The program owns
//! numerical computation. Only the driver advances the consumed history.
use crate::pipeline::program::{Budget, ProgramRuntime, SelectionRequest, TokenSelector};
use anyhow::{Context, Result, bail, ensure};
use generation::CONTRACT;
use generation::Generation;
use nxrt_ir::{DataType, TensorBytes};
use nxrt_metadata::program::{resolve::*, *};
use nxrt_model_io::{TokenizationOptions, Tokenizer, program::Product};
use std::sync::Arc;
struct History {
    dtype: DataType,
    shape: Vec<usize>,
    axis: usize,
}
struct Binding {
    entry: String,
    ports: Generation,
    history: Names<History>,
}

// A generation binding fixes every dimension except the consumed history.
// Packed rows may share bytes, so their rounded sizes need not be additive.
fn feedback_bytes_per_row(history: &Names<History>) -> Option<usize> {
    history
        .values()
        .try_fold(0usize, |total, h| {
            if h.dtype.is_sub_byte() {
                return None;
            }
            let mut shape = h.shape.clone();
            shape[h.axis] = 1;
            total.checked_add(nxrt_ir::checked_expected_bytes(h.dtype, &shape)?)
        })
        .filter(|&n| i64::try_from(n).is_ok())
}

/// Driver preflight for a view of a named tensor program. Binding the graph
/// and validating the tokenizer still require the selected package assets.
#[derive(Debug, serde::Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum GenerationView {
    NeedsPreparation {
        chat: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        rgb: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_protocol: Option<nxrt_metadata::ToolProtocolDeclaration>,
        max_rows: usize,
        /// Logical feedback payload per consumed row, excluding workspace and copies.
        #[serde(skip_serializing_if = "Option::is_none")]
        feedback_bytes_per_row: Option<usize>,
        vocab_size: usize,
        input_rows: usize,
        stop_ids: Vec<u32>,
        sampling: serde_json::Value,
    },
    Unavailable {
        reason: String,
    },
}

pub(super) fn inspect(
    doc: &Document,
    config: &crate::EngineConfig,
) -> Names<Names<GenerationView>> {
    let mut programs = Names::<Names<GenerationView>>::new();
    for (key, view) in &doc.interfaces {
        if view.contract.as_deref() != Some(CONTRACT) {
            continue;
        }
        let Some(entry) = &view.program else { continue };
        let status = if config.disabled_workflow_drivers.contains(CONTRACT) {
            GenerationView::Unavailable {
                reason: format!("interfaces.{key}: enable {CONTRACT} to generate tokens"),
            }
        } else {
            match Binding::new(view, &doc.programs) {
                Ok(binding) => {
                    let p = binding.ports;
                    GenerationView::NeedsPreparation {
                        chat: p.chat.is_some(),
                        rgb: p.chat.as_ref().and_then(|chat| chat.rgb.clone()),
                        tool_protocol: p.chat.as_ref().and_then(|chat| chat.tool_protocol.clone()),
                        max_rows: p.max_rows,
                        feedback_bytes_per_row: feedback_bytes_per_row(&binding.history),
                        vocab_size: p.vocab_size,
                        input_rows: p.input_rows(),
                        stop_ids: p.stop_ids,
                        sampling: p.sampling,
                    }
                }
                Err(e) => GenerationView::Unavailable {
                    reason: format!("interfaces.{key}: {e:#}"),
                },
            }
        };
        programs
            .entry(entry.clone())
            .or_default()
            .insert(key.clone(), status);
    }
    programs
}

pub(crate) fn support(view: &Interface, programs: &Names<Program>) -> Outcome<()> {
    Binding::new(view, programs)
        .map(|_| ())
        .map_err(|e| Issue::Unavailable(format!("{e:#}")))
}

/// Validate an eligible generation interface on the default entry. A sibling
/// with an unavailable optional driver does not disqualify a usable entry.
pub(super) fn check_product(product: &Product, entry: &str) -> Result<()> {
    let resolved = product
        .metadata()
        .context("package needs a checked declaration")?;
    let doc = resolved.declaration().document();
    let mut assets = GenerationAssets::for_program(product, doc, entry);
    let mut failures = Vec::new();
    let mut usable = false;
    for (key, view) in &doc.interfaces {
        if view.program.as_deref() != Some(entry) || view.contract.as_deref() != Some(CONTRACT) {
            continue;
        }
        let mut check = || -> Result<bool> {
            let binding = Binding::resolve(resolved, entry, key)?;
            assets.tokenizer(&binding.ports)?;
            if let Some(chat) = &binding.ports.chat {
                nxrt_model_io::program::generation_template(chat, &assets.sources)?;
            }
            Ok(binding.ports.chat.is_some_and(|chat| chat.rgb.is_some()))
        };
        match check() {
            Ok(true) => {
                failures.push(format!(
                    "interfaces.{key}: use a token stream with an image"
                ));
            }
            Ok(false) => usable = true,
            Err(error) if view.requirement == Requirement::Required => {
                return Err(error).with_context(|| format!("interfaces.{key} is required"));
            }
            Err(error) => failures.push(format!("interfaces.{key}: {error:#}")),
        }
    }
    if usable {
        return Ok(());
    }
    ensure!(
        !failures.is_empty(),
        "declare a {CONTRACT} interface on the default program {entry:?}"
    );
    bail!(
        "no usable generation interface for {entry:?}: {}",
        failures.join(", ")
    )
}

impl Binding {
    fn resolve(resolved: &ResolvedPackage, entry: &str, key: &str) -> Result<Self> {
        let doc = resolved.declaration().document();
        let view = doc
            .interfaces
            .get(key)
            .with_context(|| format!("unknown interface {key}"))?;
        ensure!(
            view.program.as_deref() == Some(entry),
            "interfaces.{key}: select a generation interface for program {entry}"
        );
        resolved.interfaces()[key].as_ref().map_err(Clone::clone)?;
        let binding =
            Binding::new(view, &doc.programs).with_context(|| format!("interfaces.{key}"))?;
        for id in &resolved.program(&binding.entry)?.components {
            let (name, sig) = &resolved.components()[id.0];
            let sig = sig.as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;
            ensure!(
                matches!(doc.components[name], Component::Graph { .. })
                    && sig.effects.is_empty()
                    && sig.state_inputs.is_empty(),
                "components.{name}: generation requires tensor-only graphs without effects"
            );
        }
        Ok(binding)
    }

    fn new(view: &Interface, programs: &Names<Program>) -> Result<Self> {
        let b = Generation::decode(view)?;
        let entry = view.program.as_ref().context("supply a logits program")?;
        let p = programs.get(entry).context("unknown logits program")?;
        if let Some(protocol) = b.chat.as_ref().and_then(|chat| chat.tool_protocol.as_ref()) {
            nxrt_metadata::ToolProtocol::from_declaration(protocol)?;
        }
        crate::processors::policy::validate_policy(&b.sampling, &b.stop_ids)?;
        let mut direct = std::collections::BTreeSet::new();
        let ids = &p.inputs.get(&b.ids).context("missing token IDs")?.shape;
        let mut mask = None;
        for k in std::iter::once(&b.ids).chain(&b.positions).chain(&b.mask) {
            let x = p
                .inputs
                .get(k)
                .with_context(|| format!("missing input {k}"))?;
            ensure!(
                direct.insert(k)
                    && !p.outputs.contains_key(k)
                    && x.default.is_none()
                    && x.present_as.is_none()
                    && x.dtype == Dtype::Int64
                    && matches!(
                        x.shape.as_slice(),
                        [Dim::Fixed(1) | Dim::Symbol(_), Dim::Symbol(_)]
                    ),
                "{k}: bind a distinct required int64 [1,sequence] port"
            );
            ensure!(
                x.shape[0] == ids[0] && x.shape[0] != x.shape[1],
                "{k}: incompatible batch axis"
            );
            if b.mask.as_ref() == Some(k) {
                mask = Some(&x.shape[1]);
            } else {
                ensure!(x.shape[1] == ids[1], "{k}: align positions with IDs");
            }
        }
        if let Some(key) = b.chat.as_ref().and_then(|chat| chat.rgb.as_ref()) {
            let image = p.inputs.get(key).context("missing chat RGB input")?;
            ensure!(
                direct.insert(key)
                    && !p.outputs.contains_key(key)
                    && image.default.is_none()
                    && image.present_as.is_none()
                    && image.dtype == Dtype::Uint8
                    && matches!(image.shape.as_slice(),[Dim::Fixed(1),h,w,Dim::Fixed(3)]
                        if *h != Dim::Fixed(0) && *w != Dim::Fixed(0)),
                "{key}: bind a distinct required uint8 [1,H,W,3] RGB input"
            );
        }
        let out = p.outputs.get(&b.logits).context("missing logits output")?;
        ensure!(
            out.dtype == Dtype::Float32
                && matches!(out.shape.as_slice(),[batch,n,Dim::Fixed(v)] if batch==&ids[0] && (n==&ids[1]||n==&Dim::Fixed(1)) && *v==b.vocab_size as u64),
            "bind float32 logits [1,sequence,vocab_size] or [1,1,vocab_size]"
        );
        ensure!(
            p.outputs
                .values()
                .all(|o| !o.optional && o.family == Family::Materialized)
                && p.publication == Publication::CommitOnly,
            "generation requires committed materialized outputs"
        );
        let mut history = Names::new();
        for (name, input) in &p.inputs {
            if direct.contains(name) {
                continue;
            }
            // ProgramRuntime fills defaults and binds presence flags each step.
            if input.default.is_some() || input.present_as.is_some() {
                ensure!(
                    !p.outputs.contains_key(name),
                    "{name}: feedback inputs cannot be optional or defaulted"
                );
                if input.default.is_some() {
                    for dim in &input.shape {
                        ensure!(
                            matches!(dim, Dim::Fixed(_))
                                || p.inputs.values().any(|other| other.default.is_none()
                                    && other.present_as.is_none()
                                    && other.shape.contains(dim)),
                            "{name}: default extent {dim:?} needs a required input"
                        );
                    }
                }
                continue;
            }
            let next = p
                .outputs
                .get(name)
                .with_context(|| format!("missing matching_zero output {name}"))?;
            ensure!(
                name != &b.logits
                    && input.dtype == next.dtype
                    && input.shape.len() == next.shape.len(),
                "{name}: incompatible feedback ports"
            );
            let dtype = super::feedback_dtype(name, input.dtype)?;
            let mut axis = None;
            let mut shape = vec![];
            for (i, (a, z)) in input.shape.iter().zip(&next.shape).enumerate() {
                shape.push(match (a, z) {
                    (Dim::Fixed(n), _) if a == z && *n > 0 => usize::try_from(*n)?,
                    (_, _) if a == z && a == &ids[0] => 1,
                    (Dim::Symbol(_), Dim::Symbol(_))
                        if a != z
                            && !ids.contains(a)
                            && !ids.contains(z)
                            && axis.is_none()
                            && mask.is_none_or(|m| m == z) =>
                    {
                        axis = Some(i);
                        0
                    }
                    _ => bail!("{name}: ambiguous matching_zero extent at axis {i}"),
                });
            }
            history.insert(
                name.clone(),
                History {
                    dtype,
                    shape,
                    axis: axis.context("matching_zero requires one growing axis")?,
                },
            );
        }
        if history.is_empty() {
            ensure!(
                mask.is_none_or(|m| m == &ids[1]),
                "uncached mask must cover the prompt"
            );
        } else {
            feedback::validate_successors(p, history.keys().map(|k| (k, k)))?;
        }
        Ok(Self {
            entry: entry.clone(),
            ports: b,
            history,
        })
    }
}

/// One prepared generation interface. Every request starts from empty history.
pub struct TextGenerator<'a> {
    image: Option<Arc<nxrt_session::Tensor>>,
    binding: Binding,
    runtime: &'a mut ProgramRuntime,
    scope: crate::ProcessorAllocationScope,
    tokenizer: Tokenizer,
    sources: &'a Names<TensorBytes>,
    key: String,
}
#[derive(Debug, PartialEq, Eq)]
pub struct GeneratedTokens {
    /// Selected IDs including the terminating ID, if any.
    pub selected: Vec<u32>,
    pub stopped: bool,
    /// Prompt plus selected IDs already fed back to the graph.
    pub consumed: usize,
}

/// Retain immutable tokenizer and template storage for views of the selected program.
/// Tensor-only callers never parse a tokenizer.
#[derive(Default)]
pub(super) struct GenerationAssets {
    sources: Names<TensorBytes>,
    loaded: Names<Tokenizer>,
}
impl GenerationAssets {
    pub(super) fn for_program(product: &Product, doc: &Document, entry: &str) -> Self {
        let mut assets = Self::default();
        for view in doc.interfaces.values().filter(|v| {
            v.program.as_deref() == Some(entry) && v.contract.as_deref() == Some(CONTRACT)
        }) {
            if let Ok(b) = Generation::decode(view) {
                for path in [
                    Some(b.tokenizer),
                    b.chat.as_ref().map(|c| c.template.clone()),
                    b.chat.and_then(|c| c.tool_template),
                ]
                .into_iter()
                .flatten()
                {
                    if let Some(source) = product.assets().get(&path) {
                        assets.sources.insert(path, source.clone());
                    }
                }
            }
        }
        assets
    }
    fn tokenizer(&mut self, b: &Generation) -> Result<Tokenizer> {
        let path = &b.tokenizer;
        if !self.loaded.contains_key(path) {
            let bytes = self
                .sources
                .get(path)
                .with_context(|| format!("include tokenizer {path}"))?;
            let tokenizer = Tokenizer::from_json_bytes(bytes.as_slice(), path)?;
            self.loaded.insert(path.clone(), tokenizer);
        }
        let tokenizer = &self.loaded[path];
        nxrt_model_io::program::validate_generation_tokenizer(tokenizer, b)?;
        Ok(tokenizer.clone())
    }
}

impl super::ApplicationModel {
    /// Borrow a generation view of the selected tensor program. The original
    /// sessions and memory authority remain with this model across requests.
    pub fn generator(&mut self, key: &str) -> Result<TextGenerator<'_>> {
        let super::Backend::Program(owner) = &mut self.backend else {
            bail!("select a v3 logits program")
        };
        let super::PublicPlan::Tensor {
            entry: super::TensorEntry::Program(entry),
            ..
        } = &owner.plan
        else {
            bail!("select the logits program directly to use a generation driver")
        };
        let runtime = &mut owner.runtime;
        let resolved = runtime.package();
        let binding = Binding::resolve(resolved, entry, key)?;
        let tokenizer = owner.generation.tokenizer(&binding.ports)?;
        Ok(TextGenerator {
            image: None,
            sources: &owner.generation.sources,
            scope: owner.scope.clone(),
            runtime,
            tokenizer,
            binding,
            key: key.into(),
        })
    }
}

impl TextGenerator<'_> {
    /// Bind pixels to this generator only. The program owns resizing and projection.
    pub fn with_image(mut self, image: Arc<nxrt_session::Tensor>) -> Result<Self> {
        let key = self
            .rgb()
            .context("select a chat interface declaring rgb")?;
        let doc = self.runtime.package().declaration().document();
        let input = &doc.programs[&self.binding.entry].inputs[key];
        image.validated_byte_len()?;
        crate::pipeline::program::check_tensor(
            &TensorType {
                dtype: input.dtype,
                shape: input.shape.clone(),
            },
            &image,
            &mut Names::new(),
            None,
        )
        .with_context(|| format!("inputs.{key}: incompatible chat image"))?;
        ensure!(
            image.dtype == DataType::Uint8
                && matches!(image.shape.as_slice(), [1,h,w,3] if *h > 0 && *w > 0),
            "supply oriented uint8 RGB pixels [1,H,W,3]"
        );
        self.image = Some(image);
        Ok(self)
    }

    fn rgb(&self) -> Option<&str> {
        self.binding.ports.chat.as_ref()?.rgb.as_deref()
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let p = &self.binding.ports;
        Ok(self.tokenizer.encode_with_options(
            text,
            TokenizationOptions {
                add_special: p.add_special,
                parse_special: p.parse_special,
            },
        )?)
    }

    /// Render a bounded conversation with the selected package's template.
    pub fn encode_chat(
        &self,
        messages: &[nxrt_model_io::ChatMessage],
        tools_json: Option<&str>,
        limits: nxrt_model_io::TemplateLimits,
    ) -> Result<Vec<u32>> {
        let chat = self.binding.ports.chat.as_ref().with_context(|| {
            format!(
                "interfaces.{}: declare parameters.chat or supply an already formatted text prompt",
                self.key
            )
        })?;
        ensure!(!messages.is_empty(), "supply at least one chat message");
        let mut images = 0;
        for (i, message) in messages.iter().enumerate() {
            use nxrt_model_io::{ChatRole, TemplateContent, TemplateContentPart as Part};
            if let TemplateContent::Parts(parts) = &message.content {
                for part in parts {
                    match part {
                        Part::Image if message.role == ChatRole::User => images += 1,
                        Part::ToolReference { .. } | Part::Text { .. } => {}
                        _ => bail!("messages[{i}]: unsupported media kind or role"),
                    }
                }
            }
        }
        ensure!(
            images == usize::from(chat.rgb.is_some()) && chat.rgb.is_some() == self.image.is_some(),
            "match one user image slot and one RGB tensor to a chat interface declaring rgb, or omit both for text"
        );
        let template = nxrt_model_io::program::generation_template(chat, self.sources)?;
        let rendered = template
            .render_with_limited_kwargs(
                messages,
                tools_json,
                true,
                None,
                &Default::default(),
                limits,
            )
            .with_context(|| format!("render interfaces.{} using {}", self.key, chat.template))?;
        Ok(self.tokenizer.encode_with_options(
            &rendered,
            TokenizationOptions {
                add_special: chat.add_special,
                parse_special: chat.parse_special,
            },
        )?)
    }

    /// Execute up to limit selections. No partial result escapes on failure.
    /// A zero limit validates the request without running the program.
    /// The byte and instruction budget applies independently to each graph call.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        limit: usize,
        request: SelectionRequest,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<GeneratedTokens> {
        ensure!(!cancelled(), "generation cancelled");
        let mut selector = self.prepare(prompt, limit, request)?;
        self.drive(
            prompt,
            limit,
            &mut selector,
            budget,
            cancelled,
            |_, _, _| Ok(()),
        )
    }

    /// Replace only final token selection. The declared processors and
    /// vocabulary checks still apply to every custom selection.
    pub fn generate_text(
        &mut self,
        prompt: &[u32],
        limit: usize,
        sampler: Option<Box<dyn crate::Sampler>>,
        budget: Budget,
    ) -> Result<crate::Utf8Text> {
        let mut selector = self.prepare(prompt, limit, Default::default())?;
        selector.sampler = sampler;
        let tokens = self.drive(
            prompt,
            limit,
            &mut selector,
            budget,
            &|| false,
            |_, _, _| Ok(()),
        )?;
        let visible = &tokens.selected[..tokens.selected.len() - usize::from(tokens.stopped)];
        let text = selector.decode(&self.tokenizer, visible)?;
        let mut output = crate::Utf8TextBuilder::new(
            self.scope.clone(),
            text.len(),
            crate::ProcessorAllocationRole::Output,
        );
        output.append(&text)?;
        Ok(output.snapshot())
    }

    pub(super) fn prepare(
        &self,
        prompt: &[u32],
        limit: usize,
        request: SelectionRequest,
    ) -> Result<TokenSelector> {
        ensure!(
            self.rgb().is_some() == self.image.is_some(),
            "supply the required chat image"
        );
        self.validate_prompt(prompt, limit)?;
        let view = &self.runtime.package().declaration().document().interfaces[&self.key];
        TokenSelector::bind(
            &self.key,
            view,
            &self.tokenizer,
            request,
            self.scope.clone(),
        )
    }

    fn validate_prompt(&self, prompt: &[u32], limit: usize) -> Result<()> {
        let b = &self.binding.ports;
        ensure!(
            !prompt.is_empty()
                && prompt
                    .len()
                    .checked_add(limit.saturating_sub(1))
                    .is_some_and(|n| n <= b.max_rows),
            "supply a nonempty prompt and generation limit within {} consumed rows",
            b.max_rows
        );
        ensure!(
            prompt.iter().all(|&id| (id as usize) < b.input_rows()
                && self.tokenizer.token_id_inventory().contains(id)),
            "prompt contains an undefined token"
        );
        Ok(())
    }

    /// The package selects a dialect independently of host tool authority.
    pub fn tool_protocol(&self) -> Result<nxrt_metadata::ToolProtocol> {
        let declaration = self
            .binding
            .ports
            .chat
            .as_ref()
            .and_then(|chat| chat.tool_protocol.as_ref())
            .context("declare chat.tool_protocol for tool-aware logits generation")?;
        Ok(nxrt_metadata::ToolProtocol::from_declaration(declaration)?)
    }

    /// Generate privately. Neither provisional envelopes nor truncated calls
    /// are visible to callers. All selector and feedback state is request-local.
    pub fn generate_tools(
        &mut self,
        prompt: &[u32],
        limit: usize,
        mut request: SelectionRequest,
        policy: crate::ToolCallPolicy,
        budget: Budget,
        control: crate::GenerationControl,
    ) -> Result<(GeneratedTokens, super::tools::ToolReply)> {
        control.check(crate::GenerationBoundary::BeforeWorkflowNode)?;
        self.validate_prompt(prompt, limit)?;
        ensure!(
            request.constraint.is_none(),
            "the tool protocol owns the wire grammar, omit the additional output constraint"
        );
        let protocol = self.tool_protocol()?;
        request.constraint = super::tools::constraint(protocol, &policy)?;
        let view = &self.runtime.package().declaration().document().interfaces[&self.key];
        let (mut selector, observer) = TokenSelector::bind_tools(
            view,
            &self.tokenizer,
            request,
            self.scope.clone(),
            protocol,
            policy,
            limit,
        )?;

        let result = self.drive(
            prompt,
            limit,
            &mut selector,
            budget,
            &|| control.cancellation_requested(),
            |_, _, _| Ok(()),
        )?;
        let visible = &result.selected[..result.selected.len() - usize::from(result.stopped)];
        let wire = selector.decode(&self.tokenizer, visible)?;
        let reply = super::tools::ToolReply::commit(wire, observer, control)?;
        Ok((result, reply))
    }

    pub(super) fn drive(
        &mut self,
        prompt: &[u32],
        limit: usize,
        selector: &mut TokenSelector,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
        mut publish: impl FnMut(TokenEvent, &Tokenizer, &[u32]) -> Result<()>,
    ) -> Result<GeneratedTokens> {
        ensure!(!cancelled(), "generation cancelled");
        let b = &self.binding.ports;
        let mut result = GeneratedTokens {
            selected: vec![],
            consumed: 0,
            stopped: false,
        };
        if limit == 0 {
            return Ok(result);
        }
        let mut scores = if selector.borrows_scores() {
            None
        } else {
            Some(
                self.scope
                    .allocate::<f32>(b.vocab_size, crate::ProcessorAllocationRole::Scratch)?,
            )
        };
        let allocator = self.runtime.allocator();
        let mut carry = Names::new();
        for (k, x) in &self.binding.history {
            carry.insert(
                k.clone(),
                Arc::new(allocator.zeros(x.dtype, x.shape.clone())?),
            );
        }
        for step in 0..limit {
            ensure!(!cancelled(), "generation cancelled");
            let rows = prompt.len() + step;
            let start = if carry.is_empty() { 0 } else { result.consumed };
            let n = rows - start;
            let mut feeds = std::mem::take(&mut carry);
            let mut admission = budget;
            if let (Some(name), Some(image)) = (self.rgb(), &self.image) {
                admission.charge(
                    nxrt_ir::checked_expected_bytes(image.dtype, &image.shape)
                        .context("image byte overflow")?,
                )?;
                feeds.insert(name.into(), Arc::clone(image));
            }
            let mut input =
                |key: &str, len: usize, values: &mut dyn Iterator<Item = i64>| -> Result<()> {
                    admission.charge(len.checked_mul(8).context("sequence byte overflow")?)?;
                    let mut t = allocator.zeros(DataType::Int64, vec![1, len])?;
                    for (dest, v) in t.unique_host_bytes_mut()?.chunks_exact_mut(8).zip(values) {
                        dest.copy_from_slice(&v.to_ne_bytes());
                    }
                    feeds.insert(key.into(), Arc::new(t));
                    Ok(())
                };
            let mut ids = prompt
                .iter()
                .chain(&result.selected)
                .skip(start)
                .map(|&x| i64::from(x));
            input(&b.ids, n, &mut ids)?;
            if let Some(k) = &b.positions {
                input(k, n, &mut (start as i64..rows as i64))?;
            }
            if let Some(k) = &b.mask {
                input(k, rows, &mut std::iter::repeat(1))?;
            }
            let clock = std::time::Instant::now();
            let mut values = self
                .runtime
                .run_shared(&self.binding.entry, feeds, budget, cancelled)?
                .values;
            let elapsed = clock.elapsed();
            let mut feedback_bytes = 0usize;
            for (key, h) in &self.binding.history {
                let next = values.remove(key).context("missing feedback result")?;
                ensure!(
                    next.shape[h.axis] == rows,
                    "{key}: feedback must grow to {rows} consumed rows"
                );
                feedback_bytes = nxrt_ir::checked_expected_bytes(h.dtype, &next.shape)
                    .and_then(|n| feedback_bytes.checked_add(n))
                    .context("feedback byte count overflow")?;
                carry.insert(key.clone(), next);
            }
            let logits = values.get(&b.logits).context("missing logits")?;
            let device_token = if scores.is_none() {
                self.runtime.greedy_token(&self.binding.entry, logits)?
            } else {
                None
            };
            let (token, stop) = if let Some(token) = device_token {
                drop(values);
                selector.finish_greedy(token)?
            } else {
                let data = logits
                    .try_as_slice_f32()
                    .context("provide host-readable float32 logits")?;
                let row = &data[data.len() - b.vocab_size..];
                if let Some(scores) = &mut scores {
                    scores.as_mut_slice().copy_from_slice(row);
                    drop(values);
                    let text = if selector.needs_text() {
                        selector.decode(&self.tokenizer, &result.selected)?
                    } else {
                        String::new()
                    };
                    let context = crate::ProcessorContext {
                        prompt_tokens: prompt,
                        generated_tokens: &result.selected,
                        generated_text: &text,
                        step,
                    };
                    selector.select(scores.as_mut_slice(), &context)?
                } else {
                    let selected = selector.select_borrowed(row)?;
                    drop(values);
                    selected
                }
            };
            ensure!(!cancelled(), "generation cancelled");
            result.consumed = rows;
            result.selected.push(token);
            result.stopped = stop;
            let visible = &result.selected[..result.selected.len() - usize::from(stop)];
            publish(
                TokenEvent {
                    text: None,
                    elapsed,
                    feedback_bytes,
                    changed: false,
                    token,
                    consumed: rows,
                    stopped: stop,
                },
                &self.tokenizer,
                visible,
            )?;
            if stop {
                break;
            }
        }
        Ok(result)
    }
}

use super::{
    ApplicationModel, NoInput, StreamOutcome, StreamRequest, StreamRun,
    transport::{self, Limits as QueueLimits, Payload},
};

/// One selected token. Consumed counts rows already submitted to the program
/// and excludes this selection, including when it is the stop token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenEvent {
    /// Time spent executing the tensor program for this selection.
    pub elapsed: std::time::Duration,
    /// Logical tensor bytes carried to the next step, excluding logits.
    pub feedback_bytes: usize,
    /// Whether the requested snapshot changed from the previous visible text.
    pub changed: bool,
    /// Replace the previous snapshot. Never includes the selected stop ID.
    pub text: Option<Box<str>>,
    pub token: u32,
    pub consumed: usize,
    pub stopped: bool,
}

impl Payload for TokenEvent {
    fn retained_bytes(&self) -> usize {
        std::mem::size_of::<Self>().saturating_add(self.text.as_deref().map_or(0, str::len))
    }
}

/// Text is encoded by the selected view's tokenizer on the model owner.
pub enum TokenPrompt {
    Ids(Vec<u32>),
    /// Render the entire request once before admission to the selector loop.
    Chat {
        image: Option<Arc<nxrt_session::Tensor>>,
        messages: Vec<nxrt_model_io::ChatMessage>,
        tools_json: Option<String>,
        limits: nxrt_model_io::TemplateLimits,
        max_tokens: std::num::NonZeroUsize,
    },
    Text {
        prompt: String,
        max_tokens: std::num::NonZeroUsize,
    },
}

impl TokenPrompt {
    /// Decode a JSON array of messages for bindings, keeping the template and
    /// tokenization policy on the selected model owner.
    pub fn chat_json(
        messages: &str,
        tools_json: Option<&str>,
        limits: nxrt_model_io::TemplateLimits,
        max_tokens: std::num::NonZeroUsize,
    ) -> Result<Self> {
        let messages: Vec<nxrt_model_io::ChatMessage> = serde_json::from_str(messages)
            .context("supply a JSON array of chat messages with role and content")?;
        Ok(Self::Chat {
            image: None,
            messages,
            tools_json: tools_json.map(str::to_owned),
            limits,
            max_tokens,
        })
    }
}

/// Snapshot boundaries are token boundaries. Decoding the complete prefix
/// allows the tokenizer to revise text across the prompt boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TokenRendering {
    #[default]
    Ids,
    Generated,
    WithPrompt,
}

/// Request-local generation over a prepared logits program. Held output
/// leases count against both bounds until the caller releases them.
pub struct TokenStream {
    pub rendering: TokenRendering,
    pub interface: String,
    pub prompt: TokenPrompt,
    /// Zero completes the stream without a token event or consumed rows.
    pub limit: usize,
    pub selection: SelectionRequest,
    /// Omission applies the same per-call budget as finite tensor execution.
    pub step: Option<Budget>,
    pub output: QueueLimits,
}
impl StreamRequest for TokenStream {
    type Model = ApplicationModel;
    type Input = NoInput;
    type Output = TokenEvent;
    type Outcome = StreamOutcome;
    fn open<'a>(
        &'a self,
        model: &'a mut ApplicationModel,
    ) -> Result<(StreamRun<Self>, impl FnOnce() + 'a)> {
        ensure!(
            self.limit == 0 || self.output.bytes.get() >= std::mem::size_of::<TokenEvent>(),
            "allow at least {} bytes for a token event",
            std::mem::size_of::<TokenEvent>()
        );
        let step = match (&model.backend, self.step) {
            (_, Some(budget)) => budget,
            (super::Backend::Program(owner), None) => owner.finite_budget(),
            _ => bail!("select a v3 logits program"),
        };
        let mut generator = model.generator(&self.interface)?;
        let prompt: std::borrow::Cow<'_, [u32]> = match &self.prompt {
            TokenPrompt::Ids(ids) => std::borrow::Cow::Borrowed(ids),
            TokenPrompt::Chat {
                image,
                messages,
                tools_json,
                limits,
                max_tokens,
            } => {
                if let Some(rgb) = image {
                    generator = generator.with_image(Arc::clone(rgb))?;
                }
                let ids = generator.encode_chat(messages, tools_json.as_deref(), *limits)?;
                ensure!(
                    ids.len() <= max_tokens.get(),
                    "encoded chat exceeds the limit of {max_tokens} tokens"
                );
                std::borrow::Cow::Owned(ids)
            }
            TokenPrompt::Text { prompt, max_tokens } => {
                let ids = generator.encode(prompt)?;
                ensure!(
                    ids.len() <= max_tokens.get(),
                    "encoded prompt exceeds the limit of {max_tokens} tokens"
                );
                std::borrow::Cow::Owned(ids)
            }
        };
        let mut selector = generator.prepare(&prompt, self.limit, self.selection.clone())?;
        let (mut prefix, mut previous) =
            if self.limit > 0 && self.rendering == TokenRendering::WithPrompt {
                (prompt.to_vec(), generator.tokenizer.decode(&prompt)?)
            } else {
                (Vec::new(), String::new())
            };
        let mut ports = transport::open(
            self.output,
            self.output,
            StreamOutcome::Failed(anyhow::anyhow!("token worker stopped, reopen the model")),
        );
        ports.sender.finish();
        Ok(StreamRun::bind(ports, move |mut worker| {
            let control = worker.control();
            let result = generator.drive(
                &prompt,
                self.limit,
                &mut selector,
                step,
                &|| control.cancelled(),
                |mut event, tokenizer, visible| {
                    if self.rendering != TokenRendering::Ids {
                        let ids = if self.rendering == TokenRendering::WithPrompt {
                            if !event.stopped {
                                prefix.push(event.token);
                            }
                            &prefix[..]
                        } else {
                            visible
                        };
                        let text = tokenizer.decode(ids)?;
                        event.changed = text != previous;
                        previous.clone_from(&text);
                        event.text = Some(text.into_boxed_str());
                    }
                    ensure!(
                        worker
                            .publish_interruptible(event, "token event")?
                            .is_continue(),
                        "token stream cancelled"
                    );
                    Ok(())
                },
            );
            worker.complete(match result {
                Ok(_) => StreamOutcome::Completed,
                Err(_) if control.cancelled() => StreamOutcome::Cancelled,
                Err(e) => StreamOutcome::Failed(e),
            });
        }))
    }
}

impl super::StreamRunner<super::FiniteModel> {
    /// Borrow the resident tensor program until the stream terminates.
    pub fn start_tokens(&mut self, request: TokenStream) -> Result<StreamRun<TokenStream>> {
        self.start_on(request, |model| match model {
            super::FiniteModel::Tensors(model) => Ok(&mut model.0),
            _ => bail!("prepare the v3 logits program to start token generation"),
        })
    }
}

impl super::TensorModel {
    /// Borrow the same logits owner used for raw and streamed calls.
    pub fn generator(&mut self, key: &str) -> Result<TextGenerator<'_>> {
        self.0.generator(key)
    }
    pub fn generation_budget(&self) -> Result<Budget> {
        let super::Backend::Program(owner) = &self.0.backend else {
            bail!("select a v3 logits program")
        };
        Ok(owner.finite_budget())
    }
}

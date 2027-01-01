//! Compile one v3 selection policy per logical row. Ordinary request
//! constraints run before the authored, independently parameterized stages.
use super::*;
use crate::config::{
    AdaptivePConfig, DryConfig, DynamicTemperatureConfig, MirostatConfig, MirostatVersion,
    XtcConfig,
};
use crate::pipeline::token_policy::SelectionVocabulary;
use anyhow::{Result, bail, ensure};
use nxrt_metadata::program::Interface;
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Select {
    Greedy,
    Categorical,
    Mirostat,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    select: Select,
    #[serde(default)]
    stages: Vec<Value>,
    adaptive_p: Option<Adaptive>,
    mirostat: Option<Miro>,
    seed: Option<u64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Adaptive {
    target: f32,
    decay: f32,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Miro {
    version: u8,
    tau: f32,
    eta: f32,
}
#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Temperature {
    Fixed(f32),
    Dynamic {
        value: f32,
        range: f32,
        exponent: f32,
    },
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Stage {
    TopK(usize),
    TopP(f32),
    MinP(f32),
    TopA(f32),
    TypP(f32),
    TopNSigma(f32),
    Temperature(Temperature),
    Penalties {
        repetition: f32,
        frequency: f32,
        presence: f32,
        window: Option<usize>,
    },
    Dry {
        multiplier: f32,
        base: f32,
        allowed_length: usize,
        sequence_breakers: Vec<Vec<u32>>,
        window: Option<usize>,
    },
    Xtc {
        probability: f32,
        threshold: f32,
    },
    Infill(bool),
}
impl Stage {
    fn lower(self, options: &mut GenerateOptions) -> SamplerStage {
        use SamplerStage as S;
        match self {
            Self::TopK(x) => {
                options.top_k = x;
                S::TopK
            }
            Self::TopP(x) => {
                options.top_p = x;
                S::TopP
            }
            Self::MinP(x) => {
                options.min_p = x;
                S::MinP
            }
            Self::TopA(x) => {
                options.top_a = x;
                S::TopA
            }
            Self::TypP(x) => {
                options.typical_p = x;
                S::TypicalP
            }
            Self::TopNSigma(x) => {
                options.top_n_sigma = x;
                S::TopNSigma
            }
            Self::Temperature(t) => {
                options.temperature = match t {
                    Temperature::Fixed(x) => x,
                    Temperature::Dynamic {
                        value,
                        range,
                        exponent,
                    } => {
                        options.dynamic_temperature =
                            Some(DynamicTemperatureConfig { range, exponent });
                        value
                    }
                };
                S::Temperature
            }
            Self::Penalties {
                repetition,
                frequency,
                presence,
                window,
            } => {
                options.repetition_penalty = repetition;
                options.frequency_penalty = frequency;
                options.presence_penalty = presence;
                options.penalty_window = window;
                S::Penalties
            }
            Self::Dry {
                multiplier,
                base,
                allowed_length,
                sequence_breakers,
                window,
            } => {
                options.dry = Some(DryConfig {
                    multiplier,
                    base,
                    allowed_length,
                    sequence_breakers,
                    window,
                });
                S::Dry
            }
            Self::Xtc {
                probability,
                threshold,
            } => {
                options.xtc = Some(XtcConfig {
                    probability,
                    threshold,
                });
                S::Xtc
            }
            Self::Infill(_) => S::Infill,
        }
    }
}

/// Overrides replace the whole policy. Constraints apply to either choice.
#[derive(Default, Clone)]
pub struct SelectionRequest {
    pub sampling: Option<Value>,
    pub seed: Option<u64>,
    pub constraint: Option<GenerateConstraint>,
    pub logit_bias: std::collections::BTreeMap<TokenId, crate::logits::LogitBias>,
}

impl SelectionRequest {
    /// Replace the package policy with one complete JSON sampling object.
    /// Contract validation runs during request binding, before decoding.
    pub fn from_sampling_json(bytes: &[u8]) -> Result<Self> {
        let sampling: Value =
            serde_json::from_slice(bytes).context("supply a UTF-8 JSON sampling policy")?;
        ensure!(
            sampling.is_object(),
            "supply a sampling object containing select"
        );
        Ok(Self {
            sampling: Some(sampling),
            ..Default::default()
        })
    }
}

/// A single request's selection stream. The driver owns token history and
/// supplies it through ProcessorContext. Discard this stream on failure.
pub struct TokenSelector {
    options: GenerateOptions,
    chain: ProcessorChain,
    rng: crate::sampling::SamplingRng,
    inventory: nxrt_metadata::TokenIdInventory,
    width: usize,
    pub(crate) sampler: Option<Box<dyn crate::Sampler>>,
}

impl TokenSelector {
    pub(crate) fn decode(&self, tokenizer: &Tokenizer, tokens: &[u32]) -> Result<String> {
        Ok(tokenizer.decode_with_preserved_tokens(tokens, &self.options.preserved_tokens)?)
    }

    pub(crate) fn needs_text(&self) -> bool {
        self.sampler.is_some() || self.options.constraint.is_some()
    }
    /// Bind the token-selection part of a generation interface. The caller
    /// resolves the tokenizer asset and graph ports before starting a row.
    pub fn bind(
        name: &str,
        view: &Interface,
        tokenizer: &Tokenizer,
        request: SelectionRequest,
        scope: crate::ProcessorAllocationScope,
    ) -> Result<Self> {
        Self::compile(view, tokenizer, request, scope, None)
            .map(|(selector, _)| selector)
            .with_context(|| format!("interfaces.{name}.parameters"))
    }
    pub(crate) fn bind_tools(
        view: &Interface,
        tokenizer: &Tokenizer,
        request: SelectionRequest,
        scope: crate::ProcessorAllocationScope,
        protocol: nxrt_metadata::ToolProtocol,
        policy: crate::ToolCallPolicy,
        limit: usize,
    ) -> Result<(Self, crate::pipeline::ToolCallStagedOutputObserver)> {
        let (selector, observer) = Self::compile(
            view,
            tokenizer,
            request,
            scope,
            Some((protocol, policy, limit)),
        )?;
        Ok((
            selector,
            observer.context("bind the requested tool observer")?,
        ))
    }

    fn compile(
        view: &Interface,
        tokenizer: &Tokenizer,
        request: SelectionRequest,
        scope: crate::ProcessorAllocationScope,
        tools: Option<(nxrt_metadata::ToolProtocol, crate::ToolCallPolicy, usize)>,
    ) -> Result<(Self, Option<crate::pipeline::ToolCallStagedOutputObserver>)> {
        ensure!(
            view.contract.as_deref() == Some("pkg.nxrt.text.generate@1"),
            "expected a logits generation interface"
        );
        let params = view
            .parameters
            .as_ref()
            .context("missing generation parameters")?;
        let width = usize::deserialize(params.get("vocab_size").context("missing vocab_size")?)
            .context("vocab_size")?;
        let stops: Vec<u32> = Vec::deserialize(params.get("stop_ids").context("missing stop_ids")?)
            .context("stop_ids")?;
        let default = params.get("sampling").context("missing sampling policy")?;
        let vocabulary = SelectionVocabulary::for_declared_width(tokenizer, Some(width))?;
        let inventory = tokenizer.token_id_inventory();
        let mut seen = std::collections::BTreeSet::new();
        for &id in &stops {
            ensure!(
                (id as usize) < width && inventory.contains(id) && seen.insert(id),
                "stop_ids: duplicate or undefined token {id}"
            );
        }
        let SelectionPlan {
            mut options,
            stages,
        } = lower(default, stops, request)?;
        let mut observer = None;
        let mut execution = None;
        if let Some((protocol, policy, limit)) = tools {
            options.max_new_tokens = limit;
            crate::engine::preserve_tool_protocol_markers(
                tokenizer,
                protocol,
                &mut options.preserved_tokens,
            )?;
            execution = options.prepare_text_execution(
                Some(tokenizer),
                &scope,
                crate::text_execution::TextExecutionDemand::Required,
            )?;
            let owner = execution
                .as_ref()
                .context("prepare tool grammar resources")?;
            owner.prepare_tool_catalog(&options, &policy)?;
            observer = Some(
                crate::pipeline::ToolCallStagedOutputObserver::new(
                    protocol,
                    policy,
                    options.preserved_tokens.clone(),
                )
                .bind_parameter_catalog(Some(owner))?,
            );
        } else if matches!(
            options.constraint,
            Some(GenerateConstraint::LarkCatalog { .. })
        ) {
            execution = options.prepare_text_execution(
                Some(tokenizer),
                &scope,
                crate::text_execution::TextExecutionDemand::Required,
            )?;
            execution
                .as_ref()
                .context("prepare grammar resources")?
                .prepare_tool_catalog(&options, &crate::ToolCallPolicy::Disabled)?;
        }
        let mut chain = build_selection_chain(
            &options,
            Some(tokenizer),
            SelectionOwner::Program,
            None,
            scope,
            Some(vocabulary),
            execution,
        )?;
        let mut infill = None;
        for (index, kind, local) in stages {
            if kind == SamplerStage::Infill && infill.is_none() {
                let endings = terminal_token_ids(&options);
                let fallback = *endings.first().context("infill requires stop_ids")?;
                infill = Some(std::sync::Arc::new(InfillContract::new(
                    tokenizer, endings, fallback,
                )?));
            }
            append_sampler_stage(&mut chain, &local, kind, !options.greedy, infill.as_ref())
                .with_context(|| format!("sampling.stages[{index}]"))?;
        }
        if options.adaptive_p.target >= 0.0 {
            chain.add(Box::new(AdaptivePProcessor::new(options.adaptive_p)?));
        }
        let rng = crate::sampling::SamplingRng::new(options.seed);
        Ok((
            Self {
                options,
                chain,
                rng,
                inventory: inventory.clone(),
                width,
                sampler: None,
            },
            observer,
        ))
    }

    /// Only a dense, unprocessed greedy row can be reduced without
    /// materializing writable scores or notifying a processor.
    pub(crate) fn borrows_scores(&self) -> bool {
        self.options.greedy
            && self.sampler.is_none()
            && self.chain.is_empty()
            && self.inventory.contiguous_prefix_len() >= self.width
    }

    pub(crate) fn select_borrowed(&self, row: &[f32]) -> Result<(TokenId, bool)> {
        ensure!(self.borrows_scores(), "selection requires writable logits");
        ensure!(
            row.len() == self.width && !row.is_empty(),
            "invalid logits width"
        );
        ensure!(
            row.iter().all(|v| v.is_finite()),
            "nonfinite score for a defined token"
        );
        self.finish_greedy(crate::sampling::sample_greedy(row))
    }

    pub(crate) fn finish_greedy(&self, token: TokenId) -> Result<(TokenId, bool)> {
        ensure!(
            self.borrows_scores() && (token as usize) < self.width,
            "invalid greedy token {token}"
        );
        Ok((token, self.options.eos_token_ids.contains(&token)))
    }

    /// Process the last valid row in place. Returns the selected ID and
    /// whether it terminates generation, before any model cursor advances.
    pub fn select(
        &mut self,
        row: &mut [f32],
        context: &ProcessorContext,
    ) -> Result<(TokenId, bool)> {
        ensure!(
            row.len() == self.width,
            "logits width must match vocab_size {}",
            self.width
        );
        ensure!(
            self.inventory
                .ids()
                .iter()
                .all(|&id| row.get(id as usize).is_none_or(|v| v.is_finite())),
            "nonfinite score for a defined token"
        );
        let token = match self.sampler.as_deref_mut() {
            Some(sampler) => select_next_token_with_sampler(row, context, &self.chain, sampler)?,
            None => {
                select_next_token_with_rng(row, context, &self.options, &self.chain, &mut self.rng)?
            }
        };
        ensure!(
            self.inventory.contains(token)
                && row.get(token as usize).is_some_and(|v| v.is_finite()),
            "no eligible token after sampling: token {token} is undefined or masked, choose a finite vocabulary entry"
        );
        Ok((token, self.options.eos_token_ids.contains(&token)))
    }
}

struct SelectionPlan {
    options: GenerateOptions,
    stages: Vec<(usize, SamplerStage, GenerateOptions)>,
}
pub(crate) fn validate_policy(default: &Value, stops: &[u32]) -> Result<()> {
    lower(default, stops.to_vec(), SelectionRequest::default()).map(drop)
}
fn lower(default: &Value, stops: Vec<u32>, request: SelectionRequest) -> Result<SelectionPlan> {
    let effective = request.sampling.as_ref().unwrap_or(default);
    if let Some(stages) = effective.get("stages").and_then(Value::as_array) {
        ensure!(
            stages.len() <= SamplerSequence::MAX_STAGES,
            "sampling.stages exceeds 64 entries"
        );
    }
    let policy = Policy::deserialize(effective).context("sampling")?;
    let greedy = matches!(policy.select, Select::Greedy);
    let miro = matches!(policy.select, Select::Mirostat);
    ensure!(
        miro == policy.mirostat.is_some() && (!miro || policy.stages.len() <= 1),
        "sampling.mirostat requires select mirostat and at most one fixed temperature"
    );
    ensure!(
        policy.adaptive_p.is_none() || matches!(policy.select, Select::Categorical),
        "sampling.adaptive_p requires categorical selection"
    );
    let mut options = GenerateOptions {
        greedy,
        seed: request.seed.or(policy.seed),
        constraint: request.constraint,
        logit_bias: request.logit_bias,
        eos_token_ids: stops,
        sampler_order: Some(SamplerSequence::new(vec![]).map_err(anyhow::Error::msg)?),
        ..Default::default()
    };
    if let Some(m) = policy.mirostat {
        let version = match m.version {
            1 => MirostatVersion::V1,
            2 => MirostatVersion::V2,
            _ => bail!("sampling.mirostat.version must be 1 or 2"),
        };
        options.mirostat = Some(MirostatConfig {
            version,
            tau: m.tau,
            eta: m.eta,
        });
        if let Some(stage) = policy.stages.first() {
            let Stage::Temperature(Temperature::Fixed(t)) =
                serde_json::from_value(stage.clone()).context("sampling.stages[0]")?
            else {
                bail!("sampling.stages[0]: mirostat permits only fixed temperature")
            };
            options.temperature = t;
        }
    }
    options.validate().context("sampling")?;
    let mut stages = Vec::new();
    if !miro {
        for (index, value) in policy.stages.into_iter().enumerate() {
            let append = || -> Result<()> {
                let stage: Stage = serde_json::from_value(value)?;
                ensure!(
                    !greedy || matches!(stage, Stage::Penalties { .. } | Stage::Dry { .. }),
                    "greedy permits only penalties and dry"
                );
                if matches!(stage, Stage::Infill(false)) {
                    return Ok(());
                }
                if matches!(stage, Stage::Infill(true)) {
                    ensure!(
                        !options.eos_token_ids.is_empty(),
                        "infill requires stop_ids"
                    );
                }
                let mut local = GenerateOptions {
                    seed: options.seed,
                    ..Default::default()
                };
                let kind = stage.lower(&mut local);
                local.validate()?;
                stages.push((index, kind, local));
                Ok(())
            };
            append().with_context(|| format!("sampling.stages[{index}]"))?;
        }
    }
    if let Some(a) = policy.adaptive_p {
        options.adaptive_p = AdaptivePConfig {
            target: a.target,
            decay: a.decay,
        };
        options
            .adaptive_p
            .validate()
            .context("sampling.adaptive_p")?;
    }
    Ok(SelectionPlan { options, stages })
}

#[cfg(test)]
mod tests;

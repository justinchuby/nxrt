//! Request-local token selection for an explicitly authored runtime policy.
//!
//! The interpreter owns graph execution and its transaction. This host owns
//! only declared token-policy invocations; graph-owned samplers stay graphs.
use super::generation::GenerationCore;
use super::workflow::{WorkflowNodeHost, WorkflowNodeRequest};
use super::{
    GenerationStopReason, PipelineGenerateRequest, StagedOutputObservation,
    ToolCallStagedOutputObserver,
};
use crate::decode_loop::{DecodeLoopBackend, DecodeLoopState, select_and_commit_step};
use crate::{
    FinishReason, GenerateOptions, LogitsRow, ProcessorAllocationScope, ProcessorChain, TokenId,
};
use anyhow::Context as _;
use nxrt_metadata::decoder_workflow::TOKEN_POLICY_CONTRACT;
use nxrt_metadata::{ComponentImplementation, WorkflowSpec};
use nxrt_model_io::DataType;
use nxrt_model_io::Tokenizer;
use nxrt_model_io::Value;

/// A policy is hostable because its package explicitly delegates selection,
/// never because a graph resembles a sampler or carries a familiar name.
pub(crate) fn declared_policies(
    workflow: &WorkflowSpec,
) -> anyhow::Result<std::collections::BTreeSet<String>> {
    policies_for_executor(workflow, false)
}

// Only a decoder-owned executor can publish its committed logical length.
// An interpreted policy can see logits but has no authority over cache state.
fn policies_for_executor(
    workflow: &WorkflowSpec,
    owns_cache: bool,
) -> anyhow::Result<std::collections::BTreeSet<String>> {
    let mut invoked = std::collections::BTreeSet::new();
    invoked_components(&workflow.steps, &mut invoked);
    let mut policies = std::collections::BTreeSet::new();
    for (name, component) in &workflow.components {
        if !invoked.contains(name)
            || !component
                .contract
                .as_ref()
                .is_some_and(|c| c.id == TOKEN_POLICY_CONTRACT)
        {
            continue;
        }
        anyhow::ensure!(
            component
                .contract
                .as_ref()
                .is_some_and(|contract| contract.version
                    == nxrt_metadata::decoder_workflow::ITERATION_CONTRACT_VERSION),
            "runtime token-policy '{name}' declares an unsupported contract version; use the registered version 1.0 or install its exact executor"
        );
        anyhow::ensure!(
            matches!(component.implementation, ComponentImplementation::Binding),
            "token-policy component '{name}' delegates runtime selection but also declares graph execution; declare a binding component or keep the graph-owned sampler without runtime controls"
        );
        anyhow::ensure!(
            component.ports.inputs.len() == 1 && component.ports.inputs.contains_key("logits"),
            "runtime token-policy '{name}' requires its one explicit 'logits' input; declare the actual target logit edge"
        );
        let logits = &component.ports.inputs["logits"];
        anyhow::ensure!(
            matches!(logits.dtype.as_str(), "float32" | "float16" | "bfloat16")
                && (1..=3).contains(&logits.shape.len()),
            "runtime token-policy '{name}' logits declare dtype {} and rank {}; expose float32/float16/bfloat16 [vocabulary], [sequence,vocabulary] or [1,sequence,vocabulary] rather than guessing a cast or batch layout",
            logits.dtype,
            logits.shape.len()
        );
        if logits.shape.len() == 3 {
            anyhow::ensure!(
                !matches!(logits.shape[0],nxrt_metadata::TensorDimension::Fixed(extent) if extent!=1),
                "runtime token-policy '{name}' declares multiple request rows; use an explicit batched token-policy executor"
            );
        }
        anyhow::ensure!(
            component.ports.outputs.contains_key("token"),
            "runtime token-policy '{name}' has no 'token' output; declare the selected-token edge"
        );
        anyhow::ensure!(
            component.ports.outputs.keys().all(|p| matches!(
                p.as_str(),
                "token" | "active" | "done" | "accepted_len"
            ) || (owns_cache
                && matches!(p.as_str(), "cache_lengths" | "lengths"))),
            "runtime token-policy '{name}' requests outputs beyond token/active/done/accepted_len; keep cache-length and other graph state authored in the workflow"
        );
        for (port, contract) in &component.ports.outputs {
            let (dtype, rank) = match port.as_str() {
                "token" => ("int64", 2),
                "accepted_len" | "cache_lengths" | "lengths" => ("int64", 1),
                "active" | "done" => ("bool", 1),
                _ => unreachable!("output names checked above"),
            };
            anyhow::ensure!(contract.dtype==dtype && contract.shape.len()==rank && contract.shape.iter().all(|dimension|!matches!(dimension,nxrt_metadata::TensorDimension::Fixed(extent) if *extent!=1)),
                "runtime token-policy '{name}' output '{port}' must declare dtype {dtype}, rank {rank} and one request/token extent; declare the real selected-token/control row contract");
        }
        anyhow::ensure!(
            component.effects.is_empty(),
            "runtime token-policy '{name}' declares effects this selector cannot execute; move effects into their explicit workflow component"
        );
        policies.insert(name.clone());
    }
    if !policies.is_empty() {
        validate_selection_outputs(workflow, &policies)?;
    }
    Ok(policies)
}

fn invoked_components(
    steps: &[nxrt_metadata::WorkflowStep],
    names: &mut std::collections::BTreeSet<String>,
) {
    use nxrt_metadata::WorkflowStep;
    for step in steps {
        match step {
            WorkflowStep::Invoke { component, .. } => {
                names.insert(component.clone());
            }
            WorkflowStep::Sequence { steps } => invoked_components(steps, names),
            WorkflowStep::Loop { setup, steps, .. } => {
                invoked_components(setup, names);
                invoked_components(steps, names);
            }
            WorkflowStep::Branch { cases, default, .. } => {
                for branch in cases.values() {
                    invoked_components(std::slice::from_ref(branch), names);
                }
                if let Some(branch) = default {
                    invoked_components(std::slice::from_ref(branch.as_ref()), names);
                }
            }
            WorkflowStep::Emit { .. } => {}
        }
    }
}

/// Only SSA aliases of an actual delegated selection may feed generation.
/// Graph operators are opaque: their names/topology never prove token identity.
#[derive(Debug, Clone, Copy)]
enum SelectionEdgeMode<'a> {
    TokenIdentity,
    MediaDependency,
    SelectedMediaDependency(&'a str),
}

fn validate_selection_outputs(
    workflow: &WorkflowSpec,
    policies: &std::collections::BTreeSet<String>,
) -> anyhow::Result<()> {
    validate_selection_edges(workflow, policies, SelectionEdgeMode::TokenIdentity)
}

fn validate_selection_edges(
    workflow: &WorkflowSpec,
    policies: &std::collections::BTreeSet<String>,
    mode: SelectionEdgeMode<'_>,
) -> anyhow::Result<()> {
    use nxrt_metadata::{WorkflowOutputRole, WorkflowStep};
    type Owned = std::collections::BTreeSet<String>;
    fn walk(
        steps: &[WorkflowStep],
        mut owned: Owned,
        workflow: &WorkflowSpec,
        policies: &Owned,
        validate: bool,
        emits: &mut usize,
        mode: SelectionEdgeMode<'_>,
    ) -> anyhow::Result<Owned> {
        for step in steps {
            match step {
                WorkflowStep::Invoke {
                    component,
                    inputs,
                    outputs,
                    ..
                } => {
                    let transformed = matches!(
                        mode,
                        SelectionEdgeMode::MediaDependency
                            | SelectionEdgeMode::SelectedMediaDependency(_)
                    ) && inputs.values().any(|value| owned.contains(value));
                    for (port, value) in outputs {
                        if (policies.contains(component) && port == "token") || transformed {
                            owned.insert(value.clone());
                        } else {
                            owned.remove(value);
                        }
                    }
                }
                WorkflowStep::Sequence { steps } => {
                    owned = walk(steps, owned, workflow, policies, validate, emits, mode)?
                }
                WorkflowStep::Loop {
                    setup,
                    steps,
                    carried,
                    ..
                } => {
                    owned = walk(setup, owned, workflow, policies, validate, emits, mode)?;
                    let initial = carried
                        .iter()
                        .map(|carry| {
                            let source = carry.initial.as_deref().or_else(|| {
                                workflow
                                    .state
                                    .get(&carry.cell)
                                    .map(|state| state.initializer.as_str())
                            });
                            (
                                carry.cell.clone(),
                                source.is_some_and(|source| owned.contains(source)),
                            )
                        })
                        .collect::<std::collections::BTreeMap<_, _>>();
                    let mut invariant = initial.clone();
                    for _ in 0..=carried.len() {
                        let mut body = owned.clone();
                        for (cell, belongs) in &invariant {
                            if *belongs {
                                body.insert(cell.clone());
                            } else {
                                body.remove(cell);
                            }
                        }
                        let next = walk(steps, body, workflow, policies, false, emits, mode)?;
                        let refined = carried
                            .iter()
                            .map(|carry| {
                                (
                                    carry.cell.clone(),
                                    initial[&carry.cell] && next.contains(&carry.next),
                                )
                            })
                            .collect::<std::collections::BTreeMap<_, _>>();
                        if refined == invariant {
                            break;
                        }
                        invariant = refined;
                    }
                    let mut body = owned.clone();
                    for (cell, belongs) in &invariant {
                        if *belongs {
                            body.insert(cell.clone());
                        } else {
                            body.remove(cell);
                        }
                    }
                    walk(steps, body, workflow, policies, validate, emits, mode)?;
                    for (cell, belongs) in invariant {
                        if belongs {
                            owned.insert(cell);
                        } else {
                            owned.remove(&cell);
                        }
                    }
                }
                WorkflowStep::Branch {
                    cases,
                    default,
                    outputs,
                    ..
                } => {
                    let mut branches = std::collections::BTreeMap::new();
                    for (name, branch) in cases {
                        branches.insert(
                            name.clone(),
                            walk(
                                std::slice::from_ref(branch),
                                owned.clone(),
                                workflow,
                                policies,
                                validate,
                                emits,
                                mode,
                            )?,
                        );
                    }
                    let fallback = default
                        .as_ref()
                        .map(|branch| {
                            walk(
                                std::slice::from_ref(branch.as_ref()),
                                owned.clone(),
                                workflow,
                                policies,
                                validate,
                                emits,
                                mode,
                            )
                        })
                        .transpose()?;
                    for (value, sources) in outputs {
                        let all = cases.keys().all(|name| {
                            sources
                                .cases
                                .get(name)
                                .is_some_and(|source| branches[name].contains(source))
                        }) && match (&fallback, &sources.default) {
                            (Some(values), Some(source)) => values.contains(source),
                            (None, None) => true,
                            _ => false,
                        };
                        if all {
                            owned.insert(value.clone());
                        } else {
                            owned.remove(value);
                        }
                    }
                }
                WorkflowStep::Emit {
                    mode: nxrt_metadata::WorkflowEmitMode::Finalize,
                    ..
                } => {}
                WorkflowStep::Emit { value, output, .. }
                    if validate
                        && workflow.outputs.get(output).is_some_and(|o| {
                            o.role
                                == match mode {
                                    SelectionEdgeMode::TokenIdentity => WorkflowOutputRole::Tokens,
                                    SelectionEdgeMode::MediaDependency
                                    | SelectionEdgeMode::SelectedMediaDependency(_) => {
                                        WorkflowOutputRole::Audio
                                    }
                                }
                                && match mode {
                                    SelectionEdgeMode::SelectedMediaDependency(selected) => {
                                        output.as_str() == selected
                                    }
                                    _ => true,
                                }
                        }) =>
                {
                    anyhow::ensure!(
                        owned.contains(value),
                        "runtime token-policy cannot own {mode:?} output '{output}' from value '{value}': a graph-owned or mixed-branch selection reaches this emit; author the actual selected-token edge and every downstream media transformation explicitly"
                    );
                    *emits = emits
                        .checked_add(1)
                        .context("generation emit count overflow")?;
                }
                WorkflowStep::Emit { .. } => {}
            }
        }
        Ok(owned)
    }
    let mut emits = 0;
    walk(
        &workflow.steps,
        Owned::new(),
        workflow,
        policies,
        true,
        &mut emits,
        mode,
    )?;
    if let SelectionEdgeMode::SelectedMediaDependency(output) = mode {
        anyhow::ensure!(
            emits > 0,
            "selected streaming audio output '{output}' has no actual policy-dependent emit; author its selected-token dataflow inside the generation loop"
        );
    }
    anyhow::ensure!(
        !matches!(mode, SelectionEdgeMode::TokenIdentity) || emits > 0,
        "runtime token-policy has no generation-token emit supplied by its invoked selections; declare the final token output boundary"
    );
    Ok(())
}

/// Reuse the canonical causal selection proof for one explicit audio boundary.
/// An opaque graph's declared edges prove dependency, not its internal mathematics.
pub(super) fn validate_streaming_media_edges(
    workflow: &WorkflowSpec,
    output: &str,
) -> anyhow::Result<()> {
    let policies = declared_policies(workflow)?;
    anyhow::ensure!(
        policies.len() == 1,
        "streaming audio output '{output}' requires one actual delegated token policy, found {}; retain one request-local sampler/history stream",
        policies.len()
    );
    validate_selection_edges(
        workflow,
        &policies,
        SelectionEdgeMode::SelectedMediaDependency(output),
    )
}

struct AdmittedPolicy<'a> {
    tokenizer: &'a Tokenizer,
    policies: std::collections::BTreeSet<String>,
    vocabulary: SelectionVocabulary,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SelectionVocabulary {
    Fixed(std::num::NonZeroUsize),
    Dynamic { maximum: std::num::NonZeroUsize },
}
impl SelectionVocabulary {
    pub(crate) fn fixed(width: usize) -> anyhow::Result<Self> {
        std::num::NonZeroUsize::new(width)
            .map(Self::Fixed)
            .context("runtime token-policy fixed vocabulary must be nonempty")
    }
    pub(crate) fn dynamic(maximum: usize) -> anyhow::Result<Self> {
        std::num::NonZeroUsize::new(maximum)
            .map(|maximum| Self::Dynamic { maximum })
            .context("runtime token-policy dynamic vocabulary needs a nonzero explicitly admitted output bound")
    }
    pub(crate) fn preparation_width(self) -> usize {
        match self {
            Self::Fixed(width) => width.get(),
            Self::Dynamic { maximum } => maximum.get(),
        }
    }
    pub(crate) fn validate_row(self, actual: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            actual > 0,
            "runtime token-policy provider returned an empty vocabulary"
        );
        match self {
            Self::Fixed(expected) => anyhow::ensure!(
                actual == expected.get(),
                "actual runtime token-policy vocabulary {actual} differs from admitted fixed vocabulary {expected}; repair the provider output contract"
            ),
            Self::Dynamic { maximum } => anyhow::ensure!(
                actual <= maximum.get(),
                "actual runtime token-policy vocabulary {actual} exceeds admitted dynamic output bound {maximum}; repair the dynamic provider output contract"
            ),
        }
        Ok(())
    }
}
impl SelectionVocabulary {
    pub(crate) fn for_tokenizer(tokenizer: &Tokenizer) -> anyhow::Result<Self> {
        Self::dynamic(tokenizer_vocabulary(tokenizer)?)
    }
    pub(crate) fn for_declared_width(
        tokenizer: &Tokenizer,
        width: Option<usize>,
    ) -> anyhow::Result<Self> {
        let vocabulary = match width {
            Some(width) => Self::fixed(width)?,
            None => Self::for_tokenizer(tokenizer)?,
        };
        vocabulary.validate_tokenizer(tokenizer)?;
        Ok(vocabulary)
    }
    pub(crate) fn for_decoder_workflow(
        workflow: &WorkflowSpec,
        tokenizer: &Tokenizer,
        declared_model_width: Option<usize>,
    ) -> anyhow::Result<Self> {
        let policies = policies_for_executor(workflow, true)?;
        let vocabulary = if policies.is_empty() {
            match declared_model_width {
                Some(width) => Self::fixed(width)?,
                None => Self::for_tokenizer(tokenizer)?,
            }
        } else {
            resolved_selection_vocabulary(workflow, tokenizer, &policies)?
        };
        vocabulary.validate_tokenizer(tokenizer)?;
        Ok(vocabulary)
    }
    pub(crate) fn validate_tokenizer(self, tokenizer: &Tokenizer) -> anyhow::Result<()> {
        let width = self.preparation_width();
        anyhow::ensure!(
            tokenizer
                .token_id_inventory()
                .ids()
                .first()
                .is_some_and(|id| (*id as usize) < width),
            "admitted sampling output extent {width} contains no defined tokenizer ID; declare the actual output shape and provide at least one decodable generated token without changing input-only IDs"
        );
        Ok(())
    }
}
/// The defined output-ID prefix, not the count of token spellings or the
/// largest input-only/sparse special ID. Work is bounded by real vocabulary
/// entries; a forged large sparse ID cannot create a huge admission scan.
fn tokenizer_vocabulary(tokenizer: &Tokenizer) -> anyhow::Result<usize> {
    let prefix = tokenizer.contiguous_token_id_prefix_len();
    anyhow::ensure!(
        prefix > 0,
        "dynamic token-policy has no explicit sampled output extent and tokenizer has no contiguous zero-based output prefix; declare a fixed logits shape or explicit sampled bound instead of guessing from sparse/input-only IDs"
    );
    Ok(prefix)
}
fn resolved_selection_vocabulary(
    workflow: &WorkflowSpec,
    tokenizer: &Tokenizer,
    policies: &std::collections::BTreeSet<String>,
) -> anyhow::Result<SelectionVocabulary> {
    let mut fixed: Option<(&str, usize)> = None;
    for name in policies {
        if let Some(nxrt_metadata::TensorDimension::Fixed(width)) =
            workflow.components[name].ports.inputs["logits"]
                .shape
                .last()
        {
            let width = usize::try_from(*width).with_context(|| {
                format!("token-policy '{name}' has a negative/unaddressable vocabulary")
            })?;
            if let Some((previous, expected)) = fixed {
                anyhow::ensure!(
                    width == expected,
                    "fixed vocabulary conflict between runtime token-policy '{previous}'={expected} and '{name}'={width}; declare one output vocabulary for the generation stream"
                );
            }
            anyhow::ensure!(
                width > 0,
                "runtime token-policy '{name}' declares an empty logits output extent; declare the actual nonzero output shape"
            );
            fixed = Some((name.as_str(), width));
        }
    }
    let vocabulary = match fixed {
        Some((_, width)) => SelectionVocabulary::fixed(width)?,
        None => SelectionVocabulary::dynamic(tokenizer_vocabulary(tokenizer)?)?,
    };
    Ok(vocabulary)
}

fn admit_policy_abi<'a>(
    workflow: &WorkflowSpec,
    tokenizer: Option<&'a Tokenizer>,
    residency: impl FnOnce() -> anyhow::Result<super::device_ops::Residency>,
) -> anyhow::Result<Option<AdmittedPolicy<'a>>> {
    let policies = declared_policies(workflow)?;
    if policies.is_empty() {
        return Ok(None);
    }
    anyhow::ensure!(
        workflow.publication_mode == nxrt_metadata::WorkflowPublicationMode::CommitOnly,
        "runtime token-policy generation requires pipeline.workflow.publication_mode: commit_only; provisional revision transport needs a transaction-aware generation host rather than a silent publication downgrade"
    );
    if !matches!(residency()?, super::device_ops::Residency::Host) {
        return Err(crate::PackageExecutionError::RuntimeSamplingUnavailable {
            field: TOKEN_POLICY_CONTRACT.into(),
            reason: crate::RuntimeSamplingUnavailableReason::NoHostLogitsBoundary,
        }
        .into());
    }
    let tokenizer =
        tokenizer.ok_or_else(
            || crate::PackageExecutionError::RuntimeSamplingUnavailable {
                field: TOKEN_POLICY_CONTRACT.into(),
                reason: crate::RuntimeSamplingUnavailableReason::MissingTokenizer,
            },
        )?;
    let vocabulary = resolved_selection_vocabulary(workflow, tokenizer, &policies)?;
    Ok(Some(AdmittedPolicy {
        tokenizer,
        policies,
        vocabulary,
    }))
}

/// A configured Engine context ceiling needs a real delegated selection ABI.
/// Raw tensor workflow invocation deliberately does not use this generation guard.
pub(crate) fn context_cap_prompt_len(
    runtime: &super::WorkflowRuntime,
    request: &PipelineGenerateRequest,
) -> anyhow::Result<usize> {
    // Only our exact policy refusals become request errors. An actual ABI,
    // device, allocator or tokenizer failure retains its original cause.
    let admitted = admit_policy_abi(runtime.workflow_spec(), runtime.package_tokenizer(), || {
        runtime.component_execution_residency()
    })?
    .ok_or_else(|| crate::ContextLimitError::UnsupportedPolicy {
        reason: "graph-owned generation loop has no delegated runtime token-policy ABI".into(),
    })?;
    if admitted.policies.len() != 1 {
        return Err(crate::ContextLimitError::UnsupportedPolicy { reason: format!("{} independent hosted token-policy streams require an explicit per-policy lifecycle", admitted.policies.len()) }.into());
    }
    // This helper is an interpreted-generation admission boundary. Delegated
    // selection alone does not prove the physical clock of a graph-executed
    // embedding decoder. Such a decoder needs the Native producer host's exact
    // pre-forward extent check; do not confuse its logical prompt with that ABI.
    let mut invoked = std::collections::BTreeSet::new();
    invoked_components(&runtime.workflow_spec().steps, &mut invoked);
    for name in invoked {
        let component = &runtime.workflow_spec().components[&name];
        if component.contract.as_ref().is_some_and(|contract| {
            contract.id == nxrt_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT
        }) {
            let abi = nxrt_metadata::decoder_abi(runtime.workflow_spec(), &name)
                .ok_or_else(|| crate::ContextLimitError::UnsupportedPolicy { reason: format!("interpreted autoregressive decoder {name:?} has no unambiguous typed decoder ABI to prove its physical context lifecycle") })?;
            if abi.sequence_source == Some(nxrt_metadata::SequenceInputKind::InputsEmbeds) {
                return Err(crate::ContextLimitError::UnsupportedPolicy { reason: format!("interpreted decoder {name:?} consumes InputsEmbeds whose physical sequence may differ from prompt tokens; this route does not delegate decoder execution to the Native physical-context host, so reload without this ceiling or use a supported hosted decoder lifecycle") }.into());
            }
        }
    }
    let carried = request
        .session_id
        .as_deref()
        .map_or(0, |session| runtime.session_prepended_prompt_len(session));
    if carried > 0 {
        let overrides_prompt = runtime.workflow_spec().inputs.iter().any(|(name, input)| {
            matches!(&input.role, nxrt_metadata::SemanticInputRole::Runtime { role: nxrt_metadata::RuntimeInputRole::PromptTokens, .. })
                && (request.inputs.contains_key(name) || matches!(&input.source, nxrt_metadata::WorkflowInputSource::Application { name } if request.inputs.contains_key(name)))
        });
        if overrides_prompt {
            return Err(crate::ContextLimitError::AmbiguousHistory {
                carried_tokens: carried,
            }
            .into());
        }
    }
    let prompt = processor_prompt(runtime, request, admitted.tokenizer)?;
    Ok(prompt.len())
}

pub(crate) fn supports_runtime_sampling(runtime: &super::WorkflowRuntime) -> bool {
    if runtime.candidate_tree_diagnostic().is_some() || runtime.dflash_diagnostic().is_some() {
        return runtime.package_tokenizer().is_some()
            && matches!(
                runtime.component_execution_residency(),
                Ok(super::device_ops::Residency::Host)
            );
    }
    admit_policy_abi(runtime.workflow_spec(), runtime.package_tokenizer(), || {
        runtime.component_execution_residency()
    })
    .is_ok_and(|admitted| admitted.is_some())
}

/// No declared selection edge means masks cannot alter authored graph choices.
/// This guard is an explicit coverage limitation, not completed compatibility.
pub(super) fn require_hostable_controls(
    options: &GenerateOptions,
    hostable: bool,
    reason: crate::RuntimeSamplingUnavailableReason,
) -> anyhow::Result<()> {
    if !hostable {
        let field = if options.constraint.is_some() {
            Some("grammar/constraint")
        } else if options.reasoning_budget.is_some() {
            Some("reasoning budget/live reasoning_end")
        } else if !options.logit_bias.is_empty() {
            Some("logit_bias")
        } else if options.sampler_order.is_some() {
            Some("samplers")
        } else if !options.greedy && options.top_n_sigma > 0.0 {
            Some("top_n_sigma")
        } else if !options.greedy
            && options
                .dynamic_temperature
                .is_some_and(|config| config.range > 0.0)
        {
            Some("dynatemp_range")
        } else {
            None
        };
        if let Some(field) = field {
            return Err(crate::PackageExecutionError::RuntimeSamplingUnavailable {
                field: field.into(),
                reason,
            }
            .into());
        }
    }
    Ok(())
}

pub(crate) struct PreparedTokenPolicy {
    policies: std::collections::BTreeSet<String>,
    options: GenerateOptions,
    prompt: crate::ProcessorArray<TokenId>,
    state: DecodeLoopState,
    chain: ProcessorChain,
    first_preparation: Option<crate::PreparedProcessorChain>,
    output_text_budget: Option<super::generation::GenerationOutputTextBudget>,
    #[cfg(feature = "workflow-test-support")]
    test_gate: Option<crate::test_support::WorkflowSelectionTestGate>,
    finish: Option<FinishReason>,
    stop: Option<GenerationStopReason>,
    control: Option<super::GenerationControl>,
}
impl PreparedTokenPolicy {
    pub(super) fn text_execution(
        &self,
    ) -> Option<&std::sync::Arc<crate::text_execution::PreparedTextExecution>> {
        self.chain.text_execution()
    }
    pub(super) fn publication_preparation(
        &self,
    ) -> Option<&std::sync::Arc<crate::publication_decoder::PreparedPublicationDecoder>> {
        self.chain.publication_preparation()
    }

    fn prepare(
        runtime: &super::WorkflowRuntime,
        request: &PipelineGenerateRequest,
        abi: AdmittedPolicy<'_>,
        scope: ProcessorAllocationScope,
        text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
    ) -> anyhow::Result<Self> {
        let AdmittedPolicy {
            tokenizer,
            policies,
            vocabulary,
        } = abi;
        let options = request.request.options.clone();
        let prompt = processor_prompt(runtime, request, tokenizer)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        let mut prepared = Self::prepare_selection(
            &options,
            &prompt,
            tokenizer,
            scope,
            text_execution,
            vocabulary,
        )?;
        prepared.policies = policies;
        prepared.control = request.generation_control.clone();
        Ok(prepared)
    }

    /// One canonical processor state for actual accepted output. Proposal
    /// probability rows never enter this history until verification accepts.
    fn prepare_selection(
        options: &GenerateOptions,
        prompt: &[TokenId],
        tokenizer: &Tokenizer,
        scope: ProcessorAllocationScope,
        text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
        vocabulary: SelectionVocabulary,
    ) -> anyhow::Result<Self> {
        let options = options.clone();
        let output_text_budget =
            super::generation::GenerationOutputTextBudget::for_controls(&options);
        let mut funded_prompt = scope
            .allocate::<TokenId>(prompt.len(), crate::ProcessorAllocationRole::History)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        funded_prompt.require_backing_release();
        funded_prompt.as_mut_slice().copy_from_slice(prompt);
        let prompt = funded_prompt;
        let preparation = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            tokenizer,
            &options,
            &scope,
            text_execution.clone(),
        )
        .map_err(crate::ProcessorConfigurationError::classify)?;
        let mut chain = crate::processors::build_processor_chain(
            &options,
            Some(tokenizer),
            false,
            preparation,
            scope.clone(),
            Some(vocabulary),
            text_execution.clone(),
        )
        .map_err(crate::ProcessorConfigurationError::classify)?
        // Admitted runtime token policies require commit_only workflows; their
        // callback contract replays the complete table after semantic commit.
        .with_channel_delivery(crate::text_publication::ChannelDelivery::CommitOnly);
        chain.bind_text_execution(text_execution)?;
        let context = if chain.is_empty() {
            crate::ProcessorContext::default()
        } else {
            crate::ProcessorContext {
                prompt_tokens: &prompt,
                generated_tokens: &[],
                generated_text: "",
                step: 0,
            }
        };
        let first_preparation = Some(
            chain
                .prepare(vocabulary.preparation_width(), &context)
                .map_err(crate::ProcessorConfigurationError::classify)?,
        );
        let state = DecodeLoopState::new(0, options.seed, options.top_logprobs, scope);
        Ok(Self {
            policies: Default::default(),
            options,
            prompt,
            state,
            chain,
            first_preparation,
            output_text_budget,
            #[cfg(feature = "workflow-test-support")]
            test_gate: None,
            finish: None,
            stop: None,
            control: None,
        })
    }
}

/// The target distribution after the canonical chain, retained until exactly
/// one accepted token binds its probability record and feedback.
pub(super) struct ProcessedTargetRow {
    logits: LogitsRow,
    probabilities: crate::ProcessorArray<f32>,
    probability_record: Option<crate::decode_loop::ProbabilitySnapshot>,
    step: usize,
    _payload: crate::ProcessorExternalAdmission,
}
impl ProcessedTargetRow {
    pub(super) fn probabilities(&self) -> &[f32] {
        &self.probabilities
    }
    pub(super) fn greedy_token(&self) -> TokenId {
        crate::sampling::sample_greedy(&self.logits)
    }
}
impl PreparedTokenPolicy {
    pub(super) fn finished(&self) -> bool {
        self.finish.is_some() || self.state.step >= self.options.max_new_tokens
    }
    pub(super) fn finish_reason(&self) -> Option<FinishReason> {
        self.finish.clone().or_else(|| {
            (self.state.step >= self.options.max_new_tokens).then_some(FinishReason::MaxTokens)
        })
    }
    pub(super) fn stop_reason(&self) -> Option<GenerationStopReason> {
        self.finish_reason().and_then(|reason| {
            Some(match reason {
                FinishReason::EosToken => GenerationStopReason::EosCommitted,
                FinishReason::Length => GenerationStopReason::ContextExhausted,
                FinishReason::MaxTokens => GenerationStopReason::BudgetExhausted,
                FinishReason::StopSequence { index } => {
                    GenerationStopReason::StopSequence { index }
                }
                FinishReason::PredictionTimeLimit => GenerationStopReason::PredictionTimeLimit,
                FinishReason::IndentationLimit => GenerationStopReason::IndentationLimit,
                FinishReason::ToolCalls => return None,
            })
        })
    }
    pub(super) fn scratch_probabilities(
        &self,
        length: usize,
    ) -> anyhow::Result<crate::ProcessorArray<f32>> {
        self.state
            .allocation_scope
            .allocate(length, crate::ProcessorAllocationRole::Scratch)
    }
    pub(super) fn process_target(&mut self, row: &[f32]) -> anyhow::Result<ProcessedTargetRow> {
        anyhow::ensure!(
            !self.finished(),
            "target distribution requested after the accepted-output budget/stop; end this verification path"
        );
        let vocabulary = self
            .chain
            .sampling_vocabulary()
            .context("runtime token policy lost its admitted sampling output domain")?;
        vocabulary.validate_row(row.len())?;
        #[cfg(feature = "workflow-test-support")]
        if let Some(gate) = &self.test_gate {
            gate.before_selection(self.state.step, self.control.clone());
            if let Some(control) = &self.control {
                control.check(super::GenerationBoundary::BeforeWorkflowNode)?;
            }
        }
        let bytes = row
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|n| u64::try_from(n).ok())
            .context("target processor row byte extent overflow")?;
        let payload = self
            .state
            .allocation_scope
            .reserve_external(bytes, crate::ProcessorAllocationRole::Scratch)?;
        let mut owned = Vec::new();
        owned.try_reserve_exact(row.len()).context(
            "allocate admitted speculative target logits; free Host memory or reduce vocabulary",
        )?;
        owned.extend_from_slice(row);
        let mut logits = LogitsRow::from_host_row(owned);
        let probability_record = crate::decode_loop::ProbabilitySnapshot::capture(
            &self.options,
            &logits,
            &self.state.allocation_scope,
            self.chain.defined_token_ids(),
        )?;
        let context = if self.chain.is_empty() {
            crate::ProcessorContext::default()
        } else {
            crate::ProcessorContext {
                prompt_tokens: &self.prompt,
                generated_tokens: &self.state.generated_tokens,
                generated_text: &self.state.generated_text,
                step: self.state.step,
            }
        };
        let mut prepared = match self
            .first_preparation
            .take()
            .filter(|_| row.len() == vocabulary.preparation_width())
        {
            Some(prepared) => prepared,
            None => self.chain.prepare(logits.len(), &context)?,
        };
        self.chain
            .process_prepared(logits.try_mut()?, &context, &mut prepared)?;
        let mut probabilities = self
            .state
            .allocation_scope
            .allocate::<f32>(logits.len(), crate::ProcessorAllocationRole::Probabilities)?;
        let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        anyhow::ensure!(
            maximum != f32::NEG_INFINITY && !maximum.is_nan(),
            "canonical target processors left no selectable token; make grammar, reasoning and logit_bias mutually satisfiable"
        );
        if maximum == f32::INFINITY || self.options.selects_greedily() {
            probabilities.as_mut_slice()[crate::sampling::sample_greedy(&logits) as usize] = 1.;
        } else {
            let mut total = 0.;
            for (probability, logit) in probabilities.as_mut_slice().iter_mut().zip(logits.iter()) {
                *probability = if logit.is_finite() {
                    (*logit - maximum).exp()
                } else {
                    0.
                };
                total += *probability;
            }
            anyhow::ensure!(
                total.is_finite() && total > 0.,
                "processed target probability normalization failed; inspect non-finite model logits and sampling controls"
            );
            for probability in probabilities.as_mut_slice().iter_mut() {
                *probability /= total;
            }
        }
        Ok(ProcessedTargetRow {
            logits,
            probabilities,
            probability_record,
            step: self.state.step,
            _payload: payload,
        })
    }
    pub(super) fn commit_accepted(
        &mut self,
        mut row: ProcessedTargetRow,
        token: TokenId,
        tokenizer: &Tokenizer,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            row.step == self.state.step,
            "target distribution belongs to accepted-output step {}, current step {}; reprocess the actual accepted prefix",
            row.step,
            self.state.step
        );
        anyhow::ensure!(
            row.probabilities
                .get(token as usize)
                .is_some_and(|p| *p > 0.),
            "verified token {token} has no support after canonical target processors; reject this proposal rather than advancing grammar/reasoning"
        );
        let context = crate::ProcessorContext {
            prompt_tokens: &self.prompt,
            generated_tokens: &self.state.generated_tokens,
            generated_text: &self.state.generated_text,
            step: self.state.step,
        };
        self.chain.on_selected(token, &context)?;
        if let (Some(record), Some(logprobs)) =
            (row.probability_record.take(), self.state.logprobs.as_mut())
        {
            logprobs.push(record.for_token(&row.logits, token)?);
        }
        self.finish = crate::decode_loop::commit_selected_token(
            crate::decode_loop::SelectionObservation::Immediate,
            &mut self.state,
            &self.prompt,
            token,
            &self.options,
            &self.chain,
            tokenizer,
            None,
            None,
        )?;
        // Includes a final UTF-8 replacement/tail emitted at EOS or a token
        // limit. The workflow transaction is still provisional here and no
        // callback or state/effect publication has occurred.
        if let Some(budget) = self.output_text_budget {
            budget.check_append(0, self.state.generated_text.len())?;
        }
        if self.finish.is_none()
            && self
                .options
                .max_context
                .is_some_and(|limit| self.prompt.len().saturating_add(self.state.step) >= limit)
        {
            self.finish = Some(FinishReason::Length);
        }
        Ok(())
    }
}

pub(super) struct HostedTokenPolicy<'a> {
    prepared: PreparedTokenPolicy,
    tokenizer: &'a Tokenizer,
    observer: Option<&'a mut ToolCallStagedOutputObserver>,
}
impl PreparedTokenPolicy {
    pub(super) fn bind<'a>(
        self,
        tokenizer: &'a Tokenizer,
        observer: Option<&'a mut ToolCallStagedOutputObserver>,
    ) -> HostedTokenPolicy<'a> {
        HostedTokenPolicy {
            prepared: self,
            tokenizer,
            observer,
        }
    }
}

/// Mirror the actual public binding precedence before constructing request
/// processors. Explicit prompt tensors override GenerateRequest.prompt; normal
/// session continuation rejoins only when the graph also consumes that prompt.
fn processor_prompt(
    runtime: &super::WorkflowRuntime,
    request: &PipelineGenerateRequest,
    tokenizer: &Tokenizer,
) -> anyhow::Result<Vec<TokenId>> {
    let mut provided = None;
    for (name, input) in &runtime.workflow_spec().inputs {
        if !matches!(
            &input.role,
            nxrt_metadata::SemanticInputRole::Runtime {
                role: nxrt_metadata::RuntimeInputRole::PromptTokens,
                ..
            }
        ) {
            continue;
        }
        let value = request.inputs.get(name).or_else(|| match &input.source {
            nxrt_metadata::WorkflowInputSource::Application { name } => request.inputs.get(name),
            _ => None,
        });
        if let Some(value) = value {
            anyhow::ensure!(
                matches!(value.shape(), [_] | [1, _]),
                "runtime token-policy prompt tensor '{name}' has shape {:?}; provide one rank-one or single-row prompt",
                value.shape()
            );
            anyhow::ensure!(
                matches!(
                    super::device_ops::residency_of(value)?,
                    super::device_ops::Residency::Host
                ),
                "runtime token-policy prompt '{name}' is device-resident; explicitly provide its Host token ids for Rust processors"
            );
            let ids = value
                .to_vec_i64()?
                .into_iter()
                .map(|id| {
                    u32::try_from(id)
                        .context("runtime token-policy prompt contains a token outside u32")
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            if let Some(previous) = &provided {
                anyhow::ensure!(
                    previous == &ids,
                    "multiple declared prompt_tokens inputs provide different token histories; give the runtime selector one unambiguous request prompt or author separate row policies"
                );
            } else {
                provided = Some(ids);
            }
        }
    }
    if let Some(ids) = provided {
        return Ok(ids);
    }
    let mut generation = request.request.clone();
    if let crate::GeneratePrompt::Text(text) = &generation.prompt {
        generation.prompt = crate::GeneratePrompt::TokenIds(
            tokenizer
                .encode(text)
                .map_err(|e| anyhow::anyhow!("encode runtime token-policy prompt: {e}"))?,
        );
    }
    let (generation, _) =
        runtime.continue_session_prompt(generation, request.session_id.as_deref())?;
    match generation.prompt {
        crate::GeneratePrompt::TokenIds(ids) => Ok(ids),
        crate::GeneratePrompt::TokenRows(mut rows) if rows.len() == 1 => Ok(rows.remove(0)),
        _ => anyhow::bail!("runtime token-policy requires one declared target request row"),
    }
}

pub(super) fn prepare_speculative_policy(
    runtime: &super::WorkflowRuntime,
    request: &PipelineGenerateRequest,
    tokenizer: Option<&Tokenizer>,
    scope: ProcessorAllocationScope,
    text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
) -> anyhow::Result<Option<PreparedTokenPolicy>> {
    let Some(tokenizer) = tokenizer else {
        require_hostable_controls(
            &request.request.options,
            false,
            crate::RuntimeSamplingUnavailableReason::MissingTokenizer,
        )?;
        return Ok(None);
    };
    let prompt = processor_prompt(runtime, request, tokenizer)?;
    let vocabulary = runtime
        .plan
        .speculative
        .as_ref()
        .and_then(|contract| {
            runtime
                .workflow_spec()
                .components
                .get(&contract.target)
                .and_then(|component| {
                    component
                        .ports
                        .outputs
                        .get(&contract.verification.target_output.output)
                })
        })
        .and_then(|port| port.shape.last())
        .and_then(|dimension| match dimension {
            nxrt_metadata::TensorDimension::Fixed(v) => usize::try_from(*v).ok(),
            _ => None,
        })
        .map_or_else(
            || tokenizer_vocabulary(tokenizer).and_then(SelectionVocabulary::dynamic),
            SelectionVocabulary::fixed,
        )?;
    let mut policy = PreparedTokenPolicy::prepare_selection(
        &request.request.options,
        &prompt,
        tokenizer,
        scope,
        text_execution,
        vocabulary,
    )?;
    policy.control = request.generation_control.clone();
    Ok(Some(policy))
}

enum PreparedWorkflowSelection {
    Interpreted(PreparedInterpretedGeneration),
    CandidateTree {
        request: PipelineGenerateRequest,
        policy: Option<PreparedTokenPolicy>,
        scope: ProcessorAllocationScope,
        text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
    },
    DFlash {
        request: PipelineGenerateRequest,
        policy: Option<PreparedTokenPolicy>,
        scope: ProcessorAllocationScope,
        text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
    },
}
/// Entire request/selection/observer preparation is owned before admission is
/// announced. Execution consumes this value; it cannot rebuild a different
/// grammar, reasoning authority, quota owner or request after SSE has begun.
pub(crate) struct PreparedWorkflowGeneration {
    selection: PreparedWorkflowSelection,
    observer: Option<ToolCallStagedOutputObserver>,
}
#[cfg(feature = "workflow-test-support")]
impl PreparedWorkflowGeneration {
    pub(crate) fn install_test_gate(
        &mut self,
        gate: Option<crate::test_support::WorkflowSelectionTestGate>,
    ) {
        let policy = match &mut self.selection {
            PreparedWorkflowSelection::Interpreted(prepared) => &mut prepared.policy,
            PreparedWorkflowSelection::CandidateTree { policy, .. }
            | PreparedWorkflowSelection::DFlash { policy, .. } => policy,
        };
        if let Some(policy) = policy {
            policy.test_gate = gate;
        }
    }
}

pub(crate) fn prepare_workflow_generation(
    runtime: &super::WorkflowRuntime,
    tokenizer: Option<&Tokenizer>,
    request: PipelineGenerateRequest,
    observer: Option<ToolCallStagedOutputObserver>,
    scope: ProcessorAllocationScope,
    text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
) -> anyhow::Result<PreparedWorkflowGeneration> {
    if (runtime.candidate_tree_diagnostic().is_some() || runtime.dflash_diagnostic().is_some())
        && !supports_runtime_sampling(runtime)
    {
        let reason = if tokenizer.is_none() {
            crate::RuntimeSamplingUnavailableReason::MissingTokenizer
        } else if !matches!(
            runtime.component_execution_residency(),
            Ok(super::device_ops::Residency::Host)
        ) {
            crate::RuntimeSamplingUnavailableReason::NoHostLogitsBoundary
        } else {
            crate::RuntimeSamplingUnavailableReason::GraphOwnedSampler
        };
        require_hostable_controls(&request.request.options, false, reason)?;
    }
    let selection = if runtime.candidate_tree_diagnostic().is_some() {
        if !request.request.options.selects_greedily() {
            runtime
                .plan
                .speculative
                .as_ref()
                .context("candidate-tree sampling has no speculative contract")?
                .admit_sampling()
                .map_err(
                    |reason| crate::PackageExecutionError::RuntimeSamplingUnavailable {
                        field: "sampling".into(),
                        reason: crate::RuntimeSamplingUnavailableReason::SpeculativeDistribution {
                            reason,
                        },
                    },
                )?;
        }
        let policy = prepare_speculative_policy(
            runtime,
            &request,
            tokenizer,
            scope.clone(),
            text_execution.clone(),
        )?;
        PreparedWorkflowSelection::CandidateTree {
            request,
            policy,
            scope,
            text_execution,
        }
    } else if let Some(diagnostic) = runtime.dflash_diagnostic() {
        if !request.request.options.selects_greedily() && !diagnostic.proposal_probabilities {
            return Err(crate::PackageExecutionError::RuntimeSamplingUnavailable {field:"sampling".into(),
                reason:crate::RuntimeSamplingUnavailableReason::SpeculativeDistribution {reason:"DFlash sampling requires a declared actual proposal probability distribution; export truthful q or select greedy verification".into()},
            }.into());
        }
        let policy = prepare_speculative_policy(
            runtime,
            &request,
            tokenizer,
            scope.clone(),
            text_execution.clone(),
        )?;
        PreparedWorkflowSelection::DFlash {
            request,
            policy,
            scope,
            text_execution,
        }
    } else {
        PreparedWorkflowSelection::Interpreted(prepare_interpreted_generation(
            runtime,
            tokenizer,
            request,
            scope,
            text_execution,
        )?)
    };
    Ok(PreparedWorkflowGeneration {
        selection,
        observer,
    })
}
pub(crate) fn run_prepared_workflow_generation(
    runtime: &super::WorkflowRuntime,
    tokenizer: Option<&Tokenizer>,
    mut prepared: PreparedWorkflowGeneration,
    callback: Option<&mut crate::GenerateTokenCallback<'_>>,
) -> anyhow::Result<crate::GenerateResult> {
    match prepared.selection {
        PreparedWorkflowSelection::Interpreted(request) => run_prepared_interpreted_generation(
            runtime,
            tokenizer,
            request,
            prepared.observer.as_mut(),
            callback,
        ),
        PreparedWorkflowSelection::CandidateTree {
            request,
            policy,
            scope,
            text_execution,
        } => runtime.run_candidate_tree_generation(
            request,
            tokenizer,
            prepared.observer.as_mut(),
            callback,
            scope,
            policy,
            text_execution,
        ),
        PreparedWorkflowSelection::DFlash {
            request,
            policy,
            scope,
            text_execution,
        } => runtime.run_dflash_generation(
            request,
            tokenizer,
            prepared.observer.as_mut(),
            callback,
            scope,
            policy,
            text_execution,
        ),
    }
}

/// Owns both request and its processors, preventing a prepared grammar/budget
/// from being reused with another request after admission.
pub(crate) struct PreparedInterpretedGeneration {
    request: PipelineGenerateRequest,
    policy: Option<PreparedTokenPolicy>,
    scope: ProcessorAllocationScope,
    text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
}
pub(crate) fn prepare_interpreted_generation(
    runtime: &super::WorkflowRuntime,
    tokenizer: Option<&Tokenizer>,
    request: PipelineGenerateRequest,
    scope: ProcessorAllocationScope,
    text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
) -> anyhow::Result<PreparedInterpretedGeneration> {
    let abi = admit_policy_abi(runtime.workflow_spec(), tokenizer, || {
        runtime.component_execution_residency()
    })
    .map_err(crate::ProcessorConfigurationError::classify)?;
    require_hostable_controls(
        &request.request.options,
        abi.is_some(),
        crate::RuntimeSamplingUnavailableReason::GraphOwnedSampler,
    )?;
    let policy = abi
        .map(|abi| {
            PreparedTokenPolicy::prepare(
                runtime,
                &request,
                abi,
                scope.clone(),
                text_execution.clone(),
            )
        })
        .transpose()?;
    Ok(PreparedInterpretedGeneration {
        request,
        policy,
        scope,
        text_execution,
    })
}
pub(crate) fn run_prepared_interpreted_generation(
    runtime: &super::WorkflowRuntime,
    tokenizer: Option<&Tokenizer>,
    prepared: PreparedInterpretedGeneration,
    observer: Option<&mut ToolCallStagedOutputObserver>,
    callback: Option<&mut crate::GenerateTokenCallback<'_>>,
) -> anyhow::Result<crate::GenerateResult> {
    let PreparedInterpretedGeneration {
        request,
        policy,
        scope,
        text_execution,
    } = prepared;
    match policy {
        Some(policy) => {
            let mut host = policy.bind(
                tokenizer.context("prepared runtime token-policy lost its package tokenizer")?,
                observer,
            );
            super::generation::run_declared_generation(
                runtime,
                tokenizer,
                request,
                Some(&mut host),
                None,
                callback,
                scope,
                text_execution,
            )
        }
        None => super::generation::run_declared_generation(
            runtime,
            tokenizer,
            request,
            None,
            observer,
            callback,
            scope,
            text_execution,
        ),
    }
}

/// Selection has no physical forward here: its logits were already produced
/// by the actual interpreted graph. Never fabricate a provider execution.
struct SuppliedLogits<'a> {
    prompt: &'a [TokenId],
    context_len: usize,
}
impl DecodeLoopBackend for SuppliedLogits<'_> {
    fn context_len(&self) -> usize {
        self.context_len
    }
    fn processor_prompt_tokens(&self) -> &[TokenId] {
        self.prompt
    }
    fn next_logits(&mut self) -> anyhow::Result<LogitsRow> {
        anyhow::bail!(
            "hosted token selection cannot execute a decoder; provide the declared graph's logits"
        )
    }
    fn commit_token(&mut self, _token: TokenId) -> anyhow::Result<()> {
        Ok(())
    }
}
impl WorkflowNodeHost for HostedTokenPolicy<'_> {
    fn logprobs(&self) -> Option<Vec<crate::TokenLogprob>> {
        self.prepared.state.logprobs.clone()
    }

    fn generation_execution_coverage(&self) -> super::workflow::GenerationExecutionCoverage {
        super::workflow::GenerationExecutionCoverage::InterpretedReceipts
    }

    // Exact invocations are delegated below. Their inputs must still be
    // bound/validated by the ordinary plan, not treated as host-supplied seeds.
    fn hosted_contracts(&self) -> &'static [&'static str] {
        &[]
    }
    fn hosts_invocation(
        &self,
        component: &str,
        _inputs: &std::collections::BTreeMap<String, String>,
        _outputs: &std::collections::BTreeMap<String, String>,
    ) -> bool {
        self.prepared.policies.contains(component)
    }
    fn observe_boundary(&mut self, boundary: super::GenerationBoundary) -> anyhow::Result<()> {
        if let Some(control) = &self.prepared.control {
            control.check(boundary)?;
        }
        Ok(())
    }
    fn validate_generation_tokens(&self, output: &str, tokens: &[TokenId]) -> anyhow::Result<()> {
        super::generation::assert_streams_agree(
            output,
            tokens,
            &self.prepared.state.generated_tokens,
        )
    }

    fn begin_turn(&mut self, _turn: &super::TurnTransaction) -> anyhow::Result<()> {
        if let Some(o) = self.observer.as_deref_mut() {
            o.begin_turn();
        }
        Ok(())
    }
    fn generation_finish_reason(&self) -> Option<FinishReason> {
        self.prepared.finish.clone()
    }
    fn set_generation_finish_reason(&mut self, reason: FinishReason) {
        self.prepared.finish.get_or_insert(reason);
    }
    fn committed_tool_calls(&self) -> Vec<nxrt_metadata::ToolCall> {
        self.observer.as_deref().map_or_else(
            Vec::new,
            super::ToolCallStagedOutputObserver::committed_calls,
        )
    }
    fn before_turn_commit(&mut self, _turn: &super::TurnTransaction) -> anyhow::Result<()> {
        self.observe_boundary(super::GenerationBoundary::BeforeWorkflowNode)?;
        let bounded = self
            .prepared
            .finish
            .as_ref()
            .is_some_and(FinishReason::permits_incomplete_channel);
        if let Some(o) = self.observer.as_deref_mut()
            && let StagedOutputObservation::TerminalComplete(calls) =
                o.finish("semantic commit", self.prepared.finish.as_ref())?
            && !bounded
        {
            self.prepared.stop = Some(GenerationStopReason::ToolCallsReady(calls));
            self.prepared.finish = Some(FinishReason::ToolCalls);
        }
        Ok(())
    }
    fn turn_committed(&mut self, _outcome: super::TurnTransactionOutcome) {
        if let Some(o) = self.observer.as_deref_mut() {
            o.commit_turn();
        }
    }
    fn turn_aborted(&mut self, _outcome: super::TurnTransactionOutcome) {
        if let Some(o) = self.observer.as_deref_mut() {
            o.abort_turn();
        }
    }
    fn loop_host_outcome(&self) -> super::workflow::WorkflowLoopHostOutcome {
        self.prepared.stop.clone().map_or(
            super::workflow::WorkflowLoopHostOutcome::Continue,
            super::workflow::WorkflowLoopHostOutcome::Stop,
        )
    }
    fn observe_staged_generation_tokens(&mut self, tokens: &[TokenId]) -> anyhow::Result<()> {
        if let Some(o) = self.observer.as_deref_mut() {
            o.observe_tokens(self.tokenizer, tokens)?;
        }
        Ok(())
    }
    fn execute_contract_node(&mut self, request: WorkflowNodeRequest<'_>) -> anyhow::Result<bool> {
        if request.contract != TOKEN_POLICY_CONTRACT
            || !self.prepared.policies.contains(request.component)
        {
            return Ok(false);
        }
        anyhow::ensure!(
            self.prepared.finish.is_none()
                && self.prepared.state.step < self.prepared.options.max_new_tokens,
            "workflow invoked token selection after this request's generation limit; terminate its loop with the policy's active/done output"
        );
        let source = request
            .inputs
            .get("logits")
            .context("runtime token-policy invocation omitted its logits binding")?;
        let value = request.values.get(source).with_context(||format!("runtime token-policy logits '{source}' is unavailable; bind the real preceding graph output"))?;
        #[cfg(feature = "workflow-test-support")]
        if let Some(gate) = &self.prepared.test_gate {
            gate.before_selection(self.prepared.state.step, self.prepared.control.clone());
        }
        self.observe_boundary(super::GenerationBoundary::AfterDecoderForward)?;
        let shape = value.shape();
        let (sequence, vocab) = match shape {
            [v] if *v > 0 => (1, *v),
            [s, v] if *s > 0 && *v > 0 => (*s, *v),
            [1, s, v] if *s > 0 && *v > 0 => (*s, *v),
            _ => anyhow::bail!(
                "runtime token-policy logits shape {shape:?} is not one nonempty [vocab], [sequence,vocab], or [1,sequence,vocab] row; declare one row or use a batched policy"
            ),
        };
        let vocab =
            usize::try_from(vocab).context("token-policy vocabulary exceeds addressable memory")?;
        let vocabulary = self
            .prepared
            .chain
            .sampling_vocabulary()
            .context("runtime token policy lost its admitted sampling output domain")?;
        vocabulary.validate_row(vocab)?;
        let sequence = usize::try_from(sequence)
            .context("token-policy sequence exceeds addressable memory")?;
        let start = (sequence - 1)
            .checked_mul(vocab)
            .context("token-policy logit row offset overflow")?;
        anyhow::ensure!(
            matches!(
                super::device_ops::residency_of(value)?,
                super::device_ops::Residency::Host
            ),
            "runtime-hosted token-policy requires Host logits for canonical Rust processors; explicitly place the selection boundary on Host rather than implicitly transferring device logits"
        );
        let scratch_values = sequence
            .checked_mul(vocab)
            .and_then(|n| n.checked_add(vocab))
            .context("token-policy scratch extent overflow")?;
        let scratch_bytes = scratch_values
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|n| u64::try_from(n).ok())
            .context("token-policy scratch bytes overflow")?;
        let _scratch = self
            .prepared
            .state
            .allocation_scope
            .reserve_external(scratch_bytes, crate::ProcessorAllocationRole::Scratch)?;
        let data = value
            .to_vec_f32_lossy()
            .context("read declared token-policy logits on the selected execution device")?;
        let row = data
            .get(
                start
                    ..start
                        .checked_add(vocab)
                        .context("token-policy logit row end overflow")?,
            )
            .context("token-policy logits backing does not match its declared extents")?;
        let actual_context = request.execution.selection_context(source);
        let prepared = &mut self.prepared;
        let mut backend = SuppliedLogits {
            prompt: &prepared.prompt,
            context_len: match actual_context {
                Some(context) => context,
                None => prepared
                    .prompt
                    .len()
                    .checked_add(prepared.state.step)
                    .context("token-policy context length overflow")?,
            },
        };
        let mut owned = Vec::new();
        owned.try_reserve_exact(row.len()).context(
            "allocate admitted interpreted target logits; free Host memory or reduce vocabulary",
        )?;
        owned.extend_from_slice(row);
        let rate = request.execution.take_selection(source);
        if rate.is_none() {
            request.execution.uncovered_selection();
        }
        let forward = crate::decode_loop::ForwardOutcome::from_supplied_logits(
            LogitsRow::from_host_row(owned),
            prepared
                .first_preparation
                .take()
                .filter(|_| vocab == vocabulary.preparation_width()),
            rate,
        );
        let (token, mut finish) = select_and_commit_step(
            &mut backend,
            &mut prepared.state,
            &prepared.options,
            &prepared.chain,
            self.tokenizer,
            forward,
            None,
        )?;
        if finish.is_none()
            && prepared
                .options
                .max_context
                .is_some_and(|max| backend.context_len().saturating_add(1) >= max)
        {
            finish = Some(FinishReason::Length);
        }
        prepared.finish = finish;
        let done =
            prepared.finish.is_some() || prepared.state.step >= prepared.options.max_new_tokens;
        for (port, name) in request.outputs {
            let value = match port.as_str() {
                "token" => Value::from_slice_i64(&[i64::from(token)], &[1, 1])?,
                "active" => Value::from_raw_bytes(vec![u8::from(!done)], &[1], DataType::Bool)?,
                "done" => Value::from_raw_bytes(vec![u8::from(done)], &[1], DataType::Bool)?,
                "accepted_len" => Value::from_slice_i64(&[1], &[1])?,
                other => anyhow::bail!(
                    "runtime token-policy cannot produce '{other}'; declare token/active/done/accepted_len"
                ),
            };
            request.values.insert(name.clone(), value);
        }
        Ok(true)
    }
}
impl GenerationCore for HostedTokenPolicy<'_> {
    fn finish(&self) -> Option<FinishReason> {
        self.prepared.finish.clone()
    }
    fn prefix_cache_hit_len(&self) -> usize {
        0
    }
    fn has_probability_reporting(&self) -> bool {
        self.prepared.state.logprobs.is_some()
    }
    fn publication_preparation(
        &self,
    ) -> Option<&std::sync::Arc<crate::publication_decoder::PreparedPublicationDecoder>> {
        self.prepared.chain.publication_preparation()
    }
    fn timings(&self) -> Option<crate::GenerationTimings> {
        None
    }
    fn committed_tokens(&self) -> &[TokenId] {
        &self.prepared.state.generated_tokens
    }
    fn streams_tokens(&self) -> bool {
        false
    }
    fn host_stop_reason(&self) -> Option<GenerationStopReason> {
        self.prepared.stop.clone()
    }
}

/// Run the same admitted token-policy host while retaining all authored media
/// outputs. Selection and output validation stay inside the interpreter turn.
pub(crate) fn run_structured_generation(
    runtime: &super::WorkflowRuntime,
    mut graph_host: Option<&mut dyn WorkflowNodeHost>,
    request: PipelineGenerateRequest,
    scope: ProcessorAllocationScope,
) -> anyhow::Result<super::PipelineOutputs> {
    let mut request = request;
    let _decoded_text_control =
        crate::decoded_text_control::bind(request.generation_control.as_ref());
    let text_execution = request
        .request
        .options
        .prepare_text_execution(
            runtime.package_tokenizer(),
            &scope,
            crate::text_execution::TextExecutionDemand::IfProjected,
        )
        .map_err(crate::ProcessorConfigurationError::classify)?;
    let options = &request.request.options;
    options
        .validate()
        .map_err(crate::ProcessorConfigurationError::classify)?;
    if options.top_logprobs.is_some()
        || options.num_speculative_tokens.is_some()
        || options.speculative_mode.is_some()
    {
        return Err(crate::ProcessorConfigurationError::classify(
            anyhow::anyhow!(
                "structured generation returns declared workflow outputs, not a probability report or speculative execution product; omit top_logprobs/num_speculative_tokens/speculative_mode or use the corresponding declared generation API"
            ),
        ));
    }
    let tokenizer = runtime.package_tokenizer();
    let policies = declared_policies(runtime.workflow_spec())?;
    if policies.len() > 1 {
        return Err(crate::ProcessorConfigurationError::classify(
            anyhow::anyhow!(
                "structured generation has {} delegated token policies; this request supplies one sampling/history policy, so author one causal selection stream or an explicit per-policy control contract instead of sharing its RNG and history across independent samplers",
                policies.len()
            ),
        ));
    }
    if policies.is_empty() {
        require_hostable_controls(
            &request.request.options,
            false,
            crate::RuntimeSamplingUnavailableReason::GraphOwnedSampler,
        )?;
        let o = &request.request.options;
        let defaults = GenerateOptions::default();
        let unsupported = [
            ("temperature", o.temperature != defaults.temperature),
            ("top_k", o.top_k != defaults.top_k),
            ("top_p", o.top_p != defaults.top_p),
            ("seed", o.seed.is_some()),
            (
                "repetition_penalty",
                o.repetition_penalty != defaults.repetition_penalty,
            ),
            (
                "frequency_penalty",
                o.frequency_penalty != defaults.frequency_penalty,
            ),
            (
                "presence_penalty",
                o.presence_penalty != defaults.presence_penalty,
            ),
            ("penalty_window", o.penalty_window.is_some()),
            ("dry", o.dry.is_some()),
            ("mirostat", o.mirostat.is_some()),
            ("xtc", o.xtc.is_some()),
            ("min_p", o.min_p != defaults.min_p),
            ("top_a", o.top_a != defaults.top_a),
            ("typical_p", o.typical_p != defaults.typical_p),
            ("top_n_sigma", o.top_n_sigma > 0.0),
            (
                "dynamic_temperature",
                o.dynamic_temperature.is_some_and(|v| v.range > 0.0),
            ),
            ("stop_sequences", !o.stop_sequences.is_empty()),
            (
                "max_prediction_time",
                o.max_prediction_time.is_some_and(|v| !v.is_zero()),
            ),
            ("minimum_indent", o.minimum_indent > 0),
            ("preserved_tokens", !o.preserved_tokens.is_empty()),
            ("response_projection", o.response_projection.is_some()),
            ("greedy", o.greedy != defaults.greedy),
        ]
        .into_iter()
        .find_map(|(field, changed)| changed.then_some(field));
        if let Some(field) = unsupported {
            return Err(crate::PackageExecutionError::RuntimeSamplingUnavailable {
                field: field.into(),
                reason: crate::RuntimeSamplingUnavailableReason::GraphOwnedSampler,
            }
            .into());
        }
        // Graph-owned sampling still consumes request prompt tokens. Honor
        // explicit tensor overrides and leave application inputs untouched.
        if let crate::GeneratePrompt::Text(text) = &request.request.prompt
            && runtime.workflow_spec().inputs.iter().any(|(name, input)| {
                matches!(input.source, nxrt_metadata::WorkflowInputSource::Request)
                    && matches!(
                        input.role,
                        nxrt_metadata::SemanticInputRole::Runtime {
                            role: nxrt_metadata::RuntimeInputRole::PromptTokens,
                            ..
                        }
                    )
                    && !request.inputs.contains_key(name)
            })
        {
            request.request.prompt = crate::GeneratePrompt::TokenIds(runtime.tokenize(text)?);
        }
        if graph_host.is_some() {
            let mut plan = super::workflow::WorkflowExecutionPlan::new(runtime, request)?;
            let (values, rows) = plan.execute_retained_with_host(&mut graph_host)?;
            let publications =
                std::mem::take(&mut *runtime.worker.last_output_publications.borrow_mut());
            return Ok(runtime.package_outputs(values, rows, publications));
        }
        return runtime.run_workflow_outputs(request);
    }
    anyhow::ensure!(
        graph_host.is_none(),
        "interpreted PCM streaming requires graph-owned sampling"
    );
    validate_structured_selection_edges(runtime.workflow_spec(), &policies)
        .map_err(crate::ProcessorConfigurationError::classify)?;
    let PreparedInterpretedGeneration {
        request,
        policy,
        scope,
        text_execution: _text_execution,
    } = prepare_interpreted_generation(runtime, tokenizer, request, scope, text_execution)?;
    let mut host = policy
        .context("declared token-policy preparation returned no host")?
        .bind(
            tokenizer.context("runtime token-policy requires the package tokenizer")?,
            None,
        );
    let mut plan = super::workflow::WorkflowExecutionPlan::new_hosted(runtime, request, &[])?;
    plan.ensure_single_stream_generation()?;
    let output_name = runtime
        .workflow_spec()
        .outputs
        .iter()
        .find(|(_, output)| output.role == nxrt_metadata::WorkflowOutputRole::Tokens)
        .map(|(name, _)| name)
        .context("structured generation requires a declared tokens output")?;
    let (values, rows) = plan.execute_retained_with_host_before_commit(
        &mut Some(&mut host),
        |values, rows, _, host| {
            let tokens =
                super::generation::prepare_generation_token_output(runtime, values, rows, &scope)?;
            host.context("structured token-policy lost its execution host")?
                .validate_generation_tokens(output_name, &tokens)?;
            Ok(())
        },
    )?;
    let publications = std::mem::take(&mut *runtime.worker.last_output_publications.borrow_mut());
    Ok(runtime.package_outputs(values, rows, publications))
}

/// Media follows authored SSA transformation edges; this is not a proof of
/// numerical dependence inside an opaque ONNX component.
fn validate_structured_selection_edges(
    workflow: &WorkflowSpec,
    policies: &std::collections::BTreeSet<String>,
) -> anyhow::Result<()> {
    validate_selection_edges(workflow, policies, SelectionEdgeMode::MediaDependency)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod structured_tests;

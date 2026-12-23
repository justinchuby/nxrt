//! A chat profile maps an application token to one workflow invocation.
//! Only the application knows whether that token belongs to prompt or decode.

use crate::{InferenceMetadata, TaskProfile, TensorDimension::Fixed, WorkflowInputSource};

#[derive(Debug, Clone)]
pub struct ChatContract {
    pub profile: String,
    pub workflow: Option<String>,
    pub template: String,
    pub streaming: bool,
    pub application_input: String,
    pub logits: String,
    pub vocabulary: usize,
    pub bos: Option<u32>,
    pub eos: Vec<u32>,
}

/// Select exactly one supported profile unless the caller supplies its key.
pub fn chat_contract(
    metadata: &InferenceMetadata,
    requested: Option<&str>,
) -> Result<ChatContract, String> {
    let mut candidates = metadata.profiles.iter().filter(|(key, p)| {
        p.kind == "chat"
            && !super::skip_unsupported_version(p)
            && requested.is_none_or(|name| name == key.as_str())
    });
    let (name, profile) = candidates.next().ok_or_else(|| {
        format!("no supported chat profile for {requested:?}, declare a chat v1 profile")
    })?;
    if let Some((other, _)) = candidates.next() {
        return Err(format!(
            "ambiguous chat profiles {name:?} and {other:?}, select one explicitly"
        ));
    }
    resolve(metadata, name, profile)
}

pub(crate) fn resolve(
    metadata: &InferenceMetadata,
    name: &str,
    profile: &TaskProfile,
) -> Result<ChatContract, String> {
    let path = format!("profiles.{name}");
    if profile.version != "1" {
        return Err(format!(
            "{path} requires unsupported chat version {:?}, use version 1",
            profile.version
        ));
    }
    let spec = profile
        .chat
        .as_ref()
        .ok_or_else(|| format!("{path}.chat must declare template and token_input"))?;
    if !profile.generation_affecting
        || profile.pooling.is_some()
        || profile.decoding.is_some()
        || profile.decision.is_some()
        || profile.realtime.is_some()
        || profile.reranking.is_some()
    {
        return Err(format!(
            "{path} must set generation_affecting to true and omit unrelated task settings"
        ));
    }
    if !crate::schema::is_package_artifact_path(&spec.template) {
        return Err(format!(
            "{path}.chat.template must name a package-relative asset"
        ));
    }
    let tokenizer = metadata
        .package
        .as_ref()
        .and_then(|facts| facts.tokenizer.as_ref())
        .ok_or_else(|| format!("{path} needs package.tokenizer"))?;
    if tokenizer.artifacts.len() != 1 || !tokenizer.artifacts[0].format.is_standalone_json() {
        return Err(format!(
            "{path} needs one standalone JSON tokenizer in package.tokenizer.artifacts"
        ));
    }
    let vocabulary = tokenizer
        .vocab_size
        .filter(|n| *n > 0 && u32::try_from(*n - 1).is_ok())
        .ok_or_else(|| format!("{path} needs an addressable package.tokenizer.vocab_size"))?;
    let special = tokenizer
        .special_tokens
        .as_ref()
        .ok_or_else(|| format!("{path} needs package.tokenizer.special_tokens.eos_token_id"))?;
    if special
        .bos_token_id
        .is_some_and(|id| id as usize >= vocabulary)
    {
        return Err(format!("{path} bos_token_id is outside 0..{vocabulary}"));
    }
    let eos = &special.eos_token_id;
    if eos.is_empty() || eos.iter().any(|id| *id as usize >= vocabulary) {
        return Err(format!(
            "{path} needs at least one eos_token_id and all IDs must belong to 0..{vocabulary}"
        ));
    }
    let pipeline = metadata
        .pipeline
        .as_ref()
        .ok_or_else(|| format!("{path} requires a pipeline.workflow"))?;
    let workflow = pipeline
        .selected_workflow(spec.workflow.as_deref())?
        .program;
    let input = workflow.inputs.get(&spec.token_input).ok_or_else(|| {
        format!(
            "{path}.chat.token_input {:?} is undeclared",
            spec.token_input
        )
    })?;
    let WorkflowInputSource::Application { name: alias } = &input.source else {
        return Err(format!(
            "{path}.chat.token_input must reference an application input"
        ));
    };
    if input.contract.dtype != "int64"
        || input.contract.shape != [Fixed(1), Fixed(1)]
        || !input.required
        || input.contract.optional
    {
        return Err(format!(
            "{path}.chat.token_input must be a required int64 [1,1] tensor"
        ));
    }
    for (id, port) in &workflow.inputs {
        if id != &spec.token_input && !matches!(port.source, WorkflowInputSource::Literal) {
            return Err(format!(
                "{path} cannot supply workflow input {id:?}, bind it as a literal or remove it"
            ));
        }
    }
    let logits = profile
        .outputs
        .get("logits")
        .filter(|_| profile.outputs.len() == 1)
        .ok_or_else(|| format!("{path}.outputs must bind only the logits role"))?;
    let output = workflow
        .outputs
        .get(logits)
        .ok_or_else(|| format!("{path}.outputs.logits references undeclared {logits:?}"))?;
    let dims = &output.contract.shape;
    if output.contract.optional
        || output.contract.dtype != "float32"
        || !matches!(dims.as_slice(),[Fixed(1),Fixed(n)]|[Fixed(1),Fixed(1),Fixed(n)] if usize::try_from(*n)==Ok(vocabulary))
    {
        return Err(format!(
            "{path}.outputs.logits must be float32 [1,{vocabulary}] or [1,1,{vocabulary}]"
        ));
    }
    Ok(ChatContract {
        profile: name.into(),
        workflow: spec.workflow.clone(),
        template: spec.template.clone(),
        streaming: spec.streaming,
        application_input: alias.clone(),
        logits: logits.clone(),
        vocabulary,
        bos: special.bos_token_id,
        eos: eos.clone(),
    })
}

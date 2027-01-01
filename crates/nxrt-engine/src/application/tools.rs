//! One graph-authored reply. Host renderers own request framing and history.
//! This driver only returns validated data and never invokes a tool.
use super::{Backend, TensorModel};
use crate::{GenerationBoundary, GenerationControl, ToolCallPolicy};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::{
    ToolCall, ToolProtocol,
    program::{Dim, Dtype, Parameters, Program, ToolBinding},
};
use nxrt_model_io::{DataType, Tokenizer, Value};
use nxrt_session::Tensor;
use std::collections::{BTreeMap, BTreeSet};

pub(super) const ID: &str = "pkg.nxrt.chat.tools";

pub(super) fn inspect(params: Option<&Parameters>, program: &Program) -> Result<ToolBinding> {
    let binding: ToolBinding = serde_json::from_value(serde_json::to_value(params)?)?;
    binding
        .resolve()
        .with_context(|| format!("register exact tool protocol {}", binding.protocol))?;
    let prompt = program
        .inputs
        .get(&binding.prompt)
        .context("bind a public prompt input")?;
    let reply = program
        .outputs
        .get(&binding.reply)
        .context("bind a public reply output")?;
    ensure!(
        program.inputs.len() == 1
            && prompt.default.is_none()
            && matches!(prompt.shape.as_slice(), [Dim::Fixed(1), Dim::Symbol(_)])
            && matches!(reply.shape.as_slice(), [Dim::Fixed(1), _]),
        "bind a single required [1,prompt] token input and [1,generated] reply"
    );
    Ok(binding)
}

pub struct ToolModel {
    binding: ToolBinding,
    protocol: ToolProtocol,
    dtype: Dtype,
    tokenizer: Tokenizer,
    preserved: BTreeSet<u32>,
    model: TensorModel,
}

#[derive(Debug)]
pub struct ToolReply {
    /// Complete decoded wire response, including any tool envelopes.
    pub wire: String,
    pub calls: Vec<ToolCall>,
}

impl ToolReply {
    pub(super) fn commit(
        wire: String,
        mut observer: crate::pipeline::ToolCallStagedOutputObserver,
        control: GenerationControl,
    ) -> Result<Self> {
        observer.observe_text(&wire)?;
        observer.finish("complete tool reply", None)?;
        let calls = observer.committed_calls();
        control.check(GenerationBoundary::BeforeOutputPublication)?;
        control.require_commit()?;
        control.finish_commit();
        Ok(ToolReply { wire, calls })
    }
}

impl ToolModel {
    pub(super) fn bind(
        binding: ToolBinding,
        dtype: Dtype,
        tokenizer: Tokenizer,
        model: TensorModel,
    ) -> Result<Self> {
        let protocol = binding.resolve()?;
        let mut preserved = BTreeSet::new();
        crate::engine::preserve_tool_protocol_markers(&tokenizer, protocol, &mut preserved)?;
        Ok(Self {
            binding,
            protocol,
            dtype,
            tokenizer,
            preserved,
            model,
        })
    }

    pub fn protocol(&self) -> ToolProtocol {
        self.protocol
    }

    /// The host renders the prompt using this exact protocol. Supply a schema
    /// for every allowed function. A complete reply has no logits to constrain.
    pub fn reply(
        &mut self,
        prompt: &str,
        policy: ToolCallPolicy,
        control: GenerationControl,
    ) -> Result<ToolReply> {
        control.check(GenerationBoundary::BeforeWorkflowNode)?;
        ensure!(
            matches!(policy.requirement(), ToolCallPolicy::Auto),
            "a complete token reply cannot enforce forced tool grammar, select auto with permitted schemas or use a constrained logits program"
        );
        tool_schemas(&policy)?;
        let Backend::Program(owner) = &self.model.0.backend else {
            anyhow::bail!("select a tool program")
        };
        let options = crate::GenerateOptions::default();
        let execution = crate::text_execution::PreparedTextExecution::prepare(
            None,
            Some(&self.tokenizer),
            options.text_resources()?,
            &owner.scope,
        )?;
        execution.prepare_tool_catalog(&options, &policy)?;
        let observer = crate::pipeline::ToolCallStagedOutputObserver::new(
            self.protocol,
            policy,
            self.preserved.clone(),
        )
        .bind_parameter_catalog(Some(&execution))?;
        let prompt = self.tokenizer.encode_with_options(
            prompt,
            nxrt_model_io::TokenizationOptions {
                add_special: false,
                parse_special: true,
            },
        )?;
        ensure!(
            !prompt.is_empty(),
            "provide a nonempty rendered tool prompt"
        );
        let shape = [1, i64::try_from(prompt.len())?];
        let value = match self.dtype {
            Dtype::Int64 => {
                Value::from_vec_i64(prompt.into_iter().map(i64::from).collect(), &shape)?
            }
            Dtype::Int32 => {
                let mut bytes = Vec::new();
                bytes.try_reserve_exact(
                    prompt
                        .len()
                        .checked_mul(4)
                        .context("shorten the tool prompt")?,
                )?;
                for id in prompt {
                    bytes.extend_from_slice(
                        &i32::try_from(id)
                            .context("use an int64 prompt for large token IDs")?
                            .to_ne_bytes(),
                    );
                }
                Value::from_raw_bytes(bytes, &shape, DataType::Int32)?
            }
            _ => anyhow::bail!("bind an integer tool prompt"),
        };
        let mut outputs = self
            .model
            .call_host(vec![(self.binding.prompt.clone(), value)], &control)?;
        let reply = outputs
            .remove(&self.binding.reply)
            .context("program omitted the bound tool reply")?;
        let ids = match reply.dtype() {
            DataType::Int64 => reply.to_vec_i64()?,
            DataType::Int32 => reply
                .as_raw_bytes()?
                .chunks_exact(4)
                .map(|chunk| i64::from(i32::from_ne_bytes(chunk.try_into().unwrap())))
                .collect(),
            _ => anyhow::bail!("bind an integer tool reply"),
        };
        let tokens = ids.into_iter().map(|id| {
            let token = u32::try_from(id).context("return nonnegative u32 tool token IDs")?;
            ensure!(
                self.tokenizer.token_id_inventory().contains(token),
                "reply token {token} is absent from the bound tool tokenizer, check the program vocabulary"
            );
            Ok(token)
        }).collect::<Result<Vec<_>>>()?;
        let wire = self
            .tokenizer
            .decode_with_preserved_tokens(&tokens, &self.preserved)?;
        ToolReply::commit(wire, observer, control)
    }

    pub(super) fn run(
        &mut self,
        inputs: &[(&str, &Tensor)],
        outputs: &[&str],
    ) -> Result<Vec<Tensor>> {
        let (prompt, schemas) = match inputs {
            [("prompt", p), ("schemas", s)] | [("schemas", s), ("prompt", p)] => (p, s),
            _ => anyhow::bail!("provide one rendered prompt and one JSON schemas map"),
        };
        ensure!(
            matches!(
                outputs,
                ["wire"] | ["calls"] | ["wire", "calls"] | ["calls", "wire"]
            ),
            "request wire or calls once each"
        );
        for t in [prompt, schemas] {
            ensure!(
                t.dtype == DataType::Uint8 && t.shape.len() == 1,
                "provide prompt and schemas as UTF-8 byte vectors"
            );
        }
        let schemas: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(schemas.try_as_host_bytes()?)?;
        let result = self.reply(
            std::str::from_utf8(prompt.try_as_host_bytes()?)?,
            ToolCallPolicy::Auto.with_parameter_schemas(schemas),
            GenerationControl::new(),
        )?;
        outputs
            .iter()
            .map(|name| {
                let bytes = if *name == "wire" {
                    result.wire.as_bytes().to_vec()
                } else {
                    let calls=result.calls.iter().map(|c|{
                    serde_json::json!({"id":c.id,"name":c.name,"arguments":c.arguments})
                }).collect::<Vec<_>>();
                    serde_json::to_vec(&calls)?
                };
                Ok(Tensor::from_raw(
                    DataType::Uint8,
                    vec![bytes.len()],
                    &bytes,
                )?)
            })
            .collect()
    }
}

fn tool_schemas(policy: &crate::ToolCallPolicy) -> Result<&BTreeMap<String, serde_json::Value>> {
    let schemas = policy
        .parameter_schemas()
        .context("provide the allowed tool names and parameter schemas")?;
    ensure!(
        !schemas.is_empty()
            && schemas.len() <= nxrt_metadata::MAX_TOOL_CALLS
            && schemas
                .keys()
                .all(|s| !s.trim().is_empty() && s.len() <= nxrt_metadata::MAX_TOOL_NAME_BYTES),
        "provide a bounded nonempty set of named tools"
    );

    Ok(schemas)
}

/// Derive grammar and argument root ordinals from the same ordered schema map.
pub(super) fn constraint(
    protocol: ToolProtocol,
    policy: &ToolCallPolicy,
) -> Result<Option<crate::GenerateConstraint>> {
    use nxrt_metadata::tool_protocol::{
        function_key_tool_grammar_source, tagged_tool_grammar_source,
    };
    let parameters = tool_schemas(policy)?;
    let selected: BTreeSet<String> = match policy.requirement() {
        ToolCallPolicy::Auto => return Ok(None),
        ToolCallPolicy::Required => parameters.keys().cloned().collect(),
        ToolCallPolicy::Specific { function } => [function.clone()].into(),
        _ => anyhow::bail!("provide automatic, required or named tool choice"),
    };
    let names = selected.iter().map(String::as_str);
    let grammar = match protocol {
        ToolProtocol::TaggedJsonV1 | ToolProtocol::AtemXmlV1 => {
            tagged_tool_grammar_source(parameters, names)?
        }
        ToolProtocol::FunctionKeyJsonV1 => {
            function_key_tool_grammar_source(parameters, names, policy.maximum_calls())?
        }
        _ => anyhow::bail!(
            "forced tool grammar unavailable for {protocol:?}, use automatic selection or a supported protocol"
        ),
    };
    let spelling = if protocol == ToolProtocol::AtemXmlV1 {
        crate::GrammarSpelling::CanonicalXml
    } else {
        crate::GrammarSpelling::Literal
    };
    Ok(Some(crate::GenerateConstraint::LarkCatalog {
        grammar,
        parameters: parameters.clone(),
        selected: Some(selected),
        prefix: String::new(),
        spelling,
    }))
}

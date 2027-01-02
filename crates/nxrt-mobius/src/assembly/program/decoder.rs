//! A decoder's direct tensor entry and optional application binding.
use super::*;
use crate::{component::ComponentArtifact, models::decoder::BuiltModel};
use std::sync::Arc;

/// Authored sources and resolved boundary spellings from the admitted checkpoint.
pub struct DecoderChat {
    pub template: String,
    pub tool_template: Option<String>,
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
}

pub struct DecoderAssets {
    pub chat: Option<DecoderChat>,
    pub tokenizer: nxrt_ir::TensorBytes,
    pub stop_ids: Vec<u32>,
    pub add_special: bool,
    pub parse_special: bool,
    pub sampling: serde_json::Value,
}

/// Keep graph ports intact. Publish each explicit successor under its
/// corresponding input name so matching_zero can carry it across calls.
pub fn decoder_product<W: InitializerResolver>(
    model: BuiltModel,
    weights: Arc<W>,
    path: &str,
    assets: Option<DecoderAssets>,
) -> Result<ModelArtifact<W, ResolvedPackage>> {
    let mut doc = direct_program("step", "decoder", path, &model.graph)?;
    let mut assembly = ModelAssembly::new(
        "decoder",
        ComponentArtifact::from_graph(model.graph),
        weights,
    );
    if let Some(assets) = assets {
        let abi = model.decoder;
        let ids = abi
            .token_input
            .ok_or_else(|| invalid("generation needs a token ID input"))?;
        let logits = abi
            .logits_output
            .ok_or_else(|| invalid("generation needs a logits output"))?;
        let inputs = abi.kv_inputs.unwrap_or_default();
        let outputs = abi.kv_outputs.unwrap_or_default();
        let p = doc
            .programs
            .get_mut("step")
            .ok_or_else(|| invalid("missing decoder step"))?;
        let mut keys = BTreeSet::new();
        for port in std::iter::once(&ids)
            .chain(&abi.position_ids_input)
            .chain(&abi.attention_mask_input)
            .chain(&inputs)
        {
            if !keys.insert(port) || !p.inputs.contains_key(port) {
                return Err(invalid(format!(
                    "missing or duplicate decoder input {port}"
                )));
            }
        }
        if keys.len() != p.inputs.len()
            || inputs.len() != outputs.len()
            || !p.outputs.contains_key(&logits)
        {
            return Err(invalid(
                "generation needs one complete decoder with explicit token, position, mask and growing cache bindings",
            ));
        }
        let mut renamed = Names::new();
        for (input, output) in inputs.iter().zip(&outputs) {
            let next = p
                .outputs
                .remove(output)
                .ok_or_else(|| invalid(format!("missing cache successor {output}")))?;
            let prior = &p.inputs[input];
            if output == &logits
                || prior.dtype != next.dtype
                || prior.shape.len() != next.shape.len()
                || prior
                    .shape
                    .iter()
                    .zip(&next.shape)
                    .filter(|(a, b)| a != b)
                    .count()
                    != 1
                || prior
                    .shape
                    .iter()
                    .zip(&next.shape)
                    .any(|(a, b)| a != b && !matches!((a, b), (Dim::Symbol(_), Dim::Symbol(_))))
            {
                return Err(invalid(format!(
                    "{input} -> {output}: require a single growing feedback axis"
                )));
            }
            renamed.insert(output.clone(), input.clone());
            if p.outputs.insert(input.clone(), next).is_some() {
                return Err(invalid(format!("ambiguous decoder output {input}")));
            }
        }
        for step in &mut p.body {
            if let Step::Emit(emit) = step
                && let Some(name) = renamed.get(&emit.output)
            {
                emit.output = name.clone();
            }
        }
        feedback::validate_successors(p, inputs.iter().map(|k| (k, k))).map_err(invalid)?;
        let chat = if let Some(chat) = assets.chat {
            let tool_protocol = nxrt_metadata::ToolProtocol::from_chat_template_source(
                chat.tool_template.as_deref().unwrap_or(&chat.template),
            )
            .map(|protocol| {
                let (identity, version) = protocol.declaration();
                nxrt_metadata::ToolProtocolDeclaration {
                    identity: identity.into(),
                    version: version.into(),
                }
            });
            let template = "chat/default.jinja";
            assembly = assembly.asset(template, chat.template.into_bytes().into())?;
            let tool_template = if let Some(tool) = chat.tool_template {
                let path = "chat/tool_use.jinja";
                assembly = assembly.asset(path, tool.into_bytes().into())?;
                Some(path.into())
            } else {
                None
            };
            Some(generation::Chat {
                rgb: None,
                template: template.into(),
                tool_template,
                tool_protocol,
                bos_token: chat.bos_token,
                eos_token: chat.eos_token,
                add_special: false,
                parse_special: true,
            })
        } else {
            None
        };
        let config = generation::Generation {
            chat,
            tokenizer: "tokenizer.json".into(),
            add_special: assets.add_special,
            parse_special: assets.parse_special,
            ids,
            mask: abi.attention_mask_input,
            positions: abi.position_ids_input,
            logits,
            feedback: "matching_zero".into(),
            max_rows: model.max_sequence_length,
            vocab_size: model.output_vocab,
            input_vocab_size: (model.input_vocab != model.output_vocab)
                .then_some(model.input_vocab),
            stop_ids: assets.stop_ids,
            sampling: assets.sampling,
        };
        assembly = assembly.asset(&config.tokenizer, assets.tokenizer)?;
        doc.interfaces.insert(
            "generate".into(),
            config.interface("step").map_err(invalid)?,
        );
    }
    assembly.finish_program(doc.check(Limits::default()).map_err(invalid)?)
}

/// A request-local decoder participant owns the pending input, feedback and
/// policy. Its result contains only accepted IDs, padded with -1 to the bound.
#[derive(Clone, Copy)]
pub enum DecoderTransition {
    Token,
    Linear { capacity: std::num::NonZeroUsize },
}

impl DecoderTransition {
    pub fn contract(self) -> &'static str {
        match self {
            Self::Token => "pkg.nxrt.native.decode_token@1",
            Self::Linear { .. } => "pkg.nxrt.native.verify_block@1",
        }
    }
    pub fn capacity(self) -> usize {
        match self {
            Self::Token => 1,
            Self::Linear { capacity } => capacity.get(),
        }
    }
    pub fn signature(self) -> Signature {
        let flag = TensorType {
            dtype: Dtype::Bool,
            shape: vec![],
        };
        Signature {
            inputs: [("active".into(), flag.clone())].into(),
            outputs: [
                ("more".into(), flag),
                (
                    "tokens".into(),
                    TensorType {
                        dtype: Dtype::Int64,
                        shape: vec![Dim::Fixed(self.capacity() as u64)],
                    },
                ),
            ]
            .into(),
            effects: ["decoder".into()].into(),
            ..Default::default()
        }
    }

    /// Author the same transition for in-memory use and inspection. The
    /// host binding is request-scoped and cannot reopen a model by name.
    pub fn declaration(self, inline: bool) -> Result<CheckedDocument> {
        let name = match self {
            Self::Token => "pkg.nxrt.generate.autoregressive@1",
            Self::Linear { .. } => "pkg.nxrt.generate.speculative.linear@1",
        };
        let sig = self.signature();
        let limit = TensorType {
            dtype: Dtype::Int64,
            shape: vec![],
        };
        let blocks = Output {
            dtype: Dtype::Int64,
            shape: sig.outputs["tokens"].shape.clone(),
            family: Family::Events,
            optional: false,
            protocol: None,
        };
        let mut builder = builder::DocumentBuilder::new();
        let transition = builder
            .component(
                "transition",
                Component::Host {
                    host: self.contract().into(),
                    parameters: Names::new(),
                    slots: Names::new(),
                },
            )
            .map_err(invalid)?;
        // The condition names the carried value, not its initial literal.
        let body = vec![Step::Loop(Loop {
            setup: vec![],
            limit: Operand::Name("limit".into()),
            r#while: Operand::Name("active".into()),
            index: None,
            carry: [(
                "active".into(),
                Carry {
                    initial: Operand::Boolean(true),
                    next: Operand::Name("running".into()),
                    bound: None,
                },
            )]
            .into(),
            body: vec![
                Step::Invoke(Invoke {
                    component: "transition".into(),
                    inputs: [("active".into(), Operand::Name("active".into()))].into(),
                    outputs: [
                        ("more".into(), "running".into()),
                        ("tokens".into(), "selected".into()),
                    ]
                    .into(),
                }),
                Step::Emit(Emit {
                    output: "blocks".into(),
                    mode: Mode::Event,
                    value: Some(Operand::Name("selected".into())),
                    axis: None,
                    parameters: None,
                }),
            ],
        })];
        builder
            .function(
                name,
                Function {
                    inputs: [("limit".into(), limit.clone())].into(),
                    outputs: [("blocks".into(), blocks.clone())].into(),
                    returns: Names::new(),
                    components: [(
                        "transition".into(),
                        Formal {
                            inputs: sig.inputs,
                            outputs: sig.outputs,
                            slots: Names::new(),
                            contract: Some(self.contract().into()),
                        },
                    )]
                    .into(),
                    body,
                },
            )
            .map_err(invalid)?;
        builder
            .program("generate", |p| {
                let limit = p.input("limit", limit)?;
                p.output("blocks", blocks)?;
                p.call(
                    name,
                    [("transition".into(), transition)].into(),
                    [("limit".into(), limit)].into(),
                    [("blocks".into(), "blocks".into())].into(),
                )?;
                Ok(())
            })
            .map_err(invalid)?;
        builder.default_program("generate").map_err(invalid)?;
        let mut doc = builder.into_document();
        if inline {
            // Identity bindings above make direct substitution hygienic.
            let function = doc
                .functions
                .remove(name)
                .ok_or_else(|| invalid("missing decoder function"))?;
            doc.programs
                .get_mut("generate")
                .ok_or_else(|| invalid("missing decoder program"))?
                .body = function.body;
        }
        doc.check(Limits::default()).map_err(invalid)
    }
}

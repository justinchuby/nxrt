//! Canonical typed decoder/workflow contracts, independent of rendering.
use crate::{MobiusError, ModelGraphInfo, Result};
use nxrt_metadata::{
    BatchLayout, DecoderAbi, InferenceMetadata, TensorContract, TensorDimension, TokenFacts,
    decoder_workflow::{DecoderFacts, decoder_workflow},
};
use std::collections::{BTreeMap, BTreeSet};
fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "declared graph metadata product: {detail}; repair its typed decoder contract or source facts"
    ))
}
/// Stop serialization at the configured document bound without allocating
/// a second JSON buffer. This is an expansion guard, not memory accounting.
pub fn check_json_size(metadata: &InferenceMetadata, maximum: usize) -> Result<()> {
    struct LimitedSize {
        written: usize,
        maximum: usize,
    }
    impl std::io::Write for LimitedSize {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if bytes.len() > self.maximum.saturating_sub(self.written) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "constructed metadata exceeds the configured JSON output size",
                ));
            }
            self.written += bytes.len();
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    serde_json::to_writer(&mut LimitedSize { written: 0, maximum }, metadata)
            .map_err(|error| invalid(format!(
                "constructed metadata exceeds metadata_bytes={maximum} or cannot be serialized: {error}; raise the explicit metadata output limit or repair its document"
            )))
}
/// Author the canonical decoder workflow from source facts and the actual
/// graph interface. Finalize it with the graphs and assets before publication.
pub fn declare_decoder_metadata(
    decoder: DecoderAbi,
    batch_axis: usize,
    graph: &ModelGraphInfo,
    implementation: nxrt_metadata::ComponentImplementation,
    metadata: InferenceMetadata,
    special_tokens: &TokenFacts,
) -> Result<InferenceMetadata> {
    if let Some(port) = decoder
        .state_groups
        .iter()
        .flat_map(|group| &group.ports)
        .find(|port| port.initializer.is_none())
    {
        return Err(invalid(format_args!(
            "authored state input {:?} has no literal initializer; provide the complete workflow with an explicit caller or graph initializer",
            port.input
        )));
    }
    let max_sequence_length = metadata
        .model
        .as_ref()
        .and_then(|model| model.max_sequence_length)
        .filter(|value| *value > 0)
        .ok_or_else(|| {
            invalid("model.max_sequence_length requires a positive platform-sized integer")
        })?;
    let mut contracts = BTreeMap::new();
    for port in graph.inputs.iter().chain(&graph.outputs) {
        if batch_axis >= port.dimensions.len() {
            return Err(invalid(format_args!(
                "port {:?} rank {} does not contain declared batch axis {}",
                port.name,
                port.dimensions.len(),
                batch_axis
            )));
        }
        let contract = TensorContract {
            dtype: port.dtype.clone(),
            shape: port
                .dimensions
                .iter()
                .map(|dimension| match dimension {
                    None => Ok(TensorDimension::Any),
                    Some(value) => {
                        i64::try_from(*value)
                            .map(TensorDimension::Fixed)
                            .map_err(|_| {
                                invalid(format_args!(
                                    "port {:?} dimension {value} exceeds i64",
                                    port.name
                                ))
                            })
                    }
                })
                .collect::<Result<Vec<_>>>()?,
            optional: false,
            batch_layout: BatchLayout::RequestAligned { axis: batch_axis },
            padding: Vec::new(),
        };
        if let Some(previous) = contracts.insert(port.name.clone(), contract.clone())
            && previous != contract
        {
            return Err(invalid(format_args!(
                "input/output port {:?} has conflicting actual graph contracts",
                port.name
            )));
        }
    }
    let workflow = decoder_workflow(
        &decoder,
        implementation,
        &DecoderFacts {
            max_sequence_length: Some(max_sequence_length),
            port_contracts: contracts,
        },
    )
    .map_err(invalid)?;
    check_decoder_inventory(
        &workflow,
        graph,
        nxrt_metadata::decoder_workflow::DECODER_COMPONENT,
    )?;
    declare_workflow_metadata(workflow, metadata, special_tokens)
}
/// Add a producer's complete workflow and tokenizer facts without making a
/// second (serialized) source of truth.
pub fn declare_workflow_metadata(
    workflow: nxrt_metadata::WorkflowSpec,
    mut metadata: InferenceMetadata,
    special_tokens: &TokenFacts,
) -> Result<InferenceMetadata> {
    if special_tokens.eos_token_id.is_empty() || metadata.pipeline.is_some() {
        return Err(invalid(
            "complete workflow metadata needs actual EOS facts and no competing pipeline document",
        ));
    }
    // The resolved tokenizer facts are the authority for termination. Publish
    // them even when the caller only supplied graph/model facts, and reject a
    // competing inventory rather than silently replacing package declarations.
    let package = metadata.package.get_or_insert_with(Default::default);
    let tokenizer = package
        .tokenizer
        .get_or_insert_with(|| nxrt_metadata::TokenizerFacts {
            algorithm: None,
            vocab_size: None,
            byte_level: false,
            artifacts: Vec::new(),
            special_tokens: None,
        });
    if let Some(declared) = &tokenizer.special_tokens
        && declared != special_tokens
    {
        return Err(invalid(format!(
            "package.tokenizer.special_tokens {declared:?} conflicts with resolved tokenizer facts {special_tokens:?}; retain one actual tokenizer inventory"
        )));
    }
    tokenizer.special_tokens = Some(special_tokens.clone());
    metadata.pipeline = Some(nxrt_metadata::PipelineSpec {
        workflow,
        additional_workflows: BTreeMap::new(),
    });
    Ok(metadata)
}

fn check_decoder_inventory(
    workflow: &nxrt_metadata::WorkflowSpec,
    graph: &ModelGraphInfo,
    decoder_component: &str,
) -> Result<()> {
    // The canonical builder accepts a partial fact set for offline migration.
    // An executable import has the actual graph and must not invent a missing
    // input or silently omit a graph port from its companion product.
    let component = workflow.components.get(decoder_component).ok_or_else(|| {
        invalid("canonical workflow builder did not produce its declared decoder component")
    })?;
    for (direction, actual, declared) in [
        (
            "input",
            graph
                .inputs
                .iter()
                .map(|port| port.name.as_str())
                .collect::<BTreeSet<_>>(),
            component
                .ports
                .inputs
                .keys()
                .map(String::as_str)
                .collect::<BTreeSet<_>>(),
        ),
        (
            "output",
            graph
                .outputs
                .iter()
                .map(|port| port.name.as_str())
                .collect::<BTreeSet<_>>(),
            component
                .ports
                .outputs
                .keys()
                .map(String::as_str)
                .collect::<BTreeSet<_>>(),
        ),
    ] {
        if actual != declared {
            return Err(invalid(format_args!(
                "{direction} inventory disagrees with actual graph: actual={actual:?}, companion={declared:?}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decoder_metadata_publishes_resolved_tokens_and_rejects_competing_inventory() {
        let abi = DecoderAbi {
            token_input: Some("input_ids".into()),
            logits_output: Some("logits".into()),
            state_pairs: Some(vec![nxrt_metadata::LoopStatePair {
                input: "state".into(),
                output: "next_state".into(),
            }]),
            ..Default::default()
        };
        let graph = ModelGraphInfo {
            inputs: vec![crate::GraphTensorInfo {
                name: "input_ids".into(),
                dtype: "int64".into(),
                dimensions: vec![Some(1), None],
            }],
            outputs: vec![crate::GraphTensorInfo {
                name: "logits".into(),
                dtype: "float32".into(),
                dimensions: vec![Some(1), None, Some(7)],
            }],
        };
        let mut graph = graph;
        graph.inputs.push(crate::GraphTensorInfo {
            name: "state".into(),
            dtype: "float32".into(),
            dimensions: vec![Some(1), Some(2)],
        });
        graph.outputs.push(crate::GraphTensorInfo {
            name: "next_state".into(),
            dtype: "float32".into(),
            dimensions: vec![Some(1), Some(2)],
        });
        let tokens = TokenFacts {
            eos_token_id: vec![2],
            ..Default::default()
        };
        let model: InferenceMetadata = serde_json::from_value(serde_json::json!({
            "schema_version": nxrt_metadata::SUPPORTED_SCHEMA_VERSION.to_string(),
            "model": {"max_sequence_length":16}
        }))
        .unwrap();
        let build = |facts| {
            declare_decoder_metadata(
                abi.clone(),
                0,
                &graph,
                nxrt_metadata::ComponentImplementation::Graph,
                facts,
                &tokens,
            )
        };
        let product = build(model.clone()).unwrap();
        assert_eq!(
            product
                .package
                .unwrap()
                .tokenizer
                .unwrap()
                .special_tokens
                .unwrap(),
            tokens,
        );
        let mut competing = model;
        competing.package = Some(
            serde_json::from_value(
                serde_json::json!({"tokenizer":{"special_tokens":{"eos_token_id":[3]}}}),
            )
            .unwrap(),
        );
        let Err(error) = build(competing) else {
            panic!("competing tokenizer inventory was accepted")
        };
        assert!(
            error
                .to_string()
                .contains("package.tokenizer.special_tokens")
        );
        assert!(error.to_string().contains("conflicts"));
    }
}

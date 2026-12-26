//! CPU-only package builder for the retained AMD Engine acceptance test.

use std::{num::NonZeroUsize, path::PathBuf};

use nxrt_engine::{Engine, EngineConfig, NativeDecodeDevice};
use nxrt_ir::{DataType, Dim};
use nxrt_metadata::{
    BatchLayout, ComponentImplementation, InferenceMetadata, PipelineSpec, TensorContract,
    TensorDimension,
    decoder_workflow::{DecoderFacts, decoder_workflow},
};
use sha2::{Digest, Sha256};

#[path = "../../onnx-gguf-importer/tests/support/qwen_amdgpu_original.rs"]
mod original;
use original::{CONTEXT, Result, VOCAB, original_graph};

#[test]
#[ignore = "requires pinned QWEN_AMD_GGUF and a tokenizer in QWEN_AMD_AUTHORED_PACKAGE; no GPU required"]
fn export_original_qwen_as_authored_engine_package() -> Result<()> {
    let root =
        PathBuf::from(std::env::var_os("QWEN_AMD_AUTHORED_PACKAGE").ok_or(
            "set QWEN_AMD_AUTHORED_PACKAGE to a scratch directory with the pinned tokenizer",
        )?);
    let tokenizer = std::fs::read(root.join("tokenizer.json"))?;
    assert_eq!(
        format!("{:x}", Sha256::digest(&tokenizer)),
        "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        "use the Qwen tokenizer revision in the authored AMD qualification recipe"
    );
    let (graph, weights, mut decoder) = original_graph()?;
    for port in decoder
        .state_groups
        .iter_mut()
        .flat_map(|group| &mut group.ports)
    {
        port.contract.dtype = "float16".into();
        port.initializer.as_mut().unwrap().contract.dtype = "float16".into();
    }
    let artifact = "model.onnx";
    let encoded =
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph).with_weights(&weights))?;
    std::fs::write(root.join(artifact), encoded)?;
    let contracts = graph
        .inputs()
        .iter()
        .chain(graph.outputs())
        .map(|&id| {
            let value = graph.value(id);
            let name = value.name.clone().unwrap();
            let dtype = match value.dtype() {
                DataType::Int64 => "int64",
                DataType::Float32 => "float32",
                DataType::Float16 => "float16",
                dtype => panic!("unexpected authored dtype {dtype:?}"),
            };
            (
                name,
                TensorContract {
                    dtype: dtype.into(),
                    shape: value
                        .shape()
                        .iter()
                        .map(|dim| match dim {
                            Dim::Static(size) => TensorDimension::Fixed(*size as i64),
                            Dim::Symbolic(_) => TensorDimension::Any,
                        })
                        .collect(),
                    optional: false,
                    batch_layout: BatchLayout::RequestAligned { axis: 0 },
                    padding: vec![],
                },
            )
        })
        .collect();
    let mut metadata: InferenceMetadata = serde_json::from_value(serde_json::json!({
        "schema_version": nxrt_metadata::SCHEMA_VERSION,
        "model": {"max_sequence_length": CONTEXT, "vocab_size": VOCAB},
        "package": {"tokenizer": {"special_tokens": {"eos_token_id": [151645]}}}
    }))?;
    metadata.pipeline = Some(PipelineSpec {
        workflow: decoder_workflow(
            &decoder,
            ComponentImplementation::Onnx {
                artifact: artifact.into(),
            },
            &DecoderFacts {
                max_sequence_length: Some(CONTEXT),
                port_contracts: contracts,
            },
        )?,
        additional_workflows: Default::default(),
    });
    std::fs::write(
        root.join("inference_metadata.yaml"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    let cpu = Engine::from_dir(
        &root,
        EngineConfig {
            native_device: Some(NativeDecodeDevice::Cpu),
            context_limit: NonZeroUsize::new(128),
            auto_enable_mtp: false,
            ..Default::default()
        },
    )?;
    drop(cpu);
    println!("Exported original Qwen with canonical FP16 state: 635 nodes, 52 inputs, 50 outputs");
    Ok(())
}

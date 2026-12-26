use std::{num::NonZeroUsize, path::PathBuf, sync::Arc};

use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedGgufGroup, KeyedWeightFile, WeightStore, bind_graph_keyed_weights};
use nxrt_metadata::{DecoderAbi, SequenceInputKind};
use nxrt_mobius::builder::Limits;
use onnx_gguf_importer as gguf;
use onnx_gguf_importer::BuildOptions;

#[path = "admitted_gguf_source.rs"]
mod source;

pub const CONTEXT: usize = 2048;
pub const VOCAB: usize = 151936;
const QWEN_SHA256: &str = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db";
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn original_graph() -> Result<(Graph, Arc<WeightStore>, DecoderAbi)> {
    let path = PathBuf::from(
        std::env::var_os("QWEN_AMD_GGUF")
            .ok_or("set QWEN_AMD_GGUF to the pinned Qwen2.5-0.5B Q4_K_M file")?,
    );
    let file = source::open(&path);
    let pinned = std::array::from_fn(|i| {
        u8::from_str_radix(&QWEN_SHA256[2 * i..2 * i + 2], 16).expect("hex checkpoint digest")
    });
    assert_eq!(
        file.digest(),
        pinned,
        "QWEN_AMD_GGUF must contain the original verified Q4_K_M model"
    );
    let group = AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&file),
        1,
        file.bytes().len(),
        || Ok(()),
    )?;
    let options = BuildOptions {
        sequence_source: SequenceInputKind::TokenIds,
        context_limit: NonZeroUsize::new(CONTEXT),
        max_layers: 64,
        max_tensors: 2048,
        max_nodes: 16384,
        max_inline_bytes: 1024 * 1024,
    };
    let model = gguf::resolve(&group, options, None)?.build_with_history_and_hybrid_extras(
        options.sequence_source,
        Limits {
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        },
        Some("logits_indices"),
        nxrt_mobius::models::decoder::AppendHistory::Full {
            mask_input: Some("attention_mask"),
        },
        None,
        false,
        false,
        Default::default(),
    )?;
    let abi = model.decoder_abi().clone();
    let (mut graph, weights) = bind_graph_keyed_weights(
        model.graph,
        &[KeyedWeightFile::gguf_source(file)],
        None,
        &Default::default(),
    )?;
    let authored: Vec<_> = graph
        .nodes()
        .values()
        .map(|node| (node.id(), node.op_type.clone()))
        .collect();
    let (inputs, outputs) = (graph.inputs().to_vec(), graph.outputs().to_vec());
    // Mobius authors logical FP32 KV; use the production execution-copy
    // storage conversion. There are no qualification-specific graph edits.
    let (old, new) = (
        abi.kv_inputs.as_ref().unwrap(),
        abi.kv_outputs.as_ref().unwrap(),
    );
    assert_eq!((old.len(), new.len()), (48, 48));
    nxrt_session::kv_storage::specialize(
        &mut graph,
        old.iter()
            .zip(new)
            .map(|(input, output)| nxrt_session::kv_storage::CachePort {
                input: Some(input.as_str()),
                output: Some(output.as_str()),
                storage: nxrt_session::kv_storage::CacheStorage::Scalar(DataType::Float16),
            }),
    )?;
    graph
        .validate()
        .map_err(|errors| format!("validate original Qwen execution graph: {errors:?}"))?;
    assert_eq!(graph.inputs(), inputs);
    assert_eq!(graph.outputs(), outputs);
    for (id, op) in authored {
        assert_eq!(
            graph.node(id).op_type,
            op,
            "FP16 storage must not replace authored nodes"
        );
    }
    // Current opset-29 Mobius emits one SwiGLU instead of Swish + Mul per FFN.
    assert_eq!(graph.num_nodes(), 635);
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Attention" && n.is_default_domain())
            .count(),
        24
    );
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "SwiGLU" && n.is_default_domain())
            .count(),
        24
    );
    assert_eq!((graph.inputs().len(), graph.outputs().len()), (52, 50));
    Ok((graph, weights, abi))
}

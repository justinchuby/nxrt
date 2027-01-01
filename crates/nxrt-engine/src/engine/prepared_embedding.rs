//! Bare GGUF non-causal encoder / embedding model preparation (`bert`,
//! `modern-bert`, `nomic-bert`, `nomic-bert-moe`, `neo-bert`, `jina-bert-v2`,
//! `jina-bert-v3`, `eurobert`, `gemma-embedding`, `gemma-embedding2`,
//! `llama-embed`, `t5encoder`, `t5`) into a sealed single-component
//! `PreparedWorkflow` compatible with `Engine::embed` and `/v1/embeddings`.
use super::prepared_import::hash_gguf_program;
use crate::pipeline::{NativeComponentGraph, PreparedWorkflow};
use anyhow::{Context, ensure};
use nxrt_metadata::InferenceMetadata;
use nxrt_model_io::Tokenizer;
use onnx_gguf_importer::ResolvedDecoder;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, num::NonZeroUsize, sync::Arc};

#[allow(clippy::too_many_arguments)]
pub(super) fn build_embedding_workflow(
    module: &ResolvedDecoder,
    tokenizer: &Tokenizer,
    tokenizer_facts: &nxrt_metadata::TokenFacts,
    byte_level: bool,
    limits: nxrt_mobius::builder::Limits,
    metadata_bytes_limit: NonZeroUsize,
    root: &std::path::Path,
    keyed_files: Vec<nxrt_session::KeyedWeightFile>,
    mapping: Arc<dyn nxrt_memory_api::source_mapping::ExternalMappingAdmission>,
    source_bytes: u64,
    options_fingerprint: &str,
    base_hash_inputs: &[[u8; 32]],
    arithmetic: nxrt_ir::packed_arithmetic::ArithmeticPreference,
) -> anyhow::Result<(
    nxrt_ir::Graph,
    InferenceMetadata,
    PreparedWorkflow,
    [u8; 32],
    usize,
)> {
    let mut built = module
        .build_encoder(limits)
        .context("construct Native non-causal encoder graph from admitted GGUF source")?;
    arithmetic.stamp_model_metadata(&mut built.graph);
    let tokenizer_vocab = tokenizer.inner().get_vocab_size(true);
    nxrt_model_io::program::validate_embedding_tokenizer(tokenizer, built.input_vocab)?;
    let output_dim = i64::try_from(built.output_dim)
        .context("encoder output feature dimension exceeds INT64")?;
    let pooling = nxrt_mobius::assembly::program::encoder_pooling(built.pooling)?;

    let document = serde_json::json!({
        "schema_version": nxrt_metadata::SCHEMA_VERSION,
        "model": {
            "max_sequence_length": built.max_sequence_length,
            "vocab_size": tokenizer_vocab
        },
        "package": {
            "tokenizer": {
                "vocab_size": tokenizer_vocab,
                "byte_level": byte_level,
                "special_tokens": tokenizer_facts
            }
        },
        "profiles": {
            "embedding": {
                "kind": "embedding",
                "version": "1",
                "outputs": {
                    "embedding": "encoder.embeddings"
                },
                "pooling": {
                    "kind": pooling,
                    "axis": 1,
                    "normalize": true
                }
            }
        },
        "pipeline": {
            "workflow": {
                "publication_mode": "commit_only",
                "manifest": {},
                "inputs": {
                    "prompt.ids": {
                        "contract": {
                            "dtype": "int64",
                            "shape": [1, "sequence"],
                            "batch_layout": { "kind": "request_aligned", "axis": 0 }
                        },
                        "role": { "kind": "runtime", "version": "1.0", "role": "prompt_tokens" },
                        "source": { "kind": "request" },
                        "required": true
                    }
                },
                "outputs": {
                    "encoder.embeddings": {
                        "family": { "kind": "materialized" },
                        "contract": {
                            "dtype": "float32",
                            "shape": [1, "sequence", output_dim],
                            "batch_layout": { "kind": "request_aligned", "axis": 0 }
                        },
                        "role": "tensor",
                        "stage": "pre_adapter"
                    }
                },
                "components": {
                    "encoder": {
                        "implementation": { "kind": "graph" }
                    }
                },
                "steps": [
                    {
                        "kind": "invoke",
                        "component": "encoder",
                        "inputs": {
                            "input_ids": "prompt.ids"
                        },
                        "outputs": {
                            built.output_name.clone(): "encoded.hidden"
                        }
                    },
                    {
                        "kind": "emit",
                        "value": "encoded.hidden",
                        "output": "encoder.embeddings",
                        "mode": "replace"
                    }
                ]
            }
        }
    });

    let mut declaration: InferenceMetadata = serde_json::from_value(document)
        .context("parse synthesized GGUF embedding InferenceMetadata")?;
    let workflow = &mut declaration
        .pipeline
        .as_mut()
        .context("embedding declaration lost its workflow")?
        .workflow;
    let component = workflow
        .components
        .get_mut("encoder")
        .context("embedding declaration lost its encoder component")?;
    component.ports.inputs.insert(
        "input_ids".into(),
        workflow.inputs["prompt.ids"].contract.clone(),
    );
    component.ports.outputs.insert(
        built.output_name.clone(),
        workflow.outputs["encoder.embeddings"].contract.clone(),
    );
    let metadata =
        nxrt_mobius::assembly::finalize_metadata(declaration, [("encoder", &built.graph)], |_| {
            false
        })?;
    nxrt_mobius::metadata::check_json_size(&metadata, metadata_bytes_limit.get())?;
    ensure!(
        nxrt_metadata::task_profiles::embedding_contract(&metadata)
            .context("validate synthesized GGUF embedding workflow contract")?
            .is_some(),
        "synthesized GGUF embedding metadata did not produce an active embedding contract"
    );
    let directory = nxrt_model_io::PipelineModelDirectory {
        root: root.to_path_buf(),
        metadata_path: None,
        spec: metadata
            .pipeline
            .clone()
            .context("synthesized embedding metadata lost pipeline workflow")?,
        adapters: None,
        metadata: Some(metadata.clone()),
        preprocessing: None,
        model_paths: BTreeMap::new(),
        tokenizer_assets: nxrt_model_io::PipelineTokenizerAssets {
            shared: None,
            per_component: BTreeMap::new(),
        },
    };
    let mut graphs = BTreeMap::new();
    graphs.insert(
        "encoder".into(),
        NativeComponentGraph {
            graph: built.graph.clone(),
            weights: keyed_files,
        },
    );

    let mut hash = Sha256::new();
    crate::state_identity::part(&mut hash, b"nxrt.direct-gguf-embedding.v2");
    hash_gguf_program(&mut hash, &built.graph, tokenizer)?;
    crate::state_identity::part(&mut hash, options_fingerprint.as_bytes());
    for digest in base_hash_inputs {
        crate::state_identity::part(&mut hash, digest);
    }
    crate::state_identity::canonical(&mut hash, &serde_json::to_value(&metadata)?)?;
    let identity: [u8; 32] = hash.finalize().into();

    let workflow = PreparedWorkflow {
        directory,
        graphs,
        tokenizer: tokenizer.clone(),
        mapping,
        source_bytes,
    };
    Ok((
        built.graph,
        metadata,
        workflow,
        identity,
        built.max_sequence_length,
    ))
}

#[cfg(test)]
mod tests {
    use crate::{Engine, EngineConfig, EngineDecodeBackend, ModelLoadControl};
    use nxrt_metadata::task_profiles::embedding_contract;

    fn write_tiny_bert_gguf(dir: &std::path::Path) -> std::path::PathBuf {
        fn push_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        fn kv_str(k: &str, v: &str) -> Vec<u8> {
            let mut b = Vec::new();
            push_str(&mut b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(&mut b, v);
            b
        }
        fn kv_u32(k: &str, v: u32) -> Vec<u8> {
            let mut b = Vec::new();
            push_str(&mut b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
            b
        }
        fn kv_f32(k: &str, v: f32) -> Vec<u8> {
            let mut b = Vec::new();
            push_str(&mut b, k);
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
            b
        }
        fn kv_str_arr(k: &str, items: &[&str]) -> Vec<u8> {
            let mut b = Vec::new();
            push_str(&mut b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for s in items {
                push_str(&mut b, s);
            }
            b
        }
        fn kv_i32_arr(k: &str, items: &[i32]) -> Vec<u8> {
            let mut b = Vec::new();
            push_str(&mut b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&5u32.to_le_bytes());
            b.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for &x in items {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        }
        let (h, ff, vocab) = (8usize, 16usize, 7usize);
        // Real GGUF WordPiece layout: `▁` prefix for word starts, no `##` on continuations.
        let tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "▁hello", "▁wor", "ld"];
        let token_types = [3, 2, 3, 3, 1, 1, 1];
        let kvs = vec![
            kv_str("general.architecture", "bert"),
            kv_str("general.name", "tiny-bert-embed"),
            kv_u32("general.file_type", 0),
            kv_u32("bert.context_length", 16),
            kv_u32("bert.embedding_length", h as u32),
            kv_u32("bert.feed_forward_length", ff as u32),
            kv_u32("bert.block_count", 1),
            kv_u32("bert.attention.head_count", 2),
            kv_f32("bert.attention.layer_norm_epsilon", 1e-5),
            kv_u32("bert.pooling_type", 1),
            kv_str("tokenizer.ggml.model", "bert"),
            kv_str_arr("tokenizer.ggml.tokens", &tokens),
            kv_i32_arr("tokenizer.ggml.token_type", &token_types),
            kv_u32("tokenizer.ggml.bos_token_id", 2),
            kv_u32("tokenizer.ggml.seperator_token_id", 3),
            kv_u32("tokenizer.ggml.eos_token_id", 3),
            kv_u32("tokenizer.ggml.unknown_token_id", 1),
            kv_u32("tokenizer.ggml.padding_token_id", 0),
        ];
        let fill = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 17 + seed * 13) % 19) as f32 - 9.0) * 0.05)
                .collect()
        };
        let tensors: Vec<(&str, Vec<u64>, Vec<f32>)> = vec![
            (
                "token_embd.weight",
                vec![h as u64, vocab as u64],
                fill(vocab * h, 1),
            ),
            ("token_types.weight", vec![h as u64, 2], fill(2 * h, 2)),
            ("position_embd.weight", vec![h as u64, 16], fill(16 * h, 3)),
            ("token_embd_norm.weight", vec![h as u64], vec![1.0; h]),
            ("token_embd_norm.bias", vec![h as u64], vec![0.0; h]),
            (
                "blk.0.attn_q.weight",
                vec![h as u64, h as u64],
                fill(h * h, 4),
            ),
            (
                "blk.0.attn_k.weight",
                vec![h as u64, h as u64],
                fill(h * h, 5),
            ),
            (
                "blk.0.attn_v.weight",
                vec![h as u64, h as u64],
                fill(h * h, 6),
            ),
            (
                "blk.0.attn_output.weight",
                vec![h as u64, h as u64],
                fill(h * h, 7),
            ),
            (
                "blk.0.attn_output_norm.weight",
                vec![h as u64],
                vec![1.0; h],
            ),
            ("blk.0.attn_output_norm.bias", vec![h as u64], vec![0.0; h]),
            (
                "blk.0.ffn_up.weight",
                vec![h as u64, ff as u64],
                fill(ff * h, 8),
            ),
            (
                "blk.0.ffn_down.weight",
                vec![ff as u64, h as u64],
                fill(h * ff, 9),
            ),
            (
                "blk.0.layer_output_norm.weight",
                vec![h as u64],
                vec![1.0; h],
            ),
            ("blk.0.layer_output_norm.bias", vec![h as u64], vec![0.0; h]),
        ];
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for kv in &kvs {
            out.extend_from_slice(kv);
        }
        let mut offset = 0u64;
        for (name, dims, data) in &tensors {
            push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes()); // F32
            out.extend_from_slice(&offset.to_le_bytes());
            let byte_len = (data.len() * 4) as u64;
            offset += byte_len.div_ceil(32) * 32;
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for (_, _, data) in &tensors {
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            while out.len() % 32 != 0 {
                out.push(0);
            }
        }
        let path = dir.join("tiny-bert.gguf");
        std::fs::write(&path, &out).unwrap();
        path
    }

    #[test]
    fn bare_bert_gguf_loads_and_runs_engine_embed() {
        const REOPEN: &str = "NXRT_TEST_REOPEN_EMBEDDING";
        use crate::application::{InspectedModel, embedding::EmbeddingModel};
        let config = EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        };
        if let Some(moved) = std::env::var_os(REOPEN) {
            let moved = std::path::PathBuf::from(moved);
            let mut relocated = InspectedModel::inspect(&moved, config.clone())
                .unwrap()
                .prepare_embedding()
                .unwrap();
            let ids = relocated.tokenize("Hello world").unwrap();
            let vec = relocated.embed_text("Hello world").unwrap();
            let mut disabled = config.clone();
            disabled
                .disabled_workflow_drivers
                .insert(nxrt_metadata::program::embedding::CONTRACT.into());
            assert!(
                InspectedModel::inspect(&moved, disabled.clone())
                    .unwrap()
                    .prepare_embedding()
                    .is_err()
            );
            let mut raw = InspectedModel::inspect(&moved, disabled)
                .unwrap()
                .prepare_tensors(Some("encode"))
                .unwrap();
            let tensor = nxrt_session::Tensor::from_i64(&[1, 5], &[2, 4, 5, 6, 3]).unwrap();
            let hidden = raw
                .run(&[("input_ids", &tensor)], &[&relocated.interface().hidden])
                .unwrap();
            assert_eq!(hidden[0].shape, [1, 5, 8]);
            let mut dynamic = InspectedModel::inspect(&moved, config)
                .unwrap()
                .resolve(Some("embed"), None)
                .unwrap()
                .prepare_finite()
                .unwrap();
            let text =
                nxrt_session::Tensor::from_raw(nxrt_ir::DataType::Uint8, vec![11], b"Hello world")
                    .unwrap();
            let result = dynamic.run(&[("text", &text)], &["embedding"]).unwrap();
            assert_eq!(result[0].try_as_slice_f32().unwrap(), vec);
            println!("embedding={ids:?}/{vec:?}");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = write_tiny_bert_gguf(dir.path());
        let prepared =
            Engine::prepare_model_source(&path, &config, None, ModelLoadControl::default())
                .expect("prepare bare BERT GGUF");
        let mapping = prepared.import().unwrap().mapping.clone();
        let mut engine =
            Engine::from_prepared(prepared, config.clone()).expect("load bare BERT GGUF");
        assert!(
            embedding_contract(engine.metadata())
                .expect("embedding contract")
                .is_some()
        );
        let ids = engine.tokenize("Hello world").expect("tokenize BERT text");
        assert_eq!(
            ids,
            vec![2, 4, 5, 6, 3],
            "expected [CLS] hello wor ##ld [SEP]"
        );
        let vec = engine
            .embed_text("Hello world")
            .expect("Engine::embed_text");
        assert_eq!(vec.len(), 8);
        assert!(vec.iter().all(|v| v.is_finite()));
        let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-4,
            "expected unit L2 norm, got {norm}"
        );
        drop(engine);

        use crate::engine::{GgufExport, GgufTarget, import_gguf_decoder};
        use nxrt_model_io::{ModelFormat, WeightExport, program};
        let dest = tempfile::tempdir().unwrap();
        let moved = dest.path().join("portable.nxrtpackage");
        {
            let GgufExport::Programs(product) =
                import_gguf_decoder(&path, mapping, GgufTarget::Package("encoder.onnx")).unwrap()
            else {
                panic!("expected a program")
            };
            let mut direct =
                EmbeddingModel::from_product(&product, config.clone(), "embed").unwrap();
            assert_eq!(direct.tokenize("Hello world").unwrap(), ids);
            assert_eq!(direct.embed(&ids).unwrap(), vec);
            assert!(direct.embed(&[]).is_err());
            assert!(direct.embed(&[u32::MAX]).is_err());
            let too_many = vec![0; direct.interface().max_tokens + 1];
            assert!(direct.embed(&too_many).is_err());
            let export = dir.path().join("export.nxrtpackage");
            program::write(
                &product,
                &export,
                ModelFormat::Binary,
                WeightExport::External,
            )
            .unwrap();
            std::fs::rename(export, &moved).unwrap();
        }
        dir.close().unwrap();
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["bare_bert_gguf_loads_and_runs_engine_embed", "--nocapture"])
            .env(REOPEN, &moved)
            .current_dir(dest.path())
            .output()
            .unwrap();
        assert!(child.status.success(), "{child:?}");
        assert!(
            String::from_utf8_lossy(&child.stdout).contains(&format!("embedding={ids:?}/{vec:?}")),
            "{child:?}"
        );
    }
}

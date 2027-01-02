//! Actual GGUF frontend/task and canonical declared state, Native CPU only.
#[allow(dead_code)]
#[path = "../../nxrt-mobius/tests/support/quality.rs"]
mod quality;
#[allow(dead_code)]
mod fixture {
    include!("support/qwen4exp_fixture.rs");

    // Keep the recurrent first layer and turn the last indexed layer into
    // the draft block of an inline MTP checkpoint.
    pub fn with_draft() -> Vec<u8> {
        draft(None, false)
    }

    pub fn draft(buckets: Option<u32>, scorer: bool) -> Vec<u8> {
        let mut f = SyntheticQwen4Fixture::new().with_indexer_budget(4096, 2);
        let next = integer("nextn_predict_layers", 1);
        let field = f.facts.iter_mut().find(|fact| fact.0 == next.0).unwrap();
        *field = next;
        f.tensors.extend([
            tensor("blk.1.nextn.eh_proj.weight", &[4, 8]),
            tensor("blk.1.nextn.enorm.weight", &[4]),
            tensor("blk.1.nextn.hnorm.weight", &[2, 4]),
        ]);
        residual(&mut f.tensors, "blk.1.nextn.hc_head", 4, false);
        if let Some(count) = buckets {
            f.facts.push(integer("nextn.draft_bucket_count", count));
        }
        if scorer {
            // Use the same values under a distinct key for a directly
            // observable winner in every strided bucket.
            let mut w = f
                .tensors
                .iter()
                .find(|t| t.0 == "token_embd.weight")
                .unwrap()
                .clone();
            w.0 = "nextn.draft_scorer.weight".into();
            f.tensors.push(w);
        }
        f.single_file()
    }
}
use fixture::{SyntheticQwen4Fixture, TOKENS};
use nxrt_ir::DataType;
use nxrt_loader::{KeyedWeightFile, gguf_index};
use nxrt_metadata::{
    ComponentImplementation, DecoderAbi, LiteralValue, ScalarValue, SequenceInputKind,
    StateAliasing, StateUpdate, TensorDimension, TokenFacts,
};
use nxrt_mobius::metadata;
use nxrt_mobius::models::hybrid_causal::HybridExportExtras;
use nxrt_session::{InferenceSession, Tensor};
use onnx_gguf_importer as gguf;
use onnx_gguf_importer::BuildOptions;
use std::collections::{BTreeMap, BTreeSet};

fn options() -> BuildOptions {
    BuildOptions {
        sequence_source: SequenceInputKind::TokenIds,
        context_limit: None,
        max_layers: 8,
        max_tensors: 1024,
        max_nodes: 16384,
        max_inline_bytes: 1024 * 1024,
    }
}
fn seed(abi: &DecoderAbi) -> BTreeMap<String, Tensor> {
    abi.state_groups
        .iter()
        .flat_map(|g| g.ports.iter())
        .map(|p| {
            let init = p.initializer.as_ref().expect("actual task seed");
            let shape = init
                .contract
                .shape
                .iter()
                .map(|d| match d {
                    TensorDimension::Fixed(n) => usize::try_from(*n).unwrap(),
                    _ => panic!("initial state shape must be concrete"),
                })
                .collect::<Vec<_>>();
            let count = shape.iter().product();
            let value = match &init.value {
                LiteralValue::Scalar(v) => v,
                _ => panic!("task emits scalar-filled seeds"),
            };
            let tensor = match value {
                ScalarValue::Integer(v) => Tensor::from_i64(&shape, &vec![*v; count]).unwrap(),
                ScalarValue::Float(v) if p.contract.dtype == "float16" => {
                    assert_eq!(*v, 0.0);
                    Tensor::from_raw(DataType::Float16, shape, &vec![0; count * 2]).unwrap()
                }
                ScalarValue::Float(v) => Tensor::from_f32(&shape, &vec![*v as f32; count]).unwrap(),
                _ => panic!("unexpected task seed"),
            };
            (p.input.clone(), tensor)
        })
        .collect()
}
fn tensor_json(t: &Tensor) -> serde_json::Value {
    if t.dtype == DataType::Int64 {
        serde_json::json!({"dtype":"I64","shape":t.shape,"values":t.to_vec_i64()})
    } else if t.dtype == DataType::Float16 {
        let bits = t
            .as_bytes()
            .chunks_exact(2)
            .map(|word| u16::from_le_bytes([word[0], word[1]]))
            .collect::<Vec<_>>();
        serde_json::json!({"dtype":"F16","shape":t.shape,"values":bits})
    } else {
        serde_json::json!({"dtype":"F32","shape":t.shape,"values":t.to_vec_f32()})
    }
}
fn run(path: &std::path::Path, chunks: &[usize]) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    run_with_context(path, chunks, None)
}
fn run_with_context(
    path: &std::path::Path,
    chunks: &[usize],
    context_limit: Option<usize>,
) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    run_with_logits_indices(path, chunks, context_limit, None)
}

fn run_with_logits_indices(
    path: &std::path::Path,
    chunks: &[usize],
    context_limit: Option<usize>,
    logits_indices: Option<&[i64]>,
) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    run_with_cache_profile(path, chunks, context_limit, logits_indices, false)
}

fn run_with_cache_profile(
    path: &std::path::Path,
    chunks: &[usize],
    context_limit: Option<usize>,
    logits_indices: Option<&[i64]>,
    prefer_fixed_qsa: bool,
) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    run_with_qsa_profiles(
        path,
        chunks,
        context_limit,
        logits_indices,
        prefer_fixed_qsa,
        false,
        DataType::Float32,
    )
}

fn run_with_qsa_profiles(
    path: &std::path::Path,
    chunks: &[usize],
    context_limit: Option<usize>,
    logits_indices: Option<&[i64]>,
    prefer_fixed_qsa: bool,
    fixed_sparse_qsa: bool,
    cache_dtype: DataType,
) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    let source = admitted_source::open(path);
    let bytes = source.bytes();
    let admitted_group = nxrt_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        bytes.len(),
        || Ok(()),
    )
    .unwrap();
    let index = &admitted_group.index().index;
    let options = BuildOptions {
        context_limit: context_limit.map(|limit| std::num::NonZeroUsize::new(limit).unwrap()),
        ..options()
    };
    let limits = nxrt_mobius::builder::Limits {
        max_nodes: options.max_nodes,
        max_inline_bytes: options.max_inline_bytes,
    };
    let resolved = gguf::resolve(&admitted_group, options, None).unwrap();
    // The same four-token budget and two-token groups apply on both
    // sides of the profile switch, independent of the requested bucket.
    assert_eq!(resolved.fixed_attention_capacity_limit(), 5);
    let built = resolved
        .build_with_qsa_profiles(
            options.sequence_source,
            limits,
            logits_indices.map(|_| "logits_indices"),
            prefer_fixed_qsa,
            fixed_sparse_qsa,
        )
        .unwrap();
    quality::assert_clean(&built.graph);
    let built = runtime_cache::apply(built, cache_dtype);
    // This fixture's third group first completes at token six.
    let fixed_qsa = prefer_fixed_qsa && context_limit.is_some_and(|limit| limit <= 5);
    if let Some(limit) = context_limit {
        let attention = built
            .graph
            .nodes()
            .values()
            .find(|n| n.op_type == "Attention")
            .unwrap();
        if fixed_qsa {
            assert_eq!(
                attention.attr("is_causal").and_then(|a| a.as_int()),
                Some(1)
            );
            assert_eq!(attention.inputs()[3..6], [None; 3]);
            assert!(attention.inputs()[6].is_some());
            assert!(
                !built
                    .graph
                    .nodes()
                    .values()
                    .any(|n| n.op_type == "LessOrEqual")
            );
            assert_eq!(
                built
                    .graph
                    .nodes()
                    .values()
                    .filter(|n| n.op_type == "TensorScatter")
                    .count(),
                2
            );
        } else if fixed_sparse_qsa {
            assert_eq!(attention.inputs().len(), 4);
            assert!(attention.inputs()[3].is_some());
        } else {
            let expect_causal = limit <= 5;
            assert_eq!(
                attention.attr("is_causal").and_then(|a| a.as_int()),
                Some(i64::from(expect_causal))
            );
            assert_eq!(attention.inputs()[3].is_none(), expect_causal);
        }
    }
    let hidden_width = built.input_embedding.logical_shape[1];
    let output_vocab = built.output_vocab;
    assert!(hidden_width > 0 && output_vocab > 0);
    let compression = match index
        .metadata
        .get("qwen4exp.attention.compress_ratios")
        .unwrap()
    {
        nxrt_loader::GgufMetadataValue::Array(values) => values
            .iter()
            .map(|v| match v.unwrap() {
                nxrt_loader::GgufMetadataValue::Uint32(n) => n as usize,
                other => panic!(
                    "fixture compression array must retain its actual U32 wire type: {other:?}"
                ),
            })
            .find(|&n| n > 0)
            .unwrap(),
        other => panic!("fixture needs its actual per-layer compression array: {other:?}"),
    };
    let abi = built.decoder_abi();
    let facts = TokenFacts {
        eos_token_id: vec![2],
        ..TokenFacts::default()
    };
    let product = metadata::declare_decoder_metadata(
        abi.clone(),
        0,
        &built.graph_info().unwrap(),
        ComponentImplementation::Graph,
        built.metadata_facts(),
        &facts,
    )
    .unwrap();
    assert!(!product.pipeline.unwrap().workflow.state.is_empty());
    let mut current = seed(&abi);
    let lexical = abi
        .state_groups
        .iter()
        .flat_map(|g| g.ports.iter())
        .find(|p| p.input.ends_with("ple_tokens"))
        .unwrap();
    assert_eq!(
        current[&lexical.input].to_vec_i64(),
        vec![2, 2],
        "actual EOS seed must not become zeros"
    );
    assert_eq!(
        abi.state_groups
            .iter()
            .filter(|g| g.update == Some(StateUpdate::Append))
            .count(),
        usize::from(!fixed_qsa && !fixed_sparse_qsa)
    );
    assert_eq!(
        abi.state_groups.iter().any(|g| {
            g.ports.iter().any(|p| {
                p.input.ends_with("pooled")
                    && p.maximum_extent == Some(context_limit.unwrap_or(32).div_ceil(compression))
            })
        }),
        !fixed_qsa && !fixed_sparse_qsa
    );
    for (role, producer) in [
        (
            "pooled",
            if fixed_sparse_qsa {
                "ScatterElements"
            } else {
                "Where"
            },
        ),
        ("tail", "Squeeze"),
    ] {
        let group = abi
            .state_groups
            .iter()
            .find(|group| group.name.ends_with(&format!(".{role}")));
        if fixed_qsa {
            assert!(group.is_none(), "fixed-dense QSA has no {role} feedback");
            continue;
        }
        let group = group.expect("QSA declares a separate replacement group");
        assert_eq!(group.update, Some(StateUpdate::Replace));
        assert_eq!(group.aliasing, StateAliasing::Forbidden);
        let [port] = group.ports.as_slice() else {
            panic!("QSA {role} group needs exactly one feedback port");
        };
        assert_eq!(port.contract.dtype, "float32");
        let output = built
            .graph
            .outputs()
            .iter()
            .map(|&id| built.graph.value(id))
            .find(|value| value.name.as_deref() == Some(port.output.as_str()))
            .expect("feedback is a graph output");
        let node = built
            .graph
            .node(output.producer().expect("feedback has a producer"));
        assert_eq!(node.op_type, producer, "QSA {role} feedback producer");
        if role == "tail" {
            let selected = built.graph.value(node.inputs()[0].unwrap());
            let gather = built.graph.node(selected.producer().unwrap());
            assert_eq!(gather.op_type, "Gather", "tail must select a raw group");
        }
    }
    let pairs = abi
        .state_groups
        .iter()
        .flat_map(|g| g.ports.iter())
        .map(|p| (p.output.clone(), p.input.clone()))
        .collect::<BTreeMap<_, _>>();
    let state_ports = abi
        .state_groups
        .iter()
        .flat_map(|g| g.ports.iter())
        .collect::<Vec<_>>();
    assert_eq!(
        state_ports.len(),
        if fixed_qsa { 6 } else { 8 },
        "fixture state outputs match the selected cache profile"
    );
    assert_eq!(
        pairs.len(),
        state_ports.len(),
        "state output aliases must be unique"
    );
    assert_eq!(
        current.len(),
        state_ports.len(),
        "state input aliases must be unique"
    );
    let expected_names = pairs
        .keys()
        .cloned()
        .chain(["logits".into(), "last_hidden_state".into()])
        .collect::<BTreeSet<_>>();
    let output_names = built
        .graph
        .outputs()
        .iter()
        .map(|id| built.graph.value(*id).name.clone().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        output_names.len(),
        expected_names.len(),
        "all graph outputs appear exactly once"
    );
    assert_eq!(
        output_names.iter().cloned().collect::<BTreeSet<_>>(),
        expected_names
    );
    // Compare optimized chunked FP16 KV against the unfused full sequence.
    // Inspect the executed region, since the outer graph may only expose a partition.
    let fused_decode = cache_dtype == DataType::Float16 && chunks.len() > 1;
    let cpu = if fused_decode {
        std::sync::Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap())
    } else {
        nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap()
    };
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            built.graph,
            vec![KeyedWeightFile::gguf_source(source.clone())],
        )
        .execution_provider(cpu)
        .build()
        .unwrap();
    if fused_decode {
        let optimized = session
            .whole_native_graph()
            .unwrap_or_else(|| session.graph());
        let fused = optimized
            .nodes()
            .values()
            .filter(|node| {
                node.domain() == nxrt_ir::RUNTIME_DOMAIN
                    && node.op_type == nxrt_ir::storage_attention::OP
            })
            .count();
        assert_eq!(
            fused, 1,
            "lost FP16 KV fusion with fixed={prefer_fixed_qsa}, sparse={fixed_sparse_qsa}"
        );
    }
    let mut start = 0;
    let mut hidden = Vec::new();
    let mut logits = Vec::new();
    let mut steps = Vec::new();
    for &length in chunks {
        let ids = Tensor::from_i64(&[1, length], &TOKENS[start..start + length]).unwrap();
        let positions = Tensor::from_i64(
            &[1, length],
            &(start..start + length)
                .map(|p| p as i64)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut input = vec![("input_ids", &ids), ("position_ids", &positions)];
        let requested = logits_indices.map(|rows| Tensor::from_i64(&[rows.len()], rows).unwrap());
        if let Some(rows) = &requested {
            input.push(("logits_indices", rows));
        }
        input.extend(current.iter().map(|(name, value)| (name.as_str(), value)));
        let outputs = session.run(&input).unwrap();
        assert_eq!(
            outputs.len(),
            output_names.len(),
            "Native output count must match all declared ports before zip"
        );
        let mut observed = serde_json::Map::new();
        let mut updated_states = BTreeSet::new();
        for (name, value) in output_names.iter().zip(outputs) {
            let alias = if name == "last_hidden_state" {
                "hidden"
            } else if name == "logits" {
                "logits"
            } else if name.ends_with("gdn_conv") {
                "gconv"
            } else if name.ends_with("gdn_recurrent") {
                "grecurrent"
            } else if name.ends_with("ple_tokens") {
                "ple_tokens"
            } else if name.ends_with("ple_conv") {
                "ple_conv"
            } else if name.ends_with("key") {
                "key"
            } else if name.ends_with("value") {
                "value"
            } else if name.ends_with("pooled") {
                "pooled"
            } else if name.ends_with("tail") {
                "tail"
            } else {
                panic!("unmapped actual output {name}")
            };
            assert!(
                observed.insert(alias.into(), tensor_json(&value)).is_none(),
                "normalized observation alias {alias} repeats"
            );
            if name == "last_hidden_state" {
                assert_eq!(value.shape, &[1, length, hidden_width]);
                let values = value.to_vec_f32();
                assert_eq!(values.len(), length * hidden_width);
                hidden.extend(values);
            } else if name == "logits" {
                let rows = logits_indices.map_or(length, <[i64]>::len);
                assert_eq!(value.shape, &[1, rows, output_vocab]);
                let values = value.to_vec_f32();
                assert_eq!(values.len(), rows * output_vocab);
                logits.extend(values);
            }
            if let Some(input) = pairs.get(name) {
                let port = state_ports.iter().find(|p| p.output == *name).unwrap();
                let wanted = port
                    .contract
                    .shape
                    .iter()
                    .map(|d| match d {
                        TensorDimension::Fixed(n) => usize::try_from(*n).unwrap(),
                        TensorDimension::Symbol(n) if n == "past_tokens" => start + length,
                        TensorDimension::Symbol(n) if n == "pooled_groups" => {
                            (start + length).div_ceil(compression)
                        }
                        other => panic!("unexpected fixture state extent {other:?}"),
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    value.shape,
                    wanted.as_slice(),
                    "state port {name} full shape"
                );
                let numel = wanted.iter().product::<usize>();
                if port.contract.dtype == "int64" {
                    assert_eq!(value.dtype, DataType::Int64);
                    assert_eq!(value.to_vec_i64().len(), numel);
                } else if port.contract.dtype == "float16" {
                    assert_eq!(value.dtype, DataType::Float16);
                    assert_eq!(value.as_bytes().len(), numel * 2);
                    assert!(
                        value.as_bytes().chunks_exact(2).all(|pair| {
                            u16::from_le_bytes([pair[0], pair[1]]) & 0x7c00 != 0x7c00
                        })
                    );
                } else {
                    assert_eq!(port.contract.dtype, "float32");
                    assert_eq!(value.dtype, DataType::Float32);
                    let values = value.to_vec_f32();
                    assert_eq!(values.len(), numel);
                    assert!(
                        values.iter().all(|v| v.is_finite()),
                        "state port {name} must expose finite full data"
                    );
                }
                assert!(updated_states.insert(input.clone()));
                current.insert(input.clone(), value);
            }
        }
        assert_eq!(
            updated_states,
            current.keys().cloned().collect::<BTreeSet<_>>(),
            "every actual state must be updated once"
        );
        assert_eq!(observed.len(), state_ports.len() + 2);
        steps.push(
            serde_json::json!({"query_start":start,"query_length":length,"outputs":observed}),
        );
        start += length;
    }
    assert_eq!(start, chunks.iter().sum::<usize>());
    assert_eq!(hidden.len(), start * hidden_width);
    let total_rows = logits_indices.map_or(start, |rows| chunks.len() * rows.len());
    assert_eq!(logits.len(), total_rows * output_vocab);
    assert!(!hidden.is_empty() && !logits.is_empty());
    (hidden, logits, steps)
}
#[test]
fn qwen4exp_original_gguf_causal_task_native_canonical_seeds_and_multistep_outputs() {
    let fixture = SyntheticQwen4Fixture::new();
    let bytes = fixture.single_file();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.gguf");
    std::fs::write(&path, &bytes).unwrap();
    let (whole_hidden, whole_logits, whole) = run(&path, &[7]);
    let (chunk_hidden, chunk_logits, chunked) = run(&path, &[2, 1, 2, 2]);
    assert!(!whole_hidden.is_empty() && !whole_logits.is_empty());
    assert_eq!(whole_hidden.len(), chunk_hidden.len());
    assert_eq!(whole_logits.len(), chunk_logits.len());
    for (a, b) in whole_hidden
        .iter()
        .zip(&chunk_hidden)
        .chain(whole_logits.iter().zip(&chunk_logits))
    {
        assert!((a - b).abs() <= 2e-4 * (1. + b.abs()), "{a} != {b}");
    }
    check_independent_reference(&bytes, &whole, &chunked);
    // Whole/chunk is a causal consistency control, not independent math proof.
    // The separate NumPy oracle compares every full table for EACH schedule.
    if let Some(directory) = std::env::var_os("NXRT_QWEN4_TASK_ORACLE_EXPORT_DIR") {
        use std::io::Write;
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        let source = directory.join("synthetic-qwen4exp.gguf");
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&source)
            .unwrap()
            .write_all(&bytes)
            .unwrap();
        let document = serde_json::json!({"version":1,"synthetic":true,"source_gguf":source,"source_gguf_bytes":bytes.len(),"source_gguf_sha256":null,"tokens":[TOKENS],"whole":{"chunk_sizes":[7],"steps":whole},"chunked":{"chunk_sizes":[2,1,2,2],"steps":chunked}});
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join("raw-export.json"))
            .unwrap()
            .write_all(&serde_json::to_vec_pretty(&document).unwrap())
            .unwrap();
    }
}
#[test]
fn qwen4exp_causal_attention_switches_at_the_first_over_budget_group() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.gguf");
    std::fs::write(&path, SyntheticQwen4Fixture::new().single_file()).unwrap();
    // The fixture selects four tokens, grouped by two. At five tokens the
    // extra token is an unfinished tail. At six, the third group is ranked.
    let (short_hidden, short_logits, _) = run_with_context(&path, &[4, 1], Some(5));
    let (sparse_hidden, sparse_logits, _) = run_with_context(&path, &[4, 1], Some(6));
    assert_eq!(short_hidden.len(), sparse_hidden.len());
    assert_eq!(short_logits.len(), sparse_logits.len());
    for (short, sparse) in short_hidden
        .iter()
        .zip(&sparse_hidden)
        .chain(short_logits.iter().zip(&sparse_logits))
    {
        assert!(
            (short - sparse).abs() <= 2e-4 * (1. + sparse.abs()),
            "{short} != {sparse}"
        );
    }
    let (_, selected_logits, _) = run_with_context(&path, &[4, 1, 1], Some(6));
    let (_, reference_logits, _) = run_with_context(&path, &[4, 1, 1], None);
    assert_eq!(selected_logits, reference_logits);
    let (_, preferred_logits, _) = run_with_cache_profile(&path, &[4, 1, 1], Some(6), None, true);
    assert_eq!(preferred_logits, selected_logits);
}

fn run_draft(
    model: nxrt_mobius::models::decoder::BuiltModel,
    weights: KeyedWeightFile,
) -> Vec<f32> {
    let output_vocab = model.output_vocab;
    let abi = model.decoder_abi();
    let mut state = seed(&abi);
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(model.graph, vec![weights])
        .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let mut observed = Vec::new();
    for (start, end) in [(0, 3), (3, 4)] {
        let n = end - start;
        let ids = Tensor::from_i64(&[1, n], &TOKENS[start..end]).unwrap();
        let positions =
            Tensor::from_i64(&[1, n], &(start as i64..end as i64).collect::<Vec<_>>()).unwrap();
        let hidden = Tensor::from_f32(
            &[1, n, 8],
            &(8 * start..8 * end)
                .map(|x| x as f32 / 32.)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut inputs = vec![
            ("input_ids", &ids),
            ("position_ids", &positions),
            ("hidden_states", &hidden),
        ];
        inputs.extend(state.iter().map(|(name, t)| (name.as_str(), t)));
        let values = session.run(&inputs).unwrap();
        let outputs = session
            .outputs()
            .iter()
            .map(|p| p.name.clone())
            .zip(values)
            .collect::<BTreeMap<_, _>>();
        for name in ["logits", "mtp_hidden_state"] {
            observed.extend(outputs[name].to_vec_f32());
        }
        for port in abi.state_groups.iter().flat_map(|g| &g.ports) {
            state.insert(port.input.clone(), outputs[&port.output].clone());
        }
    }
    assert_eq!(observed.len(), 4 * (output_vocab + 8));
    observed
}

#[test]
fn contiguous_fixed_graphs_fit_without_an_inline_slot_array() {
    let dir = tempfile::tempdir().unwrap();
    let limits = nxrt_mobius::builder::Limits {
        max_nodes: options().max_nodes,
        max_inline_bytes: 16 * 1024,
    };
    for draft in [false, true] {
        let path = dir
            .path()
            .join(if draft { "draft.gguf" } else { "trunk.gguf" });
        let data = if draft {
            fixture::with_draft()
        } else {
            SyntheticQwen4Fixture::new()
                .with_indexer_budget(4096, 2)
                .single_file()
        };
        std::fs::write(&path, data).unwrap();
        let source = admitted_source::open(&path);
        let group = nxrt_loader::AdmittedGgufGroup::from_sources(
            std::slice::from_ref(&source),
            1,
            source.bytes().len(),
            || Ok(()),
        )
        .unwrap();
        let build = |capacity| {
            let options = BuildOptions {
                max_inline_bytes: limits.max_inline_bytes,
                context_limit: std::num::NonZeroUsize::new(capacity),
                ..options()
            };
            if draft {
                gguf::build_qwen4_mtp_sidecar(&group, options, None, true, false).unwrap()
            } else {
                let resolved = gguf::resolve(&group, options, None).unwrap();
                assert!(resolved.supports_valid_tokens_for_qsa(true, false));
                resolved.build_fixed_attention(limits, None).unwrap()
            }
        };
        let short = build(16);
        let long = build(4096);
        assert_eq!(long.max_sequence_length, 4096);
        assert_eq!(short.graph.num_nodes(), long.graph.num_nodes());
        for graph in [&short.graph, &long.graph] {
            quality::assert_clean(graph);
            let nodes = graph.nodes();
            let read = nodes.values().find(|n| n.op_type == "Attention").unwrap();
            assert_eq!(read.inputs()[3..6], [None; 3]);
            assert!(read.inputs()[6].is_some());
            assert_eq!(
                nodes
                    .values()
                    .filter(|n| n.op_type == "TensorScatter")
                    .count(),
                2
            );
            assert!(!nodes.values().any(|n| n.op_type == "LessOrEqual"));
        }
        // Compare a chunk and a continuation with a growing-cache draft.
        if draft {
            let execute = |model| run_draft(model, KeyedWeightFile::gguf_source(source.clone()));
            let reference = execute(
                gguf::build_qwen4_mtp_sidecar(&group, options(), None, false, false).unwrap(),
            );
            for model in [short, long] {
                let actual = execute(model);
                assert_eq!(actual.len(), reference.len());
                for (a, b) in actual.iter().zip(&reference) {
                    assert!((a - b).abs() <= 2e-4 * (1. + b.abs()), "{a} != {b}");
                }
            }
        }
    }
}

#[test]
fn qwen4exp_fixed_qsa_matches_growing_cache_across_prefill_and_decode() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.gguf");
    std::fs::write(&path, SyntheticQwen4Fixture::new().single_file()).unwrap();
    let (reference_hidden, reference_logits, _) = run_with_context(&path, &[3, 1, 1], Some(5));
    for schedule in [&[5][..], &[3, 1, 1][..]] {
        let (hidden, logits, _) = run_with_cache_profile(&path, schedule, Some(5), None, true);
        assert_eq!(hidden.len(), reference_hidden.len());
        assert_eq!(logits.len(), reference_logits.len());
        for (actual, reference) in hidden
            .iter()
            .zip(&reference_hidden)
            .chain(logits.iter().zip(&reference_logits))
        {
            assert!(
                (actual - reference).abs() <= 2e-4 * (1. + reference.abs()),
                "{actual} != {reference}"
            );
        }
    }
}

#[test]
fn hybrid_taps_preserve_logits_and_use_declared_stream_features() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.gguf");
    std::fs::write(&path, SyntheticQwen4Fixture::new().single_file()).unwrap();
    let source = admitted_source::open(&path);
    let group = nxrt_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let options = BuildOptions {
        context_limit: std::num::NonZeroUsize::new(5),
        ..options()
    };
    let resolved = gguf::resolve(&group, options, None).unwrap();
    let build = |hidden_tap_source, hidden_tap_layers: &[usize]| {
        let built = resolved
            .build_with_hybrid_extras(
                options.sequence_source,
                nxrt_mobius::builder::Limits {
                    max_nodes: options.max_nodes,
                    max_inline_bytes: options.max_inline_bytes,
                },
                None,
                None,
                true,
                false,
                HybridExportExtras {
                    hidden_tap_source,
                    hidden_tap_layers,
                    ..HybridExportExtras::default()
                },
            )
            .unwrap();
        quality::assert_clean(&built.graph);
        let abi = built.decoder_abi();
        let session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap();
        (session, abi)
    };
    use gguf::speculative::HiddenTapSource::{AttentionInput, LayerInput};
    let run = |source, layers: &[usize]| {
        let (mut session, abi) = build(source, layers);
        let state = seed(&abi);
        let ids = Tensor::from_i64(&[1, 1], &TOKENS[..1]).unwrap();
        let positions = Tensor::from_i64(&[1, 1], &[0]).unwrap();
        let mut inputs = vec![("input_ids", &ids), ("position_ids", &positions)];
        inputs.extend(state.iter().map(|(name, value)| (name.as_str(), value)));
        let outputs = session.run(&inputs).unwrap();
        let read = |name| {
            outputs[session
                .outputs()
                .iter()
                .position(|v| v.name == name)
                .unwrap()]
            .to_vec_f32()
        };
        (read("logits"), read("hidden_tap_features"))
    };
    let (original, mean) = run(LayerInput, &[0]);
    let (actual, mixed) = run(AttentionInput, &[1, 0]);
    let (_, first) = run(AttentionInput, &[0]);
    assert_eq!(original, actual);
    assert_eq!(mixed.len(), 8);
    assert!(mixed.iter().all(|v| v.is_finite()));
    assert_eq!(first, &mixed[4..]);
    // Independent fixtures/qwen4/reference.py Model.run([[0]], [1]).
    // The two identical embedding streams precede PLE. The attention
    // mixtures are diagnostics blk.{1,0}.hc_attn.mixed in requested order.
    let expected = [
        -0.19101124,
        0.,
        0.19101124,
        -0.03370786,
        -0.8101025,
        0.04847626,
        0.72231793,
        -0.09776452,
        -1.0012534,
        0.00032622367,
        0.88039553,
        -0.10102566,
    ];
    assert_eq!(mean.len(), 4);
    for (observed, reference) in mean.into_iter().chain(mixed).zip(expected) {
        assert!(
            (observed - reference).abs() < 2e-5,
            "{observed} vs {reference}"
        );
    }
}

#[test]
fn qwen4exp_padded_prefix_preserves_gated_delta_and_ple_feedback_and_verify_traces() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.gguf");
    std::fs::write(&path, SyntheticQwen4Fixture::new().single_file()).unwrap();
    let source = admitted_source::open(&path);
    let group = nxrt_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let options = BuildOptions {
        context_limit: std::num::NonZeroUsize::new(5),
        ..options()
    };
    let resolved = gguf::resolve(&group, options, None).unwrap();
    let build = |valid_tokens_input| {
        let built = resolved
            .build_with_hybrid_extras(
                options.sequence_source,
                nxrt_mobius::builder::Limits {
                    max_nodes: options.max_nodes,
                    max_inline_bytes: options.max_inline_bytes,
                },
                None,
                valid_tokens_input,
                true,
                false,
                HybridExportExtras {
                    export_verify_trajectories: true,
                    ..HybridExportExtras::default()
                },
            )
            .unwrap();
        quality::assert_clean(&built.graph);
        let abi = built.decoder_abi();
        let session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap();
        (session, abi)
    };
    let (mut reference, abi) = build(None);
    let (mut masked, _) = build(Some("valid_tokens"));
    let call = |session: &mut InferenceSession,
                state: &BTreeMap<String, Tensor>,
                start: usize,
                end: usize,
                valid: Option<i64>| {
        let len = end - start;
        let mut tokens = TOKENS[start..end].to_vec();
        if let Some(real) = valid {
            // Deliberately choose padding different from the next real tokens.
            tokens[real as usize..].fill(6);
        }
        let ids = Tensor::from_i64(&[1, len], &tokens).unwrap();
        let positions =
            Tensor::from_i64(&[1, len], &(start as i64..end as i64).collect::<Vec<_>>()).unwrap();
        let valid = valid.map(|n| Tensor::from_i64(&[1], &[n]).unwrap());
        let mut inputs = vec![("input_ids", &ids), ("position_ids", &positions)];
        inputs.extend(state.iter().map(|(name, value)| (name.as_str(), value)));
        if let Some(valid) = &valid {
            inputs.push(("valid_tokens", valid));
        }
        let outputs = session.run(&inputs).unwrap();
        assert_eq!(outputs.len(), session.outputs().len());
        session
            .outputs()
            .iter()
            .map(|p| p.name.clone())
            .zip(outputs)
            .collect::<BTreeMap<_, _>>()
    };
    let warm = call(&mut reference, &seed(&abi), 0, 1, None);
    let carried = abi
        .state_groups
        .iter()
        .flat_map(|group| &group.ports)
        .map(|port| (port.input.clone(), warm[&port.output].clone()))
        .collect();
    const ACCEPTED: usize = 2;
    const BUCKET: usize = 4;
    let short = call(&mut reference, &carried, 1, 1 + ACCEPTED, None);
    let padded = call(&mut masked, &carried, 1, 1 + BUCKET, Some(ACCEPTED as i64));
    // Different chunk lengths can select different CPU arithmetic paths.
    let assert_close = |name: &str, actual: &[f32], expected: &[f32]| {
        assert_eq!(actual.len(), expected.len(), "{name}");
        for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                actual.is_finite()
                    && expected.is_finite()
                    && (actual - expected).abs() <= 1e-7 + 1e-6 * expected.abs(),
                "{name}[{i}]: {actual} != {expected}"
            );
        }
    };
    // The next real write starts at the accepted cursor. It must overwrite
    // the first padded key and leave the second one invisible.
    let resume = |outputs: &BTreeMap<String, Tensor>| {
        abi.state_groups
            .iter()
            .flat_map(|g| &g.ports)
            .map(|p| (p.input.clone(), outputs[&p.output].clone()))
            .collect()
    };
    let cursor = 1 + ACCEPTED;
    let next = call(&mut reference, &resume(&short), cursor, cursor + 1, None);
    let resumed = call(&mut masked, &resume(&padded), cursor, cursor + 1, Some(1));
    for name in ["logits", "last_hidden_state"] {
        assert_close(name, &resumed[name].to_vec_f32(), &next[name].to_vec_f32());
    }
    let history = "present_state.0.gdn_conv";
    let matrix = "present_state.0.gdn_recurrent";
    assert_eq!(short[history].shape, [1, 16, 1]);
    assert_eq!(short[matrix].shape, [1, 4, 2, 2]);
    for name in [history, matrix] {
        assert_eq!(padded[name].shape, short[name].shape, "{name}");
        assert_close(name, &padded[name].to_vec_f32(), &short[name].to_vec_f32());
    }
    let trajectory = "verify_gdn_trajectory.0";
    let raw = "verify_gdn_conv_in.0";
    let ple_raw = "verify_ple_conv_in.0";
    assert_eq!(short[trajectory].shape, [1, ACCEPTED, 4, 2, 2]);
    assert_eq!(short[raw].shape, [1, ACCEPTED, 16]);
    assert_eq!(short[ple_raw].shape, [1, ACCEPTED, 8]);
    for name in ["logits", "last_hidden_state", trajectory, raw, ple_raw] {
        let mut shape = short[name].shape.clone();
        assert_eq!(shape[1], ACCEPTED, "{name}");
        shape[1] = BUCKET;
        assert_eq!(padded[name].shape, shape, "{name}");
        let expected = short[name].to_vec_f32();
        let actual = padded[name].to_vec_f32();
        assert!(!expected.is_empty(), "{name}");
        assert_close(name, &actual[..expected.len()], &expected);
    }
    let final_matrix = padded[matrix].to_vec_f32();
    let trace = padded[trajectory].to_vec_f32();
    let rows = trace.chunks_exact(final_matrix.len()).collect::<Vec<_>>();
    assert_eq!(rows.len(), BUCKET);
    assert_ne!(
        rows[0], final_matrix,
        "the second accepted step must advance"
    );
    assert_eq!(rows[ACCEPTED - 1], final_matrix);
    for row in &rows[ACCEPTED..] {
        assert_eq!(
            *row, final_matrix,
            "unaccepted steps must leave the matrix unchanged"
        );
    }
    // The fixture retains one raw sample per channel. The last evaluated row
    // differs from the last accepted row, so retaining the full tail cannot pass.
    let history = padded[history].to_vec_f32();
    let raw = padded[raw].to_vec_f32();
    let channels = history.len();
    assert_eq!(history, raw[(ACCEPTED - 1) * channels..ACCEPTED * channels]);
    assert_ne!(history, raw[(BUCKET - 1) * channels..]);

    let tokens = "present_state.0.ple_tokens";
    assert_eq!(short[tokens].shape, [1, 2]);
    assert_eq!(padded[tokens].shape, short[tokens].shape);
    assert_eq!(short[tokens].to_vec_i64(), TOKENS[1..1 + ACCEPTED]);
    assert_eq!(padded[tokens].to_vec_i64(), TOKENS[1..1 + ACCEPTED]);
    assert_ne!(padded[tokens].to_vec_i64(), TOKENS[BUCKET - 1..1 + BUCKET]);

    let conv = "present_state.0.ple_conv";
    let channels = padded[ple_raw].shape[2];
    assert_eq!(padded[conv].shape, [1, channels, 3]);
    assert_eq!(padded[conv].shape, short[conv].shape);
    let past_conv = carried["past_state.0.ple_conv"].to_vec_f32();
    let padded_raw = padded[ple_raw].to_vec_f32();
    let padded_conv = padded[conv].to_vec_f32();
    assert_close(conv, &padded_conv, &short[conv].to_vec_f32());
    for c in 0..channels {
        let history = &padded_conv[3 * c..3 * c + 3];
        assert_eq!(
            history,
            [
                past_conv[3 * c + 2],
                padded_raw[c],
                padded_raw[channels + c],
            ]
        );
    }
    assert!(
        (0..channels).any(|c| padded_conv[3 * c + 2] != padded_raw[(BUCKET - 1) * channels + c])
    );
}

#[test]
fn qwen4exp_fixed_sparse_qsa_matches_growing_cache_past_budget() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.gguf");
    std::fs::write(&path, SyntheticQwen4Fixture::new().single_file()).unwrap();
    let (reference_hidden, reference_logits, _) = run_with_context(&path, &[4, 1, 1, 1], Some(7));
    for schedule in [&[7][..], &[4, 1, 1, 1][..]] {
        let (hidden, logits, _) = run_with_qsa_profiles(
            &path,
            schedule,
            Some(7),
            None,
            true,
            true,
            DataType::Float32,
        );
        assert_eq!(hidden.len(), reference_hidden.len());
        assert_eq!(logits.len(), reference_logits.len());
        for (actual, reference) in hidden
            .iter()
            .zip(&reference_hidden)
            .chain(logits.iter().zip(&reference_logits))
        {
            assert!((actual - reference).abs() <= 2e-4 * (1. + reference.abs()));
        }
    }
}

#[test]
fn qwen4exp_f16_kv_keeps_prefill_and_decode_consistent() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.gguf");
    std::fs::write(&path, SyntheticQwen4Fixture::new().single_file()).unwrap();
    for (limit, chunks, fixed, sparse) in [
        (5, &[3, 1, 1][..], true, false),
        (7, &[4, 1, 1, 1][..], true, true),
        (7, &[4, 1, 1, 1][..], false, false),
    ] {
        let (_, whole, whole_steps) = run_with_qsa_profiles(
            &path,
            &[limit],
            Some(limit),
            None,
            fixed,
            sparse,
            DataType::Float16,
        );
        let (_, chunked, steps) = run_with_qsa_profiles(
            &path,
            chunks,
            Some(limit),
            None,
            fixed,
            sparse,
            DataType::Float16,
        );
        assert_eq!(whole.len(), chunked.len());
        for (a, b) in whole.iter().zip(chunked) {
            assert!((a - b).abs() <= 2e-4 * (1. + a.abs()));
        }
        let caches = if sparse {
            &["key", "value", "pooled"][..]
        } else {
            &["key", "value"][..]
        };
        for &name in caches {
            let whole = &whole_steps[0]["outputs"][name];
            assert_eq!(whole["dtype"], if name == "pooled" { "F32" } else { "F16" });
            assert_eq!(
                whole["shape"],
                steps.last().unwrap()["outputs"][name]["shape"]
            );
        }
        if sparse {
            assert_eq!(whole_steps[0]["outputs"]["tail"]["dtype"], "F32");
            let pool = &steps.last().unwrap()["outputs"]["pooled"]["values"];
            assert!(
                pool.as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_f64().unwrap() != 0.0)
            );
        }
    }
}

#[test]
fn qwen4exp_logits_indices_select_before_projection_without_trimming_hidden() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.gguf");
    std::fs::write(&path, SyntheticQwen4Fixture::new().single_file()).unwrap();
    let (hidden, full, _) = run_with_context(&path, &[5], Some(5));
    let (selected_hidden, last, _) = run_with_logits_indices(&path, &[5], Some(5), Some(&[-1]));
    assert_eq!(selected_hidden, hidden);
    assert_eq!(last.len() * 5, full.len());
    let expected = &full[full.len() - last.len()..];
    for (actual, reference) in last.iter().zip(expected) {
        assert!((actual - reference).abs() <= 2e-4 * (1. + reference.abs()));
    }
    let (_, all, _) = run_with_logits_indices(&path, &[5], Some(5), Some(&[0, 1, 2, 3, 4]));
    assert_eq!(all, full);
}

#[test]
fn qwen4exp_task_refuses_unbound_media_then_healthy_build() {
    let bytes = SyntheticQwen4Fixture::new().single_file();
    let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
    let mut options = options();
    options.sequence_source = SequenceInputKind::InputsEmbeds;
    let error = gguf::inspect_headers(&index, options, None).err().unwrap();
    assert!(error.to_string().contains("lexical IDs"), "{error}");
    options.sequence_source = SequenceInputKind::TokenIds;
    assert!(gguf::inspect_headers(&index, options, None).is_ok());
}

fn check_independent_reference(
    bytes: &[u8],
    whole: &[serde_json::Value],
    chunked: &[serde_json::Value],
) {
    assert_eq!(
        bytes,
        include_bytes!("fixtures/qwen4/synthetic-qwen4exp.gguf"),
        "the independent reference must use these exact original GGUF bytes"
    );
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/qwen4/expected.json")).unwrap();
    for (schedule, actual) in [("whole", whole), ("chunked", chunked)] {
        let expected = reference[schedule].as_array().unwrap();
        assert_eq!(actual.len(), expected.len(), "{schedule} step count");
        for (step, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(actual["query_start"], expected["query_start"]);
            assert_eq!(actual["query_length"], expected["query_length"]);
            let actual = actual["outputs"].as_object().unwrap();
            let expected = expected["outputs"].as_object().unwrap();
            assert_eq!(
                actual.keys().collect::<BTreeSet<_>>(),
                expected.keys().collect::<BTreeSet<_>>(),
                "{schedule}/{step} complete output inventory"
            );
            for (name, expected) in expected {
                let actual = &actual[name];
                assert_eq!(
                    actual["dtype"], expected["dtype"],
                    "{schedule}/{step}/{name} dtype"
                );
                assert_eq!(
                    actual["shape"], expected["shape"],
                    "{schedule}/{step}/{name} shape"
                );
                let a = actual["values"].as_array().unwrap();
                let b = expected["values"].as_array().unwrap();
                assert_eq!(
                    a.len(),
                    b.len(),
                    "{schedule}/{step}/{name} complete array length"
                );
                if expected["dtype"] == "I64" {
                    assert_eq!(a, b, "{schedule}/{step}/{name} exact integer history");
                } else {
                    assert_eq!(expected["dtype"], "F32");
                    for (index, (a, b)) in a.iter().zip(b).enumerate() {
                        let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
                        assert!(
                            a.is_finite()
                                && b.is_finite()
                                && (a - b).abs() <= 2e-4 * (1. + b.abs()),
                            "{schedule}/{step}/{name}[{index}] actual {a}, independent NumPy {b}"
                        );
                    }
                }
            }
        }
    }
}

mod admitted_source {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/admitted_gguf_source.rs"
    ));
}

#[path = "../../nxrt-mobius/tests/support/runtime_cache.rs"]
mod runtime_cache;

#[test]
fn qwen4_indexer_fuses_rank_lookup_before_shape_folding() {
    use nxrt_ir::graph_rewrite::OptimizationPass;
    use nxrt_mobius::{
        builder::{GraphBuilder, Limits, Module},
        nn::rank_to_physical::{RankToPhysical, RankToPhysicalInputs},
    };
    use nxrt_optimizer::rank_histogram::{OP, RankHistogramLookup};

    let mut builder = GraphBuilder::new(Limits {
        max_nodes: 64,
        max_inline_bytes: 4096,
    });
    let batch = builder.symbol("batch").unwrap();
    let selected_ranks = builder
        .input("ranks", DataType::Int64, vec![batch, 3.into(), 4.into()])
        .unwrap();
    let boundary_counts = builder
        .input("counts", DataType::Int64, vec![batch, 8.into()])
        .unwrap();
    let result = RankToPhysical
        .forward(
            &mut builder.ops(),
            RankToPhysicalInputs {
                selected_ranks,
                boundary_counts,
            },
        )
        .unwrap();
    builder.output("physical", &result).unwrap();
    let mut graph = builder.finish().unwrap();
    // Specialize batch before the EP folds Shape nodes.
    for mut value in graph.values_mut() {
        value.map_shape_dims(|dim| if dim == batch { 2.into() } else { dim });
    }
    let span = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "Shape" && n.attr("end").is_some())
        .unwrap()
        .id();
    let fuses = |mut graph: nxrt_ir::Graph| {
        let ctx = Default::default();
        RankHistogramLookup.run(&mut graph, &ctx).unwrap();
        nxrt_optimizer::DeadNodeElimination
            .run(&mut graph, &ctx)
            .unwrap();
        graph.validate().unwrap();
        graph
            .nodes()
            .values()
            .any(|node| node.domain() == nxrt_ir::RUNTIME_DOMAIN && node.op_type == OP)
    };
    assert!(fuses(graph.clone()));
    // Explicit start=0 is equivalent. A different extent must not qualify.
    graph
        .node_mut(span)
        .attributes_mut()
        .insert("start".into(), nxrt_ir::Attribute::Int(0));
    assert!(fuses(graph.clone()));
    graph
        .node_mut(span)
        .attributes_mut()
        .insert("start".into(), nxrt_ir::Attribute::Int(1));
    graph
        .node_mut(span)
        .attributes_mut()
        .insert("end".into(), nxrt_ir::Attribute::Int(2));
    assert!(!fuses(graph));
}

#[test]
fn draft_buckets_preserve_selected_logits_and_chained_hidden_state() {
    let dir = tempfile::tempdir().unwrap();
    let build = |count: Option<u32>, scorer| {
        let path = dir.path().join(format!("draft-{count:?}-{scorer}.gguf"));
        std::fs::write(&path, fixture::draft(count, scorer)).unwrap();
        let source = admitted_source::open(&path);
        let group = nxrt_loader::AdmittedGgufGroup::from_sources(
            std::slice::from_ref(&source),
            1,
            source.bytes().len(),
            || Ok(()),
        )
        .unwrap();
        gguf::build_qwen4_mtp_sidecar(&group, options(), None, true, false).map(|model| {
            quality::assert_clean(&model.graph);
            run_draft(model, KeyedWeightFile::gguf_source(source.clone()))
        })
    };
    let full = build(None, false).unwrap();
    for count in [1, 3, 7] {
        let actual = build(Some(count), true).unwrap();
        let mut start = 0;
        for rows in [3, 1] {
            let end = start + rows * 7;
            for (scores, masked) in full[start..end]
                .chunks_exact(7)
                .zip(actual[start..end].chunks_exact(7))
            {
                for bucket in 0..count as usize {
                    let members = (bucket..7).step_by(count as usize);
                    let best = members
                        .clone()
                        .reduce(|a, b| if scores[b] > scores[a] { b } else { a })
                        .unwrap();
                    for i in members {
                        if i == best {
                            assert!((scores[i] - masked[i]).abs() < 1e-5);
                        } else {
                            assert_eq!(masked[i], f32::MIN);
                        }
                    }
                }
            }
            start = end + rows * 8;
            assert_eq!(&actual[end..start], &full[end..start]);
        }
    }
    for (count, scorer) in [
        (Some(0), true),
        (Some(8), true),
        (Some(3), false),
        (None, true),
    ] {
        assert!(build(count, scorer).is_err());
    }
}

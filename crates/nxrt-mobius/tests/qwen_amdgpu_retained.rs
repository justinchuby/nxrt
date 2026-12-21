//! Qualification of the unedited original Qwen graph through the strict Device Session.
#![cfg(target_os = "linux")]

use std::{collections::HashMap, num::NonZeroUsize, path::PathBuf, sync::Arc};

use nxrt_ep_api::abi::{
    PLUGIN_FUSED_OP, PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry,
    PluginOutputDisposition, PluginSessionOptions, StrictDevicePluginSpec,
};
use nxrt_ir::{DataType, DeviceType, Dim, Graph, SymbolId};
use nxrt_loader::{AdmittedGgufGroup, KeyedWeightFile, WeightStore, bind_graph_keyed_weights};
use nxrt_metadata::{DecoderAbi, SequenceInputKind};
use nxrt_mobius::{
    builder::Limits,
    gguf::{self, BuildOptions},
};
use nxrt_session::{
    DevicePreference, InferenceSession, PluginExecutionProvider, Tensor,
    plugin_interop::amdgpu::discover_amdgpu_plugin_library,
};

#[path = "support/admitted_gguf_source.rs"]
mod source;

const CONTEXT: usize = 2048;
const WIDTH: usize = 896;
const VOCAB: usize = 151936;
const QWEN_SHA256: &str = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db";
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn original_graph() -> Result<(Graph, Arc<WeightStore>, DecoderAbi)> {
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
    let model = gguf::resolve(&group, options, None)?.build_with_attention_mask_and_hybrid_extras(
        options.sequence_source,
        Limits {
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        },
        Some("logits_indices"),
        Some("attention_mask"),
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
                dtype: DataType::Float16,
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

fn symbol(shape: &[Dim], axis: usize) -> SymbolId {
    let Dim::Symbolic(id) = shape[axis] else {
        panic!("expected dynamic port axis {axis} in {shape:?}");
    };
    id
}

fn role_extents(
    roles: [&[SymbolId]; 3],
    [query, past, total]: [usize; 3],
) -> Result<HashMap<SymbolId, usize>> {
    let mut bindings = HashMap::new();
    for (role, (symbols, extent)) in roles.into_iter().zip([query, past, total]).enumerate() {
        for &symbol in symbols {
            if bindings
                .insert(symbol, (role, extent))
                .is_some_and(|(previous, _)| previous != role)
            {
                return Err(format!("Qwen boundary symbol {symbol:?} appears in two of query, past or total; use distinct logical extent roles").into());
            }
        }
    }
    Ok(bindings
        .into_iter()
        .map(|(symbol, (_, extent))| (symbol, extent))
        .collect())
}

#[test]
fn qwen_mask_and_present_symbols_share_extent_not_identity() -> Result<()> {
    let [query, past, mask, present, other_present] =
        [1, 2, 4, 0x8000_0000, 0x8000_0001].map(SymbolId);
    for (s, p) in [(16, 0), (1, 16), (3, 17)] {
        let expected = p + s;
        let bindings = role_extents(
            [
                &[query, query],
                &[past],
                &[mask, present, other_present, present],
            ],
            [s, p, expected],
        )?;
        assert_eq!(
            bindings,
            HashMap::from([
                (query, s),
                (past, p),
                (mask, expected),
                (present, expected),
                (other_present, expected)
            ])
        );
    }
    assert!(role_extents([&[query], &[past], &[query, present]], [1, 0, 1]).is_err());
    Ok(())
}

fn fp32(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|word| f32::from_ne_bytes(word.try_into().unwrap()))
}

fn compare_fp32(name: &str, got: &[u8], cpu: &Tensor, abs: f32, rel: f32) -> f32 {
    assert_eq!(got.len(), cpu.as_bytes().len(), "{name} bytes");
    let mut max: f32 = 0.0;
    for (lane, (x, y)) in fp32(got).zip(cpu.to_vec_f32()).enumerate() {
        let error = (x - y).abs();
        assert!(
            x.is_finite() && y.is_finite() && error <= abs + rel * y.abs(),
            "{name} lane {lane}: GPU {x} CPU {y}, abs error {error}, tolerance {abs}+{rel}*abs(CPU)"
        );
        max = max.max(error);
    }
    max
}

fn continued_kv(name: &str, got: &[u8], previous: &[u8], past: usize, total: usize) {
    let head_bytes = 64 * 2;
    assert_eq!(
        got.len(),
        2 * total * head_bytes,
        "{name} logical successor bytes"
    );
    assert_eq!(
        previous.len(),
        2 * past * head_bytes,
        "{name} committed bytes"
    );
    for head in 0..2 {
        let old = head * past * head_bytes;
        let new = head * total * head_bytes;
        assert_eq!(
            &got[new..new + past * head_bytes],
            &previous[old..old + past * head_bytes],
            "{name} changed previously committed FP16 bytes in head {head}"
        );
    }
    assert!(
        got.chunks_exact(2)
            .all(
                |word| half::f16::from_bits(u16::from_ne_bytes(word.try_into().unwrap()))
                    .is_finite()
            ),
        "{name} returned a nonfinite FP16 cache"
    );
}

#[test]
#[ignore = "requires pinned QWEN_AMD_GGUF; no GPU or plugin required"]
fn original_qwen_has_the_unedited_masked_indexed_session_boundary() -> Result<()> {
    let (graph, _, abi) = original_graph()?;
    let named = |ports: &[nxrt_ir::ValueId], name: &str| {
        *ports
            .iter()
            .find(|&&id| graph.value(id).name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("missing original Qwen port {name}"))
    };
    for name in [
        &abi.token_input,
        &abi.position_ids_input,
        &abi.logits_indices_input,
        &abi.attention_mask_input,
    ] {
        named(graph.inputs(), name.as_deref().unwrap());
    }
    for name in [abi.logits_output, abi.hidden_output] {
        named(graph.outputs(), &name.unwrap());
    }
    assert_eq!(abi.kv_inputs.as_ref().unwrap().len(), 48);
    assert_eq!(abi.kv_outputs.as_ref().unwrap().len(), 48);
    let batch = graph
        .value(named(graph.inputs(), abi.token_input.as_deref().unwrap()))
        .shape()[0];
    for (ports, names) in [
        (graph.inputs(), abi.kv_inputs.as_ref().unwrap()),
        (graph.outputs(), abi.kv_outputs.as_ref().unwrap()),
    ] {
        for name in names {
            let value = graph.value(named(ports, name));
            let shape = value.shape();
            assert_eq!(
                shape,
                &[batch, 2.into(), symbol(shape, 2).into(), 64.into()],
                "{name}"
            );
            assert_eq!(value.dtype(), DataType::Float16, "{name}");
        }
    }
    let raw = named(graph.inputs(), abi.attention_mask_input.as_deref().unwrap());
    let consumer = |id| {
        let uses = graph.uses(id);
        assert_eq!(uses.len(), 1);
        graph.node(uses[0].0)
    };
    let cast = consumer(raw);
    assert_eq!(cast.op_type, "Cast");
    let view = consumer(cast.outputs()[0].unwrap());
    assert_eq!(view.op_type, "Unsqueeze");
    let mask = view.outputs()[0].unwrap();
    assert!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Attention")
            .all(|n| n.inputs()[3] == Some(mask))
    );
    Ok(())
}

#[test]
#[ignore = "requires pinned QWEN_AMD_GGUF, gfx942, HIPRTC and matching strict AMD plugin"]
fn original_qwen_q4_k_m_runs_through_strict_amdgpu_retained_session() -> Result<()> {
    run_original_qwen(false)
}

#[test]
#[ignore = "requires pinned QWEN_AMD_GGUF, gfx942, HIPRTC and matching strict AMD plugin"]
fn original_qwen_q4_k_m_turn_rolls_back_retained_amdgpu_cache() -> Result<()> {
    run_original_qwen(true)
}

fn run_original_qwen(transactional: bool) -> Result<()> {
    let (graph, weights, abi) = original_graph()?;
    println!(
        "original Qwen graph: 635 nodes, 52 inputs, 50 outputs, 24 Attention and SwiGLU layers"
    );
    let build = || {
        InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .dimension_override(abi.token_input.as_deref().unwrap(), 0, 1)
            .dimension_override(abi.logits_indices_input.as_deref().unwrap(), 0, 1)
    };
    // SAFETY: this test explicitly loads its stage-matched first-party AMD
    // plugin via the Native symbolic Device ownership boundary.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            discover_amdgpu_plugin_library()?,
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            PluginSessionOptions::new([(
                "nxrt.pre_factory.amdgpu.masked_flash_graph".into(),
                "aggregate".into(),
            )])?,
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )?
    };
    let provider = Arc::new(PluginExecutionProvider::new(
        spec,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    let gpu = build()
        .execution_provider(provider.clone())
        .build()
        .map_err(|error| format!("original Qwen strict Device claim/Compile: {error:#}"))?;
    assert!(gpu.execution_provider_fallback_report().is_none());
    assert_eq!(gpu.graph().num_nodes(), 1);
    assert_eq!(
        gpu.graph().nodes().values().next().unwrap().op_type,
        PLUGIN_FUSED_OP
    );
    println!("strict Device compiled: single partition, no fallback");
    let input = |name| {
        gpu.inputs()
            .iter()
            .position(|port| port.name == name)
            .expect("original input")
    };
    let output = |name| {
        gpu.outputs()
            .iter()
            .position(|port| port.name == name)
            .expect("original output")
    };
    let token = input(abi.token_input.as_deref().unwrap());
    let position = input(abi.position_ids_input.as_deref().unwrap());
    let index = input(abi.logits_indices_input.as_deref().unwrap());
    let mask = input(abi.attention_mask_input.as_deref().unwrap());
    let logits = output(abi.logits_output.as_deref().unwrap());
    let hidden = output(abi.hidden_output.as_deref().unwrap());
    let (old, new) = (
        abi.kv_inputs.as_ref().unwrap(),
        abi.kv_outputs.as_ref().unwrap(),
    );
    let pairs: Vec<_> = old
        .iter()
        .zip(new)
        .map(|(a, b)| (input(a.as_str()), output(b.as_str())))
        .collect();
    assert_eq!(pairs.len(), 48);
    let mut query_symbols = Vec::new();
    for port in [token, position] {
        let shape = &gpu.inputs()[port].shape;
        let query = symbol(shape, 1);
        assert_eq!(*shape, [1.into(), query.into()]);
        query_symbols.push(query);
    }
    assert_eq!(gpu.inputs()[index].shape, [1.into()]);
    let mask_total = symbol(&gpu.inputs()[mask].shape, 1);
    assert_eq!(gpu.inputs()[mask].shape, [1.into(), mask_total.into()]);
    assert_eq!(
        gpu.outputs()[logits].shape,
        [1.into(), 1.into(), VOCAB.into()]
    );
    let hidden_rows = symbol(&gpu.outputs()[hidden].shape, 1);
    assert_eq!(
        gpu.outputs()[hidden].shape,
        [1.into(), hidden_rows.into(), WIDTH.into()]
    );
    query_symbols.push(hidden_rows);
    let mut past_symbols = Vec::new();
    // Attention's result axes may have Native-generated symbolic IDs distinct
    // from the authored total-token mask. They share a logical extent, not
    // necessarily a symbol.
    let mut total_symbols = vec![mask_total];
    for &(a, b) in &pairs {
        let past = symbol(&gpu.inputs()[a].shape, 2);
        let total = symbol(&gpu.outputs()[b].shape, 2);
        assert_eq!(gpu.inputs()[a].dtype, DataType::Float16);
        assert_eq!(gpu.outputs()[b].dtype, DataType::Float16);
        assert_eq!(
            gpu.inputs()[a].shape,
            [1.into(), 2.into(), past.into(), 64.into()]
        );
        assert_eq!(
            gpu.outputs()[b].shape,
            [1.into(), 2.into(), total.into(), 64.into()]
        );
        past_symbols.push(past);
        total_symbols.push(total);
    }
    let roles = [
        query_symbols.as_slice(),
        past_symbols.as_slice(),
        total_symbols.as_slice(),
    ];
    println!("strict Device boundary: 48 typed FP16 carry pairs");
    // Host disposition observes each fenced cache solely for prefix checks.
    // The following Device call still consumes only the retained Device banks.
    let invocation =
        provider.prepare_resident_invocation(&gpu, &[PluginOutputDisposition::Host; 50])?;
    let ceilings = role_extents(roles, [32, CONTEXT - 1, CONTEXT])?;
    let mut replay = if transactional {
        invocation.prepare_replay_for_turns(&ceilings, &pairs, 512 * 1024 * 1024)
    } else {
        invocation.prepare_replay(&ceilings, &pairs)
    }
    .map_err(|error| format!("original Qwen retained prepare_replay: {error:#}"))?;
    println!("retained plan prepared");
    let mut cpu = build().device(DevicePreference::Cpu).build()?;
    assert!(
        gpu.outputs()
            .iter()
            .zip(cpu.outputs())
            .all(|(a, b)| a.name == b.name)
    );
    let mut cpu_state = vec![Tensor::zeros(DataType::Float16, vec![1, 2, 0, 64])?; 48];
    let mut gpu_state = vec![Vec::<u8>::new(); 48];
    let parts: [&[i64]; 5] = [
        &[
            151644, 8948, 198, 9707, 11, 1268, 525, 264, 10950, 17847, 13, 151645, 198, 151644,
            77091, 198,
        ],
        &[9380],
        &[279, 4269, 13],
        &[198],
        &[151644, 77091],
    ];
    let mut past = 0;
    let mut discarded = None;
    for (step, (&tokens, selection)) in parts.iter().zip([-1_i64, 0, -3, -1, 1]).enumerate() {
        let query = tokens.len();
        let total = past + query;
        let extents = role_extents(roles, [query, past, total])?;
        let ids = Tensor::from_i64(&[1, query], tokens)?;
        let position_ids = Tensor::from_i64(
            &[1, query],
            &(past..total).map(|i| i as i64).collect::<Vec<_>>(),
        )?;
        let selected = Tensor::from_i64(&[1], &[selection])?;
        let mut mask_values = vec![1_i64; total];
        if step == 2 {
            mask_values[0] = 0;
            mask_values[2] = -3;
        }
        let mask_tensor = Tensor::from_i64(&[1, total], &mask_values)?;
        let host_inputs = [
            (token, &ids),
            (position, &position_ids),
            (index, &selected),
            (mask, &mask_tensor),
        ];
        let mut seeds = vec![None; 52];
        let mut bindings = Vec::with_capacity(52);
        for (port, tensor) in host_inputs {
            seeds[port] = Some(tensor.as_bytes());
            bindings.push((gpu.inputs()[port].name.as_str(), tensor));
        }
        for (number, &(a, _)) in pairs.iter().enumerate() {
            bindings.push((gpu.inputs()[a].name.as_str(), &cpu_state[number]));
        }
        if transactional && step == 1 {
            let mut turn = replay.begin_turn()?;
            let mut prior = gpu_state.clone();
            for (p, alternative) in (past..past + 2).zip([42_i64, 12]) {
                let alternate = Tensor::from_i64(&[1, 1], &[alternative])?;
                let alternate_position = Tensor::from_i64(&[1, 1], &[p as i64])?;
                let alternate_mask = Tensor::from_i64(&[1, p + 1], &vec![1; p + 1])?;
                let mut seeds = seeds.clone();
                seeds[token] = Some(alternate.as_bytes());
                seeds[position] = Some(alternate_position.as_bytes());
                seeds[mask] = Some(alternate_mask.as_bytes());
                let alternate_outputs = turn.run(&seeds, &role_extents(roles, [1, p, p + 1])?)?;
                for (number, &(_, b)) in pairs.iter().enumerate() {
                    let got = alternate_outputs[b].as_deref().unwrap();
                    continued_kv(&new[number], got, &prior[number], p, p + 1);
                    prior[number] = got.to_vec();
                }
                if p == past {
                    discarded = Some(prior.clone());
                }
                println!("provisional Qwen turn S=1 P={p} total={}", p + 1);
            }
            turn.rollback()?;
            println!("rolled back two fenced forwards to committed P={past}");
        }
        if step == 2 {
            for bad in [query as i64, -(query as i64) - 1] {
                let raw = bad.to_ne_bytes();
                let mut invalid = seeds.clone();
                invalid[index] = Some(&raw);
                let error = if transactional {
                    replay.begin_turn()?.run(&invalid, &extents)
                } else {
                    replay.run(&invalid, &extents)
                }
                .unwrap_err()
                .to_string();
                assert!(error.contains("outside [-3, 3)"), "{error}");
            }
            let stale = role_extents(roles, [query, past - 1, total])?;
            let error = if transactional {
                replay.begin_turn()?.run(&seeds, &stale)
            } else {
                replay.run(&seeds, &stale)
            }
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("exactly the last completed output"),
                "{error}"
            );
        }
        let result = (if transactional {
            let mut turn = replay.begin_turn()?;
            let output = turn.run(&seeds, &extents)?;
            turn.commit()?;
            Ok(output)
        } else {
            replay.run(&seeds, &extents)
        })
        .map_err(|error| {
            format!("original Qwen replay step {step}, S={query}, P={past}: {error:#}")
        })?;
        let reference = cpu.run(&bindings)?;
        assert_eq!(result.len(), 50);
        let logits_bytes = result[logits].as_deref().unwrap();
        let hidden_bytes = result[hidden].as_deref().unwrap();
        assert_eq!(logits_bytes.len(), VOCAB * 4);
        assert_eq!(hidden_bytes.len(), query * WIDTH * 4);
        // Stock ROCm and CPU use different projection/reduction order. This
        // first correctness gate uses explicit absolute + relative tolerances.
        let logits_max = compare_fp32("logits", logits_bytes, &reference[logits], 0.03, 0.005);
        let hidden_max = compare_fp32("hidden", hidden_bytes, &reference[hidden], 0.15, 0.01);
        for (number, &(_, b)) in pairs.iter().enumerate() {
            let got = result[b].as_deref().unwrap();
            continued_kv(&new[number], got, &gpu_state[number], past, total);
            gpu_state[number] = got.to_vec();
            cpu_state[number] = reference[b].clone();
        }
        if let Some(discarded) = discarded.take() {
            assert_ne!(
                gpu_state, discarded,
                "the replacement turn must not publish the discarded token's successor buffers"
            );
        }
        println!(
            "retained Qwen step={step} S={query} P={past} total={total} index={selection} logits_max_abs={logits_max:.7} hidden_max_abs={hidden_max:.7}"
        );
        past = total;
    }
    Ok(())
}

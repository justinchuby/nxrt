//! Original-source mixed-state Qwen3.5 dense/MoE versus independent scalar.
use nxrt_ir::DataType;
use nxrt_loader::{KeyedWeightFile, OpenedWeightSource};
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_gguf_importer::{self as gguf, BuildOptions};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

mod fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/qwen35_fixture.rs"
    ));
}
use fixture::{Fixture, SCHEDULE};

#[cfg(target_os = "linux")]
mod recurrent {
    use super::*;
    use nxrt_ep_api::abi::{
        AuthoredRecurrentReplace, DeviceReplayTurnOwner, NativePluginSpec,
        OwnedPreparedDeviceReplayTurn, PluginDeviceEnumeration, PluginDeviceFactory,
        PluginDeviceGeometry, PluginExecutionPlan, PluginLibrary, PluginOutputDisposition,
        PluginSessionOptions, RecurrentReplaceRole, StrictDevicePluginSpec,
    };
    use nxrt_ep_api::device_recording::ReplayStatePair;
    use nxrt_ir::{Attribute, Dim, Graph, NodeId, TensorData, ValueId, WeightRef};
    use std::{collections::HashSet, path::PathBuf};

    mod paired {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/qwen35_paired_recurrent.rs"
        ));
    }

    fn collect(
        graph: &Graph,
        value: ValueId,
        boundary: &mut Vec<ValueId>,
        nodes: &mut HashSet<NodeId>,
    ) {
        if boundary.contains(&value) {
            return;
        }
        if graph.is_initializer(value) {
            boundary.push(value);
            return;
        }
        let producer = graph
            .value(value)
            .producer()
            .expect("closed writer operand");
        if nodes.insert(producer) {
            for input in graph.node(producer).input_values() {
                collect(graph, input, boundary, nodes);
            }
        }
    }

    fn seed_shape(port: &nxrt_metadata::DecoderStatePort) -> Vec<usize> {
        port.initializer
            .as_ref()
            .unwrap()
            .contract
            .shape
            .iter()
            .map(|dim| match dim {
                nxrt_metadata::TensorDimension::Fixed(size) => *size as usize,
                _ => panic!("expected a concrete authored seed"),
            })
            .collect()
    }

    #[test]
    fn authored_replacement_only_fixture_is_closed() {
        check_authored_regions(None, false);
    }

    #[test]
    fn authored_terminal_rms_fixture_is_closed() {
        check_authored_regions(None, true);
    }

    #[test]
    #[ignore = "requires a trusted real AMD plugin and an idle Linux ROCm device"]
    fn authored_replacement_only_amdgpu_region() {
        check_authored_regions(Some(&open_amd_plugin()), false);
    }

    #[test]
    #[ignore = "requires a trusted real AMD plugin and an idle Linux ROCm device"]
    fn authored_replacement_only_amdgpu_rms_epilogue() {
        check_authored_regions(Some(&open_amd_plugin()), true);
    }

    fn open_amd_plugin() -> PluginLibrary {
        let plugin = PathBuf::from(
            std::env::var_os("RECURRENT_REAL_LIBRARY")
                .expect("set RECURRENT_REAL_LIBRARY to the clean AMD plugin's absolute path"),
        );
        assert!(plugin.is_absolute());
        let options_ep = PluginSessionOptions::new([
            (
                "nxrt.pre_factory.amdgpu.masked_flash_graph".into(),
                "aggregate".into(),
            ),
            ("nxrt.pre_factory.amdgpu.device_ordinal".into(), "0".into()),
        ])
        .unwrap();
        // SAFETY: this opt-in test takes an explicitly trusted plugin image.
        let spec: NativePluginSpec = unsafe {
            StrictDevicePluginSpec::new(
                plugin,
                None,
                "amdgpu_ep",
                nxrt_ir::DeviceType::Rocm,
                options_ep,
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                PluginDeviceGeometry::Symbolic,
            )
        }
        .unwrap()
        .into();
        unsafe { PluginLibrary::open_native(&spec) }.unwrap()
    }

    fn check_authored_regions(library: Option<&PluginLibrary>, terminal_rms: bool) {
        for taps in [3, 1] {
            let dir = tempfile::tempdir().unwrap();
            let bytes = Fixture::with_kernel(false, true, false, taps).bytes();
            std::fs::write(dir.path().join("original.gguf"), &bytes).unwrap();
            let mapping = Arc::new(MappingPolicy::default());
            let owner =
                OpenedWeightSource::open_confined(dir.path(), "original.gguf", "original.gguf")
                    .unwrap()
                    .admit_and_map(mapping.clone(), || Ok(()))
                    .unwrap();
            let weights = nxrt_loader::AdmittedGgufGroup::from_sources(
                std::slice::from_ref(&owner),
                1,
                bytes.len(),
                || Ok(()),
            )
            .unwrap();
            let model = gguf::build(&weights, options(false)).unwrap();
            let abi = model.decoder_abi();
            let mut original = model.graph;
            let named = |name| {
                original
                    .values()
                    .iter()
                    .find(|(_, value)| value.name.as_deref() == Some(name))
                    .unwrap()
                    .0
            };
            let history = named("present_state.0.gdn_conv");
            let matrix = named("present_state.0.gdn_recurrent");
            let producer = |value| original.node(original.value(value).producer().unwrap());
            let conv = producer(history);
            let core = producer(matrix);
            let raw = core.outputs()[0].unwrap();
            let &[(consumer, 0)] = original.uses(raw).as_slice() else {
                panic!("expected one authored Reshape consumer of LinearAttention");
            };
            assert_eq!(original.node(consumer).op_type, "Reshape");
            let raw_context = original.node(consumer).outputs()[0].unwrap();
            let (context, rms_scale) = if terminal_rms {
                let &[(norm, 0)] = original.uses(raw_context).as_slice() else {
                    panic!("expected one authored RMSNormalization consumer of the context");
                };
                let norm = original.node(norm);
                assert!(norm.is_default_domain() && norm.op_type == "RMSNormalization");
                assert_eq!(original.effective_opset(norm), Some(29));
                assert_eq!(norm.attr("axis").and_then(Attribute::as_int), Some(-1));
                assert_eq!(
                    norm.attr("epsilon").and_then(Attribute::as_float),
                    Some(1e-6)
                );
                (norm.outputs()[0].unwrap(), Some(norm.inputs()[1].unwrap()))
            } else {
                (raw_context, None)
            };
            let outputs = [context, history, matrix];
            let external = [
                conv.inputs()[0].unwrap(),
                conv.inputs()[3].unwrap(),
                core.inputs()[3].unwrap(),
                core.inputs()[4].unwrap(),
                core.inputs()[5].unwrap(),
            ];
            let mut filter = conv.inputs()[1].unwrap();
            while let Some(node) = original.value(filter).producer() {
                filter = original.node(node).inputs()[0].unwrap();
            }
            let mut boundary = external.to_vec();
            let mut nodes = HashSet::new();
            for value in outputs {
                collect(&original, value, &mut boundary, &mut nodes);
            }
            let nodes = original
                .topological_order()
                .unwrap()
                .into_iter()
                .filter(|node| nodes.contains(node))
                .collect::<Vec<_>>();
            assert_eq!(nodes.len(), 25 + usize::from(terminal_rms));
            let mut cut = original
                .isolate_region(&nodes, &boundary, &outputs)
                .unwrap();
            cut.set_inputs(external.to_vec());

            let names = |value| original.value(value).name.clone().unwrap();
            let inputs = external.map(names);
            let output_names = outputs.map(names);
            let index = nxrt_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
            let mut bind_original = |id, shape: &[usize]| {
                assert!(original.is_constant_initializer(id));
                let source = &index.tensors[&names(id)].storage;
                assert_eq!(
                    (source.dtype, source.shape.as_slice()),
                    (DataType::Float32, shape)
                );
                cut.set_initializer(
                    id,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        source.dtype,
                        source.shape.clone(),
                        bytes[source.offset..source.offset + source.bytes].to_vec(),
                    ))),
                );
            };
            bind_original(filter, &[40, taps]);
            if let Some(scale) = rms_scale {
                bind_original(scale, &[4]);
                assert!(!cut.outputs().contains(&raw_context));
                assert_eq!(cut.uses(raw_context).len(), 1);
            }
            cut.validate().unwrap();
            assert!(
                nxrt_ir::pattern::MatchSession::new(&original)
                    .unwrap()
                    .first_escaping_use(&nodes, &outputs)
                    .is_none()
            );
            let shape = [1, 2].map(|slot| {
                let group = abi.state_groups.iter().find(|group| {
                    group.ports.iter().any(|port| port.input == inputs[slot])
                }).unwrap();
                let port = group.ports.iter().find(|port| port.input == inputs[slot]).unwrap();
                assert_eq!(group.kind, nxrt_metadata::StateKind::Recurrent);
                assert_eq!(group.update, Some(nxrt_metadata::StateUpdate::Replace));
                assert_eq!(group.aliasing, nxrt_metadata::StateAliasing::Forbidden);
                assert_eq!(port.output, output_names[slot]);
                assert!(matches!(port.recurrence, nxrt_metadata::ShapeRecurrence::Invariant));
                let seed = port.initializer.as_ref().unwrap();
                assert_eq!(seed.contract, port.contract);
                assert_eq!(seed.contract.dtype, "float32");
                assert!(matches!(seed.origin, nxrt_metadata::DecoderStateInitializerOrigin::Literal));
                assert!(matches!(seed.value, nxrt_metadata::LiteralValue::Scalar(nxrt_metadata::ScalarValue::Float(f)) if f.to_bits() == 0));
                seed_shape(port)
            });
            assert_eq!(shape[0], [1, 40, taps - 1]);
            assert_eq!(shape[1], [1, 6, 4, 4]);
            let Some(library) = library else { continue };
            let make_compile = |graph: &Graph| {
                let host = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
                // SAFETY: graph bindings and callbacks are used with the same trusted image.
                unsafe {
                    PluginExecutionPlan::compile_with_explicit_device_extents(
                        graph,
                        None,
                        library,
                        None,
                        "AMD recurrent witness",
                        host,
                    )
                }
            };
            let (claim, compiled) = make_compile(&cut).unwrap();
            assert_eq!(claim.node_ids.len(), cut.num_nodes());
            let invocation = compiled
                .prepare_device_invocation(&[
                    PluginOutputDisposition::Host,
                    PluginOutputDisposition::Resident,
                    PluginOutputDisposition::Resident,
                ])
                .unwrap();
            let author = || {
                [
                    RecurrentReplaceRole::ConvolutionHistory,
                    RecurrentReplaceRole::GatedDeltaMatrix,
                ]
                .map(|role| {
                    let index = usize::from(role == RecurrentReplaceRole::GatedDeltaMatrix);
                    AuthoredRecurrentReplace {
                        pair: ReplayStatePair {
                            past: index + 1,
                            present: index + 1,
                        },
                        role,
                        shape: &shape[index],
                        dtype: DataType::Float32,
                        invariant_replace: true,
                        forbid_aliasing: true,
                        literal_fp32_seed: Some(0.0),
                    }
                })
            };
            let Dim::Symbolic(query) = cut.value(external[0]).shape()[2] else {
                panic!("expected symbolic query");
            };
            let extent = |rows| std::collections::HashMap::from([(query, rows)]);
            for (edit, expected) in [
                (0, "literal +0 seed"),
                (1, "forbidden aliasing"),
                (2, "invariant FP32 Replace"),
            ] {
                let mut invalid = author();
                match edit {
                    0 => invalid[0].literal_fp32_seed = Some(-0.0),
                    1 => invalid[1].forbid_aliasing = false,
                    _ => invalid.swap(0, 1),
                }
                let error = invocation
                    .prepare_recurrent_replace_for_turns(&extent(6), &invalid, 1024 * 1024)
                    .err()
                    .unwrap();
                assert!(error.to_string().contains(expected), "{error}");
            }
            let plan = invocation
                .prepare_recurrent_replace_for_turns(&extent(6), &author(), 1024 * 1024)
                .unwrap();
            let turns = DeviceReplayTurnOwner::new(plan).unwrap();

            for value in external.into_iter().chain(outputs) {
                if !original.outputs().contains(&value) {
                    original.add_output(value);
                }
            }
            let observed = original
                .outputs()
                .iter()
                .map(|&v| original.value(v).name.clone().unwrap())
                .collect::<Vec<_>>();
            let seed = abi
                .state_groups
                .iter()
                .flat_map(|group| &group.ports)
                .map(|port| {
                    (
                        port.input.clone(),
                        Tensor::zeros(DataType::Float32, seed_shape(port)).unwrap(),
                    )
                })
                .collect::<BTreeMap<_, _>>();
            let mut cpu = InferenceSession::builder()
                .model_graph_with_keyed_weights(original, vec![KeyedWeightFile::gguf_source(owner)])
                .external_weight_mapping_admission(mapping)
                .device(DevicePreference::Cpu)
                .option("optimization", "none")
                .build()
                .unwrap();
            let mut step = |turn: &mut OwnedPreparedDeviceReplayTurn,
                            prior: &mut BTreeMap<String, Tensor>,
                            start: usize,
                            tokens: &[i64]| {
                let rows = tokens.len();
                let ids = Tensor::from_i64(&[1, rows], tokens).unwrap();
                let positions = (start..start + rows).map(|i| i as i64).collect::<Vec<_>>();
                let pos = Tensor::from_i64(&[1, rows], &positions).unwrap();
                let payload = prior
                    .iter()
                    .map(|(name, tensor)| (name.as_str(), tensor))
                    .chain([("input_ids", &ids), ("position_ids", &pos)])
                    .collect::<Vec<_>>();
                let reference = observed
                    .iter()
                    .map(String::as_str)
                    .zip(cpu.run(&payload).unwrap())
                    .collect::<BTreeMap<_, _>>();
                let actual = turn
                    .run(
                        &[
                            Some(reference[inputs[0].as_str()].as_bytes()),
                            None,
                            None,
                            Some(reference[inputs[3].as_str()].as_bytes()),
                            Some(reference[inputs[4].as_str()].as_bytes()),
                        ],
                        &extent(rows),
                    )
                    .unwrap();
                assert!(actual[1].is_none() && actual[2].is_none());
                let host = actual[0].as_deref().unwrap();
                let want = &reference[output_names[0].as_str()];
                assert_eq!(want.shape, [1, rows, 6, 4]);
                assert_eq!(host.len(), want.as_bytes().len());
                for (i, (a, e)) in host.chunks_exact(4).zip(want.to_vec_f32()).enumerate() {
                    let a = f32::from_ne_bytes(a.try_into().unwrap());
                    assert!(
                        a.is_finite() && e.is_finite() && (a - e).abs() <= 2e-5 + 2e-5 * e.abs(),
                        "K={taps} row start={start}, context[{i}]: {a} versus {e}"
                    );
                }
                for port in abi.state_groups.iter().flat_map(|group| &group.ports) {
                    prior.insert(port.input.clone(), reference[port.output.as_str()].clone());
                }
                host.to_vec()
            };
            let mut whole = turns.begin().unwrap();
            let seeded = step(&mut whole, &mut seed.clone(), 0, &[1, 3, 2, 5, 4, 2]);
            whole.rollback().unwrap();
            let mut committed = seed;
            let mut prefix = turns.begin().unwrap();
            let reseeded = step(&mut prefix, &mut committed, 0, &[1, 3]);
            assert_eq!(reseeded, seeded[..reseeded.len()]);
            prefix.commit().unwrap();
            let mut provisional = committed.clone();
            let mut cancelled = turns.begin().unwrap();
            step(&mut cancelled, &mut provisional, 2, &[2, 5, 4]);
            step(&mut cancelled, &mut provisional, 5, &[2]);
            cancelled.rollback().unwrap();
            assert_ne!(
                provisional[&inputs[2]].as_bytes(),
                committed[&inputs[2]].as_bytes(),
                "the cancelled trajectory must differ from the committed state"
            );
            for (start, token) in [(2, 5), (3, 4), (4, 1)] {
                let mut next = turns.begin().unwrap();
                step(&mut next, &mut committed, start, &[token]);
                next.commit().unwrap();
            }
            eprintln!("K={taps}: seven replacement-only forwards matched the original CPU context");
        }
    }
}

#[derive(Debug, Default)]
struct MappingPolicy {
    reserves: AtomicUsize,
    live: Arc<AtomicUsize>,
}
#[derive(Debug)]
struct MappingLease(Arc<AtomicUsize>);
impl Drop for MappingLease {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}
impl ExternalMappingAdmission for MappingPolicy {
    fn reserve(
        &self,
        _path: &Path,
        _bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        self.reserves.fetch_add(1, Ordering::SeqCst);
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(MappingLease(self.live.clone())))
    }
}

fn near(a: &[f32], e: &[f32], name: &str) {
    assert_eq!(a.len(), e.len(), "{name}");
    for (i, (&a, &e)) in a.iter().zip(e).enumerate() {
        assert!(
            a.is_finite() && e.is_finite() && (a - e).abs() <= 0.00015 * (1. + e.abs()),
            "{name}[{i}] actual{a} scalar{e}"
        );
    }
}
fn options(embeds: bool) -> BuildOptions {
    BuildOptions {
        sequence_source: if embeds {
            nxrt_metadata::SequenceInputKind::InputsEmbeds
        } else {
            nxrt_metadata::SequenceInputKind::TokenIds
        },
        context_limit: std::num::NonZeroUsize::new(6),
        max_layers: 16,
        max_tensors: 1000,
        max_nodes: 10000,
        max_inline_bytes: 65536,
    }
}
fn check(moe: bool, merged: bool, fused_experts: bool) {
    check_kernel(moe, merged, fused_experts, 3)
}
fn check_kernel(moe: bool, merged: bool, fused_experts: bool, kernel: usize) {
    let f = Fixture::with_kernel(moe, merged, fused_experts, kernel);
    let bytes = f.bytes();
    let tokenized = f.bytes_with_tokenizer();
    let plain_index = nxrt_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    let wrapped_index = nxrt_loader::gguf_index(&tokenized, tokenized.len() as u64).unwrap();
    assert_eq!(plain_index.tensors.len(), wrapped_index.tensors.len());
    for (name, original) in &plain_index.tensors {
        let wrapped = &wrapped_index.tensors[name];
        assert_eq!(original.storage.shape, wrapped.storage.shape);
        assert_eq!(original.storage.dtype, wrapped.storage.dtype);
        assert_eq!(original.storage.bytes, wrapped.storage.bytes);
        assert_eq!(
            &bytes[original.storage.offset..original.storage.offset + original.storage.bytes],
            &tokenized[wrapped.storage.offset..wrapped.storage.offset + wrapped.storage.bytes]
        );
    }
    assert_eq!(
        f.bytes(),
        bytes,
        "explicit tokenizer wrapper cannot mutate original producer bytes"
    );
    if let Some(path) = std::env::var_os("NXRT_QWEN35_ORACLE_DIR") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(
            path.join(format!(
                "{}-{}-{}-k{}.gguf",
                if moe { "qwen35moe" } else { "qwen35" },
                if merged { "merged" } else { "separate" },
                if fused_experts {
                    "fused-experts"
                } else {
                    "separate-experts"
                },
                kernel
            )),
            &bytes,
        )
        .unwrap();
    }
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("original.gguf"), &bytes).unwrap();
    let policy = Arc::new(MappingPolicy::default());
    let source = OpenedWeightSource::open_confined(dir.path(), "original.gguf", "original.gguf")
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    let mut index = nxrt_loader::gguf_index(source.bytes(), source.bytes().len() as u64).unwrap();
    let admitted_group = nxrt_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let wrong_bytes = f.bytes_with_heads(Some(&[2, 0, 2, 2, 2]));
    let wrong_index = nxrt_loader::gguf_index(&wrong_bytes, wrong_bytes.len() as u64).unwrap();
    assert!(
        gguf::inspect_headers(&wrong_index, options(false), None)
            .err()
            .unwrap()
            .to_string()
            .contains("including unused declared GDN slots")
    );
    assert_eq!(
        gguf::resolve(&admitted_group, options(false), None)
            .unwrap()
            .source_context(),
        19
    );
    let half = runtime_cache::apply(
        gguf::build(&admitted_group, options(false)).unwrap(),
        DataType::Float16,
    );
    for state in &half.decoder.state_groups {
        for port in &state.ports {
            if matches!(
                port.role,
                Some(nxrt_metadata::StatePortRole::Key | nxrt_metadata::StatePortRole::Value)
            ) {
                assert_eq!(port.contract.dtype, "float16");
            } else {
                assert_ne!(port.contract.dtype, "float16");
            }
        }
    }
    let make = |embeds| {
        let built = gguf::build(&admitted_group, options(embeds)).unwrap();
        assert_eq!(built.max_sequence_length, 6);
        assert_eq!(built.decoder.state_groups.len(), 5);
        for g in &built.decoder.state_groups {
            assert_eq!(g.recovery.coordinate_with.len(), 4);
            if g.kind == nxrt_metadata::StateKind::FullAttention {
                assert!(g.ports.iter().all(|p| p.maximum_extent == Some(6)));
            }
        }
        let graph = &built.graph;
        for (i, _) in SCHEDULE.iter().enumerate().filter(|(_, delta)| **delta) {
            let group = &built.decoder.state_groups[i];
            assert_eq!(group.name, format!("sequential.{i}.gdn"));
            assert_eq!(group.kind, nxrt_metadata::StateKind::Recurrent);
            assert_eq!(group.aliasing, nxrt_metadata::StateAliasing::Forbidden);
            assert_eq!(group.update, Some(nxrt_metadata::StateUpdate::Replace));
            assert!(group.recovery.branch_access == nxrt_metadata::BranchAccess::Allowed);
            assert_eq!(group.ports.len(), 2);
            let named = |ports: &[nxrt_ir::ValueId], name: &str| {
                ports
                    .iter()
                    .copied()
                    .find(|&id| graph.value(id).name.as_deref() == Some(name))
                    .unwrap()
            };
            for (port, (role, op, dims)) in group.ports.iter().zip([
                ("gdn_conv", "CausalConvWithState", vec![1, 40, kernel - 1]),
                ("gdn_recurrent", "LinearAttention", vec![1, 6, 4, 4]),
            ]) {
                assert_eq!(port.input, format!("past_state.{i}.{role}"));
                assert_eq!(port.output, format!("present_state.{i}.{role}"));
                assert_eq!(port.layer, Some(i));
                assert_eq!(port.contract.dtype, "float32");
                assert_eq!(
                    port.contract.shape,
                    dims.into_iter()
                        .map(|n| nxrt_metadata::TensorDimension::Fixed(n as i64))
                        .collect::<Vec<_>>(),
                );
                let past = named(graph.inputs(), &port.input);
                let present = named(graph.outputs(), &port.output);
                let producer = graph.node(graph.value(present).producer().unwrap());
                assert_eq!(producer.op_type, op);
                assert_eq!(producer.inputs()[3], Some(past));
                assert_eq!(producer.outputs()[1], Some(present));
            }
        }
        InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .external_weight_mapping_admission(policy.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap()
    };
    let ids = [1, 3, 2, 5, 4, 2];
    let positions = [0, 2, 4, 6, 8, 10];
    let mut suites = vec![];
    for (chunks, embeds) in [
        (vec![6], false),
        (vec![5, 1], false),
        (vec![2, 1, 2, 1], false),
        (vec![1, 1, 1, 1, 1, 1], false),
        (vec![2, 1, 2, 1], true),
    ] {
        let mut session = make(embeds);
        if !embeds {
            for name in index.tensors.keys() {
                let weight = session.initializer_store().named_initializer(name).unwrap();
                assert_eq!(
                    session
                        .initializer_store()
                        .external_mmap_provenance(weight.weight())
                        .unwrap()
                        .0,
                    source.mapping().identity(),
                    "source {name} must retain original admitted mapping"
                );
            }
        }
        let mut carry = BTreeMap::<String, Tensor>::new();
        for (i, &delta) in SCHEDULE.iter().enumerate() {
            if delta {
                carry.insert(
                    format!("past_state.{i}.gdn_conv"),
                    Tensor::zeros(DataType::Float32, vec![1, 40, kernel - 1]).unwrap(),
                );
                carry.insert(
                    format!("past_state.{i}.gdn_recurrent"),
                    Tensor::zeros(DataType::Float32, vec![1, 6, 4, 4]).unwrap(),
                );
            } else {
                for kind in ["key", "value"] {
                    carry.insert(
                        format!("past_key_values.{i}.{kind}"),
                        Tensor::zeros(DataType::Float32, vec![1, 1, 0, 4]).unwrap(),
                    );
                }
            }
        }
        let mut end = 0;
        let mut observations = vec![];
        for &n in &chunks {
            let start = end;
            end += n;
            let tokens = Tensor::from_i64(&[1, n], &ids[start..end]).unwrap();
            let pos = Tensor::from_i64(&[1, n], &positions[start..end]).unwrap();
            let raw = ids[start..end]
                .iter()
                .flat_map(|&id| {
                    f.weights["token_embd.weight"][id as usize * 16..id as usize * 16 + 16].to_vec()
                })
                .collect::<Vec<_>>();
            let raw = Tensor::from_f32(&[1, n, 16], &raw).unwrap();
            let mut inputs = vec![
                (
                    if embeds { "inputs_embeds" } else { "input_ids" },
                    if embeds { &raw } else { &tokens },
                ),
                ("position_ids", &pos),
            ];
            for (name, tensor) in &carry {
                inputs.push((name.as_str(), tensor));
            }
            let names = session
                .outputs()
                .iter()
                .map(|p| p.name.clone())
                .collect::<Vec<_>>();
            let actual = names
                .into_iter()
                .zip(session.run(&inputs).unwrap())
                .collect::<BTreeMap<_, _>>();
            let expected = f.expected(&ids[..end], &positions[..end], false);
            assert_eq!(actual.len(), expected.len());
            for (name, tensor) in &actual {
                assert_eq!(
                    tensor.dtype,
                    DataType::Float32,
                    "{name} declared F32 output/state policy"
                );
                let e = &expected[name];
                let e = if name == "logits" {
                    &e[start * 7..]
                } else if name == "last_hidden_state" {
                    &e[start * 16..]
                } else {
                    e.as_slice()
                };
                near(&tensor.to_vec_f32(), e, name);
            }
            observations.push(actual.iter().map(|(name,tensor)|(name.clone(),serde_json::json!({"dtype":tensor.dtype.to_onnx(),"shape":tensor.shape,"values":tensor.to_vec_f32()}))).collect::<BTreeMap<_,_>>());
            carry = actual
                .into_iter()
                .filter(|(name, _)| name.starts_with("present"))
                .map(|(name, tensor)| {
                    (
                        if name.starts_with("present_state.") {
                            name.replacen("present_state.", "past_state.", 1)
                        } else {
                            name.replacen("present.", "past_key_values.", 1)
                        },
                        tensor,
                    )
                })
                .collect();
        }
        suites
            .push(serde_json::json!({"chunks":chunks,"inputs_embeds":embeds,"steps":observations}));
    }
    if let Some(path) = std::env::var_os("NXRT_QWEN35_ORACLE_DIR") {
        let label = format!(
            "{}-{}-{}-k{}",
            if moe { "qwen35moe" } else { "qwen35" },
            if merged { "merged" } else { "separate" },
            if fused_experts {
                "fused-experts"
            } else {
                "separate-experts"
            },
            kernel
        );
        let path = std::path::PathBuf::from(path);
        std::fs::write(path.join(format!("{label}-native.json")),serde_json::to_vec_pretty(&serde_json::json!({"source_sha256":source.digest().iter().map(|b|format!("{b:02x}")).collect::<String>(),"source_bytes":source.bytes().len(),"ids":ids,"positions":positions,"suites":suites})).unwrap()).unwrap();
    }
    let expected = f.expected(&ids, &positions, false);
    let wrong = f.expected(&ids, &positions, true);
    assert!(
        expected["logits"]
            .iter()
            .zip(&wrong["logits"])
            .any(|(a, b)| (a - b).abs() > 0.00015 * (1. + b.abs())),
        "nonzero original fixture must detect sigmoid versus declared SiLU GDN gate"
    );
    let norm = index
        .tensors
        .remove("blk.1.post_attention_norm.weight")
        .unwrap();
    assert!(gguf::inspect_headers(&index, options(false), None).is_err());
    index
        .tensors
        .insert("blk.1.post_attention_norm.weight".into(), norm);
    let field = if moe {
        "qwen35moe.attention.layer_norm_rms_epsilon"
    } else {
        "qwen35.attention.layer_norm_rms_epsilon"
    };
    let old = index
        .metadata
        .insert(field, nxrt_loader::GgufMetadataValue::Float32(0.003))
        .unwrap();
    assert!(
        gguf::inspect_headers(&index, options(false), None)
            .err()
            .unwrap()
            .to_string()
            .contains("L2 epsilon")
    );
    index.metadata.insert(field, old);
    if moe {
        use nxrt_loader::GgufMetadataValue as M;
        let ordinary = index
            .metadata
            .insert("qwen35moe.feed_forward_length", M::String("24"))
            .unwrap();
        assert!(
            gguf::inspect_headers(&index, options(false), None).is_err(),
            "ordinary FFN fallback declaration must be typed even when explicit expert width wins"
        );
        index
            .metadata
            .insert("qwen35moe.feed_forward_length", M::Uint32(24));
        let expert = index
            .metadata
            .remove("qwen35moe.expert_feed_forward_length")
            .unwrap();
        assert!(
            gguf::inspect_headers(&index, options(false), None).is_ok(),
            "primary fallback24/selected2 matches original expert width12"
        );
        index
            .metadata
            .insert("qwen35moe.feed_forward_length", M::Uint32(26));
        assert!(
            gguf::inspect_headers(&index, options(false), None).is_err(),
            "fallback13 differs from original bank width12"
        );
        index
            .metadata
            .insert("qwen35moe.feed_forward_length", M::Uint32(24));
        let shared = index
            .metadata
            .remove("qwen35moe.expert_shared_feed_forward_length")
            .unwrap();
        assert!(
            gguf::inspect_headers(&index, options(false), None).is_err(),
            "shared fallback24 differs from original shared width10"
        );
        index
            .metadata
            .insert("qwen35moe.expert_shared_feed_forward_length", shared);
        index
            .metadata
            .insert("qwen35moe.expert_feed_forward_length", expert);
        index
            .metadata
            .insert("qwen35moe.feed_forward_length", ordinary);
    }
    assert!(gguf::inspect_headers(&index, options(false), None).is_ok());
    assert_eq!(
        policy.reserves.load(Ordering::SeqCst),
        1,
        "one admitted original source shared by every session"
    );
}
#[test]
fn qwen35_nonperiodic_dense_merged_and_separate_original_sources() {
    check(false, true, false);
    check(false, false, false);
}
#[test]
fn qwen35moe_nonperiodic_original_fused_and_separate_banks() {
    check(true, true, true);
    check(true, false, false);
}

#[test]
fn qwen35_kernel_one_preserves_real_empty_convolution_history() {
    check_kernel(false, true, false, 1);
}

#[path = "../../nxrt-mobius/tests/support/runtime_cache.rs"]
mod runtime_cache;

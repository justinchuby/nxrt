//! Native graph ports, with no package, tensor projection or state manifest.
use super::*;
use nxrt_ir::{
    Graph, Node, NodeId, ValueId,
    state::{DOMAIN, NativeKvInput, VERSION, inspect_kv, kv_cache_type},
};

fn graph() -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 3,
        max_inline_bytes: 0,
    });
    let past = g.kv_state_input("kv_tensor_0")?;
    let mut row = |name: &str, heads: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), heads.into(), 1.into(), 2.into()],
        )
    };
    let k = row("k", 1)?;
    let v = row("v", 1)?;
    let q = row("q", 2)?;
    let q2 = row("q2", 2)?;
    let next = past.append(&mut g.ops(), &k, &v)?;
    let y = next.attention(&mut g.ops(), &q, None)?;
    let z = next.attention(&mut g.ops(), &q2, None)?;
    g.output("context", &y)?;
    g.output("second", &z)?;
    g.kv_state_output("next", &next)?;
    Ok(g.finish()?)
}

pub(super) fn reload() -> anyhow::Result<(Graph, NativeKvInput)> {
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph()?))?;
    let g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    assert!(g.model_metadata_props.is_empty());
    let binding = NativeKvInput {
        input: g.inputs()[0],
        capacity: 16.try_into()?,
    };
    Ok((g, binding))
}

#[test]
fn schema_rejects_obsolete_or_ambiguous_state_before_placement() -> anyhow::Result<()> {
    let (g, binding) = reload()?;
    let check =
        |g: &Graph| nxrt_mobius::component::ComponentArtifact::validate_graph("native", g, &[]);
    check(&g)?;
    let reject = |g: &Graph, inputs: &[NativeKvInput], reason: &str| {
        let error = inspect_kv(g, inputs).unwrap_err();
        assert!(error.contains(reason), "{error}");
    };
    reject(&g, &[], "missing capacity");
    reject(&g, &[binding, binding], "duplicate");
    reject(
        &g,
        &[NativeKvInput {
            input: ValueId(9999),
            ..binding
        }],
        "invalid",
    );
    for v in [1, VERSION + 1] {
        let mut wrong = g.clone();
        wrong.set_opset_import(DOMAIN, v);
        reject(&wrong, &[binding], "Rebuild");
        assert!(check(&wrong).is_err());
    }
    let next = g.outputs()[2];
    let writer = g.value(next).producer().unwrap();
    let mut wrong = g.clone();
    wrong.value_mut(next).set_declared_type(None);
    reject(&wrong, &[binding], "KVCache");
    let mut wrong = g.clone();
    wrong.node_mut(writer).set_op_type("KVImport");
    reject(&wrong, &[binding], "KVImport");
    assert!(check(&wrong).is_err());
    let mut wrong = g.clone();
    wrong
        .node_mut(writer)
        .attributes_mut()
        .insert("axis".into(), nxrt_ir::Attribute::Int(2));
    reject(&wrong, &[binding], "attributes");
    let mut wrong = g.clone();
    let reader = g.value(g.outputs()[0]).producer().unwrap();
    wrong.node_mut(reader).set_domain("");
    reject(&wrong, &[binding], "outside");
    Ok(())
}

#[test]
fn old_version_read_and_read_only_export_preserve_source() -> anyhow::Result<()> {
    use nxrt_ir::state::{Binding, KvHistory, KvOp, KvSource, lower_kv};
    let (mut g, binding) = reload()?;
    let past = binding.input;
    let [y, z, next] = <[_; 3]>::try_from(g.outputs())?;
    let reader = g.value(y).producer().unwrap();
    g.replace_input(reader, 1, Some(past));
    let plan = inspect_kv(&g, &[binding]).unwrap();
    assert!(plan.source_operations().any(|op| matches!(op,KvOp::Attention{state:KvSource::Native(id),output,..} if id==past && output==y)));
    assert!(KvRowRegion::native(&g, binding).unwrap().is_none());
    let feeds = |name: &str| {
        Some(Binding {
            dtype: DataType::Float32,
            shape: if matches!(name, "q" | "q2") {
                &[1, 2, 1, 2]
            } else {
                &[1, 1, 1, 2]
            },
            data: None,
        })
    };
    let history = KvHistory {
        batch: 1,
        heads: 1,
        length: 1,
        key_width: 2,
        value_width: 2,
    };
    assert!(plan.bind(feeds).is_err());
    for h in [
        KvHistory {
            length: 0,
            ..history
        },
        KvHistory {
            length: 16,
            ..history
        },
        KvHistory {
            value_width: 3,
            ..history
        },
        KvHistory {
            heads: 0,
            ..history
        },
    ] {
        assert!(plan.bind_with_states(feeds, |_| Some(h)).is_err());
    }
    plan.bind_with_states(feeds, |_| Some(history)).unwrap();
    let reserved = g.intern_symbol("kv_dim_0");
    let projected = lower_kv(g.clone(), &[binding]).unwrap();
    let input = projected.ports[&past];
    assert_ne!(projected.graph.value(input[0]).shape()[2], reserved.into());
    assert_eq!(projected.graph.node(reader).inputs()[1], Some(input[0]));
    assert_eq!(
        projected.graph.value(input[0]).tensor_shape().unwrap()[3].as_static(),
        Some(2)
    );
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&projected.graph))?;
    let portable = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    assert_eq!(portable.inputs().len(), 6);
    let length = |id| portable.value(id).shape()[2];
    let past_length = length(portable.inputs()[0]);
    let next_length = length(portable.outputs()[2]);
    assert_eq!(past_length, length(portable.inputs()[1]));
    assert_eq!(next_length, length(portable.outputs()[3]));
    assert_ne!(past_length, next_length);
    assert!(portable.opset_import(DOMAIN).is_none());
    assert!(
        portable
            .values()
            .values()
            .all(|v| v.tensor_dtype().is_some())
    );

    let writer = g.value(next).producer().unwrap();
    let other = g.value(z).producer().unwrap();
    g.replace_input(other, 1, Some(past));
    g.set_outputs(vec![y, z]);
    g.remove_node(writer);
    let read = lower_kv(g, &[binding]).unwrap();
    assert_eq!(read.graph.outputs(), [y, z]);
    assert_eq!(read.ports.len(), 1);
    assert!(
        read.plan
            .operations()
            .iter()
            .all(|op| !matches!(op, KvOp::Update { .. }))
    );
    read.plan
        .bind_with_states(feeds, |_| {
            Some(KvHistory {
                length: 16,
                ..history
            })
        })
        .unwrap();
    Ok(())
}

#[test]
fn incompatible_sibling_appends_fail_before_binding() -> anyhow::Result<()> {
    let (mut g, binding) = reload()?;
    let other = g.create_named_value("other", DataType::Undefined, vec![]);
    g.value_mut(other).set_declared_type(Some(kv_cache_type()));
    let mut inputs = g.inputs().to_vec();
    let k = g.create_named_value(
        "wide",
        DataType::Float32,
        vec![1.into(), 1.into(), 1.into(), 3.into()],
    );
    inputs.push(k);
    g.set_inputs(inputs);
    g.insert_node(
        Node::new(
            NodeId(0),
            "KVAppend",
            vec![Some(binding.input), Some(k), Some(g.inputs()[2])],
            vec![other],
        )
        .with_domain(DOMAIN),
    );
    let mut outputs = g.outputs().to_vec();
    outputs.push(other);
    g.set_outputs(outputs);
    let err = inspect_kv(&g, &[binding]).unwrap_err();
    assert!(err.contains("key width"), "{err}");
    Ok(())
}

pub(super) fn write_package(
    original: &[u8],
    prepared: &[u8],
    target: &onnx_model_package::PreparedTarget,
) -> anyhow::Result<(tempfile::TempDir, std::path::PathBuf)> {
    use onnx_model_package::archive::PackageWriter;
    use std::fs;
    let manifest = serde_json::to_vec(&serde_json::json!({
        "schema_version":"1.0", "components":{"model":{"component_name":"model","variants":{
            "cpu":{"variant_directory":"v","executor_info":{"nxrt":{
                "model_file":"source.onnx",
                "prepared_v1":[{"target":target,"file":"tensor.onnx"}]
            }}}
        }}}
    }))?;
    let dir = tempfile::tempdir()?;
    let archive = dir.path().join("state.nxrtpackage");
    let mut writer = PackageWriter::new(fs::File::create(&archive)?);
    for (member, bytes) in [
        ("manifest.json", manifest.as_slice()),
        ("v/source.onnx", original),
        ("v/tensor.onnx", prepared),
    ] {
        fs::create_dir_all(dir.path().join(member).parent().unwrap())?;
        fs::write(dir.path().join(member), bytes)?;
        writer = writer.add_file(member, bytes.len() as u64, bytes)?;
    }
    drop(writer.finish()?);
    Ok((dir, archive))
}

#[test]
fn prepared_kv_and_runtime_lowering_share_history_from_one_archive() -> anyhow::Result<()> {
    use nxrt_ir::state::{lower_kv, uses_state_domain};
    use nxrt_loader::{Model, encode_model, load_model_ir_bytes};
    use onnx_model_package::{PreparedSelection, PreparedTarget, SelectionRequest};
    #[cfg(unix)]
    use std::fs;

    let (source, binding) = reload()?;
    let original = encode_model(&Model::new(&source))?;
    let export = lower_kv(source, &[binding]).map_err(anyhow::Error::msg)?;
    let prepared = encode_model(&Model::new(&export.graph))?;
    let target = PreparedTarget {
        graph: "two-readers-v1".into(),
        weights: "none-v1".into(),
        semantics: format!("kv-{VERSION}"),
        provider_abi: "cpu-v1".into(),
        compiler_abi: "lower-kv-v1".into(),
        runtime_abi: "tensor-v1".into(),
        device: "cpu".into(),
        precision: "fp32".into(),
        shape: "one-row".into(),
        capacity: binding.capacity.to_string(),
        options: "default".into(),
    };
    let (dir, archive) = write_package(&original, &prepared, &target)?;
    let limits = nxrt_loader::OnnxLoadLimits::default();
    let request = SelectionRequest::named("cpu");
    for path in [dir.path(), archive.as_path()] {
        let empty = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 2])?;
        let mut history = [empty.clone(), empty];
        for (step, capacity) in [16, 32].into_iter().enumerate() {
            let (graph, weights, artifacts) = nxrt_model_io::open_package_graph_with_artifacts(
                path, None, &request, &limits, None,
            )?;
            assert!(uses_state_domain(&graph));
            assert!(graph.initializers().is_empty());
            assert_eq!(encode_model(&Model::new(&graph)).unwrap(), original);
            let profile = PreparedTarget {
                capacity: capacity.to_string(),
                ..target.clone()
            };
            // Keep the opened archive but replace its pathname before reading the plan.
            #[cfg(unix)]
            if path == archive && step == 0 {
                fs::rename(path, dir.path().join("pinned"))?;
                fs::write(path, b"replacement")?;
            }
            let selection =
                artifacts.load_prepared(&profile, prepared.len() as u64, |candidate, bytes| {
                    assert_eq!(step, 0);
                    candidate == &target && bytes == prepared
                })?;
            #[cfg(unix)]
            if path == archive && step == 0 {
                fs::rename(dir.path().join("pinned"), path)?;
            }
            let input = NativeKvInput {
                input: graph.inputs()[0],
                capacity: capacity.try_into()?,
            };
            inspect_kv(&graph, &[input]).map_err(anyhow::Error::msg)?;
            let tensor = match (step, selection) {
                (0, PreparedSelection::Admitted(bytes)) => load_model_ir_bytes(&bytes, &limits)?,
                (1, PreparedSelection::Incompatible) => {
                    lower_kv(graph, &[input]).map_err(anyhow::Error::msg)?.graph
                }
                other => anyhow::bail!("unexpected prepared selection {other:?}"),
            };
            let names = tensor.inputs()[..2]
                .iter()
                .map(|&id| tensor.value(id).name.clone().unwrap())
                .collect::<Vec<_>>();
            let feedback = fixture_binding(&tensor, capacity);
            let mut session = InferenceSession::builder()
                .device(nxrt_session::DevicePreference::Cpu)
                .build_kv_graph(tensor, weights, &[feedback])?;
            let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
            let k = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?;
            let v = Tensor::from_f32(&[1, 1, 1, 2], &[step as f32 * 2., 4.])?;
            let result = session.run(&[
                (names[0].as_str(), &history[0]),
                (names[1].as_str(), &history[1]),
                ("k", &k),
                ("v", &v),
                ("q", &q),
                ("q2", &q),
            ])?;
            for context in &result[..2] {
                assert_eq!(context.to_vec_f32(), [step as f32, 4., step as f32, 4.]);
            }
            history = [result[2].clone(), result[3].clone()];
            assert_eq!(history[1].shape[2], step + 1);
        }
    }
    Ok(())
}

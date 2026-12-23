//! Native graph ports, with no package, tensor projection or state manifest.
use super::*;
use nxrt_ir::{
    Graph, Node, NodeId, ValueId,
    state::{DOMAIN, NativeKvInput, VERSION, inspect_kv, kv_cache_type},
};

fn graph() -> Graph {
    let mut g = Graph::new();
    g.ir_version = Some(14);
    g.set_opset_import("", 29);
    g.set_opset_import(DOMAIN, VERSION);
    let cache = |g: &mut Graph, name: &str| {
        let id = g.create_named_value(name, DataType::Undefined, vec![]);
        g.value_mut(id).set_declared_type(Some(kv_cache_type()));
        id
    };
    let row = |g: &mut Graph, name: &str, heads: usize| {
        g.create_named_value(
            name,
            DataType::Float32,
            vec![1.into(), heads.into(), 1.into(), 2.into()],
        )
    };
    let past = cache(&mut g, "kv_tensor_0");
    let next = cache(&mut g, "next");
    let k = row(&mut g, "k", 1);
    let v = row(&mut g, "v", 1);
    let q = row(&mut g, "q", 2);
    let q2 = row(&mut g, "q2", 2);
    let y = row(&mut g, "context", 2);
    let z = row(&mut g, "second", 2);
    g.set_inputs(vec![past, k, v, q, q2]);
    g.set_outputs(vec![y, z, next]);
    let mut node = |name: &str, operands: &[ValueId], out| {
        g.insert_node(
            Node::new(
                NodeId(0),
                name,
                operands.iter().copied().map(Some).collect(),
                vec![out],
            )
            .with_domain(DOMAIN),
        );
    };
    node("KVAppend", &[past, k, v], next);
    node("KVAttention", &[q, next], y);
    node("KVAttention", &[q2, next], z);
    g
}

pub(super) fn reload() -> anyhow::Result<(Graph, NativeKvInput)> {
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph()))?;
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
    let projected = lower_kv(g.clone(), &[binding]).unwrap();
    let input = projected.ports[&past];
    assert_eq!(projected.graph.node(reader).inputs()[1], Some(input[0]));
    assert_eq!(
        projected.graph.value(input[0]).tensor_shape().unwrap()[3].as_static(),
        Some(2)
    );
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&projected.graph))?;
    let portable = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    assert_eq!(portable.inputs().len(), 6);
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

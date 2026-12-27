use super::*;
use nxrt_ir::state::{DOMAIN, KvOp, KvSource, NativeKvInput, VERSION, inspect_kv, lower_kv};

fn row(g: &mut GraphBuilder, name: &str, d: usize) -> Result<Value> {
    g.input(
        name,
        DataType::Float32,
        vec![1.into(), 1.into(), 1.into(), d.into()],
    )
}

#[test]
fn key_padding_requires_a_validity_matrix_before_emitting_any_nodes() -> Result<()> {
    let mut g = builder();
    let bias = g.input("bias", DataType::Float32, vec![1.into(), 3.into()])?;
    let vector = g.input("vector", DataType::Int64, vec![3.into()])?;
    for invalid in [bias, vector] {
        let err = g.ops().kv_padding(&invalid).unwrap_err();
        assert!(err.to_string().contains("[batch,keys]"), "{err}");
    }
    let valid = g.input("valid", DataType::Bool, vec![1.into(), 3.into()])?;
    let mask = g.ops().kv_padding(&valid)?;
    g.output("mask", &mask)?;
    let graph = g.finish()?;
    assert_eq!(graph.num_nodes(), 1);
    assert_eq!(graph.nodes().values().next().unwrap().op_type, "Unsqueeze");
    Ok(())
}

#[test]
fn live_mask_checks_inputs_before_emitting_a_history_read() -> Result<()> {
    let mut g = builder();
    let history = g.kv_state_input("past")?;
    let q = row(&mut g, "q", 2)?;
    let wide = g.input("wide", DataType::Bool, vec![2.into(), 1.into()])?;
    let integer = g.input("integer", DataType::Int64, vec![1.into()])?;
    let keep = g.input("keep", DataType::Bool, vec![1.into(), 1.into()])?;
    for (query, operand, reason) in [
        (&q, &wide, "cannot broadcast"),
        (&q, &integer, "Boolean or FP32"),
        (&integer, &keep, "rank-4"),
    ] {
        let err = history
            .broadcast_mask(&mut g.ops(), query, operand)
            .unwrap_err();
        assert!(err.to_string().contains(reason), "{err}");
    }
    let grid = history.broadcast_mask(&mut g.ops(), &q, &keep)?;
    let context = history.attention(&mut g.ops(), &q, Some(&grid))?;
    g.output("context", &context)?;
    let graph = g.finish()?;
    assert_eq!(graph.num_nodes(), 6);
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|node| node.op_type == "KVRead")
            .count(),
        1
    );
    Ok(())
}

#[test]
fn versions_are_values_without_a_management_contract() -> Result<()> {
    let mut g = builder();
    let parent = g.kv_state_input("past")?;
    let k = row(&mut g, "k", 2)?;
    let v = row(&mut g, "v", 3)?;
    let q = row(&mut g, "q", 2)?;
    let left = parent.append(&mut g.ops(), &k, &v)?;
    let right = parent.clone().append(&mut g.ops(), &q, &v)?;
    let old = parent.attention(&mut g.ops(), &q, None)?;
    let new = right.attention(&mut g.ops(), &q, None)?;
    assert_eq!(
        g.ops().type_info(&new)?.unwrap().shape[3],
        Dim::Static(3).into()
    );
    g.kv_state_output("b", &right)?;
    g.output("old", &old)?;
    g.kv_state_output("a", &left)?;
    g.output("new", &new)?;
    let (graph, groups) = g.finish_component()?.into_parts();
    assert!(groups.is_empty());
    assert!(graph.model_metadata_props.is_empty());
    assert_eq!(graph.opset_import(DOMAIN), Some(VERSION));
    assert_eq!(graph.num_nodes(), 4);
    let input = graph.inputs()[0];
    let [b, old, a, new] = <[ValueId; 4]>::try_from(graph.outputs()).unwrap();
    let binding = NativeKvInput {
        input,
        capacity: NonZeroUsize::new(8).unwrap(),
    };
    let plan = inspect_kv(&graph, &[binding]).unwrap();
    let reads = plan
        .source_operations()
        .filter_map(|op| match op {
            KvOp::Attention {
                state: KvSource::Native(s),
                output,
                ..
            } => Some((output, s)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(reads.contains(&(old, input)));
    assert!(reads.contains(&(new, b)));
    let export = lower_kv(graph, &[binding]).unwrap();
    let [bk, bv] = export.ports[&b];
    let [ak, av] = export.ports[&a];
    assert_eq!(export.graph.outputs(), [bk, bv, old, ak, av, new]);
    Ok(())
}

#[test]
fn length_only_reader_keeps_the_control_edge_and_plan_on_export() -> Result<()> {
    use crate::builder::KvAttentionInputs;
    use nxrt_ir::state::{KvAlignment, KvBinding, recognize_kv};
    let mut g = builder();
    let past = g.kv_state_input("past")?;
    let query = row(&mut g, "q", 2)?;
    let valid = g.input("length", DataType::Int64, vec![1.into()])?;
    let narrow = g.input("narrow", DataType::Int32, vec![1.into()])?;
    let matrix = g.input("matrix", DataType::Int64, vec![1.into(), 1.into()])?;
    let extra = g.input("extra", DataType::Int64, vec![2.into()])?;
    let read = |g: &mut GraphBuilder, lengths: &Value| {
        past.attention(
            &mut g.ops(),
            &query,
            KvAttentionInputs {
                valid_lengths: Some(lengths),
                mask: None,
            },
        )
    };
    for invalid in [&narrow, &matrix, &extra] {
        let err = read(&mut g, invalid).unwrap_err();
        assert!(err.to_string().contains("nonpad_kv_seqlen"), "{err}");
    }
    let context = read(&mut g, &valid)?;
    g.output("y", &context)?;
    let graph = g.finish()?;
    assert_eq!(graph.num_nodes(), 1);
    let reader = graph.value(graph.outputs()[0]).producer().unwrap();
    let [input, q, length, invalid @ ..] = graph.inputs() else {
        panic!("missing test inputs")
    };
    assert_eq!(
        graph.node(reader).inputs(),
        &[Some(*q), Some(*input), None, Some(*length)]
    );
    let input = *input;
    let capacity = NonZeroUsize::new(8).unwrap();
    let inputs = [NativeKvInput { input, capacity }];
    for &id in invalid {
        let mut bad = graph.clone();
        bad.replace_input(reader, 3, Some(id));
        let err = inspect_kv(&bad, &inputs).unwrap_err();
        assert!(err.contains("nonpad_kv_seqlen"), "{err}");
    }
    let plan = inspect_kv(&graph, &inputs).unwrap();
    assert!(plan.has_value_guards());
    assert!(
        matches!(plan.operations()[1], KvOp::Attention {alignment: KvAlignment::External(id), ..} if id == *length)
    );
    let export = lower_kv(graph, &inputs).unwrap();
    assert_eq!(export.graph.num_nodes(), 1);
    let reader = export.graph.node(reader);
    assert_eq!(reader.op_type, "Attention");
    assert_eq!(
        &reader.inputs()[3..],
        &[None, None, None, Some(export.graph.inputs()[3])]
    );
    let binding = KvBinding {
        past: export.ports[&input],
        present: None,
        capacity,
    };
    let recognized = recognize_kv(&export.graph, &[binding]).unwrap();
    assert_eq!(recognized.operations(), plan.operations());
    Ok(())
}

#[test]
fn read_only_attention_needs_no_writer_or_feedback() -> Result<()> {
    use nxrt_ir::state::{KvBinding, KvRowRegion, recognize_kv};
    let mut g = builder();
    let state = g.kv_state_input("encoder")?;
    let q = row(&mut g, "query", 2)?;
    let mask = g.input(
        "visible",
        DataType::Bool,
        vec![1.into(), 1.into(), 1.into(), 2.into()],
    )?;
    let context = state.attention(&mut g.ops(), &q, Some(&mask))?;
    g.output("result", &context)?;
    let graph = g.finish()?;
    let input = graph.inputs()[0];
    let capacity = NonZeroUsize::new(2).unwrap();
    let inputs = [NativeKvInput { input, capacity }];
    let native = inspect_kv(&graph, &inputs).unwrap();
    let mut graph = graph;
    let reader = graph.value(graph.outputs()[0]).producer().unwrap();
    graph
        .node_mut(reader)
        .attributes_mut()
        .insert("softmax_precision".into(), Attribute::Int(1));
    assert_eq!(
        inspect_kv(&graph, &inputs).unwrap().operations(),
        native.operations()
    );
    let export = lower_kv(graph, &inputs).unwrap();
    let feeds = export.ports[&input].map(|id| export.graph.value(id).name.clone().unwrap());
    let k = Tensor::from_f32(&[1, 1, 2, 2], &[1., 2., 3., 4.]).unwrap();
    let v = Tensor::from_f32(&[1, 1, 2, 3], &[4., 5., 6., 7., 8., 9.]).unwrap();
    let q = Tensor::from_f32(&[1, 1, 1, 2], &[0., 0.]).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 2], &[0, 1]).unwrap();
    let feeds_for = |m| {
        [
            (feeds[0].as_str(), &k),
            (feeds[1].as_str(), &v),
            ("query", &q),
            ("visible", m),
        ]
    };
    let out = session(export.graph.clone())
        .run(&feeds_for(&mask))
        .unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].to_vec_f32(), [7., 8., 9.]);
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&export.graph)).unwrap();
    let loaded = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
    let binding = KvBinding {
        past: feeds.each_ref().map(|name| {
            *loaded
                .inputs()
                .iter()
                .find(|&&id| loaded.value(id).name.as_ref() == Some(name))
                .unwrap()
        }),
        present: None,
        capacity,
    };
    let region = KvRowRegion::probe(&loaded, binding).expect("read-only row proof");
    assert!(!region.appends());
    let rows = [("query", &[0., 0.][..])];
    use nxrt_ir::state::{KvRowMask, KvScore};
    let masks = [("visible", KvRowMask::padding(&[0, 1]))];
    let inputs = nxrt_ir::state::KvRowInputs {
        rows: &rows,
        masks: &masks,
    };
    let bound = region.bind(2, 1, 2, 3, inputs).unwrap();
    assert_eq!(bound.read_len(), 2);
    assert_eq!(bound.queries()[0].score, KvScore::Mask(masks[0].1));
    assert!(bound.step().is_none());
    assert!(region.bind(1, 1, 2, 3, inputs).is_err());
    let mut reversed = binding;
    reversed.past.reverse();
    assert!(recognize_kv(&loaded, &[reversed]).is_none());
    let mut guarded = InferenceSession::builder()
        .device(DevicePreference::Cpu)
        .build_kv_graph(loaded, Arc::new(WeightStore::new()), &[binding])
        .unwrap();
    for plan in [native.as_ref(), guarded.plan()] {
        assert!(matches!(plan.operations(), [
            KvOp::Import { state, .. },
            KvOp::Attention { state: read, mask: Some(_), .. }
        ] if state == read));
    }
    let denied = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 2], &[0, 0]).unwrap();
    let other = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 2], &[1, 0]).unwrap();
    assert_eq!(
        guarded.run(&feeds_for(&mask)).unwrap()[0].to_vec_f32(),
        out[0].to_vec_f32()
    );
    assert_eq!(
        guarded.run(&feeds_for(&denied)).unwrap()[0].to_vec_f32(),
        [0.; 3]
    );
    assert_eq!(
        guarded.run(&feeds_for(&other)).unwrap()[0].to_vec_f32(),
        [4., 5., 6.]
    );
    Ok(())
}

#[test]
fn rejected_edges_do_not_spend_the_build_budget() -> Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let foreign = builder().kv_state_input("x")?;
    let history = g.kv_state_input("history")?;
    let k = row(&mut g, "k", 2)?;
    let v = row(&mut g, "v", 3)?;
    let raw = crate::builder::Operator {
        domain: DOMAIN,
        name: "KVAppend",
        version: VERSION,
        outputs: 1,
    };
    let err = g
        .ops()
        .op(raw, &[(&k).into(), (&v).into()], &[])
        .unwrap_err();
    assert!(err.to_string().contains("typed state edges"), "{err}");
    assert!(foreign.read(&mut g.ops()).is_err());
    assert!(foreign.append(&mut g.ops(), &k, &v).is_err());
    let mask = g.input("mask", DataType::Int64, vec![1.into(); 4])?;
    assert!(history.attention(&mut g.ops(), &k, Some(&mask)).is_err());
    assert!(g.kv_state_output("passthrough", &history).is_err());
    let next = history.append(&mut g.ops(), &k, &v)?;
    assert!(next.read(&mut g.ops()).is_err());
    assert!(next.attention(&mut g.ops(), &k, None).is_err());
    g.kv_state_output("next", &next)?;
    assert!(g.kv_state_output("duplicate", &next).is_err());
    assert_eq!(g.finish()?.num_nodes(), 1);
    Ok(())
}

#[test]
fn private_intermediate_survives_reload_and_preserves_both_versions() -> Result<()> {
    let mut g = builder();
    let parent = g.kv_state_input("cache")?;
    let k = row(&mut g, "k", 2)?;
    let v = row(&mut g, "v", 3)?;
    let first = parent.append(&mut g.ops(), &k, &v)?;
    let second = first.append(&mut g.ops(), &k, &v)?;
    let old = first.attention(&mut g.ops(), &k, None)?;
    g.kv_state_output("next", &second)?;
    g.output("old", &old)?;
    let graph = g.finish()?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
    let g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
    let input = g.inputs()[0];
    let last = g.outputs()[0];
    let private = g.node(g.value(last).producer().unwrap()).inputs()[0].unwrap();
    assert_ne!(private, input);
    assert!(!g.outputs().contains(&private));
    let export = lower_kv(
        g,
        &[NativeKvInput {
            input,
            capacity: NonZeroUsize::new(4).unwrap(),
        }],
    )
    .unwrap();
    assert_eq!(export.ports.len(), 3);
    let y = export.graph.outputs()[2];
    let read = export.graph.node(export.graph.value(y).producer().unwrap());
    assert_eq!(read.inputs()[1], Some(export.ports[&private][0]));
    assert_ne!(read.inputs()[1], Some(export.ports[&last][0]));
    Ok(())
}

#[test]
fn both_finish_paths_reject_inconsistent_successors() -> Result<()> {
    for component in [false, true] {
        let mut g = builder();
        let history = g.kv_state_input("history")?;
        let k = row(&mut g, "k", 2)?;
        let v = row(&mut g, "v", 3)?;
        let a = history.append(&mut g.ops(), &k, &v)?;
        let b = history.append(&mut g.ops(), &v, &k)?;
        g.kv_state_output("a", &a)?;
        g.kv_state_output("b", &b)?;
        let err = if component {
            g.finish_component().map(drop)
        } else {
            g.finish().map(drop)
        }
        .unwrap_err();
        assert!(
            err.to_string().contains("incompatible KVCache geometry"),
            "{err}"
        );
    }
    Ok(())
}

#[test]
fn kv_visibility_rejects_unknown_and_malformed_rules() -> Result<()> {
    use nxrt_ir::{Attribute, state::KvVisibility};
    let mut g = builder();
    let past = g.kv_state_input("past")?;
    let q = row(&mut g, "q", 2)?;
    let invalid = KvVisibility {
        causal: true,
        left: Some(-2),
        right: None,
    };
    assert!(
        past.attention_with_options(
            &mut g.ops(),
            &q,
            nxrt_ir::state::KvAttentionOptions {
                visibility: invalid,
                ..Default::default()
            },
            None
        )
        .is_err()
    );
    let read = past.attention(&mut g.ops(), &q, None)?;
    g.output("out", &read)?;
    let graph = g.finish()?;
    let id = graph.value(graph.outputs()[0]).producer().unwrap();
    for (field, value) in [
        ("is_causal", Attribute::Int(2)),
        ("left_window_size", Attribute::Int(-2)),
        ("right_window_size", Attribute::Float(0.)),
        ("scale", Attribute::Float(f32::NAN)),
        ("scale", Attribute::Float(0.)),
        ("softcap", Attribute::Float(-1.)),
        ("softcap", Attribute::Float(f32::INFINITY)),
        ("softmax_precision", Attribute::Int(10)),
        ("softmax_precision", Attribute::Float(1.)),
        ("unrecognized", Attribute::Int(1)),
    ] {
        let mut bad = graph.clone();
        bad.node_mut(id)
            .attributes_mut()
            .insert(field.into(), value);
        let err = nxrt_ir::state::validate_native_schema(&bad).err().unwrap();
        assert!(err.contains(field), "{err}");
    }
    Ok(())
}

#[test]
fn kv_read_is_a_pure_pair_projection() -> Result<()> {
    use nxrt_ir::state::validate_native_schema;
    let mut g = builder();
    let state = g.kv_state_input("bank")?;
    let [k, v] = state.read(&mut g.ops())?;
    g.output("k", &k)?;
    g.output("v", &v)?;
    let graph = g.finish()?;
    let [key, value] = <[ValueId; 2]>::try_from(graph.outputs()).unwrap();
    let id = graph.value(key).producer().unwrap();
    let plan = inspect_kv(
        &graph,
        &[NativeKvInput {
            input: graph.inputs()[0],
            capacity: NonZeroUsize::new(8).unwrap(),
        }],
    )
    .unwrap();
    assert!(
        matches!(plan.operations(),[KvOp::Import {state,..},KvOp::Read {state:read,outputs}] if state==read && outputs==&[key,value])
    );
    let mut bad = graph.clone();
    bad.node_mut(id)
        .attributes_mut()
        .insert("is_causal".into(), nxrt_ir::Attribute::Int(1));
    assert!(validate_native_schema(&bad).is_err());
    for outputs in [
        vec![Some(key)],
        vec![Some(key), None],
        vec![Some(key), Some(value), None],
    ] {
        let mut bad = graph.clone();
        bad.set_node_outputs(id, outputs);
        assert!(validate_native_schema(&bad).is_err());
    }
    let mut bad = graph.clone();
    bad.value_mut(value).set_dtype(DataType::Int64);
    assert!(validate_native_schema(&bad).is_err());
    let mut bad = graph;
    bad.value_mut(key).set_shape(vec![1.into(); 3]);
    assert!(validate_native_schema(&bad).is_err());
    Ok(())
}

#[test]
fn score_output_requires_a_valid_mode_and_matching_geometry() -> Result<()> {
    use nxrt_ir::state::{KvScoreMode, validate_native_schema};
    let mut g = builder();
    let history = g.kv_state_input("past")?;
    let q = row(&mut g, "q", 2)?;
    let [ctx, scores] = history.attention_with_scores(
        &mut g.ops(),
        &q,
        Default::default(),
        None,
        KvScoreMode::Masked,
    )?;
    g.output("context", &ctx)?;
    g.output("scores", &scores)?;
    let graph = g.finish()?;
    let scores = graph.outputs()[1];
    let node = graph.value(scores).producer().unwrap();
    for invalid in [
        nxrt_ir::Attribute::Int(-1),
        nxrt_ir::Attribute::Int(4),
        nxrt_ir::Attribute::Float(2.),
    ] {
        let mut bad = graph.clone();
        bad.node_mut(node)
            .attributes_mut()
            .insert("qk_matmul_output_mode".into(), invalid);
        assert!(validate_native_schema(&bad).is_err());
    }
    let mut bad = graph;
    bad.value_mut(scores)
        .set_shape(vec![1.into(), 1.into(), 2.into(), 4.into()]);
    assert!(validate_native_schema(&bad).is_err());
    Ok(())
}

#[test]
fn per_key_bias_is_tied_to_the_read_version_through_tensor_export() -> Result<()> {
    use nxrt_ir::state::{KvAttentionOptions, KvBinding, KvVisibility, recognize_kv};
    let mut g = builder();
    let past = g.kv_state_input("past")?;
    let x = g.input(
        "rows",
        DataType::Float32,
        vec![1.into(), 1.into(), 3.into(), 2.into()],
    )?;
    let next = past.append(&mut g.ops(), &x, &x)?;
    let bias = crate::nn::LinearDistanceBias::new(vec![-0.5])?.for_history(&mut g.ops(), &next)?;
    let options = KvAttentionOptions {
        visibility: KvVisibility {
            causal: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let y = next.attention_with_options(&mut g.ops(), &x, options, Some(&bias))?;
    g.output("y", &y)?;
    g.kv_state_output("next", &next)?;
    let graph = g.finish()?;
    let input = graph.inputs()[0];
    let output = graph.outputs()[1];
    let capacity = NonZeroUsize::new(8).unwrap();
    let inputs = [NativeKvInput { input, capacity }];
    let node = |op: &str| {
        graph
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == op)
            .unwrap()
            .0
    };
    let attention = graph.node(node("KVAttention"));
    let mask = graph.value(attention.inputs()[2].unwrap());
    assert_eq!(&mask.tensor_shape().unwrap()[..3], &[Dim::Static(1); 3]);
    let mut wrong = graph.clone();
    wrong.replace_input(node("KVRead"), 0, Some(input));
    let err = inspect_kv(&wrong, &inputs).unwrap_err();
    assert!(err.contains("key axis"), "{err}");
    let mut wrong_axis = graph.clone();
    {
        let mut shape = wrong_axis.node_mut(node("Shape"));
        shape
            .attributes_mut()
            .insert("start".into(), nxrt_ir::Attribute::Int(1));
        shape
            .attributes_mut()
            .insert("end".into(), nxrt_ir::Attribute::Int(2));
    }
    assert!(inspect_kv(&wrong_axis, &inputs).is_err());
    let mut overridden = graph.clone();
    let step = graph.node(node("Range")).inputs()[2].unwrap();
    overridden.value_mut(step).set_name(Some("step".into()));
    overridden.add_input(step);
    assert!(inspect_kv(&overridden, &inputs).is_err());

    let export = lower_kv(graph, &inputs).unwrap();
    let binding = KvBinding {
        past: export.ports[&input],
        present: Some(export.ports[&output]),
        capacity,
    };
    let mut tensor = export.graph;
    assert!(recognize_kv(&tensor, &[binding]).is_some());
    let view = tensor
        .nodes()
        .iter()
        .find(|(_, n)| {
            n.op_type == "Identity" && n.inputs()[0] == Some(binding.present.unwrap()[0])
        })
        .unwrap()
        .0;
    tensor.replace_input(view, 0, Some(binding.past[0]));
    assert!(recognize_kv(&tensor, &[binding]).is_none());
    Ok(())
}

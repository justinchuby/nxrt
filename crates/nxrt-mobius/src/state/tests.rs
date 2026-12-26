use super::*;
use crate::builder::Limits;
use nxrt_ir::Graph;
use nxrt_loader::WeightStore;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use std::{num::NonZeroU64, sync::Arc};

mod bundle;
mod conformance;
mod native;
mod projection;
mod versions;

fn builder() -> GraphBuilder {
    GraphBuilder::new(Limits {
        max_nodes: 1000,
        max_inline_bytes: 4096,
    })
}

fn session(graph: Graph) -> InferenceSession {
    assert_eq!(graph.opset_imports().len(), 1);
    assert_eq!(graph.opset_import(""), Some(29));
    InferenceSession::builder()
        .model_graph(graph, Arc::new(WeightStore::new()))
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap()
}

fn spec() -> KvSpec {
    KvSpec {
        batch: 1.into(),
        heads: NonZeroUsize::new(1).unwrap(),
        key_width: NonZeroUsize::new(1).unwrap(),
        value_width: NonZeroUsize::new(1).unwrap(),
        capacity: NonZeroUsize::new(8).unwrap(),
    }
}

#[test]
fn append_once_two_readers_and_feedback_match_two_native_invocations() {
    let mut g = builder();
    let past = g.symbol("past").unwrap();
    let cache = g.kv_input("test.kv", 7, spec(), past).unwrap();
    let mut input = |name| g.input(name, DataType::Float32, vec![1.into(); 4]).unwrap();
    let (q0, q1, key, value) = (input("q0"), input("q1"), input("k"), input("v"));
    let mut op = g.ops();
    let next = op.kv_append(&cache, &key, &value).unwrap();
    let read0 = op.kv_attention(&q0, &next, None).unwrap();
    let read1 = op.kv_attention(&q1, &next, None).unwrap();
    g.output("read0", &read0).unwrap();
    g.output("read1", &read1).unwrap();
    g.kv_output(&cache, &next).unwrap();
    let component = g.finish_component().unwrap();
    let [group] = component.state_groups() else {
        panic!("expected exactly one state group")
    };
    assert_eq!(group.update, Some(StateUpdate::Append));
    assert_eq!(group.aliasing, StateAliasing::Forbidden);
    assert_eq!(
        group.ports.iter().map(|p| p.layer).collect::<Vec<_>>(),
        [Some(7), Some(7)]
    );
    assert_eq!(group.ports[0].maximum_extent, Some(8));
    assert_eq!(
        group.ports[0].initializer.as_ref().unwrap().contract.shape[2],
        TensorDimension::Fixed(0)
    );
    let (graph, _) = component.into_parts();
    let output_ids = graph.outputs();
    for read in &output_ids[..2] {
        let reader = graph.node(graph.value(*read).producer().unwrap());
        assert_eq!(reader.op_type, "Attention");
        assert_eq!(
            reader.inputs()[1..3],
            [Some(output_ids[2]), Some(output_ids[3])]
        );
    }
    let mut s = session(graph);
    let empty = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 1]).unwrap();
    let scalar = |x| Tensor::from_f32(&[1, 1, 1, 1], &[x]).unwrap();
    let run = |s: &mut InferenceSession, pk: &Tensor, pv: &Tensor, key, value| {
        s.run(&[
            ("past_key_values.7.key", pk),
            ("past_key_values.7.value", pv),
            ("q0", &scalar(0.)),
            ("q1", &scalar(3.0_f32.ln())),
            ("k", &scalar(key)),
            ("v", &scalar(value)),
        ])
        .unwrap()
    };
    let first = run(&mut s, &empty, &empty, 0., 2.);
    assert_eq!(first[0].to_vec_f32(), [2.]);
    assert_eq!(first[1].to_vec_f32(), [2.]);
    assert_eq!(first[2].to_vec_f32(), [0.]);
    assert_eq!(first[3].to_vec_f32(), [2.]);
    let second = run(&mut s, &first[2], &first[3], 1., 6.);
    assert_eq!(second[0].to_vec_f32(), [4.]);
    assert!((second[1].to_vec_f32()[0] - 5.).abs() < 1e-6);
    assert_eq!(second[2].to_vec_f32(), [0., 1.]);
    assert_eq!(second[3].to_vec_f32(), [2., 6.]);
}

#[test]
fn kv_causal_attention_matches_direct_attention_graph_and_checks_lineage() -> Result<()> {
    let build = |typed, window: Option<&SlidingWindowMask>, update| -> Result<_> {
        let mut g = builder();
        let tokens = g.symbol("tokens")?;
        let past = g.symbol("past")?;
        let declare = |g: &mut GraphBuilder, past| match update {
            KvUpdate::Append => g.kv_input("test.kv", 7, spec(), past),
            KvUpdate::UnboundedAppend => g.decoder_kv_input("test.kv", 7, spec(), past, false),
            KvUpdate::Local { roles } => g.local_kv_input("test.kv", 7, spec(), past, roles),
            KvUpdate::Indexed(_) => unreachable!("fixture declares only Attention feedback"),
        };
        let cache = declare(&mut g, past)?;
        let query = g.input("q", DataType::Float32, vec![1.into(), tokens, 2.into()])?;
        let key = g.input("k", DataType::Float32, vec![1.into(), tokens, 1.into()])?;
        let value = g.input("v", DataType::Float32, vec![1.into(), tokens, 1.into()])?;
        let total = g.symbol("total")?;
        let mask = g.input(
            "mask",
            DataType::Bool,
            vec![1.into(), 1.into(), 1.into(), total],
        )?;
        let mut attrs = vec![
            ("is_causal", Attribute::Int(1)),
            ("q_num_heads", Attribute::Int(2)),
            ("kv_num_heads", Attribute::Int(1)),
            ("scale", Attribute::Float(0.5)),
            ("qk_matmul_output_mode", Attribute::Int(2)),
        ];
        if let Some(window) = window {
            attrs.push(("left_window_size", Attribute::Int(window.left_extent())));
        }
        let (context, scores) = if typed {
            let mut other = builder();
            let other_past = other.symbol("past")?;
            let foreign = declare(&mut other, other_past)?;
            let qkv = [&query, &key, &value];
            let error = g
                .ops()
                .kv_causal_attention(&foreign, qkv, Some(&mask), &attrs, true, window)
                .unwrap_err();
            assert!(error.to_string().contains("different graph"));
            if matches!(update, KvUpdate::Local { .. }) {
                let error = g
                    .ops()
                    .kv_causal_attention(&cache, qkv, Some(&mask), &attrs, true, None)
                    .unwrap_err();
                assert!(error.to_string().contains("requires its attention window"));
            }
            let (context, next, scores) =
                g.ops()
                    .kv_causal_attention(&cache, qkv, Some(&mask), &attrs, true, window)?;
            g.kv_output(&cache, &next)?;
            (context, scores.expect("fourth Attention output"))
        } else {
            let [past_key, past_value] = cache.operands();
            let [context, key, value, scores] = g
                .ops()
                .onnx_multi(
                    "Attention",
                    4,
                    &[
                        (&query).into(),
                        (&key).into(),
                        (&value).into(),
                        (&mask).into(),
                        past_key.into(),
                        past_value.into(),
                    ],
                    &attrs,
                )?
                .try_into()
                .expect("context, present key/value and scores");
            let (key, value) = if matches!(update, KvUpdate::Local { .. }) {
                let window = window.expect("local reference requires a window");
                let mut op = g.ops();
                (
                    window.retain_cache(&mut op, &key)?,
                    window.retain_cache(&mut op, &value)?,
                )
            } else {
                (key, value)
            };
            g.kv_output(&cache, &cache.successor([key, value]))?;
            (context, scores)
        };
        g.output("context", &context)?;
        g.output("scores", &scores)?;
        Ok(g.finish_component()?.into_parts())
    };
    let encode =
        |graph: &Graph| nxrt_loader::encode_model(&nxrt_loader::Model::new(graph)).unwrap();
    // The mask window is intentionally wider than the cache's declared bound.
    let window = SlidingWindowMask::new(11)?;
    for (window, update) in [
        (None, KvUpdate::Append),
        (Some(&window), KvUpdate::Append),
        (Some(&window), KvUpdate::UnboundedAppend),
        (Some(&window), KvUpdate::Local { roles: true }),
        (Some(&window), KvUpdate::Local { roles: false }),
    ] {
        let (typed, typed_groups) = build(true, window, update)?;
        let (raw, raw_groups) = build(false, window, update)?;
        assert_eq!(typed_groups, raw_groups);
        assert_eq!(encode(&typed), encode(&raw));
    }
    Ok(())
}

#[test]
fn stream_outputs_follow_graph_lineage_and_allow_branches() -> Result<()> {
    let mut g = builder();
    let left = g.rng_input("left")?;
    let foreign = builder().rng_input("left")?;
    assert!(
        g.ops()
            .rng_draw(&foreign, &[4], RngDistribution::Raw)
            .is_err()
    );
    assert!(g.rng_output("invalid", &left).is_err());
    let (_, next) = g.ops().rng_draw(&left, &[4], RngDistribution::Raw)?;
    let (_, alternate) = g.ops().rng_draw(&left, &[5], RngDistribution::Raw)?;
    g.rng_output("one", &next)?;
    assert!(g.rng_output("again", &next).is_err());
    g.rng_output("two", &alternate)?;
    let graph = rng_projection(g);
    let mut s = session(graph);
    let seed = Tensor::zeros(DataType::Uint32, vec![6]).unwrap();
    let out = s.run(&[("left", &seed)]).unwrap();
    assert_eq!(out.len(), 2);
    for (tensor, count) in out.iter().zip([1u32, 2]) {
        assert_eq!(
            tensor.as_bytes(),
            [count, 0, 0, 0, 0, 0].map(u32::to_le_bytes).concat()
        );
    }
    Ok(())
}

// Keep the portable vector fixtures' public input names while exercising the
// native stream topology and the same projection used in fallback.
fn rng_projection(g: GraphBuilder) -> Graph {
    let (graph, groups) = g.finish_component().unwrap().into_parts();
    assert!(groups.is_empty());
    project_stream(graph)
}

fn project_stream(graph: Graph) -> Graph {
    let native = nxrt_ir::state::NativeStateGraph::new(graph, &[]).unwrap();
    let (id, spec) = native
        .graph()
        .inputs()
        .iter()
        .find_map(|&id| {
            native
                .plan()
                .schema()
                .bundle_spec(id)
                .map(|spec| (id, spec))
        })
        .unwrap();
    assert_eq!(spec.schema, "pkg.nxrt.philox4x32-10.v1");
    assert_eq!(
        spec.fields,
        [BundleField {
            name: "stream".into(),
            dtype: DataType::Uint32,
            shape: vec![6.into()],
        }]
    );
    let name = native.graph().value(id).name.clone();
    let mut lowered = native.lower().unwrap();
    lowered
        .graph
        .value_mut(lowered.bundle_ports[&id][0])
        .set_name(name);
    lowered.graph
}

#[test]
fn tensor_feedback_rejects_abandoned_edges() -> Result<()> {
    let mut g = builder();
    let past = g.symbol("past")?;
    let prior = g.indexer_history(
        StateNames {
            group: "right",
            input: "right",
            output: "next_right",
        },
        0,
        1.into(),
        past,
        NonZeroUsize::MIN,
        NonZeroUsize::new(8).unwrap(),
    )?;
    let keys = g.input("keys", DataType::Float32, vec![1.into(); 3])?;
    let next = g.ops().append_indexer_keys(&prior, &keys)?;
    g.output("result", next.keys())?;
    let Err(err) = g.finish_component() else {
        panic!("abandoned declaration accepted")
    };
    assert!(
        err.to_string()
            .contains("group \"right\" has no feedback producer")
    );
    Ok(())
}

#[test]
fn indexer_feedback_publishes_the_same_full_keys_consumed_by_the_graph() -> Result<()> {
    let mut g = builder();
    let past = g.symbol("past_tokens")?;
    let tokens = g.symbol("tokens")?;
    let mut declare = |group, input, output, layer| {
        g.indexer_history(
            StateNames {
                group,
                input,
                output,
            },
            layer,
            1.into(),
            past,
            NonZeroUsize::new(4).unwrap(),
            NonZeroUsize::new(8).unwrap(),
        )
    };
    let left = declare("indexer.0", "past_left", "present_left", 0)?;
    let right = declare("indexer.1", "past_right", "present_right", 1)?;
    let keys = g.input("keys", DataType::Float32, vec![1.into(), tokens, 4.into()])?;
    let mut op = g.ops();
    let left_next = op.append_indexer_keys(&left, &keys)?;
    let right_next = op.append_indexer_keys(&right, &keys)?;
    let read = op.unary("Neg", left_next.keys())?;
    g.output("read", &read)?;
    assert!(
        g.indexer_history_output(&right, &left_next)
            .unwrap_err()
            .to_string()
            .contains("same declaration")
    );
    g.indexer_history_output(&left, &left_next)?;
    g.indexer_history_output(&right, &right_next)?;

    let (graph, _) = g.finish_component()?.into_parts();
    let [past_left, _, keys] = graph.inputs() else {
        panic!("expected both declared histories and new keys")
    };
    let [read, present_left, _] = graph.outputs() else {
        panic!("expected the reader and both feedback outputs")
    };
    let read = graph.node(graph.value(*read).producer().unwrap());
    assert_eq!(read.inputs(), [Some(*present_left)]);
    let append = graph.node(graph.value(*present_left).producer().unwrap());
    assert_eq!(append.op_type, "Concat");
    assert_eq!(append.attr("axis").and_then(Attribute::as_int), Some(1));
    assert_eq!(append.inputs(), [Some(*past_left), Some(*keys)]);
    Ok(())
}

#[test]
fn audio_downsample_feedback_preserves_the_raw_tail_and_its_lineage() -> Result<()> {
    let mut g = builder();
    let input = g.input("samples", DataType::Float32, vec![1.into(); 4])?;
    let mut history = |group, input, output, layer, kernel| {
        g.audio_downsample_history_input(
            StateNames {
                group,
                input,
                output,
            },
            layer,
            1,
            1,
            kernel,
            2,
        )
    };
    let overlap = history("overlap", "past", "present", 0, 4)?;
    let empty = history("empty", "past_empty", "present_empty", 1, 2)?;
    let mut op = g.ops();
    let (combined, next) = op.audio_downsample_history(&overlap, &input)?;
    let (_, next_empty) = op.audio_downsample_history(&empty, &input)?;
    assert!(
        g.audio_downsample_history_output(&empty, &next)
            .unwrap_err()
            .to_string()
            .contains("same declaration")
    );
    g.output("combined", &combined)?;
    g.audio_downsample_history_output(&overlap, &next)?;
    g.audio_downsample_history_output(&empty, &next_empty)?;
    let (graph, _) = g.finish_component()?.into_parts();
    let output = session(graph)
        .run(&[
            (
                "samples",
                &Tensor::from_f32(&[1, 1, 1, 1], &[-0.0]).unwrap(),
            ),
            (
                "past",
                &Tensor::from_f32(&[1, 1, 1, 2], &[1.5, -2.25]).unwrap(),
            ),
            (
                "past_empty",
                &Tensor::zeros(DataType::Float32, vec![1, 1, 1, 0]).unwrap(),
            ),
        ])
        .unwrap();
    assert_eq!(output[0].to_vec_f32(), [1.5, -2.25, -0.0]);
    assert_eq!(
        output[1]
            .try_as_slice_f32()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [(-2.25_f32).to_bits(), (-0.0_f32).to_bits()]
    );
    assert_eq!(output[2].shape, [1, 1, 1, 0]);
    Ok(())
}

#[test]
fn kv_guard_rejects_update_larger_than_bound_or_mismatched_tuple() {
    let mut g = builder();
    let past = g.symbol("past").unwrap();
    let cache = g.kv_input("bounded", 0, spec(), past).unwrap();
    let k = g
        .input(
            "long_key",
            DataType::Float32,
            [1, 1, 9, 1].map(Dim::from).to_vec(),
        )
        .unwrap();
    let v = g
        .input("short_value", DataType::Float32, vec![1.into(); 4])
        .unwrap();
    assert!(
        g.ops()
            .kv_append(&cache, &k, &v)
            .unwrap_err()
            .to_string()
            .contains("equal, positive")
    );
    assert!(
        g.ops()
            .kv_append(&cache, &k, &k)
            .unwrap_err()
            .to_string()
            .contains("exceeds capacity 8")
    );
}

#[test]
fn ordinary_component_has_no_state_domain_and_rng_has_no_kv_plan() {
    let mut plain = builder();
    let x = plain.input("x", DataType::Int64, vec![]).unwrap();
    plain.output("y", &x).unwrap();
    let foreign = builder().input("x", DataType::Int64, vec![]).unwrap();
    let plain = plain.finish_component().unwrap();
    assert!(plain.state_groups().is_empty());
    assert_eq!(plain.graph().opset_imports().len(), 1);
    assert_eq!(plain.port_name(&x).unwrap(), "x");
    assert!(
        plain
            .port_name(&foreign)
            .unwrap_err()
            .to_string()
            .contains("another graph")
    );
    let mut stateful = builder();
    let state = stateful.rng_input("seed_state").unwrap();
    let (samples, next) = stateful
        .ops()
        .rng_draw(&state, &[4], RngDistribution::Raw)
        .unwrap();
    stateful.output("draw", &samples).unwrap();
    stateful.rng_output("next", &next).unwrap();
    assert!(
        stateful
            .finish_component()
            .unwrap()
            .kv_plan()
            .unwrap()
            .is_none()
    );
}

#[test]
fn explicit_philox_feedback_matches_raw_vectors_and_split_is_order_independent() {
    let mut g = builder();
    let state = g.rng_input("state").unwrap();
    let (samples, next) = g
        .ops()
        .rng_draw(&state, &[4], RngDistribution::Raw)
        .unwrap();
    g.output("samples", &samples).unwrap();
    g.rng_output("next", &next).unwrap();
    let graph = rng_projection(g);
    assert!(
        !graph
            .nodes()
            .values()
            .any(|n| n.op_type.starts_with("Random"))
    );
    let mut s = session(graph);
    let seed = PhiloxSeed::new(0);
    let a = NonZeroU64::new(42).unwrap();
    let b = NonZeroU64::new(1 << 48).unwrap();
    let split = seed.split(&[a, b]).unwrap();
    assert_eq!(seed.split(&[b, a]).unwrap(), [split[1], split[0]]);
    assert!(
        seed.split(&[a, a])
            .unwrap_err()
            .to_string()
            .contains("duplicate Philox stream label")
    );
    let run = |s: &mut InferenceSession, words: [u32; 6]| {
        let input = Tensor::from_raw(
            DataType::Uint32,
            vec![6],
            &words.map(u32::to_le_bytes).concat(),
        )
        .unwrap();
        s.run(&[("state", &input)]).unwrap()
    };
    let words = |t: &Tensor| {
        t.as_bytes()
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    // Random123 tests/kat_vectors pins zero and all-ones inputs for Philox4x32-10.
    let first = run(&mut s, seed.root());
    assert_eq!(
        words(&first[0]),
        [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
    );
    assert_eq!(words(&first[1]), [1, 0, 0, 0, 0, 0]);
    let second = s.run(&[("state", &first[1])]).unwrap();
    assert_eq!(
        words(&second[0]),
        [0xf8e4cca4, 0x5cb200db, 0xb1a574eb, 0x097eff67]
    );
    assert_eq!(words(&second[1]), [2, 0, 0, 0, 0, 0]);
    let max = run(&mut s, [u32::MAX; 6]);
    assert_eq!(
        words(&max[0]),
        [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]
    );
    assert_eq!(
        words(&max[1]),
        [0, 0, u32::MAX, u32::MAX, u32::MAX, u32::MAX]
    );
    let child_a = run(&mut s, split[0]);
    let child_b = run(&mut s, split[1]);
    assert_ne!(words(&child_a[0]), words(&child_b[0]));
    assert_eq!(words(&run(&mut s, split[0])[0]), words(&child_a[0]));
}

#[test]
fn dense_cache_validates_source_layer_capacity_and_transient_lifetime() -> Result<()> {
    let mut g = builder();
    let past = g.symbol("past")?;
    let cache = g.kv_input("history", 3, spec(), past)?;
    assert!(!cache.check_dense_layer(&g.ops(), 3, spec())?);
    let wrong = KvSpec {
        capacity: NonZeroUsize::MIN,
        ..spec()
    };
    for (layer, expected) in [(2, spec()), (3, wrong)] {
        let error = cache
            .check_dense_layer(&g.ops(), layer, expected)
            .unwrap_err();
        assert!(error.to_string().contains("lowering context"), "{error}");
    }
    let a = g.input("a", DataType::Float32, vec![1.into(); 4])?;
    let b = g.input("b", DataType::Float32, vec![1.into(); 4])?;
    let bad = g.input("bad", DataType::Float32, vec![2.into(); 4])?;
    assert!(g.ops().transient_kv(a.clone(), bad).is_err());
    let temporary = g.ops().transient_kv(a, b)?;
    assert!(!temporary.check_dense_layer(&g.ops(), 3, spec())?);
    let error = g.kv_output(&cache, &temporary).unwrap_err();
    assert!(error.to_string().contains("transient KV"), "{error}");
    assert!(
        temporary
            .check_dense_layer(&builder().ops(), 3, spec())
            .is_err()
    );
    Ok(())
}

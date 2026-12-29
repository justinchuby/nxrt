//! Immutable, independently evaluated state. The graph never owns a sequence.
use super::*;
use nxrt_ir::state::KvWrite;

const HEADS: usize = 2;
const Q_HEADS: usize = 4;
const D: usize = 2;
const DV: usize = 3;
const CAP: usize = 64;

struct History {
    rows: usize,
    key: Vec<f32>,
    value: Vec<f32>,
}

impl History {
    fn random(rows: usize, seed: &mut u32) -> Self {
        let mut data = |width| {
            (0..HEADS * rows * width)
                .map(|_| {
                    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((*seed >> 24) as f32 - 128.) / 64.
                })
                .collect()
        };
        Self {
            rows,
            key: data(D),
            value: data(DV),
        }
    }

    fn append(&self, step: &Self) -> Self {
        let join = |a: &[f32], b: &[f32], width| {
            let mut data = Vec::new();
            for h in 0..HEADS {
                data.extend_from_slice(&a[h * self.rows * width..(h + 1) * self.rows * width]);
                data.extend_from_slice(&b[h * step.rows * width..(h + 1) * step.rows * width]);
            }
            data
        };
        Self {
            rows: self.rows + step.rows,
            key: join(&self.key, &step.key, D),
            value: join(&self.value, &step.value, DV),
        }
    }

    fn read(&self, queries: &[f32], causal: bool) -> Vec<f32> {
        let u = queries.len() / (Q_HEADS * D);
        let mut output = vec![];
        for (row, q) in queries.chunks_exact(D).enumerate() {
            let h = (row / u) / (Q_HEADS / HEADS);
            let visible = if causal {
                self.rows - u + row % u + 1
            } else {
                self.rows
            };
            let scores = (0..visible)
                .map(|j| {
                    let k = (h * self.rows + j) * D;
                    (q.iter()
                        .enumerate()
                        .map(|(d, x)| f64::from(*x) * f64::from(self.key[k + d]))
                        .sum::<f64>()
                        / (D as f64).sqrt())
                    .exp()
                })
                .collect::<Vec<_>>();
            let z = scores.iter().sum::<f64>();
            for d in 0..DV {
                output.push(
                    (scores
                        .iter()
                        .enumerate()
                        .map(|(j, s)| s * f64::from(self.value[(h * self.rows + j) * DV + d]))
                        .sum::<f64>()
                        / z) as f32,
                );
            }
        }
        output
    }
    fn tensors(&self) -> [Tensor; 2] {
        [
            Tensor::from_f32(&[1, HEADS, self.rows, D], &self.key).unwrap(),
            Tensor::from_f32(&[1, HEADS, self.rows, DV], &self.value).unwrap(),
        ]
    }
}

// The discarded candidate, the published child and a reader of their common
// parent are all live. A destructive append would corrupt at least one result.
fn branch_graph(old_reader: bool) -> Result<Graph> {
    let mut g = builder();
    let p = g.symbol("past")?;
    let t = g.symbol("tokens")?;
    let u = g.symbol("queries")?;
    let nz = |n| NonZeroUsize::new(n).unwrap();
    let cache = g.kv_input(
        "kv",
        0,
        KvSpec {
            batch: 1.into(),
            heads: nz(HEADS),
            key_width: nz(D),
            value_width: nz(DV),
            capacity: nz(CAP),
        },
        p,
    )?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), Q_HEADS.into(), u, D.into()],
    )?;
    let mut step = |name, width: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), HEADS.into(), t, width.into()],
        )
    };
    let ka = step("ka", D)?;
    let va = step("va", DV)?;
    let kb = step("kb", D)?;
    let vb = step("vb", DV)?;
    let a = g.ops().kv_append(&cache, &ka, &va)?;
    let b = g.ops().kv_append(&cache, &kb, &vb)?;
    let r1 = g.ops().kv_attention(&q, &a, None)?;
    let r2 = g.ops().kv_attention(&q, &b, None)?;
    g.output("a", &r1)?;
    g.output("b", &r2)?;
    if old_reader {
        let mask = g.input("visible", DataType::Bool, vec![1.into(), 1.into(), u, p])?;
        let old = g.ops().kv_attention(&q, &cache, Some(&mask))?;
        g.output("old", &old)?;
    }
    g.kv_output(&cache, &b)?;
    Ok(g.finish_component()?.into_parts().0)
}

fn check_branches(graph: Graph, old_reader: bool) {
    let mut s = session(graph.clone());
    let binding = feedback(&graph);
    let mut guarded = InferenceSession::builder()
        .device(DevicePreference::Cpu)
        .build_kv_graph(graph, Arc::new(WeightStore::new()), &[binding])
        .unwrap();
    let mut seed = 19;
    for (p, t, u) in [
        (0, 1, 1),
        (1, 2, 1),
        (7, 3, 2),
        (15, 2, 3),
        (16, 1, 2),
        (31, 4, 3),
        (61, 3, 1),
    ] {
        if old_reader && p < u {
            continue;
        }
        let parent = History::random(p, &mut seed);
        let a = History::random(t, &mut seed);
        let b = History::random(t, &mut seed);
        let q = History::random(u * Q_HEADS / HEADS, &mut seed).key;
        let query = Tensor::from_f32(&[1, Q_HEADS, u, D], &q).unwrap();
        let [pk, pv] = parent.tensors();
        let [ka, va] = a.tensors();
        let [kb, vb] = b.tensors();
        let mut inputs = vec![
            ("past_key_values.0.key", &pk),
            ("past_key_values.0.value", &pv),
            ("q", &query),
            ("ka", &ka),
            ("va", &va),
            ("kb", &kb),
            ("vb", &vb),
        ];
        let mask;
        if old_reader {
            let bits = (0..u * p)
                .map(|i| u8::from(i % p <= p - u + i / p))
                .collect::<Vec<_>>();
            mask = Tensor::from_raw(DataType::Bool, vec![1, 1, u, p], &bits).unwrap();
            inputs.push(("visible", &mask));
        }
        let aa = parent.append(&a);
        let bb = parent.append(&b);
        let mut expected = vec![aa.read(&q, false), bb.read(&q, false)];
        if old_reader {
            expected.push(parent.read(&q, true));
        }
        for result in [s.run(&inputs), guarded.run(&inputs), guarded.run(&inputs)] {
            let result = result.unwrap();
            assert_eq!(result.len(), expected.len() + 2);
            for (actual, want) in result.iter().zip(&expected) {
                assert_eq!(actual.shape, [1, Q_HEADS, u, DV]);
                for (x, y) in actual.to_vec_f32().iter().zip(want) {
                    assert!((x - y).abs() < 2e-5, "P={p}, T={t}, U={u}: {x} vs {y}");
                }
            }
            assert_eq!(result[expected.len()].to_vec_f32(), bb.key);
            assert_eq!(result[expected.len() + 1].to_vec_f32(), bb.value);
            assert_eq!(pk.to_vec_f32(), parent.key);
            assert_eq!(pv.to_vec_f32(), parent.value);
        }
    }
}

#[test]
fn append_forks_and_old_readers_match_immutable_reference() -> Result<()> {
    for old in [false, true] {
        check_branches(branch_graph(old)?, old);
    }
    Ok(())
}

#[test]
fn standard_onnx_roundtrip_retains_branch_versions() -> Result<()> {
    for old in [false, true] {
        let graph = branch_graph(old)?;
        let names = |g: &Graph| {
            g.inputs()
                .iter()
                .chain(g.outputs())
                .map(|&id| g.value(id).name.clone())
                .collect::<Vec<_>>()
        };
        let expected = names(&graph);
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
        let loaded = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
        let portable = loaded;
        let plan = nxrt_ir::state::recognize_kv(&portable, &[feedback(&portable)]).unwrap();
        assert_eq!(plan.operations().len(), 5 + usize::from(old));
        assert_eq!(names(&portable), expected);
        assert!(portable.nodes().values().all(|n| n.is_default_domain()));
        check_branches(portable, old);
    }
    Ok(())
}

#[test]
fn recognition_rejects_bad_types_and_head_geometry() -> Result<()> {
    use nxrt_ir::state::recognize_kv;
    let graph = branch_graph(false)?;
    let binding = feedback(&graph);
    let mut wrong = graph.clone();
    wrong.value_mut(graph.inputs()[2]).set_dim(1, 3.into());
    assert!(recognize_kv(&wrong, &[binding]).is_none());
    let mut wrong = graph.clone();
    wrong
        .value_mut(binding.past[0])
        .set_dtype(DataType::Float16);
    assert!(recognize_kv(&wrong, &[binding]).is_none());
    Ok(())
}

#[test]
fn stale_port_ids_cannot_claim_an_effect() -> Result<()> {
    let graph = branch_graph(false)?;
    let mut binding = feedback(&graph);
    binding.past[0] = nxrt_ir::ValueId(9999);
    assert!(nxrt_ir::state::recognize_kv(&graph, &[binding]).is_none());
    Ok(())
}

#[test]
fn guarded_session_rejects_invalid_bindings_and_retries_from_same_parent() -> Result<()> {
    let g = branch_graph(true)?;
    let mut session = InferenceSession::builder()
        .device(DevicePreference::Cpu)
        .build_kv_graph(g.clone(), Arc::new(WeightStore::new()), &[feedback(&g)])
        .unwrap();
    assert_eq!(session.plan().operations().len(), 6);
    let mut seed = 1;
    let [ka, va] = History::random(1, &mut seed).tensors();
    let [kb, vb] = History::random(1, &mut seed).tensors();
    let q = Tensor::zeros(DataType::Float32, vec![1, Q_HEADS, 1, D]).unwrap();
    let mut run = |p, visible, count, scoped: bool| {
        let [k, v] = History::random(p, &mut 11).tensors();
        let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, p], &vec![visible; p]).unwrap();
        let feeds = [
            ("past_key_values.0.key", &k),
            ("past_key_values.0.value", &v),
            ("ka", &ka),
            ("va", &va),
            ("kb", &kb),
            ("vb", &vb),
            ("q", &q),
            ("visible", &mask),
            ("q", &q),
        ];
        let output = if scoped {
            let views = feeds.map(|(name, t)| (name, t.borrow_host().unwrap()));
            session.run(nxrt_session::state::StateInputs::ScopedHost(
                &views[..count],
            ))
        } else {
            session.run(&feeds[..count])
        };
        output.map(|v| v[0].to_vec_f32()).map_err(|e| e.to_string())
    };
    let before = run(2, 1, 8, false).unwrap();
    assert_eq!(before, run(2, 1, 8, true).unwrap());
    for (p, visible, count, reason) in [
        (2, 2, 8, "0 or 1"),
        (CAP, 1, 8, "capacity"),
        (2, 1, 7, "missing binding"),
        (2, 1, 9, "duplicate"),
        (0, 1, 8, "nonempty"),
    ] {
        for scoped in [false, true] {
            let err = run(p, visible, count, scoped).unwrap_err();
            assert!(err.contains(reason), "{err}");
        }
    }
    assert_eq!(before, run(2, 1, 8, true).unwrap());
    assert_eq!(before, run(2, 1, 8, false).unwrap());
    Ok(())
}

fn feedback(g: &Graph) -> nxrt_ir::state::KvBinding {
    nxrt_ir::state::KvBinding {
        past: g.inputs()[..2].try_into().unwrap(),
        present: Some(g.outputs()[g.outputs().len() - 2..].try_into().unwrap()),
        capacity: NonZeroUsize::new(CAP).unwrap(),
    }
}

#[test]
fn signed_axes_preserve_sibling_versions_and_the_published_pair() -> Result<()> {
    use nxrt_ir::state::recognize_kv;
    let mut g = branch_graph(true)?;
    let binding = feedback(&g);
    let reference = recognize_kv(&g, &[binding]).unwrap();
    let [k, v] = binding
        .present
        .unwrap()
        .map(|id| g.value(id).producer().unwrap());
    for id in [k, v] {
        g.node_mut(id)
            .attributes_mut()
            .insert("axis".into(), nxrt_ir::Attribute::Int(-2));
        let plan = recognize_kv(&g, &[binding]).expect("rank-four sequence axis");
        assert_eq!(plan.operations(), reference.operations());
        assert!(plan.source_operations().eq(reference.source_operations()));
    }
    check_branches(g.clone(), true);
    for axis in [-1, -3, -6, i64::MIN] {
        g.node_mut(k)
            .attributes_mut()
            .insert("axis".into(), nxrt_ir::Attribute::Int(axis));
        assert!(recognize_kv(&g, &[binding]).is_none());
    }
    Ok(())
}

#[test]
fn portable_recognition_is_structural_and_never_rewrites_on_miss() -> Result<()> {
    use nxrt_ir::state::recognize_kv;
    let mut g = branch_graph(true)?;
    let binding = feedback(&g);
    g.value_mut(binding.past[0])
        .set_name(Some("unrelated".into()));
    let plan = recognize_kv(&g, &[binding]).unwrap();
    assert_eq!(plan.operations().len(), 6);
    // Both branches are direct appends. Only the second is published.
    let direct = plan.direct_appends().collect::<Vec<_>>();
    assert_eq!(direct.len(), 2);
    assert!(direct.iter().any(|(_, _, inputs)| *inputs == ["ka", "va"]));
    assert!(direct.contains(&(
        nxrt_ir::state::KvSource::Tensors(binding.past),
        nxrt_ir::state::KvSource::Tensors(binding.present.unwrap()),
        ["kb", "vb"],
    )));
    let mut swapped = binding;
    swapped.present.as_mut().unwrap().swap(0, 1);
    assert!(recognize_kv(&g, &[swapped]).is_none());
    let id = g.value(binding.present.unwrap()[0]).producer().unwrap();
    g.node_mut(id)
        .attributes_mut()
        .insert("axis".into(), nxrt_ir::Attribute::Int(1));
    let bytes = |g: &Graph| nxrt_loader::encode_model(&nxrt_loader::Model::new(g)).unwrap();
    let original = bytes(&g);
    assert!(recognize_kv(&g, &[binding]).is_none());
    assert_eq!(bytes(&g), original);
    g.node_mut(id)
        .attributes_mut()
        .insert("axis".into(), nxrt_ir::Attribute::Int(2));
    let reader = *g.consumers(binding.present.unwrap()[0]).first().unwrap();
    g.node_mut(reader)
        .attributes_mut()
        .insert("is_causal".into(), nxrt_ir::Attribute::Int(1));
    // A standalone reader of the Concat result has no past *operands*.
    // Its first query aligns to key zero even though this bank just grew.
    let original = bytes(&g);
    let proof = recognize_kv(&g, &[binding]).unwrap();
    assert!(proof.operations().iter().any(|op| matches!(op,
        nxrt_ir::state::KvOp::Attention {
            alignment: nxrt_ir::state::KvAlignment::Start, output, ..
        } if Some(*output) == g.node(reader).outputs()[0])));
    assert_eq!(bytes(&g), original);
    g.node_mut(reader)
        .attributes_mut()
        .insert("is_causal".into(), nxrt_ir::Attribute::Int(2));
    assert!(recognize_kv(&g, &[binding]).is_none());
    Ok(())
}

#[test]
fn feedback_adds_no_nodes_to_the_construction_budget() -> Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 2,
        max_inline_bytes: 0,
    });
    let p = g.symbol("past")?;
    let cache = g.kv_input("kv", 0, spec(), p)?;
    let k = g.input("key", DataType::Float32, vec![1.into(); 4])?;
    let v = g.input("value", DataType::Float32, vec![1.into(); 4])?;
    let next = g.ops().kv_append(&cache, &k, &v)?;
    g.kv_output(&cache, &next)?;
    assert_eq!(g.finish_component()?.graph().num_nodes(), 2);
    Ok(())
}

#[test]
fn repeated_signatures_do_not_cache_payloads_or_bypass_length_checks() -> Result<()> {
    let graph = branch_graph(false)?;
    let mut s = InferenceSession::builder()
        .device(DevicePreference::Cpu)
        .build_kv_graph(
            graph.clone(),
            Arc::new(WeightStore::new()),
            &[feedback(&graph)],
        )
        .unwrap();
    let q = Tensor::zeros(DataType::Float32, vec![1, Q_HEADS, 1, D]).unwrap();
    let mut run = |p, mut seed| {
        let [pk, pv] = History::random(p, &mut 17).tensors();
        let [k, v] = History::random(1, &mut seed).tensors();
        s.run(&[
            ("past_key_values.0.key", &pk),
            ("past_key_values.0.value", &pv),
            ("ka", &k),
            ("va", &v),
            ("kb", &k),
            ("vb", &v),
            ("q", &q),
        ])
        .map(|out| out[3].to_vec_f32())
        .map_err(|e| e.to_string())
    };
    let first = run(1, 42).unwrap();
    assert_ne!(run(1, 43).unwrap(), first);
    assert!(run(CAP, 43).unwrap_err().contains("capacity"));
    assert_eq!(run(1, 42).unwrap(), first);
    Ok(())
}

#[test]
fn attention_past_present_preserves_query_alignment() -> Result<()> {
    use nxrt_ir::state::{KvOp, recognize_kv};
    let mut g = builder();
    let p = g.symbol("prefix")?;
    let mut port = |name, len| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), 1.into(), len, 1.into()],
        )
    };
    let pk = port("in_a", p)?;
    let pv = port("in_b", p)?;
    let query = port("q", 2.into())?;
    let step_k = port("k", 2.into())?;
    let step_v = port("v", 2.into())?;
    let ports = g.ops().onnx_multi(
        "Attention",
        3,
        &[
            (&query).into(),
            (&step_k).into(),
            (&step_v).into(),
            Input::Missing,
            (&pk).into(),
            (&pv).into(),
        ],
        &[],
    )?;
    for (name, port) in ["y", "out_a", "out_b"].into_iter().zip(&ports) {
        g.output(name, port)?;
    }
    let mut graph = g.finish()?;
    let binding = feedback(&graph);
    let id = graph.value(binding.present.unwrap()[0]).producer().unwrap();
    graph
        .node_mut(id)
        .attributes_mut()
        .insert("is_causal".into(), nxrt_ir::Attribute::Int(1));
    // End alignment is exact when Q and the step tensors have equal row counts.
    let proof = recognize_kv(&graph, &[binding]).expect("causal step");
    assert!(
        matches!(proof.operations().last(),Some(KvOp::Attention{options,..}) if options.visibility.causal)
    );
    let mut shifted = graph.clone();
    let q = shifted.node(id).inputs()[0].unwrap();
    let mut shape = shifted.value(q).tensor_shape().unwrap().clone();
    shape[2] = 1.into();
    shifted.value_mut(q).set_shape(shape.clone());
    let y = shifted.node(id).outputs()[0].unwrap();
    shifted.value_mut(y).set_shape(shape);
    let proof = recognize_kv(&shifted, &[binding]).expect("past-aligned read");
    assert!(matches!(
        proof.operations().last(),
        Some(KvOp::Attention {
            alignment: nxrt_ir::state::KvAlignment::AfterPast,
            ..
        })
    ));
    graph.node_mut(id).attributes_mut().remove("is_causal");
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
    let loaded = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
    let binding = feedback(&loaded);
    let mut plain = session(graph);
    let mut s = InferenceSession::builder()
        .device(DevicePreference::Cpu)
        .build_kv_graph(loaded, Arc::new(WeightStore::new()), &[binding])
        .unwrap();
    assert!(
        matches!(s.plan().operations(),[KvOp::Import{..},KvOp::Update{write:KvWrite::Append,next,..},KvOp::Attention{state,..}] if next==state)
    );
    let input = |data: &[f32]| Tensor::from_f32(&[1, 1, data.len(), 1], data).unwrap();
    let feeds = [
        ("in_a", &input(&[1.])),
        ("in_b", &input(&[5.])),
        ("q", &input(&[0., 0.])),
        ("k", &input(&[2., 3.])),
        ("v", &input(&[7., 9.])),
    ];
    let out = s.run(&feeds).unwrap();
    let expected = plain.run(&feeds).unwrap();
    assert_eq!(out.len(), 3);
    for (a, b) in out.iter().zip(&expected) {
        assert_eq!(a.shape, b.shape);
        assert_eq!(a.as_bytes(), b.as_bytes());
    }
    assert_eq!(out[1].to_vec_f32(), [1., 2., 3.]);
    assert_eq!(out[2].to_vec_f32(), [5., 7., 9.]);
    for y in out[0].to_vec_f32() {
        assert!((y - 7.).abs() < 1e-5);
    }
    Ok(())
}

#[test]
fn ordinary_session_rejects_retired_state_revision() -> Result<()> {
    let mut graph = branch_graph(false)?;
    let id = graph
        .value(feedback(&graph).present.unwrap()[0])
        .producer()
        .unwrap();
    graph.set_opset_import(nxrt_ir::state::DOMAIN, 1);
    graph.node_mut(id).set_domain(nxrt_ir::state::DOMAIN);
    graph.node_mut(id).set_version(Some(1));
    graph.node_mut(id).set_op_type("KVImport");
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
    let cpu = || InferenceSession::builder().device(DevicePreference::Cpu);
    for result in [
        cpu()
            .model_graph(graph, Arc::new(WeightStore::new()))
            .build(),
        cpu().model_bytes(bytes).build(),
    ] {
        let err = result.err().expect("unknown writer must fail");
        assert!(err.to_string().contains("pkg.nxrt.state opset 1"), "{err}");
    }
    Ok(())
}

#[test]
fn reject_lossy_session_overrides() -> Result<()> {
    use nxrt_session::{DecodePrecision, SessionError};
    let cpu = || InferenceSession::builder().device(DevicePreference::Cpu);
    let graph = branch_graph(false)?;
    let result = cpu()
        .decode_precision(DecodePrecision::Fp16)
        .build_kv_graph(
            graph.clone(),
            Arc::new(WeightStore::new()),
            &[feedback(&graph)],
        );
    assert!(matches!(
        result,
        Err(SessionError::UnsupportedExecutionState { .. })
    ));
    Ok(())
}

#[test]
fn all_declared_groups_must_match_their_own_parent_and_capacity() -> Result<()> {
    use nxrt_ir::state::{KvBinding, recognize_kv};
    let graph = || -> Result<Graph> {
        let mut g = builder();
        let p = g.symbol("a_len")?;
        let s = g.symbol("b_len")?;
        let a = g.kv_input("a", 0, spec(), p)?;
        let b = g.kv_input(
            "b",
            1,
            KvSpec {
                capacity: NonZeroUsize::new(2).unwrap(),
                ..spec()
            },
            s,
        )?;
        let mut row = |name| g.input(name, DataType::Float32, vec![1.into(); 4]);
        let q = row("q")?;
        let k = row("k")?;
        let v = row("v")?;
        let a1 = g.ops().kv_append(&a, &k, &v)?;
        let b1 = g.ops().kv_append(&b, &v, &k)?;
        let ya = g.ops().kv_attention(&q, &a1, None)?;
        let yb = g.ops().kv_attention(&q, &b1, None)?;
        g.output("read_a", &ya)?;
        g.output("read_b", &yb)?;
        g.kv_output(&a, &a1)?;
        g.kv_output(&b, &b1)?;
        Ok(g.finish_component()?.into_parts().0)
    };
    let portable = graph()?;
    let pair = |i: usize, capacity| KvBinding {
        past: portable.inputs()[i..i + 2].try_into().unwrap(),
        present: Some(portable.outputs()[i + 2..i + 4].try_into().unwrap()),
        capacity: NonZeroUsize::new(capacity).unwrap(),
    };
    let a = pair(0, 8);
    let b = pair(2, 2);
    assert!(recognize_kv(&portable, &[]).is_none());
    assert!(recognize_kv(&portable, &[a, a]).is_none());
    assert!(
        recognize_kv(
            &portable,
            &[
                a,
                KvBinding {
                    present: a.present,
                    ..b
                }
            ]
        )
        .is_none()
    );
    assert!(
        recognize_kv(
            &portable,
            &[
                KvBinding {
                    present: b.present,
                    ..a
                },
                KvBinding {
                    present: a.present,
                    ..b
                }
            ]
        )
        .is_none()
    );
    let cpu = || InferenceSession::builder().device(DevicePreference::Cpu);
    let weights = || Arc::new(WeightStore::new());
    let f = |xs: &[f32]| Tensor::from_f32(&[1, 1, xs.len(), 1], xs).unwrap();
    let mut session = cpu().build_kv_graph(portable, weights(), &[b, a]).unwrap();
    {
        assert_eq!(session.plan().operations().len(), 6);
        let mut run = |other: &[f32]| {
            session
                .run(&[
                    ("past_key_values.0.key", &f(&[1., 2.])),
                    ("past_key_values.0.value", &f(&[4., 8.])),
                    ("past_key_values.1.key", &f(other)),
                    ("past_key_values.1.value", &f(other)),
                    ("q", &f(&[0.])),
                    ("k", &f(&[3.])),
                    ("v", &f(&[6.])),
                ])
                .map_err(|e| e.to_string())
        };
        let before = run(&[1.]).unwrap();
        assert_eq!(before[0].to_vec_f32(), [6.]);
        assert_eq!(before[1].to_vec_f32(), [2.]);
        assert_eq!(before[2].to_vec_f32(), [1., 2., 3.]);
        assert_eq!(before[3].to_vec_f32(), [4., 8., 6.]);
        assert_eq!(before[4].to_vec_f32(), [1., 6.]);
        assert_eq!(before[5].to_vec_f32(), [1., 3.]);
        assert!(run(&[1., 2.]).unwrap_err().contains("capacity"));
        for (a, b) in before.iter().zip(run(&[1.]).unwrap()) {
            assert_eq!(a.as_bytes(), b.as_bytes());
        }
    }
    Ok(())
}

#[test]
fn feedback_proves_every_append_even_without_an_attention_reader() -> Result<()> {
    use nxrt_ir::state::{KvOp, recognize_kv};
    for read in [false, true] {
        let mut g = builder();
        let p = g.symbol("past")?;
        let parent = g.kv_input("kv", 0, spec(), p)?;
        let mut row = |name| g.input(name, DataType::Float32, vec![1.into(); 4]);
        let (k1, v1, k2, v2) = (row("k1")?, row("v1")?, row("k2")?, row("v2")?);
        let a = g.ops().kv_append(&parent, &k1, &v1)?;
        let b = g.ops().kv_append(&a, &k2, &v2)?;
        if read {
            let y = g.ops().kv_attention(&k2, &b, None)?;
            g.output("context", &y)?;
        }
        g.kv_output(&parent, &b)?;
        let portable = g.finish_component()?;
        let plan = portable.kv_plan()?.unwrap();
        let feedback = portable.kv_feedback()?;
        let mut graph = portable.into_parts().0;
        let recovered = recognize_kv(&graph, &feedback).unwrap();
        assert_eq!(recovered.operations().len(), plan.operations().len());
        assert!(matches!(recovered.operations(),
            [KvOp::Import{..}, KvOp::Update{write:KvWrite::Append,next,..}, KvOp::Update{write:KvWrite::Append,past,..}, rest @ ..]
                if next == past && rest.len() == usize::from(read)));
        let mut s = InferenceSession::builder()
            .device(DevicePreference::Cpu)
            .build_kv_graph(graph.clone(), Arc::new(WeightStore::new()), &feedback)
            .unwrap();
        let t = |x: &[f32]| Tensor::from_f32(&[1, 1, x.len(), 1], x).unwrap();
        {
            let mut run = |p: usize| {
                s.run(&[
                    ("past_key_values.0.key", &t(&vec![1.; p])),
                    ("past_key_values.0.value", &t(&vec![2.; p])),
                    ("k1", &t(&[3.])),
                    ("v1", &t(&[4.])),
                    ("k2", &t(&[0.])),
                    ("v2", &t(&[6.])),
                ])
                .map_err(|e| e.to_string())
            };
            let out = run(1).unwrap();
            if read {
                assert!((out[0].to_vec_f32()[0] - 4.).abs() < 1e-5);
            }
            assert_eq!(out[out.len() - 2].to_vec_f32(), [1., 3., 0.]);
            assert_eq!(out[out.len() - 1].to_vec_f32(), [2., 4., 6.]);
            assert!(run(7).err().unwrap().contains("capacity"));
            assert!(run(6).is_ok());
        }
        // The outer pair still looks valid when an inner append is wrong.
        let last = graph
            .value(feedback[0].present.unwrap()[1])
            .producer()
            .unwrap();
        let mid = graph.node(last).inputs()[0].unwrap();
        let first = graph.value(mid).producer().unwrap();
        graph
            .node_mut(first)
            .attributes_mut()
            .insert("axis".into(), nxrt_ir::Attribute::Int(1));
        assert!(recognize_kv(&graph, &feedback).is_none());
    }
    Ok(())
}

#[test]
fn decoder_can_borrow_encoder_kv_and_update_its_own_pair() -> Result<()> {
    use nxrt_ir::state::{KvBinding, KvOp, KvRowRegion, recognize_kv};
    let mut g = builder();
    let past = g.symbol("past")?;
    let cache = g.kv_input("decoder", 0, spec(), past)?;
    let n = g.symbol("source")?;
    let bank = vec![1.into(), 1.into(), n, 1.into()];
    let key = g.input("a", DataType::Float32, bank.clone())?;
    let value = g.input("b", DataType::Float32, bank)?;
    let q = g.input("query", DataType::Float32, vec![1.into(); 4])?;
    let row = g.input("row", DataType::Float32, vec![1.into(); 4])?;
    let mut op = g.ops();
    let encoder = op.read_only_kv(&key, &value)?;
    let context = op.kv_cross_attention(&q, &encoder, None)?;
    let extra = op.add(&value, &value)?;
    let child = op.kv_append(&cache, &q, &row)?;
    let y = op.kv_attention(&q, &child, None)?;
    g.output("context", &context)?;
    g.output("extra", &extra)?;
    g.output("y", &y)?;
    g.kv_output(&cache, &child)?;
    let graph = g.finish_component()?.into_parts().0;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
    let loaded = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
    let writer = feedback(&loaded);
    let reader = KvBinding {
        past: loaded.inputs()[2..4].try_into().unwrap(),
        present: None,
        capacity: NonZeroUsize::new(2).unwrap(),
    };
    assert!(KvRowRegion::probe(&loaded, writer).is_none());
    for bindings in [[reader, writer], [writer, reader]] {
        let plan = recognize_kv(&loaded, &bindings).unwrap();
        assert_eq!(plan.operations().len(), 5);
        assert_eq!(
            plan.operations()
                .iter()
                .filter(|op| matches!(op, KvOp::Update { .. }))
                .count(),
            1
        );
        assert!(
            plan.validate_feedback(&[("a", "context"), ("b", "extra")])
                .is_err()
        );
    }
    let mut guarded = InferenceSession::builder()
        .device(DevicePreference::Cpu)
        .build_kv_graph(loaded, Arc::new(WeightStore::new()), &[reader, writer])
        .unwrap();
    let mut plain = session(graph);
    let data = |xs: &[f32]| Tensor::from_f32(&[1, 1, xs.len(), 1], xs).unwrap();
    let mut past = [data(&[]), data(&[])];
    for (step, expected) in [(2., 2.), (8., 5.)] {
        for len in [0, 3, 2] {
            let feeds = [
                ("past_key_values.0.key", &past[0]),
                ("past_key_values.0.value", &past[1]),
                ("a", &data(&[0.; 3][..len])),
                ("b", &data(&[3., 9., 6.][..len])),
                ("query", &data(&[0.])),
                ("row", &data(&[step])),
            ];
            if len != 2 {
                assert!(guarded.run(&feeds).is_err());
                continue;
            }
            let outputs = guarded.run(&feeds).unwrap();
            let control = plain.run(&feeds).unwrap();
            assert_eq!(outputs.len(), 5);
            for (a, b) in outputs.iter().zip(&control) {
                assert_eq!(a.shape, b.shape);
                assert_eq!(a.as_bytes(), b.as_bytes());
            }
            assert_eq!(outputs[0].to_vec_f32(), [6.]);
            assert_eq!(outputs[1].to_vec_f32(), [6., 18.]);
            assert_eq!(outputs[2].to_vec_f32(), [expected]);
            past = [outputs[3].clone(), outputs[4].clone()];
        }
    }
    assert_eq!(past[1].to_vec_f32(), [2., 8.]);
    Ok(())
}

#[test]
fn read_only_proof_never_skips_a_cast_or_an_append() -> Result<()> {
    use nxrt_ir::state::{KvBinding, recognize_kv};
    let graph = branch_graph(true)?;
    assert!(
        recognize_kv(
            &graph,
            &[KvBinding {
                present: None,
                ..feedback(&graph)
            }]
        )
        .is_none()
    );

    let mut g = builder();
    let mut port = |name| g.input(name, DataType::Float32, vec![1.into(); 4]);
    let key = port("k")?;
    let value = port("v")?;
    let q = port("q")?;
    let mut op = g.ops();
    let narrow = op.cast(&key, DataType::Float16)?;
    let rounded = op.cast(&narrow, DataType::Float32)?;
    let bank = op.read_only_kv(&rounded, &value)?;
    let y = op.kv_cross_attention(&q, &bank, None)?;
    g.output("y", &y)?;
    let graph = g.finish()?;
    let binding = KvBinding {
        past: graph.inputs()[..2].try_into().unwrap(),
        present: None,
        capacity: NonZeroUsize::MIN,
    };
    assert!(recognize_kv(&graph, &[binding]).is_none());
    Ok(())
}

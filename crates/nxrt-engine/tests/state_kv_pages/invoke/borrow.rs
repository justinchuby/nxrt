//! Read an encoder bank, the incoming decoder history and its successor.
//! Each reader must observe its own length, regardless of graph order.
use super::*;
use nxrt_ir::state::{NativeKvInput, NativeStateGraph};
use nxrt_session::state::{SlotBinding, StateSlots, TensorKvBinding};

fn graph(split: bool) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 0,
    });
    let bank = g.kv_state_input("source")?;
    let past = g.kv_state_input("target")?;
    let t = g.symbol("rows")?;
    let shape = vec![1.into(), 1.into(), t, 2.into()];
    let k = g.input("k", DataType::Float32, shape.clone())?;
    let v = g.input("v", DataType::Float32, shape)?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), t, 2.into()],
    )?;
    // Retain the shared-query case and also test a single-row borrow
    // next to a chunked successor of that very same history.
    let (read, width) = if split {
        let q = g.input(
            "read",
            DataType::Float32,
            vec![1.into(), 2.into(), 1.into(), 2.into()],
        )?;
        (q, 1.into())
    } else {
        (q.clone(), t)
    };
    let visible = g.input(
        "visible",
        DataType::Bool,
        vec![1.into(), 1.into(), width, 3.into()],
    )?;
    let mut op = g.ops();
    let next = past.append(&mut op, &k, &v)?;
    let new = next.attention(&mut op, &q, None)?;
    let cross = bank.attention(&mut op, &read, Some(&visible))?;
    let old = past.attention(&mut op, &read, None)?;
    g.output("cross", &cross)?;
    g.output("old", &old)?;
    g.kv_state_output("next", &next)?;
    g.output("new", &new)?;
    Ok(g.finish()?)
}

fn open(source: KvOwner, target: KvOwner, paired: bool) -> anyhow::Result<InvocationSession> {
    build(graph(false)?, source, target, paired)
}

fn build(
    g: Graph,
    source: KvOwner,
    target: KvOwner,
    paired: bool,
) -> anyhow::Result<InvocationSession> {
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    if !paired {
        return Ok(InvocationSession::new(
            g,
            weights,
            cpu()?,
            &[("source", source), ("target", target)],
        )?);
    }
    let (a, b, c) = (g.inputs()[0], g.inputs()[1], g.outputs()[2]);
    let flat = NativeStateGraph::new(
        g,
        &[
            NativeKvInput {
                input: a,
                capacity: source.capacity(),
            },
            NativeKvInput {
                input: b,
                capacity: target.capacity(),
            },
        ],
    )
    .and_then(|n| n.lower())
    .map_err(anyhow::Error::msg)?;
    Ok(InvocationSession::from_tensor_kv(
        flat.graph,
        weights,
        cpu()?,
        &[
            TensorKvBinding {
                input: "target",
                past: flat.kv_ports[&b],
                present: Some(("next", flat.kv_ports[&c])),
                owner: target,
            },
            TensorKvBinding {
                input: "source",
                past: flat.kv_ports[&a],
                present: None,
                owner: source,
            },
        ],
    )?)
}

#[test]
fn parent_and_successor_bind_different_query_counts_on_both_ingress_paths() -> anyhow::Result<()> {
    for paired in [false, true] {
        // This store can lend a single row but cannot serve chunk queries.
        let single = Arc::new(StoreCounts::default());
        let chunks = StoreCounts::chunks();
        let source = KvOwner::with_store(3.try_into()?, single.observe(pool(2)?));
        let target = KvOwner::with_store(6.try_into()?, chunks.observe(pool(4)?));
        let mut s = build(graph(true)?, source, target, paired)?;
        assert!(s.row_provider().is_some());
        let zeros = |heads, len| Tensor::zeros(DataType::Float32, vec![1, heads, len, 2]);
        let bank = s.initial(
            "source",
            [
                zeros(1, 3)?,
                Tensor::from_f32(&[1, 1, 3, 2], &[1., 2., 3., 4., 5., 6.])?,
            ],
        )?;
        let past = s.initial(
            "target",
            [zeros(1, 1)?, Tensor::from_f32(&[1, 1, 1, 2], &[2., 4.])?],
        )?;
        let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 3], &[0, 0, 1])?;
        let v = Tensor::from_f32(&[1, 1, 2, 2], &[8., 10., 14., 16.])?;
        let out = s.invoke(
            &[
                ("k", &zeros(1, 2)?),
                ("v", &v),
                ("q", &zeros(2, 2)?),
                ("read", &zeros(2, 1)?),
                ("visible", &mask),
            ],
            &[("source", &bank), ("target", &past)],
        )?;
        assert!(!s.has_tensor_projection());
        assert_eq!(out.tensor("old")?.to_vec_f32(), [2., 4., 2., 4.]);
        assert_eq!(out.tensor("cross")?.to_vec_f32(), [5., 6., 5., 6.]);
        let new = out.tensor("new")?;
        assert_eq!(new.shape, [1, 2, 2, 2]);
        for (a, b) in new.to_vec_f32().into_iter().zip([8., 10.].repeat(4)) {
            assert!((a - b).abs() < 2e-5);
        }
        assert_eq!(single.calls(), (1, 0, 0));
        assert_eq!(chunks.calls(), (1, 0, 1));
        assert_eq!((single.reads(), chunks.reads()), (1, 1));
    }
    Ok(())
}

#[test]
fn a_chunk_reads_both_parent_and_successor_with_distinct_mask_rows() -> anyhow::Result<()> {
    let counts = StoreCounts::chunks();
    let bank_store = pool(2)?;
    let write_store = pool(4)?;
    let source = KvOwner::with_store(3.try_into()?, counts.observe(bank_store.clone()));
    let target = KvOwner::with_store(5.try_into()?, counts.observe(write_store.clone()));
    check_chunk(&counts, source, target)?;
    // Two invocations, two query heads. Cross visibility selects 1 + 2
    // rows. The decoder reads one old and three new rows for each query.
    assert_eq!(bank_store.invocation_bytes_read(), 2 * 2 * (1 + 2) * 16);
    assert_eq!(
        write_store.invocation_bytes_read(),
        2 * 2 * 2 * (1 + 3) * 16
    );
    Ok(())
}

#[test]
fn contiguous_readers_respect_their_own_extents() -> anyhow::Result<()> {
    let (bank, books) = contiguous(5, 2 * 5 * 16);
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(5.try_into()?, counts.observe(bank.clone()));
    check_chunk(&counts, owner.clone(), owner)?;
    assert_eq!(
        bank.invocation_bytes_read(),
        2 * 2 * (1 + 2 + 2 * (1 + 3)) * 16
    );
    assert_eq!(bank.fork_bytes_copied(), 0);
    assert_eq!(books.used(Tier::Host), 0);
    Ok(())
}

fn check_chunk(counts: &StoreCounts, source: KvOwner, target: KvOwner) -> anyhow::Result<()> {
    let mut native = open(source.clone(), target.clone(), false)?;
    let mut paired = open(source, target, true)?;
    let bank = native.initial(
        "source",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, 3, 2])?,
            Tensor::from_f32(&[1, 1, 3, 2], &[1., 2., 3., 4., 5., 6.])?,
        ],
    )?;
    let prior = native.initial(
        "target",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?,
            Tensor::from_f32(&[1, 1, 1, 2], &[2., 4.])?,
        ],
    )?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 2, 2])?;
    let k = Tensor::zeros(DataType::Float32, vec![1, 1, 2, 2])?;
    let v = Tensor::from_f32(&[1, 1, 2, 2], &[8., 10., 14., 16.])?;
    let masks = Tensor::from_raw(DataType::Bool, vec![1, 1, 2, 3], &[0, 0, 1, 1, 1, 0])?;
    for s in [&mut native, &mut paired] {
        let result = s.invoke(
            &[("q", &q), ("k", &k), ("v", &v), ("visible", &masks)],
            &[("source", &bank), ("target", &prior)],
        )?;
        assert!(!s.has_tensor_projection());
        for (name, expected) in [
            ("cross", [5., 6., 2., 3.]),
            ("old", [2., 4., 2., 4.]),
            ("new", [8., 10., 8., 10.]),
        ] {
            let tensor = result.tensor(name)?;
            assert_eq!(tensor.shape, [1, 2, 2, 2]);
            for (actual, want) in tensor.to_vec_f32().iter().zip(expected.repeat(2)) {
                assert!((actual - want).abs() < 2e-5, "{name}: {actual} vs {want}");
            }
        }
    }
    assert_eq!(counts.calls(), (2, 0, 2));
    assert_eq!(counts.reads(), 4);
    Ok(())
}

#[test]
fn immutable_bank_survives_a_private_append_and_rollback() -> anyhow::Result<()> {
    // The source is at capacity and occupies every available page.
    let pool_source = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        2,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(1, 2, 3)],
        2,
    ))?;
    let counts = Arc::new(StoreCounts::default());
    let source = KvOwner::with_store(3.try_into()?, counts.observe(pool_source.clone()));
    let target = KvOwner::with_store(6.try_into()?, counts.observe(pool(8)?));
    let native = open(source.clone(), target.clone(), false)?;
    let paired = open(source, target, true)?;
    let bank = native.initial(
        "source",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, 3, 2])?,
            Tensor::from_f32(&[1, 1, 3, 3], &[1., 2., 3., 99., 99., 99., 3., 4., 5.])?,
        ],
    )?;
    let prior = native.initial(
        "target",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?,
            Tensor::from_f32(&[1, 1, 1, 2], &[2., 4.])?,
        ],
    )?;
    let head = StateSlots::start(&[("encoder", bank), ("decoder", prior)])?;
    let base = head.pin()?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    let k = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?;
    let v = Tensor::from_f32(&k.shape, &[6., 10.])?;
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 3], &[1, 0, 1])?;
    let malformed = Tensor::from_raw(DataType::Bool, mask.shape.clone(), &[0, 2, 1])?;
    for session in [native, paired] {
        assert!(session.row_provider().is_some());
        let mut bound = session.bind_slots(&[
            SlotBinding {
                slot: "encoder",
                input: "source",
                successor: None,
            },
            SlotBinding {
                slot: "decoder",
                input: "target",
                successor: Some("next"),
            },
        ])?;
        let branch = base.fork();
        let version = branch.version()?;
        let mut run = |m: &Tensor| -> anyhow::Result<_> {
            Ok(bound.stage(
                branch.reserve(&version)?,
                &[("q", &q), ("k", &k), ("v", &v), ("visible", m)],
            )?)
        };
        let (i, e, a) = counts.calls();
        let reads = counts.reads();
        assert!(run(&malformed).is_err());
        assert_eq!(counts.calls(), (i, e, a));
        assert_eq!(counts.reads(), reads);
        let pending = run(&mask)?;
        let outputs = pending.inspect()?;
        assert_eq!(
            outputs["old"].as_tensor().unwrap().to_vec_f32(),
            [2., 4., 2., 4.]
        );
        assert_eq!(
            outputs["new"].as_tensor().unwrap().to_vec_f32(),
            [4., 7., 4., 7.]
        );
        assert_eq!(
            outputs["cross"].as_tensor().unwrap().to_vec_f32(),
            [2., 3., 4., 2., 3., 4.]
        );
        drop(pending);
        assert_eq!(branch.version()?, version);
        assert_eq!(counts.calls(), (i, e, a + 1));
        assert_eq!(counts.reads(), reads + 2);
        let committed = run(&mask)?.publish()?;
        assert_eq!(committed.state.get().get("decoder")?.history()?.length, 2);
        assert_eq!(committed.state.get().get("encoder")?.history()?.length, 3);
        assert_eq!(counts.calls(), (i, e, a + 2));
        assert_eq!(counts.reads(), reads + 4);
        assert_eq!(pool_source.live_page_counts()?, (2, 0));
        assert!(!bound.session().has_tensor_projection());
    }
    assert_eq!(base.get().get("decoder")?.history()?.length, 1);
    Ok(())
}

#[test]
fn sibling_appends_share_only_the_immutable_prefix() -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 6,
        max_inline_bytes: 0,
    });
    let root = g.kv_state_input("kv_tensor_0")?;
    let [k, x, y, q] = ["k", "x", "y", "q"].map(|name| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), 1.into(), 1.into(), 2.into()],
        )
        .unwrap()
    });
    let mut op = g.ops();
    let left = root.append(&mut op, &k, &x)?;
    let right = root.append(&mut op, &k, &y)?;
    let r = right.attention(&mut op, &q, None)?;
    let l = left.attention(&mut op, &q, None)?;
    g.kv_state_output("left", &left)?;
    g.output("r", &r)?;
    g.output("l", &l)?;
    g.kv_state_output("right", &right)?;
    let counts = Arc::new(StoreCounts::default());
    let store = pool(3)?;
    let owner = KvOwner::with_store(2.try_into()?, counts.observe(store.clone()));
    let mut s = session(g.finish()?, cpu()?, &owner)?;
    assert!(s.row_provider().is_some());
    let row = |v| Tensor::from_f32(&[1, 1, 1, 2], &[v, v]);
    let parent = s.initial("kv_tensor_0", [row(0.)?, row(2.)?])?;
    let result = s.invoke(
        &[
            ("q", &row(0.)?),
            ("k", &row(1.)?),
            ("x", &row(4.)?),
            ("y", &row(8.)?),
        ],
        &[("kv_tensor_0", &parent)],
    )?;
    assert_eq!(counts.calls(), (1, 0, 2));
    assert_eq!(result.tensor("r")?.to_vec_f32(), [5., 5.]);
    assert_eq!(result.tensor("l")?.to_vec_f32(), [3., 3.]);
    assert_eq!(
        result.state("right")?.export()?[1].to_vec_f32(),
        [2., 2., 8., 8.]
    );
    assert_eq!(
        result.state("left")?.export()?[1].to_vec_f32(),
        [2., 2., 4., 4.]
    );
    assert_eq!(parent.export()?[1].to_vec_f32(), [2., 2.]);
    drop(result);
    assert_eq!(store.live_page_counts()?, (1, 0));
    Ok(())
}

#[test]
fn sibling_appends_align_causal_queries_to_their_own_widths() -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 4,
        max_inline_bytes: 0,
    });
    let past = g.kv_state_input("kv_tensor_0")?;
    for (n, k, v, state, ctx) in [(1usize, "x", "a", "left", "l"), (2, "y", "b", "right", "r")] {
        let shape = vec![1.into(), 1.into(), n.into(), 2.into()];
        let qk = g.input(k, DataType::Float32, shape.clone())?;
        let value = g.input(v, DataType::Float32, shape)?;
        let next = past.append(&mut g.ops(), &qk, &value)?;
        let mut options = nxrt_ir::state::KvAttentionOptions::default();
        options.visibility.causal = true;
        let y = next.attention_with_options(&mut g.ops(), &qk, options, None)?;
        g.kv_state_output(state, &next)?;
        g.output(ctx, &y)?;
    }
    let graph = g.finish()?;
    // Q and K are zero. With causal visibility each row sees just its own
    // branch through the current position, including the borrowed prefix.
    let zeros = |n| Tensor::zeros(DataType::Float32, vec![1, 1, n, 2]);
    let counts = StoreCounts::chunks();
    let capacity = 3.try_into()?;
    for (paged, owner) in [
        (
            true,
            KvOwner::with_store(capacity, counts.observe(pool(4)?)),
        ),
        (false, KvOwner::dense(capacity)),
    ] {
        let mut s = session(graph.clone(), cpu()?, &owner)?;
        let parent = s.initial(
            "kv_tensor_0",
            [zeros(1)?, Tensor::from_f32(&[1, 1, 1, 2], &[2., 2.])?],
        )?;
        let a = Tensor::from_f32(&[1, 1, 1, 2], &[4., 4.])?;
        let b = Tensor::from_f32(&[1, 1, 2, 2], &[8., 8., 14., 14.])?;
        let result = s.invoke(
            &[("x", &zeros(1)?), ("a", &a), ("y", &zeros(2)?), ("b", &b)],
            &[("kv_tensor_0", &parent)],
        )?;
        assert_eq!(s.has_tensor_projection(), !paged);
        assert_eq!(result.state("left")?.history()?.length, 2);
        assert_eq!(result.state("right")?.history()?.length, 3);
        assert_eq!(result.tensor("l")?.to_vec_f32(), [3., 3.]);
        let r = result.tensor("r")?;
        assert_eq!(r.shape, [1, 1, 2, 2]);
        for (actual, expected) in r.to_vec_f32().into_iter().zip([5., 5., 8., 8.]) {
            assert!((actual - expected).abs() < 2e-5);
        }
    }
    assert_eq!(counts.calls(), (1, 0, 2));
    Ok(())
}

// Equal logits make each answer the exact mean of the allowed V rows.
// Read the incoming bank and the successor in the same invocation.
#[test]
fn implicit_windows_align_to_each_version_without_a_mask_port() -> anyhow::Result<()> {
    use nxrt_ir::state::KvVisibility;
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 5,
        max_inline_bytes: 0,
    });
    let past = g.kv_state_input("kv_tensor_0")?;
    let mut input = |name| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), 1.into(), 3.into(), 2.into()],
        )
    };
    let q = input("q")?;
    let k = input("k")?;
    let v = input("v")?;
    let next = past.append(&mut g.ops(), &k, &v)?;
    let causal = KvVisibility {
        causal: true,
        ..Default::default()
    };
    for (name, state, rule) in [
        ("parent", &past, causal),
        ("full", &next, causal),
        (
            "recent",
            &next,
            KvVisibility {
                left: Some(1),
                ..causal
            },
        ),
        (
            "ahead",
            &next,
            KvVisibility {
                causal: false,
                left: Some(0),
                right: Some(1),
            },
        ),
    ] {
        let y = state.attention_with_options(
            &mut g.ops(),
            &q,
            nxrt_ir::state::KvAttentionOptions {
                visibility: rule,
                ..Default::default()
            },
            None,
        )?;
        g.output(name, &y)?;
    }
    g.kv_state_output("next", &next)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    let graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    assert_eq!(graph.inputs().len(), 4);
    let counts = StoreCounts::chunks();
    let capacity = 8.try_into()?;
    for (paged, owner) in [
        (
            true,
            KvOwner::with_store(capacity, counts.observe(pool(5)?)),
        ),
        (false, KvOwner::dense(capacity)),
    ] {
        let mut s = session(graph.clone(), cpu()?, &owner)?;
        let prior = s.initial(
            "kv_tensor_0",
            [
                Tensor::zeros(DataType::Float32, vec![1, 1, 2, 2])?,
                Tensor::from_f32(&[1, 1, 2, 2], &[2., 2., 4., 4.])?,
            ],
        )?;
        let zero = Tensor::zeros(DataType::Float32, vec![1, 1, 3, 2])?;
        let v = Tensor::from_f32(&[1, 1, 3, 2], &[6., 6., 8., 8., 10., 10.])?;
        let result = s.invoke(
            &[("q", &zero), ("k", &zero), ("v", &v)],
            &[("kv_tensor_0", &prior)],
        )?;
        assert_eq!(s.has_tensor_projection(), !paged);
        for (name, expected) in [
            ("parent", [0., 2., 3.]),
            ("full", [4., 5., 6.]),
            ("recent", [5., 7., 9.]),
            ("ahead", [7., 9., 10.]),
        ] {
            let values = result.tensor(name)?.to_vec_f32();
            for (pair, want) in values.chunks_exact(2).zip(expected) {
                assert!(
                    pair.iter().all(|x| (x - want).abs() < 1e-5),
                    "{name} paged={paged}: {values:?}"
                );
            }
        }
        assert_eq!(result.state("next")?.history()?.length, 5);
    }
    assert_eq!(counts.exported_bytes(), 0);
    Ok(())
}

#[test]
fn explicit_mask_can_narrow_but_never_expand_the_window() -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let state = g.kv_state_input("kv_tensor_0")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 1.into(), 3.into(), 2.into()],
    )?;
    let mask = g.input(
        "mask",
        DataType::Bool,
        vec![1.into(), 1.into(), 3.into(), 3.into()],
    )?;
    let rule = nxrt_ir::state::KvVisibility {
        causal: true,
        left: Some(1),
        right: None,
    };
    let y = state.attention_with_options(
        &mut g.ops(),
        &q,
        nxrt_ir::state::KvAttentionOptions {
            visibility: rule,
            ..Default::default()
        },
        Some(&mask),
    )?;
    g.output("y", &y)?;
    let graph = g.finish()?;
    let counts = StoreCounts::chunks();
    let capacity = 8.try_into()?;
    for owner in [
        KvOwner::with_store(capacity, counts.observe(pool(3)?)),
        KvOwner::dense(capacity),
    ] {
        let mut s = session(graph.clone(), cpu()?, &owner)?;
        let q = Tensor::zeros(DataType::Float32, vec![1, 1, 3, 2])?;
        let history = s.initial(
            "kv_tensor_0",
            [
                q.clone(),
                Tensor::from_f32(&[1, 1, 3, 2], &[2., 2., 4., 4., 6., 6.])?,
            ],
        )?;
        // Future only, first only, then all keys (the first has aged out).
        for (mask, expected) in [
            ([0, 1, 1, 1, 0, 0, 1, 1, 1], [0., 0., 2., 2., 5., 5.]),
            ([0; 9], [0.; 6]),
        ] {
            let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 3, 3], &mask)?;
            let out = s.invoke(&[("q", &q), ("mask", &mask)], &[("kv_tensor_0", &history)])?;
            assert_eq!(out.tensor("y")?.to_vec_f32(), expected);
        }
    }
    assert_eq!(counts.exported_bytes(), 0);
    Ok(())
}

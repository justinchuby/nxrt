//! A custom score function is ordinary tensor dataflow over one SSA version.
use super::*;
use nxrt_ir::state::KvHistory;

fn graph(append: bool) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 7,
        max_inline_bytes: 0,
    });
    let prior = g.kv_state_input("kv_tensor_0")?;
    let [pk, pv] = prior.read(&mut g.ops())?;
    g.output("old_k", &pk)?;
    g.output("old_v", &pv)?;
    if append {
        let key = g.input(
            "k",
            DataType::Float32,
            vec![1.into(), 1.into(), 1.into(), 2.into()],
        )?;
        let value = g.input(
            "v",
            DataType::Float32,
            vec![1.into(), 1.into(), 1.into(), 3.into()],
        )?;
        let next = prior.append(&mut g.ops(), &key, &value)?;
        let [k, v] = next.read(&mut g.ops())?;
        // Deliberately non-softmax and reuse the step key as a query.
        let kt = g.ops().transpose(&k, &[0, 1, 3, 2])?;
        let scores = g.ops().matmul(&key, &kt)?;
        let positive = g.ops().unary("Relu", &scores)?;
        let y = g.ops().matmul(&positive, &v)?;
        g.output("scores", &scores)?;
        g.output("y", &y)?;
        g.kv_state_output("next", &next)?;
    }
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

#[test]
fn custom_reader_observes_only_its_version_across_pages() -> anyhow::Result<()> {
    let counts = StoreCounts::chunks();
    let cap = 8.try_into()?;
    let store = limited_pool(12, nxrt_kv::LayerTensorConfig::with_widths(1, 2, 3))?;
    for owner in [
        KvOwner::dense(cap),
        KvOwner::with_store(cap, counts.observe(store)),
    ] {
        let mut s = session(graph(true)?, cpu()?, &owner)?;
        let keys = [1., 0., -1., 0., 2., 1.];
        let vals = [1., 2., 3., 4., 5., 6., 7., 8., 9.];
        let prior = s.initial(
            "kv_tensor_0",
            [
                Tensor::from_f32(&[1, 1, 3, 2], &keys)?,
                Tensor::from_f32(&[1, 1, 3, 3], &vals)?,
            ],
        )?;
        let step = Tensor::from_f32(&[1, 1, 1, 3], &[10., 11., 12.])?;
        for (sign, scores, expected) in [
            (1., [1., -1., 2., 1.], [25., 29., 33.]),
            (-1., [-1., 1., -2., 1.], [14., 16., 18.]),
        ] {
            let k = Tensor::from_f32(&[1, 1, 1, 2], &[sign, 0.])?;
            let out = s.invoke(&[("k", &k), ("v", &step)], &[("kv_tensor_0", &prior)])?;
            assert!(s.has_tensor_projection());
            assert_eq!(out.tensor("old_k")?.to_vec_f32(), keys);
            assert_eq!(out.tensor("old_v")?.to_vec_f32(), vals);
            assert_eq!(out.tensor("scores")?.to_vec_f32(), scores);
            assert_eq!(out.tensor("y")?.to_vec_f32(), expected);
            assert_eq!(out.state("next")?.history()?.length, 4);
            assert_eq!(prior.history()?.length, 3);
        }
    }
    // Only one paged export per invocation despite the two read sites.
    assert_eq!(counts.exported_bytes(), 2 * 3 * (2 + 3) * 4);
    Ok(())
}

#[test]
fn read_only_empty_history_keeps_both_widths() -> anyhow::Result<()> {
    let owner = KvOwner::dense(4.try_into()?);
    let mut s = session(graph(false)?, cpu()?, &owner)?;
    let x = s.empty_with(
        "kv_tensor_0",
        KvHistory {
            batch: 1,
            heads: 2,
            length: 0,
            key_width: 2,
            value_width: 3,
        },
    )?;
    let y = s.invoke(&[], &[("kv_tensor_0", &x)])?;
    assert_eq!(y.tensor("old_k")?.shape, [1, 2, 0, 2]);
    assert_eq!(y.tensor("old_v")?.shape, [1, 2, 0, 3]);
    Ok(())
}

#[test]
fn declared_read_length_is_checked_before_page_export() -> anyhow::Result<()> {
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(4)?));
    let mut graph = graph(false)?;
    for id in graph.outputs().to_vec() {
        graph
            .value_mut(id)
            .set_shape(vec![1.into(), 1.into(), 2.into(), 2.into()]);
    }
    let mut s = session(graph, cpu()?, &owner)?;
    let row = Tensor::from_f32(&[1, 1, 1, 2], &[1., 2.])?;
    let short = s.initial("kv_tensor_0", [row.clone(), row])?;
    assert!(s.invoke(&[], &[("kv_tensor_0", &short)]).is_err());
    assert_eq!(counts.calls(), (1, 0, 0));

    // The unused side is absent from private feeds but still participates
    // in the original schema. Its length alone must reject a short input.
    for selected in 0..2 {
        let mut graph = fields_graph(&[("kv_tensor_0", "chosen", selected)])?;
        let read = graph
            .nodes()
            .values()
            .find(|node| node.op_type == "KVRead")
            .unwrap();
        let unused = read.outputs()[1 - selected].unwrap();
        graph
            .value_mut(unused)
            .set_shape(vec![1.into(), 1.into(), 2.into(), 2.into()]);
        let mut s = session(graph, cpu()?, &owner)?;
        assert!(s.invoke(&[], &[("kv_tensor_0", &short)]).is_err());
    }
    assert_eq!(counts.calls(), (1, 0, 0));
    Ok(())
}

#[test]
fn if_can_capture_only_the_dynamic_value_side_of_a_read() -> anyhow::Result<()> {
    let builder = || {
        GraphBuilder::new(Limits {
            max_nodes: 8,
            max_inline_bytes: 0,
        })
    };
    let arm = || -> anyhow::Result<GraphBuilder> {
        let mut b = builder();
        let shape = ["batch", "heads", "length", "width"]
            .into_iter()
            .map(|name| b.symbol(name))
            .collect::<Result<Vec<_>, _>>()?;
        let rows = b.input("rows", DataType::Float32, shape)?;
        let dims = b.ops().unary("Shape", &rows)?;
        b.output("dims", &dims)?;
        Ok(b)
    };
    let mut g = builder();
    let prior = g.kv_state_input("kv_tensor_0")?;
    let condition = g.input("values", DataType::Bool, vec![])?;
    let [k, v] = prior.read(&mut g.ops())?;
    let result = g
        .ops()
        .tensor_if(&condition, (arm()?, &[&v]), (arm()?, &[&k]))?;
    g.output("shape", &result[0])?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    let graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    let store = limited_pool(12, nxrt_kv::LayerTensorConfig::with_widths(1, 2, 3))?;
    let cap = 8.try_into()?;
    for owner in [
        KvOwner::dense(cap),
        KvOwner::with_store(cap, Arc::new(store)),
    ] {
        let mut s = session(graph.clone(), cpu()?, &owner)?;
        for n in [1, 3] {
            let prior = s.initial(
                "kv_tensor_0",
                [
                    Tensor::zeros(DataType::Float32, vec![1, 1, n, 2])?,
                    Tensor::zeros(DataType::Float32, vec![1, 1, n, 3])?,
                ],
            )?;
            for (values, width) in [(true, 3), (false, 2)] {
                let choose = Tensor::from_raw(DataType::Bool, vec![], &[u8::from(values)])?;
                let out = s.invoke(&[("values", &choose)], &[("kv_tensor_0", &prior)])?;
                assert_eq!(out.tensor("shape")?.to_vec_i64(), [1, 1, n as i64, width]);
            }
        }
    }
    Ok(())
}

fn fields_graph(readers: &[(&str, &str, usize)]) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 0,
    });
    for &(input, output, index) in readers {
        let kv = g.kv_state_input(input)?;
        let fields = kv.read(&mut g.ops())?;
        g.output(output, &fields[index])?;
    }
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

#[test]
fn one_sided_reads_fit_only_the_requested_field_at_32k() -> anyhow::Result<()> {
    const ROWS: usize = 32 * 1024;
    const HEADS: usize = 2;
    let data = |width: usize| {
        (0..ROWS * HEADS * width)
            .map(|n| (n + width) as f32)
            .collect::<Vec<_>>()
    };
    let fields = [data(2), data(3)];
    let cap = (ROWS + 1).try_into()?;
    let pages = bounded_pages(
        128,
        ROWS / 128,
        nxrt_kv::LayerTensorConfig::with_widths(HEADS, 2, 3),
    )?;
    let (bank, _) = contiguous(ROWS + 1, ((ROWS + 1) * HEADS * 5 * 4) as u64);
    let counts = StoreCounts::chunks();
    for owner in [
        KvOwner::dense(cap),
        KvOwner::with_store(cap, counts.observe(pages)),
        KvOwner::with_store(cap, counts.observe(bank)),
    ] {
        for (index, expected) in fields.iter().enumerate() {
            let graph = fields_graph(&[("kv_tensor_0", "chosen", index)])?;
            let mut s = session(graph, cpu()?, &owner)?;
            let prior = s.initial(
                "kv_tensor_0",
                [
                    Tensor::from_f32(&[1, HEADS, ROWS, 2], &fields[0])?,
                    Tensor::from_f32(&[1, HEADS, ROWS, 3], &fields[1])?,
                ],
            )?;
            let bytes = expected.len() * size_of::<f32>();
            let (allocator, _, _) = staging_allocator(bytes as u64)?;
            s.set_state_allocator(allocator.clone());
            // Explicit export remains complete even in a one-sided session.
            assert!(prior.export_in(&allocator).is_err());
            let output = s.invoke(&[], &[("kv_tensor_0", &prior)])?;
            assert_eq!(&output.tensor("chosen")?.to_vec_f32(), expected);
            assert_eq!(prior.history()?.length, ROWS);
        }
    }
    assert_eq!(counts.calls().1, 4);
    assert_eq!(counts.exported_bytes(), 2 * ROWS * HEADS * (2 + 3) * 4);
    Ok(())
}

#[test]
fn aliases_union_their_requested_fields_before_export() -> anyhow::Result<()> {
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(4)?));
    for second in [0, 1] {
        let graph = fields_graph(&[("a", "first", 0), ("b", "second", second)])?;
        let mut session = InvocationSession::new(
            graph,
            Arc::new(nxrt_loader::WeightStore::new()),
            cpu()?,
            &[("a", owner.clone()), ("b", owner.clone())],
        )?;
        let fields = [[1., 2., 3., 4., 5., 6.], [-1., -2., -3., -4., -5., -6.]];
        let state = session.initial(
            "a",
            [
                Tensor::from_f32(&[1, 1, 3, 2], &fields[0])?,
                Tensor::from_f32(&[1, 1, 3, 2], &fields[1])?,
            ],
        )?;
        let alias = state.clone();
        let before = counts.exported_bytes();
        let out = session.invoke(&[], &[("a", &state), ("b", &alias)])?;
        assert_eq!(out.tensor("first")?.to_vec_f32(), fields[0]);
        assert_eq!(out.tensor("second")?.to_vec_f32(), fields[second]);
        assert_eq!(counts.exported_bytes() - before, (1 + second) * 6 * 4);
    }
    assert_eq!(counts.calls().1, 2);
    Ok(())
}

#[test]
fn failed_value_only_export_releases_staging_and_preserves_the_pin() -> anyhow::Result<()> {
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(4)?));
    let graph = fields_graph(&[("kv_tensor_0", "values", 1)])?;
    let mut s = session(graph, cpu()?, &owner)?;
    let (allocator, books, memory) = staging_allocator(8)?;
    s.set_state_allocator(allocator);
    let prior = s.initial(
        "kv_tensor_0",
        [
            Tensor::from_f32(&[1, 1, 1, 2], &[1., 2.])?,
            Tensor::from_f32(&[1, 1, 1, 2], &[3., 4.])?,
        ],
    )?;
    let inputs = [("kv_tensor_0", &prior)];
    counts.fail_on_export(1);
    let Err(error) = s.invoke(&[], &inputs) else {
        panic!("partial field published")
    };
    assert!(
        format!("{error:#}").contains("first requested head"),
        "{error:#}"
    );
    memory.trim_idle(u64::MAX)?;
    assert_eq!(books.used(Tier::Host), 0);
    let out = s.invoke(&[], &inputs)?;
    assert_eq!(out.tensor("values")?.to_vec_f32(), [3., 4.]);
    assert_eq!(counts.calls().1, 2);
    assert_eq!(counts.exported_bytes(), 8);
    let [k, v] = prior.export()?;
    assert_eq!(k.to_vec_f32(), [1., 2.]);
    assert_eq!(v.to_vec_f32(), [3., 4.]);
    Ok(())
}

#[test]
fn unused_read_exports_neither_field() -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 4,
        max_inline_bytes: 0,
    });
    let prior = g.kv_state_input("kv_tensor_0")?;
    let _ = prior.read(&mut g.ops())?;
    let x = g.input("x", DataType::Float32, vec![2.into()])?;
    let y = g.ops().unary("Relu", &x)?;
    g.output("y", &y)?;
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(4)?));
    let mut session = session(g.finish()?, cpu()?, &owner)?;
    let row = Tensor::from_f32(&[1, 1, 1, 2], &[1., 2.])?;
    let prior = session.initial("kv_tensor_0", [row.clone(), row])?;
    let input = Tensor::from_f32(&[2], &[-1., 2.])?;
    let out = session.invoke(&[("x", &input)], &[("kv_tensor_0", &prior)])?;
    assert_eq!(out.tensor("y")?.to_vec_f32(), [0., 2.]);
    assert_eq!(counts.calls(), (1, 0, 0));
    Ok(())
}

fn descriptor_graph(return_keys: bool) -> anyhow::Result<Graph> {
    use nxrt_ir::Attribute::Int;

    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 0,
    });
    let history = g.kv_state_input("kv_tensor_0")?;
    let [k, v] = history.read(&mut g.ops())?;
    if return_keys {
        g.output("old_k", &k)?;
    }
    // Equivalent slices and a name collision exercise private feed sharing.
    for (name, start, end) in [("length", -2, -1), ("kv_descriptor_0", 2, 3)] {
        let len = g.ops().onnx(
            "Shape",
            &[(&k).into()],
            &[("start", Int(start)), ("end", Int(end))],
        )?;
        g.output(name, &len)?;
    }
    let shape = g.ops().unary("Shape", &v)?;
    let size = g.ops().unary("Size", &v)?;
    g.output("value_shape", &shape)?;
    g.output("elements", &size)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

#[test]
fn descriptor_queries_follow_the_bound_history_without_export_at_32k() -> anyhow::Result<()> {
    const N: usize = 32 * 1024;
    let pages = bounded_pages(
        128,
        N / 128 + 1,
        nxrt_kv::LayerTensorConfig::with_widths(2, 2, 3),
    )?;
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(N.try_into()?, counts.observe(pages));
    let graph = descriptor_graph(false)?;
    let mut s = session(graph, cpu()?, &owner)?;
    // Equal slices share one Int64. Full value shape and Size add five.
    let (allocator, _, memory) = staging_allocator(48)?;
    s.set_state_allocator(allocator);
    for length in [0, N, 3] {
        let history = s.initial(
            "kv_tensor_0",
            [
                Tensor::zeros(DataType::Float32, vec![1, 2, length, 2])?,
                Tensor::zeros(DataType::Float32, vec![1, 2, length, 3])?,
            ],
        )?;
        let n = length as i64;
        let out = s.invoke(&[], &[("kv_tensor_0", &history)])?;
        for name in ["length", "kv_descriptor_0"] {
            assert_eq!(out.tensor(name)?.to_vec_i64(), [n]);
        }
        assert_eq!(out.tensor("value_shape")?.to_vec_i64(), [1, 2, n, 3]);
        assert!(out.tensor("elements")?.shape.is_empty());
        assert_eq!(out.tensor("elements")?.to_vec_i64(), [6 * n]);
        drop(out);
        memory.trim_idle(u64::MAX)?;
    }
    assert_eq!(counts.calls().1, 0);
    assert_eq!(counts.exported_bytes(), 0);
    Ok(())
}

#[test]
fn descriptor_queries_keep_live_keys_and_skip_values() -> anyhow::Result<()> {
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(
        8.try_into()?,
        counts.observe(limited_pool(
            4,
            nxrt_kv::LayerTensorConfig::with_widths(1, 2, 3),
        )?),
    );
    let mut s = session(descriptor_graph(true)?, cpu()?, &owner)?;
    let keys = [1., 2., 3., 4., 5., 6.];
    let prior = s.initial(
        "kv_tensor_0",
        [
            Tensor::from_f32(&[1, 1, 3, 2], &keys)?,
            Tensor::zeros(DataType::Float32, vec![1, 1, 3, 3])?,
        ],
    )?;
    let out = s.invoke(&[], &[("kv_tensor_0", &prior)])?;
    assert_eq!(out.tensor("old_k")?.to_vec_f32(), keys);
    assert_eq!(out.tensor("length")?.to_vec_i64(), [3]);
    assert_eq!(out.tensor("value_shape")?.to_vec_i64(), [1, 1, 3, 3]);
    assert_eq!(out.tensor("elements")?.to_vec_i64(), [9]);
    assert_eq!(counts.calls().1, 1);
    assert_eq!(counts.exported_bytes(), 24);
    Ok(())
}

#[test]
fn descriptor_feeds_match_portable_onnx_and_retry_a_denied_budget() -> anyhow::Result<()> {
    use nxrt_ir::{
        Node, NodeId,
        state::{NativeKvInput, lower_kv},
        static_shape,
    };
    let mut graph = descriptor_graph(false)?;
    let length = graph.outputs()[0];
    let elements = graph.outputs()[3];
    let sum = graph.create_named_value("sum", DataType::Int64, static_shape([1]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(length), Some(elements)],
        vec![sum],
    ));
    // Both metadata results feed ordinary graph code. Neither is a public result.
    graph.set_outputs(vec![sum]);
    let input = graph.inputs()[0];
    let capacity = 8.try_into()?;
    let flat = lower_kv(graph.clone(), &[NativeKvInput { input, capacity }])
        .map_err(anyhow::Error::msg)?;
    let [k, v] = flat.ports[&input].map(|id| flat.graph.value(id).name.clone().unwrap());
    let mut reference = InferenceSession::from_graph(flat.graph)?;
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(
        capacity,
        counts.observe(limited_pool(
            4,
            nxrt_kv::LayerTensorConfig::with_widths(1, 2, 3),
        )?),
    );
    let mut s = session(graph, cpu()?, &owner)?;
    let keys = Tensor::zeros(DataType::Float32, vec![1, 1, 3, 2])?;
    let values = Tensor::zeros(DataType::Float32, vec![1, 1, 3, 3])?;
    let oracle = reference.run(&[(&k, &keys), (&v, &values)])?;
    let history = s.initial("kv_tensor_0", [keys, values])?;
    let inputs = [("kv_tensor_0", &history)];
    let (small, books, memory) = staging_allocator(7)?;
    s.set_state_allocator(small);
    assert!(s.invoke(&[], &inputs).is_err());
    memory.trim_idle(u64::MAX)?;
    assert_eq!(books.used(Tier::Host), 0);
    let (enough, _, _) = staging_allocator(48)?;
    s.set_state_allocator(enough);
    let out = s.invoke(&[], &inputs)?;
    assert_eq!(oracle[0].to_vec_i64(), [12]);
    assert_eq!(out.tensor("sum")?.to_vec_i64(), oracle[0].to_vec_i64());
    assert_eq!(counts.calls().1, 0);
    Ok(())
}

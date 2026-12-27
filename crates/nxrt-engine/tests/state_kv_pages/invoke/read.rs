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

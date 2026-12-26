//! Execute real tensor producers ahead of a page-backed append.
use super::*;
use nxrt_ir::{
    TensorData,
    state::{NativeKvInput, NativeStateGraph, uses_state_domain},
};
use nxrt_mobius::functional::{WeightOrientation, linear};

fn graph() -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 32,
        max_inline_bytes: 1024,
    });
    let history = g.kv_state_input("history")?;
    let t = g.symbol("tokens")?;
    let l = g.symbol("length")?;
    let x = g.input("hidden", DataType::Float32, vec![1.into(), t, 3.into()])?;
    let mask = g.input("visible", DataType::Bool, vec![1.into(), 1.into(), t, l])?;
    let mut op = g.ops();
    let mut weight = |dims: &[usize], data: &[f32]| {
        op.constant(&TensorData::from_raw(
            DataType::Float32,
            dims.to_vec(),
            data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ))
    };
    let wq = weight(&[4, 3], &[1., 0., 0., 0., 1., 0., 0., 0., 1., 1., -1., 0.])?;
    let wk = weight(&[3, 2], &[1., 0., 0., 1., 0., -1.])?;
    let wv = weight(&[2, 3], &[0., 1., 0., -1., 0., 2.])?;
    let bias = weight(&[2], &[0.5, -1.])?;
    let mut project = |w, b, orientation, heads| {
        let z = linear(&mut op, &x, w, b, orientation)?;
        let split = op.reshape_to(&z, &[0, 0, heads, 2])?;
        op.transpose(&split, &[0, 2, 1, 3])
    };
    let q = project(&wq, None, WeightOrientation::OutputInput, 2)?;
    let k = project(&wk, None, WeightOrientation::InputOutput, 1)?;
    let v = project(&wv, Some(&bias), WeightOrientation::OutputInput, 1)?;
    let next = history.append(&mut op, &k, &v)?;
    let global = next.attention(&mut op, &q, None)?;
    let visible = next.attention(&mut op, &q, Some(&mask))?;
    // Neither public ordering nor the presence of a second reader can
    // change which producer or history feeds a query.
    g.output("masked", &visible)?;
    g.kv_state_output("extended", &next)?;
    g.output("global", &global)?;
    Ok(g.finish()?)
}

fn reload() -> anyhow::Result<(Graph, Arc<nxrt_loader::WeightStore>)> {
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph()?))?;
    Ok(nxrt_loader::load_model_ir_bytes_with_weights(
        &bytes,
        ".",
        &Default::default(),
    )?)
}

#[test]
fn only_the_complete_producer_region_can_feed_the_row_kernel() -> anyhow::Result<()> {
    let (g, _) = reload()?;
    let input = NativeKvInput {
        input: g.inputs()[0],
        capacity: 8.try_into()?,
    };
    let admitted = NativeStateGraph::new(g.clone(), &[input]).map_err(anyhow::Error::msg)?;
    assert!(admitted.kv_row_region().is_none());
    let part = admitted
        .partition_kv_rows()
        .expect("proven linear producers");
    assert_eq!(part.region.nodes().len(), 3);
    assert_eq!(part.region.readers(), 2);
    assert!(part.region.dynamic_rows());
    assert!(std::ptr::eq(
        part.region.plan(),
        admitted.plan().kv().unwrap()
    ));
    assert_eq!(part.region.plan().direct_appends().count(), 0);
    let prefix = part.projections.unwrap();
    assert!(!uses_state_domain(&prefix.graph));
    assert_eq!(prefix.graph.inputs(), &g.inputs()[1..2]);
    assert_eq!(prefix.graph.outputs().len(), 3);
    assert_eq!(
        prefix.graph.num_nodes() + part.region.nodes().len(),
        g.num_nodes()
    );
    assert!(
        part.region
            .nodes()
            .iter()
            .all(|&id| prefix.graph.try_node(id).is_none())
    );
    assert!(prefix.private_inputs.contains("hidden"));
    assert_eq!(prefix.graph.initializers().len(), g.initializers().len());

    // Extra observable results cannot disappear into the private region.
    let mut exposed = g.clone();
    exposed.add_output(prefix.graph.outputs()[0]);
    let full = NativeStateGraph::new(exposed, &[input]).map_err(anyhow::Error::msg)?;
    assert!(full.partition_kv_rows().is_none());
    Ok(())
}

fn visible(t: usize, past: usize) -> anyhow::Result<Tensor> {
    let length = past + t;
    let bytes = (0..t)
        .flat_map(|i| (0..length).map(move |j| u8::from(j == i + past)))
        .collect::<Vec<_>>();
    Ok(Tensor::from_raw(
        DataType::Bool,
        vec![1, 1, t, length],
        &bytes,
    )?)
}

#[test]
fn grouped_projections_alternate_rows_and_chunks_without_history_replay() -> anyhow::Result<()> {
    let (g, weights) = reload()?;
    let counts = Arc::new(StoreCounts::default());
    let store = pool(16)?;
    let open = |owner| -> anyhow::Result<_> {
        Ok(InvocationSession::new(
            g.clone(),
            weights.clone(),
            cpu()?,
            &[("history", owner)],
        )?)
    };
    let mut paged = open(KvOwner::with_store(
        8.try_into()?,
        counts.observe(store.clone()),
    ))?;
    let mut dense = open(KvOwner::dense(8.try_into()?))?;
    assert!(paged.row_provider().is_some());
    assert!(!paged.has_tensor_projection());
    assert!(dense.row_provider().is_none());
    let mut past = paged.empty("history")?;
    let mut oracle = dense.empty("history")?;
    let hidden = Tensor::from_f32(&[1, 1, 3], &[1., 2., 3.])?;
    let invisible = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 1], &[0])?;
    let bad = paged
        .invoke(
            &[("hidden", &hidden), ("visible", &invisible)],
            &[("history", &past)],
        )
        .err()
        .unwrap();
    assert!(bad.to_string().contains("visible key"), "{bad}");
    let wrong = Tensor::zeros(DataType::Float32, vec![1, 1, 4])?;
    assert!(
        paged
            .invoke(
                &[("hidden", &wrong), ("visible", &visible(1, 0)?)],
                &[("history", &past)]
            )
            .is_err()
    );
    assert_eq!(counts.calls(), (1, 0, 0));
    assert!(!paged.has_tensor_projection());
    let mut keys = Vec::new();
    let mut values = Vec::new();
    for (index, x) in [
        &[1., 2., 3.][..],
        &[0., -1., 2., 3., 1., -1.],
        &[-2., 4., 1.],
        &[4., 0., -3.],
    ]
    .into_iter()
    .enumerate()
    {
        let t = x.len() / 3;
        let p = keys.len() / 2;
        let hidden = Tensor::from_f32(&[1, t, 3], x)?;
        let mask = visible(t, p)?;
        let feeds = [("visible", &mask), ("hidden", &hidden)];
        let before = counts.calls();
        let out = paged.invoke(&feeds, &[("history", &past)])?;
        let control = dense.invoke(&feeds, &[("history", &oracle)])?;
        let (i, e, a) = before;
        assert_eq!(
            counts.calls(),
            if t == 1 {
                (i, e, a + 1)
            } else {
                (i + 1, e + 1, a)
            }
        );
        assert_eq!(paged.has_tensor_projection(), index > 0);
        for name in ["global", "masked"] {
            let y = out.tensor(name)?;
            assert_eq!(y.shape, [1, 2, t, 2]);
            for (actual, want) in y
                .to_vec_f32()
                .iter()
                .zip(control.tensor(name)?.to_vec_f32())
            {
                assert!((actual - want).abs() < 2e-5, "{name}: {actual} vs {want}");
            }
        }
        for row in x.chunks_exact(3) {
            keys.extend([row[0], row[1] - row[2]]);
            values.extend([row[1] + 0.5, -row[0] + 2. * row[2] - 1.]);
        }
        assert_eq!(
            out.tensor("masked")?.to_vec_f32(),
            values[2 * p..].repeat(2)
        );
        past = out.state("extended")?.clone();
        oracle = control.state("extended")?.clone();
        let [k, v] = past.export()?;
        assert_eq!(k.to_vec_f32(), keys);
        assert_eq!(v.to_vec_f32(), values);
        let [a, b] = oracle.export()?;
        assert_eq!(k.as_bytes(), a.as_bytes());
        assert_eq!(v.as_bytes(), b.as_bytes());
    }
    drop(past);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

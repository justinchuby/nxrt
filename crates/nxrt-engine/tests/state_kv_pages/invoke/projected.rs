//! Execute real tensor producers ahead of a page-backed append.
use super::*;
use nxrt_ir::{
    TensorData,
    state::{NativeKvInput, NativeStateGraph, uses_state_domain},
};
use nxrt_mobius::functional::{WeightOrientation, linear};

#[derive(Clone, Copy)]
enum Readout {
    Contexts,
    Embedded,
    IndependentQuery,
    Logits,
    ImplicitRandom,
}

fn graph(readout: Readout) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 32,
        max_inline_bytes: 1024,
    });
    let history = g.kv_state_input("history")?;
    let t = g.symbol("tokens")?;
    let l = g.symbol("length")?;
    let x = if matches!(readout, Readout::Embedded) {
        g.input("ids", DataType::Int64, vec![1.into(), t])?
    } else {
        g.input("hidden", DataType::Float32, vec![1.into(), t, 3.into()])?
    };
    let mask = g.input("visible", DataType::Bool, vec![1.into(), 1.into(), t, l])?;
    let reader = if matches!(readout, Readout::IndependentQuery) {
        let u = g.symbol("queries")?;
        Some(g.input("reader", DataType::Float32, vec![1.into(), u, 3.into()])?)
    } else {
        None
    };
    let index = matches!(readout, Readout::Logits)
        .then(|| g.input("index", DataType::Int64, vec![]))
        .transpose()?;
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
    let x = if matches!(readout, Readout::Embedded) {
        let scale = weight(&[3], &[1., 0.5, 2.])?;
        let rows = nxrt_mobius::functional::embedding(&mut op, &wq, &x)?;
        let norm = nxrt_mobius::functional::rms_norm(&mut op, &rows, &scale, -1, 1e-5)?;
        op.add(&rows, &norm)?
    } else {
        x
    };
    let mut project = |input, w, b, orientation, heads| {
        let z = linear(&mut op, input, w, b, orientation)?;
        let split = op.reshape_to(&z, &[0, 0, heads, 2])?;
        op.transpose(&split, &[0, 2, 1, 3])
    };
    let q = project(&x, &wq, None, WeightOrientation::OutputInput, 2)?;
    let k = project(&x, &wk, None, WeightOrientation::InputOutput, 1)?;
    let v = project(&x, &wv, Some(&bias), WeightOrientation::OutputInput, 1)?;
    let extra = reader
        .as_ref()
        .map(|x| project(x, &wq, None, WeightOrientation::OutputInput, 2))
        .transpose()?;
    let next = history.append(&mut op, &k, &v)?;
    let global = next.attention(&mut op, extra.as_ref().unwrap_or(&q), None)?;
    let visible = next.attention(&mut op, &q, Some(&mask))?;
    // Neither public ordering nor the presence of a second reader can
    // change which producer or history feeds a query.
    match readout {
        Readout::Contexts | Readout::IndependentQuery | Readout::Embedded => {
            g.output("masked", &visible)?
        }
        Readout::Logits => {
            // Combine two readers, a projected row and the residual input.
            // Tie the query, output and logits projections to one weight.
            let joined = op.add(&global, &visible)?;
            let attended = op.add(&joined, &q)?;
            let transposed = op.transpose(&attended, &[0, 2, 1, 3])?;
            let merged = op.reshape_to(&transposed, &[0, 0, 4])?;
            let y = linear(&mut op, &merged, &wq, None, WeightOrientation::InputOutput)?;
            let residual = op.add(&x, &y)?;
            let logits = linear(
                &mut op,
                &residual,
                &wq,
                None,
                WeightOrientation::OutputInput,
            )?;
            let score = op.onnx(
                "Gather",
                &[(&logits).into(), index.as_ref().unwrap().into()],
                &[("axis", nxrt_ir::Attribute::Int(2))],
            )?;
            g.output("score", &score)?;
            g.output("logits", &logits)?;
        }
        Readout::ImplicitRandom => {
            let random = op.onnx(
                "RandomUniformLike",
                &[(&visible).into()],
                &[("seed", nxrt_ir::Attribute::Float(7.))],
            )?;
            g.output("generated", &random)?;
        }
    }
    g.kv_state_output("extended", &next)?;
    g.output("global", &global)?;
    Ok(g.finish()?)
}

fn reload(readout: Readout) -> anyhow::Result<(Graph, Arc<nxrt_loader::WeightStore>)> {
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph(readout)?))?;
    Ok(nxrt_loader::load_model_ir_bytes_with_weights(
        &bytes,
        ".",
        &Default::default(),
    )?)
}

#[test]
fn only_the_complete_producer_region_can_feed_the_row_kernel() -> anyhow::Result<()> {
    let (g, weights) = reload(Readout::Contexts)?;
    let input = NativeKvInput {
        input: g.inputs()[0],
        capacity: 8.try_into()?,
    };
    let admitted = NativeStateGraph::new(g.clone(), &[input]).map_err(anyhow::Error::msg)?;
    assert!(admitted.kv_row_region().is_none());
    let part = admitted
        .partition_kv_rows()
        .expect("proven linear producers");
    let [(region, wiring)] = part.regions.as_slice() else {
        panic!("one row program")
    };
    assert_eq!(region.nodes().len(), 3);
    assert_eq!(region.readers(), 2);
    assert!(region.dynamic_rows());
    assert!(std::ptr::eq(region.plan(), admitted.plan().kv().unwrap()));
    assert_eq!(region.plan().direct_appends().count(), 0);
    assert_eq!(part.waves.len(), 1);
    let prefix = part.waves[0].projections.as_ref().unwrap();
    let local = prefix.materialize()?;
    assert!(!uses_state_domain(&local));
    assert_eq!(prefix.input_ids(), &g.inputs()[1..2]);
    assert_eq!(prefix.outputs().len(), 3);
    assert_eq!(prefix.nodes().len() + region.nodes().len(), g.num_nodes());
    assert!(
        region
            .nodes()
            .iter()
            .all(|&id| !prefix.nodes().contains(&id))
    );
    assert_eq!(wiring.feeds, ["visible"]);
    assert_eq!(prefix.initializers().len(), g.initializers().len());

    // Extra observable results cannot disappear into the private region.
    let mut exposed = g.clone();
    exposed.add_output(prefix.outputs()[0]);
    let name = exposed.value(prefix.outputs()[0]).name.clone().unwrap();
    let input_name = exposed.value(input.input).name.clone().unwrap();
    let run = |owner, paged| -> anyhow::Result<_> {
        let mut session = InvocationSession::new(
            exposed.clone(),
            weights.clone(),
            cpu()?,
            &[(&input_name, owner)],
        )?;
        let state = session.empty(&input_name)?;
        let x = Tensor::from_f32(&[1, 1, 3], &[1., 2., 3.])?;
        let mask = visible(1, 0)?;
        let result = session.invoke(
            &[("visible", &mask), ("hidden", &x)],
            &[(&input_name, &state)],
        )?;
        assert_eq!(!session.has_tensor_projection(), paged);
        Ok(result.tensor(&name)?.to_vec_f32())
    };
    let got = run(
        KvOwner::with_store(input.capacity, Arc::new(pool(4)?)),
        true,
    )?;
    assert_eq!(got, run(KvOwner::dense(input.capacity), false)?);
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
fn independently_projected_readers_share_one_append_and_no_exports() -> anyhow::Result<()> {
    let (g, weights) = reload(Readout::IndependentQuery)?;
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(8)?));
    let mut s = InvocationSession::new(g, weights, cpu()?, &[("history", owner)])?;
    let mut state = s.empty("history")?;
    let mut total = 0;
    for (index, (writes, reads)) in [(2, 1), (1, 3)].into_iter().enumerate() {
        let x = Tensor::from_f32(&[1, writes, 3], &[1., 2., 3.].repeat(writes))?;
        let q = Tensor::zeros(DataType::Float32, vec![1, reads, 3])?;
        let mask = visible(writes, total)?;
        let inputs = [("history", &state)];
        if index == 0 {
            // This mask would fit the global reader but not its actual consumer.
            let wrong = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 2], &[1, 0])?;
            assert!(
                s.invoke(
                    &[("hidden", &x), ("reader", &q), ("visible", &wrong)],
                    &inputs
                )
                .is_err()
            );
            assert_eq!(counts.calls(), (1, 0, 0));
        }
        let result = s.invoke(
            &[("hidden", &x), ("reader", &q), ("visible", &mask)],
            &inputs,
        )?;
        assert!(!s.has_tensor_projection());
        assert_eq!(counts.calls(), (1, 0, index + 1));
        for (name, n) in [("global", reads), ("masked", writes)] {
            let y = result.tensor(name)?;
            assert_eq!(y.shape, [1, 2, n, 2]);
            for (a, b) in y.to_vec_f32().into_iter().zip([2.5, 4.].repeat(n * 2)) {
                assert!((a - b).abs() < 2e-5);
            }
        }
        total += writes;
        state = result.state("extended")?.clone();
        assert_eq!(state.history()?.length, total);
    }
    Ok(())
}

#[test]
fn projected_prefix_matches_a_shorter_run_and_resumes_in_a_second_session() -> anyhow::Result<()> {
    compare_prefixes(Readout::Contexts, false)
}

#[test]
fn embedded_prefixes_match_across_opaque_and_paired_tensor_graphs() -> anyhow::Result<()> {
    compare_prefixes(Readout::Embedded, false)?;
    compare_prefixes(Readout::Embedded, true)
}

fn compare_prefixes(readout: Readout, paired: bool) -> anyhow::Result<()> {
    use nxrt_session::state::{SlotBinding, StateSlots, TensorKvBinding};
    let (g, weights) = reload(readout)?;
    let store = pool(16)?;
    for owner in [
        KvOwner::dense(8.try_into()?),
        KvOwner::with_store(8.try_into()?, Arc::new(store.clone())),
        contiguous(8, 256).0.owner(),
    ] {
        let open = |paired: bool| -> anyhow::Result<_> {
            let session = if paired {
                let input = g.inputs()[0];
                let next = g.outputs()[1];
                let flat = NativeStateGraph::new(
                    g.clone(),
                    &[NativeKvInput {
                        input,
                        capacity: owner.capacity(),
                    }],
                )
                .and_then(|native| native.lower())
                .map_err(anyhow::Error::msg)?;
                InvocationSession::from_tensor_kv(
                    flat.graph,
                    weights.clone(),
                    cpu()?,
                    &[TensorKvBinding {
                        input: "history",
                        past: flat.kv_ports[&input],
                        present: Some(("extended", flat.kv_ports[&next])),
                        owner: owner.clone(),
                    }],
                )?
            } else {
                InvocationSession::new(
                    g.clone(),
                    weights.clone(),
                    cpu()?,
                    &[("history", owner.clone())],
                )?
            };
            Ok(session.bind_slots(&[SlotBinding {
                slot: "kv",
                input: "history",
                successor: Some("extended"),
            }])?)
        };
        let mut producer = open(paired)?;
        let mut consumer = open(false)?;
        let root = StateSlots::start(&[("kv", producer.session().empty("history")?)])?.pin()?;
        let data = [1., 2., 3., 0., -1., 1., 3., 4., 0., -4., 2., -1.];
        let embedded = matches!(readout, Readout::Embedded);
        let name = if embedded { "ids" } else { "hidden" };
        let input = |n| {
            if embedded {
                Tensor::from_i64(&[1, n], &[3, 0, 2, 1][..n])
            } else {
                Tensor::from_f32(&[1, n, 3], &data[..3 * n])
            }
        };
        for accepted in 1..=4usize {
            let branch = root.fork();
            let oracle = root.fork();
            let chunk = producer.stage_append_chunk(
                branch.reserve(&branch.version()?)?,
                &[(name, &input(4)?), ("visible", &visible(4, 0)?)],
            )?;
            // Both [B,T,I] features and [B,T] indices supply the count on axis 1.
            assert_eq!(chunk.rows().get(), 4);
            let cut = chunk.publish(accepted.try_into()?)?;
            let short = consumer.run(
                oracle.reserve(&oracle.version()?)?,
                &[
                    (name, &input(accepted)?),
                    ("visible", &visible(accepted, 0)?),
                ],
            )?;
            for (a, b) in cut
                .get()
                .get("kv")?
                .export()?
                .iter()
                .zip(short.state.get().get("kv")?.export()?)
            {
                assert_eq!(a.shape, b.shape);
                assert_eq!(a.as_bytes(), b.as_bytes());
            }
            let x = input(1)?;
            let mask = visible(1, accepted)?;
            let feeds = [(name, &x), ("visible", &mask)];
            let actual = consumer.run(branch.reserve(cut.version())?, &feeds)?;
            let expected = producer.run(oracle.reserve(short.state.version())?, &feeds)?;
            assert_eq!(
                actual.outputs["global"].as_tensor().unwrap().as_bytes(),
                expected.outputs["global"].as_tensor().unwrap().as_bytes()
            );
        }
    }
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn grouped_projections_alternate_rows_and_chunks_without_history_replay() -> anyhow::Result<()> {
    let (g, weights) = reload(Readout::Contexts)?;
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
    let malformed = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 1], &[2])?;
    let bad = paged
        .invoke(
            &[("hidden", &hidden), ("visible", &malformed)],
            &[("history", &past)],
        )
        .err()
        .unwrap();
    assert!(bad.to_string().contains("0 or 1"), "{bad}");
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

#[path = "projected/consumers.rs"]
mod consumers;
#[path = "projected/traffic.rs"]
mod traffic;

#[test]
fn check_private_tensor_stage_ports_before_the_first_row() -> anyhow::Result<()> {
    let (g, weights) = reload(Readout::Contexts)?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(pool(16)?));
    let providers = negotiation::rewriting(|g| {
        let mut ids = g.outputs().to_vec();
        ids.reverse();
        g.set_outputs(ids);
    })?;
    let error = InvocationSession::new(g, weights, providers, &[("history", owner)])
        .err()
        .expect("accepted swapped stage results");
    assert!(error.to_string().contains("prepared output"), "{error}");
    Ok(())
}

#[test]
fn a_known_scalar_stage_input_cannot_become_a_vector() -> anyhow::Result<()> {
    let (g, weights) = reload(Readout::Logits)?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(pool(16)?));
    let providers = negotiation::rewriting(|g| {
        if let Some(id) = g
            .inputs()
            .iter()
            .copied()
            .find(|&id| g.value(id).rank() == Some(0))
        {
            g.value_mut(id).set_shape(vec![1.into()]);
        }
    })?;
    let error = InvocationSession::new(g, weights, providers, &[("history", owner)])
        .err()
        .expect("accepted rank change");
    assert!(error.to_string().contains("prepared input"), "{error}");
    Ok(())
}

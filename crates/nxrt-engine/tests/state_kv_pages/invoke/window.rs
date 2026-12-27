//! A mask limits one reader. It grants no permission to truncate a version.
use super::*;
use nxrt_session::state::{SlotBinding, StateConflict, StateSlots, WriteOutcome};

const BINDING: SlotBinding<'static> = SlotBinding {
    slot: "history",
    input: "kv_tensor_0",
    successor: Some("next"),
};

fn graph() -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 3,
        max_inline_bytes: 0,
    });
    let past = g.kv_state_input(BINDING.input)?;
    let t = g.symbol("tokens")?;
    let l = g.symbol("length")?;
    let rows = vec![1.into(), 1.into(), t, 2.into()];
    let q = g.input("q", DataType::Float32, rows.clone())?;
    let k = g.input("k", DataType::Float32, rows.clone())?;
    let v = g.input("v", DataType::Float32, rows)?;
    let mask = vec![1.into(), 1.into(), t, l];
    let local = g.input("local", DataType::Bool, mask.clone())?;
    let global = g.input("global", DataType::Bool, mask)?;
    let next = past.append(&mut g.ops(), &k, &v)?;
    let near = next.attention(&mut g.ops(), &q, Some(&local))?;
    let all = next.attention(&mut g.ops(), &q, Some(&global))?;
    g.output("near", &near)?;
    g.output("all", &all)?;
    g.kv_state_output("next", &next)?;
    let graph = g.finish()?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?;
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

fn pairs(values: &[f32]) -> anyhow::Result<Tensor> {
    let data: Vec<_> = values.iter().flat_map(|&x| [x, -x]).collect();
    Ok(Tensor::from_f32(&[1, 1, values.len(), 2], &data)?)
}

fn check(actual: &Tensor, rows: &[f32]) -> anyhow::Result<()> {
    let expected = pairs(rows)?;
    assert_eq!(actual.shape, expected.shape);
    for (a, b) in actual.to_vec_f32().into_iter().zip(expected.to_vec_f32()) {
        assert!((a - b).abs() < 2e-5, "{a} vs {b}");
    }
    Ok(())
}

#[test]
fn windowed_chunk_retains_global_history_across_fork_cancel_and_decode() -> anyhow::Result<()> {
    let graph = graph()?;
    let store = pool(8)?;
    for paged in [false, true] {
        let counts = Arc::new(StoreCounts::default());
        let owner = if paged {
            KvOwner::with_store(8.try_into()?, counts.observe(store.clone()))
        } else {
            KvOwner::dense(8.try_into()?)
        };
        let mut prefill = session(graph.clone(), cpu()?, &owner)?.bind_slots(&[BINDING])?;
        let seed = prefill.session().initial(
            BINDING.input,
            [pairs(&[0.; 4])?, pairs(&[0., 0., 30., 0.])?],
        )?;
        let head = StateSlots::start(&[("history", seed)])?;
        let base = head.pin()?;
        let fork = base.fork();

        // Zero queries make each context the mean of the visible values.
        // W=3 needs [2,3,4] then [3,4,5]. A premature trim loses the 30.
        let q = pairs(&[0.; 2])?;
        let v = pairs(&[0., 12.])?;
        let mask = |data: &[u8]| Tensor::from_raw(DataType::Bool, vec![1, 1, 2, 6], data);
        let local = mask(&[0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1])?;
        let global = mask(&[1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1])?;
        let inputs = [
            ("k", &q),
            ("v", &v),
            ("q", &q),
            ("local", &local),
            ("global", &global),
        ];
        if paged {
            // This wrapper promises only whole versions. A rejected cut
            // request must not even export the input to the tensor provider.
            let err = prefill
                .stage_append_chunk(head.reserve(base.version())?, &inputs)
                .err()
                .unwrap();
            assert!(err.to_string().contains("exact imported prefixes"), "{err}");
            assert_eq!(counts.calls().1, 0);
            assert!(!prefill.session().has_tensor_projection());
            assert_eq!(head.version()?, *base.version());
        }
        let ticket = head.reserve(base.version())?;
        let cancel = ticket.cancellation();
        let pending = prefill.stage(ticket, &inputs)?;
        let child = prefill.run(fork.reserve(&fork.version()?)?, &inputs)?;
        assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
        assert!(matches!(
            pending.publish(),
            Err(nxrt_session::SessionError::StateConflict(
                StateConflict::Cancelled
            ))
        ));
        assert_eq!(head.version()?, *base.version());
        check(
            &head.pin()?.get().get("history")?.export()?[1],
            &[0., 0., 30., 0.],
        )?;
        check(child.outputs["near"].as_tensor().unwrap(), &[10., 4.])?;
        check(child.outputs["all"].as_tensor().unwrap(), &[6., 7.])?;
        drop((head, base, prefill));

        // A fresh session can consume the fork without preparing a tensor graph.
        let before = counts.calls().1;
        let mut decode = session(graph.clone(), cpu()?, &owner)?.bind_slots(&[BINDING])?;
        let q = pairs(&[0.])?;
        let v = pairs(&[21.])?;
        let mask = |data: &[u8]| Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 7], data);
        let local = mask(&[0, 0, 0, 0, 1, 1, 1])?;
        let global = mask(&[1; 7])?;
        let result = decode.run(
            fork.reserve(child.state.version())?,
            &[
                ("k", &q),
                ("v", &v),
                ("q", &q),
                ("local", &local),
                ("global", &global),
            ],
        )?;
        check(result.outputs["near"].as_tensor().unwrap(), &[11.])?;
        check(result.outputs["all"].as_tensor().unwrap(), &[9.])?;
        if paged {
            assert_eq!(counts.calls().1, before);
            assert!(decode.session().row_provider().is_some());
            assert!(!decode.session().has_tensor_projection());
            // Three complete prefix pages shared, one private tail page.
            assert_eq!(store.live_page_counts()?, (4, 3));
        }
        for (pin, len) in [(&child.state, 6), (&result.state, 7)] {
            let [keys, values] = pin.get().get("history")?.export()?;
            check(&keys, &vec![0.; len])?;
            check(&values, &[0., 0., 30., 0., 0., 12., 21.][..len])?;
        }
        if paged {
            assert_eq!(counts.calls().1, before + 2);
        }
    }
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

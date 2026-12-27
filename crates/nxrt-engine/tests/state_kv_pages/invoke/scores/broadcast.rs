//! Preserve the compact score operand across a private Expand or Where.
use super::*;
use nxrt_mobius::builder::Input;

fn expand(g: &mut GraphBuilder, mask: Value) -> anyhow::Result<Value> {
    Ok(g.ops()
        .onnx("Expand", &[(&mask).into(), Input::Ints(&[1, 2, 3, 4])], &[])?)
}

fn select(g: &mut GraphBuilder, mask: Value) -> anyhow::Result<Value> {
    Ok(g.ops().onnx(
        "Where",
        &[
            (&mask).into(),
            Input::F32(0.),
            Input::F32(f32::NEG_INFINITY),
        ],
        &[],
    )?)
}

#[test]
fn private_broadcasts_read_only_the_original_score_row() -> anyhow::Result<()> {
    use nxrt_ir::state::{KvScoreKind, NativeKvInput, NativeStateGraph};
    for dtype in [DataType::Float32, DataType::Bool, DataType::Int64] {
        let build = |f: fn(&mut GraphBuilder, Value) -> anyhow::Result<Value>| {
            with_mask(dtype, 3, Some([1, 1]), 4, f)
        };
        let mut graphs = vec![build(expand)?];
        if dtype != DataType::Float32 {
            graphs.push(build(select)?);
            graphs.push(build(|g, keep| {
                let mask = expand(g, keep)?;
                select(g, mask)
            })?);
            graphs.push(build(|g, keep| {
                let bias = select(g, keep)?;
                expand(g, bias)
            })?);
        }
        for graph in graphs {
            let input = NativeKvInput {
                input: graph.inputs()[0],
                capacity: 8.try_into()?,
            };
            let admitted =
                NativeStateGraph::new(graph.clone(), &[input]).map_err(anyhow::Error::msg)?;
            let part = admitted.partition_kv_rows().expect("private score region");
            let (region, wiring) = &part.regions[0];
            assert_eq!(region.mask_inputs(), 1);
            assert_eq!(
                wiring.projections.len(),
                usize::from(dtype == DataType::Int64)
            );
            assert_eq!(region.reader_options().count(), 2);
            for reader in region.reader_options() {
                assert!(reader.shared_score_rows);
                let kind = if dtype == DataType::Float32 {
                    KvScoreKind::Additive { shared_heads: true }
                } else {
                    KvScoreKind::Visibility { shared_heads: true }
                };
                assert_eq!(reader.score, Some(kind));
            }
            compare_graph(graph.clone(), dtype, [1, 0, 1, 1])?;
            if dtype != DataType::Float32 {
                compare_graph(graph, dtype, [0; 4])?;
            }
        }
    }
    Ok(())
}

#[test]
fn long_history_does_not_allocate_the_broadcast_or_selected_grid() -> anyhow::Result<()> {
    const L: usize = 32 * 1024;
    const H: usize = 4;
    const U: usize = 16;
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 3,
        max_inline_bytes: 40,
    });
    let history = g.kv_state_input("kv_tensor_0")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), H.into(), U.into(), 2.into()],
    )?;
    let keys = g.symbol("live_keys")?;
    let mask = g.input("mask", DataType::Bool, vec![keys])?;
    let grid = g.ops().onnx(
        "Expand",
        &[(&mask).into(), Input::Ints(&[1, H as i64, U as i64, 1])],
        &[],
    )?;
    let bias = select(&mut g, grid)?;
    let context = history.attention(&mut g.ops(), &q, Some(&bias))?;
    g.output("context", &context)?;
    let graph = g.finish()?;
    let q = Tensor::zeros(DataType::Float32, vec![1, H, U, 2])?;
    let mut keep = vec![0; L];
    keep[L - 1] = 1;
    let mask = Tensor::from_raw(DataType::Bool, vec![L], &keep)?;
    let mut v = vec![0.; L * 2];
    v[L * 2 - 1] = 7.;
    let (store, _books) = contiguous(L, (L * 16) as u64);
    let pages = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        128,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(1, 2, 2)],
        L / 128,
    ))?;
    for owner in [
        store.owner(),
        KvOwner::with_store(L.try_into()?, Arc::new(pages)),
    ] {
        let mut session = session(graph.clone(), cpu()?, &owner)?;
        let history = session.initial(
            "kv_tensor_0",
            [
                Tensor::zeros(DataType::Float32, vec![1, 1, L, 2])?,
                Tensor::from_f32(&[1, 1, L, 2], &v)?,
            ],
        )?;
        // A short source still fails even though the target ends in one.
        let short = Tensor::from_raw(DataType::Bool, vec![1], &[1])?;
        let err = session
            .invoke(&[("mask", &short), ("q", &q)], &[("kv_tensor_0", &history)])
            .err()
            .expect("exact key coverage");
        assert!(format!("{err:#}").contains("32768"), "{err:#}");
        for _ in 0..2 {
            let (out, [total, largest]) = allocation_observer::requested_bytes(|| {
                session
                    .invoke(&[("mask", &mask), ("q", &q)], &[("kv_tensor_0", &history)])
                    .map_err(anyhow::Error::from)
            });
            let out = out?;
            assert!(!session.has_tensor_projection());
            assert_eq!(out.tensor("context")?.to_vec_f32(), [0., 7.].repeat(H * U));
            // Includes all Rust allocations on the caller thread. Even the
            // Boolean intermediate alone would need H * U * L bytes.
            assert!(
                total < H * U * L,
                "requested {total} bytes, largest {largest}"
            );
        }
    }
    Ok(())
}

#[test]
fn visibility_proof_rejects_changed_constants_and_preserves_observed_bias() -> anyhow::Result<()> {
    use nxrt_ir::state::{NativeKvInput, NativeStateGraph};
    let graph = with_mask(DataType::Bool, 3, Some([1, 1]), 1, |g, mask| {
        let grid = expand(g, mask)?;
        let bias = select(g, grid)?;
        g.output("bias", &bias)?;
        Ok(bias)
    })?;
    let root = NativeKvInput {
        input: graph.inputs()[0],
        capacity: 8.try_into()?,
    };
    let admitted = NativeStateGraph::new(graph.clone(), &[root]).map_err(anyhow::Error::msg)?;
    assert!(admitted.partition_kv_rows().is_none());
    let owner = KvOwner::with_store(root.capacity, Arc::new(pool(4)?));
    let mut s = session(graph.clone(), cpu()?, &owner)?;
    let history = s.initial(
        "kv_tensor_0",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, 4, 2])?,
            Tensor::zeros(DataType::Float32, vec![1, 1, 4, 2])?,
        ],
    )?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 3, 2])?;
    let mask = Tensor::from_raw(DataType::Bool, vec![4], &[1, 0, 1, 0])?;
    let out = s.invoke(&[("q", &q), ("mask", &mask)], &[("kv_tensor_0", &history)])?;
    assert_eq!(
        out.tensor("bias")?.to_vec_f32(),
        [0., f32::NEG_INFINITY].repeat(12)
    );
    let input = |op: &str, index: usize| {
        graph
            .nodes()
            .values()
            .find(|n| n.op_type == op)
            .unwrap()
            .inputs()[index]
            .unwrap()
    };
    for (index, value) in [(1, 1f32), (2, -1e4f32)] {
        let mut changed = graph.clone();
        changed.set_initializer(
            input("Where", index),
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![],
                value.to_le_bytes().to_vec(),
            ))),
        );
        assert!(NativeStateGraph::new(changed, &[root]).is_err());
    }
    // Repeating a single key over four slots cannot be elided.
    let mut changed = graph.clone();
    changed
        .value_mut(input("Expand", 0))
        .set_tensor_facts(DataType::Bool, vec![nxrt_ir::Dim::Static(1)]);
    assert!(NativeStateGraph::new(changed, &[root]).is_err());
    Ok(())
}

//! A two-head multi-head latent attention (MLA) reader over one compressed
//! sequence. Position pairs arrive after rotation. Only the final query runs.
use super::*;
use nxrt_ir::{Attribute, TensorData};
use nxrt_mobius::state::{BundleField, BundleSpec};
use nxrt_session::state::BundleOwner;

type Row = [f32; 4];

fn session_for(owner: &BundleOwner, append: bool) -> anyhow::Result<InvocationSession> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 16,
        max_inline_bytes: 512,
    });
    let p = g.symbol("history")?;
    let state = g.bundle_input(
        "prior",
        BundleSpec {
            schema: "example.latent.v1".into(),
            fields: vec![BundleField {
                name: "latent_and_position".into(),
                dtype: DataType::Float32,
                shape: vec![p, 4.into()],
            }],
        },
    )?;
    let query = g.input("q", DataType::Float32, vec![2.into(), 1.into(), 4.into()])?;
    let mut rows = state.read(&mut g.ops())?.remove(0);
    if append {
        let n = g.symbol("chunk")?;
        let step = g.input("step", DataType::Float32, vec![n, 4.into()])?;
        rows = g.ops().onnx(
            "Concat",
            &[(&rows).into(), (&step).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        g.bundle_append_output("next", &state, 0, &rows)?;
    }

    // Absorb the content key projection into each query and the value
    // projection into the output. Include 1/sqrt(4) on both score terms.
    let weights = |width, values: &[f32]| {
        TensorData::from_raw(
            DataType::Float32,
            vec![2, 4, width],
            values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        )
    };
    let mut op = g.ops();
    #[rustfmt::skip]
    let wk = op.constant(&weights(4, &[
        0.5, 0.5, 0., 0.,   0.5,-0.5, 0., 0.,   0., 0., 0.5, 0.,   0., 0., 0., 0.5,
        0.,  1.,  0., 0.,  -0.5, 0.,  0., 0.,   0., 0., 0.5, 0.,   0., 0., 0., 0.5,
    ]))?;
    #[rustfmt::skip]
    let wv = op.constant(&weights(2, &[
        1., 0.,   0., 2.,   0., 0.,   0., 0.,
        1., 1.,  -1., 1.,   0., 0.,   0., 0.,
    ]))?;
    let q = op.matmul(&query, &wk)?;
    let kt = op.transpose(&rows, &[1, 0])?;
    let scores = op.matmul(&q, &kt)?;
    let weights = op.onnx(
        "Softmax",
        &[(&scores).into()],
        &[("axis", Attribute::Int(-1))],
    )?;
    let compressed = op.matmul(&weights, &rows)?;
    let y = op.matmul(&compressed, &wv)?;
    g.output("y", &y)?;

    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    let (graph, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&bytes, ".", &Default::default())?;
    assert!(graph.model_metadata_props.is_empty());
    Ok(InvocationSession::new(
        graph,
        weights,
        cpu()?,
        &[("prior", owner.clone())],
    )?)
}

// Independent dense reference expands a different K and V per head and row.
fn dense(rows: &[Row], queries: &[Row; 2]) -> [f64; 4] {
    let mut result = [0.; 4];
    for (h, query) in queries.iter().enumerate() {
        let mut total = 0.;
        for row in rows {
            let [x, y, r, s] = row.map(f64::from);
            let (k, v) = if h == 0 {
                ([x + y, x - y, r, s], [x, 2. * y])
            } else {
                ([2. * y, -x, r, s], [x - y, x + y])
            };
            let dot = k
                .into_iter()
                .zip(query)
                .map(|(a, b)| a * f64::from(*b))
                .sum::<f64>();
            let w = (dot / 2.).exp();
            total += w;
            for i in 0..2 {
                result[2 * h + i] += w * v[i];
            }
        }
        result[2 * h] /= total;
        result[2 * h + 1] /= total;
    }
    result
}

fn check(actual: &Tensor, rows: &[Row], queries: &[Row; 2]) {
    assert_eq!(actual.shape, [2, 1, 2]);
    for (a, b) in actual.to_vec_f32().into_iter().zip(dense(rows, queries)) {
        assert!((f64::from(a) - b).abs() < 1e-5, "{a} vs {b}");
    }
}

#[test]
fn latent_history_survives_handoff_and_equal_length_branches() -> anyhow::Result<()> {
    let owner = BundleOwner::new();
    let mut prefill = session_for(&owner, true)?;
    let queries = [[1., 0.5, -1., 0.], [-0.5, 2., 1., -1.]];
    let q = Tensor::from_f32(&[2, 1, 4], queries.as_flattened())?;
    let prefix = [[1., 2., 0., 1.], [-1., 0., 1., 0.]];
    let step = Tensor::from_f32(&[2, 4], prefix.as_flattened())?;
    let initial = prefill.empty("prior")?;
    let out = prefill.invoke(&[("q", &q), ("step", &step)], &[("prior", &initial)])?;
    check(out.tensor("y")?, &prefix, &queries);
    let base = out.state("next")?.clone();
    drop(out);
    drop(prefill);

    let mut decode = session_for(&owner, true)?;
    let mut reader = session_for(&owner, false)?;
    let mut branches = Vec::new();
    // Isolate position-only and content-only differences at the same length.
    for tail in [[0., 1., -1., 0.], [0., 1., 0., -1.], [2., -1., 0., -1.]] {
        let step = Tensor::from_f32(&[1, 4], &tail)?;
        let out = decode.invoke(&[("q", &q), ("step", &step)], &[("prior", &base)])?;
        let rows = [prefix[0], prefix[1], tail];
        check(out.tensor("y")?, &rows, &queries);
        branches.push((out.state("next")?.clone(), rows.to_vec()));
    }
    drop(decode);
    branches.push((base, prefix.to_vec()));
    let probes = [[-0.5, 0., 1., -1.], [1., 0.5, -0.5, 2.]];
    let q = Tensor::from_f32(&[2, 1, 4], probes.as_flattened())?;
    for (value, rows) in branches {
        assert_eq!(value.export_bytes()?, rows.len() * size_of::<Row>());
        assert_eq!(
            value.export_fields()?[0].1.to_vec_f32(),
            rows.as_flattened()
        );
        let out = reader.invoke(&[("q", &q)], &[("prior", &value)])?;
        check(out.tensor("y")?, &rows, &probes);
    }
    Ok(())
}

use nxrt_ir::{DataType, static_shape};
use nxrt_mobius::{
    builder::{GraphBuilder, Limits},
    nn::sampling::{self, Categorical},
};
use nxrt_session::{InferenceSession, Tensor};

fn run(policy: Option<Categorical>, row: [f32; 4], draws: [f32; 4]) -> anyhow::Result<Vec<i64>> {
    let mut b = GraphBuilder::new(Limits {
        max_nodes: 64,
        max_inline_bytes: 4096,
    });
    let x = b.input("scores", DataType::Float32, static_shape([4, 4]))?;
    let token = if let Some(policy) = policy {
        let draw = b.input("draw", DataType::Float32, static_shape([4, 1]))?;
        policy.add_to(&mut b.ops(), &x, &draw)?
    } else {
        sampling::greedy(&mut b.ops(), &x)?
    };
    b.output("token", &token)?;
    let g = b.finish()?;
    assert!(g.nodes().values().all(|n| n.is_default_domain()));
    let mut session = InferenceSession::from_graph(g)?;
    let scores = Tensor::from_f32(&[4, 4], &row.repeat(4))?;
    let draw = Tensor::from_f32(&[4, 1], &draws)?;
    let mut inputs = vec![("scores", &scores)];
    if policy.is_some() {
        inputs.push(("draw", &draw));
    }
    Ok(session.run(&inputs)?[0].to_vec_i64())
}
#[test]
fn portable_categorical_intervals_and_filter_order() -> anyhow::Result<()> {
    let all = Categorical {
        temperature: 1.,
        temperature_last: false,
        top_k: 0,
        top_p: 1.,
        min_p: 0.,
    };
    let draws = [0., 0.25, 0.5, 0.99999994];
    assert_eq!(run(None, [0., 1., 1., 0.], draws)?, [1; 4]);
    assert_eq!(run(Some(all), [1.; 4], draws)?, [0, 1, 2, 3]);
    assert_eq!(
        run(Some(all), [f32::NEG_INFINITY, 1., 1., -200.], draws)?,
        [1, 1, 2, 2]
    );
    assert_eq!(
        run(
            Some(Categorical { top_k: 2, ..all }),
            [0., 2., 2., 2.],
            draws
        )?,
        [1, 1, 2, 2]
    );
    let ranked = Categorical {
        top_p: 0.8,
        top_k: 3,
        min_p: 0.1,
        temperature: 0.25,
        ..all
    };
    let row = [1., 2., -5., 0.];
    assert_eq!(run(Some(ranked), row, draws)?, [1; 4]);
    assert_eq!(
        run(
            Some(Categorical {
                temperature_last: true,
                ..ranked
            }),
            row,
            draws
        )?,
        [0, 1, 1, 1]
    );
    Ok(())
}

#[test]
fn portable_prefix_handles_mismatch_stop_bonus_and_budget() -> anyhow::Result<()> {
    let mut b = GraphBuilder::new(Limits {
        max_nodes: 64,
        max_inline_bytes: 4096,
    });
    let mut input = |name| b.input(name, DataType::Int64, static_shape([5, 3]));
    let target = input("target")?;
    let proposal = input("proposal")?;
    let remaining = b.input("remaining", DataType::Int64, static_shape([5, 1]))?;
    let mut op = b.ops();
    let stop = op.onnx("Equal", &[(&target).into(), 99i64.into()], &[])?;
    let n = sampling::publication_count(&mut op, &target, &proposal, &stop, &remaining)?;
    b.output("count", &n)?;
    let mut session = InferenceSession::from_graph(b.finish()?)?;
    let target = Tensor::from_i64(&[5, 3], &[7, 8, 9, 1, 8, 9, 1, 2, 9, 1, 99, 9, 1, 2, 3])?;
    let proposal = Tensor::from_i64(
        &[5, 3],
        &[1, 2, -1, 1, 2, -1, 1, 2, -1, 1, 99, -1, 1, 2, -1],
    )?;
    let remaining = Tensor::from_i64(&[5, 1], &[3, 3, 3, 3, 1])?;
    assert_eq!(
        session.run(&[
            ("target", &target),
            ("proposal", &proposal),
            ("remaining", &remaining)
        ])?[0]
            .to_vec_i64(),
        [1, 2, 3, 2, 1]
    );
    Ok(())
}

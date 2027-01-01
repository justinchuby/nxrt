use nxrt_ir::{DataType, static_shape};
use nxrt_mobius::{
    builder::{GraphBuilder, Limits},
    nn::sampling::{self, Categorical},
};
use nxrt_session::{InferenceSession, Tensor};

fn build(policy: Option<Categorical>, rows: usize, vocab: usize) -> anyhow::Result<nxrt_ir::Graph> {
    let mut b = GraphBuilder::new(Limits {
        max_nodes: 64,
        max_inline_bytes: 4096,
    });
    let x = b.input("scores", DataType::Float32, static_shape([rows, vocab]))?;
    let token = if let Some(policy) = policy {
        let draw = b.input("draw", DataType::Float32, static_shape([rows, 1]))?;
        policy.add_to(&mut b.ops(), &x, &draw)?
    } else {
        sampling::greedy(&mut b.ops(), &x)?
    };
    b.output("token", &token)?;
    let g = b.finish()?;
    assert!(g.nodes().values().all(|n| n.is_default_domain()));
    Ok(g)
}
fn run(policy: Option<Categorical>, row: [f32; 4], draws: [f32; 4]) -> anyhow::Result<Vec<i64>> {
    let mut session = InferenceSession::from_graph(build(policy, 4, 4)?)?;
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
    check_prefix(|g| Ok(InferenceSession::from_graph(g)?))
}
fn check_prefix(
    prepare: impl FnOnce(nxrt_ir::Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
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
    let mut session = prepare(b.finish()?)?;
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

#[test]
#[ignore = "requires a Drift Metal plugin"]
fn metal_sampler_claim() -> anyhow::Result<()> {
    use nxrt_session::plugin_interop::{NativePluginSpec, PluginPlacement};
    use std::sync::Arc;
    let path = std::env::var("NXRT_DRIFT_PLUGIN_PATH")?;
    let (options, _resources) = crate::managed::ManagedLoadOptions::for_host(
        &crate::EngineConfig::default(),
        std::num::NonZeroUsize::MIN,
    )?;
    let spec = NativePluginSpec::host(
        path.into(),
        Some("ml_drift:metal".into()),
        "ml_drift",
        "metal",
        Default::default(),
        PluginPlacement::Exclusive,
    )?;
    let ep = Arc::new(nxrt_session::PluginExecutionProvider::new(
        spec,
        options.allocator.provider().clone(),
    )?);
    let prepare = |g| -> anyhow::Result<InferenceSession> {
        let session = options
            .resources
            .clone()
            .with_providers(nxrt_session::ExecutionProviderOrder::new(ep.clone()))
            .builder()
            .model_graph(g, Arc::default())
            .build()?;
        anyhow::ensure!(
            session.execution_provider_fallback_report().is_none(),
            "unexpected CPU fallback"
        );
        Ok(session)
    };
    let all = Categorical {
        temperature: 1.,
        temperature_last: false,
        top_k: 0,
        top_p: 1.,
        min_p: 0.,
    };
    let ranked = Categorical {
        temperature: 0.75,
        temperature_last: true,
        top_k: 32,
        top_p: 0.9,
        min_p: 0.05,
    };
    let mut failures = vec![];
    for (rows, policy) in [
        (1, None),
        (1, Some(all)),
        (1, Some(ranked)),
        (3, Some(ranked)),
        (1, Some(Categorical { top_k: 3, ..ranked })),
    ] {
        let verify = || -> anyhow::Result<()> {
            let vocab = if policy.is_some_and(|p| p.top_k == 32) {
                151936
            } else {
                1024
            };
            let g = build(policy, rows, vocab)?;
            let mut reference = InferenceSession::from_graph(g.clone())?;
            let mut session = prepare(g)?;
            if policy.is_some_and(|p| p.top_k != 0) {
                anyhow::ensure!(
                    session
                        .whole_native_graph()
                        .is_some_and(|g| g.num_nodes() == 1
                            && g.nodes()
                                .values()
                                .all(nxrt_session::plugin_interop::is_plugin_fused_node)),
                    "expected one exclusive plugin partition"
                );
            }
            // Exercise a masked first channel group in both bare Softmax
            // and a ranked distribution with masked candidates.
            let scores = Tensor::from_f32(
                &[rows, vocab],
                &(0..rows * vocab)
                    .map(|i| {
                        if i % vocab < 8 {
                            f32::NEG_INFINITY
                        } else {
                            ((i * 337) % 1021) as f32 / 128.
                        }
                    })
                    .collect::<Vec<_>>(),
            )?;
            let draw = Tensor::from_f32(&[rows, 1], &[0.42, 0., 0.9999][..rows])?;
            let mut feeds = vec![("scores", &scores)];
            if policy.is_some() {
                feeds.push(("draw", &draw));
            }
            let expected = reference.run(&feeds)?[0].to_vec_i64();
            let actual = session.run(&feeds)?[0].to_vec_i64();
            anyhow::ensure!(actual == expected, "{actual:?} vs {expected:?}");
            Ok(())
        };
        if let Err(e) = verify() {
            failures.push(format!("{rows} {policy:?} {e:#}"));
        }
    }
    if let Err(err) = check_prefix(prepare) {
        failures.push(format!("prefix: {err:#}"));
    }
    if let Err(err) = verify_rows(prepare) {
        failures.push(format!("verification: {err:#}"));
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[test]
fn portable_verification_matches_deterministic_proposals() -> anyhow::Result<()> {
    verify_rows(|g| Ok(InferenceSession::from_graph(g)?))
}

fn verify_rows(
    prepare: impl FnOnce(nxrt_ir::Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    use crate::native_decode::{StochasticVerifyOutcome, verify_draft_stochastic_f32};
    let policy = Categorical {
        temperature: 0.75,
        temperature_last: true,
        top_k: 3,
        top_p: 0.95,
        min_p: 0.05,
    };
    let scores = [
        [1., 0., 0., -1.],
        [1., 0., 0., -1.],
        [1., 0., 0., -1.],
        [1., 0., 0., -1.],
        [0., 100., 0., 0.],
    ];
    let proposals = [0i64, 0, 0, 3, 1];
    let accept = [0., 0.99, 0.99, 0., 0.99999994];
    let resample = [0., 0., 0.99999994, 0., 0.];
    let mut b = GraphBuilder::new(Limits {
        max_nodes: 64,
        max_inline_bytes: 4096,
    });
    let x = b.input("scores", DataType::Float32, static_shape([5, 4]))?;
    let d = b.input("draft", DataType::Int64, static_shape([5, 1]))?;
    let a = b.input("accept", DataType::Float32, static_shape([5, 1]))?;
    let r = b.input("resample", DataType::Float32, static_shape([5, 1]))?;
    let verified = policy.verify_deterministic(&mut b.ops(), &x, &d, &a, &r)?;
    b.output("selected", &verified)?;
    let mut session = prepare(b.finish()?)?;
    let actual = session.run(&[
        ("scores", &Tensor::from_f32(&[5, 4], scores.as_flattened())?),
        ("draft", &Tensor::from_i64(&[5, 1], &proposals)?),
        ("accept", &Tensor::from_f32(&[5, 1], &accept)?),
        ("resample", &Tensor::from_f32(&[5, 1], &resample)?),
    ])?[0]
        .to_vec_i64();
    let params = nxrt_ir::sample_logits::DeviceSampleParams {
        temperature: policy.temperature,
        temperature_last: policy.temperature_last,
        top_k: policy.top_k,
        top_p: policy.top_p,
        min_p: policy.min_p,
        greedy: false,
        rng_value: 0.,
    };
    let expected: Vec<_> = (0..5)
        .map(|i| {
            match verify_draft_stochastic_f32(
                &scores[i],
                proposals[i] as u32,
                &params,
                accept[i],
                resample[i],
            ) {
                StochasticVerifyOutcome::Accepted => proposals[i],
                StochasticVerifyOutcome::Rejected { bonus } => i64::from(bonus),
            }
        })
        .collect();
    assert_eq!(actual, expected);
    assert_eq!(actual, [0, 1, 2, 0, 1]);
    Ok(())
}

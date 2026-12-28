//! A raw history and a matrix have different lifetimes inside a step.
//! The caller publishes both at the same cut, including after a handoff.
use super::*;
use nxrt_mobius::{
    nn::ShortConvActivation,
    state::{
        ConvHistorySpec, LinearAttentionInputs, LinearAttentionOptions, LinearAttentionUpdate,
        RecurrentStateSpec,
    },
};
use nxrt_session::state::{BundleOwner, SlotResults};
use std::num::NonZeroUsize;

pub(super) fn model(gated: bool, delta: bool, trace: bool) -> anyhow::Result<Vec<u8>> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 32,
        max_inline_bytes: 256,
    });
    let one = NonZeroUsize::MIN;
    let two = 2.try_into()?;
    let batch = g.symbol("batch")?;
    let time = g.symbol("time")?;
    let x = g.input("x", DataType::Float32, vec![batch, 1.into(), time])?;
    let q = g.input("q", DataType::Float32, vec![batch, time, 1.into()])?;
    let history = g.conv_history_input(
        "samples",
        ConvHistorySpec {
            batch,
            channels: one,
            kernel: two,
            dilation: two,
            dtype: DataType::Float32,
        },
    )?;
    let state = g.recurrent_state_input(
        "carry",
        RecurrentStateSpec {
            batch,
            heads: one,
            key_width: one,
            value_width: one,
            dtype: DataType::Float32,
        },
    )?;
    let mut op = g.ops();
    let mut literal = |shape: &[usize], data: &[f32]| {
        op.constant(&nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            shape.to_vec(),
            data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))
    };
    let taps = literal(&[1, 1, 2], &[2., 3.])?;
    let bias = literal(&[1], &[0.5])?;
    let decay = literal(&[1], &[-std::f32::consts::LN_2])?;
    let gain = literal(&[1], &[0.25])?;
    let (filtered, suffix) =
        op.causal_conv(&x, &history, &taps, Some(&bias), ShortConvActivation::Silu)?;
    let value = op.transpose(&filtered, &[0, 2, 1])?;
    let log_decay = &op.mul(&q, &decay)?;
    let beta = &op.mul(&q, &gain)?;
    let update = match (gated, delta) {
        (false, false) => LinearAttentionUpdate::Linear,
        (true, false) => LinearAttentionUpdate::Gated { log_decay },
        (false, true) => LinearAttentionUpdate::Delta { beta },
        (true, true) => LinearAttentionUpdate::GatedDelta { log_decay, beta },
    };
    let step = op.linear_attention(
        LinearAttentionInputs {
            query: &q,
            key: &q,
            value: &value,
            update,
        },
        &state,
        LinearAttentionOptions {
            query_heads: one,
            key_heads: one,
            value_heads: None,
            scale: 1.,
            trajectory: trace,
        },
    )?;
    g.output("y", &step.output)?;
    if let Some(trajectory) = step.trajectory {
        g.output("trace", &trajectory)?;
    }
    g.conv_history_output("suffix", &suffix)?;
    g.recurrent_state_output("updated", &step.next)?;
    Ok(nxrt_loader::encode_model(&nxrt_loader::Model::new(
        &g.finish()?,
    ))?)
}

fn open(
    owner: &BundleOwner,
    gated: bool,
    delta: bool,
    trace: bool,
) -> anyhow::Result<InvocationSession> {
    let bytes = model(gated, delta, trace)?;
    let (graph, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&bytes, ".", &Default::default())?;
    assert!(graph.model_metadata_props.is_empty());
    let schema = nxrt_ir::state::native_schema(&graph).map_err(anyhow::Error::msg)?;
    for &port in graph
        .inputs()
        .iter()
        .skip(2)
        .chain(graph.outputs().iter().rev().take(2))
    {
        assert!(schema.bundle_spec(port).is_some());
    }
    Ok(InvocationSession::new(
        graph,
        weights,
        cpu()?,
        &[("samples", owner.clone()), ("carry", owner.clone())],
    )?)
}

fn close(actual: &Tensor, expected: &[f32]) {
    let data = actual.to_vec_f32();
    assert_eq!(data.len(), expected.len());
    for (a, e) in data.iter().zip(expected) {
        assert!((a - e).abs() < 2e-5, "{a} vs {e}");
    }
}

#[derive(Clone, Copy)]
struct Lane {
    history: [f32; 2],
    matrix: f32,
}

fn compare(
    out: &SlotResults,
    lanes: &mut [Lane],
    samples: &[f32],
    gated: bool,
    delta: bool,
) -> anyhow::Result<()> {
    let n = samples.len() / lanes.len();
    let mut expected = Vec::new();
    for (lane, chunk) in lanes.iter_mut().zip(samples.chunks_exact(n.max(1))) {
        for &x in chunk {
            let z = 2. * lane.history[0] + 3. * x + 0.5;
            let value = z / (1. + (-z).exp());
            lane.history = [lane.history[1], x];
            if gated {
                lane.matrix *= 0.5;
            }
            lane.matrix += if delta {
                0.25 * (value - lane.matrix)
            } else {
                value
            };
            expected.push(lane.matrix);
        }
    }
    assert_eq!(
        out.outputs["y"].as_tensor().unwrap().shape,
        [lanes.len(), n, 1]
    );
    close(out.outputs["y"].as_tensor().unwrap(), &expected);
    if let Some(trace) = out.outputs.get("trace") {
        let trace = trace.as_tensor().unwrap();
        assert_eq!(trace.shape, [lanes.len(), n, 1, 1, 1]);
        close(trace, &expected);
    }
    let current = out.state.get();
    assert_eq!(current.get("filter")?.export_bytes()?, lanes.len() * 2 * 4);
    assert_eq!(current.get("attention")?.export_bytes()?, lanes.len() * 4);
    let raw = current.get("filter")?.export_fields()?;
    let matrix = current.get("attention")?.export_fields()?;
    assert_eq!(
        raw[0].1.to_vec_f32(),
        lanes.iter().flat_map(|l| l.history).collect::<Vec<_>>()
    );
    close(
        &matrix[0].1,
        &lanes.iter().map(|l| l.matrix).collect::<Vec<_>>(),
    );
    Ok(())
}

#[test]
fn chronological_history_and_matrix_publish_at_one_cut() -> anyhow::Result<()> {
    let ports = [
        binding("attention", "carry", Some("updated")),
        binding("filter", "samples", Some("suffix")),
    ];
    for (gated, delta) in [(false, false), (true, false), (false, true), (true, true)] {
        let owner = BundleOwner::new();
        let source = open(&owner, gated, delta, true)?;
        let seed = source.initial_fields(
            "samples",
            vec![("history", Tensor::from_f32(&[2, 1, 2], &[1., -1., 0., 2.])?)],
        )?;
        let matrix = source.initial_fields(
            "carry",
            vec![("matrix", Tensor::from_f32(&[2, 1, 1, 1], &[4., -3.])?)],
        )?;
        let head = StateSlots::start(&[("filter", seed), ("attention", matrix)])?;
        let mut source = source.bind_slots(&ports)?;
        let base = head.pin()?;
        let initial = [
            Lane {
                history: [1., -1.],
                matrix: 4.,
            },
            Lane {
                history: [0., 2.],
                matrix: -3.,
            },
        ];
        let mut lanes = initial;
        let xs = [0.5, 1., -1., -0.5, 2., 3.];
        let raw = Tensor::from_f32(&[2, 1, 3], &xs)?;
        let q = Tensor::from_f32(&[2, 3, 1], &[1.; 6])?;
        let block = source.run(head.reserve(base.version())?, &[("x", &raw), ("q", &q)])?;
        compare(&block, &mut lanes, &xs, gated, delta)?;
        assert!(block.outputs.contains_key("trace"));
        let empty = block.state.fork();
        let skipped = source.run(
            empty.reserve(&empty.version()?)?,
            &[
                ("x", &Tensor::zeros(DataType::Float32, vec![2, 1, 0])?),
                ("q", &Tensor::zeros(DataType::Float32, vec![2, 0, 1])?),
            ],
        )?;
        compare(&skipped, &mut lanes, &[], gated, delta)?;
        drop(source);
        let fork = block.state.fork();
        let mut decoder = open(&owner, gated, delta, false)?.bind_slots(&ports)?;
        let next = [2., -2.];
        let x = Tensor::from_f32(&[2, 1, 1], &next)?;
        let q = Tensor::from_f32(&[2, 1, 1], &[1.; 2])?;
        let feeds = [("x", &x), ("q", &q)];
        let foreign_batch = Tensor::zeros(DataType::Float32, vec![1, 1, 1])?;
        let error = decoder
            .run(
                head.reserve(block.state.version())?,
                &[("x", &foreign_batch), ("q", &foreign_batch)],
            )
            .err()
            .expect("two stored lanes cannot bind one input lane");
        assert!(
            matches!(&error, nxrt_session::SessionError::UnsupportedExecutionState { reason } if reason.contains("must match state extent 2")),
            "{error}"
        );
        assert_eq!(head.version()?, *block.state.version());
        let ticket = head.reserve(block.state.version())?;
        let cancel = ticket.cancellation();
        let attempt = decoder.stage(ticket, &feeds)?;
        assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
        assert!(attempt.publish().is_err());
        assert_eq!(head.version()?, *block.state.version());
        let committed = decoder.run(head.reserve(block.state.version())?, &feeds)?;
        let mut sibling = lanes;
        compare(&committed, &mut lanes, &next, gated, delta)?;
        let other = [-1., 0.];
        let alt = Tensor::from_f32(&[2, 1, 1], &other)?;
        let branch = decoder.run(fork.reserve(&fork.version()?)?, &[("x", &alt), ("q", &q)])?;
        compare(&branch, &mut sibling, &other, gated, delta)?;
        let reset = head.reserve(committed.state.version())?.restore(&base)?;
        let replay = decoder.run(head.reserve(&reset)?, &feeds)?;
        let mut fresh = initial;
        compare(&replay, &mut fresh, &next, gated, delta)?;
    }
    Ok(())
}

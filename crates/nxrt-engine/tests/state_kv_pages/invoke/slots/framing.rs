//! A stream may suspend before the next full frame, then resume or flush.
use super::*;
use nxrt_mobius::state::{WindowSpec, WindowTail};
use nxrt_session::state::BundleOwner;

pub(super) fn model(width: usize, hop: usize, tail: WindowTail) -> anyhow::Result<Vec<u8>> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 256,
        max_inline_bytes: 4096,
    });
    let n = g.symbol("samples")?;
    let samples = g.input("samples", DataType::Float32, vec![n])?;
    let eos = g.input("end", DataType::Bool, vec![])?;
    let state = g.window_state_input(
        "state",
        WindowSpec {
            width: width.try_into()?,
            hop: hop.try_into()?,
            tail,
        },
    )?;
    let step = g.ops().window_push(&samples, &state, &eos)?;
    g.output("frames", &step.frames)?;
    g.output("origins", &step.origins)?;
    g.output("accepted", &step.accepted)?;
    g.window_state_output("next", &step.next)?;
    Ok(nxrt_loader::encode_model(&nxrt_loader::Model::new(
        &g.finish()?,
    ))?)
}

fn open(
    owner: &BundleOwner,
    width: usize,
    hop: usize,
    tail: WindowTail,
) -> anyhow::Result<InvocationSession> {
    let bytes = model(width, hop, tail)?;
    let (graph, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&bytes, ".", &Default::default())?;
    assert!(graph.model_metadata_props.is_empty());
    Ok(InvocationSession::new(
        graph,
        weights,
        cpu()?,
        &[("state", owner.clone())],
    )?)
}

fn flag(end: bool) -> anyhow::Result<Tensor> {
    Ok(Tensor::from_raw(DataType::Bool, vec![], &[u8::from(end)])?)
}

fn initial(s: &InvocationSession, width: usize) -> anyhow::Result<StateValue> {
    Ok(s.initial_fields(
        "state",
        vec![
            (
                "overlap",
                Tensor::zeros(DataType::Float32, vec![width - 1])?,
            ),
            ("cursor", Tensor::from_i64(&[], &[0])?),
            ("origin", Tensor::from_i64(&[], &[0])?),
            ("ended", flag(false)?),
        ],
    )?)
}

fn push(
    s: &mut InvocationSession,
    prior: &StateValue,
    samples: &[f32],
    end: bool,
) -> anyhow::Result<InvocationOutputs> {
    Ok(s.invoke(
        &[
            ("samples", &Tensor::from_f32(&[samples.len()], samples)?),
            ("end", &flag(end)?),
        ],
        &[("state", prior)],
    )?)
}

#[test]
fn frame_phase_survives_handoff_and_cancelled_or_rejected_calls_spend_no_epoch()
-> anyhow::Result<()> {
    let owner = BundleOwner::new();
    let mut source = open(&owner, 4, 2, WindowTail::Drop)?;
    let seed = initial(&source, 4)?;
    let first = push(&mut source, &seed, &[1., 2., 3.], false)?;
    assert_eq!(first.tensor("frames")?.shape, [0, 4]);
    let second = push(&mut source, first.state("next")?, &[4., 5.], false)?;
    assert_eq!(second.tensor("origins")?.to_vec_i64(), [0]);
    let cut = second.state("next")?.clone();
    let drop_tail = push(&mut source, &cut, &[], true)?;
    assert_eq!(drop_tail.tensor("frames")?.shape, [0, 4]);
    drop(source);
    let mut wrong = open(&owner, 4, 1, WindowTail::Drop)?;
    assert!(push(&mut wrong, &cut, &[6.], false).is_err());
    let mut s = open(&owner, 4, 2, WindowTail::ZeroPad)?;
    let alternate = push(&mut s, &cut, &[], true)?;
    assert_eq!(alternate.tensor("frames")?.to_vec_f32(), [3., 4., 5., 0.]);
    let mut step = s.bind_slots(&[binding("audio", "state", Some("next"))])?;
    let head = StateSlots::start(&[("audio", cut.clone())])?;
    let base = head.version()?;
    let chunk = Tensor::from_f32(&[4], &[6., 7., 8., 9.])?;
    let end = flag(true)?;
    let feeds = [("samples", &chunk), ("end", &end)];
    let ticket = head.reserve(&base)?;
    let cancel = ticket.cancellation();
    let attempt = step.stage(ticket, &feeds)?;
    assert_eq!(
        attempt.inspect()?["accepted"]
            .as_tensor()
            .unwrap()
            .as_bytes(),
        [1]
    );
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    assert!(attempt.inspect().is_err());
    assert!(attempt.publish().is_err());
    assert_eq!(head.version()?, base);
    let retry = step.stage(head.reserve(&base)?, &feeds)?;
    assert_eq!(
        retry.inspect()?["accepted"].as_tensor().unwrap().as_bytes(),
        [1]
    );
    let done = retry.publish()?;
    assert_eq!(
        done.outputs["origins"].as_tensor().unwrap().to_vec_i64(),
        [2, 4, 6]
    );
    assert_eq!(
        done.outputs["frames"].as_tensor().unwrap().to_vec_f32(),
        [3., 4., 5., 6., 5., 6., 7., 8., 7., 8., 9., 0.]
    );
    assert_eq!(
        done.state.get().get("audio")?.export_bytes()?,
        3 * 4 + 2 * 8 + 1
    );
    let fields = done.state.get().get("audio")?.export_fields()?;
    assert_eq!(fields[1].1.to_vec_i64(), [9]);
    assert_eq!(fields[2].1.to_vec_i64(), [9]);
    assert_eq!(fields[3].1.as_bytes(), [1]);
    let version = head.version()?;
    let rejected = step.stage(head.reserve(&version)?, &feeds)?;
    assert_eq!(
        rejected.inspect()?["accepted"]
            .as_tensor()
            .unwrap()
            .as_bytes(),
        [0]
    );
    drop(rejected);
    assert_eq!(head.version()?, version);
    let empty = Tensor::zeros(DataType::Float32, vec![0])?;
    let flush = step.stage(
        head.reserve(&version)?,
        &[("samples", &empty), ("end", &end)],
    )?;
    assert_eq!(
        flush.inspect()?["accepted"].as_tensor().unwrap().as_bytes(),
        [1]
    );
    assert_eq!(
        flush.inspect()?["frames"].as_tensor().unwrap().shape,
        [0, 4]
    );
    drop(flush);
    assert_eq!(head.version()?, version);
    assert_eq!(cut.export_fields()?[0].1.to_vec_f32(), [3., 4., 5.]);
    Ok(())
}

#[test]
fn width_one_retains_an_empty_field() -> anyhow::Result<()> {
    let mut s = open(&BundleOwner::new(), 1, 1, WindowTail::ZeroPad)?;
    let seed = initial(&s, 1)?;
    let out = push(&mut s, &seed, &[1., 2.], true)?;
    assert_eq!(out.tensor("frames")?.to_vec_f32(), [1., 2.]);
    assert_eq!(out.state("next")?.export_bytes()?, 2 * 8 + 1);
    assert_eq!(out.state("next")?.export_fields()?[0].1.shape, [0]);
    Ok(())
}

#[test]
fn sample_at_a_time_matches_absolute_frame_origins() -> anyhow::Result<()> {
    let signal: Vec<f32> = (0..13).map(|i| i as f32).collect();
    for (width, hop) in [(2, 1), (3, 3), (5, 3), (6, 1)] {
        let mut s = open(&BundleOwner::new(), width, hop, WindowTail::Drop)?;
        let mut state = initial(&s, width)?;
        let mut starts = Vec::new();
        let mut frames = Vec::new();
        for sample in signal.chunks(1) {
            let step = push(&mut s, &state, sample, false)?;
            assert_eq!(step.tensor("accepted")?.as_bytes(), [1]);
            state = step.state("next")?.clone();
            starts.extend(step.tensor("origins")?.to_vec_i64());
            frames.extend(step.tensor("frames")?.to_vec_f32());
        }
        let expected: Vec<_> = (0..=signal.len() - width)
            .step_by(hop)
            .map(|i| i as i64)
            .collect();
        assert_eq!(starts, expected);
        assert_eq!(
            frames,
            signal
                .windows(width)
                .step_by(hop)
                .flatten()
                .copied()
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}

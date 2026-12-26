//! Forward cells with a symbolic batch. Compare committed lanes with a scalar
//! reference, including a fork with reordered lanes and one fresh stream.
use super::*;
use nxrt_mobius::state::{
    HiddenStateSpec, RecurrentCell, RecurrentDirection, RecurrentInputs, RecurrentLayout,
    RecurrentOptions,
};
use nxrt_session::state::BundleOwner;

pub(super) fn model(cell: RecurrentCell, layout: RecurrentLayout) -> anyhow::Result<Vec<u8>> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 48,
        max_inline_bytes: 1024,
    });
    let b = g.symbol("batch")?;
    let time = g.symbol("time")?;
    let dims = match layout {
        RecurrentLayout::BatchMajor => vec![b, time, 1.into()],
        RecurrentLayout::TimeMajor => vec![time, b, 1.into()],
    };
    let x = g.input("x", DataType::Float32, dims)?;
    let lens = g.input("lens", DataType::Int32, vec![b])?;
    let prior = g.hidden_state_input(
        "prior",
        HiddenStateSpec {
            cell,
            batch: b,
            width: NonZeroUsize::MIN,
            dtype: DataType::Float32,
            layout,
        },
    )?;
    let mut op = g.ops();
    let gates = match cell {
        RecurrentCell::Rnn => 1,
        RecurrentCell::Gru => 3,
        RecurrentCell::Lstm => 4,
    };
    // The input contributes only to the candidate. All sigmoid gates are 1/2.
    let mut weight = |last: f32| {
        let mut data = vec![0f32; gates];
        data[gates - 1] = last;
        op.constant(&nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![1, gates, 1],
            data.into_iter().flat_map(f32::to_le_bytes).collect(),
        ))
    };
    let w = weight(1.)?;
    let r = weight(0.)?;
    let step = op.recurrent(
        RecurrentInputs {
            sequence: &x,
            input_weights: &w,
            recurrent_weights: &r,
            bias: None,
            sequence_lens: Some(&lens),
            peepholes: None,
        },
        &prior,
        RecurrentOptions {
            direction: RecurrentDirection::Forward,
            sequence_output: true,
            attributes: &[],
        },
    )?;
    g.output("y", &step.sequence.unwrap())?;
    g.hidden_state_output("next", &step.next)?;
    Ok(nxrt_loader::encode_model(&nxrt_loader::Model::new(
        &g.finish()?,
    ))?)
}

fn open(bytes: &[u8], owner: &BundleOwner) -> anyhow::Result<InvocationSession> {
    let (graph, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(bytes, ".", &Default::default())?;
    assert!(graph.model_metadata_props.is_empty());
    Ok(InvocationSession::new(
        graph,
        weights,
        cpu()?,
        &[("prior", owner.clone())],
    )?)
}

fn step(cell: RecurrentCell, x: f32, h: f32, c: f32) -> [f32; 2] {
    match cell {
        RecurrentCell::Rnn => [x.tanh(), 0.],
        RecurrentCell::Gru => [0.5 * (h + x.tanh()), 0.],
        RecurrentCell::Lstm => {
            let next = 0.5 * (c + x.tanh());
            [0.5 * next.tanh(), next]
        }
    }
}

fn check(value: &StateValue, expected: &[[f32; 2]], lstm: bool) -> anyhow::Result<()> {
    let count = if lstm { 2 } else { 1 };
    assert_eq!(value.export_bytes()?, count * expected.len() * 4);
    let fields = value.export_fields()?;
    assert_eq!(fields.len(), count);
    for (i, (name, field)) in fields.iter().enumerate() {
        assert_eq!(name, ["h", "c"][i]);
        let actual = field.to_vec_f32();
        assert_eq!(actual.len(), expected.len());
        for (v, e) in actual.iter().zip(expected) {
            assert!((v - e[i]).abs() < 2e-6, "{name} {v} vs {}", e[i]);
        }
    }
    Ok(())
}

#[test]
fn symbolic_hidden_cells_handoff_cancel_and_remap_lanes() -> anyhow::Result<()> {
    for cell in [RecurrentCell::Rnn, RecurrentCell::Gru, RecurrentCell::Lstm] {
        let lstm = cell == RecurrentCell::Lstm;
        let batch_first = cell == RecurrentCell::Gru;
        let layout = if batch_first {
            RecurrentLayout::BatchMajor
        } else {
            RecurrentLayout::TimeMajor
        };
        let shape = |b| if batch_first { [b, 1, 1] } else { [1, b, 1] };
        let tensor = |data: &[f32]| Tensor::from_f32(&shape(data.len()), data);
        let lengths = |v: &[i32]| {
            Tensor::from_raw(
                DataType::Int32,
                vec![v.len()],
                &v.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>(),
            )
        };
        let bytes = model(cell, layout)?;
        let owner = BundleOwner::new();
        let mut a = open(&bytes, &owner)?;
        let mut b = open(&bytes, &owner)?;
        let shared = a
            .shared_state_input("prior")?
            .intersect(b.shared_state_input("prior")?)?;
        let init = |h: &[f32], c: &[f32]| -> anyhow::Result<_> {
            let mut fields = vec![("h", tensor(h)?)];
            if lstm {
                fields.push(("c", tensor(c)?));
            }
            Ok(shared.initial_fields(fields)?)
        };
        if lstm {
            assert!(init(&[0., 0.], &[0.]).is_err());
            assert!(shared.initial_fields(vec![("h", tensor(&[0.])?)]).is_err());
        }
        let seed = init(&[0., 0.25], &[0., 0.75])?;
        let x = tensor(&[0.5, 9.])?;
        let lens = lengths(&[1, 0])?;
        let feeds = [("x", &x), ("lens", &lens)];
        let first = a.invoke(&feeds, &[("prior", &seed)])?;
        drop(a);
        let h1 = step(cell, 0.5, 0., 0.);
        let inactive = [0.25, 0.75];
        let previous = first.state("next")?;
        check(previous, &[h1, inactive], lstm)?;
        assert_eq!(first.tensor("y")?.to_vec_f32()[1], 0.);
        let mut other = open(
            &model(
                cell,
                if batch_first {
                    RecurrentLayout::TimeMajor
                } else {
                    RecurrentLayout::BatchMajor
                },
            )?,
            &owner,
        )?;
        let single = init(&[0.], &[0.])?;
        let one = tensor(&[0.5])?;
        let active = lengths(&[1])?;
        // Layout is part of the schema even for identical [1,1,1] shapes.
        let one_feed = [("x", &one), ("lens", &active)];
        assert!(other.invoke(&one_feed, &[("prior", &single)]).is_err());
        assert!(b.invoke(&one_feed, &[("prior", previous)]).is_err());
        let fresh = b.invoke(&one_feed, &[("prior", &single)])?;
        check(fresh.state("next")?, &[h1], lstm)?;
        // Clear lane zero and move it to lane one. Lane one becomes lane zero.
        let swapped = init(&[inactive[0], 0.], &[inactive[1], 0.])?;
        let both = lengths(&[1, 1])?;
        let branch = b.invoke(&[("x", &x), ("lens", &both)], &[("prior", &swapped)])?;
        check(
            branch.state("next")?,
            &[step(cell, 0.5, 0.25, 0.75), step(cell, 9., 0., 0.)],
            lstm,
        )?;
        let mut bound = b.bind_slots(&[binding("memory", "prior", Some("next"))])?;
        let head = StateSlots::start(&[("memory", previous.clone())])?;
        let base = head.version()?;
        let ticket = head.reserve(&base)?;
        let cancel = ticket.cancellation();
        let pending = bound.stage(ticket, &feeds)?;
        assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
        assert!(pending.publish().is_err());
        assert_eq!(head.version()?, base);
        let committed = bound.run(head.reserve(&base)?, &feeds)?;
        check(
            committed.state.get().get("memory")?,
            &[step(cell, 0.5, h1[0], h1[1]), inactive],
            lstm,
        )?;
        check(previous, &[h1, inactive], lstm)?;
    }
    Ok(())
}

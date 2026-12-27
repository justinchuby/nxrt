//! Match exact cuts without pinning every previous partially filled page.
use super::*;
use nxrt_session::state::{BoundInvocation, SlotTrajectory};

fn writer(graph: Graph, owner: &KvOwner) -> anyhow::Result<BoundInvocation> {
    Ok(session(graph, cpu()?, owner)?.bind_slots(&[binding(
        "history",
        "kv_tensor_0",
        Some("next"),
    )])?)
}

#[test]
fn every_prefix_survives_a_new_append_with_zero_intermediate_pins() -> anyhow::Result<()> {
    let store = pool(8)?;
    let owner = KvOwner::with_store(16.try_into()?, Arc::new(store.clone()));
    let graph = native::reload()?.0;
    let mut bound = writer(graph.clone(), &owner)?;
    let mut control = writer(graph, &KvOwner::dense(16.try_into()?))?;
    assert!(bound.session().row_provider().is_some());
    assert!(control.session().has_tensor_projection());
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    for cut in 1..=8usize {
        let empty = bound.session().empty("kv_tensor_0")?;
        let head = StateSlots::start(&[("history", empty)])?;
        let base = head.pin()?;
        let serial = StateSlots::start(&[("history", control.session().empty("kv_tensor_0")?)])?;
        let mut reference = None;
        let mut proposal: Option<SlotTrajectory> = None;
        for i in 1..=8 {
            let x = row(i as f32)?;
            let feeds = [("q", &q), ("q2", &q), ("k", &x), ("v", &x)];
            if i <= cut {
                reference = Some(control.run(serial.reserve(&serial.version()?)?, &feeds)?);
            }
            proposal = Some(match proposal {
                None => bound
                    .stage(head.reserve(base.version())?, &feeds)?
                    .retain(8.try_into()?)
                    .limit_snapshots(0)?,
                Some(previous) => previous.advance(&mut bound, &feeds)?,
            });
        }
        let proposal = proposal.unwrap();
        assert_eq!(proposal.retained_snapshots(), 0);
        assert_eq!(store.live_page_counts()?, (4, 0));
        let step = cut.try_into()?;
        assert_eq!(
            proposal.recovery(step, "history")?,
            if cut == 8 {
                SlotRecovery::Retained
            } else {
                SlotRecovery::ExactPrefix { rows: cut }
            }
        );
        let result = proposal.publish(step)?;
        assert_eq!(result.state.version().epoch(), 1);
        let reference = reference.unwrap();
        compare_outputs(&result, &reference);
        let expected = (1..=cut)
            .flat_map(|i| [i as f32, i as f32 + 1.])
            .collect::<Vec<_>>();
        let saved = result.state.get().get("history")?;
        for t in saved.export()? {
            assert_eq!(t.to_vec_f32(), expected);
        }
        assert_eq!(store.live_page_counts()?, (cut.div_ceil(2), 0));
        // Write through the recovered partial page. Rejected rows must
        // not reappear and the accepted pin must remain byte-identical.
        let x = row(21.)?;
        let feeds = [("q", &q), ("q2", &q), ("k", &x), ("v", &x)];
        let next = bound.run(head.reserve(result.state.version())?, &feeds)?;
        let serial_next = control.run(serial.reserve(reference.state.version())?, &feeds)?;
        compare_outputs(&next, &serial_next);
        let mut extended = expected.clone();
        extended.extend([21., 22.]);
        for t in next.state.get().get("history")?.export()? {
            assert_eq!(t.to_vec_f32(), extended);
        }
        assert_eq!(saved.export()?[0].to_vec_f32(), expected);
        assert_eq!(base.get().get("history")?.history()?.length, 0);
    }
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

fn compare_outputs(
    actual: &nxrt_session::state::SlotResults,
    reference: &nxrt_session::state::SlotResults,
) {
    for key in ["context", "second"] {
        let values = actual.outputs[key].as_tensor().unwrap().to_vec_f32();
        let expected = reference.outputs[key].as_tensor().unwrap().to_vec_f32();
        assert_eq!(values.len(), expected.len());
        for (x, y) in values.into_iter().zip(expected) {
            assert!((x - y).abs() < 2e-5, "{key}: {x} vs {y}");
        }
    }
}

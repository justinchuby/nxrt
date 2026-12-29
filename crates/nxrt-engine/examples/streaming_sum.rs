//! A streaming sensor, from a bare graph to a shared, versioned slot.
//! Run with `cargo run -p nxrt-engine --example streaming_sum`.
use anyhow::{Context, Result};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::DataType;
use nxrt_mobius::{
    builder::{GraphBuilder, Limits},
    state::{BundleField, BundleSpec},
};
use nxrt_session::{
    ExecutionProviderOrder, SessionOutput, Tensor,
    state::{BundleOwner, InvocationSession, SlotBinding, StateConflict, StateSlots},
};
use std::{collections::HashMap, sync::Arc};

// The graph specifies the update. It knows nothing about streams or forks.
fn model() -> Result<nxrt_ir::Graph> {
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 4,
        max_inline_bytes: 0,
    });
    let prior = graph.bundle_input(
        "prior",
        BundleSpec {
            schema: "example.running_sum.v1".into(),
            fields: vec![BundleField {
                name: "sum".into(),
                dtype: DataType::Float32,
                shape: vec![1.into()],
            }],
        },
    )?;
    let sample = graph.input("sample", DataType::Float32, vec![1.into()])?;
    let mut op = graph.ops();
    let old = prior.read(&mut op)?;
    let total = op.add(&old[0], &sample)?;
    let next = prior.replace(&mut op, &[("sum", &total)])?;
    graph.output("total", &total)?;
    graph.bundle_output("next", &next)?;
    Ok(graph.finish()?)
}

fn total(outputs: &HashMap<String, SessionOutput>) -> Result<f32> {
    let tensor = outputs
        .get("total")
        .and_then(SessionOutput::as_tensor)
        .context("expected a tensor named 'total', check the graph outputs")?;
    let [sum] = tensor.to_vec_f32().try_into().map_err(|_| {
        anyhow::anyhow!("expected a single reading in 'total', check the output shape")
    })?;
    Ok(sum)
}

pub fn main() -> Result<()> {
    let graph = model()?;
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let owner = BundleOwner::new();
    let open = || -> Result<_> {
        let cpu = ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::new()?));
        Ok(InvocationSession::new(
            graph.clone(),
            weights.clone(),
            cpu,
            &[("prior", owner.clone())],
        )?)
    };
    let value = |x| Tensor::from_f32(&[1], &[x]);

    // One caller owns the loop. Keep only the successor after the first call.
    let first = {
        let mut session = open()?;
        let zero = session.initial_fields("prior", vec![("sum", value(0.)?)])?;
        let out = session.invoke(&[("sample", &value(2.)?)], &[("prior", &zero)])?;
        let total = out.tensor("total")?.to_vec_f32();
        assert_eq!(total, [2.]);
        println!("first sample -> {}", total[0]);
        out.state("next")?.clone()
    };

    // Another session continues the same stream after the first session exits.
    let head = StateSlots::start(&[("sensor", first)])?;
    let mut step = open()?.bind_slots(&[SlotBinding {
        slot: "sensor",
        input: "prior",
        successor: Some("next"),
    }])?;
    let base = head.pin()?;
    let pending = step.stage(head.reserve(base.version())?, &[("sample", &value(100.)?)])?;
    let preview = total(pending.inspect()?)?;
    assert_eq!(preview, 102.);
    drop(pending); // The caller rejects this reading.
    assert_eq!(head.version()?, *base.version());
    println!("discarded preview -> {preview}");

    // Try a corrected reading on a branch without reserving the parent.
    let (branch, point) = base.fork_for_promotion();
    let trial = step.run(
        branch.reserve(&branch.version()?)?,
        &[("sample", &value(3.)?)],
    )?;
    assert_eq!(head.version()?, *base.version());
    let selected = head
        .reserve(point.parent())?
        .promote(&point, &trial.state)?;
    let accepted = total(&trial.outputs)?;
    assert_eq!(accepted, 5.);
    println!("accepted branch -> {accepted}");
    assert!(matches!(
        head.reserve(base.version()),
        Err(StateConflict::Stale { .. })
    ));

    // Reading the next sample on the parent checks what was actually published.
    let result = step.run(
        head.reserve(selected.version())?,
        &[("sample", &value(4.)?)],
    )?;
    let next = total(&result.outputs)?;
    assert_eq!(next, 9.);
    println!("next sample -> {next}");
    Ok(())
}

#[test]
fn cursor_follows_the_selected_reading() -> Result<()> {
    use nxrt_session::state::StateHandle;
    let session = InvocationSession::new(
        model()?,
        Arc::new(nxrt_loader::WeightStore::new()),
        ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::new()?)),
        &[("prior", BundleOwner::new())],
    )?;
    let value = |x| Tensor::from_f32(&[1], &[x]);
    let zero = session.initial_fields("prior", vec![("sum", value(0.)?)])?;
    let slots = StateSlots::new(&[("sensor", zero)])?;
    let head = StateHandle::new(slots.with_carry(0_u64));
    let mut step = session.bind_slots(&[SlotBinding {
        slot: "sensor",
        input: "prior",
        successor: Some("next"),
    }])?;
    let base = head.pin()?;
    let readings = step
        .stage(head.reserve(base.version())?, &[("sample", &value(2.)?)])?
        .retain(2.try_into()?)
        .advance(&mut step, &[("sample", &value(100.)?)])?;
    assert_eq!(*head.pin()?.get().carry(), 0);
    let first = readings.publish_with(1.try_into()?, 1)?;
    assert_eq!(total(&first.outputs)?, 2.);
    assert_eq!(*first.state.get().carry(), 1);
    let next = step
        .stage(
            head.reserve(first.state.version())?,
            &[("sample", &value(3.)?)],
        )?
        .publish_with(2)?;
    assert_eq!(total(&next.outputs)?, 5.);
    assert_eq!(*next.state.get().carry(), 2);
    Ok(())
}

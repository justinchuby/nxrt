//! Select complete workflow versions, including caller-defined tensor cells,
//! LSTM (H,C), explicit Philox words, a pending draw and two opaque KV slots.
use super::*;
use nxrt_engine::managed::{WorkflowCheckpoint, WorkflowMoveError};
use nxrt_engine::{PipelineTensors, managed::ManagedWorkflowState};
use nxrt_mobius::state::{
    HiddenStateSpec, RecurrentCell, RecurrentDirection, RecurrentInputs, RecurrentLayout,
    RecurrentOptions, RngDistribution,
};
use serde_json::json;

fn graph_builder() -> GraphBuilder {
    GraphBuilder::new(Limits {
        max_nodes: 1000,
        max_inline_bytes: 4096,
    })
}

fn cell() -> anyhow::Result<Graph> {
    let mut g = graph_builder();
    let x = g.input(
        "x",
        DataType::Float32,
        vec![1.into(), 1.into(), 1.into(), 2.into()],
    )?;
    let past = g.hidden_state_input(
        "pair",
        HiddenStateSpec {
            cell: RecurrentCell::Lstm,
            batch: 1.into(),
            width: NonZeroUsize::MIN,
            dtype: DataType::Float32,
            layout: RecurrentLayout::TimeMajor,
        },
    )?;
    let mut op = g.ops();
    let x = op.reshape_to(&x, &[1, 1, 2])?;
    // Three sigmoid gates are 1/2. The candidate depends on X and previous H.
    let mut constant = |width, data: &[f32]| {
        op.constant(&nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![1, 4, width],
            data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))
    };
    let w = constant(2, &[0., 0., 0., 0., 0., 0., 0.25, 0.])?;
    let r = constant(1, &[0., 0., 0., 0.25])?;
    let result = op.recurrent(
        RecurrentInputs {
            sequence: &x,
            input_weights: &w,
            recurrent_weights: &r,
            bias: None,
            sequence_lens: None,
            peepholes: None,
        },
        &past,
        RecurrentOptions {
            direction: RecurrentDirection::Forward,
            sequence_output: false,
            attributes: &[],
        },
    )?;
    g.hidden_state_output("next", &result.next)?;
    // This workflow observes H and C independently as ordinary tensor cells.
    let graph = g.finish()?;
    let ports = [
        (graph.inputs()[1], ["h", "c"]),
        (graph.outputs()[0], ["h1", "c1"]),
    ];
    let mut export = nxrt_ir::state::NativeStateGraph::new(graph, &[])
        .and_then(|g| g.lower())
        .map_err(anyhow::Error::msg)?;
    for (id, names) in ports {
        for (&port, name) in export.bundle_ports[&id].iter().zip(names) {
            export.graph.value_mut(port).set_name(Some(name.into()));
        }
    }
    Ok(export.graph)
}

fn sampler() -> anyhow::Result<Graph> {
    let mut g = graph_builder();
    let stream = g.input("stream", DataType::Uint32, vec![6.into()])?;
    let (draw, next) = g.ops().philox_draw(&stream, &[4], RngDistribution::Raw)?;
    g.output("draw", &draw)?;
    g.output("next", &next)?;
    Ok(g.finish_component()?.into_parts().0)
}

// Observe model outputs without exporting the worker's private state cells.
fn readout() -> anyhow::Result<Graph> {
    let mut g = graph_builder();
    let h = g.input("h", DataType::Float32, vec![1.into(); 3])?;
    let c = g.input("c", DataType::Float32, vec![1.into(); 3])?;
    let last = g.input("last", DataType::Uint32, vec![4.into()])?;
    let next = g.input("next", DataType::Uint32, vec![4.into()])?;
    let score = g.ops().add(&h, &c)?;
    let tag = g
        .ops()
        .onnx("BitwiseXor", &[(&last).into(), (&next).into()], &[])?;
    g.output("score", &score)?;
    g.output("tag", &tag)?;
    Ok(g.finish()?)
}

fn spec() -> anyhow::Result<WorkflowSpec> {
    let mut w = serde_json::to_value(workflow()?)?;
    let scalar = json!({"dtype":"float32","shape":[1,1,1]});
    let stream = json!({"dtype":"uint32","shape":[6]});
    let draw = json!({"dtype":"uint32","shape":[4]});
    let inputs = &mut w["inputs"];
    inputs["count"]["default"] = json!(1);
    for (name, ty) in [("model", "bool"), ("draws", "int64")] {
        inputs[name] = json!({"contract":{"dtype":ty,"shape":[]},
            "source":{"kind":"application","name":name},"role":{"kind":"opaque"}});
    }
    for (name, contract) in [
        ("hidden", &scalar),
        ("cell", &scalar),
        ("rng", &stream),
        ("pending", &draw),
    ] {
        let init = format!("initial_{name}");
        w["inputs"][&init] = json!({"contract":contract,"role":{"kind":"opaque"},
            "source":{"kind":"application","name":init}});
        w["state"][name] = json!({"contract":contract, "scope":"session","initializer":init,
            "recurrence":{"kind":"invariant"},"management":"runtime","release_boundary":"session"});
    }
    w["components"]["readout"] = json!({"implementation":{"kind":"graph"},
        "ports":{"inputs":{"h":scalar,"c":scalar,"last":draw,"next":draw},
        "outputs":{"score":scalar,"tag":draw}}});
    let steps = w["steps"].as_array_mut().unwrap();
    steps.push(json!({"kind":"invoke","component":"sample","inputs":{"stream":"rng"},"outputs":{"draw":"preview","next":"unused"}}));
    steps.push(json!({"kind":"invoke","component":"readout",
        "inputs":{"h":"hidden","c":"cell","last":"pending","next":"preview"},
        "outputs":{"score":"result","tag":"check"}}));
    for (name, value, contract) in [
        ("score", "result", &scalar),
        ("tag", "check", &draw),
        ("preview_draw", "preview", &draw),
    ] {
        w["outputs"][name] = json!({"contract":contract,"role":"tensor","stage":"pre_adapter"});
        w["steps"]
            .as_array_mut()
            .unwrap()
            .push(json!({"kind":"emit","value":value,"output":name,"mode":"replace"}));
    }
    let vector = w["inputs"]["increment"]["contract"].clone();
    w["components"]["cell_graph"] = json!({"implementation":{"kind":"graph"},
        "ports":{"inputs":{"x":vector,"h":scalar,"c":scalar},"outputs":{"h1":scalar,"c1":scalar}}});
    let step = &mut w["steps"][0];
    step["continue_when"] = json!("model");
    for (cell, next) in [("hidden", "new_h"), ("cell", "new_c")] {
        step["carried"]
            .as_array_mut()
            .unwrap()
            .push(json!({"cell":cell,"next":next}));
    }
    step["steps"]
        .as_array_mut()
        .unwrap()
        .push(json!({"kind":"invoke","component":"cell_graph",
        "inputs":{"x":"increment","h":"hidden","c":"cell"},"outputs":{"h1":"new_h","c1":"new_c"}}));
    w["components"]["sample"] = json!({"implementation":{"kind":"graph"},
        "ports":{"inputs":{"stream":stream},"outputs":{"next":stream,"draw":draw}}});
    w["steps"].as_array_mut().unwrap().insert(
        1,
        json!({
        "kind":"loop","continue_when":"again","max_iterations":"draws",
        "carried":[{"cell":"rng","next":"next_rng"},{"cell":"pending","next":"next_draw"}],
        "steps":[{"kind":"invoke","component":"sample","inputs":{"stream":"rng"},
            "outputs":{"next":"next_rng","draw":"next_draw"}}]}),
    );
    Ok(serde_json::from_value(w)?)
}

// Exhaust remaining headroom without depending on descriptor sizes.
fn hold_headroom(
    scope: &ProcessorAllocationScope,
    budget: u64,
) -> Vec<nxrt_engine::ProcessorExternalAdmission> {
    (0..=budget.ilog2())
        .rev()
        .filter_map(|bit| {
            scope
                .reserve_external(1 << bit, nxrt_engine::ProcessorAllocationRole::Scratch)
                .ok()
        })
        .collect()
}

fn program(owner: &KvOwner) -> anyhow::Result<ManagedWorkflow> {
    bind_program(
        owner,
        &spec()?,
        ProcessorAllocationScope::standalone(8 * 1024 * 1024),
    )
}

fn bind_program(
    owner: &KvOwner,
    workflow: &WorkflowSpec,
    scope: ProcessorAllocationScope,
) -> anyhow::Result<ManagedWorkflow> {
    fn tensor(graph: Graph) -> anyhow::Result<InferenceSession> {
        Ok(InferenceSession::from_graph_with_provider(
            graph,
            Arc::new(nxrt_loader::WeightStore::new()),
            std::path::Path::new("."),
            Arc::new(CpuExecutionProvider::new()?),
            None,
        )?)
    }
    ManagedWorkflow::bind(
        workflow.view(),
        BTreeMap::from([
            ("populate".into(), pair(owner)?),
            ("inspect".into(), reader_session(owner.clone())?),
        ]),
        BTreeMap::from([
            ("sum".into(), tensor(sum_graph()?)?),
            ("cell_graph".into(), tensor(cell()?)?),
            ("sample".into(), tensor(sampler()?)?),
            ("readout".into(), tensor(readout()?)?),
        ]),
        HostTensorAllocator::standalone(),
        scope,
    )
}

fn step_inputs(delta: Option<f32>, draws: i64) -> anyhow::Result<PipelineTensors> {
    use nxrt_model_io::DataType as Dtype;
    let mut args = request(delta.unwrap_or(0.))?.inputs;
    args.insert(
        "model".into(),
        Value::from_raw_bytes(vec![u8::from(delta.is_some())], &[], Dtype::Bool)?,
    );
    args.insert("draws".into(), Value::from_slice_i64(&[draws], &[])?);
    for name in ["initial_hidden", "initial_cell"] {
        args.insert(name.into(), Value::from_slice_f32(&[0.], &[1, 1, 1])?);
    }
    for (name, n) in [("initial_rng", 6), ("initial_pending", 4)] {
        args.insert(
            name.into(),
            Value::from_raw_bytes(vec![0; n * 4], &[n as i64], Dtype::Uint32)?,
        );
    }
    Ok(args)
}

fn history(state: &ManagedWorkflowState, values: &[f32]) -> anyhow::Result<()> {
    for slot in ["left", "right"] {
        for t in state.export_kv(slot)? {
            assert_eq!(
                t.to_vec_f32(),
                values.iter().flat_map(|x| [*x; 2]).collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

// Philox4x32-10, zero key and little-endian block counters 0..=6.
// Pin both the pending draw and the next draw independently of the workflow.
const BLOCKS: [[u32; 4]; 7] = [
    [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8],
    [0xf8e4cca4, 0x5cb200db, 0xb1a574eb, 0x097eff67],
    [0x04faa329, 0x51c732a6, 0x241513ad, 0x459135e4],
    [0xc990ef29, 0x6a4474a6, 0x9ac9134f, 0x6d413e04],
    [0xef3dc354, 0xb193f16e, 0xf12f66bc, 0xeabefd5a],
    [0x734893fb, 0x071a9632, 0xab97539a, 0x5affd9e7],
    [0xb6af4bf8, 0xceb08c33, 0xd462db1c, 0x08d74fa0],
];

fn words(bytes: &[u8]) -> [u32; 4] {
    assert_eq!(bytes.len(), 16);
    std::array::from_fn(|i| u32::from_ne_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

fn check_output(
    out: &nxrt_engine::pipeline::PipelineOutputs,
    deltas: &[f32],
    counter: usize,
) -> anyhow::Result<()> {
    let (mut h, mut c) = (0.0_f32, 0.0_f32);
    for &x in deltas {
        c = 0.5 * c + 0.5 * (0.25 * (x + h)).tanh();
        h = 0.5 * c.tanh();
    }
    let score = out["score"].to_vec_f32()?[0];
    assert!(
        (score - (h + c)).abs() < 2e-5,
        "score {score}, expected {} for {deltas:?}",
        h + c
    );
    let next = words(out["preview_draw"].as_raw_bytes()?);
    assert_eq!(next, BLOCKS[counter]);
    let tag = words(out["tag"].as_raw_bytes()?);
    let pending = std::array::from_fn(|i| tag[i] ^ next[i]);
    assert_eq!(
        pending,
        if counter == 0 {
            [0; 4]
        } else {
            BLOCKS[counter - 1]
        }
    );
    Ok(())
}

#[test]
fn mixed_handoff_moves_only_committed_state_under_the_target_budget() -> anyhow::Result<()> {
    let store = pool(64)?;
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(12.try_into()?, counts.observe(store.clone()));
    let scope = ProcessorAllocationScope::standalone(8 * 1024 * 1024);
    let mut spec = spec()?;
    let mut source = bind_program(&owner, &spec, scope.clone())?;
    let mut state = source.start(&[])?;
    source.run_tensors(&mut state, step_inputs(Some(1.), 2)?)?;
    let mut sibling = source.fork(&state)?;
    let live = store.live_page_counts()?;
    for slot in spec
        .slot_groups
        .get_mut("history")
        .unwrap()
        .binding
        .slots
        .values_mut()
    {
        slot.initializer = nxrt_metadata::SlotInitializer::Required;
    }
    let shared = bind_program(&owner, &spec, scope.clone())?;
    let mut target = bind_program(
        &owner,
        &spec,
        ProcessorAllocationScope::standalone(8 * 1024 * 1024),
    )?;
    let small = bind_program(&owner, &spec, ProcessorAllocationScope::standalone(1))?;
    // Two accumulator elements, H/C, six stream words and a pending block.
    let payload = (2 + 2 + 6 + 4) * 4;
    assert_eq!(target.plan_handoff(&mut state)?.host_copy_bytes(), payload);
    let refused = small.plan_handoff(&mut state)?;
    assert_eq!(refused.host_copy_bytes(), payload);
    let error = refused.install().unwrap_err();
    assert!(format!("{error:#}").contains("Host headroom"), "{error:#}");
    let cell = spec.state.get_mut("hidden").unwrap();
    cell.management = nxrt_metadata::StateManagement::Workflow;
    cell.release_boundary = None;
    let incompatible = bind_program(&owner, &spec, scope)?;
    let err = incompatible.plan_handoff(&mut state).err().unwrap();
    assert!(
        err.to_string().contains("lifecycle") && err.to_string().contains("hidden"),
        "{err:#}"
    );
    assert_eq!(state.turn(), 1);
    assert_eq!(store.live_page_counts()?, live);
    // The producer still has the only write authority after both failures.
    check_output(
        &source.run_tensors(&mut state, step_inputs(Some(2.), 1)?)?,
        &[1., 2.],
        3,
    )?;
    let live = store.live_page_counts()?;
    let kv_io = (counts.calls(), counts.reads());
    let plan = shared.plan_handoff(&mut state)?;
    assert_eq!(plan.host_copy_bytes(), 0);
    plan.install()?;
    assert_eq!(state.turn(), 0);
    assert!(
        source
            .run_tensors(&mut state, step_inputs(Some(3.), 1)?)
            .is_err()
    );
    // Even a round trip at turn zero breaks both sides of the old lineage.
    let mut returning = shared.fork_for_promotion(&state)?;
    let descendant = shared.fork_for_promotion(&returning)?;
    let before_transfer = shared.checkpoint(&returning)?;
    target.plan_handoff(&mut returning)?.install()?;
    shared.plan_handoff(&mut returning)?.install()?;
    assert!(
        shared
            .fork_for_replay(&returning, &before_transfer)
            .is_err()
    );
    drop(before_transfer);
    assert_eq!(returning.turn(), 0);
    assert!(shared.promote(&mut state, &returning).is_err());
    assert!(shared.promote(&mut returning, &descendant).is_err());
    drop((returning, descendant));
    let plan = target.plan_handoff(&mut state)?;
    assert_eq!(plan.host_copy_bytes(), payload);
    plan.install()?;
    assert_eq!(store.live_page_counts()?, live);
    assert_eq!((counts.calls(), counts.reads()), kv_io);
    check_output(
        &source.run_tensors(&mut sibling, step_inputs(Some(4.), 0)?)?,
        &[1., 4.],
        2,
    )?;
    drop((source, shared, sibling));
    // A new worker must read both the pending draw and the next RNG counter.
    check_output(
        &target.run_tensors(&mut state, step_inputs(Some(3.), 0)?)?,
        &[1., 2., 3.],
        3,
    )?;
    history(&state, &[1., 3., 6.])?;
    drop(state);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn replay_restores_the_whole_mixed_turn_and_rejects_stale_attempts() -> anyhow::Result<()> {
    let store = pool(32)?;
    let owner = KvOwner::with_store(12.try_into()?, Arc::new(store.clone()));
    let mut p = program(&owner)?;
    let mut parent = p.start(&[])?;
    p.run_tensors(&mut parent, step_inputs(Some(1.), 1)?)?;
    let checkpoint = p.checkpoint(&parent)?;
    let unrelated = p.fork(&parent)?;
    assert!(p.fork_for_replay(&unrelated, &checkpoint).is_err());
    drop(unrelated);
    p.attempt(&mut parent, NonZeroUsize::MIN, GenerationControl::new())?
        .advance(&mut p, step_inputs(Some(5.), 2)?)?
        .publish(NonZeroUsize::MIN)?;
    let live = store.live_page_counts()?;
    {
        let mut failed = p.fork_for_replay(&parent, &checkpoint)?;
        p.run_tensors(&mut failed, step_inputs(Some(3.), 1)?)?;
        assert!(p.run_tensors(&mut failed, PipelineTensors::new()).is_err());
    }
    assert_eq!(store.live_page_counts()?, live);
    history(&parent, &[1., 6.])?;
    let mut stale = p.fork_for_replay(&parent, &checkpoint)?;
    p.run_tensors(&mut stale, step_inputs(Some(-1.), 1)?)?;
    p.run_tensors(&mut parent, step_inputs(Some(4.), 1)?)?;
    assert!(p.promote(&mut parent, &stale).is_err());
    history(&parent, &[1., 6., 10.])?;
    let mut retry = p.fork_for_replay(&parent, &checkpoint)?;
    check_output(
        &p.run_tensors(&mut retry, step_inputs(Some(2.), 1)?)?,
        &[1., 2.],
        2,
    )?;
    p.promote(&mut parent, &retry)?;
    assert_eq!(parent.turn(), 2);
    check_output(
        &p.run_tensors(&mut parent, step_inputs(Some(3.), 1)?)?,
        &[1., 2., 3.],
        3,
    )?;
    history(&parent, &[1., 3., 6.])?;
    drop((parent, checkpoint, retry, stale));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn promote_complete_mixed_turns_one_edge_at_a_time() -> anyhow::Result<()> {
    let store = pool(64)?;
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(12.try_into()?, counts.observe(store.clone()));
    let budget = 8_u64 * 1024 * 1024;
    let scope = ProcessorAllocationScope::standalone(budget);
    let mut p = bind_program(&owner, &spec()?, scope.clone())?;
    let mut root = p.start(&[])?;
    p.run_tensors(&mut root, step_inputs(Some(1.), 0)?)?;
    let mut child = p.fork_for_promotion(&root)?;
    let mut sibling = p.fork_for_promotion(&root)?;
    let mut leaf = p.fork_for_promotion(&child)?;
    p.attempt(&mut leaf, 2.try_into()?, GenerationControl::new())?
        .advance(&mut p, step_inputs(Some(2.), 1)?)?
        .advance(&mut p, step_inputs(Some(8.), 1)?)?
        .publish(NonZeroUsize::MIN)?;
    let live = store.live_page_counts()?;
    let io = (counts.calls(), counts.reads());
    for wrong in [&mut root, &mut sibling] {
        let error = p.promote(wrong, &leaf).unwrap_err();
        assert!(error.to_string().contains("unrelated"), "{error:#}");
    }
    assert!(p.run_tensors(&mut root, PipelineTensors::new()).is_err());
    p.promote(&mut child, &leaf)?;
    let pressure = hold_headroom(&scope, budget);
    let error = p.promote(&mut root, &child).unwrap_err();
    assert!(format!("{error:#}").contains("Host headroom"), "{error:#}");
    assert_eq!((root.turn(), child.turn()), (1, 2));
    drop(pressure);
    p.promote(&mut root, &child)?;
    assert_eq!(root.turn(), 2);
    for rejected in [&child, &sibling] {
        let error = p.promote(&mut root, rejected).unwrap_err();
        assert!(error.to_string().contains("stale"), "{error:#}");
    }
    assert_eq!(store.live_page_counts()?, live);
    assert_eq!((counts.calls(), counts.reads()), io);
    history(&sibling, &[1.])?;
    history(&leaf, &[1., 3.])?;
    for (state, delta) in [(&mut child, 4.), (&mut root, 3.)] {
        let output = p.run_tensors(state, step_inputs(Some(delta), 1)?)?;
        check_output(&output, &[1., 2., delta], 2)?;
        history(state, &[1., 3., 3. + delta])?;
    }
    drop((root, child, sibling, leaf));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn nested_replay_replaces_only_draws_at_the_same_turn_and_kv_length() -> anyhow::Result<()> {
    let store = pool(32)?;
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(12.try_into()?, counts.observe(store.clone()));
    let mut p = program(&owner)?;
    let mut root = p.start(&[])?;
    p.run_tensors(&mut root, step_inputs(Some(1.), 0)?)?;
    let cut = p.checkpoint(&root)?;
    p.run_tensors(&mut root, step_inputs(None, 1)?)?;
    let mut sibling = p.fork_for_promotion(&root)?;

    // Replace the last decision without changing the number of turns, KV
    // rows or LSTM updates. A cursor comparison cannot detect this change.
    let mut replay = p.fork_for_replay(&root, &cut)?;
    let mut leaf = p.fork_for_promotion(&replay)?;
    p.run_tensors(&mut leaf, step_inputs(None, 2)?)?;
    assert_eq!(root.turn(), leaf.turn());
    let live = store.live_page_counts()?;
    let traffic = || (counts.calls(), counts.reads(), counts.replacements());
    let io = traffic();
    p.promote(&mut replay, &leaf)?;
    p.promote(&mut root, &replay)?;
    assert_eq!(root.turn(), sibling.turn());
    let error = p.promote(&mut root, &sibling).unwrap_err();
    assert!(error.to_string().contains("stale"), "{error:#}");
    assert_eq!(store.live_page_counts()?, live);
    assert_eq!(traffic(), io);
    drop((cut, replay, leaf));

    let mut serial = program(&KvOwner::dense(12.try_into()?))?;
    let mut fresh = serial.start(&[])?;
    serial.run_tensors(&mut fresh, step_inputs(Some(1.), 0)?)?;
    serial.run_tensors(&mut fresh, step_inputs(None, 2)?)?;
    // A zero-draw read exposes the pending block before any draw replaces it.
    for (delta, draws) in [(None, 0), (Some(3.), 1)] {
        let actual = p.run_tensors(&mut root, step_inputs(delta, draws)?)?;
        let expected = serial.run_tensors(&mut fresh, step_inputs(delta, draws)?)?;
        for name in ["score", "tag", "preview_draw", "average"] {
            assert_eq!(
                actual[name].as_raw_bytes()?,
                expected[name].as_raw_bytes()?,
                "{name}"
            );
        }
        assert_eq!(root.turn(), fresh.turn());
    }
    history(&root, &[1., 4.])?;
    history(&sibling, &[1.])?;
    check_output(
        &p.run_tensors(&mut sibling, step_inputs(None, 0)?)?,
        &[1.],
        1,
    )?;
    drop((root, sibling));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

fn surrender_worker(state: ManagedWorkflowState) -> anyhow::Result<WorkflowCheckpoint> {
    state
        .into_checkpoint()
        .map_err(WorkflowMoveError::into_error)
}

#[test]
fn promote_earlier_mixed_checkpoint_and_move_winner_under_pressure() -> anyhow::Result<()> {
    let store = pool(64)?;
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(12.try_into()?, counts.observe(store.clone()));
    let budget = 8_u64 * 1024 * 1024;
    let scope = ProcessorAllocationScope::standalone(budget);
    let mut p = bind_program(&owner, &spec()?, scope.clone())?;
    let mut root = p.start(&[])?;
    p.run_tensors(&mut root, step_inputs(Some(1.), 1)?)?;
    let base = p.checkpoint(&root)?;
    let mut child = p.fork_for_promotion(&root)?;
    let mut leaf = p.fork_for_promotion(&child)?;
    p.run_tensors(&mut leaf, step_inputs(Some(2.), 1)?)?;
    let selected = p.checkpoint(&leaf)?;
    p.run_tensors(&mut leaf, step_inputs(Some(9.), 2)?)?;
    assert_eq!((selected.turn(), leaf.turn()), (2, 3));
    let io = || (counts.calls(), counts.reads());
    let before = io();
    p.promote_checkpoint(&mut child, selected)
        .map_err(WorkflowMoveError::into_error)?;
    let grandchild = p.fork_for_promotion(&child)?;
    let stale = surrender_worker(p.fork_for_promotion(&root)?)?;
    let live = store.live_page_counts()?;
    let pressure = hold_headroom(&scope, budget);
    let error = p.promote(&mut root, &child).unwrap_err();
    assert!(format!("{error:#}").contains("Host headroom"), "{error:#}");
    p.promote_checkpoint(&mut root, surrender_worker(child)?)
        .map_err(WorkflowMoveError::into_error)?;
    assert_eq!(root.turn(), 2);
    assert_eq!(io(), before);
    assert_eq!(store.live_page_counts()?, live);
    drop(pressure);

    // The moved worker must no longer match its former child's turn stamp.
    assert!(p.promote(&mut root, &grandchild).is_err());
    assert!(p.promote_checkpoint(&mut root, stale).is_err());
    assert_eq!(root.turn(), 2);
    history(&leaf, &[1., 3., 12.])?;
    history(&root, &[1., 3.])?;
    check_output(
        &p.run_tensors(&mut root, step_inputs(Some(3.), 1)?)?,
        &[1., 2., 3.],
        3,
    )?;
    history(&root, &[1., 3., 6.])?;
    let replay = p.fork_for_replay(&root, &base)?;
    assert_eq!(replay.turn(), 1);
    drop((leaf, root, base, grandchild, replay));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn checkpoint_forks_outlive_the_writer_without_inheriting_promotion() -> anyhow::Result<()> {
    let pages = pool(32)?;
    let owner = KvOwner::with_store(12.try_into()?, Arc::new(pages.clone()));
    let mut p = program(&owner)?;
    let mut parent = p.start(&[])?;
    p.run_tensors(&mut parent, step_inputs(Some(1.), 1)?)?;
    let mut trial = p.fork_for_promotion(&parent)?;
    p.run_tensors(&mut trial, step_inputs(Some(2.), 1)?)?;
    let saved = surrender_worker(trial)?;
    let live = pages.live_page_counts()?;
    // Identical bindings constructed independently do not prove package identity.
    let other = program(&owner)?;
    let error = other.plan_checkpoint_fork(&saved, u64::MAX).err().unwrap();
    assert!(
        error.to_string().contains("checkpoint-enabled"),
        "{error:#}"
    );
    let plan = p.plan_checkpoint_fork(&saved, 0)?;
    assert_eq!(plan.host_copy_bytes(), 0);
    assert_eq!(plan.migrated_slots().count(), 0);
    let mut left = plan.fork()?;
    let mut right = p.plan_checkpoint_fork(&saved, 0)?.fork()?;
    assert_eq!(pages.live_page_counts()?, live);
    assert!(p.fork_for_replay(&left, &saved).is_err());
    assert!(p.promote(&mut parent, &left).is_err());
    let out = p.run_tensors(&mut left, step_inputs(Some(4.), 1)?)?;
    check_output(&out, &[1., 2., 4.], 3)?;
    history(&right, &[1., 3.])?;
    // Only the original checkpoint retains the right to compete.
    p.promote_checkpoint(&mut parent, saved)
        .map_err(WorkflowMoveError::into_error)?;
    history(&parent, &[1., 3.])?;
    let out = p.run_tensors(&mut right, step_inputs(Some(9.), 2)?)?;
    check_output(&out, &[1., 2., 9.], 4)?;
    history(&left, &[1., 3., 7.])?;
    history(&right, &[1., 3., 12.])?;
    drop((left, right, parent));
    assert_eq!(pages.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn checkpoint_path_publishes_only_the_root_under_pressure() -> anyhow::Result<()> {
    let pages = pool(64)?;
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(12.try_into()?, counts.observe(pages.clone()));
    let budget = 8_u64 * 1024 * 1024;
    let scope = ProcessorAllocationScope::standalone(budget);
    let mut p = bind_program(&owner, &spec()?, scope.clone())?;
    let mut top = p.start(&[])?;
    p.run_tensors(&mut top, step_inputs(Some(1.), 1)?)?;
    let mut root = p.fork_for_promotion(&top)?;
    let old = p.checkpoint(&root)?;
    let mut first = p.fork_for_promotion(&root)?;
    p.run_tensors(&mut first, step_inputs(Some(2.), 1)?)?;
    let mut second = p.fork_for_promotion(&first)?;
    p.run_tensors(&mut second, step_inputs(Some(3.), 1)?)?;
    let mut leaf = p.fork_for_promotion(&second)?;
    p.run_tensors(&mut leaf, step_inputs(Some(4.), 1)?)?;
    let winner = p.checkpoint(&leaf)?;
    p.run_tensors(&mut leaf, step_inputs(Some(9.), 1)?)?;

    let pressure = hold_headroom(&scope, budget);
    let io = || (counts.calls(), counts.reads());
    let before = io();
    let live = pages.live_page_counts()?;
    let error = p.promote(&mut second, &leaf).unwrap_err();
    assert!(format!("{error:#}").contains("Host headroom"), "{error:#}");
    p.promote_checkpoint_path(&mut root, &[&first, &second], winner)
        .map_err(WorkflowMoveError::into_error)?;
    assert_eq!(
        (
            top.turn(),
            root.turn(),
            first.turn(),
            second.turn(),
            leaf.turn()
        ),
        (1, 4, 2, 3, 5)
    );
    assert_eq!(io(), before);
    assert_eq!(pages.live_page_counts()?, live);
    drop(pressure);

    assert!(p.promote(&mut root, &first).is_err());
    assert_eq!(p.fork_for_replay(&root, &old)?.turn(), 1);
    history(&top, &[1.])?;
    history(&first, &[1., 3.])?;
    history(&second, &[1., 3., 6.])?;
    history(&leaf, &[1., 3., 6., 10., 19.])?;
    history(&root, &[1., 3., 6., 10.])?;
    // The destination retains its own edge, and the unmodified intermediate
    // can still select its live child including the suffix we did not choose.
    p.promote(&mut top, &root)?;
    p.promote(&mut second, &leaf)?;
    let out = p.run_tensors(&mut second, step_inputs(Some(6.), 1)?)?;
    check_output(&out, &[1., 2., 3., 4., 9., 6.], 6)?;
    let selected = p.run_tensors(&mut top, step_inputs(Some(5.), 1)?)?;
    check_output(&selected, &[1., 2., 3., 4., 5.], 5)?;
    history(&top, &[1., 3., 6., 10., 15.])?;
    let mut reference = program(&KvOwner::dense(12.try_into()?))?;
    let mut fresh = reference.start(&[])?;
    for delta in [1., 2., 3., 4.] {
        reference.run_tensors(&mut fresh, step_inputs(Some(delta), 1)?)?;
    }
    let out = reference.run_tensors(&mut fresh, step_inputs(Some(5.), 1)?)?;
    for key in ["score", "tag", "preview_draw"] {
        assert_eq!(out[key].as_raw_bytes()?, selected[key].as_raw_bytes()?);
    }
    assert_eq!(fresh.turn(), top.turn());
    history(&fresh, &[1., 3., 6., 10., 15.])?;
    drop((old, top, root, first, second, leaf));
    assert_eq!(pages.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn checkpoint_path_requires_every_original_edge_before_publication() -> anyhow::Result<()> {
    let owner = KvOwner::dense(12.try_into()?);
    let mut p = program(&owner)?;
    let mut root = p.start(&[])?;
    p.run_tensors(&mut root, step_inputs(Some(1.), 1)?)?;
    let mut middle = p.fork_for_promotion(&root)?;
    p.run_tensors(&mut middle, step_inputs(Some(2.), 1)?)?;
    let sibling = p.fork_for_promotion(&root)?;
    let mut leaf = p.fork_for_promotion(&middle)?;
    p.run_tensors(&mut leaf, step_inputs(Some(3.), 1)?)?;
    let mut saved = surrender_worker(leaf)?;
    for (path, edge) in [
        (&[][..], "edge 1"),
        (&[&sibling][..], "edge 2"),
        (&[&middle, &middle][..], "edge 2"),
    ] {
        let refused = p
            .promote_checkpoint_path(&mut root, path, saved)
            .unwrap_err();
        assert!(refused.to_string().contains(edge), "{refused:#}");
        saved = refused.into_parts().0;
    }
    // Replacing an intermediate with the same apparent turn invalidates
    // its outgoing edge. The incoming edge is still current.
    let replacement = p.fork_for_promotion(&middle)?;
    p.promote(&mut middle, &replacement)?;
    let refused = p
        .promote_checkpoint_path(&mut root, &[&middle], saved)
        .unwrap_err();
    assert!(refused.to_string().contains("edge 2"), "{refused:#}");
    let mut independent = refused.into_parts().0.into_independent_state();
    history(&independent, &[1., 3., 6.])?;
    check_output(
        &p.run_tensors(&mut independent, step_inputs(Some(4.), 1)?)?,
        &[1., 2., 3., 4.],
        4,
    )?;

    let mut live = p.fork_for_promotion(&middle)?;
    p.run_tensors(&mut live, step_inputs(Some(5.), 1)?)?;
    p.run_tensors(&mut root, step_inputs(Some(8.), 1)?)?;
    let refused = p
        .promote_checkpoint_path(&mut root, &[&middle], surrender_worker(live)?)
        .unwrap_err();
    assert!(refused.to_string().contains("edge 1"), "{refused:#}");
    history(&root, &[1., 9.])?;
    history(&middle, &[1., 3.])?;
    // The original leaf still has a valid direct edge to its parent.
    p.promote_checkpoint(&mut middle, refused.into_parts().0)
        .map_err(WorkflowMoveError::into_error)?;
    history(&middle, &[1., 3., 8.])?;
    Ok(())
}

#[test]
fn refused_checkpoint_keeps_both_runs_under_host_pressure() -> anyhow::Result<()> {
    let pages = pool(48)?;
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(12.try_into()?, counts.observe(pages.clone()));
    let budget = 8_u64 * 1024 * 1024;
    let scope = ProcessorAllocationScope::standalone(budget);
    let mut p = bind_program(&owner, &spec()?, scope.clone())?;
    for surrender in [false, true] {
        let mut parent = p.start(&[])?;
        p.run_tensors(&mut parent, step_inputs(Some(1.), 1)?)?;
        let mut trial = p.fork_for_promotion(&parent)?;
        p.run_tensors(&mut trial, step_inputs(Some(2.), 1)?)?;
        let prior = p.checkpoint(&trial)?;
        let leaf = p.fork_for_promotion(&trial)?;
        let saved = if surrender {
            surrender_worker(trial)?
        } else {
            p.checkpoint(&trial)?
        };
        // Different draws and KV values at the same turn number.
        p.run_tensors(&mut parent, step_inputs(Some(9.), 2)?)?;
        let pressure = hold_headroom(&scope, budget);
        let error = p.plan_checkpoint_fork(&saved, 0)?.fork().err().unwrap();
        assert!(format!("{error:#}").contains("Host headroom"), "{error:#}");
        let io = || (counts.calls(), counts.reads());
        let before = io();
        let live = pages.live_page_counts()?;
        let refusal = p.promote_checkpoint(&mut parent, saved).unwrap_err();
        assert!(refusal.to_string().contains("stale"), "{refusal:#}");
        let (saved, cause) = refusal.into_parts();
        assert!(cause.to_string().contains("stale"));
        // Retrying cannot refresh the captured parent stamp.
        let (saved, _) = p
            .promote_checkpoint(&mut parent, saved)
            .unwrap_err()
            .into_parts();
        let mut independent = saved.into_independent_state();
        assert_eq!(io(), before);
        assert_eq!(pages.live_page_counts()?, live);
        assert_eq!((parent.turn(), independent.turn()), (2, 2));
        drop(pressure);

        assert!(p.fork_for_replay(&independent, &prior).is_err());
        assert!(p.promote(&mut independent, &leaf).is_err());
        let err = p.promote(&mut parent, &independent).unwrap_err();
        assert!(err.to_string().contains("no parent"), "{err:#}");
        history(&independent, &[1., 3.])?;
        history(&parent, &[1., 10.])?;
        let next = p.run_tensors(&mut independent, step_inputs(Some(4.), 1)?)?;
        check_output(&next, &[1., 2., 4.], 3)?;
        let next = p.run_tensors(&mut parent, step_inputs(Some(6.), 1)?)?;
        check_output(&next, &[1., 9., 6.], 4)?;
        history(&independent, &[1., 3., 7.])?;
        history(&parent, &[1., 10., 16.])?;
    }
    assert_eq!(pages.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn refused_checkpoint_can_still_promote_to_its_exact_parent() -> anyhow::Result<()> {
    let owner = KvOwner::dense(12.try_into()?);
    let mut program = program(&owner)?;
    let mut parent = program.start(&[])?;
    let mut other = program.start(&[])?;
    let mut trial = program.fork_for_promotion(&parent)?;
    program.run_tensors(&mut trial, step_inputs(Some(3.), 1)?)?;
    let selected = surrender_worker(trial)?;
    let (selected, reason) = program
        .promote_checkpoint(&mut other, selected)
        .unwrap_err()
        .into_parts();
    assert!(reason.to_string().contains("unrelated"), "{reason:#}");
    assert_eq!(other.turn(), 0);
    program
        .promote_checkpoint(&mut parent, selected)
        .map_err(WorkflowMoveError::into_error)?;
    history(&parent, &[3.])?;
    let next = program.run_tensors(&mut parent, step_inputs(Some(5.), 1)?)?;
    check_output(&next, &[3., 5.], 2)?;
    Ok(())
}

#[test]
fn checkpoint_promotion_rejects_foreign_and_independent_zero_turns() -> anyhow::Result<()> {
    let owner = KvOwner::dense(12.try_into()?);
    let p = program(&owner)?;
    let mut parent = p.start(&[])?;
    let child = p.fork_for_promotion(&parent)?;
    let sibling = p.fork_for_promotion(&parent)?;
    let foreign = program(&owner)?;
    let unrelated = surrender_worker(p.fork(&child)?)?;
    assert!(p.promote_checkpoint(&mut parent, unrelated).is_err());
    let saved = p.checkpoint(&child)?;
    let (saved, error) = foreign
        .promote_checkpoint(&mut parent, saved)
        .unwrap_err()
        .into_parts();
    assert!(
        error.to_string().contains("foreign workflow state"),
        "{error:#}"
    );
    assert_eq!(saved.turn(), 0);
    let grandchild = p.fork_for_promotion(&child)?;
    p.promote_checkpoint(&mut parent, surrender_worker(child)?)
        .map_err(WorkflowMoveError::into_error)?;
    assert_eq!(parent.turn(), 0);
    for stale in [
        saved,
        surrender_worker(grandchild)?,
        surrender_worker(sibling)?,
    ] {
        let (stale, cause) = p
            .promote_checkpoint(&mut parent, stale)
            .unwrap_err()
            .into_parts();
        assert!(cause.to_string().contains("stale"));
        assert_eq!(stale.turn(), 0);
    }
    Ok(())
}

#[test]
fn promotion_tracks_incarnation_even_at_turn_zero() -> anyhow::Result<()> {
    let owner = KvOwner::dense(12.try_into()?);
    let mut p = program(&owner)?;
    let mut parent = p.start(&[])?;
    let first = p.fork_for_promotion(&parent)?;
    let other = p.fork_for_promotion(&parent)?;
    let plain = p.fork(&first)?;
    let error = p.promote(&mut parent, &plain).unwrap_err();
    assert!(
        error.to_string().contains("fork_for_promotion"),
        "{error:#}"
    );
    let foreign = program(&owner)?;
    assert!(foreign.promote(&mut parent, &first).is_err());
    p.promote(&mut parent, &first)?;
    assert_eq!(parent.turn(), 0);
    assert!(p.promote(&mut parent, &other).is_err());
    let candidate = p.fork_for_promotion(&parent)?;
    p.run_tensors(&mut parent, step_inputs(Some(2.), 1)?)?;
    assert!(p.promote(&mut parent, &candidate).is_err());
    history(&parent, &[2.])?;
    assert_eq!(candidate.turn(), 0);
    Ok(())
}

#[test]
fn mixed_attempt_selects_the_decision_turn() -> anyhow::Result<()> {
    let store = pool(64)?;
    for owner in [
        KvOwner::dense(12.try_into()?),
        KvOwner::with_store(12.try_into()?, Arc::new(store.clone())),
    ] {
        let mut p = program(&owner)?;
        let mut base = p.start(&[])?;
        check_output(
            &p.run_tensors(&mut base, step_inputs(Some(1.), 0)?)?,
            &[1.],
            0,
        )?;
        let proposals = [1., 2., 4., 8.];
        for (accepted, counter) in [2, 3, 4, 5, 5].into_iter().enumerate() {
            let mut state = p.fork(&base)?;
            let control = GenerationControl::new();
            let mut attempt = p.attempt(&mut state, 5.try_into()?, control.clone())?;
            for x in proposals {
                attempt = attempt.advance(&mut p, step_inputs(Some(x), 1)?)?;
            }
            assert_eq!(attempt.issued_turns(), 4);
            let preview = attempt.inspect(NonZeroUsize::MIN, "preview_draw")?;
            assert_eq!(preview.shape, [4]);
            assert_eq!(preview.dtype, DataType::Uint32);
            assert_eq!(words(preview.bytes), BLOCKS[1]);
            // Rejection consumes one failed check and a replacement. Full
            // acceptance draws just the bonus. Neither advances model state.
            let draws = if accepted < 4 { 2 } else { 1 };
            let out = attempt
                .rewind(accepted)?
                .advance(&mut p, step_inputs(None, draws)?)?
                .publish(5.try_into()?)?;
            assert!(!control.cancel());
            assert_eq!(out.len(), accepted + 1);
            assert_eq!(state.turn(), accepted as u64 + 2);
            let mut deltas = vec![1.];
            for i in 0..accepted {
                deltas.push(proposals[i]);
                check_output(&out[i], &deltas, i + 1)?;
            }
            check_output(&out[accepted], &deltas, counter)?;
            let mut totals = vec![1., 2., 4., 8., 16.];
            totals.truncate(accepted + 1);
            history(&state, &totals)?;
            // Resume from the selected H/C, pending draw, accumulator and KV.
            deltas.push(3.);
            totals.push(totals.last().unwrap() + 3.);
            let resumed = p.run_tensors(&mut state, step_inputs(Some(3.), 1)?)?;
            check_output(&resumed, &deltas, counter + 1)?;
            history(&state, &totals)?;
            history(&base, &[1.])?;
        }
        drop(base);
        assert_eq!(store.live_page_counts()?, (0, 0));
    }
    Ok(())
}

#[test]
fn sparse_workflow_keeps_all_outputs_and_only_selected_workers() -> anyhow::Result<()> {
    let store = pool(32)?;
    for (owner, pages) in [
        (KvOwner::dense(12.try_into()?), 0),
        (
            KvOwner::with_store(12.try_into()?, Arc::new(store.clone())),
            4,
        ),
    ] {
        let budget = 8_u64 * 1024 * 1024;
        let scope = ProcessorAllocationScope::standalone(budget);
        let headroom = || {
            hold_headroom(&scope, budget)
                .iter()
                .map(|grant| grant.bytes())
                .sum::<u64>()
        };
        let mut p = bind_program(&owner, &spec()?, scope.clone())?;
        let state = p.start(&[])?;
        let deltas = [1., 2., 4., 8.];
        let baseline = {
            let mut branch = p.fork(&state)?;
            let mut all = p.attempt(&mut branch, 4.try_into()?, GenerationControl::new())?;
            for x in deltas {
                all = all.advance(&mut p, step_inputs(Some(x), 1)?)?;
            }
            assert_eq!(store.live_page_counts()?.0, pages);
            headroom()
        };
        assert_eq!(store.live_page_counts()?, (0, 0));

        let one = NonZeroUsize::MIN;
        let two = 2.try_into()?;
        let four = 4.try_into()?;
        for accept in [2, 4] {
            let mut branch = p.fork(&state)?;
            let attempt = p
                .attempt(&mut branch, four, GenerationControl::new())?
                .advance(&mut p, step_inputs(Some(1.), 1)?)?
                .advance_replacing_tip(&mut p, step_inputs(Some(2.), 1)?)?
                .advance(&mut p, step_inputs(Some(4.), 1)?)?
                .advance_replacing_tip(&mut p, step_inputs(Some(8.), 1)?)?;
            assert_eq!(attempt.issued_turns(), 4);
            assert!(attempt.retained_turns().eq([two, four]));
            // The two-row checkpoint shares the first pages with the
            // four-row tip. Dense replacement keeps both older KV pairs.
            let usage = attempt.slot_retention(nxrt_engine::managed::SlotScope::All)?;
            assert_eq!(usage.live.logical_bytes, 128);
            assert_eq!(usage.combined.logical_bytes, 192);
            assert_eq!(usage.additional_bytes(), if pages == 0 { 64 } else { 0 });
            for (requested, expected) in [0, 0, 2, 2, 4, 4].into_iter().enumerate() {
                assert_eq!(attempt.latest_retained_at_or_before(requested)?, expected);
            }
            assert_eq!(
                words(attempt.inspect(one, "preview_draw")?.bytes),
                BLOCKS[1]
            );
            // The paged store already shares the partial tails. Fewer
            // retained workers free Host capacity at the same page count.
            assert_eq!(store.live_page_counts()?.0, pages);
            let free = headroom();
            assert!(
                free > baseline,
                "Host headroom {free} vs all turns {baseline}"
            );
            let outputs = attempt.publish(accept.try_into()?)?;
            assert_eq!(outputs.len(), accept);
            for (i, out) in outputs.iter().enumerate() {
                check_output(out, &deltas[..=i], i + 1)?;
            }
            history(&branch, &[1., 3., 7., 15.][..accept])?;
            let next = p.run_tensors(&mut branch, step_inputs(Some(3.), 1)?)?;
            let mut expected = deltas[..accept].to_vec();
            expected.push(3.);
            check_output(&next, &expected, accept + 1)?;
        }
        assert_eq!(store.live_page_counts()?, (0, 0));
    }
    Ok(())
}

#[test]
fn retention_budget_preserves_ordered_outputs_at_sparse_turns() -> anyhow::Result<()> {
    use nxrt_engine::managed::SlotScope;
    let store = pool(32)?;
    for paged in [false, true] {
        let owner = if paged {
            KvOwner::with_store(12.try_into()?, Arc::new(store.clone()))
        } else {
            KvOwner::dense(12.try_into()?)
        };
        let mut p = program(&owner)?;
        let mut state = p.start(&[])?;
        let mut attempt = p.attempt(&mut state, 4.try_into()?, GenerationControl::new())?;
        assert_eq!(attempt.earliest_retained_within(SlotScope::All, 0)?, None);
        let inputs = [1., 2., 4., 8.];
        for delta in inputs {
            attempt = attempt.advance(&mut p, step_inputs(Some(delta), 1)?)?;
        }
        let attempt = attempt.retain_turns(|t| t.get() != 2)?;
        let earliest = |scope, bytes| -> anyhow::Result<_> {
            Ok(attempt
                .earliest_retained_within(scope, bytes)?
                .unwrap()
                .get())
        };
        assert!(earliest(SlotScope::Slot("absent"), 0).is_err());
        assert_eq!(earliest(SlotScope::All, 95)?, if paged { 1 } else { 4 });
        assert_eq!(earliest(SlotScope::All, 128)?, 1);
        assert_eq!(
            earliest(SlotScope::Group("history"), 96)?,
            if paged { 1 } else { 3 }
        );
        assert_eq!(
            earliest(SlotScope::Slot("right"), 48)?,
            if paged { 1 } else { 3 }
        );
        let budget = if paged { 0 } else { 96 };
        let first = attempt
            .earliest_retained_within(SlotScope::All, budget)?
            .unwrap();
        let attempt = attempt.retain_turns(|t| t >= first)?;
        assert_eq!(
            attempt.slot_retention(SlotScope::All)?.additional_bytes(),
            budget
        );
        let outputs = attempt.publish(3.try_into()?)?;
        assert_eq!(outputs.len(), 3);
        for (i, output) in outputs.iter().enumerate() {
            check_output(output, &inputs[..=i], i + 1)?;
        }
        history(&state, &[1., 3., 7.])?;
    }
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn pruning_workflow_workers_refunds_headroom_and_preserves_outputs() -> anyhow::Result<()> {
    use nxrt_engine::{ProcessorAllocationRole, managed::SlotScope};

    let store = pool(32)?;
    for paged in [false, true] {
        let owner = if paged {
            KvOwner::with_store(12.try_into()?, Arc::new(store.clone()))
        } else {
            KvOwner::dense(12.try_into()?)
        };
        let budget = 8_u64 * 1024 * 1024;
        let scope = ProcessorAllocationScope::standalone(budget);
        let mut program = bind_program(&owner, &spec()?, scope.clone())?;
        let mut state = program.start(&[])?;
        let mut attempt = program.attempt(&mut state, 5.try_into()?, GenerationControl::new())?;
        for x in [1., 2., 4., 8.] {
            attempt = attempt.advance(&mut program, step_inputs(Some(x), 1)?)?;
        }
        let full = attempt.slot_retention(SlotScope::All)?;
        assert_eq!(full.additional_bytes(), if paged { 0 } else { 192 });
        let held = hold_headroom(&scope, budget);
        let claim = || scope.reserve_external(1, ProcessorAllocationRole::Scratch);
        assert!(claim().is_err());
        let mut seen = Vec::new();
        let attempt = attempt.retain_turns(|turn| {
            seen.push(turn.get());
            turn.get() == 2
        })?;
        assert_eq!(seen, [1, 2, 3]);
        assert!(attempt.retained_turns().map(|t| t.get()).eq([2, 4]));
        assert_eq!(attempt.latest_retained_at_or_before(3)?, 2);
        assert_eq!(
            words(attempt.inspect(3.try_into()?, "preview_draw")?.bytes),
            BLOCKS[3]
        );
        let smaller = attempt.slot_retention(SlotScope::All)?;
        assert_eq!(smaller.live, full.live);
        assert_eq!(smaller.additional_bytes(), if paged { 0 } else { 64 });
        // The paged KV shares all backing. Releasing recurrent workers
        // still makes room for a new grant with no change to the budget.
        drop(claim()?);
        drop(held);
        let attempt = attempt
            .rewind(2)?
            .advance(&mut program, step_inputs(Some(5.), 1)?)?
            .retain_turns(|_| false)?;
        assert_eq!(attempt.latest_retained_at_or_before(2)?, 0);
        assert_eq!(attempt.issued_turns(), 5);
        assert_eq!(attempt.latest_retained_at_or_before(4)?, 0);
        assert!(attempt.retained_turns().eq([5.try_into()?]));
        assert!(attempt.output_turns().iter().map(|t| t.get()).eq([1, 2, 5]));
        assert_eq!(
            words(attempt.inspect(5.try_into()?, "preview_draw")?.bytes),
            BLOCKS[3]
        );
        assert!(attempt.inspect(3.try_into()?, "preview_draw").is_err());
        let outputs = attempt.publish(5.try_into()?)?;
        assert_eq!(outputs.len(), 3);
        for (i, output) in outputs.iter().enumerate() {
            check_output(output, &[1., 2., 5.][..=i], i + 1)?;
        }
        history(&state, &[1., 3., 8.])?;
        let next = program.run_tensors(&mut state, step_inputs(Some(7.), 1)?)?;
        check_output(&next, &[1., 2., 5., 7.], 4)?;
    }
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn sparse_workflow_rejects_missing_cuts_and_replays_from_exact_worker() -> anyhow::Result<()> {
    let store = pool(32)?;
    let owner = KvOwner::with_store(12.try_into()?, Arc::new(store.clone()));
    let mut p = program(&owner)?;
    let mut state = p.start(&[])?;
    let limit = 3.try_into()?;
    let one = NonZeroUsize::MIN;
    let two = 2.try_into()?;
    let empty = p.attempt(&mut state, limit, GenerationControl::new())?;
    assert_eq!(empty.latest_retained_at_or_before(1)?, 0);
    assert_eq!(empty.retained_turns().len(), 0);
    let error = empty.inspect(one, "score").err().unwrap();
    assert!(
        error.to_string().contains("advance the workflow first"),
        "{error:#}"
    );
    let error = empty
        .advance_replacing_tip(&mut p, step_inputs(Some(1.), 1)?)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("start with advance"),
        "{error:#}"
    );
    fn staged<'a>(
        p: &mut ManagedWorkflow,
        state: &'a mut ManagedWorkflowState,
        limit: NonZeroUsize,
        control: GenerationControl,
    ) -> anyhow::Result<nxrt_engine::managed::WorkflowAttempt<'a>> {
        p.attempt(state, limit, control)?
            .advance(p, step_inputs(Some(1.), 1)?)?
            .advance(p, step_inputs(Some(2.), 1)?)?
            .advance_replacing_tip(p, step_inputs(Some(3.), 1)?)
    }
    let error = staged(&mut p, &mut state, limit, GenerationControl::new())?
        .rewind(2)
        .err()
        .unwrap();
    assert!(error.to_string().contains("retained_turns"), "{error:#}");
    assert!(
        staged(&mut p, &mut state, limit, GenerationControl::new())?
            .publish(two)
            .is_err()
    );
    assert!(
        staged(&mut p, &mut state, limit, GenerationControl::new())?
            .advance_replacing_tip(&mut p, step_inputs(None, 1)?)
            .is_err()
    );
    let control = GenerationControl::new();
    let attempt = staged(&mut p, &mut state, limit, control.clone())?;
    assert!(control.cancel());
    assert!(
        attempt
            .retain_turns(|_| panic!("cancelled decision"))
            .is_err()
    );
    assert_eq!(state.turn(), 0);
    assert_eq!(store.live_page_counts()?, (0, 0));
    let control = GenerationControl::new();
    let attempt = staged(&mut p, &mut state, limit, control.clone())?;
    assert!(control.cancel());
    assert!(attempt.latest_retained_at_or_before(2).is_err());
    assert!(
        attempt
            .earliest_retained_within(nxrt_engine::managed::SlotScope::All, 0)
            .is_err()
    );
    assert!(
        attempt
            .slot_retention(nxrt_engine::managed::SlotScope::All)
            .is_err()
    );
    assert!(attempt.publish(limit).is_err());
    assert_eq!(state.turn(), 0);
    assert_eq!(store.live_page_counts()?, (0, 0));

    let attempt = staged(&mut p, &mut state, 4.try_into()?, GenerationControl::new())?;
    assert!(attempt.retained_turns().eq([one, limit]));
    let cut = attempt.latest_retained_at_or_before(2)?;
    assert_eq!(cut, 1);
    let retry = attempt.rewind(cut)?;
    assert_eq!(retry.issued_turns(), 3);
    assert_eq!(retry.output_turns(), &[one]);
    assert!(retry.inspect(two, "score").is_err());
    let retry = retry.advance(&mut p, step_inputs(Some(9.), 1)?)?;
    let four = 4.try_into()?;
    assert_eq!(retry.output_turns(), &[one, four]);
    assert!(retry.retained_turns().eq([one, four]));
    assert_eq!(retry.latest_retained_at_or_before(3)?, 1);
    let out = retry.publish(four)?;
    assert_eq!(out.len(), 2);
    check_output(&out[1], &[1., 9.], 2)?;
    history(&state, &[1., 10.])?;
    Ok(())
}

#[test]
fn cancellation_failure_and_discard_release_private_cuts() -> anyhow::Result<()> {
    let store = pool(64)?;
    let owner = KvOwner::with_store(12.try_into()?, Arc::new(store.clone()));
    let mut p = program(&owner)?;
    let mut state = p.start(&[])?;
    p.run_tensors(&mut state, step_inputs(Some(1.), 0)?)?;
    let live = store.live_page_counts()?;
    let control = GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |at| {
        if at == GenerationBoundary::BeforeSemanticCommit {
            assert!(cancel.cancel());
        }
        Ok(())
    });
    let attempt = p
        .attempt(&mut state, 2.try_into()?, control)?
        .advance(&mut p, step_inputs(Some(1.), 1)?)?
        .advance(&mut p, step_inputs(None, 2)?)?;
    let error = attempt.publish(2.try_into()?).err().unwrap();
    assert!(error.is::<nxrt_engine::GenerationCancelled>(), "{error:#}");
    assert_eq!(store.live_page_counts()?, live);
    fn staged<'a>(
        p: &mut ManagedWorkflow,
        state: &'a mut ManagedWorkflowState,
        limit: usize,
    ) -> anyhow::Result<nxrt_engine::managed::WorkflowAttempt<'a>> {
        p.attempt(state, limit.try_into()?, GenerationControl::new())?
            .advance(p, step_inputs(Some(9.), 1)?)
    }
    drop(staged(&mut p, &mut state, 2)?);
    let mut foreign = program(&owner)?;
    assert!(
        staged(&mut p, &mut state, 2)?
            .advance(&mut foreign, step_inputs(Some(1.), 1)?)
            .is_err()
    );
    assert!(
        staged(&mut p, &mut state, 2)?
            .advance(&mut p, PipelineTensors::new())
            .is_err()
    );
    assert!(
        staged(&mut p, &mut state, 1)?
            .advance(&mut p, step_inputs(Some(1.), 1)?)
            .is_err()
    );
    assert!(
        staged(&mut p, &mut state, 2)?
            .publish(2.try_into()?)
            .is_err()
    );
    assert_eq!(state.turn(), 1);
    history(&state, &[1.])?;
    assert_eq!(store.live_page_counts()?, live);
    let out = p
        .attempt(&mut state, 2.try_into()?, GenerationControl::new())?
        .advance(&mut p, step_inputs(Some(2.), 1)?)?
        .advance(&mut p, step_inputs(Some(8.), 1)?)?
        .publish(NonZeroUsize::MIN)?;
    assert_eq!(out.len(), 1);
    check_output(&out[0], &[1., 2.], 1)?;
    history(&state, &[1., 3.])?;
    let resumed = p.run_tensors(&mut state, step_inputs(Some(3.), 1)?)?;
    check_output(&resumed, &[1., 2., 3.], 2)?;
    history(&state, &[1., 3., 6.])?;
    drop(state);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn checkpoint_restores_tensor_carries_rng_and_both_kv_slots() -> anyhow::Result<()> {
    let mut w = spec()?;
    let bind = |spec: &WorkflowSpec| {
        bind_program(
            &KvOwner::with_store(12.try_into()?, Arc::new(pool(32)?)),
            spec,
            ProcessorAllocationScope::standalone(8 * 1024 * 1024),
        )
    };
    let adapter = |version: &str| {
        serde_json::from_value(
            serde_json::json!({"adapter":"pkg.nxrt.state.slots","version":version}),
        )
    };
    w.slot_groups.get_mut("history").unwrap().checkpoint = Some(adapter("2")?);
    assert!(format!("{:#}", bind(&w).err().unwrap()).contains("pkg.nxrt.state.slots"));
    for group in w.slot_groups.values_mut() {
        group.checkpoint = Some(adapter("1")?);
    }
    // Group consent cannot authorize unrelated runtime-private cells.
    let private = bind(&w)?;
    let cut = private.checkpoint(&private.start(&[])?)?;
    let mut file = Vec::new();
    let error = private
        .write_checkpoint(&cut, [7; 32], &mut file, Default::default())
        .unwrap_err();
    assert!(error.to_string().contains("private"));
    assert!(file.is_empty());
    drop((private, cut));
    for cell in w.state.values_mut() {
        cell.management = nxrt_metadata::StateManagement::Workflow;
        cell.release_boundary = None;
    }
    let mut p = bind(&w)?;
    let mut state = p.start(&[])?;
    p.run_tensors(&mut state, step_inputs(Some(1.), 1)?)?;
    p.write_checkpoint(
        &p.checkpoint(&state)?,
        [7; 32],
        &mut file,
        Default::default(),
    )?;
    drop((state, p));
    let mut p = bind(&w)?;
    let mut state = p.read_checkpoint([7; 32], &mut file.as_slice(), Default::default())?;
    assert_eq!(state.turn(), 1);
    check_output(
        &p.run_tensors(&mut state, step_inputs(Some(2.), 1)?)?,
        &[1., 2.],
        2,
    )?;
    history(&state, &[1., 3.])?;
    Ok(())
}

#[test]
fn resumed_attempt_publishes_only_the_selected_owner_and_rng_cut() -> anyhow::Result<()> {
    // Exercise the complete package identity with two independent workers,
    // two KV stores, LSTM state, a pending draw and a Philox counter.
    let root = tempfile::tempdir()?;
    let mut w = spec()?;
    for cell in w.state.values_mut() {
        cell.management = nxrt_metadata::StateManagement::Workflow;
        cell.release_boundary = None;
    }
    let mut w = serde_json::to_value(w)?;
    w["slot_groups"]["history"]["checkpoint"] =
        json!({"adapter":"pkg.nxrt.state.slots","version":"1"});
    for (id, graph) in [
        ("populate", pair_graph()?),
        ("inspect", reader_graph()?),
        ("sum", sum_graph()?),
        ("cell_graph", cell()?),
        ("sample", sampler()?),
        ("readout", readout()?),
    ] {
        let file = format!("{id}.onnx");
        std::fs::write(
            root.path().join(&file),
            nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?,
        )?;
        w["components"][id]["implementation"] = json!({"kind":"onnx", "artifact":file});
    }
    std::fs::write(
        root.path().join("inference_metadata.json"),
        serde_json::to_vec(&json!({"schema_version":"v2", "pipeline":{"workflow":w}}))?,
    )?;
    let open = |pages: &PagedKvStore, scope: ProcessorAllocationScope| -> anyhow::Result<_> {
        let owner = KvOwner::with_store(12.try_into()?, Arc::new(pages.clone()));
        ManagedWorkflow::open_package(
            root.path(),
            None,
            nxrt_engine::managed::ManagedLoadOptions {
                resources: cpu()?.into(),
                scope,
                allocator: HostTensorAllocator::standalone(),
                owners: ["left", "right"]
                    .map(|id| (id.into(), owner.clone().into()))
                    .into(),
                capacity: 12.try_into()?,
                limits: Default::default(),
                mapping_admission: None,
            },
        )
    };
    let (pa, pb) = (pool(32)?, pool(32)?);
    let capacity = 8_u64 * 1024 * 1024;
    let source_scope = ProcessorAllocationScope::standalone(capacity);
    let mut a = open(&pa, source_scope.clone())?;
    let mut b = open(&pb, ProcessorAllocationScope::standalone(capacity))?;
    let mut parent = a.start(&[])?;
    a.run_tensors(&mut parent, step_inputs(Some(1.), 1)?)?;
    let mut state = a.fork_for_promotion(&parent)?;
    let old = a.checkpoint(&state)?;
    let one = NonZeroUsize::MIN;
    let two = 2.try_into()?;
    let budget = {
        let plan = b.plan_resume(&mut state, u64::MAX)?;
        // Each slot lends rows to an independent pool. Neither needs a
        // provisional KV pair, even though both logical payloads move.
        assert_eq!(
            plan.migrated_slots().collect::<Vec<_>>(),
            [("left", 16), ("right", 16)]
        );
        assert_eq!(plan.kv_staging_bytes(), 0);
        plan.host_copy_bytes()
    };
    assert!(budget > 0);
    // A direct destination fork must never need a temporary source worker.
    let pressure = hold_headroom(&source_scope, capacity);
    let err = a.plan_checkpoint_fork(&old, 0)?.fork().err().unwrap();
    assert!(format!("{err:#}").contains("Host headroom"), "{err:#}");
    let mut detached = b.plan_checkpoint_fork(&old, budget)?.fork()?;
    let output = b.run_tensors(&mut detached, step_inputs(Some(2.), 1)?)?;
    check_output(&output, &[1., 2.], 2)?;
    history(&detached, &[1., 3.])?;
    drop((detached, pressure));
    assert_eq!(pb.live_page_counts()?, (0, 0));
    assert!(
        a.attempt(&mut state, one, GenerationControl::new())?
            .advance_resumed(&mut b, step_inputs(Some(2.), 1)?, budget - 1)
            .is_err()
    );
    assert!(
        a.attempt(&mut state, one, GenerationControl::new())?
            .advance_resumed(&mut b, PipelineTensors::new(), budget)
            .is_err()
    );
    assert_eq!(pb.live_page_counts()?, (0, 0));

    // Cancel after sampling on B. Retrying on A must draw the same block.
    let control = GenerationControl::new();
    let attempt = a
        .attempt(&mut state, one, control.clone())?
        .advance_resumed(&mut b, step_inputs(Some(2.), 1)?, budget)?;
    assert_eq!(
        words(attempt.inspect(one, "preview_draw")?.bytes),
        BLOCKS[2]
    );
    assert!(control.cancel());
    assert!(
        attempt
            .publish(one)
            .err()
            .unwrap()
            .is::<nxrt_engine::GenerationCancelled>()
    );
    assert_eq!(pb.live_page_counts()?, (0, 0));
    assert_eq!(state.turn(), 1);
    history(&state, &[1.])?;
    drop(a.fork_for_replay(&state, &old)?);

    // Rolling a destination worker retains the move even after its first
    // state is gone. Reject the source program before mutating that worker.
    let mut rolling = a.fork_for_promotion(&parent)?;
    let source_pin = a.checkpoint(&rolling)?;
    assert!(
        a.attempt(&mut rolling, two, GenerationControl::new())?
            .advance_resumed(&mut b, step_inputs(Some(2.), 1)?, budget)?
            .advance_replacing_tip(&mut a, step_inputs(Some(3.), 1)?)
            .is_err()
    );
    assert_eq!(pb.live_page_counts()?, (0, 0));
    drop(a.fork_for_replay(&rolling, &source_pin)?);
    let out = a
        .attempt(&mut rolling, two, GenerationControl::new())?
        .advance_resumed(&mut b, step_inputs(Some(2.), 1)?, budget)?
        .advance_replacing_tip(&mut b, step_inputs(Some(3.), 1)?)?
        .publish(two)?;
    assert_eq!(out.len(), 2);
    check_output(&out[0], &[1., 2.], 2)?;
    check_output(&out[1], &[1., 2., 3.], 3)?;
    assert!(a.fork(&rolling).is_err());
    assert!(b.fork_for_replay(&rolling, &source_pin).is_err());
    assert!(a.promote(&mut parent, &rolling).is_err());
    history(&rolling, &[1., 3., 6.])?;
    drop(rolling);
    assert_eq!(pb.live_page_counts()?, (0, 0));

    // Returning to the parent discards the provisional executor too.
    let rewound = a
        .attempt(&mut state, two, GenerationControl::new())?
        .advance_resumed(&mut b, step_inputs(Some(9.), 2)?, budget)?
        .rewind(0)?;
    assert_eq!(pb.live_page_counts()?, (0, 0));
    assert!(rewound.advance(&mut b, step_inputs(Some(1.), 1)?).is_err());

    // Discard the only move in the suffix. Original replay and parent
    // promotion rights must survive the selected local prefix.
    let out = a
        .attempt(&mut state, two, GenerationControl::new())?
        .advance(&mut a, step_inputs(Some(2.), 1)?)?
        .advance_resumed(&mut b, step_inputs(Some(8.), 2)?, 4096)?
        .publish(one)?;
    assert_eq!(out.len(), 1);
    check_output(&out[0], &[1., 2.], 2)?;
    assert_eq!(pb.live_page_counts()?, (0, 0));
    drop(a.fork_for_replay(&state, &old)?);
    a.promote(&mut parent, &state)?;

    // Publish a round trip. Matching the original program does not restore
    // old lineage or promotion rights.
    let mut branch = a.fork_for_promotion(&parent)?;
    let before = a.checkpoint(&branch)?;
    let round_trip = a
        .attempt(&mut branch, two, GenerationControl::new())?
        .advance_resumed(&mut b, step_inputs(Some(3.), 1)?, 4096)?
        .advance_resumed(&mut a, step_inputs(Some(4.), 1)?, 4096)?;
    assert!(pb.live_page_counts()?.0 > 0);
    let round_trip = round_trip.retain_turns(|_| false)?;
    assert_eq!(pb.live_page_counts()?, (0, 0));
    let out = round_trip.publish(two)?;
    assert_eq!(branch.turn(), 4);
    check_output(&out[0], &[1., 2., 3.], 3)?;
    check_output(&out[1], &[1., 2., 3., 4.], 4)?;
    history(&branch, &[1., 3., 6., 10.])?;
    assert!(a.fork_for_replay(&branch, &before).is_err());
    assert!(a.promote(&mut parent, &branch).is_err());
    assert_eq!(pb.live_page_counts()?, (0, 0));

    let control = GenerationControl::new();
    let out = a
        .attempt(&mut parent, two, control.clone())?
        .advance_resumed(&mut b, step_inputs(Some(3.), 1)?, 4096)?
        .advance(&mut b, step_inputs(Some(4.), 1)?)?
        .publish(two)?;
    assert!(!control.cancel());
    assert!(a.fork(&parent).is_err());
    check_output(&out[1], &[1., 2., 3., 4.], 4)?;
    let next = b.run_tensors(&mut parent, step_inputs(Some(5.), 1)?)?;
    check_output(&next, &[1., 2., 3., 4., 5.], 5)?;
    history(&parent, &[1., 3., 6., 10., 15.])?;
    Ok(())
}

#[test]
fn rewind_never_retargets_a_discarded_workflow_decision() -> anyhow::Result<()> {
    let store = pool(24)?;
    let owner = KvOwner::with_store(12.try_into()?, Arc::new(store.clone()));
    let mut p = program(&owner)?;
    let mut state = p.start(&[])?;
    let two = NonZeroUsize::new(2).unwrap();
    let attempt = p
        .attempt(&mut state, 3.try_into()?, GenerationControl::new())?
        .advance(&mut p, step_inputs(Some(1.), 1)?)?
        .advance(&mut p, step_inputs(Some(2.), 1)?)?;
    // The caller made its decision against the original second input.
    assert_eq!(
        words(attempt.inspect(two, "preview_draw")?.bytes),
        BLOCKS[2]
    );
    let corrected = attempt
        .rewind(1)?
        .advance(&mut p, step_inputs(Some(9.), 1)?)?;
    assert!(corrected.inspect(two, "preview_draw").is_err());
    assert!(
        corrected.publish(two).is_err(),
        "discarded ID committed a different turn"
    );
    assert_eq!(state.turn(), 0);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn rewind_to_parent_does_not_refund_workflow_budget() -> anyhow::Result<()> {
    let store = pool(24)?;
    let owner = KvOwner::with_store(12.try_into()?, Arc::new(store.clone()));
    let mut p = program(&owner)?;
    let mut state = p.start(&[])?;
    let restart = p
        .attempt(&mut state, 2.try_into()?, GenerationControl::new())?
        .advance(&mut p, step_inputs(Some(1.), 1)?)?
        .advance_replacing_tip(&mut p, step_inputs(Some(2.), 1)?)?
        .rewind(0)?;
    assert_eq!(store.live_page_counts()?, (0, 0));
    let error = restart
        .advance(&mut p, step_inputs(Some(9.), 1)?)
        .err()
        .expect("rewind refunded two completed forwards");
    assert!(error.to_string().contains("limit of 2"), "{error:#}");
    assert_eq!(state.turn(), 0);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn rewind_keeps_delivery_order_across_multiple_workflow_gaps() -> anyhow::Result<()> {
    let store = pool(32)?;
    let owner = KvOwner::with_store(12.try_into()?, Arc::new(store.clone()));
    let mut p = program(&owner)?;
    let mut state = p.start(&[])?;
    let step = |x| step_inputs(Some(x), 1);
    let attempt = p
        .attempt(&mut state, 7.try_into()?, GenerationControl::new())?
        .advance(&mut p, step(1.)?)?
        .advance(&mut p, step(99.)?)?
        .advance(&mut p, step(98.)?)?
        .rewind(1)?
        .advance(&mut p, step(2.)?)?
        .advance(&mut p, step(97.)?)?
        .rewind(4)?
        .advance_replacing_tip(&mut p, step(3.)?)?
        .advance(&mut p, step(96.)?)?;
    // Turn 4 survives as output only. Turn 6 selects three outputs and
    // a complete worker, despite the gaps before and after turn 4.
    assert_eq!(attempt.issued_turns(), 7);
    assert!(
        attempt
            .output_turns()
            .iter()
            .map(|id| id.get())
            .eq([1, 4, 6, 7])
    );
    assert!(attempt.retained_turns().map(|id| id.get()).eq([1, 6, 7]));
    assert_eq!(attempt.latest_retained_at_or_before(5)?, 1);
    assert_eq!(attempt.latest_retained_at_or_before(6)?, 6);
    assert_eq!(
        words(attempt.inspect(4.try_into()?, "preview_draw")?.bytes),
        BLOCKS[2]
    );
    assert!(attempt.inspect(5.try_into()?, "preview_draw").is_err());
    let selected = attempt.output_turns()[2];
    let outputs = attempt.publish(selected)?;
    assert_eq!(outputs.len(), 3);
    for (i, out) in outputs.iter().enumerate() {
        check_output(out, &[1., 2., 3.][..=i], i + 1)?;
    }
    history(&state, &[1., 3., 6.])?;
    check_output(&p.run_tensors(&mut state, step(4.)?)?, &[1., 2., 3., 4.], 4)?;
    drop(state);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

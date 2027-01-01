use super::*;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{Attribute, TensorData};
use nxrt_mobius::builder::{GraphBuilder, Limits as GraphLimits};
use nxrt_session::{ExecutionProviderOrder, state::KvOwner};
const SOURCE: &str = include_str!("../../../../../../specs/inference/examples/generate.yaml");
const BUDGET: Budget = Budget {
    instructions: 128,
    events: 16,
    bytes: 1024,
};
fn builder() -> GraphBuilder {
    GraphBuilder::new(GraphLimits {
        max_nodes: 24,
        max_inline_bytes: 512,
    })
}
fn decoder_graph() -> Result<nxrt_ir::Graph> {
    let mut g = builder();
    let a = g.kv_state_input("past")?;
    let x = g.input("token", DataType::Int64, vec![])?;
    let mut lookup = |data: Vec<u8>| -> Result<_> {
        let w = g.ops().constant(&TensorData::from_raw(
            DataType::Float32,
            vec![16, 1, 1, 1, 2],
            data,
        ))?;
        Ok(g.ops().onnx("Gather", &[(&w).into(), (&x).into()], &[])?)
    };
    let row = lookup(
        (0..16)
            .flat_map(|i| [i as f32; 2])
            .flat_map(f32::to_le_bytes)
            .collect(),
    )?;
    let zero = lookup(vec![0; 128])?;
    let next = a.append(&mut g.ops(), &row, &row)?;
    let mean = next.attention(&mut g.ops(), &zero, None)?;
    let logits = g.ops().reshape_to(&mean, &[2])?;
    g.kv_state_output("present", &next)?;
    g.output("logits", &logits)?;
    Ok(g.finish()?)
}
fn decoder(owner: KvOwner) -> Result<InvocationSession> {
    Ok(InvocationSession::new(
        decoder_graph()?,
        Arc::new(nxrt_loader::WeightStore::new()),
        ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::new()?)),
        &[("past", owner)],
    )?)
}
fn selector_graph() -> Result<nxrt_ir::Graph> {
    let mut g = builder();
    let x = g.input("logits", DataType::Float32, vec![2.into()])?;
    let total = g.ops().onnx(
        "ReduceSum",
        &[(&x).into()],
        &[("keepdims", Attribute::Int(0))],
    )?;
    let sum = g.ops().cast(&total, DataType::Int64)?;
    let six = g.ops().constant(&TensorData::from_raw(
        DataType::Int64,
        vec![],
        6i64.to_le_bytes().to_vec(),
    ))?;
    let nine = g.ops().constant(&TensorData::from_raw(
        DataType::Int64,
        vec![],
        9i64.to_le_bytes().to_vec(),
    ))?;
    let token = g.ops().sub(&sum, &six)?;
    let more = g
        .ops()
        .onnx("Less", &[(&token).into(), (&nine).into()], &[])?;
    g.output("token", &token)?;
    g.output("more", &more)?;
    Ok(g.finish()?)
}
fn generate(source: &str) -> Result<ProgramRuntime> {
    with_owner(source, KvOwner::dense(16.try_into()?))
}
fn with_owner(source: &str, owner: KvOwner) -> Result<ProgramRuntime> {
    let greedy = InferenceSession::from_graph(selector_graph()?)?;
    let allocator = greedy.host_tensor_allocator()?;
    ProgramRuntime::bind_with_state(
        parse(source, Limits::default())?,
        Names::from([("graphs/greedy.onnx".into(), greedy)]),
        Names::from([("decoder".into(), decoder(owner)?)]),
        Names::new(),
        allocator,
    )
}
fn turn(
    rt: &mut ProgramRuntime,
    start: i64,
    n: i64,
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<i64>> {
    let result = rt.project(
        "generate_ids",
        Names::from([
            ("start".into(), Tensor::from_i64(&[], &[start])?),
            ("limit".into(), Tensor::from_i64(&[], &[n])?),
        ]),
        BUDGET,
        cancel,
    )?;
    Ok(result
        .events
        .iter()
        .map(|(_, t)| t.to_vec_i64()[0])
        .collect())
}
fn history(rt: &ProgramRuntime) -> Result<Vec<f32>> {
    let [key, value] = rt.state("history")?.export()?;
    assert_eq!(key.to_vec_f32(), value.to_vec_f32());
    Ok(key.to_vec_f32().into_iter().step_by(2).collect())
}
#[test]
fn generate_publishes_consumed_history_only() -> Result<()> {
    for strategy in [Strategy::Reference, Strategy::Reuse, Strategy::Specialize] {
        for (n, tokens, past) in [
            (0, vec![], vec![]),
            (1, vec![8], vec![7.]),
            (3, vec![8, 9], vec![7., 8.]),
        ] {
            let mut rt = generate(SOURCE)?;
            rt.set_strategy(strategy);
            assert_eq!(turn(&mut rt, 7, n, &|| false)?, tokens);
            assert_eq!(history(&rt)?, past);
        }
    }
    Ok(())
}
#[test]
fn abort_after_second_candidate_and_retry() -> Result<()> {
    for strategy in [Strategy::Reference, Strategy::Reuse, Strategy::Specialize] {
        let mut rt = generate(SOURCE)?;
        rt.set_strategy(strategy);
        let polls = std::cell::Cell::new(0);
        let error = turn(&mut rt, 7, 3, &|| {
            polls.set(polls.get() + 1);
            polls.get() == 9
        })
        .unwrap_err();
        assert!(format!("{error:#}").contains("cancelled"));
        assert!(history(&rt)?.is_empty());
        assert_eq!(turn(&mut rt, 7, 3, &|| false)?, [8, 9]);
        assert_eq!(turn(&mut rt, 9, 1, &|| false)?, [10]);
        assert_eq!(history(&rt)?, [7., 8., 9.]);
    }
    Ok(())
}

#[test]
fn same_program_accepts_paged_storage_and_checks_the_graph_lineage() -> Result<()> {
    use crate::native_decode::PagedKvStore;
    use nxrt_kv::{KvDType, LayerTensorConfig, PagedKvCache};
    let store = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        2,
        KvDType::F32,
        vec![LayerTensorConfig::with_widths(1, 2, 2)],
        16,
    ))?;
    let mut rt = with_owner(SOURCE, KvOwner::with_store(16.try_into()?, Arc::new(store)))?;
    assert_eq!(turn(&mut rt, 7, 3, &|| false)?, [8, 9]);
    assert_eq!(history(&rt)?, [7., 8.]);
    let bad = generate(&SOURCE.replace("successor: present", "successor: wrong"))
        .err()
        .unwrap();
    assert!(format!("{bad:#}").contains("successor"));
    Ok(())
}

#[test]
fn branch_isolation_and_owner_checked_restore() -> Result<()> {
    let mut rt = generate(SOURCE)?;
    turn(&mut rt, 7, 1, &|| false)?;
    let pin = rt.checkpoint("history")?;
    let mut fork = rt.fork("history")?;
    let request = Names::from([
        ("start".into(), Tensor::from_i64(&[], &[8])?),
        ("limit".into(), Tensor::from_i64(&[], &[1])?),
    ]);
    rt.run_branch(&mut fork, "generate", request, BUDGET, &|| false)?;
    assert_eq!(
        fork.state("history")?.export()?[0].to_vec_f32(),
        [7., 7., 8., 8.]
    );
    assert_eq!(history(&rt)?, [7.]);
    turn(&mut rt, 9, 1, &|| false)?;
    let other = generate(SOURCE)?;
    assert!(rt.restore(&other.checkpoint("history")?).is_err());
    assert_eq!(history(&rt)?, [7., 9.]);
    rt.restore(&pin)?;
    assert_eq!(history(&rt)?, [7.]);
    let no_fork = generate(&SOURCE.replace("fork: true", "fork: false"))?;
    assert!(no_fork.fork("history").is_err());
    Ok(())
}
#[test]
fn policies_preserve_body_changes_and_renaming() -> Result<()> {
    let emit = "            - emit: {output: stream, mode: event, value: chosen}";
    let extra = SOURCE.replace(emit, &format!("{emit}\n{emit}"));
    assert_ne!(SOURCE, extra);
    for strategy in [Strategy::Reference, Strategy::Reuse, Strategy::Specialize] {
        for (source, expected) in [
            (&extra, vec![8, 8, 9, 9]),
            (
                &SOURCE.replace("pkg.nxrt.generate.autoregressive@1", "org.example.unknown@9"),
                vec![8, 9],
            ),
        ] {
            let mut rt = generate(source)?;
            rt.set_strategy(strategy);
            let [Instruction::Loop { body, .. }] =
                rt.package().program("generate")?.body.as_slice()
            else {
                unreachable!()
            };
            assert_eq!(
                specialize::EventLoop::select(body, strategy).is_some(),
                strategy == Strategy::Specialize && expected.len() == 2
            );
            assert_eq!(turn(&mut rt, 7, 3, &|| false)?, expected);
            assert_eq!(history(&rt)?, [7., 8.]);
        }
    }
    Ok(())
}
#[test]
#[ignore = "explicit timing probe, no latency assertion"]
fn measure_steady_state_turns() -> Result<()> {
    let mut rt = generate(SOURCE)?;
    let pin = rt.checkpoint("history")?;
    for strategy in [Strategy::Reference, Strategy::Reuse, Strategy::Specialize] {
        rt.set_strategy(strategy);
        let mut samples = vec![];
        for n in 0..110 {
            rt.restore(&pin)?;
            let start = std::time::Instant::now();
            let result = turn(&mut rt, 7, 3, &|| false)?;
            let elapsed = start.elapsed();
            assert_eq!(result, [8, 9]);
            if n >= 10 {
                samples.push(elapsed);
            }
        }
        samples.sort();
        eprintln!(
            "{strategy:?} CPU two-token turns n={} p50={:?} p95={:?}",
            samples.len(),
            samples[49],
            samples[94]
        );
    }
    Ok(())
}

#[test]
fn offline_generation_matches_in_memory_and_retains_owner_after_drop() -> Result<()> {
    use nxrt_mobius::{assembly::ModelAssembly, component::ComponentArtifact};
    use nxrt_model_io::{ModelFormat, WeightExport, program};
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let mut doc = parse(SOURCE, Limits::default())?.document().clone();
    let selector = selector_graph()?;
    let peer = nxrt_mobius::assembly::program::direct_program(
        "select",
        "greedy",
        "graphs/greedy.onnx",
        &selector,
    )?;
    doc.programs.extend(peer.programs);
    let build = |doc: Document| -> Result<_> {
        Ok(ModelAssembly::new(
            "decoder",
            ComponentArtifact::from_graph(decoder_graph()?),
            weights.clone(),
        )
        .component(
            "greedy",
            ComponentArtifact::from_graph(selector.clone()),
            weights.clone(),
        )?
        .finish_program(doc.check(Limits::default())?)?)
    };
    let mut gated = doc.clone();
    gated
        .interfaces
        .get_mut("generate_ids")
        .unwrap()
        .requirement = Requirement::Required;
    let mut stale = doc.clone();
    let Component::Graph { slots, .. } = stale.components.get_mut("decoder").unwrap() else {
        unreachable!()
    };
    slots.get_mut("history").unwrap().successor = Some("stale".into());
    assert!(build(stale).is_err());
    let product = build(doc)?;
    let temp = tempfile::tempdir()?;
    let archive = temp.path().join("program.nxrtpackage");
    program::write(
        &product,
        &archive,
        ModelFormat::Binary,
        WeightExport::External,
    )?;
    let resources = ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::new()?)).into();
    // The default program needs KV ownership. The independent selector
    // should prepare one shared session even when requested more than once.
    let select = |entries: &[&str]| {
        ProgramRuntime::from_product(
            &product,
            entries,
            &resources,
            &Names::new(),
            Names::new(),
            HostTensorAllocator::standalone(),
        )
    };
    let denied = ProgramRuntime::from_product(
        &build(gated)?,
        &["select"],
        &resources,
        &Names::new(),
        Names::new(),
        HostTensorAllocator::standalone(),
    )
    .err()
    .unwrap();
    assert!(format!("{denied:#}").contains("components.decoder.slots.history"));
    let small = select(&["select", "select"])?;
    assert_eq!(small.sessions.len(), 1);
    assert!(small.state.slots.is_none());
    assert!(small.package().program("generate").is_err());
    let missing = select(&["generate"]).err().unwrap();
    assert!(format!("{missing:#}").contains("components.decoder.slots.history"));
    use crate::application::{ApplicationModel, Argument, TensorEntry};
    let mut app = ApplicationModel::open_tensors(
        &archive,
        Default::default(),
        TensorEntry::Program("select".into()),
    )?;
    let logits = Tensor::from_f32(&[2], &[7., 7.])?;
    assert_eq!(
        app.run([("logits".into(), Argument::Tensor(logits))].into())?["token"].to_vec_i64(),
        [8]
    );
    let prepare = |model: &program::Product| -> Result<_> {
        let owners = Names::from([("history".into(), KvOwner::dense(16.try_into()?).into())]);
        ProgramRuntime::from_product(
            model,
            &["generate"],
            &resources,
            &owners,
            Names::new(),
            HostTensorAllocator::standalone(),
        )
    };
    let mut direct = prepare(&product)?;
    drop(product);
    let mut reopened = prepare(&program::open(
        &archive,
        "decoder",
        Limits::default(),
        &nxrt_loader::OnnxLoadLimits::default(),
    )?)?;
    for (x, n) in [(7, 3), (9, 1)] {
        assert_eq!(
            turn(&mut direct, x, n, &|| false)?,
            turn(&mut reopened, x, n, &|| false)?
        );
        assert_eq!(history(&direct)?, history(&reopened)?);
    }
    assert_eq!(history(&reopened)?, [7., 8., 9.]);
    Ok(())
}
mod linear;

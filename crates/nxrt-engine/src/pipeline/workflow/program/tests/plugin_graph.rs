use super::*;
use crate::native_decode::{WorkflowPlugin, WorkflowPlugins};
use nxrt_ep_api::abi::{NativePluginSpec, PluginPlacement};
use nxrt_mobius::{assembly::ModelAssembly, component::ComponentArtifact};

const PROGRAM: &str = r#"
schema_version: v3
default: rollout
components:
  update: {graph: graphs/update.onnx}
programs:
  rollout:
    inputs:
      seed: {dtype: float32, shape: [16384]}
    outputs:
      result: {dtype: float32, shape: [16384]}
    body:
      - loop:
          limit: 16
          while: true
          carry:
            x: {initial: seed, next: y}
          body:
            - invoke:
                component: update
                inputs: {frame: x}
                outputs: {prediction: y}
      - emit: {output: result, value: x}
"#;

fn graph_source() -> Result<Graph> {
    let mut g = model_graph("Add")?;
    for v in [g.inputs()[0], g.outputs()[0]] {
        g.value_mut(v).set_shape(static_shape([16384]));
    }
    Ok(g)
}
fn matrix_graph() -> Graph {
    // A normalized Walsh-Hadamard matrix is its own inverse. Every pair
    // of updates must recover the input exactly for these dyadic values.
    let mut g = Graph::new();
    g.set_opset_import("", 17);
    let f = DataType::Float32;
    let x = g.create_named_value("frame", f, static_shape([64, 256]));
    let y = g.create_named_value("prediction", f, static_shape([64, 256]));
    let w = g.create_named_value("w", f, static_shape([256, 256]));
    g.add_input(x);
    g.add_output(y);
    let data = (0..65536u32)
        .flat_map(|i| {
            let parity = ((i >> 8) & i).count_ones() % 2;
            ((1.0 - 2.0 * parity as f32) / 16.0).to_le_bytes()
        })
        .collect();
    g.set_initializer(
        w,
        WeightRef::Inline(Arc::new(TensorData::from_raw(f, vec![256, 256], data))),
    );
    g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![y],
    ));
    g
}

fn setup(text: &str) -> Result<nxrt_model_io::program::Product> {
    ModelAssembly::new(
        "update",
        ComponentArtifact::from_graph(if text.contains("[64,256]") {
            matrix_graph()
        } else {
            graph_source()?
        }),
        Arc::new(nxrt_loader::WeightStore::new()),
    )
    .finish_program(parse(text, Limits::default())?)
    .map_err(Into::into)
}
fn input() -> Result<Names<Tensor>> {
    Ok([(
        "seed".into(),
        Tensor::from_f32(&[16384], &vec![0.25; 16384])?,
    )]
    .into())
}

#[test]
fn closed_rollout_preserves_cost_and_carry_edges() -> Result<()> {
    let product = setup(PROGRAM)?;
    let plan = product.metadata().unwrap().program("rollout")?;
    let graph = graph_source()?;
    let sources = [(ComponentIndex(0), &graph)].into();
    let built = super::super::plugin_graph::Builder::lower(plan, &sources).context("no graph")?;
    assert_eq!(built.graph.num_nodes(), 16);
    assert_eq!(built.instructions, 34);
    assert_eq!(built.bytes, 16 * 16384 * 4);
    assert_eq!(built.graph.initializers().len(), 1);
    let mut session = InferenceSession::from_graph(built.graph)?;
    let seed = input()?.remove("seed").unwrap();
    let out = session.run(&[(&built.feeds[0].0, &seed)])?;
    assert_eq!(out[0].to_vec_f32(), vec![16.25; 16384]);
    for change in [
        PROGRAM.replace("limit: 16", "limit: 1"),
        PROGRAM.replace("while: true", "while: false"),
    ] {
        let product = setup(&change)?;
        let plan = product.metadata().unwrap().program("rollout")?;
        assert!(super::super::plugin_graph::Builder::lower(plan, &sources).is_none());
    }
    let large = setup(&PROGRAM.replace("limit: 16", "limit: 5000"))?;
    let plan = large.metadata().unwrap().program("rollout")?;
    assert!(super::super::plugin_graph::Builder::lower(plan, &sources).is_none());
    Ok(())
}

#[test]
#[ignore = "requires NXRT_DRIFT_PLUGIN_PATH and a Metal backend"]
fn drift_v3_whole_program() -> Result<()> {
    for matrix in [false, true] {
        eprintln!("matrix={matrix}");
        measure(matrix)?;
    }
    Ok(())
}

fn measure(matrix: bool) -> Result<()> {
    let seed: Vec<_> = (0..16384).map(|i| ((i % 17) as f32 - 8.) / 16.).collect();
    let input = || -> Result<Names<Tensor>> {
        if matrix {
            Ok([("seed".into(), Tensor::from_f32(&[64, 256], &seed)?)].into())
        } else {
            self::input()
        }
    };
    let expected = if matrix {
        seed.clone()
    } else {
        vec![16.25; 16384]
    };
    use std::time::Instant;
    let path = std::env::var_os("NXRT_DRIFT_PLUGIN_PATH").context("set NXRT_DRIFT_PLUGIN_PATH")?;
    let spec = NativePluginSpec::host(
        path.into(),
        Some("ml_drift:metal".into()),
        "ml_drift",
        "metal",
        Default::default(),
        PluginPlacement::Exclusive,
    )?;
    let routes = WorkflowPlugins {
        default: Some(WorkflowPlugin::new(spec, vec![])?),
        components: Names::new(),
    };
    let config = crate::EngineConfig {
        host_placement: Some(Arc::new(routes)),
        ..Default::default()
    };
    let (options, _resources) =
        crate::managed::ManagedLoadOptions::for_host(&config, std::num::NonZeroUsize::MIN)?;
    let product = setup(&PROGRAM.replace("[16384]", if matrix { "[64,256]" } else { "[16384]" }))?;
    let started = Instant::now();
    let mut rt = StepBindings::default()
        .placed(config.host_placement, &options.scope)
        .prepare(
            &product,
            &["rollout"],
            &options.resources,
            &Names::new(),
            Names::new(),
            options.allocator,
        )?;
    eprintln!("prepare_us={}", started.elapsed().as_micros());
    ensure!(
        rt.prepare_device("rollout")?,
        "Drift declined whole program"
    );
    let budget = Budget {
        bytes: 17 * 16384 * 4 + 9,
        instructions: 34,
        events: 0,
    };
    let mut times = [vec![], vec![]];
    let rounds = if std::env::var_os("NXRT_DRIFT_METAL_TIMING").is_some() {
        1
    } else {
        32
    };
    for round in 0..rounds {
        for j in 0..2 {
            let mode = (round + j) % 2;
            rt.set_strategy([Strategy::Reference, Strategy::Automatic][mode]);
            let args = input()?;
            if rounds == 1 {
                eprintln!("MODE={mode}");
            }
            let start = Instant::now();
            let output = rt.run("rollout", args, budget, &|| false)?;
            let us = start.elapsed().as_secs_f64() * 1e6;
            assert_eq!(output.invocations, [16]);
            assert_eq!(output.values["result"].to_vec_f32(), expected);
            if round >= 2 {
                times[mode].push(us);
                eprintln!("SAMPLE,{round},{mode},{us:.3}");
            }
        }
    }
    rt.set_strategy(Strategy::Automatic);
    assert!(
        rt.run(
            "rollout",
            input()?,
            Budget {
                bytes: budget.bytes - 1,
                ..budget
            },
            &|| false
        )
        .is_err()
    );
    assert!(
        rt.run(
            "rollout",
            input()?,
            Budget {
                instructions: 33,
                ..budget
            },
            &|| false
        )
        .is_err()
    );
    assert!(rt.run("rollout", input()?, budget, &|| true).is_err());
    if rounds > 1 {
        for t in &mut times {
            t.sort_by(f64::total_cmp);
        }
        eprintln!(
            "rollout median us reference={} automatic={}",
            (times[0][14] + times[0][15]) / 2.,
            (times[1][14] + times[1][15]) / 2.
        );
    }
    Ok(())
}

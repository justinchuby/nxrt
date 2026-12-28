//! Actual Native component execution from IR plus original keyed weights.
use super::*;
use nxrt_ir::{Graph, Node, NodeId, WeightRef, static_shape};

fn graph(shape: [usize; 2]) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("", 21);
    let x = graph.create_named_value("x", IrDataType::Float32, static_shape([1, 3]));
    let w = graph.create_named_value("w", IrDataType::Float32, static_shape(shape));
    let y = graph.create_named_value("y", IrDataType::Float32, static_shape([1, 2]));
    graph.add_input(x);
    graph.set_initializer(
        w,
        WeightRef::Unresolved {
            dtype: IrDataType::Float32,
            dims: shape.to_vec(),
        },
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![y],
    ));
    graph.add_output(y);
    graph
}
fn weights(path: &Path) -> anyhow::Result<nxrt_session::KeyedWeightFile> {
    let mut header = br#"{"source":{"dtype":"F32","shape":[3,2],"data_offsets":[0,24]}}"#.to_vec();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut data = (header.len() as u64).to_le_bytes().to_vec();
    data.extend(header);
    data.extend((1..=6).flat_map(|n| (n as f32).to_le_bytes()));
    std::fs::write(path, data)?;
    Ok(nxrt_session::KeyedWeightFile::safetensors(path).rename("source", "w"))
}
fn load(models: &BTreeMap<String, NativeComponentGraph>) -> anyhow::Result<NativeComponentSet> {
    NativeComponentSet::load(
        NativeComponentSources::KeyedGraphs(models, None),
        &NativeDecodeDevice::Cpu,
        nxrt_ep_cpu::CpuMemoryResources::default(),
        None,
        &nxrt_loader::OnnxLoadLimits::default(),
    )
}
#[test]
fn keyed_component_runs_without_onnx_and_recovers_after_bad_source_geometry() -> anyhow::Result<()>
{
    let root = tempfile::tempdir()?;
    let source = weights(&root.path().join("weights.safetensors"))?;
    let wrong = BTreeMap::from([(
        "projection".into(),
        NativeComponentGraph {
            graph: graph([2, 3]),
            weights: vec![source.clone()],
        },
    )]);
    let error = load(&wrong)
        .err()
        .context("wrong keyed source dimensions must be rejected")?;
    assert!(format!("{error:#}").contains("projection"), "{error:#}");
    let models = BTreeMap::from([(
        "projection".into(),
        NativeComponentGraph {
            graph: graph([3, 2]),
            weights: vec![source],
        },
    )]);
    let mut set = load(&models)?;
    let (trace, collector) = nxrt_tracer::TraceContext::in_memory();
    for component in set.components.values_mut() {
        component.session.set_trace_context(trace.clone());
        component.trace = Some(trace.clone());
    }
    for (input, expected) in [([1., 2., 3.], [22., 28.]), ([3., 2., 1.], [14., 20.])] {
        let input = Value::from_f32_slice_as(&input, &[1, 3], DataType::Float32)?;
        let output = set.run_component(
            "projection",
            &[("x", &input)],
            &BTreeMap::new(),
            &BTreeMap::new(),
            None,
            NativeHostInvocationStorage::CompletedReusable,
        )?;
        let output = output
            .into_iter()
            .find(|(name, _)| name == "y")
            .context("actual Native projection omitted y")?
            .1;
        assert_eq!(output.to_vec_f32_lossy()?, expected);
    }
    assert_eq!(set.run_count(), 2);
    let events = collector.events();
    let component_events = events
        .iter()
        .filter(|event| event.name == "native.component")
        .collect::<Vec<_>>();
    assert_eq!(component_events.len(), 2);
    assert_eq!(
        component_events[0].args.as_ref().unwrap()["component_session"],
        component_events[1].args.as_ref().unwrap()["component_session"]
    );
    for name in [
        "native.input_bridge",
        "native.session",
        "native.output_bridge",
        "MatMul",
    ] {
        assert_eq!(
            events.iter().filter(|event| event.name == name).count(),
            2,
            "both actual component invocations must record {name}"
        );
    }
    let mut run_start = 0;
    for (index, component) in events
        .iter()
        .enumerate()
        .filter(|(_, event)| event.name == "native.component")
    {
        assert_eq!(component.args.as_ref().unwrap()["component"], "projection");
        let end = component.ts + component.dur.unwrap();
        let phases = events[run_start..index]
            .iter()
            .filter(|event| {
                matches!(
                    event.name.as_str(),
                    "native.input_bridge" | "native.session" | "native.output_bridge"
                )
            })
            .collect::<Vec<_>>();
        run_start = index + 1;
        assert_eq!(phases.len(), 3);
        assert_eq!(phases[0].name, "native.input_bridge");
        assert_eq!(phases[1].name, "native.session");
        assert_eq!(phases[2].name, "native.output_bridge");
        assert!(phases[0].ts >= component.ts);
        for pair in phases.windows(2) {
            // Trace timestamps/durations are independently rounded to microseconds.
            assert!(pair[0].ts + pair[0].dur.unwrap() <= pair[1].ts + 1);
        }
        assert!(phases[2].ts + phases[2].dur.unwrap() <= end + 1);
    }
    assert!(!root.path().join("model.onnx").exists());
    Ok(())
}

impl NativeComponentSet {
    pub(crate) fn inspect_sessions(
        &self,
        inspect: &mut dyn FnMut(&str, &nxrt_session::InferenceSession),
    ) {
        for (name, component) in &self.components {
            inspect(name, &component.session);
        }
    }
}

#[test]
fn host_placement_is_per_graph_and_reused_only_by_its_sibling() -> anyhow::Result<()> {
    use crate::native_decode::{HostPlacement, HostPlacementRun};
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    #[derive(Debug, Default, Clone)]
    struct Policy {
        owners: Arc<AtomicUsize>,
        commits: Arc<AtomicUsize>,
        prepared: bool,
        dimensions: Vec<(String, usize, usize)>,
    }
    impl HostPlacement for Policy {
        fn for_component(
            &self,
            name: &str,
            _: &crate::ProcessorAllocationScope,
        ) -> anyhow::Result<Option<Arc<dyn HostPlacement>>> {
            assert!(!self.prepared);
            if name == "cpu_only" {
                return Ok(None);
            }
            self.owners.fetch_add(1, SeqCst);
            Ok(Some(Arc::new(Self {
                prepared: true,
                dimensions: match name {
                    "offload" => vec![("x".into(), 0, 3)],
                    "invalid" => vec![("x".into(), 1, 4)],
                    _ => vec![],
                },
                ..self.clone()
            })))
        }
        fn component_dimensions(&self) -> &[(String, usize, usize)] {
            &self.dimensions
        }
        fn attach(
            &self,
            cpu: Arc<dyn nxrt_ep_api::ExecutionProvider>,
        ) -> anyhow::Result<(
            Arc<dyn nxrt_ep_api::ExecutionProvider>,
            Box<dyn HostPlacementRun>,
        )> {
            assert!(self.prepared);
            Ok((cpu, Box::new(self.clone())))
        }
    }
    impl HostPlacementRun for Policy {
        fn commit(&self, g: &Graph, _: &crate::ProcessorAllocationScope) -> anyhow::Result<()> {
            assert!(g.num_nodes() > 0);
            self.commits.fetch_add(1, SeqCst);
            Ok(())
        }
        fn has_prefill_work(&self, _: &Graph, _: std::num::NonZeroUsize) -> anyhow::Result<bool> {
            Ok(false)
        }
        fn worker_policy(&self) -> Arc<dyn HostPlacement> {
            Arc::new(self.clone())
        }
    }
    let root = tempfile::tempdir()?;
    let source = weights(&root.path().join("weights.safetensors"))?;
    let models = ["a", "b"]
        .into_iter()
        .map(|name| {
            (
                name.to_owned(),
                NativeComponentGraph {
                    graph: graph([3, 2]),
                    weights: vec![source.clone()],
                },
            )
        })
        .collect();
    let governor = crate::engine::EngineResourceGovernor::new(
        crate::ResourceLimits {
            host_ram_limit: crate::ResourceLimit::Bytes(16 << 20),
            vram_limit: crate::ResourceLimit::Bytes(1024),
            ..Default::default()
        },
        false,
        nxrt_scheduler::ModelKvConfig::known(1, 1),
        0,
    )?;
    let scope = crate::ProcessorAllocationScope::external_host(
        Arc::new(governor.memory().clone()),
        &governor.process_memory_manager(),
    )?;
    let policy = Policy::default();
    let file = root.path().join("file.onnx.textproto");
    let manager = governor.process_memory_manager();
    let placement: Option<HostBinding<'_>> = Some((&policy, &scope));
    assert!(
        crate::pipeline::file_mapping_admission(&NativeDecodeDevice::Cpu, None, &governor)
            .is_none()
    );
    std::fs::write(root.path().join("bias.bin"), [0u8; 128])?;
    std::fs::write(
        &file,
        r#"
ir_version: 9
opset_import { domain: "" version: 19 }
graph {
 name: "placement"
 node { op_type: "Add" input: "x" input: "bias" output: "y" }
 initializer {
  name: "bias" dims: 3 data_type: 1 data_location: EXTERNAL
  external_data { key: "location" value: "bias.bin" }
  external_data { key: "offset" value: "0" }
  external_data { key: "length" value: "12" }
 }
 input { name: "x" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_value: 3 } } } } }
 output { name: "y" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_value: 3 } } } } }
}
"#,
    )?;
    let invalid = Policy::default();
    let err = NativeComponentSet::load(
        NativeComponentSources::Files {
            models: &BTreeMap::from([("invalid".into(), file.clone())]),
            placement: Some((&invalid, &scope)),
            weights: &Default::default(),
        },
        &NativeDecodeDevice::Cpu,
        governor.managed_cpu_memory_resources(Default::default())?,
        Some(governor.mapping_admission()),
        &Default::default(),
    )
    .err()
    .context("conflicting component extent must fail")?;
    let reason = format!("{err:#}");
    assert!(
        reason.contains("component 'invalid'") && reason.contains("fixed extent 3"),
        "{reason}"
    );
    assert_eq!(invalid.commits.load(SeqCst), 0);
    assert!(manager.snapshot()?.external_capacities.is_empty());
    let files = NativeComponentSet::load(
        NativeComponentSources::Files {
            models: &BTreeMap::from([("offload".into(), file.clone()), ("cpu_only".into(), file)]),
            placement,
            weights: &Default::default(),
        },
        &NativeDecodeDevice::Cpu,
        governor.managed_cpu_memory_resources(Default::default())?,
        crate::pipeline::file_mapping_admission(&NativeDecodeDevice::Cpu, placement, &governor),
        &Default::default(),
    )?;
    let input_axis = |name: &str| {
        let graph = files.components[name].session.graph();
        graph.value(graph.inputs()[0]).shape()[0]
    };
    assert_eq!(input_axis("offload"), nxrt_ir::Dim::Static(3));
    assert!(matches!(input_axis("cpu_only"), nxrt_ir::Dim::Symbolic(_)));
    assert!(files.components["offload"].placement_run.is_some());
    assert!(files.components["cpu_only"].placement_run.is_none());
    assert_eq!(policy.owners.load(SeqCst), 1);
    assert_eq!(policy.commits.load(SeqCst), 1);
    let capacities = manager.snapshot()?.external_capacities;
    assert_eq!(capacities.len(), 1);
    assert_eq!(capacities[0].bytes, 128);
    drop(files);
    assert!(manager.snapshot()?.external_capacities.is_empty());
    let policy = Policy::default();
    let load = |scope: &crate::ProcessorAllocationScope| {
        NativeComponentSet::load(
            NativeComponentSources::KeyedGraphs(&models, Some((&policy, scope))),
            &NativeDecodeDevice::Cpu,
            governor.managed_cpu_memory_resources(Default::default())?,
            Some(governor.mapping_admission()),
            &Default::default(),
        )
    };
    let err = load(&crate::ProcessorAllocationScope::standalone(4096))
        .err()
        .context("unfunded scope must reject placement")?;
    assert!(format!("{err:#}").contains("owning Host/process manager"));
    policy.owners.store(0, SeqCst);
    let mut set = load(&scope)?;
    set.bind_semantic_payload_scope(scope)?;
    assert_eq!(policy.commits.load(SeqCst), 2);
    let sources = set.invocation_sources()?;
    let program = sources.subset(&["b".to_string()].into_iter().collect());
    assert!(Arc::ptr_eq(&sources.graphs["b"], &program.graphs["b"]));
    assert!(!program.contains("a"));
    drop(sources);
    drop(set);
    let sibling = program.build()?;
    assert_eq!(policy.owners.load(SeqCst), 2);
    assert_eq!(policy.commits.load(SeqCst), 3);
    assert_eq!(sibling.components.len(), 1);
    Ok(())
}

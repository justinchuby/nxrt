//! Exercise the complete host-directed path with a clean receiving process.
use super::*;
use nxrt_ir::{DataType, DeviceType, Node, NodeId, static_shape};
use nxrt_session::{
    ExecutionProviderOrder, HostTensorAllocator, PluginExecutionProvider, SessionResources,
    SharedWeightGroup, Tensor,
    plugin_interop::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
    },
    state::{GraphStateBinding, StateExtent, TensorSlot, TensorStateSpec},
};
use onnx_model_package::{
    PreparedArtifact, PreparedExport, SelectionRequest,
    archive::{PackageArchive, PackageWriter},
};
use sha2::{Digest, Sha256};

fn source(path: &Path) -> Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, v, v1, x1] = ["x", "v", "v1", "x1"]
        .map(|n| graph.create_named_value(n, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![x, v]);
    graph.set_outputs(vec![v1, x1]);
    for (a, b, y) in [(v, x, v1), (x, v1, x1)] {
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(a), Some(b)], vec![y]));
    }
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?;
    let manifest = br#"{"schema_version":"1.0","components":{"model":{"component_name":"model","variants":{"portable":{"variant_directory":"v","executor_info":{"nxrt":{"model_file":"graph.onnx"}}}}}}}"#;
    PackageWriter::new(File::create_new(path)?)
        .add_file("manifest.json", manifest.len() as u64, &manifest[..])?
        .add_file("v/graph.onnx", bytes.len() as u64, bytes.as_slice())?
        .finish()?;
    Ok(())
}

fn profile() -> PreparedProfile {
    PreparedProfile {
        semantics: "pair-v1".into(),
        provider_abi: "fixture-v1".into(),
        compiler_abi: "fixture-compiler-v1".into(),
        runtime_abi: "tensor-v1".into(),
        device: "fixture-gpu-7".into(),
        precision: "fp32".into(),
        shape: "two-scalars".into(),
        capacity: "fixed".into(),
        options: "embedded-v1".into(),
    }
}

enum Preparation {
    Cold,
    Restore(String),
    Rebuild(String),
    RestoreUpdated { original: String, current: String },
}

fn run(path: &Path, step: Preparation) -> Result<Option<(PreparedTarget, Vec<u8>)>> {
    let (graph, weights, artifacts) = nxrt_model_io::open_package_graph_with_artifacts(
        path,
        None,
        &SelectionRequest::named("portable"),
        &Default::default(),
        None,
    )?;
    let restore = matches!(
        step,
        Preparation::Restore(_) | Preparation::RestoreUpdated { .. }
    );
    let rebuild = matches!(step, Preparation::Rebuild(_));
    let retry = matches!(step, Preparation::RestoreUpdated { .. });
    let updated = PreparedProfile {
        compiler_abi: "fixture-compiler-v2".into(),
        ..profile()
    };
    let (registration, expected, next) = match step {
        Preparation::Cold => ("emit-pair", None, None),
        Preparation::Restore(digest) => ("validate-whole-pair", Some(digest), None),
        Preparation::Rebuild(digest) => ("validate-rebuild-pair", Some(digest), None),
        Preparation::RestoreUpdated { original, current } => {
            ("validate-whole-pair-v2", Some(original), Some(current))
        }
    };
    let (_directory, library) = crate::native_decode::resident::fixture_library()?;
    // SAFETY: the locally built fixture implements these two static FP32
    // additions, ordered copies and completion through its own stream.
    let plugin = unsafe {
        StrictDevicePluginSpec::new(
            library,
            Some(registration.into()),
            "fixture",
            DeviceType::Custom(42),
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Static,
        )?
    };
    let provider = Arc::new(PluginExecutionProvider::new(
        plugin,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    let group = SharedWeightGroup::new("pair");
    let live = nxrt_session::compute_stage_fingerprint(&graph, &weights)?;
    // Both receivers request the same profiles in the same order. The
    // second member must stay unopened if the first one is supported.
    let stages = [(profile(), expected), (updated.clone(), next)]
        .into_iter()
        .map(|(selected, digest)| {
            let live = live.clone();
            StagePreparation::embedded(selected.clone(), 65536, move |target, bytes| {
                assert_eq!(target.profile, selected);
                assert_eq!(target.graph, live.graph);
                assert_eq!(target.weights, live.weights);
                assert_eq!(
                    hex::encode(Sha256::digest(bytes)),
                    *digest.as_ref().expect("unexpected member delivery")
                );
                // The plugin refuses CreateEp until it validates the exact
                // claim contained in the authenticated wrapper.
                Ok(EpContextApproval::Native)
            })
        })
        .collect();
    let resolve = StagePreparation::ordered_candidates(stages, artifacts)?;
    let (tx, rx) = std::sync::mpsc::channel();
    let (decline, declined) = std::sync::mpsc::channel();
    let session = SessionResources::from(ExecutionProviderOrder::new(provider.clone()))
        .weight_sharing_group(&group)
        .ep_context_candidates(resolve)
        .replan_incompatible_ep_context(move |claim| {
            assert!(rebuild || retry);
            assert_eq!(claim, " gpu:7 ");
            decline.send(()).unwrap();
            Ok(())
        })
        .capture_ep_context(move |id, artifact| {
            assert!(!restore);
            let target = PreparedTarget {
                graph: id.graph,
                weights: id.weights,
                profile: if rebuild { updated.clone() } else { profile() },
            };
            tx.send((target, artifact.wrapper)).unwrap();
            Ok(())
        })
        .builder()
        .model_graph(graph, weights)
        .build()?;
    assert_eq!(declined.try_iter().count(), usize::from(rebuild || retry));
    let spec = TensorStateSpec::new(
        &group,
        ["x", "v"]
            .map(|name| TensorSlot {
                name: name.into(),
                dtype: DataType::Float32,
                shape: vec![StateExtent::Fixed(1)],
            })
            .into(),
    )?;
    let program = session.resident_program()?.require_owner(&provider)?;
    assert_eq!(program.source().num_nodes(), if restore { 1 } else { 2 });
    let plan = program.prepare_feedback(
        &spec,
        &[
            GraphStateBinding {
                slot: "v",
                input: "v",
                output: "v1",
            },
            GraphStateBinding {
                slot: "x",
                input: "x",
                output: "x1",
            },
        ],
    )?;
    let x = if rebuild {
        3.
    } else if restore {
        5.
    } else {
        1.
    };
    let seed = spec.initial(vec![
        ("x", Tensor::from_f32(&[1], &[x])?),
        ("v", Tensor::from_f32(&[1], &[2.])?),
    ])?;
    let head = plan.start(&seed)?;
    let mut loans = vec![plan.stream().allocate(4)?, plan.stream().allocate(4)?];
    let ready = plan.warmup(head.reserve(&head.version()?)?, &[], &mut loans, 65536)?;
    assert_eq!(head.version()?.epoch(), 0);
    ready.publish()?;
    let pin = head.pin()?;
    assert_eq!(pin.version().epoch(), 1);
    let host = pin.get().download(&HostTensorAllocator::standalone())?;
    assert_eq!(host.get("v").unwrap().to_vec_f32(), [x + 2.]);
    assert_eq!(host.get("x").unwrap().to_vec_f32(), [x + x + 2.]);
    let captured = rx.try_recv().ok();
    assert_eq!(captured.is_some(), !restore);
    assert!(rx.try_recv().is_err());
    Ok(captured)
}

fn repack(
    original: &Path,
    packaged: &Path,
    (target, wrapper): (PreparedTarget, Vec<u8>),
) -> Result<String> {
    let digest = hex::encode(Sha256::digest(&wrapper));
    PackageArchive::open(File::open(original)?, Default::default())?.repack_with_prepared(
        File::create_new(packaged)?,
        [PreparedExport {
            component: "model",
            variant: "portable",
            artifact: &PreparedArtifact {
                target,
                file: format!("prepared/{digest}.onnx"),
            },
            length: wrapper.len() as u64,
            source: wrapper.as_slice(),
        }],
    )?;
    Ok(digest)
}

#[test]
fn captured_device_stage_reloads_from_one_archive_in_a_fresh_process() -> Result<()> {
    const INPUT: &str = "NXRT_TEST_PAIR_ARCHIVE";
    const DIGEST: &str = "NXRT_TEST_PAIR_WRAPPER_DIGEST";
    if let Some(path) = std::env::var_os(INPUT) {
        let path = Path::new(&path);
        let digest = std::env::var(DIGEST)?;
        run(path, Preparation::Restore(digest.clone()))?;

        // The new compiler can inspect the old profile but rejects its
        // exact hardware claim. The same source must remain executable.
        let replacement = run(path, Preparation::Rebuild(digest.clone()))?.unwrap();
        let temp = tempfile::tempdir()?;
        let both = temp.path().join("both.nxrtpackage");
        let new_digest = repack(path, &both, replacement)?;
        assert_ne!(digest, new_digest);
        run(
            &both,
            Preparation::RestoreUpdated {
                original: digest.clone(),
                current: new_digest,
            },
        )?;
        run(&both, Preparation::Restore(digest))?;
        println!("received both compiler profiles and verified independent state");
        return Ok(());
    }

    let temp = tempfile::tempdir()?;
    let original = temp.path().join("source.nxrtpackage");
    source(&original)?;
    let packaged = temp.path().join("warmed.nxrtpackage");
    let digest = repack(
        &original,
        &packaged,
        run(&original, Preparation::Cold)?.unwrap(),
    )?;
    fs::remove_file(original)?;
    let child = std::process::Command::new(std::env::current_exe()?)
        .args(["--exact", "packaged_context::tests::captured_device_stage_reloads_from_one_archive_in_a_fresh_process"])
        .env(INPUT, &packaged).env(DIGEST, &digest).output()?;
    assert!(
        child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed"),
        "{}\n{}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );
    // Publish only the locally verified synthetic package. The receiver
    // builds its own plugin and authenticates the wrapper independently.
    if let Some(directory) = std::env::var_os("NXRT_TEST_PAIR_EXPORT") {
        let root = Path::new(&directory);
        fs::create_dir(root)?;
        fs::copy(packaged, root.join("warmed.nxrtpackage"))?;
        fs::write(root.join("wrapper.sha256"), digest)?;
    }
    Ok(())
}

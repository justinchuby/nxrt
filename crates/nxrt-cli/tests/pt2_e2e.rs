use std::io::Write;
use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

fn write_stateful_archive(path: &Path) {
    let arg = |name| json!({"as_tensor": {"name": name}});
    let tensor = json!({
        "dtype": 7,
        "sizes": [{"as_int": 1}],
        "device": {"type": "cpu"},
        "strides": [{"as_int": 1}],
        "layout": 7
    });
    let model = json!({
        "schema_version": {"major": 8, "minor": 20},
        "graph_module": {
            "graph": {
                "inputs": [arg("b_acc"), arg("x")],
                "outputs": [arg("new_acc"), arg("y")],
                "nodes": [
                    {
                        "name": "add_acc",
                        "target": "torch.ops.aten.add.Tensor",
                        "inputs": [
                            {"name": "self", "arg": arg("b_acc"), "kind": 1},
                            {"name": "other", "arg": arg("x"), "kind": 1}
                        ],
                        "outputs": [arg("new_acc")]
                    },
                    {
                        "name": "scale",
                        "target": "torch.ops.aten.mul.Scalar",
                        "inputs": [
                            {"name": "self", "arg": arg("new_acc"), "kind": 1},
                            {"name": "other", "arg": {"as_float": 2.0}, "kind": 1}
                        ],
                        "outputs": [arg("y")]
                    }
                ],
                "tensor_values": {"b_acc": tensor, "x": tensor, "new_acc": tensor, "y": tensor}
            },
            "signature": {
                "input_specs": [
                    {"buffer": {"arg": {"name": "b_acc"}, "buffer_name": "acc", "persistent": true}},
                    {"user_input": {"arg": arg("x")}}
                ],
                "output_specs": [
                    {"buffer_mutation": {"arg": {"name": "new_acc"}, "buffer_name": "acc"}},
                    {"user_output": {"arg": arg("y")}}
                ]
            }
        }
    });
    let weights = json!({
        "config": {"acc": {"path_name": "weight_0", "tensor_meta": tensor}}
    });
    let mut archive = ZipWriter::new(std::fs::File::create(path).unwrap());
    for (name, bytes) in [
        ("archive_format", b"pt2".to_vec()),
        ("archive_version", b"0".to_vec()),
        ("byteorder", b"little".to_vec()),
        (
            "models/accumulator.json",
            serde_json::to_vec(&model).unwrap(),
        ),
        (
            "data/weights/accumulator_weights_config.json",
            serde_json::to_vec(&weights).unwrap(),
        ),
        ("data/weights/weight_0", 5.0_f32.to_le_bytes().to_vec()),
        (
            "data/constants/accumulator_constants_config.json",
            br#"{"config":{}}"#.to_vec(),
        ),
    ] {
        archive
            .start_file(name, SimpleFileOptions::default())
            .unwrap();
        archive.write_all(&bytes).unwrap();
    }
    archive.finish().unwrap();
}

fn run_cli(dir: &Path, args: &[&str]) -> String {
    let output =
        Command::new(std::path::absolute(env!("CARGO_BIN_EXE_onnx-torch-importer")).unwrap())
            .current_dir(dir)
            .args(args)
            .output()
            .unwrap();
    assert!(
        output.status.success(),
        "{args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn inspect_convert_and_run_a_stateful_archive() {
    let dir = tempfile::tempdir().unwrap();
    write_stateful_archive(&dir.path().join("model.pt2"));

    let inspected = run_cli(
        dir.path(),
        &[
            "inspect",
            "model.pt2",
            "--model",
            "accumulator",
            "--metadata",
        ],
    );
    assert!(inspected.starts_with("Archive: model.pt2\n"));
    assert!(inspected.contains("Model 'accumulator':\n"));
    assert!(
        inspected.contains("state_in_acc -> state_out_acc [Float32 [1], overridable_init=true]")
    );
    let (_, printed_metadata) = inspected.split_once("\nInferenceMetadata JSON:\n").unwrap();

    let converted = run_cli(
        dir.path(),
        &[
            "convert",
            "model.pt2",
            "--no-optimize",
            "-o",
            "accumulator.onnx",
            "--metadata-out",
            "inference_metadata.json",
        ],
    );
    assert_eq!(
        converted,
        "Wrote ONNX model to accumulator.onnx\nWrote InferenceMetadata to inference_metadata.json\n"
    );
    assert!(
        dir.path()
            .join("accumulator.onnx")
            .metadata()
            .unwrap()
            .len()
            > 0
    );
    let written_metadata = std::fs::read(dir.path().join("inference_metadata.json")).unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&written_metadata).unwrap(),
        serde_json::from_str::<Value>(printed_metadata).unwrap()
    );

    let ran = run_cli(
        dir.path(),
        &["run", "model.pt2", "--steps", "2", "--fill", "2"],
    );
    assert_eq!(
        ran,
        "Step 0:\n  output 'output_1_y' (Float32, shape=[1]): [14.0]\n  state 'state_out_acc' (Float32, shape=[1]): [7.0]\n\
         Step 1:\n  output 'output_1_y' (Float32, shape=[1]): [18.0]\n  state 'state_out_acc' (Float32, shape=[1]): [9.0]\n"
    );
}

#[test]
fn run_rejects_malformed_dimension_overrides() {
    let output = Command::new(env!("CARGO_BIN_EXE_onnx-torch-importer"))
        .args(["run", "unused.pt2", "--dim", "s0"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("invalid --dim 's0'; expected NAME=VALUE (e.g. s0=4)")
    );
}

#[test]
fn unified_import_writes_readable_files_and_packages() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write_stateful_archive(&root.join("model.pt2"));
    let import = |args: &[&str]| {
        Command::new(std::path::absolute(env!("CARGO_BIN_EXE_nxrt")).unwrap())
            .current_dir(root)
            .args(["import", "model.pt2"])
            .args(args)
            .output()
            .unwrap()
    };
    for (format, suffix) in [
        ("binary", "onnx"),
        ("textproto", "onnx.textproto"),
        ("json", "onnx.json"),
    ] {
        let file = format!("decoder.{suffix}");
        let result = import(&["-o", &file, "--metadata-out", "sidecar.json"]);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let mut args = vec!["--package-dir", format];
        if format != "binary" {
            args.extend(["--model-format", format]);
        }
        let result = import(&args);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let package = root.join(format);
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(package.join("manifest.json")).unwrap()).unwrap();
        let executor =
            &manifest["components"]["model"]["variants"]["portable"]["executor_info"]["nxrt"];
        let name = format!("graph-0.{suffix}");
        assert_eq!(executor["model_file"], name);
        assert_eq!(executor["inference_metadata"], "inference_metadata.json");
        let archive = format!("archive-{suffix}.nxrtpackage");
        let result = import(&["--package", &archive, "--model-format", format]);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let packed = format!("packed-{suffix}.nxrtpackage");
        let output = Command::new(std::path::absolute(env!("CARGO_BIN_EXE_nxrt")).unwrap())
            .current_dir(root)
            .args(["pack", format, "--output", &packed])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        for source in [
            &package,
            &root.join(&archive),
            &root.join(&file),
            &root.join(&packed),
        ] {
            let product = nxrt_model_io::program::open(
                source,
                "accumulator",
                Default::default(),
                &Default::default(),
            )
            .unwrap();
            let doc = product.metadata().unwrap().declaration().document();
            assert_eq!(doc.default.as_deref(), Some("initial"));
            assert!(doc.programs["advance"].inputs.contains_key("state_in_acc"));
            use nxrt_engine::pipeline::program::{Budget, ProgramRuntime};
            let graph = product.single().unwrap();
            let session = nxrt_session::InferenceSession::builder()
                .model_graph(graph.component().graph().clone(), graph.weights().clone())
                .build()
                .unwrap();
            let nxrt_metadata::program::Component::Graph { graph, .. } =
                &doc.components["accumulator"]
            else {
                panic!("missing accumulator")
            };
            let mut runtime = ProgramRuntime::bind(
                product.metadata().unwrap().declaration().clone(),
                [(graph.clone(), session)].into(),
                nxrt_session::HostTensorAllocator::standalone(),
            )
            .unwrap();
            let mut sequence = runtime.tensor_feedback("feedback").unwrap();
            let budget = Budget {
                instructions: 8,
                events: 0,
                bytes: 128,
            };
            for (y, history) in [(14., 7.), (18., 9.)] {
                let x = nxrt_session::Tensor::from_f32(&[1], &[2.]).unwrap();
                let result = sequence
                    .run([("x".into(), x)].into(), budget, &|| false)
                    .unwrap();
                assert_eq!(result.values["output_1_y"].to_vec_f32(), [y]);
                assert_eq!(result.values["state_out_acc"].to_vec_f32(), [history]);
            }
        }
        let variant = package.join("portable");
        for (graph, sidecar) in [
            (root.join(&file), root.join("sidecar.json")),
            (variant.join(&name), variant.join("inference_metadata.json")),
        ] {
            let mut session = nxrt_session::InferenceSession::load(&graph).unwrap();
            let json = std::fs::read_to_string(sidecar).unwrap();
            assert!(json.contains(graph.file_name().unwrap().to_str().unwrap()));
            assert_eq!(
                session
                    .model_metadata()
                    .metadata_props
                    .iter()
                    .any(|(k, v)| k == "nxrt.inference_metadata" && v == &json),
                graph == root.join(&file)
            );
            let x = nxrt_session::Tensor::from_f32(&[1], &[2.0]).unwrap();
            let outputs = session.run(&[("x", &x)]).unwrap();
            assert_eq!(outputs[0].to_vec_f32(), [14.0]);
        }
        assert!(!import(&args).status.success());
    }
    for args in [
        &["-o", "config.json"][..],
        &["-o", "x.onnx", "--model-format", "json"],
        &["--package-dir", "bad", "--model-format", "bad"],
        &["-o", "x.onnx", "--package-dir", "bad"],
        &["--exclude-weights", "--package-dir", "bad"],
    ] {
        assert!(!import(args).status.success(), "{args:?}");
    }
    assert!(!root.join("config.json").exists());
    assert!(!root.join("bad").exists());
}

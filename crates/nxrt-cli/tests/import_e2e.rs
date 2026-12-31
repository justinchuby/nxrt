//! Unified CLI import is available without the optional standalone PT2 binary.
use serde_json::json;
use std::{fs, path::Path, process::Command};

fn checkpoint(dir: &Path) {
    let config = json!({
        "model_type":"llama", "architectures":["LlamaForCausalLM"],
        "hidden_size":8, "intermediate_size":16, "num_hidden_layers":1,
        "num_attention_heads":2,"num_key_value_heads":1,"max_position_embeddings":16,
        "vocab_size":7,"rms_norm_eps":1e-5,"hidden_act":"silu","rope_theta":10000.,
        "tie_word_embeddings":false,"torch_dtype":"float32","eos_token_id":2
    });
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
    fs::write(dir.join("tokenizer.json"),json!({"version":"1.0","pre_tokenizer":{"type":"Whitespace"},"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"eos":2,"c":3,"d":4,"e":5,"f":6},"unk_token":"a"}}).to_string()).unwrap();
    let mut header = json!({});
    let mut data = Vec::new();
    for (key, dims) in [
        ("model.embed_tokens", &[7usize, 8][..]),
        ("lm_head", &[7, 8]),
        ("model.norm", &[8]),
        ("model.layers.0.input_layernorm", &[8]),
        ("model.layers.0.post_attention_layernorm", &[8]),
        ("model.layers.0.self_attn.q_proj", &[8, 8]),
        ("model.layers.0.self_attn.k_proj", &[4, 8]),
        ("model.layers.0.self_attn.v_proj", &[4, 8]),
        ("model.layers.0.self_attn.o_proj", &[8, 8]),
        ("model.layers.0.mlp.gate_proj", &[16, 8]),
        ("model.layers.0.mlp.up_proj", &[16, 8]),
        ("model.layers.0.mlp.down_proj", &[8, 16]),
    ] {
        let start = data.len();
        for _ in 0..dims.iter().product::<usize>() {
            data.extend(1f32.to_le_bytes());
        }
        header[format!("{key}.weight")] =
            json!({"dtype":"F32","shape":dims,"data_offsets":[start,data.len()]});
    }
    let mut header = header.to_string();
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.extend(data);
    fs::write(dir.join("model.safetensors"), bytes).unwrap();
}

#[test]
fn decoder_export_reuses_the_original_ranges() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    checkpoint(root);
    let import = |args: &[&str]| {
        Command::new(std::path::absolute(env!("CARGO_BIN_EXE_nxrt")).unwrap())
            .current_dir(root)
            .args(["import", "."])
            .args(args)
            .output()
            .unwrap()
    };
    let source = root.join("model.safetensors");
    let original = fs::read(&source).unwrap();
    for (format, suffix) in [
        ("binary", "onnx"),
        ("textproto", "onnx.textproto"),
        ("json", "onnx.json"),
    ] {
        let file = format!("decoder.{suffix}");
        for args in [
            &["-o", &file][..],
            &["--package-dir", format, "--model-format", format],
        ] {
            let result = import(args);
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
        let limits = Default::default();
        let (graph, weights) =
            nxrt_loader::load_model_ir_with_weights(root.join(&file), &limits).unwrap();
        let product = nxrt_model_io::program::open(
            &root.join(format),
            "decoder",
            Default::default(),
            &limits,
        )
        .unwrap();
        let component = product.single().unwrap();
        let other = component.component().graph();
        let owner = component.weights();
        assert_eq!(graph.num_nodes(), other.num_nodes());
        assert_eq!(weights.mapped_external_bytes(), original.len() as u64);
        assert_eq!(owner.mapped_external_bytes(), original.len() as u64);
        let variant = root.join(format).join("portable");
        let meta = fs::read_to_string(variant.join("inference_metadata.json")).unwrap();
        assert!(meta.contains(&format!("graph-0.{suffix}")));
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let copy = variant.join("weights-0.bin");
            assert!(copy.symlink_metadata().unwrap().is_file());
            assert_ne!(
                source.metadata().unwrap().ino(),
                copy.metadata().unwrap().ino()
            );
            assert_eq!(copy.metadata().unwrap().nlink(), 1);
        }
        drop(product);
        let copy = variant.join("weights-0.bin");
        assert_eq!(fs::read(&copy).unwrap(), original);
        fs::write(&copy, b"private change").unwrap();
        assert_eq!(fs::read(&source).unwrap(), original);

        let package = format!("{format}-keys");
        let result = import(&[
            "--package-dir",
            &package,
            "--model-format",
            format,
            "--exclude-weights",
        ]);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let dir = root.join(package).join("portable");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 3);
        let keyed = dir.join(format!("graph-0.{suffix}"));
        let bytes = nxrt_loader::read_model_binary(&keyed, &limits).unwrap();
        let proto = nxrt_loader::proto::decode_model(&bytes, &limits).unwrap();
        let tensors = proto.graph.unwrap().initializer;
        let external: Vec<_> = tensors
            .iter()
            .filter(|t| {
                t.data_location
                    == nxrt_loader::proto::onnx::tensor_proto::DataLocation::External as i32
            })
            .collect();
        assert!(!external.is_empty());
        assert!(
            external
                .iter()
                .all(|t| !t.name.is_empty() && t.external_data.is_empty() && t.raw_data.is_empty())
        );
        let err = nxrt_loader::load_model_ir_with_weights(&keyed, &limits)
            .err()
            .unwrap();
        assert!(
            err.to_string().contains("keyed GGUF or SafeTensors"),
            "{err}"
        );
        let (bound, store) = nxrt_loader::load_model_with_keyed_weights(
            &keyed,
            &[nxrt_loader::KeyedWeightFile::safetensors(&source)],
            &limits,
        )
        .unwrap();
        assert_eq!(bound.num_nodes(), graph.num_nodes());
        assert_eq!(store.mapped_external_bytes(), original.len() as u64);
    }
    assert!(!import(&["-o", "decoder.onnx"]).status.success());
    assert_eq!(fs::read(source).unwrap(), original);
    let tokenizer = root.join("tokenizer.json");
    let original = fs::read(&tokenizer).unwrap();
    let mut sparse: serde_json::Value = serde_json::from_slice(&original).unwrap();
    sparse["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("eos");
    fs::write(&tokenizer, sparse.to_string()).unwrap();
    let missing = import(&["--package-dir", "undefined-stop"]);
    assert!(!missing.status.success());
    assert!(
        String::from_utf8_lossy(&missing.stderr).contains("stop_ids"),
        "{missing:?}"
    );
    assert!(!root.join("undefined-stop").exists());
    fs::write(&tokenizer, original).unwrap();
    let path = root.join("config.json");
    let mut config: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    config.as_object_mut().unwrap().remove("eos_token_id");
    fs::write(path, config.to_string()).unwrap();
    let failed = import(&["--package-dir", "missing-eos"]);
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("eos_token_id"));
    assert!(!root.join("missing-eos").exists());
    assert!(import(&["-o", "graph.onnx"]).status.success());
    fs::create_dir(root.join("elsewhere")).unwrap();
    assert!(
        import(&["-o", "elsewhere/graph.onnx", "--exclude-weights"])
            .status
            .success()
    );
}

#[test]
fn diffusion_options_require_a_pipeline_package() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let reject = |args: &[&str], expected: &str| {
        let result = Command::new(std::path::absolute(env!("CARGO_BIN_EXE_nxrt")).unwrap())
            .current_dir(root)
            .args(["import", "."])
            .args(args)
            .output()
            .unwrap();
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(
            !result.status.success() && error.contains(expected),
            "{error}"
        );
        assert!(!root.join("bundle").exists());
    };
    reject(
        &["--package-dir", "bundle", "--steps", "3"],
        "model_index.json",
    );
    fs::write(root.join("model_index.json"), "{}").unwrap();
    reject(&["-o", "model.onnx"], "--package-dir");
    reject(&["--package-dir", "bundle"], "Diffusers pipeline");
    reject(
        &[
            "--package-dir",
            "bundle",
            "--latent-height",
            "8",
            "--latent-width",
            "8",
            "--steps",
            "3",
        ],
        "Diffusers pipeline",
    );
}

#[test]
fn direct_and_directory_workflow_archives_match() {
    use std::io::Read;
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    checkpoint(root);
    let run = |args: &[&str]| {
        Command::new(std::path::absolute(env!("CARGO_BIN_EXE_nxrt")).unwrap())
            .current_dir(root)
            .args(args)
            .output()
            .unwrap()
    };
    for args in [
        &["import", ".", "--package", "direct.nxrtpackage"][..],
        &["import", ".", "--package-dir", "wrapper"],
        &["pack", "wrapper", "-o", "packed.nxrtpackage"],
        &["pack", "wrapper/portable", "-o", "flat.nxrtpackage"],
    ] {
        let result = run(args);
        assert!(
            result.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    let bytes = fs::read(root.join("direct.nxrtpackage")).unwrap();
    for name in ["packed.nxrtpackage", "flat.nxrtpackage"] {
        assert!(bytes == fs::read(root.join(name)).unwrap());
    }
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(&bytes)).unwrap();
    assert_eq!(zip.len(), 4);
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).unwrap();
        assert_eq!(entry.compression(), zip::CompressionMethod::Stored);
        assert_eq!(entry.data_start().unwrap() % 4096, 0);
        let mut data = vec![];
        entry.read_to_end(&mut data).unwrap();
        assert_eq!(
            data,
            fs::read(
                root.join("wrapper/portable")
                    .join(entry.name().unwrap().as_ref())
            )
            .unwrap()
        );
    }
    for args in [
        &["pack", "wrapper", "-o", "direct.nxrtpackage"][..],
        &["import", ".", "--package", "direct.nxrtpackage"],
        &["import", ".", "--package", "bad.zip"],
        &[
            "import",
            ".",
            "--package",
            "bad.nxrtpackage",
            "--package-dir",
            "bad",
        ],
    ] {
        assert!(!run(args).status.success(), "{args:?}");
    }
    assert!(bytes == fs::read(root.join("direct.nxrtpackage")).unwrap());
}

mod support;
#[test]
fn generation_import_and_moved_reload() -> anyhow::Result<()> {
    use onnx_transformers_importer::{CheckpointExport, ExportTarget, import_for_export};
    support::roundtrip(|root| {
        checkpoint(root);
        fs::write(root.join("tokenizer_config.json"), json!({
            "bos_token":{"content":"b"},
            "chat_template":[
                {"name":"default","template":"{{ bos_token }} {{ messages[0].content.split(' ')[1] }}"},
                {"name":"tool_use","template":"{{ tools[0].name }}"}
            ]
        }).to_string())?;
        fs::write(
            root.join("generation_config.json"),
            json!({"do_sample":true,"top_k":0,"top_p":0.95,"temperature":0.8}).to_string(),
        )?;
        let CheckpointExport::Programs(product) = import_for_export(
            root,
            std::sync::Arc::new(support::BudgetOwner),
            ExportTarget::Package("decoder.onnx"),
        )?
        else {
            anyhow::bail!("expected program product")
        };
        let view = &product
            .metadata()
            .unwrap()
            .declaration()
            .document()
            .interfaces["generate"];
        let params = view.parameters.as_ref().unwrap();
        assert_eq!(params["sampling"]["stages"][1], json!({"top_k":0}));
        assert_eq!(params["stop_ids"], json!([2]));
        Ok(*product)
    })
}

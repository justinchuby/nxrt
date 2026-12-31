//! Production CLI regression: admitted source files and their embedded prompt template.
use std::path::Path;
use std::process::{Command, Output};

mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-gguf-importer/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));

    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-gguf-importer/tests/support/gguf_decoder_q4_source.rs"
    ));
    pub fn split(fixture: &Fixture) -> [Vec<u8>; 3] {
        let split = |number: u16| {
            vec![
                ("split.no".into(), 2, number.to_le_bytes().to_vec()),
                ("split.count".into(), 2, 3u16.to_le_bytes().to_vec()),
                (
                    "split.tensors.count".into(),
                    5,
                    (fixture.wire.len() as i32).to_le_bytes().to_vec(),
                ),
            ]
        };
        let mut facts = fixture.bare_facts(128);
        facts.extend(split(0));
        let mid = fixture.wire.len() / 2;
        [
            wire::container(&facts, &[]),
            wire::container(&split(1), &fixture.wire[..mid]),
            wire::container(&split(2), &fixture.wire[mid..]),
        ]
    }
    pub fn custom_source(fixture: &Fixture) -> Vec<u8> {
        let tokenizer = serde_json::json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":6,"content":"[EOS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2,"c":3,"d":4,"e":5,"[EOS]":6,"only":12},"unk_token":"[UNK]"}}).to_string();
        let mut facts = fixture.bare_facts(128);
        for (key, text) in [
            ("tokenizer.huggingface.json", tokenizer.as_str()),
            ("tokenizer.chat_template", "a c only"),
        ] {
            let row = facts.iter_mut().find(|row| row.0 == key).unwrap();
            row.2 = wire::string(text);
        }
        wire::container(&facts, &fixture.wire)
    }
}

fn generate(model: &Path, raw: bool, stream: bool) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_nxrt"));
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("NXRT_") {
            command.env_remove(name);
        }
    }
    // Exercise the CLI default even when the test harness uses a larger stack.
    command.env_remove("RUST_MIN_STACK");
    command.args(["generate"]).arg(model).args([
        "a c b",
        "--device",
        "cpu",
        "--host-ram-limit",
        "1GiB",
        "--max-new-tokens",
        "1",
        "--temperature",
        "0",
        "--no-stats",
        "--cpu-cores",
        "1",
    ]);
    if raw {
        command.arg("--raw");
    }
    if stream {
        command.arg("--stream");
    }
    command
        .output()
        .expect("actual default-feature CLI process must start")
}
fn selected(fixture: &oracle::Fixture, ids: &[usize]) -> usize {
    let expected = fixture.reference(ids, 1.0, 1);
    let width = fixture.weights["output.weight"].len() / fixture.hidden;
    expected["logits"][(ids.len() - 1) * width..]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}
fn visible(output: Output) -> String {
    assert!(
        output.status.success(),
        "actual CLI failed: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

#[test]
fn bare_gguf_generate_without_disk_preserves_source_and_embedded_template() {
    let mut fixture = oracle::Fixture::with_vocab(12, vec![2, 4, 6], 13);
    fixture
        .weights
        .get_mut("output.weight")
        .unwrap()
        .truncate(7 * fixture.hidden);
    let output = fixture
        .wire
        .iter_mut()
        .find(|row| row.0 == "output.weight")
        .unwrap();
    output.2[0] = 7;
    output.3 = fixture.weights["output.weight"]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let root = tempfile::tempdir().unwrap();

    let ordinary_source = root.path().join("no-extension-source");
    let ordinary = oracle::Fixture::new(12, vec![2, 4, 6]);
    let ordinary_bytes = ordinary.bare_container();
    std::fs::write(&ordinary_source, &ordinary_bytes).unwrap();
    let spellings = ["[UNK]", "a", "b", "c", "d", "e", "[EOS]"];
    let raw = selected(&fixture, &[1, 3, 2]);
    let templated = selected(&fixture, &[1, 3, 12]);
    assert_ne!(
        raw, templated,
        "the scalar oracle must distinguish template consumption"
    );
    assert_eq!(
        visible(generate(&ordinary_source, true, false)),
        spellings[selected(&ordinary, &[1, 3, 2])]
    );
    let source = root.path().join("another-arbitrary-file.data");
    let custom_bytes = oracle::custom_source(&fixture);
    std::fs::write(&source, &custom_bytes).unwrap();
    assert_eq!(visible(generate(&source, true, false)), spellings[raw]);
    assert_eq!(
        visible(generate(&source, false, false)),
        spellings[templated]
    );
    assert_eq!(
        visible(generate(&source, false, true)),
        spellings[templated]
    );
    assert_eq!(std::fs::read(&source).unwrap(), custom_bytes);
    assert_eq!(std::fs::read(&ordinary_source).unwrap(), ordinary_bytes);
    assert_eq!(
        std::fs::read_dir(root.path()).unwrap().count(),
        2,
        "no model/metadata copies installed beside original inputs"
    );
}

#[test]
fn import_gguf_retains_split_weights_and_decoder_logits() {
    use nxrt_session::{InferenceSession, Tensor};
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let mut fixture = oracle::Fixture::new(32, vec![8, 8]);
    fixture.pack_q4_0_weights();
    let parts = oracle::split(&fixture);
    let member = |i| root.join(format!("model-{i:05}-of-00003.gguf"));
    let convert = |source: &Path, args: &[&str]| {
        Command::new(std::path::absolute(env!("CARGO_BIN_EXE_nxrt")).unwrap())
            .current_dir(root)
            .arg("import")
            .arg(source)
            .args(args)
            .output()
            .unwrap()
    };
    let run = |args: &[&str]| convert(&member(2), args);
    std::fs::write(member(2), &parts[1]).unwrap();
    assert!(!run(&["-o", "missing.onnx"]).status.success());
    assert!(!root.join("missing.onnx").exists());
    for (i, part) in parts.iter().enumerate() {
        std::fs::write(member(i + 1), part).unwrap();
    }
    let expected = fixture.reference(&[1, 3], 1.0, 1);
    let check = |mut session: InferenceSession| {
        let ids = Tensor::from_i64(&[1, 2], &[1, 3]).unwrap();
        let pos = Tensor::from_i64(&[1, 2], &[0, 1]).unwrap();
        let empty = Tensor::from_f32(&[1, 1, 0, 8], &[]).unwrap();
        let names = session
            .outputs()
            .iter()
            .map(|port| port.name.clone())
            .collect::<Vec<_>>();
        let outputs = session
            .run(&[
                ("input_ids", &ids),
                ("position_ids", &pos),
                ("past_key_values.0.key", &empty),
                ("past_key_values.0.value", &empty),
                ("past_key_values.1.key", &empty),
                ("past_key_values.1.value", &empty),
            ])
            .unwrap();
        let logits = outputs[names.iter().position(|n| n == "logits").unwrap()].to_vec_f32();
        assert_eq!(logits.len(), expected["logits"].len());
        for (a, b) in logits.iter().zip(&expected["logits"]) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    };
    let single = root.join("single.GGUF");
    std::fs::write(&single, fixture.bare_container()).unwrap();
    visible(convert(
        &single,
        &["-o", "single.onnx", "--metadata-out", "sidecar.json"],
    ));
    assert!(
        std::fs::read_to_string(root.join("sidecar.json"))
            .unwrap()
            .contains("single.onnx")
    );
    check(InferenceSession::load(root.join("single.onnx")).unwrap());
    visible(convert(
        &single,
        &[
            "--exclude-weights",
            "--package-dir",
            "keys",
            "--model-format",
            "json",
        ],
    ));
    let variant = root.join("keys/portable");
    assert_eq!(std::fs::read_dir(&variant).unwrap().count(), 4);
    assert_eq!(
        std::fs::read_to_string(variant.join("chat/default.jinja")).unwrap(),
        "{% for message in messages %}{{ message.content }}{% endfor %}"
    );
    assert!(variant.join("tokenizer.json").is_file());
    let keyed = variant.join("graph-0.onnx.json");
    assert!(InferenceSession::load(&keyed).is_err());
    check(
        InferenceSession::builder()
            .model(&keyed)
            .keyed_weight_file(nxrt_loader::KeyedWeightFile::gguf(&single))
            .build()
            .unwrap(),
    );
    for (format, suffix) in [
        ("binary", "onnx"),
        ("textproto", "onnx.textproto"),
        ("json", "onnx.json"),
    ] {
        let file = format!("decoder.{suffix}");
        visible(run(&["-o", &file]));
        check(InferenceSession::load(root.join(file)).unwrap());
        visible(run(&["--package-dir", format, "--model-format", format]));
        let package = root.join(format);
        let product = nxrt_model_io::program::open(
            &package,
            "decoder",
            Default::default(),
            &Default::default(),
        )
        .unwrap();
        let owner = product.single().unwrap().weights();
        assert_eq!(
            owner.mapped_external_bytes(),
            (parts[1].len() + parts[2].len()) as u64
        );
        check(
            InferenceSession::load(package.join("portable").join(format!("graph-0.{suffix}")))
                .unwrap(),
        );
    }
}

mod support;
#[test]
fn generation_import_and_moved_reload() -> anyhow::Result<()> {
    use nxrt_engine::engine::{GgufExport, GgufTarget, import_gguf_decoder};
    support::roundtrip(|root| {
        let mut fixture = oracle::Fixture::new(32, vec![8, 8]);
        fixture.pack_q4_0_weights();
        for (i, part) in oracle::split(&fixture).iter().enumerate() {
            std::fs::write(root.join(format!("model-{:05}-of-00003.gguf", i + 1)), part)?;
        }
        let GgufExport::Programs(product) = import_gguf_decoder(
            &root.join("model-00002-of-00003.gguf"),
            std::sync::Arc::new(support::BudgetOwner),
            GgufTarget::Package("decoder.onnx"),
        )?
        else {
            anyhow::bail!("expected program product")
        };
        Ok(*product)
    })
}

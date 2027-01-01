use nxrt_metadata::program::{Document, Limits, parse};
use std::{fs, path::Path};
const FORECAST: &str = include_str!("../../../specs/inference/examples/forecast.yaml");
const GENERATE: &str = include_str!("../../../specs/inference/examples/generate.yaml");
const CLASSIFY: &str = include_str!("../../../specs/inference/examples/classify.yaml");

// Report the first missing dependency for each peer without substituting
// declared port shapes for actual graph evidence.
fn audit(path: &Path, doc: nxrt_metadata::program::CheckedDocument) {
    use nxrt_metadata::program::resolve::{EmptyEnvironment, Issue};
    let file = path.file_name().unwrap().to_str().unwrap();
    let resolved = doc.clone().resolve(&EmptyEnvironment);
    for name in doc.document().programs.keys() {
        let result = match &resolved {
            Ok(package) => package.program(name).map(|_| ()),
            Err(issue) => Err(issue.clone()),
        };
        let status = match result {
            Ok(()) => "resolved".to_owned(),
            Err(Issue::Invalid(message)) => panic!("{file} {name}: {message}"),
            Err(Issue::Unavailable(message)) => message,
        };
        println!("peer\t{file}\t{name}\t{status}");
    }
}

fn check_dir(path: &Path, validator: &jsonschema::Validator) -> (usize, usize) {
    let (mut files, mut entries) = (0, 0);
    for file in fs::read_dir(path).unwrap() {
        let path = file.unwrap().path();
        if path.is_dir() {
            let (n, p) = check_dir(&path, validator);
            files += n;
            entries += p;
        } else if path.extension().is_some_and(|ext| ext == "yaml") {
            let source = fs::read_to_string(&path).unwrap();
            let raw = serde_yaml::from_str::<serde_json::Value>(&source).unwrap();
            validator
                .validate(&raw)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let checked = parse(&source, Limits::default())
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let json = serde_json::to_string(checked.document()).unwrap();
            let again = parse(&json, Limits::default())
                .unwrap_or_else(|e| panic!("{} after JSON encoding: {e}", path.display()));
            assert_eq!(checked.document(), again.document());
            assert_eq!(checked.assets(), again.assets());
            let parent = path.parent().unwrap();
            if parent.ends_with("mobile") {
                let stage = path.file_stem().unwrap().to_str().unwrap();
                let (folder, document) = stage
                    .split_once('-')
                    .unwrap_or((stage, "inference_metadata"));
                let staged = parent
                    .join("../../../../mobile/catalog/workflows")
                    .join(folder)
                    .join(format!("{document}.json"));
                let mobile = fs::read_to_string(&staged).unwrap();
                let bundled = parse(&mobile, Limits::default()).unwrap();
                assert_eq!(
                    bundled.document(),
                    checked.document(),
                    "{}",
                    staged.display()
                );
            }
            match path.file_name().unwrap().to_str().unwrap() {
                "22-qwen3-chained-speculative-decoding.yaml" => {
                    assert_eq!(checked.assets().len(), 2);
                    for (asset, key) in [
                        ("draft_to_target.i64", "vocabulary.artifact"),
                        ("target_embedding.f32", "shared_weight"),
                    ] {
                        assert_eq!(
                            checked.assets()[asset],
                            format!("interfaces.speculate.parameters.{key}")
                        );
                        rejects(&source.replace(asset, "../outside"), key);
                    }
                }
                "24-gemma4-e2b-assistant-speculative.yaml" => {
                    assert_eq!(
                        checked.assets()["model.embed_tokens.weight"],
                        "interfaces.speculate.parameters.shared_weight"
                    );
                }
                "tools.yaml" | "decision.yaml" => {
                    assert!(checked.assets().contains_key("tokenizer.json"));
                    if path.ends_with("tools.yaml") {
                        rejects(
                            &source.replace("reply: reply_ids", "reply: reply"),
                            "public integer token output",
                        );
                        rejects(
                            &source.replace("prompt: prompt_ids", "prompt: missing"),
                            "public integer token input",
                        );
                        rejects(
                            &source.replace("tagged-json@v1", "tagged-json"),
                            "name@revision",
                        );
                    } else {
                        rejects(
                            &source
                                .replace("label_mask: set.label_mask", "label_mask: set.label_ids"),
                            "duplicate target",
                        );
                        rejects(
                            &source.replace("label_tokens", "offered"),
                            "distinct dynamic",
                        );
                        rejects(&source.replace("- world", "- ''"), "nonempty");
                        rejects(
                            &source.replace("variants: direct", "variants: reverse_average"),
                            "variants: direct",
                        );
                        rejects(
                            &source.replace("option: 4, answer: 5", "option: 4, answer: 4"),
                            "distinct",
                        );
                        rejects(
                            &source.replace("[questions, 32]", "[questions, 31]"),
                            "results",
                        );
                        rejects(
                            &source.replace("vocab_size: 32", "vocab_size: 0"),
                            "vocabulary size",
                        );
                    }
                    rejects(
                        &source.replace("tokenizer.json", "../tokenizer.json"),
                        "traversal",
                    );
                }
                "05-wav2vec2-ctc.yaml" => {
                    rejects(
                        &source.replace("time_axis: 1", "time_axis: 2"),
                        "distinct time",
                    );
                    rejects(&source.replace("blank_id: 0", "blank_id: 4"), "blank_id");
                    rejects(
                        &source.replace("lengths: frame_lengths", "lengths: ctc.lengths"),
                        "required materialized",
                    );
                    rejects(&source.replace("frames, vocab", "frames, 5"), "vocabulary");
                }
                "29-ace-music-package.yaml" => {
                    use nxrt_metadata::program::audio::Audio;
                    let doc = checked.document();
                    let mut bound = std::collections::BTreeSet::new();
                    for (id, view) in &doc.interfaces {
                        let audio = Audio::from_interface(view, &doc.programs).unwrap();
                        let name = view.program.as_deref().unwrap();
                        let encoded = audio.interface(name).unwrap();
                        assert!(
                            !encoded
                                .parameters
                                .as_ref()
                                .unwrap()
                                .values()
                                .any(serde_json::Value::is_null)
                        );
                        assert_eq!(
                            Audio::from_interface(&encoded, &doc.programs).unwrap(),
                            audio
                        );
                        assert_eq!(id, &format!("listen_{name}"));
                        assert!(bound.insert(name));
                        assert_eq!(audio.channels.get(), 2);
                        assert_eq!(audio.sample_rate_hz.get(), 48000);
                        assert_eq!(audio.output, "audio");
                    }
                    assert_eq!(bound.len(), 4);
                    rejects(
                        &source.replacen("channels: 2", "channels: 1", 1),
                        "parameters.channels",
                    );
                    rejects(
                        &source.replacen("delivery: streaming", "delivery: buffered", 1),
                        "parameters.delivery",
                    );
                    rejects(
                        &source.replacen("sample_rate_hz: 48000", "sample_rate_hz: 0", 1),
                        "parameters",
                    );
                }
                "10-lora-adapter-selection.yaml" => {
                    assert_eq!(checked.assets().len(), 6);
                    assert!(
                        checked
                            .assets()
                            .contains_key("adapters/peft/adapter_config.json")
                    );
                }
                "26-ace-music-v1-flash.yaml" => {
                    assert!(checked.assets().contains_key("lm/tokenizer.json"))
                }
                "nemo-ctc.yaml"
                | "starlingEncoder-transducer.yaml"
                | "mms.yaml"
                | "mobilenet-rgb.yaml" => {
                    let path = match path.file_name().unwrap().to_str().unwrap() {
                        "mms.yaml" => "vocab.json",
                        "mobilenet-rgb.yaml" => "synset.txt",
                        _ => "tokens.txt",
                    };
                    assert!(checked.assets().contains_key(path));
                    rejects(&source.replace(path, "../escaped"), "traversal");
                }
                "mnli.yaml" => assert!(checked.assets().contains_key("pair.json")),
                "tiny.yaml" => {
                    assert_eq!(checked.assets().len(), 1);
                    assert!(checked.assets().contains_key("text.json"));
                    let views = &checked.document().interfaces;
                    for (key, policy) in [("generate", "greedy"), ("sample", "categorical")] {
                        let view = &views[key];
                        assert_eq!(view.contract.as_deref(), Some("pkg.nxrt.text.generate@1"));
                        assert_eq!(
                            view.parameters.as_ref().unwrap()["sampling"]["select"],
                            policy
                        );
                        assert_eq!(view.program, views["generate"].program);
                    }
                    assert_eq!(
                        views["sample"].parameters.as_ref().unwrap()["sampling"]["stages"],
                        serde_json::json!([{"top_k":40}, {"top_p":0.95}, {"temperature":0.8}])
                    );
                }
                "nanoFeatures-paired.yaml" => {
                    assert!(checked.assets().contains_key("tokenizer.json"));
                    assert!(checked.assets().contains_key("alignment_tokenizer.json"))
                }
                _ => {}
            }
            files += 1;
            entries += checked.document().programs.len();
            audit(&path, checked);
        }
    }
    (files, entries)
}
#[test]
fn catalogue_structure_and_roundtrip() {
    let schema = serde_json::to_value(schemars::schema_for!(Document)).unwrap();
    let validator = jsonschema::validator_for(&schema).unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    assert_eq!(
        check_dir(
            &root.join("../../examples/inference_metadata/v3"),
            &validator
        ),
        (51, 63)
    );
    assert_eq!(
        check_dir(&root.join("../../specs/inference/examples"), &validator),
        (4, 4)
    );
    assert_eq!(
        check_dir(&root.join("../../specs/contracts/examples"), &validator),
        (3, 3)
    );
}

#[test]
fn text_decision_requires_explicit_policy_and_distinct_count_and_token_ports() {
    let source = include_str!("../../../specs/contracts/examples/text-decision.yaml");
    let checked = parse(source, Limits::default()).unwrap();
    assert!(checked.assets().contains_key("tokenizer.json"));
    let mut built = checked.document().clone();
    let view = built.interfaces.get_mut("decide").unwrap();
    view.parameters.as_mut().unwrap().get_mut("policy").unwrap()["input_policy"]["max_questions"] =
        serde_json::Value::Null;
    let error = built.check(Limits::default()).unwrap_err().to_string();
    assert!(
        error.contains("max_questions") && error.contains("null"),
        "{error}"
    );
    for (from, to) in [
        ("option_count: count", "option_count: tokens"),
        ("tokens: tokens", "tokens: unknown"),
        ("max_options: 4", "max_options: 1"),
        ("max_tokens: 512", "max_tokens: 0"),
        ("input_vocab: 32000", "input_vocab: 0"),
        ("shape: [options]", "shape: [1, 2, options]"),
        ("probabilities: scores", "probabilities: missing"),
        (
            "      policy:\n",
            "      policy:\n        images: [picture]\n",
        ),
        ("decision@1", "decision@4"),
    ] {
        assert!(
            parse(&source.replace(from, to), Limits::default()).is_err(),
            "accepted {to}"
        );
    }
}

fn rejects(doc: &str, why: &str) {
    let e = parse(doc, Limits::default()).unwrap_err();
    assert!(e.to_string().contains(why), "expected {why}, got {e}");
}

#[test]
fn only_known_contracts_can_request_assets() {
    let source = GENERATE.replace("assets/tokenizer.json", "../outside.json");
    assert!(
        parse(&source, Limits::default())
            .unwrap()
            .assets()
            .is_empty()
    );
    let known = source.replace("org.example.completion@1", "pkg.nxrt.text.generate@1");
    rejects(&known, "interfaces.complete.parameters.tokenizer");
    rejects(
        &known.replace("tokenizer: ../outside.json", "another: unknown"),
        "tokenizer",
    );
}

#[test]
fn strict_tree() {
    rejects(&format!("{CLASSIFY}\ndefault: predict"), "duplicate");
    rejects(
        r#"{"schema_version":"v3","programs":{},"programs":{}}"#,
        "duplicate",
    );
    rejects(&CLASSIFY.replace("v3", "v2"), "v2");
    rejects(
        &CLASSIFY.replace("score: {graph:", "score: {host: org.test.op@1, graph:"),
        "components.score",
    );
    rejects(&CLASSIFY.replace("graphs/", "../"), "package-relative");
    rejects(
        &CLASSIFY.replace("graph: graphs/classifier.onnx", "host: ''"),
        "exact namespace",
    );
    rejects(
        &CLASSIFY.replace("graph: graphs/classifier.onnx", "passthrough: true"),
        "components.score",
    );
    rejects(
        &CLASSIFY.replace("confidence: scores", "confidence: predictions"),
        "predictions",
    );
    rejects(
        &CLASSIFY.replace("x: features", "x: features, x: features"),
        "duplicate",
    );
    rejects(
        &CLASSIFY.replace("features: {dtype", "features: {foo: bar, dtype"),
        "foo",
    );
    rejects(
        &CLASSIFY.replace("sample: features", "sample: features, second: features"),
        "unique",
    );
    rejects(&CLASSIFY.replace("y: predictions", "y: features"), "fresh");
}

#[test]
fn check_scope_and_expansion_before_execution() {
    rejects(
        &FORECAST.replace("source: current", "source: predicted"),
        "predicted",
    );
    rejects(
        &FORECAST.replace("inputs: {frame: current}", "inputs: {frame: observation}"),
        "observation",
    );
    rejects(
        &FORECAST.replace("mode: event", "mode: replace"),
        "emit mode",
    );
    rejects(
        &GENERATE.replace("cache: history", "cache: imaginary"),
        "slots",
    );
    let size = parse(FORECAST, Limits::default())
        .unwrap()
        .expanded_steps("forecast")
        .unwrap();
    let limits = Limits {
        expanded_steps: size - 1,
        ..Limits::default()
    };
    assert!(
        parse(FORECAST, limits)
            .unwrap_err()
            .to_string()
            .contains("expansion")
    );
    let cyclic=GENERATE.replace("      - loop:","      - call: {function: pkg.nxrt.generate.autoregressive@1, components: {step: {component: step, slots: {cache: cache}}, select: select}, inputs: {seed: seed, bound: bound}, outputs: {stream: stream}}\n      - loop:");
    rejects(&cyclic, "recursive");
}

#[test]
fn recovery_is_directed_and_fork_needs_every_permission() {
    let source=GENERATE.replace("state:\n","state:\n  source: {type: org.test.Value, initial: required}\n  single: {type: org.test.Value, initial: zero}\n").replace("groups:\n","groups:\n  inputs: {members: [source]}\n").replace("fork: true","fork: true, recover_with: [inputs]");
    let checked = parse(&source, Limits::default()).unwrap();
    assert_eq!(checked.recovery_slots("history", false).unwrap().len(), 2);
    assert_eq!(checked.recovery_slots("source", false).unwrap().len(), 1);
    assert!(
        checked
            .recovery_slots("history", true)
            .unwrap_err()
            .to_string()
            .contains("inputs")
    );
    assert!(checked.recovery_slots("single", true).is_err());
    let mut doc: Document = checked.document().clone();
    doc.groups.get_mut("inputs").unwrap().fork = true;
    assert_eq!(
        doc.check(Limits::default())
            .unwrap()
            .recovery_slots("history", true)
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn presence_is_derived_and_cannot_be_supplied_or_read_unguarded() {
    let guarded = CLASSIFY.replace("shape: [1, 16]", "shape: [1, 16], present_as: supplied");
    rejects(&guarded, "guard");
    rejects(
        &guarded.replace("sample: features", "sample: supplied"),
        "supplied",
    );
    rejects(
        &CLASSIFY.replace("shape: [1, 16]", "shape: [1, 16], present_as: features"),
        "fresh",
    );
}
#[test]
fn state_and_value_ports_are_disjoint() {
    rejects(&GENERATE.replace("  generate:\n    inputs:", "  write:\n    inputs: {}\n    outputs: {}\n    body:\n      - invoke: {component: decoder, inputs: {past: 0}, outputs: {}}\n  generate:\n    inputs:"),"private state port");
}

#[test]
fn fills_must_fit_the_declared_signature() {
    rejects(
        &CLASSIFY.replace(
            "float32, shape: [1, 16]",
            "int8, shape: [1, 16], default: 128",
        ),
        "default",
    );
    rejects(&FORECAST.replace("default: false", "default: 0"), "default");
    rejects(&FORECAST.replace("shape: [2]", "shape: ['']"), "dimension");
    rejects(
        &CLASSIFY.replace(
            "    body:",
            "    constants: {missing: {dtype: int64, shape: [unbound], fill: 0}}\n    body:",
        ),
        "unbound",
    );
}

mod resolution {
    use super::*;
    use nxrt_metadata::program::{resolve::*, *};

    fn signature(inputs: &[(&str, Dtype, &[u64])], outputs: &[(&str, Dtype, &[u64])]) -> Signature {
        let ports = |entries: &[(&str, Dtype, &[u64])]| {
            entries
                .iter()
                .map(|(k, d, shape)| {
                    (
                        k.to_string(),
                        TensorType {
                            dtype: *d,
                            shape: shape.iter().copied().map(Dim::Fixed).collect(),
                        },
                    )
                })
                .collect()
        };
        Signature {
            inputs: ports(inputs),
            outputs: ports(outputs),
            ..Default::default()
        }
    }
    fn tensor(dtype: Dtype, shape: &[u64]) -> TensorType {
        TensorType {
            dtype,
            shape: shape.iter().copied().map(Dim::Fixed).collect(),
        }
    }
    fn materialized(shape: &[u64]) -> Output {
        Output {
            dtype: Dtype::Float32,
            shape: tensor(Dtype::Float32, shape).shape,
            family: Family::Materialized,
            optional: false,
            protocol: None,
        }
    }
    #[test]
    fn workflow_only_builder_matches_classifier_and_checks_final_facts()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut doc = builder::DocumentBuilder::new();
        let score = doc.graph("score", "graphs/classifier.onnx")?;
        assert!(doc.graph("score", "other.onnx").is_err());
        doc.program("predict", |p| {
            let x = p.input("features", tensor(Dtype::Float32, &[1, 16]))?;
            let result = p.invoke(&score, Names::from([("x".into(), x)]), ["y".into()])?;
            p.output("scores", materialized(&[1, 4]))?;
            p.emit("scores", &result["y"], Mode::Replace, None)
        })?;
        assert!(doc.program("predict", |_| Ok(())).is_err());
        doc.default_program("predict")?;
        doc.project(
            "classify",
            "predict",
            [("sample", "features")],
            [("confidence", "scores")],
        )?;
        let checked = doc.finish(Limits::default())?;
        let expected = parse(
            &CLASSIFY.replace("predictions", "result_0"),
            Limits::default(),
        )?;
        assert_eq!(checked.document(), expected.document());
        checked
            .clone()
            .resolve(&Graphs(|_, _| {}))?
            .projection("classify")?;
        assert!(
            checked
                .resolve(&Graphs(
                    |_, sig| sig.outputs.get_mut("y").unwrap().shape[1] = Dim::Fixed(5)
                ))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn conditional_input_constraints_stay_in_the_selected_arm()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut doc = builder::DocumentBuilder::new();
        let score = doc.graph("score", "graphs/classifier.onnx")?;
        doc.program("predict", |p| {
            let mut shape = tensor(Dtype::Float32, &[1, 16]);
            shape.shape[0] = Dim::Symbol("rows".into());
            let x = p.input("features", shape)?;
            let flag = p.input("classify", tensor(Dtype::Bool, &[]))?;
            let fallback = p.input("fallback", tensor(Dtype::Float32, &[1, 4]))?;
            let result = p.branch(
                &flag,
                |arm| arm.invoke(&score, Names::from([("x".into(), x)]), ["y".into()]),
                |_| Ok(Names::from([("y".into(), fallback)])),
            )?;
            p.output("scores", materialized(&[1, 4]))?;
            p.emit("scores", &result["y"], Mode::Replace, None)
        })?;
        let checked = doc.finish(Limits::default())?;
        let resolved = checked.clone().resolve(&Graphs(|_, _| {}))?;
        let plan = resolved.program("predict")?;
        let input = plan.inputs["features"];
        assert!(matches!(plan.types[input.0].shape[0], Dim::Symbol(_)));
        let Instruction::Branch { yes, .. } = &plan.body[0] else {
            panic!()
        };
        let Instruction::Bind { source, dest } = yes[0] else {
            panic!()
        };
        assert_eq!(source, input);
        assert_eq!(plan.types[dest.0].shape[0], Dim::Fixed(1));
        assert!(
            checked
                .resolve(&Graphs(
                    |_, sig| sig.inputs.get_mut("x").unwrap().shape[1] = Dim::Fixed(8)
                ))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn builder_enforces_lexical_handles_and_carries() -> Result<(), Box<dyn std::error::Error>> {
        let mut doc = builder::DocumentBuilder::new();
        let advance = doc.graph("model", "step.onnx")?;
        let foreign = builder::DocumentBuilder::new().graph("model", "step.onnx")?;
        let mut prior = None;
        doc.program("run", |p| {
            let seed = p.input("result_0", tensor(Dtype::Float32, &[2]))?;
            prior = Some(seed.clone());
            let limit = p.input("count", tensor(Dtype::Int64, &[]))?;
            let flag = p.input("enabled", tensor(Dtype::Bool, &[]))?;
            assert!(p.invoke(&foreign, Names::new(), []).is_err());
            assert!(
                p.branch(
                    &flag,
                    |_| Ok(Names::from([("x".into(), seed.clone())])),
                    |_| Ok(Names::new())
                )
                .is_err()
            );
            let mut local_index = None;
            p.repeat_indexed(&limit, &flag, Names::new(), |inner, _, index| {
                inner.invoke(
                    &advance,
                    Names::from([("frame".into(), seed.clone())]),
                    ["prediction".into()],
                )?;
                local_index = Some(index.clone());
                Ok(Names::new())
            })?;
            assert!(
                p.emit("final", local_index.as_ref().unwrap(), Mode::Replace, None)
                    .is_err()
            );
            let mut escaped = None;
            let result = p.repeat(
                &limit,
                &flag,
                Names::from([("frame".into(), seed.clone())]),
                |body, carry| {
                    let prediction = body.invoke(&advance, carry.clone(), ["prediction".into()])?;
                    let value = prediction["prediction"].clone();
                    escaped = Some(value.clone());
                    Ok(Names::from([("frame".into(), value)]))
                },
            )?;
            p.output("final", materialized(&[2]))?;
            assert!(
                p.emit("final", escaped.as_ref().unwrap(), Mode::Replace, None)
                    .is_err()
            );
            let selected = p.branch(
                &flag,
                |_| Ok(result),
                |_| Ok(Names::from([("frame".into(), seed)])),
            )?;
            p.emit("final", &selected["frame"], Mode::Replace, None)
        })?;
        assert!(
            doc.program("peer", |p| {
                p.input("result_0", tensor(Dtype::Float32, &[2]))?;
                p.emit("final", prior.as_ref().unwrap(), Mode::Replace, None)
            })
            .is_err()
        );
        doc.finish(Limits::default())?
            .resolve(&Graphs(|_, _| {}))?
            .program("run")?;
        Ok(())
    }
    #[test]
    fn builder_calls_keep_returns_private_and_formals_local()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut doc = builder::DocumentBuilder::new();
        let advance = doc.graph("model", "step.onnx")?;
        let ty = tensor(Dtype::Float32, &[2]);
        let formal = Formal {
            inputs: Names::from([("frame".into(), ty.clone())]),
            outputs: Names::from([("prediction".into(), ty.clone())]),
            slots: Names::new(),
            contract: None,
        };
        let id = "org.example.step@1";
        doc.define(
            id,
            Names::from([("worker".into(), formal)]),
            Names::from([("frame".into(), ty.clone())]),
            |body, components, inputs| {
                assert!(
                    body.invoke(&advance, inputs.clone(), ["prediction".into()])
                        .is_err()
                );
                let y =
                    body.invoke(&components["worker"], inputs.clone(), ["prediction".into()])?;
                Ok(Names::from([(
                    "next".into(),
                    (ty.clone(), y["prediction"].clone()),
                )]))
            },
        )?;
        doc.program("pair", |p| {
            let mut x = p.input("seed", ty)?;
            p.output("answer", materialized(&[2]))?;
            p.sequence(|body| {
                for _ in 0..2 {
                    let next = body.call(
                        id,
                        Names::from([("worker".into(), advance.clone())]),
                        Names::from([("frame".into(), x.clone())]),
                        Names::new(),
                    )?;
                    x = next["next"].clone();
                }
                Ok(())
            })?;
            p.emit("answer", &x, Mode::Replace, None)
        })?;
        let checked = doc.finish(Limits::default())?;
        assert_eq!(checked.document().programs["pair"].outputs.len(), 1);
        checked.resolve(&Graphs(|_, _| {}))?.program("pair")?;
        Ok(())
    }

    struct Graphs(fn(&str, &mut Signature));
    impl Environment for Graphs {
        fn graph(&self, key: &str, _: &str) -> Outcome<Signature> {
            use Dtype::*;
            let mut sig = match key {
                "score" => signature(&[("x", Float32, &[1, 16])], &[("y", Float32, &[1, 4])]),
                "model" => signature(
                    &[("frame", Float32, &[2])],
                    &[("prediction", Float32, &[2])],
                ),
                "summarize" => signature(&[("frame", Float32, &[2])], &[("sum", Float32, &[])]),
                "decoder" => {
                    let mut s = signature(&[("token", Int64, &[])], &[("logits", Float32, &[10])]);
                    s.state_inputs.insert(
                        "past".into(),
                        Transition {
                            opaque_type: "pkg.nxrt.state.KVCache".into(),
                            successor: Some("present".into()),
                        },
                    );
                    s
                }
                "greedy" => signature(
                    &[("logits", Float32, &[10])],
                    &[("token", Int64, &[]), ("more", Bool, &[])],
                ),
                _ => return Err(Issue::Unavailable(format!("provide {key}"))),
            };
            (self.0)(key, &mut sig);
            Ok(sig)
        }
    }
    fn resolve(source: &str, change: fn(&str, &mut Signature)) -> Outcome<ResolvedPackage> {
        parse(source, Limits::default())
            .unwrap()
            .resolve(&Graphs(change))
    }
    #[test]
    fn host_inspection_follows_function_bindings_without_graph_access() {
        let source = GENERATE.replace("graph: graphs/greedy.onnx", "host: org.example.choose@1");
        for binding in ["greedy", "{component: greedy, slots: {}}"] {
            let checked = parse(
                &source.replace("select: greedy", &format!("select: {binding}")),
                Limits::default(),
            )
            .unwrap();
            let unavailable = checked
                .host_failures(&Graphs(|_, _| panic!("inspection loaded a graph")))
                .unwrap();
            let full = checked.resolve(&Graphs(|_, _| {})).unwrap();
            let expected = "components.greedy (host step org.example.choose@1): register a workflow step implementing org.example.choose@1";
            for issue in [
                &unavailable["generate"],
                &full.program("generate").unwrap_err(),
            ] {
                assert!(
                    matches!(issue,Issue::Unavailable(reason) if reason.contains("programs.generate") && reason.contains(expected)),
                    "{issue}"
                );
            }
        }
    }

    #[test]
    fn direct_views_and_typed_expansion_do_not_depend_on_drivers() {
        let p = resolve(CLASSIFY, |_, _| {}).unwrap();
        let (view, plan) = p.projection("classify").unwrap();
        assert_eq!(view.inputs.as_ref().unwrap()["sample"], "features");
        assert_eq!(plan.outputs[0].0, "scores");
        let p = resolve(FORECAST, |_, _| {}).unwrap();
        let plan = p.program("forecast").unwrap();
        let [
            Instruction::Loop {
                setup, carry, body, ..
            },
            Instruction::Invoke { inputs, .. },
            Instruction::Emit { .. },
        ] = &plan.body[..]
        else {
            panic!()
        };
        assert_eq!(inputs[0], Some(carry[0].dest));
        let [Instruction::Branch { results, .. }] = &setup[..] else {
            panic!()
        };
        assert_eq!(plan.types[results[0].1.0].dtype, Dtype::Int64);
        assert!(matches!(
            &body[..],
            [
                Instruction::Invoke { .. },
                Instruction::Emit {
                    mode: Mode::Event,
                    ..
                }
            ]
        ));
        let p = resolve(GENERATE, |_, _| {}).unwrap();
        assert!(p.projection("generate_ids").is_ok());
        assert!(matches!(
            p.interfaces()["complete"],
            Err(Issue::Unavailable(_))
        ));
        let err = resolve(
            &GENERATE.replace("requirement: optional", "requirement: required"),
            |_, _| {},
        )
        .unwrap_err();
        assert!(err.to_string().contains("org.example.completion@1"));
    }

    #[test]
    fn only_public_ports_are_bindable_even_through_function_formals() {
        // A private lowering argument never appears in a component signature.
        // Its spelling carries no semantics when a graph really has that port.
        for name in ["row_selector", "lane", "write_indices"] {
            let direct = CLASSIFY.replace("x: features", &format!("x: features, {name}: features"));
            let err = resolve(&direct, |_, _| {}).unwrap_err();
            assert!(
                matches!(err,Issue::Invalid(ref detail) if detail.contains(name)),
                "{err}"
            );

            let projected = CLASSIFY.replace("sample: features", &format!("sample: {name}"));
            rejects(&projected, name);

            let forwarded = FORECAST
                .replace(
                    "          frame: {dtype:",
                    &format!(
                        "          {name}: {{dtype: int64, shape: []}}\n          frame: {{dtype:"
                    ),
                )
                .replace(
                    "inputs: {frame: current}",
                    &format!("inputs: {{frame: current, {name}: steps}}"),
                );
            let err = resolve(&forwarded, |_, _| {}).unwrap_err();
            assert!(
                matches!(err,Issue::Invalid(ref detail) if detail.contains(name)),
                "{err}"
            );
        }
        let ordinary = CLASSIFY
            .replace(
                "    inputs:\n",
                "    inputs:\n      indices: {dtype: int64, shape: [1]}\n",
            )
            .replace(
                "inputs: {sample: features}",
                "inputs: {sample: features, rows: indices}",
            )
            .replace("x: features", "x: features, row_selector: indices");
        let resolved = resolve(&ordinary, |_, sig| {
            sig.inputs
                .insert("row_selector".into(), tensor(Dtype::Int64, &[1]));
        })
        .unwrap();
        assert_eq!(resolved.projection("classify").unwrap().1.inputs.len(), 2);
    }
    #[test]
    fn speculative_roles_cannot_publish_external_effects() {
        let with_roles = |source: &str, key: &str| {
            let (programs, _) = source.split_once("interfaces:").unwrap();
            format!(
                "{programs}interfaces:\n  attempt:\n    programs: {{propose: {key}, verify: {key}}}\n    contract: pkg.nxrt.speculation@1\n"
            )
        };
        let effect = resolve(&with_roles(CLASSIFY, "predict"), |_, sig| {
            sig.effects.insert("rng".into());
        })
        .unwrap_err();
        let opaque = resolve(&with_roles(GENERATE, "generate"), |_, _| {}).unwrap_err();
        for err in [effect, opaque] {
            assert!(
                err.to_string()
                    .contains("stateless, effect-free step for pkg.nxrt.speculation@1"),
                "{err}"
            );
        }
    }

    #[test]
    fn checks_graph_evidence_and_cross_component_constraints() {
        let err = resolve(GENERATE, |key, s| {
            if key == "decoder" {
                s.state_inputs.get_mut("past").unwrap().successor = None
            }
        })
        .unwrap_err();
        assert!(err.to_string().contains("state.history"));
        let err = resolve(GENERATE, |key, s| {
            if key == "greedy" {
                s.inputs.get_mut("logits").unwrap().shape[0] = Dim::Fixed(11)
            }
        })
        .unwrap_err();
        assert!(err.to_string().contains("step.logits"));
        let err = resolve(FORECAST, |key, s| {
            if key == "model" {
                s.effects.insert("rng".into());
            }
        })
        .unwrap_err();
        assert!(err.to_string().contains("rng"));
        let err = resolve(CLASSIFY, |_, s| {
            s.outputs.clear();
        })
        .unwrap_err();
        assert!(err.to_string().contains("ordinary inputs"));
        let err = resolve(
            &FORECAST.replace(
                "frame: {dtype: float32, shape: [2]}",
                "frame: {dtype: float32, shape: [3]}",
            ),
            |key, s| {
                if key == "model" {
                    s.inputs.get_mut("frame").unwrap().shape[0] = Dim::Symbol("size".into())
                }
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("advance.inputs.frame"));
    }
    #[test]
    fn a_missing_step_only_disables_its_dependents() {
        let mut doc = parse(CLASSIFY, Limits::default())
            .unwrap()
            .document()
            .clone();
        doc.components.insert(
            "text".into(),
            Component::Host {
                host: "org.example.assemble@1".into(),
                parameters: Names::new(),
                slots: Names::new(),
            },
        );
        let mut peer = doc.programs["predict"].clone();
        let Step::Invoke(i) = &mut peer.body[0] else {
            panic!()
        };
        i.component = "text".into();
        doc.programs.insert("peer".into(), peer);
        doc.extensions.insert(
            "org.example.extra@1".into(),
            Extension {
                parameters: Names::new(),
                requirement: Requirement::Optional,
            },
        );
        let p = doc
            .clone()
            .check(Limits::default())
            .unwrap()
            .resolve(&Graphs(|_, _| {}))
            .unwrap();
        assert!(p.projection("classify").is_ok());
        let err = p.program("peer").unwrap_err();
        assert!(
            err.to_string()
                .contains("workflow step implementing org.example.assemble@1")
        );
        doc.extensions
            .get_mut("org.example.extra@1")
            .unwrap()
            .requirement = Requirement::Required;
        assert!(matches!(
            doc.check(Limits::default())
                .unwrap()
                .resolve(&Graphs(|_, _| {})),
            Err(Issue::Unavailable(_))
        ));
    }
}

/// These former workflow rows use explicit v3 contracts. In particular,
/// feedback logits alone confer no generation capability.
#[test]
fn migrated_application_stages_keep_their_graph_and_driver_contracts() {
    use nxrt_metadata::program::{Component, generation};
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let check = |dir: &str, name: &str, graphs: usize, driver: &str| {
        let path = root.join(dir).join(name).join("inference_metadata.json");
        let source =
            fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let checked =
            parse(&source, Limits::default()).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let doc = checked.document();
        assert_eq!(
            doc.components
                .values()
                .filter(|component| matches!(component, Component::Graph { .. }))
                .count(),
            graphs,
            "{name}"
        );
        assert!(
            doc.interfaces
                .values()
                .any(|v| v.contract.as_deref() == Some(driver)),
            "{name} lacks {driver}"
        );
        assert!(
            !doc.interfaces
                .values()
                .any(|v| v.contract.as_deref() == Some(generation::CONTRACT)),
            "{name} acquired a generation interface"
        );
    };
    for (name, graphs, driver) in [
        ("mms", 1, "pkg.nxrt.synthesis.characters@1"),
        ("mnli", 1, "pkg.nxrt.text.entailment@1"),
        ("nanoDecoder", 1, "pkg.nxrt.tensor_feedback@1"),
        ("starlingEncoder", 1, "pkg.nxrt.tensor_feedback@1"),
        ("u2netp", 2, "pkg.nxrt.foreground@1"),
    ] {
        check("mobile/catalog/workflows", name, graphs, driver);
    }
    for name in [
        "speech_wav",
        "speech_wav_mixed_audio",
        "speech_wav_two_adapters",
        "speech_wav_two_audio",
        "speech_pcm_stream",
    ] {
        check(
            "tests/fixtures/programs",
            name,
            1,
            nxrt_metadata::program::audio::CONTRACT,
        );
    }
}

#[test]
fn assistant_graphs_expose_explicit_tensor_entries() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for path in [
        "tests/fixtures/tiny-gemma4-assistant/inference_metadata.yaml",
        "tests/fixtures/tiny-gemma4-assistant-mixed/inference_metadata.yaml",
    ] {
        let source = fs::read_to_string(root.join(path)).unwrap();
        let checked = parse(&source, Limits::default()).unwrap();
        let doc = checked.document();
        assert!(doc.interfaces.is_empty());
        assert_eq!(doc.programs.len(), 2);
        for key in ["target", "assistant"] {
            assert!(doc.components.contains_key(key));
            assert!(doc.programs.contains_key(key));
        }
    }
}

#[test]
fn embedding_binds_token_rows_and_tracks_the_tokenizer_before_preparation() {
    let source = r#"
schema_version: v3
components:
  net: {graph: graph.onnx}
programs:
  rows:
    inputs: {tokens: {dtype: int64, shape: [1, length]}}
    outputs: {vectors: {dtype: float32, shape: [1, length, 8]}}
    body:
    - invoke: {component: net, inputs: {x: tokens}, outputs: {y: result}}
    - emit: {output: vectors, value: result}
interfaces:
  search:
    contract: pkg.nxrt.text.embedding@1
    program: rows
    parameters:
      tokenizer: assets/vocab.json
      add_special: true
      ids: tokens
      hidden: vectors
      input_vocab: 12
      max_tokens: 16
      pooling: mean
      normalize: true
"#;
    let checked = parse(source, Limits::default()).unwrap();
    assert!(checked.assets().contains_key("assets/vocab.json"));
    for (old, new) in [
        ("length, 8", "other, 8"),
        ("max_tokens: 16", "max_tokens: 0"),
        ("pooling: mean", "pooling: rank"),
        ("ids: tokens", "ids: missing"),
        ("hidden: vectors", "hidden: absent"),
        ("assets/vocab.json", "../outside.json"),
        ("float32", "int32"),
    ] {
        assert!(
            parse(&source.replace(old, new), Limits::default()).is_err(),
            "accepted {new}"
        );
    }
}

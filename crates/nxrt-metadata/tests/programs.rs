use nxrt_metadata::program::{Document, Limits, parse};
use std::{fs, path::Path};
const FORECAST: &str = include_str!("../../../specs/inference/examples/forecast.yaml");
const GENERATE: &str = include_str!("../../../specs/inference/examples/generate.yaml");
const CLASSIFY: &str = include_str!("../../../specs/inference/examples/classify.yaml");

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
            files += 1;
            entries += checked.document().programs.len();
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
        (3, 3)
    );
    assert_eq!(
        check_dir(&root.join("../../specs/contracts/examples"), &validator),
        (2, 2)
    );
}

fn rejects(doc: &str, why: &str) {
    let e = parse(doc, Limits::default()).unwrap_err();
    assert!(e.to_string().contains(why), "expected {why}, got {e}");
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
    let cyclic=GENERATE.replace("      - loop:","      - call: {function: org.example.generate@1, components: {step: {component: step, slots: {cache: cache}}, select: select}, inputs: {seed: seed, bound: bound}, outputs: {stream: stream}}\n      - loop:");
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

use std::path::PathBuf;
use std::process::Command;

#[test]
fn validator_cli_accepts_checked_in_conformance_package() {
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/validator_package");
    let output = Command::new(env!("CARGO_BIN_EXE_validate_metadata"))
        .arg(&fixture)
        .output()
        .expect("validator CLI runs");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn validator_cli_fails_closed() {
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/validator_missing_artifact");
    let output = Command::new(env!("CARGO_BIN_EXE_validate_metadata"))
        .arg(fixture)
        .output()
        .expect("validator CLI runs");
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("missing.onnx"));
}

#[test]
fn validator_cli_distinguishes_program_structure_from_artifact_presence() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("inference_metadata.yaml");
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../mobile/native/tests/generation/inference_metadata.yaml");
    let source = std::fs::read_to_string(fixture).unwrap();
    std::fs::write(&path, &source).unwrap();
    let binary = std::fs::canonicalize(env!("CARGO_BIN_EXE_validate_metadata")).unwrap();
    let run = |args: &[&str]| {
        Command::new(&binary)
            .current_dir(root.path())
            .args(args)
            .output()
            .unwrap()
    };
    let bare = run(&["--metadata-only", "--shape", "."]);
    assert!(bare.status.success(), "{bare:?}");
    assert!(String::from_utf8_lossy(&bare.stdout).contains("v3 programs=1, graphs=1, assets=2"));
    for leaf in ["head.onnx.textproto", "dialog.jinja", "text.json"] {
        let missing = run(&["inference_metadata.yaml"]);
        assert!(!missing.status.success());
        assert!(
            String::from_utf8_lossy(&missing.stderr).contains(leaf),
            "{missing:?}"
        );
        std::fs::write(root.path().join(leaf), b"fixture").unwrap();
    }
    assert!(run(&["."]).status.success());
    assert!(run(&["inference_metadata.yaml"]).status.success());
    std::fs::write(
        &path,
        source.replace("head.onnx.textproto", "../escape.onnx"),
    )
    .unwrap();
    assert!(!run(&["--metadata-only", "."]).status.success());
}

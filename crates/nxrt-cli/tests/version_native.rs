//! Version inspection must work without resolving an external runtime.
#[test]
fn version_reports_built_in_providers_without_ort() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_nxrt"))
        .arg("version")
        .env("ONNX_GENAI_ORT_LIB", "/missing/nxrt-version/onnxruntime")
        .env("ORT_DYLIB_PATH", "/missing/nxrt-version/onnxruntime")
        .output()
        .expect("run nxrt version");
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let providers = if cfg!(feature = "native-cuda") {
        "cpu, cuda"
    } else {
        "cpu"
    };
    assert_eq!(
        stdout.lines().nth(1),
        Some(format!("built-in Native execution providers: {providers}").as_str())
    );
    for log in [
        &stdout,
        &String::from_utf8_lossy(&output.stderr).into_owned(),
    ] {
        let lower = log.to_ascii_lowercase();
        assert!(
            !lower.contains("onnxruntime") && !lower.contains("onnx runtime"),
            "{log}"
        );
    }
}

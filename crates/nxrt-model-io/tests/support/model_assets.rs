fn copy_directory(source: &Path, destination: &Path) {
    fs::create_dir_all(destination).unwrap();
    for entry in fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        let source_path = entry.path();
        let destination_path = destination.join(entry.file_name());
        if source_path.is_dir() {
            copy_directory(&source_path, &destination_path);
        } else {
            fs::copy(source_path, destination_path).unwrap();
        }
    }
}
fn staged_pipeline(name: &str, location: &str) -> (tempfile::TempDir, PathBuf) {
    let (temp, root) = staged_legacy_pipeline(name);
    let mut metadata = fs::read_to_string(root.join("inference_metadata.yaml"))
        .unwrap()
        .replace("\r\n", "\n");
    let artifact = format!("    artifacts:\n    - location: {location}\n");
    const TOKENIZER_NEEDLE: &str = "    byte_level: true\n";
    assert!(
        metadata.contains(TOKENIZER_NEEDLE),
        "tokenizer fixture must contain the insertion point"
    );
    metadata = metadata.replacen(
        TOKENIZER_NEEDLE,
        &format!("    byte_level: true\n{artifact}"),
        1,
    );
    fs::write(root.join("inference_metadata.yaml"), metadata).unwrap();
    (temp, root)
}
fn staged_legacy_pipeline(name: &str) -> (tempfile::TempDir, PathBuf) {
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/static_cache");
    // Keep the parent private too. The escape test writes a sibling file.
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join(name);
    copy_directory(&source, &root);
    (temp, root)
}
fn write_tokenizer(root: &Path, location: &str, bytes: &[u8]) {
    let path = root.join(location);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

//! Image service tests exercise application role binding separately from
//! the tensor-only converter. Share the final graphs without publishing two
//! competing declarations in the same package.
use std::path::Path;

pub fn package() -> tempfile::TempDir {
    fn copy_graphs(root: &Path, out: &Path) {
        std::fs::create_dir_all(out).unwrap();
        for item in std::fs::read_dir(root).unwrap() {
            let item = item.unwrap();
            let name = item.file_name();
            let target = out.join(&name);
            if item.path().is_dir() {
                copy_graphs(&item.path(), &target);
            } else if name == "tokenizer.json"
                || item.path().extension().is_some_and(|e| e == "textproto")
            {
                std::fs::copy(item.path(), target).unwrap();
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/comfyui_workflows");
    let out = tempfile::tempdir().unwrap();
    copy_graphs(&root.join("txt2img_sd15"), out.path());
    std::fs::copy(
        root.join("image_request_roles.yaml"),
        out.path().join("inference_metadata.yaml"),
    )
    .unwrap();
    out
}

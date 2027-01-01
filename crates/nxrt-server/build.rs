#[cfg(not(feature = "web-ui"))]
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
}

#[cfg(feature = "web-ui")]
use std::{
    env, fs,
    path::{Path, PathBuf},
};

#[cfg(feature = "web-ui")]
fn files(dir: &Path, output: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read vendored Llama Chat assets") {
        let path = entry.expect("read asset entry").path();
        if path.is_dir() {
            files(&path, output);
        } else {
            output.push(path);
        }
    }
}

#[cfg(feature = "web-ui")]
fn main() {
    use flate2::{Compression, write::GzEncoder};
    use std::io::Write;
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("build output directory"));
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest directory"))
        .join("vendor/llama-chat/assets");
    println!("cargo:rerun-if-changed={}", root.display());
    let mut assets = Vec::new();
    files(&root, &mut assets);
    assets.sort();
    let mut source =
        String::from("pub(super) fn asset(path: &str) -> Option<&'static [u8]> { match path {\n");
    for (id, path) in assets.into_iter().enumerate() {
        let relative = path
            .strip_prefix(&root)
            .expect("asset under root")
            .to_str()
            .expect("UTF-8 asset path")
            .replace('\\', "/");
        // Store only one representation. The decoder handles identity clients.
        let mut gzip = GzEncoder::new(Vec::new(), Compression::best());
        gzip.write_all(&fs::read(&path).expect("read UI asset"))
            .expect("compress UI asset");
        fs::write(
            out.join(format!("{id}.gz")),
            gzip.finish().expect("finish UI asset"),
        )
        .expect("write compressed UI asset");
        source.push_str(&format!(
            "{relative:?} => Some(include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{id}.gz\"))),\n"
        ));
    }
    source.push_str("_ => None, } }\n");
    fs::write(out.join("llama_chat_assets.rs"), source).expect("write embedded asset manifest");
}

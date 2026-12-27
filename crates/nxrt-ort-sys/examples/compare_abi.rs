//! Produce a review candidate from the pinned headers. Never edit the shipped source.
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if !cfg!(all(unix, target_pointer_width = "64")) {
        return Err("generate the canonical ABI diff on a 64-bit Unix host with libclang".into());
    }
    let include = Path::new(env!("CARGO_MANIFEST_DIR")).join("third_party/onnxruntime/include");
    let header = std::fs::read_to_string(include.join("onnxruntime_c_api.h"))?;
    // Preserve the path typedef through clang so Windows can use wide paths.
    // Keep all ordinary C strings narrow, including on Windows.
    let path_macro = "#define ORTCHAR_T char";
    if header.matches(path_macro).count() != 1 {
        return Err(
            "ORTCHAR_T changed in the pinned header. Review path encoding before upgrading".into(),
        );
    }
    let header = header.replace(
        path_macro,
        "typedef char NxrtPathChar;\n#define ORTCHAR_T NxrtPathChar",
    );
    let raw = bindgen::Builder::default()
        .header_contents("nxrt_abi.h", &header)
        .clang_arg(format!("-I{}", include.display()))
        .allowlist_function("Ort.*")
        .allowlist_type("Ort.*")
        .allowlist_var("ORT_.*")
        .blocklist_function("OrtGetApiBase")
        .blocklist_type("NxrtPathChar")
        .generate_comments(false)
        .disable_header_comment()
        .derive_default(true)
        .prepend_enum_name(false)
        .generate()?
        .to_string();

    println!("// NXRT plugin ABI. Derived from Microsoft ONNX Runtime (see LICENSE-ONNXRUNTIME).");
    println!("use super::{{NxrtPathChar, NxrtUnsignedEnum}};");
    let mut lines = raw.lines();
    while let Some(line) = lines.next() {
        // bindgen 0.73 stopped deriving Copy and Clone for forward declarations.
        // Preserve the published Rust traits only for empty Ort handle markers.
        // A real definition must still appear in the ABI diff.
        if line == "#[derive(Debug)]" && is_opaque_handle(lines.clone()) {
            println!("#[derive(Debug, Copy, Clone)]");
            continue;
        }
        if line.starts_with("pub type ") && line.ends_with(" = ::std::os::raw::c_uint;") {
            println!(
                "{}",
                line.replace("::std::os::raw::c_uint", "NxrtUnsignedEnum")
            );
        } else {
            // Bindgen emits layout assertions for the generation host.
            if line.starts_with("const _: () =") {
                println!("#[cfg(target_pointer_width = \"64\")]");
            }
            println!("{line}");
        }
    }
    Ok(())
}

fn is_opaque_handle(mut lines: std::str::Lines<'_>) -> bool {
    lines
        .next()
        .is_some_and(|line| line.starts_with("pub struct Ort") && line.ends_with(" {"))
        && lines.next() == Some("    _unused: [u8; 0],")
        && lines.next() == Some("}")
}

#[test]
fn only_forward_declarations_keep_the_handle_derives() {
    assert!(is_opaque_handle(
        "pub struct OrtEnv {\n    _unused: [u8; 0],\n}".lines()
    ));
    assert!(!is_opaque_handle(
        "pub struct OrtEnv {\n    _unused: [u8; 0],\n    pub field: u32,\n}".lines()
    ));
    assert!(!is_opaque_handle(
        "pub struct OrtApi {\n    pub field: u32,\n}".lines()
    ));
}

use std::{env, path::Path};

fn main() {
    let target = env::var("CARGO_CFG_TARGET_OS");
    if target.as_deref() == Ok("android") {
        // Cover the cdylib and on-device test executables, including NDK r27.
        println!("cargo:rustc-link-arg=-Wl,-z,max-page-size=16384");
    }
    if target.as_deref() != Ok("emscripten") {
        return;
    }

    let exports = "native/emscripten/plugin.exports.json";
    println!("cargo:rerun-if-changed={exports}");
    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR").expect("Cargo sets CARGO_MANIFEST_DIR");
    let path = Path::new(&manifest_dir).join(exports);
    // Keep host Session symbols out of dynamic provider lookup. Resolving a
    // host Rust call against the side module inserts a JavaScript trampoline,
    // which cannot be crossed when JSPI suspends for a WebGPU readback.
    println!("cargo:rustc-cdylib-link-arg=-sSIDE_MODULE=2");
    println!(
        "cargo:rustc-cdylib-link-arg=-sEXPORTED_FUNCTIONS=@{}",
        path.display()
    );
}

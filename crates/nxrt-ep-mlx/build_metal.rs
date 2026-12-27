use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn metal_sdk() -> String {
    env::var("SDKROOT")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "macosx".to_string())
}

fn macos_min_flag() -> Option<String> {
    env::var("MACOSX_DEPLOYMENT_TARGET")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|ver| format!("-mmacosx-version-min={ver}"))
}

enum ShaderTarget {
    Baseline,
    Nax,
}

// A sandboxed Bazel action cannot repair a stale global Clang module.
// Use the same build-local cache and target for a probe and its shaders.
fn metal_compiler(out: &Path, target: ShaderTarget) -> Command {
    let mut cmd = Command::new("xcrun");
    cmd.args(["-sdk", &metal_sdk(), "metal"]);
    let mut cache = std::ffi::OsString::from("-fmodules-cache-path=");
    cache.push(out.join("metal-modules"));
    cmd.arg(cache);
    match target {
        ShaderTarget::Baseline => {
            if let Some(flag) = macos_min_flag() {
                cmd.arg(flag);
            }
        }
        ShaderTarget::Nax => {
            // Match nxrt_mlx_device_info's availability check. Older targets
            // accept Metal 4 but lay out transposed cooperative RHS tiles
            // differently, silently dropping K terms in packed projections.
            cmd.args(["-std=metal4.0", "-mmacosx-version-min=26.2"]);
        }
    }
    cmd
}

fn probe_metal4_nax(out: &Path) -> bool {
    let mut cmd = metal_compiler(out, ShaderTarget::Nax);
    cmd.args(["-x", "metal", "-fsyntax-only"]);
    cmd.arg("src/metal/probe.metal")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

fn compile_metallib(out: &Path, source: &str, stem: &str, target: ShaderTarget) {
    let sdk = metal_sdk();
    let source = Path::new(source);
    let air = out.join(format!("{stem}.air"));
    let lib = out.join(format!("{stem}.metallib"));
    let mut compile_cmd = metal_compiler(out, target);
    compile_cmd.arg("-c");
    compile_cmd.args(["-O3", "-fno-fast-math"]);
    let compile = compile_cmd
        .arg("-o")
        .arg(&air)
        .arg(source)
        .status()
        .expect("xcrun metal failed to launch");
    assert!(compile.success(), "{stem} Metal compilation failed");
    let link = Command::new("xcrun")
        .args(["-sdk", &sdk, "metallib", "-o"])
        .arg(&lib)
        .arg(&air)
        .status()
        .expect("xcrun metallib failed to launch");
    assert!(link.success(), "{stem} metallib link failed");
}

pub fn build() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let mlx = env::var("MLX_PREFIX").expect("MLX_PREFIX is required. Run crates/nxrt-ep-mlx/scripts/setup_mlx.sh and set MLX_PREFIX to its install directory.");
    println!("cargo:rerun-if-env-changed=MLX_PREFIX");
    println!("cargo:rerun-if-changed=wrapper_resources.h");
    let include = PathBuf::from("../nxrt-ep-api/include");
    for header in ["nxrt_native_arena.h", "nxrt_input_backing.h"] {
        let path = include.join(header);
        assert!(
            path.is_file(),
            "NXRT is missing {}; select the complete current nxrt EP SDK",
            path.display()
        );
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let allocator_header = PathBuf::from(&mlx).join("include/mlx/allocator.h");
    let allocator_api = std::fs::read_to_string(&allocator_header).unwrap_or_else(|error| {
            panic!("cannot read scoped MLX allocator header {}: {error}; run scripts/setup_mlx.sh and select its complete prefix", allocator_header.display())
        });
    assert!(
        allocator_api.contains("class MLX_API ScopedAllocator"),
        "NXRT requires the patched MLX scoped allocator; run scripts/setup_mlx.sh and use its MLX_PREFIX rather than an unpatched system MLX"
    );
    println!("cargo:rerun-if-changed={}", allocator_header.display());
    bindgen::Builder::default()
        .header("wrapper_resources.h")
        .wrap_unsafe_ops(true)
        .blocklist_type("Ort.*")
        .clang_arg(format!("-I{}", include.display()))
        .allowlist_type("Nxrt.*")
        .allowlist_function("Nxrt.*")
        .allowlist_function("nxrt_.*")
        .allowlist_var("NXRT_.*")
        .generate()
        .expect("NXRT resource bindgen failed")
        .write_to_file(out.join("resources.rs"))
        .unwrap();
    println!("cargo:rerun-if-changed=src/metal");
    println!("cargo:rerun-if-env-changed=SDKROOT");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    println!("cargo:rustc-check-cfg=cfg(has_metal4_nax)");
    compile_metallib(
        &out,
        "src/metal/paged_ssm/gdn_direct.metal",
        "gdn_direct",
        ShaderTarget::Baseline,
    );
    let has_metal4_nax = probe_metal4_nax(&out);
    if has_metal4_nax {
        compile_metallib(
            &out,
            "src/metal/paged_attention/paged_attention_int8_nax.metal",
            "int8_paged_nax",
            ShaderTarget::Nax,
        );
        compile_metallib(
            &out,
            "src/metal/matmul/nax_matmul.metal",
            "nax_matmul",
            ShaderTarget::Nax,
        );
        println!("cargo:rustc-cfg=has_metal4_nax");
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,{mlx}/lib");
}

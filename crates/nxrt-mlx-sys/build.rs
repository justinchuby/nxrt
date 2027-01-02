fn main() {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if std::env::var("TARGET").as_deref() == Ok("aarch64-apple-darwin") {
        use std::{env, path::PathBuf};
        let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
        let mlx = env::var("MLX_PREFIX").expect(
            "Set MLX_PREFIX to the SDK installed by crates/nxrt-ep-mlx/scripts/setup_mlx.sh",
        );
        println!("cargo:rerun-if-env-changed=MLX_PREFIX");
        println!("cargo:rerun-if-changed={mlx}/include/mlx");
        println!("cargo:rerun-if-changed=native");
        bindgen::Builder::default()
            .header("native/primitive.h")
            .clang_arg(format!("-I{mlx}/include"))
            .allowlist_function("mlx_.*")
            .allowlist_function("_mlx_array_is_available")
            .allowlist_function("_mlx_array_is_row_contiguous")
            .allowlist_type("mlx_.*")
            .allowlist_function("nxrt_mlx_.*")
            .allowlist_var("MLX_.*")
            .wrap_unsafe_ops(true)
            .generate()
            .expect("mlx-c bindgen failed")
            .write_to_file(out.join("mlx.rs"))
            .unwrap();

        // The Release SDK's C++ Allocator layout omits debug tracking fields.
        // Keep that ABI in Rust debug/test builds as well.
        cc::Build::new()
            .cpp(true)
            .define("NDEBUG", None)
            .file("native/allocator.mm")
            .flag("-isystem")
            .flag(format!("{mlx}/include"))
            .flag("-std=c++20")
            .flag("-fobjc-arc")
            .flag("-fobjc-arc-exceptions")
            .compile("nxrt_mlx_allocator");
        if env::var_os("CARGO_FEATURE_COMPLETION_TEST_PROBE").is_some() {
            println!("cargo:rerun-if-changed=native/completion_probe.mm");
            println!("cargo:rerun-if-changed=native/storage_contract.cpp");
            cc::Build::new()
                .cpp(true)
                .define("NDEBUG", None)
                .file("native/completion_probe.mm")
                .file("native/storage_contract.cpp")
                .flag("-isystem")
                .flag(format!("{mlx}/include"))
                .flag("-isystem")
                .flag(format!("{mlx}/include/metal_cpp"))
                .flag("-std=c++20")
                .flag("-fobjc-arc")
                .flag("-fobjc-arc-exceptions")
                .compile("nxrt_mlx_completion_probe");
        }

        cc::Build::new()
            .cpp(true)
            .define("NDEBUG", None)
            .std("c++20")
            .file("native/primitive.cpp")
            .flag("-isystem")
            .flag(format!("{mlx}/include"))
            .flag("-isystem")
            .flag(format!("{mlx}/include/metal_cpp"))
            .compile("nxrt_mlx_primitive");
        println!("cargo:rustc-link-search=native={mlx}/lib");
        println!("cargo:rustc-link-lib=dylib=mlxc");
        println!("cargo:rustc-link-lib=dylib=mlx");
        for fw in ["Metal", "Foundation", "QuartzCore", "Accelerate"] {
            println!("cargo:rustc-link-lib=framework={fw}");
        }
        println!("cargo:rustc-link-arg=-Wl,-rpath,{mlx}/lib");
    }
}

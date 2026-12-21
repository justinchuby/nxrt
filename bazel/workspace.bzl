"""Build the workspace targets using Cargo's resolved features."""

load("@crates//:crates.bzl", "aliases", "all_crate_deps", "crate_edition")
load("@rules_rust//rust:defs.bzl", "rust_binary", "rust_library", "rust_shared_library", "rust_static_library")
load(":packages.bzl", "PACKAGES")
load(":rust.bzl", "crate_tests")

def _flags(name):
    if name in ["nxrt-python", "onnx-std-python"]:
        return select({":macos": ["-Clink-arg=-Wl,-undefined,dynamic_lookup"], "//conditions:default": []})
    if name == "nxrt-ep-cpu":
        # Match the per-package release override in Cargo.toml.
        return select({":release": ["-Ccodegen-units=1"], "//conditions:default": []})
    return []

def _label(name):
    return ":" + (name + "-lib" if name in ["nxrt", "nxrt-router"] else name)

def _declare(name, spec):
    path = spec["path"]
    edges = spec["deps"]
    deps = [_label(d) for d in edges.get("common", [])]
    for platform in ["apple", "linux"]:
        if platform in edges:
            deps += select({":" + platform: [_label(d) for d in edges[platform]], "//conditions:default": []})
    scripts = {
        "nxrt-ir": [":onnx-proto"],
        "nxrt-cpuinfo": [":cpuinfo-build"],
        "nxrt-server": [":server-assets"],
        "nxrt-ep-mlx": [":mlx-build"],
        "nxrt-mlx-sys": [":mlx-sys-build"],
    }
    deps += scripts.get(name, [])
    external = all_crate_deps(package_name = path, normal = True)

    # xtask launches Cargo at runtime from the checkout. Never bake in
    # the temporary execution root of the compiler action.
    env = {"CARGO_MANIFEST_DIR": "$${pwd}/" + path, "CARGO": "cargo"}
    if name == "xtask":
        env["CARGO_MANIFEST_DIR"] = "./" + path
    attrs = dict(
        rustc_flags = _flags(name),
        rustc_env = env,
        tags = ["manual"] if name in ["nxrt-ep-mlx", "nxrt-mlx-sys"] else [],
        crate_features = spec["features"],
        proc_macro_deps = all_crate_deps(package_name = path, proc_macro = True),
        aliases = {":nxrt-ane-bindings": "ane"} if name == "nxrt-ep-ane" else aliases(package_name = path),
        version = spec["version"],
        edition = crate_edition(package_name = path),
    )
    if "lib" in spec:
        extra = native.glob([path + "/fixtures/*.txt"]) if name == "nxrt-einsum-conformance" else []
        options = dict(
            crate_name = spec["lib"],
            crate_root = spec["src"],
            srcs = native.glob([path + "/src/**/*.rs"]),
            compile_data = extra + native.glob([path + "/src/**", path + "/schemas/**", path + "/Cargo.toml", path + "/README.md", path + "/vendor/llama-chat/assets/**"], allow_empty = True, exclude = [path + "/src/**/*.rs"]),
            deps = deps + external,
            **attrs,
        )
        if "lib" in spec["types"] or "rlib" in spec["types"]:
            lib = _label(name)[1:]
            rust_library(name = lib, testonly = name in ["nxrt-einsum-conformance", "nxrt-paged-attention-conformance"], **options)
            crate_tests(name, path, lib, options)
        if "cdylib" in spec["types"]:
            rust_shared_library(name = name if spec["types"] == ["cdylib"] else name + "-shared", **options)
        if "staticlib" in spec["types"]:
            rust_static_library(name = name + "-static", **options)
        deps = deps + [_label(name)]
    for binary, src in spec.get("bins", {}).items():
        rust_binary(
            name = binary if name != "nxrt-server" else "nxrt-server-bin",
            crate_name = binary.replace("-", "_"),
            crate_root = src,
            srcs = native.glob([path + "/src/**/*.rs"]),
            deps = deps + external,
            **attrs,
        )

def workspace_crates():
    """Declare all default library and binary targets from Cargo metadata."""
    for name, spec in PACKAGES.items():
        _declare(name, spec)

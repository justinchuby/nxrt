"""Cargo-style suites that can run with declared inputs in a Bazel sandbox."""

load("@crates//:crates.bzl", "all_crate_deps")
load("@rules_rust//rust:defs.bzl", "rust_library", "rust_test")

_SUITES = [
    "nxrt-runtime-config",
    "nxrt-cuda-version-guard",
    "nxrt-dlpack",
    "nxrt-operator-selection",
    "nxrt-memory-api",
    "nxrt-memory-governor",
    "nxrt-kv",
    "nxrt-protocol-trace",
    "nxrt-scheduler",
    "nxrt-router",
    "nxrt-ir",
    "nxrt-shape-inference",
    "nxrt-memory",
    "nxrt-cost-model",
    "nxrt-quantization",
]

def crate_tests(name, package, lib, options):
    """Reuse the production crate graph, adding test-only dependencies where needed.

    Args:
        name: Cargo package name.
        package: Directory containing the manifest.
        lib: Bazel library target name.
        options: Library attributes for test-specific variants.
    """
    if name not in _SUITES:
        return
    deps = options["deps"]
    edition = options["edition"]
    macros = options["proc_macro_deps"]
    dev = name in ["nxrt-kv", "nxrt-protocol-trace", "nxrt-scheduler", "nxrt-router"]
    fixtures = native.glob([package + "/tests/fixtures/patterns/*.ortpattern"]) if name == "nxrt-ir" else []
    integration_deps = [":nxrt-einsum-conformance"] if name in ["nxrt-ir", "nxrt-shape-inference"] else []

    # Only test consumers should link the protocol replay checker.
    if name in ["nxrt-scheduler", "nxrt-protocol-trace"]:
        lib = name + "-conformance"
        variant = dict(options)
        if name == "nxrt-scheduler":
            deps = [":nxrt-protocol-trace-conformance" if d == ":nxrt-protocol-trace" else d for d in deps]
            variant["deps"] = deps
        else:
            variant["crate_features"] = options["crate_features"] + ["conformance"]
        rust_library(name = lib, testonly = True, **variant)

    extra = all_crate_deps(package_name = package, normal_dev = True) if dev else []
    if name != "nxrt-memory":
        rust_test(
            name = name + "-test",
            size = "small",
            crate = ":" + lib,
            deps = extra,
        )

    tests = package + "/tests/"
    for root in native.glob([tests + "*.rs", tests + "*/main.rs"], allow_empty = True):
        directory = root.removesuffix("/main.rs")
        nested = directory != root
        suite = directory.removeprefix(tests).removesuffix(".rs")
        rust_test(
            name = name + "-" + suite,
            size = "small",
            srcs = native.glob([directory + "/**/*.rs"]) if nested else [root],
            crate_root = root,
            compile_data = fixtures,
            edition = edition,
            deps = [":" + lib] + integration_deps + deps + extra,
            proc_macro_deps = macros,
        )

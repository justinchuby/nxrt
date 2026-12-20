"""Native Rust targets for the Cargo workspace, one action per crate."""

load("@crates//:crates.bzl", "all_crate_deps", "crate_edition")
load("@rules_rust//rust:defs.bzl", "rust_binary", "rust_library", "rust_test")

def nxrt_crate(
        name,
        deps = [],
        binary = False,
        dev = False,
        unit = True,
        test_deps = None,
        test_features = [],
        integration_deps = [],
        fixtures = []):
    """Declare a workspace library and discover Cargo-style integration suites.

    Args:
        name: Cargo package under crates/.
        deps: Workspace dependencies and build script, if any.
        binary: Also build src/main.rs.
        dev: Include external dev dependencies (skip benchmark-only dependencies).
        unit: Compile the library test harness.
        test_deps: Replacement workspace dependencies for the test library.
        test_features: Additional Cargo features for the test library only.
        integration_deps: Extra test libraries used by integration suites.
        fixtures: Files included at compile time by integration tests.
    """
    package = "crates/" + name
    edition = crate_edition(package_name = package)
    external = all_crate_deps(package_name = package, normal = True)
    macros = all_crate_deps(package_name = package, proc_macro = True)
    lib = name + "-lib" if binary else name
    crate_name = name.replace("-", "_")
    library = dict(
        srcs = native.glob([package + "/src/**/*.rs"], exclude = [package + "/src/main.rs"]),
        crate_name = crate_name,
        crate_root = package + "/src/lib.rs",
        edition = edition,
        proc_macro_deps = macros,
    )
    rust_library(
        name = lib,
        deps = deps + external,
        **library,
    )
    if binary:
        rust_binary(
            name = name,
            srcs = [package + "/src/main.rs"],
            crate_name = crate_name,
            edition = edition,
            deps = [":" + lib] + deps + external,
            proc_macro_deps = macros,
        )

    # Cargo unifies features for test dependencies. Build the replay checker
    # and its consumers separately so production never links the checker.
    if test_deps != None:
        deps = test_deps
    if test_features or test_deps != None:
        lib = name + "-conformance"
        rust_library(
            name = lib,
            testonly = True,
            crate_features = test_features,
            deps = deps + external,
            **library,
        )

    extra = all_crate_deps(package_name = package, normal_dev = True) if dev else []
    if unit:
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
            deps = [":" + lib] + integration_deps + deps + external + extra,
            proc_macro_deps = macros,
        )

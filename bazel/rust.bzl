"""Workspace crate attributes and the Cargo tests generated from the inventory."""

load("@crates//:crates.bzl", "aliases", "all_crate_deps", "crate_edition")
load("@rules_rust//rust:defs.bzl", "rust_test")
load(":packages.bzl", "PACKAGES", "TEST_CONFIGS")

# Build script outputs that Cargo would hand to these libraries.
_SCRIPTS = {
    "nxrt-ir": [":onnx-proto"],
    "nxrt-server": [":server-assets"],
    "nxrt-ep-mlx": [":mlx-build"],
    "nxrt-mlx-sys": [":mlx-sys-build"],
}

# Tests that BUILD.bazel wraps to stage real model files, or that are opt-in.
_MANUAL = {
    "nxrt-cli": ["prompt_e2e"],
    "nxrt-engine": ["native_speculative_driver"],
    "onnx-gguf-importer": ["modern_gguf_architectures"],
}

# Tests that assert Cargo's own layout or the user's profile, which a Bazel
# test does not have. Keyed by Bazel test target.
_SKIPPED = {
    "nxrt-ep-cuda-test": ["kernel_cache::tests::the_windows_cache_root_is_machine_local"],
    "nxrt-ort-testkit-test": ["tests::derived_target_dir_is_an_actual_cargo_target_root"],
}

_IGNORED = ["target/**", "**/__pycache__/**", "**/node_modules/**"]

# rstest resolves the workspace with `$CARGO locate-project`, which actions
# cannot run. Without CARGO it reads the package manifest instead.
_WITHOUT_CARGO = ["nxrt-toktrie-hf-tokenizers"]

def _flags(name):
    if name in ["nxrt-python", "onnx-std-python"]:
        return select({":macos": ["-Clink-arg=-Wl,-undefined,dynamic_lookup"], "//conditions:default": []})
    if name == "nxrt-ep-cpu":
        # Match the per-package release override in Cargo.toml.
        return select({":release": ["-Ccodegen-units=1"], "//conditions:default": []})
    return []

def label(name, config = None):
    """Return the library label of a workspace crate.

    Args:
        name: Cargo package name.
        config: Test configuration from TEST_CONFIGS, or None for the default build.
    """
    if config and name in TEST_CONFIGS[config]["variants"]:
        return ":{}.{}-tests".format(name, config)
    return ":" + (name + "-lib" if name in ["nxrt", "nxrt-router"] else name)

def _library_target(name):
    spec = PACKAGES.get(name, {})
    types = spec.get("types", [])
    return "lib" in spec and ("lib" in types or "rlib" in types or types == ["cdylib"])

def bin_label(_package, binary):
    """Return the label of a Cargo binary, suffixed when a library target has its name."""
    return ":{}-bin".format(binary) if _library_target(binary) and label(binary) == ":" + binary else ":" + binary

def _by_platform(edges, convert = lambda d: d):
    deps = [convert(d) for d in edges.get("common", [])]
    for platform in ["apple", "linux"]:
        if platform in edges:
            deps += select({":" + platform: [convert(d) for d in edges[platform]], "//conditions:default": []})
    return deps

def _platform_deps(edges, config):
    return _by_platform(edges, lambda d: label(d, config))

def requires(config):
    """Skip a target unless `--//bazel:features` enables its configuration's features.

    Args:
        config: Test configuration from TEST_CONFIGS, or None.
    """
    compatible = []
    for feature in TEST_CONFIGS[config].get("features", []) if config else []:
        compatible += select({
            ":features/" + feature: [],
            "//conditions:default": ["@platforms//:incompatible"],
        })
    return compatible

def crate_options(name, spec, config = None):
    """Compiler attributes shared by a package's libraries, binaries and tests.

    Args:
        name: Cargo package name.
        spec: The package entry from PACKAGES.
        config: Test configuration from TEST_CONFIGS, or None.
    """
    path = spec["path"]
    resolved = TEST_CONFIGS[config] if config else {}
    extra = resolved.get("extra", {}).get(name, [])

    if name == "nxrt-ep-cpu":
        extra = extra + select({
            ":cpu_scalar_fallback": ["scalar-fallback"],
            "//conditions:default": [],
        })

    # Optional dependencies that the configuration's features enable.
    enabled = _platform_deps(resolved.get("deps", {}).get(name, {}), config)
    enabled += _by_platform(resolved.get("crates", {}).get(name, {}))

    # xtask launches Cargo at runtime from the checkout. Never bake in
    # the temporary execution root of the compiler action.
    env = {"CARGO_MANIFEST_DIR": "$${pwd}/" + path, "CARGO": "cargo"}
    if name == "xtask":
        env["CARGO_MANIFEST_DIR"] = "./" + path
    return dict(
        rustc_flags = _flags(name),
        rustc_env = env,
        crate_features = spec["features"] + extra,
        proc_macro_deps = all_crate_deps(package_name = path, proc_macro = True),
        aliases = {":nxrt-ane-bindings": "ane"} if name == "nxrt-ep-ane" else aliases(package_name = path),
        version = spec["version"],
        edition = crate_edition(package_name = path),
        deps = _platform_deps(spec["deps"], config) + enabled + _SCRIPTS.get(name, []) + all_crate_deps(package_name = path, normal = True),
    )

def _shared_library_file_impl(ctx):
    files = [f for f in ctx.files.library if f.extension in ["dll", "dylib", "so"]]
    if len(files) != 1:
        fail("Expected one loadable library from {}, got {}.".format(ctx.attr.library.label, files))
    return [DefaultInfo(files = depset(files), runfiles = ctx.runfiles(files = files))]

# Windows shared libraries also produce an import library. Tests need the DLL.
shared_library_file = rule(
    implementation = _shared_library_file_impl,
    attrs = {"library": attr.label(mandatory = True)},
)

def _shared_label(name):
    return ":{}-cdylib".format(name)

def _test_transition_impl(settings, _attr):
    # compilation_mode arrives as an enum, not a string.
    if str(settings["//command_line_option:compilation_mode"]) == "opt":
        return {"//bazel:single_codegen_unit": False}

    # Keep the configuration, and its output paths, of `bazel build`.
    return {"//bazel:single_codegen_unit": settings["//bazel:single_codegen_unit"]}

# Tests skip the release-only single codegen unit even under `-c opt`.
_test_transition = transition(
    implementation = _test_transition_impl,
    inputs = ["//command_line_option:compilation_mode", "//bazel:single_codegen_unit"],
    outputs = ["//bazel:single_codegen_unit"],
)

def _cargo_test_impl(ctx):
    test = ctx.attr.test[0]
    binary = test[DefaultInfo].files_to_run.executable
    windows = ctx.target_platform_has_constraint(ctx.attr._windows[platform_common.ConstraintValueInfo])
    if windows:
        launcher = ctx.actions.declare_file(ctx.label.name + ".bat")
        content = "\r\n".join([
            "@echo off",
            "setlocal",
            'set "NXRT_BAZEL_TEST=%CD%\\{}"'.format(binary.short_path.replace("/", "\\")),
            'cd /d "{}" || exit /b 1'.format(ctx.attr.directory.replace("/", "\\")),
            '"%NXRT_BAZEL_TEST%" %*',
            "exit /b %ERRORLEVEL%",
            "",
        ])
    else:
        launcher = ctx.actions.declare_file(ctx.label.name + ".sh")
        content = "\n".join([
            "#!/usr/bin/env bash",
            'test="$PWD/{}"'.format(binary.short_path),
            'cd "{}" || exit 1'.format(ctx.attr.directory),
            'exec "$test" "$@"',
            "",
        ])
    ctx.actions.write(launcher, content, is_executable = True)
    runfiles = ctx.runfiles(files = [binary]).merge(test[DefaultInfo].default_runfiles)
    providers = [DefaultInfo(executable = launcher, runfiles = runfiles)]
    if RunEnvironmentInfo in test:
        providers.append(test[RunEnvironmentInfo])
    return providers

# Cargo runs each test from its package directory. Do the same inside the
# runfiles tree, where the package and its declared data mirror the checkout.
cargo_test = rule(
    implementation = _cargo_test_impl,
    test = True,
    attrs = {
        "test": attr.label(mandatory = True, cfg = _test_transition),
        "directory": attr.string(mandatory = True),
        "_windows": attr.label(default = "@platforms//os:windows"),
    },
)

def crate_tests(name, spec, library):
    """Declare Cargo's unit, binary and integration tests for one package.

    As with Cargo, `CARGO_MANIFEST_DIR` is the absolute source directory. Its
    files are declared as data so that edits rerun the tests. Dev-dependencies that
    enable features rebuild the affected workspace libraries, as in
    `cargo test -p <name>`.

    Args:
        name: Cargo package name.
        spec: The package entry from PACKAGES.
        library: Library attributes in the package's test configuration, or None.
    """
    test = spec.get("test", {})
    config = test.get("config")
    path = spec["path"]
    tags = test.get("tags", [])
    manual = _MANUAL.get(name, [])
    files = native.glob([path + "/**"], exclude = [path + "/" + p for p in _IGNORED])

    # Checked-in paths outside the package that its sources name.
    shared = native.glob(test.get("data", []), allow_empty = True)
    data = files + shared
    external_dev = all_crate_deps(package_name = path, normal_dev = True)
    macros = all_crate_deps(package_name = path, proc_macro_dev = True)
    renamed = aliases(package_name = path, normal_dev = True)
    env = {"CARGO_PKG_NAME": name}

    # Hand tests prebuilt plugin cdylibs instead of a nested `cargo build`.
    plugins = test.get("plugins", {})
    data = data + [_shared_label(p) for p in plugins]
    root = "../" * (path.count("/") + 1)
    runtime_env = {variable: root + "$(rootpath {})".format(_shared_label(p)) for p, variable in plugins.items()}

    # Like Cargo, let tests start the programs they name from the user's PATH.
    # Tests that run Cargo write its target directory in the checkout.
    programs = test.get("programs", [])
    inherited = ["PATH"] if programs else []
    if "cargo" in programs:
        inherited += ["CARGO_HOME", "RUSTUP_HOME", "RUSTUP_TOOLCHAIN", "HOME", "USERPROFILE"]
        tags = tags + ["no-sandbox"]

    def merged(attrs, deps, config):
        attrs = dict(attrs)
        attrs.pop("version")
        attrs["rustc_env"] = {k: v for k, v in dict(attrs["rustc_env"], **env).items() if k != "CARGO" or name not in _WITHOUT_CARGO}
        # Cargo unifies a dev dependency with the optional normal edge
        # when the suite enables it. Bazel rejects duplicate labels.
        enabled = TEST_CONFIGS[config].get("deps", {}).get(name, {}) if config else {}
        dev = {
            platform: [d for d in items if d not in enabled.get("common", []) and d not in enabled.get(platform, [])]
            for platform, items in test.get("dev", {}).items()
        }
        attrs["deps"] = deps + _platform_deps(dev, config) + external_dev
        attrs["proc_macro_deps"] = attrs["proc_macro_deps"] + macros
        attrs["aliases"] = attrs["aliases"] | renamed
        attrs["compile_data"] = [f for f in files + shared if f not in attrs["srcs"]]
        return dict(
            data = data,
            env = runtime_env,
            env_inherit = inherited,
            rustc_env_files = ["@manifest_dirs//:{}.env".format(path)],
            **attrs
        )

    def declare(target, tags, target_compatible_with = [], **attrs):
        rust_test(name = "_" + target, tags = [t for t in tags if t != "manual"] + ["manual"], target_compatible_with = target_compatible_with, **attrs)
        cargo_test(
            name = target,
            test = ":_" + target,
            target_compatible_with = target_compatible_with,
            directory = path,
            args = [a for t in _SKIPPED.get(target, []) for a in ["--skip", t]],
            size = "medium",
            timeout = "long",
            tags = tags,
        )

    tests = []
    if library:
        declare(name + "-test", tags, **merged(library, library["deps"], config))
        tests.append(name + "-test")
    rlib = "lib" in spec.get("types", []) or "rlib" in spec.get("types", [])

    def options(config):
        attrs = crate_options(name, spec, config)
        attrs["deps"] = attrs["deps"] + ([label(name, config)] if rlib else [])
        return attrs

    # Required-features targets build in their own configuration and are
    # skipped unless `--//bazel:features` enables it.
    bin_configs = spec.get("bin_features", {})
    for binary in test.get("bins", []):
        target = "{}-test-bin-{}".format(name, binary)
        binary_config = bin_configs.get(binary, config)
        attrs = options(binary_config)
        declare(
            target,
            crate_name = binary.replace("-", "_"),
            crate_root = spec["bins"][binary],
            tags = tags,
            target_compatible_with = requires(bin_configs.get(binary)),
            **merged(dict(attrs, srcs = native.glob([path + "/src/**/*.rs"])), attrs["deps"], binary_config)
        )
        tests.append(target)
    sources = native.glob([path + "/tests/**/*.rs"], allow_empty = True)
    test_configs = test.get("features", {})
    for suite, source in test.get("tests", {}).items():
        target = "{}-test-{}".format(name, suite)
        suite_config = test_configs.get(suite, config)
        features = TEST_CONFIGS[test_configs[suite]]["features"] if suite in test_configs else []

        # As `cargo test`, only the binaries whose required features are on.
        binaries = [b for b in spec.get("bins", {}) if b not in bin_configs or all([f in features for f in TEST_CONFIGS[bin_configs[b]]["features"]])]
        attrs = options(suite_config)
        attrs = merged(dict(attrs, srcs = sources if source in sources else sources + [source]), attrs["deps"], suite_config)
        attrs["data"] = attrs["data"] + [bin_label(name, b) for b in binaries]
        attrs["rustc_env"] = dict(attrs["rustc_env"], **{"CARGO_BIN_EXE_" + b: root + "$(rootpath {})".format(bin_label(name, b)) for b in binaries})
        declare(
            target,
            crate_name = suite.replace("-", "_"),
            crate_root = source,
            tags = tags + (["manual"] if suite in manual else []),
            target_compatible_with = requires(test_configs.get(suite)),
            **attrs
        )
        if suite not in manual:
            tests.append(target)
    if tests:
        # A test_suite's tags select its tests. Only keep `manual` off `//...`.
        native.test_suite(name = name + "-tests", tests = tests, tags = [t for t in tags if t == "manual"])
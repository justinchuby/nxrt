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

# Cargo owns ONNX Runtime tests. Keep the libraries available to native
# tests that use shared fixtures or compile a reference implementation.
_ORT_SUITES = {
    "nxrt-engine": [
        "phi35_mini_fp16_decode_lock",
        "phi35_mini_native_cuda_lock",
        "phi4_mini_divergence",
        "qwen2_5_0_5b_divergence",
        "qwen2_5_1_5b_divergence",
        "qwen2_5_7b_divergence",
        "qwen3_0_6b_native_cuda_e2e",
        "reference_decode",
    ],
    "nxrt-ep-cpu-plugin": ["layernorm_dynamic_axis", "optional_slots", "plugin_survives_unregister"],
    "nxrt-ep-plugin": ["shared_gpu_conformance"],
}

# Mixed targets keep their native tests. Skip only cases that load ORT or
# assume the user's profile (libtest substring filters scoped to one target).
_SKIPPED = {
    "nxrt-engine-test": [
        "decision::set::tests::native_private_set_contract_rejects_explicit_ort_without_forward",
        "embedding::tests::pools_fixture_hidden_states_with_mean_last_and_normalization",
        "engine::load::pool_sizing_tests::native_f32_graph_keeps_its_width_while_default_ort_mirror_uses_half",
        "engine::workflow_api::tests::reference_workflow_builds_component_sessions",
        "keyed_weights_tests::keyed_containers_execute_native_and_bind_portable_state_to_their_content",
        "kv_bridge::tests::actual_reference_verification_survives_post_provider_kv_and_logits_failures",
        "kv_bridge::tests::configured_dtype_f32_flows_into_page_tensor_config",
        "kv_bridge::tests::configured_dtype_fp8_e4m3fn_flows_into_page_tensor_config",
        "kv_bridge::tests::configured_dtype_fp8_e5m2_flows_into_page_tensor_config",
        "kv_bridge::tests::configured_dtype_int8_flows_into_page_tensor_config",
        "kv_bridge::tests::explicit_io_binds_decode_ports_purely_from_metadata_names",
        "kv_bridge::tests::model_backed_bridge_paths_are_deterministic",
        "kv_bridge::tests::ort_recurrent_state_guard_is_noop_for_attention_only_model",
        "kv_bridge::tests::ort_recurrent_state_guard_trips_for_hybrid_recurrent_model",
        "kv_bridge::tests::reference_paged_kv_restores_exact_logits",
        "kv_bridge::tests::windowed_past_present_keeps_absolute_positions_with_bounded_past",
        "kv_bridge::tests::windowed_past_present_pins_attention_sink_rows",
        "native_workflow_parity::chained_speculative_proposal_parity",
        "native_workflow_parity::codec_workflow_parity",
        "native_workflow_parity::diffusion_loop_parity",
        "native_workflow_parity::guided_diffusion_workflow_parity",
        "native_workflow_parity::masked_workflow_parity",
        "native_workflow_parity::nested_loop_branch_and_state_parity",
        "native_workflow_parity::reference_reports_its_own_provider",
        "native_workflow_parity::single_pass_parity_and_native_used",
        "native_workflow_parity::speculative_workflow_parity",
        "native_workflow_parity::speech_wav_mixed_audio_workflow_parity",
        "native_workflow_parity::speech_wav_two_adapters_workflow_parity",
        "native_workflow_parity::speech_wav_two_audio_workflow_parity",
        "native_workflow_parity::speech_wav_workflow_parity",
        "native_workflow_parity::static_cache_autoregressive_parity",
        "native_workflow_parity::topk_int64_workflow_parity",
        "native_workflow_parity::tts_workflow_parity",
        "native_workflow_parity::video_workflow_parity",
        "native_workflow_parity::vlm_workflow_parity",
        "::ort_reference_",
        "pipeline::native_component::mtp_execution_tests::native_mtp_head_matches_reference_and_runs_without_ort",
        "speculative::tests::chained_proposer_applies_declared_vocabulary_mapping",
        "speculative::tests::eagle3_proposer_accept_then_propose_resets_draft_state",
        "speculative::tests::eagle3_proposer_loads_fixture_and_returns_shape_correct_proposal",
        "speculative::tests::eagle3_token_map_rejects_ids_beyond_target_vocab",
        "speculative::tests::mtp_proposer_threads_rank4_hc_state_across_drafts",
        "speculative::tests::mtp_proposer_uses_real_head_and_returns_guaranteed_plus_k_drafts",
    ],
    "nxrt-engine-test-deepseek_v4_tiny_qmoe_e2e": ["deepseek_v4_tiny_stock_ort_matches_native_cpu"],
    "nxrt-engine-test-dflash_fixture_sync": ["maintained_dflash_admission_models_execute"],
    "nxrt-engine-test-dflash_flat_block": ["ort_reference_"],
    "nxrt-engine-test-glm_tiny_full_attention_e2e": ["glm_tiny_full_attention_stock_ort_matches_native_cpu"],
    "nxrt-engine-test-model_package": ["fixed_cache_package_matches_stock_ort"],
    "nxrt-engine-test-mtp_full": ["native_mtp_matches_stock_ort_target"],
    "nxrt-engine-test-phi35_fp16_decode_parity": ["phi35_fp16_decode_parity_report"],
    "nxrt-engine-test-workflow_performance_conformance": [
        "native_workflows_are_competitive_with_direct_composites",
        "real_muse_policy_chain_matches_direct_ort",
    ],
    "nxrt-ep-cpu-plugin-test": ["hosted_causal_conv_factory_advertises_only_legacy_schemas"],
    "nxrt-ep-cuda-test": [
        "cuda_factory_advertises_linear_attention_only_through_28",
        "kernel_cache::tests::the_windows_cache_root_is_machine_local",
    ],
    "nxrt-ep-plugin-test": ["ort_unranked_past_metadata_types_causal_conv_scratch"],
    "nxrt-serving-test": ["ort_reference_package_lifecycle"],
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
    for key, items in edges.items():
        if key.startswith("except_"):
            choices = {":" + platform: [] for platform in key[len("except_"):].split("_")}
            choices["//conditions:default"] = [convert(d) for d in items]
            deps += select(choices)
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

def crate_options(name, spec, config = None, test = False):
    """Compiler attributes shared by a package's libraries, binaries and tests.

    Args:
        name: Cargo package name.
        spec: The package entry from PACKAGES.
        config: Test configuration from TEST_CONFIGS, or None.
        test: Whether crate_universe also supplies development dependencies.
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
    external = resolved.get("crates", {}).get(name, {})
    if test:
        # The test target already receives these through normal_dev.
        supplied = resolved.get("also_dev", [])
        external = {k: [d for d in values if d not in supplied] for k, values in external.items()}
    enabled += _by_platform(external)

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
        setup = []
        if ctx.attr.python:
            # Embedded CPython has no interpreter executable from which to
            # discover its standard library. Use the same toolchain as the linker.
            runtime = ctx.attr.python[platform_common.ToolchainInfo].py3_runtime
            home = runtime.interpreter.short_path.rsplit("/", 2)[0]
            setup = [
                'export PYTHONHOME="$PWD/{}"'.format(home),
                "unset PYTHONPATH",
                "export PYTHONNOUSERSITE=1 PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1",
            ]
        content = "\n".join([
            "#!/usr/bin/env bash",
            'test="$PWD/{}"'.format(binary.short_path),
        ] + setup + [
            'cd "{}" || exit 1'.format(ctx.attr.directory),
            'exec "$test" "$@"',
            "",
        ])
    ctx.actions.write(launcher, content, is_executable = True)
    runfiles = ctx.runfiles(files = [binary]).merge(test[DefaultInfo].default_runfiles)
    if ctx.attr.python:
        runfiles = runfiles.merge(ctx.attr.python[DefaultInfo].default_runfiles)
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
        "python": attr.label(),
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
    if name in ["nxrt-ort", "nxrt-ort-sys", "nxrt-ort-testkit"]:
        return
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
        python = None
        if target in ["nxrt-python-test", "onnx-std-python-test"]:
            # Only test executables embed CPython. Extension modules retain
            # their normal Python-hosted symbol resolution.
            runtime = "@rules_python//python:current_py_toolchain"
            libs = ["@rules_python//python/cc:current_py_cc_libs"]
            python = select({":macos": runtime, ":linux": runtime, "//conditions:default": None})
            attrs["deps"] = attrs["deps"] + select({":macos": libs, ":linux": libs, "//conditions:default": []})
            attrs["rustc_flags"] = []
        rust_test(name = "_" + target, tags = [t for t in tags if t != "manual"] + ["manual"], target_compatible_with = target_compatible_with, **attrs)
        cargo_test(
            name = target,
            test = ":_" + target,
            target_compatible_with = target_compatible_with,
            directory = path,
            python = python,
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
        attrs = crate_options(name, spec, config, test = True)
        attrs["deps"] = attrs["deps"] + ([label(name, config)] if rlib else [])
        return attrs

    # Required-features targets build in their own configuration and are
    # skipped unless `--//bazel:features` enables it.
    bin_configs = spec.get("bin_features", {})
    for binary in test.get("bins", []):
        target = "{}-test-bin-{}".format(name, binary)
        binary_config = bin_configs.get(binary, config)
        if binary_config == "nxrt-bench+bench-ort":
            continue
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
        if suite.endswith("_ort_e2e") or suite in _ORT_SUITES.get(name, []):
            continue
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
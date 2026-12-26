"""Build the workspace targets using Cargo's resolved features."""

load("@rules_rust//rust:defs.bzl", "rust_binary", "rust_library", "rust_shared_library", "rust_static_library")
load(":packages.bzl", "PACKAGES", "TEST_CONFIGS")
load(":rust.bzl", "bin_label", "crate_options", "crate_tests", "label", "requires", "shared_library_file")

_BINARIES = [binary for spec in PACKAGES.values() for binary in spec.get("bins", {})]
_MANUAL = ["nxrt-ep-mlx", "nxrt-mlx-sys"]

def _windows_arg_limit(name):
    # The cdylib link passes one argument file per transitive build script and
    # exceeds the 32767 character CreateProcessW limit on Windows.
    if name == "nxrt-cli":
        return select({"@platforms//os:windows": ["@platforms//:incompatible"], "//conditions:default": []})
    return []

def _library(name, spec, config = None):
    path = spec["path"]
    extra = native.glob([path + "/fixtures/*.txt"]) if name == "nxrt-einsum-conformance" else []
    crate_name = spec["lib"]
    if spec["types"] == ["cdylib"] and crate_name in _BINARIES:
        # MSVC writes <crate>.pdb next to both outputs. Keep them apart.
        crate_name = name.replace("-", "_")
    return dict(
        crate_name = crate_name,
        crate_root = spec["src"],
        srcs = native.glob([path + "/src/**/*.rs"]),
        compile_data = extra + native.glob([path + "/src/**", path + "/schemas/**", path + "/Cargo.toml", path + "/README.md", path + "/vendor/llama-chat/assets/**"], allow_empty = True, exclude = [path + "/src/**/*.rs"]),
        **crate_options(name, spec, config)
    )

def _declare(name, spec):
    path = spec["path"]
    tags = ["manual"] if name in _MANUAL else []
    rlib = "lib" in spec.get("types", []) or "rlib" in spec.get("types", [])
    if "lib" in spec:
        library = _library(name, spec)
        if name == "nxrt-einsum-conformance":
            # The library starts the Python adapter after the compiler sandbox is gone.
            library["rustc_env_files"] = ["@manifest_dirs//:{}.env".format(path)]
        if rlib:
            rust_library(name = label(name)[1:], testonly = name in ["nxrt-einsum-conformance", "nxrt-paged-attention-conformance"], tags = tags, **library)
        if "cdylib" in spec["types"]:
            shared = name if spec["types"] == ["cdylib"] else name + "-shared"
            rust_shared_library(
                name = shared,
                tags = tags,
                target_compatible_with = _windows_arg_limit(name),
                **library
            )
            shared_library_file(name = name + "-cdylib", library = ":" + shared, tags = ["manual"])
        if "staticlib" in spec["types"]:
            rust_static_library(name = name + "-static", tags = tags, **library)
        for config, test_config in TEST_CONFIGS.items():
            if name in test_config["variants"]:
                # Only tests link these, so `//...` builds them on demand.
                rust_library(name = label(name, config)[1:], testonly = True, tags = ["manual"], **_library(name, spec, config))
    for binary, src in spec.get("bins", {}).items():
        # Binaries with required features build in their own configuration.
        config = spec.get("bin_features", {}).get(binary)
        options = crate_options(name, spec, config)
        deps = options.pop("deps") + ([label(name, config)] if rlib else [])
        # These generators read or update the checkout, including when run
        # as subprocesses of a test. The compiler sandbox no longer exists then.
        if binary in ["gen_extension_registry", "gen_schema"] and name == "nxrt-metadata":
            options["rustc_env_files"] = ["@manifest_dirs//:{}.env".format(path)]
        rust_binary(
            name = bin_label(name, binary)[1:],
            crate_name = binary.replace("-", "_"),
            crate_root = src,
            srcs = native.glob([path + "/src/**/*.rs"]),
            deps = deps,
            tags = tags,
            testonly = config != None,
            target_compatible_with = requires(config),
            **options
        )
    crate_tests(name, spec, _library(name, spec, spec.get("test", {}).get("config")) if "lib" in spec else None)

def workspace_crates():
    """Declare all library, binary and test targets from Cargo metadata."""
    for feature in sorted({f: None for c in TEST_CONFIGS.values() for f in c.get("features", [])}.keys()):
        native.config_setting(name = "features/" + feature, flag_values = {"//bazel:features": feature})
    for name, spec in PACKAGES.items():
        _declare(name, spec)
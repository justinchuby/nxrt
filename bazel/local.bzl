"""Declare local inputs for Cargo build scripts without affecting unrelated actions."""

def _mlx_impl(ctx):
    prefix = ctx.getenv("MLX_PREFIX")
    if not prefix or not prefix.startswith("/") or not ctx.path(prefix + "/lib/libmlxc.dylib").exists:
        fail("Set MLX_PREFIX to the absolute SDK prefix from crates/nxrt-ep-mlx/scripts/setup_mlx.sh and pass --repo_env=MLX_PREFIX.")
    ctx.symlink(prefix + "/include", "include")
    ctx.symlink(prefix + "/lib", "lib")
    ctx.file("prefix.env", "MLX_PREFIX=" + prefix + "\n")
    ctx.file("BUILD.bazel", """
exports_files(["prefix.env"])
filegroup(name = "sdk", srcs = glob(["include/**", "lib/*.dylib"]), visibility = ["//visibility:public"])
""")

mlx_sdk = repository_rule(implementation = _mlx_impl, local = True, configure = True)

def _manifest_dirs_impl(ctx):
    # Cargo bakes the absolute package directory into tests through
    # `env!("CARGO_MANIFEST_DIR")`, both for `include!` and for runtime fixture
    # paths. The file content also keys the action cache per checkout.
    root = str(ctx.workspace_root).replace("\\", "/")
    inventory = ctx.read(Label("//bazel:packages.bzl"))
    paths = []
    for chunk in inventory.split('"path": "')[1:]:
        paths.append(chunk.split('"', 1)[0])
    for path in paths:
        ctx.file(path + ".env", "CARGO_MANIFEST_DIR={}/{}\nCARGO_TARGET_TMPDIR=.\n".format(root, path))
    ctx.file("BUILD.bazel", "exports_files(glob([\"**/*.env\"]))\n")

manifest_dirs = repository_rule(implementation = _manifest_dirs_impl, local = True)

# An extension resolves Python symbols in its importing process. A Rust test
# executable embeds CPython and needs the interpreter library at link time.
def _python_embed_impl(ctx):
    python = ctx.which("python3")
    if not python:
        fail("Python binding tests require python3 on PATH")
    result = ctx.execute([python, "-I", "-c", """
from pathlib import Path
import sysconfig
cfg = sysconfig.get_config_vars()
root = cfg.get("PYTHONFRAMEWORKPREFIX") or cfg["LIBDIR"]
print(Path(root) / cfg["LDLIBRARY"])
"""])
    if result.return_code or not ctx.path(result.stdout.strip()).exists:
        fail("Python binding tests require a shared CPython development library: " + result.stderr + result.stdout)
    lib = "libpython.dylib" if ctx.os.name == "mac os x" else "libpython.so"
    ctx.symlink(result.stdout.strip(), lib)
    ctx.file("BUILD.bazel", 'exports_files(["{}"])\n'.format(lib))

python_embed = repository_rule(
    implementation = _python_embed_impl,
    local = True,
    configure = True,
    environ = ["PATH"],
)

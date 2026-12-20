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

def _cmake_impl(ctx):
    cmake = ctx.which("cmake")
    if not cmake:
        fail("nxrt-cpuinfo requires CMake. Install cmake and add it to PATH.")
    executable = "cmake.exe" if ctx.os.name.startswith("windows") else "cmake"
    ctx.symlink(cmake, executable)
    ctx.file("cmake.env", "CMAKE=" + str(cmake) + "\n")
    ctx.file("BUILD.bazel", 'exports_files(["%s", "cmake.env"])' % executable + '\nfilegroup(name="tool", srcs=["%s"], visibility=["//visibility:public"])' % executable)

cmake_tool = repository_rule(implementation = _cmake_impl, local = True, configure = True)

# Deploying native EP plugins

Run `cargo xtask build-ep` on the target platform from the workspace root.
The command builds the plugin and stages the Cargo-reported library in a new
directory. Copy that directory to the deployment host and register the plugin
by its absolute path. No Python interpreter is needed for native deployment.
Use `--debug` for a local development build.

```sh
cargo xtask build-ep cpu --output dist/cpu
cargo xtask build-ep ane --output dist/ane
cargo xtask build-ep mlx --output dist/mlx
cargo xtask build-ep drift --bundle-runtime drift-runtime --output dist/drift
cargo xtask build-ep cuda --bundle-runtime vendor-runtime --output dist/cuda
cargo xtask build-ep amdgpu --bundle-runtime vendor-runtime --output dist/amdgpu
```

With `--bundle-runtime DIR`, xtask enables the plugin's `bundle-runtime`
Cargo feature and copies its runtime files. Direct `cargo build` only
compiles the plugin. When packaging manually, place the files described
below beside that library. CPU and ANE need no additional runtime payload.
Operating system frameworks and GPU drivers stay on the host.

On Apple Silicon, [install the scoped MLX SDK](../../crates/nxrt-ep-mlx/README.md)
and export `MLX_PREFIX` before building MLX. The staged plugin uses that
SDK path at runtime. Keep it available on the destination Mac.

| Provider | Files under the input directory | Without the bundling option |
| --- | --- | --- |
| Drift | [Platform backend libraries and notice](../../crates/nxrt-ep-drift/README.md) | Set `NXRT_ML_DRIFT_BACKEND_LIBRARY` to the external library |
| CUDA | `nvidia/` with CUDA 13 runtime libraries, includes and private dependencies | Installed CUDA libraries or configured NVIDIA package roots |
| AMD GPU | `rocm/lib/` with HIP, MIGraphX, HIPRTC and their dependencies | System installation under `/opt/rocm/lib` |

Supply a trusted, curated runtime tree for the target ABI, including its
redistribution notices. The CUDA and AMD commands copy the entire indicated
subtree. Keep driver stubs out. Directory symlinks and file symlinks leaving
the input root are unsupported. The packager checks entry libraries. Include
their transitive dependencies and preserve the vendor's relative loader
paths. Validate on the target with the host drivers installed.

For example, a native Linux CUDA package can use `nvidia/cu13/lib/` and
`nvidia/cu13/include/`. The component layout such as `nvidia/cudnn/lib/`
also works. Keep NVRTC builtins, JIT libraries, cuDNN engines and headers
with their respective components. Explicit host search roots take precedence.

## Python wheels

The [Drift wheel](../../python/nxrt-ep-drift/README.md) ships the plugin and
backend in the same package. The [CUDA wheel](../../python/nxrt-ep-cuda/README.md)
declares NVIDIA runtime dependencies in its package metadata. The native plugin
can locate the installed sibling `nvidia/` packages without changing the process
search path. Run `python .github/scripts/verify_cuda_runtime_dependencies.py`
to check the plugin and the `nxrt[cuda]` extra against the shared dependency lock.

# Build features

The CLI and server use the native backend by default. The default build
includes native CPU execution. For GPU execution, build or install the
provider the selected backend will use.

## Choose a CUDA path

| Path | How to enable it | Who executes the graph? |
| --- | --- | --- |
| Native CUDA | Enable `native-cuda`, install the CUDA-enabled `nxrt-ep-cuda-plugin` library, and select `--device cuda`. See the [plugin guide](architecture/EP_PLUGIN_ABI.md). | The CUDA provider in the separately loaded plugin. |
| ONNX Runtime CUDA reference | Use a build with `ort-cuda`, install the GPU ONNX Runtime, and select the ORT backend and a CUDA device. | ONNX Runtime's CUDA execution provider. |

On the CLI, `native-cuda` enables the native backend, the
CUDA plugin route, and the reference `ort-cuda` feature. That build can run either backend;
the run configuration still decides which one executes. Native CUDA loads the
driver and device libraries at runtime and uses NVRTC for kernels that need
runtime compilation.

The `ort-cuda` package extra installs the reference runtime dependencies; it
does not install the nxrt CUDA EP. The Windows and Linux server wheels include
the reference CUDA feature for explicit ORT use. Native CPU inference does not
require ORT.

## Check what is running

Use `cargo tree --locked --edges normal,build -p nxrt-cli --features native-cuda`
to verify the host does not link `nxrt-ep-cuda`. At runtime, check the selected
backend and device. An explicit Native CUDA request fails if the plugin is
missing or cannot execute the requested graph.

## Crate-specific features

`nxrt-cli`, `nxrt-engine`, and `nxrt-bench` expose `native-cuda`
and `ort-cuda`. For Python, the `cuda` feature does not link the native CUDA EP;
see the [Python runtime guide](../crates/nxrt-python/README.md) for its explicit
native plugin interface and optional reference backends.

The `cuda-12060`, `cuda-12080`, `cuda-12090`, and `cuda-13000` features select the
CUDA API binding set separately from the inference backend. The default CLI
build uses `cuda-13000`. To select another version, use
`--no-default-features`, add exactly one CUDA version, and restore the backend
and other features needed by the application.

`nxrt-server` and `nxrt-serving` have no CUDA feature selectors. The CLI
selects provider features on `nxrt-engine` directly. For a custom binary,
select them on the engine dependency or on the Cargo command line. For
example, build the standalone HTTP binary with
`cargo build -p nxrt-server --features nxrt-engine/native-cuda,nxrt-engine/cuda-13000`.

The HTTP metrics endpoint formats the engine's public provider snapshots.
A scrape observes the CUDA plugin already retained by the EP API. It never
loads a plugin. Missing telemetry omits that family
of metrics. The existing `onnx_genai_cuda_weight_offload_*` names are preserved.

## Examples

```sh
# Native CPU and the dynamically loaded CUDA EP, with reference backends available.
cargo build --locked --release -p nxrt-ep-cuda-plugin --features cuda
export ONNX_GENAI_CUDA_EP_LIB="$PWD/target/release/libnxrt_ep_cuda_plugin.so"
cargo build --locked --release -p nxrt-cli --features native-cuda --bin nxrt

# Native CPU and explicit ORT CUDA, without enabling the Native CUDA route.
cargo build --locked --release -p nxrt-cli --no-default-features \
  --features native-backend,cuda-13000,ort-cuda,nxrt-server/metrics --bin nxrt
```

See [Native CUDA decode](execution/NATIVE_CUDA_DECODE.md) for an example of
selecting the native device when running a model.

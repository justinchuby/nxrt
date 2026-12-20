# Build features

The CLI and server use the native backend by default. Every build includes native CPU execution, including builds with
`--no-default-features`. For GPU execution, build or install the
provider the selected backend will use.

## Choose a CUDA path

| Path | How to enable it | Who executes the graph? |
| --- | --- | --- |
| Native CUDA plugin | Build with `native-cuda`, install the CUDA-enabled `nxrt-ep-cuda` beside the executable, and select `--device cuda[:N]`. See the [plugin guide](architecture/EP_PLUGIN_ABI.md). | Strict CUDA plugin; unsupported requests fail without fallback. |
| Automatic CUDA placement | Install the same plugin and leave device selection automatic in a build with `native-cuda`. | Engine probes the plugin and stages claimed partitions. |
| ONNX Runtime CUDA reference | Use the separate `nxrt-bench` reference tools with `ort-cuda` and a GPU ONNX Runtime installation. | ONNX Runtime's CUDA execution provider. |

The CLI and server wheels use Native CPU execution. Build the CLI with
`native-cuda` for CUDA discovery and device memory support. Build the plugin
separately and place it beside the executable or set `NXRT_CUDA_EP_LIB` to
its absolute path.

## Check what is running

Run `cargo tree -p nxrt-cli --features native-cuda --edges normal`. Neither
`nxrt-ep-cuda` nor `nxrt-ep-amdgpu` should appear. Direct Rust dependencies
on these providers are confined to kernel test fixtures. Check actual
partition placement and the fallback report to verify device execution.

## Crate-specific features

`nxrt-cli`, `nxrt-engine`, and `nxrt-bench` expose `native-cuda`. For Python, the `cuda` feature does not link the native CUDA EP;
see the [Python runtime guide](../crates/nxrt-python/README.md) for its explicit
native plugin interface and plugin options.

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
A scrape observes the CUDA plugin already retained
by the EP API. It never loads a plugin. Missing telemetry omits that family
of metrics. The existing `onnx_genai_cuda_weight_offload_*` names are preserved.

## Examples

```sh
# Place the plugin beside the Native CLI.
cargo build --locked --release -p nxrt-ep-cuda --lib
cargo build --locked --release -p nxrt-cli --features native-cuda --bin nxrt

# Native CPU with metrics.
cargo build --locked --release -p nxrt-cli --no-default-features \
  --features cuda-13000,nxrt-server/metrics --bin nxrt
```

See [Native CUDA decode](execution/NATIVE_CUDA_DECODE.md) for an example of
selecting the native device when running a model.

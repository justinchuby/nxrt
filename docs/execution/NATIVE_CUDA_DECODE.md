# Native CUDA decode

The native CUDA path runs model graphs on NVIDIA hardware through nxrt's CUDA
execution provider. `nxrt-session` selects the provider and arranges graph
placement. `nxrt-executor` compiles and runs the graph, while the generation
engine manages steps, attention state, and token selection.

## Select the native path

Build the CLI with `native-cuda` and select a CUDA device. The CLI uses the
native backend by default, so `--backend native` is not needed unless
overriding another backend selection. See the [build feature guide](../architecture/build-features.md)
for the optional ONNX Runtime CUDA reference backend.

```sh
cargo build --locked --release -p nxrt-cli --features native-cuda --bin nxrt
target/release/nxrt generate ./model --prompt "Hello" --device cuda
```

Use `--device cuda:1` to choose device 1, or set `NXRT_DEVICE` for the
same native device selection through the environment. `NXRT_EP`
configures the session's provider list; use `--device` for explicit native
device selection.

Use a package that declares a decoder compatible with native CUDA. If placement
or performance is unexpected, check the selected backend, actual device, and
any reported CPU fallback before comparing timings.

## Prefill, decode, and replay

Prefill processes the prompt and creates the initial attention or recurrent
state. Decode advances that state one step at a time. When the model and
provider support it, a fixed-capacity KV buffer can stay on the device while
its logical length grows. The two lengths serve different purposes: capacity
sizes the allocation; the logical length tells attention which positions it
can read.

For decomposed attention, the CUDA provider can request the executor's
mask and state-flow analysis on its private Native graph. After provider
passes and function expansion, CUDA checks each proven append for a rank-four
cache, sequence axis 2 and kernel support. Eligible appends use
`KvCacheCapacityAppend` to read the destination row from device-resident
`position_ids`. Final coverage checks see the lowered graph. A declined
site keeps its ordinary `Concat`. Fixed, folding-only and export builds
skip this optional rewrite. Storage aliasing and replay still require
separate binding checks.

Repeated decode work can replay a CUDA Graph when its bindings and kernels meet
the capture requirements. The runtime prepares kernels and persistent buffers
before recording. A change to a captured address or an incompatible shape can
retire the graph or require ordinary execution. For a routed decoder, another
component can supply the next embedding or other step inputs; compatible
persistent bindings let that decoder replay without capturing the entire
workflow.

Check replay counters alongside output parity when validating the fast path.
The [capture guide](CUDA_GRAPH_CAPTURE.md) describes resource ownership and
invalidation. [CUDA coverage](CUDA_COVERAGE.md) and
[EP conformance](EP_CONFORMANCE.md) record the scope of operator and hardware
verification.

The [original CUDA decode design](../archive/execution/NATIVE_CUDA_DECODE.md)
records the July 2026 wiring proposal and its initial baseline.

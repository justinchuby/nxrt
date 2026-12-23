# Native AMD GPU execution provider

This Linux bring-up ports the HIP device and MIGraphX GPU execution path from
[AMD's ONNX Runtime plugin](https://github.com/onnxruntime/onnxruntime-ep-amdgpu/tree/b2782b98472dc1c01a68eefd4b61832146239eeb)
to the native `nxrt_ep_api::ExecutionProvider` contract. The upstream MIT
notice is in [`LICENSE.upstream`](LICENSE.upstream).

The provider explicitly targets MIGraphX on Linux. It does not import the
upstream umbrella provider's model-name routing or DirectML default for gfx9.
Like the upstream MIGraphX path, it disables automatic host transfers, binds
device inputs and the caller's device output, and executes on an explicit
HIP stream. Ordinary calls synchronize before returning. Direct pointwise
kernels with resident bindings can defer that wait to a fenced Native
submission on the same stream. A certified sequence can pass one call's
output to the next without an intermediate host wait.

The admitted surface includes contiguous, concrete, rank-2 FP32 ONNX opset-29
`MatMul`, verified portable `pkg.gguf::MulMat` with Q8_0, Q5_0, Q4_K or
Q6_K weights and FP32 compute, and `pkg.gguf::GetRows` with Q8_0 or Q5_0
weights and FP32 output.
The packed kernels use HIPRTC and read original GGUF blocks from device
memory. Axis-zero GetRows accepts INT32 or INT64 IDs and writes FP32 rows;
only its index validation flag needs a host round trip with resident inputs.
`PreparedDeviceInvocation::upload_input`
can upload a runtime weight input once for repeated resident invocations.
The symbolic Device profile also supports causal FP32 Attention with rank-3
Q/K/V, explicit rank-4 past K/V, no mask, and distinct Y and present K/V
outputs. Causal masking adds a bias to every computed score; a masked
positive infinity or NaN is not replaced with negative infinity.
Each call validates the logical present length against past plus
current length. Present K/V can be fed back as resident inputs; the kernel
does not alias or update the cache in place and is not graph-captured.
Final-axis FP32 `RMSNormalization` accepts a matching vector scale and
symbolic leading dimensions without staging its intermediate to host memory.
HIPRTC runs Float32 and Float64 `TreeEnsemble-5`. Standard opset-29 `Add` and
`Div` support equally typed, dense Float32 or Float64 operands with
multidirectional broadcasting through rank eight. Equal-shape Float32 `Add`
also accepts shared symbolic extents and uses a flat device loop instead of
computing broadcast offsets. `Cast` supports Float64,
Int32, and Int64 inputs to Float32. These operations keep the average,
base-value addition, and final cast of converted Float64 regressors on-device.
Standard opset-29 `Softmax` normalizes dense Float32 or Float64 tensors on
the requested axis. Converted legacy tree `SOFTMAX` uses it after the required
Float32 cast, without moving logits to Host.
Standard opset-29 `Abs`, `Sigmoid`, `Sub`, `Mul`, `Log`, `Sqrt`, `Less`,
`Equal`, and `Where` also run on dense Float32 and Float64 data. These
keep the converted legacy `LOGISTIC` and `PROBIT` score programs on the
device, including their Boolean selections.
Standard opset-29 `ArgMax` supports dense Float32 or Float64 input, arbitrary
axes, and either tie order. A converted numeric tree classifier uses it
with Int64 `Gather` to select labels without transferring scores to Host.
`Binarizer`, `Imputer`, `Normalizer`, and `Scaler` also run through HIPRTC,
with Float32, Float64, Int32, and Int64 tensor inputs.
Numeric `ai.onnx.ml::OneHotEncoder` uses the same input dtypes, writing Float32
rows on-device after uploading the category table. `zeros=0` reads back only
a status flag to report unknown categories.
`ai.onnx.ml::ArrayFeatureExtractor` selects fixed-width numeric features
directly from device buffers. It reads back only a status flag for invalid
Int64 indices, which must be nonnegative and within the feature axis.
`ai.onnx.ml::FeatureVectorizer` concatenates declared-width blocks on-device,
truncating or zero-padding each Float32, Float64, Int32, or Int64 input block
into the Float32 output.
`ai.onnx.ml::LinearRegressor` supports those same input types, keeping Float64
projections in double precision until it writes Float32 scores. Softmax
transforms support up to 2048 targets within a 16 KiB shared row workspace.
`ai.onnx.ml::LinearClassifier` uses the same feature dtypes with Float32
projection, exact Int64 labels, and the same normalization workspace limit.
`ai.onnx.ml::SVMRegressor` supports direct linear projection and `LINEAR`,
`POLY`, `RBF`, or `SIGMOID` support-vector kernels, including one-class outputs.
`ai.onnx.ml::SVMClassifier` supports Int64 labels and direct or pairwise
support-vector classifiers. Voting and optional probability calibration stay
on-device within a 16 KiB shared workspace per row.
The strict dynamic AMD Device plugin can fuse a closed opset-29 rotary phase
into one HIP dispatch when both cosine and sine are used. It accepts rank-2
INT64 positions with symbolic batch/sequence and a dense FP32 frequency
vector, and writes distinct FP32 cosine and sine buffers. The rewrite proves
the final-axis Unsqueeze from bound immutable axes at compilation without
reading device metadata or requiring the axes at execution. The complete
partition retains the original device frequency initializer. Direct provider
sessions do not perform this rewrite. The separate opset-29 `RotaryEmbedding`
kernel accepts dense rank-3 FP32 activations and matching preindexed
cosine/sine on device, with interleaved or split-half channels and a full or
partial rotary width. It does not gather phase rows from `position_ids`.
Strict Device invocations require positive batch and sequence extents; only
the replacement-only route below admits a certified empty output.
For equal dense FP32 tensors, the strict Device plugin can fuse a default
alpha `Swish` consumed only by an equal-shape `Mul`. The resulting SwiGLU
gate keeps the rounded Swish result before the final multiplication.
The strict Device plugin also fuses equal-shape FP32 Add into final-axis
RMSNormalization when both results are observed. It writes the rounded
residual and the normalized tensor to independent device outputs.
The aggregate profile can structurally recognize the closed FP32 causal
depthwise convolution and gated-delta region with a symbolic query length.
Equal query, key and value head counts use the authored direct V slice;
multiple value heads per key head require the exact tiled-to-grouped reorder.
Compile verifies the original immutable Reshape vectors and Slice and
reduction singletons before
exposing either recorder. The pair keeps separate invariant convolution and
recurrent outputs; an empty convolution history is still a declared output.
A versioned private route can authorize replacement-only Native turns for
the exact two writers and their one private convolution buffer. This
requires authored invariant FP32 state with literal `+0` seeds and forbidden
aliasing. It does not enable Engine serving or mix this state with KV append.

The same route can record a terminal final-axis FP32 RMSNormalization as an
epilogue of the readout writer. The raw context must have exactly that one
consumer and must not escape. The epilogue uses the original immutable scale
and FP32 reduction, and publishes only the normalized context after fencing.
Other downstream operations are not part of this certificate.

To reproduce the authored K=1 and K=3 terminal RMS check with a trusted AMD
plugin on a shared ROCm host, run from the workspace root with a single visible
GPU. This needs no full checkpoint:

```sh
tq run scripts/hostlock.sh run --owner your-name --reason "AMD recurrent region" -- \
  bash -eu -c '
    export CARGO_TARGET_DIR="$PWD/target"
    cargo build --locked -p nxrt-ep-amdgpu
    export RECURRENT_REAL_LIBRARY="$CARGO_TARGET_DIR/debug/libnxrt_ep_amdgpu.so"
    export HIP_VISIBLE_DEVICES=0 ORT_DYLIB_PATH="$PWD/no-reference-ort.so"
    cargo test --locked -p onnx-gguf-importer --test qwen35_native -- \
      --ignored --exact recurrent::authored_replacement_only_amdgpu_rms_epilogue --nocapture
  '
```

The test leaves both private successor states on device. It checks the
normalized context against the original Native CPU graph, including rollback
and shorter retry. The plain readout control is
`recurrent::authored_replacement_only_amdgpu_region`.

The MI300X terminal RMS qualification also compared both successors using a
separate diagnostic readback. That readback is not a production interface or
part of the command above. The trace ties convolution, readout and RMS
dispatches to each retained graph launch, including replay updates and completion
fences. Graph construction supplies the dependency and same-stream binding;
dispatch timestamps alone do not prove the graph edge.

### Paired Q8_0 recurrent layer

The aggregate profile can also compile a closed equal-head recurrent layer
with a public normalized FP32 activation, two paired Q8_0 ingress projections,
and a Q8_0 output projection. Compile checks the three canonical packed calls
and binds each original weight to its exact immutable slot. A separate private
replay query prices eight workspace ranges from the activation's symbolic row
extent before allocation. The recorder acquires those ranges for the active
submission, then records projection, materialization, convolution, gated
delta, RMS, gate, and output projection in one HIP graph. Both FP32 Replace
successors are written to disjoint unpublished buffers. The existing
two-writer Replace route does not authorize this layer.

The opt-in test authors a deterministic two-head, width-16, K=4 graph with
synthetic Q8_0 blocks. It compares the public result and cancel/retry behavior
with the Native CPU graph, and runs an equal-head recurrent/RMS control in the
same test. No checkpoint is downloaded, and neither test reads the private
successors back from the device. Run from the workspace root on an idle shared
ROCm host:

```sh
tq run scripts/hostlock.sh run --owner your-name --reason "AMD paired recurrent Q8 correctness" -- \
  bash -eu -c '
    export CARGO_TARGET_DIR="$PWD/target"
    cargo build --locked -p nxrt-ep-amdgpu
    export RECURRENT_REAL_LIBRARY="$CARGO_TARGET_DIR/debug/libnxrt_ep_amdgpu.so"
    export HIP_VISIBLE_DEVICES=0 ORT_DYLIB_PATH="$PWD/no-reference-ort.so"
    cargo test --locked -p onnx-gguf-importer --test qwen35_native -- \
      --ignored --exact recurrent::paired::authored_paired_q8_amdgpu_region --nocapture
  '
```

Qualification on MI300X additionally compared both successors using fenced,
diagnostic-only reads in a separate test binary. Trace correlations show
retained graph launches, reuse, and same-stream completion; graph construction
defines the node dependencies. This does not qualify full checkpoints, Engine
admission, mixed KV append, or performance.

For a complete strict Device partition, immutable graph initializers are
uploaded into provider-owned storage at compilation and are not invocation
inputs. This works for FP32 MatMul and verified packed projections without
requantizing or expanding the packed weights.
This is not a general GGUF, multimodal, or serving backend. Use
`AmdGpuExecutionProvider::load` with the trusted ROCm `lib` directory and a
visible GPU ordinal; neither ROCm nor a GPU is needed to compile this crate.
Applications load it via the [AMD GPU plugin](../../docs/architecture/EP_PLUGIN_ABI.md#runtime-discovery-for-the-amd-gpu-plugin).

On a Linux host with HIP and MIGraphX under `/opt/rocm`, run the explicit
hardware test under the shared host queue:

```sh
tq run cargo test -p nxrt-ep-amdgpu --test migraphx_gpu -- --ignored
```

# ML Drift execution provider

ML Drift runs ONNX graphs on a GPU through the nxrt Session plugin. Rust owns
[operator implementations](src/operators), graph rewrites, and shader generation.
The [registry](src/registry.rs) pairs metadata validation with kernel construction.
Graph kernels use the same typed lookup during partitioning and compilation.
The [native bridge](native) exposes ML Drift primitives through
[`mldrift.h`](../nxrt-mldrift-sys/include/mldrift.h).

On devices with 32-lane subgroups, FP32 LayerNormalization can reduce
each row and apply scale and optional bias in one dispatch. The kernel
supports rows of 128 to 4096 elements divisible by four, with each affine
parameter shared across rows as a scalar or a full vector. It corrects
the residual mean before scaling, so rounding can differ from the
multi-dispatch path. Requests for separate statistics keep that path.

For FP16 and BF16 LayerNormalization with dense per-feature parameters,
one 32-lane subgroup can keep the input row in private storage through
both FP32 reductions and the affine step. This applies to complete
stripes of 32 elements through width 4096. Wider and uneven rows
continue to stream. Both paths use the same accumulation order and
rounding points.

On supported Metal devices, dense FP16 and BF16 3×3 convolutions with
unit stride and dilation, one-pixel padding and channel counts divisible by 32
read the original OIHW filter in blocks of 16 input channels. The kernel
stages four eight-pixel fragments per tile and accumulates in FP32.
Fragments can come from different rows. Each one checks its own left
and right boundaries. Rows that end inside a four-element vector use
individual half elements from the original packed buffer.
This changes reduction order, so results can differ from the scalar path.
No transformed filter or full im2col buffer is required.

For FP32 activations and FP16 or BF16 filters, the same 3×3 path
requires widths divisible by eight. Each workgroup stages a single
32-pixel FP32 tile (18 KiB) while reading filters in their original
precision. Inputs, accumulators and outputs stay FP32. This preserves
values beyond the FP16 range while changing the order of accumulation.
The FP32 path reads spatial and channel extents from the bound tensors.
Resolutions and batches that select the same tile and filter format can
reuse a Metal pipeline while dispatching different grid sizes.

For private FP32 OIHW filters with three taps per row, Metal can import
the original four-byte-aligned words. This requires one group, at least
eight input and output channels, and an input channel count divisible by
four. On tensor-capable Metal devices, same-size 3×3 convolutions with
unit stride and dilation, one pixel of padding, widths divisible by eight
and channel counts divisible by 32 can read those words directly. The
tensor kernel accumulates in FP32 with a different reduction order.
Other shapes expand each row to a four-lane vector in transient GPU
storage before convolution. Neither path retains a padded upload.

The same 3×3 tensor kernel can consume a private nearest-neighbor
Resize directly. For an exact 2× expansion of both spatial axes with
asymmetric coordinates, floor rounding and source width divisible by
four, each eight-pixel fragment reads four original pixels. Its two
neighbors come from adjacent vectors. The kernel checks padding in the
expanded coordinates, including when recomputing non-finite borders.
This avoids a separate expanded activation for packed FP16/BF16 and
FP32 inputs. Other consumers, observable Resize outputs and unsupported
tiles keep the ordinary Resize path.

For packed FP16 and BF16 pointwise convolutions on Metal, the SIMD
kernel treats the dense spatial plane as one dimension. It needs at
least eight pixels, input channels divisible by eight and output channels
divisible by 16. The last partial matrix reads an overlapping window
and writes only new pixels. It uses 128 bytes of local storage and
requires no padding of individual rows.

For compact Metal graphs, immediately recycling scratch buffers can
force independent branches to wait for a previous read. The automatic
scheduler delays reuse by up to 16 dispatches if all aligned scratch
records together fit within 1 MiB. The planner still checks actual
buffer spans before running dispatches concurrently. With
`NXRT_DRIFT_METAL_TIMING=1`, `deferred=1` in the buffer plan reports
the longer lifetimes. A separate `drift-metal-concurrent` line reports
when the resulting schedule has enough parallel work to enable it.

For longer Metal graphs with 1,025 to 4,096 dispatches, the automatic
scheduler keeps normal scratch lifetimes. It selects a concurrent encoder
when an internal buffer exceeds 256 KiB and dependency analysis
reduces the number of dispatch batches by at least 15%.
It requires known resource accesses and preserves ordering across
overlapping writes, including reuse of the same scratch allocation.

## Build on macOS

Use the ML Drift revision pinned in the [build workflow](../../.github/workflows/drift-ep.yml).
Build and deploy the backend and plugin from the same nxrt revision.

```sh
mkdir -p drift-runtime
crates/nxrt-ep-drift/native/build-backend.sh /path/to/ml-drift metal drift-runtime/libnxrt_drift_metal.dylib
cp /path/to/ml-drift/LICENSE drift-runtime/ML-Drift-LICENSE
cargo xtask build-ep drift --bundle-runtime drift-runtime --output drift-artifacts
```

## Load the plugin

Move the directory as a unit. Register the absolute path to the plugin as
`ml_drift:metal` through `PluginExecutionProvider`. The default Cargo feature
`bundle-runtime` resolves the selected backend beside the loaded plugin.
A registration without a backend name works if there is exactly one backend.
Use `NXRT_ML_DRIFT_BACKEND_LIBRARY` only to override discovery or when building
with `--no-default-features`. The backend must match the registration name.

### Selecting a packaged Metal pipeline archive

The optional bridge export `nxrt_drift_metal_pipeline_cache_name_v1`
reports the default device's local archive basename before any model
execution. Query with `(NULL, 0)` for the required size including the
terminator, then supply a buffer of that size. A short buffer receives
no writes. If the symbol is absent or the result is zero, skip the
archive and use ordinary runtime compilation. The query may probe Metal
language features. It opens no archive and compiles no model.

Use the same bridge and feature options at query and execution time.
The v2 cache file includes a bounded pipeline index after the Metal
payload. Copy its complete bytes. Older unindexed snapshots require a
fresh compilation. An index match only permits a descriptor probe.
Metal must still confirm the exact pipeline.
Check the full prepared target and independently authorize the artifact
before staging it under the local name in a private directory. The name
alone cannot establish compatibility or trust. See the
[distribution probe](../../docs/validation/state-kv/README.md#independent-producers-and-receivers).

### Plugin packaging and placement

The [native build command](../../docs/architecture/PLUGIN_DISTRIBUTION.md) also
supports external runtimes. To build the [Python wheel](../../python/nxrt-ep-drift),
run `python -m pip wheel --no-deps ./python/nxrt-ep-drift` from the workspace root
after staging the plugin, backend and ML Drift license.

For native GenAI applications using environment configuration, set

```sh
export NXRT_EP="plugin:$PWD/drift-artifacts/libnxrt_ep_drift.dylib|name=ml_drift:metal|device=GPU"
export NXRT_ORT_SESSION_OPTIONS='session.disable_cpu_ep_fallback=1'
```

Use `PluginPlacement::Exclusive` in `NativePluginSpec::host` for the same strict
placement policy in Rust.

Drift's whole-graph compiler can fuse a retained, verified dequantization
call into `GroupedMatMul` when that closed projection is the entire partition,
its packed bank and routes fit the GPU layout, and the backend supports
host-visible buffers and thread transfer. A larger source graph does not
become a whole-graph candidate just because it contains this pair.

On backends with subgroup support, Drift can fold a private trailing-axis
`Transpose` on the right operand of FP32 `MatMul` into its internal
`pkg.nxrt._private.drift::FusedMatMul`. It leaves shared transposes and packed
projection candidates intact; direct `com.microsoft::FusedMatMul` ingress is unchanged.

Standard ONNX `Add`, `Sub` and `Mul` accept FP16 and BF16 operands of the same dtype
and checked broadcasting. Arithmetic is performed in FP32, then rounded to
the original dtype at each operator output in both partition and per-node
execution. This preserves intermediate rounding for ingress-lowered `BiasAdd`.
Whole-graph execution requires a statically verified, nonempty broadcast;
per-node execution also checks concrete broadcasts but only claims outputs whose
element count is bounded by the declared shape. A static zero axis proves an
empty output even when other extents are dynamic.

Static packed `Expand` uses zero strides on broadcast axes and preserves
the original half bits. Standalone `Expand` copies sub-word elements
directly in host-accessible memory.

## Verify on Metal

Run the [strict Session integration test](tests/strict_session.rs) with CPU
fallback disabled.

```sh
NXRT_ML_DRIFT_BACKEND_LIBRARY="$PWD/libnxrt_drift_metal.dylib" \
  NXRT_ML_DRIFT_TEST_PLUGIN="$PWD/target/release/libnxrt_ep_drift.dylib" \
  NXRT_ML_DRIFT_TEST_DEVICE=metal \
  cargo test --locked --release -p nxrt-ep-drift \
    --test strict_session -- strict_session --exact --ignored --nocapture
```

Use the `strict_cdist_and_inverse` test filter to run just the matrix fixture.
Drift runs real FP32 `pkg.torch.aten::linalg_inv`, emitted by ingress lowering
of `Inverse`, with the same GPU kernel as the unlowered operator.
Its pivoted elimination uses an extended exponent and seven extra
significand bits internally. Before publishing the rounded FP32 output, it
checks a conservative infinity-norm bound on the right-inverse residual
on the host. A bound below one proves nonsingularity, not correct rounding.
A failed certificate is not a singularity diagnosis and can reject invertible
inputs. The check is limited to 2^24 dot-product terms per invocation; split
large batches or select a different EP for larger matrices. Drift declines
shapes whose known dimensions exceed that limit for every nonempty feed.
A nonfinite GPU result does not establish that the exact inverse overflows.
Any failure leaves the entire output unchanged.

### Verify Metal tensor operation fallback

On supported OS versions the backend builds a small cooperative matrix
pipeline once per device and caches the result in the process. If compilation
or pipeline creation fails, Drift keeps the earlier Metal language version
and uses kernels that do not require Metal 4 tensor operations.

Set `NXRT_DRIFT_METAL_DISABLE_TENSOR=1` before launching a fresh process to
exercise that fallback. Unset the variable for normal selection. The
`fallback_tests` in the [Metal workflow](../../.github/workflows/drift-ep.yml)
run in both modes. Packed and indexed prefill attention check the 128-thread
limit and peak threadgroup storage before selecting a tensor kernel. The
indexed kernel keeps row scales, key indices and rescaling flags live outside
the shared tile. The half prefill test checks the advertised capability
before comparing FP16 and BF16 results with the reference. This checks
kernel selection on the current GPU. Record the chip, OS and memory tier
when comparing throughput across Apple silicon generations.

### Stream normalization on different GPU limits

A serialized stream operation carries its arithmetic and logical outputs.
Drift selects the implementation again on the loading device. The
128-thread RMS kernels reduce four FP32 partials in 16 bytes of
threadgroup memory. The conditioned gate needs three such arrays, or
four when it also normalizes the query. Without enough space the gate
runs as separate operations. A fused writeback can likewise emit its
raw result first and normalize it separately, keeping both outputs
available. A single token can use a 32-thread path without explicit
threadgroup storage. Multi-token inputs retain their row dimension
through the general RMS path.

The Metal runtime and replay tests check the boundaries at 16, 48 and
64 bytes by lowering the reported device limit. These tests exercise
selection and compare the results against reference values.

### Cached attention and mapped inputs on Metal

For ONNX Attention with matching FP16 or BF16 ports, Drift can read a
head-major past and return head-major presents with either rank-three
or rank-four Q/K/V. Short causal appends can reuse padded history and
publish just the new block from the GPU. The host still supplies and
receives dense logical histories. Online softmax accumulates in FP32.
A local left window requires exact positions and skips padded reuse.

For short queries over at least 256 keys, Metal can partition the key axis
and merge FP32 partials for value heads up to 512 elements wide. This
includes single-token causal decoding with history. Above 256 elements,
the grid uses at most 1024 partials to stay within the same scratch budget.
Local windows skip this split. The merge can change rounding slightly.

With 512-wide FP16 or BF16 query and value heads, the SIMD row kernel
can accumulate the full head in one pass. This avoids repeating the dot
products and softmax for the second half. It requires at least 256 queries,
256 keys and 4096 query rows across batches and heads, with no local window.
The kernel reads two keys at a time and preserves their reduction order.

For dense, unmasked FP16 and BF16 attention on Metal 4, a SIMD group
can stream blocks of 32 or 128 keys across eight queries. Both matrix products
accumulate in FP32. The blockwise softmax changes reduction order, so
outputs can differ slightly from the row kernel. This path requires
at least eight queries and eight keys, with equal query and value head
widths divisible by eight up to 192. Below 32 keys, widths up to 64
use eight-key fragments. Widths 72 and 80 additionally require at least
12 queries and 12 keys. Wider heads retain the row kernel for short banks.
Widths above 128 require the
cooperative path described below. Partial tiles overlap their
predecessors and suppress duplicate keys and output writes.

For widths of at least 40, four SIMD groups can share the value matrix
across 32 queries when the device has enough workgroup memory. At 512 or
more keys they also share the query-key product in 128-key blocks if the
device can hold 32 FP32 rows of at least 128 scores plus 32 scale factors.
The kernel reads both operands at their original head strides, including
sequence-first grouped attention. Smaller query batches use the same
key windows and query-key product with one SIMD group so they round
consistently. The cooperative kernel reuses the score storage for the
output after the last value product. The 32-key path also reuses this
storage for widths of 96–192, saving 4 KiB per workgroup. With fewer than
512 keys, the cooperative path requires at least 128 queries for widths
above 128 and 256 queries otherwise. Below 128 queries, the cooperative
path requires a multiple of 32 queries. Masking,
windows, soft caps and cache updates retain their existing kernels.

For eligible single-query attention with more than 256 keys, Drift
partitions unpacked FP32 KV across 16 workgroups per query head. The
merge combines their partial results, so changing split boundaries can
change floating-point rounding. Packed caches keep their capacity-based
split counts to limit rounding drift through later cache writes.

Rebuild both the Rust plugin and the native Metal backend when testing
this path. On unified memory, even a small read-only input can borrow an
existing mapping if its physical layout matches and the graph cannot
overwrite it. Use a separate `NXRT_DRIFT_METAL_TIMING=1` run to compare
`mapped_fallback_bytes` after warmup. This counts mapped inputs copied
on the host. The `in_copies` and `out_copies` counters alone cannot
establish that all weights stayed mapped.

Whole-graph Metal accepts opset 29 Expm1, Log1p and LogCumSumExp on
matching FP32, FP16 or BF16 ports. Each scan keeps its running maximum
and sum in FP32. FP16 and BF16 projections can feed GeGLU or SwiGLU
directly in the same graph, with no intermediate host conversion.

FP32 Gemm uses the same matrix and bias layout plan for standalone and
whole-graph execution. Gemm-29 folds the leading axes of A into a single
batch and shares the rank-two B. When a projection shader does not match,
the graph can still use transpose, matrix product, scaling and addition.
Before opset 29 the matrix rank rules of the source operator still apply.

For high-rank broadcasts, adjacent axes can share a device axis when the
same operands vary on both. Shared symbols preserve that relationship.
Independent symbols may specialize to different singleton axes, so reserve
a separate axis for each uncertain stride pattern. Specialization checks
the actual shapes before dispatch. Broadcasts needing more than four
independent stride groups and banks beyond signed GPU indexing still
need another implementation.

Whole-graph Metal projections accept matching FP16 or BF16 activations,
weights and outputs. MatMul uses a rank-two right operand. Unscaled
Gemm-29 also accepts stored [N, K] weights via `transB=1` and an optional
per-channel bias of the same type. Both paths read two 16-bit elements
per I32 transport word, accumulate in FP32 and round once on output.
They need no separate transpose or FP32 weight buffer. An odd final
element requires staging with padding. Certified, word-aligned weight
mappings can be reused across changes in the leading dimensions.
Tiled Metal kernels derive the row and output channel counts from the
packed buffers, so changing either can reuse the compiled pipeline when
the reduction width, tile, precision, weight layout and bias stay fixed.
Run the ignored `strict_mapped_half_projection` test with Metal timing
enabled to check weight uploads and mapped fallback bytes for 1, 37
and 1 rows in sequence.

On Metal with 32-lane subgroups, a private FP32 transposed projection
can read the original matrix through a flat word port. This handles
four-byte-aligned weights without an aligned host copy. The transpose
reads four source rows per output slice. Incomplete row groups, shared
weights and projections with a fused weight layout retain their existing
paths. This applies to both Gemm with transB and Transpose feeding MatMul.

The optional `nxrt_drift_matrix_input_v1` entry lets Drift request dense
rows for a private FP32 matrix used as the right operand of MatMul. Metal
can bind an existing shared buffer directly when every row contains whole
four-word slices. Other consumers, channel tails and backends without this
entry retain the ordinary input path. This avoids repeated input packing
for eligible resident matrices. Shape specializations can also import a
certified immutable weight mapping directly, avoiding the initial upload.
Metal checks the physical strides and backing alignment. The cache budget
still allows for a packed copy if the backend declines direct binding.
Compare `host_weight_upload_bytes`, `mapped_inputs`, `mapped_fallback_bytes`,
`shared_inputs` and `in_copies` with `NXRT_DRIFT_METAL_TIMING=1`. Measure input GPU
time with `NXRT_DRIFT_METAL_TRANSFER_TIMING=1` in the same diagnostic run.

A symbolic graph can bind a mapped FP16 or BF16 convolution filter
starting two bytes into a word. The shader skips the leading half and
reads only the filter. This requires an exclusive filter layout, a byte
length divisible by 16, and a certified mapping covering the leading two
and trailing fourteen bytes. Rebinding without that coverage uses staging.

For host inputs requiring layout conversion, `direct_pack_bytes` counts the
logical bytes within `repacked_bytes` written directly into shared Metal
storage. Eligible FP32 and INT32 planes below the staging threshold
use four-word channel slices with interleaved batches and zero-filled tail
lanes. This path converts the layout while writing the destination, skipping
the temporary packed descriptor and its subsequent copy.

For a single transfer, a dense single-channel input plane with an aligned
destination can use a dedicated GPU kernel. Each thread writes a four-word
slice including three padding zeros. Grouped transfers, batched inputs and
strided planes retain general indexing. Both paths still convert the layout
and are included in the shared copy counters.

### Spatial normalization

For FP32 rank-four GroupNormalization with a width divisible by four
and at least 1024 values per group, the Metal subgroup path can apply
a following Swish while writing the per-channel affine result. It keeps
the intermediate FP32 rounding and the same sigmoid expression as
standalone Swish. Shared or externally visible normalized values keep
their own output.

### Convolution filter matrices

For convolutions lowered to matrix products, Drift can bind a private Float32
filter as one contiguous row per leading channel. Each row includes the
remaining channels and all spatial taps. Four-lane backends then pad the end
of each row instead of padding each short tap sequence separately.

This applies to eligible unpadded 1D convolutions, pointwise 2D and 3D
convolutions, and 1D and 2D transposed convolutions. Direct kernels, shared
filters and graph outputs keep their original input descriptors. ONNX shapes
and byte order stay intact.

### Packed FP32 prefill on Metal

The Q8_0 format stores each block scale in half precision. Drift widens
the scale before decoding weights and keeps the activation and weight
tiles in FP32. Grouped Q4_K projections also keep FP32 tiles when routes
are binned across tokens. Changing prompt length may change reduction
order. It must preserve the arithmetic declared by the operator.

See [tile selection and reference checks](../../docs/architecture/FUSION.md#drift-q8-prefill-tile-selection-6928-p2-p5-p6)
for the dispatch thresholds and Metal reproduction commands.

### Packed SwiGLU on Metal

For a closed pair of Q4_0 or Q8_0 projections with a common input, matching
formats and dimensions, and unit-alpha Swish on the gate, Drift can consume
both banks in one shader. The Q4_0 path reads the original 18-byte blocks
directly and shares activation vectors across both banks. A single-row
projection schedules each four-column slice independently. Multi-row
projections can group four slices together. Mixed formats retain separate
projections and the fused router still requires Q8_0.

Set `NXRT_DRIFT_METAL_TIMING=1` for a separate trace and inspect
`drift-q4_0-fusions swiglu=` and `graph_nodes=` for the decode graph.
With the backend library configured as above, run the packed pair and
router tests with `cargo test --locked -p nxrt-ep-drift --lib swiglu -- --ignored --test-threads=1`.

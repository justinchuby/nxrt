# MLX EP for NXRT Native

This Apple Silicon plugin builds MLX graphs for supported regions of an NXRT session.
It uses the workspace's `nxrt-api` v32 plugin types, `nxrt-ir` graph,
`nxrt-ep-api` resource contracts and `nxrt-tracer`. No separate ONNX Runtime SDK
or Python wheel is required.

## Build and verify

Use an arm64 Mac with a Metal device, Xcode with the Metal toolchain, CMake,
Python 3 and the workspace Rust toolchain. From the repository root run

```sh
export MACOSX_DEPLOYMENT_TARGET=14.0
export MLX_PREFIX="$PWD/target/mlx-scoped"
bash crates/nxrt-ep-mlx/scripts/setup_mlx.sh "$MLX_PREFIX"
cargo build --locked -p nxrt-ep-mlx
bash crates/nxrt-ep-mlx/scripts/check_metal.sh
```

The installer pins MLX 0.33.0 and mlx-c and applies the [scoped allocator patch](patches/README.md).
The installer verifies SHA-256 before extraction and uses a fresh build directory.
When overriding `MLX_COMMIT` or `MLXC_COMMIT`, provide the corresponding
`MLX_SHA256` or `MLXC_SHA256` for the codeload archive. Use an empty prefix
when upgrading from an installation without archive hashes. Keep `libmlx.dylib`, `libmlxc.dylib` and
`mlx.metallib` together under `$MLX_PREFIX/lib`. The plugin embeds that library
search path. Rebuild the plugin when changing SDKs. Mixing a system MLX with
the patched allocator can invalidate storage ownership.

The plugin and baseline shaders keep the configured deployment target.
The optional NAX probe and libraries target macOS 26.2, matching the runtime
device check. Earlier shader targets can compile the same Metal 4 source
with a different transposed weight layout. To check every K coordinate in
decode and prefill on supported hardware, run

```sh
bazelisk test --repo_env=MLX_PREFIX --test_env=ONNXRUNTIME_EP_MLX_REQUIRE_NAX=1 \
  --test_arg=--test-threads=1 --test_arg=ops::packed_matmul::tests:: \
  //:nxrt-ep-mlx-test
```

For NXRT's Metal provider configuration, set `NXRT_EP=metal` and
`NXRT_METAL_EP_LIB` to the absolute path of `libnxrt_ep_mlx.dylib`
(under `target/debug` with the build above). For direct Native registration see
[the exclusive placement fixture](tests/strict_session.rs).

The check script locates the built dylib through Cargo. It runs the plugin
unit suite and actual Native sessions, printing the trace directory. It checks
changing shapes and weights, compiled cache hits, dynamic image output and
malformed input, control flow, semantic state and registered input mutation.
Use `ONNXRUNTIME_EP_MLX_TRACE` with a fresh JSON path to inspect a separate run.
For managed Host wraps, `managed_borrowed_bytes` and `managed_copied_bytes` in
`mlx.session_summary` compare the requested pointer with MLX's actual data
address. Unavailable addresses count toward neither. `managed_wrap_aligned`
only counts aligned sources. These counters cover managed wraps. They exclude
subsequent GPU transfers and registered imports. For the latter, inspect
`ep.input_wrap` events. Both compiled and eager execution try to import an
explicitly registered backing on first use, and recheck the owner on reuse.
For example, the mixed CPU Cast → MLX Mul and Neg test uses a page-sized
CPU output. With explicit arenas the first invocation has no registered
owner for that output. The scoped allocator copies the temporary input.
After warmup, the next two calls create and reuse a registered import.
A shared Host boundary or a compiled cache hit alone cannot establish
that MLX borrowed the original storage.

`mlx.compute[eager]` describes the outer partition. Check `mlx.region[general]`
and its `cache` field for compiled regions inside it. The Metal check exercises
a packed MoE region with changing weights and TopK routes across two row counts.
Both shapes must replay after their first trace.

An `mlx.eval` span measures host wall time including GPU completion.

## Resident Device tensors

Set `ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1` before loading the plugin in a
dedicated process. Use sequential execution and keep inference, transfer
and stream teardown on the same thread. MLX allocation addresses identify
arrays. CPU access requires an explicit transfer even on unified memory.

The standard Device factory runs whole programs. For Native mixed placement,
bind `PluginDeviceFactory::Governed` to the Device memory authority for
GPU 0, select static geometry and call `with_mixed_device_placement(0)`.
The zero is the Host-provided scratch allowance. Each opaque port allocation
reserves its address range once until free, including while a fence is
pending. This admission limit excludes MLX internal arrays and caches.
The existing scoped allocator still owns allocations made in Native scopes.

To reserve both from one Host budget, use the CPU provider's resource
domain to prepare the MLX scopes and reserve a separate nonempty Host
`SessionWorkspace` grant for ports. Pass the grant to
`GovernedDeviceMemory::from_shared_workspace(0, grant)` and pass the scopes
to the session's `execution_resources`. The port pool shares one hard limit
across clones. It retains the reservation until the last owner or outstanding
binding drops. For controlled placement, list the same CPU provider
instance used to construct the plugin. An ordinary initialized CPU can
supply a private compiler on demand. Pin only the nodes whose ownership
is required. The planner fills in the remaining regions in provider order
unless a cost model selects another admissible cover.

The Metal check runs whole and split plans with three 8 MiB scopes and
a 1 MiB port pool under a 32 MiB Host limit and zero Device budget.
With MLX first, a CPU pin on Relu gives two MLX regions. A one-byte
modeled Device ceiling selects the whole CPU cover for the unpinned
graph and rejects a required MLX assignment. Across the six sessions,
the trace must show seven selected MLX regions, each with a first miss
and two subsequent cache hits.

The [Metal check](scripts/check_metal.sh) compares the same three-node graph
on CPU, as a single MLX program and with the middle node pinned to CPU.
It exercises a refused allocation, retries on the same session, interleaves
a second session and checks the compiled cache after that session retires.

The [invocation fence](src/device/fence.rs) joins the default CPU and GPU
queues and any dedicated execution queue used by the forward. A failed
join quarantines the session. This contract covers completion on the
submitting thread. It provides no external Metal event or queue handle.
The [hardware test](../../docs/validation/state-kv/README.md#reuse-recovery-copies-during-device-handoff)
moves a two-slot writer from CPU through two MLX programs and back.

A Device → Host copy may read a shorter prefix starting at an initialized
array binding. Keep the original numeric dtype and request whole elements.
MLX makes noncontiguous arrays row-contiguous before copying. The requested
byte count bounds the Host transfer, independent of internal MLX workspace.
Graph inputs and Device → Device copies still require the full byte extent.

## Implementation

* [nxrt-mlx-sys](../nxrt-mlx-sys) generates the mlx-c bindings and bridges
  MLX virtual methods. Its native code adapts Primitive, CommandEncoder,
  ScopedAllocator and Metal object lifetimes. The completion probes are
  built only for the explicit test feature.
* [Rust MLX wrappers](src/mlx.rs) own array, stream and closure handles.
  [Primitive callbacks](src/mlx/primitive.rs) borrow views only during
  inference or encoding. Rust owns the specialization and library caches.
* [Operators](src/ops) choose kernels, infer live output shapes, validate
  layouts and encode the dispatch sequence. [Metal sources](src/metal)
  include both MLX kernel templates and ahead-of-time shader libraries.
* [Arena management](src/resources/arena.rs) implements the NXRT factory,
  admission, buffer reuse and page-span checks for borrowed storage.

## Execution and scope

* MLX claims source nodes and runs the shared ONNX version converter, constant
  folding and fusion passes on a private copy of eligible tensor partitions
  during Compile. It checks the rewritten nodes against the MLX registry and
  verifies the original input and output slots before lowering. A rejected
  rewrite uses the original MLX graph. Control flow, random operations and
  custom domains keep their specialized lowering. Source weights stay bound
  to their original storage.
* MLX owns array evaluation and Metal scheduling. Eligible decode regions use
  shapeless compilation. Prefill and general plans can specialize on shape.
  Regional compilation and eager MLX execution handle other supported cases.
* The provider shares the bounded host ImageDecoder with Drift. Claiming that
  node in a plugin partition still uses host image decoding.
* Both providers use the same semantic-state ABI and reject queries they cannot
  validate. NXRT's arena and original-input backing protocols govern MLX storage.
* Embedded Metal libraries implement direct state writes for causal convolution,
  Gated DeltaNet and the NAX INT8 paged scatter. At encoding, each active
  destination must occupy a disjoint byte range from every other operand.
  Sliced views include the byte offset exactly once. Read-only inputs can share
  storage. A rejected layout leaves the write unsubmitted. Supply separate
  destinations before retrying. See the [hardware checks](../../docs/validation/state-kv/README.md#embedded-metal-state-kernels).
* The optional [Host alias query](../nxrt-ep-api/include/nxrt_host_alias.h)
  checks the compiled ports and exact row count. A terminal replacement scatter
  can publish dense axis-2 updates directly into the exclusive Host destination.
  This alias path requires identical addresses. A separate full output
  still evaluates the ordinary MLX graph.
* The [retained KV tail query](../nxrt-ep-api/include/nxrt_host_kv_tail.h)
  accepts the same terminal writers for batch-one FP16 history and an
  explicit contiguous position per update row. The draft must be shorter
  than the cache. Native binds the original registered history and a separate
  draft-sized destination. MLX verifies the actual backing range and live
  extents, then copies the updates directly on the Host. These writes use
  no MLX stream. Trace `mlx.retained_kv_tail` for the exact bytes published.
  This capability excludes partitions that read the updated cache internally,
  including fused attention. The caller owns prefix acceptance and rollback.
* Certified plans have static rank-four FP32, FP16 or BF16 data and one output.
  They support single-batch linear TensorScatter starting at an INT64 index
  or the first column of positions, and ScatterElements with immutable axes
  and expansion from a scalar or contiguous positions. Invalid slots and gaps
  fail before any write. The trace records `mlx.write_only_scatter` bytes.
  Other plans may reduce copy-out without granting this contract. The caller
  remains responsible for rollback if a later region fails.
* The tests cover provider behavior on Apple Silicon. They do not establish
  full-model coverage or throughput.

## Source

Imported from [onnxruntime/onnxruntime-ep-mlx at f9845fb](https://github.com/onnxruntime/onnxruntime-ep-mlx/tree/f9845fbc88c2189d2242dd2eef7cc45000322b67/rust).
The import includes the original unit tests, Metal kernels and SDK setup.
The custom primitives now use Rust with a shared native adapter. NXRT supplies the host bindings,
resource headers and session tests. Upstream packaging stays upstream.
See [LICENSE](LICENSE), [NOTICE](NOTICE) and [MLX license](patches/LICENSE.MLX).

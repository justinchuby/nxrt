# Native CUDA decode graph capture

CUDA Graph replay reduces CPU launch overhead when a decoder repeats the same
device work. Native decode tries it by default when the device is CUDA and the
decoder owns its KV state. `NXRT_CUDA_GRAPH=0` disables the attempt;
`NativeDecodeCudaOptions::graph_capture` takes precedence for an individual
session. Requesting capture still requires compatible bindings and kernels.
Pointer-unstable weight offload prevents capture even with an explicit request.

The usual case is steady single-token decode. A compatible decoder keeps
working buffers and outputs at fixed addresses, writes the next token and
position into its input buffers, then replays the recorded work. Kernel and
buffer preparation happen before capture. Eligible speculative verification
can also use a separate graph with a fixed verify width. Use
`enable_verify_sibling` to prepare a second executor with its own pinned
workspace. Each executor owns one recording. The primary continues to
decode while the sibling retains its own warm shapes, capture schedule
and bindings. Routed sessions can keep [two execution
lanes](HETEROGENEOUS_PLACEMENT.md#interleaved-verification) alive to replay
eligible regions independently.

Set `NXRT_LOG_CAPTURE_SEGMENTS=1` to print each eager seam's structural
path kind (`host-seam` or `eager-device-seam`) alongside its existing detailed
capture-decline reason.

Capture eligibility is separate from device placement. A kernel that needs
allocation, compilation, or synchronization during execution may not be
safe to record. The selected executor can replay eligible contiguous regions
and run the intervening operations normally, preserving their order. If no
region qualifies or a graph-level binding requirement is not met, execution
continues without capture on the selected provider.

A [routed session](HETEROGENEOUS_PLACEMENT.md#what-exists-today) can decline
session capture even when a Device region can record on a retained lane.
The bound paged reader handles this decline after warmup by running that
step once and keeping its bindings for subsequent eager steps. It propagates
execution and completion errors to the state owner.

## Fixed-capacity attention

A KV cache can keep the same physical capacity while its valid prefix grows.
On the supported capacity-form CUDA paths for `Attention` and its private
`StorageAttention` lowering (used for FP16 KV), the kernel can find the valid
prefix from the attention mask on the device. The past-KV input shape does
not have to change as the prefix grows.

Before capture, the executor can resolve the present-KV shape from the
matching past-KV binding. The capacity must already be pinned, and each
present-KV binding must accept a logical subshape of the same physical
capacity. The past-KV binding can expose that capacity directly; it does not
have to accept subshapes. This keeps eligible attention layers in the captured
region instead of making them eager simply because their output shape was
unresolved. Kernel warmup and the other capture checks still apply.

FP16 KV storage does not by itself prevent capture. If an attention layer
splits the graph, look for
“data-dependent output shape was unresolved before capture” in the segment
log. Check the cache and mask bindings before treating the seam as a kernel
limitation. See the [fixed-capacity capture change](https://github.com/justinchuby/nxrt/pull/3881)
and the [FP16 KV capture fix](https://github.com/justinchuby/nxrt/pull/4034)
for the hardware validation.

## Private Native Device fixed-pair replay

The configured, governed CUDA plugin can record a closed ONNX opset-29 region:
two linear `TensorScatter` updates to fixed contiguous FP16 K/V banks, widening
casts into standard attention, and a canonical prefix mask from all query
positions. Q and Y are FP32. Compile checks the exact immutable Gather index
and binds the two ordered carry pairs. The Native invocation checks the staged
position against a separate live cursor; it uses no adapter scratch and exposes
only Y to the Host. The Native invocation publishes the next K/V pair only
after Device completion, leaving the inactive tail outside the valid prefix.

This opt-in path is distinct from decoder-wide capture. The private configured
selector `cuda.fixed_pair_replay=1` keeps **row attention** for singleton
queries and requires warp-tiled masked Flash for a fixed multi-row plan. The
separate private value `singleton-flash` requires one query row and the
warp-tiled Flash kernel on the same canonical mask and external FP16 binding,
with no row or eager fallback. Neither Flash mode needs opt-in dynamic shared
memory. Those two profiles fix the query shape for the plan, while the live
K/V extent advances independently of the per-row mask. Neither changes
default or external ORT behavior or enables production Qwen.

The private `transition-flash` value admits one shared symbolic query width
on the exact same closed region. It can start with two-row masked Flash and
continue with the IEEE-preserving singleton Flash entry on the same Native
plan, stream, and two K/V banks. Each destination retains at most one graph
per width, with the exact predecessor and physical bindings; width selection
does not migrate the state or change the cursor or fence. The fixture prepares
with a width ceiling of 2. The V1 role query does not certify that caller
ceiling; even an over-reserved caller is refused at Q>2 before GPU graph work
or publication. This does not enable a production prefill-to-decode route.

### Fixed replay storage

`prepare_fixed_pair_replay` takes a `FixedReplayStorage` choice. The profiles
above use `Separate` for the two-bank control. With `Append`, Native also
requires `nxrt_query_device_append_v1` for the exact ordered pairs, position
input and axis 2. Missing approval fails preparation before allocating buffers.
The provider accepts only complete pair identity or disjoint physical ranges.
It checks every position before writing either cache.

One private bank holds K, V and Y across widths. Each step writes only the new
rows of K and V. The prefix becomes visible after successful completion and Y
readback. A fenced failure leaves the prefix unchanged. Retrying may use a
shorter width because no reader observes the inactive suffix. Ambiguous
completion quarantines the bank. `truncate_fixed_prefix` can discard a
suffix or reset to zero without moving buffers. It cannot restore discarded
rows or recover a quarantined stream.

For an admitted session call
`session.execution_lane().bind_fixed_append(&[[("pk", "nk"), ("pv", "nv")]], 2)`
with one key/value pair group per Device writer and the maximum query width.
Supply only ordinary inputs to `lane.run(RegionInputs::Tensors(...))`.
Private outputs remain `None` in graph order. A whole compiled region can
bind a symbolic query width. A mixed cover requires static Device writers
with exclusive external state inputs and terminal state outputs. Other
inputs may come from the caller or a stateless Host region. Writers in the
same runtime can share one sealed position upload. Other inputs need fresh
uploads per writer. A fenced Y readback can feed Host regions
and graph outputs together. See [mixed state publication](HETEROGENEOUS_PLACEMENT.md#fixed-device-append)
for multiple writers, retry and truncation.

Use `configured_cuda_fixed_pair_appends_across_widths` in the command below
to compare against `configured_cuda_fixed_pair_replays_flash_width_transition`.
The append fixture first tests partial acceptance and reset, then runs the
same width sequence. It also compares two retained banks sharing positions
against the independent result for two-row and one-row queries. Check stable
K/V addresses and one graph per width per bank.
This choice is limited to the explicit retained route. It does not enable
decoder-wide in-place updates.

To reproduce on Linux with CUDA 13 and an idle NVIDIA GPU, build the trusted
cdylib and the fixture separately. The `gpu-tests` feature enables the fixture's
physical K/V and live-length audit. Select the idle device before running, put
`nsys` on `PATH`, and keep the whole-box lock around the GPU command.

```sh
set -eu
cargo build --locked -p nxrt-ep-cuda --features gpu-tests --lib
manifest=$(mktemp)
trap 'rm -f -- "$manifest"' EXIT
cargo test --locked -p nxrt-session --features gpu-tests,cuda-13000 \
    --test trusted_cuda_plugin --no-run --message-format=json > "$manifest"
exe=$(python3 - "$manifest" <<'PY'
import json, sys
with open(sys.argv[1]) as manifest:
    rows = (json.loads(line) for line in manifest)
    paths = [r["executable"] for r in rows if r.get("reason") == "compiler-artifact"
             and r["target"]["name"] == "trusted_cuda_plugin" and r.get("executable")]
assert len(paths) == 1, paths
print(paths[0])
PY
)
test_name=configured_cuda_fixed_pair_replays_masked_flash_prefill
"$exe" "$test_name" --exact --ignored --list | grep -Fx "$test_name: test"
scripts/hostlock.sh run --owner cuda-fixed-pair-fixture --reason retained-replay -- \
    env NXRT_CUDA_PLUGIN_PATH="${CARGO_TARGET_DIR:-$PWD/target}/debug/libnxrt_ep_cuda.so" \
    nsys profile --trace=cuda --cuda-graph-trace=node --output=fixed-pair \
    "$exe" "$test_name" --exact --ignored --nocapture
```

The multi-row fixture appends two rows per forward at live lengths 2, 4, 6, and
8. It compares both exact FP16 K/V prefixes and Y against the portable CPU
graph, checks poisoned tails, and rejects a bad second position without
advancing the prior pair. It also checks refusal past physical capacity. In a
passing node trace, two graph executables alternate over four launches. Each
runs the paired append, control preparation, then masked Flash prefill; the
issuing stream fences before Host readback. The fixture should show no eager
math kernels or device-to-device copies. It checks correctness and replay, not
throughput or injected hardware/completion failures. To exercise the one-row
Flash plan instead, select `configured_cuda_fixed_pair_replays_singleton_masked_flash`.
It starts with one live key and advances to capacity 18, crossing the 16-key
tile boundary while reusing both banks. A canonical accepted row always includes
its current key. This fixture uses the `d128` Flash entry; it does not qualify
the wider `d256` entry. The related
`configured_cuda_fixed_pair_replays_singleton_masked_flash_nonfinite` fixture
checks visible NaN and signed infinity components when their weights underflow
in a tile or after the row maximum changes, and when a nonzero subnormal
weight would round to zero only due to the half scaling. The singleton Flash
profile classifies those components against the final Flash normalization,
independently of its half-scaled finite accumulator. The scalar CPU oracle uses
the authored graph's exact K/V updates and active prefix, without the SIMD zero-weight
shortcut. The separate `configured_cuda_fixed_pair_row_nonfinite_oracle` uses
the same inputs on the row profile for the equivalent cases. The original
`configured_cuda_fixed_pair_replays_closed_mixed_attention` fixture covers the
original singleton row plan.

Select `configured_cuda_fixed_pair_replays_flash_width_transition` to check
the private transition separately. It verifies both widths on one committed
state, reuses all four bank/width graph slots, and rejects invalid positions and
over-reserved width 3 without publishing. Look for actual multi-row and
singleton Flash nodes, not row or eager fallback.

## Replay lifetime

Direct kernel calls and executor calls share CUDA recording, segment launch,
and retirement. Their registry keys remain disjoint even if the host and
plugin independently mint the same numeric owner. A direct call selects the
current local slot. An executor call uses its original generation without
consulting the local slot. Before recording, both paths validate all workspace
pins against the provider context before deduplicating owners. A direct call
with no workspace pins needs no allocation domain.

Each installed executable is named by an immutable executor owner, a
scheduling role and a monotonically increasing installation generation.
The provider ABI encodes the role as a slot number. A running executor
cannot switch roles. Kernel replacement, binding release and executor
cleanup retire the same registration, so only the first successful
retirement revokes that generation. Models sharing a device
or provider can keep independent graphs for their own sessions and stages.
During recording the executor can launch a newly captured segment by token
to supply inputs to eager work. After recording, only the retained executable
provides liveness and indexed replay, including index zero for a whole graph.
Failure to retain it retires the recording without repeating the step.
Reset and invalidation still require the exact token.
Changes to captured bindings, including physical capacity, address, or a logical
shape that the captured kernels observe, invalidate replay. Advancing a valid
prefix inside an unchanged capacity binding does not by itself invalidate it.
Reset first retires the published generation and waits only for readers
already admitted to enqueue, so after reset returns no
stale generation can be newly submitted. The warmed replay path uses atomics,
not the capture/reset lifecycle mutex. Reset, rewind, multi-token/prefill shape
changes, incompatible bindings, and session drop destroy graphs before their
referenced buffers; repeated capture mints a fresh generation.

A whole graph can launch directly without rebuilding its port table.
The executor attaches replay outputs once for either schedule. Eager work,
recording and replay enter the same region submission boundary. The lease
and route policy come from one artifact admission. The lease stays live
through synchronization and is released before the validation result can
authorize a route update. A lexical child uses the parent's receipt.

A failed launch, failed fence or unwind during launch revokes replay
permission for the entire schedule. The registration keeps addresses pinned
until retirement succeeds. If validation reports bad data after a successful
fence, the call fails but the recording can serve a new request with valid
inputs. A partially executed call must never be retried automatically.

Deferred validation follows the same ownership discipline without sharing the
graph lifecycle lock. Each executor or persistent binding receives one
setup-allocated registration slot. A provider-wide atomic coordinator moves
through `Idle → Resetting → Preparing → Attaching → Active → Consuming → Idle`;
the successful `Active → Consuming` CAS is the cleanup linearization point.
Recipient slots form a setup-backed intrusive list, so warmed begin, attachment,
capture, replay, and consumption allocate nothing and acquire no registry lock.
The consumer release-publishes the full flags into every exact recipient slot;
competing consume or Drop paths acquire that sticky result and then retire their
own slots. The isolated test reset also requires `Idle → Resetting`, so it either
linearizes before a begin or fails closed without clearing active work.

## Stream-ordered boundary transfers

Native passes a live invocation stream to `CopyTensors` for staged Device inputs.
CUDA checks the native handle against the selected compute queue. Outside capture,
a compute event orders the transfer queue after the previous use of the buffer.
The transfer completion event orders the next kernel or replay on compute.
Both waits are queue dependencies. Neither releases the input staging allocation.
Native retains it through the invocation fence and quarantines unresolved work.
A partial submission error cannot fall back to a second copy.

Readback, streamless transfers and unrecognized handles keep synchronous copy
semantics. Pageable Host staging can still block inside the driver. This path
uses two events per copy and makes no guarantee of device overlap. Run
`copy_async_fence_orders_h2d_prefetch_through_ep_api` with CUDA hardware to
check both directions by delaying each queue separately.

## Mixed Device/Host capture probe

`mixed_cuda_capture_cost_probe` compares four isolated, warm execution lanes
on the same synthetic FP32 graph: three exact Device regions
(`Sigmoid -> Tanh -> Sigmoid`) and a Host `Softplus` reader. It checks ordinary
eager submission, retired capture with the same fixed bindings, actual graph
replay, and a second ordinary eager lane as a null. It checks the submission
trace and changed-input parity outside the timer.

Run on an idle NVIDIA device under the shared queue and host lock. From a
checkout with the matching native CUDA toolchain:

```sh
tq run bash scripts/hostlock.sh run --owner "$USER" --reason "mixed CUDA capture" -- bash -c '
    set -e
    cargo build --release --locked -p nxrt-ep-cuda --lib
    export NXRT_CUDA_PLUGIN_PATH="${CARGO_TARGET_DIR:-$PWD/target}/release/libnxrt_ep_cuda.so"
    CUDA_VISIBLE_DEVICES=0 RAYON_NUM_THREADS=2 cargo test --release --locked \
      -p nxrt-session --features cuda --test trusted_cuda_plugin \
      mixed_cuda_capture_cost_probe -- --exact --ignored --nocapture
'
```

For a correctness check on the same setup, replace the test filter with
`mixed_cuda_replay_refills_from_published_host_output`. It checks the
Host-to-Device edge, captured execution on changed inputs, parity with Native
CPU, and release of the original Device bindings when fixed sequences are
disabled. The lane then runs eagerly, records a fresh capture, and replays
with changed inputs while the first Device and Host results remain live.

The eight balanced steady batches per arm time synchronous calls through
output publication and drop, not individual GPU kernels. A final repeat
exposes drift in those batches. One unmeasured pair warms both retirement
paths. For the warm recapture/no-record pairs, each arm replays the timed
input and then the alternate input before retiring its live capture on the
same prepared lane. The pair uses one timed input and alternates which arm runs
first; after the no-record arm, the probe restores capture outside the timer.
`pair_position` records the order. The timer brackets the first synchronous
invocation after retirement through publication, excluding output drop,
not recording alone. Report paired deltas by order before pooling them, and
the ledger's retained Device bytes separately from driver overhead or peak
memory. The default retained lane tries capture once after warming a single certified eager
batch that covers all Device work. This probe does not justify extending
that default to larger cuts or generalizing the timings to models.
Use `SessionExecutionLane::enable_fixed_sequence_reuse()` before recording
to keep these bindings without capture. Lane policy is separate from the
decoder-level setting above.

On one NVIDIA H200 (driver 580.196.07, CUDA 13.5.79), the release
probe on runtime revision `282954ddf` gave the following synchronous
microseconds per run, median [min, max] of eight 384-run batches per arm:

| FP32 elements | Ordinary eager | Fixed eager | Replay | Eager null |
|---:|---:|---:|---:|---:|
| 256 | 63.71 [63.56, 63.82] | 46.38 [46.30, 46.47] | 41.28 [41.19, 41.37] | 63.98 [63.91, 66.09] |
| 16,384 | 125.22 [125.10, 125.48] | 106.84 [106.72, 107.04] | 102.77 [102.73, 102.86] | 124.94 [124.75, 125.15] |

Both shapes traced three single-call eager submissions, one three-call
prepared-eager submission, and one three-call graph replay. Most of the
observed eager-to-replay difference was already present with fixed
bindings and one fence. The original warm no-record and recapture invocation
medians were 48.28 and 81.74 us at 256 elements, and 114.52 and 152.85 us
at 16,384 elements. No-record always preceded recapture, so these are run
latencies, not isolated capture costs or a break-even estimate.

The host lock was held, no foreign compute PID was sampled on the GPU,
and warm clock samples were 1,980 MHz. The closing repeat moved at most
0.3% on the three measured paths and 3.2% on the eager null. All four
lanes charged 2 MiB of retained Device backing at both widths under a
64 MiB ledger limit. This does not resolve sub-granule lifetime differences
or CUDA graph driver overhead.

### Counterbalanced warm recapture

A release rerun on runtime revision `901b2ffa9`, with the matched-input
protocol above, used one H200 (driver 580.196.07, CUDA 13.5.79) under the
shared host lock with four GPU-local CPUs and two Rayon workers. Other GPUs
on the host were active; no foreign process was sampled on the measured GPU,
and sampled warm SM clocks held at 1,980 MHz. The trace matched the original
submission counts, changed-input outputs passed, and each lane still charged
2 MiB of Device backing.

The table gives paired differences in microseconds per invocation, as
median [min, max]. Each warm order has four pairs; each steady difference has
eight pairs of 384-run batches.

| FP32 elements | Recapture minus no-record, no-record first | Recapture minus no-record, recapture first | Fixed eager minus replay |
|---:|---:|---:|---:|
| 256 | 31.64 [29.38, 33.95] | 33.93 [31.51, 34.39] | 3.71 [3.67, 6.35] |
| 16,384 | 36.78 [29.89, 38.81] | 37.71 [33.02, 40.76] | 3.48 [-0.44, 3.85] |

The closing steady repeat moved by at most 0.7%. The largest absolute paired
eager/null difference was 0.83 us at 256 elements and 2.40 us at 16,384. At
256 elements, the order-specific warm medians and the paired steady median
imply roughly 9–10 subsequent replays to recover the extra warm invocation.
At 16,384 elements, one steady pair favored fixed eager, so this run does not
give a stable break-even. These are synthetic warm recapture observations,
not cold capture costs, model throughput, or admission thresholds.

## Multi-component / routed decoders (step-inputs capture, default-on)

A multi-component pipeline decoder (e.g. gemma-3n / gemma4-e2b, and the
GQA layers of the 35B-A3B class) consumes per-step `inputs_embeds` and/or routed
ports supplied by upstream components (the embedding model) each decode step.
The captured single-token fast path (`run_bound_step`) writes those one-token
tensors into **persistent** device bindings instead of rebuilding owned uploads,
so the routed decode step reuses the captured graph exactly like a plain
token-id decode — recovering the graph-capture perf that the eager owned-input
path forfeits.

This path is **on by default** for capture-eligible decoders. The environment
variable `NXRT_NATIVE_DECODER_CAPTURE_STEP_INPUTS` is an **opt-out escape
hatch**:

- unset (or any truthy/unrecognized value) — capture-on (the default);
- `0` / `false` / `no` / `off` — force the eager owned-input path.

The same eligibility checks apply to routed inputs. For example, exposing a
growing logical KV prefix or a mask that depends on a changing shape can make
the binding unsuitable for replay. Read the capture and replay counters rather
than inferring capture from the setting alone.

## Interaction with weight offload and VMM remap

Several measured facts constrain how capture composes with the memory system;
the full analysis and the audit table live in
[`MEMORY_ARCHITECTURE.md`](../memory/MEMORY_ARCHITECTURE.md), which is the single source
for KV geometry and residency. This section only summarises the results that
touch capture.

- **Offload and capture are no longer mutually exclusive (#796).** They were:
  the weight pager's alloc/copy/free operations are capture-illegal, so enabling
  offload used to disable capture, and the models that most needed offload lost
  the 154 → 34 graph-segment collapse landed by #708/#728/#757. #796 removed the
  exclusion by paging weights under a **stable virtual address** — a page-in
  remaps physical granules at the same VA instead of returning a new pointer that
  would invalidate the capture. Capture-under-offload is now gated on
  `weight_offload_enabled && !weight_offload_stable_va`, i.e. it is allowed on the
  stable-VA path and pinned by the #796 unit tests
  (`weight_offload_on_stable_va_path_keeps_graph_capture`).
- **Managed no-spill VMM is the default (#798).** On native CUDA the
  authority-governed VMM path is selected by default with automatic weight
  streaming when a model exceeds the resolved budget. A model that fits does
  **not** page: the default-flag run measures `FullResident`, offload off, **0
  page-ins**. Growth on this default path is in-place VMM at a stable base VA, so
  a captured decode graph survives KV bucket growth (below).
- **A captured graph survives a VMM remap at the same virtual address (#727).**
  A graph instantiated before `cuMemUnmap`/`cuMemCreate`/`cuMemMap` at the same
  VA replays correctly afterwards and writes into the **new** physical pages —
  sentinel-proven in
  `crates/nxrt-cuda-memory/tests/vmm_graph_remap_gpu.rs`; one physical
  handle mapped at two VAs is readable through either. **Not proven, treated as
  unsafe:** unmapping while a replay is in flight; and `cuMemMap` *during*
  capture returns `CUDA_SUCCESS` but is not proven replayable, so growth is
  issued outside the captured segment. This survivability is the premise under
  #796.
- **Growth invalidation is now conditional (#811).** The engine no longer
  invalidates the captured graph on every KV bucket growth. On the seq-major
  fixed full-context-stride path, growth commits token stripes on demand while
  device pointers and physical shapes stay unchanged, batch-0 addressing is
  capacity-independent, and the mask is fully committed — so the graph is
  **kept**, with a named keep reason listing those four checked dependencies, and
  growth-attributable invalidations fall **3 → 0**. Head-major still invalidates,
  correctly, because it re-strides every head stripe and moves 688,576 bytes per
  growth. A defense-in-depth signature check (device pointer + physical shape per
  binding, compared before/after the commit) forces invalidation if anything
  unexpectedly moved; a negative-oracle test fails if a graph is ever kept across
  a growth that genuinely moved bytes.

### A `captures=0` reading that was a process artifact, not a model gate (#804/#807)

The process-wide `RuntimeConfig` is a snapshot frozen on first read. A
capture-OFF phase that set `NXRT_CUDA_GRAPH=0` *after* that snapshot was
already frozen had no effect, and a long-lived process then reported `captures=0`
— which #801 (and a merged PR body) misattributed to a model capture gate. #804
found the real cause was the cached, frozen env value; **two PRs drew wrong
conclusions from that number**. The lesson: anything that reads process-frozen
config must run in its own process, and capture counters must be read per
process. #807 added a debug-only freeze guard that panics if a variable feeding
the frozen snapshot is mutated after freeze.

# Fork cost at a page boundary

On an M5 Ultra, grouping two compatible paged reads into one Attention
reduced the warm median time from fork through publication by **49.6%**
at 16 rows and **50.0%** at 19 rows. It was faster in all six matched
pairs at each cut. There were three Metal submissions per fork, down
from six. The ordinary tensor path remained faster on CPU. This small
fixture measures scheduling overhead and cannot establish a model speedup.

## Work and correctness

The [test](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/probe.rs)
pins an immutable FP32 prefix, forks, appends one of two alternating rows,
reads with two different queries and publishes the child. There are four Q
heads, two K/V heads, key width two and value width three. Every invocation
checks both contexts against a scalar FP64 oracle (absolute error below
`3e-5`) and every exported K/V element for equality. The original pin must
still match its seed. No child becomes the next parent.

- **Dense** uses two opset 29 Concat nodes and two Attention nodes. Each
  invocation returns both contexts and 680 or 800 bytes of present tensors.
- **Paged** recognizes a portable update, seeds a 16-row page store on CPU
  and stages one private append. CPU reads pages directly. Metal reads a
  persistent shared replica with a 1,304-byte payload. The graph placement
  is exclusive, with every prepared graph node checked for plugin ownership.
  Page ownership and writes stay on the host.
- **Serial** runs the original Metal replica at [352288b12](https://github.com/justinchuby/nxrt/commit/352288b125a3c6c330d70c931ba3a885ecd9d334).
  The new paged path groups Q by KV head, reader, then query head within
  the group. The identical plugin handles both cases. The serial version
  executes twice and the new version executes once.
- **Split** uses the same paged Metal inputs and reader with
  `NXRT_DRIFT_COMPILE_PARTITION=0`. The traces also verify the graph
  count in each execution mode. There were no captured segments.

## Results

Each value is the median of six fresh processes. Brackets give the observed
range of per-process warm p50s. Each process times the first fork, skips
eight warmups and reports nearest-rank quantiles over 128 forks.
The timer starts before fork and reservation and ends after synchronous
context completion and publication. Validation, explicit test export and
child destruction are outside the timer. The paged path includes traffic
metering. [Raw samples](fork.csv) retain all repetitions.

|Path|Prefix|Setup ms|First µs|Warm p50 µs [range]|Warm p95 µs|Peak RSS MiB|
|---|---:|---:|---:|---:|---:|---:|
|CPU dense|16|4.76|58.00|3.69 [3.62–3.71]|3.75|19.45|
|CPU dense|19|4.75|57.69|3.79 [3.79–3.83]|3.88|19.41|
|CPU paged|16|0.35|16.90|13.35 [13.29–13.38]|13.92|12.87|
|CPU paged|19|0.35|21.25|17.02 [16.88–17.08]|17.44|12.87|
|Metal dense|16|38.93|5270.73|266.77 [260.67–268.08]|295.27|62.55|
|Metal dense|19|39.17|5285.81|268.21 [259.67–269.46]|293.35|62.62|
|Metal serial|16|39.52|5562.02|508.29 [502.96–515.62]|552.67|65.02|
|Metal serial|19|39.73|5572.77|512.71 [503.96–515.88]|550.25|64.88|
|Metal paged|16|39.72|5307.21|256.00 [253.38–258.88]|297.75|65.19|
|Metal paged|19|39.67|5337.38|256.17 [254.92–257.46]|294.19|65.21|
|Metal split|16|30.86|15314.56|1055.00 [1046.33–1062.88]|1300.65|65.77|
|Metal split|19|30.97|15315.33|1054.38 [1039.42–1258.96]|1301.27|65.73|

Setup includes graph or program construction and provider loading where
applicable. The first call can include lazy compilation. System caches
were left intact. Seed timing is separate because dense wraps prepared
tensors while paged runs a CPU prefix chunk. Peak RSS covers the full
process including validation. It cannot isolate device memory. This
fixture measures neither long-context throughput nor full-model speed.

## Where bytes move

The table records the original run. The current
[fork test](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/probe.rs)
requires **40 later replica KV bytes at both cuts**. At 19 rows, the
reader reuses the three committed rows copied from the same parent on
the previous fork. The source store still copies a private 640-byte page.
All timings and raw samples in this report predate this change.

|Committed rows|Store peak B|COW B/fork|Rollback snapshot B/fork|First replica KV B|Later replica KV B|
|---:|---:|---:|---:|---:|---:|
|16|1,920|0|0|680|40|
|19|1,920|640|0|800|160|

Three 640-byte pages are provisioned. At 19 rows each child copies the
partly occupied tail into an available page. The Host stores validate
every component before the first write and claim the slot after success.
Across 137 calls that is 87,680 COW bytes and zero rollback bytes. No pages
migrated. The [earlier run](https://github.com/justinchuby/nxrt/blob/ddfd2a0d7fcee219d8d4b9cb352334f771ea54af/docs/validation/state-kv/fork.md)
measured 87,680 bytes of rollback clones and a 2,560-byte store peak at
the same cut. Both paths still need space for the private page. The
difference concerns store payload only. The builds also differ in session
and provider code, so the timings cannot isolate the copy change.

The peak tracks page payload and rollback scratch. Replica storage is
separate. All Metal replica paths also write 16 index bytes initially
and zero thereafter, with no clears. Full paged exports occur only for
test validation.

[Separate traces](fork_transfers.csv) sum backend counters across both
readers for one warm invocation. The driver rejects variation in these
counts across the 128 warm calls. Wait times include tracing.

|Metal path|Graphs|Submissions|Host input B at 16 / 19|Repacked B at 16 / 19|
|---|---:|---:|---:|---:|
|Dense|1|3|744 / 864|744 / 864|
|Serial|2|6|72 / 72|72 / 72|
|Paged|1|3|68 / 68|68 / 68|
|Split|5|15|2,644 / 2,644|2,644 / 2,644|

These counters describe different boundaries. A shared replica write, a
backend input binding and a repack can concern the same bytes. Adding them
would overstate physical transfers. On the compiled path the repack
difference is four bytes. The main reduction is in executions and waits.
The packed session needs both Q rows and both output rows live at once.
A persistent binding budget can still select the serial path.

## Eight branches at 32K

The [Native CPU trace](../../../crates/nxrt-engine/tests/state_kv_pages/batch/agents.rs)
keeps eight divergent children live at once. Each child starts from either
its own pinned copy of the prefix or one shared pin and commits a distinct
row. Both arms use the same two-reader `pkg.nxrt.state` program. The trace
uses a single FP32 layer, two query heads, one KV head, key width two and
value width three. Each 16-row page holds 320 bytes.

|Prefix rows|Eight pinned copies + children, B|One pin + children, B|COW bytes per child in either arm|Logical KV reads per child, B|
|---:|---:|---:|---:|---:|
|32,768|5,245,440|657,920|0|2,621,520|
|32,771|5,248,000|658,240|320|2,621,760|

The counts cover unique live page payload at peak and match the pool grant.
At the second cut each child splits only the partially filled page. Releasing
the pins drops the original partial pages. Every child still references
2,049 pages in both arms. Sharing reduces physical storage while each query
still reads its full history. The trace checks identical outputs across arms
and compares both readers with a uniform-attention FP32 sum.

After releasing the pins, rewind one child to 32,767 rows and rewrite its
last slot. The shared arm copies one additional page. The independent arm
copies none. A shorter cursor cannot shorten the initialized physical span
needed by the other seven children. Check every sibling's cursor and KV
contents after removing the edited child, then release all storage.

This is a sequential, synthetic ownership test. The byte counts exclude
metadata, verification exports and kernel workspace. They do not measure
RSS, memory bus traffic, concurrent throughput or full-model latency.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort --test_arg=eight_agents_share
```

## Reproduce

Apple M5 Ultra, macOS 27.2.1, Rust 1.100.1 release on `352288b12` with
and without the replica scheduling change. The [driver](fork_probe.py) holds the shared Darwin host lock,
checks artifact digests before every process and waits for GPU utilization
at or below 10% and no observed compiler or linker. It alternates prefix
and CPU order, exercises every permutation of dense, paged and split
Metal, and alternates serial and packed order within each adjacent pair.
The trace runs use separate processes. Each exact selector must run once
and report 137 checks. ORT is unavailable. Every untraced run sampled
0% GPU usage before launch. The one-minute system load average ranged
from 4.02 to 4.70 at the sweep and round boundaries. The shared lock
does not exclude unrelated host activity.

```sh
cargo build --release --locked -p nxrt-ep-drift --no-default-features
cargo test --release --locked -p nxrt-engine --test state_kv_pages \
  --features workflow-test-support --no-run
export NXRT_TEST_PLUGIN_PATH="$PWD/target/release/libnxrt_ep_drift.dylib"
export NXRT_ML_DRIFT_BACKEND_LIBRARY=/trusted/path/libnxrt_drift_metal.dylib
# Build the same test at 352288b12 in a separate tree for SERIAL_BINARY.
# Omit the last argument to run just the current implementation.
python3 docs/validation/state-kv/fork_probe.py "$TEST_BINARY" /tmp/fork-results "$SERIAL_BINARY"
```

|Artifact|SHA-256|
|---|---|
|serial|e31705e86226432bf824d0eb4f658567f1be9a557089978fca9bc890d61d6549|
|state_kv_pages-5a0eb4012448d6b6|d85fc9437e8c795062edfa12a7a0df49ae0035a17655957cda2628d2645fcecc|
|libnxrt_ep_drift.dylib|8c137ca0561629279122c4acf5ea83c0d93b246b1b44cc1f00c9dcf5f92724f3|
|libnxrt_drift_metal.dylib|a21b9ace21a33f507b22b9d7ddc22b1183ce8a27197209ee2e44f84c56d6753d|

## Resuming eight branches on Metal

Start with one or eight independent imports of the same 32,767-row
snapshot. Keep the parents pinned. Append one distinct value per branch,
reverse the batch and cross the 32K boundary. Each query sees the first
and last restored values and its own new rows. Both arms check all output
channels and release every page. There is one FP32 KV head of width 32,
two query heads, 16 rows per page and a fixed replica binding per run.

|Bytes|One shared root|Eight independent roots|
|---|---:|---:|
|Host page store peak|8,454,144|67,174,400|
|Replica binding budget|8,519,776|67,211,360|
|Host tail copies, eight pages|32,768|32,768|
|First replica KV writes|8,417,280|67,108,864|
|First clear / table writes|32,768 / 65,568|32,768 / 65,568|
|Reordered KV / table writes|2,048 / 64|2,048 / 65,568|
|Metal after binding, before first step|8,912,896|67,616,768|
|Metal after either completed step|17,711,104|135,102,464|
|Process peak footprint, two runs|1,183,451,032 / 1,186,678,680|1,370,441,720 / 1,319,765,912|

The shared case changes only two page IDs per lane. Replica counters
measure writes into the binding. Metal can allocate additional storage
on first use. The default device's `currentAllocatedSize` was 65,536 bytes
after import and 458,752 after teardown in all four processes. These are
samples of resource allocation, without physical residency or within-step
peak information. Process footprint includes compilation and Host data.
The columns cover separate accounting scopes and should not be added.

Baseline at efbc3b6c3 on M5 Ultra, macOS 27.2.1, debug plugin SHA-256
`3302e031a275297bac8c920bfbd017b6b3dc69794c8b6f4fadf6e2bb05ff126f`,
same Metal backend digest as above. Run on an idle device under the host
lock, with Metal timing disabled and one exact test per process.

```sh
cargo build --locked -p nxrt-ep-drift --lib
bazelisk test //:nxrt-engine-test-state_kv_pages
export NXRT_TEST_PLUGIN_PATH="$PWD/target/debug/libnxrt_ep_drift.dylib"
export NXRT_ML_DRIFT_BACKEND_LIBRARY=/trusted/path/libnxrt_drift_metal.dylib
export NXRT_DRIFT_COMPILE_PARTITION=1 NXRT_ORT_LIB=/nonexistent/nxrt-no-ort
export RUST_MIN_STACK=16777216
for arm in shared_prefix independent_prefixes independent_prefixes shared_prefix
do
  /usr/bin/time -l bazel-bin/_nxrt-engine-test-state_kv_pages --ignored \
    --test-threads=1 --nocapture --exact "replica::dispatch::import::metal_$arm"
done
```

### Direct indexed pool inputs

Drift now presents an aligned FP32 pool as a flat port. The shader uses
the page table, token offset and KV head to address a vector in place.
This keeps Metal from allocating a second pool to rearrange channel
slices. A regular Host binding can still require a full upload. Use
`shared_replica` with the plugin allocator for directly accessible storage.
Widths with a partial final vector keep per-row padding independently for
K and V. The public pool shapes and logical attention lengths are unchanged.

Repeat the procedure above for each arm below in old/new/new/old order,
changing only `NXRT_TEST_PLUGIN_PATH` between processes. Use the same
updated test executable throughout. The third arm uses eight distinct
roots with plugin-shared buffers. All values are bytes. Each Metal entry
gives the sample after binding followed by the sample after the first
append. Both repetitions matched and reordering kept the latter value.

|Exact suffix after `metal_`|Old Metal|Flat Metal|Old process peak range|Flat process peak range|
|---|---:|---:|---:|---:|
|`shared_prefix`|8,912,896 → 17,711,104|458,752 → 8,994,816|1,022,412,480–1,023,428,192|1,007,535,640–1,007,617,632|
|`independent_prefixes`|67,616,768 → 135,102,464|458,752 → 67,682,304|1,210,320,600–1,214,007,024|1,137,772,200–1,139,000,976|
|`independent_shared_storage`|134,840,320 → 135,102,464|67,682,304 → 67,682,304|1,213,728,448–1,214,842,656|1,134,036,576–1,142,114,008|

In the shared-storage arm the 67,207,300-byte grant covers KV, block
table, slot map, past lengths and cumulative lengths. The allocator
zeroes these buffers. The first step writes 65,532 table bytes and
clears no additional KV. Reordering still writes 2,048 KV bytes and
65,568 table bytes. All twelve runs ended at 458,752 Metal bytes after
release. Compare process footprints only within this sweep. Neither
counter measures transfer traffic inside the driver.

Same machine, backend and old plugin as above. SHA-256 for the new plugin
was `5d1fa5ca981bcdcc36103ed16dc9c2c8481085f2085cf1ac1b6f6427afbd9557`
and for the Bazel test executable
`7e75dbd802b27363cd6389bf67ef543f63b23f10ad87bfaa43ee98bdc84242cc`.

## Alternating sessions

How much work does the first single-row call repeat after a wider session
has populated the same 32K history? The [test](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/import/sessions.rs)
imports 32,760 FP32 rows with zero keys and unit values. Two independently
compiled Metal sessions append 8, 1, 8 and 1 rows to one committed history.
Both use pages of 16 rows, one KV head of width 32 and two query heads.
Each query checks all 64 outputs against the running mean and each publish
checks the new length. Drop the wide session before the last call.

|Measurement|Private replicas|One shared replica|
|---|---:|---:|
|First single-row call, ms|53.004–54.546|12.879–13.557|
|K/V bytes written on that call|8,388,864|256|
|K/V bytes written on the other three calls, in order|8,388,608 / 2,304 / 2,560|8,388,608 / 2,048 / 256|
|External grant, bytes|16,859,288|8,466,568|
|Metal bytes sampled after first single-row call|17,645,568|9,224,192|
|Metal bytes sampled after last call|9,142,272|9,224,192|
|Process peak footprint, bytes|1,227,442,000–1,231,177,528|1,218,955,064–1,222,264,656|

The shared group retains the wide table until the last session drops.
The smaller batch needs an 8,196-byte table. Both arms wrote
65,504 / 8,192 / 32 / 0 index bytes. The budget test checks denial,
release and retry. Both arms can reserve the full grant again after drop.
Metal samples exclude within-call peaks. Process peaks include compilation
and host memory.

These are host writes into the replica. Separate runs with
`NXRT_DRIFT_METAL_TIMING=1` reported one submission per call in both arms
and first single-row waits of 4.676 / 4.676 ms versus 4.551 / 4.582 ms.
Adding `NXRT_DRIFT_METAL_TRANSFER_TIMING=1` split submissions and reported
the same host input counts in both arms (2,080 bytes wide and 260 single).
Neither diagnostic enters the wall times.

On the same M5 Ultra with the plugin and backend above, run the Bazel
debug test binary (SHA-256
`99ff856c77435fc99195de0ba5e2714086600ea91c65233fd6d3fd9bc4d8a90a`)
under the Darwin host lock with an idle GPU and no competing builds.
Set the backend library to the trusted local build. Start with other NXRT
flags unset. Each process measures `stage_chunks` including reservation,
projection and synchronous execution. Compilation, import, checks and
publication fall outside the interval. This measures a single reader
handoff and gives no end-to-end model throughput estimate.

```sh
export NXRT_TEST_PLUGIN_PATH="$PWD/target/debug/libnxrt_ep_drift.dylib"
export NXRT_ML_DRIFT_BACKEND_LIBRARY=/trusted/path/libnxrt_drift_metal.dylib
export RUST_MIN_STACK=16777216 NXRT_ORT_LIB=/nonexistent/nxrt-no-ort NXRT_DRIFT_COMPILE_PARTITION=1
p=private_replicas
s=one_replica
for arm in sibling_table_budget_released_on_drop "$p" "$s" "$s" "$p" "$s" "$p" "$p" "$s"; do
  /usr/bin/time -l bazel-bin/_nxrt-engine-test-state_kv_pages \
    --exact "replica::dispatch::import::sessions::metal_$arm" \
    --ignored --test-threads=1 --nocapture || exit 1
done
```

### Replacing a decoder at 32K

Keep the same shared grant of 8,466,568 bytes. Compile two single-row
sessions before dropping either. Run the first after the wide append,
drop it, run the wide session again, then finish on the replacement.
Use the same plugin, environment and Darwin lock as above.

```sh
bazel-bin/_nxrt-engine-test-state_kv_pages --ignored --test-threads=1 --nocapture \
  replica::dispatch::import::sessions::metal_
```

Check five passes including the cancellation case below. On M5 Ultra the previous implementation requested
another 8,196 bytes and failed admission. Sharing the exact single-row
table let the replacement append at length 32,777 with 256 K/V bytes
written and zero index bytes changed. Every context matched the running
mean. The separate budget test admits a different table size only after
both readers of the old size drop. These are replica payloads and Host
writes. Each compiled graph can still allocate its own device resources.

### Cancel after a complete wide call

A shared replica can contain rows that no caller has committed. At 32,768
committed rows, run eight updates with deliberately negative values on the
wide reader. Verify the complete output and cancel before publication.
Keep that result alive while the single-row reader publishes a positive
value at the same position. The cancelled writer must lose its late
publication attempt. Continue on both widths, checking every context
against the running mean of committed values. Release both readers and
reserve the entire grant again. The CPU version uses a 64-row boundary.

[Measurements](sessions.csv) on Apple M5 Ultra, macOS 27.2.1, Bazel debug
build from a1147412c plus this probe. Each pair lists two fresh processes
in opposite arm orders. Single-row metrics cover the first narrow call.
The retry times exclude the cancelled forward.

|Observation|Private replicas|Shared replica|Shared after cancellation|
|---|---:|---:|---:|
|Replica grant, B|16,859,288|8,466,568|8,466,568|
|Largest observed Metal allocation total, B|17,645,568|9,224,192|9,224,192|
|After dropping both readers, B|720,896|720,896|720,896|
|Single-row K/V writes, B|8,388,864|256|256|
|Single-row wall time, ms|41.771 / 41.966|7.288 / 7.300|6.585 / 7.062|
|Single-row traced wait, ms|4.887 / 4.737|4.641 / 4.025|4.612 / 4.355|
|Process peak footprint, plain runs, B|2,345,339,376 / 2,342,718,008|2,335,705,608 / 2,333,248,032|2,332,379,656 / 2,334,165,560|

The cancelled call wrote 2,048 K/V bytes and 32 index bytes. All three
arms wrote 8,192 index bytes on the narrow call. Split transfer traces
reported 260 Host input bytes on that call, separate from replica writes.
Tracing transfers split one submission into three. The wait column uses
timing alone. Plain runs enable neither trace nor allocation sampling.
Two repetitions show this fixture's costs and cannot rank the two shared
cases or predict model throughput.

A separate thread polls the default device's `currentAllocatedSize`
during each `stage_chunks` with a 100 µs timeout between polls. Include
the readings immediately before and after. Each call had at least 24
interior polls. This is a sampled lower bound on the process's Metal
allocation peak. It can miss transients and does not measure physical
residency. The process footprint from `/usr/bin/time -l` includes startup
and compilation. These numbers overlap on unified memory.

Reproduce with the trusted plugin and backend paths above. The
[driver](sessions_probe.py) holds the Darwin lock, checks the host before
each run, pins artifact digests and keeps the logs in a new directory.

```sh
bazelisk build //:_nxrt-engine-test-state_kv_pages //:nxrt-ep-drift-cdylib
export NXRT_TEST_PLUGIN_PATH="$PWD/bazel-bin/libnxrt_ep_drift.dylib"
python3 docs/validation/state-kv/sessions_probe.py \
  bazel-bin/_nxrt-engine-test-state_kv_pages /tmp/session-results
```

SHA-256 digests for these runs

- Test binary `16054ee9fcf3dfed32d96fd05c978a4e1519636dd9b5f62ac619e86cc05e3de5`
- Plugin `7a8aed2d3eeea66de079a3b7baea6640ea1a8b87975b36b8cb38af4326f0215a`
- Backend `a9d75ae59cce8648a59cec4bc8d302a5ca9b8becc56184413d6a61d7aab4b143`

# Fork cost at a page boundary

The two paths compute the same two attention results and the same published
K/V state. On this small fixture the ordinary tensor graph has the lower
warm median on both processors. The shared Metal replica reduces repeated
packing but requires two graph executions for the two readers. Compare
against both the ordinary tensor path and the same paged computation with
partition compilation disabled before choosing a placement.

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
- **Split** uses the same paged Metal inputs and reader with
  `NXRT_DRIFT_COMPILE_PARTITION=0`. The trace must distinguish all three
  Metal paths. There were no captured segments.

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
|CPU dense|16|5.55|67.04|4.04 [3.75–4.46]|4.81|17.78|
|CPU dense|19|5.55|67.54|4.17 [4.12–4.67]|4.96|17.79|
|CPU paged|16|0.42|18.54|15.46 [14.75–17.08]|16.96|10.84|
|CPU paged|19|0.42|23.98|19.88 [18.33–21.42]|22.08|10.85|
|Metal dense|16|75.13|6117.75|275.65 [263.46–293.04]|1008.65|152.35|
|Metal dense|19|75.99|6137.08|271.19 [256.50–288.08]|988.40|152.46|
|Metal paged|16|75.97|6732.44|502.04 [481.25–523.42]|1247.96|153.86|
|Metal paged|19|74.91|6951.31|505.35 [497.62–512.08]|1225.83|153.66|
|Metal split|16|42.95|45438.15|2174.00 [2110.08–2210.88]|2393.00|154.76|
|Metal split|19|43.04|44628.60|2179.77 [2040.25–2339.00]|2386.04|154.45|

Setup includes graph or program construction and provider loading where
applicable. The first call can include lazy compilation. System caches
were left intact. Seed timing is separate because dense wraps prepared
tensors while paged runs a CPU prefix chunk. Peak RSS covers the full
process including validation. It cannot isolate device memory. This
fixture measures neither long-context throughput nor full-model speed.

## Where bytes move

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
separate. Both Metal replica paths also write 16 index bytes initially
and zero thereafter, with no clears. Full paged exports occur only for
test validation.

[Separate traces](fork_transfers.csv) sum backend counters across both
readers for one warm invocation. The driver rejects variation in these
counts across the 128 warm calls. Wait times include tracing.

|Metal path|Graphs|Submissions|Host input B at 16 / 19|Repacked B at 16 / 19|
|---|---:|---:|---:|---:|
|Dense|1|3|744 / 864|744 / 864|
|Paged|2|6|320 / 320|64 / 64|
|Split|10|30|5,472 / 5,472|5,216 / 5,216|

These counters describe different boundaries. A shared replica write, a
backend input binding and a repack can concern the same bytes. Adding them
would overstate physical transfers. Fusing both readers into one dispatch
is a candidate for a separate experiment.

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

Apple M5 Ultra, macOS 27.2.1, Rust 1.100.1 release on `c3b6305b2` plus
the atomic page reuse change. The [driver](fork_probe.py) holds the shared Darwin host lock,
checks artifact digests before every process and waits for GPU utilization
at or below 10% and no observed compiler or linker. It alternates prefix
and CPU order and exercises every permutation of the three Metal paths.
The trace runs use separate processes. Each exact selector must run once
and report 137 checks. ORT is unavailable. Every untraced run sampled
0% GPU usage before launch. The one-minute system load average ranged
from 13.27 to 14.17 at the sweep and round boundaries. The shared lock
does not exclude unrelated host activity.

```sh
cargo build --release --locked -p nxrt-ep-drift --no-default-features
cargo test --release --locked -p nxrt-engine --test state_kv_pages \
  --features workflow-test-support --no-run
export NXRT_TEST_PLUGIN_PATH="$PWD/target/release/libnxrt_ep_drift.dylib"
export NXRT_ML_DRIFT_BACKEND_LIBRARY=/trusted/path/libnxrt_drift_metal.dylib
# Supply the executable reported by Cargo and a new directory.
python3 docs/validation/state-kv/fork_probe.py "$TEST_BINARY" /tmp/fork-results
```

|Artifact|SHA-256|
|---|---|
|state_kv_pages-d4e89b8f3a86df14|d3c06345e715f20aa5f88c311b0a41d32c9a6551d460038e90611f0cfe605494|
|libnxrt_ep_drift.dylib|aa6ce55850a1b682d269d80f375a7dc5162e6eb6bff2a10ea0385f5923df00c7|
|libnxrt_drift_metal.dylib|a21b9ace21a33f507b22b9d7ddc22b1183ce8a27197209ee2e44f84c56d6753d|

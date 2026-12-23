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
|CPU dense|16|6.07|66.27|4.79 [3.79–4.88]|4.96|17.61|
|CPU dense|19|6.08|65.40|4.94 [3.83–5.00]|5.10|17.62|
|CPU paged|16|0.45|20.58|17.42 [17.12–17.67]|18.13|10.79|
|CPU paged|19|0.44|27.33|22.12 [17.21–24.58]|23.77|10.81|
|Metal dense|16|74.40|5789.62|264.46 [251.75–271.33]|1031.54|151.97|
|Metal dense|19|74.13|5801.52|266.56 [258.38–268.58]|1007.29|152.16|
|Metal paged|16|73.89|6625.98|509.42 [506.88–516.46]|1614.81|153.17|
|Metal paged|19|75.98|6616.50|510.92 [501.54–518.71]|1205.15|153.08|
|Metal split|16|40.60|45485.38|2102.37 [2092.38–2130.38]|2324.94|154.15|
|Metal split|19|40.68|44904.10|2096.81 [2092.67–2142.38]|2329.90|154.05|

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
|19|2,560|640|640|800|160|

Three 640-byte pages are provisioned. At 19 rows each child copies the
partly occupied tail into an available page, then saves a separate page
for rollback. The counters in the CSV cover all 137 calls, including
87,680 bytes each of COW and snapshots at that cut. No pages migrated.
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

## Reproduce

Apple M5 Ultra, macOS 27.2.1, Rust 1.100.1 release on `a5ef8ce7c` plus
this test. The [driver](fork_probe.py) holds the shared Darwin host lock,
checks artifact digests before every process and waits for GPU utilization
at or below 10% and no observed compiler or linker. It alternates prefix
and CPU order and exercises every permutation of the three Metal paths.
The trace runs use separate processes. Each exact selector must run once
and report 137 checks. ORT is unavailable.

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
|state_kv_pages-d4e89b8f3a86df14|0f273d6a33bc54b8338178cd20fceeef2dd9e9ed2a6272dfc12be9dde79cf0c4|
|libnxrt_ep_drift.dylib|2f40787cc26d9d4acd75af71faeac581e744418321704123660f4a1f6e6cf7e9|
|libnxrt_drift_metal.dylib|a21b9ace21a33f507b22b9d7ddc22b1183ce8a27197209ee2e44f84c56d6753d|

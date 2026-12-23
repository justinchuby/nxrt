# Native Host scratch across sibling sessions

The [test](../../../crates/nxrt-session/tests/softmax_workspace/siblings.rs)
builds two CPU providers and two Native sessions with the same weight
group, process manager and Host ledger. Only the workspace pool changes.
An opset 29 graph runs two FP16 Softmax nodes along different axes. Each
uses the same FP32 scratch peak. An independent FP64 reduction rounds
each intermediate to FP16 and checks the final bytes.

Run `cargo test --locked -p nxrt-session --test softmax_workspace` with
`NXRT_ORT_LIB=/nonexistent/nxrt-no-ort`. The feedback test uses
`[2,3,4]` and `[1,3,4]` under a common 144-byte allowance. The threaded
matrix repeats both batches 1,024 times under a common 144 KiB allowance.

|Workspace ownership|Serial feedback|Serial threaded|Overlapping reservations|
|---|---:|---:|---:|
|Separate pools|144 B, two owners|144 KiB, two owners|144 KiB, two owners|
|One pool|96 B, one owner|96 KiB, one owner|144 KiB, two owners|

- **Serial.** A computes a candidate. While its write ticket and output
  are live, B runs on a separate head and publishes. A aborts and retries
  from the original version. Its original input and B's new output survive
  both session drops and trimming all idle backing.
- **Overlap.** Two threads reserve before either executes. Trimming cannot
  reclaim either allocation. The pair must have different allocation IDs.
  This guarantees overlapping lifetimes regardless of kernel scheduling.
- **Pressure.** With a 96-byte limit, pin the 48-byte lane, reject a
  simultaneous 96-byte reservation and rerun the first graph on the same
  allocation. Unpin and complete another call. The next larger reservation
  succeeds with a different allocation ID. The smaller graph reuses it.
  An escaped output survives trimming.

The tests check actual allocation identities, roles and charges against
both the process manager and the ledger. They require zero retained charge
after trimming. The budget and table cover only managed Host scratch.
Inputs, outputs, model weights and full process RSS are separate.

## Timing procedure

The [schedule probe](../../../crates/nxrt-session/tests/softmax_workspace/probe.rs)
uses the same threaded matrix. Hold the host benchmark lock across all
four rounds. On macOS use the wrapper below. For a single process under
an existing lock with ORT unavailable run

```sh
cargo test --release --locked -p nxrt-session --test softmax_workspace \
  -- --ignored --exact siblings::probe::sibling_schedule --nocapture
```

Rotate the starting mode each round. The first pair of calls on each fresh
pair of sessions is separate from 100 warm pairs. Time from A's preparation
through both checked outputs, including channel coordination. Report the
delay to B entering Run from that same start. It includes preparation and
scheduling. Session construction and post-step allocation checks are outside
the timer. Verify the same allocation IDs across all steps. The ordinary
test runs three pairs per mode and checks both active loans before release.
No latency threshold or speedup is implied by the memory results.

### Measured cost of waiting

On Apple M5 Ultra (30 logical CPUs, macOS 27.2.1), sharing the pool
saved 48 KiB only when B could wait for A. Overlap used the same 144 KiB
with either pool configuration. B started earlier with overlap in every
paired round. The warm pair p50 fell in 11 of 12 shared-pool comparisons
and 12 of 12 separate-pool comparisons. The test enforces overlapping
reservations. The OS decides how much computation runs concurrently.

[Raw measurements](scratch.csv) come from three release processes with
four rotated rounds each. Each column reports the median of 12 round
summaries per mode in microseconds. The range covers the smallest and
largest round p50. Each warm distribution contains 100 pairs.

|Pools|Schedule|Scratch KiB|First pair|Warm p50 (range)|Warm p95|B start p50|
|---|---|---:|---:|---:|---:|---:|
|Separate|Serial|144|299.1|192.8 (169.0–328.6)|251.5|105.9|
|Separate|Overlap|144|210.2|130.4 (121.8–217.0)|196.1|44.7|
|Shared|Serial|96|311.3|226.0 (170.2–307.7)|285.1|140.5|
|Shared|Overlap|144|205.9|186.4 (121.2–232.9)|242.2|43.6|

The warm p50 ranges overlap. Use this as evidence for budgeting the
live workspaces separately from the scheduling decision. These small
graphs give no universal latency threshold for selecting a schedule.

Measured at `829bbee61` with Rust 1.100.1 and ORT unavailable. The
executable SHA-256 was
`96fa58df386adeca014654f9e9641d7861338230c58974f4d314dda384589683`.
The wrapper held `/tmp/onnx-genai-hostlock-darwin.flock` throughout.
All four samples of one-minute load and cumulative pageouts read 5.55
and 1,280 respectively. Uncoordinated host activity remains possible.

### Reproduce the macOS comparison

Build first. Pass the exact executable Cargo reports for this invocation
to [scratch_probe.py](scratch_probe.py). The script holds the shared
Darwin lock across three fresh processes and checks the selected test,
mode order, byte counts and executable digest. It writes the per-round
measurements to stdout and the machine load and pageout counters to stderr.

```sh
TEST_EXECUTABLE=$(NXRT_ORT_LIB=/nonexistent/nxrt-no-ort cargo test --release --locked \
  -p nxrt-session --test softmax_workspace --no-run --message-format=json | python3 -c '
import json, sys
binary, = (r["executable"] for r in map(json.loads, sys.stdin)
           if r.get("executable") and r["target"]["name"] == "softmax_workspace")
print(binary)')
python3 docs/validation/state-kv/scratch_probe.py "$TEST_EXECUTABLE" > scratch.csv
```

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
four rounds. On macOS use the Darwin flock in
[stream_probe.py](stream_probe.py). With ORT unavailable run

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

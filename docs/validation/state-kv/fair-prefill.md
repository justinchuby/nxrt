# Fair prefill under continuous backfill

The [manager tests](../../../crates/nxrt-engine/src/batched.rs) run the
continuous batching workflow against a scripted decoder with fixed logits.
Every request arrives before the first step, asks for one greedy token and
must return token 2 once with the expected restored prefix length. Each trace
checks the total number of prompt tokens actually forwarded. Completion is
the one-based manager step that publishes the finished event, including queue
delay. Steps can have different costs. These counts establish service order
only. Device throughput and end-to-end time after tool use remain unmeasured.

## Waiting for a slot

ContinuousBatchManager::submit keeps FIFO order for ordinary requests.
Use submit_with_admission to set a priority and an optional exclusive
start_before deadline on the local monotonic clock. For example, a tool
result can request High priority while an offline run uses Low.

```rust
use nxrt_engine::{AdmissionOptions, Priority};
use std::time::{Duration, Instant};

let handle = manager.submit_with_admission(request, AdmissionOptions {
    priority: Priority::High,
    start_before: Some(Instant::now() + Duration::from_millis(250)),
})?;
```

Selection prefers higher priority, then earlier deadlines within a
priority, then arrival order. After a bypass the oldest waiter gets the
next selection. A request with N older waiters therefore gets a turn
within 2(N + 1) selections if it stays queued and slots keep opening.
There is no wall-clock bound on slot availability. The default FIFO path
takes constant time per queue removal and skips clock reads. A ranked
selection scans the queue. Expiry drains due requests in one pass.

A deadline already missed during submission returns AdmissionExpired.
The manager checks queued deadlines at admission polls, including when
all slots are busy. Each expired waiter receives one Rejected admission
with the same typed error and no token or terminal event. Pending
cancellation removes the waiter silently. Selection ends the deadline.
Active rows keep their state and existing cancellation boundaries.

The single-slot test queues ordinary work, admits an urgent request,
cancels one waiting sibling and advances the clock to another sibling's
deadline. Only the overdue waiter is rejected. The live row completes,
then the oldest request runs ahead of a second urgent arrival. The
scheduler tests also exercise 32 successive high-priority arrivals, FIFO
ties, an earlier cancelled timer and expiry at equality.

## One build log and 32 short requests

Three slots accept a 1,536-token log and 32 requests of 16 tokens each.
Two short slots can alternate indefinitely while the other finishes and
refills. The baseline with chunking disabled advances one token per active
row per forward. Both chunked runs use a cap of 512 with no active decoders.
All paths process 2,048 input tokens. Percentiles use nearest rank.

|Policy|Forwards|First short completion|Short p50 / p95 / p99 (steps)|Log completion|
|---|---:|---:|---:|---:|
|Chunking disabled|1,536|17|136 / 272 / 272|1,537|
|Shortest remaining first (530295d26)|35|2|17 / 32 / 33|36|
|Bounded bypass|35|2|20 / 35 / 36|10|

The old policy gave all 32 short requests service before the first log
chunk. The [scheduler](../../../crates/nxrt-scheduler/src/prefill.rs) now
allows one fresh single-chunk job to go first, then forces a cyclic pick.
The log's three chunks displace some short completions by up to three steps
at the reported percentiles. For W slots a continuously eligible row receives
service within 2W admitted chunks. Time waiting for admission, including
decode repayment, has no such bound.

## Yielding between Native forwards

A serving step may run one prefill span alongside decode work. A decoder
can have a tighter limit than the scheduler. For example, the manager
would previously offer 512 tokens while a Native slot with a cap of 64
processed eight forwards before the owner could poll for cancellation or
backfill. It also chose the shortest fresh prompt before checking whether
a required prefix checkpoint would split that prompt.

Offer the earliest pending checkpoint or configured execution boundary
at the row's restored cursor. The scheduler applies its own pacing limit
and grants a bypass only if the whole suffix fits.
A row reaching a private checkpoint competes for
the remaining tokens on a later step. A seven-token cancellation test
stops at four tokens, saves six privately, then reuses the slot without
publishing the cancelled cut.

This bounds the submitted span. Automatic kernel tiling, plugin shape
decomposition and a separately routed prefill worker may still do multiple
operations inside that span. A running forward retains its ownership
through completion. No layer-level cancellation is required.

### Native CPU comparison

The [Native test](../../../crates/nxrt-engine/src/engine/runtime/tests/native_delta.rs)
submits one 512-token log and 64 prompts of 16 tokens to three slots
before stepping. All 1,536 input rows are cold. Every request asks for
one greedy token. The synthetic CPU graph concatenates its history and
computes cumulative scores. The log needs contributions at both ends to
cross the threshold. Every token and terminal result must match an
independent unbatched run, including alternating short-prompt outcomes.

Apple M5 Ultra, macOS 27.2.1, Bazel fastbuild, ORT disabled. Alternate
the test binaries in ten pairs of fresh processes under the shared
Darwin benchmark lock. Each process warms both caps once, then runs
uncapped, 64, 64, uncapped. The baseline uses production code at
`f45a89019` with the same test and its original expected schedule.
Uncapped here disables Native chunking for this log. The scheduler's
512-token limit stays in effect. Both 64-token arms run eight log
forwards. The earlier manager counted them as one.

Times in µs use nearest rank from before submission to the step returning
the token event, or through drain for the batch. First short, log and
batch each have 20 observations per arm. Short percentiles pool 1,280
requests per arm. Times include queuing and test event handling and
exclude model load, tokenization, tool execution and network transport.

|Manager / Native cap|First short p50|All short p50 / p95 / p99|Log p50|Batch p50|Log step / final step|
|---|---:|---:|---:|---:|---:|
|Earlier / off|972|7057 / 12562 / 13386|762|12839|2 / 66|
|Current / off|929|6836 / 12352 / 13262|736|12512|2 / 66|
|Earlier / 64|2058|7976 / 13343 / 14205|1839|13592|2 / 66|
|Current / 64|645|8602 / 14026 / 14837|6367|14386|30 / 73|

At 64, every paired trial had a lower median wait for the first
short completion. Scheduling seven additional turns cost about 6% in median
batch time and increased short p95 by about 5%. The log finished while
short work was still queued, within the 48 granted chunks allowed for
eight spans at width three. This is an opt-in latency tradeoff on a tiny
CPU graph. Keep the default chunk sizes. Reproduce the current arms with

```sh
bazelisk test //:nxrt-engine-test --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=native_prefill_yields_to_short_rows_at_configured_boundaries \
  --test_arg=--nocapture --test_output=all
```

## Four simultaneous resumes

Each row restores 256 of 1,792 tokens. The 6,144 remaining tokens take 12
forwards and 13 manager steps in both runs. Shortest remaining first served
each row three times in succession, finishing at steps 4, 7, 10 and 13.
Rotating through all four rows finishes at 10, 11, 12 and 13. Completion
spread drops from nine steps to three at the cost of a later first result.

## Scoped serving

Run the [Rust service example](../../server/RUST_SERVING.md#partition-prefix-reuse-across-requests)
first. Then exercise the same partition boundary through the public client,
worker queue and serial engine.

```sh
bazelisk test //:nxrt-engine-test //:nxrt-serving-test //:nxrt-serving-test-runtime \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort --test_arg=scoped_serving_ \
  --test_output=all --nocache_test_results
```

Four tests check buffered and streamed chat, raw prompts, queue backfill
and temporary owner cleanup. A different scope and the unscoped partition
must miss. A cancelled standalone request must leave a live named session
usable even at the registry limit.

## Session admission

Check the [named session contract](../../server/RUST_SERVING.md#open-and-resume-a-named-session)
with the Native CPU fixture and an interpreted workflow.

```sh
bazelisk test //:nxrt-serving-test //:nxrt-serving-test-runtime //:nxrt-server-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort --test_arg=session_admission_ \
  --test_arg=concurrent_turns_on_one_session_do_not_lose_a_conversation \
  --test_output=all --nocache_test_results
```

Four tests check that an earlier message edit matches full rendering, a
missing ID cannot evict a replacement, a late first turn cannot overwrite
a committed version, and concurrent HTTP turns preserve every admitted turn.

## Versioned chat

Run the [delayed edit example](../../server/RUST_SERVING.md#resume-after-a-tool-wait),
then check the Native decoder, interpreted workflow and HTTP route.

```sh
bazelisk test //:nxrt-serving-test-runtime //:nxrt-server-test //:nxrt-serving-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort --test_arg=chat_revision_ \
  --test_arg=workflow_versions_reject_colliding_owners_and_delayed_turns \
  --test_arg=concurrent_turns_on_one_session_do_not_lose_a_conversation \
  --test_output=all --nocache_test_results
```

Five tests exercise edits, forks, stale tool returns, concurrent requests
and worker-local ID collisions. One deliberately leaves a workflow response
unread through a second HTTP turn and session deletion. Its count and
revision must still match the first turn.

For [interrupted streams](../../server/RUST_SERVING.md#check-what-survived-an-interrupted-stream)
run the following from the repository root.

```sh
bazelisk test //:nxrt-serving-test //:nxrt-serving-test-runtime \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=disconnected_turn_reports --test_arg=abandoned_turn_wakes \
  --test_arg=chat_revision --test_arg=versioned_native_turns \
  --test_arg=workflow_versions_reject --test_output=all
```

Expect four driver tests and two client tests. The Native worker pauses
after publishing one token. Disconnect before it can finish, both with
a one-token budget and with more work pending. The saved position must
stay at two (one prompt token and one generated token) after a successful
three-token edit whose reply is discarded. A command dropped without an
observation must wake both waiters with `Indeterminate`.

## Named branch selection

Run the [Rust client](../../../crates/nxrt-serving/tests/runtime.rs)
and [managed package](../../../crates/nxrt-server/src/tests/managed_package.rs)
checks from the repository root.

```sh
bazelisk test //:nxrt-serving-test-runtime //:nxrt-server-test //:nxrt-serving-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=named_version_ --test_arg=versioned_close_ \
  --test_arg=chat_revision_rejects_reused_name_ --test_output=all --nocache_test_results
```

Expect five tests. Native CPU selects a pinned grandchild after it
advances and closes. Compare the next output and cursor with a fresh run,
then restore and replay the earlier input. Refuse stale, busy or incomplete
paths without changing the parent. For a standalone `.nxrtpackage`, remove
the source directory, publish a live child from Rust and close the child.
Send the same input over HTTP to the parent and a fresh conversation.
The promoted history ends after one token. The fresh history emits two.
Check that [delayed cleanup](../../server/RUST_SERVING.md#discard-only-the-turn-you-observed)
leaves an edited child or a new owner with the same name and local ID
intact. Disconnect before and after detachment on Native and workflow
owners. Only a committed close should free a worker slot.

## Session publication

Run the [worker handoff example](../../state/NATIVE_SESSION_STATE.md#use-the-published-session-version)
and check local and peer forks, retirement failure and reload.

```sh
bazelisk test //:nxrt-serving-test //:nxrt-serving-test-runtime //:nxrt-server-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=transfer_receipt_ \
  --test_arg=workflow_handoff_rekeys_ \
  --test_arg=portable_peer_branch_ \
  --test_arg=failed_single_worker_ \
  --test_arg=portable_native_workflow_retirement_failure_ \
  --test_arg=portable_decoder_moves_between_ \
  --test_arg=named_version_ \
  --test_arg=parked_package_rejects_replacement \
  --test_arg=driver_fork_retains_source_lease \
  --test_arg=pinned_fork_serving_checks_ \
  --test_output=all --nocache_test_results
```

Expect 16 tests. A Rust client appends using the version returned by
the move and compares the output with a full replay. In a separate test,
the peer commits another turn before the source finishes retiring. Both
the original version and the returned version must then reject writes,
leaving that newer turn intact. This covers Native and workflow sessions.

## Sharing committed prefixes

When reuse is authorized and the Native slot supports snapshots, one
paced prefill can stop at the deepest complete block before the logits
row. The suffix competes for service on a later step. Each row keeps
at most one private checkpoint under a host memory lease. A failed
capture leaves generation usable. Only a committed row can publish to
the shared RAM/SSD store. Cancellation, failure and slot reuse discard
the provisional bytes.

The CPU `tiered_batch_` tests use three-token blocks. A seven-token prompt
saves six tokens, an extension to ten saves nine, and a named session in
a freshly opened engine restores nine from SSD. Another test fails one
suffix while its sibling commits. The compressed attention case checks
reuse with the group permission both enabled and disabled.

To verify [per-request scopes](../../state/NATIVE_SESSION_STATE.md#reuse-a-prefix-in-a-continuous-batch)
on the Native CPU backend, run these two tests from the repository root.

```sh
bazelisk test //:nxrt-engine-test --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=tiered_batch_scopes_ --test_output=all --nocache_test_results
```

One test admits B ahead of A and queues an unscoped request until a slot
opens. After flushing to SSD and reopening the engine, named sessions
submit the same ten tokens. A (all-zero ID), B and the unscoped session
restore 9, 6 and 3 tokens respectively and generate identical output.
The other test cancels A at the six-token boundary, commits B on the reused
slot, then checks that A misses, bypasses a warm cache with `cold_start`,
and finally restores its own six tokens.

For [exact recurrent checkpoints](../../state/NATIVE_SESSION_STATE.md#share-an-exact-checkpoint-between-a-batch-and-a-named-session),
use the compressed-state CPU fixture. The four tests run with ORT disabled.

```sh
bazelisk test //:nxrt-engine-test --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=recurrent_batch_ --test_output=all --nocache_test_results
```

- Seed three rows in a named session. Extend to five in a batch while a
  second scope misses. Check the reverse handoff and the final logits row.
- Cancel at the cut, fail on a bad suffix and retry. Check `cold_start`
  and a package that denies prefix reuse.
- With a six-token block available, request an earlier cut at five. Then
  restore six without a hint, request an exact cut at six and check that
  the next tie uses the in-memory checkpoint. Expect 12 restored tokens
  in `tiered_prefix_cache_stats()` and six in `recurrent_prefix_cache_stats()`.
- Clone a restored slot for rollback, release its source and force Host
  pressure. Check that eviction removes the index entry while the rollback
  still owns its funding and complete tensor contents. Reassignment starts empty.

## Failure isolation

Independent slots can share a scheduling step while owning separate
forwards. Opt in through `interleaves_independent_rows` only when a failed
row leaves its siblings valid. A rejected restore, mismatched cursor or
failed forward then retracts that request's staged tokens and restores
its admitted baseline. Rollback failure still stops the manager. A coupled
backend aborts every potentially affected row, including rows it may have
written before returning an error.

The `row_failure_` tests cover the first, middle and last slots of one
batch. A scripted decoder fails in the middle after two completed steps,
during prefill or at prefix restore. A shared forward fails after partial
writes. The Native CPU test triggers an invalid embedding lookup and
compares both siblings and a replacement request with separate greedy runs.

## Reproduce

```sh
bazelisk test //:nxrt-scheduler-test
bazelisk test //:nxrt-engine-test --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=prefill_trace_ --test_arg=--test-threads=1 --test_arg=--nocapture --test_output=all
```

The second command selects two tests. The historical measurements used
the same test additions on 530295d26 before the scheduling change. Both
fairness assertions failed there. The current tests print completion steps
in submission order and check the bounded service and rotation properties.

## Four interleaved clients on Native CPU

The [serving tests](../../../crates/nxrt-serving/src/driver/tests/admission_tests/bursts.rs)
exercise the registry and real worker queues separately from the scripted
scheduler above. To reproduce the traces from the repository root, run

```sh
bazelisk build //:nxrt-serving-test
(
  bin="$PWD/bazel-bin/_nxrt-serving-test"
  cd crates/nxrt-serving || exit 1
  export NXRT_ORT_LIB=/nonexistent/nxrt-no-ort RUST_MIN_STACK=16777216
  for trial in 1 2 3 4 5
  do
    "$bin" interleaved_resumes_match_resident_histories --nocapture || exit 1
  done
)
```

Apple M5 Ultra, macOS 27.2.1, Bazel fastbuild, tiny-llm, two CPU workers,
one Native session per worker, two registry slots and a 64 MiB Host limit.
Each client starts with an independent parked history. All four become
ready together. The caller rotates the starting client each round and
uses both workers in the same order in both arms. Serial waits for each
turn to park. Paired starts two turns together and waits for both to park
before starting the next pair. This tests a caller policy. The registry
does not queue retries or promise FIFO service.

Each fresh process ran serial, paired, paired, serial under a cooperative
host lock. Each arm supplied 40 bursts and 160 turns in total. Each turn
restored one checkpoint, consumed one new input ID, emitted two tokens,
checked the cursor, then exported and parked. All four histories matched
uninterrupted resident execution. No live sessions or leases remained
between bursts. The four parked payloads totaled 4,161–8,874 bytes.

|Measure in µs, nearest-rank p50 / p95 / p99|Serial|Paired|
|---|---:|---:|
|Caller wait before restore|2570 / 5101 / 6624|12 / 2172 / 2501|
|Restore through publication|69 / 98 / 140|90 / 112 / 126|
|Burst start to first driver token|3487 / 5927 / 7359|1447 / 3302 / 3714|
|Burst through last park|5850 / 7926 / 8006|3542 / 4269 / 4632|

Resident single-turn first token was 754 / 1006 / 1134 µs across 80
observations after initial prompts. Serial delivered 1,313 generated
tokens/s and paired 2,162, dividing 320 tokens by summed burst time for
each arm. The last pair waited a median 4,114 vs 1,811 µs. Individual
client first-token medians ranged from 2,490 to 3,499 µs serial and 1,257
to 1,447 µs paired. Pairing reduced queue delay even though median restore
cost increased. The comparison measures overlap with the same admission
code. It excludes tool time, journaling, rendering and network delivery.

A separate gated test blocks one worker with the only vacancy claimed.
The other three restores must return before dispatch to an available peer.
Each retries successfully after its predecessor closes. Cancellation while
the command queue is full and a damaged checkpoint both release capacity.

# Fair prefill under continuous backfill

The [manager tests](../../../crates/nxrt-engine/src/batched.rs) run the
continuous batching workflow against a scripted decoder with fixed logits.
Every request arrives before the first step, asks for one greedy token and
must return token 2 once with the expected restored prefix length. Each trace
checks the total number of prompt tokens actually forwarded. Completion is
the one-based manager step that publishes the finished event, including queue
delay. Steps can have different costs. These counts establish service order
only. Device throughput and end-to-end time after tool use remain unmeasured.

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

## Four simultaneous resumes

Each row restores 256 of 1,792 tokens. The 6,144 remaining tokens take 12
forwards and 13 manager steps in both runs. Shortest remaining first served
each row three times in succession, finishing at steps 4, 7, 10 and 13.
Rotating through all four rows finishes at 10, 11, 12 and 13. Completion
spread drops from nine steps to three at the cost of a later first result.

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

# Returning 100 tool results to a 32K conversation

The [Native CPU test](../../../crates/nxrt-engine/src/engine/runtime/tests/native_delta.rs)
executes a named decoder with four input strategies. Each starts with
32,768 alternating token IDs and one greedy sample. A deterministic mock
tool returns the turn number as eight binary token IDs, least significant
bit first. Each response adds one sample. No compaction occurs. The last
logical position is 33,669 and the materialized position is 33,668.

The table totals the 100 returns after the shared setup. Input bytes count
the supplied u32 payload at the Rust API. Evaluated and reused rows come
from Native generation counters, checked on each turn. The last column
counts token bytes written while assembling the prompt and preparing
the new logical history. Test-only counters run at the copy sites.

|Strategy|Input bytes|Evaluated rows|Reused rows|History writes, B|
|---|---:|---:|---:|---:|
|Reset and run the full prompt|13,289,000|3,322,250|0|13,289,400|
|Full prompt with prefix reuse|13,289,000|900|3,321,350|13,289,400|
|Buffered versioned delta|3,200|900|3,321,350|134,676|
|Streamed delta|3,200|900|3,321,350|134,676|

All three reuse paths evaluate nine rows per turn. The previously selected
token is already in the conversation but has yet to enter KV. The caller
sends only the eight new IDs on either delta path. Supplying the full prompt
with reuse saves the same amount of decoder work.

At [the original delta implementation](https://github.com/justinchuby/nxrt/commit/13ae8b82c6f5e1c7c86d57e19aec454a73450144),
instrumenting the same two copy sites counted 26,578,400 bytes on the delta
path. Prompt assembly copied 13,289,000 bytes and publication copied
13,289,400. The [shared append implementation](../../../crates/nxrt-engine/src/generation_payload/history.rs)
now copies the initial 32,769 IDs once when growing the buffer. Across 100
returns it writes 800 input IDs and 100 samples. The resulting 33,669 writes
at four bytes each fit one 33,792-slot allocation. This case keeps no
external snapshots. Pins, longer responses and tight grants can require
another copy.

[Before streaming used the same staging path](https://github.com/justinchuby/nxrt/commit/11712282dd00f7356601bc39578c5c5f6c82a59f),
the streamed arm also wrote 26,578,400 bytes. It now compares 33,669 IDs
across the 100 commits, including a full check when the first append grows
the allocation. The independent request delta stays live until validation.
A separate test rejects the first batch before commit, retries on the same
allocation and checks that a three-token response leaves a pinned sibling
and its checkpoint unchanged.

The decoder uses the tiny Native fixture with a 33,792-token ceiling and
content-dependent ONNX Concat updates. Its logits are constant, so output
equality alone would miss a bad cache. Each arm checks the complete key and
value tensors against the independently constructed history on every turn,
as well as sample, logical history, cursor and reuse. Separate tests cover
same-length replacement, stale work after restore, reset, rewind, close,
engine identity, aborted publication and a peer's intervening commit.

The figures exclude allocator initialization, request descriptors, rendering,
tokenization, processor scratch and validation exports. The fixture writes
dense present tensors separately. This trace measures neither total Host
traffic nor model quality. The [latency measurement](#measure-time-to-first-token-after-a-tool)
uses separate caller clocks. Workflow setup is measured separately from logical
history staging. All four arms bind 3,322,250 IDs across the 100 turns.
[Previously](https://github.com/justinchuby/nxrt/commit/6a11d4dd7),
setup copied the decoder prompt into a request (13,289,000 bytes), then
copied the converted Int64 buffer into the tensor (26,578,000 bytes).
The test counts borrowed IDs and checks allocation identity at handoff.
[Borrowing the decoder input](https://github.com/justinchuby/nxrt/commit/f1d4a7eeb)
removed those copies. Converting the full prompt still wrote 26,578,000
bytes of Int64 data per arm.

With staged history the workflow binds the full shape immediately. Its
read-only loop initializer shares the same tensor. The first data reader
converts the original prompt once, even if the cursor has since advanced.
The Native decoder in this trace uses its own tokens and never reads those
bytes. The conversion counter records zero IDs on both delta arms. Fresh
and full-input reuse still convert 3,322,250 IDs each. A plain slice
without an owner still materializes at binding.

A separate three-token cycle fixture verifies actual draft acceptance
with the NgramMap proposer. Both buffered and streamed appends bind 12
IDs and convert zero. Each matches fresh greedy output and publishes the
same full history. This measures workflow binding only. The proposer can
still inspect the original token IDs.

## Measure time to first token after a tool

Run the [four routes](agent_turns.py) from the repository root with
Python 3.10+ and Bazelisk. Choose a new path for the raw samples.

```sh
python3 docs/validation/state-kv/agent_turns.py --pairs 2 \
  --samples /tmp/nxrt-tool-turns.jsonl > /tmp/nxrt-tool-summary.csv
```

Each pair runs the same test in forward and reverse order in separate
processes with ORT unavailable. Expect 16 summary rows for two pairs and
100 observations per row in the JSONL file. The runner checks test selection,
route order, prompt accounting and monotonic intervals. The Rust test
checks every token, cursor and KV row before exporting any samples.

### What the caller sees

On this fixture, Full and Delta did the same amount of model work.
Their median prompt times were 0.097 and 0.093 ms. The larger difference
appeared outside the forward pass. Constructing the request alone took
about 0.002 and 0.001 ms respectively. These clocks cannot apportion
the remaining time among history checks, workflow setup and publication.
Use [versioned appends](../../state/NATIVE_SESSION_STATE.md#returning-to-a-session-after-other-work)
when the rendered token history is known to be an exact extension.

|Route|First return, ms|Warm p50, ms|Warm p95, ms|Warm p99, ms|API TTFT p50, ms|100 returns, responses/s|
|---|---:|---:|---:|---:|---:|---:|
|Fresh|8.537|8.667|9.629|10.041|8.649|114|
|Full|2.484|1.077|1.327|1.429|1.075|890|
|Delta|2.505|0.254|0.372|0.664|0.253|3,414|
|Stream|2.639|0.395|0.522|1.116|0.395|2,233|

[Per-run measurements](agent_turns.csv) use Native CPU on Apple M5 Ultra,
96 GiB, Bazel fastbuild, a 256 MiB Host limit, greedy sampling and seed 0.
Each route opens a new engine. OS caches may already be warm. Each cell
is the median of four run statistics. Warm percentiles use nearest ranks
over returns 2–100 in each run. The p99 is sensitive to individual stalls.
For example, Stream p99 ranged from 0.458 to 1.241 ms. Use these as
fixture observations on a shared machine. The tiny decoder has constant
logits and a one-token response. It cannot predict production agent speed.

### Clock boundaries

```text
tool ready → journal → prepare → API entry → token visible → version captured
|                             |             |                |
|                             └── TTFT ─────┘                |
└────────────── after_tool ─────────────────┘                |
└──────────────────────── completed ─────────────────────────┘
```

- `journal` appends a byte to an in-memory log. `prepare` renders its
  eight token IDs, updates caller history, resets Fresh if needed and
  builds the request. There is one local caller, no scheduler queue,
  transport, persistent journal, disk reload or external tool service.
- `after_tool` ends at the first [committed callback](../../state/NATIVE_SESSION_STATE.md#stream-a-tool-result)
  for Stream and at API return for the buffered routes. Both delta paths
  check the version. `ttft` starts at API entry. `prompt` and `generation`
  are the engine's own intervals through first logits and token selection.
  They overlap the caller clocks.
- `turns_ns` sums 100 completed intervals. Throughput counts one response
  per interval. `task_ns` adds load, session creation and initial generation.
  `task_with_tools_ns` also adds the mock tool calls. They return immediately.
  Both totals exclude fixture setup and validation between turns. See the
  [separate waiting case](#waiting-while-another-conversation-uses-the-decoder)
  for idle resource behavior.
- `host_bytes` samples Host grants after dropping each response and before
  exporting KV for validation. The CSV reports the largest and last samples.
  Transient peaks and process RSS are outside this measurement. History
  writes count logical token copies only. All routes materialize dense
  present tensors in this fixture.

## Streaming one response after a 32K prompt

A separate Native CPU case submits a full 32,768-token prompt, commits 32
greedy selections individually and checks every logical token, materialized
key and causal value. The last selection is still pending. The same history
write counter measured 1,049,104 token IDs (4,196,416 bytes) on
[the previous implementation](https://github.com/justinchuby/nxrt/commit/83bb679a22f39d2d1362b51121481cc5c72a7261).
Writing the first history once and extending it for the next 31 commits
takes 32,800 IDs (131,200 bytes).

The next request appends two IDs and emits another 32. The previous
allocation was full. One growth plus the suffix costs 32,834 ID writes
and checks, with no Int64 conversion. A suspended reader releases its own
pin before staging and resumes on the verified original prompt prefix.
Independent pins still force a private allocation.

The first commit can replace the whole conversation. Later commits can
write beyond its visible end only on an exclusive, compatible allocation.
Capacity growth is bounded by the response and context limits. A pin or
insufficient space can force a copy.

The initial Full commit and detached copies compare the entire candidate with
the cursor. An extension of the same live span checks only the new IDs.
The engine holds exclusive access across uninterrupted batches. A parked
priority cursor must match the published session version before resuming,
even after restoring identical tokens. The corruption tests change an
in-place suffix and a detached prefix independently.

In the same 32K case the logical history comparison covered 1,049,104 IDs
[before incremental validation](https://github.com/justinchuby/nxrt/commit/42cb985b518fd2f3799e3079d21252e0bb619722)
and 32,800 IDs after. The counter sums compared slice lengths, independently
of writes. Both counts exclude cursor setup, workflow output verification,
processor scans and KV traffic.

```sh
bazelisk test //:nxrt-engine-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=engine::runtime::tests::native_delta --test_arg=--nocapture
```

Use [versioned Append](../../state/NATIVE_SESSION_STATE.md#returning-to-a-session-after-other-work)
only after proving the token boundary. A changed template or an ambiguous
token merge requires the complete prompt in versioned Full mode.

## Waiting while another conversation uses the decoder

The [Native CPU trace](../../../crates/nxrt-engine/src/engine/runtime/tests/native_delta.rs)
starts A with one 1 followed by 32,767 zeros. Its pending sample is 0.
The caller models a 60-second wait with one B request per logical second
on the same decoder. Each B request appends a 1 and a parity bit. The test
checks all K rows, causal V sums and samples after every request.

|A during the wait|After B's first request|Rows reused on return|Rows evaluated on return|
|---|---|---:|---:|
|Retain in memory|Keep A's exact Host boundary|32,768|2|
|Offload to file|Write dormant A to a temporary file and close A|32,768|2|

Both paths evaluate the pending 0 and the new 1. The resulting greedy
sample changes to 1. B then resumes from its own pre-switch stamp. The
file path also checks that A's closed stamp is rejected. The macOS arm64
fixture wrote 328,074 bytes and closing A released 394,839 bytes of Host
governor charges. The test requires release of at least the two FP32
payloads, 262,144 bytes. The exact ledger delta includes history and
other owned state and can vary across builds.

The separate shared-output tests use the Native recycler and a Host
governor with simulated output allocations. Two scopes share 128 bytes.
A concurrent claim for 80 bytes succeeds once scratch returns to the pool.
A 32-byte state and 16-byte caller output remain funded across the claim
and decoder drop. A second test exercises lock contention, whole-buffer
release and reentrant destruction. These tests count capacity grants,
without claiming physical device memory savings.

The clock is synthetic. This test covers single-lane reuse, state export
and exact resumption. It does not measure wall-clock latency, process RSS,
scratch retention, durable file publication or idle power. The writer
holds the engine for the duration of the call.

```sh
bazelisk test //:nxrt-engine-test --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=dormant_export --test_arg=--nocapture --test_output=all
```

This selects three tests. The [failure cases](../../../crates/nxrt-engine/src/native_decode/state_file_tests.rs)
cover an absent boundary, token limits and a partial header write. A
[separate proposer test](../../../crates/nxrt-engine/src/engine/native_proposer_state/tests.rs)
uses different MTP random states for A and B and verifies continuation on
a freshly loaded engine.

## Editing the middle of a 32K prompt

The same command runs a second graph. Each K row holds the token ID and
each V row holds the sum of IDs through that position. The graph adds
the sum of past K to the cumulative sum of the new chunk. It samples
token 1 when the final sum exceeds 1.5, otherwise token 0.

Start with one 1 and 32,767 zeros. Change the zero at offset 16,384 to
1. Every later input ID is unchanged, but every V from the edit onward
must change from 1 to 2. The new greedy sample must also change to 1.

|Native CPU call|Prompt rows evaluated|Rows reused|Materialized after call|Logical after sampling|
|---|---:|---:|---:|---:|
|Fresh edited prompt|32,768|0|32,768|32,769|
|Full edit at the observed version|16,384|16,384|32,768|32,769|
|Append one ID after that edit|2|32,768|32,770|32,771|
|Fresh continuation including the pending sample|32,770|0|32,770|32,771|

The test checks both physical tensors row by row, the logical history and
the sample against independent expectations. It cancels one edit just
before commit, checks the original rows and retries at the same version.
Once that retry commits, a repeat at the old version fails before admission.
The edit still supplies 32,768 IDs. Evaluated rows exclude the graph's
read of past K and construction of dense present tensors. No claim about
elapsed time or transfer savings follows from these row counts.

### How much extra state does cancellation need?

In a second run, pin the original version. Exhaust Host headroom only
during undo admission, then release the blocker before executing the
forward. The pin supplies the complete rollback boundary. Aborting and
dropping it must return the ledger to its earlier level. Cancel a real
edit before publication and verify all 32K rows. After committing the
same edit, repeat the pressure check. The old pin has the same length
but must fail to authorize rollback. Explicitly restoring it still works.

Without a pin, check that the undo shares the actual past map and funds
only a fresh header and any required payload quota on the dense fixture.
Other checks inject a failure after MTP verification and compare target
RNG, proposer draws, hidden state and retry against an independent run.
Changing request bindings during a cancelled edit must restore the
original conditioning identity and map, leaving prepared forks valid.

## Tiered prefix residency under Host pressure

The Native commit test aborts a provisional export, retries and flushes
a hybrid checkpoint. A Host pressure round must release at least the
encoded bytes, empty RAM and leave the SSD cut usable by a second session
with the same output. The store tests isolate three cases.

- A 48-byte Host ledger has one byte in use. The longest cut needs 32
  KV bytes and 16 recurrent bytes. The next cut needs 16 of each. The
  shorter one loads. While its reader is live the deeper cut still cannot
  fit, even after the unrelated byte returns. Releasing that reader lets
  the same claim reclaim RAM and load both frames. A second pin shares
  the grant across store teardown.
- A controlled channel holds a pending writer while RAM and a reader
  share its block. Filling the channel releases the rejected writer's
  pin. Pressure can then reclaim only the idle entry.
- A mismatched authority, holder or byte count fails before insertion.

These checks cover governed payload bytes. File-system page cache,
allocator overhead and kernel I/O buffers are outside that measurement.

## Optional SSD prefetch

A real worker warms the primary frame plus seven bytes of its sidecar,
then a normal lookup still reads and verifies the pair. A controlled
queue holds one hint ahead of 64 accepted writes. Dropping the handle,
demand I/O and Host pressure each signal cancellation. A scripted reader
cancels during its first 64 KiB read and verifies no second read starts.
The file byte counter measures completed reads including partial work.
These cases do not establish physical SSD traffic or latency savings.

## Cancelling a tiered restore

A named session can append three rows by restoring a six-row checkpoint.
A fixed-slot kernel might normally undo an append by clearing the tail of
its own KV buffer. A tiered import can replace that buffer. For such an
append the decoder builds a separate candidate and moves the original map
into the turn's undo checkpoint only when the candidate is complete.
An allocation refusal leaves the original append checkpoint usable. Empty
batch slots and disposable requests can still reuse exclusive buffers.

The Native CPU test `tiered_import_cancel_restores_live_prefix_then_retries_from_ram`
cancels after an SSD hit, verifies the three-row version and bytes, and
retries from RAM. The Unix plugin fixture `tiered_import_preserves_in_place_append_undo`
sets the fixed-slot alias facts after the forwards and checks owner mismatch,
memory refusal, and the original KV address and recurrent bytes on rollback.

## Extending a saved recurrent prefix

A caller can set `semantic_prefix_len` to request a checkpoint before the
last prompt row. If the live cursor already covers the boundary and still
matches, Native keeps it without a lookup. Otherwise it compares the
reusable live rows with the longest compatible complete checkpoint up to
that boundary. Only a longer saved prefix can replace the live one. Native
validates the key length, model and conditioning identities, physical owner
and snapshot before restoring. A checkpoint past the requested boundary
cannot be truncated. The normal policy, cold-start and hidden-state guards
still apply. The Host reservation includes the full key even if its token
spans are currently shared in the index.

An append can become a physical replacement. Before switching from three
live rows to five saved by another session, Native checks whether the
turn holds the exact Host tensor map for the original decoder and length.
If so, it can retain that map and its funding for rollback. Separate
writable CPU KV bindings or an address-only checkpoint still require a
pin or complete undo snapshot. If that reservation fails, the live rows
remain usable. Cancellation or failed restore must leave the original
version, bytes and storage ownership intact. A
successful seven-row request with a boundary at six evaluates two rows.
Only commit exposes the new six-row checkpoint to another stream.

For a seven-row prompt, the [Native CPU regression](../../../crates/nxrt-engine/src/engine/runtime/tests/native_delta.rs)
first saves three rows. It cancels a capture at five rows before commit and
then retries. Only the original three rows may be reused.

```text
row                1 2 3 | 4 5 | 6 7
saved checkpoint   A B C |
edited prompt      A B C | X E | F G
work               reuse | gap | remaining prompt
progress               3     5     7
```

The retry reports three cached and four evaluated rows. A later edit can
extend the five-row checkpoint to six or request an earlier boundary at
four. The test checks each progress update and compares tokens with fresh
whole-prompt execution. Packed state must match exactly. The small fixture's
FP32 state allows an absolute difference of `f32::EPSILON` across different
forward shapes. With identical forward shapes, all Host state bytes must
match a fresh segmented run.

A separate eviction test captures a live CPU prefix and checks that both
readers use the same tensor map. On a decoder without allocator grants, the
full payload quota remains necessary. Drain other idle holders first,
restore the cut and evict the index entry. The pressure callback can count
only the key. Check the exact Host ledger, the restored state and the next
append, then drop the last funding owner and verify the payload refund.

The [index test](../../../crates/nxrt-kv/src/prefix_cache.rs) uses 32,768
IDs and 100 divergent edits on a 512 KiB thread stack. It checks that a
single unbranched key occupies one edge, evicted branches release their
labels, and arena slots are reused. The separate dense case drops 2,048
nested checkpoints. These checks cover structure and ownership. They do
not measure RSS or latency.

```sh
bazelisk test //:nxrt-kv-test //:nxrt-engine-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort --test_arg=radix
```

## Eight forks from a 32K prompt

The [Native CPU test](../../../crates/nxrt-engine/src/engine/runtime/tests/native_delta.rs)
keeps eight branches at the same version after 32,768 prompt rows and one
pending token. The comparison holds eight independently owned snapshots
of that source. On Apple M5 Ultra, macOS 27.2.1, with ORT disabled, the
governed Host bytes above the prefilled baseline were as follows.

| Retained at the fork point | Independent snapshots | Eight forks |
| --- | ---: | ---: |
| Before sharing (f25cfda36 with the test added) | 2,110,104 | 2,110,104 |
| One shared snapshot (03454129c) | 2,110,104 | 263,763 |
| Reuse the live Host tensor map | 2,110,104 | 262,496 |

The last change avoids copying two FP32 tensors of 32,768 rows each
(262,144 bytes) on the first fork. The test checks map identity directly.
This fixture still reserves the payload because its allocator lacks
matching funding proof. Only 1,267 bytes of duplicate descriptors leave
the ledger. Temporary file export requires no such retained quota. The
test compares file bytes and accounts for this difference at the first
write. The final pin must release the grant.

Each branch then gets a distinct three-bit
suffix in a second run. Check every key and cumulative value, the next
token and the original parent's continuation. Mutable decoder restores,
file scratch, RSS and execution time are outside the fork-point comparison.

```sh
bazelisk test //:nxrt-engine-test --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=eight_forks_share_one_32k --test_arg=--nocapture --test_output=all
```

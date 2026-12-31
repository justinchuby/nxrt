# Streaming workflows across SDKs

Created `2026-12-30T15:48:26-08:00` · Last updated `2026-12-31T13:18:51-08:00`

Design proposal · companion to [the SDK design](SDK_DESIGN.md). Names in examples are proposed APIs. First ship the portable semantics in Rust. Bind them to Swift and Kotlin without requiring a mobile event loop in the engine.

## Rust implementation status

The [application transport](../../crates/nxrt-engine/src/application/transport.rs)
has independent input and output credit. Take an epoch before trying an operation
and wait on that epoch only after observing pending work or backpressure.
Drop a lease to return its credit. Finish the sender to drain. Dropping an
unfinished sender or the reader requests cancellation.
`Control::metrics` takes a consistent snapshot of both queues, first
publication and accepted cancellation to owner resolution. Item and byte
peaks include outstanding leases. Blocked attempts count retries.
They do not measure capture overruns or total process memory.

[StreamRunner](../../crates/nxrt-engine/src/application/runner.rs) prepares
one model on a dedicated thread. Each `start` validates a `StreamRequest`
on that thread before returning a `StreamRun`. Use separate tasks for
`run.input` and `run.output`. A second start requires a terminal outcome
for the preceding run. Closing the runner requests cancellation, joins the
worker and releases the model. Closing it again is safe.

[TensorMap](../../crates/nxrt-engine/src/application/tensor_map.rs) maps
one complete input tensor to one selected output per packet. Prepare with
`StreamRunner::prepare(move || inspected.prepare_tensors(None), None)`.
Each call has independent state. Results arrive in order before input EOF.
A held result keeps its output credit until dropped. The worker may hold
one additional result while waiting for credit. Use `TensorModel::upload`
instead when all packets are fragments of one invocation.

For `nxrt.publications` with `preview: true`, prepare a `StreamRunner<PreviewModel>`
using `Selection::prepare_preview`. Supply all fixed inputs at start.
The revision queue and the full journal have independent bounds. Drop each
lease after reading. A provisional finalize closes a stream but does not
commit the transaction. Always reconcile via `PreviewOutcome.resolution`.
On abort restore the named streams using their baseline cursors. A failure
without a resolution provides no evidence of commit. Discard that preview
and reopen the model. Cancellation requests do not override a winning
commit. The terminal decision remains readable via `run.control.outcome()`
even if the reader detached with an outstanding lease.

[Paired speech](../../crates/nxrt-engine/src/transcription/paired/window.rs)
offers windowed recognition through `SpeechModel::stream`. Supply contiguous
normalized mono samples at the declared frontend rate and a source sample
origin. Choose the maximum permitted window size before starting capture.
Use `push` and consuming `finish` on the owner thread or use `endpoints`
and `drive` with independent source and reader tasks. Each full window
runs before EOF. Finish flushes new samples once and rejects a tail shorter
than two feature frames including context. An empty source emits no windows.

The speech contract binds one acoustic epoch per clip. With opaque state,
declare the immutable group, append group and mask port. With
[explicit tensor feedback](../../mobile/catalog/workflows/nanoFeatures/paired.json),
declare `epoch.feedback` as a map from logical input/output key to zero-based
history axis. That axis starts empty. The other dimensions must be fixed and
agree on both sides. The encoder supplies `last_hidden_state` to the decoder
as `encoder_hidden_states`. Each cursor owns its own feedback. A turn reads
the final logits row whether the graph returns one row or all input positions.
Closing the cursor releases its history without consuming the encoded clip.

Each transcript and its optional aligned units describe the **whole context**.
Display these as separate window results. Concatenating them would repeat
overlapping speech. Only `coverage` advances the source clock. The terminal
`published_end` records the last accepted result and does not permit replay.
Set `resample` to accept a different source rate. Both rates must be
8–192 kHz with at most 16:1 downsampling. The streaming sinc filter retains
fractional phase across packets and clips overshoot to normalized PCM.
The window budget counts frontend samples. Context, coverage and aligned
units use the original source clock. Ranges round to the nearest source
position, with the final end pinned to the exact number of submitted samples.
Reconciliation of overlapping text remains a separate caption policy.

The [publication receiver](../../crates/nxrt-engine/src/pipeline/output/receiver.rs)
keeps committed host tensors separate from a live preview. Create one per
session using its declared workflow and a stream, chunk and byte budget.
Call `begin` with the admitted transaction and baseline, then `receive` in
authored order through the engine resolution. Finalize closes a stream.
Only commit replaces the durable view. Abort validates the original cursors
and discards the preview. Read events once on commit for irreversible sinks.

For end-only input delivery, `TensorModel::upload` reserves one fixed-size
host tensor under a caller byte limit. Bind the other inputs and outputs
before opening the source. Push contiguous vectors in row-major order with
zero-based element offsets. Rejection leaves the prefix unchanged. Dropping
the upload cancels it. Only a complete `finish` runs the graph. Symbolic
ports require a complete tensor or a driver that knows how to frame them.
This transfer policy has no clock, overlap, partial inference or padding.

For a fresh finite tensor invocation, `TensorModel::run_published` returns
aggregate results, the ordered journal and a reduced view. The journal
charges every emitted record (including replacements and automatic finalize)
and cumulative logical host tensor bytes. Transaction resolution has its own
slot. The same limits apply separately to the reduced view. Both must fit
before the engine commits. Neither budget covers model workspace, backing
allocations of tensor views or the aggregate results. Each append preserves
a chunk. Respect the declared tensor axis when folding them.

For workflows with events or revisions, select `nxrt.publications` v1 and
call `Selection::prepare_publications`. The managed journal accepts workflows
with no external effects. It buffers provisional revisions until the
transaction commits and preserves their typed resolution. Direct managed
calls still require `commit_only`. The [mobile consumers](../../mobile/README.md#read-one-committed-journal)
copy the finite batch from an owner-thread C cursor. Each payload is owned
independently. An empty journal is a valid result. This path does not deliver
live previews or synthesize a fold for revision streams.

To consume an already committed journal, pass it whole to `deliver_committed`.
This bounds only the receiver projection. A failed delivery cannot undo
the commit and must not trigger another invocation.

The [frame-synchronous transducer](../../crates/nxrt-engine/src/transcription/transducer.rs)
binds one encoder, predictor and joiner from a single inspected source.
Version 1 of `pkg.nxrt.speech.transducer` declares the sample clock, context,
hop, initial reflection, EOF silence and prediction seed. The encoder
receives normalized mono PCM. Its other application ports use zero-initialized
feedback with matching logical names. The predictor advances once per
non-skipped frame, including silent control tokens. A new run starts with
fresh history and all three private execution states.

Send `PcmPacket` values starting at sample zero to `StreamRunner<transducer::Transducer>`.
Each complete window publishes one append-only text delta with compute
duration and a flush flag. Empty deltas still count as steps. EOF adds only
the declared silence and drops any remaining incomplete window. Cancellation
discards private state without flushing. Callers choose a maximum window and
optional blank gap for line breaks and own any transcript retention.

For a decoder directory or a managed text package, call
[`open_decoder`](../../crates/nxrt-engine/src/application/decoder.rs) inside
`StreamRunner::prepare`. Reuse that engine for independent turns. Start a
`DecoderStream` with a `GenerateRequest` and positive item and byte limits.
For chat, use `runner.call` to render the messages with
`engine.text_chat_prompt` before starting the request.

Append the UTF-8 fragment of each `DecoderToken` in order. A fragment can
be empty. Release each lease after copying to return queue credit. Read
through the terminal `DecoderOutcome` for the finish reason, cancellation
or failure. The limits cover queued and leased fragments. Engine scratch
space and the collected generation result have separate costs. A native
decoder can commit prefixes before delivery. A managed workflow can commit
the entire turn before delivering its first token. Stopping a blocked
reader interrupts delivery and leaves committed work intact.

The [Workflow C ABI](../../crates/nxrt-capi/include/nxrt_workflow.h) uses
`nxrt_open_decoder` for explicit decoder binding. Call `nxrt_start_decoder`
and read `nxrt_text_next` with a stream waiter. Operation 4 carries an ID
and an append fragment. Status 2 reports the finish reason. Release each
step before waiting for more credit. `nxrt_generate_decoder` collects a
finite turn on the same model. Its UTF-8 result can outlive the model.

A [foreign sampler](../../crates/nxrt-capi/examples/custom_sampler.c) replaces
terminal selection on a supported finite turn. It sees processed logits,
the generated prefix and the zero-based step. The caller owns its context
until sampler creation succeeds. Generation consumes the sampler even when
argument validation fails. Release unused samplers explicitly. An invalid
ID fails generation. External callback effects belong to the caller.
A graph that already selects tokens cannot accept a second selector.

[V3 token generation](../../crates/nxrt-engine/src/application/generation.rs)
uses `StreamRunner<ApplicationModel>` for direct calls. Prepare the application
inside the runner closure. For inspected models, select the owning program,
prepare it with `selection.prepare_finite()` inside the closure and use
`StreamRunner<FiniteModel>::start_tokens`. A finite `call` can use that same
model before or after the stream. While a stream is active the runner rejects
another call immediately. Closing the runner interrupts a blocked publication.

Use `EngineConfig.disabled_workflow_drivers` to omit exact versioned driver
contracts for v3 applications. Discovery and direct preparation validate the
same identities. The [mobile inspection APIs](../../mobile/README.md#generate-tokens-on-a-v3-tensor-model)
apply this policy before creating a runner.

Each request supplies an interface name, a `TokenPrompt`, a selection limit,
policy overrides and output limits. Use `TokenPrompt::Ids` for encoded input
or `TokenPrompt::Text` with a positive token ceiling to encode on the owner.
The ceiling applies to the resulting token count. Omitting the per-call
program budget uses the finite tensor budget. The finite and streaming APIs
share one selector loop.
A `TokenEvent` carries the selected ID, the number of input rows consumed
before that selection and a stop flag. A stop ID is visible and is never
fed back. Set `TokenStream.render_text` to decode the selected prefix on the
owner. The optional replacement snapshot excludes the prompt and stop ID.
It may revise previous characters. Each rendered event decodes the full
generated prefix, so total decoding work can grow quadratically. Leave it
off for ID consumers. Both modes share the same selection and feedback.

The output queue charges `size_of::<TokenEvent>()` plus the UTF-8 snapshot length until
the reader drops its lease. A full queue stalls publication. Cancellation
wakes the worker, discards private state and preserves any events already
published. Read the terminal outcome before retrying on the same runner.
The [replay test](../../crates/nxrt-engine/src/pipeline/workflow/program/tests/generate.rs)
compares streamed greedy and seeded categorical requests to finite results
after deleting the package and cancelling a stalled request.

[Text completion](../../crates/nxrt-engine/src/application/completion.rs)
accepts one fixed prompt, two token ceilings and an optional replacement
sampling policy. Rust compiles the package or request policy before opening
the run and owns a fresh selector and RNG per request. The owner tokenizes, checks
the decoder row budget and opens a fresh cursor per run. A continuing tensor
decoder consumes only new input IDs. A decoder without matching feedback
recomputes the prefix. Each snapshot replaces the full decoded text because
decoding can revise a trailing partial character. Stop tokens preserve text.
`nxrt_text_next` identifies append versus replace and lends UTF-8 until
`nxrt_release_text_step`. Readers release each step before waiting for more.

## Reproduce the transport checks

Run the standalone clients with [check-ios.sh](../../mobile/apple/check-ios.sh)
and [check-maven.sh](../../mobile/android/check-maven.sh) against staged workflow
artifacts. The tensor case sends three 16-byte packets with one item of credit
in each direction. The first reader exits after one result. Its metrics must
record cancellation. A second run on the same prepared model drains all three results.
Both runs check first publication and both queue peaks. The upload case rejects
an overlapping offset and retries with contiguous fragments. The transaction
case uses the terminal outcome to reconcile a provisional preview.

## Start with a microphone

A recorder sends 20 ms buffers. A recognizer needs context spanning many buffers. It may revise a phrase several times before assigning word times. A slow view updates twice per second. A user stops speaking, then closes the screen. Which data must survive?

These are five independent boundaries: transport packet, model window, engine transaction, display refresh and lifetime of the run. Equating any two makes a particular model's buffering choices part of every application's API. In particular, stopping capture must let the recognizer flush its tail. Closing the screen can instead cancel work. Neither action should rewind already committed text.

## Three independent questions

The [Mobile conformance plan](https://github.com/justinchuby/nxrt/issues/6926) tests these dimensions separately.

1. **Transport.** Can the caller send or receive values in pieces?
2. **Computation.** Can useful work or a result occur before the source ends?
3. **History.** Can committed state survive the invocation for an authorized caller?

| Example | Delivery | Computation | History across calls |
| --- | --- | --- | --- |
| Upload a large image for classification | Chunks → one result | After complete upload | None needed |
| Classify independent frames | Frames → labels | Per frame | None needed |
| Generate text from one prompt | Fixed → snapshots | Per decode step | Optional |
| Resume a coding agent after a tool call | Either | Per turn | Explicit history or reconstruction |
| Live speech | PCM → captions | Driver windows or native increments | Depends on the contract |
| Update a daily forecast | One observation → one forecast | Once per day | Explicit recurrent state if needed |

A stateless direct call needs no transport queues. Temporary state inside a
run, such as an encoder window, need not survive it. A typed task can offer
several delivery shapes only when the underlying driver supports them.

### What a runner guarantees

```text
StreamRunner<M>  owns M and serializes access
     start(request) → StreamRun<R>   input | output | control
                        turn 1  → commit
                        turn 2  → abort
                        terminal outcome
     start(request) → new StreamRun<R> with fresh endpoints
```

The current worker thread implements affinity and serialization. Future
shared executors or schedulers may substitute only where the provider's
affinity permits. Preserve admission before input consumption, ordering,
bounded credit including leases, cancellation independent of queue space,
one outcome, and safe shutdown. Do not impose a thread per invocation on
every host. Reusing a runner preserves setup. Only an explicit history
binding carries committed state between runs.

For captions, a provisional “good” becomes “good morning”. Finalize closes
that output. Commit makes it durable. The next turn previews “how are” and
the user cancels. On abort remove only the second preview. If the second
commit won the race, retain both. Reconcile against the engine's resolution
even when the UI stops reading. If resolution is unavailable, report the
uncertain outcome and invalidate the affected preview. Never infer commit
or rollback from a callback, packet boundary or cancellation request.

## Four shapes, one optional execution path

| Input | Output | Example | Completion |
|---|---|---|---|
| Once | Once | Tabular classification | Keep the direct run fast path |
| Once | Incremental | Token generation, music, diffusion previews | Declared stopping condition or execution limit |
| Incremental | Once | Recording → embedding | End of input, drain, one result |
| Incremental | Incremental | Captions, sensor alarms, video masks | Independent half-close and drain, or an explicit stop |

Cardinality is per port. A fixed language, a stream of PCM and a final summary can coexist. A finite run producing one final value does not advertise incremental latency. Continuous microphone capture does not imply a native streaming encoder.

```text
          fixed arguments         ordered input ports
                 │                │       │     ↑ credit
                 │                └───┬───┘
                 ▼                    ▼
            validate once      bounded ingress
                 └──────────┬─────────┘
                            ▼
              Rust driver / input framing
                  │         │       │
                 turn 1   turn 2   ...    ← one writer per history session
                  └─────────┼───────┘
                            ▼
             engine workflow interpreter + state groups
                            │
                 existing publications
                            ▼
             bounded delivery → one reader → typed projection → UI
                            ↑
         cancellation and wakeups bypass queue capacity
```

A **run** is the application operation. A **turn** is an engine transaction. A run may contain many turns. A **packet** is an input transport unit. A publication can precede, follow or have no one-to-one relationship to a packet. Never manufacture a commit for every packet, token or callback.

## Public surface

The ordinary call returns a single value. A convenience stream composes a source and a single consumer with structured concurrency. Most apps need no handles.

```swift
// Once → many. The producer finishes the fixed input automatically.
for try await update in writer.stream(prompt) {
    text.apply(update)
}

// Many → many. Finishing the source flushes pending speech.
for try await caption in speech.stream(mic.frames, options: options) {
    subtitles.apply(caption)
}

// Many → once. Only for a finite source with a declared final result.
let vector = try await embedder.run(recording.frames)
```

```kotlin
// One cold collection opens one run. Cancelling collection cancels that run.
speech.stream(recorder.frames, options).collect { update ->
    subtitles.apply(update)
}
```

For custom sources, interactive requests and multiplexed inputs, offer a scoped duplex operation. Both children start together. Input completion closes only that input. When output ends early, stop the source and unblock pending sends. An exception in either child cancels its sibling, reconciles the active turn and joins cleanup before returning.

```text
prepared.withStream(fixed, history?, limits) { run →
    concurrently {
        for packet in source:
            await run.send(port, packet)
        await run.finish(port)
    } and {
        for publication in run.events:
            reducer.apply(publication)
    }
    return run.outcome
}
```

The SDK implements this orchestration for ordinary calls. A scoped stream has one reader. Fan-out is an explicit application operation with its own buffering. Breaking out of iteration must release the scope even if an iterator remains referenced. Reject a second start on a busy runner. Separately enforce one writer per history session across runners. A one-use input cannot be replayed implicitly. Make scope exit deterministic on Swift with an async scoped helper and cancellation handler, and on Kotlin with structured coroutines and finally.

### Advanced run contract

| Operation | Guarantee |
|---|---|
| start(fixed, history?, limits) | Validate fixed inputs and selected ports. Claim the writer before consuming the source. |
| send(port, value, timing?) | Await admission. Success accepts ownership, without promising execution or commit. Serialize sends per port. |
| trySend(...) | Accepted, wouldBlock, closed or error. A rejected send consumes nothing. |
| finish(port) | Idempotent ordered half-close after admitted packets. Future sends fail. Does not wait for output. |
| next() | Next ordered publication or terminal outcome. No concurrent reads. Subsequent reads return end. |
| cancel() | Idempotent, thread-safe request. Wake blocked producers, reader and execution worker. |
| outcome | Immutable summary once settled. Access never drains or competes with the reader. |
| close() | Abandon delivery, request cancellation if necessary, release queued leases, join safely. |

No API should require waiting for completion while ignoring a full output queue. Provide an explicit drain or discard helper for callers that only need the outcome. A caller that abandons delivery forfeits unread events. The runtime still resolves state exactly once. A summary reports completion, cancellation or failure, reason, last committed cut if any, session reusability and diagnostic context. A typed iterator maps errors to idiomatic exceptions after reconciliation. One authoritative outcome, never two competing terminal signals.

## Metadata and preparation

Use existing [workflow declarations](../../crates/nxrt-metadata/src/schema/ir.rs), [task and realtime contracts](../../crates/nxrt-metadata/src/schema/package.rs), and registered drivers. The following is a **resolved descriptor example**, not new package JSON.

```text
entry       captions
fixed       language: supported choice or auto
input       audio: ordered PCM, one sample clock, contiguous offsets
framing     windowed recognition, overlap internal to driver
output      captions: updates keyed by segment, optional word spans
finish      flush pending audio once, then close
cancel      retain previous commits, discard unresolved previews
```

For each entry resolve these questions before offering streaming.

- Which inputs are fixed, repeated or optional? Which can finish independently? What terminates the run? Are empty streams valid?
- What defines the unit, ordering, shape variation, source clock and accepted gap policy? Which constraints must hold across packets?
- Which driver assembles windows, joins inputs, handles an incomplete tail and selects safe turn boundaries? Can it produce results before EOF?
- Which outputs are materialized, discrete events or typed revisions? What are their publication guarantees, units and supported projections? Which results can be folded losslessly?
- Is delivery actually incremental, windowed, or end-only? What is the finest guaranteed commit boundary? Which state can survive cancellation?

Do not infer incremental input from a dynamic dimension, loop, symbolic time axis, recurrent state, output events or a profile name. If only a tensor workflow is known, expose its valid finite call. Require a driver or a validated declarative binding to prove streaming semantics. Reject unsupported streaming at prepare with a field path and available alternatives. No arbitrary slicing of a one-shot graph.

Start with existing declarations. When two packages using the same driver require different framing semantics absent from those declarations, add a versioned extension for the missing facts with importer and validation tests. Do not encode host queue sizes, UI refresh rates, platform threads or EP memory layout in a package. Do not turn a speech-specific realtime contract into a mandatory schema for every model.

## Framing and time

- Preserve FIFO within a port. Define cross-port ordering through a declared join or an atomic bundle. An image and its prompt can be one bundle. Independently clocked audio and video require a defined alignment rule, lateness bound, missing-input behavior and end policy. Reject ambiguous joins. Start with one ordered port or atomic bundles. Defer arbitrary live joins.
- Use integer source positions and a rational timebase. Carry source origin, duration and discontinuity explicitly. For audio use half-open sample intervals. Preserve fractional phase through resampling. Overlap belongs to model context and must not advance the public clock twice. Do not infer capture time from queue arrival.
- EOF flushes once under the driver contract. Reject invalid empty input or incomplete units explicitly. Never quietly pad, drop tails or restart a recurrent state. A discontinuity requires an admitted rule such as a new segment and reset, or a structured error.
- For replayable sources report a consumed position only if the driver can prove what input is covered by committed state, including pending context. A transport acknowledgment is never a checkpoint. Resume requires an actual compatible checkpoint and source cursor. No automatic retry after visible effects.

## Publish with the engine

A [Workflow Function](../../specs/inference/FUNCTIONS.md) runs inside its
caller's turn. Expanding or specializing it cannot turn each iteration into
a commit. A commit-only loop can emit many events internally and release
them together at commit. A stream transports those events without making
them visible earlier.

For live text, a [task driver](SDK_DESIGN.md#one-application-sdk) may instead
coordinate committed decoder steps. For live speech it may coordinate windows
and flush a partial tail. In either case cancellation discards outstanding
candidates and preserves prior commits. Do not stream private intermediate
results from a whole-request executor. Use an explicit provisional protocol
when the consumer can handle revisions. Use the same stream machinery for
generation and other tasks.

**Two outcomes for one turn.** A provisional event must be identifiable as provisional. Commit-only consumers never see that branch.

```mermaid
sequenceDiagram
  participant A as Application
  participant R as StreamRun
  participant E as Engine
  A->>R: Input frame and position
  R->>E: Invoke against the committed history
  opt Revisions allowed
    E-->>R: Candidate event
    R-->>A: Provisional update with revision ID
  end
  alt Commit wins
    E-->>R: Published version and outputs
    R-->>A: Committed result
  else Failure or cancellation wins
    E-->>R: Aborted turn and retained version
    R-->>A: Report resolution and invalidate provisional work
  end
```

Reuse [WorkflowOutputPublication and TypedRevisionEnvelope](../../crates/nxrt-engine/src/pipeline/output.rs) and [TurnTransactionOutcome](../../crates/nxrt-engine/src/pipeline/turn_transaction.rs). The adapter adds run identity and a monotonic delivery ordinal for ordered observation. Preserve engine transaction, stream identity, sequence, revision, base and lineage. Delivery order cannot substitute for any of those. Preserve payload types and existing validation. Where a finite managed call exposes only results, add an engine publication sink at the existing publication boundary. Do not reconstruct token or revision history from final tensors.

| Existing publication | Receiver action |
|---|---|
| Materialized | Apply declared operation and finality to its output |
| Event | Deliver each ordered occurrence once to the attached reader |
| Revision | Validate lineage and apply append, replace, retract or finalize |
| TransactionCommitted | Confirm the transaction and its baseline |
| AbortToBaseline | Restore the named admission cursors and locally retained prior content |

A receiver keeps the committed value and a provisional overlay, or equivalent persistent storage. An abort carries cursors, not the previous payload. Validate stale or missing revisions before mutating the visible projection. Never infer rollback from text length. A finalize operation closes the relevant revision stream. It cannot commit a turn. Transaction resolution does not end a multi-turn run.

**Never drop or coalesce raw revisions.** A later replacement may depend on the skipped base. Only after a reducer has consumed every required publication may a view sample self-contained snapshots. Keep progress telemetry separate and optional. A commit-only turn cannot show speculative tokens. For low latency use supported smaller committed turns or explicitly provisional revisions. A windowed driver can produce replaceable hypotheses from committed windows. Label this domain uncertainty separately from engine transaction status.

```text
turn A   append "good" → replace "good morning" → finalize → commit
turn B   append "how"  → cancel wins → abort to B's baseline
run      cancelled, last committed turn A
view     "good morning"
```

**Irreversible consumers** such as speakers, file writers and tool calls accept only committed output by default. A TTS driver that can commit audio blocks may play them incrementally. A single atomic model invocation must buffer until commit or explicitly reject low-latency playback. Cancellation stops future playback and cannot unplay earlier sound. A device failure after commit is a delivery failure with a committed cut. Never rerun a tool or roll back engine state to conceal it.

## Backpressure and cancellation

**A slow reader holds real capacity.** A dequeued payload can still own bytes. Return its credit only after release.

```mermaid
sequenceDiagram
  participant P as Producer
  participant Q as Bounded output
  participant C as Consumer
  P->>Q: Publish within item and byte limits
  Q->>C: Deliver leased payload
  P->>Q: Request more capacity
  Q-->>P: No byte credit yet
  Note over P,C: Pause production without spinning
  C->>Q: Release the last payload reference
  Q-->>P: Wake eligible producer
  P->>Q: Recheck limits before publishing
```

```text
                finish last required port
   open ───────────────────────────────────► draining ──► completed
     │                                           │
     └───────── cancel / failure ◄────────────────┘
                       │
                 resolve active turn
                       │
              cancelled or failed
```

Bound ingress and egress independently by bytes and items. Account for queued and leased payloads. Limit individual packets, pending windows and rollback storage. Reject an oversized item immediately. A producer suspended for credit must hold no lock needed by the consumer. Releasing a lease returns credit. Offer explicit copies to clients keeping data beyond the callback. Reserve a bounded path for transaction resolution and terminal status so a full data queue cannot prevent cleanup. Control capacity must not reorder observable publications.

Before an irreversible commit, reserve sufficient staging for the admitted commit unit or use a supported bounded publication strategy. A commit-only turn cannot rely on an invisible queue being drained by the app. Reject an unbounded atomic output with no bounded strategy. For provisional delivery, do not wait for UI progress inside an engine lock or mid-commit. Yield at a safe boundary or fail the turn before exceeding limits. A sink alone does not make an interpreter resumable.

A microphone callback cannot block. Use a bounded capture ring and schedule sends outside the callback. Report overrun with the affected time range or stop with an actionable error. Lossy latest-frame behavior requires both an independent-frame contract and explicit host opt-in. Never apply it to PCM, stateful video, tokens or mandatory events.

- Cancel before admission consumes no input. During execution request cooperative stop. A non-preemptible kernel may finish before reclamation. Do not free its buffers early.
- If cancellation wins the turn gate, reconcile with the exact baseline. If commit wins, preserve it and stop before the next turn. If the run already completed, cancellation is a no-op. Follow the existing [generation control](../../crates/nxrt-engine/src/pipeline/stream_control.rs) where applicable. Give each turn one commit authority.
- On cancellation wake blocked sends immediately. For a reader that stays attached, drain already published data and reconciliation in order before the terminal result. If the reader detaches, discard undelivered data and restore or invalidate the local projection. Cleanup must complete even with no reader.
- Reject requested rollback guarantees that the state owner cannot satisfy. A failed restoration invalidates the session. Reset or reopen explicitly. A cancelled run never poisons a separate session sharing weights.

## Native implementation

See [entry ownership](SDK_DESIGN.md#inspection-preparation-and-ownership)
and the [binding map](RUNTIME_ARCHITECTURE.md#language-bindings-and-binary-boundaries).
The bridge below is a logical protocol. Swift scopes and Kotlin coroutine
cancellation translate to the same request and owner resolution. A binding
must not implement its own rollback or treat a language exception as proof
that no state changed.

Keep the interpreter, state ownership and driver algorithms in Rust. Extend the optional workflow surface in nxrt-capi. The distribution crate only composes features. Do not reinterpret generation-only finish reasons as universal status codes.

```text
owner worker       open / drive / resolve / release existing workflow
                       ↕ bounded bridge
binding tasks      try_send · finish_input · try_next · release_event
control            wait_ready(interests, epoch) · cancel · outcome
```

Use opaque handles. Only the worker touches thread-affine workflow objects. Expose explicitly thread-safe endpoints for transport and cancellation. Keep a reference through every in-flight wait. Check readiness, capture its generation and register the wait atomically or recheck after registration. Wake on credit, data, terminal status and cancellation. Never block the owner worker waiting for its own wakeup. Never poll in a busy loop. No user callback under a runtime lock.

An accepted send copies or takes a retained lease before return. Would-block retains nothing. Output event release must be safe after run close. Expose typed payloads and small headers, never per-frame JSON or raw pointers without lifetime contracts. Carry asynchronous errors on the run rather than relying on another thread's last error. Generate headers and check exported symbols and ABI layouts in CI.

## Implementation order and acceptance

1. **Rust contract tests first.** Fake a bounded source, sink and turn executor. Cover all four shapes and mixed fixed inputs. Keep direct one-shot execution free of stream worker or queue allocation. Reject an unproven stream before opening capture.
2. **One real input stream.** Use paired ASR with existing driver and a bounded window policy. Compare identical recording splits at 1, 17 and 100 ms, random partitions and one buffer. Require identical committed text and source offsets for deterministic framing, including silence, overlap and the final partial window. Assert first eligible caption before EOF for a long recording. Label windowed latency accurately.
3. **Real engine publications.** Test append, replace, retract, finalize, multiple outputs, stale lineage, abort to a nonempty baseline, commit-only visibility and cancellation on both sides of commit. Compare a finite declared fold to direct execution. Test incremental generation and a committed audio sink. Never expose provisional PCM to playback.
4. **Binding conformance.** Run the same normalized traces against Rust, Swift and Kotlin distributed consumers. Exercise a capacity-one queue in both directions, simultaneous send and receive, lost-wakeup races, early consumer exit, no reader, held leases, repeated close, oversized packet, invalid timebase and failure after commit. Assert bounded retention, no deadlock, one outcome and safe reuse or explicit invalidation.
5. **App migration.** Replace duplicated mobile speech logic only after parity. Use a non-speech example to prove the abstraction. Measure time to first usable and first committed result separately, queue high-water marks, overrun count, cancellation to quiescence and steady memory. Keep deadlines and presentation policy outside the model.

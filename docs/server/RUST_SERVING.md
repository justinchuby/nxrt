# Build a server with the Rust API

See [usage validators](../architecture/decisions/usage.md) for the boundary
between a protocol adapter and the reusable serving API, with video and chat
conformance examples.

## Choose the owner

Use the [lower-level example](../../crates/nxrt/examples/serving.rs) for
application-owned execution or the [shared runtime example](../../crates/nxrt-serving/examples/chat_server.rs)
for reusable serving behavior. HTTP stays in the adapter. The
[Model Host design](../architecture/decisions/hosting.md) extends this same
runtime to managed SDK use.

## Host local packages

Run `cargo run -p nxrt-serving --example offline_assistant` for a complete
[public consumer](../../crates/nxrt-serving/tests/support/assistant.rs).
It constructs local deterministic packages and compares direct and hosted
execution. Two CPU scratch pools compete for physical allocations while
the packages are resident. A registered tensor task carries per-user history
across interruptions. The fixture measures coordination on the host CPU.
Use measured model workloads to size a deployment.

1. Start an empty host with `Runtime::builder().memory_limit(bytes).build().await?`.
   To share a budget, create `ResourceManager::host_memory(bytes)?` once and
   pass clones to each builder with `.resources(manager.clone())`.
   Direct callers use `manager.bind(&mut config)?` before inspection.
2. Call `host.inspect_package(path, &registry)?` and examine `descriptors()`.
   Use `resolve(entry, (contract, version))?` to select an interface.
   The registry contains trusted application extensions. Preparation can
   still fail on changed assets, placement or budget.
3. Use `finite().await?` for named tensors, transcription or synthesis.
   For a prepared v3 `nxrt.tensor` program, call
   `model.run_projection(key, inputs, outputs).await?` with a direct
   projection's public port names. This uses the same worker and lease.
   A later `model.run(inputs, outputs).await?` still uses the program's
   original ports. Selecting `nxrt.projection` during preparation restricts
   the worker to that projection.
   For a v3 logits program, inspect `descriptor.generation` by interface
   key. A `NeedsPreparation` view reports row and vocabulary limits, stop IDs
   and the default sampling policy. Tokenizer validation and executable graph
   checks still apply. Call `model.start_tokens(request).await?` with a
   `TokenStream` for that key. Consume the bounded output and terminal outcome
   before reusing the same model. A busy call fails immediately, and unloading
   cancels a stalled stream.
   Select `TokenRendering::Ids`, `Generated` or `WithPrompt` to receive
   IDs alone, the generated suffix or the full decoded sequence. Replace
   visible text with each snapshot. The selected stop ID stays hidden.
   Use `speech()`, `transducer()`, `tensor_map()`, `upload()`
   or `preview()` for a stream worker. Call `start(request).await?` and
   observe the terminal outcome even after requesting cancellation.
   Release output leases to restore queue credit. Keep blocking waits off
   async executor threads.
4. Clone a prepared handle to share a generation with a trusted caller.
   Prepare separately for independent users. Each worker accepts one call
   at a time. A busy worker can refuse admission. Choose retries and
   interruption at application boundaries. Unload closes admission to
   every clone and waits for retirement. Prepare again for a fresh worker.
   Shut down each host independently.

For shared physical memory, pass a `BackingPool` and the precise device
domains to `ResourceManager::shared_backing`. Each allocation consumes its
local limit and one common charge. The pool never grants buffer access.
Configure shared limits on the manager. A conflicting explicit engine limit
fails at binding, including on repeat binding.
On the same host ledger use `try_acquire` for immediate decisions or
`request(...).acquire(deadline)` on a blocking worker. Cancel through a
clone of the request. Before committing external effects, reserve sink
credit and check the actual publication outcome.

Hosts sharing a manager also share one optional priority queue. Submit
`host.request_workspace(bytes, priority)?` at a safe boundary, then call
`ticket.acquire(deadline)?` on a blocking worker. Higher values run first,
with FIFO aging. Cancel through any clone. Retain the grant until the last
use completes. This reservation covers caller-owned scratch. An independent
model allocation still needs its own grant. Immediate allocator calls never
join the queue.

For managed CPU allocations use `resources.host_workspace_pool()?` and
`checkout_tight`. Return finished allocations with `recycle_completed` and
use `trim_idle` to release idle backing. Dropping an unfinished owner can
quarantine storage.

### Read the accounting

| Question | Observation |
| --- | --- |
| What would fit? | `ResourcePlan::snapshot` reports a derived budget and reservation breakdown. It grants no capacity. |
| What is charged? | `resources.host_ledger()?` reports used and available bytes. It also exposes peak, pending growth and cumulative returned bytes per tier. |
| What is resident? | `resources.allocation_registry().snapshot()?` separates reservations, known physical and mapped bytes, and unknown allocations. |
| What can be reused? | Consult the owning cache, for example `LargeAllocCacheStats::retained_bytes`. A retained block remains subject to its owner's reuse rules. |
| Which returns are pending? | Mechanism snapshots report queued release and quarantined bytes. Neither is free capacity. |

These are overlapping views. Do not sum them or infer process RSS from
a lease counter. Compare the same authority across observations. A drop in
one owner's usage can coincide with a new grant to another owner.

## Share the built-in server's runtime

Use `nxrt-serving` directly or enable the `serving` feature of `nxrt` and
import `nxrt::serving::{ChatMessage, Runtime}`. Build once at startup and
share the runtime across handlers with `Arc`. This example targets the
batch-capable Native CPU fixture.

```rust
use nxrt_serving::{ChatMessage, Runtime};

async fn run(path: &std::path::Path) -> anyhow::Result<()> {
    let runtime = Runtime::builder().model(path).parallel(1).max_batch(2).build().await?;
    let mut stream = runtime.chat(vec![ChatMessage::user("Hello")])
        .max_tokens(4).stream().await?;
    while let Some(delta) = stream.next().await {
        print!("{}", delta?.content);
    }
    runtime.shutdown().await
}
```

Run the [standalone streaming service](../../crates/nxrt-serving/examples/chat_server.rs).
It has no dependency on `nxrt-server`. Stop it with Ctrl-C.

```sh
cargo run -p nxrt-serving --example chat_server -- tests/fixtures/tiny-llm
# In a second terminal
curl -N --data-binary 'tok1 tok2' http://127.0.0.1:8080/chat
```

- `parallel` selects owner threads. `max_batch` requests concurrent rows per
  owner. Omit it for a single-row profile. Actual admission depends on model
  and backend capabilities. See [parallel serving](PARALLEL_SERVING.md).
- Choose `chat(...).generate()` for buffered chat, `chat_request(...)` for
  structured inputs, or `generate_on(...)` for raw engine requests.
  Use `.model(id)` for routing and `.session(id)` to continue a
  [registered conversation](#open-and-resume-a-named-session).
- Keep the stream in the response body. Pull deltas as the client reads and
  drop the stream on disconnect to cancel it. The example exposes only
  assistant content. A tool-aware transport can read terminal publications
  after draining the stream. Avoid unbounded forwarding queues.
- Use `Runtime::load_from_specs` for an application-supplied list of models.
  Stop accepting work before shutdown. The [external consumer tests](../../crates/nxrt-serving/tests/runtime.rs)
  cover concurrent requests, limits, stream cancellation and shutdown.

| Layer | Responsibilities |
| --- | --- |
| Application or `nxrt-server` | Listeners, authentication, wire formats, request body limits, status codes, SSE, WebSocket frames and process signals |
| `nxrt-serving` | Model discovery, loading, eviction, workers, admission, sessions and slot storage, cancellation, prompt preparation, tools and reasoning, media operations, adapter and speculative controls, telemetry |
| `nxrt-engine` | Individual turns, token publication, continuous batch steps and backend execution |

### Route speech

Use `registry.resolve_or_load_resident(id).await?` for a route accepting
either a generation engine or a v3 program. Pass the result to
`nxrt_serving::speech::synthesize`. The built-in server does this for
`/tts` and `/v1/audio/speech`. A v3 speech package needs an unambiguous
text assembly interface and an audio interface for the requested format
and delivery. Select raw PCM with `stream=true` for a provisional program.
Only a successful terminal commit releases windows to the transport.
There is no early playback of uncommitted samples. Buffered-only packages
reject streaming and streaming-only packages reject buffered delivery.

Use `GET /props?model=<id>` to inspect the resident's
`nxrt_capabilities.speech_outputs`. Each item names its interface, format
and delivery. `total_slots` reports the number of workers. These speech
programs have no Native decoder slots, so `endpoint_slots` is false and
`/slots` returns an unsupported-operation response.

The [generated PCM example](../../tests/fixtures/programs/speech_pcm_stream/)
produces three separate stereo windows at 48 kHz. Use `pcm` for signed
16-bit samples on `/v1/audio/speech`. On `/tts`, use `pcm16` for signed
16-bit samples or `pcm` for float32 samples. Both use little-endian order.

In an embedded host, select the text interface, use `find_audio` with the
desired encoding and delivery, then prepare `text_workers`. Pass an
`AudioRender` and a fresh `RevisionId` to `PreparedModel::render_pcm`.
The byte budget covers all encoded windows together. Dropping the future
requests cancellation. Each returned window holds its own Host allocation
until dropped, even if the model has already unloaded.

The registry shares admission and eviction policy across both kinds of
resident. Each speech worker has its own session. Unloading a program
stops new submissions through retained handles. Resolve again after reload.
See the [registry lifecycle test](../../crates/nxrt-serving/tests/offline_assistant.rs).

## Partition prefix reuse across requests

Use this when independent requests share a long prompt, such as a coding
agent's repository instructions. Send the full prompt each time. An eligible
request can reuse committed work in its partition without inheriting another
request's conversation. To resume or branch a particular conversation,
use a [named session](#open-and-resume-a-named-session).

Run the [CPU example](../../crates/nxrt-serving/examples/scoped_prefixes.rs)
from the repository root. It uses the bundled tiny model.

```sh
cargo run -p nxrt-serving --example scoped_prefixes
```

```text
first A reused 0 tokens
next A reused 6 tokens
first B reused 0 tokens
named A reused 12 of 13 chat tokens
closed session refused
```

The example sets `RuntimeConfig.engine_config` to 1 MiB of RAM cache,
zero disk bytes and three tokens per block. It waits for A to finish, then
submits the same seven tokens concurrently in A and B. A restores two
complete blocks and evaluates the last token for logits. B starts cold.
The example checks that all three requests produce identical token IDs.
It then renders a system message and user turn, opens a named session in A,
checks its answer against the standalone chat and closes the session.

In your service, assign a stable 32-byte ID **after authorizing the caller**.
Only give requests the same ID if they may share cached prefixes. Never
accept the ID from a request body or header. Omitting the scope selects a
shared unscoped partition distinct from every explicit ID, including all
zeros. The built-in HTTP API has no scope selector.

```rust
use nxrt_serving::{ChatMessage, GenerateRequest, PrefixCacheScope, Runtime};

async fn run(runtime: &Runtime, authorized_id: [u8; 32], request: GenerateRequest)
    -> anyhow::Result<()>
{
    let scope = PrefixCacheScope::new(authorized_id);
    // An empty model name selects the default model.
    let result = runtime.generate_in_scope("", scope, request).await?.result;
    println!("restored {} prompt tokens", result.prefix_cache_hit_len);

    let mut stream = runtime.chat(vec![ChatMessage::user("Hello")])
        .prefix_scope(scope).max_tokens(4).stream().await?;
    while let Some(delta) = stream.next().await {
        print!("{}", delta?.content);
    }
    if let Some(result) = stream.result() {
        println!("restored {} chat tokens", result.prefix_cache_hit_len);
    }
    Ok(())
}
```

For buffered chat, replace `.stream()` with `.generate()` and read
`response.generation.result.prefix_cache_hit_len`. Chat templates affect
the token sequence. Sharing a scope alone never guarantees a hit.

- **Zero hits** — Start with one worker (`.parallel(1)`), enable the cache
  as in the example and repeat an identical prompt after it commits. A
  different worker may have a cold cache. Set `request.options.cold_start`
  to `true` to bypass reuse for a comparison. For recurrent models see
  [exact checkpoints](../state/NATIVE_SESSION_STATE.md#share-an-exact-checkpoint-between-a-batch-and-a-named-session).
- **Rejected requests** — Use standalone Native text or token prompts.
  Media and `.session(...)` cannot override the scope. For a persistent
  conversation, assign the scope at creation and use only the session ID
  on later turns.
- **Custom transports** — Pass `ChatTarget::Standalone(Some(scope))` to
  `conversation::submit_chat`, or use `EngineDriver::submit_in_scope`.
  The worker carries the scope through queueing and batch slot reuse.
  A direct `Engine::serve_in_scope` call releases its temporary owner on
  return. An engine with a full LRU session table refuses the call to
  protect live conversations. The serving registry counts only persistent
  sessions against its named session limit.

## Open and resume a named session

For an already loaded model, call `conversation::create_session` once.
An empty model ID selects the default. Use `None` for an unscoped session.
With multiple models, pass the same model ID at creation and to `.model(id)`.

```rust
use nxrt_serving::{ChatMessage, PrefixCacheScope, Runtime, conversation};

async fn chat(runtime: &Runtime, scope: PrefixCacheScope) -> anyhow::Result<()> {
    let id = conversation::create_session(runtime, "", Some(scope)).await?;
    let reply = runtime.chat(vec![ChatMessage::user("Hello")])
        .session(&id).max_tokens(2).generate().await;
    conversation::delete_session(runtime, &id).await?;
    println!("{}", reply?.output.content);
    Ok(())
}
```

This example owns a private name for the entire call. `delete_session`
closes whichever session the name identifies when the registry accepts
the delete. For delayed cleanup or shared names, use
[versioned close](#discard-only-the-turn-you-observed).

Keep the ID between turns. Drain each stream before starting another turn.
Choose the input according to the model's session contract.

| Execution | What to send on each turn |
| --- | --- |
| Native decoder | Send the full message list, including system instructions and previous replies. The engine matches the rendered tokens against its committed cache. Editing an earlier message can shorten the reusable prefix. |
| Workflow with prompt continuation | For plain chat, send the new content in the last message. The workflow prepends its history. The combined length counts toward the context window. |

**Missing ID.** Rust `.session(id)` requires a registered name. A closed or
evicted name returns `conversation::ConversationError::NotFound` before a
stream opens. Restore a checkpoint or create a new session under the same
policy and rebuild the history. Keep session names private and unique.
Names resolve to the current binding. Use [a version check](#resume-after-a-tool-wait)
when an edit must apply to a specific committed version.

**Concurrent first turns.** The HTTP server allows a new `X-Session-Id`
to start an unscoped session. If another request binds that name while
the first prompt is being admitted, the losing request gets HTTP 409.
Check what committed before retrying. Custom transports can select
`ChatTarget::Existing(id)` for strict lookup or
`ChatTarget::OpenOrResume(id)` for the HTTP behavior.

## Resume after a tool wait

Suppose a tool is reading a file while the user edits the conversation.
Keep the version from the response that started the tool. When its result
arrives, ask the worker to apply it only if that version is still current.
You can release the worker during the wait.

Run the [complete example](../../crates/nxrt-serving/examples/versioned_chat.rs)
from the repository root. It uses the bundled CPU fixture and simulates a
late result without running an external tool.

```sh
cargo run -p nxrt-serving --example versioned_chat
```

```text
stale edit refused before streaming
committed positions after close were 11 and 12
```

1. For a buffered named chat, read `response.receipt.as_ref()`. For a
   named stream, clone `stream.receipt()` before reading if you might
   disconnect. Drain `next()` and check `stream.result()` for successful
   delivery. A standalone chat has no session receipt.
2. Save `receipt.committed_version()` alongside the job. To guard the
   very first turn, read `conversation::session_version(runtime, id).await?`
   before preparing it. A later lookup may already describe another turn.
3. Submit the input with `runtime.chat(messages).session(id).if_version(&base)`
   and call `.generate().await` or `.stream().await`. Custom transports use
   `ChatTarget::AtVersion(id, &base)`. Follow the same input rules as above.
4. On `DriverFailureKind::SessionConflict`, discard the stale input or
   reconcile it with the current history. Replacing the stamp and retrying
   blindly could apply old work to a different conversation.

The worker captures the logical token count and version before releasing
the lease. `receipt.committed_token_count()?` stays tied to that result even
after the next turn or close. The buffered HTTP `session_token_count` field
uses the same observation. The version check is an in-process Rust API.
Versions do not pin state or survive migration as write authority.

If a receipt lacks a version, a stream fails or the reply is lost, check
what committed before sending more input. A stream may have published a
prefix. A version check cannot tell you whether an external tool ran.
See the [reproduction commands](../validation/state-kv/fair-prefill.md#versioned-chat).

## Check what survived an interrupted stream

Suppose the user stops a reply. An already committed batch stays in the
conversation. Even the last token can be committed just before cancellation
prevents the worker from finishing the response. Reading the session later
could show a different edit. Keep the receipt for **this** turn.

Given a named `ChatStream`, this stops reading after the first visible delta.

```rust
use nxrt_serving::{ChatStream, driver::TurnOutcome};

async fn interrupt(mut stream: ChatStream) -> anyhow::Result<()> {
    let receipt = stream.receipt().cloned()
        .ok_or_else(|| anyhow::anyhow!("open a named chat to track its history"))?;
    let first = stream.next().await;
    drop(stream);
    match receipt.wait().await {
        TurnOutcome::FailedAfterAdvance { version, token_count } => {
            eprintln!("Reconcile the saved version {version:?} at {token_count:?}");
        }
        TurnOutcome::FailedUnchanged => eprintln!("The original version held"),
        TurnOutcome::Conflict => eprintln!("Discard the stale request"),
        TurnOutcome::Completed { .. } => eprintln!("The worker finished before cancellation"),
        TurnOutcome::Indeterminate => eprintln!("Check the owner before retrying"),
    }
    first.transpose()?;
    Ok(())
}
```

**Drain or drop the stream before waiting.** The bounded queue needs a
consumer. Use `receipt.outcome()` for a nonblocking check. It returns
`None` while pending. Several tasks can await clones. Waiting gives no
lease, and dropping a receipt does not cancel the turn.

Native decoders and workflows with a declared conversation count prompt
and generated tokens in the retained history. Other workflows count
generated tokens. Neither count tells you which tokens a client received.
For `FailedAfterAdvance`, compare the
saved version with the current owner and reconcile the actual history.
If you replace the prompt, guard the full replacement with the version
you reconciled. Never resend a delta based on the count alone.
`committed_version()` and `committed_token_count()` remain success-only.
A receipt survives a client disconnect in the same process. It contains
no response body, persistent replay log or proof of tool execution.

## Fork a committed session

Use `nxrt_serving::conversation::fork_session(runtime, source_id, position)`
for a registered conversation. The source worker holds its exclusive lease
while validating the position and copying the committed state. A fork
requires an available session slot and never evicts an existing binding.

The Rust call returns `(child_id, child_version)`. Pass both to
`NamedVersion::new(&child_id, &child_version)` for the first edit.
The parent version belongs to the parent. Looking up the child again
could pick up someone else's edit. The HTTP fork response still returns
the child ID. For moves and peer forks see
[Use the published session version](../state/NATIVE_SESSION_STATE.md#use-the-published-session-version).

After an external wait, pass the saved `SessionVersion` in place of
`position` to fork only if the source still matches. Two revisions can
have identical token counts. A stale version returns
`ConversationError::Conflict` without publishing a child.

The worker checks cancellation under the registry lock immediately before
publishing. If cancellation or refusal wins, the worker closes the private
child before releasing the source lease. If publication wins, the child
survives a lost reply. The worker can accept another command without waiting
for the transport to poll the response. A fork request has no durable
deduplication key, so retrying a lost reply can create a second branch.

## Choose a branch and keep an undo point

Use the Rust API when an application wants to try a candidate without
changing the main conversation. A `NamedVersion` borrows the public name
and a committed version. It holds no worker lease. Call `pin` before
continuing if you may need the old state.

```text
parent at A  ── fork ──► child ── generate ──► B ── pin B ── close child
    │                                           │
    ├── pin A                                   │
    └── promote B if still at A ◄───────────────┘
          │
          └── restore pin A if still at the promoted version
```

This example starts with an existing Native session on a loaded CPU
model. Supply the version from the response that triggered the work.
The new token IDs must extend the committed history exactly, including
its generated output. The worker handles any pending token.

```rust
use anyhow::Context;
use nxrt_serving::{
    GeneratePrompt, GenerateRequest, Runtime, SessionVersion,
    conversation::{Branch, NamedVersion, fork_session},
};

async fn try_branch(
    runtime: &Runtime, id: &str, base: &SessionVersion, extra: Vec<u32>,
) -> anyhow::Result<SessionVersion> {
    let parent = NamedVersion::new(id, base);
    let undo = parent.pin(runtime).await?;
    let (child, mut owned) = fork_session(runtime, id, base.clone()).await?;
    let candidate = async {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(extra));
        request.options.max_new_tokens = 2;
        let (_, receipt) = runtime.generate_at_version(
            NamedVersion::new(&child, &owned), request,
        ).await?;
        owned = receipt.committed_version().context("reconcile the child before selection")?;
        NamedVersion::new(&child, &owned).pin(runtime).await
    }.await;
    // On failure, attempt cleanup only at the last version we received.
    let cleanup = NamedVersion::new(&child, &owned).close(runtime).await;
    if let Err(error) = cleanup {
        if let Err(cause) = candidate {
            return Err(cause.context(format!("reconcile child {child}, cleanup failed: {error:#}")));
        }
        return Err(error);
    }
    let saved = candidate?;
    let chosen = parent.promote(runtime, &[], Branch::Pinned(&saved)).await?;

    // Demonstrate undo. To keep the winner, return Ok(chosen) instead.
    NamedVersion::new(id, &chosen).restore(runtime, &undo).await
}
```

- **Live selection.** Keep the child open and pass
  `Branch::Live(NamedVersion::new(&child, &owned))` to skip capturing a
  pin. For a grandchild, replace `&[]` with `&[middle]` where `middle`
  names the exact turn that forked the grandchild. List all intermediate
  turns in fork order. Only the destination advances.
- **Input rules.** Native raw generation defaults to `SessionPromptMode::Append`.
  For a complete replacement, set `request.options.session_prompt_mode`
  to `nxrt_serving::SessionPromptMode::Full`. Use full input for raw text
  or uncertain token boundaries. Changing an inherited prefix can invalidate
  selection. A workflow always uses its declared inputs. A package with a
  three-token prompt port expects three tokens on each call.
- **Lifetime.** Keep every live participant on the same worker and idle
  during selection. A local pin survives closing the captured child.
  Drop the last clone to free it. For worker loss or migration use a
  [portable checkpoint](../state/NATIVE_SESSION_STATE.md). Restore issues a new
  version even when the tokens match a previous turn.
- **Refusal.** A stale generation reports `DriverFailureKind::SessionConflict`.
  Stale pin, restore, promotion and close errors can be checked with
  `error.is::<nxrt_serving::SessionVersionConflict>()`. Reconcile before
  retrying if a reply is lost. Selection changes model state only. Track
  delivered output and external tool effects in the application.

Run [the CPU and package tests](../validation/state-kv/fair-prefill.md#named-branch-selection)
to compare the winning branch to fresh generation and check the next
HTTP turn after closing the child.

## Discard only the turn you observed

Suppose a losing candidate has a cleanup job queued at version A.
Another request edits that branch to B before the job runs. Close at A
so the edit survives, even if A and B have the same token count.

```rust
use nxrt_serving::{Runtime, SessionVersion, SessionVersionConflict, conversation::NamedVersion};

async fn discard(runtime: &Runtime, id: &str, observed: &SessionVersion) -> anyhow::Result<bool> {
    match NamedVersion::new(id, observed).close(runtime).await {
        Ok(()) => Ok(true),
        Err(error) if error.is::<SessionVersionConflict>() => Ok(false),
        Err(error) => Err(error),
    }
}
```

Pass the version from the fork, transfer or last successful turn. A
successful close releases the live session. Existing pins and independent
children retain their state. A conflict means the current owner or turn
differs. Leave it alone. Never refresh the version or fall back to an
unconditional delete just to make cleanup succeed.

A busy or missing name is reported separately. The worker checks the
version under an exclusive lease. If it observes a disconnect before
removing the binding, it leaves the session live. After removal it finishes
closing even if the caller drops the reply. On an uncertain result, inspect
`runtime.sessions.inspect_placement(id)?` and reconcile with the application.
An absent binding alone cannot prove the worker released its storage.

## Implement a custom owner loop

Run the [lower-level Axum example](../../crates/nxrt/examples/serving.rs) from the workspace root.

```sh
cargo run -p nxrt --example serving -- tests/fixtures/tiny-llm
# In a second terminal
curl --data-binary 'tok1 tok2' http://127.0.0.1:8080/generate
```

The example uses only `nxrt` for inference. It accepts buffered text on loopback,
limits the request body and queue, and cancels work when the reply receiver closes.
For an application outside the workspace, depend on `nxrt`, Axum, Tokio and anyhow.
Axum and Tokio are development dependencies of the example.

## Which layer owns each decision?

| Operation | Public entry point | Application responsibility |
| --- | --- | --- |
| Load once per owner | `Engine::from_dir`, `EngineConfig` | Select resources, build and run the engine on the same thread |
| Buffered text | `Engine::generate` | Map the prompt and result |
| Single turn with admission, session, prepared media or tools | `Engine::serve`, `nxrt::serving::{ServingRequest, ServingCallbacks}` | Route to the owner, serialize turns per session, prepare inputs |
| Streaming | `ServingCallbacks`, `TokenBatchSink`, `TokenBatchPermit` | Provide bounded output capacity and handle disconnects |
| Continuous stateless generation | `Engine::continuous_batch_manager`, `BatchReceiver`, `drive_step` | Route handles, set admission policy, feed new work and cancel abandoned rows |
| Occupancy | `batching_capability()`, `manager.occupancy()` | Report actual rows per step separately from queue depth and throughput |

The runtime uses these engine entry points internally. Choose this layer
when your application supplies its own worker and scheduling policy.

For a buffered turn with cancellation, capture a cheap disconnect probe.

```rust,ignore
use nxrt::serving::{GenerationControl, ServingRequest};

let mut turn = ServingRequest::from(request);
turn.control = GenerationControl::from_cancellation_probe(move || client.is_closed());
let result = engine.serve(turn, Default::default())?;
```

For streaming, set both `token` and `stream`. Eligible Native streams reserve
a permit before committing a batch, then publish to that permit. Other paths
use the token callback. Avoid sending the terminal result's tokens again.
Release the session lease and admission permit before waking a terminal client.
See the [public API tests](../../crates/nxrt/tests/serving.rs) for a bounded sink
and retry after reservation failure.

For queued stateless work, set `native_decode_batch` at load time and check
`engine.batching_capability().effective_max_batch(requested)`. The example
chooses immediate solo execution when the queue is empty, so later arrivals
wait for that turn. An application needing immediate backfill can start a
batch with one row on a capable owner.

1. Register each successful `submit` handle before delivering events. Handle
   both immediate submission errors and deferred admission rejection.
2. Call `drive_step` even for immediate completions. It delivers admissions
   before corresponding tokens, advances work and reconciles the final workflow
   emit. Refill free slots between calls. Use `cancel` on disconnect.
3. Stop at `is_idle()`. On a driver error, discard the manager and fail
   outstanding routes. Log errors after terminal delivery without replaying results.

Native CPU slots interleave independent KV histories on one owner. A step can
advance several rows through separate kernel calls. Only a backend with physical
batch support can fuse those forwards. Extra slots consume additional KV memory.
[Parallel serving](PARALLEL_SERVING.md) covers separate engine owners.
For throughput comparisons, match backend, model, owner count, queue policy,
prompt distribution and output delivery mode.

## Runtime health and release telemetry

Use `runtime.health()?` to read a `RuntimeHealthSnapshot` without sending a
worker command or synchronizing a device. Worker and memory observations can
advance independently. Check `ready` for the default model. The built-in
server reports the same decision as `/health.ready` and `/v1/status.healthy`.
Both responses include `runtime_health`. The health aliases retain
`status: "ok"` on HTTP 200, including an empty live catalog with no default
(`ready=false`). A configured lazy default can serve on demand.

| State | Health HTTP | Meaning |
| --- | --- | --- |
| healthy | 200 | Normal operation |
| degraded | 200 | A worker is failed or stopping, or allocations are quarantined |
| recovering | 503 | The default is loading or starting without a healthy owner |
| unhealthy | 503 | Stopping, unresolved device loss, or no viable owner for the loaded default |

Shutdown and unresolved device loss take precedence. The snapshot reports
availability, without reserving a slot or automatically restarting workers.
An unrelated device loss conservatively marks this runtime unhealthy until
the lost mechanism is retired through confirmed context termination.

With `--metrics`, use the following `onnx_genai_` series at `/metrics`.
All are gauges except the two cumulative counters ending in `_total`.
No model, request, or pointer labels are exported by these series.

| Suffix | Interpretation |
| --- | --- |
| `runtime_ready`, `runtime_{healthy,degraded,recovering,unhealthy}` | Readiness and one active health state |
| `worker_failed`, `worker_inflight_requests`, `worker_active_callbacks` | Registered failed owners, queued or active turns, and in-progress owner event deliveries |
| `worker_last_progress_seconds` | Maximum busy owner age since first turn reservation, event delivery completion or turn release. Idle reports zero |
| `memory_pending_release_bytes`, `memory_oldest_pending_release_seconds` | Original allocation sizes and oldest age from release preparation to settlement |
| `memory_quarantined_bytes`, `memory_quarantined_allocations` | Current retained ownership in the binding registry |
| `device_lost_mechanisms`, `device_lost_total` | Outstanding lost mechanisms and cumulative manager invalidations |
| `memory_completion_unknown_total` | Managed releases with unproven stream or DMA completion |

Alert on an increase in either counter or sustained growth in quarantined
bytes. Interpret progress age with workload-specific prefill, decode and
delivery budgets. Long prompts can be healthy without a token callback.
See the [conformance and sanitizer runs](../../scripts/conformance/README.md).

# Native session state files

New to sessions? [Run two turns, reset and close](STATEFUL_INFERENCE.md#choose-a-session-name)
on CPU before adding persistence. For retries after a restart, start with
[the runnable reply and checkpoint example](#save-a-reply-and-its-exact-session-together).
For migration between two live engines, use [a session transfer](#moving-a-committed-session-between-engines).

The Native engine can save and restore its committed host-owned decoder state,
including across engine instances and server restarts. Enable
`EngineConfig.native_state_files = NativeStateFilePolicy::Required` when loading
the model. `WhenSupported` enables files only for supported decoder or ordinary Native CPU
workflow profiles and lets unsupported workflow/reference models load normally.
`Disabled` is the default. State files and [persistent prefix caching](#reusing-blocks-across-model-loads)
share a load-time decoder identity. Each is enabled independently. Keep
model artifacts immutable while the runtime holds their weight mappings.

`Engine::write_native_session_state(session, writer, limits)` writes the
selected conversation's complete executable cache and logical history.
It can also borrow a dormant session's retained Host state while a different
conversation owns the decoder. The synchronous write leaves that owner
installed and preserves both versions and access stamps.
`Engine::restore_native_session_state(destination, reader, limits)` verifies a
file and restores it into an existing destination. Both return
`NativeStateFileSummary` with separate logical and materialized token counts and
the encoded byte count. A selected final token can still be pending; loading a
file preserves that distinction and does not evaluate the saved prompt again.

Decoder session inputs have an explicit boundary. `GenerateOptions.session_prompt_mode`
defaults to `SessionPromptMode::Append`: the supplied prompt follows the session's
complete logical history, including a selected token that is still pending in the
physical decoder. Choose `SessionPromptMode::Full` when supplying an authoritative
complete history; shorter or divergent input then requests replacement rather than
an append. A matching token prefix never changes the selected mode. Stateless
requests and internal cached prompts already carry complete histories. The server
selects Full at its rendered-generation boundary. Authored workflow input/state
semantics remain defined by their metadata.

### Returning to a session after other work

When a caller releases the engine to wait for a result, another writer may
replace the conversation at exactly the same length. Record a version while
still holding the engine that committed the last output. The lightweight
stamp contains the engine origin, session ID, reset generation and semantic
commit revision. It holds no KV, token history, scratch or execution slot.

```rust,ignore
let base = engine.native_session_version(session)?;
// Release the engine while the caller obtains the next complete token span.
let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(new_tokens));
request.options.session_prompt_mode = SessionPromptMode::Append;
let result = engine.generate_native_at_version(base, request, None)?;
let next = engine.native_session_version(session)?;
```

The stamp selects the named Native decoder session. The exclusive engine
borrow covers comparison through publication. A closed, evicted, foreign
or superseded base returns a downcastable `SessionVersionConflict` before
admission. Reconcile against the current history before retrying. Simply
substituting a fresh stamp could attach a late result to the wrong turn.
Reset, a real rewind and restoring even identical contents invalidate the
base. Aborting a turn with successful rollback or committing a different
session leaves it valid. A checkpoint exposes the version at capture via
`version()` and separately retains data for restoration.

For an exact extension, send token IDs in Append mode. Rendering, tokenizer
boundaries, special tokens and conditioning must preserve the committed
prefix. After an edit or an ambiguous token boundary, submit the entire
rendered text or token sequence in Full mode with the version used to
construct it. The same version check protects both paths. A successful
replacement invalidates late appends and late replacements alike.

```rust,ignore
let mut revised = GenerateRequest::new(complete_text);
revised.options.session_prompt_mode = SessionPromptMode::Full;
let result = engine.generate_native_at_version(base, revised, Some(control))?;
```

The optional `GenerationControl` can cancel the buffered turn before commit.
For a destructive edit, a matching pin on the active Host decoder can
protect the complete original version, including its proposer. Otherwise
the turn shares the immutable past and saves independent mutable state.
The forward still needs its working memory. On abort the decoder regains
the original conditioning and funding, even if a new input is bound.
A conflict requires reconciling the input with the current conversation
even if the old and new histories have identical lengths. Tool execution
and durable result delivery stay with the caller.
See the [100-turn, wait and middle-edit traces](../validation/state-kv/delta.md).

#### Stream a tool result

Capture `base` before leaving for the tool. After the tool returns, reacquire
the engine and keep the same exclusive borrow from the version check through
the stream. This example assumes the new token IDs form an exact extension.

```rust
use nxrt_engine::{
    Engine, GeneratePrompt, GenerateRequest, GenerateResult, GenerateTokenCallback,
    NativeSessionVersion, SessionPromptMode, SessionVersion, ToolCallPolicy,
    pipeline::StreamingGenerationControl,
};

fn stream_return(
    engine: &mut Engine,
    base: NativeSessionVersion,
    new_tokens: Vec<u32>,
    deliver: &mut GenerateTokenCallback<'_>,
) -> anyhow::Result<GenerateResult> {
    let id = base.session_id();
    engine.require_session_version(id, &SessionVersion::Native(base))?;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(new_tokens));
    request.options.session_prompt_mode = SessionPromptMode::Append;
    engine.generate_committed_stream_with_tool_policy_callbacks(
        Some(id), request, ToolCallPolicy::Disabled,
        StreamingGenerationControl::new(), None, Some(deliver),
    )
}
```

After success, capture the next version before releasing the engine.
A failed callback can leave a committed prefix. Reconcile what was
delivered with the session before retrying. Keep the tool's own effect
and delivery records in the application. To measure how long the caller
waits, start when the tool result is available and stop on the first
committed token callback. [Run the CPU comparison](../validation/state-kv/delta.md#measure-time-to-first-token-after-a-tool).

#### Park the session during a long wait

For a longer wait, an application can save a dormant session without
interrupting the peer's history. Check the expected version while holding
exclusive access. Stage and publish the file before closing the saved
session. If publishing happens after releasing the engine, recheck the
version under exclusive access before closing. On return, restore into a
new named session, reconcile the waiting result with the saved boundary
and obtain a new stamp. Closing invalidates the old stamp.

If the Host budget prevented retention during the switch, export fails
before writing. Save while active when the caller requires a guaranteed
opportunity to export. The file writer borrows a retained boundary directly.
The separate `capture_native_session` API still copies from the active owner.

A Native decoder can keep returned plugin output buffers warm across
calls. When its Host authority supports pressure callbacks, other
allocations on that authority can reclaim those idle buffers. The callback
skips a busy pool and never takes a live output or a committed state tensor.
The next forward allocates a replacement only if it needs the evicted slot.

### Versioned turns on a serving worker

For rendered chat, [save the turn receipt and use `Chat::if_version`](../server/RUST_SERVING.md#resume-after-a-tool-wait).
Use the lower-level APIs below for explicit token deltas.

A named Native decoder and a stateful workflow share
`EngineDriver::session_version` and `EngineDriver::generate_at_version`.
Direct engine owners use `Engine::session_version` and `Engine::serve_at_version`.
A stamp is local to the committed revision and its owner. It carries no
model buffers and does not require checkpoint support.

An in-process client can release a worker during a tool wait. Save the stamp
associated with the output that triggered the tool. Acquire a new lease for
that same session when the result arrives. The lease routes the request,
and the stamp proves which history the result belongs to. Worker-local
session numbers can collide.

```rust,ignore
// Observe once while the starting history is known.
let base = driver.session_version(&lease).await?;
drop(lease);
// After the wait, reacquire the lease and supply only the new token IDs.
let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(new_tokens));
request.options.session_prompt_mode = SessionPromptMode::Append;
let (turn, receipt) = driver.generate_at_version(
    new_lease, base, request, ToolCallPolicy::Disabled, None, GenerationDelivery::Streaming,
).await?;
turn.admission.await??;
let mut events = turn.events;
while let Some(event) = events.recv().await {
    match event {
        DriverEvent::Finished(result) => {
            record_result(result, receipt.committed_version())?;
            break;
        }
        DriverEvent::Error(error) => return Err(error.into()),
        _ => {}
    }
}
```

The example appends exact token IDs to a Native decoder. To submit
[versioned tensor inputs](STATEFUL_INFERENCE.md#submit-tensors-at-the-observed-version),
pass `Some(GenerationMedia::Tensors(input))` in place of `None` to
`generate_at_version`. A Native decoder requires direct input bindings.
Send the current features every turn, including on an append. Changed
features can invalidate the physical prefix. For a workflow,
supply the declared inputs for one turn, including prepared tensors when
needed. The workflow decides which state continues. `SessionPromptMode`
controls only a bare decoder. Use `SessionVersion::Native` when an operation
specifically requires a Native stamp, such as selecting a pinned decoder checkpoint.

The owner validates the base before model admission or token delivery. A
stale base yields `DriverFailureKind::SessionConflict`. The receipt records
the new version before the lease is released. Keep it with that result,
even if another writer starts immediately. On missing completion, missing
version or conflict, reconcile the history before resubmitting. A failed
stream may already have published a prefix. A successful buffered or
streaming turn can use the same receipt protocol. After a move or restore,
reconcile any pending application input and observe the destination again.
A stamp from the source cannot follow the transfer.

On failure, keep the `TurnReceipt` returned by `generate_at_version`.
Drain or drop `turn.events`, then call `receipt.wait().await`. Inspect
[`TurnOutcome`](../server/RUST_SERVING.md#check-what-survived-an-interrupted-stream)
to distinguish a rejected base, a failed turn that left the version
unchanged, and a failure after publication. A worker that drops the
command without reporting leaves an indeterminate outcome. An engine
success may still be followed by a delivery error.

Use Full for edited prompts. The ordinary HTTP routes still supply full
rendered prompts. No version stamp crosses the wire. Media and workflow
inputs keep their existing delivery paths.

### Partitioning prefix reuse

A trusted host can call `engine.create_native_session_in_scope(scope)` with a
`PrefixCacheScope::new(id)` and a 32-byte ID assigned to a reuse domain. Give
two conversations the same identifier only if both may reuse the same
prefixes. Use a stable value for reuse after reopening the SSD store.
The scope follows a fork and survives reset. Restoring a file keeps the
destination's scope. Closing a session does not purge cached prefixes.

With caching enabled, ordinary sessions and requests submitted without a
scope share the unscoped partition. It is distinct from every explicit scope. Matching
scope is required for recurrent checkpoints, tiered blocks and connector
chunks. A private connector still requires the same session. All model and
state checks still apply. The host remains responsible for authenticating
callers, authorizing session and file access, and protecting the cache
directory. Workflow sessions do not accept Native prefix scopes.

#### Reuse a prefix in a continuous batch

Run the [CPU example](../../crates/nxrt-engine/examples/scoped_batch.rs) from
the repository root. It uses the checked-in tiny model and a RAM-only cache.

```sh
cargo run -p nxrt-engine --example scoped_batch
```

A named session processes seven tokens in scope A and closes. Two requests
then submit the same prompt in one batch. With three-token blocks, A can
restore two blocks and still run the final token for logits. B starts cold.

```text
same scope reused 6 tokens, different scope reused 0
both outputs match the original session
```

To use this in a host, load a Native decoder that supports independent slots
and declares continuous batching. Set `EngineConfig::native_decode_batch` to
`Some(2)` for two slots. Set a positive `kv_cache_ram_bytes` budget and
`kv_cache_disk_bytes: Some(0)` for RAM only. For [reuse after restart](#reusing-blocks-across-model-loads)
also set a private `kv_cache_dir` and a positive disk budget. The default
block width is 256 tokens. The example sets `kv_cache_block_tokens: Some(3)`
to make short prompts eligible.

Assign a stable 32-byte ID in the trusted host. Give each request the scope
of the sessions it may share with. Do not accept a caller-selected ID.

```rust
use nxrt_engine::{AdmissionOptions, PrefixCacheScope};

let scope = PrefixCacheScope::new(authorized_domain_id);
let mut batch = engine.continuous_batch_manager(2)?;
let handle = batch.submit_in_scope(request, scope, AdmissionOptions::default())?;
```

Drive `step()` while `has_pending_work()`, then `drain()`. Match
`Finished` events from `poll()` by handle and read `result.prefix_cache_hit_len`.
Handle `Aborted` separately. With a queue deadline, also check
[`poll_admissions()` for rejections](../validation/state-kv/fair-prefill.md#waiting-for-a-slot).
The scope follows the request through priority scheduling and slot reuse.
Only a successful commit shares a new block. Set `request.options.cold_start`
before submission to skip both lookup and publication for that row.

`submit` and `submit_with_admission` use the unscoped partition, distinct
even from an all-zero ID. Anonymous HTTP requests do not select a scope.
For async Rust services, use [`Runtime::generate_in_scope` or
`Chat::prefix_scope`](../server/RUST_SERVING.md#partition-prefix-reuse-across-requests).
An unsupported backend can still generate with zero reuse.
[Check isolation and cancellation](../validation/state-kv/fair-prefill.md#sharing-committed-prefixes).

#### Share an exact checkpoint between a batch and a named session

For a Native decoder with recurrent or compressed state, the useful
boundary may fall inside a block. For example, a tool prompt might share
five tokens out of seven. Request that exact checkpoint once. This uses
the engine's in-memory index and works even with the block store disabled.
The model must allow prefix reuse and support complete Host snapshots on
independent slots. The engine skips hidden kernel state and private
proposer state that it cannot restore from a prefix.

Given two full prompts with those five shared tokens, use the same scope
and loaded engine on both sides. Start with an idle batch manager.

```rust
use nxrt_engine::{AdmissionOptions, ContinuousBatchEvent};

first.options.semantic_prefix_len = Some(5);
let mut batch = engine.continuous_batch_manager(2)?;
let handle = batch.submit_in_scope(first, scope, AdmissionOptions::default())?;
while batch.has_pending_work() {
    batch.step()?;
}
batch.drain()?;
let mut finished = false;
for event in batch.poll() {
    match event {
        ContinuousBatchEvent::Finished { handle: h, .. } if h == handle => finished = true,
        ContinuousBatchEvent::Aborted { handle: h, error, .. } if h == handle => anyhow::bail!("{error}"),
        _ => {}
    }
}
anyhow::ensure!(finished, "missing batch completion");
drop(batch); // Return the decoder to the engine.

let peer = engine.create_native_session_in_scope(scope)?;
second.options.semantic_prefix_len = None;
let result = engine.generate_in_session(peer, second)?;
println!("reused {} prompt tokens", result.prefix_cache_hit_len);
engine.close_session(peer)?;
```

Expect five reused tokens if the checkpoint remains available and no
longer compatible block exists. The reverse direction works too. A batch
row can resume from three tokens saved by a named session, evaluate two
more and publish a five-token checkpoint. A five-token prompt itself must
stop earlier to leave a row for logits. The hint limits the search to
the requested cut. Without a hint, the longest eligible checkpoint or
block wins, with an exact checkpoint preferred on ties.

Only a successful row commit exposes the new cut. Concurrent requests
can miss while the first is still running. A failed or cancelled row
leaves earlier checkpoints available. A cache eviction may force replay
on the next request. Check `engine.recurrent_prefix_cache_stats()` after
dropping the manager. Its counters cover both named and batched requests.
RAM/SSD block hits have [separate counters](../validation/state-kv/fair-prefill.md#sharing-committed-prefixes).

For custom `BatchedDecodeSession` implementations, the final two arguments
of `try_restore_prefix_for_row` are the trusted scope (`Option<&[u8; 32]>`)
and requested cut (`Option<usize>`). Preserve the scope for both reads and
writes or skip both. To stage an optional cache update, override `finish_row`
to deactivate the row and return a `RowPublication`. The callback may borrow
the backend until commit. Dropping it must discard the update. Ordinary
abort and rollback paths must also discard any attached update.

#### Share conditioned prefixes

Use this when two Native sessions may share prompt computation under the
same adapter or other frozen request inputs. First [enable the block
cache](#reuse-a-checkpoint-after-a-prompt-edit) before loading the engine.
For sensitive inputs, start with a positive `kv_cache_ram_bytes` and
`kv_cache_disk_bytes = Some(0)`. With disk storage enabled, **derived KV
and recurrent state can survive the request and process**. Protect the
cache directory as you would protect session files.

Assign a scope in the trusted host. For example, given a loaded engine, a
registered adapter name and two requests with a shared token prefix, run
the following helper twice with the same host-assigned ID.

```rust
use nxrt_engine::{AdapterActivation, AdapterSelection, Engine, GenerateRequest,
                  GenerateResult, PrefixCacheScope};

fn run_scoped(
    engine: &mut Engine,
    domain: [u8; 32],
    adapter: &str,
    mut request: GenerateRequest,
) -> anyhow::Result<GenerateResult> {
    let id = engine.create_native_session_in_scope(PrefixCacheScope::new(domain))?;
    request.options.adapter_selection = Some(
        AdapterSelection::default().with_row([AdapterActivation::new(adapter, 1.0)])
    );
    let result = engine.generate_in_session(id, request);
    engine.close_session(id)?;
    result
}
```

Check `result.prefix_cache_hit_len` on the second call. For example, with
two-token blocks and the same three-token prompt, a hit reuses two rows
and runs the last row for logits. Change the scope or the effective factor
bytes and the previous block cannot match. A scale change that alters the
bound tensors also changes the key. When using
`engine.with_native_request_inputs(&values, |engine| ...)`, bind the same
inputs again on the receiving worker. The cache compares the frozen names,
types, shapes and bytes. The caller still supplies the actual tensors.

If you see zero hits, confirm that the package allows prefix reuse, both
sessions have the same explicit scope, and the prompt has a complete block
before the last token. The ordinary `create_session()` and anonymous paths
skip tiered caching of conditioned requests. A scope never overrides a state
group's reuse policy. [Run the isolation checks](../validation/state-kv/README.md#check-conditioned-prefix-reuse).

### Replacing or restoring a history

Full replacement runs inside the generation transaction. Failure or cancellation
restores the previous committed session. Dense KV can reuse a matching prefix
when the backend supports the required rewind. A recurrent decoder can keep
its live cursor for an exact continuation. A shorter token match alone cannot
reconstruct its earlier state.

Set `GenerateOptions.semantic_prefix_len` to request a checkpoint at a
useful boundary, such as the end of stable instructions. Later requests
can [reuse a committed checkpoint](#reuse-a-checkpoint-without-repeating-the-hint)
without repeating the hint.
The boundary must leave at least one input row for logits. On eligible Native
Host graphs an edit can restore all state at this exact cut, even when the
session already owns the active decoder. The package must permit reuse.
The snapshot must match the prefix tokens, length, model, physical origin
and conditioning. This cache skips graphs with hidden kernel progression or
private proposer state requiring owner retention.

#### Reuse a checkpoint without repeating the hint

Suppose two sessions on the same Native engine share five tokens of
instructions followed by different questions. The first session requests
a checkpoint at five. The second sends its full prompt and lets the engine
find the longest usable prefix. No disk cache is required.

Given two full requests, a loaded engine and a [host-assigned scope](#partitioning-prefix-reuse),
run the following inside a function returning `anyhow::Result<()>`.

```rust
use nxrt_engine::SessionPromptMode;

let source = engine.create_native_session_in_scope(scope)?;
first.options.session_prompt_mode = SessionPromptMode::Full;
first.options.semantic_prefix_len = Some(5);
first.options.cold_start = false;
engine.generate_in_session(source, first)?;
engine.close_session(source)?;

let peer = engine.create_native_session_in_scope(scope)?;
second.options.session_prompt_mode = SessionPromptMode::Full;
second.options.semantic_prefix_len = None;
second.options.cold_start = false;
let result = engine.generate_in_session(peer, second)?;
println!("reused {} prompt tokens", result.prefix_cache_hit_len);
engine.close_session(peer)?;
```

With a retained five-token checkpoint, matching inputs and no longer
candidate, a seven-token request reuses five tokens and evaluates two.
Use the same options for committed streaming. Setting the hint to
`None` allows reuse without requesting another recurrent checkpoint.
Configured RAM/SSD block caching remains independent. To bypass cached
and live prefixes, set `cold_start = true`.

The lookup leaves at least one prompt token to compute logits. If the
only stored cuts are three and five and the new prompt has exactly five
tokens, the engine can start at three. Editing token five also rules out
the five-token cut. A fork that can still be promoted keeps its inherited
state even if a longer unrelated checkpoint matches.

Check `engine.recurrent_prefix_cache_stats()` for successful installs and
publications. Eviction, a different scope, conditioning or insufficient
rollback space can reduce reuse. A cancelled restore can increment the
counters while leaving the session version unchanged.
[Run the CPU tests](../validation/state-kv/README.md#check-automatic-recurrent-reuse).

#### Reuse a checkpoint after a prompt edit

For a Native hybrid decoder, choose a stable prefix in the **final token
sequence**, including any template and special tokens. Configure optional
block storage before loading the engine. Pass the full revised prompt on
each edit. The following helpers use a caller-owned session and request.

```rust
use nxrt_engine::{Engine, EngineConfig, GenerateRequest, GenerateResult, SessionId, SessionPromptMode};
use std::path::PathBuf;

pub fn enable_blocks(config: &mut EngineConfig, private_dir: PathBuf) {
    config.kv_cache_dir = Some(private_dir);
    config.kv_cache_ram_bytes = Some(256 << 20);
    config.kv_cache_disk_bytes = Some(2 << 30);
    config.kv_cache_block_tokens = Some(256);
}

pub fn run_edit(
    engine: &mut Engine,
    session: SessionId,
    mut request: GenerateRequest,
    stable_tokens: usize,
) -> anyhow::Result<GenerateResult> {
    request.options.session_prompt_mode = SessionPromptMode::Full;
    request.options.semantic_prefix_len = Some(stable_tokens);
    request.options.cold_start = false;
    engine.generate_in_session(session, request)
}
```

Use a private cache directory for persisted state. For RAM alone, set
the RAM budget and leave both the directory and `NXRT_KV_CACHE_DIR`
unset. The sizes above are examples. Use a budget that fits the complete
state including the recurrent sidecar.

When a requested boundary is ahead of the reusable live state, the engine
compares that state with the longest matching in-memory recurrent checkpoint
and eligible RAM/SSD blocks through the boundary. It can restore a block
only with all required state. A tie favors live state, then the in-memory
checkpoint. A fork that needs its inherited state keeps that lineage.

For example, with three-token blocks and a ten-token prompt, ask to keep
the state after token seven.

```text
token count       3       4       6       7       9       10
candidate        live   radix   block   target   block    end
                                  │        │
                                  └─ run ─►│  capture privately
                                           └─ finish prompt and commit
```

The six-token block saves two rows of prefill over the radix checkpoint.
Restoring nine would skip the requested recurrent state at seven. An exact
block at the target needs no extra prefill to capture it. On commit, a
later session in the same scope can reuse the new checkpoint. Cancellation
can warm RAM from SSD but cannot publish the private checkpoint. Editing
token five invalidates the six-token block even if the suffix still matches.

What if a seven-token recurrent checkpoint also exists? The engine prefers
it over the six-token block. If it cannot reserve rollback space before
installing that checkpoint, it tries complete RAM or SSD blocks at or
below seven that improve on the live prefix. A block can fit when the
checkpoint cannot because the CPU decoder can sometimes
[append into spare capacity](#storage-and-publication). You can keep using
the same `semantic_prefix_len`. The engine never retries a longer block it
already rejected. Errors while installing a selected recurrent checkpoint
still abort the turn.

Check `result.prefix_cache_hit_len` for the request. Compare
`engine.recurrent_prefix_cache_stats()` and `engine.tiered_prefix_cache_stats()`
before and after a turn to see which store supplied rows. Counters include
work performed on cancelled turns. Try the [three selection cases](../validation/state-kv/README.md#check-tiered-prefix-recovery)
locally without a model download. Expect three passing tests.

```sh
bazelisk test //:nxrt-engine-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=recurrent_joint_prefix_ --test_output=all --nocache_test_results
```

#### Reuse a recurrent checkpoint under memory pressure

Use `run_edit` above with a Native decoder that allows prefix reuse and
keeps recurrent state in Host tensors. The in-memory index belongs to
the engine. You can skip `enable_blocks` for this example.

1. In session A, pass seven tokens with `stable_tokens = 5`. Let the turn
   commit. Check `engine.recurrent_prefix_cache_stats().stores` to confirm
   that the engine kept the checkpoint.
2. In session B on the same engine and in the same scope, process the
   first three tokens. Then call `run_edit` with the full seven tokens
   and the same boundary at five.
3. If the checkpoint is still resident and eligible, expect
   `result.prefix_cache_hit_len == 5`. The decoder evaluates the last two
   prompt tokens. Cancelling before commit leaves B at its prior version.

When the turn already holds the exact original Host tensors for rollback,
the engine can switch to A's checkpoint without reserving another snapshot.
You do not need to pin B first. Both sets of tensors stay funded until
the decision. Normal forward execution still needs working memory.
Separate writable CPU KV buffers require their own rollback protection.
An evicted checkpoint or insufficient rollback capacity can reduce reuse.
[Run the pressure and cancellation checks](../validation/state-kv/README.md#check-recurrent-checkpoint-ownership).

#### Reusing blocks across model loads

For a Native decoder with Host snapshots, setting a cache directory and
a positive disk budget opts into a full content check at load. The first
load may take longer for large external weights. The engine reads the
declared weight regions and binds the model, decoder metadata, tokenizer
and precision. A sealed prepared model supplies its admitted source and
product identity. Execution-specific packing and K/V types also participate
when the prepared model supplies an execution identity.

| Configuration | What can survive a reload? |
| --- | --- |
| RAM only, state files disabled | No shared blocks across loads. No decoder content scan for either feature. |
| SSD enabled, state files disabled | Compatible prefix blocks. Session export stays disabled. |
| SSD and state files enabled | Compatible prefix blocks and separately saved sessions. The decoder identity is computed once. |

To reuse a prefix after reload, use the same private directory, block
width and session scope. Call `engine.flush_tiered_prefix_cache()` to wait
for queued writes before opening a second engine. A changed external
embedding invalidates the old prefix even if the ONNX file and every
tensor shape stayed the same. Reloading the original weights can reuse
their blocks while they remain in the store.

The new Native cache namespace ignores blocks written with the old
sampled file identity. Expect a cold first request after upgrading.
No manual purge is required. To avoid persistent caching, set
`config.kv_cache_disk_bytes = Some(0)` and give RAM its own positive
budget. [Verify isolation across reloads](../validation/state-kv/README.md#check-model-identity-across-reloads).

#### Storage and publication

Native recurrent checkpoints share completed, immutable Host tensors
with their decoder and copy mutable bindings. Before capture, reserve the
full radix key and any payload without matching Host and process grants.
The key belongs to the index. The payload quota follows the restored state
until its last owner drops, even if the index evicts the entry first.

The first published checkpoint registers the cache with its Host memory
authority. Under pressure, any claim on that authority can reclaim idle
snapshots in least-recently-used order.
An in-flight restore pins its snapshot. The governor checks actual free
capacity again before granting the claim. Eviction can increase replay
work on the next prompt but leaves committed sessions unchanged.

The optional RAM/SSD store also requires every state group to permit prefix
reuse. A recurrent sidecar supplies missing tensor data only. Conditioned
requests require an [explicit scope and matching inputs](#share-conditioned-prefixes).
The store skips proposers that require private state and decoders with hidden
kernel state. Buffered and streaming requests keep a candidate
private until successful completion. A suspended response holds its Host
reservation. Abandoning it releases the candidate without queueing a write.

CPU workers with in-place bindings save only the live rows of each head.
Another worker can load those rows into ordinary tensors and vice versa.
With [block caching enabled](#reuse-a-checkpoint-after-a-prompt-edit), the
CPU decoder chooses how to restore each candidate automatically. No extra
flag is needed. For the six-row example below, set
`config.kv_cache_block_tokens = Some(3)` before loading the engine and
leave at least one prompt token after the shared six-token prefix.
`result.prefix_cache_hit_len` reports the reused prefix length. It does
not tell you whether the decoder allocated new storage.

| Current CPU bindings | What the decoder does |
| --- | --- |
| Empty, with room for the cut and next prompt row | Loads live rows directly into existing capacity. |
| All live rows match the start of the block byte for byte, with enough room | Writes only the new rows. For a three-row history and six-row hit, it checks three and writes three per head. |
| A live row differs, the history is longer, or capacity is insufficient | Builds an independent bank for the cut and one more row. Keeps the old bank for rollback when required. |

Equal tokens can produce slightly different floating-point results when
prefill widths differ. The decoder compares live bytes in bounded chunks
before appending. A failed append leaves the old cursor in place. If a
replacement needs more Host memory than is available, the worker can try
a shorter prefix or recompute. Budget separately for the cached block,
other model state and subsequent forward passes.
[Check CPU restore under memory pressure](../validation/state-kv/README.md#check-cpu-prefix-storage).

Publication transfers the provisional Host grant with the two encoded
frames. A RAM entry, an asynchronous writer and readers can pin the
same payload. Only the last owner releases its charge. The configured
RAM and pending-write limits bound cache retention and queue occupancy
separately. Host pressure can evict idle RAM entries in LRU order.
A reader or pending write keeps its grant even after removal from RAM.

The engine opens each store on its own Host authority. Direct callers of
`TieredPrefixStore::open` supply the governor and holder. Pass the exact
Host `KvCache` lease to `put`. A lookup returns a `TieredPrefixPin`
which borrows as a block and shares its backing on clone. SSD restoration
admits the combined KV and sidecar size before allocating either payload.
A refused read increments `read_admission_misses`, preserves both files
and allows a shorter matching prefix or ordinary execution.

#### When a stored block cannot be restored

Named Native turns and continuous batch slots try shorter complete blocks
automatically. For example, a 13-token prompt can have stored cuts at 3,
6, 9 and 12. If the decoder rejects the tensor inventory at 12 and 9,
it can resume at 6. The lookup stops there. If all eligible blocks fail,
the engine keeps its local choice or computes the prompt from scratch.
An inherited fork still needs its own state to qualify for promotion.

Storage hits count readable candidates. `restored_tokens` counts rows
installed by the decoder. Neither counter proves the turn committed.
Use the session version or the committed result to make that decision.

Direct `nxrt-kv` consumers can use `TieredPrefixStore::prefix_candidates`.
Pass the ordered chain from `compute_prefix_block_chain`, your best local
row count and the required recurrent signature, if any. Only longer cuts
are returned. Keep the pin until the consumer finishes reading. In this
synchronous example `Ok(false)` means the attempt left the destination
unchanged. Propagate errors when that guarantee is unavailable.

```rust
use nxrt_kv::{PrefixBlockHash, TieredPrefixBlock, TieredPrefixStore};

pub fn try_blocks<E>(
    store: &TieredPrefixStore,
    chain: &[(usize, PrefixBlockHash)],
    local_rows: usize,
    signature: Option<&str>,
    mut install: impl FnMut(&TieredPrefixBlock) -> Result<bool, E>,
) -> Result<usize, E> {
    for (block, _) in store.prefix_candidates(chain, local_rows, signature) {
        if install(&block)? {
            store.record_restored_tokens(block.token_len);
            return Ok(block.token_len);
        }
    }
    Ok(local_rows)
}
```

Run the [recovery tests](../validation/state-kv/README.md#check-tiered-prefix-recovery)
to compare both execution paths against a cold turn.

With no recoverable cut, a supported full replacement reprocesses the
complete prompt. A cache miss can prepare a new boundary for future turns.
Only a committed turn publishes it. Explicit `cold_start` bypasses live
and cached prefix reuse while preserving the requested logical input.
An explicit session rewind still requires independent backend support.

`Engine::session_position(session)` reads a `SessionPosition`, a logical token
coordinate. It does not record token IDs, materialized KV, or an invocation
revision. `rewind_session_to(session, position)` or `rewind_session_by` truncates
the current history when supported; at the same coordinate, a divergent history
remains divergent. Hosted conversations report their declared prompt
continuation length. Other workflows report counted generated tokens, which may
stay unchanged across committed turns. Only supported Native hosted profiles can
truncate replayed decoder history while retaining frozen encoder state.

Use `checkpoint_native_session` and `restore_native_session_checkpoint` for a
supported exact Native boundary on its original live session and reset epoch.
Use `checkpoint_workflow_session` to retain a committed workflow turn on
the current worker. `restore_workflow_session_checkpoint` installs its
semantic cells, effect cursors, output heads and payloads, supported Native
kernel state (including RNG), managed slots and generated-token count together.
Local opaque slots share their immutable committed frame. A checkpoint taken
before the first turn restores the empty frame. Restoring a checkpoint leaves
advisory values alone and never redelivers an output.

Each restore issues a new revision. A repeated restore on the same owner
retains the fork point proven by that checkpoint. Restoring into a different
owner never grants the original branch's right to replace its parent.
A different owner or reset incarnation needs branch access for every recovery
dependency. Managed slots also require permission to pin a branch at capture.
A frozen encoder stays bound to its source and reset epoch. A missing state
participant, unsupported speculative driver or insufficient staging capacity
fails before publication. A raw workflow name only addresses an Engine counter
when it exactly matches a registered session key.

Use a portable state file or explicit handoff between workers, even when
they share weights. A token position alone cannot recover an invocation.

The ordinary Native-core frame includes every loaded independent Native MTP,
Draft or CPU Eagle participant even when the request used explicit speculation
`None`. MTP kernels retain their declared proposal-local or session-retained
lifetime. Draft files preserve private prefix, KV, conditioning, cached logits
and semantic kernels. Eagle files preserve actual per-cache tensors, complete
head kernel state, materialized prefix, anchor tokens, fused/recycled hidden rows
and cached logits. Missing, foreign or extra proposer inventories fail before
the first target payload byte.

Eagle's load-time identity includes the actual loaded head, complete embedding
table (including input-only rows), token map, ordered feature ports and KV mode.
Each cache's sequence axis comes from its declared variable or initially-empty
dimension under the explicit leading-batch single-sequence ABI; remaining
non-batch input dimensions must be fixed. Missing or ambiguous geometry is
rejected. Cache layouts and floating types are validated separately per tensor.
Saving uses the admitted loaded identity and never re-reads changed asset files.

For shared payload owners, fallible snapshots and the remaining memory-accounting
boundaries, see [Generation payload ownership](../memory/GENERATION_PAYLOAD_OWNERSHIP.md).
State-file support alone does not establish complete Host or worker governance.
Major Host past/tensor buffer copies retain the owning Engine governor and
allocator/process authority. Borrowed restore copies actual buffers; owned restore
moves their retained maps and tensor owners. In-place length updates preserve the
actual backing, and partial growth retains old or successfully replaced bindings
so a healthy retry can reuse completed growth. Eligibility follows graph/I/O
metadata and the declared storage policy.

Snapshot manifests, payload sizes, expansion and major allocations retain their
coarse limits. Ordinary keys, descriptor/header views and small wrappers use normal
ownership, with no separate per-object credits. Committed workflow tables retain
their actual payload owners across reset, failure and publication. These controls
preserve backing lifetimes and cancellation/commit semantics; they do not claim
exact accounting of allocator overhead, provider-private caches or process RSS.
See [resource-limit principles](../architecture/RESOURCE_LIMITS.md).

The content identity covers the ONNX model, referenced external weight regions
(including nested graphs, sparse tensors and local functions), external compiled
context payloads resolved by the loader, semantic metadata, derived decoder I/O,
the loaded tokenizer and EOS facts, and decode precision. It is fixed when the
model loads. Saving never re-identifies an already-loaded model from subsequently
changed files. Equivalent tokenizer object key order does not change identity.
An incompatible model, tokenizer, metadata or precision is rejected before state
publication. Opaque in-memory `NativeSessionSnapshot` captures remain bound to
one engine ownership generation; verified files can cross those boundaries.

## Bounds and restore behavior

`NativeStateFileLimits` defaults to 4 GiB per file, 16 MiB per manifest, and
1,048,576 logical tokens. The engine also applies its model context ceiling.
Callers can choose explicit tighter or larger file bounds; host memory admission
still applies. Parsed manifests, captured snapshot descriptors, payload buffers
and decoded CPU-row inventories reserve memory before allocation. Imported payload, canonical/generated metadata and
parsed-manifest grants survive live restore, capture and retained-owner switches.
A fresh complete capture replaces the prior legacy snapshot quota with its own
quota; it does not build an unbounded chain of operation-history charges. Grants
are released after their backing and the last shared state owner. Insufficient headroom fails without changing live state.

A restore validates the complete tensor inventory, names, dtypes, ranks, static
geometry, KV cursors, declared compressed-record/carry contracts, hidden width
and token vocabulary. The payload checksum and exact file boundary must verify
before the engine installs any state. Existing state is captured under a
separate undo lease before physical writes. A failed restore rolls back the
previous physical owner; failed undo poisons affected conversations until reset.
CPU in-place KV storage can grow to fit saved live rows while preserving its
previous content. Unused capacity is not serialized.

The codec requires a host-state Native decoder on a little-endian machine.
Device-owned decoder state needs its explicit portable participant. Ordinary
interpreted Native CPU workflows use the separate workflow file API below. Enabling the flag for an unsupported executor fails at
load; it is never silently ignored. An inactive logical token history is not an
executable cache and cannot be exported through this API.

## Save a reply and its exact session together

A worker finishes turn 42 and loses the connection before the client sees
the reply. Running turn 42 again can append the prompt twice or consume a
different random draw. Save the **reply and the state immediately after that
reply** as one committed record. On restart, load that record once. Return
the saved reply for a matching retry. Run the model only for turn 43.

### Try it on CPU

From the repository root, run the [complete Rust example](../../crates/nxrt-engine/examples/checkpoint_reply.rs).
It uses checked-in fixtures and a temporary directory.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_arg=checkpoint_reply --test_arg=--nocapture --test_output=all
```

Or run `cargo run -p nxrt-engine --example checkpoint_reply`. The Native
decoder recovers token `[0]` and generates `[1]` next. The interpreted
workflow emits `[0]` on both turns, so the example also compares the full
conversation against uninterrupted execution. The extra call on the source
is a test control. Omit it in an application.

### Wire it into a host

1. **Before dispatch**, persist a stable conversation identifier, operation
   number, base revision and the canonical request or its digest. Include
   variable sampling options, model revision, adapters and conditioning.
   Serialize writers for this conversation. The example assumes one trusted
   directory per conversation and model with fixed sampling options.
2. **After success**, keep exclusive access while you take
   `let completed = engine.session_version(id)?;`. If a scheduler may have
   advanced the session, use the original completion's committed version.
   Looking up the latest version later can pair the wrong state with a reply.
3. **Publish once** with `engine.write_session_checkpoint_at_version(&completed, writer_factory, options)?`.
   The factory gets the exact state byte count
   after admission checks. Budget the application header separately. In
   [`publish`](../../crates/nxrt-engine/examples/checkpoint_reply.rs) the factory
   writes a bounded JSON header and returns the same temporary file for the
   engine to append its checkpoint. Finish and sync the file, rename it in
   the same directory and sync the directory where supported. A transactional
   store can commit the two values together instead. Acknowledge only after
   durable publication.
4. **After worker loss**, fence the previous writer. Check the trusted
   record's identity and length, open the matching package and create a
   private destination. Use its **new local version** for restore. Pass only
   the checkpoint bytes through EOF, keeping any buffered reader intact.

```rust,ignore
let id = worker.create_session()?; // fresh worker, unscoped session
let empty = worker.session_version(id)?;
let summary = worker.restore_session_checkpoint_at_version(
    &empty, &mut reader, options,
)?;
let current = worker.session_version(id)?; // use for the next turn
```

5. **On retry**, compare the operation, base and request. A match returns
   the recorded reply without restoring again. Reject a reused operation
   with different inputs. If the outcome is unknown, reconcile the journal
   and any external actions before dispatch. Never rewind a live session
   just to answer an older retry.

### Policy and failure handling

Use `nxrt_engine::SessionFileOptions::default()` for unscoped sessions.
Set `native.max_bytes` and `workflow.max_bytes` to the storage budget.
Only the active codec's limits apply. Load a Native decoder with
`EngineConfig.native_state_files = NativeStateFilePolicy::Required`.
For a scoped decoder, bind the trusted scope to the record, set
`options.prefix_scope = Some(scope)` on both calls and create the destination
with `create_native_session_for_restore(Some(scope))`. The checkpoint bytes
cannot authenticate the tenant. Workflows require `prefix_scope = None`.

| Failure | Host action |
| --- | --- |
| `SessionVersionConflict` or wrong scope | The writer factory or checkpoint reader was untouched. Reconcile ownership and request identity before retrying. |
| Writer or sync failed before rename | Discard staged bytes. The in-memory turn may already have committed. Preserve the previous durable record. |
| Publication outcome uncertain | Inspect the durable record under the writer lease before acknowledging or replaying. |
| Damaged or incompatible checkpoint | Keep the current destination. Recover a validated record or rebuild from trusted history. |

`SessionVersion` and the returned `SessionRevision` are local observations.
Keep application IDs in the journal. The example stores one outstanding
reply and assumes trusted storage. Retain a bounded history for multiple
outstanding acknowledgements. A model checkpoint alone cannot deduplicate
tool calls or prove delivery to a client.

## File and transport ownership

The engine accepts `Read` and `Write`, not paths. The caller controls path
admission, storage quota, concurrent access and timeouts. Stage a temporary file,
finish the write and any required sync, then publish it atomically. An I/O error
can leave a partial writer output, while the live conversation is unchanged.
The reader must supply one finite file; trailing data is rejected.

The complete Native-core v1 encoding is `NXRTNC01`, a 32-byte model identity, little-endian u64 complete-manifest
and payload lengths, a strict JSON layout manifest, contiguous tensor/live-row
named conditioning offsets/values and semantic-node codec payloads, and a SHA-256 checksum over everything preceding the checksum. This is
an nxrt format; llama.cpp binary prompt-cache files are not interchangeable.
The checksum detects corruption; model identity checks compatibility, not an
artifact producer's identity.

The manifest also preserves the content identity of request-static decoder
inputs, such as audio features. Restoring under an active request with different
conditioning fails before tensor payload admission or live-state mutation.
Restoring outside a request retains that identity; the next request must bind
its inputs, and changed conditioning resets KV before prefix reuse. The file
does not contain the original media or request input payloads. Rebind those
inputs to continue the same conditioned conversation.

The server exposes `GET /slots` for profiles with an admitted Native
single-sequence cache participant. Each row identifies a physical owner; an
independent Native CPU owner pool can expose several slots. Queue capacity and
logical conversation count do not create additional slots. `is_processing`
follows that owner thread, and `n_past` is its last completed task's retained
physical cursor. `fail_on_no_slot=1` returns 503 while the selected executor is
busy. Unsupported profiles return 501 and advertise `endpoint_slots=false` in
model properties.

Start with `--slot-save-path DIRECTORY` to enable
`POST /slots/{id_slot}?action=save|restore|erase`. Save/restore take a JSON
`filename`; erase takes no filename. Actions queue on the selected model owner,
so a save waits for that owner's active generation to finish. Restores populate
the private cache used by stateless requests; named conversation histories
remain independent. The file codec remains nxrt-specific, not llama.cpp
binary-compatible.

Filenames must be plain names within the opened capability directory. Atomic
staging preserves an existing file on failure; files are private on Unix.
One server owns each directory through a process lock. Defaults bound each
file to 4 GiB, the directory to 16 GiB and entries to 128; configure these with
`--slot-save-max-file-bytes`, `--slot-save-max-total-bytes` and
`--slot-save-max-files`. Atomic replacements need space for both old and staged
files. These bounds include other directory entries, so use a dedicated
directory. A process crash may leave a staging file, counted against the bounds;
remove it while the server is stopped after checking its provenance.


## Logical kernel state in control-flow bodies

A semantic node belongs to its lexical graph scope, independently of the
shape-specialized kernel or `If`/`Loop`/`Scan` plan executing it. The root Session
retains the complete scope tree, including branches not yet executed. Changing
input widths, evicting a compiled child plan, or evicting an outer plan therefore
does not reset the inner node's stream. Provider factories declare participants
before concrete shapes are available. Compiled mutable nodes must preserve their
source node identity and codec schema; an undeclared mutable rewrite is rejected
with its node context rather than acquiring an unrelated state owner.

`NodeExecutionStatePath` contains ordered graph steps, each with an owning
`NodeId` and a typed `GraphAttribute` name/optional list index, followed by the
leaf `NodeId`. Repeated leaf IDs or names in sibling bodies are distinct.
`NodeExecutionStateGraphStep` and the Session visitor API expose that structure
without flattening it into strings. Native-core v1 manifests encode the graph steps
as `graphs: [{owner, attribute, index}, ...]` beside the leaf `node`, `schema` and
payload byte count. A literal attribute name containing brackets is not an
ordered `GRAPHS` element. The entire loaded participant list and path/schema
identity are checked before tensor or codec payload reads. Native import validates
codec payloads before live writes. Errors preserve the exact path and original cause.

The shared registry retains the complete owning `Arc<dyn NodeRunState>`, including
any provider funding wrapper. Compiled plans only borrow it; they do not detach
an inner `Any` value, reconstruct an allocator, or implicitly transfer device
state. Ordinary provider fallback can still occur before semantic state exists.
Mixed-provider child execution preserves its ordinary placement path and marks
the logical child unavailable for portable capture; the parent checks that marker
before lending any codecs. Changing the logical scope's provider does not certify
portable state on the new owner: mixed-provider transfer, opaque graph-kernel inventories and inline/verify
sibling provenance still need their explicit participants.

Initialized unseeded streams preserve their actual key and counter, without
re-seeding on a request or on restore. A not-yet-initialized unseeded branch still
has future OS entropy: these tests do not claim that two later cold executions
will draw the same future key. Explicitly seeded unseen branches have a stable
initial boundary. The maintained tests exercise actual CPU If/Loop/Scan
execution, multi-level plan eviction, same/fresh-Session continuation, initialized
unseeded continuation and a real Native nested-file decoder. These nested-kernel tests alone do not establish complete workflow files,
all devices, every model or global RSS accounting.

Native semantic codec payloads use `ProcessorArray<u8>` with an explicit
`ProcessorAllocationScope` from the decoder or workflow component governor's
actual Host authority and process manager. Admission happens before capture,
initial-state construction, cloning, or imported payload reads. The array retains
its original scope through owner changes and after its source Session is dropped;
fallible clones pay that same policy. This does not globally change ordinary
activation allocators or establish whole-worker/RSS accounting. Complete byte
reports still include codec bytes, while legacy outer snapshot/file leases omit
those separately funded bytes to avoid charging them twice.

Commit-only callback delivery uses a shared typed committed-output error. Its
count comes from the actual committed token output; conversation lengths use the
committed authored cell when present. A transport failure after semantic commit
keeps both executable kernel progression and the public logical position.

Every named workflow turn now binds a live incarnation and committed version,
including tensor/effect/component-only turns without authored session cells.
Generic and DFlash execution take the same exclusive named lease and prepare a
checked version advance before forwarding. Publication only updates an existing
slot. Failure/cancellation leaves that committed stamp unchanged. Reset advances
it; final close releases the slot, and a new raw binding receives a distinct
opaque origin so old zero-version plans cannot revive. Closing an exhausted
counter remains possible without retaining a per-closed-session tombstone.
Fork positions use actual committed token facts or the authored conversation;
they never substitute the turn version for a logical token count.

A replacement uses one pre-admitted version token shared by map installation and
its caller. The token owns the destination's named lease and fresh local origin;
all arithmetic, keys and table capacity are prepared before live publication.
An unpublished token drops only its own provisional slot and preserves an old
committed stamp. Reset and fork use this authority, and portable restore
consumes the same token without trusting an epoch from the input file.

## Generic Native CPU workflow files

An ordinary interpreted Native CPU workflow can opt into the same load policy,
using its separate `Engine::write_workflow_session_state(session, writer, limits)`
and `Engine::restore_workflow_session_state(destination, reader, limits)` APIs.
`SessionStateFileSummary.logical_tokens` comes from actual Engine accounting.
`materialized_tokens` is `None`: a workflow turn count, authored cell size, or
logical conversation length does not declare a physical cache cursor. This API
does not enable server slots or change `endpoint_slots`.

Set `EngineConfig.native_state_files` to `NativeStateFilePolicy::Required`
on both workers before loading the package. After a committed turn, copy a
checkpoint to a new session on the second worker. The source stays live.

```rust
let limits = nxrt_engine::WorkflowStateFileLimits::default();
let mut cut = Vec::new();
let saved = source.write_workflow_session_state(session, &mut cut, limits)?;
let target = destination.create_session()?;
let restored = destination.restore_workflow_session_state(
    target, &mut cut.as_slice(), limits,
)?;
assert_eq!(saved.logical_tokens, restored.logical_tokens);
```

For ordinary component workflows, see [which files to deploy together
and how to upgrade checkpoints](#ordinary-native-component-files).

### Managed packages with opaque slots

Start with [Save a workflow session and resume it on another KV store](../genai/WORKFLOW_CHECKPOINTS.md)
for the complete package settings, file handling and a runnable Native CPU example.

The same Engine APIs can move a committed managed workflow between
compatible owners. Declare `checkpoint: {adapter: pkg.nxrt.state.slots,
version: '1'}` and permit branching on every opaque slot group. Keep all
tensor carries workflow-owned. Set `native_state_files` to `Required` to
check permission at load or `WhenSupported` to allow private programs too.
The default `Disabled` skips computing the file identity. A newly created
or reset managed session can move before its first turn. Capturing it
leaves slot initialization to the first forward on the receiving worker.

The `NXRTWS04` file and `NXRTWP02` sibling envelope distinguish an
initial session from a committed frame. An initial session has no slot
payload, populated tensor cells, output streams, advanced effect cursors
or logical tokens. Restoring one clears the destination frame at publication
and invalidates stale writers. A committed non-text workflow may also have
zero tokens. Its complete slot inventory and cursors still travel together.
Regenerate earlier pre-release checkpoints from the original run.

A committed slot inventory carries all logical fields, interpreter
cells and output cursors. The generation file binds the admitted workflow,
graph and weight fingerprints, tokenizers and input artifacts. Its identity
is separate from the explicit `ManagedWorkflow` checkpoint API with a
caller-supplied digest. Authenticate the storage separately. The checksum
detects accidental damage.

Each KV slot streams only live rows. Dense sources lend bytes and stores
with range export reuse up to 64 KiB of logical tensor scratch or one
row, whichever is larger. A paged destination can import one page at a
time, even with a different page size. A direct receiver fills its own
unpublished bank. Stores requiring a complete pair still need that Host
payload. TensorBundle export borrows dense fields and streams append
segments in logical order. Restore allocates dense destination fields.
Budget separately for buffering, segment traversal, allocator overhead,
the checkpoint itself and the restored state. See the
[bare graph example](../genai/WORKFLOW_CHECKPOINTS.md#stream-a-tensorbundle-from-a-bare-graph).

The destination checks each field and KV capacity, then rebuilds the
slots under local owners. A paged history can resume on a contiguous
store. The new head receives a local incarnation even if the old and
restored token counts match. Failed reads, checksums or reservations
preserve the previous session. Generation accounting travels separately
from KV row counts.

### Moving a committed session between engines

Capture each version while you still own that engine. The source and
destination may have the same local ID and token count. Only the original
pair of observations authorizes the move.

```rust,ignore
let from = source.session_version(source_id)?;
let to = destination.session_version(destination_id)?;
// Other work may run here. Keep the original stamps.
let moved = source.migrate_session_at_version(
    &from, &mut destination, &to, Default::default(),
)?;
let next = destination.session_version(destination_id)?;
```

The same call moves a Native decoder or a workflow. It checks both owners
before staging the file. A Native destination must have the same prefix
cache scope. The source funds the exact encoded length on Host by default.
Select `SessionTransferStorage::Disk` with an explicit spill budget to
use a private file. Failure to obtain capacity never selects another tier.

For two managed engines in one trusted deployment, use the same stamps
with `source.handoff_managed_session_at_version(&from, &mut destination,
&to, max_host_bytes)` to skip archive encoding. Both must admit the same
checkpoint-enabled package, including weights and input assets. A new or
reset session transfers with zero migrated and shared slots. The caller
authorizes sharing allocation domains.
An incompatible transfer returns an error without trying another route.

To check how much storage forks still share within one engine,
[measure committed slots](../genai/WORKFLOW_CHECKPOINTS.md#measure-live-storage-across-branches)
with `engine.workflow_slot_storage(&[&parent_name, &child_name], SlotScope::All)?`.
Import `SlotScope` from `nxrt_engine::managed`. Select a single slot with
`SlotScope::Slot("left")` or a declared group with `SlotScope::Group("history")`.
Use `unique_bytes` for their combined backing and `saved_bytes()` for
the extra space separate copies at the same capacity would need.

To decide whether a move pays off, [compare generation offers](../genai/WORKFLOW_CHECKPOINTS.md#compare-destinations-for-a-live-generation-session)
with `source.quote_managed_session_handoff`. Inspect `offer.quote()` for
the peak additional Host bytes and projected savings. `offer.install`
rechecks the two versions and costs before staging. The next generation
is a separate operation on the new owner. To keep both original sessions
until the first buffered response succeeds, [commit the move with the first
response](../genai/WORKFLOW_CHECKPOINTS.md#commit-the-move-with-the-first-response)
using `offer.generate`. Check `retirement` separately after success.

If you know the next write
size, [include a KV append forecast](../genai/WORKFLOW_CHECKPOINTS.md#budget-for-the-next-kv-append)
with `SwitchWorkload`. A sibling can use the last free row before
installation, even when neither of the two session versions changes.

The report counts shared and migrated slots, logical Host copy bytes and
peak provisional KV tensor bytes. A [shared owner](../genai/MODEL_PACKAGE.md)
keeps the original immutable history and its grants. Other owners negotiate
lossless import. The copy limit includes tensor carries and retained outputs.
Descriptors, staging and store workspace still need their own headroom.
The generation fixture has five KV rows but only two generated tokens.
Sharing the owner saves all 80 KV bytes while 8 bytes of retained tensor
payload still cross scopes. With two independent paged stores the same
handoff copies 88 bytes and needs zero temporary KV tensor bytes. With two
owners writing and reading the same pool it stages one block, 32 bytes
for two rows in this example. The destination still funds its pages.
See [the live handoff example](../genai/WORKFLOW_CHECKPOINTS.md#move-a-session-between-live-engines).

A `SessionVersionConflict` means at least one observation is stale or
foreign. Reconcile both owners before making a new decision. A refused
import leaves the source open and the destination unchanged. After a
successful restore, Engine drops the temporary storage and closes the
source. A downcastable `SessionRetirementFailure` means the destination
already committed. Use it and resolve source cleanup separately.

For deferred import, `Engine::capture_session_transfer` returns an immutable
file and a freshness witness. `SessionTransfer::restore_at_version` checks
the destination only. The caller owns source fencing, branch permission and
routing. A Disk file allows one reader at a time and rewinds on retry.
Use the serving registry below for named worker failover.

### Register, branch and retire a serving session

A Rust host calls `EngineDriver::register_session` with a registry, client
id, optional worker and optional trusted Native prefix scope. The driver
opens a fresh session. Only the registry publishes it. A copied binding
identifies an owner for lookup. It cannot register another client or grant
write access. A duplicate id leaves its current session intact and retires
the rejected session.

This example uses one driver and a registry with space for both branches.

```rust,ignore
let registry = nxrt_serving::session::SessionRegistry::new(2);
let source = driver.register_session(&registry, "parent".into(), None, None).await?;
assert!(source.evicted.is_none());
let lease = registry.acquire(source.binding, "parent")?;
driver.fork_session(
    registry.clone(), lease, nxrt_engine::SessionPosition::new(0), "child".into()
).await?;
driver.close_session(registry.take_for_close("parent")?).await?;
// The child has its own placement and can continue independently.
driver.close_session(registry.take_for_close("child")?).await?;
```

### Branching after another caller may have run

A position answers how many tokens the current owner holds. An edit can
replace a prompt at the same length. A streaming feature extractor can
update a tensor while its token count stays zero. Use a version when a
decision depends on the particular turn you observed.

```rust,ignore
// Keep the receipt from the successful turn that motivated this branch.
let observed = receipt.committed_version().context("reconcile the session")?;
let lease = registry.acquire(binding, "parent")?;
driver.fork_session(
    registry.clone(), lease, observed.clone(), "local-child".into()
).await?;

// This call acquires its own lease and rechecks the parent independently.
let point = driver.checkpoint_session_at_version(
    registry.clone(), "parent".into(), observed, limits,
).await?;
driver.fork_checkpoint(&point, peer, "peer-child".into()).await?;
```

The local fork needs branch permission. A portable checkpoint also needs
an admitted export path. A saved point can branch on another worker only
while the source remains current and permits branching. These operations
publish independently. A failed export leaves an earlier local child intact.

Direct Engine callers can use `prepare_session_fork_at_version(id, &observed)`
and then `fork_session(plan)`. The first check rejects a stale or foreign
version before snapshot work. Publication checks the plan again. On
`SessionVersionConflict`, reconcile the pending input with the current
state. To preserve an independent history across edits, fork before those
edits. Keeping a version alone retains no history.

Use `SessionLeaseGuard` for turns and forks. A fork publishes only in the
source registry. Explicit removal and eviction return a single-use
`SessionRetirement`. Pass each retirement, including `SessionRegistration.evicted`,
to the driver that owns it. In a multi-model registry the victim may belong
to a different model. If routing fails before submission, downcast the
error to `nxrt_serving::session::SessionCloseMismatch` and pass its
`retirement` to the original driver. A lost acknowledgement is uncertain.
Inspect the owner before retrying.

### Serving worker capacity

The server registry owns eviction across workers. At `--max-sessions`,
ordinary creation may retire an idle session in registry LRU order. A worker
cannot tell whether an apparently idle session is leased or moving. The
driver therefore calls `Engine::require_explicit_session_close` on each
worker. Hosts using the driver directly must close the sessions they open.

The server defaults to no additional worker count limit. Rust hosts can set
`engine_config.native_max_sessions` to cap named Native decoder sessions per
worker. The single private cache used by anonymous generation is separate.
Memory budgets still apply. At this limit creation and restore return
`NativeSessionLimit`, and fork returns `SessionForkError::SessionLimit`.
HTTP create and fork report 429. Free capacity or choose another worker
before retrying recovery with the same point. A standalone engine keeps its
local LRU policy unless the host opts into explicit close.

### Serving worker recovery

A Rust host can protect either a named Native decoder or a portable workflow.
Enable state files when loading the model. The source worker selects its
existing file format and applies the corresponding bounds in
`nxrt_serving::driver::SessionTransferLimits`. The encoder reports its exact length
before writing. Engine reserves that much capacity against the source
worker's shared ledger and process quota. Ordinary sessions pay for no
recovery points.

By default the driver keeps the encoded checkpoint in Host memory. Set
`limits.storage = SessionTransferStorage::Disk` to use a private temporary
file with an explicit `disk_spill_limit`. Either choice can fail before
publication. No automatic spill or retry occurs. Allow headroom for both
the retained checkpoint and the destination's private restore. The byte
limit covers encoded data, excluding filesystem overhead, allocator
metadata and codec workspace.

For a managed package, select
`limits.storage = SessionTransferStorage::SharedSlots` to pin the immutable
slot frame. The Host envelope encodes the checked inventory, tensor carries,
effects, output cursors and generation accounting. No slot payload is
serialized. `workflow.max_bytes` bounds the sum of `retained_bytes()`
(encoded) and `pinned_slot_bytes()` (logical slot payload). The latter can
count the same shared pages across points. Physical capacity stays charged
under the original grants until the last reference drops. Allow headroom
for divergence and release obsolete points.

A standalone worker owns a private domain. Workers built by the same
`ManagedWorkerFactory` share one. `SharedSlots` requires the original
domain. It refuses parking and cannot follow a reload.

Select `SessionTransferStorage::MigratableSlots` to also authorize
lossless copies into new owners within the same process and funding
domain. Both pinned modes reuse the immutable frame among siblings.
Neither mode serializes slot payloads at capture.

```text
                       same domain → share immutable slots
committed frame + envelope
                       new domain  → verify identity and checksum
                                   → check each slot against its owner
                                   → reuse shared versions, stage exact imports
                                   → publish under the current lease
```

A migratable point can park or recover after the last worker fails and
exits. A new factory can reuse a version when the host explicitly binds
the same compatible owner. Other slots need exact imports, even when
the receiving pool has the same settings. `pinned_slot_bytes()` counts
all logical slot bytes. The original allocations stay charged while
pinned. Release obsolete points promptly. Use Host or Disk to release
the original pages while parked. Neither pin survives process exit.

With an Engine transfer, [estimate each candidate](../genai/WORKFLOW_CHECKPOINTS.md#estimate-storage-before-restoring)
using `point.estimate_slot_restore(&peer)?` before creating a destination.
This checks the owner and funding rules for pins. It reserves no capacity.

Set `limits.workflow.max_restore_slot_host_bytes` at capture to cap new
slot storage plus peak transfer scratch. Siblings and reloads reusing
every owner need zero additional slot bytes. A mixed restore counts only
new allocations and scratch. A denied resume preserves the parked point
and publishes no session. The original limits travel with the point.
See [a worked two-slot example](../genai/WORKFLOW_CHECKPOINTS.md#reuse-kv-across-a-worker-reload)
and [sizing examples](../genai/WORKFLOW_CHECKPOINTS.md#limit-host-memory-for-restoring-slots).

For a durable application-owned file, [save the reply and exact session
together](#save-a-reply-and-its-exact-session-together). A driver recovery
point is private to the running process.

For a managed workflow that can move to a new factory, allow up to
64 MiB for the new slots and transfer scratch in this example.

```rust,ignore
use nxrt_serving::driver::{SessionTransferLimits, SessionTransferStorage};

let mut limits = SessionTransferLimits {
    storage: SessionTransferStorage::MigratableSlots,
    ..Default::default()
};
limits.workflow.max_restore_slot_host_bytes = Some(64 * 1024 * 1024);
let point = driver.checkpoint_session(registry.clone(), id.clone(), limits).await?;
let retained = (point.storage(), point.retained_bytes(), point.pinned_slot_bytes());
// Move an idle session off a busy worker using the existing checkpoint.
let moved = driver.migrate_checkpoint(&point, peer).await?;
// If that peer fails and exits before the next commit, reuse the same point.
let restored = driver.recover_session(&point, survivor).await?;
```

The driver checks the current registry binding, model instance and exclusive
lease. The peer restores privately, then switches placement and attaches
the restored session’s revision to the same point before replying. If that
peer fails before another commit, reuse the point on another healthy worker.
Clones share one payload and follow recovery even if the caller disconnects.
The last handle releases the backing and its capacity, even after owner
failure. Drop stale handles promptly to free space for the next cut.
Other checkpoints, including independent exports of the same turn, stay
bound to the previous owner.

#### Use the published session version

Suppose worker B accepts a conversation from worker A. While A closes
its copy, another request edits the conversation on B. A lookup by name
now sees the edit. Using that version for an earlier tool result would
silently apply the result to a different turn.

```text
worker A    export v1 ───────────────────── close ── return receipt for v2
worker B              restore → publish v2 → edit v3
caller                                                write at v2 → conflict
```

Driver forks (including pins), moves, resumes and recovery return a
`SessionPublication`. Use `.placement()` to inspect the destination and
`.version()` to guard work based on the published state. The receipt
holds no lease or history. For a fork, pair the returned version with the
**child** name. For a move or resume, keep the original name.

For a Native decoder, enable checkpoint support **before loading**
with `config.engine_config.native_state_files = nxrt_serving::NativeStateFilePolicy::Required;`.
Use `.config(config).parallel(2)` on the single-model runtime builder.
Supply the other worker, the committed version that
triggered the move and a request with just the new token IDs for Native
append. Set `request.options.max_new_tokens` within the server limit.

```rust
use anyhow::Context;
use nxrt_serving::{
    GenerateRequest, Runtime, SessionVersion, conversation::NamedVersion,
    driver::SessionMigrationError, worker::WorkerId,
};

async fn move_and_append(
    runtime: &Runtime, id: &str, base: SessionVersion, peer: WorkerId,
    request: GenerateRequest,
) -> anyhow::Result<SessionVersion> {
    let model = runtime.registry.resolve("")?.context("model must be loaded")?;
    let driver = &model.engine;
    let point = driver.checkpoint_session_at_version(
        runtime.sessions.clone(), id.to_owned(), base, Default::default(),
    ).await?;
    let published = match driver.migrate_checkpoint(&point, peer).await {
        Ok(receipt) => receipt,
        Err(SessionMigrationError::RetirementFailed { destination, error, .. }) => {
            eprintln!("move committed, inspect the old worker: {error:#}");
            *destination
        }
        Err(error) => return Err(error.into()),
    };
    let next = NamedVersion::new(id, published.version());
    let (_reply, receipt) = runtime.generate_at_version(next, request).await?;
    receipt.committed_version().context("reconcile the conversation")
}
```

The example returns only the new version. In an application, deliver the
reply too. Refresh the checkpoint after a commit if you need recovery.
On a conflict, decide whether the old work still applies before resubmitting.
`Refused` leaves placement unchanged. `RetirementFailed` means the move
committed, so never repeat it to fix cleanup. For `Uncertain` or a lost
reply, inspect `runtime.sessions.inspect_placement(id)?` and reconcile
the current turn before continuing. See the
[handoff tests](../validation/state-kv/fair-prefill.md#session-publication).

#### Estimate restore costs on serving workers

Use `EngineDriver::estimate_checkpoint_restore` for a managed workflow
when you hold a `SessionRecoveryPoint`. It works with Host and Disk
points as well as both pin modes. The target worker reads the inventory
and asks its own stores what they would allocate. You can compare
workers before reserving a session or giving up a live placement.

For example, this Rust helper selects a worker for a **parked** point.
Supply healthy candidates in preference order. It minimizes additional
Host storage plus peak scratch and keeps the first candidate on ties.

```rust
use nxrt_serving::{
    driver::{EngineDriver, SessionRecoveryPoint},
    worker::WorkerId,
};

pub async fn choose_resume_worker(
    driver: &EngineDriver,
    point: &SessionRecoveryPoint,
    candidates: &[WorkerId],
) -> anyhow::Result<Option<WorkerId>> {
    anyhow::ensure!(point.is_parked()?, "expected a parked checkpoint");
    let mut best: Option<(u128, WorkerId)> = None;
    for &target in candidates {
        let cost = driver.estimate_checkpoint_restore(point, target).await?;
        let peak = cost.host.peak_bytes();
        if cost.fits_limit() && best.is_none_or(|(bytes, _)| peak < bytes) {
            best = Some((peak, target));
        }
    }
    Ok(best.map(|(_, target)| target))
}
```

Pass the selected ID to `driver.resume_checkpoint(&point, target).await?`.
`None` leaves the point parked. This example stops on a query error so the
host can inspect worker health, ownership and package compatibility.
A real scheduler can also consider queue delay and current Host headroom.
`fits_limit()` checks only the slot cap captured with the point.

For a live migration, query a peer and use `migrate_checkpoint`.
After a failed worker exits, query a survivor and use `recover_session`.
A different model instance must also match the model key, memory
authority and workflow identity. A live source must park first to cross
an instance boundary. A normal shutdown never proves worker failure.

- Query one candidate at a time. The destination takes a short exclusive
  lease during inspection. A concurrent turn or another query can make
  the point busy. Capture a new point if the live revision has advanced.
- Queuing holds no lease or destination capacity. Cancelling a queued
  query releases the caller's interest without extending the lifetime of
  the checkpoint. An inspection already running can finish.
- The [per-group figures](../genai/WORKFLOW_CHECKPOINTS.md#estimate-storage-before-restoring)
  cover opaque slot storage. The estimate does not validate the payload,
  reserve a name or grant fork rights. Restore checks the complete cut
  and current placement before publishing.

Run the [queue test](../../crates/nxrt-serving/src/driver/tests/admission_tests/version.rs)
and [reload tests](../../crates/nxrt-serving/src/driver/tests/admission_tests/reload.rs)
from the repository root. Expect seven passes with Native execution.

```sh
bazelisk test //:nxrt-serving-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_env=RUST_MIN_STACK=16777216 \
  --test_arg=queued_restore_estimate --test_arg=slots_fork_move_and_survive \
  --test_arg=driver::tests::admission_tests::reload:: \
  --test_output=all --nocache_test_results --test_timeout=120
```

#### Release capacity between calls

When the next input depends on external work, finish the current call and
stop routing requests for that client ID. Keep a current point until
resume. Use Host for an in-memory cut or opt into Disk at capture.

```rust,ignore
driver.park_checkpoint(&point).await?;
// The registry and worker can now serve another conversation.
let published = driver.resume_checkpoint(&point, worker).await?;
let placement = published.placement();
```

Parking transfers the committed cut to the point. It gives up the name,
closes the engine session and releases its worker slot. Only the point
used for parking and its clones can restore that cut. They share one
encoded payload, one grant and one right to resume. A second export
cannot bring the old owner back. No session lease spans the wait.

A fork or parked resume needs one vacant registry slot. The driver
counts competing forks and resumes before enqueueing private work, across
all workers. For example, with one vacancy and four simultaneous resumes,
three can return `NoVacancy` before reading a checkpoint. Queue retries
in the host and retry when a session parks or closes, or an import fails.
Cancelling before dispatch returns the credit. After dispatch the worker
owns it through the publication decision. Moving a live session reuses
its slot.

The credit does not reserve a name or prevent ordinary session creation.
The worker rechecks the name and live capacity under the registry lock
and discards a private destination that lost the race. No registry lock
spans a queue wait or checkpoint I/O.

Resume on a live worker of a compatible model. The original name must be
free. An occupied name, a full registry or a failed import leaves the
point parked. Resume never overwrites or evicts another session.
Reacquire the live version after resume. Branch permission is independent
of this transfer.

Keep the point until the new binding is confirmed. Dropping its last
handle while parked discards the state. The point does not pin a model
against unloading. Route clients through the host while parked. A request
sent directly to the server may claim the vacant name for a new conversation.

If close fails after detachment, `ParkedRetirementFailed` identifies
the retired placement. Check that worker and resume on a healthy one.
On disconnect, `point.is_parked()?` reports whether the cut is detached.
A queued operation can still complete. Check the registry as well and
retry after any outstanding transfer releases its lease.

#### Unload and reload between turns

Automatic model eviction protects pending and live sessions, including
idle ones between turns. If no eligible victim can make room, a load
returns HTTP 503. Park or close sessions and drop any remaining model
handles before retrying. The model count limits published models. During
construction both models can coexist. The byte budget can evict before
construction using source estimates. Neither limit bounds process RSS.

Explicit administrative unload remains a separate operation.
If a different model needs the memory, park all sessions you plan to
keep and close the rest before unloading. Keep the server and its
session registry alive. Drop the loaded model handles to let the old
workers exit. Resume through a newly loaded handle.

```rust,ignore
handle.engine.park_checkpoint(&point).await?;
drop(handle);
models.unload("decoder")?;
// Run another model using the same server budgets.
let reloaded = models.load("decoder").await?;
let published = reloaded.engine.resume_checkpoint(&point, worker).await?;
let placement = published.placement();
```

Both planned resume and recovery after worker failure can cross model
instances. The model key, Host and
Disk ledgers and process memory manager must match. The original encoded
bytes stay charged once throughout the wait. The new worker restores
privately under the Engine's normal file identity, content and capacity
checks. A mismatched model leaves the point unchanged for retry. Use state
files for a different server or process.

Publication uses the original session registry and the **new** model
instance, even if worker numbers and local session IDs repeat. Discard
old placements and version stamps. Resume restores model state. The host
still owns compatibility of any external tool protocol or application data.

#### Recover when the last worker fails

Keep a current checkpoint and the original registry entry. If no worker
survives, reload the same model in the same server. A registered session
keeps its name throughout recovery. Do not close it or open a replacement.

```rust,ignore
// The original owner failed and exited. The server process is still up.
drop(handle);
models.unload("decoder")?;
let replacement = models.load("decoder").await?;
let published = replacement.engine.recover_session(&point, worker).await?;
let placement = published.placement();
```

The point pairs a revision with a passive observation of its owner thread.
A failed exit is reported only after the worker has released its backing.
Losing a handle, orderly shutdown and an owner still unwinding grant no
recovery rights. For planned reload, park before shutdown instead.

Recovery takes the original placement lease, checks the revision, and
restores privately. Publication replaces that exact binding. Even when
worker and local session numbers repeat, only the recovered point and
its clones follow the new instance and observe its next exit. A refused
restore leaves the old entry available for retry. After a lost reply,
inspect the entry before issuing new work.

#### Branch on a peer

A Rust host can also use the point to start an independent child on a
different worker. This is useful when the source has no spare session slot.
The peer reads the existing checkpoint and restores private state. No new
export or intermediate child runs on the source. Budget the restored state
on the destination in addition to the retained checkpoint.

```rust,ignore
let child = driver.fork_checkpoint(&point, peer, "experiment".into()).await?;
```

The source must still be live, idle and at the observed revision. The
driver holds its lease through publication. Both workers must allow
branching for every required participant and dependency. Permission to
move alone is insufficient. A busy or stale parent, damaged checkpoint,
duplicate child ID or full registry leaves the parent in place. An observed
cancellation before publication discards the private child. After a lost
reply, inspect the child ID before retrying.

Local and peer forks check the child ID and registry capacity before
reserving a worker slot. This check holds no space. If another request
claims the name or fills the registry during the fork, publication checks
again under the registry lock and discards the losing child without eviction.

The point continues to protect the parent. The child inherits the Native
prefix partition and gets a fresh revision. It has no cross-worker
promotion rights. Use `fork_session` for a same-worker branch that can
share local state. Checkpoint the child separately to protect it.

Choose the operation by source status and whether a current point exists.

| Source | Operation | Protection after publication |
|---|---|---|
| Live, with a point | `park_checkpoint` releases the session slot. | Retain the point and model handle. |
| Parked | `resume_checkpoint` binds a fresh placement under the original name. | The same point follows the resume. |
| Live, with a point | `fork_checkpoint` restores a new child on a peer. | The point stays with the parent. |
| Live, with a point | `migrate_checkpoint` imports that point under its original limits. | The same point follows the move. |
| Live, without a point | `migrate_session` exports and imports under one lease. | Save a new point on the destination if needed. |
| Failed and exited | `recover_session` on a survivor or compatible reload requires the latest committed point. | The same point follows recovery. |

A live move publishes before closing the old session. A retirement error
identifies the committed destination. Keep using it. Retrying the move
could transfer the session again. A stale or damaged point fails without
exporting a replacement or changing the binding.

Refresh protection after a committed turn, reset or replacement (even at
the same length). Explicit close or eviction invalidates the point.
Aborting before commit preserves it. A
streaming commit invalidates it even if delivering the token later fails.
A refused import leaves the binding and point intact.
After a lost acknowledgement, inspect placement before retrying. Recovery
does not replay a request, reconstruct streamed output or survive process
loss. Use caller-persisted state files for process restart.

A host can partition Native reuse with
`driver.register_session(&registry, id, worker, Some(scope))`. The point carries
that policy separately from the file. A full Native worker refuses a restore
before it can evict a peer. After a move, acquire a new lease and read
`native_session_version` before sending a delta. Even identical worker-local
session IDs cannot carry a version across owners. Fork promotion rights stay
with their original engine. A migration moves one conversation, leaving
other branches on their existing workers.

### Ordinary Native component files

The finite `NXRTWF02` format contains every required committed semantic cell,
all declared effect domains, output stream heads/cursors/lineage/closure and
payloads, and the complete Native component semantic-node inventory. Lexical
node paths distinguish nested graph attributes and sibling bodies that reuse
local node identities; unexecuted branches remain in the inventory. Payloads
retain their actual Host/process allocation authority. Derived execution plans
are rebuilt locally rather than serialized as version or ownership authority.
`NXRTWF01` files are not accepted: start a new session and replay its inputs to
create a file with the current output cursor contract.

Deploy the same package on both workers. You can move the package directory.
Keep the semantic metadata, graphs, weights, context payloads, shared and
component tokenizers, EOS settings, Native CPU precision and **artifact-backed
input tensors** together. At load time the worker binds each such input by
its workflow name and loaded bytes. Its declaration supplies the type and shape.

For example, to supply a fixed context limit, put this entry under
`pipeline.workflow.inputs` in place of the default for `package.max_context`.

```yaml
package.max_context:
  contract: {dtype: int64, shape: [1]}
  role: {kind: opaque}
  source: {kind: artifact, path: context.i64}
  required: true
```

Create the eight-byte input in the package root before loading either worker.

```sh
python3 -c 'import pathlib, struct; pathlib.Path("context.i64").write_bytes(struct.pack("<q", 8192))'
```

If the receiving package contains `4096` instead, restore fails with
`package identity differs` before reading the inventory or payloads. The
destination stays unchanged. A refused migration also leaves the source live.
Load a fresh worker with the original assets and retry from the start of the
file. Replacing the input on disk cannot change an already loaded worker.
See the [runnable identity check](../validation/state-kv/README.md#check-workflow-input-identity).

**Upgrading ordinary workflows** — The package identity now includes the
input count even when it is zero. Earlier ordinary `NXRTWF02` checkpoints
from before this change fail the identity check despite the same file marker.
Replay the original inputs in a fresh session and save a new checkpoint.
Managed slot and Native decoder checkpoints are unaffected by this change.

`WorkflowStateFileLimits` separately bounds total bytes (default 4 GiB), manifest
bytes (16 MiB), inventory entries (1,048,576), and logical tokens (1,048,576).
These are finite format bounds, not replacement memory quotas. The reader admits
manifest construction and aligned payloads against the actual Host/process
scope, checks unique complete inventories and declared tensor contracts, verifies
the checksum and exact EOF, and only then prepares local replacement authority.
A rejected file releases its admissions without publishing any participant.

A successful restore installs the imported component capsule as a dormant local
owner. Replacing the active target invalidates its former physical ownership;
the next turn materializes the imported capsule through the existing component
transaction. A different active conversation remains unchanged. The destination
receives the local checked next version and a fresh incarnation through the
single pre-admitted replacement token; no file epoch can authorize an old plan.
Reset and close release the removed session's imported metadata and payload
admissions. Shared table buckets remain admitted while the worker still owns
their allocation, including empty capacity after reset; replacing that allocation
or dropping the final worker releases its bucket admission.

Both APIs take streams rather than paths. Callers must stage writes, finish any
required synchronization, then atomically publish their file. Failed I/O can
leave partial writer output but does not change the live conversation. Target/proposer
`NXRTNC01` files and workflow `NXRTWF02` files have distinct participant contracts
and are not interchangeable with each other or llama.cpp binary prompt caches.

This profile requires complete ordinary Native CPU participants on a
little-endian host. Adapter services, speculative workflows, execution islands,
device-owned participants and other provider transfers remain unsupported until
their complete portable contracts exist. `Required` refuses unsupported packages
at load; `WhenSupported` leaves file operations unavailable while permitting
ordinary inference. These tests do not establish all models, devices, global
activation admission or whole-process RSS accounting.

Implicit legacy outputs can legitimately emit both events and materialized
values on the same stream. Their event sequence is independent of the
materialized head/cursor/lineage and survives files, fork and abort baselines.
Declared event and revision families retain their own canonical allocators.
Stored payloads are the actual committed publication heads, including append
chunks; the file is not a history of every previously delivered event or chunk.
The same loaded workflow's emit contracts validate chunk geometry. Per-turn SSA
append buffers reset with each turn; worker transaction identifiers remain local
authority and are not imported. The declared effect cursor is preserved; an
external harness remains responsible for external service state and effects.

## In-process Native core forks

`Engine::prepare_session_fork` takes a mutable engine borrow to capture an actual
committed Native boundary. `Engine::fork_session` publishes a new inactive logical
conversation from that plan. Preparation accepts the source's current logical
position, including a selected final token which is not yet KV-materialized;
historical token positions require a complete checkpoint and are rejected.
Neither operation executes saved tokens to approximate kernel state.

### Selecting a child checkpoint

A search can keep several children, advance them independently, and adopt one
committed result. Capture each eligible cut while exploring. For example, a
caller can keep a checkpoint at token 80, explore to token 100, then choose
the earlier cut without trying to truncate recurrent state.

```rust
let base = engine.native_session_version(parent)?;
let plan = engine.prepare_session_fork(parent, engine.session_position(parent)?)?;
let child = engine.fork_session(plan)?;
engine.generate_in_session(child, continuation)?;
let accepted = engine.checkpoint_native_session(child)?;
// The caller can run more trials or close the child while holding this pin.
let head = engine.promote_native_session_checkpoint(base, &accepted)?;
```

This API selects a direct child of the unchanged parent. For nested
choices, [publish the path once](#choose-a-nested-result-on-one-engine)
or promote leaf to child, checkpoint that child, then promote to the root.
Success advances the parent version, invalidating sibling claims
even if the token history is unchanged. The caller owns the losing sessions
and pins and can close or drop them independently. A stale base returns
`SessionVersionConflict` before a decoder write.

Promotion requires a complete Host checkpoint from the original provider.
A dormant parent shares the funded immutable boundary while the active
decoder keeps running its own conversation. An active parent installs the
boundary under the same undo protection as checkpoint restore. The selected
state includes the pending token, KV, semantic kernels and proposer. Derived
ngram tables start cold. Token sampling outside the engine remains the
caller's responsibility.

Committed replacement of the fork prefix (including a pending token), cold
recomputation, changed conditioning, rewind below the cut, reset and external
import revoke the current branch's eligibility. Cancellation before commit
preserves it. A pinned checkpoint retains its own evidence. Restoring an
eligible checkpoint within its original reset epoch restores that evidence.
Rebuilding matching tokens or importing a state file cannot recreate it.

A promotable branch extends the inherited state even if an unrelated
conversation cached a longer matching prefix. Radix, connector and tiered
cache keys cannot prove descent from the parent version. The branch can
still publish a new checkpoint for other readers at commit. An edit that
replaces the inherited prefix can reuse an external hit because committing
the edit also gives up promotion rights.

## Retaining an exact version on one engine

A version lets a caller detect a race. A `SessionCheckpoint` also keeps
the committed data alive. Use it when scoring a candidate may take longer
than the lifetime of its session, or to explore beyond a promising turn.

```rust,ignore
let base = engine.session_version(parent)?;
let original = engine.checkpoint_session_at_version(&base)?;
let plan = engine.prepare_session_fork_at_version(parent, &base)?;
let child = engine.fork_session(plan)?;
// Run the candidate and retain the turn that was scored.
let tip = engine.session_version(child)?;
let winner = engine.checkpoint_session_at_version(&tip)?;
engine.close_session(child)?;
let chosen = winner.promote_at_version(&mut engine, &base)?;
// Optional undo, only if the parent is still at the chosen revision.
let restored = original.restore_at_version(&mut engine, &chosen)?;
```

Clones share one pin. Closing or advancing the candidate leaves the pin
intact. Selection checks the direct fork point and branch permissions.
Rollback requires the same owner and reset epoch. Both check the expected
destination revision and return a fresh one on success. A failed reservation
leaves the destination and pin usable. A hosted decoder rewind before the
fork point breaks the live edge even if the child later regrows. A saved
cut that still contains the inherited prefix can prove descent independently.

To keep exploring the saved result, call `winner.fork(&mut engine)?`.
The new session starts at the scored turn. It can advance independently
even after the original child closes. This operation requires branch
permission and room for another session. Native forks share the funded
Host boundary and inherit the original prefix scope. Device checkpoints
that support only same-owner rollback cannot fork. Workflow forks retain
the complete turn, even for a tensor program with zero logical tokens.

A live fork plan requires its source to remain current through publication.
An explicit pin selects a historical version. Its new child can publish
only into that same, still-current version. Closing the original child
does not make a grandchild eligible to replace the root.

Pins stay on their issuing worker. Use a transfer or file for another worker.
Portable data cannot grant authority to select into a local parent.

## Selecting a live branch on an engine or serving worker

A live branch can belong to an interpreted workflow, a package with private
opaque slots or a Native decoder. Use the same pair of session versions.

```rust,ignore
let base = engine.session_version(parent)?;
let plan = engine.prepare_session_fork_at_version(parent, &base)?;
let child = engine.fork_session(plan)?;
// Run one or more turns on the child, then inspect its result.
let selected = engine.session_version(child)?;
let next = engine.promote_session_at_version(&base, &selected)?;
```

For a workflow, the parent adopts the chosen committed cells, effect and
output cursors, kernel state, opaque frame and generation accounting together.
The engine reserves their storage before publication. Selection emits no
output and runs no graph. The caller handles any external effects. The new
parent version invalidates prior observations even for a tensor-only workflow
whose token count stays at zero.

Each local child names only its direct parent at the fork turn. A nested
choice preserves the receiving parent's own edge. A reset, a file import
or a move to another worker gives the recipient a new incarnation without
an edge. Branch permission suffices for a private slot group. It need not
allow export. A refused selection leaves both committed states unchanged.

### Choose a nested result on one engine

Use this when the application owns several named sessions on the same
`Engine`. For example, an editor may want to adopt one completion while
keeping the draft unchanged for another comparison.

```text
root at R ──fork──► draft at D ──fork──► completion at C ──► more work
    ▲                                       │
    └────── publish C after checking R and D ┘
```

Observe R just before forking the draft and D just before forking the
completion. Keep the stamps, even if scoring takes a long time. The
intermediate slice runs from the first child down to the leaf's parent.
For the diagram it contains only D. The two endpoints are separate.

```rust
use nxrt_engine::{Engine, SessionCheckpoint, SessionVersion};

pub fn choose_live(
    engine: &mut Engine,
    root: &SessionVersion,
    draft: &SessionVersion,
    completion: &SessionVersion,
) -> anyhow::Result<SessionVersion> {
    engine.promote_session_path_at_version(
        root, std::slice::from_ref(draft), completion,
    )
}

pub fn choose_saved(
    engine: &mut Engine,
    root: &SessionVersion,
    draft: &SessionVersion,
    saved: &SessionCheckpoint,
) -> anyhow::Result<SessionVersion> {
    saved.promote_path_at_version(engine, root, std::slice::from_ref(draft))
}
```

- **Live.** Call `choose_live` with the completion version you scored.
  All three sessions must still be current.
- **Saved.** Before doing more work, call
  `let saved = engine.checkpoint_session_at_version(&completion)?;`.
  You can then advance or close the completion and pass `&saved` to
  `choose_saved`. Keep the draft and root open and unchanged.
- **After success.** Use the returned version for the next root operation.
  The draft keeps its original contents. Its old right to replace the
  root has expired. Release unneeded pins and sessions separately.
  Selection neither runs the model nor delivers output.
- **After refusal.** A stale or missing edge cannot be repaired by
  substituting a newer stamp. Keep working on the other branches or fork
  from a fresh root. For a temporary staging denial, release memory and
  retry the same pin while the original path is still current.

Every direct edge is checked before publication. Native decode requires
a complete Host cut that extends every ancestor's token prefix and
preserves its conditioning and materialized position. A workflow stages
the chosen state once, including private slots. Intermediates need no
new snapshots. To update the draft too, use separate direct promotions,
each with its own commit. For a serving worker, use
[the leased path API](#select-a-nested-result-under-serving-leases).

From the repository root, run the CPU examples without downloading a model.

```sh
bazelisk test //:nxrt-engine-test //:nxrt-engine-test-state_kv_pages \
  //:nxrt-engine-test-workflow_session_continuation \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=session_path_ --test_arg=native_promotion_ \
  --test_arg=workflow_selection_ --test_arg=versioned_pin_ \
  --test_arg=managed_session_selection --test_output=all --nocache_test_results
```

Expect 8 engine, 3 slot and 4 workflow checks. The tests compare the
next tokens with an uninterrupted run, exercise a closed leaf and check
rollback after a failed KV write and retry after a Host staging refusal.

### Serving

For a live decision, keep both observations. The parent version identifies
the fork point. The child version identifies the exact result the caller
accepted. Supplying just the child ID could publish more work than the
caller reviewed. A queued decision can race another turn on either side.

```rust,ignore
// Capture base before forking. Use the receipt for the chosen child turn.
let selected = receipt.committed_version().context("reconcile the child")?;
let parent_lease = sessions.acquire(parent_binding, parent_id)?;
let child_lease = sessions.acquire(child_binding, child_id)?;
let next = driver.promote_session_at_version(
    parent_lease, base, child_lease, selected,
).await?;
```

Both leases must belong to the same registry, worker and model instance. Hold them
only for selection. The owner checks both versions and direct ancestry
before capture. For Native decode, a dormant child shares its retained
Host boundary. An active child can reuse a matching pinned boundary or
must fund a new capture. Missing state or insufficient headroom fails without replay.
The parent advances once, the child stays runnable and the worker releases
both leases before replying. Use the returned version as the child stamp
for the next edge only if you want separate commits.

Dropping the future while queued prevents admission. After admission a
lost reply can follow a successful commit. Inspect the parent under a new
lease before deciding how to recover. A repeat with the old base cannot
commit twice. Never substitute the latest child version for the selected
result.

### Select a nested result under serving leases

Use this Rust API for named sessions owned by one `EngineDriver`. Capture
versions at the same points as in the [single-engine example](#choose-a-nested-result-on-one-engine).
Release turn leases while scoring. When you have chosen a result, acquire
fresh leases for the original versions and submit one command.

```text
live       root lease ── draft lease ── completion lease
saved      root lease ── draft lease ── local pin
               ▲              │
               └─ only root changes, draft stays available
```

In this example the registry names are `root`, `draft` and `completion`.
The application supplies the versions it observed before each fork.
For deeper paths add each intermediate pair to the vector in fork order.

```rust
use anyhow::Context;
use nxrt_engine::SessionVersion;
use nxrt_serving::{
    driver::{EngineDriver, LocalSessionPin},
    lease::SessionLeaseGuard,
    session::SessionRegistry,
};

fn lease(sessions: &SessionRegistry, id: &str) -> anyhow::Result<SessionLeaseGuard> {
    let binding = sessions.get(id)?.with_context(|| format!("session {id} closed"))?;
    Ok(sessions.acquire(binding, id)?)
}

pub async fn select_live(
    driver: &EngineDriver,
    sessions: &SessionRegistry,
    root: SessionVersion,
    draft: SessionVersion,
    completion: SessionVersion,
) -> anyhow::Result<SessionVersion> {
    driver.promote_session_path_at_version(
        lease(sessions, "root")?, root,
        vec![(lease(sessions, "draft")?, draft)],
        lease(sessions, "completion")?, completion,
    ).await
}

pub async fn select_saved(
    driver: &EngineDriver,
    sessions: &SessionRegistry,
    root: SessionVersion,
    draft: SessionVersion,
    saved: &LocalSessionPin,
) -> anyhow::Result<SessionVersion> {
    saved.promote_path_at_version(
        driver, lease(sessions, "root")?, root,
        vec![(lease(sessions, "draft")?, draft)],
    ).await
}
```

Use [a local pin](#scoring-a-branch-after-closing-it) if the completion
will keep running or close. The pin stays on its original worker. Its
saved turn can win even if another session now uses the old name. All
live leases must come from that same registry, model instance and worker.
A busy session or changed placement can prevent lease acquisition. Let
the other guards drop before retrying.

The worker holds the entire path until it finishes the command. If you
cancel while queued, leases can still be busy until the worker discards
the command. Once admitted, a commit can succeed even if the reply is
lost. Reacquire the root, read `driver.session_version(&root_lease).await?`
and reconcile with the original version before delivering any effects.
A changed version alone does not identify which request won. Never retry
the old result against a substituted version.

Run from the repository root. Expect six passes, including both worker
types, cancellation before admission, lost replies after commit, and
rejection of stale revisions and leases from another worker or registry.

```sh
bazelisk test //:nxrt-serving-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=leased_session_path_ --test_arg=driver_selects_exact_live \
  --test_arg=native_promotion_refuses_distinct --test_arg=local_pin_selects_closed \
  --test_arg=local_pin_disconnect --test_output=all --nocache_test_results
```

### Scoring a branch after closing it

Retain the turn you scored when a candidate may advance or close before
selection. The data stays on its owner thread. The handle is cloneable and
holds no lease, worker or live name. A package can allow this operation
while refusing portable export of its private slots.

```rust,ignore
let parent = sessions.acquire(parent_binding.clone(), parent_id)?;
let undo = driver.pin_session_at_version(parent, base.clone()).await?;
let child = sessions.acquire(child_binding, child_id)?;
let pin = driver.pin_session_at_version(child, selected).await?;
driver.close_session(sessions.take_for_close(child_id)?).await?;

let parent = sessions.acquire(parent_binding.clone(), parent_id)?;
let chosen = pin.promote_at_version(driver, parent, base).await?;
// Optional rollback guarded by the version returned by selection.
let parent = sessions.acquire(parent_binding, parent_id)?;
let restored = undo.restore_at_version(driver, parent, chosen).await?;
```

To run a new candidate from that same pin, call
`pin.fork(driver, sessions.clone(), new_id).await?`. The worker holds
the pin through publication. The registry must have a vacant slot and
an unused name. No source lookup, live lease or portable export is needed.
After a lost reply check the requested name before retrying.

For restore and promotion the destination lease must come from the same
registry, loaded model and worker. Engine checks the exact destination version and fork or reset
identity. Cancellation before admission skips publication. After admission
inspect the destination if the reply is lost.

The registry allows up to `max_sessions` separate pins in addition to its
live names. Clones use one slot. The worker releases the cut and its slot
after the last handle drops, including handles inside queued operations.
Release wakes an idle owner even when its ordinary command queue is full.
Shutdown or failure invalidates all local pins. To survive a worker loss,
capture a portable `SessionRecoveryPoint` while the source is live.

### Measure storage held by local pins

Use this before deciding whether to keep a scored branch. For a managed
workflow with opaque slots, compare the live client IDs with the same
set plus the selected pins. Use the registry that issued the pins and
the driver for the original model instance. The worker reads the slot
backing in place. Only the counts come back.

```rust
use nxrt_serving::{
    driver::{EngineDriver, LocalSessionPin, SlotScope},
    session::SessionRegistry,
};

pub async fn extra_history_bytes(
    driver: &EngineDriver,
    sessions: &SessionRegistry,
    live: &[&str],
    saved: &[LocalSessionPin],
) -> anyhow::Result<u64> {
    let usage = driver.workflow_slot_retention(
        sessions, live, saved, SlotScope::Group("history".into()),
    ).await?;
    println!("live {} B, with pins {} B",
             usage.live.unique_bytes, usage.combined.unique_bytes);
    Ok(usage.additional_bytes())
}
```

Pass `&[parent_id]` and `std::slice::from_ref(&pin)` after capturing the
child above. Omit closed names. With no live names, the result counts
all backing selected by the pins. With no pins, read `usage.live` for the
current footprint. Replace `history` with your declared group name,
choose `SlotScope::Slot("left".into())` for one slot or `SlotScope::All`
for the union. Group and slot names are separate. Engine calls borrow
scope names as `SlotScope<&str>`. The queued driver takes `SlotScope<String>`.

- Supply each name and capture once. A cloned handle is still the same
  capture. Two distinct captures can share every page.
- Query one worker at a time. Shared backing across workers can appear
  in both results. The [accounting limits](../genai/WORKFLOW_CHECKPOINTS.md#how-much-storage-do-checkpoints-add)
  apply even after a session closes. Portable recovery points have a
  separate [restore estimate](#estimate-restore-costs-on-serving-workers).
- Release turn leases before calling. The worker measures the current
  committed turns when it handles the request. A busy or moved session
  rejects the whole query. Refresh placement and retry after the turn.
  Cancelling while queued releases the request without holding a lease
  or keeping the pin alive.

Run the [two CPU tests](../../crates/nxrt-serving/src/driver/tests/admission_tests/version.rs)
without downloading a model.

```sh
bazelisk test //:nxrt-serving-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=local_pin_storage --test_output=all --nocache_test_results
```

Expect two passes. The fixture has 80 logical bytes in one live slot.
Pinning that same turn brings the logical total to 160 bytes with **zero
additional backing**. After closing the live name, the pin alone keeps
the original backing. The second test blocks the worker to exercise
cancellation, lease conflicts and closure during queueing.

### Retention and publication

A fork or checkpoint of the active decoder can fund one immutable Host
snapshot for all readers of that exact version. Sibling forks, checkpoint
pins, file export and the outgoing owner on a switch can reuse it. The
engine keeps one weak reference. Reuse checks engine, session, generation,
commit version, decoder identity, cursor, conditioning and proposer. A
commit with identical tokens still changes the version. Fork permissions
and ancestry checks apply independently to each request.

The first reader can share the active decoder's completed Host tensor map.
Its immutable owner keeps the map and tensors alive. A later writer needs
exclusive ownership for in-place changes. CPU bindings, mutable kernels
and proposer state still use their own snapshot protocols. A dense append
may produce a new full tensor. Only a paged implementation promises
page-granular copying.

A file write can borrow the live tensors for the duration of the call.
A retained checkpoint or parked owner can outlive that version. Keep a
Host reservation for each retained payload unless the allocator proves
it already charges the same Host authority and process manager. Sharing
storage and releasing a budget reservation are separate decisions.

When restoring A while B is active, keep a private undo for B until the
decoder and proposer both succeed. If B already has a matching pin, park
B on it and release the undo. Otherwise retain the undo as B's snapshot.
A successful Host restore or promotion into an active parent lets the new
version reuse the installed bytes. The version and branch ancestry still
belong to the destination. A failed install publishes no new reference.

The last reader releases the grant even if the decoder remains active.
An owned `capture_native_session` still takes an independent copy. File
metadata, target initialization and rollback can require separate grants.

Host-state decoders retain complete dormant boundaries during owner switches.
A new request can restore dormant KV only when its resolved conditioning
matches. Disabling an adapter selects the base model. Supply the full prompt
to recompute it under the new conditions. The decoder restores semantic node
progression and skips loading incompatible KV. An explicit checkpoint restore
outside a request can still install the saved boundary before inputs are bound.

Ordinary graphs without declared semantic node participants may discard that
advisory cache on an explicit Host-tier capacity refusal and keep their existing
ordinary replay path. Required semantic-owner capture is admitted before a cold
turn receives reset-on-abort authority. Refusing that capture leaves the old live
boundary intact; buffered and committed-stream requests emit no token, release
temporary Host ledger grants and can retry after headroom returns. This is ledger
admission behavior, not a claim about whole-process physical memory.
A new inactive fork then refuses the missing capsule; it
never replays tokens to manufacture a fork. An already prepared plan retains its
actual funded boundary independently. Other capture/codec failures propagate. A boundary contains the tensor/CPU KV rows,
recurrent or compressed carries, immutable hidden owner, typed semantic node
payloads and request-conditioning identity. Its physical decoder/provider origin
must match at publication and restore. Restoring copies into the live mutable
decoder. Multiple dormant children can share one immutable funded boundary: its
original lease and separately governed payload owners remain alive until the
last owner drops. Sharing does not duplicate the charge or alias mutable RNG/KV.

Each logical Native generation has an independent checked semantic commit
version. Actual physical commits advance it even for equal-length/no-emission
turns and before callback delivery. Reset advances the generation. Restore advances the revision.
Publication rejects changed, closed, poisoned or foreign sources and changed
provider ownership. Read-only captures and LRU touches do not advance that
semantic version. A full conversation limit refuses publication before a child
exists; forking never evicts its source or another existing conversation.

This participant covers the Native core, derived ngram caches (cold on the
child), and each loaded Native proposer's complete private boundary. Local
capture, restore, fork and owner switching retain the actual head state and its
original Host/process funding. By default, proposal-local MTP resets both its
private KV and its complete kernel state to the declared initial boundary on
every proposal outcome. Metadata can explicitly declare
`kernel_state_lifetime: session_retained` to preserve the successful kernel
attempt stream across that logical session; private KV still follows its own
`state` contract. Omission preserves accepted-prefix semantics when that state
is declared. Accepted-prefix alignment requires an explicit participant and is
not implemented by guessing one.

An explicit request mode `none` keeps the target's real warm prefix and executes
no head work. Reenabling a proposer preserves its own closed boundary; fork
copies that actual boundary even while it is behind the target. Only an
explicit `cold_start` forces full-prompt target recomputation.

Default Native target verification executes only successive actually selected
inputs. A selected final token remains pending, including at stop/output limits.
A package can declare `model.target_verification: prefix_equivalent` to admit
batched verification; absence of semantic node state alone is no such proof.
Unprojectable participants retain the sequential path. Provisional token events
remain funded and private until the verifier checkpoint succeeds.

Native CPU Draft and Eagle models participate in local capture, restore,
fork, cancellation and complete portable files. The complete frame uses one
manifest, payload checksum and EOF check for the target and every loaded
participant. Restored payloads bind to the actual destination provider; they do
not reconstruct KV or kernel state by replaying saved tokens. Other device or
auxiliary profiles require their own admitted complete codec. Whole-worker
memory accounting has the separate boundaries described above.


The HTTP `POST /v1/sessions/{source}/fork` route publishes a child without LRU
eviction. The worker retains the actual source lease while a typed publication
acknowledgement is pending. Committing it follows registry publication; dropping
it makes the worker close the unpublished child before releasing the source,
without depending on an async cleanup future that could be cancelled.
A full Engine or server session bound returns 429 and keeps existing
conversations. Registry refusal closes the unpublished worker child and refunds
its reservation, so closing an unused session permits a later retry.

### Unannotated ONNX control flow

Portable workflow support does not require extra intermediate ONNX `value_info` declarations. For example, explicit `Squeeze` axes can infer `Bool [batch]` to scalar `Bool []` even when `batch` is symbolic. The actual squeezed extent must still be one at execution: a zero retained dimension does not waive this requirement. Both ordinary execution and cross-worker file continuation are checked with the original unannotated seeded If fixture; deterministic If and Loop fixtures also have independent official ONNX checking, shape inference and reference values.

An unresolved element type now names the actual value and `Undefined` dtype and explains the type-inference remedy. It is distinct from an unrepresentable tensor size or storage geometry.

### MTP original physical-owner publication

A Native MTP Model prepares its funded original physical owner before the
Model is published. The head receives the target's actual Host/process scope
before that preparation. It creates only the declared initial kernel capsule,
empty private KV and cold fixed-cell backing; it does not forward the head or
execute a target conditioning seed. Import preflight, validation and restore
borrow this existing participant and cannot lazily allocate a replacement.

Consequently the loaded Model's actual budget includes this initial owner.
Proposal and import pressure tests must establish that real loaded baseline
before applying pressure, then preserve the original owner and exact ledger on
failure. This publication rule applies to Local and capability-validated
literal-initialized AcceptedPrefix profiles; both include the actual cold owner
in their load-time budget without executing a head step.

### MTP conditioning-state initialization

`target_hidden` seeds the first head input of each proposal when MTP retains
only its KV cells. KV retention alone does not retain conditioning across
proposal boundaries.

A recurrent binding that owns `target_hidden_input` must declare its one
conditioning owner and the cold/reset initialization event explicitly. This new
`conditioning` field requires `schema_version: v2` on the containing metadata
document; KV-only documents that omit it retain their original schema floor:

```yaml
state:
  kind: accepted_prefix
  recurrent:
    - state: mtp.conditioning
      input: hidden_states
      output: state.next
  conditioning:
    state: mtp.conditioning
    initialization: target_hidden_on_cold_or_reset
```

The workflow cell's literal initializer creates the declared cold/reset backing.
On the first actual head input after that event, its single conditioning owner
adopts the real target seed for that input position, even when the literal has a
different value. Subsequent aligned inputs consume that cell's actual output.
The runtime does not feed it a second time as an extra fixed-cell input. Reset
returns the owner to cold, so the next input again adopts its matching target
seed. Snapshots and accepted replay must preserve both the payload and this
phase. Catch-up obtains historical target seeds by actual target replay from a
retained anchor; the current final hidden row is not a seed for older positions.

The Native CPU constructor admits literal-initialized AcceptedPrefix only after checking
its actual target undo/replay capability, every loaded head input/cache binding,
and successful construction of the funded complete physical participant. The
result is bound to that target's physical origin, loaded identity and exact
Host/process scope; execution and portable preflight consume the same proof.
The complete participant owns private KV, fixed cells, conditioning/carry,
semantic kernels, accepted-input provenance and the complete target replay
anchor. Omitted lifetime metadata keeps its declared accepted-prefix meaning;
request mode `none` defers head work and reenabling catches up with actual
historical target seeds. Result errors and caught panics attempt both independent
undo participants; failed restoration poisons that generation instead of reusing
partial state. Portable import stages every participant through checksum, EOF
and installation before publication. Reference/standalone count-rewind execution
remains rejected. Native CPU additionally admits fixed single-row indexed-scatter
participants with literal cold seeds. Their actual declared buffer, destination
state and logical-length state are captured/restored together; the graph performs
the indexed update. Fixed capacity is not a token count, and the runtime never
substitutes its forward counter for a destination or valid length. Explicit state
ports take precedence over legacy append-cache name inference. Portable reads
validate the actual integer control payloads before installation. An exhausted
next destination equal to capacity is representable, but another forward refuses
until a complete legal state is restored/reset.

The initial indexed profile requires invariant fixed-width buffer/control geometry,
actual state-service cursor/length port bindings, and an immutable literal scalar
capacity. This first indexed profile derives its mask inside the graph from
those real length controls; an automatically generated legacy append-style
`attention_mask` is refused rather than built from the forward counter.
Multirow/dynamic indexed products and nonliteral Request/Application/
Artifact seeds still need their complete owned participants and real source
resolver. They remain explicit capability refusals, not zero-filled defaults.
Computed Native and public lifecycle test definitions describe this profile;
only revision-bound execution receipts establish acceptance.

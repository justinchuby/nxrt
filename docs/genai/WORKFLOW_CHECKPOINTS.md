# Save a workflow session and resume it on another KV store

Use a **workflow checkpoint** to stop a Native CPU generation engine after
a committed turn and continue later without replaying that turn. Keep two
files. The `.nxrtpackage` supplies the model. The checkpoint supplies one
session's committed state. You can change KV storage when you reopen the
same package. NXRT streams the rows automatically. If your workflow
also carries recurrent state, a random number generator or an append
history in a TensorBundle, the same call saves those fields too. No
additional flag or file is needed.

For an application managing its own state, jump to the bare graph
examples for [KV](#stream-a-single-kv-value-from-a-bare-graph) or
[TensorBundle](#stream-a-tensorbundle-from-a-bare-graph).

```text
Engine A (paged)                      Engine B (contiguous)
  create_session
  generate_in_session
  write_workflow_session_state
       └────── turn.state ───────────►  estimate_workflow_slot_restore
                                        rewind file, create_session
                                        restore_workflow_session_state
                                        generate_in_session
```

## Try it without a model download

From the repository root with the [Bazel toolchain](../../bazel/README.md)
installed, run the [Rust example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/checkpoint_example.rs).

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=invoke::slots::workflow::package::checkpoint_example:: \
  --test_arg=--test-threads=1 \
  --test_arg=--nocapture --test_output=all --nocache_test_results
```

Both tests use the [optional 64 MiB restore budget](#limit-host-memory-for-restoring-slots).
The walkthrough below starts with the defaults and shows where to apply it.
The first test builds a tiny package in a temporary directory. It runs one
turn with paged KV, saves the state, drops the engine and restores into a
new engine with contiguous KV. It also runs both turns uninterrupted with
dense KV. Look for these lines and **two passing tests**.

```text
first [4, 5], saved 2 logical tokens
destination slot peak 512 bytes
restored 2 logical tokens, next [0, 0, 0]
uninterrupted next [0, 0, 0]
```

Both turns deliberately use the same input. Starting over would give
`[4, 5]` again. The restored run instead matches the second turn of the
uninterrupted run. The numbers are token IDs specific to this fixture.
The second test transfers one KV value between two bare graph sessions.
Both tests clean up their temporary files on exit.

## 1. Allow the package to export state

Before packing, add `recovery` and `checkpoint` to **each** opaque slot
group in the workflow. Keep the group's actual slot and graph port names.
Here is the group from the [example model](../../crates/nxrt-engine/src/test_support/workflow_package.rs)
with checkpointing enabled.

```yaml
pipeline:
  workflow:
    slot_groups:
      history:
        recovery: {branch_access: allowed}
        checkpoint: {adapter: pkg.nxrt.state.slots, version: "1"}
        binding:
          slots:
            left:
              value_type: {domain: pkg.nxrt.state, name: KVCache}
              initializer: empty
              bindings:
                prefill: {input: a, successor: a_out}
                decode: {input: a, successor: a_out}
```

Here `history` is the group, `left` is the shared slot and `a` and
`a_out` are graph ports. Prefill and decode advance the same history.
Keep tensor carries workflow-owned. Only enable branching and export for
state your deployment permits the caller to retain.

## 2. Open the package

These functions use `nxrt-engine`, `anyhow` and `tempfile`. They come from
the runnable example. Combine the Rust blocks in steps 2–4 in one file.
Reopen the same package and entrypoint on both engines. The package
can move to a different path. Here `None` selects the default entrypoint.

```rust
use anyhow::{Context, Result};
use nxrt_engine::{
    Engine, EngineConfig, GenerateOptions, GeneratePrompt, GenerateRequest, NativeStateFilePolicy,
    WorkflowStateFileLimits, managed::ManagedKvStorage,
};
use std::{fs::File, io::Seek, path::Path};

fn open(package: &Path, storage: ManagedKvStorage) -> Result<Engine> {
    let config = EngineConfig {
        native_state_files: NativeStateFilePolicy::Required,
        managed_kv: storage,
        page_size: 2,
        ..Default::default()
    };
    Engine::from_workflow_package(package, None, &config, 32.try_into()?, None)
}
```

`Required` catches incompatible packages at load. The default is
`Disabled`. `WhenSupported` lets unsupported packages load without file
support. The example uses a capacity of **32 KV rows** and **2 rows per
page** to exercise several pages quickly. Size both for your workload.
The target needs room for the saved history and future appends. The
page size can differ between engines. Paged and contiguous Host stores
require a single batch lane and exact FP32 rows. See
[storage choices and overrides](MODEL_PACKAGE.md#binding-a-managed-engine-in-rust).

## 3. Save after a successful turn

Use a checkpoint path in a private writable directory, for example
`./sessions/turn.state`. Create the directory first. Stage beside the
destination so a failed write leaves the last good file in place.

```rust
fn save_turn(
    package: &Path,
    path: &Path,
    limits: WorkflowStateFileLimits,
    turn: GenerateRequest,
) -> Result<()> {
    let mut engine = open(package, ManagedKvStorage::Paged)?;
    let id = engine.create_session()?;
    let first = engine.generate_in_session(id, turn)?;

    // A failed write must leave the previous file available.
    let dir = path
        .parent()
        .context("choose a checkpoint path in a writable directory")?;
    let mut staged = tempfile::NamedTempFile::new_in(dir)?;
    let saved = engine.write_workflow_session_state(id, &mut staged, limits)?;
    staged.as_file().sync_all()?;
    staged.persist(path)?;
    println!(
        "first {:?}, saved {} logical tokens",
        first.token_ids.as_slice(),
        saved.logical_tokens
    );
    Ok(())
}
```

For a running service, use the engine and session ID you already own.
Coordinate writers to the same path. The host owns directory durability
and access control. Keep the files private and authenticate their source.
The checksum detects accidental corruption.

## 4. Restore before sending the next input

Check the [destination slot cost](#estimate-storage-before-restoring)
before creating the session. Rewind the file, restore it and supply the
next request. Replaying the previous turn would append it again.

```rust
fn resume_turn(
    package: &Path,
    path: &Path,
    limits: WorkflowStateFileLimits,
    turn: GenerateRequest,
) -> Result<Vec<u32>> {
    let mut engine = open(package, ManagedKvStorage::Contiguous)?;
    let mut file = File::open(path)?;
    let cost = engine.estimate_workflow_slot_restore(&mut file, limits)?;
    println!("destination slot peak {} bytes", cost.host.peak_bytes());
    anyhow::ensure!(
        cost.fits_limit(),
        "choose a smaller store or increase the slot restore budget"
    );
    file.rewind()?;
    let id = engine.create_session()?;
    let restored = engine.restore_workflow_session_state(id, &mut file, limits)?;
    let second = engine.generate_in_session(id, turn)?;
    println!(
        "restored {} logical tokens, next {:?}",
        restored.logical_tokens,
        second.token_ids.as_slice()
    );
    Ok(second.token_ids.as_slice().to_vec())
}
```

To run both functions, supply requests that match your workflow. The
tiny package accepts three token IDs per call. It repeats the same request
to make the effect of restoring history visible.

```rust
fn request() -> GenerateRequest {
    GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![1, 2, 3]),
        options: GenerateOptions {
            temperature: 0.0,
            max_new_tokens: 3,
            ..Default::default()
        },
    }
}

fn main() -> Result<()> {
    let package = Path::new("./model.nxrtpackage");
    let path = Path::new("./sessions/turn.state");
    let limits = WorkflowStateFileLimits::default();
    save_turn(package, path, limits, request())?;
    resume_turn(package, path, limits, request())?;
    Ok(())
}
```

The example drops the second engine after one more turn. Keep that engine
and its new session ID to continue. Restoring into an existing session
replaces the whole committed state on success and invalidates old version
handles. A failed restore leaves that session unchanged.

**Logical tokens and KV rows can differ.** This workflow emits two tokens
on its first turn. Its three prompt rows plus two feedback rows occupy
five KV rows. Use `logical_tokens` for session accounting. Size KV capacity
from the graph's history requirements.

## Estimate storage before restoring

A checkpoint with 80 bytes of KV can need 512 bytes on a worker that
reserves a full bank. To choose a worker, ask each candidate how it
would store the same checkpoint. You can do this before creating a
destination session, even if the original worker has exited.

| What you hold | Method | What to do before restoring |
| --- | --- | --- |
| Managed generation file | `engine.estimate_workflow_slot_restore(&mut file, limits)?` | Rewind or reopen the file |
| Explicit tensor workflow file | `program.estimate_checkpoint_restore(digest, &mut file, limits)?` | Rewind and reuse the same trusted deployment digest |
| `SessionTransfer` on Host, Disk or pinned slots | `point.estimate_slot_restore(&peer)?` | The point handles its own reader |
| Serving `SessionRecoveryPoint` | `driver.estimate_checkpoint_restore(&point, worker).await?` | [Choose a worker](../state/NATIVE_SESSION_STATE.md#estimate-restore-costs-on-serving-workers) and recheck placement on restore |

The file methods read the header and bounded manifest. They check the
deployment identity and slot contracts without reading tensor data,
allocating KV pages or checking the payload checksum. A truncated payload
can still yield an estimate. Always check the result of the actual
restore. The estimate reserves no space and grants no sharing rights.

For a point held in memory, inspect the groups before choosing the worker.

```rust
let cost = point.estimate_slot_restore(&peer)?;
for (name, group) in &cost.groups {
    println!(
        "{name} shares {} B, imports {} B, needs {} B of new backing",
        group.shared_bytes, group.import_bytes, group.host.retained_bytes
    );
}
anyhow::ensure!(cost.fits_limit(), "try another destination");
```

- `shared_bytes` and `import_bytes` count logical payload per slot. Use
  `shared_slots` and `imported_slots` to distinguish an empty history
  that needs a new owner from a group with no work. Before the first
  committed frame the group map is empty.
- `cost.host.peak_bytes()` sums new backing and the largest scratch
  allocation across serial imports. Two groups each retaining 48 B and
  using 32 B of scratch need 128 B together.
- `fits_limit()` compares that peak with `max_restore_slot_host_bytes`.
  With no cap it returns true. A store that cannot quote an import returns
  an error during estimation. Normal restore without a cap can still use
  the store's allocation policy.

For a captured point the limit travels with the point. For a file, pass
the same limits to restore. The optional estimate is useful for placement.
Skip it if you already know the destination and only want the enforced
[restore cap](#limit-host-memory-for-restoring-slots). These APIs apply
to managed opaque slots. Native decoder files use a separate format.

## Limit Host memory for restoring slots

A small checkpoint can fill a much larger destination bank. To put a
separate ceiling on **new opaque slot storage and transfer scratch**,
pass these limits to `resume_turn` or `ManagedWorkflow::read_checkpoint`.
This example allows 64 MiB. Choose a value that leaves room for the old
session until publication.

```rust
let limits = WorkflowStateFileLimits {
    max_restore_slot_host_bytes: Some(64 * 1024 * 1024),
    ..Default::default()
};
```

For a serving recovery point, set `SessionTransferLimits.workflow` to
these limits **at capture**. The point keeps that policy across retries
and reloads. A sibling sharing the original slots can use `Some(0)`.
Allow room for new owners before parking a migratable point. See the
[worker recovery example](../state/NATIVE_SESSION_STATE.md#serving-worker-recovery).

The [generation fixture](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/generation.rs)
has five 16-byte KV rows. Here is the minimum slot budget by destination.

| Restore path | New storage | Transfer scratch | Minimum |
| --- | ---: | ---: | ---: |
| File to dense tensors | 80 B | 0 B | 80 B |
| File to two-row pages | 96 B | 32 B | 128 B |
| File to a 32-row bank | 512 B | 0 B | 512 B |
| Migratable pin to new two-row pages | 96 B | 0 B | 96 B |
| Sibling sharing the same pin | 0 B | 0 B | 0 B |

The independent pools can lend rows. A file reader needs a temporary
block for the same pages. Add every restored TensorBundle field and use
the largest simultaneous scratch requirement across serial slot imports.
The limit excludes the original pin, ordinary workflow tensors, metadata,
I/O buffers and allocator overhead. Keep the process memory limits in
place. `max_bytes` still limits the checkpoint size. The new limit defaults
to `None` and leaves allocation decisions to the existing memory governor.

With a cap, both file and pinned restores check the aggregate first and
recheck each KV import against its part of the forecast. If a later slot
needs more backing or scratch, the private copies are released. Retry
from the original point. For a handoff or a fork of a saved workflow turn,
use [`with_host_peak_limit`](../state/STATEFUL_INFERENCE.md#move-state-with-a-host-memory-limit)
to include the copied tensor carries and outputs as well.

Run the file, [mixed state](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/mixed.rs)
and [worker reload](../../crates/nxrt-serving/src/driver/tests/admission_tests/reload.rs)
tests. They check refusal one byte below the limit and success at the limit.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages //:nxrt-serving-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=managed_session_file_rebinds --test_arg=restore_budget_covers \
  --test_arg=shared_slot_transfer_binds --test_arg=pinned_history_survives \
  --test_arg=pinned_restore_rechecks_receiver_after_source_exit \
  --test_output=all --nocache_test_results
```

## Which API should I use?

| Goal | Entry point |
| --- | --- |
| Save a managed generation session across restarts | `Engine::write_workflow_session_state` and `restore_workflow_session_state` as above |
| Compare the same checkpoint on several workers | [Estimate restore storage](#estimate-storage-before-restoring) |
| Keep selected KV slots across an in-process reload | [Migratable slots](#reuse-kv-across-a-worker-reload) |
| Move directly between two live engines | [Version-checked handoff](#move-a-session-between-live-engines) |
| Budget for pinned checkpoints after closing a session | [Measure extra storage](#how-much-storage-do-checkpoints-add) |
| Check how much state forks still share | [Live storage](#measure-live-storage-across-branches) |
| Start independent branches after closing the original tensor session | [Fork a saved turn](#fork-a-saved-turn-without-the-source-worker) |
| Compare storage choices before the next tensor turn | [Workflow placement](#compare-storage-before-moving-a-tensor-workflow) |
| Run a tensor-driven workflow without generation | [ManagedWorkflow checkpoint files](../architecture/STATE_OPERATORS.md#managed-checkpoint-files) with a caller-supplied deployment digest |
| Recover a named session on another serving worker | [Serving worker recovery](../state/NATIVE_SESSION_STATE.md#serving-worker-recovery) |
| Save a Native decode-core session | [Native decoder files](../state/NATIVE_SESSION_STATE.md) |

### Reuse KV across a worker reload

Choose this path when the old worker may exit before the new one starts.
The caller keeps a snapshot in memory. Restoring it leaves any live
source session open. For a move that closes the source, use
[handoff](#move-a-session-between-live-engines). For a process restart,
use the file example above.

Use `SharedSlots` within one factory. Use `MigratableSlots` when loading
another factory. Both require a checkpoint-enabled workflow (step 1).
For a reload, keep the same package and a shared
[`MemoryAuthorityProvider`](../../crates/nxrt-engine/tests/common/host_authority.rs)
that returns the same process memory manager and Host/Disk authorities.
Matching numeric limits alone do not establish that relationship.

If reload reports `another memory authority`, reconnect the original
provider before retrying. If the destination's storage needs grew, keep
the pin and choose a receiver within its limit. The
[reload test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/generation.rs)
closes the source, rejects a foreign authority, then refuses a cost
increase on a funded peer. Retrying the same pin once capacity fits
produces the same tokens as uninterrupted execution.

Suppose the workflow has two KV slots, `left` and `right`, and a carried
tensor. Keep `left` in place and let the new worker allocate `right`.
Supply `first_turn` and `next_turn` with the tensor inputs your workflow
requires. The example assumes an effective capacity of 32 rows.

Cloning the `KvOwner` gives each factory access to the same storage
authority. Calling `bind_kv_store` twice creates two owners, even for
the same pool. Match the owner capacity to `bindings.capacity()`, which
accounts for the configured context limit. Sharing weights alone never
shares a session. Each worker starts with private histories.

```rust
use nxrt_engine::{
    SessionTransferLimits, SessionTransferStorage, WorkflowStateFileLimits,
    managed::{ManagedKvStorage, PreparedWorkflowPackage},
};
use nxrt_session::{SharedWeightGroup, state::KvOwner};

pub fn reload_between_turns(
    path: &std::path::Path,
    authority: std::sync::Arc<dyn nxrt_engine::MemoryAuthorityProvider>,
    first_turn: nxrt_engine::PipelineGenerateRequest,
    next_turn: nxrt_engine::PipelineGenerateRequest,
) -> anyhow::Result<()> {
    let config = nxrt_engine::EngineConfig {
        native_state_files: nxrt_engine::NativeStateFilePolicy::Required,
        managed_kv: ManagedKvStorage::Paged,
        page_size: 3,
        ..Default::default()
    };
    let capacity = 32.try_into()?;
    let weights = SharedWeightGroup::new("trusted workers");
    let left = KvOwner::dense(capacity);
    let load = |right: Option<KvOwner>| -> anyhow::Result<_> {
        let package = PreparedWorkflowPackage::discover(path, None, &config)?
            .ok_or_else(|| anyhow::anyhow!("expected a managed workflow"))?;
        package.into_worker_factory_with(capacity, Some(authority.clone()), |bindings| {
            bindings.weights = Some(&weights);
            bindings.kv_owners.insert("left", left.clone());
            if let Some(owner) = right {
                bindings.kv_owners.insert("right", owner);
            }
            Ok(())
        })
    };

    let right = KvOwner::dense(capacity);
    let mut source = load(Some(right.clone()))?.build_worker()?;
    let from = source.create_session()?;
    source.run_pipeline(first_turn.with_session_id(from.to_string()))?;

    let limits = SessionTransferLimits {
        storage: SessionTransferStorage::MigratableSlots,
        workflow: WorkflowStateFileLimits {
            max_restore_slot_host_bytes: Some(48),
            ..Default::default()
        },
        ..Default::default()
    };
    let (point, _revision) = source.capture_session_transfer(from, limits)?;
    drop(source);

    let mut peer = load(None)?.build_worker()?; // right uses the configured page size
    let estimate = point.estimate_slot_restore(&peer)?;
    anyhow::ensure!(estimate.fits_limit(), "try a worker with more shared slots");
    let to = peer.create_session()?;
    let before = peer.session_version(to)?;
    point.restore_at_version(&mut peer, &before)?;
    drop(point);
    peer.run_pipeline(next_turn.with_session_id(to.to_string()))?;
    Ok(())
}
```

The 48-byte cap is specific to this example. The
[executable test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/generation.rs)
starts with two dense slots of two 16-byte rows each. The point pins
64 logical bytes. Restoring `left` needs no new storage. Importing `right`
requires one three-row page and no scratch. With a 47-byte cap, the
destination keeps its previous version. With 48 bytes, both slots and the
carried tensor become visible together. Use `load(Some(right))` to bind
both original owners and fit a zero-byte slot cap. The point still retains its source
allocations. Drop it when finished. To change the cap, capture a new point
while the source is available.

Run these three checks from the repository root. They cover a partial
reload, resource configuration and the stricter sibling-only policy.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=migratable_pin_reuses_only_explicit_owners \
  --test_arg=generation_binds_governed_kv \
  --test_arg=shared_slot_transfer_binds \
  --test_output=all --nocache_test_results
```

### Move a session between live engines

If both engines are in the same process and trusted to share the same
deployment, skip the file. Open the same checkpoint-enabled package on
both sides as in step 2. After generating a turn on `source`, take the
current versions of its session `from` and the receiving session `to`.
Here `peer` is the receiving engine and `bytes` is your logical Host copy
limit in bytes.

```rust
let a = source.session_version(from)?;
let b = peer.session_version(to)?;
let report = source.handoff_managed_session_at_version(&a, &mut peer, &b, bytes)?;
```

A successful handoff **replaces the receiving session and closes the source
session**. Continue with `peer.generate_in_session(to, next_request)?`.
Fork first if you need to keep the source branch. On a stale version,
check both sessions again before deciding which state to keep.
A `SessionRetirementFailure` means the receiver has already committed.
Continue on the receiver and resolve source cleanup separately.
See [handoff and retirement errors](../state/NATIVE_SESSION_STATE.md#moving-a-committed-session-between-engines).

Use `report.host_copy_bytes` to see how much logical data moved and
`report.kv_staging_bytes` for peak temporary KV tensor space. Independent
paged pools copy rows directly, even with different page sizes. Zero
staging still requires destination pages and can require a multi-head
gather row. Sharing an authorized KV owner also avoids copying that
history. Two separate owners using the same page pool require a temporary
block. NXRT selects the route automatically.

Run the [handoff test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/generation.rs)
to compare the resumed turn against a fork and verify that a short copy
budget leaves both sessions intact.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=managed_handoff_prices_real_rows_and_preserves_forks \
  --test_output=all --nocache_test_results
```

### Compare destinations for a live generation session

Use `quote_managed_session_handoff` to decide whether the next calls
justify moving a committed session. Open the same checkpoint-enabled
package on each authorized engine. Here `source` owns session `from` and
`pages` owns a replaceable session `to`. The timings are illustrative.
Use estimates for the same workload on both engines.

```rust
use nxrt_engine::managed::{SwitchBudget, SwitchEstimate};

let budget = SwitchBudget {
    turns: 4.try_into()?,
    current_turn_ns: 100.try_into()?,
    min_savings_ns: 4,
    host_headroom: 112,
};
let estimate = SwitchEstimate {
    turn_ns: 60.try_into()?,
    setup_ns: 0,
    copy_bytes_per_second: 1_000_000_000.try_into()?,
    execution_host_bytes: 8,
};
let a = source.session_version(from)?;
let c = pages.session_version(to)?;
let offer = source.quote_managed_session_handoff(&a, &pages, &c, budget, estimate)?;
let quote = offer.quote();
let result = if quote.eligible {
    offer.install(&mut source, &mut pages)?;
    pages.generate_in_session(to, next_request)?
} else {
    source.generate_in_session(from, next_request)?
};
```

In the [generation test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/generation.rs)
both candidates copy 80 B of KV and 8 B of retained output. Four turns
save 160 ns before the 88 ns transfer. The projected net saving of 72 ns
must **exceed** the margin. Only one candidate fits the available memory.

| Destination | New storage | Scratch | Execution allowance | Peak extra |
| --- | ---: | ---: | ---: | ---: |
| Two-row pages | 96 + 8 B | 0 B | 8 B | 112 B |
| 32-row bank | 512 + 8 B | 0 B | 8 B | 528 B |

Request one offer per peer and keep the eligible one with the largest
`savings_ns`. An offer retains version stamps and a forecast. It reserves
no memory. With a plain `SwitchBudget`, include all growth and private
writes in `execution_host_bytes`. To have the store price a known append,
use the [write forecast](#budget-for-the-next-kv-append) below.
If either session advances or the transfer exceeds the quoted bounds,
inspect both versions and replan. Actual allocation limits still apply.

A `transfer route changed` error means the receiving store now offers
a different way to move a slot. For example, a whole KV pair and a
five-row block can both need 80 B of scratch. The two paths can still
have different costs. NXRT rejects the stale offer before import even if
the replacement uses less memory. Both sessions remain available.

To retry that case, check the versions you meant to move. Refresh the
timings for the new route and request another offer. Review its group
estimates and eligibility again. If a version check fails, inspect the
new turn before deciding whether to move it.

```rust
source.require_session_version(from, &a)?;
pages.require_session_version(to, &c)?;
let retry = source.quote_managed_session_handoff(&a, &pages, &c, budget, estimate)?;
if retry.quote().eligible {
    retry.install(&mut source, &mut pages)?;
}
```

Calling `offer.install` replaces the destination and closes the source **before**
the next generation call. If that call fails, continue recovery on the
destination. The same [retirement exception](../state/NATIVE_SESSION_STATE.md#moving-a-committed-session-between-engines)
as a direct handoff applies. To keep the original branch, fork it first.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=generation_offers_bind --test_output=all --nocache_test_results
```

#### Commit the move with the first response

If a peer can hold the current session but might fail on its first
forward, use `offer.generate`. This runs one buffered request at the
destination. The original sessions remain recoverable until the whole
response is ready. Use `install` instead when you only need to move state
or want to stream the next reply after the move.

Use the versions, budget and estimate from the comparison above.
`next_request` is a `GenerateRequest`. Allow enough execution headroom
for the private tables, response, scratch and any unpriced writes.

```rust
use nxrt_engine::PipelineGenerateRequest;

let offer = source.quote_managed_session_handoff(&a, &pages, &c, budget, estimate)?;
let reply = if offer.quote().eligible {
    let request = PipelineGenerateRequest::new(next_request);
    let moved = offer.generate(&mut source, &mut pages, request)?;
    // Route subsequent requests to pages / to, even if cleanup failed.
    if let Err(error) = moved.retirement {
        eprintln!("destination committed, source needs cleanup: {error:#}");
    }
    moved.output
} else {
    source.generate_in_session(from, next_request)?
};
```

- Omit the request's session name or specify the quoted destination.
  Use a fresh `GenerationControl` for whole-response cancellation.
  No token is delivered before the move commits.
- On `Err`, neither session was replaced. Check their current versions
  before retrying. A stale quote can mean someone else advanced a session.
  For a capacity error choose a larger store or stay on the original.
- On `Ok`, the response **has already been generated**. Deliver `output`
  once and use the destination for the next request. If `retirement`
  failed, resolve source cleanup separately. Replaying this request
  would advance the session twice.

In the test a five-row bank can import the whole history but cannot
append the next prompt. A failed attempt leaves the receiver empty.
The test then retries on a larger store and checks both this reply and
the next one against a fork that never moved.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=generation_handoff_commits_only_with_the_first_response \
  --test_output=all --nocache_test_results
```

#### Budget for the next KV append

A session can fit after migration and still run out of space on its first
write. If you know how many KV rows the next forward will append, pass a
`SwitchWorkload` in place of `budget` in the example above. Use committed
slot names from the package. Count rows per slot, even if several rows
come from a single token. Leave other execution costs in `estimate`.

```rust
use nxrt_engine::managed::SwitchWorkload;

let workload = SwitchWorkload {
    budget,
    kv_appends: &[("left", 2.try_into()?)],
};
let offer = source.quote_managed_session_handoff(&a, &pages, &c, workload, estimate)?;
for (slot, rows, cost) in offer.kv_appends() {
    println!("{slot} +{rows} rows needs {} B and copies {} B on divergence",
             cost.private_bytes, cost.cow_bytes);
}
let quote = offer.quote();
println!("{} B for writes, {} B peak, eligible = {}",
         quote.write_bytes, quote.peak_host_bytes, quote.eligible);
```

Here `left` has five rows of 16 B each. Three two-row pages leave room for
one more row. With the same 112 B headroom and 8 B of other execution
costs, changing just the count changes the decision.

| Rows to append | Extra pages | `write_bytes` | Peak extra | Eligible |
| ---: | ---: | ---: | ---: | :--- |
| 1 | 0 | 0 B | 112 B | yes |
| 2 | 1 | 32 B | 144 B | no |

The fresh bank already includes all 32 rows. Its peak stays at 528 B.
The migration still copies 88 B in both layouts. `cow_bytes` reports how
much existing payload a split would copy into the new backing. Adding it
to `write_bytes` would count that space twice.

- Request one nonempty append per selected slot. Unknown slots, duplicate
  names, non-KV values and writes past capacity fail during comparison.
  Before the first committed frame, or if the store cannot price writes,
  pass a plain budget and include a conservative estimate yourself.
- The forecast covers one direct append per named history, even when
  `turns` spans several calls. Budget separately for other writes, future
  growth, tensor projections, scratch and allocator overhead. Include
  write time in `turn_ns`. NXRT neither issues the write nor reserves space.
- Another branch can consume a shared tail while both session versions
  remain unchanged. If installation reports `KV append` cost growth, check
  both versions and quote again with the same workload. The failed check
  leaves both sessions intact.
- For tensor workflows pass the workload to `source.placement(&mut state,
  workload)?`. After `consider`, inspect `plan.kv_appends()` for the current
  winner. If the incumbent wins the iterator is empty.

For bare graphs, compare writes to opaque pins directly. Use one batch
for results that must coexist and a fresh batch for each alternative.
Here both children start at the same `StateValue`. Only one can use the
last free row of a shared page.

```rust
use nxrt_session::state::KvAppendBatch;

let mut batch = KvAppendBatch::default();
let one = std::num::NonZeroUsize::MIN;
let first = batch.estimate(&parent, one)?;
let second = batch.estimate(&parent, one)?;
println!("{} B for the first branch, {} B for the second",
         first.private_bytes, second.private_bytes);
```

For a fresh destination use `migration.kv_append_footprint(one)?` on the
planned `StateMigration` instead. To see what already exists, [measure
live storage](#measure-live-storage-across-branches).

Run the five examples with the native CPU backend.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=generation_offers_bind \
  --test_arg=generation_offer_rechecks_writable_tail \
  --test_arg=placement_rechecks_live_append_cost \
  --test_arg=pressure_never_substitutes_tensor_execution \
  --test_arg=contiguous_branches_copy_only_the_pinned_prefix \
  --test_output=all --nocache_test_results
```

#### Find which group needs the memory

Before calling `install`, inspect the same figures used for the offer.
The report contains source group names and costs. Reading it again does
not query the stores or export state.

```rust
for (name, group) in offer.slot_group_estimates() {
    println!(
        "{name} shares {} B, copies {} B, needs {} B new storage and {} B scratch",
        group.transfer.shared_bytes, group.transfer.host_copy_bytes,
        group.host.retained_bytes, group.host.scratch_bytes,
    );
}
```

For the two-row pages above you should see the following line.

```text
history shares 0 B, copies 80 B, needs 96 B new storage and 0 B scratch
```

The 80 B is the logical history. Three pages take 96 B. Add the 8 B
retained output outside this group and 8 B for future execution to reach
112 B. A shared owner would keep the 80 B under its existing grant and
charge no new storage for that history.

Each counter below counts **slots**, including empty values. A session
without a committed slot frame has no group entries.

| Counter | Transfer path |
| --- | --- |
| `transfer.shared_slots` | Reuse the original immutable value and its grant. |
| `kv_row_loans` | Read borrowed rows into a new store. The rows still move. |
| `kv_direct` | Fill the private destination bank in place. |
| `kv_blocks` | Stream through a temporary block. |
| `kv_pairs` | Supply a complete pair. A dense endpoint can avoid staging. |
| `bundle_copies` | Copy the fields of one TensorBundle. |

For tensor workflows, call `plan.slot_group_estimates()` on the
[handoff plan](../architecture/STATE_OPERATORS.md#changing-owners-explicitly).
Each entry is fallible because a custom store may lack an import forecast.
Use `plan.slot_group_transfers()` for logical counts alone. For bare graphs,
inspect `migration.kv_transfer()` on a `StateMigration`.

### Measure live storage across branches

How much of the prefix do two sessions still share after one writes?
Run this after the first successful `generate_in_session` in step 3.
Here `id` is the parent and `left` is a **slot name** in the [fork test package](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/generation.rs).
Use the name from your package's `slot_groups` and replace the example
token IDs with valid inputs for your model.

```rust
use nxrt_engine::managed::SlotScope;

let next_request = GenerateRequest {
    prompt: GeneratePrompt::TokenIds(vec![1, 2, 3]),
    options: GenerateOptions {
        temperature: 0.,
        max_new_tokens: 3,
        ..Default::default()
    },
};
let plan = engine.prepare_session_fork(id, engine.session_position(id)?)?;
let child = engine.fork_session(plan)?;
let p = id.to_string();
let c = child.to_string();
let names = [p.as_str(), c.as_str()];
let before = engine.workflow_slot_storage(&names, SlotScope::Slot("left"))?;
engine.generate_in_session(child, next_request)?;
let after = engine.workflow_slot_storage(&names, SlotScope::Slot("left"))?;
println!("shared {} -> {} B", before.shared_bytes, after.shared_bytes);
println!("together {} B, saved {} B", after.unique_bytes, after.saved_bytes());
println!("{} live splits, {} B copied", after.cow_units, after.cow_bytes);
engine.close_session(child)?;
```

Pass at least one authorized session and include each name once. A
duplicate, a closed session, a session without a committed turn or a
missing slot or group returns an error.
Other sessions in the pool do not affect the result. Inspecting the
parent alone reports zero shared bytes even while its child is live.

| Question | `StateStorageUsage` field or method |
| --- | --- |
| How much payload would separate Host exports produce? | `logical_bytes` |
| How much backing would separate copies at the same capacity use? | `referenced_bytes` |
| What do these branches hold together, counting each unit once? | `unique_bytes` and `unique_units` |
| How much of that union do at least two branches use? | `shared_bytes` and `shared_units` |
| How much duplication does sharing avoid? | `saved_bytes()` equals `referenced_bytes - unique_bytes` |
| Which copies are still held by these branches? | `cow_units` counts live split destinations and `cow_bytes` counts the bytes copied to create them. |

For example, fork twice from five 16 B rows. The three branches have
240 B of logical payload. With two rows per page they reference 288 B
including padding. They share all three pages, so the union is 96 B and
the saving is 192 B. The first child fills row six in the third page.
Its parent still sees five rows. When the other child writes its own
sixth row, it needs a private third page. Compare **shared bytes** for
the selections below. A shared page can contain different visible lengths.

| Storage | All three just forked | Parent and first writer | Two children after both write |
| --- | ---: | ---: | ---: |
| Dense | 80 | 0 | 0 |
| Paged | 96 | 96 | 64 |
| Contiguous (32 rows) | 512 | 512 | 0 |

The first contiguous writer can extend the bank beyond the protected
prefix. The second needs its own bank. Equal contents in independent
banks or pools never count as shared.

#### Find the cost of a branch write

Keep the original branch and the first child alive. Fork a second child
from the same parent and advance it. In the example above, insert this
before `engine.close_session(child)?` and provide a new `GenerateRequest`
named `sibling_request`. Use a parent that allows two independent forks.

```rust
let plan = engine.prepare_session_fork(id, engine.session_position(id)?)?;
let sibling = engine.fork_session(plan)?;
engine.generate_in_session(sibling, sibling_request)?;
let s = sibling.to_string();
let scope = SlotScope::Group("history");
let original = engine.workflow_slot_storage(&names, scope)?;
let combined = engine.workflow_slot_storage(&[&p, &c, &s], scope)?;
let added = combined.cow_bytes - original.cow_bytes;
println!("the sibling retains {added} B of additional copy-on-write payload");
engine.close_session(sibling)?;
```

Use the group name from your package. Keep the branches unchanged
between these two queries. Both measurements include the same original
pins, so a split inherited from the parent cancels out. A copied page
shared by three descendants counts once. Other sessions in the pool
do not enter the calculation.

In the five-row fixture the second writer copies one 32 B page with
paged storage. With a contiguous bank it copies the five live rows
(80 B), even though the new bank occupies 512 B. Dense tensor results
report zero splits. Producing a new tensor or rebuilding a page from
tensor output can still move data.

These counters describe the selected **live allocations**. Closing the
last branch that holds a split removes it from the result. Later writes
can also replace an earlier copy. To measure cumulative traffic across
a pool, use `KvTelemetry::page_traffic()` or
`ContiguousKvStore::fork_bytes_copied()`. Do not add `cow_bytes` to
`unique_bytes` when sizing memory.

Run these four CPU checks to see the same counters on named sessions,
indexed writes, contiguous banks and eight branches sharing a long prefix.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=live_slot_storage_counts_only_selected_branches_and_backing \
  --test_arg=guarded_writes_match_dense_and_detach_each_page_once \
  --test_arg=contiguous_branches_copy_only_the_pinned_prefix_and_reuse_retired_rows \
  --test_arg=eight_branches_copy_a_partial_tail_only_on_conflict \
  --test_output=all --nocache_test_results
```

#### Budget for concurrent branches

Use `open(package, ManagedKvStorage::Paged)` from [step 2](#2-open-the-package).
For a bare graph, bind a `PagedKvStore` through `KvOwner::with_store`.
Tail reuse is automatic for direct row appends and for tensor results
with an unchanged prefix. You do not need to change the graph or the package.

```text
Parent, length 5       [1 2] [3 4] [5 ·]
First child, length 6  [1 2] [3 4] [5 A]  same three pages
Other child, length 6  [1 2] [3 4] [5 B]  new last page
```

Allow one new page per writer at a full boundary. At a partial boundary
the first writer can use the unoccupied row. Budget a page for each
conflict. A retained longer branch can already occupy that row, even
after the current branch rewinds. On exhaustion, release unneeded
branches or increase the pool and retry from the committed state.
With just the original prefix left, a retry can reclaim the abandoned
suffix. With multiple pins the store can conservatively copy it.

Run these checks from the repository root. They require no model download.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=projected_decode_borrows_rows_without_flat_history_allocations \
  --test_arg=eight_branches_copy_a_partial_tail_only_on_conflict \
  --test_arg=pressure_never_substitutes_tensor_execution \
  --test_output=all --nocache_test_results
```

Expect three passes. The [32K checks](../../crates/nxrt-engine/tests/state_kv_pages/invoke/projected/traffic.rs)
cover a single growing history and eight distinct branches from a
32,767-row prefix. The [one-page check](../../crates/nxrt-engine/tests/state_kv_pages/invoke.rs)
keeps a longer child live, observes refusal, then drops it and retries.

#### Check whether tensor fallback can reuse a page

For a bare graph, `session.has_tensor_projection()` tells you whether
the session has prepared full-history tensor execution. A session can
keep that plan for wider inputs and still run direct rows on other calls.
With a tensor projection the provider receives full Host tensors. Allow
Host staging space for them even when the KV pool needs no extra page.
The store compares the returned keys and values bit for bit. If the old
tail changed or a sibling already filled it, the store must rebuild that
page. If earlier complete pages changed, allow space for the whole result.

For example, restore a one-row checkpoint into a single two-row page.
The next step can fit. Keep that two-row child and another write from
the checkpoint needs a second page. Drop the child before retrying if
you no longer need it. A page refusal leaves the checkpoint usable.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=projected_tail_rechecks_occupied_rows_before_export \
  --test_arg=projected_chunks_reuse_verified_rows_and_retry_after_pressure \
  --test_arg=tensor_fallback_keeps_all_full_pages_across_32k \
  --test_arg=mixed_checkpoint_survives_projection_pressure_and_returns_to_rows \
  --test_output=all --nocache_test_results
```

Expect four passes. The last case restores a package with both KV and
recurrent state and retries a refused turn after freeing a page.
See the [page counts](../validation/state-kv/README.md#two-sessions-from-one-opaque-package)
and [recovery checks](../validation/state-kv/README.md#mixed-checkpoint-recovery-under-page-pressure).

#### Inspect one group or the whole opaque state

Choose a scope from `nxrt_engine::managed::SlotScope`. The scope replaces
the previous string argument to both storage queries. Use `SlotScope::Slot("left")`
for a single slot. Use `SlotScope::Group("history")` for the group that declares
it, even if a slot also happens to be named `history`.

Before closing the child in the example above, compare the group with
the union of **all opaque slots** across the same sessions.

```rust
let history = engine.workflow_slot_storage(&names, SlotScope::Group("history"))?;
let all = engine.workflow_slot_storage(&names, SlotScope::All)?;
println!("history {} B, all slots {} B", history.unique_bytes, all.unique_bytes);
```

Use `All` for the total. Adding individual groups can overcount a page
shared across groups. In the [two-group test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package.rs)
each group references one 32 B page. The groups initially share that
page, so `All` reports 32 B of backing and 32 B saved. After both slots
append independently, each uses two pages and `All` reports 128 B with
no sharing. Two slots can therefore share storage within one session.

```text
Before writes                        After both slots append
history.left ─┐                      history.left ── [32 B][32 B]
              ├── [32 B]
peer.right ───┘                      peer.right ──── [32 B][32 B]
All.unique_bytes = 32                All.unique_bytes = 128
```

For a tensor-driven workflow, pass committed states directly. The
[mixed example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/mixed.rs)
uses one group named `coupled` containing KV and a TensorBundle.

```rust
use nxrt_engine::managed::{ManagedWorkflowState, SlotScope};

let fork = workflow.fork(&state)?;
let usage = ManagedWorkflowState::slot_storage(&[&state, &fork], SlotScope::Group("coupled"))?;
println!("{} B shared across {} units", usage.shared_bytes, usage.shared_units);
```

The example shares one 32 B page and two fields totaling 16 B.
Each workflow resolves the group against its own declaration. Only the
selected slots need storage support. An unknown store in another group
does not prevent measuring this one. `All` fails if any slot cannot
report its backing. Ordinary tensor carries and retained outputs are
outside these scopes.

For bare graph outputs, pass references to `StateValue` into
`nxrt_session::state::StateStorageUsage::measure([&base, &next])?`.
Each supplied reference counts. A segmented TensorBundle counts its
original fields and each immutable append chunk separately.

Queries run on demand and read backing metadata without exporting rows.
An unsupported store returns an error. Use `StateValue::export_bytes()`
if logical size alone suffices. These figures exclude idle pool capacity,
allocator overhead, temporary buffers and device replicas. They measure
current sharing. Use [placement estimates](#compare-storage-before-moving-a-tensor-workflow)
for migration headroom and transfer costs.

Run the generation, segmented, mixed and cross-group examples from
the repository root. Expect four tests to pass.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=live_slot_storage_counts --test_arg=immutable_segments_cross \
  --test_arg=live_resume_shares --test_arg=live_storage_deduplicates \
  --test_output=all --nocache_test_results
```

#### How much storage do checkpoints add?

A checkpoint can keep old KV pages or recurrent fields alive after its
source advances or closes. Measure the live sessions and saved turns
together. Adding their separate totals would count shared backing twice.

For a managed generation package, pin a committed version with
`let saved = engine.checkpoint_session_at_version(&version)?;`. Call
this helper on the same engine after advancing a branch. Pass only
open sessions in `live`. Pass `&[]` to measure the checkpoint alone.

```rust
use nxrt_engine::{Engine, SessionCheckpoint, managed::{SlotScope, WorkflowSlotPin}};

pub fn checkpoint_cost(
    engine: &Engine,
    live: &[&str],
    saved: &SessionCheckpoint,
) -> anyhow::Result<u64> {
    let usage = engine.workflow_slot_retention(
        live, &[WorkflowSlotPin::Session(saved)], SlotScope::All,
    )?;
    println!("live {} B, including saved turn {} B",
             usage.live.unique_bytes, usage.combined.unique_bytes);
    Ok(usage.additional_bytes())
}
```

`additional_bytes()` and `additional_units()` count backing reachable
through the selected pins alone relative to the live set. If a 96 B
checkpoint still shares 64 B with a running branch, it adds 32 B.
Dropping it may free less. Other owners outside the query can still
hold those pages, and a pool may keep them for reuse.

- For serving, use [the worker query](../state/NATIVE_SESSION_STATE.md#measure-storage-held-by-local-pins)
  with client IDs and `LocalSessionPin` handles from one owner.
- For a pin from `checkpoint_workflow_session`, use
  `WorkflowSlotPin::Workflow(&saved)`. Pass a cloned session pin only
  once. Two separate captures count as two references even when they
  share all their storage. A foreign engine or an uninitialized frame
  cannot supply a committed slot.
- For a tensor workflow, use
  `ManagedWorkflowState::slot_retention(&[&branch], &[&saved], SlotScope::All)?`.
  Supply checkpoints from `program.checkpoint(&state)?` or `into_checkpoint()`.
  Each reference participates, including a saved turn on an earlier load.
- During [a staged workflow](AUTHORING_GUIDE.md#retain-a-worker-only-where-you-might-rewind),
  `attempt.slot_retention(SlotScope::All)?` compares the parent and latest
  worker with the union including intermediate recovery points.
- For raw values use `StateStorageUsage::measure_retention([&current], [&saved])?`
  from `nxrt_session::state`. These queries cover opaque slot payloads.
  Budget separately for output records, interpreter tables and execution
  workspace. They never export rows or grant permission to restore.

Run the [CPU examples](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/generation.rs)
with ORT unavailable. Expect seven passes.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=slot_retention_counts --test_arg=live_slot_storage_counts \
  --test_arg=checkpoint_fork_shares --test_arg=sparse_workflow_ \
  --test_arg=immutable_segments_cross --test_arg=live_storage_rejects_unknown \
  --test_output=all --nocache_test_results
```

### Fork a saved turn without the source worker

Use this for a tensor workflow when several requests start from the same
completed turn. Capture it once with `let saved = source.checkpoint(&state)?;`.
If you are finished with that writer, `state.into_checkpoint()` moves it
into the checkpoint and avoids allocating a worker for capture.
[Handle refusal](#keep-a-candidate-when-promotion-fails) to recover the writer.

```text
one saved turn ──┬── same workflow ──────► independent branch A
                 └── same package reload ► independent branch B
                         │
                   failure leaves the saved turn available
```

Pass the checkpoint by reference. The destination can be the original
`ManagedWorkflow` or another authorized load of the same checkpoint-enabled
package. The latter can start after the original workflow has been dropped.

```rust
use nxrt_engine::managed::{ManagedWorkflow, ManagedWorkflowState, WorkflowCheckpoint};

pub fn branch_from(
    target: &ManagedWorkflow,
    saved: &WorkflowCheckpoint,
    max_copy_bytes: u64,
) -> anyhow::Result<ManagedWorkflowState> {
    let plan = target.plan_checkpoint_fork(saved, max_copy_bytes)?;
    println!("Host payload to copy = {} bytes", plan.host_copy_bytes());
    let branch = plan.fork()?;
    assert_eq!(branch.turn(), saved.turn());
    Ok(branch)
}
```

Use `let mut branch = branch_from(&target, &saved, max_copy_bytes)?;`
and continue with `target.run_tensors(&mut branch, inputs)?`. Each fork keeps
the saved turn count, output cursors, tensor carries and opaque slots.
It can advance independently. The saved turn stays available after a
successful fork or a failed allocation. Release it with `drop(saved)`.

- Set `max_copy_bytes` to zero to require shared payloads. The new worker
  still needs space for its tables. Inspect `plan.host_footprint()?` and
  `plan.slot_group_estimates()` before calling `fork` for destination costs.
- Across loads, authorize the transfer within the same isolation domain.
  Package identity and portable checkpoint permissions are required.
  A separately bound program with the same slot names cannot resume the
  checkpoint this way. Use [a checkpoint file](../architecture/STATE_OPERATORS.md#managed-checkpoint-files)
  with a trusted deployment digest for programmatic restart.
- For a candidate that may replace the current parent, keep the original
  run and use `source.fork_for_replay(&state, &saved)?`. Independent forks
  have no right to replace the parent. Use `plan_resume` and `install`
  when moving a live writer instead.

Run the [package tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package.rs)
and [ownership checks](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/attempt.rs)
on CPU without a model download.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=checkpoint_fork \
  --test_arg=checkpoint_matches_loaded_inputs_graphs_and_weights_across_storage \
  --test_arg=live_resume_shares_a_cut \
  --test_arg=checkpoint_promotion_rejects \
  --test_arg=resumed_attempt_publishes_only_the_selected_owner \
  --test_output=all --nocache_test_results
```

### Publish a nested choice without changing intermediate branches

Suppose your application tries two edits to the same document, then tries
several completions of each edit. You want the chosen completion in the
original run and still want to compare alternatives from the edit alone.

```text
root ─┬─ edit A ─┬─ completion 1
      │          └─ completion 2 ── saved turn ✓ ── later work
      └─ edit B

after selection
root holds the saved turn of completion 2
edit A still ends just after the edit
```

Create each edge with `program.fork_for_promotion(&parent)?`. Run the
edit on its own worker, fork completions from that worker, and save the
exact turn you scored with `program.checkpoint(&completion)?`. You can
keep exploring on the live completion. To give up that worker instead,
use [`into_checkpoint()`](#keep-a-candidate-when-promotion-fails).

Pass the intermediate workers in order from the root toward the winner.
The example uses one intermediate. For a deeper tree, use e.g.
`&[edit, revision]`. Leave the destination and the saved leaf out of the
slice. Keep the outputs for the chosen path private until success.

```rust
use nxrt_engine::managed::{
    ManagedWorkflow, ManagedWorkflowState, WorkflowCheckpoint, WorkflowMoveError,
};

pub fn select_completion(
    program: &ManagedWorkflow,
    root: &mut ManagedWorkflowState,
    edit: &ManagedWorkflowState,
    winner: WorkflowCheckpoint,
) -> Result<(), WorkflowMoveError<WorkflowCheckpoint>> {
    program.promote_checkpoint_path(root, &[edit], winner)
}
```

- **Success.** Each parent still matched its child's fork point. One move
  installs the saved worker at the root. Selection needs no spare worker
  or KV transfer. Saving a copy earlier still costs a worker. You can keep
  using edit A and B, but their old fork points can no longer replace the root.
- **Refusal.** All workers stay put. Call `refusal.into_parts()` to recover
  the checkpoint and cause. Edge 1 connects the root to the edit. Edge 2
  connects the edit to the saved turn. Correct a misplaced worker and retry.
  If the root advanced, you may still select into the unchanged edit alone
  or [continue independently](#keep-a-candidate-when-promotion-fails).
  Replacing a worker invalidates its old children even at the same turn.

Use `promote_checkpoint` for a direct child. Choose separate bottom-up
promotions only when you want each intermediate updated too. Each of those
calls commits independently. A later refusal leaves earlier commits in place.

Run these checks from the repository root without a model download.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=checkpoint_path_ --test_arg=promote_complete_mixed \
  --test_arg=promote_earlier_mixed --test_arg=refused_checkpoint_ \
  --test_output=all --nocache_test_results
```

Expect six passes. The [three-edge test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/attempt.rs)
selects turn 4 while the live leaf is at turn 5. The next output matches
fresh execution including the recurrent score and both random draws.

### Keep a candidate when promotion fails

Suppose you scored a candidate, but its parent accepted another turn while
you were deciding. Overwriting that parent would lose work. Retain the
candidate so you can still use its result on a separate branch.

Start with `let mut trial = program.fork_for_promotion(&parent)?;` and run
the candidate with `program.run_tensors(&mut trial, inputs)?`. The example
below gives the worker back to the application on either refusal. Call it
with `select(&program, &mut parent, trial, |worker| pending.push(worker))`
where `pending` is your own list of workers to revisit.

```rust
use nxrt_engine::managed::{ManagedWorkflow, ManagedWorkflowState};

pub fn select(
    program: &ManagedWorkflow,
    parent: &mut ManagedWorkflowState,
    trial: ManagedWorkflowState,
    keep: impl FnOnce(ManagedWorkflowState),
) -> anyhow::Result<()> {
    let saved = match trial.into_checkpoint() {
        Ok(saved) => saved,
        Err(refusal) => {
            let (original, cause) = refusal.into_parts();
            keep(original);
            return Err(cause);
        }
    };
    if let Err(refusal) = program.promote_checkpoint(parent, saved) {
        let (saved, cause) = refusal.into_parts();
        keep(saved.into_independent_state());
        return Err(cause);
    }
    Ok(())
}
```

Choose the recovery policy before consuming the returned checkpoint.

- **Wrong destination.** Keep `saved` itself to retry with the correct
  program and direct parent. Its original version check still applies.
- **Parent advanced.** The example consumes `saved` and reuses the worker
  on the original program. Its KV, tensor carries, RNG and output cursors
  stay together. This needs no new worker grant. The next turn still needs
  its usual execution budget. The independent run loses its old promotion
  and replay rights. Its former children cannot replace it either.
- **Keep the checkpoint too.** Use [a checkpoint fork](#fork-a-saved-turn-without-the-source-worker).
  This may fail if there is no room for a second worker.

Both move APIs return `WorkflowMoveError<T>` on refusal. The error keeps
the original object and its grants alive on the owner thread. Extract it
before forwarding the diagnostic to another thread. To deliberately drop
it and propagate only the cause, use
`.map_err(WorkflowMoveError::into_error)?` with
`nxrt_engine::managed::WorkflowMoveError` in scope.

Run the [CPU checks](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/attempt.rs)
without a model download.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=refused_checkpoint_ --test_arg=managed_workflow_refuses_ambiguous \
  --test_arg=checkpoint_promotion_rejects --test_arg=checkpoint_forks_outlive \
  --test_arg=promote_earlier_mixed --test_arg=fixed_checkpoint_selection \
  --test_output=all --nocache_test_results
```

Expect seven passes. Under exhausted Host headroom a separate fork fails.
Taking over the saved worker leaves page counts and store traffic unchanged.
After releasing the pressure, both branches produce the expected next draw
and KV values.

### Compare storage before moving a tensor workflow

Use `ManagedWorkflow::placement` with authorized loads of the same
checkpoint-enabled package. The caller supplies comparable time estimates
and Host headroom while the current state stays live. NXRT prices the
actual state at this turn. The example uses synthetic timings.

```rust
use nxrt_engine::{GenerationControl, managed::{SwitchBudget, SwitchEstimate}};

let budget = SwitchBudget {
    turns: 4.try_into()?,
    current_turn_ns: 100.try_into()?,
    min_savings_ns: 0,
    host_headroom: 48,
};
let estimate = SwitchEstimate {
    turn_ns: 60.try_into()?,
    setup_ns: 0,
    copy_bytes_per_second: 1_000_000_000.try_into()?,
    execution_host_bytes: 8,
};
let mut plan = source.placement(&mut state, budget)?;
let first = plan.consider("dense", &mut dense, estimate)?;
let padded = plan.consider("paged", &mut paged, estimate)?;
assert!(first.eligible && !padded.eligible);
let (chosen, outputs) = plan.run(inputs, GenerationControl::new())?;
```

In this fixture both moves copy 40 bytes. Dense storage needs 40 bytes
plus 8 for execution. A partially filled page takes the paged candidate
to 56 bytes plus 8. Only dense fits the 48-byte budget. Count future
growth, private writes and execution overhead in `execution_host_bytes`.
NXRT includes destination capacity and transfer scratch separately in
`peak_host_bytes`. See [the accounting rules](../architecture/STATE_OPERATORS.md#when-is-a-move-worth-it).

If `history` will grow by one row, replace the comparison above with
this one. Keep the same time estimates for illustration. Allow 64 B
and exclude the forecast write from the 8 B execution allowance.

```rust
let workload = nxrt_engine::managed::SwitchWorkload {
    budget: SwitchBudget { host_headroom: 64, ..budget },
    kv_appends: &[("history", 1.try_into()?)],
};
let mut plan = source.placement(&mut state, workload)?;
let first = plan.consider("dense", &mut dense, estimate)?;
let padded = plan.consider("paged", &mut paged, estimate)?;
assert_eq!((first.peak_host_bytes, padded.peak_host_bytes), (80, 64));
let (chosen, outputs) = plan.run(inputs, GenerationControl::new())?;
```

The dense successor needs another 32 B. The fresh two-row page holds
both the imported row and the new one. Only the paged candidate fits.
See [write forecasts](#budget-for-the-next-kv-append) for limits and
shared-tail conflicts.

Use `chosen` to route the following turn. `None` keeps the source.
A quote reserves no memory. If the move fails, the original state
remains committed and you can replan. If a slot changes transfer route,
create a new `placement` on the same committed state and call `consider`
again with updated estimates before retrying the input. The [placement tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/mixed/placement.rs)
also exercise a shared owner, a denied grant and a changed storage offer.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=invoke::slots::workflow::package::mixed::placement:: \
  --test_output=all --nocache_test_results
```

### Stream a single KV value from a bare graph

With a bare graph, `StateValue::write_kv_rows` and
`SharedStateInput::read_kv_rows` stream **one** logical KV value. The
caller must supply its geometry and coordinate other state. Use the
workflow APIs above to retain the complete session, including non-KV
slots, tensor carries and output cursors.

The second test takes `history` from the first graph's `a_out`. Given a
destination `InvocationSession`, its ordinary input pairs `feeds` and a
`HostTensorAllocator`, pass the restored value to the graph input `a`.
The destination receives the previous row and appends a new one. The
source still has one row.

```rust
use std::io::{BufWriter, Seek, Write};

let input = destination.shared_state_input("a")?;
let shape = history.history()?;
input.check_exact_kv_import(shape)?;
let mut file = tempfile::tempfile()?;
{
    let mut writer = BufWriter::new(&mut file);
    history.write_kv_rows(&allocator, &mut writer)?;
    writer.flush()?;
}
file.rewind()?;
let restored = input.read_kv_rows(shape, &allocator, &mut file)?;
let result = destination.invoke(&feeds, &[("a", &restored)])?;
```

To cap a file import, replace the `read_kv_rows` line with this check.
It leaves the reader untouched if the destination needs more than 64 MiB.
Use the row forecast even if a live migration of the same history costs
less. A file cannot lend its rows to the destination.

```rust
let cost = input.kv_row_import_footprint(shape)?;
let peak = u128::from(cost.retained_bytes) + u128::from(cost.scratch_bytes);
anyhow::ensure!(peak <= 64 * 1024 * 1024, "KV restore needs {peak} Host bytes");
let restored = input.read_kv_rows_with_limit(shape, &allocator, &mut file, Some(cost))?;
```

The stream contains just the live FP32 rows. Keep the shape, model identity
and integrity checks with the payload if it leaves your process. For
a local transfer, prefer `input.plan_migration(&history)?`. A result of
`None` means the destination can use the original value. Otherwise call
`plan.stage(&allocator)?` to create the destination value. See the
[bounded staging tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke.rs).

### Stream a TensorBundle from a bare graph

Suppose a streaming model returns a `StateValue` called `history`. Its
next invocation expects that bundle on `prior`. Both ends of this example
use the same model and field schema. Use the destination session's input
to validate concrete shapes and allocate the restored fields.

```rust
use std::io::Seek;

let input = destination.shared_state_input("prior")?;
let shapes = history.field_shapes()?;
input.check_bundle_shapes(&shapes)?;
let mut file = tempfile::tempfile()?;
history.write_bundle_fields(&mut file)?;
file.rewind()?;
let restored = input.read_bundle_fields(&shapes, &allocator, &mut file)?;
let result = destination.invoke(&feeds, &[("prior", &restored)])?;
```

`shapes` borrows the source. Copy those dimensions if they must outlive
it. The stream holds only dense Host bytes in schema order. To store it
yourself, record the model and schema version, ordered names and dtypes,
concrete shapes and byte order. Verify them and enforce size and integrity
limits before restoring. A shape check alone cannot distinguish two
same-sized fields swapped in transit. The reader consumes exactly one
bundle and leaves following bytes for the caller.

Saving an append history writes its logical contents without constructing
a second dense tensor. Use a buffered sink for many small steps and flush
before publishing. Restoring needs space for the full dense destination.
If a read fails, discard the partial stream and retry from the beginning.

Run the [append history](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/segments.rs)
and [recurrence, RNG and shape validation](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/bundle.rs)
tests with no downloads. Expect three passing tests.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=checkpoint_streams --test_output=all --nocache_test_results
```

## If it fails

| Symptom | What to check |
| --- | --- |
| Private group or files disabled | Check every group and the load policy on both engines. Choosing `--managed-kv` alone only changes storage. |
| Unsupported format or identity mismatch | Reopen the same workflow with matching graph, weights and input assets. Regenerate older pre-release slot files such as `NXRTWS03` by replaying trusted inputs. The current slot file uses `NXRTWS04`. The package adapter stays at version `"1"`. |
| Slot restore exceeds the limit | Check the [destination cost](#limit-host-memory-for-restoring-slots). Choose a smaller bank or a different store. For a file, rewind and retry with sufficient headroom. |
| Capacity or allocation refused | Check KV row capacity, `context_limit`, file limits and Host headroom. A contiguous store can need a full capacity-sized bank. [Staging bounds](../state/NATIVE_SESSION_STATE.md#managed-packages-with-opaque-slots) depend on the store. |
| Truncated data, checksum mismatch or trailing bytes | Supply one intact file from its first byte. Discard partial output. Retry from the last successful checkpoint. |

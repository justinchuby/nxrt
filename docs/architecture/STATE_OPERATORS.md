# Functional state operators

**Any Model, Anywhere. Keep the core small. Make capabilities composable. Pay only for what you use.**

## Decision C and delivery plan

[The architecture decision](https://github.com/justinchuby/nxrt/issues/4779)
makes a state version a graph value. A management slot can span invocations.
A transaction can publish changes to several slots together. Only the store
knows the physical representation. A plan-local `StateValueId` identifies a
definition in one checked graph. Never use it as a stable slot, a request
handle or a key across graph rewrites.

```text
native opaque graph ports     external tensor ports
  resolve op schemas             prove equivalence
            |                         |
            +------- version edges ---+
                         |
                 provider selection
                    /          \
             native region    tensor lowering
                    \          /
                immutable results
                  /            \
        caller selects     managed transaction
```

Delivery order and acceptance gates

1. [Graph semantics](https://github.com/justinchuby/nxrt/issues/4200).
   Normalize dependencies independently of the source operands. Preserve
   branches, old readers and multiple reads of a single successor. Replace
   the v1 experiment with native opaque input and output ports under a new
   domain revision. Reject obsolete signatures. Save and reload one artifact,
   then compare two invocations, retained forks and explicit exports on a
   direct CPU claim and tensor fallback. Only lower when needed.
2. [Invocation and metadata](https://github.com/justinchuby/nxrt/issues/4788).
   Run the bare graph with weights and caller-provided values alone. Return
   named results without implicit feedback. Explicit in-memory or packaged
   bindings authorize managed execution. Migrate the schema, producers,
   consumers and fixtures together. Keep tensor recurrence on tensor
   bindings. A group declares retention and coordination requirements.
3. [Execution and lifetime](https://github.com/justinchuby/nxrt/issues/4186).
   Coordinate shared resources, pins, completion and publication across
   sessions. Prove each required recovery outcome against live stores.
   Check cancellation and mixed-state recovery against serial execution.
4. [Distribution](https://github.com/justinchuby/nxrt/issues/4788).
   Run and serve the same graph from a self-contained package. Test directory
   and ZIP loading offline, chat and non-language workflows, isolated requests,
   streaming and cancellation. Leave adaptive compression deferred.

Start with [Mobius authoring](MOBIUS_MODELING.md#authoring-native-kv),
[raw invocation](#named-invocation-without-a-manifest) or
[managed packages](#opening-a-managed-package). The
[workload checks](../validation/state-kv/README.md#state-workload-checks)
map each use case to runnable tests and describe what they establish.

## Fixed tensor bundles

One version can carry several values that must advance together. For
example, replacing an LSTM hidden state while retaining an unrelated cell
state produces a pair that the model never computed. A single return edge
keeps both fields together. A random stream belongs in that bundle when it
shares the same lifetime and rollback boundary. Use separate edges for
independent lifetimes.

```text
                   ┌───────────────────────────────────────────┐
prior ─────────────┤ StateReplace(prior, h1, c1, stream1)      ├── next
  │                └──────────────────▲────────────────────────┘
  └─ StateRead ── h0, c0 ── LSTM ────┤
              └── stream0 ─ Philox ───┘
```

In an IR 14+ graph with standard opset 29 and `pkg.nxrt.state`
opset 2, use `opaque(pkg.nxrt.state, TensorBundle)` for the root and each
successor. Both operations declare a versioned UTF-8 `schema` string and
an ordered `fields` list of unique nonempty UTF-8 names. Each field has a
known rank and byte-addressable dtype from the corresponding tensor's
type information. Preserve interior ValueInfo when saving. Every use of
one root must agree on the entire signature. A read returns all fields,
and a replacement consumes the previous version plus all new fields.
Two replacements of the same version produce siblings. Readers of the
parent still see the original values. A write alone never selects feedback.

Fixed here means shape-invariant for the lifetime of a version lineage.
A model can declare symbolic axes such as batch. One initialization can
bind batch 2 and another can bind batch 5. Every successor preserves the
concrete input shapes. For a changed batch, supply a new complete tuple
with the desired lane mapping. Within a graph, reuse the exact same
symbols in all reads and replacements. Invocation checks matching extents
across ordinary inputs and all supplied bundles before dispatch. Across
graphs, the symbol numbers may differ. A one-to-one renaming must preserve
the entire pattern of equalities. For example, [B,H] and [B,H] cannot be
shared with [X,H] and [Y,H] even if X and Y happen to be equal today.

[Mobius](MOBIUS_MODELING.md#authoring-a-fixed-bundle) checks declarations
and cross-component slot compatibility. A shared bundle needs an explicit
initialization policy. `NativeStateGraph::new` retains the source and validated
plan. Calling `lower()` explicitly expands each opaque port in place into
ordered tensor ports and returns their IDs keyed by source version.
For named calls, pass the original graph to `InvocationSession`. It checks
the original ports and prepares a tensor projection when needed.
This named invocation path keeps fixed state in Host memory. A graph can
also [combine fixed fields with KV](#mixed-state-in-one-graph).

For a whole graph whose fixed bundles always advance together, a caller
can opt into `NativeStateGraph::lower_fixed_feedback()`. It pairs every
input with its single exported terminal replacement by source lineage,
then maps each field to the actual tensor boundary indices. This preserves
ordinary output order and works even when two bundles share a schema.
Missing, ambiguous, pass-through or intermediate successors, symbolic
fields and KV guards require a different plan.

### Fixed feedback in raw and managed calls

A workflow may run one recurrent component many times before publishing
a turn. Each step needs the new bank and ordinary results. Only the final
cut needs to survive device teardown or transfer to a sibling session.

```rust
let fixed = SessionResources::from(order)
    .fixed_bundle_feedback(FixedPoolAllocation::OnDemand, capacity, limits, host.clone());
// Use these resources for InvocationSession::new or a package component.
let mut entry = ManagedEntrypoint::default();
entry.components.insert("step", &fixed);
let programs = ManagedWorkflow::open_package_group(path, &[entry], options)?;
```

- The request applies to native graphs with bundle inputs and no KV.
  Use dense checkpoints, static ports, inline constants and a provider
  that accepts exact transfer and a movable instance. Incompatible profiles
  and tensor EPContext policies fail during preparation. Inspect
  `InvocationSession::fixed_feedback()` for the provider, logical state
  bytes and capacity. Its `resident` field reports the current pool, if any.
- All policies compile and check static capacity and cold transfer limits
  at open. Deferred allocation requires a movable factory. An EP without
  one can decline so the next EP can try. Compilation errors stop selection.
  Every bind checks actual storage. A failed bind leaves the factory and
  published cut available for retry.
- `device_inputs` covers all ordinary inputs plus a cold seed.
  `host_staging` covers all ordinary outputs plus the entire successor.
  These limits apply per invocation. Bank capacity is separate. Managed
  workflows use their own Host allocator for results.
- Only an exact match on **every** immutable input snapshot can reuse the
  corresponding bank. Each session keeps weak snapshot identities and at
  most one movable bank across Host cuts. A thread-local snapshot stays
  within a private run. A fork may reuse a replica while the entire tuple
  matches. Without one complete match the receiver uploads all fields.

Choose a private pool lifetime per component with `FixedPoolAllocation`.

|Policy|Allocate|Release|State across components|
|---|---|---|---|
|`Eager`|At open|Explicit park if supported, or drop|Can borrow exact peer banks|
|`OnDemand`|At first use|Explicit park or drop|Can borrow exact peer banks|
|`Scoped`|At the start of each chain|Finish, switch, error or drop|Complete private Host cut|

Use `Scoped` when the individual pools fit but their sum would exceed
the budget. In one frame, consecutive complete replacements by the same
component share a pool. If either endpoint is scoped, switching components
materializes the pending tuple before binding the receiver. A scoped
producer releases its pool at this boundary. The private Host cut becomes
visible only after outer publication. A single raw call owns one chain.
Retained components keep their pools even when a scoped neighbor runs.
Other frames and external device leases have separate lifetimes.

`InvocationSession::invoke` and `BoundInvocation::apply` return exact Host
state after each call. The managed interpreter uses `SlotFrame` to delay
readback across complete replacements of the same logical slot group. Ordinary
results remain available to the interpreter after each complete forward.

```text
committed Host slots
  └─ private frame → seed or exact replica → step → step → step
                                             ↓      ↓      ↓
                                          ordinary provisional results
    Host boundary or finish   → read latest tuple into reserved fields
                              → validate all participants → commit
```

A frame borrows its component map exclusively. It holds at most one pending
tuple and one set of Host destinations, reserved before the first dispatch.
A tensor-only node can run between steps without touching the tuple.

When switching between retained fixed components, match the entire group by logical slot
name, owner and field schema. Graph port names and order may differ. The
receiving EP must accept the immutable bank on the same device. Apply the
field permutation to the empty Host destinations, or reserve fresh ones
if the receiver uses a different allocator. A different group, device or
EP decline takes the Host path. A conflicting owner or schema fails the
call. An allocation or dispatch failure after acceptance aborts the frame
without replay. Partial updates use ordinary per-call execution.

The same rule applies between turns. At a Host boundary a retained fixed writer
prefers its local replica. On a miss it checks the other fixed writers in
the frame for a single exact match in producer slot order. An unrelated
component, a new value with identical bytes or a mixture of two versions
cannot supply that match. Only the caller's Host slots select the version.
The receiver borrows the bank for one forward and reserves its own Host
destinations. Dropping the receiver leaves the producer's replica usable.

Each forward validates its named inputs. Dropping the frame releases its
private bank without reading it.
A failed final transfer aborts the turn before any participant publishes.

```rust
let frame = SlotFrame::new(&mut components, committed.clone());
let (frame, first) = frame.apply("step", &[("x", &x)])?;
let (frame, second) = frame.apply("step", &[("x", first["score"].as_tensor().unwrap())])?;
let candidate = frame.finish()?;
// Publish the candidate and selected outputs together under the outer writer.
```

### Relinquish idle fixed buffers

A long wait between turns should not force a host to choose between
keeping every feedback buffer resident and unloading the model. At an
idle boundary the caller can explicitly relinquish the pools.

```rust
let released = workflow.park_fixed_feedback();
for (component, pool) in released {
    record_pool(component, pool.bank_bytes, pool.staging_bytes);
}
// A later turn supplies the same committed state.
let outputs = workflow.run_tensors(&mut state, inputs)?;
```

`InvocationSession` and `BoundInvocation` return the released pool, if
any. `ManagedComponents` and `ManagedWorkflow` report released pools by
component. Exclusive access excludes an active frame. Components without
a reusable EP factory keep their execution instance. Calling again on a
parked component releases nothing.

Parking drops the execution instance and its replica together. It keeps
the compiled factory, bindings, placement and caller-owned Host snapshots.
The report covers relinquished banks and staging. Consult the governor
for completed reclamation and account separately for compiled programs,
driver allocations and Host results.

Only an invoked component rebinds. The original capacity, state size and
movability checks apply again before dispatch. A failed bind leaves the
factory available for retry. Earlier components may have reacquired their
pools, but the turn publishes nothing. Retry from the same committed cut
after restoring capacity. The usual peer sharing rules apply on resume.

### Direct fixed programs

Use `FixedBundleProgram::select(&source, providers, capacity, &[])` to request
resident feedback from in-process Rust providers. The first provider with
a `fixed_bundle_compiler` triggers a single shared projection. Probe in
caller order. A decline permits another offer. If none accepts, inspect
the declines and reuse the source for an explicit fallback. A compile
error or a buffer limit violation after acceptance ends the attempt.
The session verifies the logical bytes of one state against all the
graph's fixed input fields, even for local execution without checkpoint
bindings. The EP reports physical storage for banks and staging separately.
A size mismatch fails selection before the program can seed or dispatch.

The selected program owns execution resources. The caller owns each
immutable version and publishes through a separate write ticket. Even
identical programs on the same provider cannot exchange a snapshot
implicitly. Use an explicitly shared pin or a named checkpoint to move a
live writer between programs.
An asynchronous submission owns its input and output storage until drained.
Cancellation can revoke publication while a complete forward finishes.
See the [ANE implementation](../../crates/nxrt-ep-ane/README.md#fixed-feedback-on-iosurfaces).

```rust
let owner = BundleOwner::new();
let mut a = InvocationSession::new(graph, weights, providers, &[("prior", owner.clone())])?;
let initial = a.initial_fields("prior", vec![("h", h), ("c", c), ("rng", stream)])?;
let first = a.invoke(&[("x", &x)], &[("prior", &initial)])?;
let next = first.state("next")?.clone();
drop(a);
// b bound "carry" with the same owner and the same ordered schema.
let second = b.invoke(&[("x", &y)], &[("carry", &next)])?;
let independent_copies = second.state("updated")?.export_fields()?;
```

Use `shared_state_input(name)?.bundle_spec()` to inspect the field names,
dtypes and shapes. A new owner with the same schema cannot consume an old
snapshot. Sharing the owner alone cannot override a schema mismatch.
A clone pins one immutable version. Explicit export returns new writable
Host tensors, including a copy of the stream. The caller chooses which
version to consume next.

Choose the initialization policy per slot. Static shapes establish how
much storage a field needs. Only the caller or workflow knows its initial value.

| Workflow declaration | Bare graph equivalent | When to use it |
| --- | --- | --- |
| `initializer: zero` | `session.shared_state_input("prior")?.zeroed_fields(&allocator)?` | Every field has a static shape and the model specifies all-zero bits, such as an initial Scan carry. |
| `initializer: required` | `session.initial_fields("prior", fields)?` | A caller supplies a full snapshot, learned initial state, runtime dimensions or an explicit RNG seed. |
| `initializer: empty` | `session.empty("prior")?` | All consumers prove an empty history with known remaining dimensions. |

Each `start(&[])` creates fresh automatic values using the workflow's
allocator for zeroed fields. Only `required` slots accept overrides via
`ManagedWorkflow::initial_fields` and `start`. Automatic engine startup
rejects those slots. A package creates a fresh owner per slot by default.
Set `ManagedLoadOptions::owners` to the same owner used by a raw session
for an explicit handoff to a required slot.

A single slot trajectory can include calls to KV and fixed-state graphs.
For an earlier cut, retain each overwritten fixed value. A row prefix
cannot restore it. A snapshot limit failure aborts the entire attempt.
The [Native tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/bundle.rs)
cover mixed rollback, a moved archive, branch isolation and owner rejection.

### Reusing a compiled fixed bundle

After the first selection, a caller can cache a `PreparedFixedBundle`
when the EP offers one. This is an in-process object for one exact graph,
weights, precision, device and provider configuration. It can outlive
every execution instance. Keep it scoped to that model and resource
domain. Select again when those inputs change.

```rust,ignore
if let Some(prepared) = first.prepared() {
    drop(first);
    let bindings = [FixedBundleBinding {
        input: "prior", slot: "history", owner: &another_owner,
    }];
    let mut second = prepared.bind(capacity, &bindings)?;
    let head = StateHandle::new(second.seed(&[h, c])?);
}
```

The prepared object carries no checkpoint owner, live state, request
mapping or write authority. Bind each request with its own slots and
owners, or pass an empty list for local use. A local-only preparation
cannot grant Host transfer rights. Rebinding rechecks
capacity and the provider's storage report. Providers can reject a new
capacity if their compiled code depends on it.

When the destination has just one free bank, uploading the input would
leave no room for the next output. Ask the destination to pin the existing
input bank. This keeps the source allocation charged until its last reader
finishes. It creates no independent recovery copy.

```rust,ignore
let current = head.pin()?;
if let Some(shared) = second.try_share(&current)? {
    // For independent futures use shared.fork() instead.
    let moved = second.take_over_replica(&head, &shared)?;
    // Run the next step on second, with moved as the writer.
}
```

Sharing across programs requires the same complete set of logical slots,
owners and compatible schemas. Local input names and slot order may differ.
A missing binding or logical mismatch is an error. The session maps whole
slots by name and preserves schema order inside each slot. For example,
moving a two-field slot ahead of a one-field slot remaps three inputs.

```text
source bank       [ counter | hidden, cell ]
source field          0          1      2
consumer order    [ hidden, cell | counter ]
borrowed field        1      2        0
```

`FixedBundleKernel::share_snapshot` receives the target-to-source
`FeedbackFieldOrder`. Identity requires no mapping allocation. A provider
that supports only identity declines when `order.indices().is_some()`.
For incompatible devices or a physical decline, `try_share` returns
`None` without transferring anything. The caller can budget a named Host
checkpoint transfer. A shared pin keeps any existing Host standby.

ANE can share a completed bank after the producer is dropped. Two
independent compilations may have different operators. Each consumer
checks the original IOSurfaces against its actual input layouts, including
strides and required capacity. A compatible intermediate reader proves
nothing about the next one. Both plans must share physical funding or
both be unmanaged. Compose successive permutations against the original
bank. Only identity order on the same prepared projection can reuse the
allocation-time layout check. Readback and dispatch use the same remapped
surfaces. Fresh successors always use the destination's own order.
The destination maps borrowed surfaces only for that dispatch. Its own
banks keep using cached requests.
Distribution of target-specific files requires a separate artifact format.

### Changing programs on the next committed forward

Use `plan_step` when the new program must execute successfully before it
replaces the current state. Both programs use the same head and the
original reservation covers the transfer and forward. The old program
can still run if the destination fails. Use `take_over_replica` when
moving an idle writer without advancing it.

```rust,ignore
let ticket = head.reserve(&expected)?;
let cancel = ticket.cancellation(); // Can move to a different thread.
let step = destination.plan_step(ticket)?;
let limits = choose_limits(step.transfer())?;
let pending = step.submit(&host, limits, &inputs)?;
let candidate = pending.finish(&mut private_outputs)?;
let committed = candidate.publish()?;
// The caller may now deliver the outputs.
```

|Selected input for B logical bytes|Host staging|New device input payload|Free target banks including successor|
|---|---:|---:|---:|
|Compatible completed bank|0|0|1|
|Host standby retained by the source|0|B|2|
|Fresh Host checkpoint|B|B|2|

The first eligible route wins. All need one execution lane. The default
limits permit only sharing. Fixed banks already have physical funding.
The limits apply to transfer payloads. An EP reporting insufficient
capacity stops work before readback. Actual acquisition remains authoritative.
Reordering uses slot names after checking the complete owner and schema
set. No provider failure triggers another route.

`step.stage` offers the same contract synchronously. A failed or discarded
attempt leaves the head unchanged. The plan, pending submission and
ready step each own the same ticket in turn. Cancellation and retry can
target the same epoch. Keeping the ticket inside the step prevents the
retry from publishing the cancelled result. Before dispatch,
`step.into_ticket()` returns the reservation to try another plan.
On failure or drop, reserve again against the expected version.

Cancellation stops further transfers and prevents publication. A submitted
forward can finish privately. If already cancelled on entry, `finish`
discards the submission without writing outputs. Cancellation can still
race output writes, so release outputs only after `publish` returns the
committed pin. To retain a Host standby, call `candidate.with_host_standby`
before publishing. For the same guard on local steps use `plan_step` on
the original program. Direct program methods leave publication and
matching results to reservations entirely to the caller.

### Recovering without moving the writer first

A device can lose access to a bank even when its layout still looks
shareable. If recovery depends on an independent copy, select it explicitly
instead of probing the old bank. Save the copy while the version is healthy.

```rust,ignore
let saved = current.host_checkpoint(&host, bytes)?;
// Later, after a device failure or an explicit change of placement.
let ticket = head.reserve(saved.version())?;
let step = target.plan_step_from_checkpoint(ticket, &saved)?;
let limits = ResidentTransferLimits { host_staging: 0, device_inputs: bytes };
let ready = step.stage(&host, limits, &inputs, &mut private_outputs)?;
let committed = ready.publish()?;
```

This path checks the named slots and reads only the Host checkpoint.
It needs an input and an output bank. If the target already has a copy
prepared by `replicate`, use `target.plan_step_from_replica(ticket, &copy)`.
A local copy needs only a free output bank and no transfer allowance.
For another device the normal route selection applies to the *selected*
copy, including its own standby or a budgeted readback. Inspect
`step.transfer()` before dispatch. A shared bank can fail with its producer.
The caller must select a copy that survived the failure.

Both paths require the same lineage and epoch as the reservation. A fork
with equal data or a historical checkpoint cannot repair a newer version.
No failed attempt installs an intermediate input or silently tries another
source. To move the writer without running a step, use the idle takeover
operations below.

### Committing a first step across Host and device writers

A saved checkpoint can outlive a device failure. The Host entrypoint
might also fail, for example because its input was rejected. Keep the
current writer until a complete successor is available. This works in
both directions.

```rust,ignore
let ticket = device.reserve(saved.version())?;
let pending = cpu.stage_from_fixed(ticket, &saved, &feeds)?;
// Inspect private outputs or chain another bound invocation with then().
let (host_head, result) = pending.publish_to_host()?;

let ticket = host_head.reserve(result.state.version())?;
let step = target.plan_step_from_host(ticket)?;
let limits = choose_limits(step.transfer())?;
let ready = step.stage(&allocator, limits, &inputs, &mut private_outputs)?;
let (device, committed) = ready.publish_to_fixed()?;
```

The pending step owns the source ticket. Before publication readers see
the old version and other writers are busy. A successful commit retires
all aliases of the source handle, advances the same lineage once and
returns a new typed handle with the exact committed pin. A write receipt
reports that version. Old pins stay readable subject to backing health.
Cancellation, failure or dropping the step leaves the original handle in
place unless independently revoked. Release outputs only after commit.

On Host, the checkpoint must match the ticket's lineage and epoch. The
invocation checks its bound inputs and preserves untouched slots. It
needs no device read or lane. Returning to fixed execution requires the
complete slot group, an upload allowance and two free banks. The program
checks field ownership and layout before upload. Keep using idle takeover
when the goal is to move an existing version without advancing it.

### One commit for a chain of Host and fixed programs

A streaming pipeline can update a recurrent filter on CPU, run several
device forwards, then check the result on CPU. If the last call fails,
the next attempt must start from the filter's original state. Keep the
original write ticket through the whole chain. Each step consumes the
previous private value. No intermediate value is a public version.

```text
committed v ────────────────────────────────────────┬──► committed v+1
    │                                               │
    └─► Host ──upload──► fixed ──share──► fixed ──► Host
          └──────── failure or cancellation ──────► discard, keep v
```

```rust,ignore
let first = filter.stage(head.reserve(expected)?, feeds)?;
let plan = first.plan_fixed(&mut encoder)?;
let limits = choose_limits(plan.transfer())?;
let submitted = plan.submit(&host, limits, &input)?;
let ready = submitted.finish(&mut private_output)?;
let plan = ready.plan_fixed(&mut next)?;
let limits = choose_limits(plan.transfer())?;
let ready = plan.stage(&host, limits, &other_input, &mut other_output)?;
let pending = ready.into_host(&host, readback_limit)?;
let result = pending.then(&mut check, &[], final_feeds)?.publish()?;
```

Each `plan_fixed` rechecks the full group and negotiates that edge.
Admission limits are per transfer. A repeated program may need three
banks when the original committed bank, a private input and a new output
must coexist. A Host-backed attempt can alternate between two free banks.
An admission failure never evicts the committed base. Calling
`into_ticket()` discards **all** private progress and returns the reservation
at its original base.

`into_host` checks the entire logical payload against the limit. It uses
the current candidate's own standby if present, otherwise reads back its
fields. It releases the candidate bank and returns a private Host invocation
with no ordinary outputs. Keep caller-owned device outputs private until
commit. Use `plan_fixed` for a state-only edge with caller-supplied device
feeds. Use `with_fixed` to link ordinary Host outputs into the fixed graph.

For example, a CPU filter can send its frame directly to an encoder along
with a separate calibration input. The CPU checker then consumes the
encoder's features and successor slots. Only the checker's result commits.

```rust,ignore
let first = filter.stage(head.reserve(expected)?, feeds)?;
let bytes = encoder.host_return_bytes()?;
let links = [TensorLink { output: "filtered", input: "frame" }];
let pending = first.with_fixed(
    &mut encoder, &links, &[("calibration", &calibration)],
    |plan, inputs| {
        let limits = choose_limits_for_return(plan.transfer(), bytes)?;
        plan.submit_to_host(&host, limits, inputs)
    },
)?;
let links = [TensorLink { output: "features", input: "observation" }];
let result = pending.finish()?.then(&mut check, &links, final_feeds)?.publish()?;
```

`with_fixed` validates each ordinary input once across links and extra
feeds, then lends the tensors in graph order. A producer can feed several
inputs. The checkpoint upload budget includes the state and every ordinary
input port, including repeated uses. These views borrow existing Host
storage. The EP must finish staging them before submit returns. The
submission can outlive the callback. If an input loses its completion
guarantee during state upload, the forward fails before dispatch.

`stage_to_host` is the synchronous equivalent of submitting and finishing
a private Host result. Named links in either direction require bound
slots and unique, named ordinary ports on that side with static shapes and fixed-width
element types. State successors travel by slot and cannot be linked by
tensor name. The Host allocator reserves all ordinary outputs and all
fields before transfer or dispatch. Budget the larger of the input bridge
and `host_return_bytes()` for Host staging, plus the usual device input
allowance. The bridge reads into the future successor buffers in producer
order. Once upload returns, those buffers can be overwritten in consumer
order. A failed readback drops the entire private result. On success the
Host step can run after the candidate bank is released, still under the
original reservation.

### Link fixed programs while keeping state resident

The next device forward may consume both the previous frame and the
opaque state. Choose the route before submitting the producer.

**Direct device link.** When the next program can borrow every input,
use the same ticket for both forwards and publish once.

```text
                ordinary output → pinned lane → named input
fixed program A                                           fixed program B
                state successor → shared bank → state input
      └────────────── one write ticket ───────────────→ publish
```

```rust,ignore
let first = encoder.plan_step(ticket)?.submit(&host, limits, &inputs)?;
let links = [TensorLink { output: "features", input: "observation" }];
let second = first.then_resident(&mut decoder, &links)?;
let ready = second.finish_named(&host, decoder.host_output_bytes()?)?;
let result = ready.publish()?; // SlotResults<FixedBundleVersion>
```

The returned `result.outputs` contains only the final ordinary tensors.
`result.state` pins the exact committed device version, even if a sibling
immediately advances the writer. For a chain starting from Host slots,
use `ready.publish_to_fixed()?` to receive the new writer and that same
result type. To resume without a device read, call
`ready.with_host_standby(&host, state_bytes)?` before publication.
The extra state copy has its own limit and overlaps the final outputs.

A failed fence, partial readback, or cancelled publication returns no
result. Drop the attempt and retry from the last committed cut. The
caller owns retention of successful responses for later delivery retries.

`then_resident` waits for the producer and rechecks the ticket before
consumer submission. Bind every ordinary input once by name with the
same shape and dtype. Both programs need named, authorized state slots.
The provider must accept the physical layouts and retain both leases
until the consumer retires, even after cancellation. The edge needs no
additional payload storage. Allow a free destination bank and lane
while the producer's bank and lane are pinned. A decline aborts the
attempt. Retry from the committed version using a compatible route.

**Allow a bounded bridge.** If the physical representation is unknown,
supply explicit limits for this edge. The input names, shapes, dtypes
and logical state bindings still have to agree.

```rust,ignore
let first = encoder.plan_step(ticket)?.submit(&host, limits, &inputs)?;
let (second, cost) = first.then_with_fallback(&mut decoder, &links, &host, edge_limits)?;
let version = second.finish(&mut private_outputs)?.publish()?;
```

The producer finishes once. Its state bank and ordinary output lease
have separate lifetimes. Try direct binding first. If the consumer
declines, read ordinary outputs into governed Host tensors and release
the output lane. Reuse the state bank when compatible. Otherwise transfer
the state through an exact checkpoint under the same ticket. Include all
producer outputs in the readback and each consumer input in the upload.
The peak Host payload includes the ordinary outputs **and** any simultaneous
state checkpoint. Admit both limits before reading the first byte.
`cost` reports logical shared, readback, upload and peak staging bytes for
this edge. Device faults, failed submissions, authorization errors and
cancellation terminate the attempt. A consumer that accepts an input
must retain its own leases until retirement.

**Host link.** For extra feeds or explicit Host delivery, use
`stage_for_link` or `submit_for_link` to collect only
the ordinary outputs on Host. The ready step owns the device snapshot
and those private tensors. Its `with_fixed` method binds the next inputs
by name and negotiates state sharing separately. The programs can be
different instances or the same program with enough spare banks.

```text
               ordinary output → Host tensor → named input
fixed program A                                          fixed program B
               state successor → shared bank → state input
      └────────────── one write ticket ───────────────→ publish
```

```rust,ignore
let ordinary = encoder.host_output_bytes()?;
let step = encoder.plan_step(ticket)?;
let limits = allow_transfer_plus_outputs(step.transfer(), ordinary)?;
let ready = step.submit_for_link(&host, limits, &inputs)?.finish()?;
let links = [TensorLink { output: "features", input: "observation" }];
let pending = ready.with_fixed(&mut decoder, &links, &[], |step, views| {
    let limits = choose_limits(step.transfer())?;
    step.submit(&host, limits, views)
})?;
let version = pending.finish(&mut private_outputs)?.publish()?;
```

Budget the producer's ordinary outputs **plus** any simultaneous input
bridge. The consumer borrows those outputs through submission. Its
`ResidentTransfer::Mixed` reports state sharing or readback, peak bridge
bytes and the total upload including every named input. For a 64-byte
shared state and one 32-byte feature, the consumer needs 32 upload bytes
and no state staging. If sharing fails and no standby is available, the
same edge needs 64 bytes of Host staging and 96 upload bytes. An explicit
`with_host_standby` on the ready step allows checkpoint upload without
reading the device again. Admission limits apply per edge. The Host
allocator governs overlapping live payloads across the chain.

Cancellation or an invalid link discards the intermediate. Only the
original ticket can publish. Use `stage_to_host` when the next call needs
Host slots, or `plan_fixed` when no ordinary outputs cross the boundary.

|Original writer|Final private value|Commit|
|---|---|---|
|Host|Host|`publish()` on the original handle|
|Fixed|Fixed|`publish()` on the original handle|
|Host|Fixed|`publish_to_fixed()` returns the new handle and pin|
|Fixed|Host|`publish_to_host()` returns the new handle and results|

Each successful path advances the original lineage once. Only a change of
writer type retires the old handle. A later step cannot publish a failed
attempt's private bank under a replacement reservation.

### Preserve ordinary outputs when a fixed step fails

A completed device write can still lose its publication ticket. For the
last fixed forward, choose how ordinary outputs become visible.

* Use `finish_named` after any ordinary submission, including the last
  consumer of a direct or staged link. The session fences completion,
  checks the ticket and reads only ordinary outputs into private Host
  storage. Supply a byte ceiling for this final readback. The earlier
  edge's staging has already been released.
* Use `stage` or `submit` and `finish` with private scratch when the caller
  already owns disposable buffers. Discard all writes on error or veto.
* Use `stage_preserving` or `submit_preserving` for dense Host output handles
  whose previous values must survive failure. Supply the entire output slice
  in ordinary port order. Each existing tensor specifies its dtype and shape.

```rust,ignore
let step = program.plan_step(head.reserve(expected)?)?;
let pending = step.submit_preserving(&host, limits, &inputs, &mut outputs)?;
let ready = pending.finish()?;
let pin = ready.with_host_standby(&host, checkpoint_limit)?.publish()?;
// outputs now belongs to exactly the version in pin.
```

The step exclusively borrows the handles. It reserves private output
tensors before transfer or launch. Include their logical bytes in
`limits.host_staging` alongside the peak input bridge. For a 32-byte
bridge and two 16-byte outputs, allow 64 bytes. When sharing the input
bank, allow 32 bytes. A retained state checkpoint has its own limit.

Only a successful `publish` or `publish_to_fixed` swaps in the complete set
of handles. No result payload is copied at commit. Existing aliases still
refer to the old storage. This updates replaceable handles, so callers
requiring a stable address must use private scratch. Partial provider
writes, cancellation after completion, failed standby preparation and
abandoned steps leave every old destination unchanged.

### Cancelling a fixed bundle without blocking the caller

Cancelling revokes the right to publish immediately. A device may still be
using both state banks and ordinary I/O. When a caller needs to resume from
a Host standby while that work retires, it can give up the result and
transfer just the wait to its own worker.

```rust,ignore
match pending.cancel_into_drain() {
    Ok(drain) => worker_queue.push(drain),
    Err(local) => local_queue.push(local),
}
```

The managed step cancels before attempting the transfer. Only the worker
drain is `Send`. Neither drain exposes outputs or permits publication.
A thread-affine provider returns a local drain. Both release the writer
and its source pin immediately. Device loans survive until retirement.
For raw program submissions cancel the separate ticket first and call
`pending.try_into_drain()`. On refusal use `discard()` on the raw submission.
The caller chooses the queues, bounds outstanding
work and retains ownership on enqueue failure. NXRT starts no worker.

Poll `drain.wait_timeout(duration)` or `local.wait_timeout(duration)`.
Readiness includes failure. Consume a ready item with `drain.wait()?`
or `local.wait()?` to observe the result. Dropping either item can
block, so do this outside coordinator locks. A timeout leaves ownership
unchanged. If completion remains unknown, keep the item isolated and
budget its storage while admitting replacement work.

### Fixed bundle checkpoints

A program can keep state on device for every step and pay for a Host
copy only at a chosen recovery point. For example, bind a recurrent
model's local input `prior` to the same slot and owner as a CPU invocation.

```rust,ignore
let bindings = [FixedBundleBinding { input: "prior", slot: "pair", owner: &owner }];
let choice = FixedBundleProgram::select(&source, providers, capacity, &bindings)?;
if let Some(mut plan) = choice.program {
    let head = StateHandle::new(plan.seed(&[h, c])?);
    let cut = head.pin()?.host_checkpoint(&host, limit)?;
    let upload = FixedBundleUpload::KeepHost { max_bytes: limit };
    let cpu_head = cut.take_over_fixed(&head)?;
    let step = cpu.run(cpu_head.reserve(cut.version())?, &inputs)?;
    let resumed = plan.take_over_host(&cpu_head, &step.state, upload)?;
    assert_eq!(resumed.version()?, *step.state.version());
}
```

Bind every bundle exactly once. Graph names and port order may change.
The entire slot set, owner identities and ordered field schemas must
match. Only providers promising bit-exact reads and uploads qualify.
Each transfer limit covers the logical field bytes in that direction.
Budget allocator padding, staging and device banks separately.

The session allocates every destination through the supplied Host allocator
before calling the EP. A refusal identifies the zero-based field index
in input and schema order and the complete logical payload. If allocation
or readback fails, all provisional tensors release their backing, including
any fields already written. The caller can retry the same pinned version.
This applies to explicit checkpoints and to preparation of a Host standby.
A fresh checkpoint of a backed version copies the retained fields by slot
name into the requested allocator, even after program reordering. It makes
no provider read. Use `host_standby()` to share the original fields.

Exporting a checkpoint leaves the original writer live. To move directly
to another program, call `other.take_over_checkpoint(&head, &cut, upload)?`
in place of the CPU handoff. Both recovery paths can use a saved Host
copy after device loss, provided it still matches the current version.
The final handoff rechecks the idle head after upload. Success retires
the old handle, preserves pinned reads and keeps the same lineage and
epoch. A failed upload or a competing commit cannot publish stale state.

When a destination can prepare in advance, separate the upload from
the decision to move the writer. A fixed-bank provider can run out of
free banks even when one of them already holds the exact version.

```rust,ignore
let ready = other.replicate(&cut, upload)?;
// The source can still run. Check the version again at handoff.
let moved = other.take_over_replica(&head, &ready)?;
```

The destination program checks its own instance identity. The coordinator
checks the writer's lineage, epoch and current pin, and retires all writer
aliases only if the head is idle. A busy writer can finish or abort. Retry
with the same replica only if its version still matches. A successful move
reuses the existing bank and its Host retention policy. This also works
from a Host head after a round trip without an intervening commit.
The next forward still needs space for its private output.

Use `program.storage()` for allocated bytes and `program.availability()?`
for an optional observation of reusable slots. A free bank still consumes
its allocation. `None` means the provider does not report live capacity.

|Operation|Additional free banks|Free lanes|
|---|---:|---:|
|Move the writer onto a matching replica|0|0|
|Seed or replicate a Host cut|1|0|
|Advance a local base|1|1|
|Upload a new base and immediately advance it|2|1|

For example, with one free bank and one lane, an existing replica can
advance. Uploading a new base would use the last bank and leave no room
for its successor. A caller can keep running on Host or wait for another
bank before transferring. Check `can_seed()` and `can_submit()` separately
for single operations. Neither reserves slots. A cancelled submission
can hold both kinds of lease until drained. ANE scans the pool only on
request and checks ownership again at checkout. Use the completion
fence for retirement and the writer protocol for publication.

When losing the device immediately after a commit must be recoverable,
prepare the Host copy **before** publishing. A later reader can retrieve
it from the head even if the writer lost its reply.

```rust,ignore
let write = head.reserve(&head.version()?)?;
let candidate = plan.submit(write.base().get(), &inputs)?.finish(&mut outputs)?;
write.ensure_active()?;
write.publish(candidate.with_host_standby(&host, limit)?)?;
// Only now expose ordinary outputs. On device loss, inspect the current head.
if let Some(copy) = head.pin()?.host_standby() {
    let cpu_head = copy.take_over_fixed(&head)?;
}
```

Readback failure drops the private candidate. Cancellation can still win
at publication. A successful commit exposes both representations under
one version. Only preparing the standby reads device memory. Retrieving it
requires no device access and retains no device bank. Use the same builder
on a seed to protect epoch zero. Each new computation starts device-only,
so opt in at every required recovery point and budget live copies across
pins. This protects in-process handoff only. An older cut cannot take over
a newer head.

Uploading an existing Host cut gives a separate choice. `KeepHost`
retains the exact immutable slot set without another copy. `DeviceOnly`
allows it to be freed when the last Host owner releases it. Both require
the same upload budget.

### Trying a branch on another device

Use `replicate` to put a candidate on a device while the parent stays
live. For example, a recurrent model can evaluate an alternative on CPU
and upload the selected outcome into a free bank of the parent's program.

```rust,ignore
let (branch, point) = cut.fork_for_promotion();
let candidate = cpu.run(branch.reserve(&branch.version()?)?, &inputs)?;
let chosen = plan.replicate(&candidate.state, upload)?;
let winner = head.reserve(point.parent())?.promote(&point, &chosen)?;
```

The replica pins the selected child epoch even if that child advances.
It grants no write rights. Promotion checks the direct child and parent
epoch, then shares the device bank and any retained Host storage at a
fresh parent epoch. Use `winner.host_standby()` for recovery. The child's
original Host pin still belongs to the child. To continue independently
on the device, call `chosen.fork()` instead of promoting.

When all device banks are occupied, the caller can accept the same CPU
result immediately and continue on Host. Choose this path before uploading
the child. Publication changes the parent's placement and advances its
epoch in one decision.

```rust,ignore
let (branch, point) = cut.fork_for_promotion();
let candidate = cpu.run(branch.reserve(&branch.version()?)?, &inputs)?;
let (host, winner) = head.reserve(point.parent())?
    .promote_to_host(&point, &candidate.state)?;
// The old fixed handle is retired. Continue with host and winner.
```

In the reverse direction, a Host parent can call
`ticket.promote_to_fixed(&point, &device_child)` to share a completed
bank and its optional standby. Neither direction copies state or submits
work. Both require a complete match of slot names, owners and schemas.
A reset on the child can change those bindings, so ancestry alone is
insufficient. Keep the child's original pins and writer independent.
For nested branches accept one direct child at a time, starting at the leaf.
Cancellation or a failed check leaves the parent in its original placement.

### Returning model predictions with state

A classifier can accumulate observations in a bundle and return scores,
a sequence of tensors, or ONNX-ML label maps. Only the bundle successor
feeds the next call. Use `result.output("predictions")?.as_map_sequence()`
for typed map rows and `result.tensor("scores")?` for a tensor. The
[streaming classifier test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/collections.rs)
round-trips string labels and scalar scores through Native CPU. It cancels
one candidate and publishes the first of two retained steps.

Raw results, slot inspection, direct component calls and published slot
outputs use the same `SessionOutput` variants as ordinary inference.
Collection outputs require declared types and the complete projected
graph. Verify element and key types before accepting a candidate.
Inputs remain tensors and opaque states. The executor returns `ZipMap`
as a terminal sequence of maps. Select a row with `maps.at(index)?` after
the call. Tensor workflows can leave collections unbound. Use direct
invocation to read them.

## Appending a tensor field

Some state grows with each observation. Position histories and time-major
features are two examples. Keep the ordinary tensor expression visible
and make the extent change explicit on the replacement.

```text
step [U,D] ───────────┐
prior ─ StateRead ─ [P,D] ─ Concat(axis=0) ─ [P+U,D] ─┬─ other readers
  │                                                  │
  └───────────────────── StateReplace(append_axis=0) ◄─┘
                                  │
                                  ▼
                               successor
```

The optional integer `append_axis` on `StateReplace` authorizes one
single-field transition from a graph input. Use a nonnegative axis.
Resolve the ONNX `Concat` axis against the field rank before comparing
it with `append_axis`. For example, a rank-two coordinate history can
use `Concat(axis=-1)` with `StateReplace(append_axis=1)`. The same
coordinate tensor may also drive the attention score rule.
The operands of standard `Concat` must be the field read from that exact
version followed by a public tensor input. Match the axes, dtype, rank
and every dimension outside the append axis. The previous and successor
lengths use distinct symbols. The successor must still be compatible
with the input schema under symbol renaming.

`NativeSchema::bundle_append` identifies the step and axis. The session
checks the concrete result against the previous length plus the bound
step length before retaining it. This includes discarded results. A
missing attribute keeps the fixed-shape contract. Use one append per
lineage per call and carry its result into the next call. A sibling
append may independently read the same parent.

Use `session.empty("prior")` or declare `initializer: empty` and call
`start(&[])` when no other slot requires a seed. Each bound component
must establish an append on this input with every other axis fixed.
The example above starts at [0,D] for a known D. This determines the
geometry only. The caller still chooses an entrypoint that accepts zero
rows. A read-only binding, an unknown width or a nonempty prefix calls
for `initializer: required` and `initial_fields`. The runtime never
substitutes an empty field for a missing required value.

### Storage-only appends

When every output is a direct append with fixed non-history dimensions,
the IR checks that the proven reads, concatenations and replacements
cover the entire graph. With a configured Host allocator the session
can then skip tensor lowering. The first block owns a contiguous field.
Subsequent writes copy only the step into an immutable linked segment.
The step can be borrowed because the session detaches it before returning.

```text
                         ┌─ step B ── writer 1
base ── step A ── pin ───┤
                         └─ step C ── writer 2 ── tensor reader
                                                    │
                                 temporary Concat(base, A, C)
```

Forks and same-owner handoffs pin the shared prefix. Cancellation drops
the private tail. The last owner releases unshared segments iteratively.
Budget for one allocation and descriptor per nonempty step plus the
retained base. `export_bytes()` counts logical payload only. An explicit
export or a migration assembles a contiguous field in the destination.
A tensor consumer assembles it once per distinct snapshot per call.
Non-leading append axes preserve ONNX Concat order within each outer lane.

An ordinary output, other computation or unresolved non-history dimension
keeps the tensor graph and its Concat. A paged reader can borrow its
result before publication. Once all readers finish, a private result with
one destination can move into the retained bundle. Shared and public
results require independent storage. In either path, whole-invocation
recovery pins the previous version. An [interior cut](#selecting-rows-inside-one-invocation)
requires a synchronized row decision across every writer. Append alone
grants no bounded retention or right to evict.

See [Mobius construction](MOBIUS_MODELING.md#appending-observations),
[segment and allocation tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/segments.rs)
and [position consumers](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/coordinates.rs).

## Mixed state in one graph

State edges identify immutable versions. Ordinary tensor edges carry
data between operations. A single logical step can depend on both.

```text
prior ── StateRead ── last ──────┐
                └──── context ───┼─────────────────┐
history ──────────────────── KVAppend ── extended ── KVAttention ── y
x ───────────────────────────────┘                                 │
prior, x ─────────────────────────────────────────── StateReplace ◄─┘
                                                           └───── next
```

Bind one owner per opaque port. Only KV inputs have capacity limits.
The application decides whether to retain, publish or discard a result.
Bind both outputs to slots under one ticket for atomic publication.

```rust
let owners: [(&str, StateOwner); 2] = [
    ("history", KvOwner::dense(4096.try_into()?).into()),
    ("prior", BundleOwner::new().into()),
];
let raw = InvocationSession::new(graph, weights, providers, &owners)?;
let history = raw.empty("history")?;
let carry = raw.initial_fields("prior", vec![("context", context), ("last", last)])?;
let head = StateSlots::start(&[("history", history), ("carry", carry)])?;
let mut step = raw.bind_slots(&[
    SlotBinding { slot: "history", input: "history", successor: Some("extended") },
    SlotBinding { slot: "carry", input: "prior", successor: Some("next") },
])?;
let committed = step.run(head.reserve(&head.version()?)?, &feeds)?;
```

`NativeStateGraph` checks both families against the same dependency order.
Direct reads of incoming fixed fields can supply Q, K or V because the
session verifies the complete input tuple. The KV plan binds each row
from its actual source input and field index. This proof does not extend to
an arbitrary internal tensor or a read after a computed replacement.
The latter still needs a proof of its actual dimensions.

An EP that implements KV alone cannot claim the whole mixed graph.
`NativeStateGraph::partition_kv_rows` can prove a smaller, complete region.
The session owns the tuple operations. Each EP region covers all readers
of one version and its optional append. Each region preserves the source graph
IDs and operand proofs. The original plan checks the invocation as a whole.

```text
prior ── StateRead ──► Q, K ──┐
input ─────────────────► V ────┼──► KVAppend + KVAttention ──► extended
history ───────────────────────┘              │
                                           context ──────────► optional output
                                              │
prior, input ─────────────────────────────────┴──► StateReplace ──► next
                                                    │
                                     publish extended and next together
```

The session resolves each replacement field at preparation time to a
public input, an incoming tuple field, a projected row or a reader result. A context can
remain internal. Unrelated fields such as a scalar can pass through
without becoming row operands. A compatible paged store borrows the old
history and stages one private append. Retained tuple fields need their
own storage. Any failure discards all candidates.

For dynamic graphs, including graphs with only opaque inputs, the
[bound row counts](#paged-chunks) determine whether the invocation can
use pages directly. A call outside the negotiated profile builds a
cached tensor projection and can transfer the complete history.
A tensor operation such as negating a context before replacement can run
after the private append without materializing the history.

A row cut cannot reconstruct a replaced tuple. Even when all K and V
rows come from public feeds, use whole-call recovery for a coupled
replacement. See the [mixed graph tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/mixed.rs)
for cancellation, capacity errors, explicit handoff and archive replay.

## Named invocation without a manifest

Share immutable weights independently of state ownership. Pass an
`ExecutionProviderOrder` for independent execution, or reuse one configuration
across ordinary graphs, native invocations and recognized tensor graphs.

```rust,ignore
let group = SharedWeightGroup::new("siblings");
let resources = SessionResources::from(order).weight_sharing_group(&group);
let encoder = resources.builder().model_graph(graph, weights).build()?;
let first = InvocationSession::new(native, store, resources.clone(), &owners)?;
let second = InvocationSession::from_tensor_kv(tensor, other_store, resources, &bindings)?;
```

Each built tensor session joins the group for its own lifetime. Input
projections and output consumers can reuse a tied matrix. A row-only graph
with no tensor stages needs no weight registration. A width fallback joins
on first preparation and releases its registration if validation fails.
The group handle selects the sharing scope. A matching label, EP order or
weight digest grants no access to another invocation's state.

Bind each state projection and tensor stage to its ordered source ports.
Session I/O metadata precedes private provider rewrites. Check the prepared
graph too, before dispatch. A provider can allocate new graph-local IDs,
but exchanging two like-shaped outputs can silently publish keys as values.
Preserve names, order, tensor types and known ranks, reject conflicting
static dimensions and retain the original invocation guards. The
[boundary tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/provenance.rs)
also exercise a failed lazy projection. The previous row plan and caller's
version remain usable without touching the store.

For a compiled tensor stage, the host can [select an embedded wrapper](../genai/MODEL_PACKAGE.md)
against the original graph. Check its ordered ports, symbolic equalities and
provider compatibility before dispatch. Preserve varying axes and the caller's
resource group. Only immutable compiled resources can be reused this way.
Each session still binds its own feedback and each writer still needs a ticket.
An artifact grants no access to a live version or authority to publish it.

The immutable external mapping owns the digest of each typed weight
span. Offset, byte length, dtype and dimensions identify a span within
that mapping. The first caller computes the full digest. Concurrent
consumers of the same span wait for that one read. Different spans can
progress independently. Dropping the last mapping owner frees its digest
index. A new mapping at the same path starts empty.

The same identity serves package checkpoint binding, stage preparation
and `nxrt_session::compute_model_fingerprint`. Joining a
`SharedWeightGroup` controls sharing of runtime resources. Its lifetime
does not extend the digest cache for a retired mapping.

`SessionResources::ep_context_resolver` applies to each actual tensor stage.
Keep the host's package index alive until that stage is needed. A native row
can finish before the first lookup. On a later width decline, lower the
admitted source, match the effective tensor graph and weights, then restore
or plan that stage. Use `nxrt_session::compute_stage_fingerprint` at warmup.
The [package resolver](../genai/MODEL_PACKAGE.md#binding-embedded-epcontext-wrappers)
checks the host's `PreparedProfile`, including state semantics and capacity.
It uses `compute_stage_fingerprint_if` to reject unrelated graphs before
reading initializer contents. A candidate still needs the exact weight
identity from the same ordered slots as warmup. A host can also
[seed a provider file cache](../genai/MODEL_PACKAGE.md#seeding-a-provider-file-cache)
at this point and retain source planning. Install the stage only
after all signature and state checks.
Failure leaves the row path and its original graph available for retry.

ONNX serializes repeated anonymous dimensions as independent unknowns.
Give K and V the same fresh length name at each cut. Keep the next cut
distinct and reuse unknown geometry across the lineage. A wrapper that
splits a required equality during inference must be recompiled with a
compatible boundary. The runtime still checks the actual append length.

An explicit checkpoint must cover every advancing cursor. The prepared
tensor projection, guarded KV session and tensor feedback binding check
the provider's logical state inventory before the first call. A seeded
`RandomUniformLike` can still advance independently of an explicit Philox
stream. Expose that progression as graph data for replay, or use ordinary
execution if the caller does not need rollback.

For an ordinary tensor graph, the selected executor asks the EP which
nodes carry implicit state. A flat graph with a complete empty inventory
needs no state scope or registry. A kernel that later requests mutable
state fails compilation. An unknown inventory cannot certify replay,
and a nested graph retains its lexical scopes even for untaken branches.
The [classifier test](../../crates/nxrt-executor/src/selected/tests/stateless.rs)
checks zero heap allocations during Native CPU state admission and
inventory visits. Tensor buffers and kernel compilation are outside that
measurement.

For KV, a caller that owns the loop supplies one `KvOwner` per history input.
Use the same authority for the same logical resource in compatible
sessions. Giving two owners the same dimensions or the same allocator
does not authorize handoff. Cloning an owner grants compatibility but
does not give anyone a live value. Only the caller chooses which version
to supply next.

```rust
let (graph, weights) = nxrt_loader::load_model_ir_with_weights(
    "step.onnx", &Default::default(),
)?;
// providers is a caller-selected ExecutionProviderOrder.
let owner = KvOwner::dense(4096.try_into()?);
let mut session = InvocationSession::new(
    graph, weights, providers, &[("history", owner.clone())],
)?;
let initial = session.empty("history")?;
let first = session.invoke(&prompt, &[("history", &initial)])?;
let prefix = first.state("next")?.clone();
drop(first);
let a = session.invoke(&left, &[("history", &prefix)])?;
let b = session.invoke(&right, &[("history", &prefix)])?;
let context = a.tensor("context")?;
let [k, v] = b.state("next")?.export()?;
```

Use `inputs()` and `outputs()` to inspect original names and types. For
KVCache, inspect the qualified opaque type, caller limit and inferred
logical dimensions. Inspect `constraints.empty_history()` on `StateRequirements::Kv` before allocating.

| Result | Action |
|---|---|
| `Ok(history)` | The graph proves all logical dimensions. Request `empty` explicitly. |
| `Err(KvEmptyError::NeedsDimensions)` | Supply the concrete geometry via `empty_with` or import an FP32 pair with `initial`. |
| `Err(KvEmptyError::NeedsRows)` | An operation reads the original input. Supply a nonempty history, even when some dimensions are unknown. |
| `Err(KvEmptyError::NeedsFullBank(n))` | An indexed write addresses the original bank. [Initialize or restore all n rows](../state/STATEFUL_INFERENCE.md#initialize-or-restore-a-fixed-kv-bank). |

For shared inputs, call `shared_state_input` on each session and combine
them with `intersect`. Inspect the resulting `kv_requirements()?` before importing
one value. KV heads must divide every known query head count. Readers
with six and four heads permit one or two KV heads. Adding a reader with
five heads forces one. Dynamic query counts are checked on each call.
A writer can start empty even when another session requires actual rows
for its first read.

Inspect `KvRequirements::rows` on the graph input. A raw
`recognize_kv` plan exposes the same requirements through
`plan.requirements(binding.past[0])`. `KvInputRows::Any` permits zero
rows, `NonEmpty` needs existing history and `Full(n)` requires the complete
bank for a direct indexed write. `validate_history` checks these conditions
and logical geometry. Each invocation still binds the actual port shapes,
symbolic equalities, visibility and indices. For example, if only V
declares the update length, that length also constrains K.

Within a graph, a reader of the original version cannot relax a full-bank
write. Across entrypoints, initialization may use any compatible first
call. Two fixed writers retain their full-bank requirement. Sharing with
an appender may allow an empty seed, but the indexed writer still needs
the full result when selected. A write to a later version constrains that
version at dispatch.

A read-only call
returns ordinary outputs without a dummy successor. `StateValue` pins
the backing after its producer is gone. `export` returns independent
Host tensors. No version is published by `invoke`.

Call `value.export_bytes()?` or `workflow_state.export_bytes(slot)?` to
size one explicit Host export before materializing it. The query sums
the actual field extents for a bundle. A KV export contains
`B × Hkv × length × (Dk + Dv) × 4` bytes, independent of page capacity.
The count excludes padding, field names, allocator overhead and provider
scratch. It says nothing about device traffic or peak resident memory.

Choose the Host allocator before reading a stored value. `StateValue::export_in`
uses the supplied authority for both tensors. Plain `export` keeps dense
fields on their original allocators and uses standalone Host memory for
an explicit stored-value export. A raw `InvocationSession` stages state
through the first Host-accessible provider in its execution order.
Set `session.set_state_allocator(allocator)` to override that choice or
to provide Host staging for a device-only order. Direct row execution
needs no Host projection.

For a TensorBundle, `StateValue::export_fields_in` copies every field
through the supplied allocator. A segmented history is assembled directly
in its final tensor. Plain `export_fields` uses each dense field's original
allocator or the last segment's allocator. If a later allocation fails
during export, migration or zero initialization, earlier fields of that
bundle release their backing immediately.

Managed workflows bind their Host allocator to every opaque session.
Forks keep the original export authority. Installing a handoff switches
future KV and bundle exports to the destination allocator even when both
workflows share the same backing. A refused export leaves the committed
version available for retry.

For a tensor export the session allocates all requested fields before calling
`StoredKv::export_into`. Check the pinned geometry, then use
`KvExport::head_mut(batch, head)` to fill each head in little-endian FP32.
The result is `[Option<&mut [u8]>; 2]` in K, V order. Skip `None` before
accessing the corresponding storage. A present empty slice represents zero
rows. Explicit exports, transfers and checkpoints still request both fields.
The slices cover only `rows()`, starting at offset zero.
Never assume adjacent heads are packed together. A dense Host destination
takes ownership of the completed tensors. A store may instead lend its
own private backing for the duration of the export.

Cloning a value pins its immutable contents. A tensor projection borrows
dense fields and exports each distinct stored snapshot once per call.
Two inputs bound to clones can therefore share a read-only projection
and still produce distinct successors. A later call exports again.
[The storage test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/multiple.rs)
counts a single 16-byte payload for two inputs sharing a one-row parent,
then two 48-byte payloads for their three-row children. Each explicit
caller export still returns an independent writable copy.

Before any history export, `StoredKv::check_projected_growth` can reject a
retained tensor successor that must grow. The default allows the attempt.
For a paged store, growth that fits in the unoccupied tail can proceed
even when there are no free pages. Growth past that boundary or into a
pinned row needs a private page. If no hot page is free and the pool's
own grant plus one growth page exceeds its tier ceiling, the store
rejects that call before dispatch. The check leaves other holders and reclaim callbacks alone.
A free page, an unknown ceiling or pressure from another holder leaves the
decision to actual allocation. This check grants no capacity. The import
still validates the result, reserves storage and can fail atomically.
Unchanged inputs and discarded siblings need no new backing.

When a tensor result grows a stored FP32 history, the store may reuse
unchanged rows. `StoredKv::try_extend` gets a `ProjectedKv` for the exact
source snapshot. Its `verified_prefix` compares the original Host feed
and the returned K and V bit for bit across all heads and lanes, using
each tensor's own stride. Only stores with exact export qualify.

The paged store calls `verified_prefix_or(old_length, complete_rows)`.
Each lane must match through the last complete page. The remaining
rows can also be reused if every lane matches through the old length.
A changed K tail still requires checking the complete V prefix. A
difference in any required row sends the whole result to ordinary import.

Under the exclusive write loan the store rechecks `row_tail_capacity`.
Another writer can take the space between export and publication.
If the tail changed or is occupied, fork at the last complete page and
write the remaining rows from the result. Otherwise fork at the old
length and write only the new rows. A zero cut uses ordinary import.

The contiguous store verifies the entire old length and takes an exclusive write loan.
If no pin extends past that length, copy just the suffix of each head
and pin the new length before unlocking. An empty parent needs no comparison
and receives the whole result. A longer pinned sibling, a busy bank or a
prefix mismatch requires an independent import. A failed private write
rolls back without retry. Physical sharing grants no extra recovery cuts.
Tensor execution still materializes the history, and verification reads
the proposed shared prefix.

The [external weight examples](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/weights.rs)
load only an ONNX file and its relative weight file. One graph uses
ordinary tensor inference. Another compares independent calls with
in-memory slot publication on two forks. The [branch test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/branch.rs)
runs identical ONNX bytes through the raw loader and a relocated package,
crossing direct CPU and tensor execution. It checks both attention readers
against FP64 and exports both histories after each step.

```text
     typed bindings + caller-owned retained history
                           |
             original plan checks shapes, capacity,
                 masks and each successor length
                    /                   \
       claimed rows                  tensor provider
         private page fork       map opaque ports to K,V
          shared readers           execute and import
                    \                   /
                named outputs and immutable versions
```

For page-backed execution use `KvOwner::with_store(limit, store)` with
an `Arc<PagedKvStore>`. Each store currently supports a single layer
and batch one with FP32 rows. One graph can use several such histories.
A complete compatible claim uses the existing EP row compiler. It appends into a private fork, without
exporting the parent. The first dynamic call outside the direct profile
builds and caches a tensor projection. Later compatible calls can still
take the direct path. `row_provider()` and `has_tensor_projection()` distinguish
these capabilities. A declined claim, an uncovered graph or an explicit
dense owner uses tensor execution. This can materialize full histories.
A failed dispatch or allocation returns an error and drops the candidate.
It cannot trigger another execution or change a retained value.

#### Contiguous Host rows

For a bounded history with infrequent branches, the same row program
can append directly into a [contiguous bank](../../crates/nxrt-engine/src/native_decode/contiguous_kv.rs).
Use a Host memory governor and a holder for the caller's KV budget.

```rust,ignore
let store = ContiguousKvStore::new(capacity, governor, holder);
let owner = store.owner();
let prefill = InvocationSession::new(prefill_graph, weights.clone(), cpu()?,
    &[("history", owner.clone())])?;
let decode = InvocationSession::new(decode_graph, weights, cpu()?,
    &[("history", owner)])?;
```

Each `owner()` creates an independent authority. Clone one owner to
authorize sharing. `KvOwner::dense` still selects the tensor reference path.

A new bank reserves `4 × heads × capacity × (Dk + Dv)` Host bytes before
allocation, even for an empty history. Each head has a contiguous range.
Only the pinned length is visible. The provider sees logical rows and
cannot access the unused tail. One bank supports a single FP32 batch lane.

```text
checkpoint  [ A B C ]               visible through C
successor   [ A B C D E ]           same bank, private append
branch      [ A B C X ]             second bank if D or E is still pinned
```

An append takes an exclusive loan. A competing loan returns an error
without waiting. Keep every pin until its last use. If a longer version is
live, funding a new bank must succeed before copying the selected prefix.
Dropping the last longer pin makes the tail reusable. A failed dispatch
leaves any unpinned tail hidden until overwritten. Explicit export allocates
only the logical K and V tensors. Prefer pages for many divergent branches.

The [32K test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/projected/traffic.rs)
reloads one opaque graph and compares the contiguous and paged CPU programs
with tensor lowering over three successive calls. It checks context,
logits, selected score and exported KV. Both direct programs report row
reads separately from prefix copies. Neither exports or reimports the
history during the call. The allocation probe observes Rust requests on
the calling thread only. Each request is smaller than one history field,
and after preparation the sum is also smaller. This excludes feed creation,
explicit inspection, other threads and provider-internal foreign allocators.

The [executable examples](../../crates/nxrt-engine/tests/state_kv_pages/invoke.rs)
cover different session lifetimes, paged forks, a tensor-only provider,
alternating dynamic chunk sizes, nonzero read-only inputs and page limits.
Ordinary tensor-only applications continue using `InferenceSession::run`.

### Paged chunks

The store and the selected EP must both opt into multi-row calls through
`KvRowStore::supports_chunks` and `ExecutionProvider::supports_kv_chunks`.
Each batch-one append writes a positive number of rows W. Every reader
chooses its own positive query count U. Only K and V of the same write
must agree on W. Check the fixed extents before compiling a region and
all dynamic extents before staging any write. A dynamic graph can keep a
singleton claim alongside a lazy tensor plan if a participant declines chunks.

```text
                     incoming version with P rows
                         /                \
              borrow P keys          append W rows once
                      |                   |
                U queries          borrow P+W keys
                                     /          \
                              1 query          3 queries
                             [1,H,1,Dv]       [1,H,3,Dv]
```

Both successor readers see the same complete version. They can share a
single padding row of length P+W. Each aligns its own final query with
its last valid key. Its context and optional log normalizer keep that
reader's query axis. For example, the [shared mask test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/scores/normalizer.rs)
uses four Boolean values across two heads and readers of length one and
three. The readers share a single store borrow. No query grid is needed.

Rows arrive in head-major order. The page store reuses at most one
token of staging space for reordering. It retires the private sequence
on failure, including a page allocation failure partway through the block.
No internal history export is needed. The CPU EP shares score scratch
across queries and heads. An unrestricted query can see the entire block.
Use [implicit visibility](#implicit-visibility) to restrict reads without a mask feed.
A read failure cannot publish a partial update or trigger tensor replay.

A logical version pins the rows it exposes. In a pool dedicated to
length-bounded readers, `PagedKvCache::begin_row_append` can reserve
the first unused row of a shared page while holding the exclusive cache
borrow. The offset must equal the page's initialized row count. A
conflicting writer detaches before touching data. Finishing publishes
the row only after all layers write. Dropping a reservation leaves the
old lengths intact, and the next writer initializes every layer again.
A fork at the source's current cut can trim an abandoned suffix when
the source and new fork are the only references to that page.

Keep `begin_token` for pools with whole-page snapshots, device replicas
or consumers that inspect padding. They need stable physical contents.
Indexed rewrites still detach shared pages. Tensor fallback can also
extend a shared tail after verifying all its visible rows bit for bit.
See [branch budgeting](../genai/WORKFLOW_CHECKPOINTS.md#budget-for-concurrent-branches).

The [handoff and pressure tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke.rs)
drop a fixed prefill session, fork on a partial page in a different
single-row session, and exhaust a leased pool before retrying.
The [mixed reads](../../crates/nxrt-engine/tests/state_kv_pages/invoke/borrow.rs)
check distinct visibility rows on an immutable bank, the old history and
its private successor. The [three-layer test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/stack/embedded.rs)
alternates recognized tensor and native sessions and counts transfers at
the store boundary.

For raw invocations, sample `PagedKvStore::invocation_bytes_read()` before
and after a synchronous call on an isolated pool. It counts FP32 bytes
lent to the provider, including repeated reads by different heads. Each
loan contributes once on return, even if a later stage fails. Concurrent
calls sharing the pool contribute to the same cumulative counter. Other
staging APIs report their own `bytes_read`. Track page copies separately
with `KvTelemetry::page_traffic()`. The
[32K decode check](../validation/state-kv/README.md#paged-decode-at-a-32k-boundary)
also observes allocator requests during the whole invocation.

### Sharing a history with a standard ONNX graph

Suppose one session appends to an opaque KVCache and another model exposes
two past inputs and two present outputs. The caller can reuse the same
immutable value in both sessions. Resolve the four IDs on the loaded tensor
graph, supply them in K,V order, and clone the owner used by the first session.
The caller must establish compatible model semantics, including head order,
position conventions and the meaning of each layer.

```rust,ignore
let mut reader = InvocationSession::from_tensor_kv(
    graph, weights, providers,
    &[TensorKvBinding {
        input: "history",
        past: [past_k, past_v],
        present: Some(("updated", [next_k, next_v])),
        owner: owner.clone(),
    }],
)?;
let result = reader.invoke(&tensor_feeds, &[("history", prior.state("cache")?)])?;
let next = result.state("updated")?;
```

The logical name takes the position of K in each public signature. V is
part of that same state even when it precedes K or other outputs intervene.
All remaining tensors keep their original names and relative order. Use
`present: None` to borrow a proven read-only bank. Use `bind_slots` for
publication, including a fork or an accepted prefix of a direct append.

```text
opaque input   -> native admission  ─┐
                                    ├─ logical versions + guards -> row program if proven
declared pair  -> tensor recognition ┘                          └-> full tensor execution
```

Both paths validate concrete lengths, masks, symbols and capacity before a
write. Recognition carries scale, softcap, Boolean masks, additive bias and
optional score outputs. Causal and windowed reads require a proven alignment.

For [forwarded history and present outputs](../state/STATEFUL_INFERENCE.md#bind-a-model-that-renames-its-present-outputs),
distinguish the producer of a version from the ports that expose it.
Follow each history field through standard unary, attribute-free
`Identity` nodes with matching FP32 shapes and symbols. Prove the writer
against the bound past pair. A pass-through, swapped lanes, a cast or a
reshape cannot establish that transition.

The effect plan uses the public K,V pair for every use of that version.
An internal reader and a full-length expression on an exported field
therefore agree even when their tensor IDs differ. On fused append only
the past inputs carry history. The new rows remain ordinary operands.
The row partition accounts for the original writer and shared helpers
once. Tensor execution retains the source graph when another output needs
an intermediate. No output renaming or graph rewrite is required.

An explicit [ONNX softmax precision](https://onnx.ai/onnx/operators/onnx__Attention.html)
is a computation requirement independent of K/V storage. For FP32 rows,
`softmax_precision=1` requests FLOAT and leaves the logical plan unchanged.
Native `KVAttention` can omit that redundant cast on export. A different
requested precision blocks FP32 row recognition and CPU log-normalizer
fusion. Keep the original standard graph for a capable provider. The native
FP32 schema rejects the unsupported request before dispatch.

For standard ONNX Attention, omitted trailing slots and explicit empty
slots have identical meaning. Match by position within seven inputs and
four outputs. Never compact holes or rewrite the source graph. Validate
`qk_matmul_output_mode` even when no fourth output is requested. In that
case the mode has no effect and the reader needs no score tensor. Native
`KVAttention` still requires a score output when the mode is specified.

Query position belongs to the reader. For U queries over L stored keys,
the first query position and valid key count are independent. Intersect
the causal or sliding window at position `first + i` with the valid
interval and explicit mask.

|Reader|First query|Valid keys|
|---|---:|---:|
|Native KVAttention without lengths|L − U|L|
|Native KVAttention with prefix N|N − U|N|
|[Standard Attention](https://onnx.ai/onnx/operators/onnx__Attention.html) with P past keys and T new keys|P|P + T|
|Standard Attention with neither past nor lengths|0|L|
|Standard Attention with nonpad length N|N − U|N|

For example, one past value 2 and two new values 4 and 12 give a
single causal query with uniform scores a context of 3. All three values
survive. Reading the concatenated bank with no past or length inputs gives
2, while an end-aligned native read gives 6. Equal query and step widths
let a fused reader use the native end alignment. Recheck shared symbols
when binding. No position rule can shorten the published history.

#### Express full lengths in standard ONNX

Native input four is the optional INT64 graph input `nonpad_kv_seqlen[B]`.
Omit slot three with an empty name when no mask is needed. Export maps
this to standard input seven, including on noncausal reads. Both ingress
paths record `KvAlignment::External` on that reader. The seventh standard
input can provide a frontier in two ways.

- `Expand(Shape(K, 2:3), Shape(K, 0:1))` proves the entire key is valid.
  The row proof can absorb the private shape computation.
- A public INT64 `nonpad_kv_seqlen[B]` supplies a valid prefix per lane.
  Keep its graph edge on each read. Recheck values against that version
  on every binding, even when shapes are unchanged. Other computed lengths
  still require the original tensor operators.

For a standard reader without past inputs, binding checks the batch
axis across Q, K and V and the history axis across K and V. Derive B
from any of these three inputs and L from either field of the observed
version. A different version with the same declared length cannot prove
this frontier. For K of shape `[B,Hkv,L,D]`, use immutable scalar indices
and one-element INT64 axes.

```text
shape   = Shape(K)
length  = Gather(shape, -2)           # scalar L
batch   = Unsqueeze(Gather(shape, 0), [0])   # vector [B]
lengths = Expand(length, batch)       # B copies of L
y       = Attention(Q, K, V, "", "", "", lengths, is_causal=1)
```

When the key batch is statically one, `Shape(V, start=2, end=3)` or a
vector gather of the same axis already supplies the entire length vector.
A scalar still needs `Expand`. For a symbolic batch, keep the expansion
even if the first invocation has only one lane.

`Expand` accepts a scalar or a one-element vector as data. Its shape
input and each `Concat` operand for a [mask grid](#broadcast-masks-in-row-plans)
require vectors. Use `Unsqueeze(length, [-1])` to reuse that scalar in a
grid. A vector index such as `Gather(shape, [-2])` gives a vector directly.
For a scalar range limit, `Squeeze(Shape(K, 2:3), [0])` also works.
Keep indices and axes as inline constants outside graph inputs.
Exposing a shape result prevents the whole row program from dropping it.
See the [CPU walkthrough](../state/STATEFUL_INFERENCE.md#read-a-paged-history-from-onnx-attention).

For a prefix N and U queries, query i aligns to N − U + i, which can
be negative. Intersect its window with [0, N) and any explicit mask. Keep
the original key axis for addressing that mask. A zero prefix yields empty
rows. The length controls visibility only. It never changes the history
length, commit cursor, or another reader's alignment.

The CPU tensor kernel validates the same interval `0..=L` for every lane
before computing the context. It borrows an aligned, contiguous INT64
vector directly. Only private `StorageAttention` also accepts INT32 lengths.
For a block of queries, the longest valid prefix gives an upper bound
on the keys needed by every lane. Shorter lanes still apply their own
padding, causal alignment and mask. No separate per-lane offset or padding
array is needed.

Probe `KvReaderOptions::alignment` for every reader. Direct FP32 rows
consume `KvRowMask::ValidLength` as one borrowed INT64 per lane and
expose signed `KvQueryRow::query_start` and checked `valid_keys` to
the kernel. `AttentionWindow::reader_range` intersects these with the
reader's window without allocating a grid. Compiled replicas share
projected pages across readers and rebase each distinct length control
to the first projected page. Preserve the query origin in the private graph.

* At key zero, use standard Attention's causal and window attributes without
  a length input. A length would move the query origin. If the window fits
  within the guaranteed live keys, no extra mask is needed. A staged mask
  or bias row can also hide unused slots directly.
* With a possibly short bank, share one INT32 projected length per lane.
  Build one Boolean padding row across the key axis. A three-query and a
  ten-query reader can use that same row. Only the original score operand
  can require additional head or query axes.
* A chunk predicate can skip the first page. In that case retain explicit
  rebased endpoints, one or two INT32 values per query. A provider running
  this decomposition literally can still materialize the predicate.

For two causal queries over 48 live keys in 16-key pages, only the first
two keys need copying. The [replica tests](../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/lengths.rs)
check a 324-byte binding budget with one KV head, two query heads and
width two. This includes one 256-byte FP32 page, four table bytes and 64
bytes of Q and context. It excludes provider workspace.

An EP may consume a row or a chunk from a closed append and its readers
without exporting the history. An extra tensor user of K or V requires
full tensor execution. That path retains the original ONNX operators, including
fused Attention, and gathers the two resulting lanes by their declared roles.
An ambiguous declaration or a direct export of an unbound state lane fails
admission. Use [ordinary tensor feedback](#two-graph-entry-points) when the
caller needs those individual projections. Ordinary loading never selects
this calling convention by name or by metadata.

### Borrowing paged histories

A decoder can read a fixed encoder bank for every generated token. Requiring
an append would change the bank. Exporting the entire bank to run one query
would move the same data on every call. Instead, group Attention readers by
the exact version they observe.

```text
encoder  ──── borrow ─────────────────────────► cross attention
parent   ─┬── borrow ─────────────────────────► old context
          ├── private append A ── read A ─────► context A, successor A
          └── private append B ── read B ─────► context B, successor B
```

The [mixed read/write fixture](../../crates/nxrt-engine/tests/state_kv_pages/invoke/borrow.rs)
runs both calling conventions with an encoder bank at capacity. A borrow
uses the committed rows without a fork, append or state output. Its mask
spans P positions. An append reads its private P+1 version. Siblings each
start from the parent, and neither child can advance the other. The caller
chooses what to retain. A failed dispatch releases any private children.

For a read-only slot, bind `successor: None`. Use `BoundInvocation::read`
with a pin for an entirely read-only graph. For a mixed graph, stage as
usual and publish only the declared writes. An empty bank cannot serve a
reader. A multi-row invocation can still require full tensor execution.

Multiple sessions can read the same committed bank concurrently. Each
[reader](../../crates/nxrt-engine/tests/state_kv_pages/negotiation.rs)
borrows the same page table and rows. Planning and explicit export may
overlap these reads. Keep a shared encoder bank in a separate pool from
writable decoder histories if their dispatches must overlap.

### Independent paged histories

Two histories can share inputs and computation without sharing a cursor.
For example, a single projected key can feed both appends even when one
history already contains a prefix. Each reader sees its own successor.

```text
                       check the full invocation
                                 |
                        compute shared key
                        /                 \
       history A + value A             history B + value B
            bind A                         bind B + mask
                        \                 /
                        all bindings valid
                                 |
                 private append A and its readers
                                 |
                 private append B and its readers
                                 |
                    check tuple replacements
                                 |
                  return all candidates together
```

Each appended version must be public. A writer can have zero readers.
A bound invocation validates every group before dispatch and skips a
write only when its successor is unselected and has no readers. Raw
invocations retain all public successors. A history can also be
borrowed directly. An EP must accept all regions before any
compilation. An uncovered node, a chain of appends or a dense owner
prevents the direct claim. Each input may have its own capacity, length and query
geometry. Region-local version numbers apply only inside that region.
Use source IDs to wire the results and the full plan for recovery rights.

A graph can
[read one row from a parent and two from its successor](../../crates/nxrt-engine/tests/state_kv_pages/invoke/borrow.rs).
Sibling appends can also use different widths. Each causal window aligns
to its own history. Only regions with multiple rows require chunk support
from both the selected EP and their store. If a dynamic width exceeds
either capability, fall back for the whole call before writing any pages.
[Publishing an interior prefix](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/chunk.rs)
still requires a common cut across participating writes.

The [two-history example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/multiple.rs)
checks that a bad mask prevents both appends. With one available page,
the second append fails and the first private page is released. With
enough space, cancelling still discards both. Only publishing the slot
ticket advances their shared epoch. With direct K/V inputs the example
also publishes a common one-row prefix of a two-row chunk, resumes both
histories and rejects the next call when only one store is full.

### Dependent paged histories

The next projection can depend on the previous context. Keep the context
available as a tensor while its matching history stays private. Use data
dependencies to decide when a group can run. Port order, layer numbers and
model names carry no scheduling information.

```text
    check input geometry, capacity and masks for every history
                                 |
                            project x
                                 |
    A ──► private append and read ──► merge heads, project, add x ──► y
                |                                                    |
                |                                                project y
                |                                                    |
                |    B ──► private append and read ──► merge, project, add y
                |                    |                               |
                |                    |                             logits
                |                    |                               |
                └────────────────────┴───────────────────────────────┘
                       publish together or discard everything
```

The [axis proof](../../crates/nxrt-ir/src/state/projection/hidden.rs)
traces each hidden input back to a public FP32 tensor or an integer index tensor. A context follows
its already proven query through a head merge (transpose `[0,2,1,3]`,
reshape `[0,0,H*Dv]`). Constant matrix projections, equal-shape Add/Mul,
fixed feature biases or scales, last-axis RMSNormalization and LayerNormalization,
and pointwise activations (Relu, Sigmoid, Tanh, Swish, Gelu) preserve the
batch and time axes. Residual paths must agree on the same source. Stale output
annotations alone cannot prove those axes. Native admission requires
proven geometry even when execution uses the tensor path.

The [scheduler](../../crates/nxrt-ir/src/state/rows/schedule.rs) groups
the readers of each version, then batches the groups whose dependencies
are ready. Run shared tensor producers once and validate every actual row
in the batch before its first append. Release intermediates at their last
use, retaining public results and inputs to terminal computations and tuple
replacements. If a reader of A needs a query derived from an earlier read
of A, grouping can create a cycle. Decline the direct claim before
dispatch and execute the admitted graph through tensor lowering. A failure
after dispatch discards all private versions without a second execution.

The [three-history test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/stack.rs)
reloads a graph with tied weights, a public first context and residuals
crossing stage boundaries. It compares logits, the context and each K/V
pair with dense execution over one, one, two and one rows. This fixture
uses a singleton-only store, so the two-row call transfers full histories. Exhausting the third store after a successful
call preserves the published version and both pools' live page counts.

### Preparing tensor stages

A stack with N layers can have N tensor stages plus a terminal stage.
Cloning the whole source graph per stage and removing unrelated operations
leaves the original arena slots allocated in every copy.

1. Keep the tensor edges in the dependency graph when grouping row programs.
   Count each input slot once, even if two slots read the same value. Only
   a row dispatch advances the batch number. At a join, wait for the latest
   prerequisite. This avoids walking the residual chain from every layer.
2. [Plan each stage](../../crates/nxrt-ir/src/state/rows/stage.rs) as a
   borrowed set of source nodes, weights and ordered ports. A declined EP
   offer needs no executable stage graphs.
3. After a provider accepts all groups, [materialize](../../crates/nxrt-ir/src/graph/compact.rs)
   only the local nodes and values. Preserve optional input slots, symbol
   identities and shared weight owners. The stage maps local ports back
   to the source by position. Equal numeric IDs across graphs carry no
   meaning.

The [stack test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/stack.rs)
checks exact node and value arena occupancy at 3, 6 and 33 layers. Adding
30 identical layers adds ten times the slots of adding three. This counts
IR slots only. Each stage still retains graph-level symbol information and
has its own prepared tensor session. Cold latency and total memory depend
on the provider and model.

## Managed slots in memory

**Binding a decoder.** The graph names opaque values. The caller chooses the slots. A successor becomes current only at publication.

```mermaid
flowchart TD
  A["Request state group"] --> B["Pin slot 0"]
  A --> C["Pin slot N"]
  B -->|cache 0| D["Decoder invocation"]
  C -->|cache N| D
  T["Token IDs"] --> D
  D --> L["Requested logits"]
  D --> V["Candidate cache 0 and cache N"]
  V --> P{"Expected heads and completion valid?"}
  P -->|commit| H["Advance the selected slots together"]
  P -->|abort| R["Retain the committed heads"]
```

A caller can also give a session the right to advance a specific slot.
The slot name survives changes to graph port names. Both sessions must
agree on the owner and accept the concrete history. The binding names
one successor descended from the exact input. An identically shaped
sibling of another input cannot substitute for that successor.

```rust
// producer and consumer are InvocationSessions built with the same owner.
let mut a = producer.bind_slots(&[SlotBinding {
    slot: "history", input: "old", successor: Some("updated"),
}])?;
let mut b = consumer.bind_slots(&[SlotBinding {
    slot: "history", input: "past", successor: Some("present"),
}])?;
let head = StateSlots::start(&[("history", a.session().empty("old")?)])?;
let first = a.run(head.reserve(&head.version()?)?, &prompt)?;
let branch = first.state.fork();
let ticket = head.reserve(first.state.version())?;
let pending = b.stage(ticket, &step)?;
let committed = pending.publish()?;
// branch still starts at the first call. committed.state pins the second.
```

```text
   pin of {history, auxiliary} ──────────► reader or independent fork
              │
       reserve once
              │
   invoke with both original values
              │
   stage selected successors privately ──► cancel / drop / error
              │                              old head remains
       publish once
              │
     new pin + named tensors
```

One handle defines the atomic publication scope. An entrypoint may
touch a subset of its slots. Unchanged members keep their original
versions. A tensor projection may compute all branches, but imports
only the selected state results into the store. Use raw `invoke` to
keep more than one successor of an input. A read-only binding uses
`successor: None` and requires no update of that input in the plan.
When all bindings are read-only, call `read(&pin, &inputs)` even while
a writer is active. No epoch advances. A managed writer uses `run` or
`stage` and `publish`. Keep the ticket's cancellation handle or receipt
before moving it into the call. State and ordinary results become visible
together on success.

See the [multi-slot tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots.rs)
for rollback on a second-slot allocation failure, read-only access,
cross-session forks and explicit branch selection with a one-page budget.

### Version application data with graph slots

A sampling cursor and a graph RNG port can both describe randomness.
The owner of the update determines where the value belongs. A graph
operator advances its state port. An application that chooses draws or
tracks input offsets can [attach its checkpoint](../state/STATEFUL_INFERENCE.md#commit-application-data-with-slots)
to the same committed version.

```text
pin n     [slots, application checkpoint]
              │             │
              │             └──► caller prepares checkpoint for chosen cut
              ▼                                      │
          stage → select → optional correction       │
                                │                    │
                                └── publish_with ────┘
                                         ▼
pin n+1   [selected slots, matching checkpoint]
```

`StateSlots<C>` defaults to a zero-sized unit carry. Staging copies the
slot handles only. The original ticket pins the old carry even when
`C` cannot be cloned. The slot recovery plan accounts for graph values.
Application checkpoints remain with the decision maker until it supplies
one at publication. A retained step number, KV length and application
cursor need not agree. In particular, a sampled token may still be
pending after the last materialized KV row.

For a non-unit carry the caller must use `publish_with`. The same ticket
guards recovery, cancellation and the single commit. Restoring a pin
restores the application checkpoint under a new epoch. The API cannot
validate the meaning of the checkpoint or undo an external action.

### Publish a chain of calls once

Use [`PendingInvocation::then`](../../crates/nxrt-session/src/state/invoke/slots.rs)
when only the final result of several calls is a valid recovery point.
A stochastic solver needs the new random stream and the corresponding
latent together. Committing after sampling alone would skip a draw on retry.

```text
committed n   {stream, latent, prior}
                 │
CPU sampler   stream′ ── sample ────┐
                 │                  ▼
                 │       solver + conditioning
                 │             latent′, prior′ ──► readout
                 ▼                  ▼                ▼
publish n+1   {stream′, latent′, prior′}           result
```

```rust
use nxrt_session::state::TensorLink;

let noise = TensorLink { output: "sample", input: "noise" };
let ticket = head.reserve(&head.version()?)?;
let step = sampler.stage(ticket, &[])?
    .then(&mut solver, &[noise], &[("conditioning", &conditioning)])?
    .then(&mut readout, &[], &[])?;
let committed = step.publish()?;
```

Each call sees the latest private slots through its own bindings. The
first call must write state. Later calls can also read without replacing
a slot. A link borrows an ordinary tensor from the immediately preceding
call for one synchronous invocation. Additional inputs can be tensors or
scoped Host views. All normal name, type and owner checks still apply.
Only the last ordinary outputs survive, including sequences and maps.
A missing link, downstream error, cancellation or drop aborts the ticket.

No intermediate cut is recorded. Calling `retain` after a chain counts
the whole chain as one boundary. To choose among earlier results, start
a trajectory at the first selectable boundary instead.

The [iteration test](../../crates/nxrt-mobius/src/state/tests/conformance/iteration.rs)
runs an opaque solver on CPU or through an exclusive Drift Metal tensor
projection, then resumes on CPU. `tensor_projection_graph()` inspects
prepared placement without triggering lowering. The [classifier test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/collections.rs)
feeds scores back into the same slot and recovers the matching collections.

### Promoting a fork

Use an ordinary `fork()` for independent work. When several branches
compete to continue one request, fork with a `ForkPoint`. Each point
records the direct parent version and the new child identity. It holds
no state payload, page, writer or link to earlier ancestors.

```rust,ignore
let (child, point) = parent.pin()?.fork_for_promotion();
let selected = step.run(child.reserve(&child.version()?)?, &inputs)?.state;
// Other branches can compute without reserving the parent.
let committed = parent.reserve(point.parent())?.promote(&point, &selected)?;
```

```text
parent @7 ──────┬─────────────────────────────────────► parent @8
                │                                           ▲
                ├── child A @0 ──► A @1 (pin) ──► A @2     │
                │                    └── promote A @1 ──────┘
                └── child B @0 ──► B @1 (now stale for parent @7)
```

The caller chooses a **committed, complete child snapshot**. It may be
a previously accepted KV prefix or a whole step with coupled recurrent
and RNG state. Recover partial work in the child first. Promotion shares
that immutable bundle in one parent commit, without copying or consuming
the child. Child updates after the pin are independent. The caller must
coordinate any external effects and outputs with publication.

A sibling, grandchild or unrelated pin fails the direct child check.
Any intervening parent commit invalidates the point,
including restoration of identical data. Cancellation and receipts use
the ordinary writer contract. Dropping rejected branches releases their
ownership subject to remaining pins and in-flight work.

For direct managed components, call `snapshot.fork_for_promotion()?`
and `parent.promote(&point, &selected_snapshot)?`. Branch permission
covers every group in the bundle. This API does not transfer state across
workflow owners.

### Selecting a descendant in one commit

Use [`promote_path`](../state/STATEFUL_INFERENCE.md#publish-a-descendant) to
install a complete descendant snapshot on the root. Repeated calls to
`promote` are useful only when you want to change each intermediate
independently. With separate commits, a stale root can reject the final
step after an intermediate has already changed.

The path proves each direct edge. Replay can start from a retained,
earlier cut. The live parent must match the **expected head** recorded
by `fork_for_replay`, even when that differs from the replay source epoch.
The caller remains responsible for input equivalence and external effects.

The storage guard runs before the runtime locks the heads. The final
check locks the root and all intermediates in the same order as
`StateHandle::pin_many`, checking each distinct head under one lock.
Only the root consumes a ticket. A pending intermediate writer can still
commit later. If it commits first, the stale path fails. Cancellation of
the root competes with the same publication decision as a direct write.
No device wait, storage callback or payload drop runs under these locks.

`StateConflict::PromotionParent` reports the zero-based intermediate index
and cause for a stale, revoked or foreign handle. A disconnected chain of
fork points or a pin from another leaf fails with `WrongBranch`. A refusal
leaves the selected pin available. Retain every intermediate handle for
the call. Only the leaf can be represented solely by a committed pin.

Run the [two-slot tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/recovery.rs)
to compare selection with a serial run, including a replay that discards
a suffix, a leaf that advances after selection and a stale intermediate.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=invoke::slots::recovery::nested_ --test_output=all
```

### Replacing a suffix without first publishing a rewind

An edited document or corrected audio segment may invalidate several
steps. Two versions matter. The retained checkpoint supplies the data.
The current parent version determines whether replacement is still safe.

```text
                  source @2             observed @7       committed @8
parent   ────────────●──────────────────────●──────────────────●
                     │                      │                  ▲
                     └── share @2 ──► replay privately ────────┘
                                         discard if @7 changed
```

```rust,ignore
let expected = state.version()?;
let (trial, point) = state.fork_for_replay(&expected, &checkpoint)?;
for inputs in corrected {
    components.run("advance", &trial, &inputs)?;
}
let accepted = state.promote(&point, &trial.snapshot()?)?;
```

`ManagedState` requires branch access. At the session level,
`StateHandle::fork_for_replay` accepts an immutable pin from the same
lineage, including a Host checkpoint of a fixed parent. Use
`point.source_epoch()` for the starting cut and `point.parent()` when
reserving the writer. The child starts at its own epoch zero. Keep the
parent available during replay. A competing commit invalidates the
selection even if it restores identical data. Discard a failed trial.
An older checkpoint still cannot take over at the current epoch.

The application verifies which prefix is still valid, supplies replacement
inputs and reconciles any external effects. Keep trial outputs private.
Only retain checkpoints that fit alongside the live parent and the trial.

### Selecting a retained outcome

A component invocation is an observable boundary. The runtime cannot assume
that it represents one token, one frame, or one call of every component.
A four-row append with a single successor gives one outcome. To offer every
intermediate choice, supply those boundaries or use a store that proves
exact recovery inside the operation.

```text
committed head H0 ────────────── readers keep seeing H0 ───────────┐
       │ reserve once                                            │
       ▼                                                         │
    {a1,b0} ──► {a2,b2} ──► {a3,b2} ──► {a4,b4}                 │
                   │ choose second                               │
                   └── revalidate writer ───► H1 = {a2,b2} ◄────┘
                            abort leaves H0 in place
```

With `ManagedComponents`, the caller can explicitly retain several results.

```rust
let base = state.snapshot()?;
let proposal = components.stage("advance", &state, base.version(), 4.try_into()?, &first)?;
let proposal = components.advance("populate", proposal, &second)?;
let proposal = components.advance("advance", proposal, &third)?;
let proposal = components.advance("populate", proposal, &fourth)?;
let (accepted, outputs) = proposal.publish(2.try_into()?)?;
let restored_version = state.restore(accepted.version(), &base)?;
```

`publish` returns the selected invocation's ordinary outputs and a pin on the
complete committed bundle. Dropping the proposal rejects all invocations
and preserves the base epoch. `restore` checks the expected head and the
snapshot lineage, then publishes the retained data at a fresh epoch.
Forking a snapshot starts a separate lineage and requires branch permission
from every group in the bundle.

`inspect` borrows provisional tensors for a decision. Do not expose those
tensors to a client as committed output. The trajectory keeps the latest
complete bundle and, by default, the outputs of every invocation.
The single-call path retains no trajectory. Direct session callers can
opt in with `PendingInvocation::retain`.

Use `advance_replacing_tip` to run the next writer on the current state
and discard the current boundary. Previously retained choices survive.
For example, replacing the tip on the third and fourth calls above leaves
`{a1,b0}` and `{a4,b4}` available. `steps()` reports four calls and
`retained_steps()` lists 1 and 4. See the
[streaming example](../state/STATEFUL_INFERENCE.md#keep-selected-calls-private-until-a-decision).

`latest_retained_at_or_before(n)` finds the latest retained invocation
across the bundle up to and including `n`, or `None` if there is no such
choice. It checks the writer and does no store work. `inspect`, `recovery`
and `publish` require exact step numbers. An invalid publication consumes
the attempt. A query cannot guarantee that a later store operation succeeds.

#### Recovering a selected boundary

Ask `proposal.recovery(step, slot)` how a specific result can be recovered.
One invocation can advance multiple slots, each with its own history length.

| Live evidence | How the runtime recovers the displaced slot |
|---|---|
| Identical immutable snapshot before and after the call | Record the invocation and its outputs without a slot change. |
| Displaced version is the reservation's base for that slot | Reuse the base pin, even if other slots advanced earlier. |
| Direct row append and a store that guarantees exact prefix forks | Record the previous row count. Fork the selected prefix once from the nearest retained descendant. |
| Host field append links to the exact dense base or previous segment | Record the previous extent on the append axis. Follow links back to that boundary and share the retained chunks. |
| Other replacement, including tensor import or a store without exact forks | Keep the original immutable version. A later import ends any preceding chain of exact appends. |
| No later writer for the slot | Use the current pinned value. |

For example, suppose a direct append takes A from 3 to 4 rows. A tensor
component then writes both A and B. To select the invocation before the
append, fork 3 rows from the retained 4-row version of A and take the
retained B. The new tensor values cannot prove that the old rows survived.

For a [private rewind](../state/STATEFUL_INFERENCE.md#rewind-a-private-trajectory),
resolve every affected slot from the original history before changing the
tip. Retained snapshots share storage. Exact prefix forks can fail or
produce a readable child that cannot itself supply earlier prefixes. If
an earlier retained choice needs that capability, decline the rewind
and leave all choices in place. The caller can release older choices
explicitly or publish the desired boundary directly.

After rechecking the ticket, install the prepared values, discard the
rejected outputs and release displaced pins whose history ends at or
after the selected call. The recovered tip now supplies that version.
Keep earlier changes, including anchors for retained prefixes. The
invocation counter only increases. A replacement receives a new ID even
when it occupies the same logical position. No rewind publishes a version
or releases the writer.

The [original committed bundle](../state/STATEFUL_INFERENCE.md#replace-all-private-calls)
is always pinned by the ticket. It has no invocation ID or output. To
reject every call, release all outcomes, displaced pins and the private
tip. Restore the ticket's complete slot map, including slots changed only
by the first call. This needs no prefix fork or replay. A correction
consumes the next invocation ID. Alternatively, `publish_base_with`
commits just the caller checkpoint at a fresh epoch. Both operations
remain subject to cancellation of the same reservation.

`limit_snapshots(n)` bounds the additional displaced versions.
`retained_snapshots()` counts these pins. With only a rolling tip,
a recurrent writer can run with zero extra pins. With an earlier choice,
a skipped call may still supply the last proven descendant before an
import. Keep that anchor and any slot still visible at an earlier choice.
Release unrelated intermediate versions. This count excludes
the base, current bundle, per-step outputs and temporary execution memory.
The invocation limit still applies. Exceeding either limit aborts the attempt.

When [releasing earlier choices](../state/STATEFUL_INFERENCE.md#release-earlier-choices-under-memory-pressure),
each change describes the slot version visible after the preceding
change through the recorded step. Keep a version if a surviving step
sees it. For each surviving prefix also keep its first subsequent full
version, even if no remaining step can select that version directly.
The tip supplies any prefix with no later replacement. In the example
above, dropping the 4-row output cannot release A's 4-row anchor while
the 3-row result remains selectable. Dropping both returns the snapshot
credit. `slot_retention()` measures actual pinned backing beyond the base
and tip, excluding output tensors and recovery records.

To [preview a budget](../state/STATEFUL_INFERENCE.md#preview-which-steps-fit),
`earliest_retained_within` considers saved versions in reverse order of
their last use. Each surviving pin serves the last available step at or
before its displacement, either directly or as the anchor of a prefix.
Only earlier choices can also need it. Start with the union of the base
and tip, then count each additional storage unit once. The first pin
over budget rules out that step and every earlier start of the suffix.
This keeps the decision atomic across slots without reconstructing any
state. The caller still chooses which steps to release. A store that
cannot report backing can decline the query without invalidating the writer.

The FP32 page store checks the full interval under the same cache loan as
the fork. A missing row, failed fork or cancelled writer discards all
private work. Each slot must reach the same selected invocation before
one publication ticket advances the epoch. No automatic replay or nearest
available cut is allowed.

The [mixed recovery tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/recovery.rs)
compare every choice against serial execution on native pages and tensor
lowering. The [prefix tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/recovery/prefix.rs)
resume at and between page boundaries and check the next write. The
[segment tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/segments.rs)
resume through a sibling session, check empty steps and bound allocations
when recovering a prefix across a tensor projection. The
[eviction test](../../crates/nxrt-engine/src/native_decode/paged_state/versions/invoke.rs)
removes a required page in the second slot after planning and checks that
both private histories are released.

#### Selecting rows inside one invocation

When the choice is inside a single invocation, use `stage_append_chunk` on
`BoundInvocation` or `ManagedComponents`. Each selected successor must append
once to its bound input. The caller asserts that each row denotes the
same decision across slots and batch lanes. The runtime checks one common
positive width and keeps each slot's own starting length. Only the selected
writes advance. Read-only slots keep their original pins.

A single decision can include KV, a growing `TensorBundle` field, or both.
For example, accepting two tokens must retain their keys, values and
position IDs together. Position IDs can be discontinuous. A cut counts
rows in append order and never compares position values.

```text
                      proposed       accept two
K/V [a b]          + [c d e]    →   [a b c d]   ┐
IDs [3 1]          + [5 9 2]    →   [3 1 5 9]   ┴─ one epoch
query at 5 can see the rejected position 2 → discard full-call outputs
```

For a bundle the selected output must prove `Concat(StateRead(input), step)`
on the declared axis. The public step supplies its own row count. A
replacement of an entire hidden matrix, a computed step or a sibling's
append proof cannot authorize that cut. Use whole invocations or replay
for such a graph. A partial acceptance detaches just the selected part of
the step for each outer lane and shares the prior field. Changing the
append axis of a segmented history creates a new contiguous accepted
rectangle. See the [two-axis tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/segments.rs)
and [position tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/coordinates.rs).

`KvPlan::prefix_appends` proves that later feed rows cannot influence earlier
K/V rows. A direct K/V feed or a row plus immutable bias uses axis 2 of
`[B,H,T,D]`. For projected inputs, trace both K and V back to axis 1 of
a public `[B,T,I]` tensor or a `[B,T]` index feed. Cache the source,
whether each value is independent of **future** rows and which auxiliary
inputs must have the same width. Native graphs and recognized tensor
pairs use the same analysis.

```text
IDs → embedding → projections → append A → causal read A
         │                                     │
         └──────── residual + context ─────────┘
                           ↓
                     append B → unrestricted read B → append C
                       safe                             unsafe
```

Immutable embedding lookups, feature slices, constant projections,
last-axis normalization and pointwise operations preserve prefixes.
A join requires both paths to preserve prefixes from the same feed.
Carry the union of their position and phase inputs into the next write.

For a context to feed another cuttable append, prove all of the following.

- The reader observes exactly one direct append to an imported history.
  Q and the appended K and V preserve prefixes of the same concrete input.
  Equal symbolic shapes do not establish that fact.
- The reader is causal or has a right window of zero. With `P` saved rows
  and `T` rows each for Q, K and V, end alignment puts query `i` at
  `(P + T) - T + i = P + i`. Cutting to any width greater than `i` leaves
  this frontier unchanged. Alignment after the past gives the same bound.
  Start alignment uses `i`.
- The proof excludes caller-supplied lengths, explicit masks or biases,
  and gates that consume a score reduction. Their values can depend on
  the proposed width even if the visible keys look causal.

For example, two queries aligned to the end of four new keys can read the
third key at query zero. Causality alone cannot justify that cut. In the
diagram, B writes before its unrestricted read. C depends on that read,
so a group containing A, B and C must keep whole calls or replay.
Selection never validates ordinary outputs. The original producers still
execute and numerical agreement across plans depends on their arithmetic.
See the [projection](../../crates/nxrt-engine/tests/state_kv_pages/invoke/projected.rs)
and [three-layer](../../crates/nxrt-engine/tests/state_kv_pages/invoke/stack/embedded.rs) tests.

```rust,ignore
let base = state.version()?;
let chunk = components.stage_append_chunk("verify", &state, &base, &inputs)?;
let accepted = decide(chunk.inspect()?)?;
if let Some(rows) = std::num::NonZeroUsize::new(accepted) {
    let committed = chunk.publish(rows)?;
} // Dropping the chunk keeps the original epoch.
```

```text
                            four input rows        accept two
slot A   [a b c]      →     [a b c | d e f g]  →  [a b c d e]
slot B   [x]          →     [x     | y z u v]  →  [x y z]
                                                    one publication
```

The [prefix tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/chunk.rs)
show why publication returns **state only**. An unmasked query for the first
row can read all four values. Slicing its output would expose rejected data.
Use a proven causal reader or compute the required read from the chosen state.
To [correct a suffix privately](../state/STATEFUL_INFERENCE.md#select-a-row-prefix),
`select_prefix` returns the same state under the existing writer and
discards every tensor output. Selecting zero restores the original slot
pins and releases the proposal under the same reservation. Use this to
replace every row or commit a caller checkpoint alone. Drop the chunk
to abort without advancing the epoch. A direct caller can chain another session
with `then` or retain the state as step one. Managed selection starts
the trajectory at step one. Subsequent calls still need independent
recovery proofs. Selection consumes the chunk, so a failed cut aborts
the attempt. Only final publication changes the visible epoch.

For coupled tensor carries, sampler decisions or other effects use
[complete workflow turns](../genai/AUTHORING_GUIDE.md#selecting-a-prefix-of-whole-turns).

For KV an interior cut copies the accepted dense history per batch and head, or
forks a checked exact prefix from a pinned FP32 page store. A multi-row
invocation can still require tensor lowering and reimport. The store must
opt into exact imported prefixes. This proof applies within that result
only. A reimport still interrupts a trajectory's direct append chain.
Unsupported stores, chained updates or mismatched widths decline before
execution. A late coverage failure discards the whole candidate.

### Running a mixed workflow

Use `nxrt_engine::managed::ManagedWorkflow` when the **workflow** chooses
the order of calls. For example, a loop can add a delta to a running tensor,
append the new value to two opaque histories, then read one of them after
the loop. Publishing each graph call independently would let a failing reader
leave both histories ahead of the accumulator. The unit of publication is one
complete workflow turn.

```text
committed tensor cells                  immutable slot map
         |                                     |
   interpreter carries                 private Arc on write
         |                                     |
         +--- loop { Add -> append } -> read --+
                            |
                   validate emitted values
                   race with cancellation
                            |
               one exclusive commit and return
```

```rust,ignore
let mut program = ManagedWorkflow::bind(
    workflow.view(), opaque_sessions, tensor_sessions, allocator, scope,
)?;
let mut state = program.start(&[])?; // all slots declare empty
let output = program.run_tensors(&mut state, inputs)?;
let mut branch = program.fork(&state)?;
let alternative = program.run_tensors(&mut branch, other_inputs)?;
```

Bind one `InvocationSession` per graph using slots and one ordinary
`InferenceSession` per remaining invoked graph. The caller supplies the
sessions and their funding. The plan validates port names, slot types and
owners before starting. Tensor values cross the Host bridge. Opaque values
stay with their owners. Each state owns its interpreter worker, while the
program reuses the compiled plan and graph sessions serially. Fork copies
committed tensor state and output cursors and shares immutable slot values.
Every group must allow the fork.

When several branches compete to continue the same workflow, keep the
parent available while evaluating candidates. Choose a complete turn on
the child first, optionally using a bounded `attempt`.

```rust,ignore
let mut candidate = program.fork_for_promotion(&state)?;
let proposed = program.run_tensors(&mut candidate, inputs)?;
if accept(&proposed) {
    program.promote(&mut state, &candidate)?;
    deliver(proposed)?;
}
```

The candidate remembers only its direct parent's interpreter identity and
turn. Use `promote` when the child must keep running. It stages a fork of
the winner, including tensor carries and output cursors, then replaces the
parent under exclusive access. Failed staging leaves both branches available
for retry.

When only the winner needs to survive, reuse its worker and storage grants.
This also works when the Host budget cannot fund another fork.

```rust,ignore
let mut trial = program.fork_for_promotion(&state)?;
program.run_tensors(&mut trial, inputs)?;
// This caller deliberately discards a refused candidate.
use nxrt_engine::managed::WorkflowMoveError;
let selected = trial.into_checkpoint().map_err(WorkflowMoveError::into_error)?;
program.promote_checkpoint(&mut state, selected)
    .map_err(WorkflowMoveError::into_error)?;
```

To keep exploring past a possible winner, take `program.checkpoint(&trial)?`
at that turn instead. Both paths require branch permission. A refused move
returns the original worker or checkpoint through `refusal.into_parts()`.
The parent stays unchanged. The saved parent stamp cannot be refreshed
by retrying. To [continue independently](../genai/WORKFLOW_CHECKPOINTS.md#keep-a-candidate-when-promotion-fails)
without a fork, consume the checkpoint with `into_independent_state()`.
Both checkpoint constructors isolate the saved worker's incarnation.
An independent run also clears its parent edge and starts a fresh lineage.

Successful promotion moves the saved worker without copying carries, replaying graphs or
moving slot payloads between devices. The next turn can reuse a device bank
only if every slot identity matches. Otherwise it seeds from the selected
Host values. Pinning a turn does not reserve a bank.

Replacement preserves the destination's replay history and its own right
to compete one level up. Siblings and children of the moved worker lose
publication rights even at turn zero. To update each intermediate, promote
from the leaves up. Each call commits separately.

To update only one destination, [pass the path](../genai/WORKFLOW_CHECKPOINTS.md#publish-a-nested-choice-without-changing-intermediate-branches)
to `ManagedWorkflow::promote_checkpoint_path`. Borrow every intermediate
in order. Validate each direct parent stamp before a single replacement
under exclusive access to the destination. The saved worker carries its
own final edge. This costs one check per edge and constant extra space.
No ancestor list lives on a worker. Missing or changed intermediates
invalidate the path. A refusal returns the original checkpoint.

Ordinary forks, handoffs and restored files start independent lineages.
Withhold speculative outputs and external effects until selection succeeds.

For later edits, retain `let saved = program.checkpoint(&state)?;` before
advancing. Use `program.fork_for_replay(&state, &saved)?` in place of
`fork_for_promotion` above to recompute from that cut. A checkpoint
retains an in-process worker with the same costs as a fork. It shares
immutable slots and captures tensor carries and output cursors together.
Replay creates another worker. Drop saved cuts to release their grants.
They survive ordinary commits and candidate selection on the same run.
Another run, a sibling or a round trip through handoff cannot use them
to compete for the parent. To [start an independent branch](../genai/WORKFLOW_CHECKPOINTS.md#fork-a-saved-turn-without-the-source-worker)
use `target.plan_checkpoint_fork(&saved, max_copy_bytes)?.fork()?`.
This borrows the saved worker directly and needs no live parent. Only the
original candidate checkpoint retains its right to compete. The new branch
has its own lineage even at the same turn.
The accepted turn count follows the selected history and may decrease.
The interpreter identity changes on promotion even at equal turn counts.

Use `run` with a generation control for cancellation. The state already
identifies the session. A failed graph, invalid output or cancellation before
commit drops the private frame. The final slot swap is infallible and runs
under exclusive access before delivery. This entry point supports one logical
request, whole slots, fixed graphs, explicit tensor carries and commit-only
output. It excludes row selection, private tensor kernel state, artifact
feeds, external effects and groups requiring storage services.

The [mixed workflow tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow.rs)
check same-turn visibility, page release, cancellation, capacity exhaustion,
isolation and independent forks.

### Managed checkpoint files

For generation through `Engine`, follow the [workflow checkpoint tutorial](../genai/WORKFLOW_CHECKPOINTS.md).
The explicit tensor API below takes its deployment identity from the caller.

An edit within one run can reuse a pinned worker. Restarting after the
process exits requires the logical values and a fresh owner. For explicit
`ManagedWorkflow` execution, opt in on **every** opaque group under
`pipeline.workflow.slot_groups` and allow branching.

```yaml
recovery: {branch_access: allowed}
checkpoint: {adapter: pkg.nxrt.state.slots, version: "1"}
```

```rust,ignore
let cut = program.checkpoint(&state)?;
let bytes = program.save_checkpoint(&cut, deployment_digest, path, limits)?;
// A new process opens the same program, possibly with a different KV store.
let mut input = std::fs::File::open(path)?;
let estimate = reopened.estimate_checkpoint_restore(deployment_digest, &mut input, limits)?;
anyhow::ensure!(estimate.fits_limit(), "choose a smaller destination store");
std::io::Seek::rewind(&mut input)?;
let mut state = reopened.read_checkpoint(deployment_digest, &mut input, limits)?;
let outputs = reopened.run_tensors(&mut state, next_inputs)?;
```

The [optional storage estimate](../genai/WORKFLOW_CHECKPOINTS.md#estimate-storage-before-restoring)
leaves the reader at the start of the payload. Only `read_checkpoint`
reads the values and verifies the checksum. Reopen a non-seekable source
or skip the estimate and enforce the restore limit directly.

Supply the same trusted 32-byte deployment digest on both ends. For
programmatic graphs the host owns the identity of its sessions, including
graphs, weights and adapters. For a self-contained archive the verified
archive digest works when both ends use identical archive bytes. When
repacking, use a trusted logical deployment digest that remains stable
across storage formats. Include any application inputs or transformations
that change the meaning of the state. Authenticate storage separately.
The SHA-256 checksum detects accidental damage.

NXRT binds the resolved workflow at load. For a package it also binds the
selected entrypoint, actual graph structures and initializer contents,
admitted tensor inputs and loaded tokenizers. Only workflows eligible for
checkpoint files pay for this pass. Hashes use the existing stage identity
before provider preparation. Saving never reopens the paths. An IR
numbering change can conservatively invalidate a checkpoint. A different
KV owner, device or archive location alone does not. Older managed files
require replay from trusted input.

`NXRTWS04` distinguishes a lazy initial Engine session from a committed
frame. Explicit `ManagedWorkflow` checkpoints always require a committed
frame, even at turn zero, because callers may have supplied seeds.
The committed record carries one turn, ordered logical slots, semantic
tensor carries and output cursors. Tensor cells must be workflow-owned.
Private groups, tensor service groups, runtime-owned cells, hidden kernel
state and generation accounting are outside this adapter. A direct
component call or the generation engine cannot provide this service.
The separate Native component format retains its own identity and marker.

Within each KV slot, iterate rows, then batch lanes, then heads. Write
each head's K vector followed by its V vector as little-endian FP32.
The slot inventory gives the vector widths and row count. There are no
page headers, padding or physical indices. This lets a reader fill a
different page size or bank stride from a forward-only stream. Session
provides `StateValue::write_kv_rows` and `SharedStateInput::read_kv_rows`.
Engine owns file framing, identity, checksum and publication. Numeric
bundle fields remain in schema order. `StateValue::write_bundle_fields`
borrows dense fields. For a segmented field it visits each outer lane in
append order, keeping one reference per 128 chunks plus a fixed traversal
buffer. `SharedStateInput::read_bundle_fields` checks the field shapes and
shared symbols before consuming bytes. It keeps dense allocations provisional
until the entire bundle passes validation. Check the destination contracts,
store capabilities and KV capacity before reading payloads. File limits
bound total bytes, manifest size, entries and logical rows per KV slot.
Budget for the retained cut and Host staging of one slot at a time in
addition to destination storage. No page tables, device handles, writer
authority or replay lineage survive restart. Only return a fresh worker
after validating the complete payload, checksum and EOF.

With `WorkflowStateFileLimits::max_restore_slot_host_bytes` set, check
the complete file inventory against destination capacity and peak slot
scratch before consuming the payload. Enforce the per-KV bounds again
when reading. Bare graph callers can pair `kv_row_import_footprint` with
`read_kv_rows_with_limit`. A pair-only receiver rechecks its cost after
the last read before importing the pair. A live pin uses the negotiated
migration cost after envelope verification and can avoid block staging.
Custom stores need an `import_footprint` offer for bounded restores.
The limit does not change the wire format or charge other workflow maps.

`save_checkpoint` syncs a staged file and atomically replaces the target
in the same directory. The host handles directory durability and writer
coordination. For a custom store, use `write_checkpoint` and publish only
after successful completion. Discard partial writes.

### Handing a committed bundle to another workflow

A streaming encoder can pass history to a later processing stage. A prompt
processor can pass a prefix to a token generator. In both cases the application
must know that corresponding cells and slots describe the same model state,
including weights and position conventions. Matching shapes alone cannot
establish this.

For two entrypoints in one immutable package, select them together. The
result follows request order. Grouping asserts that equal slot IDs mean the
same resource. The loader rejects conflicting qualified types before mapping
weights. It creates one owner per slot ID or uses the supplied
`ManagedLoadOptions::owners` override. Separate loads can also hand off
history when the caller supplies matching owners.

Source mappings belong to the load. Execution choices belong to the caller.
Each `ManagedEntrypoint` selects one occurrence of a workflow. Two entries
can name the same workflow and use different EPs. For each invoked ONNX
component the loader takes the first complete `SessionResources` it finds
in the component overrides, the entry default and `ManagedLoadOptions::resources`.
The choice covers provider order, immutable weight group and prepared context
resolver together. To share a weight group with a sibling, explicitly include
it in both choices. Ordinary graphs and opaque graphs follow the same rule,
including any tensor stages prepared later.

A caller can [bind a packaged wrapper](../genai/MODEL_PACKAGE.md#managed-workflow-components)
through `ManagedEntrypoint::prepared` when the effective resources have
no context resolver. That entry and component retain the selected index
from the same package. Each actual tensor stage uses the first host-approved
profile matching its graph and weights. A miss permits another profile.
An authorization, installation or restore failure stops preparation.
A sibling can run the source graph directly.
The loader rejects conflicting resolvers, mismatched graph paths and
overrides for unused or non-ONNX components before mapping weights. The package cannot authorize a provider or a weight group.
Selection leaves the shared slot owners and the handoff checks unchanged.
Zero host copy at handoff does not guarantee zero transfers during execution.

```rust,ignore
let mut next = ManagedEntrypoint::new(Some("next"));
next.resources = Some(&next_resources);
next.components.insert("encoder", &encoder_resources);
let entries = [ManagedEntrypoint::default(), next];
let programs = ManagedWorkflow::open_package_group(root, &entries, options)?;
let mut programs = programs.into_iter();
let mut producer = programs.next().unwrap();
let mut consumer = programs.next().unwrap();
```

```text
                 one package and allocation scope
                  /                            \
         producer sessions                consumer sessions
           private cursor                   private cursor
                  \                            /
                   shared external weight maps
                     and logical slot owners

  producer state ── fork ──► independent branch on producer
         │
         └── plan_handoff + install ──► consumer state
```

Each graph retains only the external files it uses. The last reference
releases the mapping and its grant. Kernels can still prepare their own
packed weights. A failed group load returns no programs. Opening a group
does not start a run or transfer ownership of live values.

```rust,ignore
let mut state = producer.start(&seeds)?;
producer.run_tensors(&mut state, first_inputs)?;
// Optional, when all groups allow independent branches.
let retained = producer.fork(&state)?;
let plan = consumer.plan_handoff(&mut state)?;
anyhow::ensure!(plan.host_copy_bytes() <= max_copy_bytes, "handoff over budget");
plan.install()?;
assert_eq!(state.turn(), 0);
consumer.run_tensors(&mut state, next_inputs)?;
```

Handoff moves the right to advance the entire committed bundle. It keeps
the original slot map, pages and allocation grants. The retained branch
still belongs to the producer. The consumer starts its own turn count and
output cursors. Output delivery remains the caller's responsibility.

Both workflows must have the same slots and semantic session tensor cells.
Destination slots must declare `initializer: required`. The runtime checks
owners and input contracts and refuses to increase branch permissions.
Every tensor cell needs a committed Host value and matching contract,
carry mechanism, lifecycle, recurrence, lease and service binding. Advisory
caches stay local to each run. No device download or conversion is implicit.

Within one allocation scope the consumer shares immutable tensor payloads.
Across scopes it copies them into the consumer's budget. The plan reports
payload bytes only. Installation also needs space for descriptors and tables.
Dropping the plan or failing any allocation leaves the producer in charge.

#### Commit a program switch with the first consumer turn

Use this when a producer such as prefill should remain runnable until a
different program such as decode has actually succeeded. Both programs
must permit branching because the caller can inspect and discard the
private result. A destination that denies branching can still receive an
immediate handoff under the rules above.

```rust,ignore
let one = std::num::NonZeroUsize::MIN;
let pending = producer.attempt(&mut state, one, control)?
    .advance_handoff(&mut consumer, inputs)?;
let outputs = pending.publish(one)?;
```

|Private step|Committed payloads|Destination turn after one step|
|---|---|---|
|`advance_handoff`|Shared slot owners and no Host payload copies|1|
|`advance_migrated`|Explicit Host budget across carries and exact slot migrations|1|
|`advance_resumed`|Same checkpoint-enabled package program, budget includes retained outputs|Source turn + 1|

A [workflow attempt](../genai/AUTHORING_GUIDE.md#retain-a-worker-only-where-you-might-rewind)
keeps output delivery separate from recovery. With `advance_replacing_tip`,
the destination runs the next turn on its existing private worker. Its
previous outputs stay ordered in the stream. Its prior state ceases to be
selectable. Attempt positions count whole turns from the original parent,
even across a switch that resets the destination's own turn counter.

The first two modes require the caller to verify that matching slots
and tensor cells mean the same thing across programs. The consumer starts
fresh output cursors. Sharing on transfer still requires headroom for the
private forward and any pages it changes.

```text
producer turn n ── local turn n+1 ── switch + consumer turn 1
        ▲                  ▲                        ▲
   drop or fail       publish(1)               publish(2)
  producer keeps     producer keeps          consumer owns
  original state     replay rights           a fresh lineage
```

A rejected suffix cannot transfer ownership. Failure or cancellation
discards the entire attempt, including any earlier private turns. Only a
published prefix returns outputs. For another loading of the same program
that must keep its cursors, use `advance_resumed` below.

#### Inspect sharing across live pins

[Measure opaque state across selected branches](../genai/WORKFLOW_CHECKPOINTS.md#measure-live-storage-across-branches)
with `StateStorageUsage`. This optional observation gives no authority
to fork, mutate, release or migrate a value. Only the selected pins
participate. A unit shared by three pins contributes once to the union
and twice to the savings.

`SlotScope` selects a single slot, one declared group or all opaque
slots in each committed frame. Resolve group membership in the workflow
layer and pass the selected references together to the session layer.
A single identity map spans the query. This preserves sharing between
slots even in different groups. Only the selected stores participate.
The raw graph path still takes explicit values without a workflow.

For [checkpoint retention](../genai/WORKFLOW_CHECKPOINTS.md#how-much-storage-do-checkpoints-add),
first record live references, then add saved references to the same
identity map. Subtract the live union from the combined union to find
the extra units and bytes. The sharing count alone cannot answer this
question. Two old pins can share a page that no live session uses.
The query visits each reference once and does not acquire another pin.

A `StoredKv` implementation can opt in with `record_storage`. Report
each reachable unit once per pin. Use a stable shared `Arc` owner and
a fixed index within it. A dedicated bank can use index zero.

```rust,ignore
use nxrt_session::state::StateUnitBytes;

units.record(&pool, u64::from(page_id), StateUnitBytes {
    allocated: page.allocated_bytes(),
    copied_on_write: page.cow_bytes(),
})?;
```

For each live unit report the bytes copied to initialize it during a
write conflict, or zero for ordinary allocations. All aliases must
agree on both fields. The page pool records the actual copy payload,
including codec scales, keeps it through migration and clears it before
reuse. A contiguous bank records only the prefix it copied. Dense
materialization, reconstruction from tensor output and tier transfers
are separate operations. No global counter subtraction or event log is
needed. See [branch attribution](../genai/WORKFLOW_CHECKPOINTS.md#find-the-cost-of-a-branch-write).

Count the backing capacity of live units, including unused rows.
Skip idle units and unrelated histories. The
identity map lives only for this query. When a store cannot identify
its backing, leave the default error in place so a mixed query cannot
silently undercount. The query needs temporary space proportional to
the number of distinct units plus the selected references.

#### Changing owners explicitly

For independently opened programs, use the same admission rules and opt
into lossless Host copies for foreign owners. A matching slot name still
requires the caller to verify model semantics. No branch permission can be
gained by changing storage.

```rust,ignore
let plan = consumer.plan_migration(&mut state, max_copy_bytes)?;
for entry in plan.slot_group_transfers() {
    let (group, usage) = entry?;
    println!("{group} shares {} B and copies {} B", usage.shared_bytes, usage.host_copy_bytes);
}
for (slot, bytes) in plan.migrated_slots() {
    println!("{slot} changes owners ({bytes} payload bytes)");
}
plan.with_host_peak_limit(headroom_bytes)?.install()?;
```

Use `max_copy_bytes` to limit the logical transfer. The optional
`with_host_peak_limit` step checks additional destination storage plus
scratch. This works for `plan_resume` and `plan_checkpoint_fork` too.
See the [two-slot retry example](../state/STATEFUL_INFERENCE.md#move-state-with-a-host-memory-limit).
For a physical forecast, inspect the plan before installation.

```rust,ignore
for entry in plan.slot_group_estimates() {
    let (name, group) = entry?;
    let cost = group.host;
    println!("{name} retains {} B with up to {} B scratch", cost.retained_bytes, cost.scratch_bytes);
}
```

Sum the retained bytes and take the maximum scratch across serial groups.
Add the copied tensor carries and retained outputs outside opaque groups.
A named generation [offer](../genai/WORKFLOW_CHECKPOINTS.md#find-which-group-needs-the-memory)
captures each migration forecast once to derive its totals and diagnostics.
A tensor plan queries current store capabilities when inspected. The route
counts describe the negotiated plan. An offer grants no lease and installation
checks current costs. Report only approved group labels and aggregate numbers.

The report follows the source groups even if the destination combines them.
For example, one group can keep 32 bytes under the same owner while another
copies 32. If `host_copy_bytes()` is 40, the remaining 8 are tensor carries
or retained outputs. Empty histories can switch owners at zero bytes.
Take the largest group staging requirement because slots move serially.
These are logical bytes per slot. Aliases can share physical storage.
Inspection neither exports pages nor allocates destination payloads.

```text
producer state ──► check all contracts and total payload
                              │
                              ▼
                 stage a private destination
                   shared slot    ──► pin
                   foreign slot   ──► exact Host import
                   tensor carry   ──► share or copy
                              │
                 ┌────────────┴────────────┐
              failure                    success
                 ▼                         ▼
           drop staging              publish together
           resume producer           advance on consumer
```

The budget covers each migrating slot once plus cross-scope tensor
carries. It is a logical payload limit. Physical pages, temporary export
buffers, packing and allocator overhead can raise peak memory. Even empty
histories need a new owner when crossing domains. Planning checks the full
bundle schema, KV geometry, capacity and store capabilities without
exporting, importing or reserving pages. A stored source must guarantee
exact export of the pinned history. A receiving store must guarantee exact
FP32 import. Neither guarantee requires prefix recovery. Dense KV can feed
a store directly. Dense destination tensors use the receiving allocator.

For two stored endpoints the destination offers an exact import through
`KvRowStore::check_exact_import`. The session selects a route from that
offer and the pinned source's capabilities.

| Destination offer | Source requirement | Temporary Host tensor payload |
| --- | --- | --- |
| `KvImport::Direct` | Exact full export | None |
| `row_import_access()` | Compatible exact row loan, one nonempty lane | None |
| `KvImport::Blocks(rows)` | Exact range export of a nonempty history | One block capped by the live length |
| `KvImport::Pair` or unavailable ranges for a block offer | Exact full export | Full live K and V |

For direct import the receiver funds both final FP32 fields and passes
their exclusive slices to `KvDirect::fill` with the physical capacity per
head. The session checks both buffers before calling the source. For
example, a contiguous bank can place eight live rows in an eleven-row
stride without exposing the three spare rows. A failed export discards
the entire private bank. This saves staging while still copying every live
element. Sharing an owner can avoid that copy too.

A paged receiver can copy from a contiguous bank or another paged pool
through a scoped `KvRowReader`. A busy source fails before import. One
head lends its slices directly. Multiple heads reuse one private gather
row. Transfer reads stay separate from provider invocation counters.

For custom stores, implement `StoredKv::row_loan_access` with `borrow_rows`
on the source and `KvRowStore::row_import_access` with `import_rows` on
the destination. Both sides opt in independently.

- Return `Some(KvRowAccess::INDEPENDENT)` only for isolated storage, such
  as a fresh destination pool allocated on each import.
- For a shared pool return `Some(KvRowAccess::pool(&pool))` on **every**
  handle to the same underlying `Arc`, including wrappers. The session
  compares these borrowed identities only while planning and rechecking
  the transfer. Matching pools cannot overlap a reader and writer.
- Return `None` if the conflict scope is unknown or the source cannot
  hold a stable read loan without keeping a pool lock across the import.
  Access declarations never authorize sharing a value across owners.

Without such a loan a paged receiver requests one page at a time.
The session reuses both Host fields through the short final block.
Release the source loan before each destination write loan so two owners
can use the same pool. Direct receivers
must likewise hold no shared store lock during export. A changed route
requires a new plan. Never retry an uncertain transfer.

Inspect `kv_staging_bytes()` on a `StateMigration` or `WorkflowHandoff`
before installation. Dense input or output needs no temporary KV pair.
The workflow uses the maximum across serial imports. Two 16-byte KV slots
moving between distinct paged pools copy 32 bytes with no KV tensor staging.
If both use the same pool under different owners, serial block import needs
at most 16 bytes of staging for those sizes. Destination
storage, private gather rows and allocator overhead are separate. This
estimate reserves no memory and does not replace the logical copy limit.

Only installation touches payloads. All replacements stay private until
the last import succeeds. A failed transfer releases the candidates and
leaves the producer, its turn number and existing forks intact. Ordinary
`plan_handoff` continues to reject foreign owners.

The [package test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/mixed.rs)
moves opaque recurrent and KV slots. The [mixed test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/attempt.rs)
keeps two KV histories, LSTM state, an accumulator, a random stream and a
pending draw consistent across a change of worker.

#### Resuming the same package on another provider

Switching providers in the middle of a run must preserve the committed
turn and output cursors. Reapplying an empty initializer would erase
history. Serializing a checkpoint would copy even the pages both workers
can already read. Choose the operation by the boundary being crossed.

| Operation | Destination | Turn and output streams | Opaque slots |
| --- | --- | --- | --- |
| `plan_handoff` | Another workflow | Start fresh | Required inputs with shared owners |
| `plan_migration` | Another workflow | Start fresh | Required inputs, exact owner changes allowed |
| `plan_resume` | Same package program, independently loaded | Keep the committed cut | Keep all slots, including automatically initialized ones |
| `plan_checkpoint_fork` | Original workflow or another load of the same checkpoint-enabled package | Start an independent writer at the saved turn | Share locally or migrate exactly within budget |
| `write_checkpoint` and `read_checkpoint` | Independent restart | Keep the committed cut | Rebuild under the receiving owners |

```rust,ignore
// Both workflows were opened by the host in the same isolation domain.
let plan = replacement.plan_resume(&mut state, max_host_bytes)?;
let bytes = plan.host_copy_bytes();
plan.install()?;
let next = replacement.run_tensors(&mut state, inputs)?;
```

Both loads must permit branching and portable checkpoints. The receiving
worker checks the same admitted program identity as file recovery,
including entrypoint, graphs, weights, input assets and tokenizers. A
directory and its relocated archive can match. A programmatic binding
lacks the loaded package evidence. Use explicit handoff or a checkpoint
file with a trusted deployment digest in that case. The caller still
authorizes the move within its deployment.

Installation stages a private worker using the existing fork machinery.
An absent carry remains absent. Cross-scope copies include retained output
payloads as well as session cells and migrating slots. Shared owners and
a shared allocation scope allow zero payload copies. State tables still
need space. Installation exchanges the worker and slots together, starts
a fresh lineage and grants no promotion or replay rights from the previous
worker. A failed import leaves the source runnable at the original turn.

#### When is a move worth it?

A faster worker can lose on a short run. A longer run can amortize the
same move, provided both copies fit while the current writer is pinned.
Use `placement` when the caller has comparable estimates for several
authorized loads of the same checkpoint-enabled program. A normal turn
performs no search. Keep the current worker if estimates are unavailable.

```rust,ignore
let mut plan = current.placement(&mut state, budget)?;
let first = plan.consider("dense", &mut dense, dense_estimate)?;
let second = plan.consider("bank", &mut bank, bank_estimate)?;
let forecast = plan.selected();
let (committed, outputs) = plan.run(inputs, control)?;
```

`SwitchBudget` gives remaining turns including this one, current time per
turn, a minimum saving and additional Host headroom with existing pins live.
`SwitchEstimate` supplies a candidate time per turn, setup cost, effective
copy rate and `execution_host_bytes`. Budget for unpriced writes, future
growth, allocator overhead and execution workspace there. Leave storage
and scratch for the transfer itself to `WorkflowHandoff::host_footprint`.
The same query on `StateMigration` prices a single bare graph value.

An estimate alone leaves installation policy to the caller. To enforce
the estimate on one value, call `StateMigration::bind_host_footprint`,
compare its peak with available headroom and stage the same plan.
Quoted placement, quoted session moves, bounded handoffs and bounded
pin restores apply this check automatically. During preflight they
retain each slot's contribution to the aggregate. Before each KV
transfer the current retained and scratch costs must each fit that
slot's contribution, even if another slot became cheaper. The full-pair
path checks again after calling the source exporter. If costs grow or
exact import becomes unavailable, discard the private candidate and
replan from the source. A forecast grants no allocation lease. Stores
remain responsible for enforcing their offers during import.

- `copy_bytes` drives conversion time. It counts only logical payloads.
- `retained_bytes` covers migrated slots, tensor carries and retained outputs
  copied across scopes. A shared owner adds no slot storage. Dense values
  use live bytes. A contiguous store charges full capacity even for an empty
  import. Paged stores charge all occupied pages including a partial tail.
  A fresh managed root reserves at least one page. The bound conservatively
  charges occupied pages even if a pool has already funded spare pages.
- `staging_bytes` is the maximum over serial slot imports. For each slot add
  transfer tensors and private import scratch such as a multi-head gather
  row. `kv_staging_bytes()` alone counts only temporary KV tensors.
- `write_bytes` covers the private backing for [explicit KV appends](../genai/WORKFLOW_CHECKPOINTS.md#budget-for-the-next-kv-append).
  A plain budget leaves this at zero. `SwitchBudget::quote` takes these
  four fields as `SwitchStorage`. Only `copy_bytes` affects conversion time.

The graph defines state semantics. The caller knows the next workload,
including which branches coexist. The store knows the physical cost.
Keep these inputs separate. Token counts cannot predict KV rows in
general, and a session version alone cannot predict a writable tail.

| Direct append | Independent import | Existing pin |
| --- | --- | --- |
| Dense tensors | Full successor | Full successor |
| Paged | Pages beyond the import | Growth plus one page if the partial tail must split |
| Contiguous bank | Zero if within capacity | Full bank on divergence, otherwise zero |

`KvRowStore::imported_append_footprint` excludes storage already charged
by import. `StoredKv::append_footprint` checks the live pin. Both are
optional and must fail closed for an unknown cost. Report private
destination bytes and the payload copied on divergence separately.
A split page copies a page. A split bank copies only the valid prefix.
Leave unrelated workspace, full tensor fallback and later writes in the
caller estimate.

For a live tail, first check for longer pins. Only if it is otherwise
writable, call `KvAppendBatch::first_writer` with the same owner and
unit index for every alias. One comparison admits at most one first
writer per unit. Price all further writers as independent splits. Managed
placement walks slot names in sorted order and retains only the per-slot
counts and costs. Recheck both costs before staging. A sibling can raise
them without changing either session stamp. A lower total cannot hide a
higher per-slot cost. The forecast grants no write access and execution
must still check actual capacity and sharing.

Custom stores implement `KvRowStore::import_footprint` to give bounds on
retained storage and private scratch for this geometry. Include the largest
scratch of any supported route. Session adds its own transfer tensors.
An unknown bound makes `consider` return an error without displacing a
previous offer. Callers can still make an explicit, governed transfer.

```text
net saving = turns × (current time − candidate time) − setup − ceil(copy time)
peak extra = retained_bytes + staging_bytes + write_bytes + execution_host_bytes
```

Require a strict gain over the margin and a peak within headroom. Choose
the largest net saving, keeping the first offer on ties. For example, a
40 ns gain per turn and a 40 ns copy break even in one turn. At four
turns even a 56 ns copy leaves 104 ns. These are illustrative inputs.

Both placement APIs keep the ordered list of migrating slot names and
their negotiated routes alongside the winning price. This includes
block row counts and empty migrations. A different route can fit the
same scratch budget or exchange places with another route in the same
group. Compare the actual slots before staging any imports. A change
requires a fresh decision. The store also checks its route when staging
each migration. The offer holds no history pins or allocation grants.

For named generation sessions use [one offer per peer](../genai/WORKFLOW_CHECKPOINTS.md#compare-destinations-for-a-live-generation-session).
`Engine::quote_managed_session_handoff` uses the same slot plan and
pricing rule. An initial or reset session has no committed frame and
charges only the caller's execution allowance. The offer owns both
version stamps and keeps its decision private. Installation checks both
stamps, package identity, transfer bounds and requested writes again.
Choose the publication boundary explicitly.

- `offer.install` publishes the transfer immediately and retires the
  source. A later generation failure leaves the destination in charge.
- [`offer.generate`](../genai/WORKFLOW_CHECKPOINTS.md#commit-the-move-with-the-first-response)
  publishes the transfer and a buffered reply together. This covers the
  case where the prefix fits but the next full forward fails.

```text
A at n, B at m ── recheck quote ──► B private tables at n
      │                                     │
      │                           generate without delivery
      │                                     │
      ◄──── error or cancel ──────── B private tables at n+1
      │                                     │
  A at n, B at m                reserve keys, check cancellation
                                            │
                              B owns n+1, retire A, return reply
```

An exclusive destination borrow lets the same interpreter execute with
private cells, effects, outputs, slots, token count and version stamps.
The scheduler, executable graphs and memory authority remain in place.
A scope guard restores the original tables before any publication. The
inner commit can only advance the private state. The outer commit moves
the already funded entries into the target and invalidates its old
version once. No second checkpoint copy is needed. Budget for table
capacity and response buffering alongside the new state. Source cleanup
is reported separately so a cleanup error cannot hide a committed reply.

For tensor workflow placement the first forward is part of the move.
Use distinct labels and route the next call by the committed label.
`None` means the incumbent ran this turn. A quote reserves nothing.
Recheck transfer and write bounds before moving and enforce grants
during execution. Failure leaves the source in charge. Retry explicitly
from that cut. The caller owns telemetry and isolation policy.

#### Commit the provider change with its first successful turn

When the first forward may exceed the new provider's capacity, keep the
original worker in charge through the decision. Use the same package
admission and copy budget as `plan_resume`. The destination also needs
enough memory for a private forward while the original cut stays pinned.

```rust,ignore
let one = std::num::NonZeroUsize::MIN;
let pending = source.attempt(&mut state, one, control)?
    .advance_resumed(&mut destination, inputs, max_host_bytes)?;
let outputs = pending.publish(one)?;
```

```text
committed A, turn n ──► private copy or shared pin on B ──► B runs turn n+1
        │                                                        │
        ├─ migration or execution error, drop, cancel ◄───────────┤
        │  A still owns n. Retry explicitly.                     │
        └─ publish wins ◄─────────────────────────────────────────┘
           B owns n+1. Return accepted outputs once.
```

Each `advance_resumed` stages one move from the last retained turn. Use
`advance` on the current program for subsequent local turns. Inspect
provisional tensors under a borrow. Only the published prefix decides
ownership. Rewind removes the discarded provider changes along with their
outputs. A committed round trip A → B → A starts a fresh lineage, even
though it ends on A. If every move was discarded, the original replay and
promotion rights survive. No failed dispatch implicitly runs a second time.

### Opening a managed package

A selected program can own its graph bindings. The application supplies
providers, allocation scopes, history limits and optional per-slot storage
overrides. The directory or single .nxrtpackage file supplies the program and the model files.

```text
inference_metadata.json  -> select root or named program
                            walk calls, loops and alternatives
                                 |
            +--------------------+----------------------+
        sum.onnx            populate.onnx          inspect.onnx
        tensor            opaque A,B -> A',B'       reads A'
            |                    |
            +-- one bias.bin map +       shared across both graph loaders
                                 |
                        ManagedWorkflow
                         /            \
                  worker A         worker B
                  private state    private state
```

```rust,ignore
let mut program = ManagedWorkflow::open_package(root, None, options)?;
let mut state = program.start(&[])?; // empty slots, package-defined tensor seed
let output = program.run_tensors(&mut state, inputs)?;
let [keys, values] = state.export_kv("left")?; // independent Host copies
```

For a required KV slot use `program.initial_kv("left", [k, v])?` and pass
`&[("left", initial)]` to `start`. All consumers constrain the import.
Changing owners requires a new import. No provider handle appears on disk.

When authoring a package, put only tensor ports in the component tensor
inventory. Bind opaque inputs through each workflow's slot groups. Mobius
checks each invoked state input against the graph's qualified type. For
a writer, choose one public successor descended from that exact input.
A read-only binding cannot hide an update. An unselected branch has no
publication effect. Assembly and session binding use the same IR lineage
proof. Only a live session supplies capacity and storage.

The loader accepts one native inference metadata file, bounded by the
caller's text limit. It validates the document, resolves only the selected
graph closure and loads explicitly declared tokenizer assets. It uses the
same compiled bindings as the in-memory API. The source graph keeps opaque
ports through admission. An FP32 bias Add on a public rank-four row can
prove its shape when the immutable bias cannot expand any axis. The graph
still executes that Add. Declared tensor dtypes, ranks and fixed axes must
agree with known graph facts. Symbolic extents are checked at execution.

Keep the root and all payloads immutable while in use. Canonical payloads
must stay under the root. Programs retain their mapping grants and share
read-only assets across workers. This API requires explicit
state and fixed ONNX components. The generation driver also accepts an
explicit runtime token-policy binding. It excludes external effects, custom
preprocessing, adapter services, speculative drivers and hardware requirements.
An archive supplies binary ONNX graphs, optional standalone JSON
tokenization and STORE external data. Use directories for keyed containers.
The loader reads the selected members and checks CRC before use, including
one complete pass over each selected external file. It maps the exact byte
interval from the same open file without extracting files. The host remains
responsible for provenance and immutability.

The [relocation test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package.rs)
and [text generation test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/generation.rs)
exercise Mobius assembly and run from a directory and a ZIP after removing
the source. The non-language case compares three successive outputs and
each committed K and V against explicit invocations. It also checks a
nonzero literal and [artifact seeds](../genai/MODEL_PACKAGE.md#tensor-input-assets),
paged and dense slots, one external mapping and rejection
of a bias that would change the number of rows.

### Generating with opaque state

Messages, raw text and token IDs can all feed the same generation workflow.
If the application accepts messages, render them with the template from
`engine.models()?.prompt_template` before submitting the request. The template
supplies no execution authority. The workflow decides how many tokens to
prefill together, how to feed predictions back and when to stop.

```text
application -> GenerateRequest -> generation driver -> workflow interpreter
                                                        |           |
                                                graph calls     token policy
                                                private KV      if delegated
                                                        |           |
                                                  validate output
                                                         |
                                               commit KV and carries
```

```rust,ignore
let mut engine = Engine::from_workflow_package(
    root, None, &config, capacity, None,
)?;
let request = PipelineGenerateRequest::new(request).with_session_id("turns");
let result = engine.generate_with_pipeline_request(request)?;
let [keys, values] = engine.export_workflow_kv("turns", "left")?;
engine.forget_workflow_session("turns")?;
```

Here `"turns"` is an application name in the interpreter. For an Engine
handle use [the session ID and its matching cleanup operation](../state/STATEFUL_INFERENCE.md#choose-a-session-name).

This entrypoint currently takes one sequence per turn on Native CPU,
empty initial slots and commit-only publication. An unnamed request owns
its history for one turn. A named request reuses its committed head.
Cancellation or validation failure before commit leaves that head unchanged.
A disconnected consumer after commit cannot roll back the turn. For
explicit initial values use the managed workflow API above.

For an independent branch within the same engine, use the standard
session API. A token workflow needs a slot with a successor or a
session carry. Read-only slots alone cannot remember a conversation.

```rust,ignore
let parent = engine.create_session()?;
engine.generate_in_session(parent, first_turn)?;
let position = engine.session_position(parent)?;
let plan = engine.prepare_session_fork(parent, position)?;
let child = engine.fork_session(plan)?;
engine.close_session(parent)?;
let reply = engine.generate_in_session(child, next_turn)?;
```

Preparation checks branch access across all participating groups and
pins the committed slot frame alongside the tensor carries. Publication
checks the parent version again, even when the token position did not
change. Parent and child can then advance or close independently.
An uninitialized session stays lazy in both branches. Raw workflow
names share the same namespace, so generated IDs skip live names.
Tensor-only checkpoints and portable tensor state files cannot capture
a managed generation session.

Slot capacity limits storage even if the graph selects its own tokens.
Only an explicit deployment context ceiling requires the runtime to
measure a generation clock. The [server](../genai/MODEL_PACKAGE.md#inspecting-running-and-serving-the-root-workflow)
moves the inspected package to the ordinary owner thread.

The [generation test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/generation.rs)
uses a three-token prefill and one-token feedback. Changing logit bias
changes the selected token and the actual rows in history.

## Version semantics

**Ownership across calls.** An explicit value edge identifies a version. A slot holds a reference across invocations. Only a successful transaction advances the selected heads.

```mermaid
flowchart TD
  G["Group of slots"] --> A["Pin committed KV and recurrent state"]
  A --> K["KV update"]
  A --> H["Recurrent update"]
  K --> T["Resolve required completions and expected versions"]
  H --> T
  T -->|all valid| P["Atomically publish both successors"]
  T -->|failure or conflict| F["Discard staged changes and retain published heads"]
```

A stateful computation describes a transition. For instance, two decoders can
extend one prefix differently while a third request reads the original. Choosing
one result, cancelling a request and reclaiming a page are separate decisions.
The caller retains the old version until it chooses a successful successor.
A model never obtains a writable pointer, a session identity or a page table.

```text
                     s0 = graph input KVCache
                      |           |              |
                append A      append B      read old
                      |           |              |
                     sA          sB              Y0
                    /  \        /  \
                 read return  read return ------> named state outputs
                   |            |
                   YA           YB
```

Each edge is immutable. Dropping A cannot change B or the old read. A projection
can stay internal when its tensors are only needed for decomposition.

## Publishing a bundle between calls

The optional [session coordinator](../../crates/nxrt-session/src/state/publication.rs)
is independent of the ONNX domain. The application decides which values
must move together. For a stochastic solver, new latent samples without
the corresponding random stream and solver position would be unusable.
Put all three in one immutable bundle. A classifier needs no handle.

```rust
let state = StateHandle::new(initial_bundle);
let peer = state.clone();
let expected = peer.version()?;            // cheap token during an external wait
let saved = state.pin()?;                  // optional repeatable read
let ticket = peer.reserve(&expected)?;     // stale or busy fails before execution
let candidate = run_step(ticket.base().get())?;
let committed = ticket.publish(candidate)?;
let branch = saved.fork();                 // independent head sharing old bytes
let restored = state.reserve(&committed)?.restore(&saved)?;
assert!(restored.epoch() > committed.epoch());
```

### Reading selected rows together

Suppose a writer updates A and then B. Two separate reads could return
old A and new B, a pair that never existed. Use `pin_many` when one
invocation needs a consistent view across independent heads.

```rust
// Resolve and authorize the requested IDs in the caller first.
let selected = StateHandle::pin_many(&[&b, &a, &b])?;
assert_eq!(selected[0].version(), selected[2].version());
let update = b.reserve(selected[0].version())?;
```

The coordinator briefly locks the distinct selected heads in a common
order. It returns pins in request order, or fails the whole read with
the first revoked input index. The caller can reuse the pins in another
session. The directory mapping IDs to handles must itself be stable
during selection. Independent commits remain visible individually, so
new A with old B is valid. Put coupled writes under a single bundle root.

The [indexed CPU test](../../crates/nxrt-session/src/state/publication/tests/indexed.rs)
shares a frozen embedding table across two sessions. ONNX Gather selects
the requested rows and Add applies only their pinned corrections. A
256 KiB table exceeds the 64 KiB governed CPU buffer budget. This bound
covers tensor payload staging, excluding model weights and caller memory.

### Publishing a single successor

```text
                 handle + clone
                       |
                  committed A ─────── pin ─────── fork, new lineage
                       |
               reserve for A
                       |
            stage privately, no lock
              /                 \
       cancel or drop        publish B
       A stays visible       B becomes visible
              |                 |
        release backing only after last use
```

A version token carries an in-process lineage identity and an epoch.
Reusing the same application slot for another handle creates a fresh
identity. A write ticket reserves one attempt. Its cancellation observer
can only abort that attempt, and returns its original result if publication
won the race. An aborted write releases its reservation immediately.

**Cancellation revokes the right to publish. Execution may finish.**
An admitted forward can finish in private, including a fused or captured
graph. The runtime checks cancellation at invocation boundaries and
arbitrates cancellation against publication atomically. For example,
a paged chunk checks between tokens, even during sparse replay. It needs
no layer boundaries or provider interrupts. A provider can stop early
when safe. Releasing a reservation never makes in-flight storage reusable.

An exact replica install checks the logical version and the precise
source backing again after comparison. Existing pins keep their original
allocation. Restore and reset advance the epoch even for identical data.

The payload must own its storage and credits and remain immutable through
shared references. The caller validates the candidate. The coordinator
provides no device wait, durable receipt or cross-process identity.
An asynchronous queue must keep submitted work, its input pins and its
private outputs alive until all consumers finish. Publish only on successful
completion. The [tests](../../crates/nxrt-session/src/state/publication/tests.rs)
model this boundary with delayed callbacks, slot reuse and an independent
reader. They also compare 4,096 operations against a deep-copy oracle.
Each simulated migration queues two copies from the same pin. Randomly
ordered completions distinguish an advanced epoch from an intervening
replica install at the same epoch. In either case the losing callback
must leave the current backing untouched.

### Recover a lost response without running the model again

Suppose two clients both expect version 10. One wins, publishes version
11 and loses its response. A retry with version 10 is stale for **both**
clients. Only the winning reservation can identify the committed result.

`WriteTicket::receipt()` shares the existing attempt's completion cell.
Polling `outcome()` returns `None`, `Aborted` or `Published(version)`. It
grants no cancellation authority and retains no model state. It remains
readable after the next commit, reset or owner teardown.

For bounded in-process recovery, the serving owner can opt into
[`nxrt_engine::operation`](../../crates/nxrt-engine/src/serving/operation.rs).
Keep one window per authenticated scope. Assign increasing numbers **at
admission**. Retries present the original number, input digest and base
version, including its lineage. Hash a canonical encoding of all semantic
inputs including the model revision, adapters, conditioning and sampling
options. Keep the window outside the executor so a reload need not lose
the reply. Do not let callers select another principal's window.

```text
reserve(head, key) ───► ticket ──► private candidate ──► publish
          │                                 │              │
          └── record with receipt ◄── stage result         │
                     │                                     │
                     └──── recover(key) ◄── exact outcome ─┘
                                  │
                           acknowledge → retire
```

```rust
let (ticket, slot) = window.reserve(&head, &key)?;
let proposal = stack.stage(ticket, &tokens, advance)?;
let pin = proposal.publish_prefix_with(accepted, |_, rows| {
    slot.stage(make_owned_reply(rows)?)?;
    Ok(())
})?;
// Keep the record through delivery. If the reply is lost, consult
// window.recover(&key) before making another reservation.
```

|Observation|Action|
|---|---|
|Pending|Wait for this attempt. Polling cannot cancel it.|
|Aborted|Retry the same key if the expected state still matches. Late slots cannot attach to a replacement ticket.|
|Committed with a result|Use the retained result and original version even if a later call has already committed. Acknowledge delivery separately.|
|Committed without a result|The state advanced. Reconstruct the reply separately or report it unavailable. Do not sample again.|
|Unknown or stale without a receipt|Reconcile the uncertain outcome. A stale epoch alone proves no particular commit.|
|Different digest or base|Reject the conflicting use of the operation number.|

The window counts records. Store compact immutable replies or references
with their own memory grants. After acknowledgement or explicit
abandonment, call `window.retire(&key, &receipt)` with the `OperationReceipt`
returned by `Aborted` or `Committed`. A delayed acknowledgement for an
earlier abort cannot retire its replacement, even when both aborted at
the same version. A full window refuses more work. Retired and skipped
numbers stay closed. There is no automatic expiry.

The [paged regression](../../crates/nxrt-engine/tests/state_kv_pages/layers/receipts.rs)
loses a partial-acceptance response, commits another step and releases all
KV pages before recovering the first result.

#### Reopen a scope after losing the process

The caller must fence old workers and durably record the highest operation
number **before** dispatch, including outstanding intents. Reopen with
`OperationWindow::resume_after(limit, issued_through)`. This restores only
an admission bound. Every number through that bound returns `Unknown`, even
with a matching digest and a fresh state handle. Reconcile the checkpoint
and journal before issuing new work. If the bound is unavailable or
exhausted, close the old scope. Use `new` only for a fresh scope.

For a portable Engine session, [commit the reply with its exact checkpoint](../state/NATIVE_SESSION_STATE.md#save-a-reply-and-its-exact-session-together).
The application owns the operation journal. The engine checks the local
version before export or replacement. Restoring the file creates a fresh
local version without reopening old operation numbers.

External effects belong to the workflow. The [restart fixture](../../crates/nxrt-engine/tests/state_kv_pages/layers/receipts/restart.rs)
drops the paged model and window between completed writes. It records a
committed tool request under a stable call ID before dispatch. If the
result is missing, it checks the service before retrying. An unavailable
service leaves the result uncertain. Acknowledged replies stay closed.
This tests the protocol with a mock service. Atomic journal storage,
delivery deduplication and crash durability remain caller responsibilities.

### Waiting for memory or an external result

Save the original `StateVersion` before the wait. It retains identity
without retaining KV pages. After an allocation failure, drop the failed
attempt and retry the same operation only after observing its abort.
Reserve against the **original** version. A competing writer can make
that reservation busy and then stale while the request waits for memory.

For a tool call, remember the version that produced the request. When
the result arrives, include that version and the result's input digest
in the new operation key. A reset revokes the old handle. A replacement
in the same scheduler slot has a distinct lineage even at the same epoch.
If the application needs a branch at the original cut, retain a funded
`VersionPin` before dispatch and explicitly fork it. Otherwise reconcile
against fresh inputs. The runtime never appends to a newer edit on its own.

### Sharing immutable resources between sessions

Pass the same `SharedWeightGroup` handle to each builder that may reuse
immutable weights. Cloning the handle preserves identity. Constructing a
second group with the same label creates an independent live registry.
A session's `SharedWeightSessionGuard` registers Host weights, obtains
packed EP weights and attaches shared contexts. The guard identifies both
the registry and the member that will release the references.

```text
SharedWeightGroup
  ├─ guard A ─┐
  └─ guard B ─┴─ WeightId → Host backing
                 (EP namespace, WeightId) → compatible pack
                 (EP namespace, context key) → compiled context
```

Only a successful creation establishes the weights resident in a
context. Joining another profile adds a reference without changing that
inventory. A provider with a persistent context, such as QNN, retains
one membership for its identity. Use a fresh provider to join another
group.

A builder derives placement credits from its membership. Reuse
`PlacementControl` freely across groups. For a standalone estimate use
`PlacementPlanner::with_shared_weight_group(&group)`. Count each resident
content ID once per estimate and cap its credit at the modeled bytes of
that initializer. For example, a 16 KiB padded pack of an 8 KiB weight
saves at most 8 KiB in a model that budgets source bytes. A second
distinct 8 KiB weight still needs its own budget.

A second session can finish planning just as the last producer closes.
The planner therefore checks and pins published resources under the same
registry lock. Each candidate gets a stable inventory for scoring, budget
checks and reporting. An unfinished build contributes no credit.

```text
producer    prepare pack ────────── drop
                              │
builder                    pin ─────────────── release
                                    │
consumer                         acquire pack ────────── drop
```

The pin preserves the registry entry so a consumer can still find it by
key. It creates no session or profile. The builder releases unselected
providers after planning and the remaining pins on success or error.
Standalone estimates release pins before returning the report. Keeping a
report never keeps an artifact alive.

### Passing tensor state between sibling sessions

Use [explicit Host feedback](../../crates/nxrt-session/src/state/feedback.rs)
when two programs agree on what a set of tensors means but name their ports
differently. The application issues one spec per compatible model, state
semantics and isolation scope. Both builders must use the same
`weight_sharing_group(&group)`. Sharing weights alone grants no access to a
request. Only a ticket for a matching spec authorizes a step.

```rust
let spec = TensorStateSpec::new(&group, vec![TensorSlot {
    name: "history".into(),
    dtype: DataType::Float32,
    shape: vec![StateExtent::Fixed(32)],
}])?;
let mut a = first.bind_state(&spec, &[GraphStateBinding {
    slot: "history", input: "past", output: "tail",
}])?;
let mut b = second.bind_state(&spec, &[GraphStateBinding {
    slot: "history", input: "window", output: "updated",
}])?;
let head = spec.start(vec![("history", initial)])?;
let step = a.run(head.reserve(&head.version()?)?, &[("frame", &frame)])?;
drop(a);
let next = b.run(head.reserve(step.state.version())?, &[("signal", &signal)])?;
let history = next.state.get().get("history").unwrap();
```

Bind every slot once. The caller assigns semantic roles to local ports.
A guarded graph additionally checks complete K,V feedback against its source
append chains, then rechecks capacity and visibility as usual. Declare
multiple slots for coupled values such as a latent and its momentum, or
a sample ring and its write cursor. The session borrows the pinned inputs,
moves owned Host outputs into one successor and returns other outputs in
graph order. A returned pin always names that exact commit. Keep a pin to
branch or restore, or only its version to avoid retaining old data.

`run_with_decision` exposes the complete validated output list to a
synchronous decision before publication. Return `Abort` to discard all
outputs. The callback may race cancellation, so defer external effects
until a successful receipt. Use explicit RNG feedback where rollback is
required. Binding refuses implicit node state and incomplete inventories.

An application can lend a fixed-width Host frame to the same execution
and publication path. It may overwrite or return the source buffer as soon
as staging returns, even if it has yet to decide whether to commit.

```rust,ignore
let ticket = head.reserve(&head.version()?)?;
let candidate = {
    let view = HostTensorRef::new(dtype, &shape, &frame_bytes)?;
    feedback.stage(ticket.base().get(), StateInputs::ScopedHost(&[("frame", view)]))?
};
drop(frame_bytes);
if accept(&candidate.outputs) {
    let committed = ticket.publish_pinned(candidate.state)?;
    deliver(committed, candidate.outputs);
}
```

Use one `nxrt_session::state::StateInputs` per call. Pass named tensor
references directly or choose `ScopedHost` for contiguous fixed-width
inputs. Use `Tensor::borrow_host()` to include an existing Host tensor
in a borrowed batch. The same choice applies to guarded calls, feedback
(including growth), raw opaque invocations, bound slots and direct
`ManagedComponents` calls. A staged chunk or trajectory can outlive each
step’s input buffers. Each step rechecks its masks and write addresses.

```rust,ignore
let feeds = [("q", query), ("k", keys), ("v", values)];
let outputs = session.invoke(StateInputs::ScopedHost(&feeds), &[("past", &history)])?;
```

Direct KV rows and additive masks need aligned, little-endian FP32
storage on a little-endian host. A rejected loan leaves the prior version
available for retry. A feed retained as a replacement field in a row plan
gets an independent copy funded by the selected Host provider.

Tensor fragments follow the executor’s synchronous Host loan contract. An
aligned read-only input can bypass staging. A misaligned buffer or an input
returned directly as a graph output requires independent storage. No
external pointer enters a retained signature or candidate. This does not
authorize asynchronous use of foreign surfaces. The [sensor test](../../crates/nxrt-session/src/state/feedback/tests/sensors.rs)
runs a 1 MiB frame with 64 KiB of governed CPU buffer funding, reuses the
frame across streams before publishing, and discards late and cancelled
updates. Each stream owns its own handle. Its caller decides how to order
frames and enforce deadlines.

This reference path replaces full tensors. It can copy borrowed output
storage and materialize the entire present cache. It gives no guarantee of
bounded device scratch or page reuse. See the [Native CPU examples](../../crates/nxrt-session/src/state/feedback/tests.rs)
for cancellation, flush, branch isolation and cross-session attention.

The latent solver and three-sample ring tests run with a zero-byte CPU
workspace pool. The same configuration rejects an FP16 Softmax needing
96 bytes of staging. This limit applies to governed workspace only.
Both examples tear down every session before resuming from a checkpoint.
The solver compares its output bytes with uninterrupted execution.
The ring retains its last samples for the caller and restores the empty
bundle to start a new stream. Cancelling that restore leaves the samples
and cursor intact. A fork can independently overwrite the next position.

### Share scratch between synchronous Host phases

A pending publication can outlive its kernel workspace. For example, a
solver may let another session run while deciding whether to accept a
candidate. Attach a clone of the same governed `HostWorkspacePool` to both
providers via `CpuMemoryResources::with_workspace_pool` inside one trust
scope. A shared weight group or common budget alone does not share scratch.

```text
A   reserve → compute → return scratch ───── decide → abort
                              ↓              ↑
B                          borrow → compute → publish
```

The Native CPU provider automatically returns completed `StepScoped`
workspace to this pool. Reuse preserves its allocation identity and charge.
One larger loan can cover the next smaller phase if role and alignment
agree. Independent active reservations need independent backing. A narrow
budget can require the scheduler to run the two phases serially. Releasing
a lane pin allows return at the next completion boundary.

Keep outputs and committed feedback independently owned. Do not pool a
captured address or assume an asynchronous provider has fenced. The
[real Session matrix](../validation/state-kv/scratch.md) checks these Host
lifetimes, overlap, funding failure and retry.

### Resize a Host prefix during a sibling step

Consider a stereo recorder whose next graph has space for five frames.
Two frames are live in the three-frame graph. A flat copy would put the
second channel at the wrong offset and preserve stale samples. The same
problem occurs when a decoder changes its attention capacity.

```text
                         immutable version n
                  ┌───────────┴────────────┐
             audio and power             cursor
         [L L x] [R R x]                   │
                  │ copy each live span    │ borrow
         [L L · · ·] [R R · · ·]           │
                  └───────────┬────────────┘
             first step on the larger graph
                              │
                 publish n+1 or keep n
```

Each dot comes from the destination initializer. Use the same spec and
weight group for both graphs. Declare each variable capacity with
`StateExtent::AtMost`. The application chooses a compatible profile and
supplies the valid length for each changed slot from the reserved cut.
The spec alone cannot prove that unused rows are disposable.

```rust
let ticket = head.reserve(&expected)?;
let changes = [
    PrefixResize { slot: "audio", axis: 1, live: 2, initializer: &audio_seed },
    PrefixResize { slot: "squares", axis: 1, live: 2, initializer: &power_seed },
];
let plan = larger.plan_resize(ticket.base().get(), &changes)?;
let cost = plan.cost();
let staged = plan.stage(&[("frame", &frame)], destination_byte_limit)?;
let committed = ticket.publish_pinned(staged.state)?;
```

The [planner](../../crates/nxrt-session/src/state/feedback/growth.rs)
checks every destination input before copying. The limit covers the sum
of copied and initialized bytes. Seeds, borrowed slots, graph workspace
and outputs have their own lifetimes. The resized inputs are private.
The committed version advances once, with the first successful graph
step. Drop the ticket on failure or include the staged outputs in a
larger transaction. Old snapshots and forks keep the original shape.

The [Native CPU test](../../crates/nxrt-session/src/state/feedback/tests/growth.rs)
checks 32 copied bytes, 48 initialized bytes and a 16-byte borrowed cursor.
It compares every successor against a recording that started at the larger
capacity, including after cancellation, retry and source Session drop.

This operation requires contiguous, byte-addressable Host elements and
one changed axis per slot. The live prefix must fit both capacities.
Shrinking discards only padding. Omit unchanged slots from the list.
A wrapped ring needs explicit reordering.
A guarded KV import takes its full physical extent as history and rejects
padding. A profile requiring missing auxiliary state needs reconstruction
or replay. The [fixed Host decoder](../genai/MOBIUS_WORKFLOW_PRODUCER.md)
uses the same `HostPrefixCopy` after proving its graph-specific transfer
contract. It can switch owners between steps without running a forward.

### Keep fixed feedback on a Device stream

For example, an iterative solver must keep its position and velocity at the
same iteration. A successful enqueue only means the provider received the
work. It may still be reading the old position or writing the next velocity.
Use [resident feedback](../../crates/nxrt-session/src/state/feedback/resident.rs)
when a trusted strict Device plugin can run the whole fixed graph on a
stream. This path reuses the existing plugin ABI and the same spec, weight
scope, complete inventory and port checks as Host feedback. Ordinary tensor
sessions and the synchronous KV row interface are unchanged.

```text
Host seed ── explicit upload ──► committed device bundle
                                          │ reserve
                                          ▼
ordinary resident inputs ──► enqueue(ticket, outputs, scratch)
                                          │
                       PendingResidentStep owns all submitted loans
                                          │ finish → Compute result + Flush
                   ┌──────────────────────┼────────────────────┐
             missing fence         failed or cancelled      success
             quarantine               retire loans            │
                                                               ▼
                                                  ReadyResidentStep
                                          optional bounded inspection
                                              │              │
                                    drop and abort     publish once
                                                             │
                                                   new pin + outputs
```

One plan binds one compiled runtime with invariant, nonempty state tensors
and static I/O. Bind all state pairs, even when input, output and schema
orders differ. Unknown implicit state, a foreign owner or a split partition
fails admission. Use ordinary tensor placement when these conditions are
unavailable. A submitted failure is terminal for that attempt.

```rust
let program = session.resident_program()?.require_owner(&provider)?;
let plan = program.prepare_feedback(&spec, &ports)?;
let head = plan.start(host_state)?;
let first = plan.warmup(
    head.reserve(&head.version()?)?, &inputs, &mut first_outputs, scratch_limit,
)?;
let first = first.publish()?;
let mut scratch = first.scratch;
let ticket = head.reserve(first.state.version())?;
// Send the attempt handles to the request thread. Keep the ticket here.
let receipt = ticket.receipt();
let cancel = ticket.cancellation();
request_owner.send((receipt, cancel))?;
let pending = plan.enqueue(ticket, &next_inputs, &mut next_outputs, &mut scratch)?;
let ready = pending.finish()?;
let committed = ready.publish()?;
```

- Open the plan and use its resident values on one thread. Supply ordinary
  resident inputs in graph order, omitting bound ports. Use `upload_input`
  with a compiled input index for explicit transfers. Provide a distinct
  exclusive allocation for every output in graph order via `plan.stream()`.
  A bounded warmup executes a real step. Its scratch is evidence for this
  invocation only. A larger request can fail.
- A request handler can keep a passive `WriteReceipt` or receive explicit
  authority to call `WriteCancellation::cancel` on disconnect. Both refer
  to one attempt and hold no device buffers. Cancellation and publication
  resolve the same decision exactly once. A late cancellation returns
  that attempt's outcome even after a retry or owner teardown.
- An abort releases the logical writer immediately. The runtime can
  still be busy. Always finish to observe errors. Dropping a pending step
  cancels and may block to drain the stream. Compute failure with a successful
  fence permits retry. Failed fencing quarantines the physical loans and
  runtime, including on cancellation. Recover from a separately retained
  checkpoint when that device can no longer be read.
- Use `publish()` when no inspection is needed. This path performs no Host
  readback. Publication rechecks the exact attempt and rejects a runtime
  quarantined by a later submission. Independent pending work on the same
  plan can delay readback without invalidating a completed result.
  A fork pins the complete old bundle. Recycle a retired pin with
  `try_into_value`, then `into_values` in schema order. Each tensor must still
  pass `try_into_allocation` before reuse. Neither a shared pin nor a pending
  reader permits overwriting its storage.
- An old pin retains readback even after the Session and plan drop.
  Use `download(&host_allocator)` for a full Host snapshot. For a lossless
  change of Device plan use the explicit handoff below.

#### Decide after the fence

Suppose a solver needs to check an ordinary residual before accepting an
update. A device tensor handle would let another dispatch retain that result
even if the solver subsequently vetoed the update. Instead, the decision
can inspect a temporary Host copy of an ordinary output. Select by index in
graph order after removing feedback ports. The limit bounds one readback.
The stream lends its synchronous transfer workspace to the inspection.
Repeated checks of the same shape reuse the Host allocation after warmup.
Each check still copies the selected output. Nested checks need separate
storage while the outer bytes are borrowed.

```rust
let accepted = ready.publish_with_decision(|candidate| {
    let ok = candidate.with_readback(0, max_residual_bytes, residual_is_finite)?;
    Ok(if ok { StateDecision::Publish } else { StateDecision::Abort })
})?;
if let Some(committed) = accepted {
    deliver(committed.outputs);
}
```

The decision runs once, outside the state lock. Keep derived values private
and propagate any sibling error. A veto, error or unwind drops the private
outputs. Cancellation can still win before commit. Only a successful
publication yields Device handles. To preserve a previous result, keep it
and use separate destination allocations. A fixed cycle refuses to write
an output bank with an outstanding reader. This profile accepts or rejects
the whole invocation and cannot publish a truncated suffix or atomically
commit multiple independent heads.

The [publication tests](../../crates/nxrt-session/src/state/feedback/resident/tests/publication.rs)
inject a sibling failure after writes, a lost fence and a readback failure
after copying. They also check that a veto permits another attempt with
the same private bank while the old published result remains unchanged.
For the fixed-bank case with a matching trusted CUDA plugin, set
`NXRT_CUDA_PLUGIN_PATH` and run
`cargo test --locked -p nxrt-session --lib cuda_fixed_output_veto_preserves_the_old_result -- --ignored`.

[Tests](../../crates/nxrt-session/src/state/feedback/resident/tests.rs)
use a compiled C plugin whose second result becomes valid only during Flush.
The paired test swaps output order, discards a warmup and commits eight steps
with two initial uploads, recycled output banks and no intermediate Host
transfers. Other tests inject Compute and fence errors, cancel before and
after the fence, reserve a replacement writer and revoke a pending lineage.
Run `cargo test --locked -p nxrt-session --lib state::feedback::resident`
on Linux or macOS. For hardware qualification on Linux set
`NXRT_CUDA_PLUGIN_PATH` to the matching trusted CUDA plugin and run
`cargo test --locked -p nxrt-session --lib cuda_paired_history_reuses_fenced_outputs -- --ignored`.
The local C callbacks test ordering and ownership. Actual CUDA overlap,
device memory peaks and capture remain unverified.

### Feed a completed value to a second Device plan

An encoder and a streaming decoder can each own a different recurrence.
Pass the encoder's published feature tensor to an ordinary decoder input.
Each step commits independently. No common state spec, shared weights or
joint write ticket is needed. Keep the two plans in an authorized scope.

```text
A state → step A → A successor
               └→ published feature ──┬─ same runtime → retained reader ──┐
                                      └─ independent → read → upload ────┤
                                                                         ↓
B state ──────────────────────────────────────────────────────────────→ step B → B successor
```

```rust
let edge = decoder.plan_input(1, ResidentFeed::Device(encoder.stream(), &published.outputs[0]))?;
let cost = edge.transfer();
let staged = edge.stage(limits)?;
drop(published);
// Drop staged here to cancel, e.g. if the frame missed its deadline.
let feature = staged.finish()?;
let candidate = decoder.warmup(ticket, &[&feature], &mut outputs, scratch_limit)?;
let result = candidate.publish()?;
```

The input index is in compiled graph order. The call to `warmup` takes
only ordinary feeds. Planning rejects feedback ports, foreign source
streams and mismatched types or dimensions before copying.

When the caller knows the dense element order is unchanged, it can
explicitly remove a singleton batch axis before planning the edge.

```rust
// The encoder emits [1, width]. The decoder expects [width].
let feature = encoder.stream().reshape_resident(&published.outputs[0], &[width])?;
let edge = decoder.plan_input(1, ResidentFeed::Device(encoder.stream(), &feature))?;
let staged = edge.stage(limits)?;
drop(feature);
drop(published);
let input = staged.finish()?;
```

The view keeps the dtype and element count and pins the same allocation.
Drop it like any other reader. It grants no write access or cross-runtime
sharing rights. Use graph operations for a transpose, cast or other change
to the element order or values. Both original tensors and views follow
the same transfer rules.

- On the same runtime, zero transfer limits suffice. The staged reader
  retains the output allocation. A fixed producer may return
  `ResidentCycleRun::Pinned` until the last reader releases it. The caller
  can wait and retry that ticket or use independent output storage.
- Across runtimes, budget one payload each for Host staging and the new
  Device input. Staging completes a synchronous readback. The producer
  may now be destroyed. Finishing uploads from those owned bytes.
  Dropping the stage avoids that upload. Bound the number of pending
  frames in the caller. Limits apply per edge.

The [pipeline tests](../../crates/nxrt-session/src/state/feedback/resident/tests/input.rs)
count copies on two small recurrences, check reuse after a pinned output,
and inject a lost upload on the consumer. The producer's committed result
remains readable. To check two independent CUDA runtimes with a trusted
plugin in `NXRT_CUDA_PLUGIN_PATH`, run
`cargo test --locked -p nxrt-session --lib cuda_independent_feedback_consumes_a_published_output -- --ignored`.

If the consumer already has a captured input address, use a
[fixed feed refill](#feed-a-running-cycle-from-another-device-plan)
to update that address between replays.

### Hand a completed Host frame to a resident model

A producer can transfer a read-only lease on part of an audio block or
camera frame. Wait for the producer to finish writing before exposing a
Rust slice. Its owner implements `AsRef<[u8]>`, `Send` and `Sync` and
returns the original buffer to the pool on drop. Keep any memory grant
inside that owner. External Device handles still need a compatible
runtime or an explicit transfer.

```rust
use nxrt_ep_api::HostOutputBytes;
use nxrt_session::state::ResidentFeed;

// Four header bytes followed by two dense stereo samples.
let bytes = HostOutputBytes::retain_slice(ready_frame, 4..20)?;
let plan = consumer.plan_inputs([
    ResidentFeed::Host { dtype: DataType::Float32, shape: &[2, 2], bytes },
    ResidentFeed::Device(consumer.stream(), &delta),
])?;
let cost = plan.cost();
assert_eq!((cost.upload_bytes, cost.shared_bytes), (16, 4));
assert_eq!(cost.peak_staging_bytes, 0);
let feeds = plan.stage(limits)?;
```

Supply dense native-endian elements. Planning rejects the wrong type,
shape, length or alignment. The retained Host range supplies the upload
directly. This avoids a second Host buffer but still copies to Device.
For a single input, `plan_input` followed by `stage` can pause before
upload. Drop the staged value to cancel or call `finish` to transfer.

A completed upload owns its Device data. Its source becomes recyclable
after the last Host reader releases it. If completion is uncertain, the
runtime quarantines the outstanding source and destination together.
An external callback that recycles bytes independently of the lease must
copy them into stable storage first.

### Admit all ordinary feeds before copying

One invocation can need results from several producers. Per-edge
limits alone cannot tell whether the destination can hold them all.
For a graph with inputs `[frame, history, delta]` where `history` belongs
to feedback, supply just the two ordinary inputs in graph order.

```rust
let plan = consumer.plan_inputs([
    ResidentFeed::Device(encoder.stream(), &frame),
    ResidentFeed::Device(controller.stream(), &delta),
])?;
let cost = plan.cost();
let feeds = plan.stage(limits)?;
let step = consumer.warmup(ticket, &[&feeds[0], &feeds[1]], &mut outputs, scratch_limit)?;
let published = step.publish()?;
```

Planning checks every port and source. Synchronous staging reserves
all new Device inputs and one reusable Host buffer before reading.
For 16 and 4 bytes on independent runtimes, allow 20 Device bytes and
16 Host bytes. If the frame already shares the destination runtime,
both limits fall to 4 bytes and the frame stays pinned. Budget the
forward's outputs and scratch separately.

Only a complete set escapes. If a copy loses its fence, the responsible
runtime quarantines the affected storage. The other private feeds drop.
No state head moves. Replan with a healthy source or destination.
For a scheduling decision between readback and upload, use the single
edge API and bound all outstanding frames in the caller.

### Move a completed bundle between Device plans

A second program may continue an iteration from the same logical version.
For example, a solver can switch from a coarse step to a refinement step
without advancing its position or velocity during the switch. Bind each
program to the **same** `TensorStateSpec` and weight group. Each slot must
also have matching concrete dimensions, even for bounded specs. The two
programs may have different local port names or orders.

```text
current pin A at n ──► B.plan_handoff(pin) ──► expected representation A
                               │                         │
                   choose one input at n                 │
                    /                  \                 │
          Device A or replica C      Host checkpoint     │
              /           \                  │           │
     same runtime     independent            │           │
     share buffers    via Host         direct upload     │
              \            │                /            │
                complete private B at n                  │
                   /              \                      │
         into_pin()                install(head) ◄───────┘
       retain read copy          recheck B and exact A
       head stays on A           replace A or reject
```

```rust
let old = head.pin()?;
let plan = target.plan_handoff(&old)?;
let route = plan.transfer(); // inspect before any transfer
let limits = ResidentTransferLimits {
    host_staging: host_staging_limit,
    device_inputs: device_input_limit,
};
let ready = plan.stage(&head, limits)?;
ready.install(&head)?;
let current = head.pin()?;    // same version, destination bindings
assert_eq!(old.version(), current.version());
```

The pin identifies the version and representation to replace. The bytes
can also come from a recovery copy already committed with that value.
`plan_handoff` inspects only that pin and the target. It picks the first
applicable route before reserving any storage.

| Available backing at this cut | Transfer |
| --- | --- |
| Primary already on the destination runtime | Share the primary buffers |
| Committed Device standby on the destination runtime | Share standby buffers and retire its standby role on installation |
| Committed Host checkpoint | Upload directly from retained storage |
| Quarantined primary and a committed Device standby on a third runtime | Bridge from the standby with explicit transfer limits |
| Other cases | Bridge from the primary with explicit transfer limits |

A busy primary or a contended health check does not trigger failover. A
plan fixes its source before costing, including across pauses. If a
sibling loses a fence before the next read, discard the failed plan and
plan again. The new plan can use the standby. Both source and destination
still need to pass the usual access checks. A failed destination needs
replacement even when the input is available elsewhere.

Explicit `with_replica` and `with_checkpoint` select the exact supplied
copy, with the same lineage, epoch, spec and concrete shapes. For example,
use `with_replica(&old)` to require the primary as the source. A direct
`take_over_replica` also requires the supplied replica itself on the
destination runtime. No failed operation implicitly retries on another
route. Transfer limits and runtime health checks follow the selected input.
Installation still requires the representation observed by `plan_handoff`.

- `Shared` requires the exact live plugin runtime. The new plan retains the
  original allocations through read leases. Even a retired source cannot
  recycle them while a destination reader remains. A second binding of the
  same compiled partition can use this path.
- `ViaHost` applies to independent runtimes, including separately compiled
  Sessions on the same device. `bytes_per_direction` counts tensor payload
  once for readback and once for upload. `peak_staging_bytes` is the largest
  slot. The upload uses the readback allocation directly. Before copying,
  the plan checks this peak against `host_staging` and the sum of all new
  destination inputs against `device_inputs`. These per-transfer payload
  ceilings exclude allocator overhead and plugin internals. They reserve
  no global capacity. Default limits permit sharing only.
  This API does not negotiate peer DMA, change precision or resize state.
- `Checkpoint` uses an attached or explicitly selected Host copy.
  The saved Host backing supplies every slot, even when the source is
  quarantined. This route checks the same lineage, epoch, spec and
  concrete shapes before any upload. It needs `upload_bytes` of new
  Device inputs and zero extra Host staging. The caller has already
  paid for the checkpoint. There is no automatic readback on a miss.
- A failed copy with uncertain completion quarantines the affected runtime
  and its outstanding loans. Earlier successful slots remain unpublished.
  A failed readback may make the original runtime unusable. Recover from a
  separate checkpoint in that case. A failed destination upload leaves a
  healthy source usable. Installation refuses a busy or quarantined target.
- The [coordinator](../../crates/nxrt-session/src/state/publication.rs)
  checks lineage, epoch and the exact source representation. A concurrent
  commit or another installation invalidates the staged replica. An existing
  writer retains its original input and can still commit a successor. Quiesce
  writers to keep subsequent steps on B. Old pins, forks and any fixed cycles
  stay bound to their original buffers. Prepare fresh bindings on B.

**What if two moves fit separately but overlap?** A transfer limit
bounds one plan. Use a common governed Host allocator for sessions
sharing a budget. The destination program funds each staged state input
before reading the source, including the unwritten suffix during growth.
A paused cursor holds its charge. Dropping the cursor releases completed
copies. An ambiguous read or upload keeps the corresponding allocation
charged until completion can be proven. Direct shared bindings and
retained Host uploads need no additional staging.

When pressure comes from an idle readback or refill workspace, call
`plan.stream().trim_host_staging()?` on the owning feedback session,
then reserve the still-current head and replan. This releases neither
a pinned checkpoint nor any in-flight or quarantined allocation.

**When is memory committed?** Synchronous startup, handoff, repair,
growth and publication with a standby reserve all new Device inputs and
one Host workspace large enough for the largest staged input before the
first copy. An allocator refusal releases the other reservations without
reading or uploading a slot. Each successful upload returns the workspace
for reuse. A copy with uncertain completion retains the whole allocation
in quarantine, even for a short prefix. Shared slots need no new backing.
Uploading from a retained Host pin needs no workspace unless the layout
changes. Plugin scratch and transfers can still fail. An explicit prefetch
cursor acquires staging and Device backing as needed for each slot, so a
pause never holds capacity for future slots.

**Change recovery storage at a committed version.** By default,
`install` keeps the inherited recovery copy unless it shares the new
primary's runtime. Use `install_with_standby` to choose the next pair
explicitly. For instance, a client can prefetch B while waiting on a tool,
then switch from A to B and keep A available for recovery.

```rust
let old = head.pin()?;
let ready = b.plan_handoff(&old)?.stage(&head, limits)?;
ready.install_with_standby(&head, Some(ResidentStandby::Device(&old)))?;
drop(old);
// The new head owns B and an independent copy on A at the same epoch.
let current = head.pin()?;
let back = a.plan_handoff(&current)?.stage(&head, Default::default())?;
back.install_with_standby(&head, Some(ResidentStandby::Device(&current)))?;
```

Only the initial staging may need copies. Switching back shares both
sets of buffers, retains no chain of older standbys and consumes no
epoch. Both Device runtimes must be idle, independent and healthy.
Selecting a lost primary as the new backup fails. Use the surviving
replica alone or supply a healthy backup. The head changes only if the
exact source representation is still installed. Previously reserved
writers keep their original input pins and publication rights.

To change just the backup, stage a shared handoff on the current primary.
Pass `Some(ResidentStandby::Host(&checkpoint))` to retain a completed
Host checkpoint, or `None` to release the head's backup reference under
pressure. Both kinds of backup must match the primary's lineage and
epoch. Existing readers, forks and in-flight work can delay reclamation.
A new forward needs its own backup decision for the next epoch.

**When the backup fails first.** A completed transfer proves the bytes
were copied. Another submission can still lose a fence before installation.
Recheck every Device standby retained by the destination, including one
inherited from an older pin. This applies to installation, writer takeover,
promotion and restore. An unavailable standby returns
`SessionError::ResidentStandby`. The attempt aborts. The current head
retains its version and write authority. A new read pin from `into_pin` tolerates a busy runtime but rejects
a quarantined one. Existing pins retain their original references.

If the standby is busy, retry publication with a fresh attempt after it
finishes. If it is lost, replace it with a healthy copy or explicitly
choose to retain just the primary. For a historical selection, use the
primary's plan to share its buffers at zero transfer cost.

```rust
let primary = plan.plan_handoff(&selected)?
    .without_standby()
    .replicate(Default::default())?;
let winner = parent.reserve(&parent.version()?)?.promote(&point, &primary)?;
```

This changes only the recovery backing of the resulting pin. It grants
no access to a lost primary and never changes the selected transfer route
or bypasses the version checks. The next forward can still commit a
fresh standby independently.

**Keep a standby without moving the writer.** A completed transfer can
become a read pin. The caller owns its lifetime and pays for any retained
Device buffers. Use an independent runtime for fault isolation.

```rust
let pin = head.pin()?;
let saved = standby.plan_handoff(&pin)?.stage(&head, limits)?.into_pin()?;
// A later attempt on the primary loses its fence before publication.
let current = head.pin()?;
let repair = standby.plan_handoff(&current)?.with_replica(&saved)?;
repair.stage(&head, ResidentTransferLimits::default())?.install(&head)?;
```

Here the standby already owns the committed buffers. Repair needs zero
Host staging and zero new Device payload bytes. A successful intervening
commit makes the saved pin stale. The same rule lets a caller switch
A → B → A using the original pin on A when the epoch still matches.
Every installation creates a fresh representation identity, so a request
planned before the round trip cannot overwrite the result. The
[three-runtime test](../../crates/nxrt-session/src/state/feedback/resident/tests/growth.rs)
also checks that replacing the head between slots stops the next
readback even when a separate Device pin still supplies valid bytes.

For speculative work, replace `stage` and `install` above with a loop.
The caller controls pacing and cancellation without holding a write ticket.

```rust
use std::ops::ControlFlow;
let mut pending = plan.prefetch(&head, limits)?;
loop {
    let (slot, transfer) = pending.next_transfer();
    if !still_needed(slot, transfer) {
        drop(pending);
        break;
    }
    match pending.advance()? {
        ControlFlow::Continue(next) => pending = next,
        ControlFlow::Break(ready) => {
            ready.install(&head)?;
            break;
        }
    }
}
```

Admit the whole route up front. Each advance checks the exact source
before and after one synchronous operation. An in-flight copy runs to
completion. No stream transaction spans a pause. Only a complete replica
can reach the final atomic source check at installation.

```text
Two slots     v (4 bytes)                 x (16 bytes)
Via Host      read 4 → upload 4       →   read 16 → upload 16
Checkpoint             upload 4       →             upload 16
Same runtime           share 4        →             share 16
```

Every arrow is a cancellation point. The bridge reuses the readback
allocation for upload and needs at most 16 Host bytes plus 20 new Device
bytes. A pinned Host checkpoint removes both staging and source readback.
Sharing retains the payload without copying it.
[Fixture tests](../../crates/nxrt-session/src/state/feedback/resident/tests/growth.rs)
verify that a commit, revocation or same-epoch replacement stops the
next transfer and that dropping partial work releases its allocations.

[Handoff tests](../../crates/nxrt-session/src/state/feedback/resident/tests/handoff.rs)
continue the two-slot recurrence after a direct share and after a bridge
between independent plugin Sessions. The compiled C fixture checks copy
counts and injects failures on the second upload and second readback. The optional
`cuda_resident_handoff_shares_and_bridges` test uses the same CUDA setup as
the preceding section. Local fixture results do not establish hardware
latency or overlap.

### Repair a lost Device runtime from Host

A lost fence can make even a committed input unreadable on its original
runtime. When this failure must be recoverable, keep a
[`VersionPin<TensorState>`](../../crates/nxrt-session/src/state/feedback/resident/handoff.rs)
at a healthy commit boundary. If this version came from Host, keep its
original pin. Otherwise download a complete copy before losing the device.
If the primary is already quarantined, `host_checkpoint` and
`prefetch_checkpoint` can read a Device standby committed with this pin.
The live prefetch still checks the original head between reads. A completed
Host checkpoint retains no Device allocations.
For a replacement with a larger capacity, [grow directly from that
checkpoint](#recover-directly-on-a-larger-profile) instead of installing
an equal-shape replica first.

```text
commit n ─── capture n ───────────────────── Host checkpoint n
   │                                               │
attempt n+1 loses its fence                       │
   │                                               ▼
head n on quarantined A                      upload to fresh B
   └──────── check current pin at installation ─────┘
                           │
                   same head n on B
```

```rust
use nxrt_session::state::ResidentTransferLimits;

let saved = head.pin()?.host_checkpoint(&host, 20)?;
// Later, after settling the failed submission and opening a compatible plan.
let limits = ResidentTransferLimits { host_staging: 0, device_inputs: 20 };
let repair = replacement_plan.stage_repair(&head, &saved, limits)?;
repair.install(&head)?;
assert_eq!(&head.version()?, saved.version());
```

For a synchronous snapshot, `ResidentState::download` and
`ResidentPin::host_checkpoint` reserve every destination before the first
Device read. The byte limit on the pin checks logical size. Actual Host
funding can still fail if other allocations are live. In that case the
runtime releases all reservations without transferring state.

When the pinned version already carries a committed Host standby,
`host_checkpoint` and `prefetch_checkpoint` copy those bytes into the
requested allocator. No Device read is needed, even if the primary loses
a fence between slots. The same logical and allocation limits apply.
For a zero-copy pin on the original backing, use `host_standby()`.
`ResidentState::download` explicitly reads the Device representation.
Without a Host copy, checkpoint capture selects the primary or a Device
standby if the primary was quarantined before capture began.

For a scheduled backup, first inspect the complete retained cost with
`source.get().checkpoint_bytes()?`. To keep interactive work moving, yield
between slots without reserving a writer. Each advance synchronously
reads one slot into its final Host allocation.

```rust
let source = head.pin()?;
let mut pending = source.prefetch_checkpoint(&head, &host, host_limit)?;
let saved = loop {
    let (slot, bytes) = pending.next_slot();
    // The caller chooses when to proceed, or drops pending to cancel.
    match pending.advance()? {
        std::ops::ControlFlow::Continue(next) => pending = next,
        std::ops::ControlFlow::Break(saved) => break saved,
    }
};
assert_eq!(saved.version(), source.version());
```

Check the exact head before each read and again before exposing the
checkpoint. A new commit, revocation or same-version replacement stops
the capture and releases provisional Host storage. A complete checkpoint
is an immutable pin. Taking over write authority still requires a separate
[version check](#continue-on-host-when-no-replacement-device-is-available).
For an intentional archive of an older pin, use `source.host_checkpoint`.
A scheduled backup can lose its race with the next commit. If every commit
needs a backup, [require one before publication](#require-a-checkpoint-before-publication).

The [two-slot tests](../../crates/nxrt-session/src/state/feedback/resident/tests/growth.rs)
share both upload and capture steps with the optional
`cuda_growth_across_static_profiles` test. The fixture checks Host charges
after cancellation and resumes on CPU after the Device session is gone.

For an interruptible repair, use the same prefetch loop as an ordinary
handoff. The current Device pin identifies the representation to replace.
The saved pin supplies the data. Only the destination receives Device
calls. A same-epoch move during a yield invalidates this plan. Start a
fresh plan with the new Device pin and reuse the exact Host checkpoint.

```rust
let source = head.pin()?;
let plan = replacement_plan.plan_handoff(&source)?.with_checkpoint(&saved)?;
let pending = plan.prefetch(&head, limits)?;
```

For 4-byte and 16-byte slots, capture admits 20 Host payload bytes before
reading either slot. Each synchronous transfer writes directly into its
final tensor on the supplied Host allocator. There is no extra staging slot.
The allocator may independently refuse the next destination. On refusal
or cancellation the attempt releases completed destinations. If a copy
loses completion, its runtime quarantines both endpoints and retains their
funding. [Fixture tests](../../crates/nxrt-session/src/state/feedback/resident/tests/growth.rs)
check the actual destination address and the live Host charges in each case.

Repair needs a matching spec and concrete profile. Only the destination
runtime receives transfers. It reads directly from the immutable Host pin,
so the 20-byte upload needs no temporary Host payload. The Device input
limit still covers all 20 bytes. Staging checks the current lineage and epoch.
Installation also checks that the representation seen when staging began
is still current. Concurrent replacement, a new commit or revocation
discards a late repair. Existing pins retain their original backing.

The transfer owns a clone of the source pin for the duration of each
synchronous upload. It exposes a read-only pointer. Success releases the
clone immediately. If the Device cannot prove completion, quarantine
retains the destination and the **whole pinned Host bundle** for the
process lifetime. This keeps every byte accessible to the pending reader
without granting write access. The caller can retry from its existing pin
on a fresh runtime.

**A fresh start can release each slot independently.** `start` consumes
an owned `TensorState` and creates a new lineage. It checks every slot
and reserves all Device inputs before uploading the first tensor. Each
upload takes ownership of just that Host tensor and reads directly from
its storage. A lost fence on the second slot quarantines its backing.
The first slot is already released and unsubmitted slots drop on error.
The seed is consumed even on failure. To retain an exact retry point,
keep a Host pin and call `upload_checkpoint` or `take_over_host`.

**Recovering captured execution.** The logical version survives repair.
The captured calls still name buffers on the failed runtime. Discard the
old cycle, supply the pending ordinary inputs again and call
[`prepare_cycle`](#reuse-fixed-device-addresses-across-committed-steps)
on the repaired head with fresh output allocations. When supported, the
new cycle captures each direction on first use. The failed ticket stays
aborted even when a new attempt commits the step.

The [replay test](../../crates/nxrt-session/src/state/feedback/resident/tests/handoff.rs)
loses the fence on step three, restores step two, then checks both the
ordinary output and state after step five. The default test uses two
C fixtures. To use a real CUDA destination, set `NXRT_CUDA_PLUGIN_PATH`
to a trusted matching plugin with graph capture and run
`cargo test --locked -p nxrt-session --lib cuda_recaptures_after_lost_replay -- --ignored`.
The source failure is always injected.

### Require a checkpoint before publication

If a commit must be recoverable even when the next readback fails, keep
the previous checkpoint and request a copy of the fenced candidate before
advancing the head. Query `ready.checkpoint_bytes()?` for this candidate.
After growth the committed layout can underestimate the new charge.

```rust
use nxrt_session::state::StateDecision;

let result = ready.publish_with_checkpoint(&host, 20, |candidate| {
    // Inspect ordinary outputs here if the caller needs to veto the step.
    Ok(StateDecision::Publish)
})?;
if let Some((step, saved)) = result {
    assert_eq!(step.state.version(), saved.version());
    // Keep saved separately if it needs to outlive this version.
}
```

A veto skips the state copy. On acceptance the caller pays for the new
checkpoint while the old checkpoint is still live. The synchronous
`publish_with_checkpoint` funds the complete destination before reading
state. It checks cancellation during reservation, before each transfer
and after the last readback. Only the successful publication supplies
the version for the completed copy. A failed copy returns no output handles
and leaves the old epoch current. A lost fence on the original runtime can
still require its previous checkpoint. Ordinary publication adds no copy.

To schedule work between slot reads, use the same path explicitly.
`ReadyResidentStep::prefetch_checkpoint` reserves the candidate's writer
throughout the copy. In contrast, `ResidentPin::prefetch_checkpoint` reads
a previously committed version and holds no writer. Neither cursor holds a
stream transaction across calls.

```text
fenced candidate    decision and whole-checkpoint budget
        │
        ├─ advance → Host slot 0 ─ pause ─ advance → Host slot 1
        │                                                │
        │             all reads complete, still private ─┘
        │
        └─ publish → Device version and Host recovery pin at the same epoch
```

```rust
use std::ops::ControlFlow;
if let Some(mut pending) = ready.prefetch_checkpoint(&host, limit, decide)? {
    loop {
        let (slot, bytes) = pending.next_slot();
        schedule_read(slot, bytes)?;
        match pending.advance()? {
            ControlFlow::Continue(next) => pending = next,
            ControlFlow::Break(staged) => {
                let (step, saved) = staged.publish()?;
                assert_eq!(step.state.version(), saved.version());
                break;
            }
        }
    }
}
```

Both prefetch cursors check the complete logical limit up front and
allocate only the next slot on each advance. This avoids holding capacity
for unread slots across a pause. A later allocation can still fail after a
partial transfer. Use synchronous capture to avoid that tradeoff.
Dropping the cursor or the fully staged checkpoint aborts the attempt and
refunds those allocations without pooling. The final commit rechecks the
writer and Device health. A late cancellation or failed Device fence cannot
turn the private copy into a recovery pin. Keep the prior pin through this
decision.

The primary owns the same checkpoint as the returned pin. Losing the
return value after commit cannot lose that copy while the version is
current. If the primary later fails, recover from the head without a
second readback. For example, after confirming the attempt committed,

```rust
let current = head.pin()?;
if let Some(saved) = current.host_standby() {
    let resumed = cpu.take_over_checkpoint(&head, &saved)?;
    assert_eq!(resumed.version()?, *current.version());
}
```

Check the receipt against the current version if the caller needs a
particular commit. Another writer may have advanced it. A fork, promotion
or restore shares the immutable backup under the new pin's version.
A plain forward starts with no backup. Budget for the backup until the
last primary snapshot and independent recovery pin release it.

This is opt-in, in-process recovery. Repair and takeover reject an older
checkpoint. Explicitly restoring older data through a write ticket commits
a fresh epoch. A caller that needs every committed version recoverable must
capture at each such boundary or retain a separate replay path. Recovering
state does not replay a response or decide whether to retry an operation.

### Require a Device standby before publication

Making a replica after publication leaves a gap. If the primary fails in
that gap, the newest committed version may be unreadable. When a second
runtime needs to take over immediately, prepare its copy before advancing
the head. The caller selects the standby.

```text
head n + saved n
       │
       ├─ primary computes and fences a private successor
       ├─ inspect ordinary outputs ── veto → keep n
       ├─ copy all state slots to the standby under budget
       │      └─ cancelled writer or failed copy → keep n
       └─ publish once → primary head n+1, outputs and standby pin n+1
```

```rust
let cost = ready.standby_transfer(&standby)?;
let outcome = ready.publish_with_standby(&standby, limits, |candidate| {
    inspect(candidate)?;
    Ok(StateDecision::Publish)
})?;
if let Some((step, saved)) = outcome {
    assert_eq!(step.state.version(), saved.version());
    // Keep saved for a later with_replica or plan_transition_from_replica.
}
```

The standby must match the candidate's shared spec and concrete shapes,
including the new capacity after growth. Two plans on one runtime share
quarantine and cannot protect each other. Separate runtimes may still
share hardware or a process. Choose the fault boundary accordingly.

If the reply was lost, `head.pin()?.device_standby()` retrieves the same
standby without a copy. Use the primary pin for the installation check
even if its runtime was quarantined.

```rust
let current = head.pin()?;
if let Some(saved) = current.device_standby() {
    standby.plan_handoff(&current)?.with_replica(&saved)?
        .stage(&head, Default::default())?.install(&head)?;
}
```

An exact relocation retains the backup unless it makes the standby
runtime primary. In that case a new independent standby is needed.
The standby never retains its primary or a chain of older backups.

For explicit pacing, use the same steps as `publish_with_standby`.
The decision runs once. A veto returns `None` before any copy. The
candidate retains its write ticket while paused. Dropping either the
pending or fully staged backup aborts the candidate and leaves the
previous version current.

```rust
use std::ops::ControlFlow;
if let Some(mut pending) = ready.prefetch_standby(&standby, limits, decide)? {
    loop {
        let (slot, transfer) = pending.next_transfer();
        if !still_needed(slot, transfer) {
            break;
        }
        match pending.advance()? {
            ControlFlow::Continue(next) => pending = next,
            ControlFlow::Break(staged) => {
                let (step, saved) = staged.publish()?;
                assert_eq!(step.state.version(), saved.version());
                break;
            }
        }
    }
}
```

The bridge reads each slot synchronously through Host memory.
Budget the largest slot for staging and the full new state for Device
inputs, in addition to any previous standby still held. Ordinary outputs
and scratch stay on the primary. Check cancellation before and after each
transfer. Publication rechecks the ticket and both runtimes, even after
the last upload. A failed readback can quarantine the primary, so keep
the previous backup until the commit succeeds.

The [failure tests](../../crates/nxrt-session/src/state/feedback/resident/tests/growth/standby.rs)
lose completion on the second slot in either direction and verify recovery
after growth. The [capture test](../../crates/nxrt-session/src/state/feedback/resident/tests/handoff.rs)
retains four versions through reuse of both primary banks. The default
tests use C plugins. With a trusted CUDA plugin in `NXRT_CUDA_PLUGIN_PATH`,
run `cargo test --locked -p nxrt-session --lib cuda_captured_standby_preserves_old_versions -- --ignored`.

### Move the tensor writer with the first successful forward

A transfer proves the old state is readable at the destination. Only a
forward exercises ordinary inputs, scratch, the output mapping and the
completion fence. Use a [first-step move](../../crates/nxrt-session/src/state/feedback/resident/transition.rs)
when failure at any of those points must leave the old session in charge.

```text
Host n ─ reserve ─ upload or share ─ Device forward ─ fence
   │                                                  │
   │                      choose recovery for the new profile
   │                        ┌─────────────┼───────────────┐
   │                       none     Host checkpoint   Device standby
   │                        └─────────────┼───────────────┘
   ├─ failure, veto or cancellation       │
   │  → retry on Host n                   │
   └────────────── one commit ─────── Device n+1
                                          │
                         next step on primary or recovery copy
```

```rust
let ticket = host_head.reserve(&expected)?;
// Supply &[] for an exact fit or a PrefixResize for each resized slot.
let upload = target.plan_transition_from_host(ticket, &device_changes)?;
let cost = upload.cost();
let inputs = upload.stage(limits)?;
let pending = inputs.enqueue(&feeds, &mut outputs, &mut scratch)?;
let ready = pending.finish()?;
// Optional bounded inspection via ready.candidate()?.with_readback(...).
// Drop ready to abort. Use publish_to_device() if no backup is needed.
let (device, committed) =
    ready.publish_to_device_with_checkpoint(&allocator, checkpoint_limit)?;
let saved = committed.state.host_standby().unwrap();
let recovery = cpu.plan_from_resident(
    device.reserve(saved.version())?, Some(&saved), &host_changes,
)?;
let cost = recovery.cost();
let result = recovery.run(host_feeds, host_input_limit, |_outputs| Ok(StateDecision::Publish))?;
```

If the next step must survive loss of the primary without another upload,
back the **first result** on an independent Device runtime. Copying the
Host input protects only epoch n. Starting replication after publication
would leave epoch n+1 exposed. At the same decision point above, use

```rust
let transfer = ready.standby_transfer(&standby)?;
let (device, committed) = ready.publish_to_device_with_standby(&standby, limits)?;
let current = device.pin()?;
let backup = current.device_standby().unwrap();
assert_eq!(backup.version(), committed.state.version());
let retry = standby.plan_transition(device.reserve(current.version())?, &[])?;
let inputs = retry.stage(Default::default())?; // require sharing
```

Keep the returned Device handle. Its pin retains both copies even after
dropping the step result. The receipt alone identifies the outcome and
version, without retaining the new writer. The standby matches the
successor's exact layout and shares its spec. Independent runtimes
isolate quarantine. They may still use the same physical device.

To yield between transfers, inspect `ready.candidate()?` first. Drop it
and the step to veto. Otherwise call `ready.prefetch_standby(&standby, limits)`
or `ready.prefetch_checkpoint(&allocator, checkpoint_limit)`. Drive
`advance()` to `Break(staged)`, then call `staged.publish_to_device()`.
Until this final check succeeds the Host writer remains authoritative.
A failed copy, stale ticket or lost fence discards the entire attempt.
Ordinary outputs and scratch stay on the primary.

Both programs bind the same tensor spec and weight scope. The writer
authorizes a commit. The selected pin supplies the bytes. For a Device
replica of either writer, use `plan_transition_from_replica(ticket, &replica, &[])`.
Stage with default limits to require shared storage. A different runtime
or a resized profile needs an explicit transfer budget.

Capacity can change on either move. For example, a Host profile accepts
width 1, the Device requires width 2, and the recovery graph requires
width 4. Declare the live prefix and initialization tensor at each boundary.
The Device upload fills resized slots directly in the reusable workspace.
Unchanged Host slots upload from the pin. Use `prefetch(limits)` instead of
`stage(limits)` to pause between slots. The checkpoint budget covers the
**new** epoch. A short grant or a lost fence aborts the move. The original
Host state remains usable.

Choose the source when planning the first Host forward.

- Pass `Some(&saved)` for a specific Host checkpoint at the ticket's version.
  This works after Device loss. A stale pin fails before allocation.
- Pass `None` to use the committed Host standby if present. Otherwise read
  the primary Device, or its committed Device standby if the primary has
  already been quarantined. The choice is fixed for the attempt. A failed
  transfer requires a new plan. Without a readable copy, restore or replay
  from a known checkpoint.
- If a different session holds a verified Device copy, use
  `cpu.plan_from_resident_replica(ticket, &replica, &host_changes)`.
  For example, keep the pin returned by `plan_handoff(&pin)?.replicate(limits)?`
  while the primary is healthy. Recovery reads that copy directly, without
  installing it as the writer or creating a Host checkpoint. A different
  branch or a stale epoch fails before any transfer.

Check shared symbolic dimensions against the resulting shapes before
allocating. Budget `copied_bytes + initialized_bytes + readback_overhead_bytes`
for new Host inputs. Unchanged slots borrow Host backing or require a full
Device read. Reserve all input buffers before the first read. Each allocation
covers the larger of its destination and the span through its last live
element. Empty prefixes skip readback. `readback_bytes` counts the spans,
including gaps. Only the excess over each destination adds to the budget.
Repack in place and keep the full charge through the first Host forward.
The graph sees the destination shape. Outputs and provider workspace have
separate costs.
No intermediate session or extra committed epoch is needed.

The decision sees all graph outputs in order. Abort returns `None`.
Success returns the new Host handle and a `PublishedStep` containing
the committed pin and ordinary outputs. In either direction, the old
aliases retire only on publication. Keep the original receipt to resolve
a racing cancellation. Use the same-epoch takeover below when no forward
should run as part of the move.

### Continue on Host when no replacement device is available

An application can explicitly move the right to advance a fixed tensor
bundle between a Device plan and a Host feedback session. Bind both with
the same `TensorStateSpec` and weight group. The runtime never retries
the failed step automatically.

```text
Device A head n ─── failed n+1, ticket settled
     │
     └── checkpoint n ──► Host head n ── run ──► Host head n+1
                                                       │
                            bounded, complete upload ──┘
                                       │
                                       ▼
                                Device B head n+1
```

```rust
let cpu_head = cpu.take_over_checkpoint(&device_head, &saved)?;
let next = cpu.run(cpu_head.reserve(saved.version())?, inputs)?;
let device_head = replacement.take_over_host(&cpu_head, &next.state, limits)?;
assert_eq!(&device_head.version()?, next.state.version());
// Keep next.state until a later Device commit has its own recovery path.
// If the first attempt loses its fence, settle it before resuming on Host.
let recovered = cpu.take_over_checkpoint(&device_head, &next.state)?;
```

Host takeover shares the immutable checkpoint without reading the source
device. Validate the exact version, spec, fixed extents and shared symbols
among feedback inputs. Ordinary feeds and invocation-specific guards
remain checks on the next run. A fresh upload with `take_over_host`
requires a compatible concrete profile and a budget for all Device inputs.

For an interruptible upload, keep executing on Host until the destination
is ready. The same [handoff planner](../../crates/nxrt-session/src/state/feedback/resident/handoff.rs)
accepts a Host or Device head. Its source type controls the final action.
Installing a Device representation keeps the original writer. Moving a Host
writer to Device retires the old aliases and returns the new handle.

```rust
let pin = cpu_head.pin()?;
let route = replacement.plan_upload(&pin)?.keep_host();
let cost = route.transfer(); // Checkpoint, zero extra Host staging
let mut pending = route.prefetch(&cpu_head, limits)?;
let active = loop {
    // The caller can yield here or drop pending to cancel.
    match pending.advance()? {
        std::ops::ControlFlow::Continue(next) => pending = next,
        std::ops::ControlFlow::Break(ready) => break ready.take_over(&cpu_head)?,
    }
};
let backup = active.pin()?.host_standby().unwrap();
assert!(std::ptr::eq(backup.get(), pin.get()));
```

Choose `keep_host()` to share the already funded Host payload with the
Device version. This extends its lifetime and adds no transfer bytes.
The default upload lets the caller release the Host payload after proven
completion. Either policy keeps an uncertain upload's source alive until
safe retirement. The next forward makes its own recovery decision.

Admission covers all slots. Before each upload, check that the pinned
source still backs the head. Each call retains the source pin through
completion. A Host commit after the first 4 bytes of a 20-byte pair
prevents the remaining 16-byte upload. A later commit, an active writer
or a lost destination fence prevents takeover. To keep a read replica
without moving the writer, call `ready.into_pin()` instead.

If the Host writer has yet to advance, a retained standby can resume the
same version directly. This also lets a caller pre-upload a Host checkpoint
while deciding where to execute. The upload spends the budget once.

```rust
let replica = staging_plan.upload_checkpoint(&cpu_head.pin()?, limits)?;
// Another binding on the same live runtime may consume the buffers.
let active = execution_plan.take_over_replica(&cpu_head, &replica)?;
```

The [standby tests](../../crates/nxrt-session/src/state/feedback/resident/tests/growth/standby.rs)
check zero additional transfer bytes and Device allocations. The replica
must match the Host lineage and epoch, target spec, concrete shapes and
healthy runtime. A different runtime requires an explicit upload. Fresh
wrappers around the shared buffers prevent an old staged installation
from becoming valid again after a round trip. Takeover preserves the
replica's standby even if the caller drops both original pins.

Each successful move keeps the lineage and epoch. All clones of the old
handle become revoked. Pass the returned handle to every future writer.
Pins retain their backing and independent forks keep their own admission.
An active writer prevents takeover. The final check requires the same
physical source pin under the old head lock. Concurrent takeover has one
winner. Failed preparation leaves the source alone. Use same-type replica
installation when existing aliases should follow a new Device placement.

The [feedback tests](../../crates/nxrt-session/src/state/feedback/resident/tests/growth.rs)
continue a two-slot recurrence after a lost fence, run the next step on
Native CPU, reject a partial upload and return to a fresh Device plan.
The [coordinator tests](../../crates/nxrt-session/src/state/publication/tests.rs)
race two transfers and reject replaced or stale sources.

### Run a branch on another device

A checkpoint preserves both the lineage and the epoch. Its owner can read
or fork it without moving the original writer. This lets a Host session
evaluate a branch while the Device plan keeps the parent available.

```text
Device parent n ── download ──► Host pin n
      │                              └── fork ──► child 0 ── run ──► child 1
      │                                                                  │
      └── reserve n ── promote ◄──── Device pin of child 1 ◄── upload ────┘
                         │
                   Device parent n+1
```

```rust
let saved = parent.pin()?.host_checkpoint(&host, 20)?;
let (branch, point) = saved.fork_for_promotion();
let next = cpu.run(branch.reserve(&branch.version()?)?, inputs)?;
let selected = device.plan_upload(&next.state)?.keep_host().replicate(limits)?;
let committed = parent.reserve(point.parent())?.promote(&point, &selected)?;
let backup = committed.host_standby().unwrap();
assert_eq!(backup.version(), committed.version());
assert!(std::ptr::eq(backup.get(), next.state.get()));
```

The Host child might have advanced again before the choice. Use
`replicate` to copy the selected historical pin. Use `stage` or
`prefetch` when transfer must stop if the head changes. After promotion,
the original Host pin still belongs to the child. Recover the parent
through its own `host_standby()`, which shares the selected bytes under
the newly committed parent version.

Only the final promotion writes the parent. The upload checks the bound
spec, concrete dimensions and destination budget. Reserve
the parent after uploading to keep its writer available during the copy.
If another writer advanced it, discard the uploaded candidate. Promotion
also rejects a snapshot from a different child.

An upload can succeed and a later command on the same runtime can lose
its fence before the parent commits. A valid lineage alone cannot prove
that the selected storage is still usable.

```text
restore / promote / publish
          │
          ├─ same plan       → check for quarantine ──────────┐
          └─ changing plans  → check spec and idle target ────┤
                                                            ▼
                                                check writer and commit
```

`plan.start` returns a `ResidentHandle`. Its `ResidentPin` and
`ResidentTicket` preserve the publication guard across forks and
checkpoint uploads. Each semantic write checks the destination before
taking the head lock. A busy target can be retried after completion with
a new reservation. If it lost a fence, upload the saved Host checkpoint
to a healthy plan. Either failure aborts the attempt and preserves the
parent epoch. Ordinary Host tickets use a zero-sized, no-op guard.
Other stores can implement `PublicationGuard<T>` and start with
`StateHandle::<_, Guard>::with_guard(admitted_value)`. The store owns
initial admission and must keep the checked storage valid through commit.
The [injected failure test](../../crates/nxrt-session/src/state/feedback/resident/tests/handoff.rs)
resumes the parent on its original runtime after replica installation,
promotion and restore all reject a quarantined target.

For the reverse route,
fork a Device pin and promote the Host pin from `publish_with_checkpoint`
into the Host parent. The [two-way test](../../crates/nxrt-session/src/state/feedback/resident/tests/growth.rs)
keeps the old readers live throughout.

### Switch resident programs with the next step

An upload can succeed even if the destination fails on its first forward.
Use [`plan_transition`](../../crates/nxrt-session/src/state/feedback/resident/transition.rs)
to keep the old head through transfer, execution and the publication decision.
For equal shapes, pass an empty slice. Use `plan_handoff` to relocate the
current version without running the new graph or advancing the epoch.

```rust
let plan = target.plan_transition(head.reserve(&expected)?, &[])?;
let inputs = plan.stage(limits)?;
let ready = inputs.warmup(&ordinary, &mut outputs, scratch_limit)?;
let next = ready.publish()?;
```

A failed destination fence leaves the original physical pin in place.
Retry on a healthy source or transition from an independent checkpoint.
Cancellation prevents publication even when the forward finished. A
compatible replica can supply the entire input without a new allocation
for its payload. An exact Host checkpoint needs only the upload budget.

To change capacity in the same transaction, supply the same `PrefixResize`
declarations as Host feedback. Both graphs need one authorized spec with a
bounded extent for each changing axis. An undeclared shape change fails
before transfer. Each graph keeps its own static input and output contract.

```text
source head n ── reserve ────────────────┐
     │                                   │
     ├─ unchanged slot → share or bridge │
     └─ changed slot  → resize privately │
                             ↓           │
                     destination inputs  │
                             ↓           │
                first Compute and Flush  │
                             ↓           │
                 destination output map  │
                             └── publish once → n+1
```

```rust
let plan = larger.plan_transition(head.reserve(&expected)?, &prefixes)?;
let cost = plan.cost();
let inputs = plan.stage(ResidentTransferLimits {
    host_staging: host_staging_limit,
    device_inputs: device_input_limit,
})?;
let pending = inputs.enqueue(&ordinary, &mut output_loans, &mut scratch)?;
let ready = pending.finish()?;
let next = ready.publish()?;
```

Use `inputs.warmup(...)` to discover scratch on the first step. Always
supply destination output loans in the new graph's order. A fixed capture
on the old addresses stays with that profile. Prepare any new cycle using
the committed destination state.

To yield between copies, replace `plan.stage(limits)` with the following
loop. The synchronous path drives the same cursor to completion.

```rust
let mut cursor = plan.prefetch(limits)?;
let inputs = loop {
    let (slot, transfer) = cursor.next_transfer();
    // The caller can schedule this transfer now, pause or drop the cursor.
    match cursor.advance()? {
        std::ops::ControlFlow::Continue(next) => cursor = next,
        std::ops::ControlFlow::Break(inputs) => break inputs,
    }
};
```

Each advance shares one allocation or completes one synchronous readback
or upload. A paused cursor holds the writer and its private inputs. It
holds no stream transaction. Other calls can use the streams. A lost
destination fence stops the next readback. Cancellation cannot interrupt
a submitted copy. It prevents the next advance and publication. Drop the
cursor promptly to release the staged bytes and provisional Device inputs.

- Stage one slot at a time. A contiguous Device read ends at the last
  live element and includes gaps between rows. Skip empty prefixes.
  Repack in the same allocation, moving rows backwards for growth and
  forwards for shrinkage. Fill each suffix from the destination seed.
  Upload only the destination bytes. Unchanged slots follow the same
  rules as an equal-shape handoff.
- Check both budgets before transfers. The Host limit covers the largest
  read span or staged upload. Direct pinned uploads and shared slots need
  no staging. The Device limit covers the sum of new input payloads.
  Existing seeds, outputs, scratch and provider-private memory are separate.
- Cancellation after submission still requires draining the destination
  stream. The original writer can be replaced without publishing its late
  result. A busy or quarantined destination at publication aborts migration.
  If a readback loses completion the old version stays selected, but its
  runtime can no longer be trusted. Restore an independent checkpoint.

For example, grow two rows from width two to four with one live element
each. Writing the first row's suffix too early would overwrite B.

```text
read back    A  ·  B  0  0  0  0  0
move row 1   A  ·  B  0  B  b  c  d
move row 0   A  x  y  z  B  b  c  d   → upload
```

In the reverse direction, the live B lies beyond the smaller input.
With FP32, read 20 B and upload 16 B. The single workspace needs 20 B.

```text
read back    A  ·  ·  ·  B
move row 0   A  x  ·  ·  B
move row 1   A  x  B  y  | B   → upload only the first four elements
```

Uppercase values are live. Lowercase values come from the new seed.
For N outer rows with stride S bytes and L live bytes per row, one
readback needs `(N − 1) × S + L` bytes when N and L are positive.
For a single row the transfer costs exactly L bytes. The Device token
stays at offset zero and the entire allocation survives through completion.

For `upload_input_with`, choose `DeviceInputSeed::Readback` when the
prefix fits, `Repack` to transform the whole span before exposing the
input range, or `Zeroed` to skip readback. The callbacks run outside
both transactions. A fill error
skips upload. An ambiguous copy quarantines the allocation with the
runtime responsible for that copy. To defer upload, use `stage_input`
and edit the initialized range through `StagedDeviceInput::bytes_mut`.
The upload consumes the range. Its temporary allocation is released on
success, leaving the stream's ordinary reusable input workspace intact.

#### Recover directly on a larger profile

If the old runtime is unavailable, a replacement may only support a
larger capacity. An exact Device pin or Host checkpoint can supply the
next step directly. Use an equal-shape handoff to preserve the epoch.
Use growth to commit the new capacity and the next step together.

```text
head at n ── reserve ───────────────────────────────┐
                                                    │
saved Device n  ─┐                                  │
                 ├─ at cut n → grow live rows       │
saved Host n    ─┘             keep other slots     │
                                        ↓           │
                            larger step + fence     │
                                        └─ publish → n+1
```

```rust
let plan = larger.plan_transition_from_checkpoint(
    head.reserve(saved.version())?, &saved, &prefixes,
)?;
let inputs = plan.stage(limits)?;
let ready = inputs.warmup(&ordinary, &mut outputs, scratch_limit)?;
let next = ready.publish()?;
```

With `plan_transition(ticket, &prefixes)`, a Host checkpoint committed with
the ticket's base supplies the growing prefixes without a Device read.
Unchanged slots can still share the primary's backing on the target
runtime. Otherwise they upload directly from the same checkpoint. A
Device standby on the destination runtime can also supply the inputs.
After primary quarantine a new plan can read the standby directly for
growth on a third runtime. The caller need not first install the standby
as primary or materialize a complete Host checkpoint. Only the first
successful step on the larger profile advances the version.

Every slot comes from the same immutable value. The planner never consults
another branch or searches for a similarly shaped checkpoint.

The explicit call above selects one Host checkpoint for all slots.
For a Device pin retained with `into_pin()`, replace the planning call
with `larger.plan_transition_from_replica(head.reserve(saved.version())?,
&saved, &prefixes)?`. The plan retains the selected pin through staging.
A stale epoch or another lineage fails before any transfer. Every slot
comes from the same cut. The ticket supplies write authority even when
its original runtime has lost a fence.

With a Host checkpoint, upload unchanged slots directly from the pin.
Only slots that need a new layout count toward peak Host staging. With
a Device pin, read live prefixes from that runtime. Unchanged slots
share backing within the same runtime or use the bounded Host bridge.
Keep an independent pin until success to allow another attempt after a
failed upload, lost fence or cancellation.

[The C fixture](../../crates/nxrt-session/src/state/feedback/resident/tests/growth.rs)
moves a two-row FP32 buffer from width two to four plus a scalar carry
across independent runtimes. Preserving one element per row reads back
16 bytes total (12 for the growing slot and 4 for the carry), down from
20 for the complete source. Upload still costs 36 bytes.
The fixture checks that the 12-byte readback and 32-byte upload use the
same Host address. Peak staging remains 32 bytes. With an empty prefix only the
4-byte carry is read back. From an existing 20-byte Host checkpoint
the same step needs zero readback, 36 uploaded bytes and 32 bytes of
temporary Host staging. The checkpoint itself is accounted separately.
The standby test loses the primary fence, cancels the first larger
dispatch and retries from the retained Device copy. Each attempt reads
16 bytes from the standby and uploads 36 bytes. The original head stays
on the failed runtime through both attempts until the retry publishes.
The test reverses output order and defers the
scalar update until Flush. It also injects failures during readback,
upload, the first fence and an unrelated later fence.

Run `cargo test --locked -p nxrt-session --lib resident::tests::growth`.
On a CUDA runner with `NXRT_CUDA_PLUGIN_PATH` set, add the hardware check
`cargo test --locked -p nxrt-session --lib cuda_growth_across_static_profiles -- --ignored`.
The CUDA case also stages the new 4-byte carry and 32-byte state separately
before publishing the grown Device version with its Host recovery pin.
The fixture verifies transfer accounting and ordering. Hardware latency,
physical peak memory and peer copies remain unverified.

### Reuse fixed device addresses across committed steps

A graph executable binds physical addresses. A solver advances only when
its ticket commits. If a step is discarded, alternating by invocation
count would read the rejected solution. Instead, bind both directions once
and match every state input of the ticket against the actual allocations.

```text
            input bank A  ── executable AB ──► private B
                  ▲                            │
     drop or cancel B → retry AB               │ publish B
                  │                            ▼
            private A     ◄── executable BA ── input bank B

   Before either launch, all readers of the destination must have retired.
   Each successful call fences before handing out any new read-only views.
```

```rust
// The cycle takes the supplied output allocations. Release the seed pin
// before it becomes a destination. The head still owns the live version.
let mut cycle = plan.prepare_cycle(head.pin()?.get(), &feeds, &mut outputs, true)?;
for _ in 0..steps {
    let ready = cycle.run(head.reserve(&head.version()?)?)?;
    let committed = ready.publish()?;
    consume(&committed.outputs)?;
    // Release ordinary results and old versions at the end of this iteration.
}
let captured = cycle.captured_count(); // 0, 1 or 2 directions
```

- The strict plugin must certify ordered static execution without caller
  scratch. Use the regular enqueue path with independent loans otherwise.
  The last argument requests capture. Each direction warms and attempts
  recording on first use. A clean decline retains ordinary fixed dispatch.
  A successful recording replays before returning a candidate. This assumes
  the same explicit, repeatable tensor transition as the regular path.
  Use `retire_captures()` to release recorded executables and disable future
  recording while retaining the bindings, committed state and snapshots.
  Both directions share one retirement reservation. If the runtime is busy,
  finish the pending submission before retrying retirement of a live graph.
  A quarantined runtime rejects retirement even with no graph to release.
- Feedback ports swap in pairs. Ordinary outputs share a single destination,
  so consume and drop them before launching again. Ordinary inputs keep
  stable addresses. To change one, release its original uploaded tensor and
  other readers, then call `cycle.refill_input(graph_index, bytes)`.
- A retained fork, candidate, output or prepared reader blocks overwriting
  its allocation. Strict `run` aborts that reservation. Use `try_run` to
  keep the same writer, base version, receipt and cancellation handle.
  Only a pinned destination can return the ticket, before any submission.
  An invalid binding, replay error or failed fence is an error even if a
  retry might seem safe. Discard an invalidated cycle. An unproven fence
  quarantines the runtime, including other cycles with pinned outputs.
- The [ABI wrapper](../../crates/nxrt-ep-api/src/abi/device/bound/feedback.rs)
  privately owns both sequences. Each backing appears once in each call.
  Any additional owner prevents writing. No public mutable alias, state
  pointer embedded in the model or new plugin extension is required.

For example, a child reading A can encounter B pinned by its parent.
The child can run A → C with fresh output loans. The parent keeps its
executables and can run B → A once all readers of A retire.

```rust
let ready = match cycle.try_run(ticket)? {
    ResidentCycleRun::Ready(step) => step,
    ResidentCycleRun::Pinned { ticket, .. } => {
        // Supply this step's ordinary feeds and independent output storage.
        plan.enqueue(ticket, &feeds, &mut spare, &mut scratch)?.finish()?
    }
};
let committed = ready.publish()?;
```

Prepare a new cycle for the child after committing C. If spare storage
is unavailable, release the readers and retry the original ticket on the
same cycle, or drop it to abort. Holding a ticket excludes other writers
on that branch. Feed contents are caller-managed, so keep them stable
across retries of the same computation.

The C fixture exercises both captured directions and checks the final
position and velocity against eight reference steps. It rejects extra
transfers between the two seed uploads and final readback. Additional cases
cover disabled and declined capture, ordinary feed replacement, cancellation,
a prepared reader outliving the fork, an unrelated bank and replay failures
with and without confirmed completion. To require actual CUDA capture, use
the same trusted plugin environment and run
`cargo test --locked -p nxrt-session --lib cuda_fixed_feedback_captures_both_directions -- --ignored`.
The fixture is a correctness check. It provides no evidence of GPU speedup.

### Feed a running cycle from another Device plan

Two captured programs may need to recycle their output and input addresses
independently. The decoder keeps its original input address in both replay
directions. If the two plans share a runtime, a single synchronous Device
copy can free the encoder to reuse its output without a Host round trip.
Use `plan_input` instead when the decoder can follow the producer's address
and keep it pinned.

```text
encoder output ── same runtime + CanCopy ──→ fixed decoder feed
       │                                            ↑
       └─ explicit read → Host frame ─── upload ────┘
                             └─ discard to keep the previous feed
```

```rust
let frame = encoder_cycle.run(encoder_ticket)?.publish()?;
if decoder_cycle.try_refill_from_device(1, encoder.stream(), &frame.outputs[0])? {
    drop(frame);
} else {
    let staged = decoder_cycle.stage_refill_via_host(
        1, encoder.stream(), &frame.outputs[0], host_limit,
    )?;
    drop(frame);
    // The caller can discard a late frame here. The previous feed is still intact.
    staged.finish()?;
}
let decoded = decoder_cycle.run(decoder_ticket)?.publish()?;
```

Only a different runtime or a declined Device pair returns `false`.
Matching plugin names or device ordinals alone cannot authorize a copy.
Propagate errors without retrying. To keep a cancellation point even on
one runtime, call `stage_refill_via_host` directly.

The receiving cycle is exclusively borrowed until finish or drop. Staging
itself reserves no state writer. Each successful refill returns the Host
workspace to the receiving stream. The limit covers one active payload.
Refilling an ordinary input does not publish state or
roll back with a later veto. The caller controls retries.

The [two-cycle test](../../crates/nxrt-session/src/state/feedback/resident/tests/input/fixed.rs)
compares eight successive frames and both final states to scalar reference
calculations. The C plugin reports allocation and copy counts and endpoint
addresses. The test checks one Device copy per local frame or one readback
and one upload per bridged frame, in addition to the diagnostic output read.
The same fixture checks that the refill source and scoped inspection
use one Host address across veto, retry and both captured directions.
A separate CUDA check requires both directions of both cycles to capture. Run
`cargo test --locked -p nxrt-session --lib cuda_two_captured_cycles_exchange_frames -- --ignored`
with a trusted `NXRT_CUDA_PLUGIN_PATH`.

## Which state belongs in the model?

Each transition consumes an explicit input and produces a candidate. A
caller may publish, branch or discard it. No model file carries live state.
Mobius can express all six families as standard ONNX. Native FP32 KV and
Philox streams use typed graph inputs and functional operations.

|Mobius operation|What crosses the call boundary|What a reader can recover|
|---|---|---|
|`StateBundle::read`, `StateBundle::replace`|One fixed tuple, including mixed dtypes|Keep a complete version per retained invocation.|
|`KvState::append`, `KvState::attention`|One opaque version and optional mask|Keep the input or any successor. A reader returns only its context.|
|`kv_append`, `kv_attention`|K and V, plus caller-provided visibility when needed|An append preserves the old prefix. Indexed writes require their own positions and valid lengths.|
|`linear_attention`|One matrix [B,Hv,Dk,Dv]|With trajectory enabled, cut k>0 uses entry k−1. Cut zero uses the input. Otherwise replay from a retained checkpoint.|
|`causal_conv`|The last dilation × (kernel−1) raw samples per channel|After L samples, take [L,L+history) of the joined input. A zero-length chunk preserves history.|
|`recurrent`|H for RNN or GRU, (H,C) together for LSTM|Respect per-lane sequence lengths. The streaming API rejects reverse and bidirectional cells. Use full-sequence ONNX for those.|
|`rng_draw` and `rng_draw_like`|One opaque Philox stream with six UINT32 words|Replay the same state or choose a separate stream. Consumption is measured in blocks.|
|`window_push`|Overlap, cursor, next origin and end flag|An empty push preserves the phase. A flush can produce a final frame.|

For hybrid models, give each transition its own declaration. For example,
an audio block must advance convolution and recurrence at the same cut.
Discarding only the new matrix would combine two different histories.
The [conformance tests](../../crates/nxrt-mobius/src/state/tests/conformance.rs)
exercise these choices on Native CPU.

The [two-step comparison](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/portable.rs)
reloads opaque graphs without inference metadata. One CPU session takes
explicit tensor feedback from the previous reference call. The other
binds slots, cancels each candidate before retrying, advances a sibling
and restores the starting checkpoint to repeat both steps. The cases
include asymmetric paged KV, causal convolution with gated delta updates,
RNN, GRU, LSTM, overlapping frames and a stochastic latent update with
its own Philox slot. Check all exported fields byte for byte. Allow
2e-5 absolute error on the attention context. Both paths can use the
same lowering, so the independent numerical oracles still matter.
A provider without a semantic state inventory fails replay admission
with `NodeExecutionStateInventory` even if it can run the tensor kernels.

The [streaming comparison](../validation/state-kv/README.md#streaming-convolution-across-sessions)
follows two convolution histories through CPU and Metal sessions, cancellation,
fork and reset, and measures the cost against ordinary tensor feedback.
A successful export does not grant
a provider permission to mutate or publish any of these results.

## Two graph entry points

**Reading and updating the same history.** Both reads use the candidate version. The existing branch keeps its original prefix. Publication is a separate decision.

```mermaid
flowchart LR
  A["s0 · retained prefix"] --> W["Append once"]
  W --> B["s1 · candidate"]
  B --> R1["Read for layer 1"]
  B --> R2["Read for layer 2"]
  A --> F["Another branch still sees s0"]
```

- For native state, load the graph once. Supply a positive logical capacity
  per KV input via `NativeKvInput`. Call `inspect_native` to validate all
  state families together. `inspect_kv` accepts only KV graphs. `KvPlan::bind_with_states` checks the actual
  history dimensions, lengths and tensor operands before use. A read of
  the parent still observes the old length, even after another consumer
  appends. A read-only graph needs no successor.
- For tensor feedback, `GraphBuilder::finish_component()` emits opset 29.
  Run this graph using ordinary `model_graph`, or request guards with
  `build_kv_graph` and a nonempty slice of `KvBinding` declarations. Supply
  exact `past: [key, value]` input IDs and a positive capacity for each group.
  Use `present: Some([next_key, next_value])` for feedback. Use `present: None`
  to borrow an encoder bank. This requires a proven direct Attention read of
  the nonempty bank, forbids logical writes to it and adds no successor.
  A decoder can declare both kinds in one call. Bindings describe only the
  proven state operations. Other consumers still execute as tensor nodes. All
  requested pairs must match in a single traversal. A repeated port, swapped
  successor or unproven writer declines the request. Before dispatch, each
  pair is checked against its own capacity. Other tensor computation remains
  intact. Use `nxrt_ir::state::recognize_kv` to probe without consuming the graph.
  This recognizes chains of paired Concats on the rank-four sequence axis
  (2 or −2 on either lane), with or without a full Attention reader, and
  Attention with both past inputs and both present outputs.
  The latter keeps the fused source node while describing the same two logical
  operations. Fixed-bank updates can use [contiguous writes](#linear-and-circular-kv-snapshots)
  or [whole-row assignments](#noncontiguous-kv-rows). See the [alignment
  rules](#sharing-a-history-with-a-standard-onnx-graph) for causal and windowed
  reads. A miss leaves ordinary execution available. Names never establish identity.
- `StateSession::run` checks actual bindings before provider execution. One
  session can service unrelated histories. Passing returned tensors to another
  session requires compatible model semantics and an explicit caller choice.
  This tensor path offers no implicit publication, in-place mutation,
  paged storage or physical sharing guarantee.
- For fallback, reference or export, call `NativeStateGraph::lower`.
  Its `kv_ports` maps each KV version to two tensor IDs and `bundle_ports`
  maps each fixed version to its ordered fields. `lower_kv` is KV-only.
  Bind by this map. Names are generated to avoid collisions. The result
  carries the native plan because ordinary Concat cannot enforce a logical
  capacity or validate a mask. Keep the guards on invocation.
  The mapping is local to this rewrite. Resolve names before serialization.

## Wire contract

ONNX IR 14 or newer, standard opset 29 and `pkg.nxrt.state` opset 2.
Guarded execution requires model precision. An explicit FP16 decoder
rewrite is rejected even where it would currently be a no-op. Ordinary
sessions reject the domain before optimization, including a node missing
its opset import and uses in nested graphs or local functions.
For KV, state inputs, intermediate versions and returned successors have type
`opaque(pkg.nxrt.state, KVCache)`. The caller supplies live values. The graph
stores no pages, owners, capacities or initializers for these ports.
Only KVAttention accepts visibility and score attributes. Reject v1, unknown state
operators, local functions, custom domains and state overloads. Native
graphs may also import standard `ai.onnx.ml` opsets 1 through 5.
Those operators cannot consume opaque values. Structural recognition
of tensor state retains its original domain restrictions. The only
supported subgraphs are [closed tensor loops](#cancel-and-replay-a-graph-loop),
[sequence scans](#scan-a-sequence-under-one-checkpoint) and
[tensor branches](#select-a-state-transition-with-if).
Concrete shapes must agree with all declared symbols.

|Operation|Contract|Standard expansion|
|---|---|---|
|Graph input S|Caller supplies an immutable history. P may be zero.|FP32 K,V inputs [B,H,P,D] and [B,H,P,Dv]|
|`KVAppend(S,K,V) → S'`|FP32 step tensors with T positive rows. Checked P+T ≤ capacity. B,H,D,Dv agree with the parent.|Two past-first Concat operations on axis 2|
|`KVRead(S) → K,V`|Chronological FP32 [B,H,L,D] and [B,H,L,Dv] over exactly the selected version. L may be zero.|Identity edges from that version. Flat graphs with one live result omit the other alias.|
|`KVAttention(Q,S,mask?,nonpad_kv_seqlen?) → Y, scores?`|Q [B,Hq,U,D], Hq a multiple of H. Nonempty history L. Optional Boolean mask or FP32 additive bias of rank zero through four and INT64 [B] valid lengths. Fully masked rows yield zero. Y [B,Hq,U,Dv]. Optional scores [B,Hq,U,L].|Attention on complete K,V with matching lengths, visibility, scale and softcap. Scores occupy ONNX output 4 with both present outputs omitted.|
|Graph output S'|Return a version without publishing it.|Return the corresponding K,V pair|

State defines what persists. Operators define what it means. EPs decide how to execute it.

Use `KvState::read` to compose a custom score function, inspect intermediate
scores or apply a tensor operator to an encoder bank. For example:

```text
past ── KVAppend(step) ── next ── KVRead ── K ── Transpose ── MatMul(Q, ·) ── Relu ─┐
  └── KVRead → original K,V            └── V ────────────────────────────────── MatMul
```

Reading creates no new version. Reader windows and masks cannot shorten the
logical history seen by other readers. A provider can fuse a read or expose
views. The portable tensor fallback can export the full paged input, costing
`4 × B × H × P × (D + Dv)` bytes before intermediate allocations. All readers
of one version share its projected fields. A private flat projection can
[omit an unused K or V feed](../state/STATEFUL_INFERENCE.md#read-only-keys-or-only-values).
The original graph still validates the entire history. If the only consumers
of one input field query its [shape or size](../state/STATEFUL_INFERENCE.md#query-history-length-without-reading-the-rows),
the private session can bind those INT64 results from the current pin.
Equal Shape slices share one input per field. Normalization uses ONNX
axis bounds and checked logical element counts. The private plan never
caches an invocation's length. Standard ONNX export retains both input ports. Use `KVAttention` for standard
attention so eligible graphs can run directly against pages.

`attention_with_scores` selects the ONNX `qk_matmul_output_mode` stage.
Mode 0 (default) returns scaled QKᵀ, 1 returns capped scores, 2 includes
the mask and additive bias, and 3 returns softmax probabilities. A mode
attribute requires a score output. The context is identical at all stages.
A learned zero-value sink changes the denominator of the softmax.
The model can express it with ordinary tensor operations.

```text
KVAttention ─── context ─────────────────────────────────────┐
    └─ masked scores → ReduceLogSumExp(axis=-1, keepdims=1)  │
                             └─ Sub(sink) → Sigmoid ──────→ Mul → next layer
```

The CPU row kernel reuses the maximum and shifted exponentials to return
`max + log(sum)` alongside the context. A fully hidden row gives a zero
context and negative infinity for the reduction. The gate stays in the
tensor stage. Other consumers can use the same reduction, including a
public output. A projected intermediate that also feeds the next layer
remains live through output collection.

The reduction must be the sole consumer of private mode-2 scores, preserve
rank and use the constant key axis (3 or −1). Otherwise tensor execution
preserves the requested outputs. A full FP32 score tensor occupies
`4 × B × Hq × U × L` bytes. For a single lane, two heads, three queries
and 8192 keys that is 196,608 bytes. The
[direct read](../../crates/nxrt-engine/tests/state_kv_pages/invoke/scores/normalizer.rs)
returns six FP32 normalizers (24 bytes) and retains one row of score
scratch. It visits the same keys and values once per query row.

The [Native CPU tensor optimizer](../../crates/nxrt-ep-cpu/src/optimizer/normalizer.rs)
also recognizes this reduction after lowering to standard ONNX Attention.
It keeps the ordinary FP32 score arithmetic and applies the CPU
`ReduceLogSumExp` kernel to each masked row before softmax overwrites it.
This saves the matrix allocation while retaining the reduction arithmetic.
The private execution graph returns Y and log Z. Public scores, nested
captures or live present K/V outputs keep the original operations.

At 32,768 keys, four heads and 16 queries, a single lane would produce
8 MiB of scores. A single scratch row needs 128 KiB and log Z needs
256 bytes. The [tensor test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/scores/normalizer.rs)
compares both outputs with a graph exposing all scores and bounds total
calling-thread Rust allocation requests during the fused call below 8 MiB.
The bound excludes input construction and session preparation.

Batch, head counts, widths and query length must be positive. Use a public
mask input, [projected padding or a proven key bias](#scores-and-padding).
Indexed banks and quantized caches use standard tensor
paths. Linear attention, causal convolution, forward recurrent cells,
streaming windows and Philox streams use the [bundle contract](#fixed-tensor-bundles) with standard tensor export.
See [Mobius modeling](MOBIUS_MODELING.md) for the broader authoring API.

### Choosing the persistent representation

Start with the smallest value a future query will need. The graph describes
the computation on that value. Check the chosen provider separately.

| Persistent state | Reader | Native CPU evidence and boundary |
| --- | --- | --- |
| K and V rows | `KVAttention` per layer | [Window, bias and sink combinations](../../crates/nxrt-engine/tests/state_kv_pages/invoke/stack.rs) can stay on pages. [Public score stages](../../crates/nxrt-engine/tests/state_kv_pages/invoke/scores.rs) can require a dense result. |
| K and V rows | `KVRead` followed by custom math | [Old and new versions](../../crates/nxrt-engine/tests/state_kv_pages/invoke/read.rs) agree across dense and paged stores. Projection can copy the history. |
| Shared latent and rotated position rows | Ordinary tensor math | [Multi-head latent attention](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/latent.rs) uses a growing `TensorBundle`. Host concatenation can copy the prefix. |
| A recurrent matrix and convolution history | A state transition per chunk | [Linear attention and causal convolution](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/sequence.rs) publish both at the selected cut. Recovery needs the corresponding matrix. |

In the latent example each row of H contains two content coordinates and
two already rotated position coordinates shared by both heads. For each
head let A expand the row into a key and B project its content into a value.
The position rows of B are zero. For the last query in a chunk, all rows
are visible. Associativity gives two equivalent computations.

```text
Expanded   softmax(q (H A)ᵀ / 2) (H B)
Absorbed   (softmax((q Aᵀ / 2) Hᵀ) H) B
```

The graph uses the second form. An independent FP64 reference explicitly
expands each key and value. The test changes content and position separately,
drops both writers and queries every branch again from a read-only session.
At FP32 the logical history is 16 bytes per token, compared with 48 for two
heads each storing a four-element key and a two-element value. These counts
exclude workspace, copies and allocator overhead. The fixture exercises
state composition and provides no evidence of a fused MLA kernel.

### Producers without a local reader

An encoder can append several chunks and return the final pair for a later
session. Each declared output pair is a root of the recognition pass even
when the producing graph contains no Attention. Walk K and V backwards
together to the same declared input pair, then validate each append in
forward order. Every intermediate length must fit the original capacity.
A later reader reuses the same proven version. A broken inner axis or a
pair assembled from different parents declines the entire recognition.

### Attention inside a model

Q, step K and step V may each come from a public tensor or a proven internal
projection. In the latter case, the model can accept hidden vectors and
retain its original external weight mappings.

```text
hidden [B,T,I] ─── Gemm-29 ─── optional Add ─── [B,T,H*D]
                         immutable weights             │
                                          Reshape [0,0,H,D]
                                                       │
                                        Transpose [0,2,1,3]
                                                       │
                                           Q, K or V [B,H,T,D]
```

Each projection takes a rank-three FP32 tensor with fixed feature width.
It can come from a public input or a [proven earlier computation](#dependent-paged-histories).
The recognizer checks both stored matrix orientations, an optional vector
bias, the immutable split vector, axis order and symbolic identity.
Batch and row count therefore come from the original input. The
runtime can reject an oversized append before running Gemm. A change to
the permutation or an overridable split vector invalidates the proof even
if the graph retains the original shape annotations. The standard path
remains available on recognition miss. Native graphs must pass admission.

```rust
let past = g.kv_state_input("history")?;
let length = g.symbol("length")?;
let mask = g.input("visible", DataType::Bool, vec![batch, 1.into(), tokens, length])?;
let next = past.append(&mut g.ops(), &k, &v)?;
let y = next.attention(&mut g.ops(), &q, Some(&mask))?;
g.output("context", &y)?;
g.kv_state_output("extended", &next)?;
```

The mask input inherits its length from the selected version. For example,
after appending T rows to P cached rows, the mask ends in P+T. For causal
self-attention supply true at key j when j ≤ P+i for query i. The
[executable example](../../crates/nxrt-mobius/src/state/tests/projection.rs)
uses two batches, multiple query heads and different K/V widths.

#### Implicit visibility

For contiguous unpadded chunks use the observed version's length L and the
query count U. Row i aligns to position p = L − U + i. This is independent
of RoPE IDs, allocated capacity, physical pages and other reads in the call.
A read of a shorter parent can have a negative initial p.

```text
parent L=2       [0 1]         query positions -1 0 1
     │ append three rows
     ▼
next   L=5       [0 1 2 3 4]   query positions  2 3 4
     ├── causal                [0..2] [0..3] [0..4]   inclusive
     └── causal, left=1        [1..2] [2..3] [3..4]
```

```rust
let visibility = nxrt_ir::state::KvVisibility {
    causal: true,
    left: Some(4095), // window of 4096 including this position
    right: None,
};
let options = nxrt_ir::state::KvAttentionOptions {
    visibility,
    scale: Some(0.25),
    softcap: Some(50.0),
};
let y = next.attention_with_options(&mut g.ops(), &q, options, None)?;
```

`is_causal` (0 or 1, default 0) limits keys to j ≤ p. The optional
`left_window_size` and `right_window_size` are inclusive distances
from p (absent or −1 means unbounded). Intersect these bounds with
[0,L) and any Boolean mask. A window never authorizes eviction.
The default dense history builder emits each layer's rule without
a mask input. Use the composable builder for extra restrictions.

An EP claiming a row region must handle **every** reader's rule and
explicit mask or decline. The CPU row path iterates the clipped range.
Tensor export shares a `Shape` / `Expand` length vector [B] per observed
version for bounded or causal reads. This supplies ONNX Attention's
`nonpad_kv_seqlen` so a projected full cache has the correct query offset.
Neither path requires a generated [B,1,U,L] mask. The synchronous
[replica reader](#run-the-reader-before-publication) shares compact
lengths across different windows.

#### Scores and padding

`scale` and `softcap` belong to a reader. Neither changes a stored key.
The default scale is 1/√D. Apply a positive finite scale, then optional
`cap * tanh(score / cap)`, then any FP32 bias. On the wire a zero cap
disables capping. A signed or zero source coefficient can be expressed
by transforming Q before the read. An explicit native scale must be positive.

Align a public Boolean mask or FP32 bias from the right against
`[B,Hq,U,L]`. The graph signature keeps its declared rank. Bind that exact
rank, even if adding a singleton would give the same number of bytes.
Only the row adapter fills in missing leading axes, borrowing the same data.

|Graph input|Meaning|
|---|---|
|`[]`|One Boolean gate or FP32 bias shared by the whole score grid|
|`[L]`|One key row shared by all queries and heads|
|`[U,L]`|A different row per query|
|`[Hq,1,L]`|A different row per head|
|`[Hq,U,L]`|Per-head, per-query rows shared across the batch|
|`[B,1,1,L]`|Per-lane padding or bias|

A two-axis operand always indexes queries and keys. For per-lane
`[B,L]` validity use `kv_padding`, even when B happens to equal U.
A scalar has no key axis. A false scalar hides all keys. A finite scalar
bias shifts the masked scores after softcap, including when the caller
observes mode 2. A scalar or its private zero/negative-infinity selection
uses one stored value. A vector `[1]` supplies an actual key axis. As with
any other non-scalar mask, supply exactly L keys or explicitly expand
the operand to L before the read.
The tensor builders `kv_attention_with_options` (append),
`kv_cross_attention_with_options` (immutable bank) and
`kv_indexed_attention` (fixed bank) share this convention. Use capacity C
in place of L for a fixed bank. A bounded prefix slices the last axis
of each non-scalar operand. A circular bank rotates the chronological
columns for each lane, preserving all head and query broadcasts. Scalars
pass through both operations unchanged.

An immutable bank has no feedback edge. With a window or causal rule,
append and immutable tensor readers derive [B] lengths from the observed
key tensor so unequal query and key counts align at the end. Unrestricted
reads omit that work.

The single-lane CPU page reader borrows Boolean visibility and FP32
additive terms directly. It selects one row by query head and token,
then applies the reader's window. The input shape matters even when
the element counts match. For Hq = U = 2, [1,2,1,L] varies by head
and [1,1,2,L] varies by query. Both cost 2L elements. Neither requires
expansion to [1,2,2,L] or an export of the KV history.

For key padding, the graph can instead take one [B,L] matrix. The following
projection has a known size before dispatch. Each reader checks L against
its own version, including the new keys if it reads an append.

```text
INT32/INT64 [B,L] → Cast(BOOL) ─┐
BOOL [B,L] ─────────────────────┴→ Unsqueeze(1,2) → [B,1,1,L]
                                                   ├→ full reader
                                                   └→ windowed reader
```

The native and recognized tensor plans check the actual producer, constant
axes and public dimensions. A tensor stage computes the projection once
and keeps it until the last reader. Only B × L Boolean elements are needed
for the projected mask. Nonzero integers select visible keys. Boolean
inputs must already contain canonical bytes. Padding changes visibility
only. It never skips appends, changes positions or authorizes eviction.

For a shared Boolean [1,1,1,L], the CPU paged reader tests contiguity
only across the union of this chunk's query windows. With 8192 keys,
32 trailing causal queries and a left distance of 3, this check covers
35 bytes. Validation and integer conversion can still touch all 8192
entries. No older keys are evicted.

The CPU storage Attention path also tests shared padding once per batch
over that union. It intersects a single visible run with the existing
query bounds in place. If windows see different runs it can still check
them individually. A hole inside a query keeps the explicit mask active.
False and additive negative
infinity exclude a key. A fully hidden row yields zero. A finite bias
is added after softcap, using the original logical key index.
Padding masks leave the query origin unchanged. Use `nonpad_kv_seqlen`
to align queries to the valid end of a right-padded prefix.

For append-order linear bias, all visible keys satisfy j ≤ i. The
distance term `slope[h] * (j - i)` and the key term `slope[h] * j` give
the same softmax over those keys. Only the key term is stored. The two
expressions differ for raw masked scores and for a normalizer with an
extra unshifted sink. Use the exact source formula in those cases.

```text
next ─ KVRead ─ K ─ Shape(axis 2) ─ Squeeze ─ Range(0,L,1) ─ Cast ─ × slopes
  │                                                                    │
  └────────────────────────── KVAttention(Q, next, bias) ◀──────────────┘
```

The CPU page reader folds this recipe into the score loop. It uses the
query head's slope and the chronological key index, even inside a window.
It adds the term after capping. The slope must be a finite inline FP32
constant of shape [1,Hq,1,1] or [1,1,1,1]. Readers can share the recipe
while applying their own visibility, scale and cap. The loop reads the
visible K/V rows and keeps score scratch for one row. It needs neither
a history export nor a [1,Hq,1,L] allocation.

The same bias can be restricted by Boolean visibility. Express both
operands with a standard ONNX selection on the same version.

```text
keys → Shape → Range → Cast → Mul(slopes) ───┐
                                              ├→ Where(keep, bias, −∞) → KVAttention
valid [B,L] → Cast → Unsqueeze → keep ───────┘
```

The visibility can also be a public Boolean input with
broadcast axes. Check its key length independently. A singleton key
axis cannot authorize a longer history. For the direct CPU page reader
the tensor stage owns only the visibility projection. The reader accepts
`KvScoreKind::Linear { masked: true, .. }` and consumes that Boolean
operand and the slopes separately.
It skips hidden keys before loading K/V and adds the original key term
after softcap. With shared padding this needs L Boolean elements per
lane and Hq slopes, independent of query length. A reader that only
accepts `masked: false` cannot claim the combination.

For example, visibility [1,0,1] retains the bias terms at 0 and 2.
Use a different position expression if the model renumbers visible
keys. A finite negative constant in the false branch is also a different
operation. It still contributes to softmax when all keys are hidden.
Such a graph cannot use this selection proof.

Admission ties the range to this exact version's key axis and a unit
step. Tensor recognition also follows the projected key through its
Identity view. An equal length on a different version proves nothing.
An observable intermediate, a mapped slope or a provider lacking this
rule keeps the tensor path available. There the FP32 bias costs
`4 × Hq × L` bytes for distinct head slopes, independent of batch and
query count. Materializing history can cost additional space.

The [score tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/scores.rs)
compare two readers with different numerical rules against scalar evaluation.
They check which path exported the history and how many bytes moved.

#### Exporting compact broadcasts

Keep one validity flag per key and one destination per updated row.
Let the graph insert the singleton axes. For example, these ONNX
expressions give the same position view for `ScatterElements`.

```text
positions [B,T] ─┬─ Unsqueeze([1,3]) ──────────────────────────────┐
                 ├─ Unsqueeze([-1,-3]) ────────────────────────────┤
                 └─ Unsqueeze([-1]) → [B,T,1] → Unsqueeze([-3]) ───┘
                                                                   ↓
                                      [B,1,T,1] → Expand(Shape(update))
```

Use constant INT64 vectors for axes. Each `Unsqueeze` counts negative
axes from the end of **its own output**. The recognizer follows the
source dimensions through both steps. Equal sizes alone are ambiguous,
especially with one batch or one query.

| Operand | Source | Required view | Example axes in execution order |
|---|---|---|---|
| Key padding after any Boolean cast | `[B,L]` | `[B,1,1,L]` | `[-2]` then `[-3]` |
| Query positions or destination slots | `[B,T]` | `[B,1,T,1]` | `[-1]` then `[-3]` |
| Chunk or prefix predicate | `[U,L]` | `[1,1,U,L]` | `[-3]` then `[-4]` |

For an [explicitly bound tensor pair](#noncontiguous-kv-rows), use
the same position source for both lanes. For a native reader, keep
the predicate tied to the exact query and key version. No extra
metadata is needed for the broadcast. A public mask still has to be
returned. Duplicate, out-of-range or caller-overridable axes cannot
prove a private broadcast. Keep ordinary tensor execution when the
state binding cannot be proven.

Run these seven CPU checks from the repository root.

```sh
bazelisk test //:nxrt-mobius-test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=split_position_broadcasts --test_arg=prefix_boundary_uses \
  --test_arg=chunked_and_global --test_arg=bidirectional_prefix_and_global \
  --test_arg=position_proof_rejects_ --test_arg=aligned_queries_share_ \
  --test_arg=position_rules_borrow_ --test_output=all --nocache_test_results
```

The fixed-bank test writes slots `[-1,6]` in an eight-row bank with two
rows per page. It compares K and V with a dense run and checks that only
one extra page is live. The prefix test uses 32 queries and 32,768 keys.
It checks the output at the prefix boundary, requires
`session.has_tensor_projection()` to stay false and checks that the
calling thread requests fewer heap bytes during invocation than one
Boolean query-by-key grid.

#### Broadcast masks in row plans

Native and recognized tensor invocations can borrow the source of a
private ONNX `Expand` for Boolean visibility or FP32 bias. Accept a
constant inline shape or derive the score axes from the reader itself.

```text
Shape(Q)[0:3] ──┐
                ├─ Concat ── [B,Hq,U,L] ─┐
Shape(K)[2:3] ──┘                        ↓
keep [L] ───────────────────────────── Expand → Where(keep, 0, −∞) → KVAttention
  └────────────────────────────────────────────────────────────────→ row reader
```

The query slices must cover its first three axes in order. The last
extent can come from axis 2 of either `KVRead` field, the corresponding
tensor K or V, or its identity projection. Both fields must describe
the observed version. This proof also applies to the limit of a key
index range. GQA uses the query head count.
Check the declared grid against the live shapes even if a dimension
was assigned a new symbol on reload.

In Mobius, use [`KvState::broadcast_mask`](../../crates/nxrt-mobius/src/builder/kv_state.rs)
when the operand intentionally repeats along the key axis. For example,
a Boolean `[U,1]` gate can disable entire queries for every head and lane.

```rust
let mask = history.broadcast_mask(&mut op, &query, &gate)?;
let context = history.attention(&mut op, &query, Some(&mask))?;
```

This emits the shape computation and expansion above. A compatible
reader consumes the U flags. A tensor fallback can materialize the grid.
Pass a scalar or a complete key row directly to `attention` to avoid
adding these nodes. Use `kv_padding` for per-lane validity.

The expanded operand always covers the full key axis. A target ending
in one only preserves the supplied key length. A target supplying the
full length can also repeat one source key across the whole axis. For
example, `[Hq,U,1]` can disable individual rows. `KvMaskKeys` records
what the EP can rely on across bindings. `Full` needs exact coverage,
`Singleton` stores one column and `FullOrSingleton` must accept either
extent. Use the stored width to address each row. Every consumer must
allow repetition before a short binding can serve a longer history.

For `Singleton`, the tensor replica binds one column and uses standard
ONNX `Expand` to the projected key capacity. Lengths and windows still
limit visibility. Drift indexed Attention verifies the literal expansion
and reads key zero at the correct batch, head and query. An authored
`Expand` can also repeat a complete padding or bias row over those three
axes. In that case the indexed reader keeps the original row and uses
the actual key index. Only the source must fit the device tensor limits
when streaming eliminates the private grid. A declared scalar is one
value for all keys, both as a direct input and behind a proven full-key
expansion. Unknown rank cannot establish a scalar. An expansion to one
key still produces a short mask and hides the remaining keys. A symbolic width reserves
room for full rows so the same plan can rebind a longer operand.

The selection may precede or follow expansion. Exact FP32 scalar zero
and negative infinity let the reader use Boolean visibility directly.
A finite sentinel still contributes to softmax. Keep observable outputs
in the tensor graph. A provider must support the compact operand itself.

The [32K test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/scores/broadcast.rs)
uses four heads and sixteen queries. Both contiguous and paged CPU readers
bind 32 KiB of Boolean input. Materializing the intermediate grids would
take 2 MiB for visibility and 8 MiB for bias. The test bounds calling-thread
Rust allocation requests during invocation, excluding feeds and KV import.

#### Expanded masks on CPU

In the CPU tensor path, an explicit `Expand` can repeat a smaller mask
using a read-only view. Attention keeps the declared key length while
collapsing zero strides before gathering or widening the data. A mask
expanded from one key to seven covers seven keys. Supplying the original
length-one mask covers only the first key. The remaining scores stay hidden.

For example, broadcasting a 32,768-byte Boolean padding row across two
lanes, eight heads and 128 queries would require 64 MiB of dense mask
storage. With a contiguous source row, the CPU reader borrows those 32 KiB
directly. This counts mask storage alone. A consumer requiring dense input
or an independently bound output still needs a copy.

The Apple Accelerate path for dense ONNX `Attention` can also shorten the
two matrix products without constructing a triangular mask. For each query
block, intersect the last query's causal frontier with the padding limit
and declared mask width in each lane. Take the widest lane and tighten it
with the Boolean mask when present. The row operation still handles holes,
earlier frontiers and fully masked rows. The physical KV stride stays fixed.

For a causal prefill of 2,048 tokens with no past, the 32 blocks of 64
queries cover 2,162,688 score elements per head across the two products'
shared grids, compared with 4,194,304 for the full square. The largest
FP32 score tile needs 512 KiB per worker. These are shape calculations.
The existing cost and finite-product checks still apply. Score capture,
softcap and the single-query path do not use this block optimization.

CPU `FusedAttention` also collapses repeated axes before reading an
additive bias. Its fused `Add` follows ordinary broadcasting, so a singleton
key covers every key. For the same grid, a contiguous FP32 bias row
requires 128 KiB of borrowed storage. Widening a strided FP16 row produces
32,768 FP32 values instead of 67,108,864.

This fusion returns only the final product. Each query row can therefore
finish both matrix products before the next block reuses its scores.
For grids above 2 MiB the CPU plan keeps as many complete FP32 score rows
from one matrix as fit in 2 MiB, with a minimum of one row. The example
above needs 16 rows at a time, reducing the score workspace from 256 MiB
to 2 MiB. The [workspace tests](../../crates/nxrt-ep-cpu/src/kernels/fused_attention/workspace_tests.rs)
check that plan and execute a 33-query case over 32,768 keys.

Mask indexing uses the original batch, head and query coordinates.
When V broadcasts the same probabilities into multiple outputs, all
consumers finish before the tile is reused. The full result stays private
until the last input read so an overlapping output is safe. Allow separate
space for that result, GEMM packing and any input conversions. Widened
operands can now be live together across blocks. The score bound says
nothing about total process memory or latency.

CPU also moves an eligible floating-point `Cast` or a `Where` with two
scalar alternatives before a private `Expand`. For example, an exported
graph can convert its Boolean padding row to zero or negative infinity
once, then broadcast that bias across heads and queries. The original
shape input still drives `Expand`. Exposed or shared intermediate masks
and non-scalar alternatives keep their original order.

#### Chunk membership

For chunk size C, a causal query at chronological position p sees keys
from `p - p % C` through p, intersected with any window and padding.
Chunk boundaries are independent of page boundaries and invocation size.
Appending positions 3, 4 and 5 with C = 4 gives these inclusive ranges.

```text
KV version      0 1 2 3 4 5
query 3         * * * *
query 4                 *
query 5                 * *
global reader   * * * * * *
```

The graph uses ordinary ONNX integer arithmetic. Derive L from axis 2
of the observed key and U from axis 2 of the consuming query. Compare
`Range(0,L,1) / C` with `Range(L-U,L,1)[:,None] / C` and prepend two
singleton dimensions. An optional And intersects Boolean visibility.
Causality is a separate reader option. A query before key zero has
no visible keys under that option.

The CPU paged path requires the two exact length sources, axes, positive
identical constant divisors and unit steps. It intersects each chunk
with the reader window and optional causal bound. Integer division truncates
toward zero even when U exceeds L. Direct reads avoid materializing both
the U × L predicate and the full KV tensors. `KvScoreKind::Indices`
describes the index rule, whether it consumes Boolean visibility and
whether heads share that operand. An observable
intermediate or an EP without support for this rule can require
tensor execution, including the full predicate and a history export.
The [chunk tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/scores/chunk.rs)
compare direct, decomposed and reloaded tensor graphs on the same inputs.

#### Bidirectional prefixes

Prefix LM gives each query access to the whole prompt and to causal
history. For a fixed prefix length P, key k is visible when
`k < P || k <= q`. A causal sliding window with a retained prefix
would still hide later prompt tokens. The two rules differ at query 0.

```text
P = 3, L = 5, U = 5      keys 0 1 2 3 4
                 query 0      + + + . .
                 query 1      + + + . .
                 query 2      + + + . .
                 query 3      + + + + .
                 query 4      + + + + +
```

Mobius emits `Or(Less(k,P), LessOrEqual(k,q))` with the same trailing
indices as chunk membership. The proof requires a nonnegative inline
INT64 scalar, the same key range in both comparisons and the actual
query and observed KV version. It survives tensor export and reload.
Per-request lengths can still use an explicit Boolean mask.

The direct CPU row path clips the exclusive end to `max(P, q + 1)`
within the observed history. Padding, reader windows and an explicit
causal flag further restrict this interval. Padding never renumbers the
prefix. For U > L, queries preceding key zero can still see prefix keys.
No query can read keys absent from the selected version. Supply the
complete prompt before computing representations that need it.

The [32K case](../../crates/nxrt-engine/tests/state_kv_pages/invoke/scores/chunk.rs)
gives 32 queries a single 32 KiB padding row and bounds calling-thread
allocations during the read below the 1 MiB Boolean grid alone. A tensor
fallback may construct that grid. Neither path shortens the history.

If every reader of a prefix mask is causal or has zero right extent,
the row planner can drop the prefix test. With R queries remaining,
every admitted key satisfies `k <= valid_length - R <= L - R = q`.
The causal arm of the predicate already holds. A negative frontier admits
no keys. Keep the original input checks and any explicit holes. A shared
padding vector then needs only one row. A reader with lookahead keeps
the original predicate for the whole group so no second mask is staged.

Drift computes the right edge inside the kernel. With live length L,
U queries, zero-based row i and inclusive right distance R, the exclusive
end is `L - max(0, U - 1 - R - i)`. An end at or below zero hides every
key. Causality forces R to zero. For fixed banks and appends, substitute
the total key count for L and the new key count for U. Clip R to the
largest observable distance before narrowing to shader integers.
Compute the left edge from the original position. Intersect both edges
with any explicit bounds, padding and holes. No extra window tensor or
change to the stored history is needed.

For a group that still needs the predicate, the replica can upload
one exclusive end per query as INT32 [B,1,U,1]. A single trailing query
needs only the ordinary live length to enforce the prefix. With holes,
an independent padding row can broadcast over all queries. Explicit
per-query holes still use Boolean rows.

```text
observed version → max(P, q + 1) → clip and rebase to projected pages → ends
Range(0, capacity, 1) ──────────────────────────────────────────────── Less
                                                                       ↓
live lengths + window ────────────────────────────────────────── Attention
```

Lengths keep the original query alignment. Two readers can share the
same end limits while applying different windows. The private graph
uses standard ONNX operations. Drift indexed Attention can consume
[the ends directly](../validation/state-kv/README.md#reading-pages-inside-attention).
Other plans can materialize the comparison.

#### Explicit position history

An append defines storage order. A model can assign different coordinates
to those rows. With coordinates `[5,9,6,9]`, a query at the first 9 can
see the later 6 and the tied 9 under position causality alone. Truncating
the KV read at the query's storage index changes the result.

```text
past_position_history ─ StateRead ─ [B,P] ─┐
position_ids [B,U] ────────────────► Concat(axis 1)
       │                                  ├─ StateReplace ─► present_position_history
       └─ query coordinates         key coordinates [B,L]
                └────── reader rule ──────┘
                             │
past.i ─ KVAppend(K,V) ─► present.i ─ KVAttention(Q, rule)
```

Mobius emits one [appendable bundle](#appending-a-tensor-field) for the
stack. Its schema is `pkg.nxrt.position_history.v1` with one INT32 field
`positions`. For a known batch B, `initializer: empty` creates [B,0].
For dynamic B, supply [B,0] explicitly to start empty. Bind its two ports
to one slot in the same handle as the KV slots. This keeps the matched
versions together across sessions, forks, cancellation and restore.
Raw invocation still lets the caller choose independent snapshots. A
length check cannot identify a different branch of equal length. A graph that
uses only append indices needs no coordinate feedback. Coordinate order
alone cannot authorize speculative trunk cuts.

|`KvScoreKind::Positions` rule|Rule on key k and query q|
|---|---|
|`Causal`|Keep k ≤ q. An explicit append window also applies its own causal frontier.|
|`Prefix`|Keep k ≤ q and either k < prefix or k > q − width. The prefix remains causal.|
|`Distance`|Keep k ≤ q and add −abs(k − q) × slope after softcap. Slopes can differ by query head.|

All three rules can also require key padding (`masked: true`). Intersect
Boolean results with `And(keep, rule)`. Select additive results with
`Where(keep, bias, -∞)`. The compact reader accepts Boolean [B,1,1,L]
validity, including a single shared [L] row. Its key extent must match the
observed KV length independently of the coordinate check. On keys
`[5,9,6,9]`, padding `[1,0,1,1]` hides the first 9 only. A query at 9
can still see the later 9 under position causality. Padding neither changes
coordinates nor authorizes eviction.

The standard tensor graph widens to INT64 before subtraction. The row
partition proves that the trailing U coordinates are the query input and
checks B, U and P + U = L against each reader before dispatch. CPU borrows
the concatenated feedback directly, compares coordinates per key and
computes unsigned distance over the full INT32 range. This needs one
4 × B × L byte coordinate result across layers. A projected padding row
adds B × L Boolean bytes. CPU narrows contiguous visibility once per reader
and checks holes before loading keys. The direct path avoids a U × L
predicate or H × U × L bias. For 32,768 keys, 128 queries and two heads,
the compact operands occupy 160 KiB per lane. A dense FP32 bias alone
would occupy 32 MiB. These sizes exclude inputs, KV pages and scratch.
An EP may decline the rule and run the tensor graph. A visible mask
intermediate can also require tensor execution. See the
[coordinate tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/scores/coordinates.rs).

#### Embedded index inputs

An immutable FP32 table of shape `[N,I]` and public Int32 or Int64 indices
of shape `[B,T]` give an ordinary axis-zero Gather of shape `[B,T,I]`.
The plan checks these axes without reading the table or the indices.
The tensor program still performs the lookup and validates index values.

```text
indices ─► Gather ─► RMSNormalization ─► Q/K/V ─► KVAppend + KVAttention
              ▲                                         │
         tied table                     output projection + residual
              │                                         │
              └──► logits projection ◄── feed-forward + residual
```

The bound plan keeps one count when all rows agree. Otherwise it keeps
the resolved axes of each Q/K/V source. A two-row append with one query
can run on pages, including when a projection produces the query. Index
rank and unrelated scalar output selectors do not affect this decision.

The [Native CPU fixture](../../crates/nxrt-engine/tests/state_kv_pages/invoke/stack/embedded.rs)
reloads three blocks with a tied table, normalization, gated feed-forward
layers and explicit causal masks. It compares paged and dense outputs and
all histories for both integer types. Lowering to tensor feedback and
recognizing it again yields the same logical operations. Changing the
Gather or normalization axis invalidates this proof on both paths.

For packed encoder-decoder `Attention`, the query determines the
batch and token axes. Memory can carry a separate sequence length.
Projection proofs also follow literal, unit-step feature-axis slices and
shape-preserving gated joins. A path through packed encoder-decoder attention establishes only
geometry, even if it rejoins a [row-local branch](#selecting-rows-inside-one-invocation).
The tensor program still evaluates the full operation, including its
memory, mask, and both gate inputs.

#### Rotary projections

Position and history length can differ. Keep position IDs, phase generation
and standard ONNX `RotaryEmbedding` in the tensor program. For whole calls
the state plan follows the data input through the
rotation and checks the declared head geometry and phase dimensions.

```text
positions ─► cos, sin ───┬──────────────► later layers
                         ▼
Gemm ──► packed rotation ──► split + transpose ──► K for append or Q for attention
Gemm ──────────────────────► split + transpose ──► head-major rotation ──► K or Q
```

The [FP32 proof](../../crates/nxrt-ir/src/state/projection/rotary.rs)
accepts packed `[B,T,H*D]` with an explicit head count or head-major
`[B,H,T,D]`, including direct head-major feeds. Rotate an even prefix
`R <= D` with adjacent or split-half pairing. The phase tensors are either
`[B,T,R/2]` or matching tables `[N,R/2]` indexed by Int64 `[B,T]`.
The tensor kernel validates lookup bounds before the affected append.

For a [partial acceptance](../state/STATEFUL_INFERENCE.md#select-a-row-prefix)
the position path must also preserve rows. The planner checks both phases
in either layout. Every public feed listed by `KvPrefixInputs::feeds()`
must have the proposed width on its specified axis.

| Phase source | Inputs to synchronize with K and V |
| --- | --- |
| Immutable lookup tables | The position IDs on axis 1. The table length is independent. |
| Explicit per-row cosine and sine | Both public phase tensors on axis 1. |
| Pointwise sine or cosine of positions times fixed frequencies | The source positions on axis 1. Casting to FP32, scalar position division, inserting the last axis and scaling the result by a scalar preserve rows. |

An arbitrary indexed table input, a phase reduction across time or an
unrecognized computation cannot justify an interior cut. A complete
invocation can still run. The same restriction applies if an earlier
attention read can mix future rows into the projection.

Mobius `Rotary::rotate_pair` lets Q and K use different head counts with
shared phases. In the [three-layer test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/stack/embedded.rs)
the first stage produces both phase tensors once per invocation and the
last reader releases them. The [indexed test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/rotary.rs)
checks the stored keys by hand, including the unrotated suffix, and retries
from the same state after a failed lookup.

#### Paged execution with tensor producers

A graph can run its projections without exporting the history.
The [IR partition](../../crates/nxrt-ir/src/state/rows/wiring.rs)
accounts for each source node and each visible output before placement.

```text
  hidden + weights ──► ordinary tensor session ──► Q, K, V
                                                  │
  history + mask ────────────────────────────────► row kernel
                                                  │
                                     private append + contexts
                                                  │
  residual, Q, weights ──► ordinary tensor session ◄─┘
                                   │
                        logits and replacement fields
                                   │
                       caller chooses what to publish
```

Only the original tensor producers enter the first session. It shares
the weight store and has no KV ports. The row kernel receives the actual
projected tensors after their dtype and axes are checked against the
bound history. The same source plan guards both boundaries. A projected
append still cannot grant recovery at an arbitrary interior row.

The [Native CPU test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/projected.rs)
alternates one and two rows with masked and unmasked grouped attention.
The singleton-only store exercises tensor feedback on the wider call. A separate
[mapped bias test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/weights.rs)
hands a tensor-produced history to a paged row session. A rank-four
input plus an immutable broadcast bias can also supply a row directly.
Extra public projection outputs or other uncovered operations keep the
whole graph on the tensor path. Tensor production and complete KV
lowering are distinct costs. Only the latter sets `has_tensor_projection()`.

#### Tensor consumers after paged attention

A context can be a public output and an input to another calculation.
The [partition](../../crates/nxrt-ir/src/state/rows/stage.rs) walks back
from public results and replacement fields, stopping at known graph
inputs, incoming tuple fields, projected rows and contexts. Each source
node must belong to exactly one stage. A result used twice stays live
until both consumers finish. Both tensor sessions use the same weight
store. Neither has access to the KV store.

The invocation checks shared dimension symbols before splitting the
inputs. For example, a single mask and an index vector can declare the
same length even if separate programs consume them. Only row operands
determine whether a wider invocation is needed. A scalar score index
does not change that decision.

The [logits example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/projected/consumers.rs)
uses two readers, a shared query projection, head merge, output projection,
residual addition and a tied logits weight. A failed Gather discards the
private page and leaves the original slot version retryable. A seeded
generator with implicit state is rejected during preparation. For a consumer
that supplies another KV append, see [dependent paged histories](#dependent-paged-histories).

## Linear and circular KV snapshots

Use `indexed_kv_input` for a pair of fixed-capacity tensors. A plain
`KvSpec` selects linear addressing. Pass `spec.circular_slots()` for a ring.
For contiguous writes, both forms emit two standard [TensorScatter](https://onnx.ai/onnx/operators/onnx__TensorScatter.html)
writes on axis 2. Both return the full physical tensors as replacement
feedback. The graph carries the address mode. The runtime has no ring
layout to infer from a group name or a tensor shape.

```text
past K,V ───┬───────────────────────────────► old readers
            └─ paired TensorScatter writes ──► new readers and full K,V
                      linear or circular
```

A tensor graph obtains the guarded indexed write plan when both TensorScatter
nodes use sequence axis 2 (also −2 or the default), identical addressing
and the same start input. The plan checks every offset on every call,
including identical input shapes. A mode mismatch, different offset
operand or arbitrary ScatterElements assignment declines recognition.
Append-only page kernels decline this plan too.

A proven Attention over either physical pair reads that exact version in
the same effect plan as the write. A ring address never implies a read
origin. The caller supplies the valid prefix, order and visible keys.
Changing the origin affects the read order even if the bank never changes.

```text
physical v0 ──► indexed write ──► physical v1
     │                                │
     └─► old Attention                └─► new Attention + valid prefix
```

The source plan validates proven readers before writing pages or exporting
the bank. A split can reuse that binding when every residual read matches
its source operands and options and takes a direct query and optional mask.
Store write width and query length are independent. Derived operands may
require a separate proof in the isolated region. When a custom mask defies
recognition, keep ordinary tensor execution, the write guards and any
independently proven direct reads.

```rust,ignore
let bank = g.indexed_kv_input("cache", 0, spec.circular_slots(), StateAliasing::Forbidden)?;
let next = g.ops().kv_indexed_update(&bank, &key, &value, &start)?;
let read = IndexedKvRead::Circular {
    oldest: &oldest,
    valid_lengths: &valid,
    options: KvAttentionOptions::default(),
};
let y = g.ops().kv_indexed_attention(&query, &next, read, Some(&mask))?;
g.output("context", &y)?;
g.kv_output(&bank, &next)?;
```

The caller supplies Int64 vectors of length B. Each lane writes T rows
starting at a nonnegative offset. Require 1 ≤ T ≤ C for capacity C.
Linear writes must end within the bank. Read them with
`IndexedKvRead::Prefix { valid_lengths: &valid, options }`. Use
`KvAttentionOptions::default()` to read the whole valid prefix. For a ring, supply the
oldest nonnegative position of the version being read. Each valid length
must be in 1..=C. Keep these controls together with the corresponding
snapshot when forking or restoring it.

For contiguous writes, fixed Dense, LFM3 and all-visible hybrid attention
compute one post-write length per lane. Eligible layers in a graph share
that vector.

```text
positions [B,U] → first position ──────┬─→ TensorScatter(K,V) → full banks
                                       │                          │
                     count U ─── Add ←─┘                          │
                                  ↓                               ↓
                           INT64 lengths [B] ────→ Attention(Q, K, V, …)
                                                   per-reader window
```

ONNX `nonpad_kv_seqlen` sets the valid end and aligns query i to
`start + i`. For a causal window of width W use left distance W−1.
With U = 128 and C = 32,768, one Boolean [1,1,U,C] occupies 4 MiB.
The shared length takes 8 bytes. This compares graph operands only.
K/V still occupy their full banks and a provider can use score scratch.
Explicit holes can be passed separately. A circular origin or arbitrary
position order cannot be inferred from a prefix length.

Hybrid right padding uses consecutive physical positions for all U rows.
For example, writing two real rows and two padding rows at start 5 gives
length 9. Query 0 sees through slot 5 and query 1 through slot 6. Passing
length 7 instead would shift both causal boundaries back by two. Only the
real prefix advances recurrent state and the caller resumes at 7, replacing
tentative rows. Keep this commit cursor separate from the attention length.

#### Bound attention reads to the written prefix

Use this optional Rust IR pass once after building a fixed-capacity tensor
graph and before creating a session. Pass the bank capacity in slots,
even when the current prompt is shorter. The graph still returns full
K/V banks for feedback. No new state port or inference metadata is needed.

```rust
use nxrt_ir::{Graph, state::lower_fixed_attention_prefix};

pub fn prepare(mut graph: Graph, capacity: usize) -> Result<Graph, String> {
    lower_fixed_attention_prefix(&mut graph, capacity)?;
    Ok(graph)
}
```

Use one sequence with K/V shaped [1, heads, C, width]. Supply the same
INT64 [1,U] position tensor for all linear writes and causal controls.
The caller must guarantee consecutive, increasing positions in [0,C)
at every invocation. Keep full reads for arbitrary writes or a ring.
If the pass rejects a graph, it returns an error before changing it.

For example, at C = 32,768, writing positions [2,3] sets L = 4. Mark
keys 0 and 1 as padding by passing `keep` of shape [1,1,1,C] starting
with [false, false, true, true]. Give key 2 a bonus with FP32 `bias`
of shape [C] starting with [0,0,1,0]. The first query sees only key 2.
The second sees keys 2 and 3 with biases 1 and 0. Using L = 2 because
only two keys are visible would discard both written keys.

`lower_fixed_attention_prefix` verifies the
length comes from the same positions as the linear writes, then reuses it
as the slice end for K/V before any storage casts. Full scatter outputs
stay available to the next call. A reader can supply a Boolean mask or
FP32 bias. Keep scalars intact. For ranks one through four, slice only
the final capacity axis, preserving broadcast axes and the reader's window.
Readers of the same value share its slice. A key mask stays [1,1,1,L] for
written length L even when several queries read the bank.

If the graph already has an explicit causal mask, build it from the same
positions as the writes. For the padding and bias example above, the pass
recognizes this standard ONNX pattern and rewrites the reader as shown.

```text
Before
  causal = LessOrEqual(Range(0,C,1), Unsqueeze(positions, [1,3]))
  scores = Where(And(causal, keep), bias, -∞)       [1,1,U,C]
  y      = Attention(Q, K, V, scores)

After
  scores = Where(keep[..., :L], bias[:L], -∞)     [1,1,1,L]
  y      = Attention(Q, K[:, :, :L, :], V[:, :, :L, :], scores,
                     nonpad_kv_seqlen=[L], is_causal=1)
```

Different readers can compute separate comparisons or mix them
with lengths. Verify each control against the same position value used by
the writes. Equal shapes alone cannot establish that two timelines agree.
Reuse an existing proven length for the shared slices when available.

Supply consecutive, increasing in-bank positions in query order.
For U writes and exclusive end L, position i equals L − U + i. With
one position per query and no pre-existing window, Attention from opset
24 onward can express this comparison with `is_causal` and the shared
length L. No [U,C] comparison or [U,L] mask slice is needed.

The same proof applies when a reader combines causality with padding
or an additive bias. Let `causal` denote the verified slot comparison.
For aligned readers, pass the following operands to causal Attention
with length L. Slice the final key axis once per distinct operand.

|Original operand|Operand after lowering|
|---|---|
|`And(causal, keep)` in either order|Boolean keep|
|`Where(And(causal, keep), 0, -∞)`|Boolean keep|
|`Where(causal, bias, -∞)`|FP32 bias, or no operand for constant scalar +0|
|`Where(And(causal, keep), bias, -∞)`|`Where(keep[..., :L], bias[..., :L], -∞)` for key vectors, either order of And|

Readers with the same keep, bias and fill inputs share one selection.
Different biases can still share the padding slice. For the vector shapes
above with U = 128 and C = 32,768, a private FP32 selection shrinks from
16 MiB to at most 128 KiB. The 4 MiB Boolean intersection disappears.
These are graph operand sizes. They exclude input slices, K/V storage
and provider scratch. Per-query inputs can still require U rows.

For example, a [1,1,1,C] padding vector stays [1,1,1,L] across all U
rows. The graph need not build a [1,1,U,C] Boolean or FP32 intermediate.
Retain observable intermediates at full capacity. Independent row symbols
keep the original broadcast check. A scalar can pass through unchanged.
A nonscalar operand must cover C keys because a singleton key axis can
broadcast in a composition yet act as a short mask in Attention. Only
immutable scalar negative infinity proves exclusion in a selection.
A finite fill can still contribute when a row has no visible keys.
The [Native CPU tests](../../crates/nxrt-mobius/src/state/tests/conformance/frontier.rs)
compare full and bounded executions at the start and end of a 32K bank.
[Run the comparison locally](../validation/state-kv/README.md#check-fixed-attention-masks).

A single position broadcast to several queries has different semantics.
Such readers, older schemas and independently anchored windows keep
explicit visibility. If a private comparison is available, slice its slot
vector first and share one [U,L] result across those readers. Preserve the original
capacity when another consumer, graph output or nested graph observes
the comparison. Check all readers before modifying the graph.

```text
C = 5, start = 4, T = 2, oldest = 3, valid = 3
physical slot        0    1    2    3    4
before               a    b    c    d    e
after                y    b    c    d    x
chronological read   d    x    y
```

For physical slot s the chronological column is `(s - oldest) mod C`.
Compare that column with the lane's valid length and the reader's window
around `valid - U + i`. Rotate an optional Boolean keep mask or FP32 bias
by the same column mapping. False and negative infinity exclude a key.
A fully hidden row returns zero. Keep scale and softcap on Attention.
Applying causality again in physical slot order would hide the wrong keys
after wraparound.

The tensor projection keeps K and V in slot order. For a shared bias or
per-lane key padding, rotation needs only B × C indices. An unrestricted
read with key padding keeps its visibility at [B,1,1,C]. A query-dependent
window can still produce [B,1,U,C] visibility and combining it with a
per-head bias can produce [B,Hq,U,C]. A provider may also copy the input
bank to produce the output.

All queries read the same snapshot. When an early causal query needs a
key that a later write would evict, split the step before that write or
retain the earlier version. A mask cannot recover overwritten data.
The [portable example](../../crates/nxrt-mobius/examples/state_kv.rs)
exercises both modes with unequal per-lane positions.

### Noncontiguous KV rows

An edit can replace several rows without changing the intervening keys
or the bank length. For a linear bank, pass an Int64 `[B,T]` input to
`op.kv_indexed_update_positions(&bank, &key, &value, &slots)`.
The corresponding K and V rows use the same physical destinations.

```text
capacity 4       0   1   2   3
old version      a   b   c   d
slots [-1, 1]    a   y   c   x      writes [x, y]
slots [-1, 3]    rejected           both would write slot 3
```

The [recognizer](../../crates/nxrt-ir/src/state/recognize.rs) checks two
axis 2 (or −2) ScatterElements assignments with no reduction. Both use
the same positions input, unsqueezed on axes 1 and 3 and expanded to the
full shape of the updates. A shared grid requires equal widths. Separate
grids support different K and V widths. The plan preserves ordinary tensor
readers, public grids and both full results. Physical writes grant no
assumptions about visibility, chronological order or append-only storage.

On every guarded call, [validate the compact input](../../crates/nxrt-ir/src/state/plan/indices.rs)
before dispatch. Check bounds in `[-C,C)`, normalize negative addresses for
collision detection and require distinct slots within each batch lane.
A lane can reuse a slot from a different lane. Scratch for collision
detection scales with T and is unnecessary for a single row. The signed
values seen by ONNX remain unchanged. A bare graph keeps ordinary ONNX
semantics. Use explicit KV bindings to request these guards.

The [CPU checks](../../crates/nxrt-mobius/src/state/tests/conformance/positions.rs)
cover signed aliases, independent lanes, invalid maps and unchanged input
banks. The [portable example](../../crates/nxrt-mobius/examples/state_kv.rs)
also exercises masked attention over the updated physical slots.

### Private page writes for a complete fixed bank

A fork often edits just one page. Exporting the old bank and importing
a new one would still move every row. An explicit paired invocation can
[skip that round trip](../../crates/nxrt-ir/src/state/paired.rs) when
each updated bank has one independent fixed replacement. Other banks
can be read-only. For example, a decoder can update its self-attention
history and read a shorter encoder history in the same forward. Both
stores must offer row access. Only the decoder store needs replacement
support. Updates and compact indices are ordinary graph feeds. The proof
covers every node, including private index expansion. A raw tensor tap,
computed update or missing capability keeps the original execution path.
Bare ONNX execution is unchanged.

The session binds all original guards before the first write. It passes
[borrowed updates and a slot iterator](../../crates/nxrt-session/src/state/invoke/replacement.rs)
to each selected store. Linear and circular TensorScatter use one start
per lane. ScatterElements uses signed positions. A write-only call needs
no expanded grid, full tensor projection or attention EP.

An Attention reader can borrow either version in the same call.
Isolate the remaining nodes with the original value IDs, then prove
the ordinary read-only paired graph and negotiate its row programs.
The write controls say nothing about visibility. For example, wrapping
a physical address does not rotate a caller's mask or imply a causal
window. The mask still indexes the physical slots.

For example, a caller can write slots 6 and 7 of an eight-slot bank, read
the new bank with valid length 7 and read the old bank in full. The new
reader skips slot 7 even though it was written. The successor still holds
both updates. Direct paged execution can do this without exporting either
bank or expanding a length to a score matrix.

```text
old bank ─┬──────────────────────────→ old-version readers ─┐
          └→ checked writes → private bank → new readers ──┤
                                  └────────────────────────┤
read-only bank ──────────────────────→ independent readers ┴→ results
```

A two-row replacement may have a single query or many. Check the
reader's own dimensions and chunk support before staging. If that
additional proof fails, the original tensor graph can run instead.
After the first write, any error discards all candidates without replay.
The [integration tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/paired/replacements.rs)
count history exports, compare contexts against dense execution and
inject a failure after both readers dispatch.

The single-lane FP32 paged store forks page references and detaches each
touched page once. Fork metadata still scales with the page count.
Multi-head gathering needs at most one K/V row of scratch. A replacement
does not establish an append prefix. The caller publishes all staged
successors together. Cancellation or a later bank running out of pages
releases the candidates and leaves the pinned parents intact.

## Linear attention and causal convolution

A causal filter needs the last raw samples. A linear attention layer needs
its accumulated matrix. A hybrid step can consume both while preserving
two independently typed versions. Bind them to one `StateSlots` handle
when both must describe the same prefix.

```text
  history ── StateRead ─┐                  ┌─ StateReplace ─► suffix
  raw chunk ───────────► CausalConvWithState
                              │ filtered values
                              ▼
  Q, K, gates ─────────► LinearAttention ──── StateReplace ─► updated
  matrix ─── StateRead ─┘     │
                              └─ readout, optional trajectory

  publish(suffix, updated) together after the caller accepts the step
```

|Graph input and output helpers|Bundle schema|Single field|
|---|---|---|
|`conv_history_input`, `conv_history_output`|`pkg.nxrt.causal_conv.bct.v1`|`history` [B,C,H] in chronological order|
|`recurrent_state_input`, `recurrent_state_output`|`pkg.nxrt.linear_attention.bhkv.v1`|`matrix` [B,Hv,Dk,Dv]|

Use the same batch symbol for both fields and the ordinary inputs.
Supply initial tensors explicitly. Share the owner only across components
that interpret the data alike. A matching shape cannot prove that two
filters consume the same signal or two recurrences use the same weights.

For a kernel of width K, H = dilation × (K − 1). After L samples,
keep positions [L,L+H) of the old history followed by the raw chunk.
Neither bias nor activation affects those samples. K=1 gives a
zero-width field. L=0 retains both histories.

The ONNX 29 node selects linear, gated, delta or gated-delta updates.
The recurrence uses FP32 internally. Output and checkpoint dtypes may
differ. Request the optional trajectory only when a consumer needs it.
A zero cut keeps the input. Cut k > 0 selects matrix k−1 in the
trajectory and the raw suffix at k. Without that evidence, replay from
a retained checkpoint or decline the cut. A terminal matrix alone
cannot identify the state at an earlier step.

```rust,ignore
let history = g.conv_history_input("samples", filter_spec)?;
let matrix = g.recurrent_state_input("carry", matrix_spec)?;
let mut op = g.ops();
let (filtered, suffix) = op.causal_conv(&x, &history, &taps, bias, activation)?;
let value = op.transpose(&filtered, &[0, 2, 1])?;
let step = op.linear_attention(
    LinearAttentionInputs { query, key, value: &value, update }, &matrix, options,
)?;
g.output("readout", &step.output)?;
g.conv_history_output("suffix", &suffix)?;
g.recurrent_state_output("updated", &step.next)?;
let graph = g.finish()?;
```

The [Native CPU fixture](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/sequence.rs)
checks all four updates across a session handoff, cancellation, fork
and restore. The [recovery example](../../crates/nxrt-mobius/examples/state_recovery.rs)
projects the typed ports for a standard ONNX selector with per-lane cuts.
The [waveform encoder](../../crates/nxrt-mobius/src/models/patch_audio_encoder.rs)
uses one history per streaming filter. When a component explicitly
requires named tensor feedback, use the `tensor_conv_history_*` and
`tensor_recurrent_state_*` helpers with `StateNames` and finish the
component with its feedback bindings. Both interfaces use the same
operator math. Crossing their output APIs is an error.

## Forward recurrent state

RNN and GRU return one `h` field. LSTM returns `h` and `c` on a single
edge. Use one `BundleOwner` per sharing domain. The schema includes the
ONNX cell name and layout, for example `pkg.nxrt.LSTM.time_major.v1`.
Equal shapes at batch 1 cannot make different layouts compatible.

```text
                 ┌── prior ── StateRead ── H, C ───────┐
                 │                                      ▼
X, lengths, W, R ┼──────────────────────────────► forward LSTM ─► Y
                 │                                      │
                 │                     retain old H, C for inactive lanes
                 │                                      │
                 └──────────────────────────────► StateReplace ─► next
```

With time-major X [T,B,I], state fields have shape [1,B,H]. With
batch-major X [B,T,I], fields have shape [B,1,H]. Use one batch symbol B
across X, lengths and both fields. Sequence length T can change between
calls. A lane with zero active frames keeps its previous values. A
reverse or bidirectional chunk requires future input and is rejected.
For a batch reorder, apply the same permutation to both fields, lengths
and inputs. Initialize every field for a reset lane. The caller supplies
that mapping. A batch size alone cannot identify a stream.

```rust,ignore
let prior = g.hidden_state_input("prior", spec)?;
let step = g.ops().recurrent(inputs, &prior, options)?;
if let Some(y) = step.sequence { g.output("y", &y)?; }
g.hidden_state_output("next", &step.next)?;
let graph = g.finish()?;
```

The [CPU test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/hidden.rs)
saves and reloads all three cells, checks cancellation and resumes from
a second session. The [ONNX export](../../crates/nxrt-mobius/examples/state_stream.rs)
uses the source-to-tensor port map for the same state transitions.

## Stream checkpoints

The single-stream profile consumes a 1D FP32 chunk. A streaming window
starts at sample zero. The four feedback values are
overlap storage, cursor (number of samples received), next frame origin and
the end flag. With width W and hop H ≤ W, a live checkpoint has an origin
on the hop grid and retains exactly cursor − origin samples in [0,W).
After the first frame, at least W − H must remain. Otherwise the previous
frame would have ended beyond the cursor. For example, with W=4 and H=2,
a cursor and origin both equal to two would silently skip the first frame.

`window_push` reports a rejected checkpoint through `accepted=false`, returns
all four original inputs unchanged and emits no frames. A zero-length chunk
can flush with the end flag. Drop emits only complete windows. ZeroPad emits
at most one additional partial frame. After flushing, origin equals cursor,
including off-grid counts. Empty repeated flushes succeed with no output.
A new stream starts with a fresh checkpoint.

Use `g.window_state_input("state", spec)`, call `window_push` and expose
`g.window_state_output("next", &step.next)`. Give the checkpoint one
`BundleOwner`. Use separate state values for independent streams.
The schema `pkg.nxrt.window.v1.w4.h2` identifies width 4 and hop 2.
Changing the hop changes the valid cursor phases. With matching width
and hop, both tail policies can resume the same live prefix. After EOS
neither policy can emit another tail.

|Ordered field|Type|Fresh value|
|---|---|---|
|`overlap`|Float32[W−1]|Zeros, including an empty vector for W=1|
|`cursor`|Int64 scalar|0|
|`origin`|Int64 scalar|0|
|`ended`|Bool scalar|false|

For a slot writer, stage the invocation and read the ordinary scalar
output named by the application. Dropping the candidate aborts the
write without spending an epoch. Only return frames after publication.
Cancellation can still win between inspection and publication.

```rust,ignore
let pending = step.stage(head.reserve(&head.version()?)?, &feeds)?;
if pending.inspect()?["accepted"].as_tensor().ok_or("expected a tensor flag")?.try_as_host_bytes()? == [1] {
    let committed = pending.publish()?;
    consume(committed.outputs["frames"].as_tensor().ok_or("expected tensor frames")?)?;
}
```

Treat a discontinuity as an application decision. To keep the old
recording, fork the committed pin before resetting the live stream.
Cancel any staged write and check that cancellation won. Reserve the
expected version and publish a fresh checkpoint for the live stream.
If publication already won, reconcile the new committed position before
retrying. A reset advances the slot version even though the sample cursor
returns to zero. Both streams can reuse one bound session.

The [Native CPU suite](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/framing.rs)
resumes a partially framed stream in a new session, rejects a different
hop, cancels and retries a flush, and checks sample-by-sample output.
It also interleaves the fork and reset stream across uneven chunks,
checking each frame against the corresponding full recording. With
width 7 and hop 3, the four fields occupy 41 payload bytes per
checkpoint regardless of stream length.
The [portable stream example](../../crates/nxrt-mobius/examples/state_stream.rs)
exports both tail policies and forward RNN, GRU and LSTM graphs. The
[cross-runtime checks](../validation/state-kv/onnx-feedback.md#stream-checkpoints-across-calls)
cover lane permutation, per-lane reset and rejected window checkpoints.

## Stochastic workloads

A diffusion denoiser can stage a new latent and a new RNG version together.
Publish both after an accepted step. On rejection, keep both inputs. The
next session can replay them without sharing any generator object.

Use `rng_input` for an independent stream. Each draw reads one
`opaque(pkg.nxrt.state, TensorBundle)` and returns a new version through
`StateReplace`. The schema is `pkg.nxrt.philox4x32-10.v1` with one
`stream` field of type UINT32[6]. Its name pins the profile even if some
other generator uses the same storage. The schema identifies the data
contract. The ordinary opset 29 graph defines the arithmetic. A provider
must prove equivalence before replacing the computation.

Bind the caller's `PhiloxSeed::root` or a child from `PhiloxSeed::split`
with `initial_fields` using `RngState::FIELD`. The caller supplies six
UINT32 words in low/high pairs for the block counter, stream label and seed.
The root has counter and label zero. Splitting by unique nonzero logical
labels starts independent counters and leaves the parent unchanged. Reusing
a label with the same seed replays that stream. Counter arithmetic wraps
at 2^64 blocks, so retire a stream before reusing an exhausted counter.

A diffusion graph can request a tensor with the latent's runtime shape.
A fixed shape uses `rng_draw(&stream, &[1, 4, 64, 64], RngDistribution::Normal)`.

```rust,ignore
let stream = g.rng_input("state")?;
let (noise, next) = g.ops().rng_draw_like(&stream, &latent, RngDistribution::Normal)?;
g.output("noise", &noise)?;
g.rng_output("next", &next)?;
```

Two draws from the same input can return separate successors. Chain the
second draw from the first successor to advance sequentially. Only the
caller decides which result to commit. The [CPU replay test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/bundle.rs)
checks a session handoff, an empty draw and a retry from the original
state. For a standard ONNX loop body or a field within a larger bundle,
use `philox_draw` or `philox_draw_like` on the six words directly. Both
paths share the same implementation. To export a complete native graph,
use `NativeStateGraph::lower` and resolve its `bundle_ports` by source ID.

|RngDistribution|Four output lanes per block|
|---|---|
|`Raw`|Raw UINT32 in [Random123 order](https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors)|
|`Uniform`|Top 24 bits divided by 2^24, exact FP32 in [0,1)|
|`Normal`|Map the top 23 bits to open bin midpoints. Apply Box-Muller to pairs (0,1) and (2,3), cosine then sine per pair.|

Each draw consumes ceil(element count / 4) blocks. A scalar consumes one,
an empty dimension consumes zero. Only shape matters for `rng_draw_like`.
Generate whole blocks, transform complete pairs, then trim to the row-major
element count. Even an unused sample advances a live successor. A single
draw uses one stream across all dimensions. Split by logical sample before
batching if independent requests need independent streams.

A Range supplies block offsets to one vectorized sequence of ten rounds.
The [Native tests](../../crates/nxrt-mobius/src/state/tests/conformance/rng_tensor.rs)
check that changing the spatial extent from 2×2 to 64×64 keeps the same
graph node count. Temporary tensor sizes still grow with the draw.
Normal samples use FP32 transcendental operations with provider-dependent
rounding. The [draw boundary example](../validation/state-kv/onnx-rng.md)
shows why an optimizer must preserve both the samples and stream position.

### Select a state transition with If

An optional stochastic step should consume a draw only when it runs.
Read the checkpoint once and give each arm only the tensors it needs.
Return the next latent and stream together. A skipped step can publish a
new version with unchanged fields. A cancelled or failed step publishes
nothing, so a retry sees the original stream.

```text
                  StateRead(checkpoint)
                      latent, stream
                         │      │
enabled ──► If ── true ──┤      └─ false
               gather + draw       pass through
                      └──────┬──────┘
                      latent′, stream′
                             │
                StateReplace(checkpoint, …)
                             │
                     outer commit only
```

```rust,ignore
let fields = checkpoint.read(&mut op)?;
let step = op.tensor_if(
    &enabled,
    (advance, &[&fields[0], &fields[1], &order]),
    (skip, &[&fields[0], &fields[1]]),
)?;
let next = checkpoint.replace(&mut op, &[("latent", &step[0]), ("stream", &step[1])])?;
```

Pass a scalar BOOL and two Mobius builders. Bind each builder's tensor inputs
in declaration order. A repeated symbol in one arm must bind to the same
outer dimension throughout. Mobius converts inputs to ONNX lexical
captures and counts both arms against construction limits. Both arms
must return the same nonempty list of fixed tensor shapes and dtypes.
Only the selected arm runs. Admission checks both arms for hidden state,
even when the caller always selects the other one. Keep opaque operations
outside the branches. Tensor branches, closed loops and sequence scans
can nest within one another.

The [Native CPU test](../../crates/nxrt-mobius/src/state/tests/conformance/native_if.rs)
round-trips the graph through ONNX. An invalid index is harmless when
skipping and fails when advancing. After cancellation, a fresh session
reproduces the first draw from the same checkpoint as a sibling fork.

### Compose tensor scopes under one publication

A stochastic solver might refine only certain steps. Moving the choice
outside the graph would require a return to the caller at every step.
Keep the decision near its inputs and pass only tensors across it.

```text
StateRead ─► Loop (latent, stream, order) ─► StateReplace ─► one candidate
               │                      ▲
               └─► If (refine) ───────┤
                    true   gather, draw, update
                    false  keep both fields
```

A branch can capture a tensor used only in a deeper arm. Look up its
definition through enclosing branches, stopping at the nearest Loop or Scan.
A tensor from outside that scope must first enter through a positional input.
Symbol IDs are local to each graph. Mobius gives definitions and all
their lexical uses the same new name when attaching a subtree. The
parent pays for every descendant node and inline constant, including
unselected arms. Native admission limits nesting to 16 levels before
recursive validation. Loader limits apply independently.

The [conditional loop](../../crates/nxrt-mobius/src/state/tests/conformance/native_if.rs)
runs three iterations on Native CPU. Only the middle step advances
the Philox counter. Its trace contains the initial latent followed by
two copies of the updated latent. An error in that middle step leaves
the original checkpoint intact. Cancelling after staging also discards
the entire candidate. Retrying on a fresh session reproduces the trace.
An implicit generator in either arm prevents replayable execution even
if that arm would be skipped.

### Scan a sequence under one checkpoint

Use standard ONNX `Scan` when the inputs determine the number of steps.
A stream may deliver different chunk lengths to different sessions. Only
the final carried tensors need to survive the call. Request a stacked
output when a reader also needs every intermediate result.

```text
checkpoint ─► StateRead ─► h₀ ──► step ──► step ──► h₂ ─► StateReplace
                                  ▲  │      ▲  │
frames [D,T]       forward        x₀ │      x₁ │
order  [T,D]       reverse        p₁ │      p₀ │
                                     ▼         ▼
stacked output [T,D]                 y₀        y₁
```

```rust,ignore
use nxrt_mobius::builder::ScanAxis::{Forward, Reverse};
let fields = checkpoint.read(&mut op)?;
let step = op.tensor_scan(
    &[&fields[0]],
    &[(&frames, Forward(-1)), (&order, Reverse(0))],
    &[Forward(0)],
    body,
)?;
let updated = checkpoint.replace(&mut op, &[("hidden", &step.carried[0])])?;
root.bundle_output("updated", &updated)?;
root.output("rows", &step.scans[0])?;
```

The body takes the current carries followed by one slice per input.
Return the next carries followed by one row per requested output.
An empty output-axis list requests final carries only. With no carries,
the body maps each slice independently. Each axis addresses the full
tensor. Output reversal changes row order only. Input reversal applies
within the supplied chunk, so callers splitting a reversed stream must
supply its chunks in execution order.

The native profile requires the same declared iteration extent on every
sequence. It can be symbolic. Per-step tensors have fixed shapes and each
carry preserves dtype and shape. At zero steps the initial carries pass
through unchanged and the stacked tensors have a zero iteration extent.
A single-trip specialization requires exactly one step at dispatch.

The [Native CPU test](../../crates/nxrt-mobius/src/state/tests/conformance/native_scan.rs)
round-trips through ONNX and compares a three-step call with chunks of
lengths one, zero and two across sessions. A failing final gather and
cancellation after staging both leave the initial state available for
retry. No intermediate step acquires publication rights.

### Cancel and replay a graph loop

Keep the publication boundary in the outer graph. A body receives all its
working state by position. This lets the provider run several steps without
a host round trip or a new slot version per iteration.

```text
checkpoint ── StateRead ──► latent, stream ──┐
                                             ▼
trip limit, start ─────────► Loop (step, running, latent, stream)
                              │             │               │
                              │      next latent, stream    └─► scan rows
                              │             │
                              └─ repeat ◄───┤
                                            ▼
checkpoint ────────────────────────── StateReplace ──► candidate
```

```rust
let fields = checkpoint.read(&mut op)?;
let step = op.tensor_loop(&trips, &start, &[&fields[0], &fields[1]], body)?;
let updated = checkpoint.replace(
    &mut op,
    &[("latent", &step.carried[0]), ("stream", &step.carried[1])],
)?;
root.bundle_output("updated", &updated)?;
root.output("draws", &step.scans[0])?;
```

Pass an INT64 scalar trip limit and a BOOL scalar entry condition.
The body takes the INT64 iteration, BOOL condition and at least one tensor.
Return a BOOL continue flag, updated tensors of the same fixed shapes and
dtypes, then optional fixed-shape rows. All stacked scans share one symbolic
leading dimension for the number of iterations actually executed.
Mobius accepts inline constants and accounts for body nodes and bytes in
the parent limits. Keep parameters and model metadata outside the body.
A loop body can contain tensor control flow. It cannot read through the
loop boundary by name or operate on opaque values.

An ONNX `Loop` can carry the latent and the six stream words together.
The [denoising fixture](../../crates/nxrt-mobius/src/state/tests/conformance/denoising.rs)
exposes the raw draws as a scan output so a test can observe the whole
sequence. The initial condition and the body determine the draw count.

```text
reserve (latent₀, counter 0)     trip limit 7
          │
          ▼
      draw block 0 ──► (latent₁, counter 1)   continue
      draw block 1 ──► (latent₂, counter 2)   stop
                              │
                 ┌────────────┴────────────┐
              publish                    cancel
                 │                         │
         next draw is 2           retry starts at 0
```

The [transaction test](../../crates/nxrt-mobius/src/state/tests/conformance/rng_loop.rs)
cancels after the last draw and before publication, drops the executor and
retries on a fresh sibling. Two one-step calls on an independent fork give
the same state and scan rows. A zero trip limit or false entry condition
leaves both inputs unchanged. Only a complete invocation can publish here.
Use separate calls for cancellation points between steps. The
[native replay tests](../../crates/nxrt-mobius/src/state/tests/conformance/native_loop.rs)
also restore a solver's previous derivative, position, latent and stream
across sessions. Enabling two scans on resume preserves the result.
Deterministic steps advance the schedule without consuming a random block.

A seeded `RandomUniformLike` inside a body still owns a hidden cursor.
Ordinary execution can preserve it across calls. Native invocation and tensor feedback reject
the [implicit stream](../../crates/nxrt-session/tests/nested_execution_state.rs)
at binding, even before the first iteration. The diagnostic identifies the
subgraph path and codec. Use explicit loop-carried inputs for exact retry.

### Test a portable draw in a second implementation

The [RNG example](../../crates/nxrt-mobius/examples/state_rng.rs) deliberately
produces three views of the **same** block for comparison. They are correlated.
It reloads the serialized graph on Native CPU and checks two successive
raw blocks. The [Python check](../../scripts/verify_state_rng.py) uses stock
ONNX with strict shape inference and tests three known blocks including
wraparound. Raw words, successor and uniform samples must agree exactly.
Normal samples use absolute and relative tolerance 2e-6 against a double
precision Box-Muller reference. These tests use public constants as inputs.

## Reproduce the checks

```sh
NXRT_ORT_LIB=/nonexistent/nxrt-no-ort cargo test --locked -p nxrt-mobius --lib state::tests
cargo run --locked -p nxrt-mobius --example state_kv -- target/state-kv
uv run --no-project --with onnx==1.24.0 python scripts/verify_state_kv.py target/state-kv --vectors target/state-kv/backend
cargo run --locked -p nxrt-mobius --example state_rng -- target/state-kv/rng.onnx target/state-kv/rng_loop.onnx target/state-kv/rng_tensor.onnx
uv run --no-project --with onnx==1.24.0 python scripts/verify_state_rng.py target/state-kv/rng.onnx target/state-kv/rng_loop.onnx target/state-kv/rng_tensor.onnx --vectors target/state-kv/backend
```

The Rust suite checks branches, invalid inputs and retries on Native CPU.
Python checks the native opaque signature and adds a control graph using standard Attention's past and
present ports directly. ONNX checks the three indexed graphs, both append
projections and the direct control. ReferenceEvaluator runs five steps per graph
against an independent FP64 NumPy reference. Each indexed step checks both
explicit holes and a causal two-key reader with scale, softcap and shared
key bias. The [paired readers](../validation/state-kv/onnx-feedback.md#two-readers-of-one-successor)
check that a local read can hide rows without shortening a sibling read
or the next call's history. The optional vectors include 30 KV datasets across six
models plus three Philox cases covering three known blocks,
five loop invocations and six symbolic tensor draws. Native schema validation,
direct page execution and tensor lowering have separate Rust tests in
[the engine suite](../../crates/nxrt-engine/tests/state_kv_pages.rs).
K and V must match exactly. Context uses absolute and relative tolerance 2e-5.
The [CPU and Metal probe](../validation/state-kv/README.md) records placement,
latency, memory and transfer counters. Invocations without value guards may reuse
the most recent successful shape, dtype and port-order check. No tensor bytes
are retained. Explicit mask values and indexed write offsets are always checked again.

## Selecting a state program

A kernel that can compute Attention on tensors may have no way to read
an existing page store. A provider opts into an exact, typed contract
through the [Rust region API](../../crates/nxrt-ep-api/src/state_region.rs).
A profile defines all source nodes, allowed accesses, guards, ordered outputs
and completion checks. The [session selector](../../crates/nxrt-session/src/state/region.rs)
takes providers in caller order. A compiler can decline or accept the
entire region. The first compiler to accept receives the same immutable
proof during compilation. There is no private graph rewrite, partial
claim, implicit transfer or cross-EP split in this path.

```text
source graph ── IR proof ── probe providers (no store access)
                               │
                 all decline ──┤── accept whole region
                      │                  │
            guarded tensors          compile once
                                         │
              private candidate ── checked dispatch
                                         │
                               validate completion
                                  /            \
                           discard             caller decides
```

A missing compiler is a normal decline. Keep the original graph until
selection is resolved. On a miss the caller may build the guarded tensor
session. An accepted compilation failure or a failed dispatch ends that
attempt. Never retry on another provider after a possible append.
A binding must refer to the exact selected proof. Local node IDs can
repeat across programs. A synchronous kernel must finish all accesses
before returning on success or failure. Asynchronous devices require
a separate completion contract. Legacy plugin ABI support remains unchanged.

## Opt-in convolution over a ring

Consider a microphone delivering uneven chunks. A filter needs the last
`H = (K - 1) * dilation` raw samples per channel. The history can wrap in
the middle of the filter's receptive field. Reordering the entire input
history before each short call would move the same samples repeatedly.

```text
physical ring   [c d a b]   oldest = 2       proposed [e f g]
                      │                               │
logical input        [a b] [c d] ───────────────── [e f g]
                            │                         │
                     read two spans           compute three outputs
                            └───────────┬─────────────┘
                              accept two samples
                         history [c d e f] + carry at f
                                      │
                           publish once or discard
```

Use the standard opset 29 `CausalConvWithState` graph. The
[proof](../../crates/nxrt-ir/src/state/conv.rs) requires one node with
explicit past and present ports, FP32 inputs in schema order, fixed B, C
and K, and fixed or symbolic length L. Weights and optional bias are
inputs. For immutable parameters see the chain profile below. The standalone
CPU compiler supports dilation and optional SiLU.

```rust
// Probe and select once. A miss at either step permits ordinary execution.
let Some(region) = ConvRegion::probe(&graph, [past, present]) else {
    return run_tensor_graph();
};
let Some(program) = StateProgram::select(region, &providers)?.program else {
    return run_tensor_graph();
};

// Each call borrows the pinned ring and this chunk's inputs.
let call = ConvDispatch::bind(program.region(), chunk, &base.samples, base.oldest)?;
let y = program.dispatch(call)?;
let accepted = decide(&y)?;
let rows = call.history_after(accepted)?;
```

The [binding](../../crates/nxrt-ep-api/src/state_region/conv.rs) exposes
each history row as two chronological spans. All rows share an offset.
The kernel returns only the signal output. The caller can read the exact
raw successor as up to three borrowed spans per row, even when L exceeds
H. For a public present tensor, concatenate these spans at the full cut
in batch and channel order. For partial acceptance, keep only the first
accepted samples **of each output row**, construct an owned history and
stage all coupled state at the same cut. Publish via the original ticket.
Never overwrite a pinned ring. A cancelled ticket leaves it unchanged.

The [tests](../../crates/nxrt-session/src/state/region/conv.rs) compare
split chunks with uninterrupted Native tensor execution, check each
possible cut against raw input slices and retry a cancelled two-of-three
decision with a separate program and a caller-owned recurrent filter.
This profile is synchronous and does not change the wire format.

### Selecting a GPU filter

A GPU can compute a causal signal without deciding which samples to keep.
The caller already has every raw sample needed for any prefix. Returning
another full history from the device would fix a cut too early.

```text
frozen history + proposed samples ──┬── Drift shader ── signal
                                   │                     │
                                   └── raw prefix ← caller chooses cut
                                            │
                                     publish or discard
```

The [Drift compiler](../../crates/nxrt-ep-drift/src/operators/causal_conv/state.rs)
accepts the same FP32 region when a shader is available, length is fixed
and positive, and all port extents fit GPU indexing. A symbolic length,
empty chunk or oversized region declines before compilation. Keep a CPU
offer or the ordinary tensor graph for misses. A native compile or run
error ends the attempt.

```rust
// The embedding application supplies a trusted ML Drift v5 library.
// SAFETY: it guarantees the native ABI and synchronous buffer lifetimes.
let gpu = unsafe { nxrt_ep_drift::open_provider(&library, "metal") }?;
let placement = StateProgram::select(region, &[gpu.as_ref(), &cpu])?;
```

This is an opt-in Rust entry point. Dynamic plugins keep their existing
tensor ABI. The requested backend name must match the loaded library.
`ml_drift` reports Host ports even when Metal computes the signal.
A standalone filter uses one synchronous host call. Chronological history is
borrowed directly at that boundary. A wrapped ring needs one reusable
FP32 staging buffer of B × C × H samples. Backend transfers and internal
storage are separate. The compiled program retains its library and can
outlive the provider. It never receives the write ticket.

The [hardware tests](../../crates/nxrt-ep-drift/src/operators/causal_conv/state/tests.rs)
compare Metal with ordinary Native CPU tensors, including empty histories,
wrapped rows, bias and SiLU. The chain test starts on CPU, cancels a
completed GPU candidate, verifies five cuts against one-sample CPU steps,
then resumes on CPU after releasing the GPU program. To reproduce, set
`NXRT_ML_DRIFT_BACKEND_LIBRARY` to a trusted Metal backend and run
`cargo test --locked -p nxrt-ep-drift --no-default-features --lib causal_conv::state::tests -- --include-ignored --skip probe:: --test-threads=1`.

### One signal through several filters

The [Mobius audio graph](../../crates/nxrt-mobius/src/state/tests/conformance/stream.rs)
applies the same three taps twice. The second filter consumes the first
filter's output and uses twice the dilation. They can share one immutable
initializer. They need independent histories, even at the same chunk cut.

```text
                    shared taps
                  ↙             ↘
microphone → filter A ─────────→ filter B → signal
     │          H=2      │          H=4
     └─ raw history      └─ filtered history
               └──────────────┘
              one accepted prefix
```

`ConvChainPlan::probe` requires a closed standard ONNX 29 signal path.
Supply the exact past/present IDs for each filter in order. Signal is the
first input and output. The other ports carry histories. Taps and optional
biases must be dense, non-overridable initializers. Extra readers or
operators keep the ordinary tensor path available.

```rust
let Some(plan) = ConvChainPlan::probe(&graph, &pairs) else {
    return run_tensor_graph();
};
let selected = ConvChain::select(plan, &providers, &store, &group, weight_limit)?;
let Some(chain) = selected.program else { return run_tensor_graph() };
let head = StateHandle::new(chain.initial(histories)?);

let ticket = head.reserve(&head.version()?)?;
let step = chain.stage(ticket.base().get(), &samples, accepted, staging_limit)?;
let committed = ticket.publish_pinned(step.state)?;
consume(step.signal, committed);
```

Try each provider in caller order. If it has a `conv_chain_compiler`,
offer the entire proven sequence first. On a miss, probe all its individual
filters before compiling any. Only when both paths decline does selection
move to the next provider. A compile, execution or completion error ends the
attempt. This preserves CPU-first placement even when a later GPU can fuse.
Inspect `selected.declines` by profile, `chain.provider()`, `chain.device()`,
`chain.is_fused()` and `chain.regions()` to see what was chosen.

```text
                       one cut per invocation
                                 │
Host input ─────┌────────────────┼────────────────┐
                │     filter A ───────→ filter B  │── final signal
Host histories →│        │       │         │      │
                └────────┼───────┴─────────┼──────┘
                         ▼                 ▼
                     raw at cut    filtered at cut
                         └──── one candidate ────┘
```

The [chain profile](../../crates/nxrt-ep-api/src/state_region/chain.rs)
binds one input signal plus the taps, optional bias and past history of
each stage. It checks each port against the proven dimensions. Completion
returns the full final signal and all chronological histories at the
chosen cut. For each row and stage use the last H values of
`past ++ stage_input[..accepted]`. Zero accepted leaves the row intact.
Check the signal extent, history count and each width before exposing the
candidate. A provider never publishes.

[Drift](../../crates/nxrt-ep-drift/src/operators/causal_conv/state/chain.rs)
compiles two or more supported filters into one synchronous executable.
A shader reads the cut from one shared integer port, so changing that
value never requires another compilation. It writes the new history
while computing its signal. Empty histories retain their logical positions
and use no native ports. When every history is empty the cut port also
disappears. Setting `NXRT_DRIFT_COMPILE_PARTITION=0` selects the separate
filter control. The whole-chain path keeps intermediate signals inside
the backend. Final results and histories still cross Host ports. See
the [matched transfer and timing measurements](../validation/state-kv/README.md#whole-chain-comparison).

The [session](../../crates/nxrt-session/src/state/conv_chain.rs) resolves
each distinct initializer port once against the supplied store. The weight
limit covers these FP32 payloads even on cache hits. Within a shared weight
group each provider, device and profile can reuse its own decoded arrays by
content, shape and dtype. Releasing the last program releases those arrays.
Pinned histories can resume on a new chunk width in the same group with
matching batch, ordered parameters, dilation and activation.

Choose the accepted length before staging. Each filter runs the full chunk.
Causality lets the caller keep exactly the requested prefix of each output
row and advance **every** raw history to that cut. Staging covers one new
history per filter and one full signal for the whole-chain path.
Separate stages may need two simultaneous signal payloads.
Input, committed history, provider workspace and allocation overhead are
separate. This adapter materializes chronological histories for handoff.
For direct ring access or a decision after computation, use the single
filter interface above.

The [chain tests](../../crates/nxrt-mobius/src/state/tests/conformance/stream/chain.rs)
compare the two histories and signal to a sample-by-sample reference across
cancellation, a fork, partial acceptance, source drop and reload. The
[mapped initializer test](../../crates/nxrt-session/src/state/region/conv.rs)
also covers an unaligned file range and failure after loading the taps.

## Opt-in CPU page execution

Use `KvRowRegion::native` for a typed graph and `KvRowRegion::probe` with
`KvBinding` for tensor inputs. Both borrow the graph. A malformed native
graph is an error. A declined region leaves tensor execution available. The
probe grants no access to a cache. It accepts a closed set of reads of one
incoming history or a direct append with optional reads of its successor.
For an append, all context outputs precede the opaque successor or the
projected K,V pair. No extra computation may be skipped.

Check `region.appends()` during probing. The standalone page step, batch,
layer and replica writers require an append. Use `InvocationSession` for
[borrowed histories](#borrowing-paged-histories). The store handles
`RowRead` with an immutable reader and `RowAppend` with a private writer.
The kernel calls `KvRowDispatch::acquire()` exactly once. A write-only
region has zero readers and zero query heads. It stages the supplied K,V
pair and returns no contexts. Providers requiring attention must decline
this profile. A wrong access mode, omitted acquisition, extra output or
second attempt fails the invocation.

Bind one named FP32 row per distinct Q,K,V graph value. The same value
can supply several roles when its full axes satisfy each role. Masks and
past state keep separate bindings. The [standard Attention tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/paired.rs)
compare each alias combination with dense execution. The [write-only chunk test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/chunk.rs)
checks zero history reads and exports on the direct path.

```text
committed parent ── fork ── append one row ── read Q1, Q2, ...
      │                          │
      │                      staged child
      │                       /        \
      │                drop or fail    commit
      │                    │              │
      └─ still readable    release fork   return new sequence ID
```

```rust
let region = KvRowRegion::native(&graph, binding)
    .map_err(anyhow::Error::msg)?.expect("closed KV step");
let selection = StateProgram::select(region, &[&provider])?;
// Inspect selection.declines before choosing a tensor fallback on a miss.
if let Some(program) = selection.program.filter(|p| p.region().appends()) {
    let step = PagedKvStep::new(program);
    let staged = step.stage(&mut cache, parent, KvRowInputs::unmasked(&feeds))?;
    consume(staged.contexts())?;
    let successor = staged.commit();
    // Keep parent alive until its readers finish.
}
```

The standalone CPU provider reads through an invocation-scoped row view.
Only the bound append pair can be staged, once. An incomplete output list
or a second append fails completion validation. `bytes_read()` counts the
logical size of every borrowed key and value row, including repeated
reads. It excludes COW, storage traffic and explicit export.

At dispatch the caller supplies a compatible sequence, FP32 page store and
named contiguous rows. `KvRowRegion::bind` accepts a single row per operand.
Use `bind_rows` for independent lengths in one batch lane.
Probe `region.reader_options()` in context output order. Each item
specifies `query_heads`, visibility, scale, softcap, an optional
`KvScoreKind` and a `log_normalizer` requirement. At execution read
`reader.query_heads` and `reader.count` from each `KvQueryRow`.
Map query head `h` to KV head `h / (reader.query_heads / rows.kv_heads())`.
An append without readers has an empty iterator.
Each provider context [1,Hq,U,Dv] is
immediately followed by its requested normalizer [1,Hq,U,1].
`BoundKvRows::output_shapes()` defines the order for completion validation.
Standalone graphs must expose the reduction directly after its context.
Both standalone and partitioned graphs must prove a sole masked-score
consumer reducing the key axis with dimensions retained.

The [direct paged API](../../crates/nxrt-engine/tests/state_kv_pages/batch.rs)
keeps context indices stable. Call `log_normalizer(reader)` on a staged
or published step and `log_normalizer(token, reader)` on a pending chunk.
`PagedLayerStep::run` returns `PagedRowOutputs` with `.contexts` and the
same per-reader accessor. A requested reduction has one FP32 value per
query head, including negative infinity for an empty row. The CPU provider
uses the existing softmax pass. The compiled replica exposes the same
values through ordinary ONNX operations as described below.
Decline the region if any reader requires an unsupported combination.
`mask_inputs()` only counts distinct explicit inputs. Linear bias or
chunk membership can apply even when this count is zero.
The binding check runs before fork. A partial final page uses copy-on-write.
Additional readers consume that same successor without appending twice.
Only the explicit export via `materialize_sequence` gathers a full history.

The [page table](../../crates/nxrt-kv/src/page_table.rs) copies one physical
page on a split, even when only three rows in a 16-row page are live.
The source stays borrowed through synchronous completion. The destination
strategy depends on what would have to be restored on failure.

|Destination|Action before copy|Failure behavior|
|---|---|---|
|Free slot, both stores support atomic copy|Borrow both pages under the exclusive table loan|The copy leaves both payloads intact. The free list and generation change only on success.|
|Free slot, either store may fail after writing|Reserve and clone the idle page|Restore the slot and push its ID back in the original position.|
|New page, possible eviction|Reserve growth and protect any eviction victim|Drop the new page and restore the displaced store and its grant.|

The built-in Host store checks all component lengths, including scales,
before writing. A custom store must opt in to `supports_atomic_copy` on
the strength of its complete synchronous overwrite contract. Host views
and residency labels alone convey no such guarantee. Neither path clones
the free lists. The rollback guarantee covers the page copy. Later kernel
failure still discards the private branch through the state ticket.

For both an aligned append and a split, reserve new backing before
evicting a hot page. An ordinary allocation adds its grant to the pool
after migration succeeds. A split holds the grant until the copy commits.
Free pages retain their backing and grant for reuse until pool drop.
These are pool payload charges. They exclude allocator and provider scratch.

A store factory declares its maximum allocation including alignment
padding. Migration reserves that bound before creating each replacement.
The pool adopts the actual allocation, even if the transferred payload
is smaller. It releases the old grant after dropping the old store.
Grouped moves finish all copies before replacing any source. A later
refusal discards the entire group. Restoring an evicted page after a
failed split also restores its original charge. These grants stay on
the pool's accounting authority and tier.

To compare the plan with execution, attach one `Arc<KvTelemetry>` to the
cache's page table before transferring it to the store. Check applicability
for the selected path. Sample [`page_traffic()`](../../crates/nxrt-kv/src/telemetry/traffic.rs)
between operations. Each attachment starts a new interval. A cloned table
has no observer. Concurrent reads of individual counters can span events.

- `cow_bytes` and `migration_bytes` count bytes reported by successful store
  copies. Discarding a branch or aborting a later migration preserves these
  counts. A failed copy provides no byte count.
- `snapshot_bytes` sums the sizes of rollback clones. Adding this number to
  the copy counters would conflate allocation size and transfer volume.
- `peak_store_bytes` includes free slots, simultaneous migration candidates
  and rollback clones. It excludes allocator overhead, graph temporaries,
  replicas and device traffic. `store_bytes` returns to zero on pool drop.

The [fork test](../../crates/nxrt-engine/tests/state_kv_pages/batch.rs)
uses eight 320-byte pages. At 16 rows the first append copies zero KV
bytes. At 19 rows a single chunk copies 320 bytes even if it spans two
private pages. With a spare Host page, peak store occupancy stays at
2,560 bytes. Dropping the proposed update leaves the copy count intact.
The [fork comparison](../validation/state-kv/fork.md) uses different
head geometry and reports the same counters with two attention readers.

A mask belongs to a read. It never changes the stored history. For
example, after two cached rows the next append gives three positions.
Two readers can share the same query or mask port. Supply each named
port once, in any order.

```rust
let inputs = KvRowInputs {
    rows: &feeds,
    masks: &[
        ("recent", KvRowMask::padding(&[0, 1, 1])),
        ("prefix", KvRowMask::padding(&[1, 1, 0])),
    ],
};
let staged = step.stage(&mut cache, parent, inputs)?;
```

```text
past [A, B] + append C ─── candidate [A, B, C]
                               ├─ recent reads B, C
                               └─ prefix reads A, B
                          commit keeps A, B, C
```

Here each slice is a contiguous Bool [1,1,1,P+1] shared by all heads.
For per-head visibility use `KvRowMask::Boolean(shape, bytes)`. For FP32
bias use `KvRowMask::Additive(shape, values)`. The binder checks the
shape, dtype, length and canonical Boolean values before staging.
A fully hidden row yields zero.
The CPU scores and reduces only visible positions in logical order,
reusing score scratch across heads. Hidden positions contribute no
borrowed KV bytes. The store still requires a complete history because
a subsequent reader or export may need any position.

Queries and keys contract over width `Dk`, so the default scale is
`1 / sqrt(Dk)`. Values determine the output width `Dv`. For example, two
query heads with `Dk = 2` read four query elements. With `Dv = 3`, each
such reader must return six elements for one query position. A sibling
with four query heads must return twelve. A size mismatch discards the
private append. See the [shared history example](../state/STATEFUL_INFERENCE.md#share-one-history-across-query-head-counts).
K and V share the KV head count and token positions. Use
`LayerTensorConfig::with_widths(kv_heads, Dk, Dv)` for each exported pair.
Page admission and storage use both row strides and count any quantization
scales per component. The synchronous EP profile still requires FP32 pages.

The synchronous Rust borrow keeps the cache exclusive until commit or drop.
The caller owns both sequence lifetimes after commit and explicitly retires
the old version. The runtime cannot establish model affinity from an integer
sequence ID. Never transfer one to another cache. This opt-in adapter does
not perform graph-wide automatic placement, multi-resource publication or
asynchronous GPU handoff.

The Engine tests `mobius_assembly_package` and `state_kv_pages` exercise shared
external mappings, two readers, cancelled candidates, exhausted allocation
budgets, retained old versions and branches at lengths 0, 3, 4, 5 and 15
with four rows per page.

### Sharing a paged history between programs

The [versioned store](../../crates/nxrt-engine/src/native_decode/paged_state/versions.rs)
takes ownership of one empty FP32 cache and its existing allocation grant.
Use one store per compatible model and isolation scope. Bind each selected
program explicitly. Equal geometry does not authorize cross-store writes.
The low-level integer IDs stay inside the store.

```rust
let store = PagedKvStore::new(cache)?;
let a = store.bind(first_program);
let b = store.bind(second_program);
let head = store.start()?;
let prefix = a.stage(head.reserve(&head.version()?)?, KvRowInputs::unmasked(&first_rows))?.publish()?;
drop(a);
let branch = prefix.state.fork();
let pending = b.stage(head.reserve(prefix.state.version())?, KvRowInputs::unmasked(&next_rows))?;
let other = b.stage(branch.reserve(&branch.version()?)?, KvRowInputs::unmasked(&alternate_rows))?;
drop(other); // discard only the alternate candidate
let next = pending.publish()?;
let rows = next.state.get().rows(); // no tensor export
```

To resume an existing dense prefix, import one complete layer and lane.
Supply contiguous Host FP32 K and V in `[1, heads, length, width]` order.
The store copies the rows once and releases a partial import on failure.
The caller must establish model and prefix compatibility. A snapshot
restores values only. It carries no authority to publish into the old lineage.

```rust
let restored = StateHandle::new(store.import_history(history, &[key, value])?);
let prefix = restored.pin()?;
let branch = prefix.fork();
```

A pin or a full fork shares the same immutable sequence until a write.
Use `pin.get().fork_at(rows)` to start an independent shorter branch or
`PagedHistory::rewind(ticket, rows)` to publish a shorter prefix at a fresh
epoch. Both preserve the old snapshot and its original tail. Staging
forks the page table and copies only a shared partial tail on append. The
[pool](../../crates/nxrt-engine/src/native_decode/paged_state/versions/pool.rs)
admits concurrent readers or one writer. Even a prefix fork changes the
page table and requires exclusive access. Conflicting operations receive
`PagedStoreBusy`. Retry a failed stage with a fresh ticket. The store
holds no mutex across EP execution. If a sequence is dropped during a
loan, the last reader or writer reclaims it on return, including errors.

Before admitting a branch, [estimate its first staged chunk](../../crates/nxrt-engine/src/native_decode/paged_state/versions/cost.rs)
from the same pin, cut and nonzero step count. The query takes a short
store loan, walks layer geometry and allocates no pages.

```rust
let cost = pin.get().fork_cost(cut, steps.len().try_into()?)?;
cost.require_no_full_copy()?;
anyhow::ensure!(cost.private_bytes() <= budget, "reduce the staged chunk");
let branch = pin.get().fork_at(cut)?;
```

With 16 rows per page, a cut at 19 shares one complete page. Writing
copies the page containing the last three rows. Appending 13 rows fits
that private page. Appending 14 requires a second private page. A cut at
16 copies zero bytes. At 3 the copy includes the entire live prefix, so
the optional no-full-copy check rejects it. An empty prefix passes.

`private_bytes()` counts the full candidate's private KV payload including
the destination of `cow_bytes()`. Do not add them. Price each separately
published chunk again. For a hybrid pin, `kv_fork_cost(steps)` prices all
KV layers at the joint cut. Account separately for carry, checkpoints,
page tables, rollback buffers, tier transfers and replicas. The estimate
neither reserves pool capacity nor checks the graph's position limit.

Cancellation can release a reservation while a kernel is reading. The
ticket keeps the original version alive, and the candidate remains private
until execution returns. Retirements that arrive during a loan are drained
when the cache returns. The last pin may outlive every executor and still
export its exact K and V with `history.export()`. This materializes the full
sequence. The governor grant follows the pool until its final owner drops.

### Read a committed batch on a shared-memory device

A page number is local to an allocation. After release that number may
name completely different bytes. A shorter fork can also share a page
but expose fewer rows. `PagedReplica` caches a projection of committed
FP32 histories for synchronous tensor readers, with a fixed physical shape.

```text
     A = [prefix, tail A]     B = [prefix, tail B]
                   │            │
                source page authority
                         │ validate visible spans
                         ▼
    replica slots     0 = prefix    1 = tail A    2 = tail B
    table for A,B     [0,1] [0,2]   →   B,A     [0,2] [0,1]
                         │
                         ▼
      borrowed K/V slabs and INT32 tensors → synchronous reader
```

```rust
let layout = ReplicaLayout {
    blocks: 3, batch: 2, blocks_per_sequence: 2, queries: 2,
};
let bytes = store.replica_payload_bytes(layout)?;
let mut replica = store.shared_replica(layout, &host, &allocator, &scope)?;
assert_eq!(replica.payload_bytes(), bytes);
let view = replica.bind(&[
    a.get().replica_input(NonZeroUsize::MIN),
    b.get().replica_input(NonZeroUsize::MIN),
])?;
let [keys, values] = &view.layers[0];
consume(keys, values, view.block_table, view.slot_mapping, view.past_seqlens,
        view.cumulative_sequence_length)?;
```

Each layer has separate token-major tensors shaped
`[blocks, page_size, kv_heads, width]`. The query count selects the last
committed rows to read. Respect each sequence's length, including when
another member sees a longer span of the same block. The table contains
replica-local indices. Never write to the slots or interpret table padding
as a live block. The source page size must be a power of two of at least 16.

The price covers every FP32 key and value pool at its own width and the
four INT32 index tensors. It excludes workspace, allocator overhead and
later sibling tables. Querying the price reserves nothing. A shared
replica reserves the entire payload before its first plugin allocation.
Each tensor takes its share of that reservation. If construction fails,
the partial tensors and unused credit drop together. The caller can retry
with a smaller layout or explicitly select ordinary Host storage.

The [index row](../../crates/nxrt-kv/src/paged_index.rs) borrows a
page-aligned range under the store's read loan. The same checks guard
ordinary index tensor emission and direct replica binding. For a replica,
validate the largest requested extent of each distinct page, then write
local indices and padding directly into the stable table. A compiled
reader requests no write slots. The raw view also emits query slots,
past lengths and cumulative counts in batch order. No borrowed page
list escapes into graph execution.

The replica keeps planning storage for the largest admitted set of pages.
The next placement uses the old slot vector as scratch after a successful
refresh. A preflight rejection preserves the published map. A failed
transfer invalidates it. See the [shared history allocation test](../validation/state-kv/README.md#persistent-reader-bindings).

Host and shared tensors start fully zeroed. Each replica slot tracks a
page ID, allocation generation and visible row count. Writers detach
before changing a frozen page. With the same ID and a matching known
generation, keep the overlap and write only newly visible rows or clear
the newly hidden suffix. Use the longest visible prefix across readers
of that page. A different allocation needs a full rewrite of live rows
unless a [direct append](#independent-paged-chunks) proves inheritance.
An unknown previous generation prevents reuse. Clear any stale tail.
A lost residency map requires a full refresh including padding. Updating
the replica never publishes model state. The view borrows the replica
exclusively until its last use. The source may retire after binding because
the projection owns its backing. No raw buffer may escape for asynchronous
use. Choose `host_replica` explicitly for ordinary Host tensors. Shared
allocation requires a plugin certifying Host access and FP32 and INT32
support. See the [Metal control](../validation/state-kv/README.md#paged-replica-on-metal)
for the difference between binding writes and backend packing.

### Run the reader before publication

The [replica reader](../../crates/nxrt-engine/src/native_decode/paged_state/versions/replica/dispatch.rs)
uses a proven `KvRowRegion` to determine which version each query sees.
Both `compile_rows` and `compile_bound_rows` retain that decision.

An encoder can finish before any decoder runs. Each decoder can keep a
pin and query the same bank independently, including while another caller
holds a write reservation. For a graph with only attention reads, supply
one nonempty history and one set of query inputs per row.

```rust
let mut reader = replica.compile_rows(read_only_region, builder)?;
let (outputs, writes) = reader.read(&[
    (bank.get(), feeds_a),
    (bank.get(), feeds_b),
])?;
consume(&outputs.contexts[0], &outputs.contexts[1]);
if let Some(z) = outputs.log_normalizer(0, 0) {
    consume_log_denominators(z);
}
```

For a compiled read-only bank, `ReplicaLayout.batch` counts histories.
Set `queries / batch` to the widest query group per history. A symbolic
query axis takes that width. Each fixed reader keeps its own positive
width U. All lanes use the same widths in a compiled session. A different
session can specialize the symbolic axes again. Use the row partition of
`NativeStateGraph` for fixed multi-row programs. Queries and results
preserve `[head, U, component]` order within a lane. Contexts come back
in batch order, then graph reader order.

Each requested log normalizer in `PagedBatchOutputs` follows the same
lane and reader indices as its context. It keeps the head and query
axes and has one FP32 value per pair. A model can use these values to
combine independently normalized attention results. A reader without
a reduction has no corresponding output binding.

```text
frozen pages + table → Attention → context [B,H,U,Dv]  → caller
                          └─ masked scores [B,H,U,K]
                                   ↓ ReduceLogSumExp over K
                              log Z [B,H,U,1]         → caller
```

The score matrix stays inside the execution graph. A provider executing
these operations separately can still allocate the full intermediate.
The direct CPU row path and eligible Native CPU tensor and Drift streaming
kernels avoid that temporary. The [replica tests](../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/reductions.rs)
compare mixed outputs against direct execution, exercise packed, repeated
and serial schedules, and inject failure in the second reduction.

```text
                      one bank per batch lane
                              |
                  one page table and K/V pool
                       /                  \
             Q [B,H,1,D]                  Q [B,H,4,D]
                   |                             |
              Attention ◄── mask [B,1,1,L] ──► Attention
                   |                             |
           context [B,H,1,Dv]           context [B,H,4,Dv]
```

The diagram uses equal head counts for simplicity. For unequal counts
the replica builds a joint graph with separate Q and output shapes over
one table. Budget each reader at its own head count and width. Packing
or replaying a single reader program requires equal head counts.
A shared direct mask must broadcast across unequal head counts, so the
replica stages one mask head even for a symbolic head axis. Generated
score grids retain their own head and query constraints.

With two histories and these readers, set `queries` to eight. The two
readers use five actual rows per head per history. Stage one Boolean or
additive row per shared mask head when the same score edge broadcasts
to both widths. Even a symbolic mask axis must then resolve to one.
Check every consumer before uploading. A generated position or chunk
rule can depend on the query position, so its staged grid also depends
on U. Budget all contexts and requested reductions before allocating the bindings.

For native KVAttention the last query aligns to the last valid key in
that lane. Query `i` uses logical position `N - U + i`, where N defaults
to the bank length L. Repeated inputs can have independent valid lengths.

```text
L = 2, U = 4        query index   0   1   2   3
                    position     -2  -1   0   1
                    causal keys   ∅   ∅   0   0,1
                    right = 1     ∅   0  0,1 0,1
                    full keys    0,1 0,1 0,1 0,1
```

The first two causal contexts in this example are zero. Each lane needs
one page-table row and one valid length. Keep the original window and
causality on ONNX Attention for multi-row banks. Moving a window into a
key padding operand would turn one shared row into U different rows.

The reader acquires no ticket, creates no fork and returns no
successor. The caller's borrow covers synchronous execution. A resident
replica retains no pin. `writes` measures changes to replica backing only.

```text
pin A ─► Q[0, :, :U, :] ─┐
pin A ─► Q[1, :, :U, :] ─┼─► project distinct pages ─► readers ─► contexts
pin B ─► Q[2, :, :U, :] ─┘       once per batch
```

The [bank tests](../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/borrow.rs)
check a shared page across two versions, no repeat KV upload on a warm
read and fresh values after the source pool reuses its only page.
[Grouped reads](../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/groups.rs)
check mixed bank lengths, causal and unrestricted readers, compact padding
and per-query biases. At 32,768 keys and 18 queries, one Boolean padding
row costs 32,768 binding bytes. With a zero-left causal window the same
reader reserves at most three 16-key pages and uploads 48 padding bytes.
The first query can straddle a different page from the last. These are
input payloads. Provider-private score or KV temporaries depend on the EP.
Drift can index the physical pages directly for multiple queries per
lane when the graph supplies `nonpad_kv_seqlen`. Without lengths a
context-only multi-row read stays eligible for tiled attention. Drift packs each
Boolean row into 32-bit words for indexed reads. At 32,768 keys the
shader input for a full Boolean row is 4,096 bytes. For a repeated
column it is one word per row. With two heads and 18 independent
queries the repeated mask takes 36 binding bytes (144 for FP32),
independent of key count.

On a backend with 32-lane subgroups, Drift can stream indexed FP32
attention with key and value widths up to 128 each. For context alone
the threshold is 512 logical keys. When a reader also requests log Z,
shorter rows use the same shader with one subgroup. With live lengths
the final query aligns with the final valid key. A fixed bank without
lengths uses the ONNX top-left causal origin.

One workgroup owns a query and head. Multi-row reads use one subgroup
per workgroup. For a single query, up to eight subgroups share a row
as device thread and local storage limits permit. Each visits interleaved
32-key tiles. They rescale their partial sums to the same row maximum
before reading any V. Empty stripes still participate in both barriers.
The largest configuration uses 3,648 bytes of threadgroup memory regardless
of history length. A second pass recomputes weights, reads V only for
nonzero probability and merges the partial contexts in subgroup order.
This trades a second K read for eliminating the two dense intermediate
matrices. In particular, a NaN in V cannot poison a row after its weight
has rounded to zero. Caller-supplied biases retain their declared shape.

The [indexed rewrite](../../crates/nxrt-ep-drift/src/operators/attention/indexed.rs)
can replace the only consumer of masked scores when it reduces the key
axis with dimensions retained. Both present K/V ports must be absent or
unused. After the stripe merge, one lane writes `maximum + log(total)`
from the same shifted sum that normalizes the context. Empty rows return
negative infinity. The extra output has shape `[B,H,U,1]` even when
`[B,H,U,K]` would exceed the backend tensor limit. Unsupported shapes,
observable scores or another score mode leave the original graph intact.

The [Metal comparison](../validation/state-kv/README.md#streaming-indexed-attention)
separates provider workspace from binding bytes. Other indexed shapes keep
the three-stage implementation. If the score matrix exceeds the individual
tensor limit, only a proven streaming path may claim the rewrite.

For a graph with an append, reserve a writer per lineage. The engine
appends each row to a private fork before serving the readers from a
frozen replica. The two APIs reject a mismatched graph before dispatch.

```text
standard graph + feedback    native opaque ports
              └───────┬─────────┘
                  KvRowRegion
                      │   reserve expected versions
                check every row and visibility
                      │
            private append per batch member
                      │
            bind one read-only replica
                      │   release pool loan
            run readers in graph output order
                      ├── error → discard all candidates
                      ▼
            validated contexts + pending writes
                      │
            publish or drop each independent step
```

```rust
let mut reader = replica.compile_rows(region, builder)?;
let tickets = StateHandle::reserve_many(&[(&a, &va), (&b, &vb)])?;
let inputs = tickets.into_iter().zip([feeds_a, feeds_b]).collect();
let (steps, writes) = reader.stage(inputs)?;
for step in steps {
    if accept(step.contexts()) {
        let committed = step.publish()?;
        consume(committed);
    }
}
```

The builder selects placement for one private ONNX 29 graph. Its ordinary
Gather, Reshape, Transpose and Attention operations can run on a tensor-only
EP. Drift can fuse the reads. The pool geometry is local to this storage
adapter. No physical port enters the source model or the state schema.
Inspect `reader.graph()` for placement. This is an explicit tensor bridge,
separate from the synchronous Rust EP row callback.

The contract covers one FP32 layer, a fixed total query count and
independent output readers. Use `stage` for one position per lineage or
`stage_chunks` for different counts. Each reader owns its window, scale
and softcap. Each flattened query sees the prefix ending at that token
unless its reader has an explicit shorter valid length. Publication always
uses the write cut, independently of the chosen read lengths.

For each lane, intersect each reader's query windows with its logical
chunk, if any. Round starts down to page boundaries and merge overlapping
or adjacent runs. Bind each run directly against the page authority.
An all-empty lane needs no pages. Explicit mask holes alone never prove
a page can be omitted. Public update views still map every requested page
and return their slot mappings.

The planner chooses one page order for allocation and execution.

- A single reader or readers with a common trailing frontier use one
  contiguous range.
- Independent windows can sit next to each other in the private table.
  Removing a gap shifts each trailing window and its valid end equally.
  A leading window still starts at zero. Map each mask or
  dynamic bias column back to its **original** key before staging.
- Compute chunk and prefix bounds against the original history. Map both
  endpoints through the same projection as the valid length. A chunk
  outside the valid prefix stays empty even if a sibling reads earlier keys.
- Only a fixed linear ramp needs the original column offsets. Its gaps use
  the ordinary in-range padding index and cost no KV slots. If a binding
  budget forces a dynamic ramp, reconsider compaction before allocation.

```text
16 keys per page     0..15       16..31       32..47
reader A              0..1
reader B                                      44..46
source ends           2                       47

private table        slot 0      slot 1
source keys           0..15       32..46
local ends            2           31
```

The [distant-window test](../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/lengths.rs)
also places two readers at opposite ends of 32,767 keys. With two queries
each and left distance one, each window can straddle at most two pages.
The joint binding drops from 42,096 to **1,216 bytes**. Four 256-byte
KV slots, a 16-byte INT32 table, a 64-byte Boolean mask, two INT64 lengths,
Q and both contexts fit. The first read writes two live pages and swapping
the ends copies no KV. The caller's source mask and full history stay
intact. This budget excludes execution workspace. A dense Gather now
sees 64 key positions instead of 32,768.

Each distinct ONNX `nonpad_kv_seqlen` input uses one INT64 per lane,
expressed in projected coordinates. A reader of the physical end uses
the full observed extent. Equal values at run time do not prove identical
sources. For example, with 16-row pages and visible ends 0 and 35, a
two-query group with left distance 1 needs only slots 32 through 34.
The local lengths are 0 and 3. Exchanging the ends reuses the page but
changes the two contexts. Independent ends use the original mask strides
and one common score binding when the operand is shared. The graph applies
each window and valid length separately.

A different left window changes an Attention attribute without creating
a mask. The same-chunk predicate uses the **physical** KV extent. A valid
length clips this predicate without moving the chunk boundary. At 35
stored rows with chunks of 16, a single trailing query can read keys
32 through 34. A valid length of 17 sees nothing. It contributes no
pages even when another reader sees all three keys. If all readers miss
the chunk, the projection and its local lengths are empty. The write
still commits all 35 rows if accepted.

When each reader has one query and all use the same page-aligned chunk
size, the table itself enforces membership. Otherwise a chunk without
holes needs just an INT32 pair per query. Compute the half-open interval
on the observed history, intersect it with the common page projection
and subtract the first projected key. An empty intersection has equal
endpoints. Keep live lengths and windows separate so the same interval
can serve readers with different alignment. Explicit holes still need
Boolean visibility over the projection.

```text
[batch, 1, queries, 2]  ── Gather column 0 ── start <= k ─┐
                        └─ Gather column 1 ── k < end ───┴─ And → Attention
                                              k = Range(0, capacity, 1)
```

The indexed Drift kernels read the two columns directly when the
comparisons and gathers are private and exact. The streaming kernel
iterates only over the intersection with the reader's own window.
Providers executing the standard ONNX expressions may build the grid.

#### Shared key validity with query-dependent bounds

The IR reports the strongest broadcast it can prove in
`KvReaderOptions.score_rows`. `KvScoreRows::Shared` covers the entire
operand. `SharedVisibility` means only the Boolean key validity is
independent of the query. `PerQuery` makes no sharing promise. A symbolic
query axis can change on the next invocation, even if it is currently one.

For grouped prefix and same-chunk readers with shared validity, stage
the projected holes once per stored head. Do not intersect the padding
row with the first query's window. Later queries may need different keys.

```text
ends or intervals [B,1,U,1 or 2] ─► key comparisons ─┐
padding           [B,H or 1,1,K] ────────────────────┴─ And → Attention
```

This replaces B×H×U×K Boolean bytes with B×H×K bytes plus 4 or 8
bytes per query per batch member. Use separate operands only when the
page size and query count guarantee that the input payload cannot grow.
Keep per-head padding separate when packing queries from multiple readers.
Drift packs the Boolean input into bits and reads the signed bounds
independently. The fused kernels never write the combined grid.

Readers in the same graph can share a Boolean mask or FP32 additive bias
when they consume the same score edge of the same KV version. A matching
shape or even identical buffer contents cannot prove that relationship.
Host staging intersects the operand with the widest participating window
and live prefix. Hidden keys receive false or negative infinity. Each
narrower reader applies its own left bound relative to the same projected
length. Scale and softcap remain independent, with bias added after softcap.

```text
one projected score row ──┬──► Attention (global)
                          └──► Attention (local, left = W − 1)
                                         ▲
projected live lengths [B] ──────────────┘
```

The [32K boundary test](../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/lengths.rs)
checks two queries over 32,784 allocated columns. Two independent FP32
inputs upload 524,544 bias bytes. One shared input uploads 262,272 bias
bytes and 16 length bytes. These counts exclude Q, KV, page indices and
context downloads. The global reader still needs the full prefix.

Persistent bindings reuse Host staging as a mirror of the last successful
upload. On a new batch or a serial reader change, compare projected Boolean
rows and FP32 bias bits, including newly hidden keys. Within each stored
query row, write from the first changed element through the last. Merge
touching byte ranges in binding order, even across heads and batch members.
Skip clean rows. This also covers compact key padding. The same 32K
test hides one final key and writes four bytes per independent bias input,
then zero bias bytes on an identical repeat.

This saves binding traffic. It still scans the projected rows and can
issue more writes for disjoint changes. The reusable range list grows
with the number of disjoint intervals, at most one per changed row.
A failed fill or upload forces full input
initialization on retry. The KV pool and table have separate validity.

The graph determines the budget. A singleton head axis uses one row per
query. An explicit per-head or symbolic axis reserves all query heads.
For a symbolic axis each token can supply either one row or one per head.
For new persistent bindings, `blocks_per_sequence` and `blocks` are upper
bounds. A common end lets the widest sliding window bound the page count.
With independent ends, two narrow windows can be far apart. A chunk
bound still applies because all readers use the same physical extent.
For page size P and chunk size S, a chunk can start at most
`P - gcd(P, S)` rows into a page. Allow S rows from that start plus one
row per additional query. For example, a single query over 8-row chunks
fits in one 16-row page, while 15-row chunks can straddle two pages.
Cap the pool at the smaller of the total table entries and the sum of
per-reader page bounds across the batch. Compact order also caps each
table row at the sum of its reader bounds. This bounds the key axis
of staged masks and dense fallback tensors. A preallocated tensor
replica keeps its original shapes. If a query exceeds the available
width, staging fails before any fork. Use `InvocationSession` for
readers that also need a log normalizer.

The [replica score plan](../../crates/nxrt-engine/src/native_decode/paged_state/versions/replica/dispatch/score.rs)
distinguishes three update frequencies. A compiled reader can serve many
batches, and one batch may run several readers serially.

|Input|When it changes|Shape on the private graph|
|---|---|---|
|Unmasked linear bias with proven zero origin and sufficient budget|Once per persistent binding|FP32 `[1,H,1,C]`|
|Valid lengths|Once per distinct source per batch, refreshed on serial reuse across different sources|INT64 `[B]`|
|Proven repeated single key|Once per distinct mask binding|Boolean or FP32 `[B,H,R,1]`|
|Other explicit mask, dynamic linear bias, coordinate rule|Once per distinct staged row in a joint graph, or per serial execution unless shared across the batch|Boolean or FP32 `[B,H,R,C]`|

`B` counts projected histories and `C` is the projected page capacity.
`R` is one for a proven query broadcast and U otherwise. A symbolic
mask axis reserves U rows even if a particular invocation supplies one.
Coordinate and chunk membership predicates depend on the query.
`H` is one only when both slopes and visibility allow sharing.

When a repeated gate meets a padding row, `And` (Boolean) or `Where`
(additive bias) broadcasts its last axis directly. This drops one
`[B,H,R,C]` intermediate while keeping the combined mask. A direct
Attention input still needs `Expand` to distinguish a repeated gate
from a short mask that hides the remaining keys.

A linear bias multiplies each slope by the **absolute** key index. When
the table starts at zero and preserves offsets, the column index suffices.
Even a local reader can then reuse an immutable ramp and let Attention
apply its window. Distinct score edges retain separate biases.

A reader without a left or chunk bound fixes the origin if it uses the
full physical history. With independent valid lengths, each length source
needs such a reader unless the physical history already fixes the origin.
For example, if the only global reader has length zero, a local reader
ending at 35 may start on page 2. Column 0 then represents key 32 for
16-row pages. Stage the bias using the absolute keys in that case.

Persistent bindings upload the ramp once, retrying after failed
initialization. If the additional ports would exceed the binding budget,
plan again with dynamic staging for the affected readers before compiling.
The [mixed reader test](../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/lengths.rs)
pairs a chunk with a dynamic ramp and checks a single visible logit via
`ReduceLogSumExp`. A uniform bias error would disappear under softmax.
The [position tests](../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/positions.rs)
check transfer counts and compare both schedules to direct CPU reads.

Coordinate readers consume the full logical INT32 history for each query
through `KvRowMask::Coordinates` shaped `[1,1,1,L]`, even when only a
suffix of the pages is projected. Entry `L-U+i` supplies query `i`.
Intersect key validity and the logical window with the model's causal
or prefix rule. Distance uses the full unsigned difference of two INT32
coordinates before FP32 conversion. Write directly into the reusable
binding. These dynamic rows cost space proportional to `B × H × R × C`.
The direct CPU row kernel can evaluate them while reading keys.

#### How many times does the replica run?

The [schedule](../../crates/nxrt-engine/src/native_decode/paged_state/versions/replica/dispatch/schedule.rs)
is fixed before compiling a session or allocating persistent bindings.
Inspect `runs_per_batch()` for synchronous session runs. An EP can still
split a session run into several device submissions.

* Identical Q, score edge, length source and read options need one context computation.
  Return an independent result for each original output.
* With equal query widths, different Q inputs and otherwise identical reads, pack queries
  within each KV group. Any score input must broadcast over the head axis.
  This leaves the page table, K/V, logical positions and mask unchanged.
  Unpack each result using the value width, which may differ from the key width.
* When only the left windows differ, a common explicit score input can
  look like two identical programs after folding each window into a mask.
  Prefer a joint graph that stages the widest mask once and uses the
  projected lengths for narrower windows. Budget the additional contexts
  and lengths before compilation.
* If the combined bindings exceed the limit, reuse one set of
  bindings serially when shapes and kernels agree. Different widths need
  separate Q and context bindings in a joint program. Refresh a dynamic
  input for every batch and again within the batch when its source or
  staged window changes.
* Different compiled policies run in one graph with shared page views
  and one context per reader. Drift can remove a view when every consumer
  reads it through the indexed kernel. Other consumers keep the ordinary
  tensor projection.

For two readers A and B, four query heads each and two KV heads,
concatenating all of A before B would send A's last two heads to KV 0.

```text
                KV 0             KV 1
reader A        A0 A1            A2 A3
reader B        B0 B1            B2 B3
packed Q        A0 A1 B0 B1      A2 A3 B2 B3
                    └──── one Attention ────┘
contexts        A0 A1 A2 A3      B0 B1 B2 B3
```

The choice affects the private read graph only. Every path still stages one
append per new token and returns publication rights only after all contexts
succeed. A failed execution never triggers a second plan.

For example, append two tokens after 31 rows with 16 rows per page.
Each line refers to the same private history at a different query.

```text
                          global reader         all readers in chunks of 16
logical query position    page IDs   length     page IDs   length
31                        0,1        32         1          16
32                        0,1,2      33         2           1
```

Page IDs here are logical. A physical replica can pack the two local
pages into two slots and bind one column per query. Accepting the first
token still publishes a complete 32-row history.

The runtime holds the tickets and private sequences until all synchronous
reads return. A binding, capacity, append, dispatch or completion error
releases the entire attempt. After staging returns, cancellation can still
prevent publication for an individual lineage. Coupled model state must
remain under one bundle. No async access may escape a call.

`ReplicaWrites` measures the batch once. The result's `bytes_read` counts
only Rust row callback reads and is zero on this path. Use provider
diagnostics for input packing. Neither counter measures GPU bandwidth.
See [validation](../validation/state-kv/README.md#tentative-row-dispatch).

#### Verify several positions in one read

When Q, K and V are already available for each position, one verification
call can cover several positions of a branch. A later query may depend on
earlier results of another layer. Finish that dependency before submitting
the call. The adapter never invents a missing query or samples a token.

For example, set both `ReplicaLayout.batch` and `queries` to four. A
single graph can read three positions for A and one for B, or two each.
The graph batch counts queries. The tickets count independent decisions.

```text
lineage          A (16 past)              B (16 past)
private append   a₁    a₂    a₃           b₁
table rows       0,1   0,1   0,1          0,2
visible length   17    18    19           17
                  └────── one read per output ─┘
decision         accept 2                 cancel
new head         18                       16
```

```rust
let (chunks, writes) = reader.stage_chunks([
    (ticket_a, &feeds_a[..3]),
    (ticket_b, &feeds_b[..1]),
])?;
for chunk in chunks {
    if let Some(n) = decide(chunk.contexts()) {
        let pin = chunk.publish_prefix(n)?;
        consume(pin);
    }
}
```

Validate all rows before forking. Append to one private sequence per
ticket, then project its page table at each query's cut. Only
the table, pools, Q and visibility enter the read graph. A query at position
`p` can see at most positions `0..=p`, even when the final page contains
later values. A dense reader may multiply hidden values by zero, so reject
nonfinite K/V after the first position in a chunk and use sequential
dispatch for such inputs. The table and explicit masks grow with the query count
and capacity. Compact lengths grow only with the query count. A tensor-only provider may materialize dense gathered rows.
Size this path for bounded verification batches.

Contexts follow ticket, token and graph output order. The same
`PendingPagedChunk` used by direct row dispatch trims a rejected suffix
without replay. Drop the candidate to accept zero. See the
[ragged and page-boundary tests](../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/chunks.rs).

#### Sharing a projection between sessions

Two sessions that alternate can share one K/V allocation and its page
placement. Each still compiles its own graph, schedule, staging and scratch.
Start with a Host or plugin-shared replica sized for the largest batch
and table width. Pass a `ReplicaLayout` to the group for each reader.

```rust
let group = store.host_replica(layout, &host)?.into_reader_group();
let mut wide = group.compile_rows(layout, wide_region, first_builder)?;
let one = ReplicaLayout { batch: 1, queries: 1, ..layout };
let mut single = group.compile_rows(one, single_region, second_builder)?;
drop(group); // Both sessions retain the projection.
```

Keep `blocks` equal to the physical pool size. Select `batch` rows,
`blocks_per_sequence` columns and `queries` total queries. Appending a
chunk uses one table row per query. The group bounds rows and columns
independently. The first reader of each smaller table shape reserves
`batch * blocks_per_sequence * 4` bytes before compilation on shared
storage. It allocates the table after successful compilation. A concurrent
request for the same size during construction gets `PagedStoreBusy` and
can retry. A failed plan returns its reservation.

Readers of that size share the exact buffer until the last one drops.
For example, two single-row sessions can overlap in lifetime while taking
turns with the same table. A shorter view of the original table would violate
allocators that require an exact port size. The original shape keeps using
the original table. Every dispatch compares the table with the current
placement, including after another reader moved or evicted pages.

For a sparse read, compile fewer columns. Pass the original Boolean
mask or FP32 additive bias in chronological order, or bind
[`KvRangeMask`](../validation/state-kv/README.md#pass-visible-key-ranges)
when visibility is already known. Ranges encode true/false or zero/negative
infinity on an explicit row input. The raw graph still takes tensors.
Direct CPU attention intersects each list with the reader's live window
and visits only the resulting keys. The replica projects visibility into
its compiled score buffer, whose width still depends on the table.

If ordinary placement cannot fit, the reader can skip a page only when
**every** reader, head
and query row excludes all its live keys. Boolean false and additive
negative infinity exclude a key. Finite biases, NaNs and positive infinity
never prove exclusion. Each reader keeps its own valid prefix, mask and
scores. With unrestricted windows, a shared mask needs only the longest
live prefix for page selection. With windows, intersect each reader's
mask with its own bounds first. For range inputs the reader can jump across hidden pages.
Dense inputs still require a scan of the stored rows. Both paths gather
scores by original key position without expanding broadcast axes first.

This path requires a read-only region with explicit full key-axis masks.
Removing an invisible page can still change a causal or sliding window.
For each query, project the logical window endpoints into the proposed
table. Independently compute the window the private Attention would apply
there, preserving the start or aligning the tail to the projected live
length. Require identical intervals or two empty intervals. This sufficient
condition can reject some layouts with equivalent masked scores.

If the check fails during a pool retry, keep the original table for that
lane and try to save pages elsewhere. If the original table was already
too narrow, reject the call before uploading. The caller can retry with
a [wider reader](../validation/state-kv/README.md#preserve-causal-and-sliding-windows).
Position-derived scores and appends retain their ordinary placement.
See [per-head and per-query bias at 32K](../validation/state-kv/README.md#fit-a-sparse-additive-bias-in-two-pages).
Keep the complete
verifier available and use its own inputs. See the
[sparse and full example](../validation/state-kv/README.md#share-pages-between-sparse-and-full-reads).

The same rule applies across lanes in one read-only batch. Table width
limits each lane. The physical pool limits the **union** of distinct
pages. Place shared pages once before checking the pool. If the union
overflows, compact eligible lanes using their own masks and retry
placement once if the page count fell. This happens before the first
write. Upload failures and provider errors propagate immediately.
See [mix sparse and full reads](../validation/state-kv/README.md#mix-sparse-and-full-reads-in-one-batch).

Keep the source store and history alive separately. Feed each session the
appropriate pin or ticket. The projection confers no publication rights.
A dispatch holds the projection through its last synchronous reader.
Conflicting access returns `PagedStoreBusy`. Use independent replicas for
overlapping execution. Failed staging discards the private candidate.
Executor-owned persistent bindings and captured addresses stay local to
one executor. See the [32K handoff](../validation/state-kv/fork.md#alternating-sessions).

#### Reusing bindings across batches

When the executor accepts persistent I/O and synchronous ranged writes,
the same reader can keep its page pool at stable addresses. Use
`store.compile_bound_rows(layout, region, builder, binding_byte_limit, try_capture)`.
The limit covers all input and output binding payloads, including the
additional contexts and log normalizers for different policies. Host scratch and executor
workspace have separate allocators. Select ordinary `compile_rows` for an
executor that cannot provide these bindings.

```text
private forks → one placement for the batch
                  ├─ changed K/V slots via one page-component scratch buffer
                  └─ changed spans of the local INT32 table
                                   ↓
          Q + lengths and/or masks → read graph → contexts and optional log Z
                                   ↓
                         return pending steps
```

For a read-only region, call `reader.prefetch(&hints, max_upload_bytes)`
as histories become ready. Each hint pairs `history.replica_input(NonZeroUsize::MIN)`
with absolute ranges starting on page boundaries. A partial batch can warm
pages without deciding lane order. The replica prefers vacant or expired
slots when admitting new hints. Hints grant no visibility or lifetime
guarantee. Pass the full batch to `read` even if only one request changed.
See [prefetch before the batch is ready](../validation/state-kv/README.md#prefetch-before-the-batch-is-ready).

By the first read, every slot and the full block table are initialized. Later reads
upload the changed range of each page at the corresponding K or V byte
offset. See the [window example](../validation/state-kv/README.md#persistent-reader-bindings).
Losing a page or table write
invalidates the whole projection. Retrying then refreshes all slots even
if an address or page number was recycled.

Optional recording follows one successful eager read. A pre-submit decline
allows eager execution. On replay, only `DeviceGraphReplayResult::NotExecuted`
permits an eager invocation. The old output bindings are stale in that case.
`Replayed` and `ExecutedAndRetired` both produced the current context.
The latter requires a fresh warmup on the next call. Never retry a replay
error automatically, since a device may already have executed part of
the graph. A failed execution or download discards every private
fork and requires rebuilding the reader. The caller retains the original
committed versions. Inspect `binding_transfers()`, `capture_decline()` and
`captured_segments()` separately. A provider may still gather dense KV
internally. Stable Host addresses can still require packing on every
read. When the provider accepts a shared pool directly, consider
`shared_replica` with `compile_rows` and compare the provider's transfer
counters. See the [binding checks](../validation/state-kv/README.md#persistent-reader-bindings).

### Independent paged chunks

An append to a partial page creates a private copy. The reader can keep
the parent's rows in place even though the child has a new page ID.
The pending chunk lends its pinned parent to placement for this call.
For direct inheritance the old replica slot must match the parent's page
ID and known allocation generation. Reuse at most the minimum of the
resident extent, the committed parent extent and the requested child
extent on that page.

```text
last proposal in replica     [ a b X ]     X was rejected
ticket's committed parent    [ a b   ]
next private append          [ a b c d ]
binding writes                   [ c d ]
```

One child can inherit the parent's slot. Other siblings receive separate storage.
If two successive proposals occupy the same slot, they can also share a
prefix through a common parent. The replica remembers the parent page ID,
generation and committed row count for each copied tail in the last
successful binding. Compare parent identities across bindings even if the
child page numbers match. Bound reuse by both committed cuts and by both
visible extents. For example, replacing `[a b X]` with `[a b Y]` from the
same two-row base always writes Y. A recycled parent ID with a different
generation requires rewriting all three rows.

Ordinary reads and arbitrary replacements supply no append proof.
After a partial transfer the next bind refreshes all slots and padding.
The replica retains no parent pin after dispatch. The source store still
performs its own copy on write. See the [ragged test](../validation/state-kv/README.md#ragged-prefix-decisions).

The scheduler may reorder requests and choose different proposal counts.
A batch position is temporary. The expected version identifies the lineage
and epoch that may advance. A cloned handle follows the same lineage, while
a fork can share its pages and still write independently.

```text
                    prefix     proposals      visible after each append
A at epoch i          15         a b c             16  17  18
B at epoch j          32         d                 33
                              │
                 one private fork per member
                              │
                  accept B(1), then A(1)
                              │
             B at j+1 has 33, A at i+1 has 16
```

```rust
let av = a.version()?;
let bv = b.version()?;
let a_steps = [&fa[..], &fb[..], &fc[..]].map(KvRowInputs::unmasked);
let b_steps = [KvRowInputs::unmasked(&fd)];
let batch = session.bind_batch(&[
    PagedChunk { handle: &a, expected: &av, steps: &a_steps },
    PagedChunk { handle: &b, expected: &bv, steps: &b_steps },
])?;
let outcomes = batch.stage()?;
for outcome in outcomes.into_iter().rev() {
    let pending = outcome.staged?;
    inspect(&outcome.base, pending.contexts());
    let accepted = pending.publish_prefix(NonZeroUsize::MIN)?;
    record(accepted);
}
```

Each feed contains one named row per input of the same proven region.
`StateHandle::reserve_many` checks for overlapping writers and reserves in
stable order. Binding checks every member and token before dispatch. An
invalid binding releases every reservation. The caller can obtain
attempt-specific cancellation handles from `batch.cancellations()`.

The CPU reference runs successive one-token calls under one exclusive
cache loan. Token i in a chunk starting at prefix P binds any masks to
P+i+1 positions, including its own append. Each query sees the visible
subset of that prefix. Future tokens never participate.
An execution failure retires that member's fork and returns a typed error
alongside its base version. Peers have separate outcomes. To reject a
whole proposal, drop its candidate. To accept a nonempty prefix, trim
the private tail and publish once. Reads include discarded proposals.
A concurrent cancellation may still win until the commit.

This API is for independent single-layer FP32 KV histories. It provides
no fused batch kernel or cross-request atomic commit. Keep coupled groups
such as recurrence, sampler and KV under a single publication boundary.

### Dependent KV layers and recurrent feedback

Suppose a second attention layer consumes a recurrent graph's output,
which depends on the first layer's context. Its inputs only exist after
the first attention has read the new row. Publishing that first row now
would expose a half-finished token if the graph or the last layer failed.

```text
committed (KV₀, KV₁, h) at P
          │ one ticket, one private page-table fork
          ▼
  reserve position P once
  KV₀ append + read ──► feedback(h, context) ──► KV₁ append + read
          │                     │                         │
          └─────────────────────┴─────────────────────────┘
                         seal private token
                              │ repeat for each proposal
                              ▼
       accept k ──► publish (KV₀, KV₁, h) at P+k once
       abort    ──► keep the entire committed version at P
```

`PagedKvStore::bind_layers` takes one selected `KvRowRegion` program per
physical K/V pair in order. Readers sharing one pair stay in that program.
Each layer binds its own geometry and visibility at dispatch. The example
below leaves model-specific tensor construction to the caller.

```rust
let stack = store.bind_layers(vec![first, second])?;
let head = stack.start(spec.initial(initial)?)?;
let ticket = head.reserve(&head.version()?)?;
let pending = stack.stage(ticket, &tokens, |step, carry, token| {
    let context = step.run(0, first_rows(token))?;
    let delta = make_delta(&context)?;
    let feedback = recurrent.stage(carry, &[("delta", &delta)])?;
    let output = step.run(1, second_rows(token, &feedback.state))?;
    Ok((feedback.state, output))
})?;
let accepted = choose_nonzero_prefix(pending.outputs())?;
let pin = pending.publish_prefix(accepted)?;
```

The callback must return a complete, immutable successor and keep external
effects out of the proposal. Use `()` for pure KV. `FeedbackSession::stage`
returns owned values without publishing an inner version. A missing,
reordered or failed layer invalidates the token. Drop the pending value to
reject all proposals. Fork or restore a whole pin to resume at an older
boundary. The bundle exposes no independent KV rewind.

This synchronous FP32 page path retains one carry per proposed token, so
the extra carry storage scales with chunk length. It trims only the private
KV suffix and selects the matching carry on partial acceptance. It does
not derive earlier recurrent values from a final value. The sibling-session
test in `crates/nxrt-engine/tests/state_kv_pages/layers.rs` compares every
retained row and the next recurrent update with a sequential reference.

### Commit a decision made after verification

A verifier can learn which carry to keep only after it sees the candidate
outputs. It may also select a token that the model has yet to evaluate.
Publishing the cut first and the decision second would let a cancellation
or a competing writer split them across versions.

```text
committed prefix P, generation data and RNG
    │ reserve once
    ▼
private verification of [a b c d] ──► choose [a b] and correction x
    │                                  on a private sampler stream
    ▼
recover KV and recurrence at P+2 (direct or validated replay)
    │ discard rejected rows and outputs
    ▼
finalize private carry once ──── error or lost ticket → discard candidate
    │
    └── publish one version
          model rows P+2, history P+3, pending x, advanced RNG
          next call consumes x once without drawing it again
```

The workflow decides using `pending.outputs()` and an isolated copy of
its sampling state. The example assumes a nonempty match and application
helpers that preserve the selected recurrent state.

```rust
let decision = verify_on_private_stream(base, pending.outputs())?;
let pin = pending.publish_prefix_with(decision.accepted, |carry, rows| {
    // Only accepted outputs in proposal order. The carry is at this cut.
    carry.attach_selection(decision, rows)
})?;
// Only this pin authorizes exposing the result.
```

For sparse checkpoints, pass the replay budget between the accepted
count and the callback. The finalizer runs after successful reconstruction,
outside the page-store and coordinator locks. It receives no writable KV
or ticket. Keep its effects in the private carry. If cancellation wins
during the callback, the ticket cannot publish. A fresh attempt starts
from committed data and may compute the same decision again. This provides
no exactly-once guarantee for external effects.

|Decision|Action|
|---|---|
|Discard the entire attempt|Drop the proposal. Leave the epoch and stream unchanged.|
|Reject every proposed row but select a correction|Use `publish_base_with` to derive a new carry from the original one, preserving its model state. Advance the epoch with the original KV length.|
|Accept a nonempty prefix|Use `publish_prefix_with` to update the recovered carry, or `publish_prefix` if it is already complete.|

The [Native CPU regression](../../crates/nxrt-engine/tests/state_kv_pages/layers/sampling.rs)
uses two paged attention layers, recurrent tensor feedback and categorical
target sampling. It compares cancellation, an injected sampler error and
retry against uninterrupted single-token execution. Checks include both
KV pairs, recurrence, token history, RNG state, pending token and the next
logits. A separate race replaces the writer inside the finalizer. Run
`cargo test --locked -p nxrt-engine --test state_kv_pages layers::sampling`.
This exercises the paged API with a small deterministic draft. Other
speculative engines retain their own acceptance and sampling policies.

### Sparse checkpoints and paid replay

Long proposals can make one recurrent state per token too expensive.
An engine can choose intermediate snapshots where every group has an
exact value. A group describes absolute boundaries with `RecoveryCuts`.
A snapshot after n inputs is `n..=n`. A group with a compressed record
and a pending tail must include only cuts where it can recover both.
`RecoveryCuts::attention` derives coverage from actual retained pages,
sink requirements and the requested lookback. Coverage alone grants no
right to rewind a sequence. The caller must verify the input match,
compatible owners and restore capability and keep the versions alive.

```text
verified input match                     48
KV coverage         0 ──────────────────────────── 64
group A             0        32     40             64
group B             0        32        46          64
joint snapshots     0        32                    64
                             └── replay 16 ─► 48
```

The minimum of 40 and 46 would select a missing snapshot in group B.
Intersect the intervals first, then query the latest common predecessor.
An empty intersection has no restart, even at zero. A plan reports the
match, the direct cut and the half-open input range to reconstruct.

```rust
let common = kv.intersect(&a).intersect(&b);
let plan = common.plan(48).expect("verified common prefix");
assert_eq!(plan.replay(), 32..48);

// Start at zero and propose 64 steps with these checkpoint positions.
let pending = stack.stage_sparse(ticket, &tokens, &common, advance)?;
let accepted = NonZeroUsize::new(48).unwrap();
assert_eq!(pending.plan(accepted)?, plan);
let recovered = pending.publish_prefix(accepted, 16)?;
assert_eq!(recovered.pin.get().rows(), 48);
```

For new proposals `stage_sparse` treats the supplied cuts as a retention
schedule. It always has the pinned base and retains the complete final
carry. Partial acceptance selects an actual staged checkpoint or the
base. The engine checks the explicit replay budget before trimming the
private suffix, runs only the missing steps with the same inputs and
callback, and publishes once. A mismatch against a saved output via
`PartialEq`, a failed step or cancellation discards the entire attempt.
The base and intermediate cuts never get re-published during replay.
The result reports replay reads separately from proposal reads.

This mode requires a deterministic transition. Store every relevant input,
including previous sampling decisions. Output comparison cannot detect
hidden side effects or prove equality of unobserved state. Use ordinary
`stage` for no replay. Both paths retain the proposed outputs. Only
the sparse path borrows the inputs and callback until the decision.
The checkpoint schedule applies to this proposal, with no automatic
cross-request lookup or permanent snapshot index.

## Accepting only part of a candidate

The [standard ONNX recovery example](../validation/state-kv/onnx-feedback.md)
selects two coupled carries for each batch row after the caller decides
how much to accept. It uses the optional LinearAttention-29 trajectory and
rebuilds a dilated convolution window from retained raw samples. The
ordinary one-step graph omits the trajectory. A counterexample shows why
final carries and readouts alone can lose an earlier cut.

The Mobius test `speculative_cuts_replay_hybrid_state_and_keep_the_decision_draws`
exercises a four-row append coupled to linear attention. The caller retains
the input tuple. On a partial acceptance it replays the accepted prefix
from that tuple, since the final recurrence alone cannot reconstruct a cut.
It compares every cut and the next call with sequential execution.

This fixture's sampler uses a separate stream, one block per acceptance
check and one for a pending replacement or bonus. Accepting two consumes
four blocks (two successes, one rejection, one replacement). The replacement
enters the model on its next call. Cancelling before publication keeps the
original stream and model inputs. This is an example of caller policy.
Neither the engine nor the operators infer draw counts from token counts.

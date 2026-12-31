# Model hosting without a server

Created `2026-12-31T06:57:18-08:00` · Last updated `2026-12-31T07:57:07-08:00`

**Decision · [#6973](https://github.com/justinchuby/nxrt/issues/6973).**
Evolve `nxrt-serving` in place. Model Host names the job of its existing
Rust `Runtime`. The public chat client and shared server memory provider
exist today. General managed SDK entry points, externally supplied managers
across all paths and the offline voice test below are targets.

## Two paths through one model contract

```text
 Hugging Face or local files → verified package → application contract
                                      |
                       SDK / Rust caller          HTTP adapter
                         |          |                  |
                       direct     managed <------------+
                         |          |
                         |    Model Host in nxrt-serving
                         |    registry, owners, queue and leases
                         |          |
                         +----------+
                              |
                       driver / Engine / workflow
                              |
                       graph sessions → providers
```

A direct caller owns preparation and invocation lifetime. A host makes sense
when another caller could benefit from the same resident model, or a second
model competes for the same device. Neither path changes the declared input,
state, numerical or publication contract. Direct graph execution still works
without either an application driver or a host.

A source downloads and verifies files. A package describes its entries. A
host registry tracks the identities, versions, users and residency it manages.
An installed package can open offline. No NXRT-maintained public catalog or
provider installer is required. The SDK owns conveniences. HTTP aliases,
authentication and wire errors belong to the transport. Keep task limits
with their consumers. A maximum output-token count has no meaning for an
image classifier.

## Which objects can be shared?

```text
          ResourceManager (shared domain limits and grants)
                /              |                \
       Model Host A       Model Host B       direct caller
         /      \              |
       ASR      LM            TTS
```

The application or broker binds a Resource Manager before weights load.
Its scope identifies which authorities can grant capacity. A host owns the registered model
lifecycle. An execution resource group can retain compatible backing,
leases and provider owners under that authority. Sharing a budget implies
neither shared storage nor permission to read another user's history.
A host can create a local manager by default. A required binding
must propagate to every load, worker, invocation and reload or fail before
expensive work. Do not multiply a budget by copying its limit.

A new entry can be cold. On preparation validate pinned identity and
capabilities, reserve the incremental peak and acquire the appropriate
leases. A run retains its inputs and owners through completion. Closing a
client drops its access. Unloading an entry stops new work on that generation
and drains or cancels outstanding work under explicit policy. Retire backing
only after the final lease and completion fence. Reload creates a fresh
generation. A stale completion cannot update its replacement. One host
shutting down cannot revoke another host's shared scope.

## Who can make which decision?

**Resources determine what is possible. Scheduling determines what happens next.**

A plan estimates demand. The Resource Manager checks the relevant limits
and issues leases. The Scheduler orders ready work within those constraints.
The owner retains its lease until the last use completes. Planning and
returning resources require no extra decision makers.

```text
     Application or embedding broker supplies intent and limits
                               |
        optional Model Host (registry, residency, workers)
                    /                         \
        Scheduler                         Resource Manager
        choose ready work                 authorize capacity
                    \                         /
                     runnable work + leases
                               |
             Engine → workflow → sessions → EPs
                               |
                completion → release or retain
```

The diagram describes decisions. A direct caller can use the same manager
without a host or queue. A static target may settle order and storage at
build time. A browser may delegate both decisions. One manager is a
shareable handle to authority within a scope. There is no process singleton.
Cloning a handle preserves identity. An EP operation scope retains an
existing grant and cannot mint another.

- **Domain** identifies a shared capacity constraint. A CPU and accelerator
  may consume the same physical pool under separate device limits. Charge
  the backing once against the common pool and enforce every applicable
  sublimit. Accounting compatibility alone never authorizes buffer sharing.
- **Budget** gives limits. Planning can use capacity observations and
  workload geometry. Keep KV arithmetic local to workloads that need it.
  Unknown capacity stays unknown. A smaller limit may leave a reported
  overage. Block incompatible growth and preserve live grants.
- **Lease** records an authorized claim. Growth needs approval. A child
  using an existing reservation spends within it. Partial logical release
  cannot advertise unavailable physical pages. Retain asynchronous uses
  through completion fences, including cancellation and failed submission
  with uncertain completion.
- **Policy** decides what to try under pressure. The host can evict an idle
  entry, the scheduler can defer work and a storage owner can offer safe
  reclaim. The ledger only credits confirmed returns. Thermal signals,
  deadlines and bandwidth observations inform policy. Keep concurrency
  permits and execution time distinct from bytes.

For example, two models each plan for 400 MiB with 600 MiB remaining.
Once one holds 400 MiB, the second must replan, wait or receive a refusal.
A forecast of 200 MiB reclaim cannot fund that request. No private fallback
on a failed shared grant.

## Breaking changes and preserved contracts

These are target responsibilities. The left column names implementation
starting points. Remove redundant ownership paths and compatibility aliases.
Keep independently useful mechanisms behind the smallest applicable contract.

| Existing code | Target |
| --- | --- |
| `ResourceGovernor` | Delete the controller. Derive a `ResourcePlan` from limits and measurements. Recompute on change. Apply actual limit changes through the resource owner. |
| `EngineResourceGovernor`, `EngineMemoryGovernor` | Collapse into `EngineResources`, holding the plan, domain bindings and model leases. Engines consume delegated capacity. |
| `ProcessMemoryManager`, `ServerMemoryAuthorities`, `MemoryAuthorityProvider` | Build `ResourceManager` around existing identity, transaction and limit machinery. Absorb the serving registry of authorities. Keep domain resolution internal where needed. Share the actual ledgers across compatible loads. |
| `MemoryGovernor`, `LedgerGovernor` | Rename the memory grant contract to `MemoryAuthority` and the default implementation to `MemoryLedger`. These implement the manager's memory decisions. |
| `HostGovernor`, `HostLeaseGovernor` | Fold host RAM arbitration into the memory implementation. Remove the separate adapter. Preserve priorities, tickets, cancellation, timeout, whole-allocation returns and pressure protocol conformance. |
| `HostAdmission` | Rename to `ConcurrencyLimiter`. Retain optional fail-fast call permits and safe limit reduction. No memory or fairness guarantee. |

Expose immediate `try_acquire` and optional cancellable `acquire` against
the same books. An allocator callback cannot wait for reclaim, call IPC or
run application policy under locks. A scheduler may await a ticket outside
those locks. Cancellation racing a grant must leave exactly one owner or
return the grant. Preserve atomicity across related limits and alias domains.
Report planned, reserved, resident, reusable, pending and returned bytes
separately.

Keep the low-dependency memory contracts independent of scheduling and
serving. No universal resource enum, mandatory async executor or new
coordination crate is needed. Migrate affected callers, bindings, ABI
versions, diagnostics, docs and protocol mappings together. Physical crate
names can follow dependency boundaries.

## Prove the design offline

**The interruption test.** Application policy decides to stop playback. The engine decides which work actually committed.

```mermaid
sequenceDiagram
  participant App as Voice app
  participant Host as Model Host
  participant E as Engine
  participant Sink as Playback
  App->>Host: Open recognition and submit speech
  Host->>E: Drive recognition, generation and synthesis
  E-->>Host: Committed phrase and audio
  Host-->>App: Bounded audio event
  App->>Sink: Play once
  App->>Host: New speech interrupts the reply
  App->>Sink: Stop queued playback
  Host->>E: Cancel outstanding reply work
  E-->>Host: Actual committed cut and pending uses
  Host-->>App: Report cut and resume eligible recognition
  Note over App,Sink: Already audible output remains external
```

Build a standalone Rust consumer of the public hosting API. Use three local
packages and a prerecorded PCM trace. Make the playback sink controllably
slow. No HTTP listener, private driver access, network calls or microphone
permission should be needed.

```text
PCM → recognition → language generation → speech synthesis → bounded sink
         |                    |                   |
         +--------------------+-------------------+
                  common admission and budgets
```

1. Compare one turn with direct execution. Check that clip-only recognition
   fails a live-caption request before consuming audio.
2. Keep the microphone stream open but idle. Start a long prompt, inject
   speech, then block playback. Bound queued bytes including held leases.
   Observe foreground latency and background progress at safe boundaries.
3. Choose a limit that fits the resident models but excludes simultaneous
   workspace peaks. Verify refusal or bounded wait followed by recovery.
   Repeat with separate hosts sharing a scope and with isolated scopes.
4. Interrupt before and after commit. The app decides which work to cancel.
   The engine reports the committed cut. Never repeat audible output. Unload
   one model, reload it and test a late completion while siblings continue.
5. Report time to first transcript, token and audio, missed deadlines, peak
   bytes per domain, actual reclamation and cancellation latency. Separate
   fixtures from physical-device runs and speech quality claims.

First validate this in process and retain the separate custom-server test.
A later shared process would add authenticated IPC, isolation, client
disconnect and crash recovery. Split a crate only when a real consumer
demonstrates a cost that feature selection cannot remove.

[Host scheduling](host.md) · [SDK](../SDK_DESIGN.md#several-models-in-one-application) · [Rust serving today](../../server/RUST_SERVING.md)

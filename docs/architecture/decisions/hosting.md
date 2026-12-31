# Model hosting without a server

Created `2026-12-31T06:57:18-08:00` · Last updated `2026-12-31T06:57:18-08:00`

**Decision · [#6973](https://github.com/justinchuby/nxrt/issues/6973).**
Evolve `nxrt-serving` in place. Model Host names the job of its existing
Rust `Runtime`. The public chat client and shared server memory provider
exist today. General managed SDK entry points, externally supplied scopes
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
          resource scope (authorities, limits and grants)
                /              |                \
       Model Host A       Model Host B       direct caller
         /      \              |
       ASR      LM            TTS
```

The application or broker delegates a scope before weights load. A scope
identifies who can grant capacity. A host owns the registered model
lifecycle. An execution resource group can retain compatible backing,
leases and provider owners under that authority. Sharing a budget implies
neither shared storage nor permission to read another user's history.
A host can create a local scope when none is required. A required scope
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

## Where the governors fit

The scheduler orders ready work. A governor enforces a particular resource
policy. Only a successful grant authorizes the corresponding use. Choose
one authoritative ledger for each physical budget, including when different
views share the same backing.

| Existing mechanism | Responsibility and naming guidance |
| --- | --- |
| [HostAdmission](../../../crates/nxrt-capi/src/admission.rs) | Optional concurrent-call gate. It neither reserves memory nor orders ready steps. |
| [ResourceGovernor](../../../crates/nxrt-scheduler/src/governor.rs) | Resolves and reconfigures limits and derives a hot-tier KV byte budget. This planning policy cannot grant physical bytes. Consider a narrower name only after auditing its full public surface. |
| [MemoryGovernor and LedgerGovernor](../../../crates/nxrt-memory-governor/src/lib.rs) | Authority identity, tier reservations, leases, growth, release and optional pressure handling. Keep this contract. |
| [MemoryAuthorityProvider](../../../crates/nxrt-engine/src/memory_authority.rs) | Supplies compatible device and host/disk owners. ProcessMemoryManager coordinates identity and transactions. Sharing it alone cannot enforce a shared ceiling. |
| [ServerMemoryAuthorities](../../../crates/nxrt-serving/src/state.rs) | Concrete provider already used on serving loads. Move to the host boundary and prefer SharedMemoryAuthorities when shared outside the server. Migrate users together. |
| [EngineResourceGovernor](../../../crates/nxrt-engine/src/engine/governor.rs) and EngineMemoryGovernor | Integrate the budget policy, model reservations and selected tier owners for one engine. Preserve accounting through child allocations. |
| [HostGovernor](../../../crates/nxrt-scheduler/src/pressure.rs) and [HostLeaseGovernor](../../../crates/nxrt-scheduler/src/host_lease.rs) | Host RAM pressure arbitration and its lease adapter. Host here denotes memory on the host machine. Verify that grants charge the same books before using this path. |

For example, two engines can each derive a KV target of 400 MiB while
their shared authority has only 600 MiB left. After a 400 MiB grant, the
other request must shrink legally, wait outside allocator callbacks or
receive a refusal. Allocating a second private ledger would silently admit
800 MiB. Track estimates, reservations, resident bytes, pending releases
and actual returns separately. Never charge a child twice for the same grant.

## Prove the design offline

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

[Host scheduling](host.md) · [SDK](../SDK_DESIGN.md#several-models-in-one-application) · [Rust serving today](../../RUST_SERVING.md)

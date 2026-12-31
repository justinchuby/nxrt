# Cooperative scheduling on a shared machine

Created `2026-12-30T22:32:49-08:00` · Last updated `2026-12-30T22:35:26-08:00`

**Design target.** An application can run a single graph in-process with
no host adapter. A browser or OS may know that a tab became hidden, an
audio deadline is approaching or a device budget is shrinking. Let it
supply those facts without embedding browser policy in a kernel.

```text
trusted host or broker                 application
    | constraints and grants              | intent and deadline
    v                                     v
admission and scheduling  <─────  ready workflow calls
    | bounded submissions
    v
device queues ──► completion ──► progress, reclaim and deadline reports
```

## What does a signal authorize?

| Input | Interpretation |
| --- | --- |
| Observation | Pressure, temperature or queue depth can change a cost estimate. It confers no rights. |
| Constraint | A limit or forbidden device narrows legal choices. Reject incompatible work. |
| Grant | An authority delegates a bounded resource to a scope with a generation and validity period. |
| Lifecycle request | Yield, suspend, cancel or trim requests have distinct completion conditions. |

A service authenticates clients and chooses effective priorities. A sandboxed
client cannot grant itself device access or inspect another tenant's cache.
Keep identifiers scoped to the broker. When a client exits, stop admitting work
for that scope. Retire unique resources after outstanding uses complete.
A late message from an old epoch cannot restore a revoked grant.

## A request to yield in 20 ms

Imagine an audio request arriving during chunk two of four of a background
prompt. The current device command has an estimated 35 ms left. The host
needs a useful answer now.

1. Stop submitting further background chunks. Acknowledge receipt and
   report the estimated safe boundary. Acknowledgement does not mean the
   device is idle.
2. Compare a warm CPU route for audio with waiting or migrating live state.
   Include the overlap peak. If no route can meet the deadline, report it.
3. Finish or safely abort the current chunk. Record the last committed cut.
   If chunk two committed, resume at three after validating the new grant.
   If it aborted, restart at two. Never duplicate a visible effect.

Try bounded queue depth before a migration mechanism. A host cannot preempt
an indivisible provider call by shortening an application timer. Safe
boundaries might be a completed audio frame, diffusion iteration, tile
group or token chunk. Preserve cancellation and publication contracts even
under pressure.

## A request to return memory

Two tabs have access to one authorized model. Closing the first releases
its private history after the last reader. The weights remain pinned by
the second. Summing logical model sizes would overstate reclaimed bytes.

Report requested, immediately reclaimable, pending and actually released
bytes separately. Distinguish allocator reuse from release to the driver.
Prefer idle scratch and unpinned artifacts. Then consider a recoverable
replica, migration or recomputation. Never discard a unique live version
unless the caller authorizes losing it. Revocation prevents new use and
starts drain. It does not make a live pointer safe to free.

For streaming input, bound both items and bytes, propagate backpressure
and retain credits while a consumer holds a result. Closing an input can
request a final flush. Dropping a reader may cancel the stream. Define
which outputs were already observable and wait for owner resolution.

Compare identical foreground arrival traces with the adapter disabled,
bounded submission alone and full adaptation. Record missed deadlines,
background progress, starvation, energy and actual released bytes. Prefer
the simplest policy that meets the objective.

[Streaming workflow](../STREAMING_WORKFLOW.md) ·
[Resource limits](../RESOURCE_LIMITS.md) ·
[Next decision](placement.md) · [Index](README.md)

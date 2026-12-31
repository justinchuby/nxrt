# 4 · Two loops of development

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-30T22:35:26-08:00`

A stable contract makes a local optimization possible. A contract held fixed
forever can make a better design impossible.

Suppose every attention implementation must expose its entire history as a
dense tensor after every call. An agent can optimize the copy. Another can
avoid a temporary allocation. Neither can remove the obligation to produce
that tensor when a caller can inspect it. A backend that naturally stores
history in pages may spend much of its time satisfying the interface.

This is a question about what callers actually need. Some need the explicit
tensor. Others only need to pass a valid successor to the next operation.
The architect has to decide which of those obligations the interface should impose.

## The inner loop changes the implementation

```text
fixed contract → hypothesis → candidate → local checks → system evaluation
                       ↑                                      |
                       └──── evidence, rejection or adoption ──┘
```

Give an agent a bounded change, a baseline, a resource budget and a testable
claim. It can investigate freely inside that boundary. Retain a short record
of the mechanism, measurement and failed alternatives. Re-evaluate combined
changes against the current baseline. Two agents may independently remove
the same bottleneck or compete for the same worker threads.

## The outer loop changes the search space

```text
repeated limitation → identify the obligation → propose a new boundary
         ↑                                                |
         └──── review workloads, migration and evidence ───┘
```

Escalate when multiple implementations work around the same restriction,
when a correctness rule cannot be stated locally, or when a plausible design
is excluded by the interface. First ask whether the limitation follows from
user-visible semantics. Then compare alternate boundaries on more than the
workload that exposed it.

For attention, an opaque state value can preserve logical history while
allowing different physical layouts. The new boundary must still specify
initialization, old readers, failure, sharing and explicit export. Without
those obligations, moving complexity behind an opaque handle merely hides it.

## Who can change the rules?

The agent proposing an implementation should not unilaterally relax its
acceptance criteria. Changes to contracts, evaluation or supported behavior
need separate review, evidence from affected consumers and a clear decision
about migration. People own the product goals and the trade-offs they accept.
Agents can also propose and test architectural changes under that process.

Part II applies these ideas to NXRT. Its value to a user must stand on the
quality of the inference it delivers, regardless of who wrote the code.

[Contents](README.md) · [Next — One model, many executions](05-portability.md)

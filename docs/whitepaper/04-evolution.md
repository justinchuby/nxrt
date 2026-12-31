# 4 · Designing the optimizer

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-30T22:46:36-08:00`

Suppose we give a hundred agents the same profiler trace. If all of them
rewrite the hottest loop, we have bought a hundred attempts at one idea.
Who is looking for a way to stop calling that loop?

## The development process is a search policy

For NXRT, one useful description of a development round is

$$
S_t=(P_t,A_t,C_t,E_t,H_t,B_t),\qquad a_t\sim\pi(\cdot\mid S_t).
$$

$P_t$ is the integrated program. $A_t$ and $C_t$ describe its architecture
and contracts. $E_t$ is the evaluator, including workloads and reference
implementations. $H_t$ is the evidence we have accumulated, including failed
attempts. $B_t$ is the remaining budget of compute, hardware access and
human attention. The policy $\pi$ chooses the next action $a_t$. An agent
system implements that policy every time it assigns work.

An action might change code, run an experiment, challenge an explanation
or propose a new contract. The outcome updates the state. **A rejected
patch can advance the search even when the program stays exactly the same.**
It does so only if the next agent can discover what was learned.

## What should we reward an agent system for?

[Chapter 1](01-search.md) gave the program a cost $J$. Now hold the product
goals and the evaluation protocol fixed. Compare two development policies
given the same starting point and budget $B$. One possible score is

$$
V_B(\pi)=\mathbb E\left[J(P_0)-J(P_B^\pi)\right].
$$

Here $P_B^\pi$ is the feasible, integrated program we can ship when the
budget runs out. If no proposal survives, we keep $P_0$. Repeat the trial
to account for variation in agent decisions and measurements. Charge the
budget for rejected attempts, hardware time, review and integration.

A team that deletes a troublesome cache in one patch can beat a team that
merges fifty optimizations. A team that writes a decisive test today may
only win next month. **The time horizon we choose determines whether the
optimizer gets credit for making future work easier.**

Consider where to spend the next hour of work.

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

For example, hold the dense interface fixed and give one agent the job of
reducing temporary allocations. Give another the job of constructing a
workload where retaining the new buffer hurts a concurrent model. Give
both the same baseline, resource budget and success criteria.

Each can investigate freely inside that boundary. Retain a short record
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

## What an agent should leave behind

For the attention example, a useful handoff might fit in a few lines.

> **Claim.** We can remove the dense export on the ordinary decode path.
>
> **Invariant.** A reader holding the previous state sees the same history
> after a failed append.
>
> **Discriminating test.** Fork two readers, force an allocation failure
> during one append, then resume both and compare with the reference.
>
> **Decision.** If the old reader changes, reject the implementation. If
> the history is correct but export still dominates, identify the caller
> that requires it before writing another copy kernel.

This is a proposed experiment. The [CPU dispatch investigation](09-evidence.md)
shows why the distinction between a claim and an observation matters in
practice. A change saved instructions while the very calculation credited
for the saving became more expensive.

A system that remembers only merged patches would teach the next agent
to repeat the explanation. A system that retains the counterexample can
teach it to ask a better question.

## Who can change the rules?

The agent proposing an implementation should not unilaterally relax its
acceptance criteria. Changes to contracts, evaluation or supported behavior
need separate review, evidence from affected consumers and a clear decision
about migration. People own the product goals and the trade-offs they accept.
Agents can also propose and test architectural changes under that process.

One practical test for the agent system is to give a fresh agent the
repository tomorrow. Can it explain what must stay true, reproduce the
last decision and name an experiment that might overturn it?

Part II applies these ideas to NXRT. Its value to a user must stand on the
quality of the inference it delivers, regardless of who wrote the code.

[Contents](README.md) · [Next — One model, many executions](05-portability.md)

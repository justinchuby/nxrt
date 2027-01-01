# 4 · Designing the optimizer

Created `2026-12-30T22:27:37-08:00` · Last updated `2027-01-01T08:16:08-08:00`

Suppose we give a hundred agents the same profiler trace. If all of them
rewrite the hottest loop, we have bought a hundred attempts at one idea.
Who is looking for a way to stop calling that loop?

## Two loops of development

A stable contract lets many agents work independently. It can also rule
out the best solution. The question connecting the two loops is whether
the cost comes from the implementation or from a promise every implementation
must keep.

```mermaid
flowchart TB
  G["Product goals and observable behavior"] --> A
  subgraph Outer["Outer loop · Evolve the architecture"]
    A["Define boundaries, contracts and invariants"]
    subgraph Inner["Inner loop · Improve the implementation"]
      B["Observe the integrated baseline"] --> H["Identify a bottleneck and form a hypothesis"]
      H --> C["Implement a candidate"]
      C --> V["Check invariants and evaluate the system"]
      V --> D{"Adopt the change?"}
      D -->|yes| P["Update the baseline"]
      D -->|no| R["Keep the baseline and record why"]
      P --> B
      R --> H
    end
    A --> B
    V -. repeated structural limit .-> L["Identify the obligation that forces the cost"]
    L --> Q["Review proposed boundary,<br/>consumer evidence and migration"]
    Q --> J{"Change the contract?"}
    J -->|approved| A
    J -->|declined| H
  end
  style Inner fill:#dcecff,fill-opacity:0.35,stroke:#5986b7
```

A failed experiment can send the agent back to its hypothesis. Repeated
failures for the same structural reason can justify a design review.
Only an approved change alters what the next round may assume.

## The inner loop changes the implementation

Consider a text generator. Its attention mechanism reuses information
from earlier tokens. Suppose its interface requires returning the entire
history as one dense array after every call. An agent can optimize the copy. Another can
avoid a temporary allocation. Neither can remove the obligation to produce
that tensor when a caller can inspect it. A backend that naturally stores
history in pages may spend much of its time satisfying the interface.

This is a question about what callers actually need. Some need the explicit
tensor. Others only need to pass a valid successor to the next operation.
Which of those obligations should the interface impose?

To test the inner loop, hold the dense interface fixed and ask one agent
to reduce temporary allocations. Give another the job of constructing a
workload where retaining the new buffer hurts a concurrent model. Give
both the same baseline, resource budget and success criteria.

Each can investigate freely inside that boundary. Retain a short record
of the mechanism, measurement and failed alternatives. Re-evaluate combined
changes against the current baseline. Two agents may independently remove
the same bottleneck or compete for the same worker threads.

## The outer loop changes the search space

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

This is a proposed experiment. Its value to the next agent depends on
recording what actually happened. Did the copy disappear? Did time move
to a different operation? A rejected explanation can narrow the next
search even when we keep the patch. [Chapter 9](09-evidence.md) returns
to this distinction with measurements from a CPU dispatch change.

## The development process is a search policy

We can now describe both loops in the same terms. At round $t$, what
does the team know, and how does it choose the next action?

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
given the same starting point and budget $B$. The primary outcome is
the expected reduction in the cost of the integrated program.

$$
V_B(\pi)=\mathbb E\left[J(P_0)-J(P_B^\pi)\right].
$$

Here $P_B^\pi$ is the feasible, integrated program we can ship when the
budget runs out. If no proposal survives, we keep $P_0$. Repeat the trial
to account for variation in agent decisions and measurements. Charge the
budget for contract authoring, rejected attempts, hardware time, review,
integration and repairs within a predefined observation window.

A patch can be split into ten without changing the program. Its score
must stay the same if the delivered result and cost of getting there
are unchanged. Use patch counts to study the process. Measure the result
on independent workloads with the same objective for both teams, even
if one team changes its internal architecture. When the objectives have
no agreed exchange rate, report the changes side by side.

A team that deletes a troublesome cache in one patch can beat a team that
merges fifty optimizations. A team that writes a decisive test today may
only win next month. **The time horizon we choose determines whether the
optimizer gets credit for making future work easier.**

### Improving the optimizer itself

What if the next experiment changes how agents work together? Compare
two teams from the same baseline under the same budget. One spends every
attempt on a faster kernel. The other reserves an agent to look for inputs
that break the fastest candidate.

```mermaid
flowchart TD
  G["Fixed product goals, evaluation protocol and budget"] --> A["Development policy"]
  A --> P["Plan experiments"]
  P --> I["Implement alternatives"]
  I --> E["Verify and measure"]
  E --> S["Review the integrated program"]
  S --> U["Product outcome<br/>Ship the accepted improvements"]
  S --> M["Search outcome<br/>Compare improvement at equal cost"]
  E -. failures and resource costs .-> M
  M --> D["Revise task allocation, tools or review policy"]
  D --> A
```

The second team may merge fewer changes and still win by finding a
regression before release. Count the cost of that investigation and score
both teams on the integrated result. The evaluator stays fixed during the
comparison.

## Who can change the rules?

The agent proposing an implementation should not unilaterally relax its
acceptance criteria. Changes to contracts, evaluation or supported behavior
need separate review, evidence from affected consumers and a clear decision
about migration. People own the product goals and the trade-offs they accept.
Agents can also propose and test architectural changes under that process.

One practical test for the agent system is to give a fresh agent the
repository tomorrow. Can it explain what must stay true, reproduce the
last decision and name an experiment that might overturn it?

So far we have treated the program as the object of a search. What
happens when the program we build must itself choose among implementations
every time a request arrives? That is the design problem of Part II.

[Optional extension A · Software as a cache of intelligence](extension-a-intelligence.md)

[Contents](README.md) · [Next — One model, many executions](05-portability.md)

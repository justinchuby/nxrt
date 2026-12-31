# 1 · What are we optimizing?

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-31T07:43:06-08:00`

On Friday evening, you ask three agents to make the same model run faster
on a laptop. By Monday, one has rewritten a matrix kernel,
one has cached its inputs, and one has moved half the work into model load.
Each reports a faster benchmark.

Which changes should we keep?

The first may mishandle an uncommon input shape. The second may keep a
previous user's data alive. The third may be an excellent trade for a server
and a terrible one for a tool that runs once and exits. Even if each change
is sound in isolation, two of them may compete for the same memory.

As the cost of producing candidates falls, the ability to answer this
question becomes a larger part of the work.

## Software engineering as a constrained optimization problem

**Three proposals, one shipping decision.** The architect defines what
must hold and which trade-offs matter. The agents can explore independently.
The evaluator tests the program people would actually run, including
interactions between changes. Measure speed and memory alongside
compatibility, complexity and performance on unfamiliar workloads.

```mermaid
flowchart TD
  H["Human architect and product goals"] --> F["Architecture, contracts and invariants"]
  F --> M["Workloads and metrics"]
  M --> O["Agent system as optimizer"]
  O --> K["Agent A<br/>Kernel algorithm"]
  O --> B["Agent B<br/>Memory reuse"]
  O --> S["Agent C<br/>Model loading"]
  K --> P["Candidate program"]
  B --> P
  S --> P
  P --> V["Check contracts and correctness"]
  V -->|passes| E["Measure cost and test<br/>generalization"]
  V -->|counterexample| T["Evidence for the next experiment"]
  E -->|findings| T
  T --> O
  E -->|reviewed improvement| R["New integrated baseline"]
```

Imagine a slider for every decision we could revisit. One chooses a tile
size. Another swaps a dense array for a page table. A third deletes a
cache and all the code that keeps it coherent. The last two sliders can
change which other sliders even exist.

Write $P$ for one complete program, including its algorithms, data
structures, configuration and dispatch rules. Let $\mathcal{P}(A)$ be the
programs expressible within architecture $A$. A workload $w$ includes
the model, inputs, device, competing work and lifetime of the application.
One laptop request and a million server requests describe different
workloads, even with identical model files.

First draw the boundary of the **feasible set**. Each contract $C_i$ has a
domain $D_i$ in which it applies.

$$
\mathcal{F}(A,C) =
\{P \in \mathcal{P}(A) \mid
\forall i,\ \forall w \in D_i,\ C_i(P,w)\}.
$$

If the new kernel gives the wrong answer for one supported shape, it
falls outside this set. So does the cache that leaks data across users.
A workload can be too rare to affect a benchmark average and still have
the power to disqualify a program.

Now we can ask which feasible programs we prefer. For a deployment with
explicit priorities, one possible **objective function** is

$$
P^\star \in \arg\min_{P\in\mathcal{F}(A,C)} J(P),\qquad J(P) =
\mathbb E_{w\sim\mathcal D}\,\ell(P,w)
+\lambda R_A(P).
$$

Here $\mathcal D$ represents the mix of work we expect users to bring.
For example, a product team might choose

$$
\ell(P,w)=
\alpha\frac{T(P,w)}{T_0(w)}
+\beta\frac{M(P,w)}{M_0(w)}
+\gamma\frac{E(P,w)}{E_0(w)}.
$$

$T$, $M$ and $E$ measure time to complete the task, peak memory and energy.
Positive reference values put them on comparable scales. The nonnegative
weights express how much we care about each. A hard memory ceiling belongs
in $C$. Below that ceiling, saving memory may still be valuable. Required
platforms belong in $C$ too. Extending coverage to additional devices can
be a separate objective.

$R_A(P)$ represents the complexity we agree to carry forward. Think of a
layout decision that now has to be kept in sync in four crates. The
coefficient $\lambda$ asks how much immediate gain would justify that
obligation. Often we can describe the burden much more honestly than we
can price it. In that case we keep the objectives separate and compare
the [trade-offs](03-evaluation.md) directly.

## Who is the optimizer?

**A candidate can lose twice.** A contract violation excludes it immediately. A correct candidate can still lose on cost or on workloads kept out of the search.

```mermaid
flowchart TD
  A["Observe deployed behavior"] --> B["Choose a bottleneck"]
  B --> C["Agent proposes an implementation"]
  C --> D{"Invariants and contracts hold?"}
  D -->|no| C
  D -->|yes| E["Evaluate representative workloads"]
  E --> F{"Worth the complexity and regression risk?"}
  F -->|no| B
  F -->|yes| G["Review and promote"]
  G --> H["Monitor and roll back if needed"]
  H --> A
```

In machine learning, an optimizer adjusts parameters after observing a
loss. Here an agent reads a trace, changes a program, observes the result
and chooses the next experiment. Its tools include reasoning about a proof,
replacing an algorithm and deleting code. No gradient is required.

| In machine learning | In software development |
| --- | --- |
| Parameters | Kernel algorithms, memory representations and scheduling policies |
| Training signal | Correctness failures, profiles and workload measurements |
| Optimizer | Agents choosing edits and experiments from accumulated evidence |
| Regularization | Pressure to keep specializations local and remove duplicate mechanisms |
| Generalization | Behavior on unfamiliar models, devices and combinations of features |

The objective function describes what we would like to find. We never see the full
workload distribution, we cannot enumerate all programs, and our checks
give incomplete evidence of feasibility. With one GPU-hour left, the best
next action might be to **try to break the current winner**. Finding a
single counterexample could save a year of maintaining the wrong design.

## What the architect contributes

An instruction such as “speed up this model” leaves the optimizer free to
change the meaning of success. The architect must identify which behavior
must survive, which costs matter, which decisions can move independently and
which measurements will reveal a regression.

Our hypothesis is that this work compounds. Once a contract and an
independent evaluator exist, a more capable agent can revisit the same
implementation years later. The original author need never have imagined
the algorithm that wins.

The first difficult decision comes before the search begins. If a faster
implementation changes an intermediate result, how do we know whether
anybody was entitled to observe it?

[Contents](README.md) · [Next — Contracts](02-contracts.md)

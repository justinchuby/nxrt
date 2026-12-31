# 1 · The program is the search space

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-30T22:35:26-08:00`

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

## A model of development

We treat software engineering as a **constrained, multi-objective
optimization problem**. Fix an architecture A for one round of work. Let P
range over candidate implementations that can be expressed within A. For a
set of workloads and environments W, we seek improvements in

```text
maximize    (quality₁(P, W), …, qualityₙ(P, W), −complexity(P))
subject to  each required contract Cᵢ(P) holding
```

Choose the direction of each quality measure so that higher is better.
For example, use negative latency when maximizing a score. In practice we keep the
original units and report trade-offs. Several candidates may be worth keeping.

In this framing, the program is what we vary. An AI agent acts as an
optimizer. It can read a profile, form a hypothesis, search for an algorithm,
edit code, run an experiment and use the result to decide what to try next.
A commit records a candidate. A reproducible evaluation records why we
believed it was worth keeping.

| In learning systems | In this development process |
| --- | --- |
| Adjustable parameters | Algorithms, data structures, code and configuration |
| Optimizer | Agents proposing and testing changes |
| Training examples | Workloads and devices available during development |
| Validation and generalization | Independent cases and behavior on unfamiliar systems |
| Regularization | Pressure to limit coupling, exceptions and redundant mechanisms |
| Compute budget | Agent time, hardware access, experiments and review effort |

The analogy has limits. A program edit can replace an entire algorithm or
remove a subsystem. There need be no continuous parameter space, gradient or
single loss. A finite test suite gives evidence about a contract. Passing it
cannot prove arbitrary software correct.

## What the architect contributes

An instruction such as “speed up this model” leaves the optimizer free to
change the meaning of success. The architect must identify which behavior
must survive, which costs matter, which decisions can move independently and
which measurements will reveal a regression.

Our hypothesis is that this work compounds. Once a contract and an
independent evaluator exist, a more capable agent can revisit the same
implementation years later. The original author need never have imagined
the algorithm that wins.

[Contents](README.md) · [Next — Contracts](02-contracts.md)

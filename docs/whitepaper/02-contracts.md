# 2 · Contracts define the limits of autonomy

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-30T22:35:26-08:00`

Consider a projection that adds bias and then applies an activation. An agent
proposes folding all three operations into one kernel. The dimensions match,
and the return type is unchanged. Is that enough?

Suppose another consumer reads the projection before activation. Or suppose
the original graph rounds to half precision before adding the bias and the
new kernel accumulates everything in single precision. A faster kernel can
change an observable result without changing its signature.

A useful contract gives the agent a way to decide whether its change is legal.

## Three jobs for architecture

**Constrain the solution.** Specify the accepted inputs, observable results,
permitted numerical differences, effects, ownership, completion and failure
behavior. A kernel that can borrow an input for a synchronous call cannot
keep its pointer for the next request. A provider that cannot preserve the
required rounding must decline that fusion. A speedup cannot compensate
for violating either rule.

**Regularize complexity.** Two legal implementations can have very different
long-term costs. A new switch, cache, dependency or model-specific exception
gives future contributors another interaction to reason about. Ask what
existing mechanism the addition replaces, how far the decision spreads and
what the common path pays when the feature is unused. Sometimes a longer,
isolated implementation removes several fragile exceptions elsewhere.
Counting lines alone would penalize that improvement.

**Divide the search.** A shared contract lets agents replace
implementations independently without coordinating every edit.

```text
                    shared operator semantics
                    /          |           \
             CPU kernels   GPU lowering   NPU compiler
                 |              |               |
             local tests    local tests     local tests
                    \           |           /
                   integrated workload evaluation
```

If ten modules each admit a hundred choices, there are 10²⁰ combinations.
If both feasibility and value were completely separable, we could examine
a hundred choices per module independently. Real systems share caches,
bandwidth, devices and users. Contracts let us do much of the search locally.
Integration decides whether the local winners compose.

## Make the boundary useful to both sides

For the projection, the caller promises valid geometry, declared aliasing
and a workspace of the agreed size. The implementation promises the output
contract and tells the caller when storage can be reused. Inside that
boundary an agent can change packing, vector instructions, parallelism or
the entire algorithm.

Put obligations in types where possible, executable checks where necessary
and independent reference tests where semantics are subtle. Document what
remains a judgment call. The wider the freedom inside a module, the more
important it is that its contract covers behavior visible outside it.

[Contents](README.md) · [Next — Evaluation](03-evaluation.md)

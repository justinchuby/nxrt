# 2 · Contracts define the limits of autonomy

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-31T08:35:25-08:00`

Consider a projection that adds bias and then applies an activation. An agent
proposes folding all three operations into one kernel. The dimensions match,
and the return type is unchanged. Is that enough?

Suppose another consumer reads the projection before activation. Or suppose
the original graph rounds to half precision before adding the bias and the
new kernel accumulates everything in single precision. A faster kernel can
change an observable result without changing its signature.

## Specify the invariant before choosing the interface

An **invariant** says what must remain true across every legal replacement.
Here, every live consumer must still observe the value it was promised,
including any required intermediate rounding. A **contract** assigns the
work of preserving that invariant to specific parties.

| Party | Obligation in this fusion |
| --- | --- |
| Graph matcher | Establish which intermediate values escape the proposed region. |
| Provider | Preserve every required output and rounding point, or decline the fusion. |
| Planner | Retain a legal execution path when the provider declines. |
| Evaluator | Compare against the unfused graph with a second consumer and with values near a rounding boundary. |

“Always materialize the intermediate” would also protect the second reader.
It would force a memory write even when the reader disappears. **Every
unnecessary promise removes a legal optimization from the search space.**

## Three jobs for architecture

**Constrain the solution.** Specify the accepted inputs, observable results,
permitted numerical differences, effects, ownership, completion and failure
behavior. A kernel that can borrow an input for a synchronous call cannot
keep its pointer for the next request. A provider that cannot preserve the
required rounding must decline that fusion. A speedup cannot compensate
for violating either rule.

**Regularize complexity.** A dependency rule can exclude a solution
outright. Architecture also acts as a regularizer among the solutions that
remain. If a provider can register a new kernel locally, that path is cheap
to take. If a special case in the shared scheduler requires every provider
to justify its behavior, that path is expensive. This is one way to give
$R_A(P)$ practical force without pretending to measure complexity precisely.

Two legal implementations can have very different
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

## What decision would disappear?

Ask three agents to prevent a model from exhausting memory. One adds a
budget check to the loader. Another adds a controller to the engine. A
third protects the server. Every patch can pass its own tests while two
models spend the same last gigabyte. Each check saw the same free memory.

**Every authority must own a distinct decision. Every resource must have
a clear owner. Every abstraction must justify its existence.**

Ask what decision a proposed object owns, which invariant it protects
and what capability would disappear if an existing owner took its place.
This is one way to regularize the search for better software. Count
independent places that can grant the same capacity. A smaller class
count alone tells us little.

When models share memory, many callers may estimate demand. One authority must account for the contested bytes.
The scheduler can choose a different caller without changing that fact.
A test that races two requests against one budget protects this boundary
even if every implementation behind it changes.

## Would the contract notice a broken implementation?

An agent proposes evicting an idle model to make room for another. A
pinned model must stay resident. The checker reports success. Before
accepting the change, deliberately let the scheduler evict a pinned model.
If the checker still reports success, what did we learn?

In one real check, the property named *pinned stays resident* tested
whether a service counter was nonnegative. Every legal counter value
passed, including the one after a mistaken eviction. The useful question
spans two states. Which pinned models were resident before the action,
and are all of them still resident afterwards?

```text
Intended guarantee ──► state transitions ──► check bounded interleavings
                              │                         │
                         remove a guard            expect success
                              ↓
                    require a counterexample
                              ↓
                  replay the concrete scenario
                              ↓
                fix the contract or implementation
```

TLA+ lets us describe these choices while leaving the scheduling algorithm
open. A model checker can try every allowed choice within small bounds.
An implementation still has to demonstrate how its observable actions map
to the model. An independent trace checker can reject a release that came
too early, even if a particular run happened to return the right number.

This adds a second test to the agent's loop. A candidate must satisfy the
contract. The contract must also reject a known bad candidate. Otherwise
an optimizer can improve the score by finding a gap in the evaluation.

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

Now suppose two implementations keep every promise. One starts quickly.
The other spends longer preparing and runs faster thereafter. Which
should the agent submit?

[Contents](README.md) · [Next — Evaluation](03-evaluation.md)

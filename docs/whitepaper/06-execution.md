# 6 · The cost of a prepared call

Created `2026-12-30T22:27:37-08:00` · Last updated `2027-01-01T08:16:08-08:00`

Imagine hand-writing the inner loop of a model. The weights are already
packed. The buffer offsets are known. The loop calls a handful of tuned
kernels. A general runtime should be able to approach that cost when it
has the same information.

**Compile what is stable. Bind what changes.** The interesting question is
how much work can safely leave the repeated call.

## Give the backend room

NXRT separates reusable [recognition](../architecture/IR_PATTERNS.md) from
[provider-owned optimization](../architecture/FUSION.md). A match can
establish what a group of operations means without changing the graph.
One EP may recognize a projection and call a library with a fused activation.
Another may leave the operations separate to preserve a visible intermediate.

```text
portable graph → required validation → eligible region
                                           |
                     recognition, optional rewrites, kernel choices
                                           |
                               prepared executable
                                 /             \
                       call A bindings      call B bindings
```

An operator describes computation. A kernel implements it. A configuration
selects a packing strategy, tile size or worker count. A different vector
instruction rarely justifies a new operator. Likewise, an EP can compile
a whole region without naming every possible fusion in the shared graph.

Consider `MatMul → Add → SiLU`. One provider dispatches the three operations
separately. A second writes a typed fused call into its private graph. A
third keeps the same graph and binds the three-node region directly to a
handwritten kernel. A fourth compiles a partition. All four owe a second
reader of the sum its original value. An implementation that cannot produce
it must choose a smaller region or decline.

**The region is the unit we optimize. A private operator is one way to
represent it.** Inspect the [actual dispatch](../architecture/FUSION.md#choose-how-to-execute-a-region)
before counting a fusion as a win.

We borrow three ideas from compiler design. Lower progressively. Check that
the final implementation is legal even when optional rewrites decline.
Plan storage after understanding which values must remain visible. A shared
JIT, intermediate language for loops or scheduling DSL would need to justify
its cost independently. A sequence of calls to handwritten kernels is a
perfectly useful compilation result.

## When does preparation pay off?

**Which work repeats?** Each call pays for binding and execution. A cache hit avoids the preparation cost only while its assumptions hold.

```mermaid
flowchart TD
  A["New request"] --> G{"Compatible prepared work?"}
  G -->|hit| B["Bind current inputs and outputs"]
  G -->|miss| P["Prepare and validate"]
  P --> B
  B --> E["Execute and observe completion"]
  E --> R["Retain eligible work within budget"]
  R -. later request .-> G
```

**Measured on one CPU workload.** The [decoder experiment](../benchmarks/decoder-plans.md)
compared one dynamic session with two specialized sessions prepared from
the same graph. Build `d72e66334` ran SmolLM2-135M on an M5 Ultra with
a 32-token prompt and 16 greedy output tokens.

| Plan | Cold preparation | Cold completion | Warm tokens/s (range) |
| --- | ---: | ---: | ---: |
| Dynamic | 132 ms | 273 ms | 168 (103–185) |
| Specialized | 152 ms | 285 ms | 189 (181–190) |

Median cold completion favored the single session by 12 ms.
The specialized pair had higher median warm throughput, with overlapping
ranges. Both observations concern six fresh processes per case on a shared
host. They give us a reason to measure the application's expected reuse
before choosing a default.

Cold completion includes loading, preparation and generation through the
last token. The experiment totaled those phases **within each trial**
before taking the median. Warm throughput includes prefill and comes from
a later invocation after a second build in the same process. File caches
were uncontrolled. The report gives ranges for warm throughput only.

On CPU, further preparation could move invariant checks and slot binding
out of the per-node loop. Measure worker synchronization separately. GPU
capture can reduce host launches but may pin addresses. Both paths need
guards and safe retirement. Cache compatible artifacts on demand, or ship
targeted ahead-of-time variants. A mismatch should trigger an authorized
alternative or a precise refusal.

## The same question on different accelerators

A four-bit checkpoint tells us how the publisher stored weights. It cannot
tell us whether an Apple Neural Engine program reads four-bit values or
expands them before execution. A CUDA allocation trace can show that
physical handles are reused while the driver still remaps their addresses
on every step. In both cases, a claim about one layer is a poor proxy for
the work at the next. Probe the actual route and count the conversions,
transfers and waits that the user pays for.

[Technical note · Region selection, replay and provider experiments](../architecture/decisions/execution.md)

[Optional extension B · When can the runtime disappear?](extension-b-deployment.md)

[Contents](README.md) · [Next — State](07-state.md)

# 6 · The cost of a prepared call

Created `2026-12-30T22:27:37-08:00` · Last updated `2027-01-01T08:23:20-08:00`

Imagine writing a model's inner loop by hand. You would probably pack the
weights once and work out where each buffer goes before entering the loop.
With those decisions out of the way, the loop might consist of a handful
of calls to tuned kernels.

To see how close a general runtime can come to that cost, follow one
expression from the graph to the calls that execute it.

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

Changing the tile size or worker count usually requires only a different
kernel configuration. Even a change of vector instruction set can leave
the operator's meaning and its place in the graph untouched.

Consider `MatMul → Add → SiLU`. If another part of the graph reads the
sum, a fused kernel that returns only the activation would silently lose
an output. The provider can shrink the region or keep the original three
calls. Where fusion is legal, it can record a typed private operator, bind
the region directly to a handwritten kernel, or hand the partition to a
compiler.

NXRT lets the provider optimize the whole region. To see whether a private
operator saved any work, inspect the [actual
dispatch](../architecture/FUSION.md#choose-how-to-execute-a-region). A
single node can still launch three kernels.

A provider can lower the region in stages. Once it knows which
intermediate values callers can observe, it can plan storage for them. The
final plan must remain legal even if every optional rewrite declines. For
a backend with good handwritten kernels, compilation can end with a
sequence of calls to those kernels. Introducing a shared JIT or a language
for scheduling loops would need a measurable benefit beyond that baseline.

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

# Extension A · Software as a cache of intelligence

Created `2027-01-01T08:16:08-08:00` · Last updated `2027-01-01T08:16:08-08:00`

*Optional reading after [Part I](04-evolution.md). A thought experiment about
what an optimizer leaves behind.*

> Code is a cache layer for neural nets.

A compiler engineer offered this observation in a conversation about a
robot hand spinning a pen. Imagine paying for the most capable reasoning
model available to find a way to keep the pen aloft. How often should we
pay for that reasoning again? Every second? Every revolution? Every time
the pen slips?

In a [December 28 update](https://github.com/Trinkle23897/beating-neural-nets/blob/main/beating-neural-nets.en.md),
Jiayi Weng reports that an agent found a 365-byte Python controller in
Unitree's simulated hand environment. It caught a falling pen and sustained
a minute of spinning in 89.2% of trials. With a 10% thicker pen, the reported
rate fell to 85%. These are the author's simulation results. The byte count
describes the controller alone. It excludes the search, interpreter and
simulator. Physical deployment remains a separate question.

The thicker pen is the interesting part. The controller survived a change
in its input. How far can that change go before we need to think again?

## What did we save?

Memoizing an answer saves the work of solving the same instance again.
A program can preserve a **method** across instances the search never saw.
The hand still has to react to each new observation. It can do so without
asking the model that discovered the method for its next move.

```mermaid
flowchart TD
  Q["A family of problems"] --> N["Neural search"]
  N --> V["Test a candidate against the contract"]
  V -->|counterexample| N
  V -->|accepted for a domain| P["Program and validity conditions"]
  P --> A["Input A → answer A"]
  P --> B["Input B → answer B"]
  P --> C["New input → check assumptions"]
  C -->|inside| D["Execute the same method"]
  C -->|outside| F["Use a safe alternative or reopen search"]
```

A smaller neural policy learned from a teacher is one possible artifact.
Program synthesis can instead yield a symbolic controller, a numerical
formula or a search procedure. A sufficiently stable procedure might later
be realized as a circuit. Each representation has different costs, and
each change needs evidence. For a robot, the fallback may be to stop
safely. Waiting for an agent to invent a better grip mid-fall is a poor
recovery plan.

Consider a robot moving a tool across a room. A planner might compose
grasping, walking and navigation skills. Each controller closes a fast
feedback loop. The planner can reconsider the route if a door closes.
Reuse leaves room for intelligence at a different timescale.

```mermaid
flowchart TD
  P["Plan a task"] --> G["Grasp controller"]
  P --> W["Walking controller"]
  P --> N["Navigation policy"]
  G --> R["Robot and environment"]
  W --> R
  N --> R
  R --> S["Observe and check limits"]
  S -->|within bounds| C["Continue active skill"]
  C --> R
  S -->|outside bounds| H["Safe hold and reassess"]
  H --> P
```

## The break-even point

Compare two ways to serve the same task at the required quality. Use a
single cost unit, such as joules over a deployment lifetime. Let $N$ count
valid uses before the solution expires. Let $C_{\mathrm{build}}$ include
search, failed candidates, verification and distribution. Charge each
execution for its guards and any remaining inference.

$$
C_{\mathrm{direct}}(N) = N C_{\mathrm{neural}},
\qquad
C_{\mathrm{cached}}(N) = C_{\mathrm{build}} + N C_{\mathrm{exec}}.
$$

If $C_{\mathrm{neural}} > C_{\mathrm{exec}}$, caching wins when

$$
N > \frac{C_{\mathrm{build}}}
         {C_{\mathrm{neural}} - C_{\mathrm{exec}}}.
$$

Suppose discovery costs 900 units and each use falls from 10 units to 1.
At 100 uses the two routes tie. The 101st pays for the search. If the
environment changes after 30 uses, we spent 930 units to avoid spending
300. If execution costs as much as direct inference, no amount of reuse
recovers a positive build cost under this model.

Cheaper intelligence can move both sides of the inequality. Cheaper
search makes more specialized programs worth writing. Cheaper direct
inference can make some of them uneconomical. The answer depends on which
price falls faster and how long the solution remains valid.

## What a compiler can promise

Consider an agent searching for a matrix multiplication kernel. It can try
register blocking, tile geometry, instruction schedules, fusion and scratch
layouts against a target device. After checking the numerical contract
and benchmarking on held-out shapes, an ordinary compiler can turn the
winner into a binary. The optimizer that found the schedule need never
ship to the customer.

```mermaid
flowchart TD
  S["Matrix semantics + device + shape range"] --> A["Agent proposes a schedule"]
  A --> K["Compile candidate kernel"]
  K --> T["Check numerical bounds, memory and held-out shapes"]
  T -->|failure or regression| A
  T -->|accepted| B["Distribute guarded machine code"]
  B --> R["Repeated calls on conventional hardware"]
  R -->|new workload evidence| S
```

There is an important boundary here. Compiling a neural controller into
machine code can remove the graph interpreter while still evaluating the
network on every observation. Replacing it with a short algorithm changes
the solution to the task. A compiler owes the caller the specified model
semantics. A replacement controller needs a task-level contract and new
evidence about success, safety and generalization. An optimizer authorized
only to lower the network cannot quietly make the second trade.

The distinction changes what an agent is free to search.

| Search space | What the agent may change | What must be tested |
| --- | --- | --- |
| Kernel | Tiles, registers, instructions | Operator contract across supported shapes |
| Graph | Fusion, layout, memory reuse | Values, effects and intermediate rounding |
| Model | Precision, pruning, distillation | Agreed quality and resource envelope |
| Algorithm | A different method for the task | Task outcomes across the operating domain |
| Program | A controller or procedure implementing the method | Behavior, termination and recovery |
| Circuit | A fixed implementation of the procedure | Timing, arithmetic and interface obligations |

## A feedback loop for software engineering

[Chapter 1](01-search.md) treats code as a variable in a search. Once
accepted, that same code becomes a reusable result. In an inference engine
the relationship is unusually direct. Agents improve kernels that will
execute the models used by future agents.

```mermaid
flowchart LR
  A["Agents"] --> P["Candidate programs"]
  P --> E["Contracts and evaluation"]
  E -->|accept| R["Reusable implementation"]
  R --> I["Model inference"]
  I --> A
  E -->|reject with evidence| A
```

The cache analogy has limits. A specification can record human intent,
and a test can preserve a failure that nobody wants to repeat. Neither
should disappear when we evict a compiled binary. What we can afford to
forget is a particular solution, provided we retain enough information
to find and recognize a good one again.

[Contents](README.md) · [Extension B · When can the runtime disappear?](extension-b-deployment.md) · [Continue to Part II](05-portability.md)

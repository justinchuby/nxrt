# Extension A · Software as a cache of intelligence

Created `2027-01-01T08:16:08-08:00` · Last updated `2027-01-01T08:23:20-08:00`

*Optional reading after [Part I](04-evolution.md). A thought experiment about
what an optimizer leaves behind.*

> Code is a cache layer for neural nets.

A compiler engineer made this remark about a robot hand spinning a pen.
What caught our attention was how little of the machinery that found the
solution had to be present each time the hand caught the pen.

In a [December 28 update](https://github.com/Trinkle23897/beating-neural-nets/blob/main/beating-neural-nets.en.md),
Jiayi Weng reports that an agent found a 365-byte Python controller in
Unitree's simulated hand environment. It caught a falling pen and sustained
a minute of spinning in 89.2% of trials. With a 10% thicker pen, the reported
rate fell to 85%. These are the author's simulation results. The byte count
describes the controller alone. It excludes the search, interpreter and
simulator. Physical deployment remains a separate question.

The trial with the thicker pen tells us something the byte count can't.
The same code still worked much of the time after the geometry changed.
What, exactly, had the agent managed to save?

## What did we save?

Imagine recording the finger motions from a successful trial and playing
them back. A pen that falls a little to the left could slip through the
fingers. A controller can use the new observation to adjust the grip. In
that sense the code caches a **method** that can produce a fresh answer on
every call.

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

Now give the robot a tool to carry across a room. Halfway across, a door
swings shut. While the planner works out a new route, the fingers still
have to hold the tool. The grasp controller can keep adjusting pressure
throughout the delay.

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

Suppose a new generation of models cuts the cost of discovery in half.
With the same per-use saving, we now break even at 50 uses. But those
models might also make direct inference cheaper. Before investing in
another round of search, we need to update both prices and estimate how
long the controller will remain useful.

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

Go back to the hand and suppose its owner gives us a neural controller to
compile. Even if we eliminate the entire graph interpreter, the resulting
code still evaluates the network on each observation. To substitute a
365-byte controller we would need the owner's permission to change the
algorithm. We would also need to agree on what counts as success with
different pens and what the hand should do when it loses its grip.

The tests we owe the owner depend on how much freedom we asked for.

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

Suppose a new processor makes our winning kernel obsolete. We can discard
the binary. We will still want the input that exposed a rounding error in
an earlier candidate, along with the specification that told us which
result was right. Both will be useful on the first day of the next search.

[Contents](README.md) · [Extension B · When can the runtime disappear?](extension-b-deployment.md) · [Continue to Part II](05-portability.md)

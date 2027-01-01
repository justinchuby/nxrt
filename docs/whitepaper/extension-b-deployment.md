# Extension B · When can the runtime disappear?

Created `2027-01-01T08:16:08-08:00` · Last updated `2027-01-01T08:16:08-08:00`

*Optional reading after [Chapter 6](06-execution.md). A deployment thought
experiment building on [the economics of reuse](extension-a-intelligence.md).*

Suppose a compiler can turn every model into an excellent program. What
work is left for an inference runtime?

Consider a camera feature in a million vehicles of one design, running
for ten years. The team knows the sensor resolution, accelerator revision,
memory allocation and frame deadline. Even several days of search might
be worth a 5% energy saving. These numbers are hypothetical. Now consider
a laptop owner who downloads a model from Hugging Face, tries it twice
and deletes it. The same search could cost more than the entire useful
life of that installation.

## A model as a single call

For the camera, a build could fix kernel choices, tensor addresses within
an arena, reuse intervals, transfers, synchronization and the partition
among CPU, GPU and NPU. The deployed interface might be as small as

```c
void infer(const Input *input, Output *output);
```

The firmware can omit the general graph parser, operator registry, search
procedure and dynamic allocation for this call. It still needs the weights,
arithmetic, storage and any required device services. Interrupts and
overlapping callers must respect the arena's lifetime. A new sensor mode
can invalidate the proof.

| Decision | Bounded camera feature | Open browser or desktop |
| --- | --- | --- |
| Model and operator set | Approved with the image | User installs a new package |
| Device and software | Known SoC and tested stack | Drivers and devices can change independently |
| Inputs and deadlines | Bounded frame modes | Shapes, context and latency targets vary |
| Memory and concurrency | Reserved arena and known peers | Tabs and unrelated applications compete |
| Update and search budget | Fleet-wide validation before OTA | Cold start may allow only milliseconds |

The unit of analysis is the **feature**. An open infotainment app in
the same vehicle might belong in the right column. A desktop can also
ship a fixed speech recognizer.

## Which variables are still free?

Write $M$ for the model and observable contract, $H$ for hardware and its
software stack, $W$ for workload, and $R$ for live resources. A plan $P$
must satisfy the semantic, capacity and timing constraints in the feasible
set $\mathcal{F}$. Among feasible plans choose one minimizing the deployment
objective, such as energy per frame subject to a deadline.

$$
P^*(M,H,W,R) \in
\underset{P\in\mathcal{F}(M,H,W,R)}{\arg\min}\;
C(P;M,H,W,R).
$$

For a fixed case we can ship $P^*(M_0,H_0,W_0,R_0)$. A package with
only the model fixed leaves $P^*(M_0,H,W,R)$ to be resolved in stages.
If a single plan
must serve a range $D$ of conditions, it must remain legal throughout:

$$
P_{\mathrm{fixed}} \in
\bigcap_{(H,W,R)\in D} \mathcal{F}(M_0,H,W,R).
$$

The intersection can be empty even when each individual case has a
solution. A fast plan needs 64 MiB and finishes in 4 ms. A compact plan
needs 16 MiB and takes 9 ms. One mode grants 64 MiB with a 5 ms deadline.
Another grants 16 MiB with a 12 ms deadline. Neither plan covers both
modes. Two precompiled variants and a small selector suffice. With 16 MiB
and a 5 ms deadline, neither is legal. Report that fact before dispatch.

## Specialize in stages

This is partial evaluation applied to deployment. Each stage can use newly
available information, or retain a choice when specialization would cost
more than its expected reuse. A stage can disappear entirely.

```mermaid
flowchart TD
  A["Portable model and workflow"] -->|model facts| B["Validated graph and reusable regions"]
  B -->|hardware family| C["Target lowering and kernel candidates"]
  C -->|device and software revision| D["Prepared plans"]
  D -->|shape and workload| E["Guarded executable variants"]
  E -->|current grants and bindings| F["Admitted invocation"]
```

| Example | Build | Install or load | Request or execution |
| --- | --- | --- | --- |
| Microcontroller | Link fixed code and arena | Verify firmware | Invoke within bounds |
| Vehicle camera | Compile approved modes | Match device revision | Select validated mode |
| Mobile app | Package portable graphs | Prepare device variants | Choose shape and budget |
| Desktop or browser | Supply reusable kernels | Import a new model | Recheck guards and competing work |
| Cloud serving | Prebuild common regions | Bind workers and topology | Admit batches and coordinate devices |

**Resolve each decision as early as its assumptions allow, and as late as
its uncertainty requires.** The economic test from Extension A still
applies. Sometimes the best plan is a good existing kernel that can run
immediately.

The same portable model can therefore yield a spectrum of deployments.
The arrow describes increasing uncertainty left to the running system.

```text
fixed inputs and resources                       changing peers and demand
  linked call → AOT variants → guarded plans → dynamic placement → adaptation
```

## A system of compiled models

Imagine an OS with three workloads. The speech recognizer is fully
compiled ahead of time. A vision model ships several target variants.
A user downloads an unfamiliar decoder while both are running.

```mermaid
flowchart TD
  S["Built-in speech"] --> A["Linked call"]
  V["Built-in vision"] --> B["Select AOT variant"]
  U["Downloaded decoder"] --> C["Prepare dynamic regions"]
  A --> R["Shared admission and scheduling"]
  B --> R
  C --> R
  R --> H["CPU · GPU · NPU · memory"]
  H -->|pressure and completion| R
```

If speech needs its next audio frame processed now, which model yields
the NPU? The compiler for each model can describe resource needs and safe
stopping points. None of the three knows when the user will speak.
A system still needs an owner for that decision. It might be the OS,
a host or a small application scheduler.

In NXRT this separates provider preparation from live admission. An
accelerator binary can remain valid for years, a batch plan for a request,
and a scratch lease for one token. A lost lease need not invalidate the
binary. An incompatible driver update might. A changed selector need not
throw away an otherwise valid decoder kernel.

The [architecture note](../architecture/decisions/future.md#which-result-can-we-reuse)
turns these distinctions into a cache design and a test. The question
for a design review is precise. If we removed the next runtime decision,
who could have made it earlier, and what evidence would keep it valid?

[Contents](README.md) · [Deployment evidence](09-evidence.md) · [Continue to state](07-state.md)

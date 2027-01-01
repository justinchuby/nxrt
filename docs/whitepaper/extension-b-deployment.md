# Extension B · When can the runtime disappear?

Created `2027-01-01T08:16:08-08:00` · Last updated `2027-01-01T08:23:20-08:00`

*Optional reading after [Chapter 6](06-execution.md). A deployment thought
experiment building on [the economics of reuse](extension-a-intelligence.md).*

Imagine spending three days of compiler time to cut the energy cost of a
camera feature by 5%. Would you run the build again for another 1%?

On a fleet of a million vehicles running the same camera for ten years,
even a small saving per frame can justify days of search. A laptop owner
who downloads a model from Hugging Face might try it twice and delete it
before the compiler finishes. In the hypothetical fleet, we also know
enough about the sensor and the accelerator to do much of the work before
the first car ships.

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

The useful boundary here runs right through the dashboard. An infotainment
app that lets the driver download models faces many of the uncertainties
in the right column, even if it shares a chip with the camera.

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

Suppose the camera has two modes. At full speed it has 64 MiB and 5 ms per
frame. A low-memory mode allows 12 ms but grants only 16 MiB. We have a
fast plan that takes 4 ms in 64 MiB and a compact one that takes 9 ms in
16 MiB. Switching modes forces us to switch plans, so the intersection
above is empty for these two candidates. We can still ship both binaries
and select one when the mode changes. If the system ever offers just 16
MiB with a 5 ms deadline, the selector must report that it cannot meet the
deadline before submitting work.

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

In practice, the camera team can choose both kernels at build time and
leave a single mode check in the firmware. For the laptop owner, the
[break-even calculation](extension-a-intelligence.md#the-break-even-point)
may favor calling an existing kernel immediately.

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

Now the user starts speaking. The recognizer needs the NPU for the next
audio frame, and the decoder has work queued there. Even a perfect
compilation of each model leaves someone responsible for deciding when the
decoder should yield. The OS or application scheduler can use the resource
requirements and safe stopping points supplied by the compilers to make
that decision.

In NXRT the provider prepares the executable and the host decides when to
admit work. Suppose we return the decoder's scratch memory so that speech
can run. When the decoder resumes, it needs a fresh grant for scratch
space. Recompiling the decoder would accomplish nothing. A driver update
that invalidates the binary is a different matter.

The [architecture
note](../architecture/decisions/future.md#which-result-can-we-reuse) shows
how to test those cases independently. For the camera, we could remove
even the mode check by building firmware for a single mode. To do the same
for the decoder, we would have to know when the user was going to speak.

[Contents](README.md) · [Deployment evidence](09-evidence.md) · [Continue to state](07-state.md)

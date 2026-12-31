# 8 · Scheduling a changing machine

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-31T08:13:27-08:00`

**Design target.** The examples and timelines in this chapter describe
how coordination should work. The [current serving paths](../server/PARALLEL_SERVING.md)
depend on the selected profile. Running two models independently does
not establish safe migration under contention.

An image generator is midway through a diffusion loop when the user starts
live captions. The best implementation of a denoising step may already be
compiled. That fact alone cannot tell the machine whether to start it now.

Three decisions share the word *scheduling*.

| Decision | Owner | Example |
| --- | --- | --- |
| Which mathematical update comes next? | Algorithm or policy component | Apply the declared solver at this timestep |
| Which calls are ready and which effects may be published? | Workflow or explicit caller | Carry the next latent and honor the stop condition |
| Which ready work runs here and now? | Runtime under host policy | Admit an audio chunk before the next denoising step |

Preparing a workflow can resolve names, validate dependencies and bind
state slots. It leaves predicates, active requests and device availability
live. Portable metadata can record a required capability or a legal batching
relationship. Queue order, quotas and current free memory belong to the host
and runtime.

## Follow the resources

Suppose the user stops [the second caption](07-state.md#did-the-second-caption-commit)
while the image generator is waiting for workspace. Even if the runtime
reports an aborted turn, a submitted device command may still be reading
the buffer. The owner retains its lease through the last use. Only then
can the same bytes serve the next denoising step. A cancellation request,
a publication decision and reusable memory are three different events.

```text
image request     encoder → denoise → denoise → … → image decoder
                                ↑
                         safe boundary
                                ↓
audio request            chunk → chunk → chunk
                             |
                  shared device and memory budget
```

The conditioning tensor may still be needed after the encoder weights
become idle. The runtime can consider reclaiming those weights, waiting,
or selecting a smaller workspace variant at the next safe boundary.
Estimate the cost of waiting against repacking, transfers, synchronization
and displaced work. An indivisible device call may prevent meeting the
deadline. Report the earliest safe boundary so the host can choose another route.

The resource manager participates throughout. Preparation describes
requirements and accounts for retained artifacts. Admission checks peak
live demand. Execution borrows workspace and queues. Retirement waits for
outstanding users. A tensor can die while its mapped workspace stays useful
and charged. A compiled plan can survive the reclamation of that workspace
if its binding contract permits rebinding.

## Who owns the last free gigabyte?

**Follow one microphone stream.** Silence releases the execution opportunity. State remains charged until its owner releases it.

```mermaid
sequenceDiagram
  participant MIC as Microphone
  participant S as Scheduler
  participant M as Resource Manager
  participant E as Engine
  MIC->>S: Ready speech window
  S->>M: Request incremental workspace
  M-->>S: Granted lease
  S->>E: Run recognition
  E-->>M: Release workspace after completion
  Note over MIC,E: Idle stream retains history and bounded input
  S->>M: Request synthesis workspace
  M-->>S: Grant within the same budget
  S->>E: Run synthesis
```

A phone has room for two voice models and one large workspace. Each model
fits when tested alone. The recognizer waits for the next syllable while
the synthesizer needs that workspace to finish the previous reply. What
should a call to `transcribe` reserve while the room is silent?

Separate permission to keep a stream open, memory that must stay resident
and permission to submit the next piece of work. An open microphone
may need a small ring buffer and committed history for minutes. It can
yield an accelerator between windows. Closing the synthesizer cannot free
a weight another model still uses. The app supplies intent. A shared
Resource Manager connects otherwise independent models to the same budgets.

Imagine deleting the HTTP server. The last gigabyte is still contested.
That is why [model hosting](../architecture/decisions/hosting.md) belongs
in a reusable library. The Model Host keeps models available across calls.
The scheduler picks the next ready step. The Resource Manager can still
decline its reservation. Two models may both *plan* to use the last
gigabyte. Only one can hold an exclusive grant for it at a time.

The distinction gives us a test. Pause the speaker halfway through a
reply and let the user speak again. Can recognition make progress while
the output queue is full? Can we stop synthesis without replaying words
the user already heard? A faster kernel alone cannot answer either question.

Now change the deployment while keeping the question. **Which decisions
can we settle before the next input arrives?**

| Deployment | What can be settled early | What still needs an owner |
| --- | --- | --- |
| Fixed sound detector on a microcontroller | Kernels, buffer offsets, maximum state and schedule | Firmware supplies samples, storage, timing and reset |
| Voice assistant on a phone | Reusable plans for recognition, language and speech | Shared admission chooses who runs next and what stays resident |
| Model spanning four accelerators | Shards, local kernels and communication dependencies | Participants must agree on capacity, completion and a common state transition |

A device can have no graph interpreter in its firmware and still benefit
from NXRT's optimizer and reference tests. A cluster can compile every
kernel ahead of time and still need a live coordinator. **How much code
we can compile and how much coordination we can remove are different
questions.** These are deployment targets with different evidence requirements.

## Keep the simple case simple

A stateless classifier may run inline. It needs no streaming queue or state
store. A speech application can coordinate several independently updated
packages, each with its own workflow. The application decides what a user
interruption means. The runtime supplies cancellation, backpressure and safe
resource retirement.

To validate the design, interrupt a live workload while another model
waits for the same capacity. Check the published version, the final
device completion and the next grant independently. Repeat with a late
completion from a cancelled request.

## When the model outgrows a device

A machine can have enough aggregate memory and still spend most of its
time moving data. For a cold expert in a sparse model, compare transferring
its weights to the GPU with sending a small activation to the CPU. For a
model split across machines, account for each dependency on the path to
the next token. A pipeline can admit a larger model yet slow down one
conversation. Capacity, response time and aggregate throughput deserve
separate answers.

## Can the runtime overfit?

A coding agent has spent the last thousand tokens generating code. Its
mixture-of-experts model has repeatedly used a small set of weights. The
runtime has learned to keep them on the GPU. A tool now returns a long
compiler log. Was keeping those weights a good decision?

The answer depends on what happens next. Perhaps the same experts remain
useful. Perhaps the log activates a different set and the old copies now
crowd out the workspace needed to read it. Even with identical routes,
one transfer can serve a thousand prompt rows while the next decode step
has just one. An access count alone misses that distinction.

```text
While building the runtime              While running the model

Architecture contracts                  Model semantics and resource limits
          ↓                                          ↓
Agents propose implementations          Runtime chooses among legal plans
          ↓                                          ↓
Tests and held-out workloads            Actual routes, queueing and stalls
          ↓                                          ↓
Revise the implementation               Revise what to keep or prepare
```

Part I asked whether better benchmark numbers would survive a change
of workload. The same question returns here on a shorter clock. A runtime
can become excellent at serving the previous minute of traffic.

Suppose it predicts expert 7 and starts fetching its weights. The router
selects expert 42. The request still needs 42. The scheduler might send the token
to a CPU that already holds those weights. The prediction is useful only if the
time saved on other calls outweighs this miss, the transfer and the work
it delayed. The application should see the same answer either way.

A revealing experiment changes the task halfway through a run. Compare
a fixed plan, a bounded cache and a predictive policy under the same
memory ceiling. How long does each take to recover? Did one agent resume
faster by making another wait? The [MoE design](../architecture/decisions/moe.md)
works through the alternatives and the evidence needed to choose one.

[Technical notes · Host cooperation](../architecture/decisions/host.md) ·
[Multiple devices and offload](../architecture/decisions/placement.md)

[Fixed-target deployment](../architecture/decisions/future.md#what-would-ship-on-a-microcontroller) · [Deployment map](../architecture/RUNTIME_ARCHITECTURE.md#where-deployment-decisions-live)

[Contents](README.md) · [Next — Evidence](09-evidence.md)

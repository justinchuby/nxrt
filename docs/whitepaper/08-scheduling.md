# 8 · Scheduling a changing machine

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-30T22:35:26-08:00`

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

## Keep the simple case simple

A stateless classifier may run inline. It needs no streaming queue or state
store. A speech application can coordinate several independently updated
packages, each with its own workflow. The application decides what a user
interruption means. The runtime supplies cancellation, backpressure and safe
resource retirement.

This is the target behavior. Today's [parallel serving](../PARALLEL_SERVING.md)
depends on the profile's owner and concurrency capabilities. A system that
can run two workloads separately has yet to demonstrate that it can migrate
either one safely under contention. That requires a separate test.

## When the model outgrows a device

A machine can have enough aggregate memory and still spend most of its
time moving data. For a cold expert in a sparse model, compare transferring
its weights to the GPU with sending a small activation to the CPU. For a
model split across machines, account for each dependency on the path to
the next token. A pipeline can admit a larger model yet slow down one
conversation. Capacity, response time and aggregate throughput deserve
separate answers.

[Technical notes · Host cooperation](../architecture/decisions/host.md) ·
[Multiple devices and offload](../architecture/decisions/placement.md)

[Contents](README.md) · [Next — Evidence](09-evidence.md)

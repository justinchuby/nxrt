# How little runtime can a deployment need?

Created `2026-12-30T22:32:49-08:00` · Last updated `2026-12-31T07:32:08-08:00`

**Thought experiment.** Suppose an agent can write an excellent program
for every model and hardware becomes cheap enough to dedicate a chip to
each task. Why would anyone install a general inference engine?

Consider an appliance that recognizes one sound. Its inputs, buffer sizes,
model and hardware are fixed at manufacture. A generator could choose all
the kernels, lay out memory and emit one native function. Shipping a graph
interpreter, a discovery service and a scheduler would spend resources to
repeat choices already made. If NXRT can prepare and verify that function
and then disappear from the hot path, that is a successful deployment.

Now install a model in a browser. Two tabs want the same weights but must
keep their histories private. Audio arrives during image generation. An
OS update changes which accelerator binaries can load. Even a perfect
generator cannot know at build time which tab the user will close first.
Some owner must arbitrate access, reclaim memory and invalidate stale code.

## Put generality where uncertainty remains

**Where decisions stop moving.** A general build system can deliver a fixed component, a local library or a service that retains choices at runtime.

```mermaid
flowchart TD
  A["Model contract and evaluation cases"] --> B["Validate legal implementations"]
  B --> C["Fixed target and workload"]
  B --> D["Known device, changing workload"]
  B --> E["Shared or changing deployment"]
  C --> F["Static calls and planned storage"]
  D --> G["Prepared variants with runtime guards"]
  E --> H["Dynamic placement and admission"]
  F --> I["Check the same observable contract"]
  G --> I
  H --> I
```

| Stable facts | Useful place to settle the decision | What can remain live |
| --- | --- | --- |
| One fixed appliance | Build and validate offline | Bind I/O and report failure |
| Known device family | Distribute compatible prepared variants | Check the installed environment and choose |
| Unknown laptop | Resolve on first use and cache | Shapes, pressure and changing requests |
| Shared service | Prepare reusable component implementations | Isolation, admission, placement and recovery |

These are points on a continuum. A product can move between them without
changing what its model computes. A prepared binary is useful only while
its declared assumptions remain true. Treat implementation replacement as
a lifecycle operation. Validate compatibility, keep the old owner alive for
in-flight requests, switch new work at a safe boundary and retain a known
good rollback option.

## What would ship on a microcontroller?

**A possible build pipeline.** The firmware route can make placement and storage decisions before shipment. Other targets keep more decisions open.

```mermaid
flowchart TD
    A["Portable Program"] --> B["Semantic optimization"]
    B --> C["Target specialization"]
    C --> D["Static memory planning"]
    D --> E["Code generation"]
    E --> F["Linking and dead-code elimination"]
    F --> G["NXRT package"]
    F --> H["Native library"]
    F --> I["Standalone executable"]
    F --> J["Embedded firmware component"]
```

**Design target.** Take a fixed audio detector that processes one frame at
a time. Bound the accepted shapes, state, alignment, arithmetic and target
instructions. Specialize the graph offline and link only the required
kernels and constants. A possible firmware boundary is shown below.

```text
build machine   graph + target limits → verify and specialize → object + memory map
firmware        init(state) → step(frame, state, scratch, output) → status
                              reset(state) between independent streams
```

Firmware owns I/O, timing and storage. Validate the peak overlap of live
buffers, stack, persistent state and DMA staging against SRAM, and code
plus constants against flash. A shared arena needs proof that its users
cannot overlap. An interrupt can invalidate a schedule that was safe in a
single loop. Either serialize those users or budget independent storage.
If the bounds cannot be proved, reject this target or explicitly choose a
deployment with dynamic checks. Never silently drop required behavior.

The [minimal CPU build](../MINIMAL_BUILD.md) prunes operators. A cached EP
artifact still needs a compatible loader. A standalone linked function
goes further. Demonstrate one on the target with a linker map, measured
stack and timing, reference output and state traces, reset and invalid-input
tests. Check for unintended allocation, graph parsing, discovery and
scheduler dependencies. Report any required device libraries. The goal is
to remove general runtime work that the build already settled.

## What survives another generation of implementations?

1. **Verification.** Preserve independent numerical references, state
   transitions and failure cases so a new kernel has something to beat.
2. **Explanation and replay.** Record source identities, bound assumptions,
   plan decisions, environment and clocks. A reproduction may need synthetic
   or authorized inputs. A trace should not silently retain private prompts.
3. **Specialization.** Move decisions earlier where their inputs are stable.
   A smaller deployment should be able to omit unused mechanisms.
4. **Experimentation.** Let agents compare alternatives under explicit
   budgets. Separate the change being judged from changes to the judge.
5. **Lifecycle.** Track artifact provenance, version compatibility, update,
   invalidation and safe retirement of code, weights and state.

A provider can wrap a device compiler or a specialized implementation.
Keep the required contract narrow enough for both. Add a shared capability
when independent implementations need the same guarantee. Avoid predicting
every future workflow, hardware topology or agent protocol in the core.

The practical test is two-sided. Can a fixed application remove a runtime
decision without losing correctness? Can a shared host defer that same
decision without rewriting the model? Together they connect the development
method in [Part I](../../whitepaper/01-search.md) to the product in
[Part II](../../whitepaper/05-portability.md).

[Minimal build status](../MINIMAL_BUILD.md) · [Index](README.md)

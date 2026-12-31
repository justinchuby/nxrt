# How little runtime can a deployment need?

Created `2026-12-30T22:32:49-08:00` · Last updated `2026-12-30T22:35:26-08:00`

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

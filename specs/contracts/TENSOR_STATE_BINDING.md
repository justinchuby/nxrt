# Explicit tensor feedback

**V3 target · checked ABI** · [Opaque state](../inference/STATE.md)

A graph that consumes an ordinary tensor exposes its rank, dtype and
observable encoding. A driver can pair program inputs and outputs across
turns. Within a turn a carry already expresses this relationship. Resolve
each pair into the following facts only when that path needs them. Never
add tensor fields to opaque slots.

| Fact | Required proof |
| --- | --- |
| Source and successor | Actual producer, owning entry, input and result ports, and intended next consumer |
| Extent | Fixed axes, varying axis and capacity, logical lengths, padding and valid rows |
| Writes | Index type, bounds, update extent and collision semantics of the graph operation |
| Encoding | Actual storage dtype and any observable scale, zero point, group axis, size and packing |
| Ownership | Read-only sharing, permitted aliasing, synchronization and recovery obligations |

Derive each fact once from the graph or the selected typed contract.
Resolve ambiguities with an explicit binding in that contract. Reject
conflicting sources. A name match only has meaning when a contract such as
`matching_zero` explicitly requires it. Never guess a key/value pair
from a model family, attention label or matching shape.

For [indexed writes](../../examples/inference_metadata/v3/18-static-cache-indexed-scatter.yaml),
check the actual indices and lengths against capacity before use. Padding
does not increase valid length. If an index is a graph input, its authority
comes from that input contract. Runtime row selectors remain private.
Aliasing requires a proven compatible write and exclusive access to the
affected version until completion. Otherwise use separate storage.

For a quantized history with separate scales, bind the scales to the same
logical version and row order. A change to either invalidates the pair.
Reject an unknown packing descriptor. Private provider compression has
no corresponding wire field.

## Optional direct feedback interface

The application driver `pkg.nxrt.tensor_feedback@1` binds exactly two
program roles, `initial` and `advance`. Its only parameter is a nonempty
`bindings` map keyed by advance input. Each binding names one distinct
materialized output, declares an initialization policy and provides explicit hints. For example

```yaml
interfaces:
  feedback:
    contract: pkg.nxrt.tensor_feedback@1
    requirement: optional
    programs: {initial: initial, advance: advance}
    parameters:
      bindings:
        prior: {output: next, initial: graph_default, hints: {}}
```

Use a single direct invocation with committed replacement outputs.
Publish each feedback successor exactly once from a distinct result of
that invocation. Returning an input unchanged through an emit or publishing
one graph result under two feedback names cannot establish independent
successors.
The two programs must agree except for the listed defaulted inputs and
their feeds. The graph owner must prove each omitted initializer. Without
defaults the roles may reference the same entry.

- `initial: input` requires a caller value on the first call.
- `initial: graph_default` omits the port in the initial role.
- `initial: zeros` allocates a zero tensor of the declared type and fixed
  extents. For bounded recurrence only the varying axis is symbolic and
  starts at length zero. The caller omits this port on every call.

The caller supplies all ordinary inputs on every call. After a successful commit the caller can
feed each successor to its paired input. A failed call leaves the previous
values intact. A missing driver leaves the ordinary programs usable.

The [typed parameters](../../crates/nxrt-metadata/src/program/feedback.rs)
reject unknown fields. Check dtype, rank, invariant axes and group policy
before use. Hints can constrain group, aliasing, layout, sequence axis, recurrence,
update and batch layout. Bind feedback by public ports. Algorithm kind,
attention role and layer number have no place in the v3 binding. Reject an unsupported
constraint before advertising the driver. This revision requires a legal
separate-storage path. Hints alone never prove alias safety, graph write
semantics or a recovery strategy.

The Native Rust driver `ProgramRuntime::tensor_feedback` supports contiguous
replacement on tensor-only graphs without a batching override. Shapes are
invariant by default. With `recurrence: {kind: bounded, axis: 2, max: "4096"}`
only the specified zero-based axis may vary. Supply a positive decimal
extent as a string. Check the input and successor against that limit.
It holds one set of committed tensor references. A fresh sequence starts
from the initial role. A caller cannot replace a managed input during a
sequence. Use the explicit entry to take control of individual feeds.
Other recurrence and update constraints leave the optional driver
unavailable. They do not prevent direct execution of a valid program.

## Lifetime and recovery

An encoder result used once can remain a local value, as in
[Whisper](../../examples/inference_metadata/v3/04-whisper-encoder-decoder.yaml).
A cached projection must retain source identity, preprocessing and weight
dependencies. Changing the recording invalidates it. Rolling back an
unrelated token position leaves it intact. A visibility mask cannot free
storage pinned by a reader, checkpoint or fork.

For accepted-prefix recovery, truncate only when the transition preserves
earlier contents and the requested position remains available. Otherwise
restore a snapshot or replay from a valid checkpoint, including RNG and
effects. If one member lacks a legal route, reject the coordinated change
before altering any member.

**Conversion test.** Compare explicit and opaque implementations across
zero length, padding, non-contiguous writes, repeated reads, a fork and
a failed restore. Include observable outputs and subsequent reads. An
importer lacking a proof keeps the tensor path. A fast decoder lacking
proof declines specialization without disabling a legal generic program.

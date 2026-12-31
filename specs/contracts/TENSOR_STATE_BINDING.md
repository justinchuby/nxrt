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

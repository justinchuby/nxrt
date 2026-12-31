# Publication and batching

**Target contract · v3** · [Core](../INFERENCE_METADATA.md)

`family` defaults to `materialized`. Each program invocation starts with
undefined materialized results and empty event sequences. An emit
defaults to `mode: replace`. A replacement sets the entire value.

`append` concatenates along an explicitly selected `axis` with compatible
remaining dimensions. Put the zero-based nonnegative `axis` on each
append. The first append initializes an undefined result with its chunk.
Check dtype, rank and non-growth dimensions per chunk. Check the declared
final shape at successful exit. For example, three chunks of `[1,H,W]`
on axis zero give `[3,H,W]`. A zero-trip path needs an explicit initial
replacement such as a tensor of shape `[0,H,W]` if allowed by the signature.
Materialized results permit only replace and append.

`events` accepts only ordered `event` occurrences matching the declared payload type.

`revisions` requires a versioned `protocol` on the output declaration
that defines payload shapes, targeting and allowed transitions for replace, append, retract
and finalize. Bind any protocol-specific fields in the emit's `parameters` map.
Reject missing or unsupported protocols. Only retract and finalize omit a value. Each materialized
output needs a defined result on every successful path unless explicitly
declared `optional: true`. An unselected optional result is absent, distinct
from a zero-length tensor. Report its presence in the committed result.
A direct projection inherits optionality. A driver requiring a result
must establish its presence before consuming it. An empty event
sequence is valid.

Program `publication` defaults to `commit_only`. `provisional_revisions`
requires revision outputs throughout and a consumer that can reconcile
transaction ID, stream, sequence, lineage and a single terminal commit or
abort to baseline. Finalizing a stream does not commit the turn. Transport
framing, buffering and backpressure are host concerns.

A live audio sink cannot retract sound. A driver can buffer until commit,
or a producer can publish through separate bounded turns. Early playback
requires an explicit external delivery contract that acknowledges the
irreversible prefix. A revision stream alone never grants that permission.

An independent invocation is the reference. A runtime may batch or compact
work only with evidence of row independence, ownership, valid extents,
state correspondence and effect order. Restore each caller's output order.
Padding cannot become visible data. A dynamic dimension alone authorizes
no grouping. If the proof is unavailable, preserve independent execution.
Runtime-issued row selectors are private execution-plan values created by
the scheduler after validation. They have no authored port or wire field.
Only trusted lowering may connect them to a private kernel argument.
Reject an attempted privileged binding through a direct call, projection,
host parameters or function substitution. Never infer privilege from
spelling or dtype. Ordinary graph indices such as
[write_indices](../../examples/inference_metadata/v3/18-static-cache-indexed-scatter.yaml)
remain typed user inputs and cannot select another request's resources.

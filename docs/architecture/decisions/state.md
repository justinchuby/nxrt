# Ownership and recovery across calls

Created `2026-12-30T22:32:49-08:00` · Last updated `2026-12-30T22:35:26-08:00`

**Decision.** Make state evolution visible in the graph and keep the storage
private. A read consumes a specific version. A write computes a successor.
The caller or transaction chooses what becomes visible. This lets an EP
change physical layout without acquiring the right to change history.

## Why an object and an operation are both necessary

An opaque handle can hide a page table. By itself it says nothing about
whether an attention call reads the prefix before or after an append.
Conversely, a tensor update can describe the math precisely while exposing
a dense layout to every caller. Use typed opaque ports and operations in
`pkg.nxrt.state` for supported native semantics. The domain is an NXRT
extension. Keep ordinary tensor models usable.

```text
past v0 ───┬──► read v0                         (old reader)
           └──► KVAppend(v0, K, V) ──► v1 ──┬──► KVAttention(Q, v1)
                                            ├──► second reader of v1
                                            └──► candidate graph output
```

An EP can combine append and attention internally if every old reader,
successor and output still has the promised value. Cross-attention may
read without appending. Indexed writes need their own bounds, collision
and ordering semantics. Do not label arbitrary scatter as append.

For tensor imports, trace the actual past, update, reader and present edges.
Check dtype, axes, masks, positions, all consumers and observable outputs.
`Concat`, `TensorScatter` and `ScatterElements` can participate in such a
pattern. An op name alone proves nothing. If proof fails, preserve the
original tensor path. When lowering native values for reference, fallback
or export, materialize only an equivalent tensor contract. Decline if an
observable operation cannot be reproduced.

## Six families, one ownership rule

These are semantic families. Availability depends on the selected operator
profile, store and EP.

| Family | Logical value | What a valid recovery point must contain |
| --- | --- | --- |
| Attention | KV cache | Matching rows, positions, valid lengths and any required retained prefix |
| Linear attention | Recurrent accumulator | Matrix and auxiliary state at the same step, from trajectory, snapshot or replay |
| Causal convolution | Input history | Required raw samples, even across an uneven chunk boundary |
| RNN, GRU, LSTM | Hidden state | All coupled values, including both H and C for LSTM |
| Random generation | RNG state | Algorithm, stream and exact successor after the accepted draws |
| Streaming window | Window state | Overlap, cursor, stride phase and flush status |

A sliding attention mask specifies visibility. Eviction needs proof that no
permitted future reader needs a row. Paging describes where bytes live.
For a chunk after P past tokens, causal query i sees keys through P+i.
Overwriting a ring too soon can corrupt earlier queries in that same chunk.

## A handle is not permission to write

Keep three identities independent. A logical version changes on publication.
An equivalent new representation can appear without a semantic change.
An allocation generation changes when backing is recycled. A late transfer
must check the exact source version and destination generation before install.

- A **resource group** bounds authorized sharing and accounting. Sessions
  can share immutable weights. Sharing prepared packs also requires compatible
  context, layout and arithmetic. A private request grants no implicit read
  access to peers.
- A **slot** binds component ports to a logical value. A **state group**
  collects related slots and recovery rules. Independent graph edges stay
  visible. A transaction may coordinate several groups.
- A **snapshot** pins a version. Cloning a reference retains the same
  version. A **fork** creates an independently writable lineage. A store
  may share sealed pages and copy only the modified tail. A dense copy is
  also valid if admitted. Closing the producer cannot invalidate a live pin.

For prompt and token sessions, verify effective weights, adapters, positions,
window rules, conditioning and logical geometry. A compatible store can hand
off a lease and readiness dependency. Otherwise price an explicit conversion,
copy or replay. Keep the source live until the consumer can safely proceed.

## The failure case defines the transaction

Suppose four proposed tokens touch KV, recurrent state and the sampler.
The verifier accepts two. A shortened KV cursor cannot recover the recurrent
matrix after step two or infer how many random draws were consumed.

1. Pin the base versions and acquire exclusive write authority. Prepare
   private candidates or prove an overwrite can be recovered.
2. After readiness, evaluate acceptance using read-only evidence. Verify
   the requested cut on every participating store. Keep the pending token,
   materialized cursor, conditioning and sampler aligned.
3. Seal all participants and publish once against the expected base. For
   independent batch rows honor the declared transaction scope. A row
   index alone never identifies a session.
4. On failure, abort unpublished work. Failed recovery must leave a
   clearly unusable owner if safe restoration cannot be established.
   Never advertise partially restored state as committed. Honor declared
   provisional output and cancellation semantics.

Abort discards a candidate. Restore installs a retained checkpoint.
Rewind locates or reconstructs a legal earlier cut. Partial acceptance
selects a cut inside staged work. Each requires its own evidence. Test the
next step against a serial reference, including rejected cuts and stale writers.

## A coding agent gives us a counterexample

After changing A B C D E to A B C′ D E, only A B is a direct prefix
candidate. Even unchanged D E can have different causal state. Check the
actual rendered tokens, conditioning, model and revision before reuse.
The [optional compaction planner](../../../crates/nxrt-context-compaction/README.md)
owns retention, revision and summarization policy. The engine proves the
reusable prefix. The runtime owns version safety. Resume between calls by
binding a new invocation. No general continuation object is required.

Measure time from tool result availability to the first visible token,
including rendering, queueing and restore. Compare full replay, prefix reuse
and version-checked deltas. The [32K trace](../../validation/state-kv/delta.md)
covers 100 tool returns. Also exercise concurrent forks, cancellation after
staging, eviction during a wait and the next append after a failed restore.

## Research boundary: adaptive KV representation

A high-precision writable tail and more heavily compressed sealed history
may save memory. Independent key/value formats, per-head scales and age
bands need comparative evidence. A sliding precision window can preserve
access to every token while changing its numerical contribution. It is
different from a visibility window.

Compare direct compressed reads, tiled dequantization and a uniform baseline.
Count scales, padding, dictionaries, temporary buffers and copies retained
by forks. Vary chunk boundaries across a precision transition and measure
quality on long-context retrieval as well as latency. Lossy conversion
needs an explicit numerical contract. Keep this research out of the
mandatory state API until it demonstrates a reproducible benefit.

[State operations and conformance](../STATE_OPERATORS.md) ·
[Next decision](host.md) · [Index](README.md)

# From a region to a reusable call

Created `2026-12-30T22:32:49-08:00` · Last updated `2026-12-31T07:32:08-08:00`

**Decision.** Select a legal implementation of an observable region. Leave
its internal graph, kernel count and compilation strategy to the provider.
Reuse the preparation only while the facts used to justify it still hold.

A claim can bind several unchanged source nodes directly to a handwritten
kernel or a short sequence. A private graph rewrite and a compiled binary
are separate options. See the [four execution routes](../FUSION.md#choose-how-to-execute-a-region)
for ownership, invalidation and evidence specific to each representation.

## A claim is a promise about the source

A provider sees a source region, including ordered boundaries, lexical
captures, optional ports and state effects. It can rewrite a private copy.
An optimizer may replace a dozen nodes with one, expand a function or
recycle numeric node IDs. Preserve provenance against the original graph.
A coincident local ID cannot establish ownership of source work.

```text
source region ──► independent offers ──► legal cover ──► private compilation
                      │                     │                     │
                 required facts       boundary costs       final validation
                      └──────── decline or rebuild before publication ─┘
```

Admission asks whether a region can run. Pricing compares admitted proposals.
Include transfers, layout conversions, workspace peaks and synchronization
at cuts. An entire GPU claim may still launch many kernels or read back to
the host. Inspect the actual plan. If compilation changes the work that was
priced, validate the replacement and revisit selection when necessary.
Discard failed candidates before exposing bindings. Preserve explicit
provider restrictions and distinguish a normal decline from an operational
failure. Never retry an already visible state change on another provider.

## One execution lifecycle

1. **Prepare.** Record immutable artifacts, ordered slots, legal writes,
   shape guards and scratch requirements. A single warmup observation
   cannot prove a fixed layout for every future shape.
2. **Bind.** Check device and context, owner generation, byte extents,
   alignment, access rights and relevant shape facts. A CPU frame may
   borrow different addresses each call. A captured program can pin them.
3. **Submit.** Order dependencies on a queue or with explicit events.
   Keep owners alive through their last use, including partial submissions.
4. **Resolve.** Completion establishes readiness. The enclosing transaction
   decides visibility. Invalidate failed writes and quarantine storage whose
   completion cannot be established.
5. **Retire.** Stop new replays, drain outstanding uses and release capture
   pins before recycling addresses. Cache immutable work separately from
   thread-affine handles and mutable bindings.

A single local kernel can satisfy these obligations inline. A dynamic branch
between two prepared regions can run normally. A static region on each side
can still benefit from replay. On CPU, isolate prebound dispatch from
parallel worker overhead. Remove barriers only when the actual partition
and data dependencies permit it.

## One decoder, several specialized plans

**One checkpoint, several eligible plans.** The request determines required rows and effects. Length alone cannot distinguish a prompt tail from decode.

```text
checkpoint ── importer + Mobius ──► decoder.onnx + shared external weights
                                         │
explicit caller OR packaged workflow ────┤ segment, state, outputs needed
                                         ▼
                          runtime checks eligible plans
                             /           │           \
                      symbolic       EP bucket N     EP bucket 1
                       fallback       prompt/verify   token/tail
                             \           │           /
                              publish successor state
                                         │
                                 next invocation
```

Bind a segment, its positions, valid lengths, input state and requested
outputs. An empty prefix is a precondition for some plans. A one-token tail
of a long prompt can use a token plan. A verification segment can require
several logits rows. Do not infer these facts from segment width.

For a row-independent head, gather the required hidden rows before the
projection. For 8,192 rows and a vocabulary of 128,000, FP32 logits occupy
3.91 GiB versus 500 KiB for one row. Select the last valid row for ordinary
prompt sampling, retain requested rows in order for scoring, and skip a
projection only when its result and effects are unobserved. Padding must
never advance logical state. Check the next call after every handoff.
Compare single and specialized plans with a [split-file control](../../benchmarks/decoder-plans.md).

**Crossing a session boundary.** Refuse an incompatible handoff when no validated conversion exists. Both routes retain the old version through its last reader.

```text
worker A ── produces state version v ──► readiness + compatibility check
                                               │
                              compatible ──────┴────── conversion required
                                  │                         │
                              share lease           explicit copy/repack
                                  └────────────┬────────────┘
                                        worker B reads v
                                  publishes v+1 on success
```

## Two provider design exercises

### CUDA: change storage at the right timescale

```text
temporary views    [A][B]      [C][D]
workspace leases   [call 1]    [call 2]
mapping            [ retained until pressure or retirement ]
physical handle    [ mapped backing                         ][ idle pool ]
```

A retained handle avoids create/release churn. Reusing the mapping can also
avoid map, set-access and unmap. For steady scratch with stable demand, aim
for zero driver memory-management calls after warmup. Attribute state growth,
shape changes and concurrency misses separately.

Resolve the memory authority before budgeting and construction. In the
proposed same-authority default, a 256 MiB idle-handle ceiling grows lazily.
An empty idle list cannot prove that no live mappings exist. Keep adoption
checks. Never reserve weight bytes twice. Returning an idle mapping to the
handle pool still leaves physical backing charged. Release credit only
after confirmed release. Bound both idle layers under pressure.

**Where the charge ends.** An idle mapping can serve a compatible request. Unmapping alone may still leave a physical handle in the pool.

```text
cold miss ──► allocate + map + set access
                         │
                         ▼
                leased workspace ◄─────────┐
                         │                 │
                  last GPU use             │ compatible hit
                         ▼                 │
                   idle mapped ────────────┘
                         │ pressure / trim, no pins
                         ▼
                   unmap safely
                         │
             ┌───────────┴───────────┐
             ▼                       ▼
       idle physical handle    release to driver
       still charged           refund on success
```

Compare no retention, handles only, stable mapped workspace, a large ordinary
allocation with identical offsets, and a stream-ordered pool. Hold kernels
and memory limits fixed. Measure a long prompt separately. A large peak can
reflect delayed retirement, fragmentation or true live demand.

### Apple Neural Engine: prove capability before pricing it

**Price the entire region.** Check transfer and layout costs before displacing an eligible CPU or GPU path.

```mermaid
flowchart TD
  R["Candidate region and concrete shape"] --> C{"Known target and operation support?"}
  C -->|unknown| P["Probe device and compiler capabilities"]
  C -->|supported| V["Check layout, precision and compilation"]
  P -->|supported| V
  P -->|unsupported| F["Keep a legal alternative"]
  C -->|unsupported| F
  V -->|fails| F
  V -->|passes| B["Compare compute plus transfers and synchronization"]
  B -->|wins| A["Use validated ANE plan"]
  B -->|loses| F
```

A maintained chip catalog can seed estimates. Record source, confidence
and ambiguity. On an unknown machine, use conservative facts and probe
features lazily. Distinguish unknown, supported and unsupported for the
specific OS, compiler, shape, dtype, layout and route. Missing optional
telemetry should not disable a validated synchronous path.

For quantized weights, distinguish archive bytes, host repacking, compiled
representation, resident bytes, actual device traffic and accumulation
precision. A four-bit file may expand before execution. Compare native
compressed candidates with FP16 and a reference using the same weights.
Test masks, awkward slice offsets, tile edges and cancellation-sensitive
arithmetic. Include IOSurface copies, waits and conversion in placement
costs. A measured win on one M5 configuration is not a universal device rule.

[EP preparation](../EP_GRAPH_PREPARATION.md) · [Capture](../../execution/CUDA_GRAPH_CAPTURE.md) ·
[Next decision](state.md) · [Index](README.md)

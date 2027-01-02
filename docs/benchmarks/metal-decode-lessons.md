# Metal decode lessons from January 1–2, 2027

This retrospective covers the experiments from [#7209](https://github.com/justinchuby/nxrt/pull/7209) through [#7426](https://github.com/justinchuby/nxrt/pull/7426).
The [experiment log](device-verification.md) gives commands, controls and failed trials.
The main workload was Qwen4-35B-A3B Q4_K_M on a 64-core M5 Ultra.
Each comparison below has its own control. Gains from different builds, prompts
and clocks cannot be added. The transferable parts are the tests and decisions.
Keep model contracts in metadata, portable math in the graph and device
specialization in the EP. Measure other M-series devices separately.

## Reconstruct a surprising number first

The 21:10 short greedy result was 158.64 tok/s for 96 outputs at capacity
128. Comparing that with 129.50 on a Python prefix at capacity 4,224 and
128 outputs mixes several changes. A [controlled sweep](device-verification.md#reserved-capacity-and-unaligned-prefix-attention)
held generation at 96 tokens and the device loop at two.

| Raw input | Capacity | Median tok/s | First publication ms |
| --- | ---: | ---: | ---: |
| The capital of France is | 128 | 162.07 | 48.76 |
| Identical IDs | 4,224 | 138.30 | 50.41 |
| 4,096-token Python prefix | 4,224 | 127.78 | 1,751.87 |

Reservation alone changed execution. Ten layers indexed groups of four
with a budget of 2,048 tokens. At 2,052 a new complete group can appear.
Even a short request must retain history for later selection. The last row
also changes content and expert routing. The throughput clock excludes prefill.

A later interrupted repeat recorded 151.55 and 131.56 tok/s for the two
short-input capacities (three Function samples each). The long arm was
incomplete. Keep those numbers separate from the complete sweep.

Probe both sides of each threshold and vary alignment independently.
An unrelated four-key mask scan guard had disabled prefix fusion at 2,051.
The explicit live count already bounded that kernel. Keeping the guard on the
scan and clipping the prefix tail took 80.31 to 160.76 tok/s there.
That result says nothing about aligned capacity 4,224.

For external comparisons check the [actual oMLX benchmark and baseRT contracts](device-verification.md#where-historical-drafts-can-help).
The linked oMLX run used oQ8e, INT8 activation prefill and Lightning MTP.
Its driver requested greedy despite the recipe temperature. Prompt reuse,
compiled layouts, rollback precision and where the generation clock starts
all matter. Measure historical suffix matches and continuations on the user's
prompts before implementing a lookup proposer. Count eligible steps separately
from steps it could actually save.

## Remove round trips while preserving publication semantics

- Connect bounded proposals to verification, retain shared logits and
  recurrent traces, and keep stop checks and presence history on device.
  For a deterministic proposal and stochastic target, apply penalties to
  the visible prefix at each row. Verify rejection, replacement and bonus
  draws against the same target distribution. A stochastic draft needs
  its own proposal probabilities. See [history-aware verification](device-verification.md#verification-with-a-presence-penalty).
- Test rejection at every position, full acceptance, EOS inside a block,
  a short final window and the next decode. Compare committed IDs, state,
  publication sizes and counters when changing only execution. On partial
  acceptance select the correct recurrent plane and convolution history.
  A declined connected call must still leave usable state for the split path.
- For [prompt priming](device-verification.md#compile-a-state-only-profile-for-mtp-prompt-cache-construction),
  retain only state-producing work. Avoid hidden downloads that have no
  consumer. Transfer ownership of accepted rows before rollback and
  interleave contiguous histories once. [Width two](device-verification.md#fixed-mtp-width-and-verifier-row-ownership)
  saved 11.875 MiB of explicit host copies per request. This counts source
  copies, with tensor construction and GPU projections still present.
  Reuse alternating output widths under bounded memory pressure.
- Report ordinary, fixed width and adaptive separately. Inspect the widths
  actually warmed and selected. At one revision increasing the cap from
  two to three removed width two. [Price each extra proposal](device-verification.md#price-the-next-proposal-before-increasing-depth)
  by conditional progress per complete round, including repair. A faster
  draft can still lose through poor acceptance or wider verification.

## Find the expensive bytes and validate the draft contract

The [isolated BF16 vocabulary projection](device-verification.md#where-the-bf16-draft-spends-gpu-time)
took 888 µs compared with about 20 µs per routed projection. One logical
pass reads 248,320 × 2,048 × 2 bytes. Confirm packed storage, scaling,
widening and copies before changing precision. A byte count alone cannot
show DRAM traffic. Range size one also perturbs scheduling.

Replay candidate recall on captured rows. An [explicit draft artifact](device-verification.md#explicit-strided-draft-projection)
added a Q1_0 scorer, selected strided candidates and rescored selected
BF16 rows. Drift consumed packed words and [read selected rows directly](device-verification.md#selected-bf16-row-dot-products).
The original full projection remained available. At 4K and fixed depth two,
154.51 became 169.73 tok/s with identical IDs and 72/109 accepted on this
trace. The candidate minimum was 90.48. Exact scoring within a shortlist
does not guarantee the global maximum. Keep the verifier authoritative.

For [DFlash2](device-verification.md#dflash2-feature-comparison), trace the
training feature back to the block boundary, layer numbering, embedding and
learned mix. Changing the declared tap from an input mean to the learned
mix moved acceptance from 58/270 to 74/209 and throughput from 88.02 to
114.37 tok/s with the same greedy IDs. MTP remained faster here. The
independent feature check covered a synthetic two-layer model. The full
checkpoint had no independent activation dump.

## Optimize the lowered work

| Symptom | Experiment and guard |
| --- | --- |
| Repeated layout and scalar work | Let consumers read packed slices, grouped heads, broadcast predicates and rotary coefficients directly. Tile RMS, finite checks and residual writes. Preserve linked bias, partial tiles and replay scratch limits. [Pooled group positions](device-verification.md#read-the-first-position-of-each-pooled-group) improved ordinary 4K from 129.90 to 132.28 tok/s while MTP stayed near 180. |
| Short rows leave lanes idle | Split single-row Q4_K gate/up work across subgroups, mask codes before narrowing, widen only routed weights and share router order keys. Test ties and compare one row with short batches. Check [reduction order](device-verification.md#sparse-verification-with-per-row-split-k) against ordinary decode before accepting a wider verifier. |
| Routing duplicates across rows | Count expert IDs within a layer and call across all ranks. [Python greedy](device-verification.md#cross-row-expert-reuse-in-three-row-verification) had 29.44% potential duplicate reads, only 6.79% at the same rank. Paired reads with separate routing took 10.560 ms against 10.457 separate and 10.148 fused. Extra routing and synchronization can consume the saving. |
| Sparse selection scales with capacity | Bound split-K by live lengths. Compact grouped keys into bitmaps, fold visibility checks into selection, share FP32 bank loads across heads and pair packed value slices where valid. Compare dense rows, invalid groups and partial tails. [Single-query direct reads](device-verification.md#experiment-with-direct-fp16-slices-for-unpaired-sparse-attention) need independent evidence. |
| Sorting padding dominates | Keep local TopK ranks in subgroup registers, bound candidates per lane, skip provably ordered infinity tails and [fuse constant suffix padding](device-verification.md#fuse-constant-suffix-padding-with-topk). Preserve tie order, output indices, scores and exceptional values. Test around workgroup boundaries. |
| A microbenchmark wins alone | Recheck end-to-end and reload the plan. [Narrower Q8 tiles and contiguous partials](device-verification.md#mixed-projection-width-and-sparse-partial-layout-experiments), aggressive unrolling and [scratch recomputation](device-verification.md#stream-projection-scratch-and-replay) did not justify a blanket default. |

## Inspect allocation dependencies before adding more kernels

In [the windowed allocator experiment](device-verification.md#delay-reuse-of-small-temporaries-in-long-metal-graphs)
early reuse introduced write-after-read dependencies between independent
branches. Charge at most 64 KiB of aligned scratch per original last reader
and defer by up to 16 dispatches on eligible graphs. This bounds extra live
storage at 1 MiB before fragmentation. Include changed lifetimes in cache
matching, preserve byte-range hazards and retest fork/join with rebound inputs.

The verifier still issued 1,282 dispatches. Batches fell from 993 to 816,
three-row GPU span from 9.517 to 8.716 ms and draft span from 0.775 to
0.773 ms. Untraced ordinary 4K rose from 129.57 to 136.53 tok/s. Fixed
MTP measured 180.56, 190.40, 191.23 and 154.68 in A–B–B–A order, with
another A at 181.27. Keep the anomalous control visible.

The short CPU-cache chat used top-k 20, 96 outputs, seeds 42–44 and
adaptive depth and loop limit three. High (temperature 1, top-p 0.95,
presence penalty 0) went from 183.75 to 195.05 tok/s. Off (0.7, 0.80,
1.5) went from 157.37 to 165.86. Check the current model recipe before
reuse. These prompts and modes have different acceptance distributions.

## Account for the remaining time

For a follow-up trace use the same 4K prompt, strided draft, capacity 4,224,
64 greedy outputs, seed 42, fixed depth two, loop two and Metal timing on.
The local optimized CLI included #7421 and the plugin was from #7419. This
diagnostic used the windowed backend and one measured pair. Recount the
graphs for any new build. For this capture the [trace parser](../../scripts/measure_decoder_metal.py)
accepted the following call sequence.

```sh
python3 scripts/measure_decoder_metal.py "$TRACE" --mode connected \
  --prefill 2404:2,89:16 --decode 1587:5,1619:14,1620:7,897:1
```

| 27 sequential calls | Publication interval ms | GPU spans ms | Other Metal ms | Outside Metal ms |
| --- | ---: | ---: | ---: | ---: |
| Function | 328.52 | 280.46 | 15.33 | 32.73 |
| Inline | 329.34 | 280.22 | 14.92 | 34.20 |

Readback accounted for 2.29–2.30 ms within the Metal totals. CPU encoding
can overlap GPU execution. The residual includes unclassified work.
Measure request boundaries and state transitions before attributing it to
copies. The traced GPU-only rate near 225 tok/s excludes that residual.
A single pair cannot rank Function and Inline or establish sustained rates.

A separate short-prompt diagnostic tried longer scratch delays with smaller
per-record size limits. The 16, 32 and 64 dispatch variants measured
8.183, 8.144 and 8.151 ms for verification. This prototype did not enforce
the production per-reader aggregate budget. The 128-dispatch run was interrupted
and the sweep lacked an untraced control. Keep it exploratory. The 4K ordinary and
MTP throughput goals still require matched, repeated end-to-end measurements.

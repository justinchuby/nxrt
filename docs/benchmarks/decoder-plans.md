# Should I build two decoder plans?

Start with one dynamic session for short CPU jobs. On this host it finished
the first 16 tokens sooner at both prompt lengths. For a long-lived service,
measure a second session specialized for single-token calls. Warm throughput
improved most at 32 input tokens. The experiment changes no default.

## Reproduce the comparison

Use the [decoder_plans example](../../crates/onnx-transformers-importer/examples/decoder_plans.rs)
with a trusted, local, single-file dense checkpoint supported by the history
importer. The example limits each mapping to 1 GiB. These commands use a
fresh directory and the tested revision of SmolLM2-135M. Its two extra
configuration flags describe the already selected Llama architecture and
split-half rotary convention. Remove only those exact values in a temporary
copy for the strict parser. Leave other checkpoints alone.

```sh
cargo build --locked --release -p onnx-transformers-importer --example decoder_plans
work=$(mktemp -d)
hf download HuggingFaceTB/SmolLM2-135M config.json model.safetensors \
  --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --local-dir "$work/input"
python3 - "$work/input/config.json" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
cfg = json.loads(p.read_text())
if cfg.pop("is_llama_config") is not True or cfg.pop("rope_interleaved") is not False:
    raise ValueError("Check model architecture and rotary convention")
p.write_text(json.dumps(cfg))
PY
exe=target/release/examples/decoder_plans
"$exe" pack "$work/input" "$work/packages"
"$exe" dynamic "$work/packages" '[6403,1980,253,655]'
```

Pass 2–512 in-vocabulary IDs. A one-token prompt would make both plans the
same width and is rejected. Use a new output directory for each pack.
The example writes workflow archives, opens graph members directly and
uses explicit state bindings. It excludes text processing and workflow
dispatch. Use the following macOS driver to check all generated IDs before
comparing timings. Keep the JSON lines and process statistics for each run.

```sh
python3 - "$exe" "$work/packages" <<'PY'
import json, pathlib, subprocess, sys
exe, root = sys.argv[1], pathlib.Path(sys.argv[2])
prompt = [6403,1980,253,655,665,436,253,1838,8180,617,4161,281,253,1165,2291,2141,260,3426,351,874,1564,284,253,2767,3365,10262,30,1963,5738,1041,3680,253]
modes = ["dynamic", "specialized", "split"]
for copies in (1, 4):
    expected = None
    for i in range(6):
        order = modes[i % 3:] + modes[:i % 3]
        for mode in (order if i < 3 else order[::-1]):
            result = subprocess.run(
                ["/usr/bin/time", "-l", exe, mode, root, json.dumps(prompt * copies)],
                text=True, capture_output=True)
            if result.returncode:
                sys.exit(result.stderr)
            name = root / f"{32 * copies}-{mode}-{i}"
            name.with_suffix(".jsonl").write_text(result.stdout)
            name.with_suffix(".time").write_text(result.stderr)
            rows = [json.loads(line) for line in result.stdout.splitlines()]
            assert len(rows) == 4
            expected = expected or rows[0]["tokens"]
            assert all(row["tokens"] == expected for row in rows), name
PY
```

## What varies

- **Dynamic** loads one symbolic graph and builds one CPU session.
- **Specialized** loads the same graph once. The caller clones the IR and
  binds batch and selected row count to one, segment width to prompt length
  or one. Both sessions use the same weight group and dense KV owner.
- **Split** reads two byte-identical ONNX members and applies the same two
  bindings. This synthetic control isolates additional serialization and
  parsing from phase-specific graph optimizations. A separately tuned split
  model can give different results.

The single archive was 269,265,564 bytes, the split archive 269,460,272.
Inspection found one identical 269,060,552-byte BF16 SafeTensors member in
each and matching 188,965-byte graph payloads. The 194,708-byte difference
includes workflow and ZIP overhead. Offline packing is outside all timers.

## Results on Apple M5 Ultra, native CPU, release, base d72e66334

Batch one, one selected row at each step, 16 greedy tokens, 30 KV slots.
All 144 requests agreed on generated IDs within each workload. Every final
history had S + 15 rows. This is a smoke check alongside the numerical and
state comparisons in the dense history integration suite.

Each cell with a slash gives cold / warm medians over six processes per
case. Cold means the first open and invocation in a fresh process. Warm
means a second open and rebuild in that process and the second invocation
on the rebuilt sessions. OS file caches were uncontrolled. Load includes
archive access and graph decoding. Prepare includes shape binding, graph
cloning when needed, optimization and CPU session construction. There is
no separate accelerator compiler. Peak RSS is the largest process maximum
across the six trials including both builds.

| S | Mode | Load ms | Prepare ms | TTFT ms | TPOT ms | Generated tokens/s | Snapshot µs | Peak MiB |
|---|---|---|---|---|---|---|---|---|
|32|Dynamic|33.3 / 32.4|132 / 124|44.3 / 37.3|4.06 / 3.86|153 / 168|6.3 / 5.8|420|
|32|Specialized|33.0 / 30.6|152 / 145|42.4 / 34.3|3.73 / 3.40|162 / 189|5.1 / 5.5|408|
|32|Split|38.1 / 35.8|152 / 146|43.4 / 33.8|3.77 / 3.57|160 / 181|6.1 / 5.3|426|
|128|Dynamic|33.4 / 30.8|132 / 120|77.4 / 66.9|20.10 / 20.70|42.2 / 42.4|5.1 / 6.7|766|
|128|Specialized|33.6 / 30.6|150 / 149|78.2 / 63.1|20.57 / 19.89|41.5 / 43.9|5.3 / 6.2|649|
|128|Split|36.6 / 35.6|150 / 151|76.4 / 62.6|20.31 / 19.59|41.8 / 44.9|5.0 / 5.4|646|

TTFT starts at empty-state setup and ends after greedy selection. TPOT
averages the remaining 15 steps. Throughput includes prefill and all
selections. Snapshot measures extracting and cloning all first-call state
handles. This handoff copies **zero KV payload bytes** by construction
(`StateValue` retains an immutable snapshot). Binding and any internal
attention reads or appends are charged to execution.

Adding load and prepare to each cold request before taking medians gives
212 / 227 / 238 ms to first token and 273 / 285 / 293 ms to completion
at S=32 in table order. At S=128 the corresponding times are 249 / 264 /
267 and 549 / 572 / 565 ms. Warm throughput ranged from 103–185, 181–190
and 154–189 tokens/s at S=32 and 34–43, 44–45 and 28–46 at S=128
(rounded). The host was shared. The small differences at S=128 and the
increase in TPOT across all three modes warrant further investigation
before changing policy. These measurements do not predict device transfer
costs or performance with paged KV, other providers or continuous batching.

## Follow-up on the decode latency jump

With a 120-token prompt the first eight single-token calls stayed near
4 ms. As the next call reached 129 visible keys it took 17 ms, then about
20 ms per token. All calls used the dense tensor projection. For 64-wide
heads, the 129th key crosses the inline SIMD cutoff of 8,192 elements per
head. A CPU sample at 384 input tokens showed the calling thread waiting
inside Accelerate attention's Rayon dispatch. There are 30 attention
calls per generated token in this model.

The CPU EP now chooses how to schedule a single query separately from
how to compute its two matrix products. For example, 9 heads × 129 keys
× (64 + 64) dimensions gives 148,608 multiply-accumulates. This stays on
the calling thread. Larger workloads can use the CPU task runtime under
the existing SDPA work threshold. A range that cannot split into two
tasks skips pool initialization and Host probing. Explicit persistent
decode pools keep their own scheduling. No API or model change is needed.

To compare builds, save a copy of the release executable at eaad2abeb,
then rebuild with the change. Use the same archives and input IDs above.
For each table row run both binaries four times in alternating order
(AB, BA, AB, BA). Repeat the prompt 1, 4 or 16 times to get the stated
length. Compare all four outputs per process before taking the median
of the final invocation (`repeat=1`, `run=1`) across the four processes.

Each cell shows baseline → updated on the same M5 Ultra. Peak is the
largest process maximum across the four trials. All 160 requests produced
matching IDs for their prompt and passed final KV length checks.

| S | Plan | TTFT ms | TPOT ms | Generated tokens/s | Peak RSS MiB |
|---|---|---|---|---|---|
|32|Specialized|50.2 → 46.6|5.86 → 6.38|114 → 116|413 → 418|
|128|Dynamic|69.3 → 72.2|20.03 → 5.13|43 → 107|703 → 702|
|128|Specialized|63.9 → 66.0|19.23 → 4.88|46 → 109|645 → 665|
|128|Split|64.2 → 62.5|19.83 → 4.38|44 → 124|625 → 656|
|512|Specialized|160.8 → 161.1|23.60 → 5.93|31 → 64|513 → 596|

Other builds were active during the short control. At S=32 the attention
kernel stays on the existing inline path. Eight additional pairs gave
3.62 → 3.62 ms TPOT and 183 → 178 tokens/s. Do not infer a short-prompt
speedup or a memory saving.

**Budget for peak residency.** At S=512 all four updated runs had larger
peak RSS (576–596 vs 504–513 MiB). In a separate pair, stopping each
process after its third JSON line and reading `vmmap -summary` showed
96.6 → 96.2 MiB allocated in malloc zones, but 85.3 → 141.1 MiB resident
in empty small-allocation regions. This accounts for most of the physical
footprint difference in that snapshot (234 → 291 MiB). It does not
establish peak live bytes or guarantee reclamation under pressure. Dense
execution still builds present tensors. Recheck RSS under the intended
allocator and concurrency before increasing session capacity.

## Reuse dense present outputs on CPU

The tensor path still owes the caller two complete successor tensors.
When standard Attention receives paired history and exactly three outputs
(Y, present K and present V), the CPU kernel can concatenate directly into
the two final buffers and read them for attention. It requires contiguous,
aligned Host FP32 cache outputs disjoint from each other, Y and every
input, including a broadcast mask. This is automatic for eligible calls.
Keep using the same `InvocationSession::invoke` example above. Prior
versions stay immutable and the caller still decides when to publish.

A caller binding a destination over history or requesting score capture
must not assume this optimization ran. The existing storage and staged
paths handle other layouts. The optimization removes two joined scratch
buffers and one extra full copy of each on the eligible path. It does
not remove the initial history copy into a dense successor. Use a
row-capable store for shared history without that copy.

To exercise the allocation witness independently of RSS, run

```sh
bazelisk test //:nxrt-ep-cpu-test-generic_gemm_allocation \
  --test_arg=attention_scores_and_results --test_output=all
```

The warmed 257-row FP32 case preallocates both 64-wide destinations.
The observer detects a control allocation of 65,792 bytes and requires
zero Rust allocations of 64 KiB or larger on participating threads during
the direct call. The test checks both complete histories and compares Y
with a call that omits the presents. It excludes allocator retention,
provider-internal allocations outside the probe and caller-owned outputs.

On an M5 Ultra, eight release samples of 1,000 Attention-29 calls each
took 61.9–68.4 µs/call before and 40.8–53.6 µs/call after this change
(batch 1, 9 query and 3 KV heads, width 64, 512 past rows plus one,
zero additive mask, preallocated outputs). This isolates the kernel.
The SmolLM2 graph above lowers KVAppend to separate Concat operations
followed by read-only Attention. As expected it kept identical token
IDs but showed no consistent end-to-end latency or RSS gain.

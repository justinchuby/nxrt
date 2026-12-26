# CPU task runtime, Phase 1: which Rayon fan-outs move

**Question.** Does moving a Rayon fan-out in `nxrt-ep-cpu` onto the CPU task
runtime (`task_runtime`) make it faster? A site moves only if it does.

**Host.** Windows, Intel Xeon Platinum 8573C, 16 physical / 32 logical cores.
ORT 1.32.0 (Python 3.12 wheel) for the plugin context.

**Base.** `origin/main` `8c3caf7b9` for the final pass (H). Earlier passes and
probes used `4d64ab809`.

## Result

| Family | Sites | Verdict |
|---|---|---|
| `GroupQueryAttention` rows and split-K tasks | `matmul_nbits::decode_parallel_output_row_blocks`, `decode_parallel_index_tasks` | **moved** |
| `MultiHeadAttention` transposes and KV concat | `multi_head_attention.rs` (3 loops) | **moved** |
| MoE row passes and routed-row gather | `moe.rs`, `decoded_projection.rs` | stays on Rayon |
| `QLinearMatMul` requantization | `qlinear_matmul.rs` | stays on Rayon |
| `ConvTranspose` | `conv_transpose.rs` (3 loops) | stays on Rayon |
| Provider host copy | `provider.rs` | stays on Rayon |
| `nxrt-session` | `Cargo.toml` | Rayon becomes a dev-dependency (tests only) |

The moved sites route through `fan_out.rs`: a caller already running on an
explicit Rayon pool (the bounded `numa-split` and flat decode pools, or a test
pinning its width) stays on it; every other caller uses the task runtime, which
borrows ORT's intra-op pool inside a plugin compute call. Tasks run in standard
floating-point mode, as Rayon's workers do, so outputs stay bit-identical to
base even on ORT threads that flush denormals.

## Final pass (H)

Percentages are new vs base medians; **bold** means the trial ranges do not
overlap. `t` is `--native-threads` natively and `intra_op_num_threads` in the
plugin.

**Native, `GroupQueryAttention`**

| Model | t=1 | t=2 | t=4 | t=8 | t=16 | t=32 |
|---|---:|---:|---:|---:|---:|---:|
| `gqa_llama8b_decode_p1024` | **−11%** | **−16%** | **−34%** | **−33%** | −5.3% | +36% |
| `gqa_llama8b_decode_p4096` | −1.8% | +1.7% | **−18%** | **−20%** | **−23%** | **−45%** |
| `gqa_llama8b_prefill_q256` | −1.2% | +0.5% | **−2.1%** | −1.0% | +1.0% | −1.4% |
| `gqa_qwen05_decode_p1024` | **−22%** | **−10%** | **−9.2%** | −7.7% | +5.6% | +8.8% |

**Native, `MultiHeadAttention`**

| Model | t=1 | t=2 | t=4 | t=8 | t=16 | t=32 |
|---|---:|---:|---:|---:|---:|---:|
| `mha_bert_base_s128` | −6.5% | −7.6% | **−20%** | **−21%** | **−37%** | **−67%** |
| `mha_llama_chunk32_past992` | −2.8% | −2.1% | −3.1% | **−10%** | **−7.4%** | **−12%** |
| `mha_llama_decode_past1023` | +0.0% | **+2.0%** | +12% | −3.8% | −3.5% | −1.4% |
| `mha_llama_prefill_s128_causal` | −2.4% | +5.0% | −2.2% | +0.7% | −10% | **−22%** |

`mha_llama_decode_past1023` at `t = 2` and `t = 4` did not reproduce: three
earlier invocations measured +0.9% to +2.7% and −2.2% to −2.5%, all but one
overlapping.

**Plugin, equal width, `GroupQueryAttention`**

| Model | t=2 | t=4 | t=8 | t=16 | t=32 |
|---|---:|---:|---:|---:|---:|
| `gqa_llama8b_decode_p1024` | −12% | **−28%** | **−21%** | **−27%** | +37% |
| `gqa_llama8b_decode_p4096` | −0.7% | **−10%** | −6.6% | −3.0% | +26% |
| `gqa_llama8b_prefill_q256` | −1.0% | −2.6% | −2.7% | +1.8% | **+33%** |
| `gqa_qwen05_decode_p1024` | **−13%** | **−14%** | −21% | **−35%** | **−81%** |

With `session.intra_op.allow_spinning=0` the `t = 32` column is **−37%**,
**−31%**, **−6.3%** and **−73%**.

**Plugin, equal width, `MultiHeadAttention`**

| Model | t=2 | t=4 | t=8 | t=16 | t=32 |
|---|---:|---:|---:|---:|---:|
| `mha_bert_base_s128` | −9.5% | −10% | **−22%** | **−41%** | **−73%** |
| `mha_llama_chunk32_past992` | −1.4% | −4.4% | −8.7% | **−11%** | −11% |
| `mha_llama_decode_past1023` | −0.6% | **−3.7%** | **−6.3%** | −4.4% | +3.4% |
| `mha_llama_prefill_s128_causal` | −0.5% | **−11%** | **−16%** | **−23%** | **−73%** |

**Plugin, default configuration, `GroupQueryAttention`** (no
`RAYON_NUM_THREADS`, so base's Rayon loops use 32 threads at every `t`)

| Model | t=1 | t=2 | t=4 | t=8 | t=16 | t=32 |
|---|---:|---:|---:|---:|---:|---:|
| `gqa_llama8b_decode_p1024` | **−46%** | **−20%** | **−45%** | **−52%** | **−44%** | +61% |
| `gqa_llama8b_decode_p4096` | −30% | **+68%** | +18% | **−21%** | **−23%** | **+195%** |
| `gqa_llama8b_prefill_q256` | −2.1% | **+27%** | +3.5% | +1.6% | +19% | **+48%** |
| `gqa_qwen05_decode_p1024` | **−74%** | **−68%** | **−74%** | **−77%** | **−75%** | **−79%** |

**End to end.** Qwen2.5-0.5B-Instruct Q4_K_M through `profile_native --steady`
(512-token prompt, 128 generated tokens), 5 trials × 3 runs per arm. The
generated token ids are identical across arms.

| t | First token | Decode (ms/token) |
|---:|---:|---:|
| 1 | +0.3% | +0.0% |
| 4 | +0.4% | −0.9% |
| 16 | +3.1% (null ±5.5%) | +0.3% |

[`results.csv`](results.csv) has every cell: run `H` is this change, `S` the
final-build spot check, `G` the fold probe, `D` and `E` the families that stay
on Rayon (their `new` arm is the migration that was reverted).
[`e2e.csv`](e2e.csv) has the end-to-end trials.

## Where the gate is not met

The gate asks for no reproducible loss at any width. Four cells miss it:

1. **Plugin, `t = 32` with ORT spinning.** See
   [ORT spinning at `t = 32`](#ort-spinning-at-t--32).
2. **Plugin, default configuration, `t = 2`.** Base ignores
   `intra_op_num_threads` and runs its Rayon loops on 32 threads; the task
   runtime uses the `t` threads ORT was given. `gqa_llama8b_decode_p4096`
   (+68%) and `gqa_llama8b_prefill_q256` (+27%) are the cells where 32 threads
   beat 2. At equal width both are ties.
3. **Native, `t = 32`, `gqa_llama8b_decode_p1024`.** Each new process settles
   into one of two modes for its whole lifetime: 0.49-0.83 ms (9 of 17
   processes over three invocations) or 1.01-1.64 ms (8 of 17). Base and null
   stay at 0.72-1.10 ms. Pooled medians are 0.815 ms (base) and 0.831 ms
   (new); the cell never separated. The mechanism is not isolated.
4. **Native, `t = 2`, `mha_llama_prefill_s128_causal`.** See
   [the `t = 2` MHA prefill gap](#the-t--2-mha-prefill-gap).

## Method

- **Arms.** `base` (`origin/main`), `new` (this change) and `null` (the base
  binary again, as a second arm). Arm order alternates per trial. A cell is the
  median of per-trial medians; **separated** means new's trial range does not
  overlap base's. A gain counts only if it is separated and larger than the
  null arm's deviation, and it must reproduce in a second invocation.
- **Native.** `bench_generic --native-only` through
  [`scripts/ort_ab/ab.py`](../../../scripts/ort_ab/ab.py) with
  `--native-threads t`. Models from `scripts/ort_ab/gen_gqa.py`,
  `gen_mha.py`, `gen_moe.py`, `gen_qlinear.py`, and [`gen_extra.py`](gen_extra.py)
  for `ConvTranspose` and the host-copy models.
- **Plugin.** `nxrt_ep_cpu_plugin.dll` registered in ORT with
  `session.disable_cpu_ep_fallback=1` and `intra_op_num_threads = t`, through
  [`plugin_ab.py`](plugin_ab.py). Every timing is a fresh process.
- **Equal width.** Base's Rayon pool ignores ORT's `intra_op_num_threads` and
  always starts 32 threads, while the task runtime runs on ORT's pool. Plugin
  rows marked *equal width* set `RAYON_NUM_THREADS = t` for every arm, so both
  arms get `t` threads. At `t = 1` ORT has no pool to borrow and the task
  runtime uses its own (existing behavior), so `t = 1` plugin cells are not
  equal width.
- **End to end.** [`e2e_ab.py`](e2e_ab.py) over `profile_native --steady` with
  `NXRT_CPU_DECODE_THREADS = t`, base/new/null interleaved the same way.
- **Outputs.** Every plugin process hashed its outputs, and all arms matched in
  every cell. The native harness checks parity against ORT in every run.
- **Final build.** Pass H measured `fan_out.rs` before its tasks entered the
  floating-point guard. Run `S` in `results.csv` compares the final build with
  pass H's (`base` there is pass H's binary): every native cell overlaps, and
  of eight plugin cells one separated, −5.5% inside its null arm's −6.5%.
- **Custody.** Runs were serialized through a task queue. `hostlock.sh` is
  Linux-only, so rows are unlocked; other sessions' builds occasionally shared
  the host, which is why every decision rests on two invocations.
- Trials × runs: 5 × 15 by default, 7 × 25 for re-measured cells.

## Findings

### Two pools in one op lose in the plugin

When an op runs one loop on the task runtime (ORT's pool) and another on
Rayon, the two pools contend for the same cores:

| Family | Plugin, new vs base |
|---|---|
| `QLinearMatMul` (requantization moved, GEMM on Rayon) | +36% to +1010% |
| MoE (row passes moved, projections on Rayon) | +7% to +94% at 512 tokens |
| `ConvTranspose` (transposes moved, GEMM on Rayon) | +19% to +151% |

None of the three gained natively either, so they stay on Rayon. Moving them
would mean moving their GEMMs too (Phase 2).

`MultiHeadAttention` is the converse: in base its attention core already ran on
the task runtime while its transposes ran on Rayon. Moving the transposes makes
the whole op single-pool, which is where most of its plugin gain comes from.

### ORT spinning at `t = 32`

With `intra_op_num_threads = 32` (every logical core) and ORT's default
`allow_spinning=1`, ORT's idle workers spin on every logical core, including
the SMT siblings of the threads still working. Work that now runs on ORT's pool
shares cores with those spinners; base, on Rayon, ran it elsewhere. At equal
width, `GroupQueryAttention` prefill is +33% (separated) in pass H and was
+35% to +40% in four earlier invocations; the two Llama decode cells are +26%
and +37% (overlapping), while `gqa_qwen05_decode_p1024` is −81%. With
`session.intra_op.allow_spinning=0` every `t = 32` cell is a separated win
(−6% to −73%). Base `MultiHeadAttention`, whose attention core
was already on ORT's pool, shows the same effect: its prefill at `t = 32` takes
3.8x its `t = 16` time (61.7 ms against 16.2 ms).

### Folding causal rows did not pay

Causal attention rows get longer along each head, so a contiguous split of a
head gives one task cheap rows and another expensive ones. An intermediate
version folded each head (pairing its first and last rows) so every task got a
balanced share. Natively the fold never changed anything: tasks already covered
whole heads. On ORT's pool, where the runtime plans 64 tasks (half a head each),
it cost `GroupQueryAttention` prefill 10% at `t = 2` and 4-5% at `t = 4`
against contiguous rows, with no cell where it helped. Visiting the fold in
fold order (first, last, second, second-to-last, ...) was worse still: 16-20%
at one and two lanes natively. Rows stay contiguous.

### The `t = 2` MHA prefill gap

Natively, `mha_llama_prefill_s128_causal` at `t = 2` is +5.0% in pass H and
+3.5% in a 7 × 25 re-run (both overlapping). Four earlier invocations measured
+5.2% to +7.4%. The gap is not base using more threads: it is +5.6% with base's
Rayon pool also limited to 2 threads. Confining both arms to two physical cores
shrinks it to +3.6%, and to one SMT pair +2.0% (both overlapping). In the
plugin at equal width the same cell is −0.5%. The mechanism is not isolated.

## Reproduce

```powershell
# Models (synthetic weights; shapes from public model configs)
$m = "<models>"
python scripts/ort_ab/gen_gqa.py --out $m/gqa/gqa_llama8b_decode_p1024.onnx --num-heads 32 --kv-num-heads 8 --head-dim 128 --past-seq 1024
python scripts/ort_ab/gen_gqa.py --out $m/gqa/gqa_llama8b_decode_p4096.onnx --num-heads 32 --kv-num-heads 8 --head-dim 128 --past-seq 4096
python scripts/ort_ab/gen_gqa.py --out $m/gqa/gqa_qwen05_decode_p1024.onnx --num-heads 14 --kv-num-heads 2 --head-dim 64 --past-seq 1024
python scripts/ort_ab/gen_gqa.py --out $m/gqa/gqa_llama8b_prefill_q256.onnx --num-heads 32 --kv-num-heads 8 --head-dim 128 --q-seq 256
python scripts/ort_ab/gen_mha.py --out-dir $m/mha
python scripts/ort_ab/gen_moe.py --out-dir $m/moe
python scripts/ort_ab/gen_qlinear.py --out $m/qlinear
python docs/benchmarks/2026-12-22-cpu-task-runtime-phase1/gen_extra.py $m/extra

# Binaries, once per arm (the plugin in its own invocation, so features do not unify)
cargo build --release -p nxrt-bench --features bench-native --bin bench_generic --bin profile_native
cargo build --release -p nxrt-ep-cpu-plugin

# Native (PowerShell does not expand globs for native commands)
$gqa = (Get-ChildItem $m/gqa/*.onnx).FullName
$mha = "llama_decode_past1023", "llama_chunk32_past992", "bert_base_s128", "llama_prefill_s128_causal" |
  ForEach-Object { "$m/mha/mha_$_.onnx" }
python scripts/ort_ab/ab.py --arms base=<base>/bench_generic.exe new=<new>/bench_generic.exe `
  --null-control --native-only --unlocked --trials 5 --runs 15 --warmups 5 `
  --threads 1 2 4 8 16 32 --models @gqa @mha

# Plugin, equal width
python docs/benchmarks/2026-12-22-cpu-task-runtime-phase1/plugin_ab.py `
  --arms base=<base>/nxrt_ep_cpu_plugin.dll new=<new>/nxrt_ep_cpu_plugin.dll `
  --null-control --trials 5 --runs 15 --warmups 5 --threads 2 4 8 16 32 `
  --env "RAYON_NUM_THREADS={threads}" --models @gqa @mha

# End to end
python docs/benchmarks/2026-12-22-cpu-task-runtime-phase1/e2e_ab.py `
  --arms base=<base>/profile_native.exe new=<new>/profile_native.exe `
  --model <qwen2.5-0.5b-instruct-q4_k_m.gguf> --threads 1 4 16 --trials 5 --runs 3 `
  --prompt-file crates/nxrt-bench/testdata/long-prompt.txt --prompt-tokens 512 --csv e2e.csv
```

`bench_generic` loads ORT even with `--native-only`; point `NXRT_ORT_LIB` at
the wheel's `onnxruntime.dll`. Add `--config session.intra_op.allow_spinning=0`
for the spin rows.

---
name: "memory-savings"
description: "Find where device memory goes, then cut it by placing tensors according to how they are read — without losing graph capture or token identity"
domain: "performance"
confidence: "high"
source: "earned (Gemma 4 GGUF on CUDA: 3119 -> 1579 MiB, below llama.cpp's 1649 MiB, #4062)"
---

# Memory savings

Use this skill before claiming a VRAM win, when a model uses more device memory than
llama.cpp, or when adding a kernel that owns a large constant. Pair it with
[`measurement-discipline`](../measurement-discipline/SKILL.md) for how to trust
a number, and [`cuda-perf-measurement`](../cuda-perf-measurement/SKILL.md) for
speed checks.

## 1. Attribute memory before changing anything

One peak number cannot tell you what to change. Split it into three parts:

| Part | How to read it |
| --- | --- |
| Weights | `memory_strategy: total_weight_bytes=` printed by `profile_native` (about the GGUF file size) |
| In-arena overhead: KV, activations, workspaces | `vmm_arena: peak_committed_physical_bytes=` minus weights |
| Outside the arena: CUDA context, loaded modules | `nvidia-smi` process peak minus `peak_committed_physical_bytes` |

The arena counters don't depend on clock speed. They stay valid even when the GPU
is stuck at P8 / 210 MHz and every speed number is unusable.

Measure **both** phases. The decode peak and the 512-token prefill peak come from
different allocations (activations scale with batch rows):

```powershell
profile_native --model m.gguf --ep cuda --tokens 32 --steady --runs 1
profile_native --model m.gguf --ep cuda --tokens 4 --decode-skip 1 --steady --runs 1 `
  --no-prefix-cache --prompt-file crates\nxrt-bench\testdata\long-prompt.txt --prompt-tokens 512
```

Sample `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` every
100–150 ms while the process runs, and subtract the value read just before
launch. Compare against `llama-bench -ngl 99 -p 0 -n 128` (decode) and
`-p 512 -n 0` (prefill), sampled the same way.

Reference points on an RTX 4060 Laptop:
- Llama-3.2-3B: 1926 MiB weights, a 2046 MiB arena (+120 MiB in-arena), and a
  2139 MiB process (+93 MiB outside). Nothing large remains to remove there.
- Gemma 4 E2B: a 2963 MiB file, but 1540 MiB of it is one table read a few
  kilobytes at a time. That is where the win was.

## 2. Place each tensor by how it is read, not by its size

The rule: **device residency costs the whole tensor; the bus costs only what a
step reads.** A tensor belongs on the device when each step reads a large
fraction of it, for example matmul weights. It belongs in mapped host memory
when each step reads a tiny, data-dependent fraction of it, for example
row-gather (embedding) tables.

| Tensor | Read per step | Placement |
| --- | --- | --- |
| Matmul / MoE weights | All of it, or all active experts | Device |
| Gather-only packed table (`pkg.gguf::GetRows`, `DequantizePackedGather`, `batch_dims` 0) | Selected rows only | Mapped host memory |
| The same table also used by a tied LM head | All of it, through the head | Device copy for the head. The gather may still read a host copy; that costs host RAM, not VRAM (llama.cpp does the same). |

Gemma 4's `per_layer_token_embd` is Q5_K [8960, 262144] (1540 MiB). Each token reads one
6160-byte row. Serving it from host memory cut decode VRAM from 3119 to
1579 MiB with identical tokens, unchanged capture and no measurable decode change.

## 3. The mechanism: provider-owned constants

Don't add an env var or a placement table. Use the existing executor contract,
which already supports provider-owned constants:

1. `ExecutionProvider::prepares_immutable_constant(node, input_idx)` returns
   `true` for the input. The executor skips the ordinary upload **only if every
   consumer slot agrees** (`nxrt-executor/src/selected/build.rs`, `prepared_only`).
   A tied consumer therefore keeps its device copy automatically.
2. `Kernel::prepare_constant_inputs` receives the host bytes and builds the
   storage (`CudaRuntime::alloc_mapped_host_copy`: `cuMemHostAlloc` with
   `DEVICEMAP | WRITECOMBINED`, plus the mapped device pointer).
3. `Kernel::shareable_constant_state` / `adopt_shareable_constant_state` share
   one allocation across shape specializations. Without them, decode (M=1) and
   prefill (M=512) each pin their own 1.5 GiB copy.
4. `Kernel::constant_input_override(idx)` supplies the view. Dispatch errors if a
   promised override is missing.
5. `Kernel::device_graph_resources` registers the owner with capture. In
   `execute`, when capturing, call
   `runtime.require_captured_address_owner(identity, label)` with the same
   identity, so a raw stream capture can't embed an address it doesn't own.
6. Provide a fallback. If page-locking fails, use
   `provider.upload_sealed_constant` and a `TensorBacking::Sealed` view. When both
   placements fail, return one actionable error naming both causes.

Reference implementation: `crates/nxrt-ep-cuda/src/kernels/dequantize_packed_gather.rs`.

## 4. Make the kernel bus-efficient before you move data across the bus

A lane-per-thread kernel that re-reads each block header for every output lane
is acceptable from VRAM but wasteful over PCIe. Stage each selected row chunk
into shared memory with coalesced word loads, then decode from shared memory,
so every selected byte crosses the bus once
(`dequantize_packed_gather_rows`: one CTA per row × 16 KiB chunk of whole
blocks). Fall back to the grid-stride kernel when the staged grid would exceed
launch limits; a launch-limit check must never reject a shape the old path accepted.

## 5. Know the platform ceilings

- **WDDM zero-copy ceiling (#864):** on Windows, a host-mapped read is corrupted
  once the *distinct bytes read per step* exceed about 0.44 GB. Reading a few
  kilobytes from a 1.5 GiB registered table is far below that. Streaming cold
  matmul weights through zero copy is not, and stays capped by
  `ONNX_GENAI_ZERO_COPY_HYBRID_BUDGET_BYTES`. Prove safety by token identity on
  real models, not by reasoning.
- **Module loading:** lazy loading is already the driver default. Forcing
  `CUDA_MODULE_LOADING=EAGER` added 136 MiB on Llama-3.2-3B. Never set it for
  memory runs.
- **KV:** CUDA KV is committed on demand (`cuda_kv: committed_len=`) and stored
  in FP16 by default, so short runs aren't over-reserved. Cap the logical
  maximum with `ONNX_GENAI_CUDA_KV_MAX_LEN` only when a request needs it.

## 6. Validate a placement change

- **Token identity:** compare token streams from the new and old binaries on
  every runnable model. Report any divergence; never average it away.
- **Capture intact:** `cuda_graph: ... fallbacks=0` with the same capture count
  as before.
- **The path is real:** a GPU test that uses a *constant* table (graph inputs
  never reach `prepared_only`). Cover eager and capture-plus-replay, and break the
  host copy once to prove the test fails.
- **Both phases:** check the decode and the prefill peak against llama.cpp.
- **Speed:** a paired A/B on an unthrottled GPU (`clocks.sm` above 1500 MHz).
  Per-op time (`ONNX_GENAI_PROFILE_OPS=1` with `ONNX_GENAI_CUDA_GRAPH=0`) bounds
  the cost of the moved operator when the whole-model A/B is noisy.

## Anti-patterns

- Reporting a VRAM win from one decode run without checking the prefill peak.
- Comparing against llama.cpp at a different context length (`llama-bench -n 128`
  uses a tiny context).
- Choosing placement by tensor size or name ("embeddings go to host") instead of
  by how much of the tensor each step reads.
- Preparing provider-owned storage without sharing it across shape
  specializations, which duplicates it per specialization.
- Recording a mapped or sealed address during capture without
  `require_captured_address_owner`.
- Treating `ONNX_GENAI_ZERO_COPY_HYBRID` as a general VRAM knob. It is a budgeted
  overflow path for weights that don't fit, not a placement policy.

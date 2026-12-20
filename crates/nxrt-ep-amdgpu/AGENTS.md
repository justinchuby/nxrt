# nxrt-ep-amdgpu

Follow the repository [`RULES.md`](../../RULES.md).

## Owns
- Run `nxrt_ep_ops::optimize::standard` on private native candidates. Retain the separate accelerator weight precomputation opt-in. Preserve the plugin source contract when compiling an ORT partition.
- The native Linux AMD GPU EP: provider admission, HIP/HIPRTC kernel modules, HIP device memory/stream ownership, and MIGraphX compilation of admitted ONNX operators.
- Direct bindings for compatible device buffers. Keep transfers explicit when layouts, residency, or ownership require them.
- Pointwise Add specializes equal FP32 shapes and a matching trailing vector; other admitted broadcasts use the general dense-stride kernel.
- HIPRTC pointwise arithmetic and operations using OCML device math compile independently; arithmetic does not depend on device math symbols.
- Standard FP32/FP16 Cast preserves declared storage and rounding at attention cache boundaries; the FP32 Attention path still consumes FP32 operands.
- The strict adapter may select a closed FP16 cache round-trip Attention region. Its arithmetic retains the same current K/V half rounding and causal reduction; public FP16 present ports remain distinct and retain their original logical extents.
- The FP16 cache kernel may use wave-local reduction for a single query with full 64-element key and value heads on a queried wave64 device and compatible compiled permutation ISA. Prefill and other widths retain the general launch.
- The Native strict Device pre-factory option `amdgpu.masked_flash_graph=1` admits only closed gfx942 FP16 cache round-trip regions with an INT64 `[B,P+S]` mask. A private mask converts inside its Flash region; multiple eligible consumers in one strict partition share one BOOL `[B,1,1,P+S]` conversion in invocation-owned Device scratch. Conversion and Flash submit only HIP graphs, without direct kernel submission or eager fallback. This does not register whole-model graph capture or retain borrowed tensor bindings across calls.
- `amdgpu.masked_flash_graph=aggregate` records all admitted shared-mask entries of one strict partition into one invocation-local HIP graph. Only the active Native Device submission may lend bindings for recording. Its fence gates publication and graph retirement; an unconfirmed fence quarantines the graph with its backing. This option does not reuse graph bindings or executables across invocations.
- The private Native retained invocation is a separate opt-in for a compiled aggregate partition. Every shared mask conversion has a distinct, typed scratch port bound from its original input shape; physical capacity is separate from the logical extent. The recorder must acquire the complete compiled scratch route in order before enqueueing. It keeps two disjoint KV generations and exposes only completed Host outputs. No graph or buffer from an unconfirmed submission may be reused.
- A retained aggregate partition can record a verified unbatched packed GetRows call only with Compile-owned table bytes and a direct signed Host index port. Native validates the exact staged upload against the immutable table's row count, keeps its bound endpoint read-only, and certifies it before recording. Ordinary GetRows keeps its synchronous bounds status.
- Retained standalone RMSNorm preserves the exact shape of a previously certified dense FP32 scratch value, borrows the immutable Compile-owned scale, and records the ordinary FP32 HIP math with its dynamic shared memory. The new result inherits geometry, not backing, from the certified input.
- Retained Q5_0 and Q8_0 projections record their original per-row FP32 kernels, with immutable Compile-owned packed weights and a verified dense scratch input. The result preserves the certified leading axes and uses a separate scratch allocation with the canonical output width. Ordinary projection dispatch, including its tiled prefill variants, is unchanged.
- Retained FP32 bias Add records the ordinary trailing-vector specialization with a Compile-owned bias. Its disjoint result scratch preserves every axis of the certified input. Other broadcasts and ordinary pointwise execution are unchanged.
- Retained rotary phase records the existing closed ONNX rewrite from live Host positions and an immutable Compile-owned frequency vector. Its cosine and sine occupy distinct ordered FP32 scratch slots. Retained RotaryEmbedding consumes the exact pair and a certified activation, and records the existing math into separate result storage before masked Flash.
- A retained shared-mask Flash context can feed one verified Q5_0 projection through separate FP32 scratch with the same geometry as its certified query. Its K/V outputs still bind the exact carry pairs. The Q5_0 result can stay in scratch for a certified downstream consumer or terminate at a fenced FP32 Host result; the ordinary public Flash context route is unchanged.
- Dense FP32 Q5_0 projections on qualified gfx942 wave64 hardware can reuse decoded weights across four complete prompt rows for large prefill shapes. Keep original packed bytes, FP32 accumulation order, and the stock path for short prompts, incomplete tiles, and other dtypes/formats/devices.
- Dense FP32 Q6_K projections can use the same tiling on qualified gfx942 wave64 hardware for large prefills with deep, narrow projections; preserve canonical Q6_K block decoding and the stock path elsewhere.
- The EP may select graph regions and rewrite, fuse, lower, or compile them in its claim/compile path rather than interpret them op by op. Reuse shared IR/optimizer mechanisms for common patterns; keep provider-specific optimizations out of the generic runtime.
- Where applicable, the EP chooses physical KV layout and storage and schedules updates internally. Preserve observable ONNX semantics and declared state, device, and ABI contracts: physical capacity must not change logical KV extents or token visibility under masking.

## Device graph replay
- Where the EP and runtime support HIP Graph capture, aim to enable replay by default for eligible steady-state workloads. Warm up kernels and allocate buffers before capture. Require stable shapes and addresses, retain captured resources until graph retirement and in-flight work complete, and keep an eager path for workloads that cannot safely replay or amortize capture.
- Multi-model and multi-component workloads can replay each model or stable stage independently. Keep graph ownership and bindings isolated per session, preserve stream dependencies between stages, and invalidate graphs before replacing or evicting their backing. Combine stages in one graph only when the full boundary and execution order remain stable.
- Before enabling a workload by default, verify output parity, actual replay, and a steady-state benefit on the supported AMD hardware and ROCm stack. For shared-device workloads, also check interleaved model runs and continuation after graph invalidation or model eviction.

## Does not own
- Dynamic factory/ABI registration, CPU fallback, DirectML, model/container import, session orchestration, or serving policies.

## Dependency boundary
- Depends downward on `nxrt-ep-api`, `nxrt-ep-ops`, and `nxrt-ir`. No production dependencies on peer EPs, `nxrt-session`, `nxrt-engine`, or application crates.

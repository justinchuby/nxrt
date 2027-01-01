# nxrt-ep-cuda

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Build the provider and its plugin registration, device configuration and extension callbacks together through `nxrt-ep-plugin`. Production hosts load the dynamic library. Keep direct Rust dependencies confined to tests.
- Use `nxrt_ep_ops::optimize::fold_and_fuse` or its rule-selecting variant on private native candidates. Select weight evaluation for the private candidate. Keep ORT partition claims scoped to the supplied source graph.
- Native CUDA Execution Provider: dynamically loaded CUDA/cuBLAS/cuDNN/cuFFT, NVRTC kernels, CUDA graph capture, and CUDA claim/fusion passes.
- The EP may select graph regions and rewrite, fuse, lower, or compile them in its claim/compile path rather than interpret them op by op. Reuse shared IR/optimizer mechanisms for common patterns; keep provider-specific optimizations out of the generic runtime.
- Where applicable, the EP chooses physical KV layout and storage and schedules updates internally. Preserve observable ONNX semantics and declared state, device, and ABI contracts: physical capacity must not change logical KV extents or token visibility under masking.

## Device graph replay
- Aim to enable CUDA Graph replay by default for eligible steady-state workloads. Warm up kernels and allocate buffers before capture. Require stable shapes and addresses, retain captured resources until graph retirement and in-flight work complete, and keep an eager path for workloads that cannot safely replay or amortize capture.
- Multi-model and multi-component workloads can replay each model or stable stage independently. Keep graph ownership and bindings isolated per session, preserve stream dependencies between stages, and invalidate graphs before replacing or evicting their backing. Combine stages in one graph only when the full boundary and execution order remain stable.
- Before enabling a workload by default, verify output parity, actual replay, and a steady-state benefit on CUDA hardware. For shared-device workloads, also check interleaved model runs and continuation after graph invalidation or model eviction.

## Does not own
- CPU EP kernel implementations (reuse portable host fallbacks from `ep-ops`).
- Session orchestration, file/container parsing, or GenAI policies.

## Dependency boundary
- Concrete EP; depends downward on `ep-api`, `ep-ops`, `ir`, `optimizer`, `quantization`, `cuda-memory`/`memory*`, and `nxrt-tracer` for profiling settings. Must not depend in production on `nxrt-session`, another EP, or `onnx-genai-*`. CPU EP comparisons are test-only.

## [Fusion target](../../docs/architecture/FUSION.md)

Declare private rules locally and expose them only in diagnostic builds. Share
activation recognition. Preserve the observable intermediate rounding of
decomposed FP16 and BF16 Sigmoid and Mul. Check both standalone and plugin
lowering and downstream SwiGLU matches before retiring a private rule.

Use optimizer selection's visibility snapshot when rewriting only ordinary
edges. Recheck live uses before pruning producers. Rebuild the snapshot if
a pass changes graph outputs or nested captures.

Extend the source ablation matrix for every new graph pass. Assert that
exact disable changes only the requested optional registration. Required
and cleanup passes stay present. Run both arms in isolation and in full
provider order. Check which calls survive later passes, including shared
operators and unaffected siblings. Check original boundary names and slots
after reload. Preserve lexical captures when transferring output producers.

## Typed lowering

Use optimizer selection for private intermediates. Keep revision lookup
separate from ordered launch selection and preserve rejection diagnostics
when falling back to the general implementation.

Check private v1 and upstream MatMulNBits through the same projection
rules. Keep Native private registrations out of ORT descriptors. Preserve
the input domain on concatenation and decline unsupported weight rounding.
Use the shared projection-bias rewrite for imported MatMulNBits. Keep
capture eligibility, group index support and post-round launch selection
local. Test overridable initializers separately from persistent banks.

Emit FusedProjectionNBits v1 for Native post-round Add and RMS folds.
Keep slot 4 absent, bias or residual at 5 and gamma at 6. Reserve the
residual and all normalized consumers together with Selection. Recheck
the combined call before mutation and after wire reload. Keep BF16 Add
separate until the kernel reproduces the intermediate BF16 store.
Read ORT projection arithmetic only from the transient compile artifact.

Keep native arithmetic in revisioned private ONNX signatures. Check the
same input contract on registry and graph paths. Revalidate output metadata,
layout and live bindings during graph selection. Keep ORT plugin checkpoints
separate. A tagged standard or contrib node whose arithmetic differs from
its public schema must stay runtime-only until it has its own wire operator.

Declare each native arithmetic signature once in optimizer/private.rs.
Bind the typed variant to its factory in kernels/mod.rs. Match the exact
wire revision and test registry lookup from a reloaded source fixture.
Keep the public ORT registry free of these private factories.

Use SiluMul and GateUpQ4 for native SwiGLU. Preserve round_sigmoid across
both rewrites. Keep gamma at slot 5 and the paired zero points at 6 and 7.
Check layout and immutable backing before selection. Test dynamic sizing,
ordinary and narrow rounding, exact disable and downstream RMS folding.
An ORT Mul can select SwiGLU only through its transient artifact. Keep each
closed activation, dense epilogue and ORT rounding stage on a single
immutable selection snapshot. Preserve result slots for ORT shape plans.
Offer longer dense chains before shorter prefixes and keep capture-
sensitive GEMM opt-in. Rebuild the snapshot between stages and test
downstream behavior on exact disable.

Use the shared storage-attention and NBits bias selectors. Keep physical
extent, capture safety, group-index and dtype restrictions inside CUDA
admission. A host rewrite test cannot certify GPU execution.

Emit RoundedRsqrt and RoundedL2 only in the native CUDA partition. Keep
the intermediate square rounding and the presence of an epsilon Add
explicit. Check the 256-element tree limit both on reload and at launch.
Keep portable export unfused. ORT compilation uses transient arithmetic
artifacts on its advertised shapes. Never read fusion markers from
attributes on a standard Reciprocal or LpNormalization.

Use GatedLinearAttention v1 for Native gated delta rewrites. Preserve the
source head rules, past-state hole and recurrent state dtype. Reuse the
launch geometry for symbolic admission and dynamic output sizing. Reserve
the gate chains with Selection. Keep trajectory outputs on the source path.
Test standalone reload and ORT checkpoints separately. Compare both output
and present state on CUDA, including the per-key decay branch.

Use FixedPairRecordedAttention v1 for the configured Native recording
profiles. Derive geometry from the ports on every claim. Keep the CUDA
profile, resource ownership and launch handles out of the serialized call.
Exercise the strict Device adapter with the source pass removed. Require
the owned INT64 zero check before upload on both paths.

Declare row-major ports in `KernelSpec::PORT_LAYOUT` for recorded
profiles and standalone rewrites. Check immutable bank ownership and
profile geometry in the provider. Validate eliminated intermediate views separately
during source recognition. Keep live device strides checked at submission.

Use `lookup_node` after GGUF specialization for execution, claims and
weight metadata. Keep the exact shared packed call revision and positional
contract from nxrt-ep-ops when adding CUDA-specific device checks.

Check declared FFT layouts with `LayoutConstraint::Contiguous` even for
symbolic batches. Keep bounded output geometry checks for NMS and Unique.

Preserve the final narrow store when folding FP32 RMS wrappers. Use the
native CUDA signature for a result that follows the activation dtype.
Test reloaded residual consumers and keep portable export unchanged.

## Module boundaries

Keep residency constructors in the parent so paging initialization remains auditable. Split reservation, prefetch, mapped access, VMM and rollback by ownership boundary. Keep GQA preparation source bytes and prelude order stable.

Keep the optimizer pass order explicit in the parent. Group pattern implementations by rewrite family. Keep runtime allocation, transfers, fences and capture separate. Store long CUDA literals alongside the owning kernel and preserve the exact bytes and include order passed to the compiler.

Aim for focused modules around 500 lines. Review responsibilities around 1,000 lines and prefer splitting independent concerns above 1,500. For files over 3,000 lines, document why the unit belongs together, such as a generated table or a single shader source. Preserve public paths and keep shared test fixtures under the owning module.

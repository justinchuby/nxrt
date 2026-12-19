# EP Plugin & External Memory ABI Architecture

This document defines the single authoritative plugin wire contract for `nxrt`.

## 1. Execution Provider Plugins: Standard ORT EP C ABI + Versioned nxrt Extensions

Every EP plugin `cdylib` speaks the **standard ONNX Runtime Plugin EP C ABI** as its base layer:

- Required base symbols: `CreateEpFactories` (and `ReleaseEpFactory` for factory teardown), returning standard `OrtEpFactory` / `OrtEp` / `OrtNodeComputeInfo` vtables.
- **Third-party compatibility**: Any standard ORT EP plugin loads into `nxrt` with zero nxrt-specific exports.
- **Upstream compatibility**: First-party plugins (`nxrt-ep-cpu-plugin`, `nxrt-ep-cuda-plugin`, `nxrt-ep-drift-plugin`) remain standard ORT EP plugins usable inside upstream ONNX Runtime.

### Single Extension Discovery Entry Point (`nxrt_ep_query_extensions_v1`)

Plugins that opt into nxrt-native capabilities export **one** additional C symbol alongside `CreateEpFactories`:

- C header: [`crates/nxrt-ep-api/include/nxrt_ep_extensions.h`](../../crates/nxrt-ep-api/include/nxrt_ep_extensions.h)
- Rust contract: `nxrt_ep_api::abi::extensions` (`NxrtEpExtensionsV1`, `QueryEpExtensionsV1`)

Design invariants (fail-closed):
1. **Size & version negotiation**: The host initializes `struct_size = sizeof(NxrtEpExtensionsV1)` and `version = 1`. Mismatched `version` or truncated `struct_size` fails load immediately.
2. **Explicit capability bitmask**: Every optional callback in the extension table has a dedicated `CAP_*` bit. Unknown bits outside `CAP_KNOWN_MASK` fail closed; advertised bits with NULL pointers fail closed; unadvertised slots are ignored.
3. **Panic containment & explicit ownership**: Every `extern "C"` entry catches panics before returning across FFI, and every owned handle has a paired release callback (plus optional `query_unload_readiness` for teardown gating).
4. **In-kernel resource envelopes**: Per-invocation host resource/arena bindings flow through the versioned `resources.rs` envelope inside `OrtKernelContext` (preserving raw pointer provenance under Miri Stacked Borrows).

Legacy plugins and C test fixtures that do not export `nxrt_ep_query_extensions_v1` fall back to individual legacy symbol probing; new plugins MUST export `nxrt_ep_query_extensions_v1`.

`CAP_DEVICE_ALIAS_V1` certifies exact device aliases for the actual compiled partition, not for an operator name. The writer must accept aliasing and no later operation may read the old input. The host checks exclusive ownership, registered allocator identity, and equal dense geometry before exposing the same allocation as a read-only input and writable output. An in-place step consumes its input owner and publishes the output only after completion; a failed step cannot restore the previous state.

`CAP_DEVICE_BACKING_V1` exposes partial device backing through the configured factory. The host and plugin validate each byte range against its live allocation before an atomic growth operation. Runtime copy callbacks also verify committed coverage on each Device endpoint; a reserved address is not proof of backing. New mappings keep the virtual address and existing bytes intact; callers must initialize the new bytes before reading them. Factories without on-demand backing or with a governor that cannot admit the requested mapped growth reject the operation rather than substituting eager memory or dropping the budget requirement.

Native Device invocations can consume a typed allocation from their own configured CUDA factory. An in-place step returns that same owner, not an ORT allocator wrapper around a borrowed pointer. Partial backing is permitted only when the caller can prove the actual kernel's read/write footprint is mapped and all previous work is ordered.

`CAP_DEVICE_COMPUTE_CAPTURE_V1` admits the actual warmed plan. The fixed invocation owns its state, I/O, and exact scratch sequence through graph retirement; ordinary calls to the same plan are refused while it is captured. Replay queues small input changes on the graph stream without allocating Device storage, checks the completion latch, and leaves outputs resident until an explicit readback or handoff. Stable in-place allocations may grow backing without rebinding. Failed completion never publishes an output or releases potentially live storage.

`StrictDevicePluginSpec::from_cuda_factory` attaches a Session (or an Engine trusted Device model) to an already configured CUDA factory. Compilation uses the pinned image and retains the registered device even if the file at its former path is replaced. The Session can prepare exactly the aliases admitted by the compiled partition; the Engine's named-turn path still requires rollback-safe replacement state.

For eager caller-owned I/O, prepare a strict resident plan without aliases, allocate its output buffers with `allocate_output_buffer`, and call `run_into` with completed resident inputs. Each distinct binding must match the resolved port and the exact device allocation scope. `completed()` exposes the output only after Compute acquires it and the invocation fence succeeds; a fenced failure permits reusing the backing, while an unfenced failure withholds it and retains all owners. This path does not stage through Host memory. Partial CUDA backing remains confined to the explicit unsafe binding API.

`into_completed()` hands the completed owner to the next invocation without transferring bytes. `read_output_buffer()` explicitly copies just one completed output to Host, so a text decoder can read logits while KV remains resident.

`GovernedDeviceV1` authorizes ordinary Device leases only. Native host configuration defaults to non-lending and preserves explicit policy requests. A configured Native CUDA factory refuses requested KV/weight lending instead of substituting an ungoverned factory or independent lending authority. The missing contract is a host-owned allocator registration and mapped-growth grant whose physical spend, retained failures, and release receipts settle against the same `ProcessMemoryManager`. An ordinary lease or the existing range-only backing callbacks cannot represent that transaction.

The host-side `RegisteredMappedPool` uses one exclusive physical-handle checkout per grant under an existing Device quota delegation. The authority must expose its configured physical ceiling, not just free capacity. The host converts the grant against the registered standing lease only on a new handle, keeps cache hits on their existing charge, and distinguishes mapped attribution from physical ownership. The ordinary configured Native factory still refuses lending; the typed dense-input contract is unchanged.

The optional Native cold-checkout exchange is separate from factory V1. It snapshots an opaque allocation and pool generation, prepares host funding without a provider lock, revalidates and pins the same generation, and invokes one already-funded checkout. Physical disposal requires the provider's separate owner receipt even when mapped attribution is zero. The exchange requires the actual provider pool to have been enrolled on the host standing lease **before** its first physical acquisition; copying the identity of an existing V1-funded pool would charge it twice. The opt-in CUDA cold factory reserves one real VMM granule without a V1 physical lease. It must enroll before exposing the checkout table, rejects ordinary allocation and additional live checkouts, and does not change the standard or configured V1 factory's refusal.

The experimental Native bounded-batch exchange can pair a mapped pool with a configured compute factory using the same registered Device authority. The pool reserves in that factory's CUDA context and accepts only the exact consumer and live receipts covering the resolved dense port. A binding consumes those receipts and pins the range for exclusive eager output. Funded submission and readback exclude capture through their completion checks. Only a successful, fenced invocation publishes a resident tensor; an unsuccessful fence retains all input and output owners and their Device charges. Deferred retirement owns the backing and charge even if both the pool and tensor are dropped. Busy or temporarily pending receipts are retried; terminal unproved disposal remains charged and is not reported as settled. This exchange neither changes V1/ORT nor enables capture, in-place aliasing, or partially backed dense inputs.

The opt-in Engine `native_cuda_funded_kv` mode stages separate append successors as one bounded mapped batch on the existing process manager and Device authority. The caller's `MemoryAuthorityProvider` must register its actual Device authority and delegate Device quota before model load. Engine does not create, replace, or release a process delegation. The mode requires resident weights, managed lending, and a complete eager text decoder; it rejects a candidate exceeding the pool geometry or budget before dispatch. The existing named turn owns the prior state until successful completion and publication. Logits and non-KV ports keep their existing eager allocations.

The Native CUDA plugin advertises candidacy for verified `pkg.gguf` Float32 packed projections and row gathers through the existing optional model-function callback. The Native host verifies both the declaration and the executable body, and CUDA validates the actual call ports and kernel support before claiming it. Retaining those functions keeps the packed weights from expanding into dense invocation scratch; it does not change the Device lease limit or enable Host fallback.

Funded eager text supports buffered greedy prompt lookup. Named committed-batch streams support ngram-simple, map-k and ngram-mod. The existing Native verifier compares all requested target logits rows. On partial acceptance it restores the prior Device owners and replays only the accepted prefix rather than treating a dense longer tensor as a shorter view. Logits are read explicitly; target KV does not stage through Host. Each stream quantum commits Device KV and logical history, including any n-gram checkpoint, before releasing its batch. Named append-only text can resume on the same resident owner; legacy per-token delivery does not speculate. Cold replacement, anonymous resident streaming, PCM, and separate decoder proposers remain unsupported on this path.

The windowed CUDA image worker retains its CPU projector and checked Host embeddings and positions. The configured CUDA plan uploads those inputs explicitly, uses resident KV for continuation, and drops the disposable owner on success or abort. Image projection remains after scheduler and window admission; physical prompt rows and the loaded CUDA KV limit apply independently of lexical token count.

For a checked Rust-side plan, `MappedGrowthBounds::new(mapped_bytes, new_physical_bytes)` reserves mapped attribution and possible new purchases independently. The physical bound cannot exceed the mapped bound, and zero purchase is valid. `prepare_mapped_growth_with_bounds` checks physical headroom after reclaim; the exact standing lease still converts the token under the authority's spend gate. A smaller purchase bound does not certify reuse. The Native cold table remains unchanged. A future batch must pin and revalidate the cached owner generations used to size that plan, report exact per-owner rollback or disposal separately from mapped bytes, and publish no KV state until the batch commits.

The experimental Native table has optional bounded-batch slots. The opted-in CUDA cold factory advertises them only for a multi-granule virtual reservation (up to 64 disjoint aligned granules). The host recomputes both bounds from exact already-mapped, cached, and cold-purchase entries, prepares outside provider locks, and revalidates the one-shot snapshot before converting the standing lease. Each returned owner has its own mapped, cached, disposed, retained, or unknown disposition. CUDA cache return issues a fresh receipt for the same physical handle; a partial or unknown batch never publishes new KV, and pool ownership stays charged until its own terminal evidence. No device pointer or Engine integration is exposed. Ordinary CUDA and ORT factories do not advertise these slots.

The Native host marks `CreateEp` as compile-only with the reserved `nxrt.internal.compile_only` session option. The exported EP still uses its kernel descriptors to check claims and types, but does not publish an ORT kernel registry to a host that only executes compiled partitions. External ORT continues to receive its normal registry.

The strict Device boundary includes only actual graph values. An omitted ONNX input or output slot remains absent inside the compiled partition; it does not add an invocation port or waive schema and kernel admission.

### Runtime Discovery for First-Party CUDA Plugin (`ONNX_GENAI_CUDA_EP_LIB`)

`nxrt-ep-api::abi::cuda_plugin::discover_cuda_plugin_library()` locates `libnxrt_ep_cuda_plugin.so` / `nxrt_ep_cuda_plugin.dll` in deterministic order:
1. `ONNX_GENAI_CUDA_EP_LIB` (explicit full path override; fails closed if missing).
2. Registered search roots (`set_cuda_plugin_search_paths`, e.g. installed Python wheel roots).
3. Sibling of `current_exe()` (covers `target/{debug,release}` and colocated binary distributions).

### Runtime discovery for the AMD GPU plugin

On Linux, build `nxrt-ep-amdgpu-plugin` and install
`libnxrt_ep_amdgpu_plugin.so` beside the application. Explicit `Rocm` device
selection in `SessionBuilder` opens this image through the standard dynamic
plugin loader. The factory binds the selected HIP ordinal and uses the same
HIP stream for the shared device allocator, copies, and MIGraphX execution.
ROCm must be installed under `/opt/rocm`; the runtime does not link the AMD
provider or ROCm libraries.

The initial AMD GPU plugin accepts contiguous, rank-2 FP32 `MatMul` at ONNX
opset 29 only. Older graphs can use the Session's standard opset conversion
policy; the plugin itself does not convert them. It uses the strict Device
profile: unsupported graphs fail to load instead of running on the CPU.
`Session::run` stages host
boundaries explicitly; compatible resident plugin invocations can feed a
device result directly into a later invocation.

For a complete strict Device claim, the Native host verifies that the node
membership and full source boundary match exactly, with no duplicates. The
Compile projection and invocation then use the model's declared port order,
not the order in which the claimed nodes encounter their inputs and outputs.
Referenced provider-owned initializers stay in the Compile projection, not in
the invocation input list. Unused initializers are not projected or uploaded.
The plugin still routes its internal kernel slots.

### Closed rewrites with strict Device initializers

A Native strict Device factory that already owns immutable initializers can
set `ExportedFactory::device_initializer_rewrites`. The adapter replays the
provider's deterministic `custom_passes().closed_replacements()` in
GetCapability and Compile on the original flat, complete partition. Providers
must prove the replacement's operator semantics and implement its plugin
kernel; the adapter checks region closure, the committed input/output
boundary, and executable routing.

A replacement that needs a nonserialized proof can attach it with
`Node::set_required_runtime_artifact` before returning the detached node. The
adapter rejects artifacts on source nodes, optional replacement artifacts, and
previously bound replacement artifacts. Only the validated target graph issues
the fresh proof, and a node carrying it must be claimed as an unscoped graph
kernel. The provider can check the live node with
`Graph::owns_required_runtime_artifact` and must verify the proof's
configuration and ordered bindings. ONNX encoding still rejects nodes with
required artifacts.

Only immutable, Host-held values in recognized shape operand slots (such as
`Unsqueeze` axes) are copied for matching, with a 512-byte limit per tensor.
Only those shape dependencies may be consumed by the rewrite without a runtime
operand. All Device weight binding still uses the original source initializers
and their provider's existing upload and release contract. Arbitrary graph
passes, new initializer backing, staged Device claims, and CPU fallback are not
part of this opt-in. The ORT and nxrt C ABIs do not change.

## 2. Shape Specialization & One-Model-For-All-EPs Rule

**Portable ONNX graphs and inference metadata remain symbolic and EP-agnostic; static-shape specialization is an EP compile-time responsibility, never a universal model constraint.**

- **Do not enforce static shapes across all EPs.** Dynamic EPs (CPU, CUDA, Metal, ROCm) rely on symbolic dimensions (`batch`, `sequence`, `past_seq`) for continuous batching, ragged `token_packed` multimodal inputs, and paged KV caches whose memory scales with active tokens rather than `max_context`.
- **Static-only EPs own specialization at compile time.** An EP targeting hardware that requires fixed shapes (for example NPUs, CoreML/ANE, or mobile DSPs) **MUST** handle symbolic portable graphs inside its own claim/compile path by:
  1. binding symbolic dimensions (`batch`, `sequence`, `past_seq`) to fixed compile-time shape buckets (e.g., `batch=1`, prefill chunk buckets such as `seq ∈ {64, 128}`, decode `seq=1`, fixed `max_context`);
  2. lowering symbolic attention and growing KV state contracts (`state_service` groups) into fixed-capacity static buffers / masked ring or indexed-scatter kernels without requiring a separate NPU-only source graph; and
  3. padding incoming dynamic inputs to the selected compiled bucket and respecting `ValidTokens` / `padding.valid_lengths` (or declining cleanly with an actionable diagnostic when a shape exceeds compiled bounds).
- **Dynamic EPs may still specialize internally.** Dynamic EPs (such as CUDA Graph capture) may freeze shapes or bucket internally at capture time, while continuing to accept the same symbolic graph and metadata without forcing static shapes onto the package.
- **Explicit static packages remain supported, not mandatory.** When a producer explicitly ships a fixed-capacity graph (`TensorDimension::Fixed` + `StateUpdate::IndexedScatter` + `PortRole::ValidTokens`), every EP honors its declared contract directly; no EP may reject symbolic packages merely because another EP prefers static shapes.

## 3. External Memory Mechanisms (`nxmem`)

External memory allocators (ordinary allocation, optional lazy virtual backing, optional shared physical prefix mapping) are orthogonal to EP graph execution and use the standalone dependency-free `nxmem` C ABI (`crates/nxrt-memory-abi`, `crates/nxrt-memory-host`).

## 4. Retired Parallel EP ABI

The earlier experimental parallel non-ORT EP ABI (`onnx-runtime-ep-nxrt-{abi,export,host,testplugin}`) is superseded by the ORT-extended contract above, which retains its version/size/capability-bit/fail-closed/unload-readiness invariants without maintaining a second incompatible EP wire protocol.

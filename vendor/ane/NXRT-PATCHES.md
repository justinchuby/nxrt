# nxrt-ane-bindings

This package carries the MIT-licensed [Computer Graphics Tools ANE bindings](https://github.com/computer-graphics-tools/ane/tree/ff3dfdb0af57d5d6624fc48ba94f9773b2ea547e/crates/ane)
used by nxrt. The upstream registry release lacks the API used by the provider.
The upstream source, README and license are included. The library root gates
the code to Apple Silicon macOS and adjusts the README path. The manifest
uses the nxrt version, expands upstream workspace dependencies and omits
upstream examples and doctests. Omit the unused private event_sequence
and w8a8 modules and their imports. Run rustfmt on the retained sources. This package uses private Apple APIs.

Pass the compilation descriptor through to the model loader. NXRT adds
`require_cached_model` for strict, local reuse of a warmed program.
Only the normal compile path may stage and clean up source files or purge
a stale entry. Preserve the explicit cache miss and load errors on refresh.

The optional `share_loaded_program` policy indexes live stateless models by
quality of service and SHA-256 digests of the MIL and ordered weight chunks.
Hash before constructing a native descriptor using CommonCrypto from libSystem.
Use at most eight workers per load, including the calling thread. Look up
and publish under the lifecycle lock.
Weak references preserve last-owner unload. Each executable retains its own
request cache. Strict system-cache loads bypass this index.

Keep the minimum surface request in `TensorSpec::requested_surface_bytes`.
Use `surface_page_bytes` for page-rounded admission and verify the returned allocation.
The allocator and NXRT's feedback admission use the same size rule.

Keep the mapped request for caller-supplied results in an executable's
asynchronous submission through completion. A caller draining it after
cache eviction or executable destruction can then release surface grants
without racing deferred request cleanup.

Keep `Executable::with_private_requests` for externally bound state. Share
the loaded program and procedure, reject graph-owned variables and give
each execution instance an empty request cache. Normal clones intentionally
share the cache.

Preserve `TensorData::read_bytes_into` for direct readback into uninitialized
Host storage. Both copy directions use the contiguous suffix of a validated
layout and skip padding. Keep the independent address and lease tests in
`tensor_data/transfer_tests.rs` when refreshing the bindings.

To refresh, copy the upstream crates/ane/src directory, README.md and LICENSE
from a reviewed revision, reapply the library root changes, reconcile
the upstream Cargo manifests, and test nxrt-ep-ane on Apple Silicon.

Expose TensorData::write_f32_from to convert dense input lanes directly
into the logical runs of padded FP32 surfaces under a single write lease.

Preserve `TensorData::write_u16_from` alongside `write_f32_from`. Both use
the same surface lease and stride traversal. The ANE provider validates
INT64 Gather indices before converting directly into UInt16 surface lanes.

Give each broadcast multiplication its own MIL constant for a last-axis
scale vector. Reusing one symbol across different broadcasts can apply lane
zero to every feature on ANE. Keep payload deduplication in WeightFile.

Allow stateful UInt16 converters in dense logical order. The provider
computes per-row Gather offsets as it fills a strided index surface.

Use sampled hashes for large weight blobs during graph lowering and MIL
weight file indexing. Preserve exact equality checks, first-use offsets
and record alignment even when different payloads have identical samples.

Re-export the existing `SurfaceLock` guard for strided Host transfers under
the same IOSurface lease and locking rules as dense transfers.

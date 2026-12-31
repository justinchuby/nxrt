# Parameter adapters

**V3 target · host step** · `pkg.nxrt.adapter_overlay@1`

[Selection example](../../examples/inference_metadata/v3/10-lora-adapter-selection.yaml)

An overlay transforms an activation against a declared base. A tokenizer
or request renderer cannot satisfy this contract. The trusted provider
resolves the target manifest, artifact table and loader capabilities.

- Each target identifies a component, initializer, operation, dimensions,
  rank, dtype, scaling and relevant ports. Check these against the actual
  graph. Reject duplicate IDs, missing targets and incompatible weights.
- Resolve artifact identity, revision, target keys, local bytes, format
  and scale encoding. Apply the encoded scale exactly once. A package
  path is data and cannot load native code.
- `input` and `base` carry compatible activations. For batch B and positive
  `max_adapters` K, `segments` and `scales` have shape [B,K]. Integer
  `counts` and Boolean `active` have shape [B]. Each participating count
  is in [0,K]. Resolve only the selected IDs and require finite scales.
  Apply overlays in declared order. A zero count preserves the base.
  The result binds `output`.
- Preserve row associations during compaction. Include selected identities,
  revisions, scales and order in every dependent cache key. Concurrent
  selections cannot mutate a shared base.

**Checks.** Compare mixed selections against separate calls. Exercise
a zero count, a missing artifact, an invalid rank and an out-of-range
segment. Verify failure precedes publication and no other row changes.

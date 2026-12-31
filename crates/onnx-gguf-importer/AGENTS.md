# onnx-gguf-importer

Follow the repository [`RULES.md`](../../RULES.md), especially Rule 7.

## Owns
- [V3 target](../../specs/inference/AUTHORING.md) — Supply source facts and component contracts for shared program authoring. Reuse the same facts for direct import and export, including companion models. Leave tokenizer asset resolution to model I/O.
- Interpret GGUF architecture declarations, tensor roles, original storage views, source quantization conventions and companion pairing.
- Resolve executable source facts only from admitted groups. Keep header-only inspection distinct and report any unresolved payload obligations.
- Translate admitted facts to Mobius model builders without splitting or copying original payloads. Keep explicit source aliases and original byte ranges with their owning loader.

## Does not own
- Container parsing or memory mapping, reusable graph topology, state storage, session execution, or EP policy.

## Dependency boundary
- Depends downward on `nxrt-loader`, `nxrt-mobius`, `nxrt-ir`, and `nxrt-metadata`. Session and EP dependencies are for tests only.

## Authored graph checks

Route new Native fixtures through the shared Mobius test helper
[`quality::checked`](../nxrt-mobius/tests/support/quality.rs) at the common
graph construction or session boundary. Include retry builds and inspect
before provider optimization. Preserve independent scalar and state checks.
Use `quality::comparison` only when a fixture deliberately repeats a module
on identical operands to compare its separately exported results.

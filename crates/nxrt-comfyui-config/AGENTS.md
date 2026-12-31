# nxrt-comfyui-config

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- [V3 target](../../specs/inference/AUTHORING.md) — Translate supported nodes and links to explicit peer programs with the [v3 Program Builder](../../docs/architecture/INFERENCE_PROGRAM_BUILDER.md). Use declared ports without linking Mobius or loading graphs. Report unresolved artifact checks to assembly. A declaration alone cannot certify a runnable package.
- One-way importer lowering ComfyUI API-format workflow JSON into canonical `nxrt-metadata` workflow declarations.

## Does not own
- Graph execution, model loading, HTTP serving, or runtime session/EP logic.

## Dependency boundary
- Standalone metadata importer; depends only on `nxrt-metadata` and JSON parsing.

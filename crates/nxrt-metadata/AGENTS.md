# nxrt-metadata

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Keep the compiled workflow and its state plan consistent. Execution provider grouping and capture handles stay out of the metadata IR.
- Model-independent proposal state, recurrence, port and rollback contracts. Model-specific graph recognition and metadata generation belong to Mobius. Never introduce an architecture-specific cache policy here.
- Preserve registered wire IDs and versioned semantics when changing internal names. Use structural proposal types for recurrence and masked blocks.
- Canonical `InferenceMetadata` schema, parsing, validation, and lowering of model-declared workflow/decoder/adapter/realtime contracts.
- Transport-neutral tool protocol declarations, argument schema normalization, generation spelling and envelope grammar sources, and output parsing. Compilation and request policy stay above this crate.
- Actual tokenizer ID membership shared by model loading and grammar projection.

## Does not own
- Model weight I/O, ONNX graph execution, runtime EP probing, or HTTP/CLI policy.
- Implicit default elision on semantic fields (keep serialized metadata self-contained).

## Dependency boundary
- GenAI contract crate; pure schema/validation with minimal dependencies. Must not depend on `nxrt-engine`, `nxrt-session`, or EPs.

# nxrt-metadata

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Own the [v3 Program Builder](../../docs/architecture/INFERENCE_PROGRAM_BUILDER.md) in `program::builder` (design target). Construct ordinary documents with scoped handles and hygienic names. Share validation with parsed declarations. Accept supplied port facts without importing graph IR or Mobius. Keep graph inspection, task recipes and asset I/O outside the builder.
- Declare and validate paired speech preprocessing, prompt choices, timing heads and cross-program slot roles. Leave token selection and alignment to the engine.
- Own the inference metadata wire revision, typed document defaults and pre-parse version gate. Keep extension and package-container revisions independent. A bare graph needs no document.
- Describe prompt templates as package assets. Application protocols do not prescribe graph ports or generation algorithms.
- Define one portable relative artifact path vocabulary for graph, tokenizer and weight declarations.
- Derive session carriers from the compiled workflow’s resolved state plan once. Keep live values and publication outside metadata.
- Resolve recovery dependencies across typed group interfaces. Keep the component index in the compiled state plan.
- Validate unique opaque slot membership and graph bindings, and order implicit accesses alongside tensor carries. Leave graph proof to the session.
- Keep state group management independent of graph bindings. Tensor axes, port templates and observable alias constraints belong to the tensor binding.
- Declare branch authorization and directed recovery dependencies. Validate their closure and external effects. Live stores determine recoverable positions.
- Keep the compiled workflow and its state plan consistent. Execution provider grouping and capture handles stay out of the metadata IR.
- Model-independent proposal state, recurrence, port and rollback contracts. Graph recognition belongs to the graph frontend. Importers and reusable workflow helpers supply model-specific declarations. Never introduce an architecture-specific cache policy here.
- Use structural names for proposal kinds and extension IDs. Update producers, fixtures and the schema together. Do not add legacy package aliases.
- Canonical `InferenceMetadata` schema, parsing, validation, and lowering of model-declared workflow/decoder/adapter/realtime contracts.
- Transport-neutral tool protocol declarations, argument schema normalization, generation spelling and envelope grammar sources, and output parsing. Compilation and request policy stay above this crate.
- Actual tokenizer ID membership shared by model loading and grammar projection.

## Does not own
- Model weight I/O, ONNX graph execution, runtime EP probing, or HTTP/CLI policy.
- Implicit default elision on semantic fields (keep serialized metadata self-contained).

## Dependency boundary
- GenAI contract crate; pure schema/validation with minimal dependencies. Must not depend on `nxrt-engine`, `nxrt-session`, or EPs.

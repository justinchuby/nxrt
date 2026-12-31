# onnx-torch-importer

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- For [v3 export](../../specs/inference/AUTHORING.md), use the Mobius graph adapter to the [v3 Program Builder](../../docs/architecture/INFERENCE_PROGRAM_BUILDER.md). Preserve a checked product for publication and derive JSON from its typed declaration. Preserve mutations and initializers even for bare export. Delegate destination rebinding to the writer.
- Pure-Rust (`#![forbid(unsafe_code)]`) PyTorch `.pt2` archive importer lowering ExportedProgram graphs into opset-29 `nxrt-ir::Graph`, keyed weights, and optional metadata.
- Source arguments, compute casts and diagnostics for `aten.linear.default`; delegate dense projection geometry and emission to Mobius.
- Source defaults, casts, unit scale and Float64 decomposition for `aten.rms_norm.default`; delegate the standard RMS node and its geometry to Mobius.
- Source axes, casts, unit scale and live statistics for ATen layer norm; delegate the standard LayerNormalization node contract to Mobius.
- Source arguments and index coercion for `aten.embedding.default`; delegate axis-zero row lookup to Mobius. Keep `embedding_renorm` lowering in the importer.
- PT2 mutation origin, literal defaults, hints, and metadata publication policy. Validate program bindings after the last rewrite, then pass the graph, original owner and canonical declaration through Mobius assembly.
- Scoped lowering of explicitly registered pure tensor source operators into portable standard ONNX. Never dispatch them at runtime.

## Does not own
- Runtime session execution, EP compilation, or emitting `com.microsoft` ops (Rule 2).
- CLI argument handling or session wiring; the `onnx-torch-importer` binary lives in `nxrt-cli`.

## Dependency boundary
- Frontend importer; depends downward on `nxrt-ir`, `nxrt-loader`, `nxrt-shape-inference`, `nxrt-optimizer`, `nxrt-metadata`, and the `nxrt-mobius` graph construction library. `nxrt-session` is a development dependency for native CPU execution tests only.

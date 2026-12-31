# onnx-transformers-importer

Follow the repository [`RULES.md`](../../RULES.md), especially Rule 7.

## Owns
- Resolve paired speech tokenizer inventories, processor settings and control tokens from the local checkpoint. Return one portable assembly for export.
- Select export graphs from checkpoint configuration and supply task-specific workflow metadata.
- For [v3 authoring](../../specs/inference/AUTHORING.md), supply checkpoint token facts to shared generation helpers. Compose ASR and forecast programs from their actual components. Keep source interpretation independent of execution.
- Resolve explicitly supported local Transformers configuration and SafeTensors tensor roles into source-neutral Mobius declarations.
- Admit app-selected architecture/config revisions and validate their returned bindings against the same SafeTensors index as the built-in frontend.
- Describe the original retained storage dtype and layout; reject unsupported or ambiguous configurations instead of substituting model behavior.
- Translate supported checkpoint processor declarations into source-neutral preprocessing metadata, without executing them.

## Does not own
- Container/index range validation, model topology, Hub downloads, execution of custom source code, tokenization, session execution, or EP policy.

## Dependency boundary
- Depends downward on `nxrt-loader`, `nxrt-mobius`, `nxrt-ir`, `nxrt-memory-api`, and the portable `nxrt-metadata` contract. GGUF and sessions are test-only.

## Native graph quality

- In the BERT Native suite use `crate::checked_model(graph, weights)` before selecting the provider. In the Llama Native suite use the shared `session` helper. Both check authored graphs before runtime optimization.
- For fixtures that need another session API, call `quality::assert_clean(&graph)` before handing the graph to the runtime. Keep model-specific numerical, state and fusion assertions alongside the shared checks.

# nxrt-model-io

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- [V3 target](../../specs/inference/AUTHORING.md) — Bind final paths by component identity, check asset closure and reject conflicting declarations within a selected representation. Preserve all peer programs and host requirements without inventing task semantics.
- Inspect bounded workflow metadata before asset loading. Preserve archive identity and recheck directory declarations during selection.
- Collect portable workflow files and publish archives without overwriting existing paths. Delegate ZIP layout to onnx-model-package.
- Publish independent copies of external weight files by default. Omit checkpoint files when the caller requests binding by name.
- Publish single-graph models and finished Mobius assemblies through one portable package writer. Deduplicate original backing files across components and project the manifest and workflow to the selected graph format.
- Discover ONNX representations via the loader classifier. Respect explicit artifact choices, then decoder names and binary, TextFormat, ProtoJSON precedence.

- Admit selected workflow tensor inputs from bounded package members. Retain immutable source bytes and materialize private values under the declared contract.
- Discover managed workflow directories and single-file packages before ordinary source import. Keep source classification and bounded entrypoint resolution together.
- Resolve and validate declared chat templates and tokenizer assets from the same pinned source as the program.
- Resolve only the selected graph entrypoint and declared tokenizer from a bounded native document in a directory or pinned ZIP archive. Verify selected ZIP members before mapping. Keep package path confinement independent of runtime policy.
- Load PipelineAssets from an admitted directory with caller-provided limits. Share graph declarations and tokenizers without opening sessions or rereading workflow metadata.
- Build session-free GraphIoMetadata from graph declarations using the typed port contract in nxrt-ir.
- GGUF model tokenization, legacy tokenizer layout adapters, and bounded decoder stages shared with the engine. Use the upstream tokenizers crate directly.
- Backend-neutral model asset discovery, config/tokenizer/chat-template loading, decoder I/O role contracts, and source format inspection. Owns exact/discover GGUF role identity and the default bounds for GGUF header/group inspection; callers own opening members.
- GGUF catalog primary and sidecar ranking, filename shard grouping, selected-role validation, and whole-role companion changes. Callers admit and bound the catalog and control file access.
- Coarse on-disk source estimates, separate from loader admission and resident memory accounting.
- Exact and resumable cached asset inventory verification through a caller-owned directory capability, and opening directories for supported durable flushes. Authentication, quotas, mutation, and transaction ordering remain with the cache owner.
- GGUF and PEFT LoRA configuration, header inspection, and normalization of exact saved factors using the shared loader and quantization codecs. The caller authorizes the source, supplies memory admission, and binds factors to a model.

## Does not own
- Model execution, decode loops, KV cache management, or HTTP serving.
- Hardware/driver probing, device allocation, or executing transfers. Expose tensor geometry and backing identity; the executing backend consumes them.

## Dependency boundary
- GenAI ingress/policy crate; depends downward on `nxrt-metadata`, `onnx-model-package`, `nxrt-loader`, `nxrt-quantization`, and `nxrt-ir`. Must not depend on `nxrt-engine` or `nxrt-session`.

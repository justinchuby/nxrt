# nxrt-cli

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- [V3 target](../../specs/inference/AUTHORING.md) — Map user intent to bare, embedded, sidecar or package output. Pass the destination to the shared writer. Keep document edits and program construction out of the CLI.
- Route nxrt pack and nxrt import --package to shared workflow publication in nxrt-model-io.
- Map --exclude-weights to name-based external initializers for GGUF and Transformers.
- Route named GGUF sources to the same decoder admission as native generation.
- Route local checkpoint directories to the Transformers frontend and use shared external-data export.
- Route model_index.json to the Diffusers frontend with explicit pipeline geometry and schedule. Delegate assembly publication to nxrt-model-io.
- Map nxrt import and the PT2 convert command to shared file and package writers. Derive file format from the named destination.
- Unified CLI and interactive REPL (`serve`, `generate`, `import`, `show`, `list`, `transcribe`, `profile`) mapping CLI arguments to engine/server APIs.
- Opt-in `onnx-torch-importer` binary (`pt2` feature) mapping inspect, convert, and run commands to the PT2 importer and native CPU session APIs.

## Does not own
- Backend session options and runtime library discovery. Use the Engine model entry points.
- Duplicated inference loops, tokenizer/template logic, container parsing, or EP/hardware execution logic.
- Protocol logic that diverges from `nxrt-server` or `nxrt-engine`.

## Dependency boundary
- Top-level surface; depends downward on `nxrt-engine`, `nxrt-server`, and GenAI policy crates. Nothing in the workspace depends on it.
- The `pt2` binary calls `onnx-torch-importer` for ingestion and `nxrt-session` for execution; it does not parse archives itself.

Keep command and preset configuration Native. Expose device selection without a decoder switch. Run ORT comparisons in dedicated reference tests.

Forward `web-ui` to the server. Keep conversion commands out of the standalone server dependency graph. See [native releases](../../docs/server/NATIVE_RELEASES.md).

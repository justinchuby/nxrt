# nxrt-capi

[Unified SDK target](../../docs/architecture/SDK_DESIGN.md#one-application-sdk) — Expose optional generation controls through workflow descriptors and handles. Reuse the model, cancellation and stream lifetimes. Delegate selection and feedback to Rust application drivers.

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Marshal decoder requests and foreign sampler callbacks through Workflow. Transfer each sampler once and delegate token selection and execution to the Rust engine.
- Optional package support delegates the default graph and its external data to nxrt-loader. Keep workflow policy outside the C ABI.
- Optional text C ABI marshaling delegates local tokenizer.json loading, encoding and decoding to the workspace tokenizers library.
- Optional Hub C ABI marshaling delegates artifact selection, validation and installation to nxrt-hub. Keep the default runtime free of Hub dependencies.
- C ABI surface for the standalone native ONNX runtime (`nxrt_*`) with strict FFI panic fences and retrievable error messages.

## Does not own
- GenAI product policies (tokenization, chat templates, KV scheduling, HTTP serving), operator kernel implementations, or the ORT `OrtGetApiBase` C vtable.

## Dependency boundary
- Runtime surface; production dependencies flow downward to `nxrt-session`, `nxrt-loader`, `nxrt-ir`, and optional `nxrt-engine` (workflow handles), `nxrt-hub` and `tokenizers`. Must not depend on `onnx-genai-*`.

## Generated C ABI
- Edit the Rust exports and their safety docs. Run `python3 scripts/generate_capi.py` and commit all generated headers. Never maintain signatures by hand. See [Native SDK](../../mobile/native/README.md) for setup and binary verification.

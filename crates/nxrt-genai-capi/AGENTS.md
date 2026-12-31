# nxrt-genai-capi

[Unified SDK target](../../docs/architecture/SDK_DESIGN.md#one-application-sdk) — Move first-party clients and custom sampler ownership to the workflow surface before retiring the separate loader. Do not grow a parallel application API.

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- C ABI surface for GenAI generation (`oge_*`), panic-fencing Rust errors into machine-parseable status codes and retrievable messages.
- Generate `include/onnx_genai.h` with `python3 scripts/generate_capi.py` after changing Rust exports.

## Does not own
- Reference execution. Keep ORT selection and distribution outside the Native binding.
- Generation algorithms, model loading logic, or business rules beyond C ABI marshaling and foreign sampler callbacks.

## Dependency boundary
- Top-level surface; depends downward on `nxrt-engine` and GenAI policy crates.

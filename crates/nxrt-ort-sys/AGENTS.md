# nxrt-ort-sys

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Generate raw ABI declarations for plugin hosts. Keep runtime discovery and loading behind reference-runtime. Only the ORT adapter enables it in workspace dependencies.

## Does not own
- Safe Rust session/GenAI wrappers (those live in `nxrt-ort` and `nxrt-ep-api`).

## Dependency boundary
- Leaf FFI foundation; zero workspace dependencies.

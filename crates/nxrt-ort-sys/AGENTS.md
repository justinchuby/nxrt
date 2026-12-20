# nxrt-ort-sys

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Own reference runtime discovery and loading, official conformance headers and ABI comparison tooling. Keep bindgen confined to dev-dependencies.

## Does not own
- Safe Rust session/GenAI wrappers (those live in `nxrt-ort` and `nxrt-ep-api`).

## Dependency boundary
- Use nxrt-api for wire types. Production plugin hosts and providers must never depend on this crate.

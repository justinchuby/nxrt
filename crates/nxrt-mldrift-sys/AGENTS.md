# nxrt-mldrift-sys

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Raw C ABI bindings for the MLDrift C/C++ runtime bridge.
- Document optional device guarantees in `include/mldrift.h` and regenerate `src/v5.rs` with `regenerate-bindings.sh`. Existing backends with the capability bit clear must keep their original contract.

## Does not own
- ONNX graph lowering, EP traits, or runtime policy (those live in `nxrt-ep-drift`).

## Dependency boundary
- Leaf FFI foundation; zero workspace dependencies.

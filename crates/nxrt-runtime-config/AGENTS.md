# nxrt-runtime-config

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Resolve typed EP selections, device ordinals and plugin descriptors for both Native and the reference adapter. Leave availability checks and library loading to each executor.
- Typed, process-wide runtime environment configuration snapshot read lazily once and shared consistently across GenAI crates.

## Does not own
- Execution logic, hardware probing, model I/O, or mutable runtime state.

## Dependency boundary
- Low-dependency GenAI foundation; must not depend on `nxrt-engine`, `nxrt-session`, or EPs.

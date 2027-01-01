# nxrt-memory-governor

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Optional ticketed Host pressure arbitration and whole-allocation returns. Protocol traces are emitted through nxrt-protocol-trace.
- Tiered VRAM/RAM/disk memory authority: capacity budgets, holder leases, pressure signals, and eviction/offloading governance.

## Does not own
- Raw GPU driver calls, ONNX graph IR, EP kernels, or HTTP/CLI concerns.

## Dependency boundary
- Memory governance layer; depends downward on `nxrt-memory-api`. Must not depend on `nxrt-session`, EPs, or `onnx-genai-*`.

## Module boundaries

Keep registration, retirement, workspace allocation and settlement under the manager that owns their invariants. Keep charge transfer and rollback paired. Moving a helper must preserve lock ordering and destruction order.

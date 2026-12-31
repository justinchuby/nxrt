# nxrt-scheduler

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Continuous batching, request admission, priority/preemption, byte-budgeting, and memory-pressure policy decisions.
- Best-effort scheduling for named groups of repeated work. Callers own the model lifetime, graph execution and cancellation signal.
- Fleet admission and bounded placement search over caller-supplied costs and boundaries.

## Does not own
- Host memory tickets and grant accounting. Use the memory ledger for authorization.
- Model execution, tensor/EP kernels, KV backing I/O, or HTTP/SSE transport.

## Dependency boundary
- GenAI policy crate; depends downward on memory/config primitives. Must stay independently testable without `nxrt-engine` or `nxrt-session`.

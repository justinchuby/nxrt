# nxrt-ep-api

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Consume shared Rust wire types from nxrt-api. Keep official header comparison and ORT runtime loading out of the provider interface.
- Define the no-op default of `ExecutionProvider::optimize_graph` and shared capability probes for converted nodes and placement. The EP runs its own rewrites on its private graph within the caller’s optimization limit. Keep weight precomputation a separate opt-in and keep concrete optimizers and ONNX schema tooling out of the trait layer.
- Core Execution Provider contract: `ExecutionProvider`, `Kernel`, `KernelFactory`, `TensorView`/`TensorMut`, workspace/resource traits, and inbound ORT EP C ABI bridge.
- Shared Host tensor access through `TensorView` and `TensorMut`, including strided views, byte-backed storage, broadcast, tiling, permutation, slicing, concatenation, and shape-only copies.
- Materialization of immutable inline payloads into checked Host views, including packed storage.
- Contiguous borrowed-run Host tensor views through `HostTensorRef`.
- Checked host-visible buffer copying, raw allocation, and settled managed Host release; providers retain their backing owners and cache policy.
- Owned plugin partition artifacts: the exact compiled kernel, its source graph for shape replay, and queries against its pinned ABI capabilities.
- Opt-in Native retained Device turns preserve a read-only committed cache bank across provisional forwards. Authorize the same compiled replay route, price all three banks and shared ingress before allocating, and cache at most one graph for each destination and its exact predecessor. Rollback copies no Device data; unproven completion quarantines the entire plan.

## Does not own
- Concrete backend implementations (CPU/CUDA/QNN/Drift) or session executor orchestration.
- Plugin installation discovery, provider-specific factory options, and platform hardware probing. The shared ABI transports caller-supplied hardware facts and negotiates capabilities; preserve existing versioned wire slots.
- Duplicating operator schemas that already live in `nxrt-ir` (keep one canonical home per op contract).

## Dependency boundary
- EP contract layer; depends downward only on `nxrt-ir`, `nxrt-memory-api`, and foundation crates. Must never depend on `nxrt-session`, concrete EPs, or `onnx-genai-*`.

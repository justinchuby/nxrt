# Memory ownership in NXRT

A state handle can survive the session that produced it. A temporary
workspace can be reused once its last consumer finishes. These lifetimes
require different decisions even when both allocations live on one device.

| Question | Start here |
|---|---|
| Which governor can grant bytes across models? | [Model hosting and governors](../architecture/decisions/hosting.md#where-the-governors-fit) |
| Who admits work and accounts for resident resources? | [Runtime ownership](../architecture/RUNTIME_ARCHITECTURE.md#dynamic-scheduling-and-resource-ownership) |
| Who defines a state transition and when can another session see it? | [State decisions](../architecture/decisions/state.md) and [operator contract](../architecture/STATE_OPERATORS.md) |
| Can a device allocation be reclaimed while a view survives? | [Tensor backing lifetime](../architecture/TENSOR_BACKING_LIFETIME.md) and [allocator release](ALLOCATOR_RELEASE.md) |
| How should placement adapt to limited capacity? | [Placement decisions](../architecture/decisions/placement.md) and [weight offload](WEIGHT_OFFLOAD.md) |
| What was measured on a particular backend? | [Memory architecture](MEMORY_ARCHITECTURE.md) |

The [original cross-stack proposal](../archive/memory/MEMORY_MANAGEMENT_MODEL_DESIGN.md)
and its [appendix](../archive/memory/MEMORY_MANAGEMENT_MODEL_DESIGN_APPENDIX.md)
preserve the earlier ORT and ORT GenAI design.

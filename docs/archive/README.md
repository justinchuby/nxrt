# Documentation archive

These pages preserve superseded proposals, implementation plans, and readiness
audits. The [documentation index](../README.md) points to current guides and
contracts. The [white paper](../whitepaper/README.md) explains the principles
behind the current design. Treat instructions and status claims below as
historical, even when the original text calls them current.

Dated benchmark reports and validation receipts stay with their evidence under
[`benchmarks/`](../benchmarks/) and [`validation/`](../validation/).

| Archived document | Where to start today |
|---|---|
| [ORT 2.0 Phase 1 Implementation Plan](architecture/ORT2-IMPL-PLAN.md) | [Crate boundaries](../architecture/CRATE_BOUNDARIES.md) |
| [ORT and ORT GenAI transition proposal](architecture/TRANSITION_PLAN.md) | [nxrt inference architecture](../architecture/DESIGN.md) |
| [Original native CUDA decode proposal](execution/NATIVE_CUDA_DECODE.md) | [Native CUDA decode](../execution/NATIVE_CUDA_DECODE.md) |
| [Partial CUDA graph capture proposal](execution/design-ep-partial-cuda-graph.md) | [CUDA graph capture](../execution/CUDA_GRAPH_CAPTURE.md) |
| [Native decode projection fusion proposal](quantization/PROJECTION_FUSION.md) | [CPU gate/up fusion](../architecture/MICROSOFT_DOMAIN_LOWERING.md#cpu-gateup-projection-fusion) |
| [July GLM-5.2 and DeepSeek-V4-Flash readiness audit](model-readiness/GLM_READINESS_GAPS.md) | [Mobius architecture coverage](../genai/MOBIUS_ARCHITECTURE_COVERAGE.md) |
| [July Kimi K3 readiness assessment](model-readiness/KIMI_K_READINESS.md) | [Mobius architecture coverage](../genai/MOBIUS_ARCHITECTURE_COVERAGE.md) |

## server

| Historical record | Current reading |
| --- | --- |
| [llama.cpp implementation milestones](server/LLAMA_CPP_IMPLEMENTATION.md) | [Protocol behavior](../server/LLAMA_CPP_COMPATIBILITY.md) and [behavior matrix](../server/LLAMA_CPP_BEHAVIOR_MATRIX.md) |
| [Upstream delta from December 2026](server/LLAMA_CPP_UPSTREAM_DELTA.md) | [Pinned route inventory](../server/LLAMA_CPP_ENDPOINT_MATRIX.md) |

## research and testing

| Historical record | Current reading |
| --- | --- |
| [CLI and server surface studies](research/cli/README.md) | [CLI](../../crates/nxrt-cli/README.md) and [server](../server/README.md) |
| [Early speculative capture feasibility](research/speculative-capture-feasibility.md) | [CUDA graph capture](../execution/CUDA_GRAPH_CAPTURE.md) |
| [ORT workflow comparison and earlier acceptance plan](testing/WORKFLOW_PERFORMANCE_CONFORMANCE.md) | [Native workflow harness](../testing/WORKFLOW_PERFORMANCE_CONFORMANCE.md) |

## architecture

| Earlier work | Current reading |
|---|---|
| [`CPP_VS_RUST.md`](architecture/CPP_VS_RUST.md) | [Runtime architecture](../architecture/RUNTIME_ARCHITECTURE.md) |
| [`CROSS_PLATFORM.md`](architecture/CROSS_PLATFORM.md) | [Runtime architecture](../architecture/RUNTIME_ARCHITECTURE.md) |
| [`GRAPHVIEW_LENS_DESIGN.md`](architecture/GRAPHVIEW_LENS_DESIGN.md) | [Runtime architecture](../architecture/RUNTIME_ARCHITECTURE.md) |
| [`IR_CONTAINER_REFACTOR.md`](architecture/IR_CONTAINER_REFACTOR.md) | [Runtime architecture](../architecture/RUNTIME_ARCHITECTURE.md) |
| [`NATIVE_WORKFLOW_BACKEND.md`](architecture/NATIVE_WORKFLOW_BACKEND.md) | [Workflow pipeline](../genai/PIPELINE.md) |
| [`NXRT_ABI.md`](architecture/NXRT_ABI.md) | [EP plugin ABI](../architecture/EP_PLUGIN_ABI.md) |
| [`ORT2.md`](architecture/ORT2.md) | [Runtime architecture](../architecture/RUNTIME_ARCHITECTURE.md) |
| [`STRING_TENSOR_RUNTIME.md`](architecture/STRING_TENSOR_RUNTIME.md) | [Operator support](../execution/OPERATORS.md) |
| [`WORKFLOW_RUNTIME_UNIFICATION.md`](architecture/WORKFLOW_RUNTIME_UNIFICATION.md) | [Workflow pipeline](../genai/PIPELINE.md) |

## ep-plugin

| Earlier work | Current reading |
|---|---|
| [`EP_PLUGIN_EXPORT.md`](ep-plugin/EP_PLUGIN_EXPORT.md) | [EP plugin ABI](../architecture/EP_PLUGIN_ABI.md) |
| [`EP_PLUGIN_EXPORT_ABI_GAPS.md`](ep-plugin/EP_PLUGIN_EXPORT_ABI_GAPS.md) | [EP plugin ABI](../architecture/EP_PLUGIN_ABI.md) |
| [`EP_PLUGIN_EXPORT_ABI_TRUTH.md`](ep-plugin/EP_PLUGIN_EXPORT_ABI_TRUTH.md) | [EP plugin ABI](../architecture/EP_PLUGIN_ABI.md) |
| [`EP_PLUGIN_EXPORT_INVENTORY.md`](ep-plugin/EP_PLUGIN_EXPORT_INVENTORY.md) | [EP plugin ABI](../architecture/EP_PLUGIN_ABI.md) |
| [`EP_PLUGIN_EXPORT_PR.md`](ep-plugin/EP_PLUGIN_EXPORT_PR.md) | [EP plugin ABI](../architecture/EP_PLUGIN_ABI.md) |
| [`EP_PLUGIN_EXPORT_SECURITY_AUDIT.md`](ep-plugin/EP_PLUGIN_EXPORT_SECURITY_AUDIT.md) | [EP plugin ABI](../architecture/EP_PLUGIN_ABI.md) |
| [`EP_PLUGIN_EXPORT_TEST_PLAN.md`](ep-plugin/EP_PLUGIN_EXPORT_TEST_PLAN.md) | [EP plugin ABI](../architecture/EP_PLUGIN_ABI.md) |

## execution

| Earlier work | Current reading |
|---|---|
| [CUDA compressed sparse attention phase plan](execution/CUDA_CSA_PHASE_B_PLAN.md) | [CUDA coverage](../execution/CUDA_COVERAGE.md) |
| [`GRAPH_PARTITION_PERF.md`](execution/GRAPH_PARTITION_PERF.md) | [Execution planning](../architecture/decisions/execution.md) |

## genai

| Earlier work | Current reading |
|---|---|
| [`HUGGINGFACE_METADATA_EXAMPLES_OPERATIONAL_AUDIT.md`](genai/HUGGINGFACE_METADATA_EXAMPLES_OPERATIONAL_AUDIT.md) | [Inference metadata](../genai/INFERENCE_METADATA_DECISIONS.md) |
| [`NATIVE_BATCH_DECODE_2B_IMPL_SCOPING.md`](genai/NATIVE_BATCH_DECODE_2B_IMPL_SCOPING.md) | [Workflow pipeline](../genai/PIPELINE.md) |
| [`SCHEDULING.md`](genai/SCHEDULING.md) | [Host scheduling](../architecture/decisions/host.md) |

## memory

| Earlier work | Current reading |
|---|---|
| [Expert telemetry harness](memory/EXPERT_ROUTE_TELEMETRY_SLICE6_DESIGN.md) | [Telemetry ownership](../memory/MEMORY_ARCHITECTURE.md#route-telemetry-uses-one-armed-record-owner) |
| [Prefix sharing probe](memory/PREFIX_SHARE_INVESTIGATION.md) | [Prefix sharing](../memory/MEMORY_ARCHITECTURE.md#prefix-sharing-is-the-concurrency-scaled-prize) |
| [`2026-12-03-OUTPUT_BUFFER_REUSE_DESIGN.md`](memory/2026-12-03-OUTPUT_BUFFER_REUSE_DESIGN.md) | [Output buffer reuse](../memory/OUTPUT_BUFFER_REUSE_DESIGN.md) |
| [`GQA_KV_MATERIALIZATION_DESIGN.md`](memory/GQA_KV_MATERIALIZATION_DESIGN.md) | [Memory architecture](../memory/MEMORY_ARCHITECTURE.md) |
| [`KV_INSERTION_DESIGN.md`](memory/KV_INSERTION_DESIGN.md) | [State operators](../architecture/STATE_OPERATORS.md) |
| [`MEMORY_CLEANUP_PLAN.md`](memory/MEMORY_CLEANUP_PLAN.md) | [Memory architecture](../memory/MEMORY_ARCHITECTURE.md) |
| [`MEMORY_MANAGEMENT_MODEL_DESIGN.md`](memory/MEMORY_MANAGEMENT_MODEL_DESIGN.md) | [Memory architecture](../memory/MEMORY_ARCHITECTURE.md) |
| [`MEMORY_MANAGEMENT_MODEL_DESIGN_APPENDIX.md`](memory/MEMORY_MANAGEMENT_MODEL_DESIGN_APPENDIX.md) | [Memory architecture](../memory/MEMORY_ARCHITECTURE.md) |
| [`SEQ_MAJOR_KV_INVESTIGATION.md`](memory/SEQ_MAJOR_KV_INVESTIGATION.md) | [Memory architecture](../memory/MEMORY_ARCHITECTURE.md) |
| [`TOKEN_MAJOR_KV_INVESTIGATION.md`](memory/TOKEN_MAJOR_KV_INVESTIGATION.md) | [Memory architecture](../memory/MEMORY_ARCHITECTURE.md) |
| [`VMM_KV_CONTIGUOUS_VA.md`](memory/VMM_KV_CONTIGUOUS_VA.md) | [Memory architecture](../memory/MEMORY_ARCHITECTURE.md) |

## models

| Earlier work | Current reading |
|---|---|
| [`PAGED_ATTENTION_AUDIT.md`](models/PAGED_ATTENTION_AUDIT.md) | [State operators](../architecture/STATE_OPERATORS.md) |
| [`deepseek-native-status-2026-07-25.md`](models/deepseek-native-status-2026-07-25.md) | [Mobius architecture coverage](../genai/MOBIUS_ARCHITECTURE_COVERAGE.md) |
| [`glm-deepseek-enablement.md`](models/glm-deepseek-enablement.md) | [Mobius architecture coverage](../genai/MOBIUS_ARCHITECTURE_COVERAGE.md) |
| [`glm-native-status-2026-07-25.md`](models/glm-native-status-2026-07-25.md) | [Mobius architecture coverage](../genai/MOBIUS_ARCHITECTURE_COVERAGE.md) |

## performance

| Earlier work | Current reading |
|---|---|
| [`2026-07-20-BENCH_MLAS_INT4_E2E.md`](performance/2026-07-20-BENCH_MLAS_INT4_E2E.md) | [INT4 benchmarking](../performance/BENCH_MLAS_INT4_E2E.md) |
| [`2026-12-03-ABSORBING_MLAS.md`](performance/2026-12-03-ABSORBING_MLAS.md) | [Native CPU kernels](../performance/ABSORBING_MLAS.md) |
| [`2026-12-03-CPU_MLAS_MIGRATION.md`](performance/2026-12-03-CPU_MLAS_MIGRATION.md) | [CPU kernel migration](../performance/CPU_MLAS_MIGRATION.md) |
| [`DECODE_PERF_INVESTIGATION.md`](performance/DECODE_PERF_INVESTIGATION.md) | [CPU kernel migration](../performance/CPU_MLAS_MIGRATION.md) |
| [`GEMM_BACKEND_COMPARISON.md`](performance/GEMM_BACKEND_COMPARISON.md) | [CPU kernel migration](../performance/CPU_MLAS_MIGRATION.md) |
| [`MLAS_SYS_SPIKE.md`](performance/MLAS_SYS_SPIKE.md) | [CPU kernel migration](../performance/CPU_MLAS_MIGRATION.md) |

## portability

| Earlier work | Current reading |
|---|---|
| [`2026-07-25-cuda-consumer-gpu-audit.md`](portability/2026-07-25-cuda-consumer-gpu-audit.md) | [CUDA coverage](../execution/CUDA_COVERAGE.md) |

## quantization

| Earlier work | Current reading |
|---|---|
| [`2026-12-03-CPU_QUANT_HALF_GEMM_SCOPING.md`](quantization/2026-12-03-CPU_QUANT_HALF_GEMM_SCOPING.md) | [Quantized CPU GEMM](../quantization/CPU_QUANT_HALF_GEMM_SCOPING.md) |
| [`MOE_EXPERT_PARALLELISM.md`](quantization/MOE_EXPERT_PARALLELISM.md) | [Placement and residency](../architecture/decisions/placement.md) |

## status

| Earlier work | Current reading |
|---|---|
| [`2026-08-19-test-health-baseline.md`](status/2026-08-19-test-health-baseline.md) | [Documentation index](../README.md) |
| [`DECISIONS_FOR_JUSTIN.md`](status/DECISIONS_FOR_JUSTIN.md) | [Documentation index](../README.md) |
| [`UPSTREAM_ORT_ARM_INVENTORY.md`](status/UPSTREAM_ORT_ARM_INVENTORY.md) | [Documentation index](../README.md) |
| [`UPSTREAM_ORT_MATMULNBITS_INVENTORY.md`](status/UPSTREAM_ORT_MATMULNBITS_INVENTORY.md) | [Documentation index](../README.md) |

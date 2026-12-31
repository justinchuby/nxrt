# Documentation index

Start here to find a current guide or contract. Follow the [archive](archive/README.md)
for superseded proposals, or the [benchmark index](benchmarks/README.md) for
dated performance evidence.

The white paper, runtime architecture and decision notes show ISO 8601
timestamps with a UTC offset. Keep the original creation time when editing
a page. Update its last-modified time when revising the text. Check the
cited build and measurement date separately when assessing performance.

## Start here

| If you want | Read |
|---|---|
| Why architecture matters for agent-driven development | [White paper · Designing for continuous optimization](whitepaper/README.md) |
| How NXRT handles concrete design trade-offs and failures | [Runtime design decisions](architecture/decisions/README.md) |
| How computation, workflows, scheduling and resources fit together | [Runtime architecture and design principles](architecture/RUNTIME_ARCHITECTURE.md) |
| When several models compete for memory or compute | [Optional model hosting](architecture/decisions/hosting.md) |
| How real apps and compatible servers test public APIs | [Usage validators](architecture/decisions/usage.md) |
| How providers share fusion rules and expose optional diagnostics | [Fusion target architecture](architecture/FUSION.md) |
| What Native inference and state management support | [`architecture/DESIGN.md`](architecture/DESIGN.md) |
| Why crates are separate, and which components are not integrated | [`architecture/CRATE_BOUNDARIES.md`](architecture/CRATE_BOUNDARIES.md) |
| How SDKs discover and run packaged models | [Universal SDK design](architecture/SDK_DESIGN.md) |
| How streaming inputs, backpressure and cancellation interact with state | [Streaming workflow design](architecture/STREAMING_WORKFLOW.md) |
| How to pass, branch and save model state | [Stateful inference quickstart](STATEFUL_INFERENCE.md) |
| What sessions promise about threads, and why | [`architecture/SESSION_CONCURRENCY.md`](architecture/SESSION_CONCURRENCY.md) |
| How to choose native CUDA, a plugin, or ORT CUDA | [Build features](build-features.md) |
| Why memory is arranged the way it is | [`memory/MEMORY_ARCHITECTURE.md`](memory/MEMORY_ARCHITECTURE.md) |

## Directories

### `architecture/`
Project structure: [inference architecture](architecture/DESIGN.md),
[crate boundaries](architecture/CRATE_BOUNDARIES.md), and
[control flow across execution providers](architecture/EP_CONTROL_FLOW.md).
Use [Native execution](architecture/NATIVE_ONLY.md) for the boundary with ORT
and [state operators](architecture/STATE_OPERATORS.md) for graph semantics.
The [runtime architecture](architecture/RUNTIME_ARCHITECTURE.md) explains
how reusable plans fit into a dynamically scheduled workflow.

IR and graph representation:
([`ONNX_RS.md`](architecture/ONNX_RS.md),
[`ONNX_RS_SPEC_COVERAGE.md`](architecture/ONNX_RS_SPEC_COVERAGE.md),
[`INDEXSHARE_DESIGN.md`](architecture/INDEXSHARE_DESIGN.md)), the plugin ABI
([`EP_PLUGIN_ABI.md`](architecture/EP_PLUGIN_ABI.md)), and cross-cutting conventions
([`ERROR_AND_LOGGING_CONVENTIONS.md`](architecture/ERROR_AND_LOGGING_CONVENTIONS.md),
[`SESSION_CONCURRENCY.md`](architecture/SESSION_CONCURRENCY.md)
(**authoritative for session thread-safety, session ownership and the exclusive-lease
refusal**),
[`MINIMAL_BUILD.md`](architecture/MINIMAL_BUILD.md),
[`PYTHON.md`](architecture/PYTHON.md),
[`TORCH_IMPORTER.md`](architecture/TORCH_IMPORTER.md)
(**authoritative for pure-Rust PyTorch PT2 archive ingestion into ONNX IR 14 / opset 29 and stateful `InferenceMetadata`**),
[`MICROSOFT_DOMAIN_LOWERING.md`](architecture/MICROSOFT_DOMAIN_LOWERING.md)
(**authoritative for the ingress-only `com.microsoft` domain contract, pre-EP lowering to standard ONNX, and EP-side fusion requirements**),
[`CRATE_RESERVATION.md`](architecture/CRATE_RESERVATION.md)).

### `memory/`
Start with [memory ownership](memory/MEMORY_MANAGEMENT_MODEL_DESIGN.md).
The [memory architecture](memory/MEMORY_ARCHITECTURE.md) records measured
behavior. See [weight offload](memory/WEIGHT_OFFLOAD.md) for residency policy,
[output reuse](memory/OUTPUT_BUFFER_REUSE_DESIGN.md) for allocation reuse and
[allocator release](memory/ALLOCATOR_RELEASE.md) for reclamation.

### `execution/`
Execution providers, kernels, graph capture and placement:
[Native CUDA decode](execution/NATIVE_CUDA_DECODE.md),
[`CUDA_STRATEGY.md`](execution/CUDA_STRATEGY.md),
[`CUDA_COVERAGE.md`](execution/CUDA_COVERAGE.md),
[`CUDA_GRAPH_CAPTURE.md`](execution/CUDA_GRAPH_CAPTURE.md),
[`CUDA_FLASH_ATTENTION.md`](execution/CUDA_FLASH_ATTENTION.md),
[`CUDA_CSA_PHASE_B_PLAN.md`](execution/CUDA_CSA_PHASE_B_PLAN.md),
[`CUDA_EP_STATUS.md`](execution/CUDA_EP_STATUS.md),
[`GQA_DECODE_PARALLEL.md`](execution/GQA_DECODE_PARALLEL.md),
[`HETEROGENEOUS_PLACEMENT.md`](execution/HETEROGENEOUS_PLACEMENT.md),
[`EAGER.md`](execution/EAGER.md),
[`EP_CONFORMANCE.md`](execution/EP_CONFORMANCE.md),
[`EP_CLAIM_DIAGNOSTICS.md`](execution/EP_CLAIM_DIAGNOSTICS.md),
[`OPERATORS.md`](execution/OPERATORS.md).

### `ep-plugin/`
Read the [plugin ABI](architecture/EP_PLUGIN_ABI.md),
[plugin distribution](architecture/PLUGIN_DISTRIBUTION.md) and
[standalone performance principle](ep-plugin/EP_MUST_BE_FAST_STANDALONE.md).

### `genai/`
Generation workflows and [scheduling](architecture/decisions/host.md),
[`PIPELINE.md`](genai/PIPELINE.md),
[`AUTHORING_GUIDE.md`](genai/AUTHORING_GUIDE.md)
(practical `v2` authoring & programmatic `builder` guide across LLMs, hybrid/quantized state, edge/NPU, multimodal, and speculative decoding),
[`MODEL_METADATA.md`](genai/MODEL_METADATA.md),
[`MODEL_PACKAGE.md`](genai/MODEL_PACKAGE.md),
[workflow checkpoint tutorial](genai/WORKFLOW_CHECKPOINTS.md)
(Rust example with paged KV, restart and contiguous restore),
[`INFERENCE_METADATA_DECISIONS.md`](genai/INFERENCE_METADATA_DECISIONS.md)
(normative metadata specification),
[`METADATA_EXTENSION_REGISTRY.md`](genai/METADATA_EXTENSION_REGISTRY.md)
(generated optional semantic-extension registry and core-conformance guide),
[`ENCODER_BATCHING.md`](genai/ENCODER_BATCHING.md)
(generic component batching for image, video, audio, and text encoders — the
metadata surface is implemented and runtime grouping remains open:
symbol-keyed `batch_capacity`, `padding` with validity lengths, one packed axis
with an ownership-level chain, schema version gating, current-status and
acceptance matrices),
[`WORKFLOW_POLICY_COMPONENTS.md`](WORKFLOW_POLICY_COMPONENTS.md)
(policy components from first principles and the producer contract),
[`MOBIUS_WORKFLOW_PRODUCER.md`](genai/MOBIUS_WORKFLOW_PRODUCER.md),
[`DIFFUSION.md`](genai/DIFFUSION.md),
[`COMFYUI_IMPORT.md`](genai/COMFYUI_IMPORT.md),
[`CHAINED_SPECULATIVE_EVIDENCE.md`](genai/CHAINED_SPECULATIVE_EVIDENCE.md)
(what a published chained-speculative package has to prove, and the recorded
H200 run that proves it).

### `quantization/`
Quantized formats and MoE: [`SUB4BIT_QUANT.md`](quantization/SUB4BIT_QUANT.md),
[`EXTENSIBLE_QUANT_TYPES.md`](quantization/EXTENSIBLE_QUANT_TYPES.md),
[`BLOCKQUANTIZEDMOE_DESIGN.md`](quantization/BLOCKQUANTIZEDMOE_DESIGN.md),
[`CPU_QUANT_HALF_GEMM_SCOPING.md`](quantization/CPU_QUANT_HALF_GEMM_SCOPING.md),
[`MOE_SUPPORT.md`](quantization/MOE_SUPPORT.md),
and [CPU gate/up fusion](architecture/MICROSOFT_DOMAIN_LOWERING.md#cpu-gateup-projection-fusion).

### `models/`
See [DeepSeek CSA and MTP](models/DEEPSEEK_CSA_MTP_RUNTIME.md) and
[Mobius architecture coverage](genai/MOBIUS_ARCHITECTURE_COVERAGE.md).
Check [validation receipts](validation/) for the exact model and build tested.

### `performance/`
Kernel and decode performance investigations:
[`KERNEL_PERF.md`](performance/KERNEL_PERF.md),
[`MLX_DECODE_PERF.md`](performance/MLX_DECODE_PERF.md),
[`BENCH_MLAS_INT4_E2E.md`](performance/BENCH_MLAS_INT4_E2E.md),
[`numa-decode-plan.md`](performance/numa-decode-plan.md).

### `distributed/`
Multi-device and collectives: [`DISTRIBUTED_RUNTIME.md`](distributed/DISTRIBUTED_RUNTIME.md),
[`COLLECTIVE_ORDERING_IMPL.md`](distributed/COLLECTIVE_ORDERING_IMPL.md),
[`COMMUNICATOR_BUFFER_IMPL.md`](distributed/COMMUNICATOR_BUFFER_IMPL.md).

### `archive/`

The [archive index](archive/README.md) maps retired designs, completed plans
and old readiness assessments to today's entry points. When a contract changes,
carry forward any guarantees that still apply, move the old text under
`archive/<original directory>/` and update incoming links. Cite archived pages
only for historical context.

### `benchmarks/`, `validation/`, `research/`

Keep measurements and reproduction material with the original experiment.
Use the [benchmark index](benchmarks/README.md) to find a run.

## Reading evidence

Benchmarks and validation receipts describe a specific model, device, build,
and revision. Compare results with those conditions in view. When new evidence
changes a current guide or contract, update that page and keep the original
dated record alongside it.

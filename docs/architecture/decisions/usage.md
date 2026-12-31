# Usage validators for public contracts

Created `2026-12-30T23:43:19-08:00` · Last updated `2026-12-31T07:57:07-08:00`

**Decision.** Exercise reusable contracts through real consumers. A usage
validator is a workload and a caller with a goal, such as an existing client
that submits a video job, polls its status and retrieves playable media.
It tests whether the public operations compose into a complete experience.

## Which boundary failed?

```text
Playground      CLI / embedded app           external clients
    |                 |                  OpenAI-style    NIM-style
    |                 |                       |              |
 public SDK     public Rust APIs          nxrt-server adapters
    |                 |                       |
    |                 +-- managed ----> nxrt-serving
    |                 | direct                | Model Host
    +-----------------+-----------------------+
           applicable model and execution contracts
                     engine / workflow
                 sessions and providers
```

Choose the appropriate public layer. A server may call the
[serving API](../../server/RUST_SERVING.md) directly. A graph client can bypass
the engine. Neither needs to simulate a mobile application.

- **Protocol adapter.** Authenticate, decode requests, translate wire
  defaults and errors, frame SSE or WebSockets and manage HTTP job handles.
  Map disconnection to the declared request lifecycle. An async job may
  intentionally outlive its submission connection.
- **Model Host (nxrt-serving).** Manage live entries, request preparation,
  worker selection, cancellation and reusable task execution. Acquire
  leases under the shared budget. An embedded app and a second transport
  should be able to reuse these decisions.
- **Engine and providers.** Execute declared workflows, enforce state and
  publication semantics, and implement computation. A route that needs its
  own diffusion loop or KV allocator exposes a missing reusable capability.

The [offline voice validator](hosting.md#prove-the-design-offline) targets
managed SDK and Rust calls with no listener. Compare the same packages
through direct calls, then exercise resource contention and interruption.
Keep wire compatibility tests separate so a failure identifies its owner.

## One model, several protocols

**Chat example.** A protocol adapter supplies request data. Package resolution supplies the workflow. They meet at the same generation path.

```text
messages → application template ─┐
text prompt ─────────────────────┼→ ordinary GenerateRequest
token IDs ───────────────────────┘          │
                                   common generation pipeline
                                   sampling, stop, callbacks
                                             │
directory ─┐                          declared workflow
           ├→ resolved assets + plan ────────┤
ZIP64 ─────┘                         component execution
                                      ├─ tensor graphs
                                      ├─ opaque state bindings
                                      └─ declared token policy
                                             │
                                  one publication boundary
```

The [world routes](../../../crates/nxrt-server/src/routes/world.rs) adapt
NVIDIA NIM-style `POST /v1/infer` and task-specific requests. The video
paths share [preparation and execution](../../../crates/nxrt-serving/src/world_model/execution.rs).
A package's declared capabilities determine which tasks it can perform.
Use [Cosmos 3](../../../examples/inference_metadata/catalogue/02-cosmos3-edge-rollout.yaml)
as a candidate real workload. Never infer a supported mode from “Cosmos”
in an ID.

The [six-route fixture](../../../crates/nxrt-server/tests/workflow_http/world_model_routes.rs)
exercises one loaded test package through image generation, synchronous
video, asynchronous video creation/status/content, action generation,
unified inference and chat completions. It checks invalid modes and missing
jobs too. This is in-process router evidence. It does not establish external
client compatibility, full vendor parity, real Cosmos quality or GPU speed.

**One video task, three transports.** Compare the media after decoding. Only the asynchronous client needs the job lifecycle.

```mermaid
flowchart TD
  A["POST /v1/infer"] --> U["Resolve task and validate options"]
  B["POST /v1/videos/sync"] --> U
  C["Create video job"] --> U
  U --> E["Same package entry and execution path"]
  E --> M["Encode result for the selected adapter"]
  M --> D["Direct response"]
  M --> J["Retained job content"]
  P["Poll status and request content"] --> J
  J --> V["Compare decoded media"]
  D --> V
```

**Next test.** Hold the package, entry, media, seed where applicable,
precision and options fixed. Exercise an overlapping video mode through
`/v1/infer`, `/v1/videos/sync` and the asynchronous job path. Compare
decoded frames, timing, audio presence and declared numerical tolerances.
Compare envelopes and job state transitions separately. Different containers
can encode the same result. Verify unsupported modes fail before work starts.
Repeat with a second compatible package and one missing the requested mode.

For chat, compare streamed and finite results under deterministic settings.
Disconnect during generation and verify the declared cancellation behavior,
the committed state visible on resume and eventual lease release. Run a
second client concurrently to detect cross-request leakage or starvation.

## A validation matrix

These are questions to test. Record coverage per route and build.

| Consumer | Evidence to collect |
| --- | --- |
| Mobile Playground | Reproduce a task from a standalone Swift or Kotlin consumer of distributed artifacts. |
| CLI | Install once, reopen offline, supply only documented inputs. |
| OpenAI-compatible client | Exercise declared chat features, stream termination, errors and concurrent cancellation. |
| NIM-compatible client | Check mode selection, media inputs and rejections against a pinned protocol subset. |
| World model | Check declared component selection, output timing, action dimensions and media synchronization. |
| Coding agent | Resume after tool use, fork and verify isolation across history versions. |
| Live speech | Vary packet sizes and reader speed. Check revisions, deadlines and tail flush. |
| [Several loaded models](host.md#one-budget-across-independent-models) | Check combined peaks, progress and release under contention. |
| Independent EP | Load through the public ABI and decline unsupported regions without private runtime access. |
| [Distributed execution](placement.md#who-admits-a-distributed-step) | Inject rank refusal and failure before publication. |
| [Firmware](future.md#what-would-ship-on-a-microcontroller) | Inspect the linked image and verify outputs, memory and timing on target. |

## How to report a result

Record revision, distribution, client and protocol versions, exact supported
subset, model identity, device, inputs, expected invariants and observed
failure or result. Separate a fixture, an independent client over a real
transport, a real model run and a target performance measurement. State
which combinations remain untested. Demonstrate the failing case before
extending a shared contract. Keep protocol quirks in the adapter.

An externally specified API can still become a development benchmark.
Reserve unfamiliar clients and combinations for independent evaluation.
[Part I](../../whitepaper/03-evaluation.md) explains why that matters.

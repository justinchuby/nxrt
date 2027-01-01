# One SDK for packaged inference

Created `2026-12-30T15:48:26-08:00` · Last updated `2026-12-31T13:18:51-08:00`

**Any Model, Anywhere. Keep the core small. Make capabilities composable. Pay only for what you use.**

Proposal for [the mobile epic](https://github.com/justinchuby/nxrt/issues/6381). API sketches below are design targets. For shipping APIs see the [mobile guide](../../mobile/README.md).

## What should feel easy?

A user picks live captions, sees the supported languages and download size, and speaks. The app supplies microphone frames. It can change the model without knowing which tokenizer, prompt, encoder, cache or timing head the replacement uses. A developer bringing a new vibration classifier should have the same ability to run it on both platforms without waiting for a new SDK task enum.

Today the [offline example](../../mobile/apple/Tests/NXRTTests/CatalogTests.swift) already hides graph names X and Y behind pixels and scores. The [Swift](../../mobile/apple/Playground/Cohere.swift) and [Kotlin](../../mobile/android/playground/src/main/kotlin/ai/nxrt/playground/Cohere.kt) demos use the [same declaration](../../mobile/catalog/workflows/nanoFeatures/paired.json) with Rust [paired speech contracts](../../crates/nxrt-metadata/src/transcription/paired.rs), a [driver](../../crates/nxrt-engine/src/transcription/paired.rs) and [timing projection](../../crates/nxrt-engine/src/transcription/paired/timing.rs). The driver supports both shared state slots and explicit tensor feedback.

## Boundary

```text
App        scenario picker · permission · capture · playback · UI · consent
                │                                      │
Source     HF / local / enterprise → verified local package or directory
                                                       │
Swift / Kotlin   typed conveniences ──────── dynamic inputs and events
                                      │
C ABI                 descriptors · handles · values · cancellation
                                      │
Rust         InspectedModel → Selection → prepared model
                 ↑               ↑
          validated metadata   registered drivers and capabilities
          or explicit bindings
```

### One application SDK

The target has one Workflow SDK. Loading a package gives the application
one model handle. It can inspect entries, call a program, project ports or
prepare a supported task such as generation. Adding a task does not require
another model load. A host may share resources across many such models.
Bare graph sessions stay independently available.

```mermaid
flowchart TD
  A["Swift · Kotlin · Rust · Python · serving"] --> M["Inspect once, select an interface"]
  M -->|program or projection| P["Public program invocation"]
  M -->|optional task| D["Rust application driver"]
  D -->|one or more public calls| P
  P --> B["Inline steps or packaged function calls"]
  B --> C["Graph components and trusted host steps"]
  C --> O["Turn publication rules"]
  O -->|direct| R["Result or bounded stream"]
  O -->|task results| D
  D -->|application output| R
```

A [Workflow Function](INFERENCE_METADATA.md#what-does-a-known-function-buy-us)
factors work **inside** a program. A driver interprets application data or
coordinates **across** public calls. These choices are independent. Either
entry path can reach a program with or without function calls.

| What the package exposes | What the application layer does |
| --- | --- |
| Scores from a classifier | Use the program or a projection. No task driver required. |
| A denoising function inside an image program | Submit the request once. Leave iteration and final decoding in the program. |
| A generation loop that publishes token IDs | Consume IDs directly or render text. Never select tokens or run the loop again. |
| A decoder step returning logits | An optional generation driver owns feedback, selection and stopping across calls. |
| Speech encoder and decoder programs | A speech driver can frame PCM, coordinate calls and drain on EOF. |
| A forecast program | Tensor callers bypass physical units. A grid driver can map physical fields to and from those same ports. |

Keep driver coordination in the Rust application layer of `nxrt-engine`.
Reuse prepared execution and policy services below it. A driver registration
grants no step-provider authority. A typed convenience delegates to the
same resolver as dynamic calls. Delivery follows the [streaming rules](STREAMING_WORKFLOW.md#publish-with-the-engine).

### Who runs the workflow?

The application path below shows ownership after preparation. A workflow
describes how components fit together. The engine executes that plan.

```text
ApplicationModel                       logical inputs and transforms
└── Engine                             model execution and state
    └── WorkflowRuntime                component order, loops and publication
        └── component calls            graph sessions → execution providers
```

[ApplicationModel](../../crates/nxrt-engine/src/application/mod.rs) binds a
finite v3 package to the engine's [ProgramRuntime](../../crates/nxrt-engine/src/pipeline/workflow/program/mod.rs).
`open` uses the default program, including its physical grid interface when
declared. `open_tensors` selects a named `TensorEntry::Program` or
`TensorEntry::Projection` directly. A projection can rename input and output
ports. Both routes execute the same checked plan. Ordered outputs need
`ProgramRuntime` so that callers can collect each record.
The finite convenience API permits 65,536 instructions per program call and
uses the resolved host memory limit. A grid request can have up to 4,096
steps and 4,096 rows. Use `GridForecast` for explicit bounds and cancellation.

The workflow path binds the package to an [Engine](../../crates/nxrt-engine/src/engine/model.rs).
One `run(inputs)` can call several graphs or revisit one graph many times.
The [managed path](../../crates/nxrt-engine/src/managed/workflow.rs) also uses
the workflow interpreter directly. `ManagedWorkflow` holds the plan and graph
sessions, and `ManagedWorkflowState` holds the runtime for one sequence.

Streaming adds a lifetime around a prepared model. For example, a
`StreamRunner<TensorModel>` keeps one `TensorModel` on its worker thread.
Each `start(request)` returns a new `StreamRun<TensorMap>` with input,
output and cancellation handles. Each complete packet triggers a model call.
The runner can serve another request once the previous outcome is available.

A **graph session** executes a component. A **history session** identifies
committed state across turns in the engine. A stream can span many turns.
Reusing a runner alone makes no promise of shared history.

Keep bare graph Session and InvocationSession usable without inference metadata or a GenAI dependency. Keep ModelSource optional. Opening an installed package works offline. A programmatic caller can build the same validated contract from explicit bindings. Both paths enter the same resolver. A package can serve a CLI, a server and a phone without importing any UI assumptions.

## Three views of one contract

The target [Application Interface Contract](../../specs/inference/INTERFACES.md)
supports direct program calls, declarative port mappings and independently
versioned drivers. New tasks should compose these mechanisms. A driver can
bind several program roles, such as an acoustic encoder and text decoder.
The [transducer](../../crates/nxrt-engine/src/transcription/transducer.rs)
binds three public v3 programs to a single runtime. The application driver
owns windowing, prediction history and explicit feedback for one recording.
The [paired speech driver](../../crates/nxrt-engine/src/transcription/paired.rs)
still uses a v2 profile.

1. **Authored facts.** A program owns its inputs, defaults, control flow, state and publication. An interface maps its public ports or declares typed driver roles. Never infer their relationship from names.
2. **Resolved interface.** Rust projects immutable descriptors from those facts and registered drivers. A descriptor answers what the caller can send and receive. Its logical keys need not be tensor names. A driver can expose one PCM input for a pair of tensor programs. Keep the underlying tensor interface independently discoverable when valid. Do not serialize a second copy of the workflow schema.
3. **Availability now.** Intersect the contract with installed features, EP capabilities, resource policy and requested options. Report supported choices and structured reasons for excluded choices. Inspection can report unknown until preparation. Admission is rechecked at prepare and relevant run boundaries. An estimate reserves no memory.

Discovery reads bounded metadata before allocating weights. Pin the selected package identity and entry through preparation. A remote catalog can advertise likely capabilities before download. Validate the installed package independently. Stale descriptors must trigger reinspection.

### Descriptor and resolution rules

Use the [same resolved requirements](COMPONENT_RESOLUTION.md) as managed
and direct execution. Bind [task contracts](../../specs/contracts/README.md)
at the application boundary. A driver registered for request assembly
cannot satisfy a tensor step with the same name. Report the missing
boundary before the first invocation.

| Projection | Minimum information |
|---|---|
| Interface | Stable entry ID, contract ID and version, underlying program references, availability with reasons |
| Input | Application key, accepted value contract, cardinality, required/default, constraints, once or incremental delivery |
| Option | Stable key, type, supported domain, default, when it can change, conflicts and prerequisites |
| Output | Key, meaning and payload, units or timebase if relevant, delivery family, publication guarantee, optionality |
| Execution | State scope, supported controls, limits and optional estimates with provenance |

Match explicit entry and contract first. Otherwise use the declared compatible default or the sole compatible choice. Return candidates for ambiguity. Never choose the first map element. Reject unsupported required declarations at their declared scope. Skip unknown ignorable extensions only when the remaining interface is independently valid. An explicitly requested unsupported option fails with alternatives. For example, show “Word timestamps unavailable for this entry. Choose segment timing or disable timestamps.” Never invent timing by dividing a sentence evenly.

Rust hosts can register trusted adapters for named v3 interfaces on a finite
tensor program. Implement [TensorContract](../../crates/nxrt-engine/src/application/registry.rs),
register it with `TensorRegistry::register::<T>()`, and pass the registry to
`InspectedModel::inspect_with`. The adapter checks the interface parameters
and the selected program’s ports during inspection. Its public facts appear in the descriptor.
Resolving the exact ID and positive integer revision and calling
`Selection::prepare_finite` consumes the validated binding with the inspected
model. Registrations are local to the host. They neither load code from the
package nor relax the metadata reader's checks on required extensions.


Design for the target contract. Breaking schema changes are welcome when they improve generality or remove ambiguity. Update producers, validators, readers and fixtures together without maintaining parallel legacy paths. For each missing fact check the existing workflow, asset, task and extension contracts first. A driver owns invariant semantics such as how to interpret its timing head. Package-specific facts such as available languages must be authored. When a variable fact cannot be derived, extend the narrowest versioned contract with validator, importer and fixture together. Core schema changes require a cross-domain invariant and the repository's version gate. Never bury execution semantics in catalog JSON, Swift, Kotlin or an unvalidated options bag.

Keep labels, ordering, artwork, microphone permissions, network policy, battery state and physical KV layout outside inference metadata. Store required sample rates, channel order, normalization, label assets, coordinate frames and algorithmic window rules where they affect correctness. Host chunk size is a transport choice. Explicitly label a windowed preview separately from a genuinely incremental decoder.

## Task, delivery and execution are independent choices

A prepared model is a role. Rust's `ApplicationModel` binds an application
interface with materialized results and fresh invocation state. A selected
tensor contract can prepare a `TensorModel` or a registered executor. The
managed path above is another way to own execution. Keep these implementations
free to differ behind the capabilities they advertise.

```text
typed SDK                dynamic invocation             third-party SDK
transcribe(audio)        run(logicalInputs)             predictRisk(samples)
        \                       |                              /
              entry + contract ID and version + options
                                |
                    selected, trusted Rust driver
                                |
          task             delivery             execution policy
     classification      once / events         inline / owner thread
     transcription       revisions             scheduled where supported
     custom              fixed or live inputs
```

Every typed convenience should be a projection of a contract. Provide a
dynamic route for each installed public contract, including contracts with
no built-in task name. This is a target. Current registration covers a
finite tensor subset. Preserve the same validation, defaults, diagnostics
and results on both routes. A factory's bearing-risk adapter should require
no edit to a global task enum. Use a feature-gated driver when the meaning
needs new code. Keep task-specific functions out of the bare session.

For example, today's [Swift](../../mobile/apple/Sources/NXRTWorkflow/Model.swift)
and [Kotlin](../../mobile/android/src/workflow/kotlin/ai/nxrt/Model.kt)
`prepareCTC()` select `pkg.nxrt.speech.ctc@1` on a named PCM program. The typed `transcribe` call
accepts a complete clip and its rate. A paired speech driver can expose
[caption windows](../../mobile/apple/Sources/NXRTWorkflow/Speech.swift).
Accepting PCM proves neither incremental output nor word timing. Check the
selected descriptor and driver. The unified transcription examples below
illustrate the intended experience.

## Inspection, preparation and ownership

Track independent entry ownership and binding conformance in [#6926](https://github.com/justinchuby/nxrt/issues/6926).

**Current behavior.** Rust `InspectedModel::resolve(self, …)` consumes its
inspection. In the [workflow C implementation](../../crates/nxrt-capi/src/workflow.rs),
preparation consumes the inspection in the owner-thread handle. After failed
tensor preparation, release and inspect again. Swift typed views can share
the same worker and close it. Kotlin tensor views depend on the owning
model remaining open. Opening two independent entries today requires
independent inspections. Do not assume two wrappers imply two owners.

For v3 programs, inspection resolves registered host steps once per declared
component. It checks each program and its interfaces against those choices,
including function arguments and control flow. Missing steps disable dependent
entries. A required interface failure blocks the package. Application drivers
cannot authorize tensor steps. Preparation reuses the inspected choices and
checks revocation before creating a step. After replacing a provider, inspect
again. Graph signatures, placement and capacity still require preparation.

**Target for packages with multiple entries.** Separate immutable inspection
from mutable execution. Give each preparation an independent lifetime.
This is compatible with consuming a lightweight selection once.

```text
inspected package (identity + descriptors)
   ├─ select A → prepare A → run 1, run 2
   └─ select B → prepare B → run 3
                  A and B may lease compatible immutable assets
                  mutable state is private unless explicitly bound
```

- Pin the selected identity. A changed package requires reinspection.
  Closing inspection prevents new selections through it. Already prepared
  entries retain what they need. A failed B leaves A and inspection usable.
- Admit each preparation separately. Report a resource refusal if two
  entries cannot coexist. A descriptor reserves nothing. Shared backing
  requires compatible identity, representation, device and access scope.
  Charge shared storage once and private workspaces to their owners.
- Closing A rejects new work on A and drains its active work before
  releasing resources. B remains usable. Outstanding output leases retain
  their backing through release. Repeated high-level close is safe. Release
  each raw C handle exactly once according to its header.
- Bind history explicitly. Opening two entries, borrowing the same weights
  or reusing a runner never grants access to another invocation's history.
  State sharing, forks and recovery follow the [state contract](STATE_OPERATORS.md).

## Several models in one application

**Rust.** A simple application uses direct execution or sets a host
memory limit. Advanced callers can bind the same `ResourceManager` to
multiple hosts and direct loads before preparation. Cloning the handle
shares capacity accounting. Payload access and state sharing require
separate permission. The optional `ConcurrencyLimiter` controls concurrent calls
across bindings. It can coexist with a shared budget.

Pass the same optional `ConcurrencyLimiter` to independent
[Swift inspections](../../mobile/apple/Sources/NXRTWorkflow/Model.swift)
or [Kotlin inspections](../../mobile/android/src/workflow/kotlin/ai/nxrt/Model.kt).
Use the same handle for supported direct sessions when appropriate.

```swift
// Inside an async throwing function with two installed package URLs.
let calls = try ConcurrencyLimiter(limit: 2)
let recognizer = try await Model.inspect(speechURL, admission: calls)
do {
    let classifier = try await Model.inspect(imageURL, admission: calls)
    // Both inspections now share the gate.
    await classifier.close()
} catch {
    await recognizer.close()
    throw error
}
await recognizer.close()
```

The [shared gate](../../crates/nxrt-capi/src/admission.rs)
limits concurrent admitted calls. Excess calls fail immediately. Lowering
the limit leaves admitted calls running. It gives no aggregate byte limit,
deadline ordering or device reservation. In particular, the
[stream runner](../../crates/nxrt-engine/src/application/runner.rs) can
hold its permit through the entire drive loop, including waits for input.
With a limit of one, a second model may be refused even on an idle device.

**Choosing ownership.** Direct SDK use stays self-contained. For managed
use, the [Model Host](decisions/hosting.md) is the role of the Rust
`Runtime` in `nxrt-serving`. The application can inject one host into
multiple features. A host manages entries and their generations. Closing a
client releases its interest. Unloading an entry drains its runs. Closing
a host leaves an externally owned budget available to other users.
Both paths inspect the same local package and expose the same supported
tasks, stream events and commit semantics. Downloading from Hugging Face
is optional. See the [Rust guide](../server/RUST_SERVING.md#host-local-packages)
for the runnable assistant. The managed host currently lives in Rust.
Mobile callers can share the concurrency limiter.

```rust
let resources = ResourceManager::host_memory(ram)?;
let host = Runtime::builder().resources(resources.clone()).build().await?;
let asr = host.inspect_package(speech_path, &registry)?
    .resolve(None, (acoustic::ID, 1))?.finite().await?;
let text = asr.transcribe(clip, 8000).await?;
asr.unload().await?;
host.shutdown().await?;
```

Independent packages retain separate workflows and histories. The caller
chooses data flow and interruption policy. The host can also receive
overlapping work from other tasks. A caller can request a deadline but
cannot grant itself more capacity. Expose refusal, queue policy and
unsupported controls explicitly. A required binding must propagate or fail
before loading. Never silently fall back to a private budget. No mandatory
process singleton. See [host arbitration](decisions/host.md#one-budget-across-independent-models).

## Developer experience

**An optional installation path.** A pinned local package can enter directly at verification. Network transfers stay outside model invocation.

```text
HF link / search / local file → resolve revision + required files
                                  ↓ immutable plan
          host consent → transfer → staging → verify → atomic installation
                            ↑          │                     │
                       resume journal ─┘               leased local assets
```

Two paths share one execution. An optional typed facade checks a contract once and carries that proof. Dynamic callers can inspect and bind novel contracts. No generated model-specific classes. One-shot calls need no stream or retained state. Independent calls start fresh. Explicit sessions retain state across turns.

```swift
// Proposed Swift. The app owns the microphone and the caption view.
let model = try await Model.open(localPackage)
let speech = try await model.prepare(.transcription)
let options = try speech.options(language: .auto, timestamps: .word)
for try await update in speech.stream(microphone.frames, options: options) {
    captions.apply(update)
}
```

```kotlin
// Proposed Kotlin. Cold collection creates one independent run.
Model.open(localPackage).use { model ->
    model.prepare(Transcription).use { speech ->
        val options = speech.options(language = Auto, timestamps = Word)
        speech.stream(microphone.frames, options).collect { captions.apply(it) }
    }
}
```

```swift
// Same SDK, an unfamiliar model. Advanced users can select an entry explicitly.
let manifest = try await Model.inspect(localPackage)
let entry = try manifest.select(id: selectedID)
let prepared = try await entry.prepare()
let result = try await prepared.run(["pixels": .tensor(input)])
let scores = try result.tensor("scores")
```

For a standard single-result task allow a convenience such as
`try await model.run(.classification, image)`. It must delegate to the same resolver and driver as explicit preparation. In interactive apps prepare once and reuse. Expose structured errors with code, entry, field path, expected and actual values, recovery choices and the Rust cause. Keep raw prompts, media and credentials out of diagnostics by default.

Use a small value vocabulary for tensors, scalars, UTF-8 and owned or leased byte buffers. Registered codecs give buffers precise media meaning. Structured results such as word spans have versioned field schemas and typed projections. Keep large payloads out of JSON. No platform image object crosses C. A platform adapter can wrap compatible pixels or copy once when the contract requires conversion. Rust owns model preprocessing. Make origin, strides, color space, sample rate and timebase explicit at that boundary.

## Execution, state and failure

See [Streaming workflows](STREAMING_WORKFLOW.md) for the duplex API, framing, delivery, transaction reconciliation, backpressure and conformance plan.

```text
Prepared entry (may share immutable assets and plans)
    ├── independent run A → private state
    ├── independent run B → private state
    └── explicit history session → committed state v0
             turn 1 → previews → commit → v1
             turn 2 → previews → cancel → v1
             turn 3 → commit             → v2
```

- A prepared object can share immutable resources. It does not promise parallel execution on a single backend. Serialize mutable access on its owner worker. A second writer on one history session gets Busy even on another runner. Reset requires idle. A run retains everything it uses through completion. Close rejects new work, cancels active work and drains before release. Repeated close is safe.
- The engine owns publication of state groups. Drivers own semantic interpretation. EPs own physical representation. Fork, checkpoint and recovery are optional capabilities of the live state. A cancelled uncommitted turn preserves the last committed state where guaranteed. If exact recovery is unavailable, reject requests requiring it up front or surface a failed session requiring explicit reset. Never silently replay external effects.
- Preserve existing Materialized, Events and Revisions output families, emit modes and CommitOnly or ProvisionalRevisions rules. A stream transports those semantics. A final-looking preview cannot override a transaction boundary. Commit-only outputs stay invisible before commit. A driver may revise a UI hypothesis computed from separately committed windows, explicitly identifying that distinct scope.
- Give each run ordered sequence numbers. Identify turn, output and logical item. Revision updates carry a revision ID and target. Reuse existing envelopes. A commit confirms the published cut. Abort invalidates outstanding previews for that turn. Exactly one terminal result follows all deliverable events. Cancellation racing a successful commit reports the committed cut. Never retract earlier committed turns.
- Example for captions: replace segment 7 with “good”, replace it with “good morning”, finalize and commit segment 7, preview segment 8, then cancel. The UI keeps segment 7 and removes segment 8. Word spans use absolute input sample offsets with a declared rate and half-open ranges. Track resampling and overlap once in Rust. Chunk boundaries cannot reset the clock.
- Accept bounded input and output queues with backpressure in both directions. Start the reader before feeding audio. Never block cancellation behind a full queue. Preserve every raw revision. Only sample self-contained display snapshots after applying the complete sequence. Never drop deltas, final results or audio silently. A non-pausable source reports a discontinuity or fails with a recoverable overrun. End of input flushes the last window. Cancel discards pending work. A consumer disappearing cancels its run and releases buffers.
- Expose stream output only when supported. A one-shot result can be implemented by folding a finite lossless stream if the contract defines the fold. An unbounded stream has no implicit collection. Progress is optional, best effort and separate from semantic results.

## Binding and deployment

**Mobile deployment example.** The two language surfaces share native contracts. The Hub and media adapters are optional. Provider availability varies by platform.

```text
SwiftUI Playground / host app           Compose Playground / host app
Swift async / AsyncSequence             Kotlin suspend / Flow
          │                                      │ JNI
          └────────────── NXRT native ABI ────────┘
                           │
         ┌─────────────────┼─────────────────────┐
    optional Hub     models / workflows     optional media
    + model store      + generation         platform buffers
         └─────────────────┼─────────────────────┘
                session / state / placement  ◄── host signals
                  CPU │ Metal │ Android GPU │ QNN
```

See the [binding map](RUNTIME_ARCHITECTURE.md#language-bindings-and-binary-boundaries).
Swift imports the generated C surfaces. Kotlin uses JNI. Python can bind
directly to the same Rust contracts through PyO3. Keep value conversion,
native async ergonomics and deterministic cleanup in the binding. Keep
driver selection, framing, semantic validation and publication in Rust.
Test equivalent behavior for each advertised capability. A new typed
convenience can wrap an existing workflow operation without extending C.

**Distribution cutover.** The [mobile SDKs](../../mobile/README.md) expose
generation through Swift `NXRTWorkflow` and Android `ai.nxrt:nxrt-workflow`.
The Swift and Kotlin `Model.withDecoder` scopes use the Workflow C ABI.
The separate GenAI products, generation handles and callback library have
been removed. A decoder directory or managed text package still uses an
explicit `nxrt_open_decoder` binding. Inspected v3 programs expose their
generation views on the prepared tensor model. Both use `NxrtModel` and
`NxrtStreamRun`. Keep external ABI obligations explicit and ship one native
library per app.

Gate capabilities by build features and runtime availability. A small build
may omit generation. Enabling it must use the shared policy compiler,
including on mobile. Report an unsupported request before mutation.
Test the same model with two policies, plus a build without generation
running an independent program. Verify the packaged Swift and Kotlin
consumers without linking a separate GenAI product.

The [workflow C API](../../crates/nxrt-capi/src/workflow.rs) currently requires owner-thread serialization. Keep existing descriptor and stream operations. For independent preparations separate inspected and prepared ownership at the ABI boundary. Keep synchronous run for one-shot uses. A bounded nonblocking pump reports readiness, would-block, end and errors distinctly. Provide wakeups without polling loops. Use an independently lifetime-safe cancellation token from any thread. Never concurrently release the owner handle. No callbacks under engine locks. Retain borrowed inputs through asynchronous completion or copy before returning. Output leases live until explicit release even after the run closes. Validate sizes, shapes and lengths before use.

Swift async sequences and Kotlin Flow adapt the same pump. Propagate task cancellation and lifecycle teardown. Keep model work off the UI thread. Generate the ABI header and verify exports, layouts and bindings in CI. The mobile distribution crate only links selected features. A third-party driver registers a versioned contract, validator, projection and executor in trusted host code. Packages cannot load arbitrary native plugins or scripts.

## Test the design against different workloads

| Workload | What the caller sees | What belongs below the binding |
|---|---|---|
| Tabular risk or sensor model | Named features → score | Shape, feature order, missing-value rules, calibrated output |
| Segmentation | Oriented image → mask in source coordinates | Transform, padding, inverse mapping and label assets |
| Multimodal chat | Ordered message parts → text deltas | Template, media tokens, history and stop rules |
| Paired ASR | PCM → revisable captions and optional word spans | Frontend, language prompt, window policy, decoding and alignment |
| TTS or music | Text or controls → audio or ordered PCM chunks | Seed, codec, overlap, rate and final flush |
| Diffusion | Prompt, seed and optional inputs → image | Scheduler, RNG state and optional progress or previews |
| Recurrent control | Sensor frames → ordered decisions | Persistent hidden state, reset boundary and explicit discontinuity policy |

These are design tests, not claims of shipping model support. A new architecture with an existing contract should require only an importer and assets. A new algorithm may require a registered driver. A new presentation should require only app changes.

## Delivery gates

See [usage validators](decisions/usage.md) for equivalent checks at the serving boundary.
Every first-party product should exercise public contracts available to
third parties. Reproduce a Playground scenario in an external app with only
distributed artifacts. A private inference shortcut identifies a missing
public capability. Capture permissions, consent and UI remain app concerns.
See [the second-model test](../whitepaper/05a-applications.md).

1. **Contract discovery.** Inventory the nine Playground scenarios. For every app constant record its metadata path, invariant driver rule or host policy. Expose inspect and prepare on both platforms. Test missing features, unknown extensions, multiple entries, stale packages and a never-before-seen tensor model. Compare normalized descriptors across Rust, Swift and Kotlin.
2. **First complete slice.** Run a packaged paired speech fixture through the existing Rust driver and both SDKs. Move prompts, token loops, segmentation and timing out of both apps. Compare text, stop reason and sample offsets against Rust with varying frame sizes, silence, tail flush and multiple languages. Exercise slow consumers, cancellation while full, reset and two isolated sessions. Delete replaced platform paths in the same migration.
3. **Prove generality.** Migrate a one-shot classifier, segmentation and one audio output task. Verify equivalent typed and dynamic results, optional feature costs, offline reopening and failure recovery. Make a second compatible package selectable with zero binding or app code changes. Keep one standalone consumer per platform using only distributed artifacts.
4. **Release gate.** Check ABI generation and symbol parity, packaged fixture conformance, owner-thread shutdown and leak tests. Measure first result, steady latency, memory, battery and thermal behavior on constrained physical devices before claiming production readiness. Keep per-frame allocation and transfer regressions visible.

## Verification scope

- The [catalog inventory](../../mobile/catalog/CONTRACTS.md) maps each Playground
  scenario to its package, driver and presentation choices. The managed host
  resolves Native CPU today. Strict unsupported placement is rejected. The
  optional byte estimate covers declared fixed workflow inputs and outputs.
  Dynamic shapes, model weights and allocator overhead need separate measurement.
- The [Swift client](../../mobile/apple/consumer/Sources/Check/main.swift) and
  [Kotlin client](../../mobile/android/consumer/src/workflowChecks/kotlin/WorkflowCheck.kt)
  consume staged artifacts. Both exercise a new named tensor contract, typed
  classification, transaction rollback, chunked upload and duplex execution.
  Supply the [speech fixtures](../../mobile/README.md) for multilingual parity.
- Simulator measurements cover functional behavior and regressions in the
  simulator process. Battery, thermals, hardware acceleration and physical
  device memory limits remain release qualifications.

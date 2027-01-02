# NXRT for Apple platforms

This source build packages the native CPU session as a static XCFramework and wraps it in Swift 6.
It targets Apple Silicon Macs (macOS 13+), arm64 iPhones and iPads (iOS 16+) and the arm64 iOS Simulator.
The SwiftUI Playground runs the [same ONNX model](../native/relu.onnx.textproto) as the native smoke test.

Use the same session APIs with a local [packaged graph](../README.md#run-a-packaged-graph)
to access external weights inside a `.nxrtpackage` archive.

## Build and run

Install Xcode with its iOS SDK, select it with `xcode-select`, and use the repository Rust toolchain.
The Playground and Hugging Face integration require Swift 6.2 or later
for the pinned swift-crypto dependency. Check your toolchain with `swift --version`.
From `mobile/apple` on an Apple Silicon Mac, run

```sh
rustup target add aarch64-apple-ios aarch64-apple-ios-sim
./build-xcframework.sh --release --workflow
swift test
open Playground/Playground.xcodeproj
```

After building the XCFramework, run `./check-hub-storage.sh` to test storage
recovery on macOS. It mounts a temporary 32 MiB HFS+ image, exhausts it
during transfer and again during verified publication, checks the old
install and resumes with a reduced space budget. No network is needed.
The script detaches and removes the image on exit.

Playground uses `NXRTWorkflow` for [named tensor workflows](../README.md#run-a-workflow)
and packaged text generation. Use `./stage-swift.sh --workflow` to distribute
the base SDK, Workflow and Playground in `Artifacts/release-workflow`.
Omit `--workflow` to build only the base SDK. The script assembles three slices in `Artifacts/CNXRT.xcframework`.
Build them before opening the local package. Rebuild after Rust or header changes.
For a physical device, select your signing team and a unique bundle identifier in Xcode.
Run the PlaygroundDeviceTests scheme. The [Explore → Recognize digits](../README.md) scenario offers an optional
Hugging Face download. To test the live download, integrity check, offline recognition
and deletion from SwiftPM, run `NXRT_MNIST_MODEL=download swift test`.
Set the variable to an absolute path to test using a previously downloaded model.

In Tensor Lab the four initial inputs −1, 0, 2, 3 should produce 0, 0, 2, 3.
Move a slider and tap **Run on device**. Inference is local and needs no downloads.

To verify the device build without signing, run

```sh
xcodebuild -project Playground/Playground.xcodeproj -scheme PlaygroundDeviceTests \
  -destination 'generic/platform=iOS' -configuration Debug \
  -derivedDataPath DerivedData CODE_SIGNING_ALLOWED=NO build
```

## Use the Swift package

Add `mobile/apple` as a local package in Xcode and link the NXRT product. For the ReLU example,
add `mobile/native/relu.onnx.textproto` to Copy Bundle Resources.

```swift
import Foundation
import NXRT

func run(model: URL) async throws -> [Float]? {
    let session = try await Session.load(model)
    let x = Tensor([-1, 0, 2, 3], shape: [1, 4])
    let outputs = try await session.run(["X": x], outputs: ["Y"])
    await session.close()
    return try outputs["Y"]?.floats()
}
```

Supply the graph's exact input and output names. Raw tensors take a numeric ONNX data type,
shape and little-endian bytes. Rust validates the byte length at execution. Native errors
retain their status code and message in `NXRTError`. Returned tensors own their bytes.

For token IDs and integer indices, select the type declared by the graph.
The integer initializers check the element count before copying. Read back
with `try tensor.int64s()` or `try tensor.int32s()`. These accessors and
`floats()` reject incompatible types, byte lengths and dimensions.

```swift
let ids = try Tensor(int64: [101, 42, 102], shape: [1, 3])
let index = try Tensor(int32: [0], shape: []) // scalar
let empty = try Tensor(int64: [], shape: [1, 0])
```

Each session opens, executes and releases native handles on one worker thread. Reuse a
session for repeated calls. One call can wait behind an active run. Further submissions fail
until the queue has space. Swift task cancellation is checked at call boundaries. A native
call already submitted can finish. `close()` waits for accepted work and native teardown.
Dropping the last reference also initiates shutdown, including on a thrown error.

This initial CPU example covers local numeric ONNX inference. Hub downloads, managed
`.nxrtpackage` workflows, generation, accelerator selection and remote binary distribution
are separate milestones. Only run trusted local models.

## Local tokenization

Link the optional `NXRTText` product and pass size-limited, trusted Hugging
Face tokenizer.json bytes. Load and reuse the tokenizer off the UI thread.
This works without Hub. Pass the model's special-token policy explicitly.

```swift
import NXRTText

let tokenizer = try Tokenizer(json: json)
let ids = try tokenizer.encode("Once upon a time", addSpecialTokens: false)
let text = try tokenizer.decode(ids, skipSpecialTokens: false)
```

IDs are Int64. Decode the accumulated sequence when a single token can end
inside a UTF-8 character. The tokenizer handle is released on deinitialization.

## Choose a model source

Link `NXRTModelSource` for a Foundation-only file interface. Pass a
`LocalFileSource(pickedURL)`, a pinned `HubArtifact` from `NXRTHub`, or your
own `ModelSource` to the same importer. A source stages one file. The caller
creates a private, empty directory per import, validates the result, publishes
the complete model atomically and removes staging on failure or cancellation.
Treat `filename` as a label. Keep multi-file manifests, consent and library
eviction in the store.

For Playground's public search and cache reuse, add the local Swift package
`sdk/apple/HuggingFace` alongside `sdk/apple` and link `NXRTHuggingFace`.
Only the optional package resolves [swift-huggingface](https://github.com/huggingface/swift-huggingface).
Use Swift 6.2 or newer with the included pins.

```swift
import Foundation
import NXRTModelSource
import NXRTHub
import NXRTHuggingFace

func stageOffline(savedDescriptor: Data, in staging: URL) async throws -> URL {
  let policy = StagingPolicy(maxBytes: 1_000_000)
  let pin = try HubArtifact(descriptor: savedDescriptor, maxBytes: policy.maxBytes)
  let source: any ModelSource = HuggingFaceSource(pin, access: .cacheOnly)
  return try await source.stage(in: staging, policy: policy)
}
```

`HuggingFaceCatalog.search("mnist")` uses anonymous SDK search. Resolve the
selected revision with `HubSnapshot.browse` to retain LFS SHA-256 metadata.
`HuggingFaceSource` reads the official Hub cache at that exact commit and
verifies the installed copy. An invalid hit fails. A miss fails offline with
`.cacheOnly` or uses NXRT's bounded download with the default
`.cacheThenNetwork`. Supply a private `partials` directory for resume.
Downloads populate the NXRT store only. Reopen an installed file with
`pin.open(in:)` without consulting either the network or the Hub cache.

## Manage an offline library

Use one trusted app-private directory per library, owned by one process.
Create a fresh staging directory directly inside it. After verifying the
payload, use `publish` to admit its logical size and rename it into place.
A rejected stage stays with the caller for retry or cleanup.

Import `NXRTModelSource` and use the shared actor.

```swift
let store = ModelStore.shared
try await store.setLimit(512 * 1024 * 1024, in: directory)
let root = try await store.publish(stage)
let installed = try await store.roots(in: directory)
let result = try await store.withLease(root) {
  try await runAndCloseSession(root)
}
try await store.remove(root)
```

Keep every session and file mapping inside the lease. Removal hides an
installation immediately and rejects new leases. Files and quota remain
until the last reader and writer exit. Listing roots retries interrupted
deletions. For a custom installer, allocate a fresh `destination` and use
`reserving` for the entire transfer and atomic rename. A second writer for
the same destination fails. Never reuse a removed path.

`budget` counts reservations plus visible top-level payload files, including
files pending deletion. Hidden files, subdirectories and the store records
`title`, `hub.json`, `group.json`, `pending.json` and `download.json` are excluded.
Keep payloads at the top level. Check temporary space and physical capacity
separately. The store does not validate model contents or evict automatically.

## Optional Hub files

Public access is anonymous by default. For a private or gated repository,
supply [an account-scoped HubAccess](../README.md#authenticated-hub-access)
when resolving a file or browsing a snapshot.

Link the NXRTHub product for explicit downloads. The base NXRT Swift module
does not initiate network access.

```swift
import Foundation
import NXRTHub

let plan = try await HubArtifact.resolve(repository: "onnxmodelzoo/mnist-12",
                                         filename: "mnist-12.onnx", maxBytes: 1_000_000)
// Show plan.url and plan.bytes before accepting the transfer.
let saved = plan.descriptor
let cache = URL.cachesDirectory.appendingPathComponent("HubTransfers")
let model = try await plan.download(to: directory, cache: cache) { received, total in
  print(received, total)
}
// Later, even offline, on a worker thread
let verified = try HubArtifact(descriptor: saved, maxBytes: 1_000_000).open(in: directory)
```

Save the descriptor before starting. Cancel the task to pause, then call
`download` again with the same cache to [resume](../README.md#pause-and-resume).
The progress callback runs off the main actor. For your own transport use synchronous `install(transfer:in:)` on a worker.
See [storage and verification limits](../README.md). `file(in:)` only computes
the destination. Use `open` to check integrity.

### Pin a model and its companions

Build a `HubSelection` before transfer. It checks one repository and commit,
distinct paths, up to 64 files and a total byte budget. The first pin is the
entrypoint. Use [HubInstaller and leased offline access](../README.md#install-and-reopen-a-pinned-selection)
for resumable transfers and atomic publication. The example below shows
the underlying descriptor API for custom storage.
Keep the descriptor in trusted app storage. Offline open checks every file
against its pin and returns paths in selection order.

```swift
let selection = try HubSelection(model, companions: [tokenizer], maxBytes: budget)
let saved = selection.descriptor
// After installing every file and publishing the private directory
let restored = try HubSelection(descriptor: saved, maxBytes: budget)
let paths = try restored.open(in: directory)
```

A single file keeps its original descriptor. A multi-file selection encodes
an ordered JSON array of UTF-8 descriptor strings, up to 4 MiB. The caller
chooses the companions. Use `HubGroup` to discover and assemble ONNX external
weights referenced by the graph.

## Use a locally staged SDK

Maintainers with the toolchain above and Python 3.11+ can run
`./stage-swift.sh` followed by `./check-swift.sh` here. Staging builds optimized
arm64 slices in place and writes two versioned archives, an [SDK inventory](../README.md#offline-sdk-inventory) and SHA256SUMS under
`Artifacts/release`. The check extracts the SDK and runs an independent
[SwiftPM client](consumer) in release mode on an Apple Silicon Mac.

For app development, obtain the archives, inventory and trusted checksums from your build,
run `shasum -a 256 -c SHA256SUMS` in their directory, then unpack the
`nxrt-swift-<version>.zip` archive. Add `sdk/apple` as a local package in Xcode
and link NXRT. Add NXRTHub for Hub access. No Rust toolchain is required.
The separate CNXRT ZIP contains only the native binary target for package
maintainers. Adding it alongside the SDK would duplicate the runtime.

Replace the entire extracted SDK on upgrade so headers, Swift sources and native
code stay in sync. For a missing slice check that Xcode targets arm64 and the
correct platform. This process does not publish a public package.

## Carry state across calls

Use a local copy of [history.onnx.textproto](../native/history.onnx.textproto).
This CPU example appends a row, then asks a zero query to attend to both rows.

```swift
func history(_ model: URL) async throws -> [Float] {
  let owner = try StateOwner(.kvCache(capacity: 2))
  let session = try await InvocationSession.load(model, owners: ["history": owner])
  do {
    let empty = try await session.empty("history")
    let first = try await session.invoke(
      ["x": Tensor([2, 4], shape: [1, 1, 1, 2])], states: ["history": empty],
      outputs: [], successors: ["next"])
    let next = try await session.invoke(
      ["x": Tensor([0, 0], shape: [1, 1, 1, 2])], states: ["history": first.states["next"]!],
      outputs: ["y"], successors: [])
    await session.close()
    return try next.tensors["y"]!.floats() // [1, 2]
  } catch {
    await session.close()
    throw error
  }
}
```

ARC retains immutable versions independently of sessions. Reuse a pin to
branch and supply the same owner to authorize another compatible session.
Cancellation is checked before submission and after execution. Discard
candidates to preserve the previous version. No in-flight kernel interruption
is promised. For non-KV models use `StateOwner(.tensorBundle)` and
`session.initial("prior", fields: ["total": seed])`. See the
[accumulator and handoff tests](Tests/NXRTTests/InvocationTests.swift).

## Share a host limit

```swift
let host = try ConcurrencyLimiter(limit: 2)
let session = try await Session.load(modelURL, admission: host)
try host.setLimit(0)
let activeCalls = try host.snapshot().active
try host.setLimit(1)
await session.close()
```

The same grant works with `InvocationSession.load`. Omit it for standalone
use. [Admission and lifetime](../native/README.md#optional-host-admission)
describe what can still finish after a pause.

## Workflow model lifetime

Use [`Model.withInspected`](../README.md#inspect-a-local-model-and-run-independent-calls)
for a local workflow directory or package. You can inspect descriptors, prepare
multiple entries and consume their streams in one scope. The SDK waits for
native teardown before returning or propagating an error. A retained prepared
handle is closed when the scope ends. Use `Model.inspect` and await `close()`
yourself for a longer-lived owner, such as a camera session across UI actions.

## Optional streaming text generation

Use `./check-swift.sh --workflow` to test the extracted SDK and a separate
SwiftPM consumer. Select `NXRTWorkflow` and link one distribution for the
entire app. The default build leaves the generation engine out.

```swift
import Foundation
import NXRTWorkflow

func run(_ url: URL, prompt: String) async throws {
  try await Model.withDecoder(url) { model in
    for try await event in model.generate(prompt, maxNewTokens: 64) {
      switch event {
      case let .token(_, text): print(text, terminator: "")
      case let .finished(reason): print(reason)
      }
    }
  }
}
```

Pass a local decoder directory or a managed `.nxrtpackage` with a default
generation workflow, declared tokenizer and context capacity. Use `generate` for a fully
formatted prompt. For tensor-only packages use `Session`.

For a workflow with `package.prompt_template`, replace the generate call with
`model.chat([.init(.user, "hello")], maxNewTokens: 64)`.
Pass the full history of system, user and assistant text on every call.
The engine applies the package template and tokenizes once. Each request
accepts 1–4096 messages within 1 MiB of encoded JSON. A missing template
fails when the stream starts. There is no implicit raw prompt fallback.

Keep the file available for the whole `withDecoder` call. Run one or more
turns inside the closure. It runs in the caller's isolation context. The
scope waits for native teardown on success, failure and cancellation, so
a surrounding file lease can end when the call returns or throws. Collect
the sequence inside the scope. A returned sequence would refer to a closed
model. Use `Model.openDecoder` and `await model.close()` for a longer lifetime.

Each iterator starts a fresh request on its first `next()`. Only one iterator
can generate at a time per model. The worker reads one event per demand.
The Rust output queue allows one item and up to 1 MiB. A workflow
may commit an entire turn before the first event. An empty token fragment
can represent pending UTF-8 or a special token. The sequence ends with a finish
reason or throws. Breaking a loop drops its iterator. If retaining an iterator
manually, `cancel()` signals the producer and returns immediately.
Use `await iterator.cancelAndWait()` to wait for native request release
before reusing the loaded model. This is safe before first demand and on
repeat calls. Task cancellation observed entering or awaiting `next()`
also drains the started request before throwing. Cancellation leaves
previously committed work intact. Use `await model.close()` to additionally
tear down the engine, even when the producer is paused.

For a [downloaded development snapshot](../README.md#open-playground-from-a-development-snapshot),
set `NXRT_SWIFT_DISTRIBUTION` to the absolute `release-workflow` directory.
Run `./check-swift.sh --workflow` and `./check-ios.sh --simulator --playground`
from the matching checkout. The scripts verify the inventory before
extraction. Swift wrappers, framework slices, fixtures and the Xcode project
come from the ZIP. The checkout supplies the independent consumer and checks.

For local development leave that variable unset. After building the Workflow XCFramework, run `./check-ios.sh` to link the
Swift consumer for arm64 iOS and Simulator and inspect dynamic dependencies.
Mobile CI uses `./check-ios.sh --simulator --playground` to run all five
consumers and the Playground metrics, packaged graph and chat tests on an
available iPhone simulator. The UI test requires an empty model library.
Omit `--playground` to run the consumers without installing the app.
The script prefers an already booted device and shuts down
only one it started. Use `./check-ios.sh <simulator-UDID>` to target a booted
simulator explicitly. Each configuration checks repeated inference, admission,
`external.nxrtpackage` and `history.nxrtpackage`. The Workflow consumer also streams
`generation.nxrtpackage` through EOS and verifies the Playground's
`chat.nxrtpackage` with and without conversation history. The Hub and combined
Hub + Workflow checks [reopen installed packages in fresh processes](../README.md#reopen-a-package-in-a-new-process).

### Linked executable size

The simulator measurements use the Workflow release archive from
`cc0828a38` with SDK 0.1.0-dev.9 and iOS SDK 27.3. The historical device
measurements predate the Workflow migration.
Each delta subtracts a minimal Swift executable built with
the same optimization, dead stripping and symbol stripping flags. Only the
selected wrappers and calls vary. The CI ceilings leave room for toolchain
differences while catching accidental inclusion of the full generation stack.

| Swift calls | Device delta (bytes) | Simulator delta (bytes) | CI ceiling |
| --- | ---: | ---: | ---: |
| Core | 28,173,328 | 28,667,120 | 36 MiB |
| Core + Hub | 28,591,432 | 29,325,896 | 36 MiB |
| Core + Text | 29,774,008 | 30,263,392 | 36 MiB |
| Core + Workflow | — | 72,018,192 | 80 MiB |
| Core + Hub + Workflow | — | 72,612,928 | 80 MiB |

These figures exclude models, application resources, distribution signing
and store compression. The device executables were linked and inspected only.
Execution was verified on the iOS 27.2 simulator.

## Bundle Metal explicitly

For an arm64 iOS app with the base SDK built as above, install Bazelisk and
build the optional provider from a trusted checkout. From `mobile/apple` run

```sh
git clone https://github.com/google-ai-edge/ml-drift.git /tmp/ml-drift-ios
git -C /tmp/ml-drift-ios checkout a575efa02cd528d9e3bbe7f6e1d2d865fcd6cb3a
./build-metal.sh /tmp/ml-drift-ios
```

Set the Playground **build setting** `NXRT_DRIFT_METAL=YES` to embed and
sign both frameworks for the selected platform. In Models select **Require
Drift Metal**. In another app, embed and sign both `NXRTDrift.framework`
and `NXRTMetal.framework` from `Artifacts/metal/$PLATFORM_NAME` under
the app’s Frameworks directory. Keep the simulator and device builds separate.
The SDK loads these fixed names only on explicit request.

```swift
let model = try await Session.load(url, placement: .requireDriftMetal)
let first = try await model.executionRegion(at: 0)
print(first.provider)
await model.close()
```

The session rejects missing libraries and plans with any non-Drift regions.
The provider name should be `ml_drift`. Host tensor ports can still display
`cpu:0`. Transfer costs and device performance need measurement on real
hardware. To run the packaged Add UI test and the hosted attention test with a
clean simulator, use

```sh
xcodebuild -project Playground/Playground.xcodeproj -scheme PlaygroundDeviceTests \
  -destination "platform=iOS Simulator,id=$UDID" NXRT_DRIFT_METAL=YES \
  -only-testing:DriftTests \
  -only-testing:PlaygroundUITests/PlaygroundUITests/testPackagedGraph test
```

The build setting also selects the test expectations. Omit it to test
that the strict Metal request fails without the framework. Both builds run
the [shared causal GQA graph](../native/tests/attention.onnx.textproto) on
CPU. With Metal enabled, the test feeds each provider its own returned K/V
tensors for three rounds (past lengths 3, 5 and 7) and compares all FP32
outputs with absolute tolerance 1e-5. This exercises explicit tensor handoff.
Opaque state storage and device residency require separate tests.

## Apple provider checks

The mobile SDK ships the CPU provider. The research ANE provider and its
private binding must stay out of both distributions, including macOS slices.
For each target and feature set, `build-xcframework.sh` checks the normal
Cargo dependency tree and scans every static archive for known private
framework paths, class references and provider symbols. A binding may resolve
class names dynamically, so scanning only the linked application would miss
some dependencies.

`check-ios.sh` also checks each linked consumer. Mobile CI scans the
unsigned Release Playground executable. To check another final app, run
`python3 scripts/verify_apple_mobile.py path/to/App.app/App` from the repository
root. The marker list covers known risks and cannot prove public API compliance
or actual accelerator execution.

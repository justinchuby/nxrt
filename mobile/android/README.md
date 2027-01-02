# NXRT on Android

This first library exposes the Native CPU session. It reads a local ONNX graph,
accepts named dense tensors, and returns the requested outputs with owned bytes.
There is no server, network permission, Hub dependency or embedded model in the
core AAR. Applications supply the model and associated external data files.

Run the complete block on one worker thread, including opening and closing.
For example, with an app-provided Kotlin coroutines dependency, keep the body of
`withContext` synchronous so the session stays on the same thread.

```kotlin
import ai.nxrt.Session
import ai.nxrt.Tensor
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

suspend fun example(path: String): FloatArray = withContext(Dispatchers.Default) {
    Session.open(path).use { session ->
        val x = Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 0f, 2f, 3f))
        session.run(mapOf("X" to x), listOf("Y")).getValue("Y").toFloatArray()
    }
}
```

For token IDs and integer indices, select the type declared by the graph.
Typed factories check element counts before allocating storage. Read back
with `toLongArray()`, `toIntArray()` or `toFloatArray()`. These accessors
reject incompatible types, byte lengths and dimensions.

```kotlin
val ids = Tensor.longs(longArrayOf(1, 3), longArrayOf(101, 42, 102))
val index = Tensor.ints(longArrayOf(), intArrayOf(0)) // scalar
val empty = Tensor.longs(longArrayOf(1, 0), longArrayOf())
```

Replace X/Y and shapes with the actual graph ports. Use `Tensor(dtype, shape,
data)` to supply raw little-endian bytes with an ONNX dtype code supported by
the Native C ABI. String tensors are unsupported. Kotlin owns the raw arrays.
Do not mutate them during a call. The C ABI copies input bytes, and the bridge
copies outputs before releasing native handles. Errors from NXRT carry the
C status code and original message in `NxrtException`. A session can run many
times. Calls block until completion. Cancellation of a Kotlin coroutine cannot
interrupt native execution in this version.

Use the same session APIs with a local [packaged graph](../README.md#run-a-packaged-graph)
to access external weights inside a `.nxrtpackage` archive.

## Build the library

The initial target is arm64-v8a on API 26+. Use JDK 17, Gradle 8.11.1, Android
SDK Platform 35, CMake 3.22.1, NDK 28.2.13676358, the repo Rust toolchain and
the `aarch64-linux-android` Rust target. Set `ANDROID_HOME` to the SDK root.
Run from the repository root on macOS or Linux.

```sh
mobile/android/build-aar.sh
# With an attached arm64 device, also exercise the real JNI library.
mobile/android/build-aar.sh :connectedCoreDebugAndroidTest
# Verify v3 inspection and execution in the Workflow flavor.
mobile/android/build-aar.sh --workflow :connectedWorkflowDebugAndroidTest
```

The script builds the Native Rust static archive and then links it into
`libnxrt_jni.so` in the AAR under `mobile/android/build/outputs/aar/`. Rerun
the script when changing Rust code. A local Kotlin Android app can consume
the AAR with `implementation(files("libs/nxrt-core-release.aar"))` after copying it.
The release AAR has consumer rules for JNI names. Before distribution, test
a minified app and verify ELF and APK alignment on 4 KB and 16 KB devices
using the [Android page size checklist](https://developer.android.com/guide/practices/page-sizes).
The arm64 instrumented test and the host smoke below share the same ReLU model
and assertions. A host pass alone says nothing about Android linkage or speed.

## Check the bridge on a host JVM

Use a JDK with JNI headers via `JAVA_HOME`, Kotlin 2.2.21 (`kotlinc` on PATH)
and a C++17 compiler. The host test links the same C archive as the C smoke.

```sh
mobile/native/smoke.sh
mobile/android/smoke.sh
```

The smoke test runs with JNI checks enabled. It validates tensor values and
shape after session close, a missing graph, invalid sizes and names, UTF-8
error details, thread ownership, double close and a refused run after close.

## Playground

Playground selects the Hub + Text + Workflow variant for [named tensor workflows](../README.md#run-a-workflow) and packaged text generation. Apps that
only need tensor inference can still use the core AAR.

Use `Model.withInspected` for a package. For loose catalog files, `Stage.withDocument`
assembles the metadata, graphs and companion files for the same SDK call. Prepare
and use the workflow inside that scope. For a camera stream, keep one classifier
for the whole capture and send only predictions and previews to the UI. On stop
or cancellation, the SDK closes the model on its worker before staging files
are removed.

With the same prerequisites, attach an ARM64 Android device and run
`mobile/android/build-aar.sh :playground:installDebug` from the repository root.
Open **NXRT Playground**. In Tensor Lab, the bundled ReLU graph maps −1, 0, 2, 3 to 0, 0, 2, 3.
Adjust the four sliders and run again. Only Playground declares Internet access,
for the [Explore → Recognize digits download](../README.md). The AAR requires none.

After building the host JNI library with the smoke commands, run
`NXRT_MNIST_MODEL=download gradle -p mobile/android :playground:testDebugUnitTest`.
Replace `download` with an absolute path to the pinned model to run offline.
With this variable unset, the model-dependent test is skipped.

## Choose a model source

Every AAR includes `ModelSource`, `StagingPolicy` and `LocalFileSource`.
Use a `File` directly or provide a fresh stream for each attempt from an asset,
a document picker or your own storage. The Hub variants also expose a pinned
`HubArtifact` as a source. Run staging on an I/O worker.

```kotlin
import ai.nxrt.LocalFileSource
import ai.nxrt.ModelSource
import ai.nxrt.StagingPolicy
import java.io.File

fun stageSelected(source: ModelSource, privateDirectory: File): File =
    source.stage(privateDirectory, StagingPolicy(maxBytes = 64L * 1024 * 1024))

fun fromDocument(resolver: android.content.ContentResolver, uri: android.net.Uri): ModelSource =
    LocalFileSource("selection.nxrtpackage") {
        requireNotNull(resolver.openInputStream(uri)) { "Reopen the document and grant read access." }
    }
```

Create a private staging directory per import. Only use `filename` for display.
Validate the staged file and publish the entire model atomically under
store-controlled names. Clear abandoned local staging directories. Supply
`availableBytes` to constrain disk usage and `partials` to retain resumable
Hub downloads on the same volume. Pass a throwing `checkCancelled` callback
for cancellation and a `progress` callback for received and expected bytes.
The expected count may be unknown.

## Manage an offline library

Use one trusted app-private directory per library, owned by one process.
Create a fresh staging directory directly inside it. After verifying the
payload, use `publish` to admit its logical size and rename it into place.
A rejected stage stays with the caller for retry or cleanup.

Use `ai.nxrt.ModelStore` on an I/O worker. Its suspend callbacks require only
the Kotlin standard library. Supply a cancellation check before publication.

```kotlin
ModelStore.setLimit(directory, 512L * 1024 * 1024)
val root = ModelStore.publish(stage) { task.ensureActive() }
val installed = ModelStore.roots(directory)
val result = ModelStore.withLease(root) {
    runAndCloseSession(root)
}
ModelStore.remove(root)
```

Here `task` is the calling coroutine's `currentCoroutineContext()` when using
kotlinx.coroutines.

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

Maven resolves the coroutine runtime for Hub variants transitively. When
using raw Hub AARs, add `org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2`
to the application dependencies.

Public access is anonymous by default. For a private or gated repository,
supply [an account-scoped HubAccess](../README.md#authenticated-hub-access)
when resolving a file or browsing a snapshot.

Choose `nxrt-hub-release.aar` instead of the core AAR for the same Session API
plus `ai.nxrt.HubArtifact`. Grant Internet access in the app for remote operations.
Run the blocking methods on an I/O worker. Pass a cancellation check to interrupt
between network reads. Use `install(transfer, directory)` for your own transport.

```kotlin
import kotlinx.coroutines.ensureActive

// Inside a worker coroutine with an Android Context
val plan = HubArtifact.resolve("onnxmodelzoo/mnist-12", "mnist-12.onnx", maxBytes = 1_000_000)
// Show plan.url and plan.bytes before accepting the transfer.
val saved = plan.descriptor
val task = kotlinx.coroutines.currentCoroutineContext()
val model = plan.download(directory, cache = java.io.File(context.cacheDir, "HubTransfers"),
    progress = { received, total -> println("$received / $total") },
    checkCancelled = { task.ensureActive() })
// Later, even offline
val verified = HubArtifact(saved, 1_000_000).open(directory)
```

Save the descriptor before starting. Cancel the worker to pause, then call
`download` again with the same cache to [resume](../README.md#pause-and-resume).
Progress callbacks run synchronously on the worker.
See [storage and verification limits](../README.md). `file(directory)` only
computes the destination. Use `open` to check integrity.

### Pin a model and its companions

Build a `HubSelection` before transfer. It checks one repository and commit,
distinct paths, up to 64 files and a total byte budget. The first pin is the
entrypoint. Use [HubInstaller and leased offline access](../README.md#install-and-reopen-a-pinned-selection)
for resumable transfers and atomic publication. The example below shows
the underlying descriptor API for custom storage.
Keep the descriptor in trusted app storage. Offline open checks every file
against its pin and returns paths in selection order.

```kotlin
val selection = HubSelection(model, listOf(tokenizer), maxBytes = budget)
val saved = selection.descriptor
// After installing every file and publishing the private directory
val paths = HubSelection.restore(saved, budget).open(directory)
```

A single file keeps its original descriptor. A multi-file selection encodes
an ordered JSON array of UTF-8 descriptor strings, up to 4 MiB. The caller
chooses the companions. Use `HubGroup` to discover and assemble ONNX external
weights referenced by the graph.

## Local tokenization

Use the Text variant for local tokenization or Hub + Text to also download
artifacts. Load trusted, size-limited Hugging Face tokenizer.json bytes on
a worker thread and reuse the handle. Encode returns a LongArray. Decode
the accumulated sequence when a token may end inside a UTF-8 character.

```kotlin
import ai.nxrt.Tokenizer

Tokenizer(jsonBytes).use { tokenizer ->
    val ids = tokenizer.encode("Once upon a time", addSpecialTokens = false)
    val text = tokenizer.decode(ids, skipSpecialTokens = false)
}
```

## Use a locally staged SDK

See [snapshot setup](../README.md#open-playground-from-a-development-snapshot)
to open the bundled Compose project. From a checkout matching the snapshot,
set `NXRT_MAVEN_REPOSITORY` to the absolute Maven root before invoking
`./check-maven.sh` to check the download in a temporary consumer project.
It also unpacks and builds the standalone demo using only the Hub + Text + Workflow coordinate,
checks the APK and all bundled ELF files for 16 KiB alignment and matches the
packaged JNI library against the Maven inventory.
With dependencies already cached, pass `--offline` to Gradle through the script.

From this directory, maintainers with the build prerequisites above and Python
3.11+ can run `./stage-maven.sh` followed by `./check-maven.sh`. The first
command publishes to `build/maven` only. Keep `build/symbols` separately for
native crash analysis. The second copies the [consumer](consumer) to a clean
directory and builds six SDK variants, an empty baseline and a deliberately
incomplete APK for loader tests. All eight APKs
use R8 minification and the same debug signing key. It checks
the AAR and APK library inventory, ELF segments and ZIP alignment.
For each variant it generates temporary JNI declarations from the compiled
Kotlin classes with JDK 17, type-checks the C++ bridge with the build NDK,
and compares the stripped library's Java exports and native dependencies
against the expected inventory. Keep native methods public, non-overloaded
and on top-level binding classes. JVM reference types that map to the same
JNI type still need runtime tests. Set
`ANDROID_SERIAL` to an arm64 test emulator to also install and run each APK.
Repeat with both 4 KB and 16 KB images. Without a serial it skips installation.

The Hub and combined Hub + Text + Workflow clients also
[reopen installed packages in fresh processes](../README.md#reopen-a-package-in-a-new-process).
To run the packaged graph and chat UI checks in the standalone Playground,
set `NXRT_CHECK_PLAYGROUND=1` alongside `ANDROID_SERIAL`. Use an emulator
with an empty Playground library. This installs the demo and test APKs.
A skipped UI test fails the check. No models are downloaded.

### Android release size

Local arm64-v8a measurements from the `cc0828a38` runtime with the independent
consumer checks in this tree, SDK 0.1.0-dev.9, JDK 21 and AGP 8.10.1. The APK delta
subtracts a 19,584-byte empty instrumentation APK with the same manifest.
It includes the test code, tiny model fixtures, dependencies and aligned
native library. The compressed AAR size describes the build dependency.
Play Store downloads and installed storage can differ from both columns.

| Maven suffix | AAR (bytes) | APK delta (bytes) | CI ceiling on delta |
| --- | ---: | ---: | ---: |
| core | 12,139,670 | 30,069,743 | 38 MiB |
| hub | 12,376,641 | 30,513,722 | 38 MiB |
| text | 12,807,159 | 31,645,466 | 38 MiB |
| hub-text | 13,036,080 | 32,006,534 | 38 MiB |
| workflow | 30,208,428 | 74,732,296 | 84 MiB |
| hub-text-workflow | 30,439,182 | 75,097,611 | 84 MiB |

The ceilings leave room for toolchain variance while catching an accidental
generation dependency in a smaller variant. Run `./check-maven.sh` to refresh
the measurements for your build.

### Configure the app

Give app developers the complete Maven directory, including the license and
[SDK inventory](../README.md#offline-sdk-inventory). In the app's
`settings.gradle.kts`, add this inside `dependencyResolutionManagement.repositories`

```kotlin
exclusiveContent {
    forRepository { maven { url = uri("/absolute/path/to/maven") } }
    filter { includeGroup("ai.nxrt") }
}
```

Keep Google and Maven Central for Android and Kotlin dependencies. In the
app's Gradle dependencies select exactly one of the following coordinates,
using the staged version from the workspace Cargo.toml.

```kotlin
implementation("ai.nxrt:nxrt-core:0.1.0-dev.9")
// Or select one other variant
// implementation("ai.nxrt:nxrt-hub:0.1.0-dev.9")
// implementation("ai.nxrt:nxrt-text:0.1.0-dev.9")
// implementation("ai.nxrt:nxrt-hub-text:0.1.0-dev.9")
// implementation("ai.nxrt:nxrt-workflow:0.1.0-dev.9")
// implementation("ai.nxrt:nxrt-hub-text-workflow:0.1.0-dev.9")
```

All variants include the same core classes and JNI library name. Upgrade the whole
coordinate together and refresh Gradle dependencies if restaging a dev version.
No Rust or native build is required in the app. If Android reports
`INSTALL_FAILED_NO_MATCHING_ABIS`, Android rejected installation before app
code could run. Use an arm64-v8a device or emulator with API 26 or newer.

If an installed app lacks its JNI library or Android cannot link it,
SDK calls throw `NxrtLibraryException`. You can check availability on a
worker before entering an inference screen.

```kotlin
val version = try {
    ai.nxrt.Session.runtimeVersion
} catch (error: ai.nxrt.NxrtLibraryException) {
    // Keep non-inference features available. Show error.message to the developer.
    null
}
```

Inspect `error.cause` locally for the Android linker diagnostic. Check
`lib/arm64-v8a/libnxrt_jni.so` in the installed APK or ABI split, remove
packaging exclusions and deliver the complete matching split set. A failed
load is retryable. Restart the process after replacing a loaded native library.
This check covers library loading only. Keep the Kotlin wrapper and JNI binary
from the same release to avoid missing methods.

With `ANDROID_SERIAL` set, `check-maven.sh` exercises all six binding groups
twice in a minified Hub + Text + Workflow app with the JNI library omitted, then runs each
normal SDK variant. Without a device it verifies the omission in the APK.

## Optional streaming text generation

Use `nxrt-workflow` for Session, inspection, typed tasks, streams and generation.
Build only that AAR with `./build-aar.sh --workflow`. It omits the standalone
Hub and Text bindings. Choose `nxrt-hub-text-workflow` to include them too.
Both variants use the same Workflow native archive and coroutine-based API.
The AAR owns the native thread. Load a local decoder directory or a managed
`.nxrtpackage` with a default text generation workflow, tokenizer artifacts
and a declared context capacity. Use `Session` for tensor-only archives.

```kotlin
import ai.nxrt.GenerationEvent
import ai.nxrt.Model
import java.io.File

suspend fun run(file: File, prompt: String) {
    Model.withDecoder(file) { model ->
        model.generate(prompt, maxNewTokens = 64).collect { event ->
            when (event) {
                is GenerationEvent.Token -> print(event.text)
                is GenerationEvent.Finished -> println(event.reason)
            }
        }
    }
}
```

For a workflow with `package.prompt_template`, replace the generate call with
`model.chat(listOf(ai.nxrt.ChatMessage(ai.nxrt.ChatMessage.Role.USER, "hello")), maxNewTokens = 64)`.
Pass the full history of system, user and assistant text on every call.
The engine applies the package template and tokenizes once. Each request
accepts 1–4096 messages within 1 MiB of encoded JSON. A missing template
fails when the stream starts. There is no implicit raw prompt fallback.

Keep the file available for the whole `withDecoder` call. Collect one or more
turns inside the block. The scope waits for native teardown on success,
failure and cancellation, so a surrounding file lease can end when the call
returns or throws. Returning an uncollected flow would leave it bound to a
closed model. For a longer lifetime use `Model.openDecoder(file)` and
manage closure explicitly.

Use `generate` for a formatted prompt. Each collection is a fresh request. A model accepts
one active collection. The reader waits for downstream demand before polling
again. The native output queue defaults to one item and 1 MiB. Use
`queueItems`, `outputBytes` and `onMetrics` to configure and observe it.
UTF-8 deltas can be empty. The flow emits one successful finish reason or
throws. A managed workflow may commit its entire turn before delivering its
first token. Ending collection early, cancelling its coroutine or throwing
from the collector stops native delivery. Committed work stays committed.
When collecting in a separate coroutine, use `job.cancelAndJoin()` before
starting another turn. Collection cleanup holds the active slot until the
producer releases the native request, even when the collector is cancelled.
The model remains loaded for the next turn.

`close()` cancels the active request and schedules resource destruction on
the owner thread. It is safe to repeat and returns without waiting. To wait
for native teardown call `awaitClosed()` after close. The app still owns any
work it started inside the collector.

## Bundle OpenGL ES explicitly

To qualify a development build, use the trusted `drift-android-arm64` artifact
from the same revision as the SDK. Set `nxrtDriftDir` to its extracted directory
at build time. From the repository root with one arm64 device attached, run

```bash
mobile/android/build-aar.sh :playground:connectedDebugAndroidTest \
  -PnxrtDriftDir="$PWD/drift-android-arm64" \
  -Pandroid.testInstrumentationRunnerArguments.class=ai.nxrt.playground.DriftTest
```

The Playground build checks ARM64 ELF alignment and packages exactly
`libnxrt_ep_drift.so`, `libnxrt_drift_opengl_es.so` and `libc++_shared.so`.
For your own app place those trusted files in `src/main/jniLibs/arm64-v8a`.
Keep a single compatible C++ runtime in the application. The SDK AAR includes
none of these libraries. Do not load code from a model repository.

In **Models**, inspect a graph and choose **Require Drift GLES**. For the same
policy in Kotlin use the regular session API on a worker thread.

```kotlin
Session.open(path, placement = PlacementPolicy.RequireDriftGles).use { session ->
    val plan = session.placement()
    for (i in 0L until (plan.regions ?: 1L)) {
        check(session.executionRegion(i).provider == "ml_drift")
    }
    val outputs = session.run(inputs, outputNames)
}
```

Automatic selection stays on CPU. The explicit request uses Android's native
library namespace with fixed names. Missing libraries, failed compilation and
unclaimed nodes fail the request. The host ports still report `cpu:0`.
Provider ownership cannot establish physical GPU usage or speed. The test
compares a packaged Add graph with CPU across inputs and reopened sessions.
It also reuses the previous FP32 Attention outputs as the next key and value
inputs, comparing all three outputs with CPU as history grows from 3 to 9.
This tensor test does not qualify opaque state, lower precision or an entire
decoder.
Omit the Gradle property and repeat to check refusal without the plugin.

## Test the standalone Drift provider

Use the extracted `drift-android-arm64` artifact from a trusted build of
`.github/workflows/drift-ep.yml`. Select an ARM64 development target from
`adb devices`. Run from the repository root with Android platform tools on PATH.

```bash
ANDROID_SERIAL=emulator-5554 mobile/android/check-drift.sh ./drift-android-arm64
```

Use Python 3.11 or newer. The script checks 16 KB ELF alignment, prints
artifact SHA-256 digests and selected device properties, runs each strict
test in its own process and removes its temporary device directory. Pass
`opencl` as the second argument on devices with an OpenCL driver. A missing
driver, timeout, filtered-out test or failed assertion fails the run.

The default suite exercises BiasAdd, Gather, linear and circular TensorScatter,
RotaryEmbedding, LinearAttention state replay, dynamic channel normalization
and padded convolution with changing weights. Run the extended suite before
claiming support for a new backend. It continues through failures and exits
nonzero with all failed test names. Retain the log with the artifact revision.

```bash
ANDROID_SERIAL=emulator-5554 mobile/android/check-drift.sh ./drift-android-arm64 opengl_es extended
```

These tests select the standalone Drift plugin exclusively. The host plugin
ABI can show CPU placement for host buffers. This label cannot identify the
hardware executing a shader. The mobile AARs still use the CPU provider.

### Development coverage snapshot

On Android 35 arm64 with 16 KiB pages and software GLES, the split suite
at df6712dff plus the precision test split passed 7/15 checks. The baseline
passed 6/7. The optimizer expands grouped com.microsoft LinearAttention
keys using Tile, which Drift declined. Multi-row FP32 Attention passed.
Both multi-row and dynamic FP16/BF16 Attention were declined. Packed spatial
convolution was declined, packed causal convolution failed its partition
assertion and the full session failed compiling a host graph. The runner
checks the ignored test inventory before execution. Rebuild the test binary
before running the extended suite. SHA-256 prefixes are 8f22d1faea82aefa
(test) and 1309275faa2ff293 (EP), with the GLES and C++ libraries below.

Earlier Android 35 arm64 emulators with software GLES produced these results.
These describe the specific fixtures and artifacts below. Repeat on hardware
before enabling any accelerated route.

| Standalone Drift checks | 4 KiB | 16 KiB |
| --- | --- | --- |
| GLES baseline | 7/7 | 7/7 |
| GLES multi-row suite across precisions and dynamic half Attention | incomplete coverage | incomplete coverage |
| GLES packed spatial convolution | declined | declined |
| GLES CausalConvWithState | FP32 replay passed, packed partition assertion failed | same |
| GLES full session | Add/Mul fusion assertion failed | same |
| OpenCL baseline | untested | library unavailable |

Artifact SHA-256 prefixes for reproducing this snapshot are `0e10d401556120e9`
(test), `9fe456f7edc9f75e` (EP), `41aa396726f70917` (GLES) and
`ab4e6c71b96b851d` (C++ runtime). The extended command exits with failure
on these emulators. A failure in a multi-case test leaves later cases unverified.

## Carry state across calls

Run this CPU example on one worker thread with a local copy of
[history.onnx.textproto](../native/history.onnx.textproto). The zero query
returns the mean of two rows.

```kotlin
fun history(path: String): FloatArray = StateOwner.kvCache(2).use { owner ->
    InvocationSession.open(path, mapOf("history" to owner)).use { session ->
        val dims = longArrayOf(1, 1, 1, 2)
        val first = session.empty("history").use { empty ->
            val row = Tensor.floats(dims, floatArrayOf(2f, 4f))
            session.invoke(mapOf("x" to row), mapOf("history" to empty), emptyList()).use {
                it.takeState("next")
            }
        }
        first.use { pin ->
            val zero = Tensor.floats(dims, FloatArray(2))
            session.invoke(mapOf("x" to zero), mapOf("history" to pin), listOf("y")).use {
                it.tensors.getValue("y").toFloatArray() // [1f, 2f]
            }
        }
    }
}
```

Use and close all handles on the same thread. Closing the result releases
untaken outputs. Each taken pin needs its own `use` or `close`. Retain a pin
to branch or retry. Share a state owner between compatible sessions to
authorize handoff. On cancellation after a synchronous call, close the
candidate before publishing anything. For a recurrent model use
`StateOwner.tensorBundle()` and `session.initial("prior", mapOf("total" to seed))`.
See the [shared host and device checks](src/check/kotlin/ai/nxrt/Smoke.kt).

## Share a host limit

```kotlin
ConcurrencyLimiter(2).use { host ->
    Session.open(path, admission = host).use { session ->
        host.setLimit(0)
        val activeCalls = host.snapshot().active
        host.setLimit(1)
    }
}
```

The same grant works with `InvocationSession.open`. The host can update a
limit from a lifecycle callback while session operations stay on their worker.
Omit it for standalone use. See [admission and lifetime](../native/README.md#optional-host-admission).

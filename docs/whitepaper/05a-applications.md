# 5a · From models to applications

Created `2026-12-30T23:08:44-08:00` · Last updated `2027-01-01T08:22:35-08:00`

Six months after you ship live captions, someone releases a better speech
recognizer. It uses a transducer, so the encoder and decoder calls in your
app no longer make sense. How did the old model's internal structure end
up in your UI code?

Ideally you could point the app at the new package and try it. The first
thing to check is whether the recognizer can produce partial text while
the microphone is open. A recognizer that waits for the end of the
recording could transcribe a memo perfectly and still be useless for live
captions. Once you know the package supports partial results, you can
measure how quickly they arrive on the phone.

## Three promises

- **Authoring.** Describe the computation and its application interface once.
- **Execution.** Run it wherever the requirements can be met.
- **Application.** Let a caller use the model without learning its implementation.

The last promise changes what we mean by portability. A file can load on
every phone and still force every app to reimplement resampling, tokenization
and the rules for turning overlapping windows into text. Moving those rules
to a reusable driver lets the app keep the decisions it actually owns,
such as microphone access and when a subtitle should fade.

## How much application code does a new model need?

In the proposed [Application Interface Contract](../../specs/inference/INTERFACES.md),
a classifier can expose `classify(sample)` by mapping two ports on a
prediction program. A generic client already understands the tensors.
Speech transcription may also need a vocabulary, decoding rules and an
interaction protocol. A versioned driver supplies that interpretation.
Removing an optional driver should leave independently usable programs
available. This gives a new task an entry point before it has a dedicated SDK.

## What can this package do here?

A speech decoder that returns logits and a recognizer that streams
captions might use the same acoustic graph. An app must discover the
promise made at the package boundary. The filename, a dynamic time axis
and a successful graph load cannot answer that question.

```mermaid
flowchart TD
  A["Inspect inference metadata and declared entries"] --> B["Match typed ports and effects"]
  D["Trusted drivers installed on this host"] --> B
  B --> C["Describe available interfaces and exclusions"]
  C --> Q{"Required contract and delivery supported?"}
  Q -->|no| F["Explain the missing capability"]
  Q -->|yes| P["Prepare selected entry on this device"]
  R["Provider capabilities and resource limits"] --> P
  P -->|admitted| W["Drive the declared workflow"]
  P -->|unavailable| F
  W --> O["Deliver outputs under the publication contract"]
```

**Declared, resolved and runnable are different claims.** The package
declares what its programs do. A compatible trusted driver can project
those programs into an application interface. Hardware, installed providers
and current budgets determine whether that interface can run here. A package
cannot install its own trusted code or grant itself device access.

In the [Rust discovery implementation](../../crates/nxrt-engine/src/application/discovery.rs),
a descriptor identifies the entry, contract and version. It can report
`Unavailable` with a field and reason, or `NeedsPreparation` when the
interface matches but graph, placement and memory checks remain. A host
can therefore reject a clip-only entry early. A positive match still
leaves the latency question open.

## A verb is a useful interface

**Proposed SDK, shown in pseudocode.** A recorder needs a final transcript.
A caption app also needs text before the recording ends. Make the caller
state that requirement while the microphone is still closed.

```swift
let recorder = try await model.prepare(.transcription)
let text = try await recorder.transcribe(recording)
```

```swift
do {
    let captions = try await model.prepare(
        .transcription, requiring: .incrementalDelivery)
    for try await update in captions.stream(microphone.frames) {
        subtitles.apply(update)
    }
} catch CapabilityError.unsupported(.incrementalDelivery) {
    showMessage("This model returns text only after recording ends.")
}
```

A clip-only model fails the second preparation before the app reads audio.
A successful check tells us the interface permits early results. We still
have to measure whether the device delivers a useful caption in time.

What happens when a factory wants a verb we have never heard of? A vibration
sensor feeds a model that estimates the risk of a bearing failing. Waiting
for an SDK release to add another task to an enum would put a human approval
queue in the path of every new application.

```text
  transcribe(audio)       run(inputs)       vendor.predictRisk(samples)
    typed SDK             dynamic API           third-party facade
          \                    |                    /
            selected entry + versioned contract
                              |
              trusted driver and prepared resources
                              |
                 direct call or streaming run
```

**Every typed API should project a contract.** A caller with the required
driver should also be able to discover and use that contract dynamically.
A new spelling in Swift should cost no new inference algorithm in Kotlin.
A new algorithm may require a trusted driver. A package cannot grant itself
permission to install code.

## Can we change our minds halfway through a sentence?

A caption appears as “good”, becomes “good morning”, then commits. The
next caption says “how are” when the user stops the recording. Suppose the
engine aborts the second turn. Keep “good morning” and remove “how are”.
If the second commit won the race, keep both. The same tap can produce
either outcome. The app requests cancellation and waits for the
reported outcome before finalizing the display. Follow [the same tap
through publication](07-state.md#did-the-second-caption-commit) and
[workspace reuse](08-scheduling.md#follow-the-resources).

One run can span many turns. A microphone packet might complete no turn
at all. A display update can combine several committed windows. A useful
SDK preserves those distinctions even when its entire public interface
fits in a few lines.

## Let applications test the architecture

Imagine the demo looks perfect because it calls a private decoder that
outside developers cannot reach. What did we just test?

> Every first-party product should exercise the same contracts available
> to third parties.

The [Mobile project](https://github.com/justinchuby/nxrt/issues/6381) gives
this principle a concrete test. Rebuild a Playground scenario in a small
external app using only distributed artifacts. If it needs private knowledge
of graph names, the public contract is missing something. If it needs to
choose a font, the SDK can leave that choice to the app.

| Consumer | What it can expose |
| --- | --- |
| Playground | Missing task semantics or lifecycle controls in the public SDK |
| CLI | A package that needs undocumented setup to run offline |
| OpenAI-compatible server | Stream and cancel a chat request without losing the last committed turn. |
| NVIDIA NIM-style inference | Select a supported world-model task from one package and reject an incompatible mode. |
| Coding agent | Expensive resume, broken forks or state lost across tool calls |
| Multimodal app | Component ordering assumptions hidden in a demo |
| Independent provider | A plugin contract that works only with private runtime types |

## Who keeps the model warm?

**Design target.** A recorder calls `transcribe` once when the user saves a memo. A voice
assistant calls it between turns while a language model and a synthesizer
share the device. The verb can stay the same. In the first case the caller
can own the model directly. In the second it can delegate residency and
contention to an [in-process Model Host](../architecture/decisions/hosting.md).
The application still decides whether an interruption cancels the reply.
That decision depends on what the user heard.

## The client we did not write

A client submits a video job and closes the connection. Another client
disconnects halfway through a live answer. Should inference stop? A durable
job can be expected to continue. An abandoned live stream may need prompt
cancellation. A single rule tied to socket lifetime cannot serve both.

That makes a protocol adapter a particularly useful usage validator. It
translates a client's expectations into public serving operations. If it
has to implement its own diffusion loop to deliver the video, we have
learned something about the limits of our execution interface.

**Test package evidence.** NXRT's [six-route test](../../crates/nxrt-server/tests/workflow_http/world_model_routes.rs)
drives one test package through chat, image, video, action and unified
inference routes. The next question is whether an independent client can
drive a real model such as Cosmos through a supported subset without a
private shortcut. The [validation matrix](../architecture/decisions/usage.md)
keeps these claims separate.

The recognizer swap is a test for [software
overfitting](03-evaluation.md). If the caption view still has to know how
to advance the old decoder, we have built that particular model into the
application interface. A third recognizer that produces only final
transcripts gives us a useful failure case to test before opening the
microphone.

[SDK design](../architecture/SDK_DESIGN.md) · [Streaming semantics](../architecture/STREAMING_WORKFLOW.md) · [Binding boundaries](../architecture/RUNTIME_ARCHITECTURE.md#language-bindings-and-binary-boundaries)

[Contents](README.md) · [Next — Prepared execution](06-execution.md)

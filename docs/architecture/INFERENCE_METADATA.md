# Inference metadata and workflow design

Created `2026-12-31T08:09:45-08:00` · Last updated `2026-12-31T13:18:51-08:00`

**Target architecture · v3** · [Specification](../../specs/INFERENCE_METADATA.md) · [Workflow Functions](../../specs/inference/FUNCTIONS.md) · [Application Interface Contract](../../specs/inference/INTERFACES.md)

Check [producer and consumer coverage](INFERENCE_PRODUCERS.md) for the
v3 paths exercised through Native. The [v2 reference](../../specs/INFERENCE_METADATA_V2.md)
and [authoring guide](../genai/AUTHORING_GUIDE.md) describe paths awaiting
migration. The design below includes capabilities still under development.

Give a host a text encoder, a denoiser and an image decoder. It can load
all three and still have no idea how many times to invoke the denoiser,
which estimate to carry forward, or whether to return a latent, an image
or both. These decisions change the result. They must survive a move from
a laptop to a server, even when every kernel and memory allocation changes.

Inference metadata lets the author ship those decisions with the graphs.
A compatible host can inspect a previously unseen composition, bind its
inputs and run it using components it supports. A developer can also call
a bare graph and own the loop in code. That path needs no metadata.

## Who writes the program?

Imagine importing the same decoder twice. A direct load stops at EOS.
After export it emits another token. Both ONNX graphs can be correct.
The bug is in the two places that decided how generation ends. Make that
decision once, while the source configuration is still available.

```mermaid
flowchart TD
  S["Checkpoint or exported graph"] --> I["Importer resolves source facts"]
  I --> G["Graph frontend or Mobius modules"]
  I --> A["Reusable workflow authoring"]
  G -->|typed ports| A
  T["ComfyUI translator or user code"] --> D["Portable declaration"]
  A --> D
  G --> B["Check final graphs, bindings and assets"]
  D --> B
  X["Existing graphs and assets"] --> B
  B -->|direct| R["Resolve selected program on this host"]
  B --> W["Bind destination paths and publish"]
  W --> L["Reopen and check actual members"]
  L --> R
  G -->|bare graph| C["Caller controls execution"]
```

There are two independent opportunities for reuse. [Mobius](MOBIUS_MODELING.md#final-model-assembly)
builds graphs such as an encoder or decoder. Workflow helpers combine their
contracts into programs. GGUF and Transformers can supply different weights
and token facts to the same generation helper. Diffusers can expose latent
and rendered results as peers sharing a denoiser. A third party can author
a new refinement loop with ordinary functions. Only genuinely new execution
semantics require a host capability.

| Owner | Decision |
| --- | --- |
| Source importer | Interpret source declarations and overrides. A SafeTensors byte range alone says nothing about a generation loop. |
| Graph frontend and Mobius assembly | Preserve graph ABI, weight ownership and state lineage across rewrites. Check the declaration against actual components. |
| Workflow author or shared helper | Choose calls, iteration, token policy, publications and interfaces. A translator can stop at a declaration. |
| nxrt-metadata | Supply general builders, the wire types and shared validation. Keep source parsing and family-specific recipes outside the schema. |
| nxrt-model-io | Bind portable artifacts and verify the selected declaration and assets. Delegate container mechanics to onnx-model-package. |
| Engine | Initiate import, resolve capabilities and prepare calls. Preserve the same semantics across direct and packaged execution. |

The [Program Builder design](INFERENCE_PROGRAM_BUILDER.md) follows one classifier
from declared ports to a checked product. Build ordinary v3 values in
metadata. Let Mobius prove the graph bindings after the last rewrite.

Share helpers where consumers actually overlap. A task-specific helper can
live beside its producer until it needs a common lower module. Keep it
callable without an Engine, device or session. The [publication contract](../../specs/inference/AUTHORING.md)
defines what each stage can promise, including when a missing asset must
prevent offline export.

## What travels with the model?

A package declares a contract. The host decides which provider can fulfill
it in the selected environment. [Component resolution](COMPONENT_RESOLUTION.md)
traces that decision from discovery to a prepared call. [Optional contracts](../../specs/contracts/README.md)
keep task semantics out of the core reader.

```mermaid
flowchart TD
  A["Application or server"] --> I["Optional interface or driver"]
  I --> P["Named program"]
  A -->|direct typed call| P
  P --> F["Calls with packaged function bodies"]
  P --> W["Sequence, invoke, branch, loop, emit"]
  F -->|expand or specialize| W
  W --> G["Graph components"]
  W --> H["Trusted host capabilities"]
  G --> E["Execution providers"]
  W --> T["Candidate state and publications"]
  T --> C["Commit or abort one turn"]
```

A program describes how values become a result. Every entry is a peer.
The package declares its components once. A host can prepare a subset,
share immutable weights and choose different placements for different
calls. Sharing a component does not share a conversation. The caller
selects the state bundle. The scheduler and Resource Manager retain
authority over execution and memory.

| Change | Where it belongs |
| --- | --- |
| New model architecture or solver equation | Graph supplied by the author or importer |
| Reusable control flow | Package-local function with typed parameters and a body |
| New public method over existing tensor ports | Declarative application interface |
| New interaction or external protocol | Independently versioned application driver |
| A step needing a trusted service | Host component with explicit effects |
| Better kernels, residency or replay | Provider and runtime plans |

The boundaries follow what needs to change. A new task can use a familiar
graph. A new graph can serve an existing task. Neither requires a central
list of architectures or a plugin per model.

## What does a known function buy us?

The precedent is [ONNX model-local functions](https://onnx.ai/onnx/repo-docs/IR.html).
An ONNX function supplies a graph body for an operator call. NXRT applies
that idea one level up. A Workflow Function supplies a workflow body for
a call within a program. Its arguments can include components and state
bindings. It can advance state and forward publications under the caller's
turn. The word “function” does not imply purity.

An ordinary program can write the steps inline, call a function or mix
both. There is no second workflow kind. The [SDK entry path](SDK_DESIGN.md#one-application-sdk)
does not change when an author extracts steps into a function.

A decoder loop contains useful information even before we know how to
accelerate it. Its identity suggests a candidate. Its packaged body gives
a compatible reader an executable reference. A template in Mobius can
generate this definition, then disappear. No template engine is required
at deployment.

```mermaid
flowchart TD
  A["Resolve function, slots and component arguments"] --> B["Validate executable body and effects"]
  B --> C{"Can a candidate preserve the whole call?"}
  C -->|yes| D["Prepared loop executor"]
  C -->|no| E{"Can it specialize a child region?"}
  E -->|yes| F["Fast decoder and authored selector"]
  E -->|no| G["Expand into primitive steps"]
  D --> R["Recheck guards and resource grants"]
  F --> R
  G --> R
  R --> T["Run inside the caller's turn"]
```

Consider the [worked generation loop](../../specs/inference/examples/generate.yaml).
It takes a decoder and selector as component arguments. A GPU can replay
the decoder while the caller's custom selector runs as a graph. If the
selector adds a stop condition, a whole-loop executor must preserve it
or decline the match. The same rule applies to an extra publication,
a change in random draws or an unconsumed last token.

The planner can also recognize a hand-authored region after proving the
same semantics. Keep the original call boundary and the expanded view
available during planning. Avoid making authors reverse-engineer a fusion
pattern just to reach an optimized kernel.

The [existing decoder builder](../../crates/nxrt-metadata/src/decoder_workflow.rs)
already supports several iteration policies. These are candidates for
specialization when their preconditions hold. The target reader has no
required list of generation algorithms. A draft verifier needs its own
proof of equivalent selection, state, delivery and effects. Batching
requires row independence and a reversible mapping back to callers.

## Who chooses the next token?

A coding request may want deterministic completion. A story request may
prefer a distribution shaped by temperature and top-p. Both can use the
same decoder and weights. Expose the logits once and let the application
select a supported [generation policy](../../specs/contracts/GENERATION.md).
The [tiny example](../../examples/inference_metadata/v3/mobile/tiny.yaml)
binds two views to one program. A host can offer only the greedy view.

```mermaid
flowchart TD
  D["Decoder logits"] --> A{"Who owns selection?"}
  A -->|Application driver| P["Package defaults or request policy"]
  P --> C["Constraints and ordered processors"]
  C --> S["Greedy, categorical or adaptive selection"]
  A -->|Authored workflow| G["Bound selector graph or function"]
  G --> T["Chosen token"]
  S --> T
  T --> E["Stop check and publication"]
  E -->|continue| F["Feed back on the next invocation"]
```

Choose one path. A music model can supply a learned codebook selector
without teaching the core language about music. An Engine-managed sampler
can keep logits on device and fuse transforms when it preserves their order,
random draws and observed results. Unsupported acceleration may fall back
to equivalent execution. Unsupported policy must remain explicit.

Keep RNG, grammar progress, adaptive feedback and penalty history with the
logical sequence. Driver state can remain private. Graph-owned state uses
typed slots. Coordinate both at the accepted cut without assuming that
publishing a token has already advanced the decoder cache. Beam search and
speculative verification coordinate branches above selection.

### Who can see a speculative result?

A driver can see a program result. It cannot read a temporary inside a
graph. When a graph verifies its own proposals, publish only the accepted
tokens. When the driver chooses the accepted prefix, expose [two program
roles](../../specs/contracts/SPECULATIVE_DECODING.md) with explicit results.

```text
propose → candidate IDs or logits → driver → mapped IDs → verify
                                      ↑                     |
                                      └── scores + feedback ─┘
                                      |
                            publish accepted prefix
```

Each program finishes a turn. The driver holds the returned tensors
privately and can discard a rejected candidate. Committed external writes
would break that guarantee. They require isolation or a single program
that makes the decision before committing.

## Why keep explicit control flow?

Consider a speech model that produces a partial transcript, revises it and
then finishes. The same tensor could be an internal hypothesis, a replacement
for the visible transcript, or a new event. Knowing when the tensor becomes
available does not tell a client which of those things happened.

The [cyclic reactive dataflow proposal](https://github.com/justinchuby/nxrt/issues/2337)
explored expressing recurrence through feedback edges. It was closed without
adoption. For review, an author should be able to point to the exact
initial value, stopping rule and publication site. With feedback alone,
the reader would also need to reconstruct firing, termination and visibility
rules. We keep those decisions explicit and let the compiler derive internal
dependencies. There is one authored language.

A function can group these choices without hiding them. A reader expands
the call to inspect the exact steps. For a one-pass classifier, the
[entire program](../../specs/inference/examples/classify.yaml) needs just
`invoke` and `emit`.

```text
graph output        program value       published result      application
     y ──invoke──► predictions ──emit──► scores ──mapping──► confidence
```

The application name creates no new numerical guarantee. If a score must
be normalized, express the transformation in the graph or bind a contract
that actually performs it.

### Follow a value across iterations

The existing [v2 image workflow](../../tests/fixtures/comfyui_workflows/txt2img_sd15/inference_metadata.yaml#L582-L700)
calls one denoiser with two different conditioning inputs. Guidance combines
the predictions. The solver produces a fresh `latent.body`. A carry gives
that value the role of `latent_state` on the next trip and at loop exit.

```mermaid
flowchart TD
  S["Initialize latent and loop condition"] --> Q{"Active and within bound?"}
  Q -->|yes| N["Denoise with both conditioning inputs"]
  N --> G["Combine estimates and run solver"]
  G --> C["Carry latent.body and loop.continue"]
  C --> Q
  Q -->|no| D["Decode latent_state"]
  D --> E["Emit image and final latent"]
```

The [v3 forecast example](../../specs/inference/examples/forecast.yaml)
uses the same idea. Its function forwards frame events and returns a final
frame privately to a summary graph. The caller sees the series and score.
Expanding the function must preserve both paths, including when paused.

A zero-trip loop keeps the initial carried value. A component implements
the solver equation. The interpreter needs no diffusion-specific step.
The same structure can advance [weather forecasts](../../examples/inference_metadata/catalogue/14-weathernext-rollout.yaml).
A scheduler may anticipate the final decoder and prepare its weights early.
It must still respect the selected branch, state dependencies and output order.

## What persists across calls?

```text
inside a program        value ───────────► one or many readers
across iterations       initial ──► carry ──► next
across invocations      slot v7 ──► graph ──► candidate v8
                         │                       │
                         └── abort keeps v7      └── commit publishes v8
```

Use the shortest lifetime that expresses the dependency. A speech decoder
can use the encoder result throughout a loop without allocating a permanent
slot. If a later turn must reuse a projection, bind it explicitly and
retain its source identity. A new recording invalidates cached projections
even when it has the same length. Rewinding generated text must preserve
the original recording.

Graph types and operators establish the transition. An input port without
a successor is a reader. The same slot may have differently named ports
on two graphs. The provider chooses a physical representation. A visibility
rule alone grants no permission to discard history needed by another reader.
A caller can initialize an opaque value directly or ask a compatible host
to construct one. Ordinary tensor feedback remains expressible through
typed values and carries.

Groups declare management relationships. Permission to fork does not
establish that a particular cut is available. Check all dependencies
before moving a single member. A turn can publish changes across several
groups. Output operations have their own semantics. A read and an event
can happen together without advancing the state version. See
[state and transactions](../../specs/INFERENCE_METADATA.md#state-and-transactions).

## How does an application discover the model?

```mermaid
flowchart TD
  A["Inspect program signatures"] --> B["Direct typed invocation"]
  A --> C["Resolve declared public port mappings"]
  A --> D["Match versioned interface contracts"]
  H["Trusted application drivers"] --> D
  B --> I["Describe each entry and its availability"]
  C --> I
  D --> I
  I --> P["Prepare the selected program and check resources"]
```

In the generation package, a generic client can exchange token IDs.
A text client needs a tokenizer and the declared completion contract.
An optional driver can be absent without taking away the token program.
A microphone, a network socket or an authenticated service still needs
host approval. A package cannot grant itself authority.

Keep three decisions separate. A driver interprets a task. A component
provider resolves an executable step. An execution provider runs a graph
region. Each can use the same identity and diagnostic conventions without
sharing privileges. Bind actual calls once during preparation. A registered
name that cannot run on the requested path should produce a reason before
the turn begins.

## What demonstrates portability?

Freeze a reader and its providers. Give another author the core
specification. Load a novel composition offline and compare it to a direct
reference. Disable every specialized function executor and repeat. Then
substitute one component, change a termination rule and remove an optional
driver. The results should follow the new definitions, with only the
dependent interface unavailable. Compare the next turn as well as the first
output. See the [function cases](../../specs/inference/FUNCTIONS.md#conformance)
and [application cases](../../specs/inference/INTERFACES.md#conformance).

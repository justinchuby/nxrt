# 5 · One model, many executions

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-31T13:18:51-08:00`

Part II follows **NXRT**, an inference runtime that loads models and
executes them on CPUs, GPUs and specialized accelerators. It has two roles
in this paper. As a product, it must earn its place by running real
workloads well. As a case study, it lets us ask whether the contracts
from Part I leave room for better implementations.

> **Any Model, Anywhere.**
>
> **Author once. Specialize many times.**
>
> **Keep the core small. Make capabilities composable. Pay only for what you use.**

A model author ships a multimodal assistant. A laptop runs the language
decoder on its GPU. A phone can also use a neural accelerator for images.
A server receives many text-only requests. Must the author maintain three
versions of the application to use the hardware well?

In [chapter 3](03-evaluation.md) the winning implementation depended on
how long the application lived. Here it also depends on which components
run and where. Freezing one answer into the model would force the author
to predict all three deployments at export time.

NXRT's goal is to let the author describe the computation once and let each
deployment select a compatible implementation. A device still needs the
required capabilities. When a requirement cannot be met, the useful answer
names it and explains what the caller can change. Portability includes the
ability to find out where a model will fail before committing a request.

What exactly does the author describe? A graph can say how to compute
one prediction. **Inference metadata** can say how to turn predictions
into a result. A host can discover the entry points, follow the declared
workflow and choose a local execution plan for each component.

## Two moments of optimization

During development, agents search over programs. During inference,
the resulting program chooses how to run a particular request. Every
choice settled during development narrows the second search. Which
decisions can we afford to settle early?

| | During development | During inference |
| --- | --- | --- |
| What stays fixed for this decision? | Architecture and module contracts | Model semantics and caller requirements |
| What can vary? | Algorithms, code and internal representations | Legal plans, bindings and placement |
| Who chooses? | Agents propose changes under review | Runtime and providers |
| What limits the search? | Experiment budget and review time | Preparation time, memory and available devices |
| What survives? | An accepted implementation and its evidence | A reusable plan while its assumptions hold |

An agent might spend days finding a better kernel. A phone should not have
to repeat that search. The developer can ship the kernel with a precise
eligibility rule. At invocation time the device checks the few facts that
determine whether it can safely use the result.

## Who writes the inference loop?

Imagine receiving three perfectly valid graphs for a text encoder, a
denoiser and an image decoder. You can execute each one. Can you generate
the image the author intended? Which graph runs twice per step? Which
value survives the iteration? When is an image ready to return?

Someone has to supply those answers. An application can own the loop.
A specialized engine can ship one. NXRT also lets the **model package
carry the procedure** so that a compatible runtime can orchestrate it
without a new model-family handler. This is what we mean by a
**self-describing model**.

[Inference metadata](../architecture/INFERENCE_METADATA.md) gives the
model a contract beyond any individual graph. A program describes
typed inputs and outputs, component calls,
control flow, state carried between steps and the values to publish.
The [interpreter](../genai/PIPELINE.md) understands a small vocabulary.
It can invoke a component, sequence calls, branch, loop and emit results.
Components supply the math, including policy decisions such as how to
update a latent or test a stopping condition.

### Can a runtime optimize a loop it has never seen?

Suppose a researcher ships a new way to select the next token. A runtime
knows how to run the decoder efficiently but has no built-in support for
the new selection rule. Should the researcher wait for the next release?

The proposed [Workflow Function](../../specs/inference/FUNCTIONS.md) ships
the procedure with the model. One host expands it. Another accelerates the
decoder and runs the unfamiliar selector as written. A third may replace
the entire loop after checking the definition and its observable behavior.
Changing the body without changing its name must never bypass that check.

The body also gives an agent a reference against which to test a new plan.
Two implementations may return identical text yet disagree about which
token the history has consumed. Continue the conversation for one more
turn and that hidden difference becomes visible.

A function also tells us where the SDK can stop. If the package already
selects tokens, a text client can render them. If it exports only logits,
a generation driver can coordinate multiple calls. Both use the [same
application SDK](../architecture/SDK_DESIGN.md#one-application-sdk). The
distinction matters just as much for speech. A packaged loop can process
a window, while the application driver decides when a microphone stream
has supplied the next window.

### Read one iteration

Follow the [converted ComfyUI fixture](../../examples/comfyui-import/README.md).
Its importer understands the source format. Once imported, the following
choices are visible in the [workflow itself](../../tests/fixtures/comfyui_workflows/txt2img_sd15/inference_metadata.yaml#L582-L700).

```mermaid
flowchart TD
  A["Set up schedule, noise and both text encodings"] --> L{"Continue within the step limit?"}
  L -->|yes| S["Prepare the current sample and step"]
  S --> U["Denoiser with negative conditioning"]
  S --> C["Denoiser with positive conditioning"]
  U --> G["Combine both estimates using guidance"]
  C --> G
  G --> P["Solver computes the next latent"]
  P --> T["Carry latent and continuation decision"]
  T --> L
  L -->|no| D["Decode the final latent"]
  D --> O["Emit image and latent"]
```

The two denoiser boxes are calls to the same component. The arrows show
dependencies. They imply neither parallel execution nor two copies of the
weights. Here is the loop's actual state binding, excerpted from the fixture.

```yaml
continue_when: loop_0_active
max_iterations: request.max_iterations
carried:
- cell: latent_state
  next: latent.body
- cell: loop_0_active
  next: loop.continue
```

The solver produces `latent.body`. On the next iteration it becomes
`latent_state`. On exit the decoder reads that same logical state. The
package specifies the dependency. The runtime can choose buffers, fuse
eligible work and place components on different devices while preserving
the result. The fixture uses tiny graphs to make the wiring inspectable.

### Change the task without changing the interpreter

| Example declaration | What repeats? | What leaves the workflow? |
| --- | --- | --- |
| [Protein encoder](../../examples/inference_metadata/catalogue/12-esm2-protein-encoder.yaml) | Nothing. Invoke the encoder once. | Residue embeddings |
| [Speech encoder and decoder](../../examples/inference_metadata/catalogue/04-whisper-encoder-decoder.yaml) | Nothing in this entry. Decoder inputs come from the caller. | Logits, with no promise of live captions |
| [Image generation](../../tests/fixtures/comfyui_workflows/txt2img_sd15/inference_metadata.yaml) | Denoising and solver updates | Decoded image and final latent |
| [Weather rollout](../../examples/inference_metadata/catalogue/14-weathernext-rollout.yaml) | Advance atmospheric state under a step bound | Forecast |

These are examples of expressible procedures. Each deployment must still
supply compatible components and satisfy their requirements. A new solver
that fits the existing contracts can travel as a component. A new effect
that the interpreter cannot represent requires a contract change. That
is the distinction between the two development loops in [chapter 4](04-evolution.md).

### Where other designs put the loop

[ONNX Runtime GenAI](https://onnxruntime.ai/docs/genai/reference/config.html)
already describes decoder pipelines, submodels and port mappings.
[GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) carries
structured metadata too. In the [llama.cpp simple client](https://github.com/ggml-org/llama.cpp/blob/master/examples/simple/simple.cpp),
the caller drives decoding, sampling and the end-of-generation check.
The useful comparison is which decisions an author can change by shipping
a different package. NXRT aims to make even the loop, its carried values
and its publication points portable across tasks.

## What travels with the model

An importer knows how to read a source format. Reusable model code in
[Mobius](../architecture/MOBIUS_MODELING.md) can express shared operations
such as a linear projection. Once the graph, weights and contracts are
resolved, an execution provider (EP) can optimize the projection without
knowing which importer produced it.

A developer can invoke a graph directly and own the loop. A distributor can
supply a self-contained package with graph components, weights, workflow,
tokenizer, templates and other required assets. That makes the package
**self-contained**. Every byte could be present and the caller could still
be left guessing which graph runs next. The entry contract and workflow
make it **self-describing**. Both routes should reach the same computation.

Consider a text-only request to a multimodal package. A seekable
`.nxrtpackage` archive can expose a stored weight range without unpacking
the vision encoder. Opening the archive, authenticating what will be used
and admitting executable code are different decisions. A chat template
formats messages for the existing generation path. It needs no separate
worker or decoding loop.

```text
                     model package
       ┌───────────────────┼────────────────────┐
  encoder graph      projector graph      decoder graph
       └───────────────────┼────────────────────┘
                  workflow and assets
                           |
                 prepared implementations
                  /         |          \
               CPU         GPU        accelerator
```

A component is a callable unit. A workflow connects calls. A graph defines
computation. A physical implementation can divide a graph across devices.
Jointly compiling several components is also conceivable when every visible
output, effect and scheduling boundary survives. Neither optimization
requires the author to merge the model into a single graph.

Consider an image encoder that handles a single photo on a phone and
batches of photos on a server. A phone can ship a prepared fixed-shape
plan. The server can select a batch size as requests arrive. Both owe the
caller the same preprocessing and embedding semantics. The author need
only describe the encoder once.

## The decoder illustrates the distinction

**Specialization changes execution.** A long prompt and a short verification segment can share the same authored component. The caller specifies the outputs it needs.

```mermaid
flowchart TD
  A["One symbolic decoder and shared weights"] --> B["Resolve request, device and shape"]
  B --> C["Prompt chunk plan"]
  B --> D["Decode plan"]
  B --> E["Verification plan"]
  B --> F["General dynamic plan"]
  C --> G["Requested outputs and successor state"]
  D --> G
  E --> G
  F --> G
```

A prompt chunk, a tool result appended to a long history and a single
generated token can invoke the same symbolic decoder. Each call supplies
a segment, its positions, the prior state and the outputs it needs.
One token could be the end of a prompt. Several tokens could be candidates
under verification. Length alone does not tell us what the caller intends.

Default to one portable graph for that logical computation. Let an EP that
requires fixed shapes prepare multiple variants. Preserve separately authored
graphs when their interfaces or algorithms genuinely differ. Share compatible
immutable weight storage while accounting for device replicas and packing.

A new backend can now improve the experience of a model author who has
never heard of it. That is also the test of generalization from Part I.

[Technical note · Import paths, extension points and package access](../architecture/decisions/authoring.md)

[Contents](README.md) · [Next — From models to applications](05a-applications.md)

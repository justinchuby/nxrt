# 5 · One model, many executions

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-31T07:43:06-08:00`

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

## What travels with the model

An importer knows how to read a source format. Reusable model code in
[Mobius](../architecture/MOBIUS_MODELING.md) can express shared operations
such as a linear projection. Once the graph, weights and contracts are
resolved, an execution provider (EP) can optimize the projection without
knowing which importer produced it.

A developer can invoke a graph directly and own the loop. A distributor can
supply a self-contained package with graph components, weights, workflow,
tokenizer, templates and other required assets. A packaged entrypoint tells
a compatible host how to run the model without custom application code.
Both routes should reach the same underlying computation.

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

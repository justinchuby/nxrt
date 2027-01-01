# Runtime design decisions

Created `2026-12-30T22:32:49-08:00` · Last updated `2027-01-01T08:16:08-08:00`

Read these notes after the [architecture overview](../RUNTIME_ARCHITECTURE.md)
or alongside [Part II of the white paper](../../whitepaper/05-portability.md).
Each begins with a decision a developer has to make. The worked examples
explain the contract, the alternatives and how to tell whether a change is
safe. They are design guidance. The linked local guides specify current
API and backend coverage.

| Question | Read | Original discussions |
| --- | --- | --- |
| Which facts survive import, packaging and serving? | [Building a portable model](authoring.md) | #4194, #4197, #4788, #4899, #3588 |
| Can independent clients use the same public contracts? | [Usage validators](usage.md) | #6381, #6926 |
| When can a provider specialize or replay work? | [From a region to a reusable call](execution.md) | #6928, #4363, #4476, #6098, #4164, #5787, #6836 |
| What can two sessions share, publish or undo? | [Ownership and recovery](state.md) | #4186, #3326, #4779, #4200, #4783 |
| When should an app delegate model lifetimes and scheduling? | [Model hosting](hosting.md) | #6973, #4204, #6926 |
| How can a host yield resources without violating an active call? | [Cooperative scheduling](host.md) | #4204, #4186 |
| Should we move the weights, the work or the state? | [Topology and residency](placement.md) | #4559, #4563 |
| Which experts should stay resident, move or be replicated? | [Adaptive MoE execution](moe.md) | [Evidence and research](moe.md#implementation-evidence) |
| What remains valuable if every model gets a custom implementation? | [Specialization and the future of a runtime](future.md) | #4209 |

**Reading the status.** A decision describes a boundary to preserve. A
worked example illustrates that boundary. A proposal needs implementation
and validation on the named route. Research has a higher bar still. It
should have a falsifiable benefit before any public interface depends on it.
The issue numbers identify the original discussions for readers who want the history.

## Find a diagram by scenario

| Follow | Start here | Then inspect |
| --- | --- | --- |
| Checkpoint to deployed model | [Importer paths](authoring.md#where-third-parties-enter) | [Package and cache](authoring.md#follow-one-byte-range) |
| One graph on several devices | [Provider choices](../FUSION.md#choose-how-to-execute-a-region) | [Replay guards](../EP_GRAPH_PREPARATION.md#native-compiled-graph-replay) |
| Prefill to decode | [Plan selection and handoff](execution.md#one-decoder-several-specialized-plans) | [Fork and failed branch](state.md#a-handle-is-not-permission-to-write) |
| A coding agent waiting for a tool | [Tool sequence](state.md#a-coding-agent-gives-us-a-counterexample) | [Resume after yielding](host.md#a-request-to-yield-in-20-ms) |
| Speech over a slow audio sink | [Voice interruption](hosting.md#prove-the-design-offline) | [Streaming credits](../STREAMING_WORKFLOW.md#backpressure-and-cancellation) |
| A smaller memory budget | [Actual reclaim](host.md#a-request-to-return-memory) | [Backing lifetime](../TENSOR_BACKING_LIFETIME.md#unproven-completion-permanently-revokes-the-original-owner) |
| Four Macs or one constrained GPU | [Stage boundaries](placement.md#why-shapes-are-insufficient) | [Where to run a cold expert](placement.md#move-weights-or-move-work) |
| Prepared artifact reuse | [Validity, misses and live admission](future.md#which-result-can-we-reuse) | [Break-even cost](../../whitepaper/extension-a-intelligence.md#the-break-even-point) |
| Fixed hardware | [Build outputs](future.md#what-would-ship-on-a-microcontroller) | [How to evaluate the next version](../../whitepaper/01-search.md#who-is-the-optimizer) |

## One request across the decisions

**Reading map.** Solid arrows follow a request. Dotted arrows show the decisions that constrain a step. Follow the topic links above for the detailed diagrams.

```mermaid
flowchart TD
  A["Source model"] --> B["Authoring and packaging"]
  B --> C["Application entry or public service"]
  C --> D["Workflow selects a component"]
  D --> E["Bind a prepared plan"]
  E --> F["Execute on selected providers"]
  F --> G["Resolve outputs and state"]
  G -->|more work| D
  G -->|complete| H["Deliver result"]
  S["Host scheduling"] -. ready work .-> D
  R["Resources and placement"] -. eligible plans .-> E
  V["Version and transaction rules"] -. publication .-> G
```

A coding assistant ships an archive with a decoder, a tokenizer and optional
image components. A text request selects only the assets it needs. The runtime
prepares a prompt plan and a token plan from one graph if the expected reuse
pays for both. The immutable weights can outlive either session.

The assistant pauses for a tool. Keep the committed history and the pending
token. Give back unneeded workspace. A browser may request that idle memory
be trimmed while audio runs. A second machine may offer more capacity, but
the cost of transferring the history can outweigh the remaining work.
After the tool returns, bind the new segment and compatible state to a fresh
invocation. The application decides whether to summarize the transcript.
None of these decisions requires serializing a running thread or adding a
coding-agent object to the runtime.

A dedicated appliance can make most of these choices before shipping.
A shared service can defer them until the next request. Both must preserve
the same observable computation.


Now resume the same request through a public serving client. Compare the
committed turn and requested outputs with the embedded path under matching
options. A private endpoint needed just to restore history would expose a
gap in the public contract. See [usage validators](usage.md).

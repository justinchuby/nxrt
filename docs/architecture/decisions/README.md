# Runtime design decisions

Created `2026-12-30T22:32:49-08:00` · Last updated `2026-12-31T06:57:18-08:00`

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
| What remains valuable if every model gets a custom implementation? | [Specialization and the future of a runtime](future.md) | #4209 |

**Reading the status.** A decision describes a boundary to preserve. A
worked example illustrates that boundary. A proposal needs implementation
and validation on the named route. Research has a higher bar still. It
should have a falsifiable benefit before any public interface depends on it.
The issue numbers identify the original discussions for readers who want the history.

## One request across the decisions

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

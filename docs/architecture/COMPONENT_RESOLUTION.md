# From a declared capability to a bound call

Created `2026-12-31T09:12:28-08:00` · Last updated `2026-12-31T12:32:38-08:00`

**Target architecture · v3** · [Workflow design](INFERENCE_METADATA.md) · [Component rules](../../specs/inference/COMPONENTS.md) · [SDK](SDK_DESIGN.md)

A text assembler knows how to turn a request into model inputs. Register
it under a single global “supported” flag and a tensor interpreter may
accept a step it cannot execute. A user then pays for loading the model
before finding out that the very first call will fail.

Support is a relation between a requirement and an execution environment.
It includes the boundary at which the operation is invoked. The same
contract vocabulary can serve three different consumers.

```mermaid
flowchart TD
    A["Application API"] --> D["Application driver · coordinate turns"]
    A --> P["Typed program or direct projection"]
    D --> P
    P --> W["Workflow runtime · bind steps"]
    W --> H["Host component provider · one step"]
    W --> G["Graph session"]
    G --> E["Execution provider · graph or region"]
    R["Shared identities, validation and diagnostics"] -.-> D
    R -.-> W
    R -.-> E
```

For image generation, ordinary graphs can implement the scheduler,
guidance and solver. A package can substitute a newly authored solver
graph with existing operators. A JPEG codec may need a host provider.
A driver may coordinate repeated user edits. None of those choices
requires a new graph backend or a global model-family switch.

## Resolve once per environment

```mermaid
flowchart TD
    M["Package or programmatic definitions"] --> V["Check structure and references"]
    V --> Q["Resolve reachable requirements against a provider snapshot"]
    Q -->|no match| N["Unavailable · field, boundary, contract and reason"]
    Q -->|match| S["Resolved descriptor and candidate bindings"]
    S --> I["Inspect in SDK, server or Playground"]
    S --> P["Prepare selected entry and check current limits"]
    P -->|denied| B["Admission failure · reason and retry conditions"]
    P -->|ready| C["Bound call table and guards"]
    C --> G{"Guards valid for this turn?"}
    G -->|yes| T["Invoke by index and track completion"]
    G -->|no| P
```

The metadata validator can run offline. It can establish well-formedness
without promising a runnable device. Both managed and direct execution
consume the same checked requirements. A provider snapshot covers relevant
registrations, allowed execution boundaries, device capabilities and policy.
Resolve both arms of a reachable branch. Keep other optional entries
independently discoverable. Record why each excluded candidate failed.

For example, a host may have a tokenizer usable in a request driver only.
A tensor step asking for that tokenizer is unavailable at resolution.
A working graph-only classifier in the same package remains usable unless
a package-wide requirement failed. Installing a step provider changes
the environment and allows re-resolution. Revoking permission invalidates
the old binding even if a compiled graph remains cached.

## Running pure tensor steps in Rust

Register an exact contract on `EngineConfig::workflow_steps` before
`ApplicationModel::open_tensors` or `ApplicationModel::from_product`.
The registry starts empty. A `StepProvider` checks the component parameters
and returns a `StepCandidate` with its signature and preparation function.
For a required step, pass `registry.resolve(&checked)` as the environment
to `ModelAssembly::finish_program_in`. The same snapshot can prepare the
result with `StepBindings::prepare`.

Preparation supplies a host allocator. Each `PreparedStep` receives named
tensor views and a cancellation callback. Return `StepCompletion::Ready`
or an owned `StepCompletion::Pending` event. Both deliver tensors in lexical
output order. The interpreter validates the result type and initialized
extent and charges its logical bytes. Cloned registries share revocation
guards. Registering a replacement leaves old calls invalid. The
[mixed graph and step test](../../crates/nxrt-engine/src/pipeline/workflow/program/tests/host.rs)
covers in-memory use, reopening and revocation.

A step can accept device-resident arguments by overriding `accepts_input`
for compatible ports and devices. The ordinary graph adapter requires
Host-accessible arguments. Supply an explicit transfer for other inputs.
State ports, effects and graph initializer defaults remain unavailable
on the pure step boundary.

The interpreter holds inputs until `StepEvent::wait` drains the operation.
The event owns pending outputs and scratch. Cancellation and registration
loss prevent publication even when an operation completes successfully.
The current interpreter waits at each step before submitting dependent
calls. The [software device tests](../../crates/nxrt-engine/src/pipeline/workflow/program/tests/completion.rs)
exercise that ordering, ownership and budget enforcement with a threaded
queue. They provide no GPU performance or hardware conformance evidence.

## Provider API sketch

These names illustrate ownership. Keep the public contract independent of
Rust trait layout or a particular plugin ABI.

```rust
trait ComponentProvider {
    fn resolve(&self, need: &Requirement, env: &Snapshot)
        -> Result<Candidate, Unavailable>;
    fn prepare(&self, candidate: &Candidate, ctx: &PrepareContext)
        -> Result<BoundCall, AdmissionError>;
}

trait PreparedComponent {
    fn invoke(&self, turn: &mut InvocationContext, args: PortViews<'_>)
        -> Result<Completion, InvokeError>;
}
```

A candidate identifies its provider and guards. The resolver checks the
full contract before ranking compatible candidates. Preparation may compile
a graph, open an asset or acquire a device lease. Bind ports and steps to
indices. Immutable implementations may be shared. Put mutable scratch,
stream dependencies, row mappings and versioned state in the invocation.
A serial-only implementation must be leased exclusively or instantiated
per concurrent invocation.

A completion can be immediate or carry an event and owned resource leases.
Borrowed argument descriptors cannot outlive the call. Asynchronous work
retains backing storage and records dependencies for dependent consumers.
The transaction waits for the required completions before publishing.
Canceling the caller never frees storage still in flight. Pass device views
directly when compatible. Materialize or transfer only at an explicit,
admitted boundary. A synchronous CPU component needs no asynchronous queue.

## Fast paths and failures

Preparation can choose a specialized region using the same legality test
as [function substitution](../../specs/inference/FUNCTIONS.md). Cache keys
include semantic inputs and the relevant provider generation. Recheck
dynamic guards before submission. A new shape may select a different
prepared call. Resource pressure may delay admission. Neither case changes
the published meaning of an entry.

Inside a decode loop there should be no registry search, document parsing
or repeated string dispatch. Test this by counting provider lookups across
one warm run and many additional iterations. Also force a stale provider
generation, cancellation during DMA and an effectful error after launch.
Rebinding before execution is safe. An effect already submitted must be
accounted for under its delivery contract before any retry.

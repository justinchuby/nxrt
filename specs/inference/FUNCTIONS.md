# Workflow Functions

**Target contract · v3** · [Core](../INFERENCE_METADATA.md) · [Worked declaration](examples/generate.yaml)

A Workflow Function gives a process a name, a typed signature and an
executable definition. The body defines its observable behavior. A reader
can execute an unfamiliar function by expanding it. An optimizer can
preserve the call as a region and select a proven implementation.

## Definition and call

`functions` maps exact versioned identities to definitions. Each definition
has `inputs`, `outputs`, optional `returns` and `components` maps and a
nonempty `body` in the core language. All referenced definitions travel in
the package, once per identity. Conflicting definitions are invalid.
Resolution is local and static. Loading a package never fetches code.

The call in the [generation example](examples/generate.yaml) binds a model
and a selector to the same reusable loop.

```yaml
- call:
    function: pkg.nxrt.generate.autoregressive@1
    components:
      step: {component: decoder, slots: {cache: history}}
      select: greedy
    inputs: {seed: start, bound: limit}
    outputs: {stream: tokens}
```

- `inputs` maps formal values to enclosing values or typed literals.
  `outputs` maps publication ports to enclosing output ports with identical
  types, optionality, publication families and revision protocol identities. Forward operations in order. A call does
  not buffer a stream into a tensor. Use an empty map for no publications.
- `returns` exports ordinary values for further computation. Each definition
  entry specifies a source visible on every successful exit and its type.
  The call binds each return to a fresh name in the enclosing scope.
  For example, a denoising loop can declare
  `returns: {latent: {source: current, type: {dtype: float32, shape: [1, 4]}}}`.
  A caller uses `returns: {latent: final_latent}` and passes `final_latent`
  to the image decoder. Zero iterations return the initial carry. Only
  the decoded image needs to reach the application.
- A component formal declares its ordinary typed input and output ports.
  Its optional `slots` declare qualified types and a Boolean `successor`
  obligation. A call maps every formal slot to an actual slot on the bound
  component. The short string form denotes a component without slots.
  Validate the actual graph's ports and lineage. Reject extra slots.
  Two formals may intentionally access the same logical slot through
  separate invocations in program order. A substitution must preserve
  that dependency. Never bind two slots of one invocation to the same
  live writable resource.
- A formal may require a versioned host `contract` for effectful behavior.
  Absent such a requirement, only declared slot access and pure computation
  are permitted. The binding cannot introduce undeclared effects or aliases.
- Nested calls may forward enclosing formal components and slots. All
  references must resolve statically. A body sees only its parameters,
  local values and package function definitions. No recursion or dynamic
  lookup. A function is never a new session, lease or transaction.
- Check types after substitution. Instantiate shape symbols once per
  function call across its entire signature. Validate bounds on nesting,
  expanded steps, memory and loop counts before consuming those resources.
  A DAG can have exponential expansion. Count with checked arithmetic
  before allocating an expanded representation.

Authoring templates may construct these declarations. Templates confer no
execution authority. The reader needs no template language.

## One execution, three plans

```text
                      resolve call and bindings
                                 |
                      validate reference body
                                 |
                     match legal implementations
                    /            |              \
             whole region    partial regions    expand all
                   |             |                 |
             specialized     optimized step     five primitive
               executor      + generic loop      interpreter
                    \            |              /
                     same state and publications
```

Expansion substitutes actual components, inputs, slots and output targets.
Freshen every local definition, symbol and loop carry at each call site.
Alias each returned source to its caller name at region exit without an
`emit`, a copy requirement or an extra commit.
Retain branch scope, zero-trip setup, ordering, effects and the enclosing
turn. An implementation can share immutable plans without sharing local
values across calls.

A name and version locate candidates. Before substitution, establish
that the actual definition and its transitive callees match the expected
body or a proven equivalent region. A sufficient conservative test compares
the checked syntax trees under local renaming with all externally visible
names, types, constants, bindings and effects preserved. A definition hash
can index a cache. It cannot authorize an unchecked substitution.

Then check the actual components, slot aliasing and update behavior,
publication order, numerical contract, stopping conditions, RNG consumption,
cancellation and resource guards. A generic implementation of the loop may
invoke an unfamiliar selector unchanged. A fused selector needs separate
evidence. Exact observable behavior is the default. Any relaxation needs
an explicit supported contract and caller authorization.

If a guard fails before work starts, try a smaller region or the reference
body. Once effects have begun, resume only at a proven equivalent boundary
or abort the turn. Never replay a published operation to try another plan.
A body that requires an unavailable host capability remains unavailable.

## Conformance

In the example, each step consumes the **current** token, advances history,
then selects and emits the next token. The selector returns whether another
step is permitted. The final selected token has been emitted but has not
yet been fed to the decoder. The caller supplies it when continuing.
The default publication mode buffers events until commit.

Use a deterministic test decoder that records its input tokens and a
selector returning `(8, true)` followed by `(9, false)`. Start at 7 with
empty history. Compare reference and automatic execution, including the committed state observed by a later reader.

| Limit or perturbation | Required observation |
| --- | --- |
| 0 | No decoder call, no events, unchanged history |
| 1 | Events `[8]`, history `[7]` |
| 3 | Events `[8, 9]`, history `[7, 8]` |
| Abort after the second candidate write | No committed events, original history |
| Same identity, body with an extra emit | Preserve the extra event or decline substitution |
| Unrecognized name with the same body | Execute using expansion when dependencies are available |
| Two calls with the same local names | Independent locals, shared state only through explicit bindings |
| Missing body, cyclic reference or hidden effect | Reject before execution |

A decoder is one instance. The same call mechanism can bind a solver and
denoiser or call a [forecast function](examples/forecast.yaml). No function identifier is
mandatory for a core reader to optimize.

The [native program runtime](../../crates/nxrt-engine/src/pipeline/workflow/program/mod.rs)
interprets one expanded instruction stream for all bodies. Every loop uses
frame-local scratch for simultaneous carry assignment. Index tensors can be
rewritten only when both the register and allocation are exclusive. A
retained event or carry pins its original value. Logical byte charges apply
on every write even when storage is reused. `Strategy::Reference` disables
optional provider operations. `Automatic` enables them.

### Producer and execution coverage

The function table is local to the package. There is no global function
registry. These identities describe reusable bodies that ship with their
callers. They do not select native code.

| Producer | Function | Loop body |
|---|---|---|
| [Pixel DDIM](../../crates/onnx-diffusers-importer/src/workflow/pixel.rs) | `pkg.nxrt.denoise.ddim@1` | One invariant carry. |
| [Dance Diffusion](../../crates/onnx-diffusers-importer/src/workflow/audio.rs) | `pkg.nxrt.denoise.ipndm@1` | Four simultaneous carries retain shared scratch across iterations. |
| Forecast example | `org.example.rollout@1` | One invocation and one event. |
| Generation example | `pkg.nxrt.generate.autoregressive@1` | Two invocations and one event. |
| [Linear speculative example](examples/speculative.yaml) | `pkg.nxrt.generate.speculative.linear@1` | Three invocations and one event. |

Each denoising producer defines its loop once. The `seeded` and `supplied`
programs bind the same components and pass their initial tensor, schedule
rows, evaluation count and loop condition. They keep noise creation, shape
admission and final output conversion outside the function. The private
return creates no extra publication. The [shared authoring helper](../../crates/onnx-diffusers-importer/src/workflow/sampling.rs)
derives formal tensor ports from the final graphs, isolating each graph's
dimension symbols before resolving the actual dataflow.

The forecast and generation examples are conformance fixtures. A decoder's
`generate` interface can drive a `step` program without a function call.
An interface name alone tells the runtime nothing about the loop body.

### Device execution

For registered steps, call `ProgramRuntime::prepare_device(entry)` to offer a checked tensor program
to a trusted compiler. This is a grant to inspect the entire program and its
inputs. Every reachable prepared step must offer a `DeviceOperation` owned
by the same compiler instance. Operation numbers are private to that owner.
Compiler identity is stronger than a device ordinal. A package cannot grant
itself access by naming a function or step.

The compiler receives the expanded `TypedPlan`, including register types,
both arms of every branch, loop setup, trip bounds and parallel assignment.
It can keep intermediate tensors, predicates, counters and loop variables
on device. It must decline unsupported bodies before issuing work. A prepared
executable must also accept the actual register layouts and leases. The
generic interpreter handles declines. After submission, errors and cancellation
discard the candidate without replay. The provider drains all work and
reports logical calls, bytes and instructions. The frame checks the report,
output residency, types and shapes, cancellation and registration liveness
before publication. Cache storage retains executables and empty register
capacity across requests. It releases candidate tensors on failure.

For tensor graph components, Host placement can also offer a single exclusive
accelerator plugin for the entry. During preparation, the Engine composes the
selected graphs in register order and calls `DeviceCompiler::compile`. It uses
the same placement specification, session resources and immutable weights.
No package annotation selects this optimization. For graph entries,
`prepare_device` reports whether preparation produced a resident executable.

The graph compiler requires at least two calls, fixed tensor shapes, a
supported set of deterministic operators, literal branch and loop decisions,
and required materialized outputs published at commit. It expands loops at
preparation time, shares initializer references, and wires all next values
before updating the carry. Expansion stops at 1,024 instructions, 1,024 graph
nodes or 8,192 values. A partial claim or incompatible external weight store
keeps component dispatch. The accepted session has one plugin partition.
The plugin can schedule multiple kernels or command buffers internally.
Only entry inputs and final outputs cross the Host ABI. A materializing
provider declares the boundary with `DeviceExecutable::output_device`.
Budget accounting still charges every logical component output and loop tick.

Use `Strategy::Reference` for the component baseline on the same placement.
To compare warmed execution on Drift Metal, run the ignored engine test
`drift_v3_whole_program` with `NXRT_DRIFT_PLUGIN_PATH` pointing at the
Drift plugin and `NXRT_ML_DRIFT_BACKEND_LIBRARY` at its Metal backend.
Set `NXRT_DRIFT_METAL_TIMING=1` in a separate run for submission counts.

Data-dependent graph loops, opaque state, native token commits and event
or revision streams keep their existing execution boundaries. This includes
the stateful GGUF decoder. The software conformance queue checks opaque device
leases and compares submission counts. Its optional Metal probe transfers
the seed and final result at the harness boundary and runs a branch and
bounded loop in one compute dispatch. It measures correctness only.

```sh
xcrun swiftc -O scripts/v3_control_probe.swift -o /tmp/nxrt-control
bazelisk build -c opt //:_nxrt-engine-test
NXRT_METAL_CONTROL_PROBE=/tmp/nxrt-control bazel-bin/_nxrt-engine-test --ignored metal_resident_control
```

### Further specialization

1. For straight-line invocations, prebind register and component references
   once in a prepared plan. Keep shape checks, effect order and cancellation
   polls at the original instruction boundaries.
2. For guided sampling, specialize only the selected branch. Keep the
   original predictor, scheduler and RNG unless separately proven equivalent.
3. For a device-resident loop, require compatible placement, buffer lifetimes,
   synchronization, cancellation and publication guarantees across all
   components. Fall back before the first effect if any proof is missing.
   Never replay a partially executed region to try a different plan.

Compare each candidate against reference execution.
Measure preparation time and steady-state execution separately. Carry
reuse does not imply graph fusion or device capture.

Run `cargo test -p onnx-diffusers-importer --lib measure_denoise_functions -- --ignored --nocapture`
for the small native CPU fixtures. Each entry uses three denoising steps.
The probe rotates strategy order, warms up for three rounds and reports
the median of 21 runs per strategy. It excludes preparation, input creation
and result inspection. It checks output equality outside the timed region.

Run the generation CPU fixture with
`cargo test -p nxrt-engine --lib measure_steady_state_turns -- --ignored --nocapture`.
The probe reports end-to-end turn latency after warmup, including input
construction and output inspection. It excludes checkpoint restoration.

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
    function: org.example.generate@1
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
empty history. Compare expanded, partially optimized and fully specialized
execution, including the committed state observed by a later reader.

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
offers three dispatch strategies. `Reference` interprets the expanded block,
`Reuse` retains simultaneous carry scratch across trips and `Specialize`
also dispatches a matching pair of calls followed by one event directly.
It checks the entire loop body and keeps the actual calls and the same
cancellation boundaries. An extra event selects the general path.

Run the CPU fixture with
`cargo test -p nxrt-engine --lib measure_steady_state_turns -- --ignored --nocapture`.
The probe reports end-to-end turn latency after warmup, including input
construction and output inspection. It excludes checkpoint restoration.

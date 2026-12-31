# Inference metadata specification

**Target contract · v3** · [Architecture](../docs/architecture/INFERENCE_METADATA.md) · [Workflow Functions](inference/FUNCTIONS.md) · [Application Interface Contract](inference/INTERFACES.md)

This is a breaking design for the next reader. The shipped parser,
[generated schema](../schema/README.md) and authoring tools implement
[v2](INFERENCE_METADATA_V2.md). They must reject v3 until implemented.
The YAML examples are metadata fixtures. Supply matching graph test
doubles for execution. No weights or graph binaries are bundled.

A package describes a computation a compatible host can execute offline.
The test of portability is whether a new composition of supported operations
runs on a host that has never seen its model family. Bare graphs and callers
that drive execution directly require no metadata.

## Document

A UTF-8 JSON or YAML document represents one tree of string-keyed maps,
lists and scalar values. Reject duplicate keys, unknown core fields, invalid
references, ambiguous types and unsupported revisions. Names are exact,
case-sensitive and local to their map. No order is implied by map order.

| Field | Contract |
| --- | --- |
| `schema_version` | Required literal `v3`. Graph imports and individual capability versions evolve independently. |
| `programs` | Required nonempty map of peer entry points. Each declares `inputs`, `outputs` and `body`. |
| `default` | Optional program name. Without it the caller selects an entry explicitly. |
| `components` | Shared graph artifacts or host operations. |
| `functions` | Package-local, parameterized [Workflow Functions](inference/FUNCTIONS.md) with executable bodies. |
| `state` | Logical slots and their initial values. |
| `groups` | Optional management relationships among slots. |
| `interfaces` | Optional [application projections](inference/INTERFACES.md) over programs. |
| `extensions` | Versioned declarations for independent semantics. |

Except where required, maps default to empty. An entry may use a subset of
the shared definitions. Validate the document and references before use.
Resolve execution requirements over the selected entry's reachable calls,
including possible branches and required extensions. Report other entries
independently. An unavailable dependency must never silently skip a step.

[Model catalogue and coverage audit](../examples/inference_metadata/v3/README.md) ·
[One-pass classifier](inference/examples/classify.yaml) ·
[Generation with a reusable loop](inference/examples/generate.yaml) ·
[Forecast with intermediate events and a final return](inference/examples/forecast.yaml)

## Values and components

A tensor type is `{dtype, shape}`. Use lowercase ONNX element enum names
with three spellings fixed here. FLOAT is `float32`, DOUBLE is `float64`
and UNDEFINED is invalid.
A shape is a list of nonnegative integer extents or symbolic names. Its
length gives rank. An empty list denotes a scalar. Repeated symbols in a
signature must unify. Instantiate fresh symbols at each call. Validate
dynamic constraints on actual values before use. Program input defaults,
when supplied as `default`, fill the declared shape with a scalar of
the same element type. A program may also declare immutable `constants`
by name with `{dtype, shape, fill}`. Constants are private to the program.
Resolve all extents from fixed sizes and supplied inputs before filling,
check allocation limits and reject unbound extents. This includes empty
initial outputs such as `{dtype: float32, shape: [1, 2, 0], fill: 0}`.

An input may instead declare `present_as` with a fresh Boolean scalar
name. The host derives it from actual supply. The value is available
only in the true arm of a branch guarded by that name. Callers cannot
supply the flag. A missing value has no tensor shape or storage. See
[pixel flow](../examples/inference_metadata/v3/21-shared-prefix-pixel-flow.yaml).

No implicit cast, reshape,
broadcast or tokenizer is implied by a name.

Program outputs declare the final materialized type or individual
event payload type plus an optional
`family`. Component and function ports bind by name. Missing required
ports, duplicate bindings, incompatible shapes and accidental aliasing
are errors. A tensor may have many readers. Each ordinary result name
has one definition in its scope.

A component has exactly one implementation source.

- **`graph`** names a package-relative ONNX artifact. Bind its interface
  from the graph. In-memory construction may supply the same graph directly.
  The graph owns operator imports, computation, types and weight references.
- **`host`** names a versioned capability such as `org.example.codec.decode@1`.
  Its registered contract defines ports, typed parameters, effects, retry
  rules and state access. Resolve it only from trusted host providers. A
  declaration never grants code-loading, network or filesystem permission.

An optional `slots` map connects logical state to actual graph or host
ports. An optional `parameters` map supplies contract-validated host
arguments. Graphs receive algorithm parameters through constants or typed
inputs. A reusable process composed of steps belongs in a function.

## Execution

[Execution](inference/EXECUTION.md) defines five primitives, typed bindings
and control flow. [Workflow Functions](inference/FUNCTIONS.md) expand into
those primitives. A function can return ordinary values and forward
publications within the same turn.

## State and transactions

[State and transactions](inference/STATE.md) defines slot bindings,
successor visibility, recovery and the atomic boundary of a program call.

## Publication and batching

[Publication and batching](inference/PUBLICATION.md) defines the results
observable by a caller and the independence required to combine calls.

## Extensions and conformance

Versioned references use `namespace.name@revision` with an owned namespace
and exact revision. No implicit upgrade. An extension entry is keyed by
that identity and holds `requirement` (`required` by default or `optional`)
and typed `parameters`. Top-level required extensions apply to every entry.
Unknown required semantics fail closed. An optional
extension may be omitted only if execution remains completely defined
without it. Ignoring an interface never changes its underlying program.
A package cannot make a required effect optional by relabeling it.

A reader must distinguish structural validity, resolved capabilities and
admission under current resources. Report the entry, failing reference,
required contract and reason. A missing optimization alone is never a
reason to reject a runnable reference implementation.

A cached plan must match the resolved definition, bindings, graph and
asset identities, semantic parameters, provider assumptions and numerical
permissions. Revalidate guards at use. A name or signature alone is
insufficient. Reuse must preserve observable values, state, effects,
publication order and errors. Device topology, scheduling policy, cache
budgets and speculative resource preparation remain deployment decisions.

A conforming reader must pass the [function cases](inference/FUNCTIONS.md#conformance)
and [interface cases](inference/INTERFACES.md#conformance), plus the following.

- Reject a dangling slot, ambiguous writer, ill-typed carry and unsupported
  required effect before externally visible work.
- Change the backing of a logical slot without changing the package.
  Compare results and committed successors with independent execution.
- Exercise zero iterations, cancellation after a candidate write, conflicting
  commits and an unavailable member of a coordinated restore. No partial
  result may commit. Provisional delivery must reconcile to the baseline on abort.

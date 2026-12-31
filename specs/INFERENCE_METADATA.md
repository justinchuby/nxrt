# Inference metadata specification

**Target contract · v3** · [Architecture](../docs/architecture/INFERENCE_METADATA.md) · [Workflow Functions](inference/FUNCTIONS.md) · [Application Interface Contract](inference/INTERFACES.md)

This is a breaking design for the next reader. The shipped parser,
[generated schema](../schema/README.md) and authoring tools implement
[v2](INFERENCE_METADATA_V2.md). They must reject v3 until implemented.
The examples here are conformance inputs for that future reader.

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

[One-pass classifier](inference/examples/classify.yaml) ·
[Generation with a reusable loop](inference/examples/generate.yaml)

## Values and components

A tensor type is `{dtype, shape}`. Use ONNX element names in lowercase.
A shape is a list of nonnegative integer extents or symbolic names. Its
length gives rank. An empty list denotes a scalar. Repeated symbols in a
signature must unify. Instantiate fresh symbols at each call. Validate
dynamic constraints on actual values before use. Program input defaults,
when supplied as `default`, are typed literals. No implicit cast, reshape,
broadcast or tokenizer is implied by a name.

Program outputs declare the tensor type of one publication plus an optional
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

A body is an ordered list of steps. The single key of each step names its
operation. An empty required body is invalid. References are local value
names or typed scalar literals where the expected type is unambiguous.
Nested scopes can read enclosing values. Bindings cannot shadow a visible
name. Independent work can overlap if all observable ordering is preserved.

| Primitive | Meaning |
| --- | --- |
| `sequence` | Execute the enclosed list in order in the current scope. |
| `invoke` | Bind `component`, map input ports to values with `inputs` and output ports to fresh names with `outputs`. Bound state ports are implicit in that call. |
| `branch` | Evaluate scalar Boolean `when` once. Run only `then` or `else`. Each exported `results` entry names a pair of same-type sources in arm order. Unselected writes and effects do not occur. |
| `loop` | Run optional `setup` once, then run `body` while scalar Boolean `while` is true and the completed count is below `limit`. |
| `emit` | Publish `value` to a declared `output` under its publication contract. |

A loop evaluates the nonnegative scalar integer limit once after setup.
Its `carry` map declares local names with `initial` and `next` references.
The predicate sees the current carry. Each completed iteration selects
all next values simultaneously. The final carry names are visible after
the loop. Zero iterations retain initial values. Validate the carry types
and bounds across every iteration. Loop-local temporaries never escape.

`call` is an eliminable reference to a function body. The five primitives
above suffice to execute a fully expanded program. No native executor for
the function is required. See [expansion and substitution](inference/FUNCTIONS.md).

## State and transactions

A slot entry contains a qualified opaque `type` and `initial`. A `required`
value comes from the caller. `empty` or `zero` requires a constructor
supported by the type and bound graphs. A host may construct a fresh bundle
for a call or accept a caller-owned bundle for reuse across programs.
Live handles and device resources never appear in the document.

A component binds a slot by its logical name to `{input, successor?}`.
The input consumes the current value. Omitting the successor requires a
proven read-only use. A successor port must produce a compatible descendant
of that input. On success later steps see the candidate. Reject conflicting
writers without an ordering edge and duplicate ordinary bindings of slot
ports. An untaken branch preserves the incoming version.

The graph defines the transition. Storage, packing and physical placement
belong to the provider. Ordinary tensors crossing a graph boundary keep
their actual tensor ABI. Use ordinary dataflow and loop carries for these
values. An importer may wrap a proven transition in a typed graph. It must
preserve observable semantics or decline conversion. Never infer roles from
a filename, port spelling or matching dimensions.

A group names a nonempty `members` list of slots. A slot belongs to at most
one group. Ungrouped slots are managed independently. Optional `fork`
defaults to false. Optional `recover_with` lists groups that must restore
together by transitive closure. Cycles couple all members. Permission
does not guarantee availability. Fork, restore or checkpoint must check
all participating live resources and effects before changing any of them.
A child starts at one consistent cut. Later writes must be isolated.

One program invocation is one turn. Record its input versions, affected
effect domains and output baselines. Serialize conflicting access or
validate generations at commit. Atomically publish the final selected
successors and outputs once. On abort discard all candidates and preserve
the committed baseline. Calls share the enclosing transaction. A group
or nested function introduces no implicit commit. Retain in-flight storage
until actual completion or isolation, including after cancellation.

Resolve effects from trusted contracts and order them per domain. Reject
a retry, speculative path or transactional call that cannot preserve
those effects. Irreversible external actions require an explicit supported
delivery contract outside the atomic turn. They cannot be undone by
restoring a tensor. See the [bounded transaction model](tla/StateTransaction.tla).

## Publication and batching

`family` defaults to `materialized`. An emit defaults to `mode: replace`.
`append` concatenates along an explicitly selected `axis` with compatible
remaining dimensions. `events` accepts ordered `event` occurrences.
`revisions` requires a versioned protocol for replace, append, retract
and finalize. Only retract and finalize omit a value. Each materialized
output needs a defined result on every successful path. An empty event
sequence is valid.

Program `publication` defaults to `commit_only`. `provisional_revisions`
requires revision outputs throughout and a consumer that can reconcile
transaction ID, stream, sequence, lineage and a single terminal commit or
abort to baseline. Finalizing a stream does not commit the turn. Transport
framing, buffering and backpressure are host concerns.

An independent invocation is the reference. A runtime may batch or compact
work only with evidence of row independence, ownership, valid extents,
state correspondence and effect order. Restore each caller's output order.
Padding cannot become visible data. A dynamic dimension alone authorizes
no grouping. If the proof is unavailable, preserve independent execution.
Runtime-issued selectors cannot be supplied as application parameters.

## Extensions and conformance

Versioned references use `namespace.name@revision` with an owned namespace
and exact revision. No implicit upgrade. An extension entry is keyed by
that identity and holds `requirement` (`required` by default or `optional`)
and typed `parameters`. Unknown required semantics fail closed. An optional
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
  result may escape.

# Application Interface Contract

**Target contract · v3** · [Core](../INFERENCE_METADATA.md) · [SDK design](../../docs/architecture/SDK_DESIGN.md)

An application interface tells a caller how to use one or more programs.
The same program may support multiple public views. An interface never
changes program control flow, state ownership or publication.

See the [optional contract index](../contracts/README.md) for examples of
typed driver parameters and the [resolution rules](COMPONENTS.md) for
admitting the underlying steps. A driver cannot grant a step capability.

## Three ways to use a package

1. Select any `programs` entry and pass typed values directly.
2. Use a named declarative interface to rename ports. The core can resolve
   this projection without a task driver.
3. Select an exact, versioned application contract when an interaction
   requires additional interpretation, conversion or coordination. A
   trusted driver supplies that behavior.

In the [classifier](examples/classify.yaml), `classify(sample)` binds
`sample` to `predict.features` and returns `predict.scores` as `confidence`.
No classification plugin is needed. The mapping does not normalize scores.

In the [generation package](examples/generate.yaml), `generate_ids` exposes
the typed token program unchanged. `complete` additionally needs a driver
that understands the tokenizer asset and the contract's text boundary.
A host lacking that driver still exposes `generate_ids` and `generate`.

## Declaration

`interfaces` maps public local names to the following records. The name
selects a declaration. It carries no implicit task semantics.

| Field | Rule |
| --- | --- |
| `program` | Exact program name for a single entry. |
| `programs` | Instead of `program`, a driver contract may bind named roles to multiple program names. Validate all required roles together. |
| `inputs`, `outputs` | Public name to program port. Omission selects identity mappings. For multiple roles qualify targets as `role.port`. |
| `contract` | Optional exact versioned identity. Omission permits only a direct projection of one program. |
| `parameters` | Typed data validated by that contract. Forbidden without a contract. |
| `requirement` | `optional` by default. An unsupported `required` interface blocks package admission. |

Direct mappings are total, one-to-one and direction preserving. They inherit
types, defaults, authority, ordering and delivery from the program. An
implementation must never expose internal slots or runtime-only inputs,
promote an intermediate value into a published result or guess missing
bindings. In an explicit multi-role mapping split `role.port` at the
first dot. Roles cannot contain dots. The remaining port name is literal,
including any further dots. Single-role ports are always literal. A driver may supply defaults, combine ports or transform
values only as authorized by its contract.

A required interface gates all entries, including direct invocation.
A missing driver, required asset or unavailable role blocks admission.
Transient resource pressure is checked when preparing the selected work.
An optional interface cannot weaken a package-wide requirement.

A contract defines role signatures, semantic units, parameter schema,
required assets, driver effects, delivery, cancellation and error behavior.
Validate these before admitting the interface. A known malformed contract
is an error even when optional. An unknown optional contract is unavailable.
Do not interpret its parameters or use it as an authorization source.

For example, a speech contract can map audio to a program that returns
scores and valid frame counts. The contract supplies the vocabulary and
decoding rules. Derive a valid extent from an unambiguous declared source.
Reject conflicting sources. A program producing finished text already
has a different signature. Applying a second decoder would change its
meaning. A finite clip entry makes no promise of interactive transcription.

## Resolution and discovery

```text
programs + interface declarations       trusted application drivers
                    \                         /
                     resolve types and capabilities
                                  |
                       immutable descriptors
                                  |
                prepare selected calls and check resources
                                  |
                     admitted invocation or reason
```

Discovery must report the public name, underlying program references,
contract identity when present, resolved I/O, delivery and availability.
Distinguish missing capabilities from a match that still needs preparation.
An unsupported projection may report unavailable without resolved I/O.
Include the failing field and reason. Preparation rechecks assets, provider
support, current budgets and caller authorization. No driver is loaded from
an untrusted path in the package.

A driver coordinates requests through the ordinary program and transaction
API. A host component implements a step. An execution provider implements
graph computation. These roles share diagnostics and contract checks. They
do not acquire each other's privileges. A driver calling several programs
must declare their sequencing and commit boundaries. An application label
alone cannot make multiple committed turns atomic.

## Streaming across turns

A finite program can be one step in a long-running stream. A driver
contract defines the clock, valid input extent, initialization, feedback
mapping, end-of-input drain, cancellation and publication boundary. The
host owns queue limits, deadlines and backpressure. Keep per-stream
history isolated even when sharing a prepared plan.

The [transducer](../../examples/inference_metadata/v3/mobile/starlingEncoder-transducer.yaml)
binds encode, predict and join. A driver can stage tensor feedback from
several committed calls privately, then expose one complete window. On
failure discard that private work. This does not roll back committed
opaque writes or effects. If those must be atomic, put them in one
program turn or require a supported isolation contract.

## Conformance

- Load a new direct projection with all task drivers disabled. Compare its
  outputs, failures and state with a direct program invocation.
- Remove an optional driver. Keep the independent program callable and
  return a reason for the excluded interface. Repeat with a required driver
  and reject admission.
- Reject duplicate targets, wrong port directions, incompatible units,
  unsupported delivery and an attempt to bind a privileged input.
- Change a semantic parameter or asset without changing the interface
  name. Invalidate dependent plans and result caches.
- Bind two program roles and withhold a required role. Detect the mismatch
  before starting either program.

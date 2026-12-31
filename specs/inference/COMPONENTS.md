# Components

**Target contract · v3** · [Core](../INFERENCE_METADATA.md) · [Resolution design](../../docs/architecture/COMPONENT_RESOLUTION.md)

A component has exactly one source.

| Field | Requirement |
| --- | --- |
| `graph` | Package-relative ONNX artifact. A programmatic builder can supply an in-memory graph or a checked prepared graph with the same signature and source identity. A file reader cannot resolve an in-memory handle. |
| `host` | Exact versioned capability with a trusted implementation registered for workflow steps. No implicit passthrough or library loading. |
| `parameters` | Host only. The contract validates fields, types, units, ranges and referenced assets. Graph parameters belong in constants, initializers or ordinary inputs. |
| `slots` | Optional map from logical slot to input and optional successor ports under [state rules](STATE.md). |

Graph imports and the graph signature own operator versions, tensor ports
and weight references. Host contracts own the corresponding signature,
state access, effects and retry behavior. Bind dataflow directly to reuse
a value. An unnamed identity provider has no wire representation.

## Resolution invariants

1. Validate declarations and resolve references before executing a program.
   Check exact identity, boundary, ordinary and state ports, shape relations,
   parameters, effects, numerical permissions and environmental constraints.
   Preserve unresolved dynamic facts as guards.
2. Distinguish a valid declaration, an available implementation and an
   admitted invocation. Share resolution results across discovery and
   execution for the same snapshot. Report the failing field, entry,
   requested boundary, identity and reason. An API-only adapter cannot
   satisfy a step, even if its name matches.
3. Bind a checked implementation before executing the step. Equivalence
   grants permission to consider a substitute. It cannot discharge any
   signature, effect or authorization check. Unknown required behavior
   fails closed. A missing optimization may fall back to the checked body.
4. Retain state candidates and storage until completion or safe isolation.
   Honor [publication and batching](PUBLICATION.md). A failed submit must
   distinguish work that never started from work with possible effects.
   Never replay the latter solely because another provider is available.

**Conformance.** Supply an application-only text assembler, a missing named
host, a mismatched successor and an implementation whose numerical behavior
exceeds permission. Each must fail resolution at the appropriate boundary.
A fresh registration must permit re-resolution without editing the model.

# Authoring and publishing inference metadata

**Target contract · v3** · [Core](../INFERENCE_METADATA.md) · [Architecture](../../docs/architecture/INFERENCE_METADATA.md)

For the same source, options and supplied assets, a directly imported model
and its exported and reopened counterpart must expose equivalent behavior
in the same environment. A graph signature can establish that a tensor is
an integer vector. It cannot tell the author which token ends generation.

## What the caller requests

| Product | Required evidence |
| --- | --- |
| Bare graph | Preserve the graph ABI, mutations, initializers and weight bindings. The caller owns orchestration. No inference document is required. |
| Declaration | A structurally valid v3 document. A workflow translator may reference graphs supplied later. Report outstanding graph and asset checks separately. |
| Checked assembly | Bind the declaration to the final graphs and assets. Validate the bindings below. Direct callers may supply in-memory components. |
| Self-contained distribution | Publish the checked assembly with portable references and all required model data. Reopen it without the source checkpoint or authoring tools. |

An automatic export policy must document when it emits a declaration.
An explicit request for a program or package must never degrade to a bare
graph. For example, if a required stop ID is unknown, ask for the missing
configuration or offer graph-only export. A deliberate external weight
binding requires a supplied owner and cannot claim offline completeness.

## Construction and validation

1. Obtain semantic facts from the source contract or explicit author input.
   Diagnose conflicts with the source location and affected binding. Do not
   infer task semantics from filenames, model family names or tensor shapes.
2. Compose peer programs over shared components. Helpers must emit the same
   public language available to hand-written documents, including executable
   [function bodies](FUNCTIONS.md) and exact [extension contracts](EXTENSIONS.md).
   No helper identity authorizes execution or specialization.
3. After the last authoring rewrite, bind every referenced component in all
   programs, functions and branches. Verify [ports](COMPONENTS.md), tensor
   types and dimension relationships, [state successors](STATE.md), effects,
   initializers, assets and [interfaces](INTERFACES.md). Retain dynamic guards.
   A changed graph or asset invalidates affected checks. Rebind explicitly
   or reject stale references, even on paths outside the default program.
4. Keep unresolved environmental requirements visible. A missing local EP
   or optional driver need not prevent publication. Check availability per
   reachable entry at resolution and resource admission at invocation.
   A dangling graph reference is a structural error on every host.

The [Mobius assembler](../../crates/nxrt-mobius/src/assembly/program.rs)
provides `direct_program` for an explicitly requested ordinary graph.
Use `Document::check` and `ModelAssembly::finish_program` after the last
rewrite. The resulting product retains the original weight owners and
the resolved document. It checks component membership, graph port types,
initializer payloads and opaque successor lineage without running an EP.
File publication still needs to establish external data and asset closure.

## One declaration per selected model

A manifest selects a representation and locates its declaration. It cannot
select an implicit default program. Within that selection, use one declaration
for all peer programs. Independent model variants may have different documents.

- For a loose ONNX file, bind a sidecar relative to its directory. Embedded
  JSON uses the ONNX property `nxrt.inference_metadata` and the containing
  file's directory as its base. Bind the actual destination filename.
- For a directory or archive, resolve references within the selected
  package boundary. Publish one authoritative document. Omit redundant
  component copies. When multiple declarations claim the same assembly,
  require equal typed documents after resolving references to the same
  members. Ignore map order and serialization formatting. Reject ambiguity
  or disagreement naming both sources and the conflicting field. Never
  merge fields or choose by discovery order.
- Bind graph artifacts by component identity, including those used only by
  sibling programs. Preserve host references as capability requirements.
  Check graph-relative external data and document-relative assets after
  relocation. Reject escaping, colliding or missing members and process-local
  handles. Preserve shared ownership without requiring duplicate payloads.
  A package cannot grant permission to load code.

Use [program I/O](../../crates/nxrt-model-io/src/package_writer/program.rs)
to publish a checked product. `write` projects graph names from their
component identities. `open` loads every graph and its weights from one
mapping scope. Pass the primary component explicitly. The reader includes
resources declared by known contracts on every entry. The default aggregate
resource budget uses `OnnxLoadLimits::text_bytes`. Use `open_with_assets`
to set a different budget or supply additional member names. Repeated names
share one payload and one budget charge. An unknown optional contract cannot
request files by placing path-like strings in its parameters.

`CheckedDocument::assets()` reports document-relative names and their first
declaring field. Current resource projections cover text generation, entailment,
speech alignment, token policy and adapter overlays. Assembly requires a
binding for each name. Contract implementations still validate decoded content
and model-specific constraints before using an asset.
For a directory exported with `WeightExport::ByName`, use
`program::Inspection::discover` and call `bind_weights` once per graph
component with its full list of `KeyedWeightFile` values before `prepare`
or `ApplicationModel::prepare_program`. Supply paths inside the selected
variant directory. Relative paths use the caller's working directory.
Two components can bind the same file with different initializer names.
Mappings share admission across the package. The caller supplies the
bindings separately from the portable declaration. Use ONNX external
data for archive members.
Use `ProgramRuntime::from_product` for both in-memory and reopened products.
Supply the peer program names needed together. Preparation takes the union
of their resolved components, including functions, possible branches and
required interface roles. It creates one session per reachable component
and uses one owner per reachable logical state slot. It checks the resulting
signatures before running a turn. Assembly still validates every declared
graph and binds its weight references, even for peers left unprepared.

## Conformance

Import a real source fixture, execute the checked assembly, publish, move
the result and reopen it in a fresh process without the original source.
Use the same inputs, initial state, randomness contract and capabilities.
Compare all entry signatures, default selection, interface availability,
preprocessing, token policy, ordered events, final outputs and a subsequent
state-dependent call. Compare numbers under the declared numerical contract.
Paths, allocation identities, private layouts and execution plans may differ.

Exercise a renamed ONNX file, equivalent JSON and YAML, conflicting copies,
a stale successor after a rewrite, a missing asset in a non-default program
and loss of an optional driver. Test bare export and explicit package
failure separately. Report structural, binding, offline load and execution
results independently. Parsing a hand-written fixture covers only the first.

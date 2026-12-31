# Building portable inference programs

Created `2026-12-31T11:22:35-08:00` · Last updated `2026-12-31T11:43:21-08:00`

**V3 API design** · [Workflow architecture](INFERENCE_METADATA.md) · [Authoring contract](../../specs/inference/AUTHORING.md)

A workflow author has a classifier's port list and wants to offer a
`predict` program. A checkpoint importer has the graph itself. Both need
to connect the same ports, choose a public result and avoid local name
collisions. Only the importer can prove that the graph actually has those
ports. That distinction determines where the builder lives.

## Two ways to supply the same component

```mermaid
flowchart TD
  A["Workflow translator or third party"] -->|declared ports| B
  I["Importer"] -->|final graph and owners| M["Mobius graph adapter"]
  M -->|port facts| B["nxrt-metadata program builder"]
  I -->|explicit task facts| R["Optional shared recipe"]
  R -->|ordinary builder calls| B
  B --> D["V3 Document"]
  Y["YAML or JSON"] --> D
  D --> C["Shared checker"]
  C --> V["CheckedDocument"]
  V -->|declaration only| T["Supply artifacts later"]
  V --> S["Mobius assembly"]
  M -->|actual graphs and owners| S
  S --> P["Checked model product"]
```

**Dependency direction.** Mobius depends on `nxrt-metadata`. A workflow
translator can depend on metadata alone. The builder constructs the existing
[program types](../../crates/nxrt-metadata/src/program/mod.rs) directly.
Keep graph IR, checkpoint readers, weight stores, sessions and EPs outside
that dependency boundary. A bare graph can skip this path entirely.

## Author a classifier

The [builder](../../crates/nxrt-metadata/src/program/builder.rs) produces the
[classifier fixture](../../specs/inference/examples/classify.yaml) up to private
names. The [executable test](../../crates/nxrt-metadata/tests/programs.rs)
also checks an incompatible final graph.

```rust,ignore
use nxrt_metadata::program::{builder::DocumentBuilder, *};

let mut doc = DocumentBuilder::new();
let score = doc.graph("score", "graphs/classifier.onnx")?;
doc.program("predict", |p| {
    let x = p.input("features", TensorType {
        dtype: Dtype::Float32,
        shape: vec![Dim::Fixed(1), Dim::Fixed(16)],
    })?;
    let result = p.invoke(&score, Names::from([("x".into(), x)]), ["y".into()])?;
    p.output("scores", Output {
        dtype: Dtype::Float32,
        shape: vec![Dim::Fixed(1), Dim::Fixed(4)],
        family: Family::Materialized,
        optional: false,
        protocol: None,
    })?;
    p.emit("scores", &result["y"], Mode::Replace, None)
})?;
doc.default_program("predict")?;
doc.project("classify", "predict",
    [("sample", "features")], [("confidence", "scores")])?;
let checked = doc.finish(Limits::default())?;
```

The caller chooses the public names and the graph port names. The builder
chooses the private name connecting `y` to `scores`. Removing the projection
leaves the typed program callable. Returning from the program closure closes its scope.
Finishing the document calls the same `Document::check` as parsed input.
It can succeed before the graph exists. An unresolved port is an outstanding
check, never evidence that the graph matches.

When the public ports follow the final graph ports, Mobius derives the
types from that graph and invokes the same builder.

```rust,ignore
let doc = nxrt_mobius::assembly::program::direct_program(
    "predict", "score", "graphs/classifier.onnx", component.graph(),
)?;
let product = ModelAssembly::new("score", component, weights)
    .finish_program(doc.check(Limits::default())?)?;
```

The [existing Mobius helpers](../../crates/nxrt-mobius/src/assembly/program.rs)
`direct_program` and `initializer_entry` are useful clients of these primitives.
Use the former for a plain invocation when public ports follow the graph.
The latter can expose an initial invocation omitting verified overridable
inputs alongside an explicit advance entry. PT2 supplies mutation pairs.
An opaque transition requires explicit slot bindings and a graph lineage
check. A tensor's name cannot establish either.

## What the API must protect

| Operation | Ownership and result |
| --- | --- |
| Register a component, slot, function or peer program | Use document-local handles and reject duplicate public identities. Selecting the primary graph never chooses the default program. |
| Input, constant, invoke | Return values scoped to the current program or function. Bind outputs by port, including unused ones. Reject foreign handles. Use known types where available and leave graph-dependent checks to resolution. |
| Sequence and branch | Sequence preserves visibility. Each arm has private locals. Only paired results leave the branch under fresh handles. |
| Loop | Expose setup values inside the loop. Bind initial values before introducing carries. Only final carries escape. A zero-trip result has its initial value. |
| Function call | Bind formals and include the body. Return local values separately from forwarded publications. A call stays in its caller's turn. |
| Emit and project | Declare observable outputs and map public names explicitly. Private values and privileged selectors cannot become interface bindings. |

For example, a refinement loop can carry a latent while keeping a denoiser
estimate private. Returning the estimate handle from the body instead of a
declared carry must fail even if another scope uses the same spelling.

```rust,ignore
let initial = Names::from([("latent".into(), initial)]);
let refined = p.repeat(&limit, &condition, initial, |body, carry| {
    let estimate = body.invoke(&denoiser,
        Names::from([("x".into(), carry["latent"].clone())]), ["estimate".into()])?;
    let step = body.invoke(&solver,
        Names::from([("input".into(), estimate["estimate"].clone())]), ["next".into()])?;
    Ok(Names::from([("latent".into(), step["next"].clone())]))
})?;
p.output("image_latent", latent_output)?;
p.emit("image_latent", &refined["latent"], Mode::Replace, None)?;
```

Reuse the [scope and execution rules](../../specs/inference/EXECUTION.md)
and existing resolver for diagnostics. A rejected binding should identify
the program, nested scope, component and offending port. Test a foreign
handle, an escaped local, a missing branch result and an incompatible graph
after rewrite. Keep one checker for generated and hand-authored documents.

## What belongs above the builder?

GGUF and Transformers can share a generation recipe once they supply
decoder contracts and token facts. Weather forecasting and diffusion can
share loop construction while choosing different update, noise and output
policies. Keep a recipe with its producer until reuse justifies extraction.
A recipe may emit a [workflow function](../../specs/inference/FUNCTIONS.md).
Its Rust implementation is never required by the receiving runtime.

```mermaid
flowchart LR
  P["Checked product"] -->|unchanged| E["Prepare selected entry"]
  P --> W["Model I/O binds destination and writes"]
  W --> O["Reopen and validate members"]
  O --> E
  P --> X["Edit graph, declaration or asset"]
  X --> V["Recheck affected bindings"]
  V --> N["New checked product"]
  N --> E
```

Keep the typed declaration authoritative. Serialize on demand or cache by
immutable version. Preserve checked evidence for unchanged graphs. Rebind
paths on export and verify actual reopened members. Contract codecs report
asset references. Model I/O resolves them under the package boundary.
Validate every declared graph, then prepare only the selected entry's
reachable dependencies and package-wide requirements. Test that a small
entry runs without preparing an unrelated, unsupported sibling. A broken
sibling graph binding must still fail assembly.

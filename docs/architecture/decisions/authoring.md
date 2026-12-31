# Building a portable model

Created `2026-12-30T22:32:49-08:00` · Last updated `2026-12-31T08:46:52-08:00`

**Decision.** Resolve each fact where the evidence for it exists. A weight
file can tell us the stored shape of a matrix. It cannot tell us which
output is safe to publish to a chat client.

## Two paths into shared computation

```text
GGUF tensors + metadata ─────┐
configuration + SafeTensors ─┴─► resolve topology and parameters ─┐
                                                                ↓
exported program ───────────────► traverse existing graph ─► shared operations
                                                                ↓
                                            graph + local port contracts
                                                                ↓
                                 assemble components, assets and bindings
                                      /                         \
                          explicit application              package writer
```

Choose the route from the representation. A checkpoint needs topology.
An exported graph already has it. A graph importer can call a shared
operation on existing values without reconstructing a model class.

For example, given an ordinary dense projection with stored weights
`[out, in]`, a shared builder can emit standard Gemm with a transposed
right operand for a compatible matrix input. Reuse the original weight
range and dtype. Check bias broadcasting, ranks, accumulation and rounding
before folding anything else. A batched weight or a quantized arithmetic
contract may require different operations. A better equivalent lowering
then benefits every frontend that invokes it.

## Where third parties enter

**Where frontends converge.** A graph importer can enter below a model definition. Checkpoint importers can reuse whole components. These are extension points, not a list of shipped importers.

```mermaid
flowchart TB
    PT["Torch ExportedProgram .pt2"] --> G["Graph frontend"]
    TF["TFLite or another exported graph"] --> G
    GG["GGUF importer"] --> R["Resolve checkpoint roles"]
    HF["Transformers config + SafeTensors"] --> R
    MX["MLX checkpoint conventions"] --> R
    subgraph Mobius
        M["models: architecture definitions and I/O"]
        C["components: blocks and subnetworks"]
        N["nn: parameterized modules"]
        F["functional: operations over graph values"]
        B["builder: typed emission and state declarations"]
        M --> C --> N --> F --> B
    end
    R --> M
    R --> C
    G --> F
    G -->|equivalent expansion| B
    B --> I["Graph, weight keys and signature"]
    I --> V["Validate → optimize → EP claim and compile"]
```

Use the smallest extension that owns the missing information.

| Contributor | Supplies | Reuses |
| --- | --- | --- |
| New layer | A Rust module composing graph-owned values and parameters | Existing operations and graph checks |
| New architecture | Topology, parameter requirements and local state transitions | Layers, weight binding and assembly |
| New format | Parsing, validation and source-to-parameter mapping | Existing topology or graph operations |
| New application protocol | Versioned request/output mapping and assets | Existing workflow and execution |
| New hardware | Capability and compilation implementation | Portable graph and provider boundary |

Ordinary Rust composition is sufficient for a library extension. A published
package cannot install a new executable extension by naming it. The host
must already admit a compatible implementation. Reject ambiguous bindings
and unknown required capabilities before execution.

See [Mobius modeling](../MOBIUS_MODELING.md), [Torch import](../TORCH_IMPORTER.md)
and the [plugin contract](../EP_PLUGIN_ABI.md).

## Assemble once, invoke two ways

**Two ways to supply the same bindings.** The application can supply the next invocation itself or use a packaged workflow.

```text
Programmatic caller                         Self-contained .nxrtpackage
graph + weights + state values              graph + weights + assets
caller chooses next input                    entrypoint + workflow + bindings
             |                                            |
             +----- typed port and constraint checks -----+
                                  |
              optional managed bindings / workflow plan
                                  |
             same executor, state stores and EP negotiation
                           /                  \
                    direct results       CLI / API service
```

The component owns its port types, local roles and state operations. Assembly
resolves symbolic references against the final graph after renaming and
pruning. It checks cross-component symbols, attaches immutable weight owners
and resolves each required asset. Derive specialized decoder bindings from
this contract. A parallel list of port names would drift after a rewrite.

A direct caller can inspect graph ports, initialize state, select a successor
and drive a loop without inference metadata. A self-contained distribution
must supply enough information to make those decisions for a selected
entrypoint. The [target contract](../../../specs/INFERENCE_METADATA.md)
gives peer programs a shared component library. Package every referenced
function body so a host can expand unfamiliar calls. State ports connect
through logical slots. Public task interfaces project the same programs.

For chat, the application renders messages with the declared template.
Rendered text, raw text and token IDs can converge on the same generation
driver. A template alone warrants neither a separate chat profile nor
another sampler, worker or decode loop. Check equivalence with the same
rendered token IDs, options, stops, cancellation and session isolation.

A useful **standardization proposal** separates optional graph annotations,
a small package and workflow contract, and versioned domain extensions.
A classifier need only expose its graph ports. Speech alignment or a tool
protocol should not become mandatory knowledge for a classifier runtime.
These layers describe a possible interchange direction. NXRT extensions
are not automatically part of the upstream ONNX standard.

## Follow one byte range

**Trace the package through warmup.** The return edge is an explicit export. Loading a model never silently rewrites the distribution.

```mermaid
flowchart TB
    A["ModelAssembly: validated portable model"] --> W["Package writer"]
    W --> D["Canonical directory"]
    W --> Z["Standard ZIP / ZIP64 .nxrtpackage"]
    D --> I["One manifest and artifact index"]
    Z --> I
    R["Optional remote range adapter"] --> I
    I --> S["Select components, compatible variants and dependencies"]
    S --> G["Graphs, typed contracts and assets"]
    S --> M["Shared weight ranges"]
    S --> T["Compatible compiled artifacts"]
    G --> L["Loader and shared weight owners"]
    M --> L
    L --> P["Runtime placement and EP execution"]
    T --> P
    P -->|warmup and compile| K["Local artifact cache"]
    K -->|explicit export| W
```

A directory and a seekable `.nxrtpackage` expose the same relative paths.
The archive uses ZIP with ZIP64 when needed. For an uncompressed member,
the absolute start of a tensor range equals the validated member payload
start plus the tensor's member-relative offset. Check both additions,
the end of the range and the source length. Respect mapping alignment and
keep the backing owner alive after closing the package reader.

Read the index and selected dependency closure. A text call need not
materialize vision weights. A DEFLATE stream can require decoding the
member to reach an interior byte. Bound decompression. Reject overlapping
or unsafe entries. Structural validation and CRC do not authenticate an
untrusted publisher. Verify selected bytes against trusted evidence and
retain the same immutable source throughout use.

One copy in an archive, one mapping and one device allocation are three
different promises. Device sharing also requires compatible packing,
authority, context and permissions. An optional compiled artifact can save
startup only after compatibility and trust checks. Test a relocated package
without its source tree, a missing required asset, a stale optional artifact
and a caller that drops the reader while a borrowed range is live.

[Package storage and supported ZIP subset](../../genai/MODEL_PACKAGE.md) ·
[Metadata authoring](../../genai/AUTHORING_GUIDE.md) ·
[Next decision](execution.md) · [Index](README.md)

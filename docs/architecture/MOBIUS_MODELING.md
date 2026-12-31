# Mobius graph construction and reusable modeling

Created `2026-12-05T07:36:17-08:00` · Last updated `2026-12-31T11:22:35-08:00`

`nxrt-mobius` uses graph-owned `Value` handles, automatic SSA naming,
graph-independent `Parameter` descriptors and ordinary Rust `Module` structs.
Dense, vision and embedding modeling now use this API; the old string-wired
construction API has been removed. Tasks own public IO names, while module
`forward` methods compose values through the canonical inference registry.

## Reference and Rust adaptation

The reference is the ONNXScript API actually used by Python Mobius:
`onnxscript.GraphBuilder`, `OpBuilder` and `onnxscript.nn.Module`.
Mobius's `components/_rms_norm.py` and `components/_mlp.py` compose values in
`forward(op, ...)`; `tasks/_causal_lm.py` creates graph inputs and registers
public outputs. The general ONNX IR Tape is not the modeling API to copy.
The reviewed PyPI reference is ONNXScript 0.7.2, with module realization in
`onnxscript/nn/_module.py` and operator construction in
`onnxscript/_internal/{builder,tape_builder}.py`.

Rust preserves that separation without reproducing Python reflection,
attribute interception, dynamic module registries or a tracing DSL.

## Authoring from another Rust crate

These authoring APIs target `nxrt-mobius = "=0.1.0-dev.9"` and the same
revision of `nxrt-ir` and any importer crate you use. Keep the versions in
lockstep. They are Rust source APIs, not a native plugin ABI. Pre-release
versions may require source changes.

Implement `Module` for your own blocks; callers build their own topology and
own public ports. A module keeps `Parameter` descriptors, not live `Value`s.
Use `nn::Linear` for parameter-backed projections or `functional::linear`
when the operands have already been bound in the caller's graph. Likewise,
`nn::RmsNorm` binds its scale, while `functional::rms_norm` takes a resolved
scale and emits the standard ONNX node after validating known geometry. The
same lowering also handles first-party unit scales without changing their
literal representation.
`nn::LayerNorm` uses `functional::layer_norm` for the opset-29
`LayerNormalization` contract: explicit axis and epsilon, optional bias, and
the default Float32 stash for mean and inverse standard deviation. The module
binds its own affine parameters or uses an interned scalar unit scale.

Use `functional::conv` for forward convolution over already-bound batched
channel-first tensors. Supply `ConvGeometry` with explicit stride, dilation,
begin/end padding and groups. It checks known ranks, channels, kernels and
bias shape and emits one standard ONNX `Conv`. Unknown ranks and symbolic
extents can be refined later. Operand conversion, padding policy and streaming
state stay with the caller.

Use `functional::embedding` to select rows of an already resolved tensor
with Int32 or Int64 indices. It preserves the full index shape followed by
the table's trailing dimensions, in the table's dtype. Parameter-backed
lookup keeps storage decisions outside this operation: packed tables decode
before Gather, and plain tables gather before any compute cast.

```rust
use nxrt_mobius::{
    Result,
    builder::{Module, OpBuilder, Value},
    nn::{Activation, Linear},
};

struct GatedBlock { gate: Linear, up: Linear, down: Linear }

impl Module for GatedBlock {
    type Inputs = Value;
    type Outputs = Value;

    fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let gate = self.gate.forward(op, x.clone())?;
        let gate = Activation::Silu.forward(op, gate)?;
        let up = self.up.forward(op, x)?;
        let mixed = op.mul(&gate, &up)?;
        self.down.forward(op, mixed)
    }
}
```

In the task, create inputs with `GraphBuilder`, call `forward`, bind outputs
and finish the graph. Use `ComponentArtifact` for its declaration and pass
the original admitted weight owner into `ModelAssembly::finish` after the
last rewrite. A stateless standard ONNX graph needs neither decoder metadata
nor the author's module at execution time.

For bound activation values, `functional::silu` and `functional::gelu` use the
same standard lowering as Mobius modules and Torch. Pass the desired GELU
approximation explicitly. Source-specific conversions, such as Torch promoting
an integral SiLU input, remain in the frontend.

For bound query, key, and value tensors, `functional::sdpa` emits one standard
ONNX Attention output. Specify packed rank-3 head counts or explicit rank-4
heads, an optional mask or bias, and a resolved positive scale or the ONNX
default. ONNX causal masking is right-aligned; other alignments require an
explicit mask. Layout transforms, signed scaling, and KV state stay outside
this stateless operation.

- **New Transformers architecture:** register a trusted resolver with
  `ArchitectureResolvers::register` for a non-built-in `model_type` and an
  exact positive `nxrt_config_revision`, then pass it to
  `import_checkpoint_with_resolvers`. The resolver receives bounded
  `config.json` bytes and read-only admitted tensor facts, and returns a
  `DenseDefinition`. It must decode its own strict config schema. The
  frontend verifies every returned binding against the original storage.
  V1 supports dense causal topology on the existing local SafeTensors
  layout; it does not allow overriding Llama or loading `auto_map` code.
- **New PT2 operator:** call `extensions::TorchLowerings::register_pure` with
  an exact `namespace.op.overload` and a host-selected source revision.
  For example, return `vec![ops.mul(&ops_result, &inputs[1].value)?]` after
  obtaining `ops_result = ops.silu(inputs[0].value.clone())?`. Use
  `TorchLowerings::import_bytes` with that revision. V1 accepts top-level
  tensor-only operators and exposes a bounded set of pure elementwise ops.
  It rejects foreign handles and result arity, dtype, or symbolic shape
  mismatches. Built-in namespaces, attributes, control-flow bodies, complex
  tensors, aliasing/mutation, random operators, and effect tokens are not
  part of this hook contract.

Register only linked, trusted code; a model cannot discover, download or
load an implementation. A source resolver or lowering identity never implies
runtime semantic support. Typed required semantics go through
`nxrt-metadata`'s existing consumer admission; device execution uses the
separate EP claim/compile and plugin interfaces.

When an application must select implementations at runtime, `import_host` is
optional. Register a `SourceImporter` and, independently, any `ModelFactory`.
The app supplies its admitted byte slice, source schema and cancellation flag.
Auto selection probes only the bounded header for handlers of that schema and
reports no match or ambiguity. Explicit selection skips probes, not schema
and source validation. The host checks a factory's schema before its
callback decodes the spec. Both adapters produce a `ModelAssembly` with
caller-owned weights; neither owns package materialization. Provenance
records the selected implementation versions and semantic options for use
alongside the source identity in a cache key.

The host cannot sandbox linked code or bound the memory it allocates
internally. It limits admitted bytes, forwards graph construction limits, and
checks aggregate emitted graph/inline/asset/metadata sizes before returning
the result. This host accepts recognized default-domain operators through
opset 29, including in nested graphs. That is not an EP support guarantee.
V1 does not accept sparse constants, model-local functions or additional
runtime semantic requirements. Direct assembly is independent of that policy.

The [registry conformance examples](../../examples/mobius-authoring/README.md)
use the versioned APIs from two separate crates, then reopen ONNX in an
independent Native-only reader.

### Where new formats plug in

- **MLX checkpoints:** Start with a checkpoint adapter that resolves configuration,
  parameter roles, storage layout, and quantization. Reuse an existing Mobius
  topology when those facts describe the same computation. Keep original
  weight dtypes, byte ranges, and tied storage; express logical transposes and
  views in the graph. Add a storage codec only if the existing loader cannot
  represent the source encoding.
- **TFLite graphs:** Lower existing graph values through a graph frontend, like
  PT2. Resolve source layout, padding, fused activations, and quantization before
  calling shared functional ops. Share a lowering only when the observable
  results, including rounding and any additional outputs, agree.

Neither path needs a source-format switch in the runtime. An importer should
return a precise diagnostic when it cannot express the source semantics; an
execution provider still selects implementations from the resulting graph and
its declared contracts. These are extension points, not support for either format.

## Layers

1. **Input frontends** resolve container facts into validated semantic geometry
   and parameter descriptors. Source keys, physical storage, decoded logical
   dimensions and declared tensor transforms remain explicit. They do not
   implement attention or duplicate graph math for each input format.
2. **Reusable modules** are ordinary Rust structs composed from other structs.
   A small `Module` trait with associated input/output types expresses
   `forward`. Linear projections, normalization, activation, attention pieces
   and feed-forward layers receive and return graph values. Modeling code does
   not invent intermediate names, look values up by strings, or register the
   graph's external input/output names.
3. **Operator construction** creates values and nodes, assigns unique names,
   promotes explicit scalar/shape literals, reuses constants and parameters,
   and propagates type/shape facts through the canonical inference registry.
   Common operators have Rust methods; a generic operator interface supports
   declared extensions. Optional operands and multiple results are explicit.
4. **Tasks and interface contracts** create public inputs, invoke modules and
   bind their returned values to external ABI roles. Stable names such as
   `input_ids`, `logits` and cache ports belong here, not inside model math.
   Decoder, vision and embedding tasks can reuse the same modules.
5. **Execution** remains in the existing loader/session/provider path. Building
   a graph does not instantiate a runtime, choose a model-specific kernel,
   serialize ONNX or copy original weight payloads. The default graph opset is
   ONNX 29. Modeling represents packed expert banks with standard
   `DequantizePacked` followed by `GroupedMatMul`/`Gather`; `nn` does not author
   provider-fused operators. Execution providers may fuse structural patterns
   after loading, preserving original source ownership and operator semantics.

## Parameter and value ownership

A module stores graph-independent parameter descriptors, not graph-bound
value handles. The same module can be built in different graphs. Realization
registers a parameter in the current builder and returns its graph value;
repeated calls within that graph share the original initializer. Storage
conversion is explicit and may be reused without changing original source
ownership or the raw matrix used for a tied output head.

Values have opaque identity. Wiring a value from another graph must fail
clearly before mutating the receiving graph. Favor a straightforward handle
and cold validation over complicated lifetime or type-level machinery.
Module parameters and child modules are explicit Rust fields; no runtime
reflection is required to discover them.

Task input `Shape` uses the canonical IR's graph-local symbol namespace.
`GraphBuilder::symbol` returns a local `Dim`, not an origin-bearing Value
handle. When moving a shape description between graphs, intern its semantic
dimension names in the destination builder; copying bare numeric SymbolIds
does not preserve their meaning. The builder rejects undeclared IDs but cannot
distinguish coincident IDs from two independent IR namespaces.

## Types, inference and limits

Use the existing operator inference registry rather than a second model-aware
shape system. Propagate shape-tensor data as well as tensor types. Unknown
rank stays unknown; it is not represented as a fabricated scalar. Unsupported
custom inference needs a declared operator rule or an explicit validated
contract, never a model-name guess.

Literal promotion is explicit about Rust scalar types. Inference must not
silently narrow tensor precision or cast incompatible operands. Casts and
storage decoding remain visible operations or declared parameter policies.

Retain coarse node expansion and inline-constant bounds. Do not add credits
for individual handles, wrappers, module fields or names. Graph/source
identity, actual backing ownership, cancellation and output commit semantics
remain separate correctness requirements.

## Composing a decoder in a caller-owned graph

A task owns public ports and feedback. A module consumes graph-local versions
and returns their successors. This lets an application fuse audio features
with token embeddings before calling the same dense layers as a built-in task.
The [independent checkpoint consumer](../../examples/mobius-authoring/checkpoint/tests/public.rs)
exports that example and the [Native reader](../../examples/mobius-authoring/native/tests/portable.rs)
runs it after the source directory has been deleted.

```text
  tokens → TokenEmbedding ─┐
                          Add → DenseForward → logits
  audio features ─────────┘          ↑    │
                           KvCache ──┘    └─→ next KvCache
                               ↑                    │
                               └── caller feedback ─┘
```

1. Lower the decoder for its effective context once. Use
   `cache_specs(batch)` to get actual participating layers in forward order.
   The context, layer, heads and separate key and value widths must match.
2. Choose append KV with a shared symbolic past length or indexed KV with
   contiguous absolute positions and the declared capacity. Linear indexed
   readers use append-order causality and can apply their own window, scale
   and softcap. Use append KV for learned sinks. A single forward uses one
   addressing policy. Use
   `position_history_input` for a mask that needs prior coordinates.
3. Pass `Vec<KvCache>` into `DenseInputs`. Bind returned versions to the
   original declarations with `kv_output` and `PositionHistory::bind`.
   Use `transient_kv` for a self-contained prefill. A transient pair can
   participate in causal attention but cannot be published as persistent
   feedback. Graph identity is checked in both cases.
4. Finish the component and use `bind_weights` to give the graph to a
   keyed loader while preserving the authored interface. Supply the retained
   owner to `ModelAssembly`. Binding, assembly and export require no session.

For key visibility, call `lowered.forward_with_padding(op, inputs, &keep)?`.
Pass Boolean or INT32/INT64 rows where zero hides a key. An append bank
uses [batch, past + query]. A linear indexed bank uses [batch, capacity].
Its writers still advance over hidden slots. Each layer intersects the
shared [batch, 1, 1, capacity] view with its own causal window and the
written prefix. For example, after writing slots 4 and 5, hiding slot 4
leaves slot 5 at position 5. The next write starts at 6.

Use this composition API to bind slots explicitly. The generated decoder
step's optional mask only covers past + query rows. For one sequence,
the [fixed read optimization](STATE_OPERATORS.md#linear-and-circular-kv-snapshots)
can shorten all readers without changing feedback ports.

### Who owns a state fact?

A fact belongs in the state service contract when a decision **between calls**
depends on it. An operator defines a transition from inputs and current state
to outputs and successor state. The workflow specifies which successors travel
together, where they go and what the runtime may do with them.

```text
 operator or portable subgraph          workflow and state service
 ┌────────────────────────────┐         ┌───────────────────────────────┐
 │ (input, old) → (out, next) │──ports─▶│ bind cells, validate, publish │
 │ algorithm and parameters   │         │ reuse, fork, rollback bounds  │
 └────────────────────────────┘         └──────────────┬────────────────┘
                                                      ▼
                                     EP storage, synchronization, views
```

| Example | Operator or subgraph | State contract across calls |
|---|---|---|
| LSTM | Gates and cell equations | H and C share one [opaque successor](STATE_OPERATORS.md#forward-recurrent-state) |
| Linear attention | Matrix update and readout | One [matrix](STATE_OPERATORS.md#linear-attention-and-causal-convolution) with invariant geometry |
| Causal convolution | Kernel and dilation determine history width | Chronological raw input history, including zero width |
| Philox | Counter advancement and word order | [Versioned stream](STATE_OPERATORS.md#stochastic-workloads) with one caller-supplied UINT32[6] field |
| Audio framing | Hop, padding and end-of-stream logic | Overlap, cursor, origin and EOS form one [checkpoint](STATE_OPERATORS.md#stream-checkpoints) |
| Sliding KV | Mask and position calculation | Optional `retention` describes the window and pinned prefix |
| Compressed KV | How to compute each record | `compression` maps tokens to records and pairs records with carries |

For example, switching an audio operator from dropping to padding the last
frame changes the graph while preserving the four checkpoint fields.
Changing the hop changes which origins are reachable, so a checkpoint
cannot silently move to that model even if every field has the same shape.
Conversely, rolling a compressed sequence back to 13 tokens with four tokens
per record requires retaining three records and restoring the corresponding
carry. The runtime needs that coordinate mapping even when the graph is idle.

The author derives a retention bound only when the graph can guarantee it.
Absence of a bound grants no additional eviction permission. A declaration
alone does not implement compaction or authorize an EP to discard inputs.
The Native CPU compact GQA path checks the graph window against explicit
retention and declines the optimization for mismatched bounds or pinned
tokens. Its contiguous suffix cannot represent a separate prefix.
Use `extension` only for a required, versioned runtime service. A new operator
with ordinary feedback needs no registration in the metadata crate.

An equal tensor shape does not establish semantic interchangeability. Share
only through explicitly identified workflow cells and compatible component
bindings. The model graph remains part of the identity of any reusable state.
Portable exports use ONNX feedback ports. See [state operators](STATE_OPERATORS.md) for native KV ports and tensor lowering.

## Final model assembly

**Assembly boundary.** Follow the graph and its keyed weights separately until validation joins them. The diagram shows roles and optional target paths.

```mermaid
flowchart TB
    S["GGUF, PT2, Transformers, MLX, TFLite"] --> F["Importer: resolve source facts"]
    F --> M["Mobius or graph frontend"]
    F --> L["Loader: admitted weights and aliases"]
    F --> A["Model I/O: assets and configuration"]
    M --> G["ComponentArtifact: graph + bindings + local contract"]
    O["Existing ONNX + declared metadata"] --> V["Validate existing graph and declarations"]
    V --> G
    F --> H["Workflow helper or explicit author"]
    G -->|component contract| H
    H -->|optional declaration| B["ModelAssembly: components, programs, assets"]
    G --> B
    L --> B
    A --> B
    B --> C["nxrt-metadata: typed schema and validation"]
    C --> P["ModelArtifact: validated in-memory product"]
    P --> R["Runtime planner and EP compiler"]
    P --> W["Package writer"]
    R --> K["Target-specific compiled cache"]
    K -->|optional AOT export| W
    W --> D["Distribution package"]
    D --> U["Reopen and validate published artifacts"]
    U --> R
```

**V3 target.** The [Program Builder](INFERENCE_PROGRAM_BUILDER.md) owns workflow
names and scopes. Mobius supplies graph facts and retains initializer owners.
A graph module exposes typed computation. A workflow helper
consumes those contracts and explicit facts to compose programs. For example,
a decoder exposes logits and state transitions. The generation helper binds
selection and stopping, while another author can use the same decoder for
scoring. Keep helper code out of the runtime dependency chain of a published
model. Ship any referenced function bodies. See the [authoring contract](../../specs/inference/AUTHORING.md).

A third-party frontend can supply its own graphs, its own declaration or
both. The following illustrates the boundary without prescribing Rust names.

```text
decoder = build_decoder(source.weights, source.config)
programs = autoregressive(decoder.contract, source.token_facts, options)
checked = assemble([decoder], programs, assets).finish()
run(checked)                         # same declared behavior
run(reopen(publish(checked)))        # new bindings and runtime plan
```

Hybrid QSA tasks bind two separate typed replacement edges: the pooled
table is the indexer's fixed scatter or growing masked overwrite, and the
compression tail is the unfinished raw key/rotary group selected by the
completed-group count. Standalone indexer modules use the same lowering with
caller-owned tensors. All-visible fixed QSA declares neither index edge.
When every complete group fits the selection budget at maximum capacity,
the backbone and MTP draft use the same contiguous causal reader as Dense.
The reader needs one end position per lane, independent of capacity.
Above that budget a selected set can have holes. Keep the index history
and explicit selection mask for those reads.

The streaming audio downsampler feeds a fixed Float32 `[1, C, F, kernel_y -
stride]` overlap into each spatial convolution. The typed feedback is the raw
time-axis tail of the same concatenation consumed by that convolution, before
padding or activation. A zero-width overlap writes an empty slice.

Hybrid gated-delta layers bind convolution history and the grouped recurrent
matrix as one `GatedDeltaState`. For padded prefill, the convolution still
evaluates the full chunk, but its typed history gathers the window ending at
the valid prefix. The recurrent matrix stops advancing after that prefix.
Verification trajectories and raw QKV are observations, not feedback ports.

Hybrid PLE layers bind EOS-seeded raw token IDs and zero-seeded raw
convolution samples as one `PleState`, in that order. The lookup and convolution
advance their typed histories at the accepted prefix, not at the end of the
padded chunk. The convolution verification trace still exposes the full
token-major normalized input, not its activated output.

Finish graph rewrites before publication. `ComponentArtifact` retains the local
state contract and references to its own ports and parameters. A rewrite that
replaces public values must supply its old-to-new mapping to `rebind_graph`;
the new component rejects handles from the original builder. A frontend that
starts with existing ONNX may adopt its final IR without changing its opset.

`ModelAssembly::finish` binds the components to one typed
`InferenceMetadata` declaration, checks port inventories and tensor contracts,
and retains the original initializer owners supplied by the frontend. Each
workflow must preserve the authored state contracts, reuse and recovery policy
of the components it invokes, including nested branches and loop setup.
These checks cover eviction, branch authorization and recovery dependencies. Direct
SSA links cannot connect incompatible fixed graph extents, even when the
portable declarations leave those axes unconstrained. A plain
stateless graph needs neither a workflow nor metadata. PT2 continues to declare
source-specific mutations and defaults; `Never` omits metadata, not the
mutation signature or original initializer. Engine workflow preparation submits
its final graph interfaces and typed workflow to the same metadata finalizer.
Transformers encoder, decoder and vision components pass through assembly
after binding the original checkpoint. GGUF validates topology and state
ports after function packaging. Its keyed files remain unresolved until
session admission, so graph construction performs no extra weight mapping.

Assembly does not open files, serialize an ONNX model, or select an execution
provider. A separate directory writer can use the retained owner to encode
relative ONNX external-data references without copying initializer payloads
inline. Package selection, ZIP and compiled-cache policy are separate from
portable assembly.

## Implementation and acceptance

[`builder.rs`](../../crates/nxrt-mobius/src/builder.rs) owns Value identity,
automatic names, constant/source registration and canonical inference facts.
[`nn.rs`](../../crates/nxrt-mobius/src/nn.rs) provides Linear, norms,
activations and non-residual MLP composition; its
[routed modules](../../crates/nxrt-mobius/src/nn/routed.rs) compose explicit
expert-major parameter banks. A module can be called repeatedly in one graph
or realized in another graph without carrying old SSA values. Original keyed
payload binding remains in the loader/session; cloning a descriptor is not a
new executable or weight copy.

An earlier source-primitive cohort passed all 86 Native tests with ORT
unavailable and no ignored tests. It includes original parameter-geometry
controls, standard-op MoE, the same-GGUF MoE Native golden, grouped residual half
stage rounding, stateful n-gram lookup, causal convolution and grouped selection.
Separately scoped checks passed 567 metadata tests and 94 preprocessing tests.
That historical cohort alone does not establish Engine/HTTP integration or full Qwen4 support.

Historical canonical inference evidence is 397 executed tests and one compiled
doctest; that scope does not include a newly proposed dynamic ConstantOfShape
fallback. Independent CPU tests passed legal explicit-missing Conv and
ConvTranspose bias cases, including real invalid-bias rejection. These are
bounded source-specific results, not universal ONNX/operator or device proof.

[`nn_modules_native.rs`](../../crates/nxrt-mobius/tests/nn_modules_native.rs)
checks actual F32/F16/BF16 SafeTensors weights, full scalar module outputs,
non-residual geometry, repeated calls, cross-graph reuse and original backing.
A foreign-input refusal under a two-node construction bound must still permit
healthy Native Linear execution. Other builder tests cover optional/interior
slots, multiple outputs, literal reuse and source-preserving output naming.
Coarse construction guards do not claim atomic rollback of an arbitrary
multi-operation module after every possible geometry error.

Qwen3MoE has a same-original-GGUF Python/NumPy tensor reference: actual Python
checks 15 logits/full-KV arrays over prefill and two cached steps, maximum
absolute error `1.1920928955078125e-6`; independent NumPy supplies all 18 arrays,
including hidden state. The same-original-GGUF Native golden test also passed
within that historical 86-test cohort, checking all committed reference arrays. See
[provenance](../../crates/onnx-gguf-importer/tests/fixtures/QWEN3MOE_PROVENANCE.md).

The shared primitives follow pinned
[Qwen4 modeling equations](https://github.com/huggingface/transformers/blob/08641c5b43aff7e606734299c606e3a62171bc5f/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
and explicit source transforms; the
[GGUF converter](https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/conversion/qwen4exp.py)
is a separate source contract. The dense-valid B1/F32 `qwen4exp` text Task now
composes these modules with canonical I64/nonzero state seeds and bounded
replacement. Separate actual Native backbone and GGUF Task exports compare all
50 whole/chunk output arrays each against the same-source independent NumPy
reference. The committed Task golden checks dtype, full shape and every value;
see [provenance](../../crates/onnx-gguf-importer/tests/fixtures/qwen4/PROVENANCE.md).

Builder facts retain partially known shape vectors, integer truncating division
and unchanged Pad axes. Query shape relations use real graph operations; no
module supplies invented type annotations or weakens dimension guards. Original
merged and grouped parameter geometry is retained and reshaped only as a read
view during computation.

StarCoder2 has bounded original-GGUF Native CPU and Engine acceptance, with
same-source HF/NumPy output/cache comparisons; see its
[original-source receipt](../../crates/onnx-gguf-importer/tests/fixtures/starcoder2/receipt.json).
Later merged authored-F32 contracts include
[Phi-2 projection layouts](../validation/2026-12-05-phi2/),
[Gemma2 and explicit configuration companions](../validation/2026-12-05-gemma2/),
[GPT-2 learned positions](../validation/2026-12-05-gpt2/),
[Qwen3.5 dense/MoE](../validation/2026-12-05-qwen35/) and
[Qwen3Next grouped source layouts](../validation/2026-12-05-qwen3next/).
Qwen3.5/Next evidence includes complete same-source Native/NumPy and direct HF
arrays plus real Engine whole/cache, committed-state, zero-history and reset
checks. Gemma2's real 9B/27B header/config construction contains no weight
payload; it does not establish full-weight execution.

Separately, [original Qwen4 checkpoint validation](../validation/2026-12-05-qwen4-full-native/)
records Native CPU complete-logit comparisons for one pinned three-member
Q4_K_M checkpoint over short and EOS histories, with separately scoped HTTP
smoke checks. This does not establish all-checkpoint, model-quality, GPU,
multimedia or bitwise llama.cpp parity.

Paired CLIP/embedding, named generation/decision and complete GGUF source groups
have separate Engine/HTTP/Hub acceptance. Qwen4 vision/MTP, task padding/packing,
GPU execution and unvalidated architectures/checkpoints remain outside these
scoped results. Historical test counts do not transfer to later code.

The shared dense decoder now has four explicit optional typed normalization slots, so OLMo2 can declare absent pre-norms and real branch post-norms without a second decoder loop. Full-projection Q/K RMS and StableLM per-head centered LayerNorm are separate typed semantics. Original NeoX, StableLM, Qwen2MoE and OLMo2 source frontends have scoped Native/NumPy/HF evidence; [Engine acceptance](../validation/2026-12-06-dense-engine/) additionally executes their original sources through preparation, canonical metadata validation and Native lifecycle with explicit test tokenizers. These authored F32 cases do not establish full checkpoints, production tokenizers, quantized-family or GPU parity.

## Authoring native KV

**State declarations survive export.** The native graph carries logical values. A tensor export requires a proven representation.

```mermaid
flowchart TD
  A["Model definition or source frontend"] --> B["Mobius typed operations"]
  B --> S["Typed state input → operation → successor"]
  S --> D["One logical declaration and validated value references"]
  D --> N["Native ONNX with opaque state ports · pkg.nxrt.state"]
  N --> M["Resolve slot bindings and group membership in ModelAssembly"]
  M --> V["In-memory model or package"]
  N -.-> P["Compiler fallback or explicit tensor export"]
```

A model that appends rows and reads a full history can name its dependency
directly. In this [example](../../crates/nxrt-mobius/examples/state_kv.rs),
`q`, `k` and `v` are ordinary rank-four FP32 graph values.

```rust
let past = g.kv_state_input("history")?;
let next = past.append(&mut g.ops(), &k, &v)?;
let y = next.attention(&mut g.ops(), &q, None)?;
g.output("context", &y)?;
g.kv_state_output("next", &next)?;
let graph = g.finish()?;
```

`KvState` is an immutable SSA handle scoped to one builder. Cloning it
keeps the same identity. Append twice to `past` for siblings, or append
to `next` for a chain. A read of `past` never sees either write. For
cross-attention, read the input directly and return only the context.
Supply a Boolean keep mask or FP32 bias using [right-aligned score axes](STATE_OPERATORS.md#scores-and-padding).
For example, `[L]` shares one key row, `[U,L]` varies by query and
`[Hq,1,L]` varies by head. For per-lane `[B,L]` validity call
`kv_padding` before the read. Use
`finish_component()` when retaining parameter bindings. Neither finish
path invents a state group, selects a successor or allocates a cache.

The graph uses `opaque(pkg.nxrt.state, KVCache)` at its boundary. Both
finish paths validate all state operations together. Binding a concrete
history and checking its capacity are runtime responsibilities. Indexed
updates and specialized model paths that require explicit K,V operands
continue to use tensor graphs. The example derives its ordinary ONNX
reference with `lower_kv` and retains only one authored forward.

For a dense decoder, `CausalLMTask::build_with_history` exposes one
`past.i` → `present.i` pair per causal source block. To compose that stack
inside a larger graph, pass `DenseInputs<KvState>` to
`DenseForward::forward_with_history`. Both paths share the tensor task's
projections, rotary transforms, residuals and output head. Only the attention
step splits the projected rows into heads and issues `KVAppend` followed
by `KVAttention` on the successor.

For a right-padded bank, a reader can take one valid length per lane.
Declare `lengths` as an INT64 graph input of shape `[B]`.

```rust
use nxrt_mobius::builder::KvAttentionInputs;

let controls = KvAttentionInputs {
    valid_lengths: Some(&lengths),
    mask: None,
};
let y = history.attention_with_options(&mut op, &query, options, controls)?;
```

With four stored keys, two queries and a valid length of three, causal
attention sees two keys then three. A Boolean mask hiding only the last
column would instead show three keys to both queries. To also mask holes,
set `mask` on the same controls. The mask still addresses all four columns.
The next invocation can read all four stored keys. Valid lengths apply
only to this read and cannot skip padding during append.

For unpadded append-order chunks, pass `None` as the last argument to
`build_with_history`. Each reader derives its own
frontier from the observed version. After two cached rows, a two-token chunk
sees three keys then four. A sliding window clips that span without allocating
a query-by-key mask. Pass `Some("attention_mask")` to declare an INT64
[batch,total_tokens] input for key padding, including past tokens. This
works with learned sinks. In a composed graph call `op.kv_padding(&valid)?`
once and share the resulting Boolean [B,1,1,L] across readers.
Position IDs used for embeddings may skip indices. For explicit position
order, use INT32 position IDs and bind the position history alongside KV.
The same optional key padding works with position causality, prefix windows
and distance bias. It indexes keys in storage order, including past rows.
Hiding a row leaves its coordinate and its place in the history unchanged.
See [the compact coordinate reader](STATE_OPERATORS.md#explicit-position-history).

When building a GGUF decoder with `build_with_history_and_hybrid_extras`,
choose `AppendHistory` according to what the next call can observe.

* `Full { mask_input: None }` keeps every append row. Engine uses this for
  unpadded Host token steps that would otherwise pass all ones. At 32,768
  keys and batch one this removes a 256 KiB INT64 input and its Boolean
  conversion from the graph. The input buffer could previously be reused.
* `Full { mask_input: Some(name) }` keeps the same rows and binds explicit
  key validity, for example for device replay or a specialized plugin port.
* `AllowLocal` permits an unpadded task to return a shorter suffix only
  when all readers can use it. For example, a Gemma 4 layer with a local
  window must keep the entire bank if a later global layer shares its KV.

Each reader still applies its own visibility rule. Indexed banks and
recurrent steps have separate validity and update contracts.

For causal chunks, use `CausalMaskPolicy::Chunked { chunk_size }` on
the participating layers. A chunk is aligned to chronological key zero.
For example, with chunks of four, query 4 sees key 4 alone. A width-four
sliding window would also see keys 1, 2 and 3. Padding never renumbers
the chunks. A composed graph can build the same predicate explicitly.

```rust
let same = nxrt_mobius::nn::ChunkedAttentionMask::new(4)?
    .same_chunk_for_history(op, &q, &next, Some(&keep))?;
let context = next.attention_with_options(op, &q, causal_options, Some(&same))?;
```

Use a rank-four query, the exact version being read and Boolean key
visibility or `None`. The predicate compares chunk membership. Set
`causal_options.visibility.causal` to exclude later keys in that chunk.
See [chunk membership](STATE_OPERATORS.md#chunk-membership) for costs.

For a bidirectional prompt and causal suffix, put the prompt in the
history before reading it. A prefix of four lets query 0 see keys 0–3
and query 5 see keys 0–5. Leave the reader's causal flag off.

```rust
let mask = nxrt_mobius::nn::prefix_lm_mask(op, &q, &next, 4, Some(&keep))?;
let context = next.attention_with_options(op, &q, Default::default(), Some(&mask))?;
```

The length counts chronological slots, including padding. See
[bidirectional prefixes](STATE_OPERATORS.md#bidirectional-prefixes) for
the proof and the cost of each execution path.

For append-order ALiBi, derive the bias from the same version the query
reads. Share the resulting value among readers with identical slopes.

```rust
let bias = nxrt_mobius::nn::LinearDistanceBias::new(slopes)?
    .for_history(op, &next)?;
let keep = op.kv_padding(&valid)?;
let bias = nxrt_mobius::nn::PositionMaskValue::restrict_bias(op, bias, Some(&keep))?;
let context = next.attention_with_options(op, &q, causal_options, Some(&bias))?;
```

Omit the restriction for unpadded calls. Share `keep` across layers but
derive each key range from the version that layer actually reads.
The [bias contract](STATE_OPERATORS.md#scores-and-padding) explains the
broadcast shape and the limits of dropping a row-wise constant.

For a standalone reader, `attention` defaults to unrestricted visibility.
Use `attention_with_options` to set causal alignment, a window, scale or
softcap. Choose `attention_with_scores` only for consumers that need a full
score tensor. For other formulas, `let [k, v] = next.read(&mut g.ops())?;`
returns the observed version for ordinary tensor dataflow. See the
[state operator contract](STATE_OPERATORS.md) for fallback costs.

At graph completion the IR must still prove projection axes back to public
inputs. It can follow a shape-preserving FP16 or BF16 to FP32 cast of an
immutable parameter or of selected embedding rows. All cast nodes remain
executable.

## Authoring a fixed bundle

Declare the fields that must be returned together. Here a stream advances
with a running sum. A second call with the original state replays the same
draw. The caller supplies both the sum and the six Philox words.

```rust
use nxrt_ir::{DataType, state::NativeStateGraph};
use nxrt_mobius::state::{BundleField, BundleSpec, RngDistribution};

let prior = g.bundle_input("prior", BundleSpec {
    schema: "example.random_sum.v1".into(),
    fields: vec![
        BundleField { name: "sum".into(), dtype: DataType::Float32, shape: vec![4.into()] },
        BundleField { name: "stream".into(), dtype: DataType::Uint32, shape: vec![6.into()] },
    ],
})?;
let mut op = g.ops();
let fields = prior.read(&mut op)?;
let (draw, stream) = op.philox_draw(&fields[1], &[4], RngDistribution::Uniform)?;
let sum = op.add(&fields[0], &draw)?;
let next = prior.replace(&mut op, &[("sum", &sum), ("stream", &stream)])?;
g.output("draw", &draw)?;
g.bundle_output("next", &next)?;
let source = NativeStateGraph::new(g.finish()?, &[])?;
let portable = source.lower()?; // Only for a tensor consumer.
```

Use `g.symbol("batch")?` for a shared dynamic extent in the field shapes
and ordinary inputs. Preserve every extent through each replacement.
Use ordinary tensor math between reads and replacements. The
[round-trip test](../../crates/nxrt-mobius/src/state/tests/bundle.rs)
uses standard ONNX LSTM with the same stream primitive. See the
[wire and execution limits](STATE_OPERATORS.md#fixed-tensor-bundles).

## Appending observations

Use one symbolic length for previous frames and another for the new
observations. Give the joined tensor to every reader and to the state
output. The builder checks the actual Concat at graph completion.

```rust
let p = g.symbol("past")?;
let u = g.symbol("step")?;
let history = g.bundle_input("previous", BundleSpec {
    schema: "example.features.v1".into(),
    fields: vec![BundleField {
        name: "frames".into(), dtype: DataType::Float32, shape: vec![p, 2.into()],
    }],
})?;
let step = g.input("features", DataType::Float32, vec![u, 2.into()])?;
let mut op = g.ops();
let old = history.read(&mut op)?;
let all = op.onnx("Concat", &[(&old[0]).into(), (&step).into()],
    &[("axis", nxrt_ir::Attribute::Int(0))])?;
g.bundle_append_output("next", &history, 0, &all)?;
let graph = g.finish()?;
```

Here `initializer: empty` constructs [0,2] because the feature width is
fixed. Use `initializer: required` to supply an existing prefix or a
dynamic width. Use a shared owner and compatible signatures for
cross-session handoff.
See [the transition contract](STATE_OPERATORS.md#appending-a-tensor-field).

## KV and fixed fields in one graph

A recurrent block can use its last context as the next attention query.
Here `prior` holds two fixed rank-four FP32 fields named `context` and
`last`. The tensor `x` supplies the new value row.

```rust
let history = g.kv_state_input("history")?;
let mut op = g.ops();
let old = prior.read(&mut op)?;
let cache = history.append(&mut op, &old[1], &x)?;
let context = cache.attention(&mut op, &old[0], None)?;
let next = prior.replace(&mut op, &[("context", &context), ("last", &x)])?;
g.kv_state_output("extended", &cache)?;
g.output("y", &context)?;
g.bundle_output("next", &next)?;
let graph = g.finish()?;
```

The [executable example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/mixed.rs)
checks both successors against the same input cut, including attempts
cancelled after the computation. See [mixed state execution](STATE_OPERATORS.md#mixed-state-in-one-graph)
for provider and rollback constraints.

## Sharing a package across execution profiles

Use `finish_component()` for current portable builders. For a native
KV graph, use the [state operators](STATE_OPERATORS.md) contract. Project
state to tensor ports only where needed. Rebind the projected ports using
the lowering map before packaging a separate tensor export.

`ComponentArtifact::kv_feedback()` resolves the final input/output IDs and
per-layer capacities from bounded append declarations or the fixed
sequence extent of indexed replacement banks. It pairs Key and
Value by role within a layer, independent of declaration order. Use
`kv_plan()` for structural recognition. A miss leaves the portable graph
available to ordinary tensor consumers. The returned
IDs are local to that graph and must be resolved again after a reload.

Validate each graph independently even when the external weight ranges
are identical. The package test reopens a portable graph after deleting
the original checkpoint and uses separate sessions for its two steps.
A provider can still make its own packed copy.

Applications may serialize an array of `onnx_model_package::PreparedArtifact`
as `executor_info.nxrt.prepared_v1`. For a ZIP distribution, [repack all
warmed profiles together](../genai/MODEL_PACKAGE.md#repacking-after-warmup)
to copy the portable weights once. For both directory and ZIP packages,
[`open_package_graph_with_artifacts`](../genai/MODEL_PACKAGE.md#44-session-loading)
binds the source and retains the selected variant for deferred payload reads. The host independently establishes the following identities
from the admitted graph and live target.

The [packaged EPContext resolver](../genai/MODEL_PACKAGE.md#binding-embedded-epcontext-wrappers)
combines the host's `PreparedProfile` with the effective stage's graph and
weight identities. The serialized target is flat.

|PreparedTarget fields|What must agree|
|---|---|
|graph, weights, semantics|Content identities for this computation, its exact weight set and its semantic contract|
|provider_abi, compiler_abi, runtime_abi, device|Provider and compiler revisions, runtime ABI and device requirements|
|precision, shape, capacity, options|Numeric mode, shape profile, bounds and all other compilation options|

Use canonical versioned identities. Empty values are invalid and matching is
exact. For a dimension without restrictions supply an explicit profile identity.
The package library never infers compatibility from filenames or a provider name.

- `Absent` and `Incompatible` leave the ordinary graph available for runtime
  planning. A missing file belonging to a different profile is never opened.
- A matched file is read under the package path policy and caller byte budget.
  The caller approves the exact bytes for the independently derived target.
  Authentication and permission to load executable code belong to the host.
  An index entry cannot grant either. Load the returned bytes, without
  reopening a filename. An ambiguous, missing, oversized or rejected matched
  artifact is an error.
- Full directory package validation checks every indexed file. It cannot verify whether
  binary contents are suitable for a device. Default execution does not
  load prepared files. This API provides optional admission and fallback.
  Export and execution of native binaries belong to their providers.

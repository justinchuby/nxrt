# nxrt

[![PyPI: nxrt](https://img.shields.io/pypi/v/nxrt?include_prereleases=true&label=PyPI%20nxrt)](https://pypi.org/project/nxrt/)
[![PyPI: nxrt-server](https://img.shields.io/pypi/v/nxrt-server?include_prereleases=true&label=PyPI%20nxrt-server)](https://pypi.org/project/nxrt-server/)

NXRT is the neXt RunTime

**An end-to-end inference stack in Rust, from model import to serving.**

nxrt brings model preparation, ONNX graph execution, workflow orchestration,
and deployment into one stack. Run a single ONNX graph directly or compose
multiple models with typed inputs, outputs, and state. The same runtime supports
workloads such as embeddings, speech recognition, and generative AI through
CPU, CUDA, and plugin execution providers.

The `nxrt` package provides Python bindings; `nxrt-server` installs the `nxrt`
CLI and HTTP server. The badges show versions published on PyPI, not the
version on `main`. Rust runtime crates use `nxrt` and `nxrt-*`; standalone ONNX
tooling uses `onnx-*`.

> **Pre-release:** APIs and model contracts are evolving. Support depends on
> the model's operators, metadata, data types, and selected execution provider.
> See the capability and compatibility documents below for specific limits.

## What you can do

- **Run models locally.** Execute an ONNX graph through a native session,
  import supported PyTorch or GGUF models, or use a prepared model package.
- **Serve applications.** Use OpenAI-compatible HTTP endpoints, streaming,
  tool calling, structured output, and persistent sessions. An embedded
  Llama Chat frontend provides browser chat.
- **Compose model workflows.** Metadata binds components and declares control
  flow, state, and semantic inputs and outputs for text, vision, audio, and
  image-generation workflows.
- **Control generation.** Use sampling, JSON Schema/regex/grammar constraints,
  prefix reuse, and speculative decoding where the model contract supports it.
- **Extend execution.** Implement execution providers and graph fusions against
  the runtime's IR and plugin interfaces, with explicit capability checks.

The native backend is the default. ONNX Runtime is an optional reference
backend, rather than a requirement for native inference.

## Loading ONNX files

Deploy binary `model.onnx` by default. Prefer `model.onnx.textproto` for
reviewable edits. Native sessions, the Engine and CLI, and
`onnx_std.load_model("model.onnx.json")` also read
[standard ProtoJSON](https://protobuf.dev/programming-guides/json/).
Use a path to resolve external weights relative to the graph file or package
member. Conversion stays in memory. Untagged byte inputs remain binary.

Explicit workflow or manifest selections win. Flat directory discovery prefers
a decoder named `decoder.onnx` (including its textual variants). For the same
basename, binary wins over TextProto, then ProtoJSON. A directory with several
unrelated graphs needs an explicit selection. Suffix matching ignores ASCII
case. Only the compound `.onnx.json` suffix selects JSON. A malformed document
fails without binary fallback.

Standalone `nxrt-loader` builds opt in with the `protojson` Cargo feature.
Without it, JSON paths report how to enable support. `onnx-std` enables it
for its consumers. Textual input defaults to 64 MiB and a nesting depth of
64 under `OnnxLoadLimits`. Decoded protobuf, inline weights, node and item
limits still apply. For larger models use binary ONNX with external data.

## Importing a model

Import a PyTorch Export archive, a supported local Transformers checkpoint,
a GGUF decoder or a Diffusers pipeline. The output filename selects the
encoding. A new package directory defaults to binary.

```sh
nxrt import ./checkpoint -o ./checkpoint/model.onnx.json
nxrt import ./checkpoint --package assistant.nxrtpackage
nxrt import ./checkpoint --package-dir model-package --model-format textproto
nxrt pack model-package -o assistant-text.nxrtpackage
nxrt import model.gguf -o decoder.onnx
nxrt import ./pipeline --package-dir image-pipeline --latent-height 64 --latent-width 64 --steps 20 --guidance-scale 7.5
nxrt import model.gguf --package-dir graph-only --exclude-weights
nxrt import model.gguf --package-dir gguf-package --model-format json
nxrt import model.pt2 -o decoder.onnx
nxrt import model.pt2 -o decoder.onnx.textproto
nxrt import model.pt2 -o decoder.onnx.json --metadata-out inference_metadata.json
nxrt import model.pt2 --package-dir exported --model-format json
```

For [Transformers checkpoints](crates/onnx-transformers-importer/README.md),
pass the directory containing `config.json`. The importer reads `model_type`
to select the graph. Save a loose graph beside the checkpoint to reference
the original SafeTensors.
For [GGUF decoders](crates/onnx-gguf-importer/README.md), pass a `.gguf` file
or any canonically numbered member of a complete split set. Save a loose graph
beside the source. Packed weights retain their original byte ranges. The writer
includes ONNX function bodies for supported GGUF operators. Other operators
still require runtime support.

For [Diffusers](crates/onnx-diffusers-importer/README.md), pass the directory
containing `model_index.json`. Multi-graph pipelines require either `--package` or `--package-dir`, plus
`--latent-height`, `--latent-width` and `--steps`. Use `--batch` (default 1)
and `--guidance-scale` as needed. FLUX also requires `--t5-tokens`.
For guided profiles, `--guidance-scale` sets an overridable FP32 scalar
workflow input named `guidance_scale`. Batch, geometry, steps and FLUX
token length are fixed for this export profile.
The package includes tokenizer assets. Supply a text prompt or padded token IDs
and FP32 noise at execution. With `--exclude-weights`, bind the original SafeTensors
shards separately for each graph, since component tensor names can overlap.

Directory packages own independent copies of the weight files. On macOS,
the writer tries a copy-on-write clone on supported APFS volumes and falls
back to a regular copy when cloning is unavailable. No hard links or symlinks
are needed.

Use `--exclude-weights` for a loose graph or package that will receive its
GGUF or SafeTensors files at load time. External initializers retain their
names, types and shapes without paths, offsets or payloads. Graph constants
stay inline. This option does not apply to PT2. A package exported this way
cannot run on its own. Bind the graph explicitly in Native.

```rust,ignore
let session = nxrt_session::InferenceSession::builder()
    .model("graph-only/portable/model.onnx")
    .keyed_weight_file(nxrt_loader::KeyedWeightFile::gguf("model.gguf"))
    .build()?;
```

For SafeTensors, supply each shard via `KeyedWeightFile::safetensors`. For
split GGUF, supply all entries from `AdmittedGgufGroup::keyed_files()` to
retain the validated group encoding. Keep the files immutable while mapped.

Decoder workflows use `eos_token_id` from `config.json` for Transformers
and embedded tokenizer metadata for GGUF.
A loose graph without workflow metadata needs no tokenizer facts. Decoder exports omit tokenizer files and chat templates. Imports admit up to 1 TiB
of aggregate mapped checkpoint files per job.

Choose `binary`, `textproto` or `json` with `--model-format` for a package.
The manifest selects the entry graph in `portable/`. The workflow in
`portable/inference_metadata.json` references each graph in the chosen format. Use an unused
directory. For a loose file keep the optional metadata sidecar beside the graph.
The standalone `onnx-torch-importer convert` command accepts the same options.

Rust `nxrt_loader::write_model` and Rust/Python `onnx_std.save_model` use the
same filename rules as loading. To retain mapped SafeTensors ranges during
graph export, use `ModelFormat::encode_with_external_data` with the original
backing paths and their package-relative locations. The caller supplies those
files at the declared locations. PT2 conversion embeds its own initializers.

## Quick start

### Install

On CPython 3.10+, install the CLI and HTTP server if PyPI has a
[wheel for your platform](https://pypi.org/project/nxrt-server/#files):

```bash
python -m pip install --pre nxrt-server
nxrt version
```

If there is no wheel for your platform, build from source using [Bazelisk](bazel/README.md)
and the repository's pinned Rust toolchain. Native dependencies and binding generation may need
a C compiler and libclang. The CPU EP uses Rust for
[`RegexFullMatch`](crates/nxrt-ep-cpu/src/kernels/text.rs) and requires no C++ compiler of its own.
Drift and C++ conformance tools use C++20.

```bash
git clone --recurse-submodules https://github.com/justinchuby/nxrt.git
cd nxrt
bazelisk build -c opt //:nxrt
./bazel-bin/nxrt version
```

For Windows, see the [MSVC setup](bazel/README.md#windows).
Cargo remains supported with `cargo build --release --locked -p nxrt-cli --bin nxrt`.

The default CLI build enables native CPU execution. Native CUDA requires the
`native-cuda` build feature and its build prerequisites; installing an ORT CUDA
extra does not enable nxrt's CUDA kernels. See [build features](docs/architecture/build-features.md).

For Python inference, eager operations, and local generation, install `nxrt`:

```bash
python -m pip install --pre nxrt
```

For example, generate text from a local model package:

```python
from nxrt.genai import Engine
engine = Engine.from_dir("path/to/model_dir")
print(engine.generate("Hello", max_tokens=64).text)
```

See the [Python bindings guide](crates/nxrt-python/README.md) for more examples.

### Choose a model

Use a local model package containing its artifacts, tokenizer, and inference
metadata. Metadata describes the workflow and port roles; a model name alone
does not establish compatibility.

- [Model packages](docs/genai/MODEL_PACKAGE.md): package layout and loading.
- [Run a stateful model](docs/state/STATEFUL_INFERENCE.md) with a bare graph, shared slots or a package. Try the [streaming sum](docs/state/STATEFUL_INFERENCE.md#run-a-streaming-sum) on CPU with `cargo run -p nxrt-engine --example streaming_sum`.
- [Save and resume a workflow session](docs/genai/WORKFLOW_CHECKPOINTS.md) with a runnable Rust example.
- [Inference metadata](docs/architecture/INFERENCE_METADATA.md) and [target specification](specs/INFERENCE_METADATA.md) · [v2 reference](specs/INFERENCE_METADATA_V2.md).
- [Examples](examples/README.md): package and workflow examples.
- [Bare GGUF import](docs/genai/BARE_GGUF_IMPORT.md): supported direct-import behavior
  and limitations. This path currently targets native CPU execution.

The commands below use `./models/my-model` as a placeholder for a compatible
local package. It is not a Hugging Face repository ID.

### Generate text

```bash
nxrt show ./models/my-model
nxrt generate ./models/my-model \
  --max-new-tokens 128 --temperature 0 --stream \
  "Explain how a hash table works."
```

The CLI applies the package's chat template. `--temperature 0` selects greedy
generation; a positive temperature enables sampling. Generated text goes to
stdout and diagnostics go to stderr.

Use `--cpu-cores 8` to limit native CPU decode workers on a shared machine.
This controls decode workers, not the entire process's CPU usage.

### Start browser chat and the API

```bash
nxrt serve ./models/my-model \
  --model-id local-model --addr 127.0.0.1:8080
```

Open **http://127.0.0.1:8080/** for the embedded chat UI. No Node.js installation
or frontend build is required at runtime.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local-model",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 128,
    "stream": false
  }'
```

Clients can use `http://127.0.0.1:8080/v1` as their base URL. API compatibility
is endpoint- and capability-specific; see the [endpoint matrix](docs/server/LLAMA_CPP_ENDPOINT_MATRIX.md)
and [compatibility guide](docs/server/LLAMA_CPP_COMPATIBILITY.md).

The server binds to loopback by default. Configure authentication with
`--api-key-file` and appropriate transport/access controls before exposing it
to other machines. Tool calls are returned to the client; the client executes
those tools.

## Models and execution

Model behavior comes from graph semantics and explicit metadata. Loading a
model does not imply that every execution provider supports every operation,
quantization format, dynamic shape, or control-flow pattern.

| Execution path | Purpose | Details |
| --- | --- | --- |
| Native CPU | Default local execution | Portable execution with architecture-specific fast paths where supported. |
| Native CUDA | nxrt GPU execution | Build with `--features native-cuda`; requires compatible NVIDIA hardware and runtime support. |
| Plugin EPs | External execution providers | Availability depends on the plugin's ABI, capabilities, and platform. |
| ONNX Runtime | Reference execution and comparison | Use the dedicated ORT differential tests in nxrt-engine. |

See the [CLI guide](crates/nxrt-cli/README.md).

On Apple Silicon, build the [MLX execution provider for NXRT Native](crates/nxrt-ep-mlx/README.md)
from this workspace. It uses the patched MLX SDK and the Metal GPU.

Images, audio, speech synthesis, and diffusion require packages that declare
the corresponding workflow and preprocessing contracts. An arbitrary text
model cannot accept those inputs simply because an endpoint exists. See
[transcription](docs/server/TRANSCRIPTION.md), [workflow components](docs/genai/WORKFLOW_POLICY_COMPONENTS.md),
and [ComfyUI import](docs/genai/COMFYUI_IMPORT.md).

## How it fits together

```text
CLI / HTTP API / Rust libraries
              |
Generation, templates, constraints, scheduling
              |
Metadata-defined workflows and model components
              |
Native sessions: graph IR, optimization, EP claim/compile
              |
CPU / CUDA / plugin execution providers
```

The optional ORT backend provides a separate reference execution path.

The runtime passes graph structure to execution providers so they can claim
supported regions and apply structural fusions. Device placement and
unsupported cases follow explicit capabilities rather than model-name guesses.
State, backing storage, and asynchronous completion retain their actual owners.
Resource limits guard admission and major allocations; they do not claim a
hard process RSS ceiling.

| Area | Source |
| --- | --- |
| Graph representation, loading, optimization | `crates/nxrt-ir`, `nxrt-loader`, `nxrt-optimizer` |
| Sessions and execution providers | `crates/nxrt-session`, `nxrt-ep-*` |
| Memory and resource control | `crates/nxrt-memory`, `nxrt-memory-*` |
| Model construction | `crates/nxrt-mobius` |
| GGUF model frontend | `crates/onnx-gguf-importer` |
| Generation and workflows | `crates/nxrt-engine`, `nxrt-metadata` |
| KV storage and scheduling | `crates/nxrt-kv`, `nxrt-scheduler` |
| [Rust serving API](docs/server/RUST_SERVING.md) | `nxrt-serving`, `nxrt` with feature `serving` |
| CLI and HTTP serving | `crates/nxrt-cli`, `nxrt-server` |

## Documentation and development

Build [native releases](docs/server/NATIVE_RELEASES.md) for API-only serving, browser chat or the full CLI.

Build a [custom Rust server](docs/server/RUST_SERVING.md) with the same generation and continuous batching APIs as `nxrt-server`.

Start with the [documentation index](docs/README.md), [server routes](docs/server/README.md),
[model guides](docs/genai/README.md) or [state guide](docs/state/README.md). Design documents can
include proposed work; use implementation notes, tests, and dated validation
records to establish what a particular revision supports.

- [White paper · Designing for continuous optimization](docs/whitepaper/README.md).
- [Runtime architecture and design principles](docs/architecture/RUNTIME_ARCHITECTURE.md) and [inference contracts](docs/architecture/DESIGN.md).
- [Crate boundaries and inventory](docs/architecture/CRATE_BOUNDARIES.md).
- [Execution-provider conformance](docs/execution/EP_CONFORMANCE.md) and [claim diagnostics](docs/execution/EP_CLAIM_DIAGNOSTICS.md).
- [Resource-limit principles](docs/architecture/RESOURCE_LIMITS.md) and [memory architecture](docs/memory/MEMORY_ARCHITECTURE.md).
- [Quantization and MoE](docs/quantization/MOE_SUPPORT.md).
- [Examples and fixtures](examples/README.md).

Contributors and AI agents must read [RULES.md](RULES.md). Changes should
include relevant validation; performance results need a stated model,
hardware, backend, and measurement conditions.

The default [Bazel development build](bazel/README.md) shares a bounded disk
cache across worktrees. Run `bazelisk build //:nxrt` for the CLI or
`bazelisk test //...` for workspace builds and the generated Cargo tests.
Cargo remains the workflow for releases, other feature combinations, doctests,
clippy and Miri.

For a focused runtime development check:

```bash
bazelisk test //:nxrt-ir-test
cargo fmt --all -- --check
```

Use the checks appropriate to the crates and features you change. The
[CI workflow](.github/workflows/ci.yml) defines the broader platform and
configuration matrix.

## License

[MIT](LICENSE).

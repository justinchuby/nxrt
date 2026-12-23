# Reproduce the authored AMD Engine fixture

The CPU-only exporter uses the same pinned Qwen2.5-0.5B Q4_K_M graph as the
strict retained Session test. It keeps the original mask, hidden output, and
indexed logits, applies the standard FP16 cache storage specialization, then
loads the exported package with the Native CPU Engine. The result has 635
nodes, 52 inputs and 50 outputs, including 48 typed FP16 KV input/output pairs.
No model binaries are checked in.

From the repository root, with an empty scratch directory:

```sh
scratch=$(mktemp -d)
export QWEN_AMD_GGUF="$scratch/qwen2.5-0.5b-instruct-q4_k_m.gguf"
export QWEN_AMD_AUTHORED_PACKAGE="$scratch/package"
mkdir "$QWEN_AMD_AUTHORED_PACKAGE"
curl -fL 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf' \
  -o "$QWEN_AMD_GGUF"
curl -fL 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer.json' \
  -o "$QWEN_AMD_AUTHORED_PACKAGE/tokenizer.json"
cargo test --locked --release -p nxrt-engine --test authored_amd_qwen_package \
  -- export_original_qwen_as_authored_engine_package --ignored --exact --nocapture
```

The exporter verifies both source hashes. The qualified ONNX and metadata
SHA-256 digests were `f80504bf86593fda0a8af34cdee0a67b030c26d4c7cbc58a4545a48030230c23`
and `700367d463ed4be5218314420f2d3e3897567d604b05cf5446e6598e7854b531`,
respectively.

For Engine acceptance, use Linux with an available gfx942 GPU, ROCm/HIPRTC,
and the AMD plugin built from the same checkout. Queue the build and run
under the host lock on a shared machine.

```sh
export CARGO_TARGET_DIR="$scratch/target"
cargo build --locked --release -p nxrt-ep-amdgpu
cargo test --locked --release -p nxrt-engine --lib --no-run \
  --message-format=json > "$scratch/engine-build.json"
probe=$(python3 -c 'import json,sys
with open(sys.argv[1]) as f:
    probe, = [r["executable"] for r in map(json.loads, f)
              if r.get("executable") and r["target"]["name"] == "nxrt_engine"]
print(probe)' "$scratch/engine-build.json")
cp "$CARGO_TARGET_DIR/release/libnxrt_ep_amdgpu.so" "$(dirname "$probe")/"
"$probe" --ignored --exact --nocapture \
  engine::runtime::tests::authored_amd_buffered_turn_chunks_continues_and_rolls_back
```

The bare-GGUF qualification uses the same original checkpoint and plugin
but calls `Engine::prepare_gguf_source` and `Engine::from_prepared` directly.
It does not use or export an authored ONNX package:

```sh
"$probe" --ignored --exact --nocapture \
  engine::runtime::tests::bare_gguf_retained_amd_named_turn_chunks_continues_and_rolls_back
```

For programmatic bare-GGUF preparation, use the canonical absolute path in
the trusted plugin spec, symbolic geometry with the standard plugin factory,
FP16 K/V, and an explicit positive device byte ceiling. The Engine load may
inherit the prepared device or request the same spec and ceiling explicitly.

## SmolLM2 Q8_0 bare-GGUF replay

Use the [pinned SmolLM2-135M-Instruct Q8_0 checkpoint](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf).
The checkpoint carries its own tokenizer; no authored ONNX package is needed.
The driverless test checks import, strict AMD preparation, and the original
graph's 60 FP16 K/V pairs without loading HIP.

```sh
export SMOLLM2_AMD_GGUF="$scratch/SmolLM2-135M-Instruct-Q8_0.gguf"
curl -fL 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf' \
  -o "$SMOLLM2_AMD_GGUF"
printf '%s  %s\n' 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83 \
  "$SMOLLM2_AMD_GGUF" | sha256sum --check
cargo test --locked --release -p nxrt-engine --lib \
  -- engine::runtime::tests::amd_dense_coverage::smollm2_q8_bare_retained_amd_preparation \
  --ignored --exact --nocapture
```

For the engine test, build and stage the same AMD plugin and test executable
as above. Use the same `SMOLLM2_AMD_GGUF` and run the test under the queue
and host lock on a shared gfx942 machine. It checks strict Device compile,
CPU token/logprob agreement, and a different continuation after cancellation.

```sh
"$probe" --ignored --exact --nocapture \
  engine::runtime::tests::amd_dense_coverage::smollm2_q8_bare_retained_amd_named_turns
```

# Mobius Rust authoring conformance

The two independent authoring crates use the same public APIs available to an
application:

- `author` composes a new gated residual topology with `Module`, selects it
  through the optional host, and lowers a custom PT2 tensor op to standard
  ONNX. It also checks dispatch, cancellation, limits, missing owners and
  required semantic rejection. A second example builds one graph, writes
  the opt-in pkg.nxrt.state v1 variant, then consumes the same component
  with `expand_kv()` to emit portable ONNX without a second forward.
- `checkpoint` registers its own manifest convention and Transformers config
  resolver. It reuses the built-in typed dense model over admitted SafeTensors.
  The result keeps its original owner after the host is dropped.
  A second model combines text embeddings with per-token audio features,
  calls the public `DenseForward` with a declared KV pair and exports the
  resulting opset-29 graph with the original SafeTensors file.

The `native` reader is a separate crate with **no** dependency on either
author, Mobius, Torch, Transformers, or ORT. It opens the stateless ONNX
outputs and the checkpoint graph with its package-local original SafeTensors
bytes, after the source directory has been deleted. It compares all three
Native CPU results to scalar formulas. For the audio-conditioned decoder it
compares split and single-pass logits and checks both KV tensors against
the exact expected features. The reader supplies the explicit feedback
tensors directly. Another test uses the public loader and session APIs to
hand the portable result to the guarded variant after dropping the producer.
It checks both KV outputs and rejects a third token past capacity. The
examples need no tokenizer or runtime plugin.

## Run against release archives without publishing

1. Prepare reviewed `.crate` archives with `cargo package --locked --no-verify`
   for the frontend/construction/runtime packages and their workspace release
   dependencies. Cargo must prepare them together where a dependency version
   is not yet on crates.io. The dependency-first release list is
   [`scripts/crates-io-order.txt`](../../scripts/crates-io-order.txt). Do not
   use a stale `target/package` directory from another revision.
2. Queue the following command using your shared workload queue with a finite
   process-tree timeout. Use a short new output directory outside the checkout.

   ```text
   python scripts/verify_mobius_registry.py --packages PATH_TO_PACKAGE_DIR --output NEW_OUTPUT_DIR --jobs 2
   ```

The harness serves supplied archives with exact checksums over a temporary
loopback sparse registry. Each example is copied to a fresh standalone Cargo
workspace with its own lockfile. It rejects path/git and replacement sources
for workspace packages, runtime/EP dependencies in the authoring examples, and importer/ORT
dependencies in the execution-only example. Cargo tests run locked and offline
after resolution. A success receipt requires exactly **6 authoring**, **3
checkpoint**, and **4 Native** tests with zero ignored. `--construction-only`
skips the separate Native reader; it is not evidence of runtime execution.

If direct crates.io downloads are unavailable, pass `--external-index
https://approved-mirror.example/index/` with your approved HTTPS sparse index.
Only third-party crates.io dependencies use that mirror. Workspace packages
still require exact registry archives and lockfile checksums from localhost;
the receipt records both registry identities and the Rust toolchain.

This is a source compatibility example for `0.1.0-dev.9`; internal packages
should be kept at the same prerelease revision. There is no binary plugin
interface. See the [authoring guide](../../docs/architecture/MOBIUS_MODELING.md)
for supported combinations and security boundaries.

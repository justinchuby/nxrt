# Native releases

Run the release helper from the workspace root with Python 3.10+ and a native
Rust toolchain. It builds one Cargo package at a time with the locked release
profile. The API and browser variants use the same server executable name, so
give them separate output directories when distributing both.

```sh
python3 scripts/package_native.py --build api --out dist/api
python3 scripts/package_native.py --build server --out dist/server
python3 scripts/package_native.py --build cli --out dist/cli
```

| Variant | Executable | Metrics | Browser UI | Import commands |
| --- | --- | --- | --- | --- |
| api | nxrt-server | yes | no | no |
| server | nxrt-server | yes | yes | no |
| cli | nxrt | yes | yes | yes |

Run `nxrt-server MODEL` with the same deployment options as `nxrt serve MODEL`.
The API variant selects `-p nxrt-server --bin nxrt-server --no-default-features --features metrics`.
Omit metrics in a direct Cargo build if the deployment does not need it.
Cargo combines features across selected roots. Building the entire workspace can
turn UI or decoder support back on.

The default `web-ui` feature stores one gzip stream per vendored file at build
time. Requests accepting gzip get the static stream. Other supported requests
get the original bytes. With the feature disabled, the build skips UI assets
and authentication grants no public asset exceptions.

## Symbols and packaging

The helper archives exact unstripped originals under `target/native-symbols/<variant>/<sha256>`
(or `--symbols DIR`) and strips only a staged copy. The digest identifies the unstripped input. Keep the
printed archive path with each release. Plain Cargo release
builds retain symbols. macOS staging applies an ad hoc signature, so apply
distribution signing afterward. Linux uses `strip --strip-unneeded`. MSVC
keeps debug information in separate PDBs when available. These archives preserve
the input's symbols. They cannot add source line information to a build made
without debug information.

For native plugins or a C ABI library pass the built filenames instead of
`--build`. The CPU, CUDA and Drift wheel builders also strip their own plugin
copies and leave their original build products intact. External backend libraries
and notices are packaged separately.

## Optional host image decoding

Drift and MLX include the ONNX ImageDecoder by default. For a deployment where
another provider covers that op or the graph does not need it, build separately
with the following commands on the corresponding supported host.

```sh
cargo build --locked --release -p nxrt-ep-drift --lib --no-default-features --features bundle-runtime
cargo build --locked --release -p nxrt-ep-mlx --lib --no-default-features
python3 scripts/package_native.py --out dist/plugins target/release/libnxrt_ep_mlx.dylib
```

The last command illustrates staging a macOS MLX plugin. Supply the actual
path for a custom Cargo target directory. Retain Drift's matching backend or
MLX's runtime libraries alongside the plugin as usual. Enable `image-decoder`
to restore the host implementation and registration. A provider built without
it declines the node even if another dependency enables the shared decoder.

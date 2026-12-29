# Native SDK bridge

Swift and JNI consume the same [C header](../../crates/nxrt-capi/include/nxrt.h).
The Rust implementation lives in [nxrt-capi](../../crates/nxrt-capi/src/lib.rs).
This layer accepts local ONNX paths and named tensor inputs. It does not
download models or implement a generation loop.

Run the host packaging check from the repository root with Cargo and a C11 compiler.

```sh
mobile/native/smoke.sh
```

The check builds the static archive, links a C executable and runs a tiny
opset 29 ReLU fixture through Native CPU. It checks option validation,
recovery after a rejected output name, copied input bytes and output lifetime
after session teardown. Swift and Android tests can use the same
[model](relu.onnx.textproto) with FLOAT input `X` of shape `[1, 4]` containing
`[-1, 0, 2, 3]`. Output `Y` has the same type and shape and contains
`[0, 0, 2, 3]`.

## Packaging

Build only the archive required by the platform wrapper. With the platform
toolchain and Rust target installed, run the following from the repository
root, setting `TARGET` to the Rust triple.

```sh
cargo rustc --locked -p nxrt-capi --lib --crate-type staticlib --release --target "$TARGET"
```

Link `target/$TARGET/release/libnxrt_capi.a` once per app image or JNI library.
Cargo's `--crate-type` override keeps normal Rust consumers on the workspace
library target. A host smoke pass checks C linkage and numerical behavior.
Run the corresponding SDK tests on device to verify platform packaging,
runtime availability and actual execution.

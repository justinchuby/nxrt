# NXRT plugin ABI

NXRT maintains the Rust declarations in [src/wire.rs](src/wire.rs).
Hosts and providers share these types directly. Building this crate needs
only Rust. It has no build script, header search, native library or loader.
The wire names retain the public plugin ABI. The safe provider interfaces
live in [nxrt-ep-api](../nxrt-ep-api).

The initial snapshot derives from Microsoft's ONNX Runtime 1.32.0,
API 32. See [the license](LICENSE-ONNXRUNTIME) and
[header provenance](../nxrt-ort-sys/third_party/onnxruntime/README.md).
Paths use UTF-16 on Windows. Non-negative C enums use signed int on MSVC.
The checked-in size, alignment and field offset checks cover 64-bit layouts.

## Check or upgrade

Run `bash scripts/check_plugin_abi.sh` from the repository root on 64-bit
Linux or macOS with libclang and rustfmt. Only this comparison tool
needs bindgen for the plugin ABI. It prints a unified diff and leaves the
source tree untouched.

For a version upgrade, update the official headers, provenance, reference
artifacts and release pin together. Inspect the diff before editing the Rust
source. Verify table prefixes, calling conventions, path types, discriminants
and the minimum API version at each new slot. Run the comparison again and
exercise the reference loader and real plugin tests on supported platforms.

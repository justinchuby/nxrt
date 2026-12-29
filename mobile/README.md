# NXRT Mobile

Track delivery in [#6381](https://github.com/justinchuby/nxrt/issues/6381).
The first clients use the in-process Native CPU runtime and a shared
[ONNX ReLU fixture](native/relu.onnx.textproto). Run them offline, adjust
the four inputs and compare each result with max(0, input).

| Consumer | Build and test |
| --- | --- |
| C | [Build an archive and check the C ABI](native/README.md) |
| Swift | [Build the XCFramework, test Swift and open the SwiftUI app](apple/README.md) |
| Kotlin | [Check JNI on a host JVM, build the AAR and install the Compose app](android/README.md) |

The SDK accepts local ONNX paths and named dense tensors. Model assets remain
the caller's responsibility. The examples use one small, self-contained graph.
The apps do not yet install Hub repositories, invoke managed workflows from
`.nxrtpackage` archives or stream text. These require separate capabilities
above Session. Track them in [SDK](https://github.com/justinchuby/nxrt/issues/6383),
[Hub](https://github.com/justinchuby/nxrt/issues/6384) and
[Playground](https://github.com/justinchuby/nxrt/issues/6386).

## Validation

Run the host checks first, then build the device targets. Verify that both apps
map X = [-1, 0, 2, 3] to Y = [0, 0, 2, 3] on the actual device. Test changing
an input, repeating inference and leaving the screen during execution.
Record OS, hardware, build configuration, package size and observed result.
A host pass or unsigned device build alone does not verify device execution.

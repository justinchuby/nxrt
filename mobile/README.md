# NXRT Mobile

Track delivery in [#6381](https://github.com/justinchuby/nxrt/issues/6381).
Both Playground apps use the public, in-process Native CPU session. The base
SDK has no network dependency.

| Consumer | Build and test |
| --- | --- |
| C | [Build an archive and check the C ABI](native/README.md) |
| Swift | [Build the XCFramework, test Swift and open the SwiftUI app](apple/README.md) |
| Kotlin | [Check JNI on a host JVM, build the AAR and install the Compose app](android/README.md) |

## Try Playground

1. **Digits** uses a [pinned MNIST model](https://huggingface.co/onnxmodelzoo/mnist-12/tree/1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5)
   from Hugging Face. Check the repository, license and download size.
   Draw a digit in the center and tap **Download from Hugging Face**.
   The app verifies the byte count and SHA-256 in the [bundled descriptor](catalog/mnist.json)
   before publishing the file. No drawing is sent to the network.
2. Tap **Recognize**. A three-pixel-wide vertical stroke centered in the
   28 × 28 grid should give 1. Restart in airplane mode and try another digit.
   Delete the model to return to the download screen.
3. **Tensor Lab** runs a [bundled ReLU graph](native/relu.onnx.textproto)
   without a download. Verify X = [-1, 0, 2, 3] produces Y = [0, 0, 2, 3].
   Change a slider and run again.

The curated example loads one tiny, self-contained ONNX file. The descriptor
is trusted application data. It supplies the revision, hash and typed example's
port names. Do not use the in-memory sample download for large files or remote
descriptors. Repository search, arbitrary model installs, managed workflows from
`.nxrtpackage` archives and text streaming have separate integration work in
[SDK](https://github.com/justinchuby/nxrt/issues/6383),
[Hub](https://github.com/justinchuby/nxrt/issues/6384) and
[Playground](https://github.com/justinchuby/nxrt/issues/6386).

## Validation

Run host checks first, then build device targets. Test repeat inference,
missing files, relaunch and leaving the screen during execution. Record OS,
hardware, configuration, artifact size and observed result. A host pass or
unsigned device build alone does not verify device execution.

# onnx-std

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Pure-Rust ONNX standard library: ONNX model I/O, textual/textproto/JSON codecs, extensible schema/spec validation, and transactional opset conversion for `ai.onnx` and `ai.onnx.ml` built on `nxrt-ir`.

## Does not own
- Runtime execution, EP kernels, or GenAI serving/generation logic.

## Dependency boundary
- ONNX spec/tooling layer; depends downward on `nxrt-ir` and `nxrt-loader`. Must not depend on `nxrt-session`, EPs, or `onnx-genai-*`.

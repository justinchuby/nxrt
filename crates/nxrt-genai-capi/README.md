# nxrt-genai-capi

A C ABI over `nxrt-engine`, focused on the **pluggable sampler** seam: C /
C++ / Python (ctypes/cffi) code can supply its own token sampler and drive
generation with it.

The Rust generation loop still runs the full logit-processor chain configured on
the request — temperature, top-k / top-p, min-p, repetition / frequency /
presence penalties, and constraints — exactly as onnxruntime-genai layers those
filters. Your sampler only replaces the **terminal token selection** (the pick
that would otherwise be greedy argmax or categorical sampling).

## Surface

See [`include/onnx_genai.h`](include/onnx_genai.h) for the full API.
Run `python3 scripts/generate_capi.py` at the repository root after changing Rust
declarations. CI checks the header and the compiled library's exported symbols.

| Function | Purpose |
| --- | --- |
| `oge_sampler_new` / `oge_sampler_free` | build/destroy a foreign sampler from an `OgeSamplerVTable` |
| `oge_engine_load` / `oge_engine_free` | load/free a model directory |
| `oge_engine_generate` | generate with the engine's default sampler |
| `oge_engine_generate_with_sampler` | generate with your sampler (consumes it) |
| `oge_string_free` | free any `char*` this library returns |
| `oge_last_error` | thread-local message for the last failure |

An `OgeSamplerVTable` is a `user_data` pointer, a required `sample` callback, an
optional `name`, and an optional `free` destructor for `user_data`:

```c
uint32_t my_sample(void *user_data, const float *logits, size_t logits_len,
                   const uint32_t *generated, size_t generated_len, size_t step);
```

`logits` are the post-processor scores for the step (length == vocabulary size;
filtered-out tokens are `-inf`). Return an index below `logits_len`.
An out-of-range result fails the turn. The engine rolls back its state.
Any external side effects of earlier callback invocations belong to the caller.

Native decoder generation supplies host logits and bypasses device token
selection and speculative proposals for a custom sampler. A workflow with
its own graph-defined sampling step cannot accept a replacement callback.

## Build

```sh
cargo build -p nxrt-genai-capi --release          # CPU
```

This produces a `cdylib` and `staticlib` (plus a Rust `lib`) in `target/`. See
[`examples/custom_sampler.c`](examples/custom_sampler.c) for a complete C program
that implements an argmax sampler on the C side and runs generation with it.

## Safety

- Fallible functions return `NULL` on failure; read `oge_last_error()`.
- Handles are freed exactly once by their `*_free` (all NULL-tolerant).
- No panic crosses the FFI boundary (every body is `catch_unwind`-guarded).
- The `ForeignSampler` adapter (Rust side) implements `nxrt_engine::Sampler`,
  so it is unit-tested through real `extern "C"` callbacks without a model.

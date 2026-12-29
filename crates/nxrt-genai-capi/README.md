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
| `oge_engine_load` / `oge_engine_free` | load/free a decoder directory or a managed text workflow |
| `oge_generation_new` / `oge_generation_free` | own one stream request |
| `oge_engine_stream` | deliver token IDs and UTF-8 fragments, then return a terminal reason |
| `oge_engine_stream_chat` | render complete text history using the loaded package and stream the reply |
| `oge_generation_cancel` | request cancellation from any thread |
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

## Streaming from a binding

Load and drive the engine on a dedicated thread. A managed `.nxrtpackage`
must declare a default text generation workflow with opaque state slots, its
tokenizer artifacts and a positive context capacity. A tensor-only archive
can be opened with the Session SDK.

For text chat, pass a UTF-8 JSON array such as
`[{"role":"user","content":"hello"}]` to `oge_engine_stream_chat`. Each call
supplies the complete history (1–4096 messages, up to 1 MiB total). Only
system, user and assistant text is supported. The admitted workflow must
provide `package.prompt_template` and a tokenizer. The template owns special
tokens and the generation prefix. Rendering is limited to 1 MiB of output
and one million VM operations. Missing templates and unsupported message
fields fail before generation. Use `oge_engine_stream` for raw prompts.

Create one request per invocation. Publish it to the cancelling thread under
a lock, then release the lock before calling `oge_engine_stream`. The prompt
and callback data stay live until the call returns. The callback receives a
borrowed UTF-8 slice, which can be empty while a character is incomplete.
Copy it before returning. Use a bounded handoff and wake blocked producers
when the consumer detaches. Return zero to stop.

Native decoding can publish committed prefixes. A transactional workflow may
deliver its tokens only after committing the entire turn. Cancellation stops
further delivery and leaves committed work intact. The return value is the
only terminal event. Copy `oge_last_error()` on that thread for
`OGE_FINISH_ERROR`. After return, unpublish the request under the same lock
and wait for outstanding cancel calls before freeing it. Serialize engine
destruction with generation. See the [C and C++ lifetime tests](../../scripts/conformance/lifecycle.c).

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

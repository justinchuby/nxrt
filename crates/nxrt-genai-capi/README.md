# nxrt-genai-capi

The mobile callback binding supplies owner-thread token delivery and
cancellation. For decoder collection, bounded streams and foreign sampling,
use the [Workflow C ABI](../nxrt-capi/include/nxrt_workflow.h) and
[custom sampler example](../nxrt-capi/examples/custom_sampler.c).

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

Generate the [header](include/onnx_genai.h) with
`python3 scripts/generate_capi.py`. Release each handle exactly once.

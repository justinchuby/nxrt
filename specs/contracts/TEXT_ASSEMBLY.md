# Text assembly

An optional application interface converts request text into one program
input. It grants no authority to execute a host step with the same name.
A client with token IDs can select the tensor program independently.

```yaml
interfaces:
  speak:
    program: render
    contract: pkg.nxrt.text.assembly@1
    parameters:
      tokens: prompt
      tokenizer: words.json
      processor: prompt.json
      add_special_tokens: true
      max_utf8_bytes: 8192
```

Both JSON files are package assets. Disable tokenizer padding and truncation.
The program takes a single required int64 input with shape [rows, sequence].
Sequence is dynamic. Rows can be dynamic or match the processor.

```json
{
  "segments": [
    {"field":"instructions"},
    {"literal":" "},
    {"field":"input","required":true,"forbidden":["<sep>"]}
  ],
  "max_input_tokens":256,
  "max_output_units":64
}
```

Concatenate segments in order. Field transforms run before nonempty and
forbidden substring checks. The byte ceiling applies to combined request
fields, each transformed field and the assembled prompt. Check the token
count after applying the explicit special token policy. Reject zero or
more than max_input_tokens. The shared processor also declares a positive
max_output_units for synthesis consumers. It does not limit tensor results
or encoded audio bytes.

By default the processor emits one row. Optional guidance_rows creates a
second row by replacing IDs in [replace_from, length − preserve_trailing)
with unconditional_token_id. Validate the range and token vocabulary.

Select the named interface with InspectedModel.resolve and prepare_text.
TextModel.encode returns the rows. For finite requests TextModel.run returns selected program
outputs. Dynamic requests supply rank-one UTF-8 uint8 tensors named input
and optionally instructions. Unknown or duplicate fields fail.

For buffered [audio](AUDIO.md), TextModel.render_audio and Model Host
PreparedModel.render_audio take an `AudioRender` request with a named
audio interface on the same program and a separate byte budget.
`AudioRender::new(input, instructions, interface, max_bytes)` supplies fields
for text assembly. `Prompt::Assembled` accepts a complete prompt instead.
Both forms enforce the byte and token limits, apply the special-token
policy and produce the same guidance layout. A supplied `max_output_units`
must be in the processor's range. A finite render invokes the whole program
once. The unit limit does not truncate the waveform. The output must be a host float32
tensor with shape [1, channels, samples]. The byte budget limits encoding
after execution. It does not roll back an already committed program.

For automatic selection, call `buffered_audio_interface(format)` on the
Rust SDK selection or Model Host selection before preparation. The selected
text program must expose exactly one matching buffered audio interface.
Pass its name to `render_audio` after preparation. An explicit name resolves
ambiguity. An interface declared on a sibling program cannot supply a format.

## Transactional outputs

The Rust SDK derives `TextInterface.publication` from the program. With
`provisional_revisions`, choose `prepare_text` and pass a `Prompt`, execution
budget, cancellation check, transaction identity and `RevisionSink` to
`TextModel::call_revising`. The finite adapter rejects this selection.
For raw [audio](AUDIO.md), use `find_audio(format, MediaDelivery::Streaming)`
before preparation and `TextModel::audio` to bind the selected encoder.
Commit all windows before irreversible playback.

For playback after a single terminal commit, `TextModel::render_pcm` stages
the selected output under the caller's event, tensor and aggregate encoded
byte limits. Each nonempty append on axis 2 yields one interleaved
`PcmWindow`. Invalid shapes, insufficient capacity or cancellation abort
the entire batch. An empty finalized response returns its format and zero
windows. The [Model Host](../../docs/server/RUST_SERVING.md#route-speech)
and both HTTP routes keep the corresponding Host capacity reserved for
the lifetime of each window.

## Independent workers

Use `Selection::text_worker_factory` to pin the product, step bindings,
tokenizer and processor once. Build each worker on its execution thread.
Workers share the resource manager and immutable weights. Each owns its
graph sessions and request state. Removing the source directory after
assembly does not require reopening the package to build a sibling.

Model Host exposes `Selected::text_workers(count)` for a nonzero count.
Each returned resident accepts an owned `AudioRender<String>`. Unloading
one worker leaves its siblings live. Host shutdown retires all of them.
The [offline assistant tests](../../crates/nxrt-serving/tests/offline_assistant.rs)
exercise concurrent calls, invalid budgets and retries.

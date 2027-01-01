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
TextModel.encode returns the rows. TextModel.run returns selected program
outputs. Dynamic requests supply rank-one UTF-8 uint8 tensors named input
and optionally instructions. Unknown or duplicate fields fail.

For buffered [audio](AUDIO.md), TextModel.render_audio and Model Host
PreparedModel.render_audio take an explicit audio interface on the same
program and a separate byte budget. The output must be a host float32
tensor with shape [1, channels, samples]. The byte budget limits encoding
after execution. It does not roll back an already committed program.

For automatic selection, call `buffered_audio_interface(format)` on the
Rust SDK selection or Model Host selection before preparation. The selected
text program must expose exactly one matching buffered audio interface.
Pass its name to `render_audio` after preparation. An explicit name resolves
ambiguity. An interface declared on a sibling program cannot supply a format.

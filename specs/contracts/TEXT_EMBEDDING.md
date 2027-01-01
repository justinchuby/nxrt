# Text embeddings

`pkg.nxrt.text.embedding@1` binds one stateless public tensor program.
The optional driver tokenizes one string and reduces the committed hidden
rows to one float32 vector. Callers can also supply token IDs. The underlying
program remains independently callable when the driver is disabled.

```yaml
interfaces:
  embed:
    program: encode
    contract: pkg.nxrt.text.embedding@1
    parameters:
      tokenizer: tokenizer.json
      add_special: true
      ids: input_ids
      hidden: hidden_states
      input_vocab: 32000
      max_tokens: 512
      pooling: mean
      normalize: true
```

The tokenizer path is package-relative. Every tokenizer ID and supplied ID
must be below `input_vocab`. The driver accepts one to `max_tokens` IDs after
tokenization, including any special tokens. It rejects longer sequences.
The program accepts one int64 input shaped `[1, sequence]`. The selected
materialized float32 output must have shape `[1, sequence, width]` with
positive fixed width. The two sequence axes must agree.

`mean` and `max` reduce across all rows. `cls` and `last_token` select the
first and last row respectively. Optional L2 normalization follows pooling.
The dynamic interface accepts a rank-one UTF-8 byte tensor named `text` and
returns a float32 vector named `embedding`.

The [GGUF test](../../crates/nxrt-engine/src/engine/prepared_embedding.rs)
compares direct tokenization and pooled vectors with a relocated package.
The [metadata tests](../../crates/nxrt-metadata/tests/programs.rs) exercise
invalid bindings and asset paths.

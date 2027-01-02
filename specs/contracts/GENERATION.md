# Generation

**V3 target · application driver** · `pkg.nxrt.text.generate@1`

[Example](../../examples/inference_metadata/v3/mobile/tiny.yaml) · [Reusable loop](../inference/FUNCTIONS.md)

The [architecture](../../docs/architecture/INFERENCE_METADATA.md#who-chooses-the-next-token)
separates driver selection from authored selection. The tiny catalogue
shows two optional views over one logits program. The mobile SDK and hosted
applications use the same Rust driver for token IDs and replacement
snapshots. Discovery of the tokenizer alone does not establish driver support.

## Use a Rust application model

For a v3 package, `ApplicationModel::open` prepares the default program.
Use `open_tensors` to select another program or a restricted projection.
The in-memory equivalent is `ApplicationModel::from_product`.
`model.generator("generate")?` borrows the selected logits program and
its sessions. End the borrow to call `model.call` with the same program
or a direct projection. Each generation request starts with fresh history.
The application parses a tokenizer on first use and validates each policy
binding against its vocabulary.

Add `pkg.nxrt.text.generate@1` to `EngineConfig::disabled_workflow_drivers`
to disable that contract at runtime. A required driver fails preparation.
Optional driver loss preserves direct calls. A projection-only handle
cannot open a generation driver or call its underlying program directly.

## Independent decoder turns

`nxrt_open_decoder` supports a V3 default tensor program with one available
generation view that accepts text alone. An image-required view only
qualifies for a named token stream with pixels. If several text views
qualify, select the program and use
`nxrt_start_tokens` with an explicit interface name. The append-only
`nxrt_start_decoder` delivers token IDs and UTF-8 fragments, including a
terminal ID for EOS. A tokenizer that revises already published text needs
replacement snapshots. The append stream fails if a revision is detected.

`TextGenerator::generate_text` accepts an optional request-owned sampler.
`nxrt_generate_decoder` transfers its foreign sampler to this path for V3.
The callback sees the processed logits, generated IDs and step. The selected
ID must be defined and have a finite score. A rejected request drops its
sampler and leaves the prepared program available for another request.

## Chat prompts

An optional `parameters.chat` binding on a generation interface names the
package assets to use when the caller supplies messages. For example,

```yaml
chat:
  template: chat/default.jinja
  tool_template: chat/tool_use.jinja
  tool_protocol: {identity: tagged-json, version: v1}
  bos_token: "<s>"
  eos_token: "</s>"
  add_special: false
  parse_special: true
```

`template` is a relative path to UTF-8 Jinja. The optional `tool_template`
selects a separate source for nonempty tool definitions. Both sources must
be present when declared. Boundary spellings are optional. The two required
encoding flags apply to rendered prompts independently of raw text settings.
Importers request special-token parsing without adding a second set of
boundary tokens. The template controls placement of those tokens.

A generation descriptor reports `chat: true` when this binding is declared.
Use `TextGenerator::encode_chat` or `TokenPrompt::Chat` with messages, optional
JSON tool definitions and caller-provided `TemplateLimits` for output bytes and
VM operations. The stream also checks the encoded prompt token ceiling.
The driver sets `add_generation_prompt` and renders once before generation.
An optional `parameters.chat.rgb` names a distinct, required uint8
`[1,H,W,3]` input on the logits program. The generation descriptor exposes
the same name in `rgb`. The caller supplies one oriented RGB image and
exactly one user message part of type `image`. Other messages can contain
plain text. For example, one follow-up request can supply this history.

```json
[
  {"role":"user","content":[{"type":"image"},{"type":"text","text":"What is on the table?"}]},
  {"role":"assistant","content":"A bowl."},
  {"role":"user","content":"What color is it?"}
]
```

Use `TextGenerator::with_image` before encoding or set the image on
`TokenPrompt::Chat`. Only the structural slot enters Jinja. The driver
checks the declared dimensions and pixel storage before rendering,
shares the immutable tensor across steps and counts its bytes against
each call's budget. The program owns image transforms, projection and
fusion. It can use history to avoid repeating visual work. This contract
makes no guarantee of cross-turn caching. Supply the original attachment
and complete history for each follow-up. Reset by dropping both. Audio,
video, multiple images and image prompts for text-only entries fail.

Missing templates
fail explicitly. A raw text or ID prompt does not request template rendering.
Definitions in ordinary chat affect prompt formatting only. To interpret
output, select the explicit `chat.tool_protocol` declaration and supply a
separate request policy to `TextGenerator::generate_tools`. The serving
equivalent is `PreparedModel::generate_tools` on the same resident tensor
program. The caller retains authority over tool execution.

For automatic choice, an ordinary answer remains valid. For a required or
named tool, the driver compiles the wire grammar and the offered parameter
schemas together. A single request owns the catalog used by both the
logit mask and the final parser. The grammar runs before sampling filters.
A conflicting constraint, unsupported forced protocol or absent name
fails before the first graph call. Generation keeps provisional output
private and returns a validated reply with the selected IDs. Truncating
a call or failing publication discards the turn. See the
[tool protocol contract](TOOL_PROTOCOLS.md).

## Bind one logits program

The driver binds one program. `ids`, `mask` and `positions` identify
integer input ports and `logits` identifies the floating vocabulary
output. Check row, sequence and vocabulary extents against the graph.
`tokenizer` identifies a local asset. `add_special` and `parse_special`
are explicit Booleans. `max_rows` is a positive bound. Resolve the actual
token ID set before admitting inputs or selected outputs. Require positive
`vocab_size` and a `stop_ids` list of distinct valid IDs. Match these
against the tokenizer and output vocabulary. Reject inconsistent assets.
When input embeddings and logits have different widths, declare
`input_vocab_size` as the number of embedding rows. Otherwise it defaults
to `vocab_size`. Every tokenizer ID must fit the input table. An input-only
ID can appear in a prompt but cannot be selected from logits or stop generation.

The driver leaves unrelated defaulted inputs and presence flags to the
program runtime on each step. For example, a gain with shape `[1,n]` and
default `1` follows the current token count during prefill and decode.
Every symbolic default extent must come from a required input. A port
with a matching feedback output must be required and have no default.

`feedback: matching_zero` requires unambiguous input/output pairs by exact
name, compatible dtypes and valid initial zero extents. Validate each
successor under the [tensor feedback rules](TENSOR_STATE_BINDING.md).
Reject ambiguous pairings and unknown initial shapes. The driver owns
the next request, including masks and positions. Do not advance the
consumed cursor merely because a selected token was delivered.

## Compile one policy per request

`parameters.sampling` is required. These are two alternative defaults.

```yaml
sampling: {select: greedy}
```

```yaml
sampling:
  select: categorical
  stages: [{top_k: 40}, {top_p: 0.95}, {temperature: 0.8}]
  seed: 42
```

An explicit request policy replaces the default policy as a unit. Absent
a replacement, use the package policy. A request seed overrides the effective
seed. An SDK offering partial setters must first materialize an unambiguous
complete policy. Never append a second default chain. Overrides cannot
relax required grammar, asset identity, stop IDs or host limits. A token
budget belongs to the request. Reject unknown fields, invalid parameters,
unavailable stages and incompatible combinations before state mutation.
Report the interface and offending field or stage index. Unsupported optional
views leave the typed program and independently supported views available.

Apply mandatory vocabulary, bias and constraint processing first. No later
stage can restore a forbidden token. Reject an empty eligible set. Then
apply `stages` in list order. An omitted or empty list performs no optional
transforms. Each item has one key. Retain order and repetitions. Do not
encode order in a map. Limit the list to 64 entries. Lower to the shared
[processor compiler](../../crates/nxrt-engine/src/processors.rs) with the
same numerical checks and neutral settings for omitted processors.

| Stage | Parameter and behavior |
| --- | --- |
| `penalties`, `dry` | History windows and repetition, frequency and presence penalties, or DRY multiplier, base, allowed length and sequence breakers. Preserve prompt inclusion and token history. |
| `top_k`, `top_p`, `min_p`, `top_a`, `typ_p`, `top_n_sigma` | Integer count or finite threshold for the corresponding filter. Recompute probabilities on surviving logits where required. |
| `temperature` | Finite nonnegative scalar or `{value, range, exponent}` for dynamic temperature. Zero fixed temperature creates a point mass at this stage. |
| `infill`, `xtc` | Infill requires tokenizer and termination evidence. XTC uses `{probability, threshold}` and its own recorded random decisions. |

The [Rust row selector](../../crates/nxrt-engine/src/processors/policy.rs)
binds these fields independently of graph preparation. For example, a
history-aware policy with an explicit token sequence breaker can use

```yaml
sampling:
  select: categorical
  stages:
    - penalties: {repetition: 1.1, frequency: 0.1, presence: 0, window: 64}
    - dry: {multiplier: 0.8, base: 1.75, allowed_length: 2, sequence_breakers: [[13]]}
    - infill: false
    - top_p: 0.95
    - temperature: 0.8
```

Omitting a history window includes all prompt and generated tokens.
A zero window disables that stage. Each occurrence has independent
parameters. An enabled infill stage requires at least one stop ID.

Use `select: greedy` for argmax. Permit only history penalties and DRY
before greedy. Use `select: categorical` for a draw from the processed
distribution. Optional `adaptive_p: {target, decay}` applies once at the
end of the categorical chain. Alternatively `select: mirostat` requires
`mirostat: {version, tau, eta}` (version 1 or 2) and permits only one
optional fixed temperature stage. Reject combining these terminal policies.
Do not silently drop an incompatible processor. Importers must preserve
the effective source behavior, including explicit disabled stages.

## Stop and advance

Take the last valid logits for each active row. Greedy selection chooses
the lowest valid token ID among equal maxima. Reject nonfinite valid
scores. Never select a padding column. Stop at the request bound or first
stop ID. Report the selected stop ID and terminal status to the caller,
omit it from generated text and do not feed it back automatically.
Decoded grammars test whether the visible prefix can finish, including
any retained decoder bytes. The spelling of a stop ID cannot satisfy a
missing grammar suffix, even if the tokenizer renders that ID as text.
For scores [0, 4, 4] select ID 1. With stop IDs [2], scores [0, 1, 4]
yield terminal ID 2, unchanged text and no additional consumed input. A zero
generation budget validates the prompt, row bounds and selection policy,
then completes without executing a graph or drawing a token. The result
has zero consumed rows and no stop ID. A stream publishes only its
terminal outcome. Check the exact cursor
at the last consumed input before continuation. Keep prompt rendering
and tool syntax outside the step registry.

## State, replay and substitution

Bind an optional unsigned 64-bit seed to a logical request, independent of
batch position. Greedy consumes no draws. Without an explicit seed do not
promise reproducibility. A seed alone does not establish equivalence across
devices. Exact replay requires the same random algorithm, stream position,
draw schedule, numerical behavior and tie rules. Checkpoint the stream
along with adaptive feedback, penalty history, grammar and stop matcher
state. Fork independent copies. Discard provisional effects on abort and
resume a retry at its saved cut. Keep already published effects committed.
Track consumed model inputs separately from selected output history.

A package can instead [bind a selector graph](../inference/examples/generate.yaml)
inside a function. Consume the resulting IDs directly. Never attach this
logits driver to that result. A stateful selector declares matching formal
slots and actual RNG transitions or explicit random inputs. Changing the
selector signature requires changing its binding and body together.
Beam search and [speculation](SPECULATIVE_DECODING.md) coordinate multiple
hypotheses or participants above the single-token policy.

## Conformance

Compare prompt-only, one-token, tied logits, stop-token and
canceled execution. Change tokenizer or adapter identity and ensure no
stale plan or prefix is reused. Run an unknown function by expansion.

With logits [2, 0] and top-p 0.8, filtering before temperature 2 retains
only the first token. Temperature first yields probabilities near [0.731,
0.269], so both survive. Compare the distribution before the draw. Test
an explicit empty list, denied overrides, row reassignment, checkpoint and
retry, adaptive and constrained history after rejection, and a selector
that already returned IDs. Compare device-resident execution with the
reference under the promised equivalence, including random consumption.

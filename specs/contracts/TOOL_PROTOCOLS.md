# Tool rendering and parsing

**V3 target · application driver** · [Current protocol definitions](../INFERENCE_METADATA_V2.md#151-versioned-tool-call-protocol)

[V3 binding](examples/tools.yaml) · `pkg.nxrt.chat.tools@1`

Require `protocol` (exact pair encoded as a string), `tokenizer` (local
asset), `prompt` and `reply` (integer token ports). The fixture uses
the tagged JSON fallback renderer with no template. Reject a missing
reply port or unknown protocol before accepting a tool request.

A tool-enabled interface binds the program that consumes rendered input
and produces text or tokens. Its typed parameters must select an exact
protocol identity and revision, the renderer and tokenizer assets, and
the program's input and result bindings. Protocol identity selects both
rendering and parsing. The caller supplies permitted tools, schemas,
choice, history and prior results. A package never grants permission to
execute a tool.

Preserve the existing wire behavior of each supported protocol during
migration. The following pairs are independent of the metadata revision.

| Protocol | Observable obligation |
| --- | --- |
| `tagged-json@v1` | Tagged JSON calls with explicit names and structured arguments |
| `atem-xml@v1` | XML invocation and parameter envelopes with exactly one escaping pass |
| `function-key-json@v1` | Function name as key, protocol-specific history and choice policy |
| `channel-xml@v1` | Preserve channel boundaries and distinguish text from calls |

Keep request assembly at the application boundary. A tensor step requires
a separately authorized step contract. Resolve grammar support for the
selected protocol and choice before generation. Reject a forced choice
that cannot be enforced. Never try another syntax after a parse error.

Incremental parsing must agree with whole-response parsing across UTF-8
and delimiter splits. Preserve call identity and ordering. Distinguish
incomplete from malformed input and validate the selected name and
arguments before handing a completed call to an authorized consumer.
Do not trigger external actions from provisional output. Cancellation
must not redeliver a completed action.

**Checks.** Split at every byte of a multibyte argument and envelope.
Cover adjacent calls, malformed endings, a disallowed name, repeated
history, unsupported required grammar and an unregistered protocol.
A host with only a request renderer must reject tensor-step resolution.

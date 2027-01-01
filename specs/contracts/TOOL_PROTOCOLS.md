# Tool rendering and parsing

**V3 target · application driver** · [Current protocol definitions](../INFERENCE_METADATA_V2.md#151-versioned-tool-call-protocol)

[V3 binding](examples/tools.yaml) · `pkg.nxrt.chat.tools@1`

Require `protocol` (exact pair encoded as a string), `tokenizer` (local
asset), `prompt` and `reply` (integer token ports). The fixture uses
the tagged JSON fallback renderer with no template. Reject a missing
reply port or unknown protocol before accepting a tool request.

## Complete token replies

Use `InspectedModel::prepare_tools()` to select the exact protocol and its
local tokenizer. The Rust `ToolModel::reply` call takes a prompt rendered
for `model.protocol()`, an automatic `ToolCallPolicy` with a parameter
schema for each allowed function, and cancellation control. It returns
the decoded wire text and ordered, validated calls. A standalone channel
document must include its assistant opener.

The finite tensor adapter accepts two uint8 vectors, UTF-8 `prompt` and a
JSON `schemas` map keyed by allowed name. Request `wire`, `calls` or both.
The calls vector encodes a JSON array with `id`, `name` and `arguments`.
Each arguments string contains the canonical JSON object.

Use `PreparedModel::tool_reply` on a serving resident to supply message
history, definitions, choice and parallel-call policy. This path validates
history and uses the registered fallback renderer before invoking the
same driver. Complete replies support automatic choice. Forced selection
requires control over logits and fails before invocation here. The public
token program remains available without an optional tool driver.

## Logits programs

For [driver-selected generation](GENERATION.md), bind the protocol to
`parameters.chat.tool_protocol`. Both typed SDK and serving use the same
selection policy. Tagged JSON and function-key JSON support forced choice
through their wire grammars. Canonical ATEM XML uses the XML projection.
Other dialects reject forced requests before execution. A request supplies
a parameter schema per allowed name. A package cannot authorize a call.

## Protocol obligations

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

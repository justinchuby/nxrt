# nxrt-context-compaction

Read the [workspace rules](../../RULES.md).

## Owns

- Propose a context from caller-owned segments, source revisions, retention rules and a token budget.
- Track provenance and candidate unchanged spans. Measure whole rendered inputs through a callback. Summarize only when explicitly permitted.

## Does not own

- Tool calls, durable journals, repository inspection, prompt templates, model selection, scheduling, KV mutation or reuse decisions. The caller validates freshness at submission and the engine validates the actual model input.

## Dependency boundary

Keep production code independent of the runtime. Never add a runtime dependency or feature for this crate. The integration test uses public Native Engine APIs as a dev-dependency.

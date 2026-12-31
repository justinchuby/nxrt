# nxrt-mobile-capi

[Unified SDK target](../../docs/architecture/SDK_DESIGN.md#one-application-sdk) — Compose optional generation into one Workflow distribution. Preserve independent graph-only builds. Do not introduce a separate application lifecycle.

Follow [RULES.md](../../RULES.md). This distribution target combines C ABI crates
into one Rust link for Apple and Android. Own only feature composition and link
tests. Keep declarations, handles and errors in the respective C ABI owners.
Depend on nxrt-capi and optionally nxrt-genai-capi. Never put runtime or model
logic here.

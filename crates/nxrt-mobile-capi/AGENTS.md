# nxrt-mobile-capi

[Unified SDK target](../../docs/architecture/SDK_DESIGN.md#one-application-sdk) — Compose optional generation into one Workflow distribution. Preserve independent graph-only builds. Do not introduce a separate application lifecycle.

Follow [RULES.md](../../RULES.md). This distribution target selects features
of nxrt-capi for one Rust link on Apple and Android. Own only feature
composition and link tests. Keep declarations, handles and errors in nxrt-capi
and runtime logic in its owners.

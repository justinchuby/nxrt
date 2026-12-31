# AGENTS.md

- **Any Model, Anywhere.**
- **Author once. Specialize many times.**
- **Keep the core small. Make capabilities composable. Pay only for what you use.**

Read [`RULES.md`](RULES.md). It binds every human contributor and every AI agent working on this repository.

See [`USER.md`](USER.md) for Justin’s collaboration preferences and handoff expectations.

When working inside a crate under `crates/<name>/`, also read that crate's `AGENTS.md` for its ownership, non-goals, and dependency boundary (Rule 7).

Follow Conventional Commits when creating a PR.

Use [Bazel](bazel/README.md) by default for local development builds and
tests. `bazelisk test //...` runs the Cargo unit, integration and binary tests
of the default features except ORT tests and a few opt-in `manual` suites, and
`--//bazel:features` enables targets with required features. Use Cargo for ORT tests, other feature combinations, clippy and
rustfmt, doctests, examples, benches, Miri, packaging and releases. After changing manifests, run
`python bazel/generate.py`, then `bazelisk test //...` and review both the
inventory and lockfile changes.

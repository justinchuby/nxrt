# AGENTS.md

- **Any Model, Anywhere.**
- **Keep the core small. Make capabilities composable. Pay only for what you use.**

Read [`RULES.md`](RULES.md). It binds every human contributor and every AI agent working on this repository.

When working inside a crate under `crates/<name>/`, also read that crate's `AGENTS.md` for its ownership, non-goals, and dependency boundary (Rule 7).

Follow Conventional Commits when creating a PR.

Use [Bazel](bazel/README.md) by default for local development builds and
tests. `bazelisk test //...` runs the Cargo unit, integration and binary tests
of the default features except a few opt-in `manual` suites, and
`--//bazel:features` enables targets with required features. Use Cargo for other feature combinations, clippy and
rustfmt, doctests, examples, benches, Miri, packaging and releases. After changing manifests, run
`python bazel/generate.py`, then `bazelisk test //...` and review both the
inventory and lockfile changes.

## Fusion changes

Read the [fusion target architecture](docs/architecture/FUSION.md) and
[current graph preparation guide](docs/architecture/EP_GRAPH_PREPARATION.md).
Apply these boundaries to new work and migrate existing sites with their tests.

- Keep structural matching and rewrite primitives in `nxrt-ir`. Put shared
  ONNX recognition, semantic proofs and portable rewrites in `nxrt-optimizer`.
  Providers choose which tools to use and when to run them on private graphs.
- First-party EPs share a registration protocol. Declare private rules with
  their implementation, including selections made directly by a compiler.
  Keep provider names and private rule inventories out of generic crates.
- Preserve numerical and state semantics, larger downstream fusions and
  fallback. Exercise both standard and decomposed inputs when moving a rule.
- Make diagnostics opt-in. Ordinary execution and third-party EPs must work
  without a registry, observer or new mandatory ABI surface.

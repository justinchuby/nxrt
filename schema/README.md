# Inference metadata JSON Schema (v2)

The [v3 design](../specs/INFERENCE_METADATA.md) is a separate target. This generated file describes the current v2 reader.

`inference_metadata.schema.json` is generated from the Rust types in
`crates/nxrt-metadata/src/schema/` with `schemars`. Do not edit the JSON
file by hand.

See the [workflow design](../docs/architecture/INFERENCE_METADATA.md) for how a host uses these declarations.
The normative contract these types encode is
[specs/INFERENCE_METADATA_V2.md](../specs/INFERENCE_METADATA_V2.md).
JSON Schema is useful for authoring, but it does not express the semantic
invariants — row-scope derivability, effect/speculation bounds, state lifetimes,
cache dependencies. `validate_metadata` is authoritative:

```sh
cargo run -p nxrt-metadata --bin validate_metadata -- <package-or-file>
```

Regenerate it from the repository root:

```sh
cargo run -p nxrt-metadata --bin gen_schema
```

`cargo test -p nxrt-metadata` includes a sync test that fails when the
committed schema differs from the Rust source.

# nxrt-api

Follow [RULES.md](../../RULES.md).

- Own the checked-in Rust wire declarations, platform type choices, layout assertions and ABI release pin.
- Keep this leaf free of dependencies, build scripts, C headers, runtime loading and discovery.
- Keep typed provider contracts in nxrt-ep-api and reference tooling in nxrt-ort-sys.
- Review upstream diffs using the README procedure. Preserve every published table prefix.

# nxrt-mlx-sys

Follow [RULES.md](../../RULES.md).

Own the raw mlx-c bindings and the ABI adapter for MLX virtual methods on Apple Silicon.
Keep the adapter independent of NXRT graphs, operator names, shapes, shader selection,
caching and scheduling. These belong to the Rust EP. No runtime dependency on an EP
or on the session. Build against the same MLX_PREFIX as the EP.

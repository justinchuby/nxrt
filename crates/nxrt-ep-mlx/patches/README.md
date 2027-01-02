# Scoped MLX allocator dependency

`mlx-scoped-allocator.patch` is a downstream MIT-licensed patch against MLX
`e3bfb83227c593f289824ee011d1e13e1f44ceb7` (0.33.0). mlx-c is pinned to
`3a6834635226a4c3d72135ade8a5cbc8fd2cfd76`. Its upstream CMake pin is
0.32.5; the installer explicitly supplies the audited 0.33.0 source to CMake.
The upstream licenses are in `LICENSE.MLX` and `LICENSE.MLXC`.

The patch gives MLX Data an owned allocator origin, propagates allocator scope
through worker/compile tasks, and defers donated-storage release until command
buffer completion. Uncertain completion retains the backing and its funding;
CUDA scoped async allocation is rejected until it has a stream-aware protocol.
External custom-deleter Data is not eligible for donation.

Run `scripts/setup_mlx.sh <empty-prefix>` from the Rust crate. It checks and
applies the patch to the pinned fresh source before CMake, and includes the patch
SHA-256 in both its build-directory identity and install stamp. An existing
prefix with different commits or patch identity is rejected. The same patch and
script are included in Rust packages and Python source distributions.


Data aliasing and physical storage lifetime are distinct. Completion handlers
retain a storage owner containing the original buffer, deleter, allocator scope
and release origin. They do not retain `Data` aliases: a unique ordinary output
must remain eligible for donation while GPU work is pending. Real array aliases
still prevent donation. A later command buffer's storage lease also prevents
release through an already-completed original allocation epoch.

Each fresh Data storage owner adds one shared ownership metadata allocation;
donation reuses that owner. This adds no quota request but is not a claim of zero
metadata or latency cost. Validate both storage lifetime and donation on the
actual execution path before making performance claims.

This patch changes the C++ Data layout. Rebuild MLX, mlx-c and every C++ consumer
against the same installed prefix; never combine the new libmlx with objects
compiled using an older allocator header. The C opaque array/stream ABI remains
the integration boundary.

The explicit `completion-test-probe` Cargo feature supplies integration fixtures
for shared-event GPU reads, error/panic and failed-join injection, and physical
storage/alias ownership checks. Ordinary production builds omit these controls.
The host's tests run each actual Metal gate case in a fresh process and release
the event before reporting failure, so a negative control cannot hang the host.

The 0.33.0 port preserves upstream's cross-stream output-buffer retention,
evaluated status on successful GPU submission, ActiveTask completion and
exception flushing. Scoped storage leases replace Data alias retention as
before. The default allocator memory-pressure check now lives in
Scheduler::wait_for_capacity; scoped allocations bypass only that default
memory limit, while preserving the active-task bound.

The installer builds a Release SDK. All C++ consumers define NDEBUG even in
Rust debug/test builds: MLX 0.33.0 conditionally adds allocator tracking fields
to its public C++ layout, so this must match the SDK build.

`mlxc-0.33-compat.patch` keeps the existing C ABI and return contract of
mlx_fast_gated_delta_update and mlx_quantized_matmul. MLX 0.33.0 added
state_at/intermediate_states to the first and global_scale to the second,
before their stream arguments; the shim supplies their unchanged defaults
(std::nullopt and false for state collection, std::nullopt for global scale).
The installer checks and applies this patch to the pinned mlx-c source and
records its digest in the SDK identity.

MLX 0.33.0 also improves CPU float64 primitive precision. The regression test
now requires double accuracy for exp/sin/cos/sigmoid across scalar, SIMD and
tail lengths, plus softmax/logsumexp reductions. Whole-operator dtype admission
remains separately validated and conservative.

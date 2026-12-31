//! Provider-local diagnostic descriptors for passes and direct compiler choices.
nxrt_optimizer::fusion_rules! {
    Rules, "amdgpu", [
        LinearAttention, Attention, RotaryEmbedding, LayerNormalization, RmsNormalization,
        Gelu, Activation, Gate, Projection,
    ];
    AmdgpuFuseGraphMaskedF16CacheAttention, "amdgpu-fuse-graph-masked-f16-cache-attention", "private";
    AmdgpuFuseF16CacheAttention, "amdgpu-fuse-f16-cache-attention", "private";
    AmdgpuFuseRecurrentRegion, "amdgpu-fuse-recurrent-region", "private";
    AmdgpuFusePairedRecurrentQ8, "amdgpu-fuse-paired-recurrent-q8", "private";
    AmdgpuFuseResidualRms, "amdgpu-fuse-residual-rms", "private";
    AmdgpuFuseRotaryPhase, "amdgpu-fuse-rotary-phase", "private";
    AmdgpuFuseSwishMul, "amdgpu-fuse-swish-mul", "private";
    MigraphxCompiler, "MigraphxCompiler", "opaque";
}

// Only the strict Device adapter runs the private passes. Portable
// optimizer families and opaque compiler internals cannot be toggled here.
#[cfg(target_os = "linux")]
pub(crate) static DIAGNOSTICS: nxrt_optimizer::ablation::Diagnostics =
    nxrt_optimizer::ablation::Diagnostics::new(|| Rules::RULES.to_vec(), Rules::RULES);

#[cfg(target_os = "linux")]
/// # Safety
/// A non-null output must be writable for capacity bytes.
pub(crate) unsafe extern "C" fn query(id: u64, out: *mut u8, capacity: usize) -> usize {
    // SAFETY: forward the V1 caller's output contract.
    unsafe {
        nxrt_ep_api::abi::extensions::respond_fusion_diagnostics(out, capacity, || {
            DIAGNOSTICS.payload(id)
        })
    }
}

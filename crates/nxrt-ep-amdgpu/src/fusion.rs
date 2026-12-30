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

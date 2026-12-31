//! Provider-local diagnostic descriptors for passes and direct compiler choices.
nxrt_optimizer::fusion_rules! {
    Rules, "cuda", [
        LinearAttention, Attention, RotaryEmbedding, LayerNormalization, RmsNormalization,
        Gelu, Activation, Gate, Projection, BlockProjection, SelectedExperts, GroupedAttention, AffineMatMul, PackedGather, PackedGrouped,
        AffineGather, PackedGroupedArithmeticStamp, SoftmaxFirstMoe,
    ];
    CudaFixedPairRecordedAttention, "CudaFixedPairRecordedAttention", "required";
    CudaStorageAttentionFusion, "CudaStorageAttentionFusion", "private";
    CudaGgufPackedArithmetic, "CudaGgufPackedArithmetic", "required";
    CudaHalfWeightMatMulFusion, "CudaHalfWeightMatMulFusion", "private", ("shared", "PackedMatMulFusion");
    CudaSiluFusion, "CudaSiluFusion", "private", ("shared", "Activation");
    CudaRsqrtFusion, "CudaRsqrtFusion", "private";
    CudaL2NormalizeFusion, "CudaL2NormalizeFusion", "private";
    CudaLinearAttentionGatingFusion, "CudaLinearAttentionGatingFusion", "private";
    CudaDropNormalizationCasts, "CudaDropNormalizationCasts", "cleanup";
    CudaSkipRmsNormFusion, "CudaSkipRmsNormFusion", "private";
    CudaFp32ResidualRmsFusion, "CudaFp32ResidualRmsFusion", "private";
    CudaFoldConstantTranspose, "CudaFoldConstantTranspose", "cleanup";
    CudaFoldConstantCast, "CudaFoldConstantCast", "cleanup";
    CudaDropIdentityCast, "CudaDropIdentityCast", "cleanup";
    CudaMatMulNBitsBiasFusion, "CudaMatMulNBitsBiasFusion", "private";
    CudaSkipRmsNormMatMulFusion, "CudaSkipRmsNormMatMulFusion", "private";
    CudaSwiGluFusion, "CudaSwiGluFusion", "private", ("shared", "Gate");
    CudaGateUpSwiGluFusion, "CudaGateUpSwiGluFusion", "private";
    CudaQkvProjectionFusion, "CudaQkvProjectionFusion", "private";
    CudaOnDeviceConstantSelect, "CudaOnDeviceConstantSelect", "cleanup";
    CudaFusedGemmFusion, "CudaFusedGemmFusion", "private";
    CudaBiasGeluFusion, "CudaBiasGeluFusion", "private", ("shared", "Gelu");
}

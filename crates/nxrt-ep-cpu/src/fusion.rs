//! Provider-local diagnostic descriptors for passes and direct compiler choices.
nxrt_optimizer::fusion_rules! {
    Rules, "cpu", [
        LinearAttention, Attention, RotaryEmbedding, LayerNormalization, RmsNormalization,
        Gelu, Activation, Gate, Projection, LocalSwish, SpecializeGgufFunctions, BlockProjection, SelectedExperts, GroupedAttention, AffineMatMul,
        PackedGather, PackedGrouped, PackedMatMul, AffineGather, GroupedMatMulTranspose,
        RoutedMoe, SoftmaxFirstMoe, PackedGroupedArithmeticStamp, SoftmaxFirstMoeExpansion,
        ConvFilterFolding, CompactExpand, ShareExpressions, OpAttention, OpLayerNorm, OpGelu,
        OpMatMulBias, OpMatMulBiasRelu,
    ];
    CpuChannelGeluAndGuardedSwishFusion, "CpuChannelGeluAndGuardedSwishFusion", "private";
    CpuSegmentedAttentionFusion, "CpuSegmentedAttentionFusion", "private";
    CpuEmbeddingFusion, "CpuEmbeddingFusion", "private";
    CpuPairwiseDistanceFusion, "CpuPairwiseDistanceFusion", "private";
    CpuResidualNormalizationFusion, "CpuResidualNormalizationFusion", "private";
    CpuAttentionLogNormalizerFusion, "CpuAttentionLogNormalizerFusion", "private";
    CpuProjectionFusion, "CpuProjectionFusion", "private", ("shared", "Projection");
    CpuMatMulNBitsBiasFusion, "CpuMatMulNBitsBiasFusion", "private";
    CpuConvBatchNormActivationFusion, "CpuConvBatchNormActivationFusion", "private";
    CpuSiblingProjectionMerge, "CpuSiblingProjectionMerge", "private";
    CpuBlockQuantizedBiasFusion, "CpuBlockQuantizedBiasFusion", "private", ("shared", "PackedBiasEpilogue");
    CpuBlockQuantizedShortConvFusion, "CpuBlockQuantizedShortConvFusion", "private", ("shared", "PackedShortConv");
    CpuBlockQuantizedSwiGluFusion, "CpuBlockQuantizedSwiGluFusion", "private", ("shared", "PackedSwiGlu");
    CpuBlockQuantizedSiblingFusion, "CpuBlockQuantizedSiblingFusion", "private", ("shared", "PackedSibling");
    CpuBlockQuantizedEpilogueFusion, "CpuBlockQuantizedEpilogueFusion", "private", ("shared", "PackedEpilogue");
    CpuStorageAttentionFusion, "CpuStorageAttentionFusion", "private";
}

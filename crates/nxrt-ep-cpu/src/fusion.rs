//! Provider-local diagnostic descriptors for passes and direct compiler choices.
nxrt_optimizer::fusion_rules! {
    Rules, "cpu", true;
    CpuAttentionLogNormalizerFusion, "CpuAttentionLogNormalizerFusion", "private";
    CpuSiluFusion, "CpuSiluFusion", "private", ("shared", "Activation");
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

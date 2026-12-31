//! Provider-local diagnostic descriptors for passes and direct compiler choices.
nxrt_optimizer::fusion_rules! {
    Rules, "drift", [
        SpecializeGgufFunctions, LocalSwish, PackedBias, PackedGather, PackedGrouped, PackedMatMul,
        ParallelPacked, PackedGroupedSwiGlu, RankHistogramLookup, ChannelBias,
        LinearAttentionReadout, StreamAttention,
    ];
    DriftDenseSwiGluFusion,"DriftDenseSwiGluFusion","private";
    DriftNgramIndexFusion,"DriftNgramIndexFusion","private";
    DriftNgramGateFusion,"DriftNgramGateFusion","private";
    DriftStreamRmsFusion,"DriftStreamRmsFusion","private";
    DriftComputePrefix, "DriftComputePrefix", "private";
    ShareIndexExpressions, "ShareIndexExpressions", "cleanup";
    StreamWriteback, "StreamWriteback", "private";
    StreamMix, "StreamMix", "private";
    StreamProjectionSlices, "StreamProjectionSlices", "private";
    DriftPackedSwiGluFusion, "DriftPackedSwiGluFusion", "private";
    DriftSwiGluRouterFusion, "DriftSwiGluRouterFusion", "private";
    DriftQ8SplitFusion, "DriftQ8SplitFusion", "private";
    DriftQ8QkvFusion, "DriftQ8QkvFusion", "private";
    DriftQ8HalfFusion, "DriftQ8HalfFusion", "private";
    DriftQ8PairFusion, "DriftQ8PairFusion", "private";
    DriftQ8GateFusion, "DriftQ8GateFusion", "private";
    DriftGatedRmsFusion, "DriftGatedRmsFusion", "private";
    DriftProjectionPair, "DriftProjectionPair", "private";
    TransposeMatMulFusion, "TransposeMatMulFusion", "private";
    IndexVisibility, "IndexVisibility", "private";
    DriftIndexedAttention, "DriftIndexedAttention", "private", ("shared", "Attention");
    MLDriftFuseSigmoidMul, "MLDriftFuseSigmoidMul", "private", ("shared", "Activation");
    DriftGroupNormSwish, "DriftGroupNormSwish", "private", ("shared", "Activation");
    MLDriftFuseCastViews, "MLDriftFuseCastViews", "private";
    MLDriftFuseCompareSelect, "MLDriftFuseCompareSelect", "private";
    MLDriftFuseRegions, "MLDriftFuseRegions", "private";
    HalfConvFusion, "HalfConvFusion", "private";
    DriftSplitGate, "DriftSplitGate", "compiler", ("shared","Gate");
    DriftHalfBias, "DriftHalfBias", "compiler", ("shared","Projection");
    DriftGateTranspose, "DriftGateTranspose", "compiler";
    // The graph's packed integer input binding requires a decoder.
    DriftAffineDecode, "DriftAffineDecode", "required";
    DriftGatedCasts, "DriftGatedCasts", "compiler";
    DriftPackedBias, "DriftPackedBias", "compiler", ("shared", "PackedBiasEpilogue");
    DriftPackedSwiGlu, "DriftPackedSwiGlu", "compiler", ("shared", "PackedSwiGlu");
    DriftParallelPacked, "DriftParallelPacked", "compiler", ("shared", "ParallelPackedMatMulFusion");
    DriftGatedRms, "DriftGatedRms", "compiler";
    DriftRecurrentGates, "DriftRecurrentGates", "compiler";
    DriftQ8SplitGate, "DriftQ8SplitGate", "compiler";
    DriftQ8ScalarGate, "DriftQ8ScalarGate", "compiler";
    DriftQ8VectorGate, "DriftQ8VectorGate", "compiler";
    DriftFlatStreamRms, "DriftFlatStreamRms", "compiler";
    DriftValidWherePair, "DriftValidWherePair", "compiler";
    DriftConvValidGather, "DriftConvValidGather", "compiler";
    DriftSnake, "DriftSnake", "compiler";
    DriftChannelsLastFilter, "DriftChannelsLastFilter", "compiler";
    DriftPackedRhsMatMul, "DriftPackedRhsMatMul", "compiler";
    DriftL2Square, "DriftL2Square", "compiler";
    DriftDirectMatMul, "DriftDirectMatMul", "compiler";
    DriftConvNorm, "DriftConvNorm", "compiler";
    DriftPermutedGate, "DriftPermutedGate", "compiler";
    DriftRouter, "DriftRouter", "compiler";
    DriftStreamTail, "DriftStreamTail", "compiler";
    DriftWritebackGate, "DriftWritebackGate", "compiler";
    DriftRotaryLayout, "DriftRotaryLayout", "compiler";
    DriftQ8HalfPair, "DriftQ8HalfPair", "compiler";
    DriftLaGatedRms, "DriftLaGatedRms", "compiler";
    DriftConvLa, "DriftConvLa", "compiler";
    DriftQkv, "DriftQkv", "compiler";
    DriftSwiGluRouter, "DriftSwiGluRouter", "compiler";
    DriftRotaryRms, "DriftRotaryRms", "compiler";
    DriftGroupedSharedDown, "DriftGroupedSharedDown", "compiler";
    DriftRouterGrouped, "DriftRouterGrouped", "compiler";
    DriftTokenMajorConv, "DriftTokenMajorConv", "compiler";
    DriftWritebackRms, "DriftWritebackRms", "compiler";
    DriftConditionedNgramGate, "DriftConditionedNgramGate", "compiler";
    DriftResidualAddRms, "DriftResidualAddRms", "compiler";
    DriftNgramHash, "DriftNgramHash", "compiler";
    DriftScatterPair, "DriftScatterPair", "compiler";
    DriftTensorScatterPair, "DriftTensorScatterPair", "compiler";
    DriftSparseIndices, "DriftSparseIndices", "compiler";
    DriftFlatPair, "DriftFlatPair", "compiler";
    DriftOrderedMatMuls, "DriftOrderedMatMuls", "compiler";
    DriftVisibilityBound, "DriftVisibilityBound", "compiler";
    DriftConvInputPrefix, "DriftConvInputPrefix", "compiler";
    DriftRecurrentView, "DriftRecurrentView", "compiler";
    DriftProjectionView, "DriftProjectionView", "compiler";
    DriftScatterExpand, "DriftScatterExpand", "compiler";
    DriftConvChannelParts, "DriftConvChannelParts", "compiler";
    DriftResizeConv, "DriftResizeConv", "compiler";
    DriftGroupSwish, "DriftGroupSwish", "compiler";
}

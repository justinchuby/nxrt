//! Test-only registry. A rule is distinct from its group and from the EP
//! that elects to run it. The CI inventory checks the actual pass names.
use nxrt_ir::Graph;
use nxrt_ir::graph_rewrite::{
    ClosedReplacement, DeviceClosedReplacement, FusionBoundary, OptimizationPass, PassContext,
    Result,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

macro_rules! registry {
    ($($id:ident, $ep:literal, $name:literal, $group:literal $(, $family:ident)?;)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum Fusion { $($id,)* }
        impl Fusion {
            pub const RULES: &'static [Self] = &[$(Self::$id,)*];
            pub fn descriptor(self) -> (&'static str,&'static str,&'static str) {
                match self { $(Self::$id => ($ep,$name,$group),)* }
            }
            pub fn family(self) -> Self {
                match self { $($(Self::$id => Self::$family,)?)* _ => self }
            }
            pub fn named(name:&str) -> Option<Self> {
                match name { $($name => Some(Self::$id),)* _ => None }
            }
        }
    };
}

registry! {
    SpecializeGgufFunctions, "shared", "specialize_gguf_functions", "required";
    PackedSwiGlu, "shared", "PackedSwiGlu", "packed";
    PackedSibling, "shared", "PackedSibling", "packed";
    PackedShortConv, "shared", "PackedShortConv", "packed";
    PackedEpilogue, "shared", "PackedEpilogue", "packed";
    LinearAttention, "shared", "LinearAttention", "standard";
    Attention, "shared", "Attention", "standard";
    RotaryEmbedding, "shared", "RotaryEmbedding", "standard";
    LayerNormalization, "shared", "LayerNormalization", "standard";
    RmsNormalization, "shared", "RmsNormalization", "standard";
    Gelu, "shared", "Gelu", "standard";
    Activation, "shared", "Activation", "standard";
    Gate, "shared", "Gate", "standard";
    Projection, "shared", "Projection", "standard";
    AffineMatMul, "shared", "AffineMatMulFusion", "packed";
    PackedGather, "shared", "DequantizePackedGatherFusion", "packed";
    PackedGrouped, "shared", "QuantizedGroupedFusion", "packed";
    PackedMatMul, "shared", "PackedMatMulFusion", "packed";
    ParallelPacked, "shared", "ParallelPackedMatMulFusion", "packed";
    PackedBias, "shared", "PackedBiasEpilogue", "packed";
    PackedGroupedSwiGlu, "shared", "PackedGroupedSwiGluFusion", "packed";
    AffineGather, "shared", "AffineGatherFusion", "portable";
    GroupedMatMulTranspose, "shared", "GroupedMatMulTransposeFusion", "portable";
    RoutedMoe, "shared", "RoutedMoeFusion", "portable";
    SoftmaxFirstMoe, "shared", "SoftmaxFirstMoeFusion", "portable";
    RankHistogramLookup, "shared", "RankHistogramLookup", "portable";
    ChannelBias, "shared", "ChannelBiasFusion", "portable", Projection;
    LinearAttentionReadout, "shared", "LinearAttentionReadoutFusion", "portable", LinearAttention;
    StreamAttention, "shared", "StreamAttentionFusion", "portable", LinearAttention;
    CpuAttentionLogNormalizerFusion, "cpu", "CpuAttentionLogNormalizerFusion", "private";
    CpuSiluFusion, "cpu", "CpuSiluFusion", "private", Activation;
    CpuProjectionFusion, "cpu", "CpuProjectionFusion", "private", Projection;
    CpuMatMulNBitsBiasFusion, "cpu", "CpuMatMulNBitsBiasFusion", "private";
    CpuConvBatchNormActivationFusion, "cpu", "CpuConvBatchNormActivationFusion", "private";
    CpuSiblingProjectionMerge, "cpu", "CpuSiblingProjectionMerge", "private";
    CpuBlockQuantizedBiasFusion, "cpu", "CpuBlockQuantizedBiasFusion", "private", PackedBias;
    CpuBlockQuantizedShortConvFusion, "cpu", "CpuBlockQuantizedShortConvFusion", "private", PackedShortConv;
    CpuBlockQuantizedSwiGluFusion, "cpu", "CpuBlockQuantizedSwiGluFusion", "private", PackedSwiGlu;
    CpuBlockQuantizedSiblingFusion, "cpu", "CpuBlockQuantizedSiblingFusion", "private", PackedSibling;
    CpuBlockQuantizedEpilogueFusion, "cpu", "CpuBlockQuantizedEpilogueFusion", "private", PackedEpilogue;
    CpuStorageAttentionFusion, "cpu", "CpuStorageAttentionFusion", "private";
    CudaFixedPairRecordedAttention, "cuda", "CudaFixedPairRecordedAttention", "required";
    CudaStorageAttentionFusion, "cuda", "CudaStorageAttentionFusion", "private";
    CudaGgufPackedArithmetic, "cuda", "CudaGgufPackedArithmetic", "required";
    CudaHalfWeightMatMulFusion, "cuda", "CudaHalfWeightMatMulFusion", "private", PackedMatMul;
    CudaSiluFusion, "cuda", "CudaSiluFusion", "private", Activation;
    CudaRsqrtFusion, "cuda", "CudaRsqrtFusion", "private";
    CudaL2NormalizeFusion, "cuda", "CudaL2NormalizeFusion", "private";
    CudaLinearAttentionGatingFusion, "cuda", "CudaLinearAttentionGatingFusion", "private";
    CudaDropNormalizationCasts, "cuda", "CudaDropNormalizationCasts", "cleanup";
    CudaSkipRmsNormFusion, "cuda", "CudaSkipRmsNormFusion", "private";
    CudaFp32ResidualRmsFusion, "cuda", "CudaFp32ResidualRmsFusion", "private";
    CudaFoldConstantTranspose, "cuda", "CudaFoldConstantTranspose", "cleanup";
    CudaFoldConstantCast, "cuda", "CudaFoldConstantCast", "cleanup";
    CudaDropIdentityCast, "cuda", "CudaDropIdentityCast", "cleanup";
    CudaMatMulNBitsBiasFusion, "cuda", "CudaMatMulNBitsBiasFusion", "private";
    CudaSkipRmsNormMatMulFusion, "cuda", "CudaSkipRmsNormMatMulFusion", "private";
    CudaSwiGluFusion, "cuda", "CudaSwiGluFusion", "private", Gate;
    CudaGateUpSwiGluFusion, "cuda", "CudaGateUpSwiGluFusion", "private";
    CudaQkvProjectionFusion, "cuda", "CudaQkvProjectionFusion", "private";
    CudaOnDeviceConstantSelect, "cuda", "CudaOnDeviceConstantSelect", "cleanup";
    CudaFusedGemmFusion, "cuda", "CudaFusedGemmFusion", "private";
    CudaBiasGeluFusion, "cuda", "CudaBiasGeluFusion", "private", Gelu;
    DriftComputePrefix, "drift", "DriftComputePrefix", "private";
    ShareIndexExpressions, "drift", "ShareIndexExpressions", "cleanup";
    StreamWriteback, "drift", "StreamWriteback", "private";
    StreamMix, "drift", "StreamMix", "private";
    StreamProjectionSlices, "drift", "StreamProjectionSlices", "private";
    TransposeMatMulFusion, "drift", "TransposeMatMulFusion", "private";
    IndexVisibility, "drift", "IndexVisibility", "private";
    DriftIndexedAttention, "drift", "DriftIndexedAttention", "private", Attention;
    MLDriftFuseSigmoidMul, "drift", "MLDriftFuseSigmoidMul", "private", Activation;
    DriftGroupNormSwish, "drift", "DriftGroupNormSwish", "private", Activation;
    MLDriftFuseCastViews, "drift", "MLDriftFuseCastViews", "private";
    MLDriftFuseCompareSelect, "drift", "MLDriftFuseCompareSelect", "private";
    MLDriftFuseRegions, "drift", "MLDriftFuseRegions", "private";
    HalfConvFusion, "drift", "HalfConvFusion", "private";
    AneFuseActivatedProjectionPair, "ane", "FuseActivatedProjectionPair", "private";
    AneFusePackedProjectionBoundaries, "ane", "FusePackedProjectionBoundaries", "private";
    AmdgpuFuseGraphMaskedF16CacheAttention, "amdgpu", "amdgpu-fuse-graph-masked-f16-cache-attention", "private";
    AmdgpuFuseF16CacheAttention, "amdgpu", "amdgpu-fuse-f16-cache-attention", "private";
    AmdgpuFuseRecurrentRegion, "amdgpu", "amdgpu-fuse-recurrent-region", "private";
    AmdgpuFusePairedRecurrentQ8, "amdgpu", "amdgpu-fuse-paired-recurrent-q8", "private";
    AmdgpuFuseResidualRms, "amdgpu", "amdgpu-fuse-residual-rms", "private";
    AmdgpuFuseRotaryPhase, "amdgpu", "amdgpu-fuse-rotary-phase", "private";
    AmdgpuFuseSwishMul, "amdgpu", "amdgpu-fuse-swish-mul", "private";
    QnnCompile, "qnn", "qnn_graph_compile", "required";
    QnnQdqMatMul, "qnn", "QnnQdqMatMul", "compiler";
    QnnQdqSplit, "qnn", "QnnQdqSplit", "compiler";
    QnnQdqResidual, "qnn", "QnnQdqResidual", "family";
    QnnQdqActivationMatMul, "qnn", "QnnQdqActivationMatMul", "compiler", QnnQdqMatMul;
    QnnQdqBinary, "qnn", "QnnQdqBinary", "compiler", QnnQdqResidual;
    QnnQdqBias, "qnn", "QnnQdqBias", "compiler", QnnQdqResidual;
    QnnQdqConcat, "qnn", "QnnQdqConcat", "compiler", QnnQdqResidual;
    QnnQdqReshape, "qnn", "QnnQdqReshape", "compiler", QnnQdqResidual;
    QnnQdqUnary, "qnn", "QnnQdqUnary", "compiler", QnnQdqResidual;

    MlxPackedMatMul, "mlx", "MlxPackedMatMul", "compiler";
    MlxPackedGather, "mlx", "MlxPackedGather", "compiler";
    MlxPackedGrouped, "mlx", "MlxPackedGrouped", "compiler";
    DriftGatedCasts, "drift", "DriftGatedCasts", "compiler";
    DriftPackedBias, "drift", "DriftPackedBias", "compiler", PackedBias;
    DriftPackedSwiGlu, "drift", "DriftPackedSwiGlu", "compiler", PackedSwiGlu;
    DriftParallelPacked, "drift", "DriftParallelPacked", "compiler", ParallelPacked;
    DriftGatedRms, "drift", "DriftGatedRms", "compiler";
    DriftRecurrentGates, "drift", "DriftRecurrentGates", "compiler";
    DriftQ8SplitGate, "drift", "DriftQ8SplitGate", "compiler";
    DriftQ8ScalarGate, "drift", "DriftQ8ScalarGate", "compiler";
    DriftQ8VectorGate, "drift", "DriftQ8VectorGate", "compiler";
    DriftFlatStreamRms, "drift", "DriftFlatStreamRms", "compiler";
    DriftValidWherePair, "drift", "DriftValidWherePair", "compiler";

    DriftConvValidGather, "drift", "DriftConvValidGather", "compiler";

    MlxQdq, "mlx", "MlxQdq", "compiler";
    MlxLut4, "mlx", "MlxLut4", "compiler";
    MlxPackedConv, "mlx", "MlxPackedConv", "compiler";
    DriftSnake, "drift", "DriftSnake", "compiler";
    DriftChannelsLastFilter, "drift", "DriftChannelsLastFilter", "compiler";
    DriftPackedRhsMatMul, "drift", "DriftPackedRhsMatMul", "compiler";
    DriftL2Square, "drift", "DriftL2Square", "compiler";
    DriftDirectMatMul, "drift", "DriftDirectMatMul", "compiler";
    DriftConvNorm, "drift", "DriftConvNorm", "compiler";
    DriftPermutedGate, "drift", "DriftPermutedGate", "compiler";
    DriftRouter, "drift", "DriftRouter", "compiler";
    DriftStreamTail, "drift", "DriftStreamTail", "compiler";
    DriftWritebackGate, "drift", "DriftWritebackGate", "compiler";
    DriftRotaryLayout, "drift", "DriftRotaryLayout", "compiler";
    DriftQ8HalfPair, "drift", "DriftQ8HalfPair", "compiler";
    DriftLaGatedRms, "drift", "DriftLaGatedRms", "compiler";
    DriftConvLa, "drift", "DriftConvLa", "compiler";
    DriftQkv, "drift", "DriftQkv", "compiler";
    DriftSwiGluRouter, "drift", "DriftSwiGluRouter", "compiler";
    DriftRotaryRms, "drift", "DriftRotaryRms", "compiler";
    DriftGroupedSharedDown, "drift", "DriftGroupedSharedDown", "compiler";
    DriftRouterGrouped, "drift", "DriftRouterGrouped", "compiler";
    DriftTokenMajorConv, "drift", "DriftTokenMajorConv", "compiler";
    DriftWritebackRms, "drift", "DriftWritebackRms", "compiler";
    DriftConditionedNgramGate, "drift", "DriftConditionedNgramGate", "compiler";
    DriftResidualAddRms, "drift", "DriftResidualAddRms", "compiler";
    DriftNgramHash, "drift", "DriftNgramHash", "compiler";
    DriftScatterPair, "drift", "DriftScatterPair", "compiler";
    DriftTensorScatterPair, "drift", "DriftTensorScatterPair", "compiler";
    DriftSparseIndices, "drift", "DriftSparseIndices", "compiler";
    DriftFlatPair, "drift", "DriftFlatPair", "compiler";
    DriftOrderedMatMuls, "drift", "DriftOrderedMatMuls", "compiler";
    DriftVisibilityBound, "drift", "DriftVisibilityBound", "compiler";
    DriftConvInputPrefix, "drift", "DriftConvInputPrefix", "compiler";
    DriftRecurrentView, "drift", "DriftRecurrentView", "compiler";
    DriftProjectionView, "drift", "DriftProjectionView", "compiler";
    DriftScatterExpand, "drift", "DriftScatterExpand", "compiler";
    DriftConvChannelParts, "drift", "DriftConvChannelParts", "compiler";
    DriftResizeConv, "drift", "DriftResizeConv", "compiler";
    DriftGroupSwish, "drift", "DriftGroupSwish", "compiler";
    PackedGroupedArithmeticStamp, "shared", "PackedGroupedArithmeticStamp", "required";
    StandardBlockQuantizedQdqLowering, "shared", "StandardBlockQuantizedQdqLowering", "required";
    SoftmaxFirstMoeExpansion, "shared", "SoftmaxFirstMoeExpansion", "required";
    ConvFilterFolding, "shared", "ConvFilterFolding", "cleanup";
    CompactExpand, "shared", "CompactExpand", "cleanup";
    ShareExpressions, "shared", "ShareExpressions", "cleanup";
    MicrosoftDomainLowering, "shared", "MicrosoftDomainLowering", "cleanup";
    ConstantFolding, "shared", "ConstantFolding", "cleanup";
    DeadNodeElimination, "shared", "DeadNodeElimination", "cleanup";
    SimplifyViews, "shared", "SimplifyViews", "cleanup";
    OpAttention, "shared", "OpFusion.Attention", "portable", Attention;
    OpLayerNorm, "shared", "OpFusion.LayerNorm", "portable", LayerNormalization;
    OpGelu, "shared", "OpFusion.Gelu", "portable", Gelu;
    OpMatMulBias, "shared", "OpFusion.MatMul+Bias", "portable", Projection;
    OpMatMulBiasRelu, "shared", "OpFusion.MatMul+Bias+Relu", "portable", Projection;
    QnnHtpVendorOptimizer, "qnn", "QnnHtpVendorOptimizer", "opaque";
    MlxCompiler, "mlx", "MlxCompiler", "opaque";
    AneCompiler, "ane", "AneCompiler", "opaque";
    MigraphxCompiler, "amdgpu", "MigraphxCompiler", "opaque";
    ForeignPlugin, "plugin", "ForeignPlugin", "opaque";
}

impl Fusion {
    pub fn optional(self) -> bool {
        !matches!(self.descriptor().2, "required" | "opaque" | "cleanup")
    }
}

/// Discovery proposals can be rejected later. A changed pass invocation is
/// counted once, irrespective of how many nodes its rewrite replaces.
#[derive(Default, Clone, Debug)]
pub struct Counts {
    pub attempts: usize,
    pub proposals: usize,
    pub changed: usize,
    pub skipped: usize,
}

type Report = BTreeMap<Fusion, Counts>;

#[derive(Clone, Debug, Default)]
pub struct Ablation {
    all: bool,
    disabled: BTreeSet<Fusion>,
    report: Option<Arc<Mutex<Report>>>,
}

impl Ablation {
    pub const ALL: Self = Self {
        all: true,
        disabled: BTreeSet::new(),
        report: None,
    };
    pub fn without(mut self, rules: impl IntoIterator<Item = Fusion>) -> Self {
        for parent in rules {
            self.disabled.extend(
                Fusion::RULES
                    .iter()
                    .copied()
                    .filter(|r| *r == parent || r.family() == parent),
            );
        }
        self
    }
    /// Disable only the requested sites. Family alternatives remain eligible.
    pub fn without_exact(mut self, rules: impl IntoIterator<Item = Fusion>) -> Self {
        self.disabled.extend(rules);
        self
    }
    /// A fresh collector per compilation arm. Only clones share this report.
    pub fn observed(mut self) -> Self {
        self.report = Some(Default::default());
        self
    }
    /// Import one session snapshot across a dynamic plugin boundary.
    pub fn import_counts(&self, rule: Fusion, counts: Counts) {
        self.record(rule, |c| *c = counts)
    }
    pub fn snapshot(&self) -> BTreeMap<Fusion, Counts> {
        self.report
            .as_ref()
            .map(|r| r.lock().unwrap().clone())
            .unwrap_or_default()
    }
    fn record(&self, rule: Fusion, update: impl FnOnce(&mut Counts)) {
        if let Some(report) = &self.report {
            update(report.lock().unwrap().entry(rule).or_default());
        }
    }
    pub fn allows(&self, rule: Fusion) -> bool {
        !rule.optional() || (!self.all && !self.disabled.contains(&rule))
    }
    pub fn enter(&self, rule: Fusion) -> bool {
        let enabled = self.allows(rule);
        self.record(rule, |c| {
            if enabled {
                c.attempts += 1
            } else {
                c.skipped += 1
            }
        });
        enabled
    }
    pub fn changed(&self, rule: Fusion) {
        self.record(rule, |c| c.changed += 1);
    }
    /// Used by compilers that recognize a candidate before selecting a kernel.
    pub fn select(&self, rule: Fusion) -> bool {
        self.record(rule, |c| c.proposals += 1);
        if !self.enter(rule) {
            return false;
        }
        self.changed(rule);
        true
    }
    pub fn register(&self, passes: &mut Vec<Box<dyn OptimizationPass>>) {
        if !self.all && self.disabled.is_empty() && self.report.is_none() {
            return;
        }
        *passes = std::mem::take(passes)
            .into_iter()
            .filter_map(|pass| {
                let Some(rule) = Fusion::named(pass.name()) else {
                    return Some(pass);
                };
                if !self.allows(rule) {
                    self.record(rule, |c| c.skipped += 1);
                    return None;
                }
                if self.report.is_none() {
                    return Some(pass);
                }
                Some(Box::new(Observed {
                    pass,
                    policy: self.clone(),
                    rule,
                }) as Box<dyn OptimizationPass>)
            })
            .collect();
    }
    pub fn run(
        &self,
        pass: &dyn OptimizationPass,
        graph: &mut Graph,
        ctx: &PassContext,
    ) -> Result<()> {
        let Some(rule) = Fusion::named(pass.name()) else {
            return pass.run(graph, ctx);
        };
        if !self.enter(rule) {
            return Ok(());
        }
        if self.report.is_none() {
            return pass.run(graph, ctx);
        }
        let before: Vec<_> = graph
            .nodes()
            .values()
            .map(|n| (n.id(), n.domain().to_owned(), n.op_type.clone()))
            .collect();
        pass.run(graph, ctx)?;
        if before.len() != graph.num_nodes()
            || before.iter().any(|(id, domain, op)| {
                graph
                    .nodes()
                    .get(*id)
                    .is_none_or(|n| n.domain() != domain || n.op_type != *op)
            })
        {
            self.changed(rule);
        }
        Ok(())
    }
}

struct Observed {
    pass: Box<dyn OptimizationPass>,
    policy: Ablation,
    rule: Fusion,
}
impl OptimizationPass for Observed {
    fn name(&self) -> &str {
        self.pass.name()
    }
    fn set_fusion_boundary(&mut self, boundary: FusionBoundary) {
        self.pass.set_fusion_boundary(boundary)
    }
    fn run(&self, g: &mut Graph, ctx: &PassContext) -> Result<()> {
        self.policy.run(self.pass.as_ref(), g, ctx)
    }
    fn closed_replacements(&self, g: &Graph) -> Result<Vec<ClosedReplacement>> {
        let r = self.pass.closed_replacements(g)?;
        self.policy.record(self.rule, |c| c.proposals += r.len());
        Ok(r)
    }
    fn closed_device_replacements(&self, g: &Graph) -> Result<Vec<DeviceClosedReplacement>> {
        let r = self.pass.closed_device_replacements(g)?;
        self.policy.record(self.rule, |c| c.proposals += r.len());
        Ok(r)
    }
    fn uses_owned_reshape_facts(&self) -> bool {
        self.pass.uses_owned_reshape_facts()
    }
    fn postconditions(&self, g: &Graph) -> Result<()> {
        self.pass.postconditions(g)
    }
}

pub fn builtin_patterns() -> impl Iterator<Item = Box<dyn OptimizationPass>> {
    struct Single(String, crate::OpFusion);
    impl OptimizationPass for Single {
        fn name(&self) -> &str {
            &self.0
        }
        fn run(&self, g: &mut Graph, ctx: &PassContext) -> Result<()> {
            self.1.run(g, ctx)
        }
    }
    crate::default_fusion_patterns().into_iter().map(|p| {
        Box::new(Single(
            format!("OpFusion.{}", p.pattern_name()),
            crate::OpFusion::with_patterns(vec![p]),
        )) as Box<dyn OptimizationPass>
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn registration_is_total_and_scoped() {
        for &r in Fusion::RULES {
            assert_eq!(Fusion::named(r.descriptor().1), Some(r));
            assert_eq!(Ablation::ALL.allows(r), !r.optional());
            assert_eq!(r.family().family(), r.family());
        }
        let single = Ablation::default().without_exact([Fusion::Projection]);
        assert!(!single.allows(Fusion::Projection));
        assert!(single.allows(Fusion::CpuProjectionFusion));
        for p in builtin_patterns() {
            assert!(Fusion::named(p.name()).is_some(), "{}", p.name())
        }
        let policy = Ablation::default().without([Fusion::Projection]).observed();
        assert!(!policy.clone().select(Fusion::CpuProjectionFusion));
        assert_eq!(policy.snapshot()[&Fusion::CpuProjectionFusion].skipped, 1);
        assert!(Ablation::default().allows(Fusion::CpuProjectionFusion));
        assert!(policy.observed().snapshot().is_empty());
    }
}

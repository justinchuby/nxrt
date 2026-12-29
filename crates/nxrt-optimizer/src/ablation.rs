//! Per-instance controls for differential tests. Only explicitly enrolled
//! optional passes can be removed. Unknown and required passes always run.
use crate::OptimizationPass;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fusion {
    AffineMatMul,
    PackedGather,
    PackedGrouped,
    PackedMatMul,
    ParallelPacked,
    PackedBias,
    PackedGroupedSwiGlu,
    PackedSwiGlu,
    PackedSibling,
    PackedShortConv,
    PackedEpilogue,
    LinearAttention,
    Attention,
    RotaryEmbedding,
    LayerNormalization,
    RmsNormalization,
    Gelu,
    Activation,
    Gate,
    Projection,
}

/// A, B and grouped controls use the same pass order and arithmetic policy.
/// This never disables mandatory transforms or changes the source graph.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ablation(u64);

impl Ablation {
    /// Disable all explicitly enrolled optional fusion families.
    pub const ALL: Self = Self(u64::MAX);

    pub fn without(mut self, rules: impl IntoIterator<Item = Fusion>) -> Self {
        for rule in rules {
            self.0 |= 1 << rule as u8;
        }
        self
    }

    pub fn allows(self, rule: Fusion) -> bool {
        self.0 & (1 << rule as u8) == 0
    }

    pub fn filter(self, passes: &mut Vec<Box<dyn OptimizationPass>>) {
        passes.retain(|pass| {
            self.allows(match pass.name() {
                "AffineMatMulFusion" => Fusion::AffineMatMul,
                "DequantizePackedGatherFusion" => Fusion::PackedGather,
                "QuantizedGroupedFusion" => Fusion::PackedGrouped,
                "PackedMatMulFusion" => Fusion::PackedMatMul,
                "ParallelPackedMatMulFusion" => Fusion::ParallelPacked,
                "PackedBiasEpilogue" => Fusion::PackedBias,
                "PackedGroupedSwiGluFusion" => Fusion::PackedGroupedSwiGlu,
                _ => return true,
            })
        });
    }
}

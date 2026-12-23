//! Synchronous composition of chronological FP32 convolution histories.
use super::*;
use nxrt_ir::state::ConvChainRegion;

/// Dense [C,1,K], optional [C] and chronological [B,C,H] for one stage.
/// Only the first signal crosses the input boundary.
pub struct ConvOperands<'a> {
    pub weights: &'a [f32],
    pub bias: Option<&'a [f32]>,
    pub history: &'a [f32],
}

pub struct ConvChainDispatch<'a> {
    region: &'a ConvChainRegion,
    input: &'a [f32],
    operands: Vec<ConvOperands<'a>>,
    accepted: usize,
}

impl<'a> ConvChainDispatch<'a> {
    pub fn bind(
        region: &'a ConvChainRegion,
        input: &'a [f32],
        operands: Vec<ConvOperands<'a>>,
        accepted: usize,
    ) -> Result<Self> {
        let stages = region.stages();
        let rows = stages[0].batch() * stages[0].channels();
        if operands.len() != stages.len() || accepted > input.len() / rows {
            return Err(EpError::KernelFailed(format!(
                "Cannot bind {} operand sets and cut {accepted} for {} filters and {} samples per row. Supply every stage and a valid prefix",
                operands.len(),
                stages.len(),
                input.len() / rows
            )));
        }
        // Every stage preserves [B,C,L]. Validate the common signal extent
        // and each private port with the same rules as standalone execution.
        for (r, op) in stages.iter().zip(&operands) {
            ConvDispatch::bind(
                r,
                ConvChunk {
                    input,
                    weights: op.weights,
                    bias: op.bias,
                },
                op.history,
                0,
            )?;
        }
        Ok(Self {
            region,
            input,
            operands,
            accepted,
        })
    }
    pub fn region(&self) -> &ConvChainRegion {
        self.region
    }
    pub fn input(&self) -> &[f32] {
        self.input
    }
    pub fn operands(&self) -> &[ConvOperands<'a>] {
        &self.operands
    }
    pub fn accepted(&self) -> usize {
        self.accepted
    }
}

/// Full final signal and each stage's raw history *at the cut*. The caller
/// compacts the signal per row and owns the publication decision.
pub struct ConvChainOutput {
    pub signal: Vec<f32>,
    pub histories: Vec<Vec<f32>>,
}

impl StateRegion for ConvChainRegion {
    type Invocation<'a> = ConvChainDispatch<'a>;
    type Completion = ConvChainOutput;
    const PROFILE: &'static str = "ai.onnx/29/causal-conv-chain-f32-sync";
    fn nodes(&self) -> &[NodeId] {
        self.nodes()
    }
    fn compiler(ep: &dyn ExecutionProvider) -> Option<&dyn StateCompiler<Self>> {
        ep.conv_chain_compiler()
    }
    fn source<'a>(call: &'a ConvChainDispatch<'_>) -> &'a Self {
        call.region
    }
    fn validate_completion(call: &ConvChainDispatch<'_>, out: &ConvChainOutput) -> Result<()> {
        if out.signal.len() != call.input.len()
            || out.histories.len() != call.operands.len()
            || out
                .histories
                .iter()
                .zip(&call.operands)
                .any(|(next, op)| next.len() != op.history.len())
        {
            return Err(EpError::KernelFailed(format!(
                "Incomplete convolution chain result at cut {}. Expected {} signal samples and histories {:?}, got {} and {:?}. Discard the candidate",
                call.accepted,
                call.input.len(),
                call.operands
                    .iter()
                    .map(|s| s.history.len())
                    .collect::<Vec<_>>(),
                out.signal.len(),
                out.histories.iter().map(Vec::len).collect::<Vec<_>>()
            )));
        }
        Ok(())
    }
}

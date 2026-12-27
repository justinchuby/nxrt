use super::{FrameBankEntry, clone_output, output_indices};
use anyhow::{Context, Result, bail};
use nxrt_session::{InferenceSession, Tensor};

/// One propagated frame's memory inputs after mask policy, before encoding.
pub struct PlannedFrameMemory<'a> {
    pub slot: usize,
    pub raw_vision_features: &'a Tensor,
    pub mask_logits: &'a Tensor,
    pub object_score_logits: &'a Tensor,
    pub pointer: &'a Tensor,
}

/// Unpublished memory for one frame. Keep it private until the entire frame
/// update is ready to commit.
pub struct EncodedFrameMemory {
    features: Tensor,
    positions: Tensor,
}

impl EncodedFrameMemory {
    pub fn entry<'a>(&'a self, slot: usize, pointer: &'a Tensor) -> FrameBankEntry<'a> {
        FrameBankEntry {
            slot,
            features: &self.features,
            positions: &self.positions,
            pointer,
        }
    }
}

/// Runs a prepared spatial memory graph after the caller applies mask policy.
/// The graph determines the mask transform and whether occlusion scores apply.
pub struct FrameMemoryEncoder {
    session: InferenceSession,
    outputs: [usize; 2],
    encode_presence: bool,
}

impl FrameMemoryEncoder {
    pub fn new(session: InferenceSession) -> Result<Self> {
        let outputs = output_indices(&session, ["memory_features", "memory_positions"])
            .context("validate outputs of the spatial memory-entry graph")?;
        let encode_presence = session
            .inputs()
            .iter()
            .any(|port| port.name == "object_score_logits");
        Ok(Self {
            session,
            outputs,
            encode_presence,
        })
    }

    /// Use raw raster-major vision features, not the attention-conditioned map.
    /// Pass policy-final logits and presence scores; scores are read only if the
    /// graph declares an occlusion input.
    pub fn encode(
        &mut self,
        raw_vision_features: &Tensor,
        mask_logits: &Tensor,
        object_score_logits: &Tensor,
    ) -> Result<EncodedFrameMemory> {
        let normalized;
        let mut feeds = vec![
            ("vision_features", raw_vision_features),
            ("mask_logits", mask_logits),
        ];
        if self.encode_presence {
            let score = match object_score_logits.shape.as_slice() {
                [_, 1] => object_score_logits,
                [batch, 1, 1] => {
                    normalized = Tensor::from_raw(
                        object_score_logits.dtype,
                        vec![*batch, 1],
                        object_score_logits.try_as_host_bytes()?,
                    )
                    .context("bind object presence to the memory encoder")?;
                    &normalized
                }
                shape => bail!(
                    "memory object_score_logits has shape {shape:?}; supply policy scores shaped [batch, 1] or prediction scores shaped [batch, 1, 1]"
                ),
            };
            feeds.push(("object_score_logits", score));
        }
        let result = self
            .session
            .run(&feeds)
            .context("encode planned mask logits with the raw frame features")?;
        let [features, positions] = self.outputs;
        Ok(EncodedFrameMemory {
            features: clone_output(&result, features)?,
            positions: clone_output(&result, positions)?,
        })
    }
}

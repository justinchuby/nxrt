use super::{FrameDetectorPrompt, clone_output, output_indices};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_session::{InferenceSession, Tensor};

/// Projected token rows paired with the same keep mask used by the encoder.
pub struct EncodedFramePrompt {
    id: usize,
    features: Tensor,
    mask: Tensor,
}

impl EncodedFramePrompt {
    pub fn as_prompt(&self) -> FrameDetectorPrompt<'_> {
        FrameDetectorPrompt {
            id: self.id,
            features: &self.features,
            mask: &self.mask,
        }
    }
}

/// Run a prepared prompt projection once and reuse its result across frames.
pub struct FramePromptEncoder {
    session: InferenceSession,
    output: usize,
}

impl FramePromptEncoder {
    /// Select the output containing per-token projected features, not a pooled vector.
    pub fn new(session: InferenceSession, projected_output: &str) -> Result<Self> {
        let [output] = output_indices(&session, [projected_output])
            .context("validate the frame prompt projection output")?;
        Ok(Self { session, output })
    }

    /// Encode one unbatched token stream with its matching keep mask.
    pub fn encode(
        &mut self,
        id: usize,
        tokens: &[i64],
        keep: &[bool],
    ) -> Result<EncodedFramePrompt> {
        ensure!(
            !tokens.is_empty() && tokens.len() == keep.len(),
            "frame prompt {id} has {} token IDs and {} keep flags; supply one flag for each token in a nonempty prompt",
            tokens.len(),
            keep.len()
        );
        let shape = [1, tokens.len()];
        let input_ids = Tensor::from_i64(&shape, tokens)?;
        let attention = keep.iter().copied().map(i64::from).collect::<Vec<_>>();
        let attention_mask = Tensor::from_i64(&shape, &attention)?;
        let result = self
            .session
            .run(&[
                ("input_ids", &input_ids),
                ("attention_mask", &attention_mask),
            ])
            .with_context(|| format!("encode detector prompt {id}"))?;
        let features = clone_output(&result, self.output)?;
        ensure!(
            matches!(features.shape.as_slice(), [1, length, width] if *length == tokens.len() && *width > 0),
            "frame prompt {id} projection has shape {:?}; select the output shaped [1, {}, detector_width] rather than a pooled vector",
            features.shape,
            tokens.len()
        );
        let mask = keep.iter().copied().map(u8::from).collect::<Vec<_>>();
        let mask = Tensor::from_raw(DataType::Bool, shape.to_vec(), &mask)?;
        Ok(EncodedFramePrompt { id, features, mask })
    }
}

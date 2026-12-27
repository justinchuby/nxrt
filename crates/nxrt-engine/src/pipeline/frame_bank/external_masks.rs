use super::{
    EncodedFrameMemory, FrameBankEntry, FrameBankRuntime, FrameBankSnapshot, FrameMemoryEncoder,
    PlannedFrameMemory, clone_output, output_indices,
};
use anyhow::{Context, Result, ensure};
use nxrt_session::{InferenceSession, Tensor, state::VersionPin};
use std::collections::HashSet;

/// One external mask and the raw tracker features for its frame-bank slot.
pub struct ExternalMaskFrame<'a> {
    pub slot: usize,
    pub mask: &'a Tensor,
    pub image_embeddings: &'a Tensor,
    /// Raw coarse features in the memory encoder's raster-major layout.
    pub vision_features: &'a Tensor,
    pub fine_features: &'a Tensor,
    pub middle_features: &'a Tensor,
}

pub struct ExternalMaskPrediction {
    pub slot: usize,
    pub selected_mask_logits: Tensor,
    pub high_res_mask_logits: Tensor,
    pub iou_scores: Tensor,
    pub object_score_logits: Tensor,
    pub object_pointer: Tensor,
}

pub struct InitializedExternalMaskBatch<M> {
    pub version: VersionPin<FrameBankSnapshot<M>>,
    /// Predictions in request order, returned only after the batch commits.
    pub predictions: Vec<ExternalMaskPrediction>,
}

/// Runs prepared tensor-only prediction and memory-entry graphs over Host
/// tensors. The memory graph must encode external-mask logits in sigmoid mode.
/// Detection, placement, and admission to frame slots remain caller-owned.
pub struct ExternalMaskFrameInitializer {
    prediction: InferenceSession,
    prediction_outputs: [usize; 5],
    memory: FrameMemoryEncoder,
}

impl ExternalMaskFrameInitializer {
    pub fn new(prediction: InferenceSession, memory: InferenceSession) -> Result<Self> {
        let prediction_outputs = output_indices(
            &prediction,
            [
                "selected_mask_logits",
                "high_res_mask_logits",
                "iou_scores",
                "object_score_logits",
                "object_pointer",
            ],
        )
        .context("validate outputs of the external-mask prediction graph")?;
        Ok(Self {
            prediction,
            prediction_outputs,
            memory: FrameMemoryEncoder::new(memory)?,
        })
    }

    /// Commit precomputed propagation entries, detector-seeded entries, and
    /// caller metadata in one version. Each replacement needs its own slot.
    /// A failed prediction, encoding, or write publishes no new version.
    pub fn commit_batch<M>(
        &mut self,
        bank: &mut FrameBankRuntime<M>,
        prior: &VersionPin<FrameBankSnapshot<M>>,
        propagated: &[FrameBankEntry<'_>],
        frames: &[ExternalMaskFrame<'_>],
        metadata: M,
    ) -> Result<InitializedExternalMaskBatch<M>> {
        validate_distinct_slots(propagated.iter().map(|entry| entry.slot), frames)?;
        self.commit_distinct_batch(bank, prior, propagated, frames, metadata)
    }

    /// Encode policy-final propagated masks and initialize new external masks
    /// before publishing either set of entries. The propagated encoder is
    /// separate because its mask transform can differ from initialization.
    pub fn commit_planned_batch<M>(
        &mut self,
        bank: &mut FrameBankRuntime<M>,
        prior: &VersionPin<FrameBankSnapshot<M>>,
        encoder: &mut FrameMemoryEncoder,
        propagated: &[PlannedFrameMemory<'_>],
        frames: &[ExternalMaskFrame<'_>],
        metadata: M,
    ) -> Result<InitializedExternalMaskBatch<M>> {
        validate_distinct_slots(propagated.iter().map(|frame| frame.slot), frames)?;
        let encoded = propagated
            .iter()
            .map(|frame| {
                encoder
                    .encode(
                        frame.raw_vision_features,
                        frame.mask_logits,
                        frame.object_score_logits,
                    )
                    .with_context(|| {
                        format!("encode propagated memory at frame-bank slot {}", frame.slot)
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let entries = encoded
            .iter()
            .zip(propagated)
            .map(|(memory, frame)| memory.entry(frame.slot, frame.pointer))
            .collect::<Vec<_>>();
        self.commit_distinct_batch(bank, prior, &entries, frames, metadata)
    }

    fn commit_distinct_batch<M>(
        &mut self,
        bank: &mut FrameBankRuntime<M>,
        prior: &VersionPin<FrameBankSnapshot<M>>,
        propagated: &[FrameBankEntry<'_>],
        frames: &[ExternalMaskFrame<'_>],
        metadata: M,
    ) -> Result<InitializedExternalMaskBatch<M>> {
        let mut predictions = Vec::with_capacity(frames.len());
        let mut fields = Vec::with_capacity(frames.len());
        for frame in frames {
            let (prediction, memory) = self.prepare(frame).with_context(|| {
                format!("initialize external mask at frame-bank slot {}", frame.slot)
            })?;
            predictions.push(prediction);
            fields.push(memory);
        }

        let initialized = predictions
            .iter()
            .zip(&fields)
            .map(|(prediction, memory)| memory.entry(prediction.slot, &prediction.object_pointer));
        let entries = propagated
            .iter()
            .copied()
            .chain(initialized)
            .collect::<Vec<_>>();
        let version = bank.commit(prior, &entries, metadata)?;
        Ok(InitializedExternalMaskBatch {
            version,
            predictions,
        })
    }

    fn prepare(
        &mut self,
        frame: &ExternalMaskFrame<'_>,
    ) -> Result<(ExternalMaskPrediction, EncodedFrameMemory)> {
        let prediction = self
            .prediction
            .run(&[
                ("input_masks", frame.mask),
                ("image_embeddings", frame.image_embeddings),
                ("high_res_features.0", frame.fine_features),
                ("high_res_features.1", frame.middle_features),
            ])
            .context("predict the external mask and its propagation pointer")?;
        let [low, high, iou, score, pointer] = self.prediction_outputs;
        let prediction = ExternalMaskPrediction {
            slot: frame.slot,
            selected_mask_logits: clone_output(&prediction, low)?,
            high_res_mask_logits: clone_output(&prediction, high)?,
            iou_scores: clone_output(&prediction, iou)?,
            object_score_logits: clone_output(&prediction, score)?,
            object_pointer: clone_output(&prediction, pointer)?,
        };
        let memory = self
            .memory
            .encode(
                frame.vision_features,
                &prediction.high_res_mask_logits,
                &prediction.object_score_logits,
            )
            .context("encode the external prediction with the raw frame features")?;
        Ok((prediction, memory))
    }
}

fn validate_distinct_slots(
    propagated: impl Iterator<Item = usize>,
    frames: &[ExternalMaskFrame<'_>],
) -> Result<()> {
    let mut slots = HashSet::new();
    for slot in propagated.chain(frames.iter().map(|frame| frame.slot)) {
        ensure!(
            slots.insert(slot),
            "duplicate frame-bank slot {slot}; assign each propagated or initialized entry its own slot",
        );
    }
    Ok(())
}

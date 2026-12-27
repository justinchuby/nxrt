use super::{FrameBankEntry, FrameBankRuntime, FrameBankSnapshot};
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
    memory: InferenceSession,
    memory_outputs: [usize; 2],
    encode_presence: bool,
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
        let memory_outputs = output_indices(&memory, ["memory_features", "memory_positions"])
            .context("validate outputs of the spatial memory-entry graph")?;
        let encode_presence = memory
            .inputs()
            .iter()
            .any(|port| port.name == "object_score_logits");
        Ok(Self {
            prediction,
            prediction_outputs,
            memory,
            memory_outputs,
            encode_presence,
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
        let mut slots = HashSet::new();
        for slot in propagated
            .iter()
            .map(|entry| entry.slot)
            .chain(frames.iter().map(|frame| frame.slot))
        {
            ensure!(
                slots.insert(slot),
                "duplicate frame-bank slot {slot}; assign each propagated or initialized entry its own slot",
            );
        }
        let mut predictions = Vec::with_capacity(frames.len());
        let mut fields = Vec::with_capacity(frames.len());
        for frame in frames {
            let (prediction, memory) = self.prepare(frame).with_context(|| {
                format!("initialize external mask at frame-bank slot {}", frame.slot)
            })?;
            predictions.push(prediction);
            fields.push(memory);
        }
        let initialized =
            predictions
                .iter()
                .zip(&fields)
                .map(|(prediction, [features, positions])| FrameBankEntry {
                    slot: prediction.slot,
                    features,
                    positions,
                    pointer: &prediction.object_pointer,
                });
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
    ) -> Result<(ExternalMaskPrediction, [Tensor; 2])> {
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
        let score = if self.encode_presence {
            let score = &prediction.object_score_logits;
            let [batch, 1, 1] = score.shape.as_slice() else {
                anyhow::bail!(
                    "external prediction object_score_logits has shape {:?}; expected [batch, 1, 1] for the memory encoder",
                    score.shape,
                );
            };
            Some(
                Tensor::from_raw(score.dtype, vec![*batch, 1], score.try_as_host_bytes()?)
                    .context("bind the external object presence to the memory encoder")?,
            )
        } else {
            None
        };
        let mut feeds = vec![
            ("vision_features", frame.vision_features),
            ("mask_logits", &prediction.high_res_mask_logits),
        ];
        if let Some(score) = &score {
            feeds.push(("object_score_logits", score));
        }
        let memory = self
            .memory
            .run(&feeds)
            .context("encode the external prediction with the raw frame features")?;
        let [features, positions] = self.memory_outputs;
        Ok((
            prediction,
            [
                clone_output(&memory, features)?,
                clone_output(&memory, positions)?,
            ],
        ))
    }
}

fn output_indices<const N: usize>(
    session: &InferenceSession,
    names: [&str; N],
) -> Result<[usize; N]> {
    let mut indices = [0; N];
    for (index, name) in indices.iter_mut().zip(names) {
        *index = session
            .outputs()
            .iter()
            .position(|port| port.name == name)
            .with_context(|| {
                format!("missing output {name:?}; provide a graph that declares this port")
            })?;
    }
    Ok(indices)
}

fn clone_output(outputs: &[Tensor], index: usize) -> Result<Tensor> {
    outputs.get(index).cloned().with_context(|| {
        format!(
            "prepared graph returned {} outputs; expected output index {index}",
            outputs.len()
        )
    })
}

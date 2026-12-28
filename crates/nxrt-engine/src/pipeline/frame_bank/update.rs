use super::{
    ExternalMaskFrame, ExternalMaskFrameInitializer, FrameBankRuntime, FrameBankSnapshot,
    FrameHistory, FrameMemoryEncoder, FramePropagation, FramePropagationInput,
    InitializedExternalMaskBatch, PlannedFrameMemory, PropagatedFrame,
};
use anyhow::{Context, Result};
use nxrt_session::{Tensor, state::VersionPin};

/// Inputs for one track's prediction. Every track reads the same pinned version.
pub struct FramePredictionRequest<'a> {
    pub history: FrameHistory<'a>,
    pub input: FramePropagationInput<'a>,
}

/// Policy-final memory inputs for one prediction retained by the caller.
pub struct PropagatedFrameUpdate {
    pub prediction_index: usize,
    pub slot: usize,
    pub mask_logits: Tensor,
    pub object_score_logits: Tensor,
}

/// A new track's selected mask and the borrowed features of its frame.
pub struct ExternalFrameUpdate<'a> {
    pub slot: usize,
    /// Owned so the policy can construct it after examining predictions.
    pub mask: Tensor,
    pub image_embeddings: &'a Tensor,
    pub vision_features: &'a Tensor,
    pub fine_features: &'a Tensor,
    pub middle_features: &'a Tensor,
}

/// Decisions for one frame. Omitted predictions do not write memory.
pub struct FrameUpdatePlan<'a, M> {
    pub propagated: Vec<PropagatedFrameUpdate>,
    pub external_masks: Vec<ExternalFrameUpdate<'a>>,
    pub metadata: M,
}

pub struct FrameUpdateResult<M> {
    /// Raw predictions in request order, returned only after commit.
    pub propagated: Vec<PropagatedFrame>,
    pub initialized: InitializedExternalMaskBatch<M>,
}

/// Execute a frame against one committed history, with caller-owned mask policy.
pub struct FrameUpdateRuntime {
    propagation: FramePropagation,
    memory: FrameMemoryEncoder,
    initialization: ExternalMaskFrameInitializer,
}

impl FrameUpdateRuntime {
    pub fn new(
        propagation: FramePropagation,
        memory: FrameMemoryEncoder,
        initialization: ExternalMaskFrameInitializer,
    ) -> Self {
        Self {
            propagation,
            memory,
            initialization,
        }
    }

    /// Predict from a common snapshot, apply policy, then publish all memory and
    /// metadata together. Failed prediction, planning, or encoding commits nothing.
    pub fn update<'a, M>(
        &mut self,
        bank: &mut FrameBankRuntime<M>,
        requests: Vec<FramePredictionRequest<'_>>,
        plan: impl FnOnce(&M, &[PropagatedFrame]) -> Result<FrameUpdatePlan<'a, M>>,
    ) -> Result<FrameUpdateResult<M>> {
        self.update_with_output(bank, requests, |metadata, predictions| {
            Ok((plan(metadata, predictions)?, ()))
        })
        .map(|(result, ())| result)
    }

    /// Like [`Self::update`], but return caller-prepared output only after the
    /// matching frame commits. Output does not become part of pinned history.
    pub fn update_with_output<'a, M, O>(
        &mut self,
        bank: &mut FrameBankRuntime<M>,
        requests: Vec<FramePredictionRequest<'_>>,
        plan: impl FnOnce(&M, &[PropagatedFrame]) -> Result<(FrameUpdatePlan<'a, M>, O)>,
    ) -> Result<(FrameUpdateResult<M>, O)> {
        let prior = bank.pin()?;
        self.update_pinned(bank, &prior, requests, plan)
    }

    pub(super) fn update_pinned<'a, M, O>(
        &mut self,
        bank: &mut FrameBankRuntime<M>,
        prior: &VersionPin<FrameBankSnapshot<M>>,
        requests: Vec<FramePredictionRequest<'_>>,
        plan: impl FnOnce(&M, &[PropagatedFrame]) -> Result<(FrameUpdatePlan<'a, M>, O)>,
    ) -> Result<(FrameUpdateResult<M>, O)> {
        let mut propagated = Vec::with_capacity(requests.len());
        let mut raw_features = Vec::with_capacity(requests.len());
        for (index, request) in requests.into_iter().enumerate() {
            raw_features.push(request.input.vision_features);
            propagated.push(
                self.propagation
                    .predict(bank, prior, request.history, request.input)
                    .with_context(|| {
                        format!("predict continuing track at request index {index}")
                    })?,
            );
        }
        let (plan, output) = plan(prior.get().metadata(), &propagated)
            .context("plan the frame update from its committed history and predictions")?;
        let entries = plan
            .propagated
            .iter()
            .map(|update| {
                let index = update.prediction_index;
                let prediction = propagated.get(index).with_context(|| {
                    format!(
                        "frame-bank slot {} references prediction {index}, but only {} predictions were made; use indices from this frame's request order",
                        update.slot,
                        propagated.len()
                    )
                })?;
                Ok(PlannedFrameMemory {
                    slot: update.slot,
                    raw_vision_features: raw_features[index],
                    mask_logits: &update.mask_logits,
                    object_score_logits: &update.object_score_logits,
                    pointer: &prediction.object_pointer,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let external = plan
            .external_masks
            .iter()
            .map(|update| ExternalMaskFrame {
                slot: update.slot,
                mask: &update.mask,
                image_embeddings: update.image_embeddings,
                vision_features: update.vision_features,
                fine_features: update.fine_features,
                middle_features: update.middle_features,
            })
            .collect::<Vec<_>>();
        let initialized = self.initialization.commit_planned_batch(
            bank,
            prior,
            &mut self.memory,
            &entries,
            &external,
            plan.metadata,
        )?;
        Ok((
            FrameUpdateResult {
                propagated,
                initialized,
            },
            output,
        ))
    }
}

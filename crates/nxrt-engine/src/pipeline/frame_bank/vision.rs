use super::{
    DetectedFrame, ExternalFrameUpdate, FrameDetectorPrompt, FramePropagationInput,
    PyramidFrameDetector, clone_output, output_indices,
};
use anyhow::{Context, Result};
use nxrt_session::{InferenceSession, Tensor};

/// One frame's tracker features and unfiltered detector results.
pub struct PreparedTrackingFrame {
    fine: Tensor,
    middle: Tensor,
    coarse: Tensor,
    raster: Tensor,
    positions: Tensor,
    pub detections: Vec<(usize, DetectedFrame)>,
}

impl PreparedTrackingFrame {
    /// Raw coarse map used by the unconditioned tracker decoder.
    pub fn image_embeddings(&self) -> &Tensor {
        &self.coarse
    }

    pub fn propagation_input(&self) -> FramePropagationInput<'_> {
        FramePropagationInput {
            vision_features: &self.raster,
            vision_positions: &self.positions,
            fine_features: &self.fine,
            middle_features: &self.middle,
        }
    }

    /// Bind a policy-selected external mask to this frame's unconditioned maps.
    pub fn external_update(&self, slot: usize, mask: Tensor) -> ExternalFrameUpdate<'_> {
        ExternalFrameUpdate {
            slot,
            mask,
            image_embeddings: &self.coarse,
            vision_features: &self.raster,
            fine_features: &self.fine,
            middle_features: &self.middle,
        }
    }
}

/// Prepare the detector and tracker inputs from the same normalized frame.
/// Detection and tracking use separate feature pyramids.
pub struct TrackingFrameVision {
    tracker: InferenceSession,
    tracker_outputs: [usize; 5],
    detector: PyramidFrameDetector,
}

impl TrackingFrameVision {
    pub fn new(tracker: InferenceSession, detector: PyramidFrameDetector) -> Result<Self> {
        let tracker_outputs = output_indices(
            &tracker,
            [
                "high_res_features.0",
                "high_res_features.1",
                "image_embeddings",
                "vision_features",
                "vision_positions",
            ],
        )
        .context("validate outputs of the prepared tracker vision graph")?;
        Ok(Self {
            tracker,
            tracker_outputs,
            detector,
        })
    }

    /// Preserve prompt order. An empty prompt list runs only tracker vision.
    pub fn prepare(
        &mut self,
        pixels: &Tensor,
        prompts: &[FrameDetectorPrompt<'_>],
    ) -> Result<PreparedTrackingFrame> {
        let detections = if prompts.is_empty() {
            Vec::new()
        } else {
            self.detector.detect_frame(pixels, prompts)?
        };
        let tracker = self
            .tracker
            .run(&[("pixel_values", pixels)])
            .context("prepare tracker vision features for the frame")?;
        let [fine, middle, coarse, raster, positions] = self.tracker_outputs;
        Ok(PreparedTrackingFrame {
            fine: clone_output(&tracker, fine)?,
            middle: clone_output(&tracker, middle)?,
            coarse: clone_output(&tracker, coarse)?,
            raster: clone_output(&tracker, raster)?,
            positions: clone_output(&tracker, positions)?,
            detections,
        })
    }
}

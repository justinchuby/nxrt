use super::{
    DetectedFrame, ExternalFrameUpdate, FrameBankRuntime, FrameBankSnapshot, FrameDetectorPrompt,
    FrameHistory, FramePredictionRequest, FramePropagationInput, FrameUpdatePlan,
    FrameUpdateResult, FrameUpdateRuntime, PropagatedFrame, PyramidFrameDetector, clone_output,
    output_indices,
};
use anyhow::{Context, Result, ensure};
use nxrt_preprocess::image::{ImagePreprocessor, ImageTensorBundle, ImageTensorData};
use nxrt_session::{
    InferenceSession, Tensor,
    state::{StateVersion, VersionPin},
};
use std::num::NonZeroUsize;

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
}

/// Prepared inputs for one normalized frame. Histories select continuing tracks
/// in caller order; an empty prompt list skips detection.
pub struct TrackingFrameRequest<'a> {
    /// Version whose placements were used to select `histories`.
    pub expected_version: &'a StateVersion,
    pub pixels: &'a Tensor,
    pub prompts: &'a [FrameDetectorPrompt<'a>],
    pub histories: Vec<FrameHistory<'a>>,
}

/// One encoded image frame and its selected detector prompts and track histories.
pub struct EncodedTrackingFrameRequest<'a> {
    /// Version whose placements were used to select `histories`.
    pub expected_version: &'a StateVersion,
    pub image: &'a [u8],
    pub prompts: &'a [FrameDetectorPrompt<'a>],
    pub histories: Vec<FrameHistory<'a>>,
}

/// One preprocessed frame whose bundle includes `pixel_values` and `original_sizes`.
pub struct PreprocessedTrackingFrameRequest<'a> {
    pub expected_version: &'a StateVersion,
    pub bundle: &'a ImageTensorBundle,
    pub prompts: &'a [FrameDetectorPrompt<'a>],
    pub histories: Vec<FrameHistory<'a>>,
}

/// Run prepared frame vision, tracking and atomic publication without making
/// model-specific association or history-placement decisions.
pub struct TrackingFrameRuntime {
    vision: TrackingFrameVision,
    update: FrameUpdateRuntime,
}

impl TrackingFrameRuntime {
    pub fn new(vision: TrackingFrameVision, update: FrameUpdateRuntime) -> Self {
        Self { vision, update }
    }

    /// Decode and preprocess one image before executing the frame. The policy
    /// sees source height and width for mask projection. Decode and validation
    /// failures never reach policy or publish state.
    pub fn run_encoded<M, O>(
        &mut self,
        bank: &mut FrameBankRuntime<M>,
        preprocessor: &ImagePreprocessor,
        request: EncodedTrackingFrameRequest<'_>,
        plan: impl for<'frame> FnOnce(
            &M,
            &'frame PreparedTrackingFrame,
            &[PropagatedFrame],
            [NonZeroUsize; 2],
        ) -> Result<(FrameUpdatePlan<'frame, M>, O)>,
    ) -> Result<(FrameUpdateResult<M>, O)> {
        let prior = pin_history_version(bank, request.expected_version)?;
        let bundle = preprocessor
            .preprocess_encoded([request.image])
            .context("preprocess the encoded tracking frame")?;
        self.run_preprocessed_pinned(
            bank,
            &prior,
            PreprocessedTrackingFrameRequest {
                expected_version: request.expected_version,
                bundle: &bundle,
                prompts: request.prompts,
                histories: request.histories,
            },
            plan,
        )
    }

    /// Validate and run one frame from a compiled image program, regardless of
    /// whether it originated from a still image or a decoded video frame.
    pub fn run_preprocessed<M, O>(
        &mut self,
        bank: &mut FrameBankRuntime<M>,
        request: PreprocessedTrackingFrameRequest<'_>,
        plan: impl for<'frame> FnOnce(
            &M,
            &'frame PreparedTrackingFrame,
            &[PropagatedFrame],
            [NonZeroUsize; 2],
        ) -> Result<(FrameUpdatePlan<'frame, M>, O)>,
    ) -> Result<(FrameUpdateResult<M>, O)> {
        let prior = pin_history_version(bank, request.expected_version)?;
        self.run_preprocessed_pinned(bank, &prior, request, plan)
    }

    fn run_preprocessed_pinned<M, O>(
        &mut self,
        bank: &mut FrameBankRuntime<M>,
        prior: &VersionPin<FrameBankSnapshot<M>>,
        request: PreprocessedTrackingFrameRequest<'_>,
        plan: impl for<'frame> FnOnce(
            &M,
            &'frame PreparedTrackingFrame,
            &[PropagatedFrame],
            [NonZeroUsize; 2],
        ) -> Result<(FrameUpdatePlan<'frame, M>, O)>,
    ) -> Result<(FrameUpdateResult<M>, O)> {
        let bundle = request.bundle;
        let original = bundle.tensor("original_sizes").context(
            "tracking frame preprocessing must emit Int64 original_sizes in height-width order",
        )?;
        let ImageTensorData::Int64(size) = &original.data else {
            anyhow::bail!("tracking frame original_sizes must contain Int64 height and width");
        };
        ensure!(
            original.shape == [1, 2],
            "tracking frame original_sizes has shape {:?}; expected [1, 2]",
            original.shape
        );
        let &[height, width] = size.as_slice() else {
            anyhow::bail!("tracking frame original_sizes must contain exactly two values");
        };
        let dimension = |n| usize::try_from(n).ok().and_then(NonZeroUsize::new);
        let original_size = [
            dimension(height)
                .context("tracking frame original height must be a positive platform dimension")?,
            dimension(width)
                .context("tracking frame original width must be a positive platform dimension")?,
        ];
        let pixels = bundle
            .tensor("pixel_values")
            .context("tracking frame preprocessing must emit Float32 NCHW pixel_values")?;
        let ImageTensorData::Fp32(data) = &pixels.data else {
            anyhow::bail!("tracking frame pixel_values must contain Float32 pixels");
        };
        let &[1, 3, h, w] = pixels.shape.as_slice() else {
            anyhow::bail!(
                "tracking frame pixel_values has shape {:?}; expected one RGB frame [1, 3, height, width]",
                pixels.shape
            );
        };
        let h = dimension(h).context("tracking frame pixel_values height must be positive")?;
        let w = dimension(w).context("tracking frame pixel_values width must be positive")?;
        let pixels = Tensor::from_f32(&[1, 3, h.get(), w.get()], data)?;
        self.run_pinned(
            bank,
            prior,
            TrackingFrameRequest {
                expected_version: request.expected_version,
                pixels: &pixels,
                prompts: request.prompts,
                histories: request.histories,
            },
            |metadata, frame, predictions| plan(metadata, frame, predictions, original_size),
        )
    }

    /// Return the prepared frame output only after its bank update commits.
    /// The plan may borrow the current raw maps when seeding new tracks.
    pub fn run<M, O>(
        &mut self,
        bank: &mut FrameBankRuntime<M>,
        request: TrackingFrameRequest<'_>,
        plan: impl for<'frame> FnOnce(
            &M,
            &'frame PreparedTrackingFrame,
            &[PropagatedFrame],
        ) -> Result<(FrameUpdatePlan<'frame, M>, O)>,
    ) -> Result<(FrameUpdateResult<M>, O)> {
        let prior = pin_history_version(bank, request.expected_version)?;
        self.run_pinned(bank, &prior, request, plan)
    }

    fn run_pinned<M, O>(
        &mut self,
        bank: &mut FrameBankRuntime<M>,
        prior: &VersionPin<FrameBankSnapshot<M>>,
        request: TrackingFrameRequest<'_>,
        plan: impl for<'frame> FnOnce(
            &M,
            &'frame PreparedTrackingFrame,
            &[PropagatedFrame],
        ) -> Result<(FrameUpdatePlan<'frame, M>, O)>,
    ) -> Result<(FrameUpdateResult<M>, O)> {
        let frame = self.vision.prepare(request.pixels, request.prompts)?;
        let requests = request
            .histories
            .into_iter()
            .map(|history| FramePredictionRequest {
                history,
                input: frame.propagation_input(),
            })
            .collect();
        self.update
            .update_pinned(bank, prior, requests, |metadata, predictions| {
                plan(metadata, &frame, predictions)
            })
    }
}

fn pin_history_version<M>(
    bank: &FrameBankRuntime<M>,
    expected: &StateVersion,
) -> Result<VersionPin<FrameBankSnapshot<M>>> {
    let prior = bank.pin()?;
    ensure!(
        prior.version() == expected,
        "tracking request history was selected at epoch {}, but the target frame bank is at epoch {} or belongs to a different trajectory; select histories again from this bank's current pin",
        expected.epoch(),
        prior.version().epoch()
    );
    Ok(prior)
}

impl TrackingFrameVision {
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

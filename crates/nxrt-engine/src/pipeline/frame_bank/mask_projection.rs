use super::{clone_output, output_indices};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_session::{InferenceSession, Tensor};
use std::num::NonZeroUsize;

/// Run a prepared spatial mask projection under an explicit output budget.
pub struct FrameMaskProjector {
    session: InferenceSession,
    output: usize,
    max_pixels: NonZeroUsize,
}

impl FrameMaskProjector {
    /// `max_pixels` bounds the combined full-resolution raster of all objects.
    pub fn new(session: InferenceSession, max_pixels: NonZeroUsize) -> Result<Self> {
        let [output] = output_indices(&session, ["binary_masks"])
            .context("validate the frame mask projection output")?;
        Ok(Self {
            session,
            output,
            max_pixels,
        })
    }

    /// Project `[objects, 1, low_height, low_width]` Float32 logits to Boolean
    /// masks at the original height and width.
    pub fn project(
        &mut self,
        logits: &Tensor,
        [height, width]: [NonZeroUsize; 2],
    ) -> Result<Tensor> {
        let [objects, 1, low_height, low_width] = logits.shape.as_slice() else {
            anyhow::bail!(
                "frame mask logits have shape {:?}; supply [objects, 1, height, width]",
                logits.shape
            )
        };
        ensure!(
            logits.dtype == DataType::Float32 && *low_height > 0 && *low_width > 0,
            "frame mask logits need Float32 and a positive raster, got {:?} {:?}",
            logits.dtype,
            logits.shape
        );
        let (height, width) = (height.get(), width.get());
        ensure!(
            height
                .checked_mul(width)
                .and_then(|area| area.checked_mul((*objects).max(1)))
                .is_some_and(|pixels| pixels <= self.max_pixels.get()),
            "projecting {objects} frame masks to {height}x{width} exceeds the {}-pixel output budget; reduce the frame size or retain fewer objects",
            self.max_pixels
        );
        let h = i64::try_from(height)
            .context("frame mask projection height must fit Int64; reduce the frame size")?;
        let w = i64::try_from(width)
            .context("frame mask projection width must fit Int64; reduce the frame size")?;
        let shape = [*objects, 1, height, width];
        if *objects == 0 {
            return Ok(Tensor::zeros(DataType::Bool, shape.to_vec())?);
        }
        let size = Tensor::from_i64(&[2], &[h, w])?;
        let result = self
            .session
            .run(&[("mask_logits", logits), ("output_size", &size)])
            .context("project visible masks to the source frame")?;
        let masks = clone_output(&result, self.output)?;
        ensure!(
            masks.shape == shape && masks.dtype == DataType::Bool,
            "frame mask projection returned {:?} {:?}; expected Boolean {shape:?}",
            masks.dtype,
            masks.shape
        );
        Ok(masks)
    }
}

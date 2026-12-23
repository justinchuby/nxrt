//! Batch-one patch classifier with an exact pixel extent and a valid convolution.
//!
//! The transformer consumes only complete raster patches. Its fixed grid may
//! cover fewer pixels than the public image extent, leaving the trailing edge
//! unobserved by the valid patch convolution.
use super::clip::{self, ClipDefinition, ClipModel, VisionProjector};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module},
};
use nxrt_ir::{DataType, Graph};

pub struct FixedGridClassifier {
    pub transformer: ClipDefinition,
}

impl FixedGridClassifier {
    /// Full square input extent, before rounding down to complete patches.
    pub fn pixel_size(&self) -> usize {
        self.transformer.image_size
    }

    pub fn build(
        self,
        limits: Limits,
        max_layers: usize,
        max_tensors: usize,
    ) -> Result<(Graph, usize)> {
        let mut transformer = self.transformer;
        let extent = transformer.image_size;
        let patch = transformer.patch_size;
        if patch == 0 || extent < patch || i64::try_from(extent).is_err() {
            return Err(MobiusError::InvalidArgument(format!(
                "fixed patch classifier requires a square pixel extent fitting ONNX Int64 and at least one complete patch; got extent {extent}, patch {patch}"
            )));
        }
        let VisionProjector::Classifier { projection, .. } = &transformer.projector else {
            return Err(MobiusError::InvalidArgument(
                "fixed patch classifier requires an affine classifier projector".into(),
            ));
        };
        let width = transformer
            .tensors
            .get(&projection.weight)
            .and_then(|binding| binding.logical_shape.first().copied())
            .ok_or_else(|| {
                MobiusError::InvalidArgument(format!(
                    "fixed patch classifier is missing output rows for {:?}",
                    projection.weight
                ))
            })?;
        transformer.image_size = extent - extent % patch;
        let model = ClipModel::new(clip::resolve(transformer, max_layers, max_tensors)?)?;
        let mut graph = GraphBuilder::new(limits);
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![1usize.into(), 3usize.into(), extent.into(), extent.into()],
        )?;
        let logits = model.forward(&mut graph.ops(), pixels)?.image_features;
        graph.output("logits", &logits)?;
        Ok((graph.finish()?, width))
    }
}

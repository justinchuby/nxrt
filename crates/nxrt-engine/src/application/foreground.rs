//! Single-channel foreground probabilities on the supplied RGB canvas.
//! The workflow owns normalization. Choosing a threshold belongs to the caller.
use super::{ApplicationIo, Input, TensorModel};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::TensorDimension::Fixed;
use nxrt_session::Tensor;
use serde::{Deserialize, Serialize};

pub const ID: &str = "pkg.nxrt.foreground";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    rgb: String,
    mask: String,
    canvas: Option<nxrt_preprocess::image::CanvasPolicy>,
}

#[derive(Debug, Serialize)]
pub struct ForegroundInterface {
    pub rgb: nxrt_metadata::application::Port,
    pub canvas: nxrt_metadata::application::Port,
    pub geometry: Option<nxrt_preprocess::image::CanvasPolicy>,
    pub mask: nxrt_metadata::application::Port,
    #[serde(skip)]
    binding: Binding,
}

impl ForegroundInterface {
    pub(super) fn read(
        metadata: &nxrt_metadata::InferenceMetadata,
        io: &ApplicationIo,
    ) -> Result<Self> {
        let ext = metadata
            .extensions
            .get(ID)
            .context("declare a foreground extension")?;
        ensure!(
            ext.version == "1",
            "unsupported foreground version {:?}, use version 1",
            ext.version
        );
        let binding: Binding = serde_json::from_value(serde_json::to_value(&ext.config)?)
            .context("bind rgb and mask to workflow keys")?;
        let Some(Input::Tensor {
            port: rgb,
            required: true,
            ..
        }) = io.inputs.get(&binding.rgb)
        else {
            anyhow::bail!("bind rgb {:?} to a required tensor", binding.rgb)
        };
        let mask = io
            .outputs
            .get(&binding.mask)
            .with_context(|| format!("bind mask {:?} to a workflow output", binding.mask))?;
        ensure!(
            io.inputs.len() == 1
                && rgb.dtype == "uint8"
                && matches!(&rgb.shape[..], [Fixed(1), _, _, Fixed(3)]),
            "foreground requires one [1,height,width,3] uint8 RGB canvas, got {rgb:?}"
        );
        ensure!(
            mask.dtype == "float32"
                && matches!(&mask.shape[..],[Fixed(1),Fixed(1),h,w] if *h==rgb.shape[1] && *w==rgb.shape[2]),
            "declare float32 foreground probabilities [1,1,height,width] aligned with rgb, got {mask:?}"
        );
        Ok(Self {
            rgb: if binding.canvas.is_some() {
                super::canvas::source(rgb)?
            } else {
                rgb.clone()
            },
            canvas: rgb.clone(),
            geometry: binding.canvas,
            mask: mask.clone(),
            binding,
        })
    }
}

pub struct ForegroundModel {
    pub(super) model: TensorModel,
    pub(super) io: ForegroundInterface,
}
impl ForegroundModel {
    pub fn interface(&self) -> &ForegroundInterface {
        &self.io
    }
    pub fn segment(&mut self, rgb: &Tensor) -> Result<Tensor> {
        Ok(self.segment_aligned(rgb)?.0)
    }
    /// Return the mask and the exact input canvas in matching coordinates.
    pub fn segment_aligned(&mut self, input: &Tensor) -> Result<(Tensor, Tensor)> {
        let rgb = super::canvas::apply(self.io.geometry, &self.io.canvas, input)?;
        let [1, h, w, 3] = rgb.shape.as_slice() else {
            anyhow::bail!("expected [1,height,width,3] RGB, got {:?}", rgb.shape)
        };
        ensure!(
            *h > 0 && *w > 0 && rgb.dtype == nxrt_ir::DataType::Uint8,
            "provide a nonempty uint8 RGB canvas"
        );
        let b = &self.io.binding;
        let mask = self
            .model
            .run(&[(&b.rgb, &rgb)], &[&b.mask])?
            .pop()
            .context("missing declared foreground mask")?;
        ensure!(
            mask.dtype == nxrt_ir::DataType::Float32 && mask.shape == [1, 1, *h, *w],
            "expected float32 mask [1,1,{h},{w}], got {:?} {:?}",
            mask.dtype,
            mask.shape
        );
        let probabilities = mask
            .try_as_slice_f32()
            .context("declare contiguous host output for the foreground mask")?;
        ensure!(
            probabilities.iter().all(|p| (0.0..=1.0).contains(p)),
            "foreground mask requires finite probabilities in [0,1], check output activation"
        );
        Ok((mask, rgb))
    }
    pub fn run(&mut self, inputs: &[(&str, &Tensor)], outputs: &[&str]) -> Result<Vec<Tensor>> {
        let [("rgb", input)] = inputs else {
            anyhow::bail!("supply one rgb tensor")
        };
        ensure!(
            matches!(outputs, ["mask"] | ["canvas", "mask"] | ["mask", "canvas"]),
            "request mask and optional canvas, got {outputs:?}"
        );
        let (mask, canvas) = self.segment_aligned(input)?;
        Ok(match outputs {
            ["mask"] => vec![mask],
            ["mask", "canvas"] => vec![mask, canvas],
            _ => vec![canvas, mask],
        })
    }
}

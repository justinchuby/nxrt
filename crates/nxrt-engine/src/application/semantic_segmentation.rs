//! A dense class map on the oriented source grid. The workflow owns sampling,
//! normalization, score resizing and class selection. Clients choose colors.
use super::{ApplicationIo, Input, TensorModel};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_metadata::{TensorDimension::Fixed, application::Port};
use nxrt_session::Tensor;
use serde::{Deserialize, Serialize};

pub const ID: &str = "pkg.nxrt.semantic_segmentation";
pub(crate) const CONTRACT: &str = "pkg.nxrt.semantic_segmentation@1";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    rgb: String,
    classes: String,
    labels: Vec<String>,
    ignore_index: Option<i64>,
}

#[derive(Debug, Serialize)]
pub struct SemanticInterface {
    pub rgb: Port,
    pub classes: Port,
    pub labels: Vec<String>,
    pub ignore_index: Option<i64>,
    #[serde(skip)]
    input: String,
    #[serde(skip)]
    output: String,
}

impl SemanticInterface {
    pub(super) fn read(
        parameters: Option<&nxrt_metadata::program::Parameters>,
        io: &ApplicationIo,
    ) -> Result<Self> {
        let b: Binding = serde_json::from_value(serde_json::to_value(parameters)?)
            .context("bind rgb, classes and ordered labels for semantic segmentation")?;
        let Some(Input::Tensor {
            port: rgb,
            required: true,
            ..
        }) = io.inputs.get(&b.rgb)
        else {
            anyhow::bail!("bind rgb {:?} to the required image tensor", b.rgb)
        };
        let classes = io
            .outputs
            .get(&b.classes)
            .with_context(|| format!("bind classes {:?} to the class map output", b.classes))?;
        ensure!(
            io.inputs.len() == 1
                && rgb.dtype == "uint8"
                && matches!(&rgb.shape[..], [Fixed(1),h,w,Fixed(3)] if *h != Fixed(0) && *w != Fixed(0)),
            "declare one nonempty uint8 [1,height,width,3] RGB input, got {rgb:?}"
        );
        ensure!(
            classes.dtype == "int64" && classes.shape == rgb.shape[..3],
            "declare int64 classes [1,height,width] aligned with rgb, got {classes:?}"
        );
        ensure!(
            !b.labels.is_empty() && b.labels.iter().all(|name| !name.trim().is_empty()),
            "provide nonempty labels ordered by zero-based class ID"
        );
        if let Some(id) = b.ignore_index {
            ensure!(
                !(0..b.labels.len() as i64).contains(&id),
                "ignore_index {id} overlaps a named class; use an ID outside the label table"
            );
        }
        Ok(Self {
            rgb: rgb.clone(),
            classes: classes.clone(),
            labels: b.labels,
            ignore_index: b.ignore_index,
            input: b.rgb,
            output: b.classes,
        })
    }
}

pub struct SemanticModel {
    pub(super) model: TensorModel,
    pub(super) io: SemanticInterface,
}

impl SemanticModel {
    pub fn interface(&self) -> &SemanticInterface {
        &self.io
    }

    /// Return one zero-based class ID or the declared ignore index per source pixel.
    pub fn segment(&mut self, rgb: &Tensor) -> Result<Tensor> {
        ensure!(
            rgb.dtype == DataType::Uint8 && matches!(rgb.shape[..], [1,h,w,3] if h > 0 && w > 0),
            "provide nonempty uint8 RGB [1,height,width,3], got {:?} {:?}",
            rgb.dtype,
            rgb.shape
        );
        let map = self
            .model
            .run(&[(&self.io.input, rgb)], &[&self.io.output])?
            .pop()
            .context("missing semantic class map; check the bound output")?;
        ensure!(
            map.dtype == DataType::Int64 && map.shape == rgb.shape[..3],
            "return int64 class IDs aligned to the source {:?}, got {:?} {:?}",
            rgb.shape,
            map.dtype,
            map.shape
        );
        let ids = map.try_as_host_bytes()?;
        let (ids, tail) = ids.as_chunks::<8>();
        ensure!(
            tail.is_empty() && map.shape[1].checked_mul(map.shape[2]) == Some(ids.len()),
            "return one complete int64 class ID per source pixel"
        );
        for (pixel, bytes) in ids.iter().enumerate() {
            let id = i64::from_le_bytes(*bytes);
            ensure!(
                Some(id) == self.io.ignore_index || (0..self.io.labels.len() as i64).contains(&id),
                "unknown class ID {id} at pixel {pixel}; check labels and ignore_index"
            );
        }
        Ok(map)
    }

    pub fn run(&mut self, inputs: &[(&str, &Tensor)], outputs: &[&str]) -> Result<Vec<Tensor>> {
        let [("rgb", rgb)] = inputs else {
            anyhow::bail!("supply one rgb tensor for semantic segmentation")
        };
        ensure!(
            outputs == ["classes"],
            "request classes for semantic segmentation, got {outputs:?}"
        );
        Ok(vec![self.segment(rgb)?])
    }
}

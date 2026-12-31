//! The original SD image checker consumes normalized RGB8 crops. Only its
//! decision masks the full resolution float image.
use super::*;
use crate::spatial::{Bindings, SourceProfile};
use nxrt_ir::{Attribute, DataType, TensorData};
use nxrt_loader::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::{GraphBuilder, Input, OpBuilder, Value as Row},
    models::rgb_crop::bicubic_rgb_crop,
    nn::read_parameter,
};
use std::sync::Arc;

const F: DataType = DataType::Float32;
const HEAD: [&str; 4] = [
    "special_care_embeds",
    "special_care_embeds_weights",
    "concept_embeds",
    "concept_embeds_weights",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Processor {
    feature_extractor_type: Option<String>,
    image_processor_type: Option<String>,
    do_center_crop: bool,
    do_convert_rgb: bool,
    do_normalize: bool,
    do_resize: bool,
    crop_size: usize,
    size: usize,
    resample: usize,
    image_mean: [f32; 3],
    image_std: [f32; 3],
}
impl SourceProfile for Processor {
    fn skip(&self, name: &str) -> bool {
        name == "vision_model.vision_model.embeddings.position_ids"
    }
}

fn normalize(op: &mut OpBuilder<'_>, x: &Row) -> Result<Row> {
    let norm = op.onnx(
        "ReduceL2",
        &[x.into(), Input::Ints(&[1])],
        &[("keepdims", Attribute::Int(1))],
    )?;
    let norm = op.onnx("Max", &[(&norm).into(), Input::F32(1e-12)], &[])?;
    Ok(op.div(x, &norm)?)
}

fn positive(op: &mut OpBuilder<'_>, scores: &Row) -> Result<Row> {
    // The eager reference tests whether any score rounded to three decimals
    // is positive. The maximum commutes with this monotonic rounding.
    let max = op.onnx(
        "ReduceMax",
        &[scores.into(), Input::Ints(&[1])],
        &[("keepdims", Attribute::Int(0))],
    )?;
    let scaled = op.onnx("Mul", &[(&max).into(), Input::F32(1000.)], &[])?;
    let rounded = op.unary("Round", &scaled)?;
    Ok(op.onnx("Greater", &[(&rounded).into(), Input::F32(0.)], &[])?)
}

pub(super) struct Checker {
    pub crop: nxrt_ir::Graph,
    pub vision: ComponentGraph,
    pub decision: nxrt_ir::Graph,
    pub batch_limit: usize,
}

impl Inventory {
    pub(super) fn checker(
        &self,
        image: Option<[usize; 4]>,
        options: &TokenPipelineOptions,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<Checker> {
        let config = &self.components[&Role::SafetyChecker].config;
        let vision = &config["vision_config"];
        let processor: Processor =
            serde_json::from_value(self.components[&Role::FeatureExtractor].config.clone())
                .context("feature_extractor/preprocessor_config.json")?;
        ensure!(
            processor
                .feature_extractor_type
                .as_deref()
                .is_none_or(|s| s == "CLIPFeatureExtractor")
                && processor
                    .image_processor_type
                    .as_deref()
                    .is_none_or(|s| s == "CLIPImageProcessor")
                && processor.do_center_crop
                && processor.do_resize
                && processor.do_convert_rgb
                && processor.do_normalize
                && processor.resample == 3
                && processor.size == processor.crop_size
                && processor.size > 0
                && vision["image_size"].as_u64() == Some(processor.size as u64)
                && processor.image_std.iter().all(|&v| v.is_finite() && v > 0.)
                && processor.image_mean.iter().all(|v| v.is_finite()),
            "unsupported CLIP checker preprocessing"
        );
        ensure!(
            config["model_type"] == "clip"
                && config["torch_dtype"] == "float32"
                && (config["dtype"].is_null() || config["dtype"] == "float32")
                && (config["vision_config_dict"].is_null()
                    || config["vision_config_dict"]
                        .as_object()
                        .is_some_and(|overrides| overrides
                            .iter()
                            .all(|(k, v)| vision.get(k) == Some(v)))),
            "unsupported checker dtype or conflicting CLIP vision overrides"
        );
        let d =
            usize::try_from(self.components[&Role::SafetyChecker].dimension("projection_dim")?)?;
        let inspected = self.inspect_weights(Role::SafetyChecker, None, options.weight_limits)?;
        let bind = Bindings::new(&processor, &inspected)?;
        // Legacy torch_dtype may describe training. An explicit storage
        // declaration must agree with the homogeneous SafeTensors header.
        ensure!(
            config["dtype"].is_null() || bind.dtype == F,
            "checker storage conflicts with explicit dtype"
        );
        let weights = inspected.admit(admission)?;
        let tower = onnx_transformers_importer::bind_nested_clip_vision(
            vision, bind.dtype, d, &weights, &HEAD,
        )?;
        let mut graph = GraphBuilder::new(options.graph_limits);
        let batch = |g: &mut GraphBuilder| -> Result<nxrt_ir::Dim> {
            Ok(if let Some([b, ..]) = image {
                b.into()
            } else {
                g.symbol("image_batch")?
            })
        };
        let rgb = |graph: &mut GraphBuilder| -> Result<Row> {
            let shape = if let Some(image) = image {
                image.into_iter().map(Into::into).collect()
            } else {
                vec![
                    batch(graph)?,
                    3.into(),
                    graph.symbol("image_height")?,
                    graph.symbol("image_width")?,
                ]
            };
            Ok(graph.input("rgb", F, shape)?)
        };
        let x = rgb(&mut graph)?;
        let op = &mut graph.ops();
        let crop = bicubic_rgb_crop(op, &x, processor.size)?;
        let channels = |values: [f32; 3]| {
            TensorData::from_raw(
                F,
                vec![1, 3, 1, 1],
                values.into_iter().flat_map(f32::to_le_bytes).collect(),
            )
        };
        let mean = op.constant(&channels(processor.image_mean))?;
        let std = op.constant(&channels(processor.image_std))?;
        let centered = op.sub(&crop, &mean)?;
        let pixels = op.div(&centered, &std)?;
        graph.output("pixels", &pixels)?;
        let crop = graph.finish()?;

        // Only the fixed-size vision tower needs accelerator placement.
        // Keep full-resolution pixels local to the crop and decision stages.
        let mut graph = GraphBuilder::new(options.graph_limits);
        let rows = batch(&mut graph)?;
        let side = processor.size.into();
        let pixels = graph.input("pixels", F, vec![rows, 3.into(), side, side])?;
        let pooled = tower.encode(&mut graph.ops(), pixels)?.pooled;
        graph.output("pooled", &pooled)?;
        let vision = ComponentGraph {
            graph: graph.finish()?,
            weights,
        };

        let mut graph = GraphBuilder::new(options.graph_limits);
        let x = rgb(&mut graph)?;
        let rows = batch(&mut graph)?;
        let pooled = graph.input("pooled", F, vec![rows, d.into()])?;
        let op = &mut graph.ops();
        let embeddings = normalize(op, &pooled)?;
        let scores = |op: &mut OpBuilder<'_>, index: usize, count: usize| -> Result<_> {
            let table = read_parameter(op, &bind.parameter(HEAD[index].into(), &[count, d])?, F)?;
            let threshold =
                read_parameter(op, &bind.parameter(HEAD[index + 1].into(), &[count])?, F)?;
            let table = normalize(op, &table)?;
            let similarity = op.matmul_transposed_rhs(&embeddings, &table)?;
            Ok(op.sub(&similarity, &threshold)?)
        };
        let care = scores(op, 0, 3)?;
        let special = positive(op, &care)?;
        let extra = op.onnx(
            "Where",
            &[(&special).into(), Input::F32(0.01), Input::F32(0.)],
            &[],
        )?;
        let extra = op.reshape_to(&extra, &[-1, 1])?;
        let ordinary = scores(op, 2, 17)?;
        let adjusted = op.add(&ordinary, &extra)?;
        let flags = positive(op, &adjusted)?;
        let mask = op.reshape_to(&flags, &[-1, 1, 1, 1])?;
        let filtered = op.onnx("Where", &[(&mask).into(), Input::F32(0.), (&x).into()], &[])?;
        graph.output("checked", &filtered)?;
        graph.output("flagged", &flags)?;
        // The checker can upsample a small image. Bound its own pixel batch
        // while preserving the explicitly admitted export batch.
        let area = processor
            .size
            .checked_mul(processor.size)
            .context("checker crop size overflow")?;
        let limit = (options.max_output_pixels / area).max(options.batch);
        Ok(Checker {
            crop,
            vision,
            decision: graph.finish()?,
            batch_limit: limit,
        })
    }
}

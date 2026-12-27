use super::*;
use nxrt_metadata::{VisionOutputBinding, VisionPreprocessingProgram, VisionTransform};

#[derive(Deserialize)]
struct Processor {
    processor_class: String,
    image_processor: ImageProcessor,
}

#[derive(Deserialize)]
struct ImageProcessor {
    image_processor_type: String,
    do_convert_rgb: bool,
    do_resize: bool,
    do_rescale: bool,
    do_normalize: bool,
    resample: u32,
    size: PixelBudget,
    patch_size: NonZeroUsize,
    temporal_patch_size: NonZeroUsize,
    merge_size: NonZeroUsize,
    rescale_factor: f64,
    image_mean: [f32; 3],
    image_std: [f32; 3],
}

#[derive(Deserialize)]
struct PixelBudget {
    shortest_edge: NonZeroUsize,
    longest_edge: NonZeroUsize,
}

/// Import the published Ovis2.5 still-image recipe as portable preprocessing metadata.
/// This reads only the model and processor JSON files, never the model's weights or code.
pub fn import_ovis25_transformers_image_program(
    directory: &Path,
) -> Result<VisionPreprocessingProgram> {
    let model = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let processor = read_checkpoint_metadata(directory, "processor_config.json", 1024 * 1024)?;
    image_program(&model, &processor)
}

fn image_program(model: &[u8], processor: &[u8]) -> Result<VisionPreprocessingProgram> {
    let (vision, _) = standalone::read_published_vision(model)?;
    let Processor {
        processor_class,
        image_processor: cfg,
    } = serde_json::from_slice(processor)
        .context("read the Ovis2.5 image declaration in processor_config.json")?;
    ensure!(
        processor_class == "Ovis2_5Processor"
            && cfg.image_processor_type == "Ovis2_5ImageProcessor",
        "Ovis2.5 image import requires Ovis2_5Processor/Ovis2_5ImageProcessor, got {processor_class:?}/{:?}; select the published Transformers processor_config.json",
        cfg.image_processor_type
    );
    ensure!(
        cfg.do_convert_rgb
            && cfg.do_resize
            && cfg.do_rescale
            && cfg.do_normalize
            && cfg.resample == 2,
        "Ovis2.5 image import supports RGB conversion, bilinear resize (resample=2), rescale, and normalize enabled; check processor_config.json"
    );
    let patch = cfg.patch_size.get();
    let temporal = cfg.temporal_patch_size.get();
    let merge = cfg.merge_size.get();
    let vision_temporal = vision.temporal_patch_size.map_or(1, NonZeroUsize::get);
    let vision_shape = vision.patch_shape()?;
    ensure!(
        temporal == vision_temporal
            && temporal.checked_mul(3) == Some(vision_shape[0])
            && patch == vision_shape[1]
            && merge == vision.merge(),
        "Ovis2.5 image processor patch_size={patch}, temporal_patch_size={temporal}, merge_size={merge} with RGB do not match vision patch shape {vision_shape:?}, temporal_patch_size={vision_temporal}, spatial_merge_size={}; use processor_config.json and config.json from the same model revision",
        vision.merge()
    );
    let multiple = patch.checked_mul(merge).context(
        "Ovis2.5 image processor patch_size * merge_size exceeds usize; check processor_config.json",
    )?;
    let min = cfg.size.shortest_edge.get();
    let max = cfg.size.longest_edge.get();
    ensure!(
        min <= max
            && multiple
                .checked_mul(multiple)
                .is_some_and(|area| area <= max),
        "Ovis2.5 image processor pixel area {min}..={max} cannot fit the resize multiple {multiple}; check processor_config.json image_processor.size"
    );
    ensure!(
        cfg.rescale_factor.is_finite()
            && cfg.rescale_factor > 0.
            && cfg.image_mean.iter().all(|v| v.is_finite())
            && cfg.image_std.iter().all(|v| v.is_finite() && *v > 0.),
        "Ovis2.5 image processor requires finite image_mean and positive finite rescale_factor and image_std; check processor_config.json"
    );
    let output = |name: &str, source: &str, content: &str, dtype: &str| VisionOutputBinding {
        name: name.into(),
        source: source.into(),
        content: content.into(),
        dtype: dtype.into(),
        contract: None,
        pad_value: None,
        optional: None,
    };
    Ok(VisionPreprocessingProgram {
        transforms: vec![
            VisionTransform {
                outputs: Some(vec!["rgb".into()]),
                ..VisionTransform::new("decode_rgb")
            },
            VisionTransform {
                inputs: Some(vec!["rgb".into()]),
                outputs: Some(vec!["resized".into()]),
                mode: Some("pixel_area_adjust_aspect".into()),
                interpolation: Some("bilinear_uint8_antialias".into()),
                min_pixels: Some(min),
                max_pixels: Some(max),
                size_multiple: Some(multiple),
                ..VisionTransform::new("resize")
            },
            VisionTransform {
                inputs: Some(vec!["resized".into()]),
                outputs: Some(vec!["scaled".into()]),
                scale: Some(cfg.rescale_factor),
                ..VisionTransform::new("rescale")
            },
            VisionTransform {
                inputs: Some(vec!["scaled".into()]),
                outputs: Some(vec!["normalized".into()]),
                mean: Some(cfg.image_mean.into()),
                std: Some(cfg.image_std.into()),
                ..VisionTransform::new("normalize")
            },
            VisionTransform {
                inputs: Some(vec!["normalized".into()]),
                patch_size: Some(patch),
                temporal_patch_size: Some(temporal),
                merge_size: Some(merge),
                channel_order: Some("channels_first".into()),
                patch_order: Some("merge_groups".into()),
                flatten: Some(true),
                outputs: Some(vec!["patches".into()]),
                ..VisionTransform::new("patchify")
            },
            VisionTransform {
                inputs: Some(vec!["patches".into()]),
                outputs: Some(vec!["grid".into()]),
                ..VisionTransform::new("emit_grid_coordinates")
            },
        ],
        outputs: vec![
            output("pixel_values", "patches", "pixels", "fp32"),
            output("image_grid_thw", "grid", "grid_dimensions", "int64"),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_preprocess::image::{ImagePreprocessor, ImageTensorData};
    use serde_json::json;

    fn model() -> serde_json::Value {
        json!({
            "model_type": "ovis2_5",
            "architectures": ["Ovis2_5ForConditionalGeneration"],
            "vision_config": {
                "model_type": "ovis2_5_vision",
                "num_channels": 3, "patch_size": 2,
                "spatial_merge_size": 2, "temporal_patch_size": 1
            }
        })
    }

    fn processor() -> serde_json::Value {
        json!({
            "processor_class": "Ovis2_5Processor",
            "image_processor": {
                "image_processor_type": "Ovis2_5ImageProcessor",
                "do_convert_rgb": true, "do_normalize": true,
                "do_rescale": true, "do_resize": true, "resample": 2,
                "size": {"shortest_edge": 16, "longest_edge": 32},
                "patch_size": 2, "temporal_patch_size": 1, "merge_size": 2,
                "rescale_factor": 1. / 255.,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5]
            }
        })
    }

    #[test]
    fn ovis25_image_program_imports_without_weights_and_emits_patch_rows() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join(CONFIG), model().to_string()).unwrap();
        std::fs::write(
            directory.path().join("processor_config.json"),
            processor().to_string(),
        )
        .unwrap();
        let program = import_ovis25_transformers_image_program(directory.path()).unwrap();
        let preprocessor = ImagePreprocessor::from_input_and_program(&[-1, 12], &program).unwrap();
        // A 4x4 PNG with every pixel RGB(0,128,255).
        let png = [
            137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 4, 0, 0, 0, 4,
            8, 2, 0, 0, 0, 38, 147, 9, 41, 0, 0, 0, 15, 73, 68, 65, 84, 120, 156, 99, 96, 104, 248,
            143, 64, 196, 113, 0, 94, 194, 23, 241, 84, 117, 20, 132, 0, 0, 0, 0, 73, 69, 78, 68,
            174, 66, 96, 130,
        ];
        let bundle = preprocessor.preprocess_encoded([png]).unwrap();
        let grid = bundle.tensor("image_grid_thw").unwrap();
        assert_eq!(grid.shape, [1, 3]);
        assert_eq!(grid.data, ImageTensorData::Int64(vec![1, 2, 2]));
        let pixels = bundle.tensor("pixel_values").unwrap();
        assert_eq!(pixels.shape, [4, 12]);
        let middle = (128. * (1. / 255.) - 0.5) * 2.;
        let expected = [
            -1., -1., -1., -1., middle, middle, middle, middle, 1., 1., 1., 1.,
        ];
        let ImageTensorData::Fp32(rows) = &pixels.data else {
            panic!("expected Float32 patch rows");
        };
        assert_eq!(rows.len(), 48);
        for row in rows.chunks_exact(12) {
            assert!(
                row.iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() <= f32::EPSILON)
            );
        }
    }

    #[test]
    fn ovis25_image_program_rejects_mismatched_processor_geometry() {
        let mut declaration = processor();
        declaration["image_processor"]["patch_size"] = json!(4);
        let error = image_program(
            model().to_string().as_bytes(),
            declaration.to_string().as_bytes(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("patch_size=4") && error.contains("same model revision"),
            "{error}"
        );
    }
}

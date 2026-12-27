use super::{image_head::parent_detector_config, pyramid::PyramidConfig};
use crate::{ImportOptions, read_checkpoint_metadata, vision::vision_config};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::{
    VisionOutputBinding, VisionPreprocessingProgram, VisionSizeSpec, VisionTransform,
};
use serde::Deserialize;
use std::{num::NonZeroU32, path::Path};

#[derive(Deserialize)]
struct Processor {
    processor_class: String,
    image_processor: FrameProcessor,
}

#[derive(Deserialize)]
struct FrameProcessor {
    image_processor_type: String,
    size: FrameSize,
    resample: Option<u32>,
    do_convert_rgb: Option<bool>,
    do_resize: Option<bool>,
    do_rescale: Option<bool>,
    do_normalize: Option<bool>,
    do_pad: Option<bool>,
    rescale_factor: Option<f64>,
    image_mean: Option<[f32; 3]>,
    image_std: Option<[f32; 3]>,
}

#[derive(Deserialize)]
struct FrameSize {
    height: NonZeroU32,
    width: NonZeroU32,
}

/// Import the nested SAM3 Video streaming-frame image recipe without loading weights.
/// The separate video processor (including frame selection) is not used.
pub fn import_sam3_video_frame_program(
    directory: &Path,
    options: ImportOptions,
) -> Result<VisionPreprocessingProgram> {
    let model = vision_config(directory, options)?;
    let detector = parent_detector_config(&model)?;
    let shape = PyramidConfig::read_parent_detector(&detector)?.image_shape();
    let bytes = read_checkpoint_metadata(directory, "processor_config.json", 1024 * 1024)?;
    frame_program(&bytes, shape)
}

fn frame_program(bytes: &[u8], shape: [usize; 3]) -> Result<VisionPreprocessingProgram> {
    let processor: Processor = serde_json::from_slice(bytes)
        .context("read the SAM3 Video image_processor in processor_config.json")?;
    let cfg = processor.image_processor;
    ensure!(
        processor.processor_class == "Sam3VideoProcessor"
            && cfg.image_processor_type == "Sam3ImageProcessor",
        "SAM3 Video frame import requires Sam3VideoProcessor/Sam3ImageProcessor, found {:?}/{:?}; use the original streaming-frame processor configuration",
        processor.processor_class,
        cfg.image_processor_type
    );
    ensure!(
        cfg.do_convert_rgb.unwrap_or(true)
            && cfg.do_resize.unwrap_or(true)
            && cfg.do_rescale.unwrap_or(true)
            && cfg.do_normalize.unwrap_or(true)
            && !cfg.do_pad.unwrap_or(false)
            && cfg.resample.unwrap_or(2) == 2,
        "SAM3 Video frame import requires unpadded RGB bilinear resize (resample=2), rescale, and normalize; check processor_config.json"
    );
    let (width, height) = (cfg.size.width.get(), cfg.size.height.get());
    ensure!(
        shape == [3, height as usize, width as usize],
        "SAM3 Video processor RGB size {height}x{width} does not match detector input {shape:?}; use processor_config.json and config.json from the same checkpoint"
    );
    let scale = cfg.rescale_factor.unwrap_or(1. / 255.);
    let mean = cfg.image_mean.unwrap_or([0.5; 3]);
    let std = cfg.image_std.unwrap_or([0.5; 3]);
    ensure!(
        scale.is_finite()
            && scale > 0.
            && mean.iter().all(|value| value.is_finite())
            && std.iter().all(|value| value.is_finite() && *value > 0.),
        "SAM3 Video processor requires finite image_mean and positive finite rescale_factor and image_std; check processor_config.json"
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
                outputs: Some(vec!["original".into()]),
                ..VisionTransform::new("emit_original_size")
            },
            VisionTransform {
                inputs: Some(vec!["rgb".into()]),
                outputs: Some(vec!["resized".into()]),
                size: Some(VisionSizeSpec::Dimensions { width, height }),
                interpolation: Some("bilinear_uint8_antialias".into()),
                ..VisionTransform::new("resize")
            },
            VisionTransform {
                inputs: Some(vec!["resized".into()]),
                outputs: Some(vec!["scaled".into()]),
                scale: Some(scale),
                ..VisionTransform::new("rescale")
            },
            VisionTransform {
                inputs: Some(vec!["scaled".into()]),
                outputs: Some(vec!["normalized".into()]),
                mean: Some(mean.into()),
                std: Some(std.into()),
                ..VisionTransform::new("normalize")
            },
        ],
        outputs: vec![
            output("pixel_values", "normalized", "pixels", "fp32"),
            output("original_sizes", "original", "original_size", "int64"),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_preprocess::{
        image::{ImagePreprocessor, ImageTensorData},
        video_input::{SampledVideo, VideoStreamInfo},
    };
    use serde_json::json;

    #[test]
    fn sam3_video_frame_program_matches_the_pinned_streaming_processor() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            json!({
                "model_type": "sam3_video",
                "architectures": ["Sam3VideoModel"],
                "detector_config": {
                    "model_type": "sam3",
                    "vision_config": {"backbone_config": {"image_size": 4, "patch_size": 2}}
                },
            })
            .to_string(),
        )
        .unwrap();
        let path = dir.path().join("processor_config.json");
        let mut declaration = json!({
            "processor_class": "Sam3VideoProcessor",
            "image_processor": {
                "image_processor_type": "Sam3ImageProcessor",
                "size": {"height": 4, "width": 4}
            }
        });
        std::fs::write(&path, declaration.to_string()).unwrap();
        let program =
            import_sam3_video_frame_program(dir.path(), ImportOptions::default()).unwrap();
        let preprocessor =
            ImagePreprocessor::from_input_and_program(&[1, 3, 4, 4], &program).unwrap();
        let bundle = preprocessor
            .preprocess_sampled_video_frames(SampledVideo {
                info: VideoStreamInfo {
                    width: 5,
                    height: 7,
                    fps: 24.,
                    frame_count: 1,
                },
                indices: vec![0],
                frames: vec![(0..105).map(|i| (31 * i + 17) as u8).collect()],
            })
            .unwrap();
        let sizes = bundle.tensor("original_sizes").unwrap();
        assert_eq!(sizes.shape, [1, 2]);
        assert_eq!(sizes.data, ImageTensorData::Int64(vec![7, 5]));
        let pixels = bundle.tensor("pixel_values").unwrap();
        assert_eq!(pixels.shape, [1, 3, 4, 4]);
        let ImageTensorData::Fp32(values) = &pixels.data else {
            panic!("expected Float32 NCHW pixels");
        };
        let reference: [u8; 48] = [
            107, 124, 154, 116, 152, 93, 159, 130, 112, 135, 94, 182, 139, 143, 102, 109, 56, 155,
            121, 119, 127, 82, 160, 94, 125, 124, 125, 159, 70, 174, 133, 140, 87, 130, 89, 147,
            158, 113, 114, 92, 156, 134, 135, 90, 101, 159, 118, 161,
        ];
        assert_eq!(values.len(), reference.len());
        for (i, (&actual, code)) in values.iter().zip(reference).enumerate() {
            let expected = (f32::from(code) - 127.5) * (1. / 127.5);
            assert!(
                (actual - expected).abs() <= f32::EPSILON,
                "lane {i}: {actual} vs {expected}"
            );
        }

        declaration["image_processor"]["size"]["width"] = json!(5);
        std::fs::write(path, declaration.to_string()).unwrap();
        let error = import_sam3_video_frame_program(dir.path(), ImportOptions::default())
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("4x5") && error.contains("same checkpoint"),
            "{error}"
        );
    }
}

use super::*;
use nxrt_metadata::{VisionOutputBinding, VisionPreprocessingProgram, VisionTransform};
use std::num::NonZeroU32;

#[derive(Deserialize)]
struct Processor<T> {
    processor_class: String,
    #[serde(flatten)]
    processor: T,
}

#[derive(Deserialize)]
struct ImageProcessor {
    image_processor_type: String,
    #[serde(flatten)]
    spatial: SpatialProcessor,
}

#[derive(Deserialize)]
struct VideoProcessor {
    video_processor_type: String,
    do_sample_frames: bool,
    num_frames: NonZeroU32,
    #[serde(flatten)]
    spatial: SpatialProcessor,
}

#[derive(Deserialize)]
struct SpatialProcessor {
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
    #[derive(Deserialize)]
    struct Image {
        image_processor: ImageProcessor,
    }
    let processor: Processor<Image> = serde_json::from_slice(processor)
        .context("read the Ovis2.5 image declaration in processor_config.json")?;
    let cfg = processor.processor.image_processor;
    ensure!(
        processor.processor_class == "Ovis2_5Processor"
            && cfg.image_processor_type == "Ovis2_5ImageProcessor",
        "Ovis2.5 image import requires Ovis2_5Processor/Ovis2_5ImageProcessor, got {:?}/{:?}; select the published Transformers processor_config.json",
        processor.processor_class,
        cfg.image_processor_type
    );
    spatial_program(
        model,
        cfg.spatial,
        "image",
        "pixel_values",
        "image_grid_thw",
    )
}

/// The fixed-count sampler and per-frame spatial program of a published Ovis2.5 video processor.
pub struct ImportedOvis25VideoPreprocessing {
    /// Number of frames to select at the starts of equal intervals over the clip.
    pub frame_count: NonZeroU32,
    /// Emits frame-major `pixel_values_videos` and per-frame `frame_grid_thw`.
    /// Use [`Self::clip_grid`] to combine the frame grids before vision execution.
    pub frame_program: VisionPreprocessingProgram,
}

impl ImportedOvis25VideoPreprocessing {
    /// Combine this clip's frame grids without changing its frame-major patch order.
    pub fn clip_grid(&self, frame_grids: &[[i64; 3]]) -> Result<[i64; 3]> {
        let expected = self.frame_count.get() as usize;
        ensure!(
            frame_grids.len() == expected,
            "Ovis2.5 expects {expected} sampled video frame grids, got {}; use this profile's fixed frame count",
            frame_grids.len()
        );
        let [_, height, width] = frame_grids[0];
        for (index, &grid) in frame_grids.iter().enumerate() {
            ensure!(
                height > 0 && width > 0 && grid == [1, height, width],
                "Ovis2.5 video frame {index} has grid {grid:?}; all frames in one clip must share a positive spatial grid [1, {height}, {width}], so preprocess them together at a common size"
            );
        }
        Ok([i64::from(self.frame_count.get()), height, width])
    }
}

/// Read the published Ovis2.5 single-frame temporal-patch video profile without loading weights.
pub fn import_ovis25_transformers_video_preprocessing(
    directory: &Path,
) -> Result<ImportedOvis25VideoPreprocessing> {
    let model = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let processor = read_checkpoint_metadata(directory, "processor_config.json", 1024 * 1024)?;
    video_preprocessing(&model, &processor)
}

fn video_preprocessing(model: &[u8], processor: &[u8]) -> Result<ImportedOvis25VideoPreprocessing> {
    #[derive(Deserialize)]
    struct Video {
        video_processor: VideoProcessor,
    }
    let processor: Processor<Video> = serde_json::from_slice(processor)
        .context("read the Ovis2.5 video declaration in processor_config.json")?;
    let cfg = processor.processor.video_processor;
    ensure!(
        processor.processor_class == "Ovis2_5Processor"
            && cfg.video_processor_type == "Ovis2_5VideoProcessor",
        "Ovis2.5 video import requires Ovis2_5Processor/Ovis2_5VideoProcessor, got {:?}/{:?}; select the published Transformers processor_config.json",
        processor.processor_class,
        cfg.video_processor_type
    );
    ensure!(
        cfg.do_sample_frames && cfg.spatial.temporal_patch_size.get() == 1,
        "Ovis2.5 video import requires fixed-count sampling and temporal_patch_size=1, got do_sample_frames={} and temporal_patch_size={}; use the matching single-frame processor profile",
        cfg.do_sample_frames,
        cfg.spatial.temporal_patch_size
    );
    Ok(ImportedOvis25VideoPreprocessing {
        frame_count: cfg.num_frames,
        frame_program: spatial_program(
            model,
            cfg.spatial,
            "video",
            "pixel_values_videos",
            "frame_grid_thw",
        )?,
    })
}

fn spatial_program(
    model: &[u8],
    cfg: SpatialProcessor,
    modality: &str,
    pixels: &str,
    grid: &str,
) -> Result<VisionPreprocessingProgram> {
    let (vision, _) = standalone::read_published_vision(model)?;
    ensure!(
        cfg.do_convert_rgb
            && cfg.do_resize
            && cfg.do_rescale
            && cfg.do_normalize
            && cfg.resample == 2,
        "Ovis2.5 {modality} import supports RGB conversion, bilinear resize (resample=2), rescale, and normalize enabled; check processor_config.json"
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
        "Ovis2.5 {modality} processor patch_size={patch}, temporal_patch_size={temporal}, merge_size={merge} with RGB do not match vision patch shape {vision_shape:?}, temporal_patch_size={vision_temporal}, spatial_merge_size={}; use processor_config.json and config.json from the same model revision",
        vision.merge()
    );
    let multiple = patch.checked_mul(merge).with_context(|| format!(
        "Ovis2.5 {modality} processor patch_size * merge_size exceeds usize; check processor_config.json",
    ))?;
    let min = cfg.size.shortest_edge.get();
    let max = cfg.size.longest_edge.get();
    ensure!(
        min <= max
            && multiple
                .checked_mul(multiple)
                .is_some_and(|area| area <= max),
        "Ovis2.5 {modality} processor pixel area {min}..={max} cannot fit the resize multiple {multiple}; check processor_config.json"
    );
    ensure!(
        cfg.rescale_factor.is_finite()
            && cfg.rescale_factor > 0.
            && cfg.image_mean.iter().all(|v| v.is_finite())
            && cfg.image_std.iter().all(|v| v.is_finite() && *v > 0.),
        "Ovis2.5 {modality} processor requires finite image_mean and positive finite rescale_factor and image_std; check processor_config.json"
    );
    // The published Torchvision processor normalizes in pixel-code space.
    let inverse_scale = cfg.rescale_factor.recip() as f32;
    let mean = cfg.image_mean.map(|value| value * inverse_scale);
    let std = cfg.image_std.map(|value| value * inverse_scale);
    ensure!(
        mean.iter().all(|value| value.is_finite())
            && std.iter().all(|value| value.is_finite() && *value > 0.),
        "Ovis2.5 {modality} pixel-space normalization is not representable in Float32; restore the original rescale_factor, image_mean and image_std"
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
                outputs: Some(vec!["normalized".into()]),
                mean: Some(mean.into()),
                std: Some(std.into()),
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
            output(pixels, "patches", "pixels", "fp32"),
            output(grid, "grid", "grid_dimensions", "int64"),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_preprocess::image::{ImagePreprocessor, ImageTensorData};
    use nxrt_preprocess::video_input::{SampledVideo, VideoStreamInfo};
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
    fn ovis25_video_frames_match_pinned_processor_spatial_patches() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join(CONFIG), model().to_string()).unwrap();
        let mut declaration = processor();
        declaration["video_processor"] = declaration["image_processor"].clone();
        declaration["video_processor"]["video_processor_type"] = json!("Ovis2_5VideoProcessor");
        declaration["video_processor"]["do_sample_frames"] = json!(true);
        declaration["video_processor"]["num_frames"] = json!(3);
        std::fs::write(
            directory.path().join("processor_config.json"),
            declaration.to_string(),
        )
        .unwrap();
        let imported = import_ovis25_transformers_video_preprocessing(directory.path()).unwrap();
        assert_eq!(imported.frame_count.get(), 3);
        let preprocessor =
            ImagePreprocessor::from_input_and_program(&[-1, 12], &imported.frame_program).unwrap();
        let frames = SampledVideo {
            info: VideoStreamInfo {
                width: 7,
                height: 5,
                fps: 24.,
                frame_count: 5,
            },
            indices: vec![0, 1, 3],
            frames: (0..3)
                .map(|frame| {
                    (frame * 105..(frame + 1) * 105)
                        .map(|i| (31 * i + 17) as u8)
                        .collect()
                })
                .collect(),
        };
        let mut truncated = frames.clone();
        truncated.frames[1].pop();
        let error = preprocessor
            .preprocess_sampled_video_frames(truncated)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("frame 1 has 104 bytes, expected 105"),
            "{error}"
        );
        let result = preprocessor
            .preprocess_sampled_video_frames(frames)
            .unwrap();
        let grid = result.tensor("frame_grid_thw").unwrap();
        assert_eq!(grid.shape, [3, 3]);
        assert_eq!(grid.data, ImageTensorData::Int64([1, 2, 4].repeat(3)));
        assert_eq!(imported.clip_grid(&[[1, 2, 4]; 3]).unwrap(), [3, 2, 4]);
        let different_grid = imported.clip_grid(&[[1, 2, 4], [1, 4, 2], [1, 2, 4]]);
        assert!(different_grid.unwrap_err().to_string().contains("frame 1"));
        assert!(imported.clip_grid(&[[1, 2, 4]; 2]).is_err());
        let patches = result.tensor("pixel_values_videos").unwrap();
        assert_eq!(patches.shape, [24, 12]);
        let ImageTensorData::Fp32(rows) = &patches.data else {
            panic!("expected Float32 patch rows");
        };
        let reference: [[u8; 12]; 6] = [
            [52, 128, 107, 183, 83, 107, 138, 93, 114, 138, 169, 124],
            [177, 166, 60, 136, 121, 197, 91, 167, 124, 79, 110, 134],
            [171, 91, 141, 130, 202, 122, 172, 161, 41, 117, 96, 172],
            [104, 93, 143, 63, 135, 124, 174, 94, 166, 155, 49, 125],
            [98, 174, 68, 144, 129, 205, 99, 88, 160, 80, 130, 119],
            [172, 127, 158, 182, 82, 158, 137, 213, 93, 82, 132, 52],
        ];
        for (index, row) in [0, 7, 8, 15, 16, 23].into_iter().zip(reference) {
            for (lane, (&actual, code)) in rows[index * 12..index * 12 + 12]
                .iter()
                .zip(row)
                .enumerate()
            {
                let expected = (f32::from(code) - 127.5) / 127.5;
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "patch {index} lane {lane}"
                );
            }
        }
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
        let middle = 0.5 / 127.5;
        let expected = [
            -1., -1., -1., -1., middle, middle, middle, middle, 1., 1., 1., 1.,
        ];
        let ImageTensorData::Fp32(rows) = &pixels.data else {
            panic!("expected Float32 patch rows");
        };
        assert_eq!(rows.len(), 48);
        for row in rows.chunks_exact(12) {
            assert_eq!(row, expected);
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

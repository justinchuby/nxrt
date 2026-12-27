use super::*;
use serde_json::json;
use tempfile::{TempDir, tempdir};

fn write(root: &Path, file: &str, value: Value) {
    let file = root.join(file);
    fs::create_dir_all(file.parent().unwrap()).unwrap();
    fs::write(file, serde_json::to_vec(&value).unwrap()).unwrap();
}

fn fixture(pipeline: Pipeline) -> (TempDir, Value) {
    use Pipeline::*;
    let tmp = tempdir().unwrap();
    let root = tmp.path();
    let (class, scheduler) = match pipeline {
        StableDiffusionPipeline => ("StableDiffusionPipeline", "PNDMScheduler"),
        StableDiffusionXLPipeline => ("StableDiffusionXLPipeline", "EulerDiscreteScheduler"),
        FluxPipeline => ("FluxPipeline", "FlowMatchEulerDiscreteScheduler"),
    };
    let mut index = json!({
        "_class_name":class,
        "scheduler":["diffusers",scheduler],
        "text_encoder":["transformers","CLIPTextModel"],
        "tokenizer":["transformers","CLIPTokenizer"],
        "vae":["diffusers","AutoencoderKL"]
    });
    write(
        root,
        "scheduler/scheduler_config.json",
        json!({"_class_name":scheduler}),
    );
    write(
        root,
        "text_encoder/config.json",
        json!({"architectures":["CLIPTextModel"],"hidden_size":8}),
    );
    write(
        root,
        "tokenizer/tokenizer_config.json",
        json!({"tokenizer_class":"CLIPTokenizer"}),
    );
    write(
        root,
        "vae/config.json",
        json!({"_class_name":"AutoencoderKL","latent_channels":4}),
    );
    if pipeline != StableDiffusionPipeline {
        let flux = pipeline == FluxPipeline;
        let (encoder, tokenizer) = if flux {
            ("T5EncoderModel", "T5TokenizerFast")
        } else {
            ("CLIPTextModelWithProjection", "CLIPTokenizer")
        };
        index["text_encoder_2"] = json!(["transformers", encoder]);
        index["tokenizer_2"] = json!(["transformers", tokenizer]);
        write(
            root,
            "text_encoder_2/config.json",
            json!({"architectures":[encoder],"hidden_size":16,"d_model":32}),
        );
        write(
            root,
            "tokenizer_2/tokenizer_config.json",
            json!({"tokenizer_class":if flux {"T5Tokenizer"} else {tokenizer}}),
        );
    }
    if pipeline == FluxPipeline {
        index["transformer"] = json!(["diffusers", "FluxTransformer2DModel"]);
        write(
            root,
            "transformer/config.json",
            json!({"_class_name":"FluxTransformer2DModel","pooled_projection_dim":8,"joint_attention_dim":32,"in_channels":16}),
        );
    } else {
        index["unet"] = json!(["diffusers", "UNet2DConditionModel"]);
        write(
            root,
            "unet/config.json",
            json!({"_class_name":"UNet2DConditionModel","cross_attention_dim":if pipeline==StableDiffusionPipeline {8} else {24},"in_channels":4}),
        );
    }
    write(root, "model_index.json", index.clone());
    (tmp, index)
}

#[test]
fn resolves_conditioning_without_weights() {
    for (pipeline, width) in [
        (Pipeline::StableDiffusionPipeline, 8),
        (Pipeline::StableDiffusionXLPipeline, 24),
        (Pipeline::FluxPipeline, 32),
    ] {
        let (root, _) = fixture(pipeline);
        let inventory = inspect_diffusers(root.path(), Limits::default()).unwrap();
        assert_eq!(inventory.pipeline, pipeline);
        assert_eq!(inventory.conditioning_width, width);
        assert_eq!(inventory.latent_channels, 4);
    }
}

#[test]
fn declared_checker_is_never_silently_omitted() {
    let (root, mut index) = fixture(Pipeline::StableDiffusionPipeline);
    index["safety_checker"] = json!(["stable_diffusion", "StableDiffusionSafetyChecker"]);
    index["feature_extractor"] = json!(["transformers", "CLIPImageProcessor"]);
    write(root.path(), "model_index.json", index);
    write(
        root.path(),
        "safety_checker/config.json",
        json!({"architectures":["StableDiffusionSafetyChecker"]}),
    );
    write(
        root.path(),
        "feature_extractor/preprocessor_config.json",
        json!({"feature_extractor_type":"CLIPFeatureExtractor"}),
    );
    let report = inspect_diffusers(root.path(), Limits::default()).unwrap();
    assert!(
        report
            .requirements
            .iter()
            .any(|s| s.contains("safety checker"))
    );
}

#[test]
fn rejects_incompatible_components_and_custom_code() {
    let (root, index) = fixture(Pipeline::StableDiffusionXLPipeline);
    for (field, value) in [
        ("text_encoder_2", json!([null, null])),
        ("unet", json!(["python", "UNet2DConditionModel"])),
        ("custom_pipeline", json!("foo")),
        ("scheduler", json!(["diffusers", "PNDMScheduler"])),
    ] {
        let mut bad = index.clone();
        bad[field] = value;
        write(root.path(), "model_index.json", bad);
        assert!(
            inspect_diffusers(root.path(), Limits::default()).is_err(),
            "{field}"
        );
    }
    write(root.path(), "model_index.json", index);
    write(
        root.path(),
        "unet/config.json",
        json!({"_class_name":"UNet2DConditionModel","cross_attention_dim":16,"in_channels":4}),
    );
    assert!(
        inspect_diffusers(root.path(), Limits::default())
            .unwrap_err()
            .to_string()
            .contains("expected 24")
    );
}

#[test]
fn rejects_unpacked_flux_and_oversize_metadata() {
    let (root, _) = fixture(Pipeline::FluxPipeline);
    assert!(
        inspect_diffusers(
            root.path(),
            Limits {
                max_config_bytes: 12
            }
        )
        .unwrap_err()
        .to_string()
        .contains("model_index.json")
    );
    write(
        root.path(),
        "transformer/config.json",
        json!({"_class_name":"FluxTransformer2DModel","pooled_projection_dim":8,"joint_attention_dim":32,"in_channels":4}),
    );
    assert!(
        inspect_diffusers(root.path(), Limits::default())
            .unwrap_err()
            .to_string()
            .contains("expected 16")
    );
}

#[cfg(unix)]
#[test]
fn refuses_symlinked_configuration() {
    let (root, _) = fixture(Pipeline::StableDiffusionPipeline);
    let config = root.path().join("vae/config.json");
    let outside = tempdir().unwrap();
    let target = outside.path().join("config.json");
    fs::rename(&config, &target).unwrap();
    std::os::unix::fs::symlink(target, config).unwrap();
    assert!(
        inspect_diffusers(root.path(), Limits::default())
            .unwrap_err()
            .to_string()
            .contains("regular local file")
    );
}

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

fn tensor(path: &Path, key: &str, dtype: &str, payload: [u8; 2]) {
    let header =
        serde_json::to_vec(&json!({(key):{"dtype":dtype,"shape":[1],"data_offsets":[0,2]}}))
            .unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(payload);
    fs::write(path, bytes).unwrap();
}

#[derive(Debug)]
struct Admission;
impl nxrt_loader::ExternalMappingAdmission for Admission {
    fn reserve(
        &self,
        _: &Path,
        _: u64,
    ) -> Result<
        Box<dyn nxrt_memory_api::source_mapping::ExternalMappingLease>,
        Box<dyn std::error::Error + Send + Sync>,
    > {
        Ok(Box::new(()))
    }
}

#[test]
fn variant_is_explicit_and_keeps_original_storage() {
    let (root, _) = fixture(Pipeline::StableDiffusionPipeline);
    let model = inspect_diffusers(root.path(), Limits::default()).unwrap();
    let file = root
        .path()
        .join("unet/diffusion_pytorch_model.fp16.safetensors");
    tensor(&file, "proj", "BF16", [128, 63]);
    let inspect = |v| model.inspect_weights(Role::Denoiser, v, WeightLimits::default());
    assert!(inspect(None).is_err());
    assert!(inspect(Some("../escape")).is_err());
    let inventory = inspect(Some("fp16")).unwrap();
    let (_, meta) = inventory.tensors().next().unwrap();
    assert_eq!(meta.bytes, 2);
    let offset = meta.offset;
    let mapped = inventory.admit(std::sync::Arc::new(Admission)).unwrap();
    let value = mapped.tensor_bytes("proj").unwrap();
    assert_eq!(value, &[128, 63]);
    assert_eq!(
        value.as_ptr(),
        mapped.sources()[0].bytes()[offset..].as_ptr()
    );
    write(
        root.path(),
        "unet/diffusion_pytorch_model.safetensors.index.fp16.json",
        json!({"weight_map":{}}),
    );
    assert!(
        inspect(Some("fp16"))
            .err()
            .unwrap()
            .to_string()
            .contains("ambiguous")
    );
}

#[test]
fn sharded_component_checks_ownership_bounds_and_duplicate_names() {
    let (root, _) = fixture(Pipeline::FluxPipeline);
    let model = inspect_diffusers(root.path(), Limits::default()).unwrap();
    let dir = root.path().join("text_encoder_2");
    let index = "model.safetensors.index.json";
    let a = "model-00001-of-00002.safetensors";
    let b = "model-00002-of-00002.safetensors";
    let inspect = |max_shards| {
        model.inspect_weights(
            Role::SecondTextEncoder,
            None,
            WeightLimits {
                max_shards,
                ..Default::default()
            },
        )
    };
    write(&dir, index, json!({"weight_map":{"a":a,"b":b}}));
    tensor(&dir.join(a), "a", "F16", [0, 60]);
    assert!(inspect(2).is_err());
    tensor(&dir.join(b), "b", "F16", [0, 64]);
    assert!(inspect(1).is_err());
    let inspected = inspect(2).unwrap();
    assert_eq!(inspected.sources().len(), 2);
    assert_eq!(inspected.tensors().count(), 2);
    write(&dir, index, json!({"weight_map":{"a":b,"b":a}}));
    assert!(inspect(2).is_err());
    write(&dir, index, json!({"weight_map":{"a":"../a.safetensors"}}));
    assert!(inspect(2).is_err());
    fs::write(
        dir.join(index),
        format!(r#"{{"weight_map":{{"a":"{a}","a":"{a}"}}}}"#),
    )
    .unwrap();
    assert!(format!("{:#}", inspect(2).err().unwrap()).contains("duplicate weight_map"));
}
mod unet;

mod vae;
fn component_weights(
    file: &Path,
    dtype: &str,
    data: fn(usize) -> Vec<f32>,
    build: impl FnOnce(&mut dyn FnMut(&str, &[usize], bool)),
) {
    named_weights(
        file,
        dtype,
        |_, n| data(n),
        |tensor| {
            build(&mut |name, dims, bias| {
                tensor(&format!("{name}.weight"), dims);
                if bias {
                    tensor(&format!("{name}.bias"), &dims[..1]);
                }
            })
        },
    );
}

fn named_weights(
    file: &Path,
    dtype: &str,
    data: impl Fn(&str, usize) -> Vec<f32>,
    build: impl FnOnce(&mut dyn FnMut(&str, &[usize])),
) {
    let mut header = serde_json::Map::new();
    let mut bytes = Vec::new();
    build(&mut |name, shape| {
        let start = bytes.len();
        if dtype == "F32" {
            bytes.extend(
                data(name, shape.iter().product())
                    .into_iter()
                    .flat_map(f32::to_le_bytes),
            );
        } else if dtype == "BF16" {
            // Fixture encoding truncates the trailing mantissa. Numerical fixtures
            // use binary fractions exactly representable in both formats.
            bytes.extend(
                data(name, shape.iter().product())
                    .into_iter()
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()),
            );
        } else {
            bytes.resize(start + 2 * shape.iter().product::<usize>(), 0);
        }
        header.insert(
            name.into(),
            json!({"dtype":dtype,"shape":shape,"data_offsets":[start,bytes.len()]}),
        );
    });
    let header = serde_json::to_vec(&header).unwrap();
    fs::write(
        file,
        [(header.len() as u64).to_le_bytes().to_vec(), header, bytes].concat(),
    )
    .unwrap();
}
mod dance;
mod flow;
mod workflow;

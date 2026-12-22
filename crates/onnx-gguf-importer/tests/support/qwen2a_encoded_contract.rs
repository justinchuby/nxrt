use nxrt_loader::{AdmittedWeightSource, GgufIndex, KeyedWeightFile, OpenedWeightSource};
use nxrt_preprocess::audio::{AudioDecodeLimits, AudioProgram, AudioTensorData, encode_wav_f32};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_gguf_importer::{
    CompanionModelConfig,
    audio_mmproj::{BuiltQwen2aAudio, Qwen2aWindowInput, Qwen2aWindowRecipe},
    clip::BuildOptions,
};
use std::{io::Read, num::NonZeroUsize, path::PathBuf, sync::Arc};

type TestResult<T> = Result<T, Box<dyn std::error::Error>>;

fn resolve(
    index: &GgufIndex<'_>,
    processor: &[u8],
    thinker: &[u8],
    options: BuildOptions,
    max_elements: usize,
) -> TestResult<Qwen2aWindowRecipe> {
    let parse = |bytes, label| CompanionModelConfig::parse(bytes, label, 1024 * 1024);
    Ok(Qwen2aWindowRecipe::resolve(
        index,
        &parse(processor, "preprocessor_config.json")?,
        &parse(thinker, "config.json")?,
        options,
        NonZeroUsize::new(max_elements).ok_or("missing test analysis bound")?,
    )?)
}

fn source_file(env: &str) -> TestResult<Vec<u8>> {
    let path = std::env::var_os(env)
        .ok_or_else(|| format!("set {env} to the verified original sidecar"))?;
    Ok(std::fs::read(path)?)
}

fn projector_path() -> TestResult<PathBuf> {
    Ok(std::env::var_os("QWEN2A_OMNI_MMPROJ")
        .ok_or("set QWEN2A_OMNI_MMPROJ to the verified projector")?
        .into())
}

fn waveform(count: usize, rate: u32) -> TestResult<Vec<u8>> {
    let pcm = (0..count)
        .map(|i| (((i * 37) % 127) as f32 - 63.0) / 128.0)
        .collect::<Vec<_>>();
    Ok(encode_wav_f32(&pcm, rate, 1)?)
}

struct FrontendOutput {
    mel_shape: Vec<i64>,
    mel: Vec<f32>,
    samples: i64,
    length: i64,
    mask_shape: Vec<i64>,
    mask: Vec<i64>,
}

impl FrontendOutput {
    fn run(program: &AudioProgram, wav: &[u8]) -> TestResult<Self> {
        let output = program.run(&[wav], AudioDecodeLimits::APPLICATION_POLICY)?;
        let [features, samples, length, mask] = output.as_slice() else {
            return Err("expected features, sample count, valid length and mask".into());
        };
        let (
            AudioTensorData::Fp32(mel),
            AudioTensorData::Int64(samples_data),
            AudioTensorData::Int64(length_data),
            AudioTensorData::Int64(mask_data),
        ) = (&features.data, &samples.data, &length.data, &mask.data)
        else {
            return Err("unexpected frontend output dtypes".into());
        };
        assert_eq!(samples.shape, [1]);
        assert_eq!(length.shape, [1]);
        Ok(Self {
            mel_shape: features.shape.clone(),
            mel: mel.clone(),
            samples: samples_data[0],
            length: length_data[0],
            mask_shape: mask.shape.clone(),
            mask: mask_data.clone(),
        })
    }

    fn bind<'a>(&self, recipe: &'a Qwen2aWindowRecipe) -> TestResult<Qwen2aWindowInput<'a>> {
        Ok(recipe.bind_input(
            &self.mel_shape,
            &self.mel,
            self.samples,
            self.length,
            &self.mask_shape,
            &self.mask,
        )?)
    }
}

fn cpu_forward(
    built: BuiltQwen2aAudio,
    input: &Qwen2aWindowInput<'_>,
    source: &AdmittedWeightSource,
    mapping: &Arc<super::Mapping>,
) -> TestResult<Vec<f32>> {
    let rows = built.projected_frames;
    let width = built.model.projected_width;
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            built.model.artifact.into_parts().0,
            vec![KeyedWeightFile::gguf_source(source.clone())],
        )
        .external_weight_mapping_admission(mapping.clone())
        .device(DevicePreference::Cpu)
        .build()?;
    assert_eq!(session.device_id(), nxrt_ir::DeviceId::cpu());
    assert!(session.heterogeneous_placement_report().is_none());
    let input = Tensor::from_f32(&input.shape(), input.values())?;
    let result = session.run(&[("input_features", &input)])?;
    let [output] = result.as_slice() else {
        return Err("expected exactly one completed projector output".into());
    };
    assert_eq!(output.dtype, nxrt_ir::DataType::Float32);
    assert_eq!(output.shape, [rows, width]);
    let data = output.to_vec_f32();
    assert_eq!(data.len(), rows * width);
    assert!(data.iter().all(|v| v.is_finite()));
    Ok(data)
}

pub(super) fn exercise_synthetic_cpu_recipe(
    index: &GgufIndex<'_>,
    source: &AdmittedWeightSource,
    mapping: &Arc<super::Mapping>,
) -> TestResult<()> {
    let processor = br#"{"feature_extractor_type":"WhisperFeatureExtractor","sampling_rate":32,
        "feature_size":1,"n_fft":8,"hop_length":2,"chunk_length":1,"n_samples":32,"nb_max_frames":16,
        "padding_side":"right","padding_value":0,"dither":0,"return_attention_mask":true}"#;
    let thinker = br#"{"thinker_config":{"audio_config":{"num_mel_bins":1,"d_model":2,
        "encoder_layers":1,"encoder_attention_heads":1,"max_source_positions":4,"n_window":4,"output_dim":1}}}"#;
    let recipe = resolve(index, processor, thinker, super::opts(), 128)?;
    let program = AudioProgram::from_program(&recipe.preprocessing())?;
    for (count, frames, rows) in [(5, 3, 1), (8, 4, 1), (11, 6, 1), (13, 7, 2), (16, 8, 2)] {
        let frontend = FrontendOutput::run(&program, &waveform(count, 32)?)?;
        let input = frontend.bind(&recipe)?;
        assert_eq!(input.shape(), [1, 1, frames]);
        assert_eq!(input.build_projector()?.projected_frames, rows);
    }
    let frontend = FrontendOutput::run(&program, &waveform(9, 32)?)?;
    assert_eq!((frontend.samples, frontend.length), (9, 5));
    let input = frontend.bind(&recipe)?;
    assert_eq!(input.shape(), [1, 1, 5]);
    let built = input.build_projector()?;
    assert_eq!(built.projected_frames, 1);
    assert!(
        cpu_forward(built, &input, source, mapping)?
            .iter()
            .any(|&v| v != 0.0)
    );

    assert!(FrontendOutput::run(&program, b"not a WAV").is_err());
    assert!(FrontendOutput::run(&program, &waveform(9, 64)?).is_err());
    for (count, reason) in [(4, "3..=8"), (17, "3..=8"), (33, "decoded sample count")] {
        let invalid = FrontendOutput::run(&program, &waveform(count, 32)?)?;
        assert_eq!(invalid.samples, count as i64);
        let error = invalid
            .bind(&recipe)
            .err()
            .ok_or("out-of-window input was bound")?;
        assert!(error.to_string().contains(reason), "{error}");
    }
    let mut wrong_axis = frontend;
    wrong_axis.mel_shape.swap(1, 2);
    assert!(wrong_axis.bind(&recipe).is_err());
    wrong_axis.mel_shape.swap(1, 2);
    wrong_axis.mask.swap(0, 5);
    assert!(wrong_axis.bind(&recipe).is_err());
    wrong_axis.mask.swap(0, 5);
    wrong_axis.length = -1;
    assert!(wrong_axis.bind(&recipe).is_err());
    wrong_axis.length = 5;
    wrong_axis.mel[0] = f32::NAN;
    assert!(wrong_axis.bind(&recipe).is_err());
    assert!(resolve(index, processor, thinker, super::opts(), 31).is_err());
    let mut conflicting_header = nxrt_loader::gguf_index(source.bytes(), source.source().length())?;
    conflicting_header.metadata.insert(
        "clip.audio.hop_length",
        nxrt_loader::GgufMetadataValue::Uint32(3),
    );
    let error = resolve(&conflicting_header, processor, thinker, super::opts(), 128)
        .err()
        .ok_or("accepted conflicting hop lengths")?;
    assert!(
        error.to_string().contains("clip.audio.hop_length")
            && error.to_string().contains("disagree")
    );
    let mut malformed: serde_json::Value = serde_json::from_slice(thinker)?;
    malformed["thinker_config"]["audio_config"]["max_source_positions"] = serde_json::json!(5);
    assert!(
        resolve(
            index,
            processor,
            &serde_json::to_vec(&malformed)?,
            super::opts(),
            128
        )
        .is_err()
    );
    let duplicate = format!(
        r#"{{"sample_rate":32,{}"#,
        std::str::from_utf8(processor)?
            .strip_prefix('{')
            .ok_or("missing object")?
    );
    assert!(
        resolve(index, duplicate.as_bytes(), thinker, super::opts(), 128)
            .err()
            .ok_or("accepted ambiguous sampling rate")?
            .to_string()
            .contains("duplicate field")
    );
    let mut missing: serde_json::Value = serde_json::from_slice(processor)?;
    missing
        .as_object_mut()
        .ok_or("missing processor object")?
        .remove("hop_length");
    assert!(
        resolve(
            index,
            &serde_json::to_vec(&missing)?,
            thinker,
            super::opts(),
            128
        )
        .is_err()
    );
    Ok(())
}

fn original_recipe(index: &GgufIndex<'_>) -> TestResult<Qwen2aWindowRecipe> {
    resolve(
        index,
        &source_file("QWEN2A_PREPROCESSOR_CONFIG")?,
        &source_file("QWEN2A_THINKER_CONFIG")?,
        super::original_qwen2a_opts(),
        5_000_000,
    )
}

#[test]
#[ignore = "requires pinned processor/thinker JSON and the full original F16 projector; use the fixture runner with --projector-weights"]
fn original_qwen2a_encoded_single_window_runs_projector_on_native_cpu() -> TestResult<()> {
    let path = projector_path()?;
    let mapping = Arc::new(super::Mapping);
    let source = OpenedWeightSource::open_confined(
        path.parent().ok_or("missing projector directory")?,
        path.file_name().ok_or("missing projector name")?,
        "original-qwen2a.gguf",
    )?
    .admit_and_map(mapping.clone(), || Ok(()))?;
    let index = source.gguf_index()?;
    let recipe = original_recipe(&index)?;
    let program = AudioProgram::from_program(&recipe.preprocessing())?;
    for (samples, valid, rows) in [(641, 5, 1), (961, 7, 2)] {
        let frontend = FrontendOutput::run(&program, &waveform(samples, 16_000)?)?;
        let input = frontend.bind(&recipe)?;
        assert_eq!(frontend.samples, samples as i64);
        assert_eq!(input.shape(), [1, 128, valid]);
        let built = input.build_projector()?;
        assert_eq!(built.projected_frames, rows);
        assert_eq!(built.model.projected_width, 2048);
        let output = cpu_forward(built, &input, &source, &mapping)?;
        assert!(
            output
                .chunks_exact(2048)
                .all(|row| row.iter().any(|&v| v != 0.0))
        );
        eprintln!(
            "QWEN2A_CPU_FORWARD samples={samples} valid_mel={valid} output=[{rows}, 2048] all_finite=true"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hash-verified processor/thinker JSON and original projector header; see the fixture runner"]
fn original_qwen2a_encoded_frontend_validates_lengths_and_graph_geometry() -> TestResult<()> {
    let mut prefix = Vec::new();
    std::fs::File::open(projector_path()?)?
        .take(256 * 1024)
        .read_to_end(&mut prefix)?;
    let index = nxrt_loader::gguf_index(&prefix, 2_623_983_328)?;
    let recipe = original_recipe(&index)?;
    assert!(
        onnx_gguf_importer::mmproj_frontend(&index)
            .unwrap_err()
            .to_string()
            .contains("automatic companion admission")
    );
    let program = AudioProgram::from_program(&recipe.preprocessing())?;
    let frontend = FrontendOutput::run(&program, &waveform(641, 16_000)?)?;
    let input = frontend.bind(&recipe)?;
    assert_eq!(frontend.samples, 641);
    assert_eq!(input.shape(), [1, 128, 5]);
    assert_eq!(frontend.mel_shape, [1, 128, 30_000]);
    let built = input.build_projector()?;
    assert_eq!(built.projected_frames, 1);
    let graph = built.model.artifact.graph();
    let ([mel], [features]) = (graph.inputs(), graph.outputs()) else {
        return Err("expected one projector input and output".into());
    };
    for (id, name, shape) in [
        (*mel, "input_features", input.shape().to_vec()),
        (*features, "audio_features", vec![1, 2048]),
    ] {
        let value = graph.value(id);
        assert_eq!(value.name.as_deref(), Some(name));
        assert_eq!(value.dtype(), nxrt_ir::DataType::Float32);
        assert_eq!(
            value.shape(),
            shape
                .into_iter()
                .map(nxrt_ir::Dim::Static)
                .collect::<Vec<_>>()
        );
    }
    // Independent WhisperFeatureExtractor (Transformers 5.22.1, Torch
    // 2.15.0+cpu) with the hash-pinned sidecar and the same deterministic PCM.
    for (bin, frame, expected) in [
        (0, 0, 0.272_508_32_f32),
        (0, 4, 0.381_738_2),
        (1, 3, -0.096_641_66),
        (20, 1, 0.575_147_03),
        (57, 2, 0.540_411_53),
        (90, 4, 0.558_559_4),
        (127, 0, 0.560_291_2),
        (127, 4, 0.585_789_1),
    ] {
        let actual = input.values()[bin * 5 + frame];
        assert!(
            (actual - expected).abs() <= 2e-4,
            "mel[{bin},{frame}] {actual} != {expected}"
        );
    }
    assert!((frontend.mel[29_999] - (-0.776_712_4)).abs() <= 2e-4);
    eprintln!(
        "QWEN2A_ENCODED_CONTRACT samples=641 padded_frames=30000 valid_mel=5 projected_rows=1"
    );
    Ok(())
}

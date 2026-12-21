use nxrt_loader::{GgufIndex, GgufMetadataValue};
use nxrt_mobius::gguf::audio_mmproj::build_qwen2a_for_mel_frames;
use nxrt_preprocess::audio::{AudioDecodeLimits, AudioProgram, AudioTensorData, encode_wav_f32};
use serde::Deserialize;
use serde_json::json;
use std::{io::Read, path::Path};

type TestResult<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct Preprocessor {
    feature_extractor_type: String,
    #[serde(alias = "sample_rate")]
    sampling_rate: u32,
    #[serde(alias = "num_mel_bins")]
    feature_size: usize,
    n_fft: usize,
    hop_length: usize,
    chunk_length: usize,
    n_samples: usize,
    nb_max_frames: usize,
    padding_side: String,
    padding_value: f32,
    dither: f32,
    return_attention_mask: bool,
}

#[derive(Deserialize)]
struct Decoder {
    thinker_config: Thinker,
}

#[derive(Deserialize)]
struct Thinker {
    audio_config: Encoder,
}

#[derive(Deserialize)]
struct Encoder {
    num_mel_bins: usize,
    d_model: usize,
    encoder_layers: u32,
    encoder_attention_heads: u32,
    max_source_positions: usize,
    n_window: usize,
    output_dim: usize,
}

struct Contract {
    frontend: Preprocessor,
    encoder: Encoder,
    single_window_frames: usize,
}

impl Contract {
    fn parse(preprocessor: &[u8], config: &[u8]) -> TestResult<Self> {
        let frontend: Preprocessor = serde_json::from_slice(preprocessor)?;
        let Decoder {
            thinker_config: Thinker {
                audio_config: encoder,
            },
        } = serde_json::from_slice(config)?;
        if frontend.feature_extractor_type != "WhisperFeatureExtractor"
            || frontend.padding_side != "right"
            || frontend.padding_value != 0.0
            || frontend.dither != 0.0
            || !frontend.return_attention_mask
        {
            return Err("expected un-dithered Whisper features with right zero padding and a valid-sample mask".into());
        }
        if frontend.sampling_rate == 0
            || frontend.feature_size == 0
            || frontend.feature_size != encoder.num_mel_bins
            || frontend.n_fft < 2
            || !frontend.n_fft.is_multiple_of(2)
            || frontend.hop_length == 0
            || frontend.hop_length > frontend.n_fft
            || frontend.n_samples <= frontend.n_fft
            || frontend.nb_max_frames.checked_mul(frontend.hop_length) != Some(frontend.n_samples)
            || frontend
                .chunk_length
                .checked_mul(frontend.sampling_rate as usize)
                != Some(frontend.n_samples)
        {
            return Err(
                "inconsistent sample, frame, FFT, or mel extent in processor metadata".into(),
            );
        }
        let single_window_frames = encoder
            .n_window
            .checked_mul(2)
            .ok_or("encoder window overflows")?;
        if encoder.d_model == 0
            || encoder.encoder_layers == 0
            || encoder.encoder_attention_heads == 0
            || !encoder
                .d_model
                .is_multiple_of(encoder.encoder_attention_heads as usize)
            || encoder.output_dim == 0
            || single_window_frames < 3
            || single_window_frames > frontend.nb_max_frames
            || single_window_frames.div_ceil(2) > encoder.max_source_positions
        {
            return Err("inconsistent single-window encoder geometry or position capacity".into());
        }
        Ok(Self {
            frontend,
            encoder,
            single_window_frames,
        })
    }

    fn validate_projector(&self, index: &GgufIndex<'_>) -> TestResult<()> {
        let enc = &self.encoder;
        if !matches!(index.metadata.get("clip.audio.attention.head_count"),
            Some(GgufMetadataValue::Uint32(value)) if *value == enc.encoder_attention_heads)
            || !matches!(index.metadata.get("clip.audio.block_count"),
                Some(GgufMetadataValue::Uint32(value)) if *value == enc.encoder_layers)
        {
            return Err("thinker heads or encoder layers do not match the projector header".into());
        }
        for (name, expected) in [
            ("a.conv1d.1.weight", vec![enc.d_model, enc.num_mel_bins, 3]),
            ("a.conv1d.2.weight", vec![enc.d_model, enc.d_model, 3]),
            (
                "a.position_embd.weight",
                vec![enc.max_source_positions, enc.d_model],
            ),
            ("mm.a.fc.weight", vec![enc.output_dim, enc.d_model]),
        ] {
            let tensor = index
                .tensors
                .get(name)
                .ok_or_else(|| format!("missing {name}"))?;
            if tensor
                .decoded_shape
                .as_ref()
                .unwrap_or(&tensor.storage.shape)
                != &expected
            {
                return Err(format!(
                    "{name} does not match the declared thinker extent {expected:?}"
                )
                .into());
            }
        }
        Ok(())
    }

    fn rows_for_samples(&self, samples: usize) -> TestResult<(usize, usize)> {
        if samples == 0 || samples > self.frontend.n_samples {
            return Err(
                "empty or out-of-range waveform for the declared processor sample capacity".into(),
            );
        }
        // Right padding preserves a prefix; the upstream mask selects every
        // hop-aligned original sample, including the first of a partial hop.
        let valid_mel = samples.div_ceil(self.frontend.hop_length);
        if valid_mel > self.single_window_frames {
            return Err("chunked encoder input is outside this single-window fixture".into());
        }
        let rows = valid_mel.div_ceil(2) / 2;
        if rows == 0 {
            return Err("valid mel frames cannot produce a complete pooled row".into());
        }
        Ok((valid_mel, rows))
    }

    fn verify_mask(&self, mask: &[i64], samples: usize) -> TestResult<(usize, usize)> {
        let (valid, rows) = self.rows_for_samples(samples)?;
        if mask.len() != self.frontend.nb_max_frames
            || mask
                .iter()
                .enumerate()
                .any(|(i, &v)| v != i64::from(i < valid))
        {
            return Err("mel attention mask disagrees with the original waveform's right-padded valid prefix".into());
        }
        Ok((valid, rows))
    }

    fn audio_program(&self) -> TestResult<AudioProgram> {
        let p = &self.frontend;
        // Mirrors the pinned Whisper extractor: right-pad first, reflect at
        // the centered FFT boundary, and omit the terminal STFT column.
        Ok(AudioProgram::from_program(&serde_json::from_value(
            json!({
                "transforms": [
                    {"op":"decode","outputs":["pcm"]},
                    {"op":"pad","inputs":["pcm"],"outputs":["padded"],"mode":"right","target_length":p.n_samples,"pad_value":p.padding_value},
                    {"op":"log_mel","inputs":["padded"],"outputs":["log"],"sample_rate":p.sampling_rate,
                     "n_fft":p.n_fft,"hop_length":p.hop_length,"win_length":p.n_fft,"num_mel_bins":p.feature_size,
                     "window":"hann","center_padding":"reflect","frame_count":"hop_floor",
                     "projection":"power","mel_scale":"slaney","log_base":"base10","mel_floor_mode":"clamp","mel_floor":1e-10},
                    {"op":"normalize","inputs":["log"],"outputs":["mel"],"mode":"whisper_log_mel"},
                    {"op":"emit_valid_frames","inputs":["mel"],"outputs":["length"]},
                    {"op":"emit_validity_mask","inputs":["mel"],"outputs":["mask"]}
                ],
                "outputs": [
                    {"name":"features","source":"mel","content":"audio_features","dtype":"float32"},
                    {"name":"length","source":"length","content":"valid_frames","dtype":"int64"},
                    {"name":"mask","source":"mask","content":"validity_mask","dtype":"int64"}
                ]
            }),
        )?)?)
    }
}

fn source_file(env: &str) -> TestResult<Vec<u8>> {
    let path = std::env::var_os(env)
        .ok_or_else(|| format!("set {env} to the verified original sidecar"))?;
    Ok(std::fs::read(path)?)
}

#[test]
#[ignore = "requires pinned processor/thinker JSON and the full original F16 projector; use the fixture runner with --projector-weights"]
fn original_qwen2a_encoded_single_window_runs_projector_on_native_cpu() -> TestResult<()> {
    use nxrt_loader::{KeyedWeightFile, OpenedWeightSource};
    use nxrt_preprocess::audio::decode_audio;
    use nxrt_session::{DevicePreference, InferenceSession, Tensor};
    use std::sync::Arc;

    let contract = Contract::parse(
        &source_file("QWEN2A_PREPROCESSOR_CONFIG")?,
        &source_file("QWEN2A_THINKER_CONFIG")?,
    )?;
    let path = std::env::var_os("QWEN2A_OMNI_MMPROJ")
        .ok_or("set QWEN2A_OMNI_MMPROJ to the verified original weights")?;
    let path = Path::new(&path);
    let mapping = Arc::new(super::Mapping);
    let source = OpenedWeightSource::open_confined(
        path.parent().ok_or("projector has no parent directory")?,
        path.file_name().ok_or("projector has no filename")?,
        "original-qwen2a.gguf",
    )?
    .admit_and_map(mapping.clone(), || Ok(()))?;
    let index = source.gguf_index()?;
    contract.validate_projector(&index)?;
    let program = contract.audio_program()?;
    let limits = AudioDecodeLimits::APPLICATION_POLICY;
    let prepare = |wav: &[u8]| -> TestResult<_> {
        let decoded = decode_audio(wav, limits)?;
        if decoded.sample_rate != contract.frontend.sampling_rate {
            return Err("this fixture requires PCM at the pinned processor rate".into());
        }
        let count = decoded.samples.len();
        contract.rows_for_samples(count)?;
        drop(decoded);
        let result = program.run(&[wav], limits)?;
        let [features, length, mask] = result.as_slice() else {
            return Err("expected features, length and attention mask".into());
        };
        let (
            AudioTensorData::Fp32(mel),
            AudioTensorData::Int64(length),
            AudioTensorData::Int64(mask),
        ) = (&features.data, &length.data, &mask.data)
        else {
            return Err("unexpected frontend output dtypes".into());
        };
        let bins = contract.frontend.feature_size;
        let padded = contract.frontend.nb_max_frames;
        let (valid, projected) = contract.verify_mask(mask, count)?;
        assert_eq!(length.as_slice(), [valid as i64]);
        assert_eq!(features.shape, [1, bins as i64, padded as i64]);
        assert_eq!(mel.len(), bins * padded);

        // A mask of the right-padded tape selects a prefix in each mel bin,
        // not a contiguous prefix of the flattened tensor.
        let mel = mel
            .chunks_exact(padded)
            .flat_map(|bin| &bin[..valid])
            .copied()
            .collect::<Vec<_>>();
        assert!(mel.iter().all(|v| v.is_finite()));
        Ok((
            count,
            valid,
            projected,
            Tensor::from_f32(&[1, bins, valid], &mel)?,
        ))
    };
    let wav = |count| {
        let pcm = (0..count)
            .map(|i| (((i * 37) % 127) as f32 - 63.0) / 128.0)
            .collect::<Vec<_>>();
        encode_wav_f32(&pcm, contract.frontend.sampling_rate, 1)
    };
    let hop = contract.frontend.hop_length;
    assert!(prepare(b"not a WAV").is_err());
    for (count, reason) in [
        (2 * hop, "complete pooled row"),
        (
            contract.single_window_frames * hop + 1,
            "outside this single-window fixture",
        ),
    ] {
        let error = prepare(&wav(count)?)
            .err()
            .ok_or("invalid waveform reached projector input")?;
        assert!(error.to_string().contains(reason), "{error}");
        eprintln!("QWEN2A_CPU_REFUSAL samples={count} reason={error}");
    }

    for (count, expected) in [(4 * hop + 1, (5, 1)), (6 * hop + 1, (7, 2))] {
        let (samples, valid, rows, input) = prepare(&wav(count)?)?;
        assert_eq!((samples, valid, rows), (count, expected.0, expected.1));
        let built = build_qwen2a_for_mel_frames(&index, super::original_qwen2a_opts(), valid)?;
        assert_eq!(built.projected_frames, rows);
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.model.artifact.graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .external_weight_mapping_admission(mapping.clone())
            .device(DevicePreference::Cpu)
            .build()?;
        assert_eq!(session.device_id(), nxrt_ir::DeviceId::cpu());
        assert!(session.heterogeneous_placement_report().is_none());
        let result = session.run(&[("input_features", &input)])?;
        let [output] = result.as_slice() else {
            return Err("expected exactly one completed projector output".into());
        };
        assert_eq!(output.dtype, nxrt_ir::DataType::Float32);
        assert_eq!(output.shape, [rows, contract.encoder.output_dim]);
        let values = output.to_vec_f32();
        assert_eq!(values.len(), rows * contract.encoder.output_dim);
        for row in values.chunks_exact(contract.encoder.output_dim) {
            assert!(row.iter().all(|v| v.is_finite()));
            assert!(row.iter().any(|&v| v != 0.0));
        }
        eprintln!(
            "QWEN2A_CPU_FORWARD samples={samples} valid_mel={valid} output={:?} all_finite=true",
            output.shape
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hash-verified processor/thinker JSON and original projector header; see the fixture runner"]
fn original_qwen2a_encoded_frontend_validates_lengths_and_graph_geometry() -> TestResult<()> {
    let preprocessor = source_file("QWEN2A_PREPROCESSOR_CONFIG")?;
    let config = source_file("QWEN2A_THINKER_CONFIG")?;
    let contract = Contract::parse(&preprocessor, &config)?;
    let path = std::env::var_os("QWEN2A_OMNI_MMPROJ")
        .ok_or("set QWEN2A_OMNI_MMPROJ to the verified header prefix")?;
    let mut prefix = Vec::new();
    std::fs::File::open(Path::new(&path))?
        .take(256 * 1024)
        .read_to_end(&mut prefix)?;
    let index = nxrt_loader::gguf_index(&prefix, 2_623_983_328)?;
    contract.validate_projector(&index)?;
    assert!(
        nxrt_mobius::gguf::mmproj_frontend(&index)
            .unwrap_err()
            .to_string()
            .contains("automatic companion admission")
    );
    let hop = contract.frontend.hop_length;
    for (samples, expected) in [
        (2 * hop + 1, (3, 1)),
        (4 * hop, (4, 1)),
        (4 * hop + 1, (5, 1)),
        (5 * hop + 1, (6, 1)),
        (6 * hop + 1, (7, 2)),
        (200 * hop, (200, 50)),
    ] {
        assert_eq!(contract.rows_for_samples(samples)?, expected);
        let graph = build_qwen2a_for_mel_frames(&index, super::original_qwen2a_opts(), expected.0)?;
        assert_eq!(graph.projected_frames, expected.1);
        assert_eq!(graph.model.projected_width, contract.encoder.output_dim);
    }
    for samples in [
        0,
        1,
        2 * hop,
        200 * hop + 1,
        contract.frontend.n_samples + 1,
    ] {
        assert!(
            contract.rows_for_samples(samples).is_err(),
            "accepted {samples} samples"
        );
    }
    let mut wrong_width: serde_json::Value = serde_json::from_slice(&preprocessor)?;
    wrong_width["feature_size"] = json!(0);
    assert!(Contract::parse(&serde_json::to_vec(&wrong_width)?, &config).is_err());
    let mut missing_hop: serde_json::Value = serde_json::from_slice(&preprocessor)?;
    missing_hop
        .as_object_mut()
        .ok_or("missing preprocessor config object")?
        .remove("hop_length");
    let error = Contract::parse(&serde_json::to_vec(&missing_hop)?, &config)
        .err()
        .ok_or("accepted missing hop_length")?;
    assert!(error.to_string().contains("missing field `hop_length`"));
    let duplicate = format!(
        r#"{{"sample_rate":16000,{}"#,
        std::str::from_utf8(&preprocessor)?
            .trim_start()
            .strip_prefix('{')
            .ok_or("missing object")?
    );
    assert!(
        Contract::parse(duplicate.as_bytes(), &config)
            .err()
            .ok_or("accepted ambiguous sampling rate")?
            .to_string()
            .contains("duplicate field")
    );
    let mut missing: serde_json::Value = serde_json::from_slice(&config)?;
    missing["thinker_config"]["audio_config"]
        .as_object_mut()
        .ok_or("missing audio config object")?
        .remove("n_window");
    assert!(Contract::parse(&preprocessor, &serde_json::to_vec(&missing)?).is_err());
    missing["thinker_config"]["audio_config"]["n_window"] =
        json!(contract.encoder.max_source_positions + 1);
    assert!(
        Contract::parse(&preprocessor, &serde_json::to_vec(&missing)?)
            .err()
            .ok_or("accepted an encoder window past the position table")?
            .to_string()
            .contains("position capacity")
    );
    let mut wrong_positions: serde_json::Value = serde_json::from_slice(&config)?;
    wrong_positions["thinker_config"]["audio_config"]["max_source_positions"] =
        json!(contract.encoder.max_source_positions + 1);
    let wrong = Contract::parse(&preprocessor, &serde_json::to_vec(&wrong_positions)?)?;
    assert!(
        wrong
            .validate_projector(&index)
            .unwrap_err()
            .to_string()
            .contains("a.position_embd.weight")
    );

    let count = 4 * hop + 1;
    let samples = (0..count)
        .map(|i| (((i * 37) % 127) as f32 - 63.0) / 128.0)
        .collect::<Vec<_>>();
    let wav = encode_wav_f32(&samples, contract.frontend.sampling_rate, 1)?;
    let result = contract
        .audio_program()?
        .run(&[&wav], AudioDecodeLimits::APPLICATION_POLICY)?;
    let [features, length, mask] = result.as_slice() else {
        return Err("expected features, length and attention mask".into());
    };
    let (
        AudioTensorData::Fp32(features_data),
        AudioTensorData::Int64(length_data),
        AudioTensorData::Int64(mask_data),
    ) = (&features.data, &length.data, &mask.data)
    else {
        return Err("unexpected frontend output dtypes".into());
    };
    let frames = contract.frontend.nb_max_frames;
    assert_eq!(
        features.shape,
        [1, contract.frontend.feature_size as i64, frames as i64]
    );
    assert_eq!(length.shape, [1]);
    assert_eq!(mask.shape, [1, frames as i64]);
    let (valid, projected) = contract.verify_mask(mask_data, count)?;
    assert_eq!(length_data.as_slice(), [valid as i64]);
    assert_eq!((valid, projected), (5, 1));
    let built = build_qwen2a_for_mel_frames(&index, super::original_qwen2a_opts(), valid)?;
    let graph = &built.model.artifact.graph;
    let [input] = graph.inputs() else {
        return Err("expected one fixed-mel projector input".into());
    };
    let [output] = graph.outputs() else {
        return Err("expected one fixed-mel projector output".into());
    };
    for (port, name, shape) in [
        (
            *input,
            "input_features",
            vec![1, contract.frontend.feature_size, valid],
        ),
        (
            *output,
            "audio_features",
            vec![projected, contract.encoder.output_dim],
        ),
    ] {
        let value = graph.value(port);
        assert_eq!(value.name.as_deref(), Some(name));
        assert_eq!(value.dtype(), nxrt_ir::DataType::Float32);
        assert_eq!(
            value.shape(),
            shape
                .into_iter()
                .map(nxrt_ir::Dim::Static)
                .collect::<Vec<_>>(),
            "{name} must use the geometry proven by the decoded waveform",
        );
    }
    let mut bad_mask = mask_data.clone();
    bad_mask.swap(0, valid);
    assert!(contract.verify_mask(&bad_mask, count).is_err());
    assert!(features_data.iter().all(|v| v.is_finite()));
    // Independent WhisperFeatureExtractor (Transformers 5.22.1, Torch
    // 2.15.0+cpu) with the hash-pinned sidecar and the same deterministic PCM.
    for (bin, frame, expected) in [
        (0, 0, 0.272_508_32_f32),
        (0, 4, 0.381_738_19),
        (1, 3, -0.096_641_66),
        (20, 1, 0.575_147_03),
        (57, 2, 0.540_411_53),
        (90, 4, 0.558_559_42),
        (127, 0, 0.560_291_17),
        (127, 4, 0.585_789_1),
        (0, frames - 1, -0.776_712_4),
    ] {
        let actual = features_data[bin * frames + frame];
        assert!(
            (actual - expected).abs() <= 2e-4,
            "mel[{bin},{frame}] {actual} != {expected}"
        );
    }
    eprintln!(
        "QWEN2A_ENCODED_CONTRACT samples={count} padded_frames={frames} valid_mel={valid} projected_rows={projected}"
    );
    Ok(())
}

use super::*;
use nxrt_metadata::{AudioOutputBinding, AudioPreprocessingProgram, AudioTransform};

#[derive(Deserialize)]
struct FeatureExtractor {
    feature_extractor_type: String,
    feature_size: NonZeroUsize,
    sampling_rate: u32,
    n_fft: NonZeroUsize,
    win_length: NonZeroUsize,
    hop_length: NonZeroUsize,
    #[serde(default = "default_preemphasis")]
    preemphasis: Option<f64>,
    #[serde(default)]
    padding_value: f32,
    padding_side: Option<String>,
}

#[derive(Deserialize)]
struct Processor {
    processor_class: String,
    feature_extractor: FeatureExtractor,
}

fn default_preemphasis() -> Option<f64> {
    Some(0.97)
}

/// Import the original waveform recipe without opening weights. The program
/// emits mel-major `mel_features` and an Int64 `frame_validity` mask.
pub fn import_parakeet_preprocessing(directory: &Path) -> Result<AudioPreprocessingProgram> {
    let model = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let encoder = match resolver::checkpoint_identity(&model)?.model_type.as_str() {
        "parakeet_ctc" => Parent::parse_layout(&model, "ParakeetForCTC")?.encoder_config,
        "parakeet_tdt" => Parent::parse_layout(&model, "ParakeetForTDT")?.encoder_config,
        "parakeet_rnnt" => Parent::parse_layout(&model, "ParakeetForRNNT")?.encoder_config,
        "parakeet_encoder" => {
            serde_json::from_slice(&model).context("read standalone Parakeet encoder geometry")?
        }
        other => anyhow::bail!(
            "Parakeet preprocessing cannot read model_type {other:?}; supply a parakeet_encoder, parakeet_tdt, parakeet_rnnt or parakeet_ctc checkpoint"
        ),
    };
    let feature: FeatureExtractor = if directory
        .join("processor_config.json")
        .try_exists()
        .context("inspect Parakeet processor_config.json; check checkpoint access")?
    {
        let bytes = read_checkpoint_metadata(directory, "processor_config.json", 1024 * 1024)?;
        let processor: Processor = serde_json::from_slice(&bytes)
            .context("read original Parakeet processor_config.json feature_extractor")?;
        ensure!(
            processor.processor_class == "ParakeetProcessor",
            "expected ParakeetProcessor, got {:?}; restore the original processor_config.json",
            processor.processor_class
        );
        processor.feature_extractor
    } else {
        let bytes = read_checkpoint_metadata(directory, "preprocessor_config.json", 1024 * 1024)?;
        serde_json::from_slice(&bytes).context("read original Parakeet preprocessor_config.json")?
    };
    ensure!(
        feature.feature_extractor_type == "ParakeetFeatureExtractor"
            && feature
                .padding_side
                .as_deref()
                .is_none_or(|side| side == "right")
            && feature.padding_value == 0.,
        "Parakeet needs the original ParakeetFeatureExtractor with zero right padding; check processor or preprocessor config"
    );
    ensure!(
        feature.feature_size == encoder.num_mel_bins,
        "Parakeet feature_size {} disagrees with encoder num_mel_bins {}; use configs from the same checkpoint",
        feature.feature_size,
        encoder.num_mel_bins
    );
    ensure!(
        feature.sampling_rate > 0
            && feature.n_fft.get().is_multiple_of(2)
            && feature.win_length <= feature.n_fft
            && feature.hop_length <= feature.n_fft
            && feature.preemphasis.is_none_or(
                |coefficient| coefficient.is_finite() && (0. ..=1.).contains(&coefficient)
            ),
        "Parakeet needs a positive sample rate, even FFT with window and hop no larger than FFT, and preemphasis in [0, 1] or null; check processor or preprocessor config"
    );
    let mut transforms = vec![
        AudioTransform::new("decode"),
        AudioTransform {
            sample_rate: Some(feature.sampling_rate),
            ..AudioTransform::new("resample")
        },
        AudioTransform {
            mode: Some("right".into()),
            pad_value: Some(0.),
            ..AudioTransform::new("pad")
        },
    ];
    if let Some(coefficient) = feature.preemphasis {
        transforms.push(AudioTransform {
            coefficient: Some(coefficient),
            ..AudioTransform::new("preemphasis")
        });
    }
    transforms.extend([
        AudioTransform {
            sample_rate: Some(feature.sampling_rate),
            num_mel_bins: Some(feature.feature_size.get()),
            n_fft: Some(feature.n_fft.get()),
            win_length: Some(feature.win_length.get()),
            hop_length: Some(feature.hop_length.get()),
            window: Some("hann_symmetric".into()),
            center_padding: Some("zero".into()),
            frame_count: Some("complete_windows".into()),
            log_base: Some("natural".into()),
            mel_floor: Some(2f64.powi(-24)),
            mel_floor_mode: Some("add".into()),
            ..AudioTransform::new("log_mel")
        },
        AudioTransform {
            mode: Some("per_feature".into()),
            epsilon: Some(1e-5),
            variance_correction: Some(1),
            epsilon_placement: Some("after_sqrt".into()),
            frame_selection: Some("complete_hop_bins".into()),
            outputs: Some(vec!["mel_features".into()]),
            ..AudioTransform::new("normalize")
        },
        AudioTransform {
            outputs: Some(vec!["frame_validity".into()]),
            ..AudioTransform::new("emit_validity_mask")
        },
    ]);
    let bind = |name: &str, content: &str, dtype: &str| AudioOutputBinding {
        name: name.into(),
        source: name.into(),
        content: content.into(),
        dtype: dtype.into(),
        contract: None,
        pad_value: None,
        optional: None,
    };
    Ok(AudioPreprocessingProgram {
        transforms,
        outputs: vec![
            bind("mel_features", "audio_features", "float32"),
            bind("frame_validity", "validity_mask", "int64"),
        ],
    })
}

#[path = "support/assistant.rs"]
mod assistant;

#[test]
fn offline_assistant() -> anyhow::Result<()> {
    // Direct execution builds the same graphs on the caller stack as the
    // standalone binary. Match the SDK owner stack in debug builds.
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()?
                .block_on(assistant::exercise())
        })?
        .join()
        .unwrap()
}

#[tokio::test]
async fn projections_use_the_same_resident_and_expire_on_unload() -> anyhow::Result<()> {
    use nxrt_engine::application::{TensorPacket, TensorRegistry};
    use nxrt_session::Tensor;
    let root = tempfile::tempdir()?;
    std::fs::write(
        root.path().join("inference_metadata.yaml"),
        r#"
schema_version: v3
default: evaluate
components:
  transform: {graph: transform.onnx.textproto}
programs:
  evaluate:
    inputs:
      features: {dtype: float32, shape: [2]}
    outputs:
      scores: {dtype: float32, shape: [2]}
    body:
      - invoke: {component: transform, inputs: {X: features}, outputs: {Y: values}}
      - emit: {value: values, output: scores}
interfaces:
  view:
    program: evaluate
    inputs: {sample: features}
    outputs: {confidence: scores}
"#,
    )?;
    std::fs::write(
        root.path().join("transform.onnx.textproto"),
        r#"
ir_version: 11
opset_import { version: 29 }
graph {
  name: "transform"
  node { input: "X" output: "Y" op_type: "Relu" }
  input { name: "X" type { tensor_type { elem_type: 1 shape { dim { dim_value: 2 } } } } }
  output { name: "Y" type { tensor_type { elem_type: 1 shape { dim { dim_value: 2 } } } } }
}
"#,
    )?;
    let host = nxrt_serving::Runtime::builder()
        .memory_limit(600 << 20)
        .build()
        .await?;
    let model = host
        .inspect_package(root.path(), &TensorRegistry::default())?
        .resolve(None, ("nxrt.tensor", 1))?
        .finite()
        .await?;
    let input = Tensor::from_f32(&[2], &[-3., 2.])?;
    let projected = || {
        model.run_projection(
            "view".into(),
            vec![("sample".into(), TensorPacket::copy(&input).unwrap())],
            vec!["confidence".into()],
        )
    };
    let actual = projected().await?;
    assert_eq!(actual[0].tensor().to_vec_f32(), [0., 2.]);
    let direct = model
        .run(
            vec![("features".into(), TensorPacket::copy(&input)?)],
            vec!["scores".into()],
        )
        .await?;
    assert_eq!(
        direct[0].tensor().to_vec_f32(),
        actual[0].tensor().to_vec_f32()
    );
    model.unload().await?;
    assert!(projected().await.is_err());
    host.shutdown().await
}

#[tokio::test]
async fn generated_speech_packages_resolve_delivery_before_preparation() -> anyhow::Result<()> {
    use nxrt_engine::{
        AudioOutputFormat,
        application::{TensorRegistry, text},
    };
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/programs");
    let host = nxrt_serving::Runtime::builder()
        .memory_limit(600 << 20)
        .build()
        .await?;
    let select = |fixture: &str, entry: Option<&str>| {
        host.inspect_package(root.join(fixture), &TensorRegistry::default())?
            .resolve(entry, (text::ID, 1))
    };
    for (fixture, rate, channels) in [
        ("speech_wav", 24000, 2),
        ("speech_wav_mixed_audio", 16000, 1),
    ] {
        let selected = select(fixture, None)?;
        let key = selected.buffered_audio_interface(AudioOutputFormat::Wav)?;
        let float = selected.buffered_audio_interface(AudioOutputFormat::PcmF32Le)?;
        let resident = selected.finite().await?;
        let wav = resident
            .render_audio("brown fox".into(), "## the quick".into(), key, 172)
            .await?;
        assert_eq!((wav.sample_rate_hz, wav.channels), (rate, channels));
        assert_eq!(wav.bytes.len(), 172);
        assert_eq!(&wav.bytes[..4], b"RIFF");
        let raw = resident
            .render_audio("brown fox".into(), "## the quick".into(), float, 256)
            .await?;
        assert_eq!(
            (raw.sample_rate_hz, raw.channels, raw.bytes.len()),
            (24000, 2, 256)
        );
        resident.unload().await?;
    }
    let two = select("speech_wav_two_audio", None)?;
    let why = two
        .buffered_audio_interface(AudioOutputFormat::Wav)
        .unwrap_err()
        .to_string();
    assert!(why.contains("download") && why.contains("voice"), "{why}");
    let resident = two.finite().await?;
    let mono = resident
        .render_audio("hello".into(), String::new(), "voice".into(), 172)
        .await?;
    assert_eq!(mono.channels, 1);
    resident.unload().await?;
    assert!(select("speech_wav_two_adapters", None).is_err());
    let named = select("speech_wav_two_adapters", Some("alternate"))?;
    assert_eq!(
        named.buffered_audio_interface(AudioOutputFormat::Wav)?,
        "download"
    );
    let resident = named.finite().await?;
    resident.unload().await?;
    host.shutdown().await
}

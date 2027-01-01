use nxrt_engine::application::text::AudioRender;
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
            .render_audio(AudioRender::new(
                "brown fox".into(),
                "## the quick".into(),
                key,
                172,
            ))
            .await?;
        assert_eq!((wav.sample_rate_hz, wav.channels), (rate, channels));
        assert_eq!(wav.bytes.len(), 172);
        assert_eq!(&wav.bytes[..4], b"RIFF");
        let raw = resident
            .render_audio(AudioRender::new(
                "brown fox".into(),
                "## the quick".into(),
                float,
                256,
            ))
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
        .render_audio(AudioRender::new(
            "hello".into(),
            String::new(),
            "voice".into(),
            172,
        ))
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

#[tokio::test]
async fn parallel_text_owners_survive_peer_unload_and_stop_together() -> anyhow::Result<()> {
    use nxrt_engine::application::{TensorRegistry, text};
    let host = nxrt_serving::Runtime::builder()
        .memory_limit(600 << 20)
        .build()
        .await?;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/programs/speech_wav");
    let workers = host
        .inspect_package(root, &TensorRegistry::default())?
        .resolve(None, (text::ID, 1))?
        .text_workers(2.try_into()?)
        .await?;
    assert_eq!(workers.len(), 2);
    let render = |index: usize| {
        workers[index].render_audio(AudioRender::new(
            "brown fox".into(),
            "## the quick".into(),
            "download".into(),
            172,
        ))
    };
    let (a, b) = tokio::join!(render(0), render(1));
    let expected = a?.bytes;
    assert_eq!(expected, b?.bytes);
    let raw = |input: String, units| {
        workers[0].render_audio(AudioRender {
            prompt: text::Prompt::Assembled(input),
            interface: "download".to_owned(),
            max_output_units: Some(units),
            max_bytes: 172,
        })
    };
    for invalid in [0, 65] {
        let err = raw("the quick brown fox".into(), invalid)
            .await
            .expect_err("invalid unit budget");
        assert!(format!("{err:#}").contains("max_output_units"), "{err:#}");
    }
    assert!(raw("x".repeat(8193), 1).await.is_err());
    assert!(raw("the ".repeat(256), 1).await.is_err());
    for valid in [1, 64] {
        assert_eq!(
            raw("the quick brown fox".into(), valid).await?.bytes,
            expected
        );
    }
    // Preassembled text must bypass the markdown transform applied to instructions.
    assert_ne!(
        raw("## the quick brown fox".into(), 1).await?.bytes,
        expected
    );
    workers[0].unload().await?;
    assert!(render(0).await.is_err());
    assert_eq!(expected, render(1).await?.bytes);
    host.shutdown().await?;
    assert!(render(1).await.is_err());
    Ok(())
}

#[tokio::test]
async fn registry_retires_lazy_programs_and_rejects_stale_speech() -> anyhow::Result<()> {
    use nxrt_serving::{
        ModelSpec, RuntimeConfig,
        registry::{LoadedModel, ModelRegistry},
        speech,
    };
    use serde_json::{from_value, json};
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/programs/speech_wav");
    let spec = |id: &str| from_value::<ModelSpec>(json!({"id":id,"path":path,"eager":false}));
    let registry = ModelRegistry::from_sources(
        &[spec("voice")?, spec("peer")?],
        vec![],
        RuntimeConfig {
            max_loaded_models: Some(1),
            parallel: nxrt_serving::ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )?;
    async fn render(model: &LoadedModel) -> bool {
        let request = from_value(json!({"model":model.id(),"input":"hello world"})).unwrap();
        matches!(
            speech::synthesize(
                model,
                request,
                nxrt_engine::AudioOutputFormat::Wav,
                Default::default()
            )
            .await,
            Ok(speech::Speech::Buffered(_))
        )
    }
    assert!(registry.lookup_resident("voice")?.is_none());
    let old = registry.resolve_or_load_resident("voice").await?;
    assert!(render(&old).await);
    assert!(registry.load_resident("peer").await.is_err());
    registry.unload("voice")?;
    assert!(!render(&old).await);
    drop(old);
    let peer = registry.load_resident("peer").await?;
    assert!(render(&peer).await);
    drop(peer);
    let voice = registry.resolve_or_load_resident("voice").await?;
    assert!(registry.lookup_resident("peer")?.is_none());
    assert!(render(&voice).await);
    for model in registry.begin_shutdown()? {
        model.shutdown();
    }
    registry.finish_shutdown_loads().await?;
    registry.finish_shutdown_retired().await?;
    assert!(!render(&voice).await);
    Ok(())
}

#[tokio::test]
async fn committed_pcm_outlives_the_host_and_failed_windows_never_escape() -> anyhow::Result<()> {
    use nxrt_engine::{
        AudioOutputFormat,
        application::{TensorRegistry, text},
        pipeline::program::RevisionId,
    };
    let host = nxrt_serving::Runtime::builder()
        .memory_limit(600 << 20)
        .build()
        .await?;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/programs/speech_pcm_stream");
    let selected = host
        .inspect_package(root, &TensorRegistry::default())?
        .resolve(None, (text::ID, 1))?;
    let interface = selected
        .find_audio(
            AudioOutputFormat::PcmS16Le,
            nxrt_metadata::MediaDelivery::Streaming,
        )?
        .unwrap();
    let mut owners = selected.text_workers(1.try_into()?).await?;
    let owner = owners.pop().unwrap();
    let render = |transaction, bytes| {
        owner.render_pcm(
            AudioRender::new(
                "hello world".into(),
                String::new(),
                interface.clone(),
                bytes,
            ),
            RevisionId {
                lineage: 1,
                transaction,
            },
        )
    };
    assert!(render(1, 767).await.is_err());
    let (format, windows) = render(2, 768).await?;
    assert_eq!(format.sample_rate_hz(), 48000);
    assert_eq!(windows.len(), 3);
    host.shutdown().await?;
    assert!(render(3, 768).await.is_err());
    for window in &windows {
        assert_eq!(window.as_ref().len(), 256);
        assert_eq!(window.as_ref(), windows[0].as_ref());
    }
    Ok(())
}

#[tokio::test]
async fn decision_set_resident_rejects_wrong_revision_and_retries() -> anyhow::Result<()> {
    use nxrt_engine::application::{TensorPacket, TensorRegistry};
    use nxrt_session::Tensor;
    let root = tempfile::tempdir()?;
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/decision_sets");
    for name in ["model.onnx.textproto", "tokenizer.json"] {
        std::fs::copy(fixtures.join(name), root.path().join(name))?;
    }
    std::fs::write(
        root.path().join("inference_metadata.yaml"),
        include_str!("../../../specs/contracts/examples/decision.yaml"),
    )?;
    let host = nxrt_serving::Runtime::builder()
        .memory_limit(600 << 20)
        .build()
        .await?;
    let select = |version| {
        host.inspect_package(root.path(), &TensorRegistry::default())?
            .resolve(Some("decide"), ("pkg.nxrt.decision", version))
    };
    assert!(select(1).is_err());
    let model = select(4)?.finite().await?;
    let packet = |bytes: &[u8]| {
        TensorPacket::copy(&Tensor::from_raw(
            nxrt_model_io::DataType::Uint8,
            vec![bytes.len()],
            bytes,
        )?)
    };
    let run = |questions: TensorPacket| {
        model.run(
            vec![
                ("state".into(), packet(br#""hello""#).unwrap()),
                ("questions".into(), questions),
            ],
            vec![
                "option_counts".into(),
                "prompt_tokens".into(),
                "probabilities".into(),
            ],
        )
    };
    assert!(run(packet(b"[]")?).await.is_err());
    let questions = br#"[
        {"type":"choice","instructions":"world","criteria":{"a":"hello","b":"world"}},
        {"type":"score","instructions":"world","criteria":["hello","world","the"]},
        {"type":"noul","instructions":"world","criteria":{"false":"hello","true":"world"}}
    ]"#;
    let results = run(packet(questions)?).await?;
    assert_eq!(results[0].tensor().to_vec_i64(), [2, 3, 2]);
    assert_eq!(results[1].tensor().to_vec_i64(), [15]);
    let probabilities = results[2].tensor().to_vec_f32();
    assert_eq!(probabilities.len(), 7);
    for row in [
        &probabilities[..2],
        &probabilities[2..5],
        &probabilities[5..],
    ] {
        assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
    model.unload().await?;
    assert!(run(packet(questions)?).await.is_err());
    host.shutdown().await
}

#[tokio::test]
async fn complete_tool_reply_uses_exact_protocol_and_request_authority() -> anyhow::Result<()> {
    use nxrt_engine::{
        GenerationControl, ToolCallPolicy,
        application::{InspectedModel, TensorRegistry},
    };
    use nxrt_serving::host::ToolTurn;
    use std::fs;
    let root = tempfile::tempdir()?;
    let path = root.path();
    let doc = include_str!("../../../specs/contracts/examples/tools.yaml")
        .replace("generate.onnx", "generate.onnx.textproto");
    let metadata = path.join("inference_metadata.yaml");
    fs::write(&metadata, &doc)?;
    // The first prompt token selects a complete reply. A different prefix
    // produces plain text, so successful rendering is observable.
    fs::write(
        path.join("generate.onnx.textproto"),
        r#"
ir_version:11
opset_import {version:29}
graph {
 name:"tool"
 input {name:"input_ids" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"prompt"}}}}}
 initializer {name:"first" data_type:7 dims:1 int64_data:0}
 initializer {name:"table" data_type:7 dims:7 int64_data:0 int64_data:3 int64_data:4 int64_data:0 int64_data:0 int64_data:6 int64_data:0}
 node {op_type:"Gather" input:"input_ids" input:"first" output:"choice" attribute {name:"axis" type:INT i:1}}
 node {op_type:"Gather" input:"table" input:"choice" output:"tokens"}
 output {name:"tokens" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_value:1}}}}}
}"#,
    )?;
    let wire = r#"<tool_call>{"name":"read","arguments":{"city":"東京"}}</tool_call>"#;
    let tokenizer = serde_json::json!({"version":"1.0","pre_tokenizer":{"type":"WhitespaceSplit"},"model":{"type":"WordLevel","unk_token":"plain","vocab":{
        "plain":0,"<|tools|>":1,"bad":2,(wire):3,"<tool_call>{":4,"twice":5,(wire.repeat(2)):6
    }}});
    fs::write(path.join("tokenizer.json"), serde_json::to_vec(&tokenizer)?)?;
    let inspect = || InspectedModel::inspect(path, Default::default());
    let mut typed = inspect()?.prepare_tools()?;
    let schema = serde_json::json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]});
    let policy = |name: &str| {
        ToolCallPolicy::Auto.with_parameter_schemas([(name.into(), schema.clone())].into())
    };
    let reply = |model: &mut nxrt_engine::application::tools::ToolModel, prompt: &str, policy| {
        model.reply(prompt, policy, GenerationControl::new())
    };
    assert!(reply(&mut typed, "bad", policy("read")).is_err());
    assert!(reply(&mut typed, "<|tools|>", policy("write")).is_err());
    assert!(reply(&mut typed, "<|tools|>", ToolCallPolicy::Required).is_err());
    assert!(
        reply(
            &mut typed,
            "<|tools|>",
            ToolCallPolicy::Auto.with_parameter_schemas(
                [(
                    "read".into(),
                    serde_json::json!({"type":"object","required":["missing"]})
                )]
                .into()
            )
        )
        .is_err()
    );
    let cancelled = GenerationControl::new();
    cancelled.cancel();
    assert!(typed.reply("<|tools|>", policy("read"), cancelled).is_err());
    let rejected = GenerationControl::new().with_checkpoint(|boundary| {
        if matches!(
            boundary,
            nxrt_engine::GenerationBoundary::BeforeOutputPublication
        ) {
            anyhow::bail!("withhold completed tool calls")
        }
        Ok(())
    });
    assert!(
        typed
            .reply("<|tools|>", policy("read"), rejected)
            .unwrap_err()
            .to_string()
            .contains("withhold")
    );
    assert!(reply(&mut typed, "plain", policy("read"))?.calls.is_empty());
    let result = reply(&mut typed, "<|tools|>", policy("read"))?;
    assert_eq!(result.wire, wire);
    assert_eq!(result.calls[0].name, "read");
    assert_eq!(reply(&mut typed, "twice", policy("read"))?.calls.len(), 2);
    let mut dynamic = inspect()?.resolve(Some("chat"), None)?.prepare_finite()?;
    let bytes = |data: &[u8]| {
        nxrt_session::Tensor::from_raw(nxrt_model_io::DataType::Uint8, vec![data.len()], data)
    };
    let prompt = bytes(b"<|tools|>")?;
    let schemas = bytes(&serde_json::to_vec(&serde_json::json!({"read":schema}))?)?;
    let outputs = dynamic.run(
        &[("prompt", &prompt), ("schemas", &schemas)],
        &["calls", "wire"],
    )?;
    assert_eq!(outputs[1].try_as_host_bytes()?, wire.as_bytes());
    let calls: serde_json::Value = serde_json::from_slice(outputs[0].try_as_host_bytes()?)?;
    assert_eq!(calls[0]["arguments"], result.calls[0].arguments);
    let host = nxrt_serving::Runtime::builder()
        .memory_limit(600 << 20)
        .build()
        .await?;
    let resident = host
        .inspect_package(path, &TensorRegistry::default())?
        .resolve(None, ("pkg.nxrt.chat.tools", 1))?
        .finite()
        .await?;
    let turn = |choice: &str| {
        serde_json::from_value::<ToolTurn>(
            serde_json::json!({"messages":[{"role":"user","content":"where"}],"tools":[{"type":"function","function":{"name":"read","parameters":schema}}],"tool_choice":choice}),
        )
    };
    let mut repeated = turn("auto")?;
    repeated.messages = serde_json::from_value(serde_json::json!([
        {"role":"assistant","tool_calls":[{"id":"issued","type":"function","function":{"name":"read","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"issued","content":"ok"},
        {"role":"tool","tool_call_id":"issued","content":"again"}
    ]))?;
    assert!(resident.tool_reply(repeated).await.is_err());
    assert!(resident.tool_reply(turn("required")?).await.is_err());
    assert_eq!(
        resident.tool_reply(turn("auto")?).await?.calls,
        result.calls
    );
    resident.unload().await?;
    host.shutdown().await?;
    for (protocol, response) in [
        (
            "atem-xml@v1",
            r#"<atem:invoke name="read"><atem:parameter name="city">"東京"</atem:parameter></atem:invoke>"#,
        ),
        (
            "function-key-json@v1",
            r#"<|tools_prefix|>[{"read":{"city":"東京"}}]<|tools_suffix|>"#,
        ),
        (
            "channel-xml@v1",
            r#"<|im_start|>assistant<|channel_start|>analysis<|content|>why<|channel_end|><|channel_start|>tools<|content|><toolcalls><call id="a"><name>read</name><arguments>{"city":"東京"}</arguments></call></toolcalls><|channel_end|><|im_end|>"#,
        ),
    ] {
        fs::write(&metadata, doc.replace("tagged-json@v1", protocol))?;
        let mut variant = tokenizer.clone();
        let vocab = variant["model"]["vocab"].as_object_mut().unwrap();
        vocab.remove(wire);
        vocab.insert(response.into(), 3.into());
        fs::write(path.join("tokenizer.json"), serde_json::to_vec(&variant)?)?;
        let mut selected = inspect()?.prepare_tools()?;
        let parsed = reply(&mut selected, "<|tools|>", policy("read"))?;
        assert_eq!(parsed.calls.len(), 1, "{protocol}");
        assert_eq!(
            parsed.calls[0].arguments, result.calls[0].arguments,
            "{protocol}"
        );
    }
    fs::write(path.join("tokenizer.json"), serde_json::to_vec(&tokenizer)?)?;
    fs::write(&metadata, doc.replace("tagged-json@v1", "unknown@v9"))?;
    assert!(inspect()?.prepare_tools().is_err());
    inspect()?.prepare_tensors(Some("generate"))?;
    fs::write(&metadata, doc)?;
    use nxrt_model_io::{ModelFormat, WeightExport, program};
    let dest = tempfile::tempdir()?;
    let archive = dest.path().join("chat.nxrtpackage");
    {
        let product = program::open(path, "generator", Default::default(), &Default::default())?;
        program::write(
            &product,
            &archive,
            ModelFormat::Binary,
            WeightExport::External,
        )?;
    }
    root.close()?;
    let mut reopened = InspectedModel::inspect(&archive, Default::default())?.prepare_tools()?;
    assert_eq!(
        reply(&mut reopened, "<|tools|>", policy("read"))?.calls,
        result.calls
    );
    Ok(())
}

#[tokio::test]
async fn constrained_logits_choose_the_requested_function_before_top_k() -> anyhow::Result<()> {
    for special in [false, true] {
        exercise_tool_logits(special).await?;
    }
    Ok(())
}
async fn exercise_tool_logits(special: bool) -> anyhow::Result<()> {
    use nxrt_engine::{
        GenerationControl, ToolCallPolicy,
        application::{InspectedModel, TensorRegistry},
    };
    use nxrt_serving::host::ToolTurn;
    use std::fs;
    let root = tempfile::tempdir()?;
    let path = root.path();
    fs::write(
        path.join("inference_metadata.yaml"),
        r#"
schema_version: v3
default: step
components:
  decoder: {graph: decoder.onnx.textproto}
programs:
  step:
    inputs:
      ids: {dtype: int64, shape: [1, n]}
    outputs:
      logits: {dtype: float32, shape: [1, n, 5]}
    body:
      - invoke: {component: decoder, inputs: {x: ids}, outputs: {y: row}}
      - emit: {output: logits, value: row}
interfaces:
  generate:
    program: step
    contract: pkg.nxrt.text.generate@1
    parameters:
      tokenizer: text.json
      add_special: false
      parse_special: false
      ids: ids
      logits: logits
      feedback: matching_zero
      vocab_size: 5
      max_rows: 8
      stop_ids: [3]
      sampling: {select: categorical, seed: 42, stages: [{top_k: 1}]}
      chat:
        template: prompt.jinja
        tool_protocol: {identity: tagged-json, version: v1}
        add_special: false
        parse_special: false
"#,
    )?;
    fs::write(
        path.join("decoder.onnx.textproto"),
        r#"
ir_version:11
opset_import {version:29}
graph {
 name:"tool_logits"
 input {name:"x" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"n"}}}}}
 initializer {name:"table" data_type:1 dims:5 dims:5
 float_data:0 float_data:7 float_data:2 float_data:1 float_data:0
 float_data:0 float_data:0 float_data:0 float_data:0 float_data:8
 float_data:0 float_data:0 float_data:0 float_data:0 float_data:8
 float_data:0 float_data:0 float_data:0 float_data:8 float_data:0
 float_data:0 float_data:0 float_data:0 float_data:8 float_data:0}
 node {op_type:"Gather" input:"table" input:"x" output:"y"}
 output {name:"y" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_param:"n"} dim {dim_value:5}}}}}
}"#,
    )?;
    fs::write(
        path.join("prompt.jinja"),
        "{% if tools|length == 2 %}start{% endif %}",
    )?;
    let prefix = |name: &str| format!("<tool_call>\n{{\"name\":\"{name}\",\"arguments\":");
    let suffix = "{}}\n</tool_call>";
    let tokenizer = serde_json::json!({
        "version":"1.0",
        "added_tokens":[{"id":3,"content":"end","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":special}],
        "model":{"type":"WordLevel","unk_token":"start","vocab":{
            "start":0,(prefix("write")):1,(prefix("read")):2,"end":3,(suffix):4
        }}
    });
    fs::write(path.join("text.json"), serde_json::to_vec(&tokenizer)?)?;
    let archive = tempfile::tempdir()?;
    let moved = archive.path().join("decoder.nxrtpackage");
    {
        use nxrt_model_io::{ModelFormat, WeightExport, program};
        let product = program::open(path, "decoder", Default::default(), &Default::default())?;
        program::write(
            &product,
            &moved,
            ModelFormat::Binary,
            WeightExport::External,
        )?;
    }
    root.close()?;
    let mut model = InspectedModel::inspect(&moved, Default::default())?.prepare_tensors(None)?;
    let budget = model.generation_budget()?;
    let mut generator = model.generator("generate")?;
    let schemas = || {
        ["read", "write"]
            .into_iter()
            .map(|name| (name.to_owned(), serde_json::json!({"type":"object"})))
            .collect()
    };
    let named = |name: &str| {
        ToolCallPolicy::Specific {
            function: name.into(),
        }
        .with_parameter_schemas(schemas())
    };
    let mut run = |policy, limit, control| {
        generator.generate_tools(&[0], limit, Default::default(), policy, budget, control)
    };
    assert!(run(named("unknown"), 2, GenerationControl::new()).is_err());
    assert!(run(named("read"), 0, GenerationControl::new()).is_err());
    assert!(run(named("read"), 1, GenerationControl::new()).is_err());
    let cancelled = GenerationControl::new();
    cancelled.cancel();
    assert!(run(named("read"), 2, cancelled).is_err());
    let (auto, reply) = run(
        ToolCallPolicy::Auto.with_parameter_schemas(schemas()),
        3,
        GenerationControl::new(),
    )?;
    assert_eq!(auto.selected, [1, 4, 3]);
    assert_eq!(reply.calls[0].name, "write");
    let (forced, reply) = run(named("read"), 3, GenerationControl::new())?;
    assert_eq!(forced.selected, [2, 4, 3]);
    assert_eq!(forced.consumed, 3);
    assert_eq!(reply.wire, format!("{} {suffix}", prefix("read")));
    assert_eq!(reply.calls[0].name, "read");
    let host = nxrt_serving::Runtime::builder()
        .memory_limit(600 << 20)
        .build()
        .await?;
    let resident = host
        .inspect_package(&moved, &TensorRegistry::default())?
        .resolve(None, ("nxrt.tensor", 1))?
        .finite()
        .await?;
    let turn: ToolTurn = serde_json::from_value(serde_json::json!({
        "messages":[{"role":"user","content":"choose"}],
        "tools":(["write","read"].map(|name|serde_json::json!({"type":"function","function":{"name":name,"parameters":{"type":"object"}}}))),
        "tool_choice":{"type":"function","function":{"name":"read"}}
    }))?;
    let limits = nxrt_model_io::TemplateLimits {
        max_output_bytes: 128.try_into()?,
        max_operations: 4096.try_into()?,
    };
    let (selected, resident_reply) = resident
        .generate_tools("generate".into(), turn, 3, Default::default(), limits)
        .await?;
    assert_eq!(selected, forced);
    assert_eq!(resident_reply.calls, reply.calls);
    resident.unload().await?;
    host.shutdown().await
}

//! Multi-token prefill, policy selection and feedback on the public generation API.
use super::*;
use nxrt_engine::{Engine, EngineConfig, EngineDecodeBackend, GenerateOptions};

const ROWS: [f32; 6] = [0., -4., 8., 0., -8., 0.];

fn adapter(width: Option<i64>) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 256,
    });
    if let Some(n) = width {
        let ids = g.input(
            "id",
            DataType::Int64,
            vec![1.into(), usize::try_from(n)?.into()],
        )?;
        let table = g.ops().constant(&nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![6, 2],
            ROWS.into_iter()
                .flat_map(|x| [x, 0.])
                .flat_map(f32::to_le_bytes)
                .collect(),
        ))?;
        let row = g
            .ops()
            .onnx("Gather", &[(&table).into(), (&ids).into()], &[])?;
        let row = g.ops().reshape_to(&row, &[1, 1, n, 2])?;
        g.output("row", &row)?;
    } else {
        let x = g.input(
            "features",
            DataType::Float32,
            vec![1.into(), 1.into(), 1.into(), 2.into()],
        )?;
        let weights = g.ops().constant(&nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![2, 6],
            [0f32, 0., 0., 0., 1., -1., 0., 0., 0., 0., 0., 0.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ))?;
        let row = g.ops().reshape_to(&x, &[1, 2])?;
        let scores = g.ops().gemm(&row, &weights)?;
        g.output("out", &scores)?;
    }
    Ok(g.finish()?)
}

// The zero query returns the mean over every stored row. The first
// three embeddings have positive sum, the selected reply makes it negative.
fn append(width: i64) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 5,
        max_inline_bytes: 64,
    });
    let a = g.kv_state_input("a")?;
    let x = g.input(
        "x",
        DataType::Float32,
        vec![1.into(), 1.into(), usize::try_from(width)?.into(), 2.into()],
    )?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 1.into(), 1.into(), 2.into()],
    )?;
    let next = a.append(&mut g.ops(), &x, &x)?;
    let y = next.attention(&mut g.ops(), &q, None)?;
    g.kv_state_output("a_out", &next)?;
    g.output("z", &y)?;
    Ok(g.finish()?)
}

fn fixture(root: &Path) -> anyhow::Result<serde_json::Value> {
    fs::create_dir_all(root)?;
    for (name, graph) in [
        ("prompt", adapter(Some(3))?),
        ("embed", adapter(Some(1))?),
        ("prefill", append(3)?),
        ("decode", append(1)?),
        ("head", adapter(None)?),
    ] {
        fs::write(
            root.join(format!("{name}.onnx")),
            nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?,
        )?;
    }
    fs::write(root.join("tokenizer.json"), json!({
        "version":"1.0","pre_tokenizer":{"type":"WhitespaceSplit"},
        "model":{"type":"WordLevel","vocab":{"[UNK]":0,"user":1,"hello":2,"assistant":3,"reply":4,"[EOS]":5},"unk_token":"[UNK]"}
    }).to_string())?;
    fs::write(
        root.join("chat.jinja"),
        "{% for message in messages %}{{ message.role }} {{ message.content }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}",
    )?;
    let workflow: serde_json::Value = serde_yaml::from_str(
        r#"
inputs:
  prompt:
    contract: {dtype: int64, shape: [1,3]}
    role: {kind: runtime, version: '1.0', role: prompt_tokens}
    source: {kind: request}
  limit:
    contract: {dtype: int64, shape: [1]}
    role: {kind: runtime, version: '1.0', role: max_iterations}
    source: {kind: request}
  query:
    contract: {dtype: float32, shape: [1,1,1,2]}
    role: {kind: opaque}
    source: {kind: literal}
    required: false
    default: [0.0, 0.0]
  initial:
    contract: {dtype: bool, shape: [1]}
    role: {kind: opaque}
    source: {kind: literal}
    required: false
    default: true
outputs:
  tokens: {contract: {dtype: int64, shape: [1,tokens]}, role: tokens, stage: pre_adapter, family: {kind: materialized}}
components:
  encode: {implementation: {kind: onnx, artifact: prompt.onnx}}
  prefill: {implementation: {kind: onnx, artifact: prefill.onnx}}
  embed: {implementation: {kind: onnx, artifact: embed.onnx}}
  decode: {implementation: {kind: onnx, artifact: decode.onnx}}
  project: {implementation: {kind: onnx, artifact: head.onnx}}
  select:
    implementation: {kind: binding}
    contract: {id: onnx-genai.token-policy, version: '1.0'}
    ports:
      inputs: {logits: {dtype: float32, shape: [1,6]}}
      outputs: {token: {dtype: int64, shape: [1,1]}, active: {dtype: bool, shape: [1]}}
state:
  active: {contract: {dtype: bool, shape: [1]}, class: semantic, scope: invocation, initializer: initial, recurrence: {kind: invariant}, management: workflow}
  features: {contract: {dtype: float32, shape: [1,1,1,2]}, class: semantic, scope: invocation, initializer: first, recurrence: {kind: invariant}, management: workflow}
slot_groups:
  history:
    recovery: {branch_access: allowed}
    binding:
      slots:
        left:
          value_type: {domain: pkg.nxrt.state, name: KVCache}
          initializer: empty
          bindings:
            prefill: {input: a, successor: a_out}
            decode: {input: a, successor: a_out}
steps:
  - {kind: invoke, component: encode, inputs: {id: prompt}, outputs: {row: rows}}
  - {kind: invoke, component: prefill, inputs: {q: query, x: rows}, outputs: {z: first}}
  - kind: loop
    setup: []
    steps:
      - {kind: invoke, component: project, inputs: {features: features}, outputs: {out: logits}}
      - {kind: invoke, component: select, inputs: {logits: logits}, outputs: {token: selected, active: next.active}}
      - {kind: invoke, component: embed, inputs: {id: selected}, outputs: {row: xrow}}
      - {kind: invoke, component: decode, inputs: {q: query, x: xrow}, outputs: {z: next.features}}
      - {kind: emit, value: selected, output: tokens, mode: append}
    continue_when: active
    max_iterations: limit
    termination: predicate
    carried: [{cell: active, next: next.active}, {cell: features, next: next.features}]
"#,
    )?;
    let doc = json!({"schema_version":"v1","package":{"prompt_template":"chat.jinja","tokenizer":{"vocab_size":6,"artifacts":[{"location":"tokenizer.json"}],"special_tokens":{"eos_token_id":[5]}}},"pipeline":{"workflow":workflow}});
    save(root, &doc)?;
    Ok(doc)
}

fn open(root: &Path) -> anyhow::Result<Engine> {
    let config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        ..Default::default()
    };
    Engine::from_workflow_package(root, None, &config, 32.try_into()?, None)
}

fn input(id: &str) -> PipelineGenerateRequest {
    PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![1, 2, 3]),
        options: GenerateOptions {
            temperature: 0.,
            max_new_tokens: 3,
            ..Default::default()
        },
    })
    .with_session_id(id)
}

#[test]
fn ordinary_generation_with_opaque_history() -> anyhow::Result<()> {
    for zip in [false, true] {
        let source = tempfile::tempdir()?;
        let clean = tempfile::tempdir()?;
        let original = source.path().join("original");
        fixture(&original)?;
        let root = clean.path().join("program.nxpkg");
        if zip {
            pack(&original, &root)?;
        } else {
            fs::rename(&original, &root)?;
        }
        source.close()?;
        let mut engine = open(&root)?;
        let rendered = engine.models()?.prompt_template.as_ref().unwrap().render(
            &[nxrt_model_io::ChatMessage::user("hello")],
            None,
            true,
        )?;
        assert_eq!(rendered, "user hello assistant");
        let mut from_text = input("a");
        from_text.request.prompt = GeneratePrompt::Text(rendered);
        let mut stream = String::new();
        let result = engine.generate_with_pipeline_callbacks(
            from_text,
            None,
            Some(&mut |event| {
                stream.push_str(&event.text);
                Ok(())
            }),
        )?;
        assert_eq!(result.token_ids.as_slice(), [4, 5]);
        assert_eq!(stream, result.text.as_str());
        assert_eq!(result.finish_reason, nxrt_engine::FinishReason::EosToken);
        let history = engine.export_workflow_kv("a", "left")?[0].to_vec_f32();
        assert_eq!(history, [-4., 0., 8., 0., 0., 0., -8., 0., 0., 0.]);
        let mut biased = input("b");
        biased
            .request
            .options
            .logit_bias
            .insert(5, nxrt_engine::logits::LogitBias::Add(20.));
        let other = engine.generate_with_pipeline_request(biased)?;
        assert_eq!(other.token_ids.as_slice(), [5]);
        assert_eq!(
            engine.export_workflow_kv("b", "left")?[0].to_vec_f32(),
            [-4., 0., 8., 0., 0., 0., 0., 0.]
        );
        assert_eq!(
            engine.export_workflow_kv("a", "left")?[0].to_vec_f32(),
            history
        );
        let direct = engine.generate(input("unused").request)?;
        assert_eq!(direct.token_ids.as_slice(), result.token_ids.as_slice());
        assert_eq!(direct.finish_reason, result.finish_reason);
        assert_eq!(direct.text.as_str(), stream);
    }
    Ok(())
}

#[test]
fn aborted_turn_preserves_history_and_retry() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    fixture(root.path())?;
    let mut engine = open(root.path())?;
    let cancel = || {
        GenerationControl::new().with_checkpoint(|at| {
            if at == GenerationBoundary::BeforeSemanticCommit {
                anyhow::bail!("cancel at commit");
            }
            Ok(())
        })
    };
    let mut delivered = 0;
    for has_history in [false, true] {
        let error = engine
            .generate_with_pipeline_callbacks(
                input("a").with_generation_control(cancel()),
                None,
                Some(&mut |_| {
                    delivered += 1;
                    Ok(())
                }),
            )
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("cancel at commit"),
            "{error:#}"
        );
        assert_eq!(delivered, 0);
        let head = engine.export_workflow_kv("a", "left");
        if has_history {
            assert_eq!(
                head?[0].to_vec_f32(),
                [-4., 0., 8., 0., 0., 0., -8., 0., 0., 0.]
            );
        } else {
            assert!(head.is_err());
        }
        let mut retry = input("a");
        if has_history {
            retry.request.prompt = GeneratePrompt::TokenIds(vec![1, 1, 3]);
        }
        engine.generate_with_pipeline_request(retry)?;
    }
    assert_eq!(
        engine.export_workflow_kv("a", "left")?[0].to_vec_f32(),
        [
            -4., 0., 8., 0., 0., 0., -8., 0., 0., 0., -4., 0., -4., 0., 0., 0., 0., 0.
        ]
    );
    assert!(engine.checkpoint_workflow_session("a").is_err());
    engine.forget_workflow_session("a")?;
    assert!(engine.export_workflow_kv("a", "left").is_err());
    let error = engine
        .generate_with_pipeline_callbacks(
            input("a"),
            None,
            Some(&mut |_| anyhow::bail!("closed stream")),
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("closed stream"), "{error:#}");
    // This workflow delivers the buffered output after semantic commit.
    assert_eq!(
        engine.export_workflow_kv("a", "left")?[0].to_vec_f32(),
        [-4., 0., 8., 0., 0., 0., -8., 0., 0., 0.]
    );
    Ok(())
}

#[test]
fn invalid_assets_bindings_and_old_profile_fail_closed() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let original = fixture(root.path())?;
    let mismatch = ManagedWorkflow::open_package(root.path(), None, options(Default::default())?)
        .err()
        .unwrap();
    assert!(
        format!("{mismatch:#}").contains("Engine::from_workflow_package"),
        "{mismatch:#}"
    );
    let rejected = |doc: &serde_json::Value, field: &str| -> anyhow::Result<()> {
        save(root.path(), doc)?;
        let error = open(root.path()).err().expect("invalid package admitted");
        assert!(format!("{error:#}").contains(field), "{error:#}");
        Ok(())
    };
    let mut doc = original.clone();
    doc["profiles"] = json!({"obsolete":{"kind":"chat","version":"1","requirement":"required","generation_affecting":true,"outputs":{"logits":"tokens"}}});
    rejected(&doc, "chat")?;
    let mut doc = original.clone();
    doc["pipeline"]["workflow"]["components"]["select"]["contract"]["id"] =
        json!("unsupported.policy");
    rejected(&doc, "select")?;
    let mut doc = original.clone();
    doc["package"]["prompt_template"] = json!("../outside");
    rejected(&doc, "prompt_template")?;
    fs::write(root.path().join("chat.jinja"), "{% if %}")?;
    rejected(&original, "prompt_template")?;
    fs::remove_file(root.path().join("chat.jinja"))?;
    rejected(&original, "chat.jinja")?;
    Ok(())
}

#[test]
fn invalid_final_output_cannot_publish_slots() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let mut doc = fixture(root.path())?;
    let workflow = &mut doc["pipeline"]["workflow"];
    workflow["outputs"]["extra"] = json!({"contract":{"dtype":"int64","shape":[1,1,1,2]},"role":"tensor","stage":"pre_adapter"});
    workflow["steps"]
        .as_array_mut()
        .unwrap()
        .push(json!({"kind":"emit","value":"first","output":"extra","mode":"replace"}));
    save(root.path(), &doc)?;
    let mut engine = open(root.path())?;
    let error = engine
        .generate_with_pipeline_request(input("a"))
        .unwrap_err();
    assert!(format!("{error:#}").contains("expected int64"), "{error:#}");
    assert!(engine.export_workflow_kv("a", "left").is_err());
    Ok(())
}

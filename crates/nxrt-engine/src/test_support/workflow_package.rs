//! Shared source fixture for public Engine and loopback serving tests.
use nxrt_ir::{DataType, Graph};
use nxrt_mobius::builder::{GraphBuilder, Limits};
use serde_json::json;
use std::{fs, path::Path};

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

pub fn fixture(root: &Path) -> anyhow::Result<serde_json::Value> {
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
        "added_tokens":[{"id":5,"content":"[EOS]","special":true,"normalized":false,"single_word":false,"lstrip":false,"rstrip":false}],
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
    let doc = json!({"schema_version":"v1","model":{"max_sequence_length":32},"package":{"prompt_template":"chat.jinja","tokenizer":{"vocab_size":6,"artifacts":[{"location":"tokenizer.json"}],"special_tokens":{"eos_token_id":[5]}}},"pipeline":{"workflow":workflow}});
    save(root, &doc)?;
    Ok(doc)
}

pub fn pack(root: &Path, path: &Path) -> anyhow::Result<()> {
    let mut writer = onnx_model_package::archive::PackageWriter::new(fs::File::create_new(path)?);
    let mut paths = fs::read_dir(root)?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<Vec<_>, _>>()?;
    paths.sort();
    for path in paths {
        let file = fs::File::open(&path)?;
        writer = writer.add_file(
            path.file_name().unwrap().to_str().unwrap(),
            file.metadata()?.len(),
            file,
        )?;
    }
    writer.finish()?;
    Ok(())
}

pub fn save(root: &Path, doc: &serde_json::Value) -> anyhow::Result<()> {
    fs::write(
        root.join("inference_metadata.json"),
        serde_json::to_vec(doc)?,
    )?;
    Ok(())
}

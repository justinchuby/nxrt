use super::{Admission, SourceTensor};
use half::bf16;
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_step3p7_projector_checkpoint};
use serde_json::json;
use std::{collections::BTreeMap, fs, sync::Arc};

const S1: &str = "vision_model.vit_downsampler1";
const S2: &str = "vision_model.vit_downsampler2";
const PROJECTOR: &str = "vit_large_projector.weight";
const GRID: usize = 5;

fn narrow(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn encode(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
        .collect()
}

fn downsample(input: &[f32], grid: usize, weight: &SourceTensor, bias: &SourceTensor) -> Vec<f32> {
    let [out, channels, _, _] = *weight.shape.as_slice() else {
        unreachable!()
    };
    let mut dst = Vec::new();
    for y in (0..grid).step_by(2) {
        for x in (0..grid).step_by(2) {
            for oc in 0..out {
                let mut value = bias.values[oc];
                for ic in 0..channels {
                    for dy in 0..3 {
                        for dx in 0..3 {
                            if let (Some(iy), Some(ix)) =
                                ((y + dy).checked_sub(1), (x + dx).checked_sub(1))
                                && iy < grid
                                && ix < grid
                            {
                                value += weight.values[((oc * channels + ic) * 3 + dy) * 3 + dx]
                                    * input[(iy * grid + ix) * channels + ic];
                            }
                        }
                    }
                }
                dst.push(narrow(value));
            }
        }
    }
    dst
}

#[test]
fn step3p7_bfloat16_projector_preserves_padding_raster_and_original_shards() {
    let root = tempfile::tempdir().unwrap();
    let mut config = json!({
        "model_type": "step3p7",
        "architectures": ["Step3p7ForConditionalGeneration"],
        "vision_config": {"model_type": "perception_encoder", "image_size": 10, "patch_size": 2, "width": 2},
        "text_config": {"hidden_size": 3}, "understand_projector_stride": 2,
        "projector_bias": false,
        "auto_map": {
            "AutoConfig": "configuration_step3p7.Step3p7Config",
            "AutoProcessor": "processing_step3.Step3VLProcessor",
            "AutoModelForCausalLM": "modeling_step3p7.Step3p7ForConditionalGeneration",
        },
    });
    let hidden = 2;
    let fixture: BTreeMap<_, _> = [
        (format!("{S1}.weight"), vec![4, hidden, 3, 3]),
        (format!("{S1}.bias"), vec![4]),
        (format!("{S2}.weight"), vec![8, 4, 3, 3]),
        (format!("{S2}.bias"), vec![8]),
        (PROJECTOR.into(), vec![3, 8]),
        ("vision_model.conv1.weight".into(), vec![1]),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (name, shape))| {
        let values = (0..shape.iter().product())
            .map(|j| narrow(((i * 7 + j * 11 + j / 7) as f32 * 0.42).sin() * 0.25))
            .collect();
        (name, SourceTensor { shape, values })
    })
    .collect();
    let mut weight_map = serde_json::Map::new();
    for (member, readout) in [
        ("model-vit-00001.safetensors", true),
        ("model-vit-00002.safetensors", false),
    ] {
        let mut header = serde_json::Map::new();
        let mut body = Vec::new();
        for (key, tensor) in &fixture {
            if readout != (key == PROJECTOR || key == "vision_model.conv1.weight") {
                continue;
            }
            let start = body.len();
            body.extend(encode(&tensor.values));
            header.insert(
                key.clone(),
                json!({"dtype":"BF16","shape":tensor.shape,"data_offsets":[start,body.len()]}),
            );
            weight_map.insert(key.clone(), json!(member));
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        fs::write(
            root.path().join(member),
            [(header.len() as u64).to_le_bytes().to_vec(), header, body].concat(),
        )
        .unwrap();
    }
    weight_map.insert(
        "model.language_model.weight".into(),
        json!("not-needed.safetensors"),
    );
    fs::write(
        root.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"weight_map":weight_map})).unwrap(),
    )
    .unwrap();
    let cfg_path = root.path().join("config.json");
    fs::write(&cfg_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let import = || {
        import_step3p7_projector_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
    };
    let output = import().unwrap();
    assert_eq!(output.input_grid, GRID);
    assert_eq!(output.dtype, DataType::BFloat16);
    assert_eq!(output.graph.opset_import(""), Some(29));
    assert!(
        output
            .graph
            .nodes()
            .iter()
            .all(|(_, n)| n.is_default_domain())
    );
    assert!(
        output
            .weights
            .named_initializer("vision_model.conv1.weight")
            .is_none()
    );
    for (key, tensor) in fixture
        .iter()
        .filter(|(key, _)| key.as_str() != "vision_model.conv1.weight")
    {
        let bound = output.weights.named_initializer(key).unwrap();
        let (_, _, len) = output
            .weights
            .external_mmap_provenance(bound.weight())
            .unwrap();
        assert_eq!(len, tensor.values.len() * 2);
        assert_eq!(bound.weight().dtype(), DataType::BFloat16);
        assert_eq!(
            output.weights.bytes(bound.weight()).unwrap(),
            encode(&tensor.values)
        );
    }

    let x: Vec<_> = (0..2 * GRID * GRID * hidden)
        .map(|i| narrow(((i * 13 + i / GRID) as f32 * 0.31).cos()))
        .collect();
    let expected = x.chunks_exact(GRID * GRID * hidden).flat_map(|tile| {
        let stage1 = downsample(
            tile,
            GRID,
            &fixture[&format!("{S1}.weight")],
            &fixture[&format!("{S1}.bias")],
        );
        let stage2 = downsample(
            &stage1,
            GRID.div_ceil(2),
            &fixture[&format!("{S2}.weight")],
            &fixture[&format!("{S2}.bias")],
        );
        let mut values = Vec::new();
        for row in stage2.chunks_exact(8) {
            for weight in fixture[PROJECTOR].values.chunks_exact(8) {
                values.push(narrow(row.iter().zip(weight).map(|(a, b)| a * b).sum()));
            }
        }
        values
    });
    let mut session = InferenceSession::builder()
        .model_graph(output.graph, output.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let input = Tensor::from_raw(
        DataType::BFloat16,
        vec![2, GRID * GRID, hidden],
        &encode(&x),
    )
    .unwrap();
    let result = session.run(&[("image_features", &input)]).unwrap();
    assert_eq!(result[0].shape, [2, 4, 3]);
    assert_eq!(result[0].dtype, DataType::BFloat16);
    for (i, (bytes, want)) in result[0]
        .as_bytes()
        .chunks_exact(2)
        .zip(expected)
        .enumerate()
    {
        let got = bf16::from_le_bytes(bytes.try_into().unwrap()).to_f32();
        assert!(
            (got - want).abs() < 0.003,
            "row element {i}: {got} vs {want}"
        );
    }
    config["projector_bias"] = json!(true);
    fs::write(&cfg_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let err = import().err().expect("reject missing affine bias");
    assert!(format!("{err:#}").contains("projector_bias=true"));
}

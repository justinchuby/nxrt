use super::{Admission, SourceTensor, Weights, linear, norm, write_mapped_checkpoint};
use half::bf16;
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_step3p7_projected_vision_checkpoint, import_step3p7_projector_checkpoint,
    import_step3p7_stem_checkpoint, import_step3p7_vision_checkpoint,
};
use serde_json::json;
use std::{collections::BTreeMap, fs, sync::Arc};

const S1: &str = "vision_model.vit_downsampler1";
const S2: &str = "vision_model.vit_downsampler2";
const PROJECTOR: &str = "vit_large_projector.weight";
const GRID: usize = 5;
const PATCH_W: &str = "vision_model.conv1.weight";
const POS: &str = "vision_model.positional_embedding";
const NORM_W: &str = "vision_model.ln_pre.weight";
const NORM_B: &str = "vision_model.ln_pre.bias";
const STEM_KEYS: [&str; 4] = [PATCH_W, POS, NORM_W, NORM_B];

#[test]
fn step3p7_axial_vision_matches_column_first_interleaved_sdpa() {
    let root = tempfile::tempdir().unwrap();
    let block = "transformer.resblocks.0";
    let mut weights = Weights::new();
    let mut add = |key: String, shape: &[usize], values: Vec<f32>| {
        weights.insert(
            key,
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    };
    let identity = vec![
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ];
    let patch = vec![1., 0., 0., 0., 1., 0., 0., 0., 1., 0.5, -1., 0.25];
    let positions: Vec<_> = (0..16).map(|i| (i as f32 - 7.) / 32.).collect();
    add("conv1.weight".into(), &[4, 3, 1, 1], patch.clone());
    add("positional_embedding".into(), &[4, 4], positions.clone());
    for prefix in [
        "ln_pre".into(),
        format!("{block}.ln_1"),
        format!("{block}.ln_2"),
    ] {
        add(format!("{prefix}.weight"), &[4], vec![1., 0.75, 1.25, 1.]);
        add(format!("{prefix}.bias"), &[4], vec![0.125, 0., -0.125, 0.]);
    }
    let qkv: Vec<_> = identity
        .iter()
        .cycle()
        .take(48)
        .copied()
        .enumerate()
        .map(|(i, x)| x * (i / 16 + 1) as f32 / 2.)
        .collect();
    add(format!("{block}.attn.in_proj_weight"), &[12, 4], qkv);
    add(format!("{block}.attn.in_proj_bias"), &[12], vec![0.; 12]);
    add(
        format!("{block}.attn.out_proj.weight"),
        &[4, 4],
        identity.clone(),
    );
    add(format!("{block}.attn.out_proj.bias"), &[4], vec![0.; 4]);
    add(
        format!("{block}.mlp.c_fc.weight"),
        &[4, 4],
        identity.clone(),
    );
    add(format!("{block}.mlp.c_fc.bias"), &[4], vec![0.125; 4]);
    add(format!("{block}.mlp.c_proj.weight"), &[4, 4], identity);
    add(format!("{block}.mlp.c_proj.bias"), &[4], vec![0.; 4]);
    for scale in ["ls_1.gamma", "ls_2.gamma"] {
        add(format!("{block}.{scale}"), &[4], vec![0.25, 0.5, 0.75, 1.]);
    }
    for (key, shape) in [
        ("vit_downsampler1.weight", vec![8, 4, 3, 3]),
        ("vit_downsampler1.bias", vec![8]),
        ("vit_downsampler2.weight", vec![16, 8, 3, 3]),
        ("vit_downsampler2.bias", vec![16]),
    ] {
        let values = (0..shape.iter().product())
            .map(|i| ((i * 7 + i / 5) % 17) as f32 / 32. - 0.25)
            .collect();
        add(key.into(), &shape, values);
    }
    let mut config = json!({
        "model_type": "step3p7", "dtype": "float32", "text_config": {"hidden_size": 3},
        "vision_config": {"model_type": "perception_encoder", "image_size": 2, "patch_size": 1,
            "width": 4, "heads": 1, "layers": 1, "mlp_ratio": 1.}
    });
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config,
        |key| Some(format!("vision_model.{key}")),
        &[(PROJECTOR, &[3, 16], &[0.125; 48])],
    );
    let import = || {
        import_step3p7_vision_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
    };
    let m = import().unwrap();
    assert_eq!(m.graph.opset_import(""), Some(29));
    let bound = m
        .weights
        .named_initializer(&format!("vision_model.{block}.attn.in_proj_weight"))
        .unwrap();
    assert!(m.weights.external_mmap_provenance(bound.weight()).is_some());
    assert!(
        m.weights
            .named_initializer("vision_model.vit_downsampler1.weight")
            .is_none()
    );
    let pixels = [
        0.25, -0.5, 1., -1., -1., 0.5, 1., 0.25, 0.125, 0.75, -1., 0.5,
    ];
    let x: Vec<_> = (0..4)
        .map(|row| {
            let z: Vec<_> = patch
                .chunks_exact(3)
                .enumerate()
                .map(|(i, w)| {
                    (0..3).map(|c| w[c] * pixels[c * 4 + row]).sum::<f32>() + positions[row * 4 + i]
                })
                .collect();
            norm(&weights, "ln_pre", &z, 1e-5)
        })
        .collect();
    let pre: Vec<_> = x
        .iter()
        .map(|x| norm(&weights, &format!("{block}.ln_1"), x, 1e-5))
        .collect();
    let rotate = |x: &[f32], row: usize| {
        let (sx, cx) = ((row % 2) as f32).sin_cos();
        let (sy, cy) = ((row / 2) as f32).sin_cos();
        [
            x[0] * cx - x[1] * sx,
            x[1] * cx + x[0] * sx,
            x[2] * cy - x[3] * sy,
            x[3] * cy + x[2] * sy,
        ]
    };
    let mut expected = Vec::new();
    for (i, row) in x.iter().enumerate() {
        let q = rotate(&pre[i], i);
        let probs: Vec<_> = pre
            .iter()
            .enumerate()
            .map(|(j, p)| {
                (q.iter().zip(rotate(p, j)).map(|(a, b)| a * b).sum::<f32>() * 0.25).exp()
            })
            .collect();
        let total: f32 = probs.iter().sum();
        let y: Vec<_> = row
            .iter()
            .enumerate()
            .map(|(lane, x)| {
                let v = probs
                    .iter()
                    .zip(&pre)
                    .map(|(p, v)| p * v[lane] * 1.5 / total)
                    .sum::<f32>();
                x + v * weights[&format!("{block}.ls_1.gamma")].values[lane]
            })
            .collect();
        let z = norm(&weights, &format!("{block}.ln_2"), &y, 1e-5);
        let z = linear(&weights, &format!("{block}.mlp.c_fc"), &z);
        expected.extend(y.iter().zip(z).enumerate().map(|(lane, (y, z))| {
            y + z / (1. + (-1.702 * z).exp()) * weights[&format!("{block}.ls_2.gamma")].values[lane]
        }));
    }
    let mut session = InferenceSession::builder()
        .model_graph(m.graph, m.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let input = Tensor::from_f32(&[1, 3, 2, 2], &pixels).unwrap();
    let out = session.run(&[("pixel_values", &input)]).unwrap();
    assert_eq!(out[1].shape, [1, 4, 4]);
    for (a, b) in out[1].to_vec_f32().iter().zip(expected) {
        assert!((a - b).abs() < 3e-5, "{a} vs {b}");
    }
    let projector = import_step3p7_projector_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    let combined = import_step3p7_projected_vision_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    for key in [
        PATCH_W,
        "vision_model.transformer.resblocks.0.attn.in_proj_weight",
        PROJECTOR,
    ] {
        let weight = combined.weights.named_initializer(key).unwrap();
        assert!(
            combined
                .weights
                .external_mmap_provenance(weight.weight())
                .is_some()
        );
    }
    let session = |graph, weights| {
        InferenceSession::builder()
            .model_graph(graph, weights)
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap()
    };
    let separate = session(projector.graph, projector.weights)
        .run(&[("image_features", &out[1])])
        .unwrap();
    let composed = session(combined.graph, combined.weights)
        .run(&[("pixel_values", &input)])
        .unwrap();
    assert_eq!(composed.len(), 1);
    assert_eq!(composed[0].shape, [1, 1, 3]);
    for (a, b) in composed[0]
        .to_vec_f32()
        .iter()
        .zip(separate[0].to_vec_f32())
    {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
    config["vision_config"]["use_rope2d"] = json!(false);
    fs::write(
        root.path().join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    assert!(format!("{:#}", import().err().unwrap()).contains("axial QuickGELU"));
}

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
        (PATCH_W.into(), vec![hidden, 3, 2, 2]),
        (POS.into(), vec![GRID * GRID, hidden]),
        (NORM_W.into(), vec![hidden]),
        (NORM_B.into(), vec![hidden]),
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
            if readout != (key == PROJECTOR || STEM_KEYS.contains(&key.as_str())) {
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
        .filter(|(key, _)| !STEM_KEYS.contains(&key.as_str()))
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
    let stem =
        import_step3p7_stem_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap();
    assert_eq!(stem.image_size, GRID * 2);
    assert_eq!(stem.dtype, DataType::BFloat16);
    for key in STEM_KEYS {
        let bound = stem.weights.named_initializer(key).unwrap();
        assert!(
            stem.weights
                .external_mmap_provenance(bound.weight())
                .is_some()
        );
        assert_eq!(
            stem.weights.bytes(bound.weight()).unwrap(),
            encode(&fixture[key].values)
        );
    }
    assert!(stem.weights.named_initializer(PROJECTOR).is_none());
    let size = GRID * 2;
    let pixels: Vec<_> = (0..2 * 3 * size * size)
        .map(|i| ((i * 7 + i / 13) % 67) as f32 / 31. - 1.)
        .collect();
    let mut expected = Vec::new();
    for tile in pixels.chunks_exact(3 * size * size) {
        for y in (0..size).step_by(2) {
            for x in (0..size).step_by(2) {
                let mut patch = Vec::new();
                for channel in 0..3 {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            patch.push(narrow(tile[(channel * size + y + dy) * size + x + dx]));
                        }
                    }
                }
                let row = y / 2 * GRID + x / 2;
                let z: [f32; 2] = std::array::from_fn(|i| {
                    let dot: f32 = patch
                        .iter()
                        .zip(&fixture[PATCH_W].values[i * 12..][..12])
                        .map(|(a, b)| a * b)
                        .sum();
                    narrow(narrow(dot) + fixture[POS].values[row * hidden + i])
                });
                let mean = (z[0] + z[1]) * 0.5;
                let variance = ((z[0] - mean).powi(2) + (z[1] - mean).powi(2)) * 0.5;
                expected.extend(z.into_iter().enumerate().map(|(i, z)| {
                    narrow(
                        (z - mean) / (variance + 1e-5).sqrt() * fixture[NORM_W].values[i]
                            + fixture[NORM_B].values[i],
                    )
                }));
            }
        }
    }
    let mut session = InferenceSession::builder()
        .model_graph(stem.graph, stem.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let input = Tensor::from_f32(&[2, 3, size, size], &pixels).unwrap();
    let result = session.run(&[("pixel_values", &input)]).unwrap();
    assert_eq!(result[0].shape, [2, GRID * GRID, 2]);
    assert_eq!(result[0].dtype, DataType::BFloat16);
    assert_eq!(result[0].as_bytes(), encode(&expected));
    config["projector_bias"] = json!(true);
    fs::write(&cfg_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let err = import().err().expect("reject missing affine bias");
    assert!(format!("{err:#}").contains("projector_bias=true"));
}

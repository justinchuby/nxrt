use super::{Admission, SourceTensor, Weights, gelu_exact, linear, norm, write_mapped_checkpoint};
use half::bf16;
use nxrt_ir::{DataType, WeightRef};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_qwen2_vl_tower_checkpoint};
use serde_json::{Value, json};
use std::{fs, sync::Arc};

const WIDTH: usize = 16;
const HEADS: usize = 2;
const HEAD: usize = WIDTH / HEADS;
const PATCH: usize = 8;
const OUTPUT: usize = 7;
const MERGE: usize = 2;
const THETA: f32 = 49.0;
const EPS: f32 = 1e-6;
const GRID: [[i64; 3]; 3] = [[2, 2, 4], [1, 4, 2], [1, 2, 2]];
const ROWS: usize = 28;

fn config() -> Value {
    json!({
        "model_type": "qwen2_vl",
        "architectures": ["Qwen2VLForConditionalGeneration"],
        "torch_dtype": "float32",
        "rope_scaling": {"type":"mrope", "mrope_section":[16,24,24]},
        "vision_config": {
            "depth": 1, "embed_dim": WIDTH, "hidden_size": OUTPUT, "num_heads": HEADS,
            "in_channels": 1, "patch_size": 2, "temporal_patch_size": 2, "spatial_merge_size": MERGE,
            "mlp_ratio": 2, "hidden_act": "quick_gelu",
            "rope_parameters": {"rope_type":"axial", "rope_theta":THETA},
        },
    })
}

fn fixture() -> Weights {
    let mut weights = Weights::new();
    let mut random = 0x78ed29e9u32;
    for (name, shape, center) in [
        ("patch_embed.proj.weight", &[WIDTH, 1, 2, 2, 2][..], 0.),
        ("blocks.0.norm1.weight", &[WIDTH][..], 1.),
        ("blocks.0.norm1.bias", &[WIDTH][..], 0.),
        ("blocks.0.attn.qkv.weight", &[3 * WIDTH, WIDTH][..], 0.),
        ("blocks.0.attn.qkv.bias", &[3 * WIDTH][..], 0.),
        ("blocks.0.attn.proj.weight", &[WIDTH, WIDTH][..], 0.),
        ("blocks.0.attn.proj.bias", &[WIDTH][..], 0.),
        ("blocks.0.norm2.weight", &[WIDTH][..], 1.),
        ("blocks.0.norm2.bias", &[WIDTH][..], 0.),
        ("blocks.0.mlp.fc1.weight", &[2 * WIDTH, WIDTH][..], 0.),
        ("blocks.0.mlp.fc1.bias", &[2 * WIDTH][..], 0.),
        ("blocks.0.mlp.fc2.weight", &[WIDTH, 2 * WIDTH][..], 0.),
        ("blocks.0.mlp.fc2.bias", &[WIDTH][..], 0.),
        ("merger.ln_q.weight", &[WIDTH][..], 1.),
        ("merger.ln_q.bias", &[WIDTH][..], 0.),
        ("merger.mlp.0.weight", &[4 * WIDTH, 4 * WIDTH][..], 0.),
        ("merger.mlp.0.bias", &[4 * WIDTH][..], 0.),
        ("merger.mlp.2.weight", &[OUTPUT, 4 * WIDTH][..], 0.),
        ("merger.mlp.2.bias", &[OUTPUT][..], 0.),
    ] {
        let values = (0..shape.iter().product())
            .map(|_| {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                center + (random >> 16) as f32 * (0.36 / 65535.) - 0.18
            })
            .collect();
        weights.insert(
            name.into(),
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    }
    weights
}

fn scalar_rotary(x: &[f32], y: usize, w: usize) -> [f32; HEAD] {
    let mut result = [0.; HEAD];
    for (pair, (&first, &second)) in x[..HEAD / 2].iter().zip(&x[HEAD / 2..]).enumerate() {
        let coordinate = if pair < HEAD / 4 { y } else { w };
        let power = (pair % (HEAD / 4)) as f32 / (HEAD / 4) as f32;
        let (sin, cos) = (coordinate as f32 / THETA.powf(power)).sin_cos();
        result[pair] = first * cos - second * sin;
        result[pair + HEAD / 2] = second * cos + first * sin;
    }
    result
}

fn scalar_frame(weights: &Weights, patches: &[f32], height: usize, width: usize) -> Vec<Vec<f32>> {
    let hidden: Vec<Vec<f32>> = patches
        .chunks_exact(PATCH)
        .map(|patch| {
            weights["patch_embed.proj.weight"]
                .values
                .chunks_exact(PATCH)
                .map(|filter| filter.iter().zip(patch).map(|(a, b)| a * b).sum())
                .collect()
        })
        .collect();
    let mut coordinates = Vec::new();
    for block_y in (0..height).step_by(MERGE) {
        for block_x in (0..width).step_by(MERGE) {
            for y in block_y..block_y + MERGE {
                for x in block_x..block_x + MERGE {
                    coordinates.push((y, x));
                }
            }
        }
    }
    let qkv: Vec<_> = hidden
        .iter()
        .zip(coordinates)
        .map(|(row, (y, x))| {
            let qkv = linear(
                weights,
                "blocks.0.attn.qkv",
                &norm(weights, "blocks.0.norm1", row, EPS),
            );
            let heads = |field: usize| {
                qkv[field * WIDTH..(field + 1) * WIDTH]
                    .chunks_exact(HEAD)
                    .map(|head| scalar_rotary(head, y, x))
                    .collect::<Vec<_>>()
            };
            (heads(0), heads(1), qkv[2 * WIDTH..].to_vec())
        })
        .collect();
    hidden
        .into_iter()
        .zip(&qkv)
        .map(|(row, (query, _, _))| {
            let mut context = [0.0; WIDTH];
            for (h, query) in query.iter().enumerate() {
                let mut score: Vec<f32> = qkv
                    .iter()
                    .map(|(_, key, _)| {
                        query.iter().zip(&key[h]).map(|(q, k)| q * k).sum::<f32>()
                            / (HEAD as f32).sqrt()
                    })
                    .collect();
                let max = score.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for s in &mut score {
                    *s = (*s - max).exp();
                }
                let sum = score.iter().sum::<f32>();
                for (p, (_, _, values)) in score.into_iter().zip(&qkv) {
                    for d in h * HEAD..(h + 1) * HEAD {
                        context[d] += p / sum * values[d];
                    }
                }
            }
            let row: Vec<_> = row
                .into_iter()
                .zip(linear(weights, "blocks.0.attn.proj", &context))
                .map(|(x, y)| x + y)
                .collect();
            let intermediate: Vec<_> = linear(
                weights,
                "blocks.0.mlp.fc1",
                &norm(weights, "blocks.0.norm2", &row, EPS),
            )
            .into_iter()
            .map(|x| x / (1.0 + (-1.702 * x).exp()))
            .collect();
            row.into_iter()
                .zip(linear(weights, "blocks.0.mlp.fc2", &intermediate))
                .map(|(x, y)| x + y)
                .collect()
        })
        .collect()
}

fn scalar_tower(weights: &Weights, patches: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut rows = Vec::new();
    let mut offset = 0;
    for [t, h, w] in GRID {
        let size = h as usize * w as usize * PATCH;
        for _ in 0..t {
            rows.extend(scalar_frame(
                weights,
                &patches[offset..offset + size],
                h as usize,
                w as usize,
            ));
            offset += size;
        }
    }
    let merged = rows
        .chunks_exact(MERGE * MERGE)
        .flat_map(|group| {
            let normalized: Vec<_> = group
                .iter()
                .flat_map(|row| norm(weights, "merger.ln_q", row, EPS))
                .collect();
            let intermediate: Vec<_> = linear(weights, "merger.mlp.0", &normalized)
                .into_iter()
                .map(gelu_exact)
                .collect();
            linear(weights, "merger.mlp.2", &intermediate)
        })
        .collect();
    (rows.into_iter().flatten().collect(), merged)
}

#[test]
fn qwen2_vl_tower_matches_frame_local_axial_and_merger_scalar_oracle() {
    let root = tempfile::tempdir().unwrap();
    let weights = fixture();
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config(),
        |name| Some(format!("visual.{name}")),
        &[("model.embed_tokens.weight", &[1, 1], &[0.0])],
    );
    let imported = import_qwen2_vl_tower_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap_or_else(|error| panic!("{error:#}"));
    let rows = imported
        .layout
        .validate_inputs([ROWS, PATCH], &GRID, 1024)
        .unwrap();
    assert_eq!(rows, 7);
    assert_eq!(imported.graph.opset_import(""), Some(29));
    assert!(
        imported
            .graph
            .nodes()
            .values()
            .all(|node| node.is_default_domain())
    );
    assert!(
        imported
            .weights
            .named_initializer("model.embed_tokens.weight")
            .is_none()
    );
    for (name, source) in &weights {
        let key = format!("visual.{name}");
        let bound = imported.weights.named_initializer(&key).unwrap();
        assert_eq!(bound.weight().dtype(), DataType::Float32, "{key}");
        assert_eq!(bound.weight().dims(), source.shape, "{key}");
        let original: Vec<_> = source.values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            imported.weights.bytes(bound.weight()).unwrap(),
            original,
            "{key}"
        );
        assert!(
            imported
                .weights
                .external_mmap_provenance(bound.weight())
                .is_some(),
            "{key}"
        );
    }
    let patches: Vec<_> = (0..ROWS * PATCH)
        .map(|i| (i as f32 * 0.41).sin() + (i as f32 * 0.131).cos() * 0.61)
        .collect();
    let (hidden, merged) = scalar_tower(&weights, &patches);
    let patches = Tensor::from_f32(&[ROWS, PATCH], &patches).unwrap();
    let grid = Tensor::from_i64(&[GRID.len(), 3], GRID.as_flattened()).unwrap();

    let mut session = InferenceSession::builder()
        .model_graph(imported.graph, imported.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    assert_eq!(session.outputs()[0].name, "last_hidden_state");
    assert_eq!(session.outputs()[1].name, "pooler_output");
    let outputs = session
        .run(&[("flattened_patches", &patches), ("grid_thw", &grid)])
        .unwrap();
    assert_eq!(outputs[0].shape, [ROWS, WIDTH]);
    assert_eq!(outputs[1].shape, [rows, OUTPUT]);
    for (output, expected) in outputs.iter().zip([hidden, merged]) {
        for (i, (actual, expected)) in output.to_vec_f32().iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() < 5e-4,
                "element {i}: Native={actual}, scalar={expected}"
            );
        }
    }
}

#[test]
fn qwen2_vl_tower_rejects_non_axial_configs_and_invalid_grid_requests() {
    let root = tempfile::tempdir().unwrap();
    let weights = fixture();
    let mut config = config();
    config["vision_config"]["rope_parameters"]["rope_type"] = json!("linear");
    let write = |cfg: &Value| {
        write_mapped_checkpoint(
            root.path(),
            &weights,
            cfg,
            |name| Some(format!("model.visual.{name}")),
            &[],
        );
    };
    let import = || {
        import_qwen2_vl_tower_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
    };
    write(&config);
    let error = import()
        .err()
        .expect("non-axial RoPE must not be substituted");
    assert!(format!("{error:#}").contains("axial 2D RoPE"));

    config["vision_config"]["rope_parameters"]["rope_type"] = json!("axial");
    write(&config);
    let imported = import().unwrap_or_else(|error| panic!("{error:#}"));
    let layout = imported.layout;
    for (shape, grid, budget, message) in [
        (
            [ROWS + 1, PATCH],
            GRID.as_slice(),
            1024,
            "describes 28 patches",
        ),
        (
            [ROWS, PATCH - 1],
            GRID.as_slice(),
            1024,
            "flattened_patches shape",
        ),
        (
            [6, PATCH],
            [[1, 3, 2]].as_slice(),
            1024,
            "divisible by merge size",
        ),
        ([ROWS, PATCH], GRID.as_slice(), 511, "attention"),
    ] {
        let error = layout.validate_inputs(shape, grid, budget).unwrap_err();
        assert!(format!("{error:#}").contains(message), "{error:#}");
    }
}

#[test]
fn qwen2_vl_tower_preserves_bf16_patch_filter_rank_and_header_range() {
    let root = tempfile::tempdir().unwrap();
    let mut config = config();
    config["torch_dtype"] = json!("bfloat16");
    fs::write(
        root.path().join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let mut body = Vec::new();
    let mut header = serde_json::Map::new();
    let mut patch_range = 0..0;
    for (name, tensor) in fixture() {
        let start = body.len();
        body.extend(
            tensor
                .values
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_le_bytes()),
        );
        if name == "patch_embed.proj.weight" {
            patch_range = start..body.len();
        }
        header.insert(
            format!("visual.{name}"),
            json!({"dtype":"BF16", "shape":tensor.shape, "data_offsets":[start, body.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(&header);
    file.extend(&body);
    fs::write(root.path().join("model.safetensors"), &file).unwrap();
    let imported = import_qwen2_vl_tower_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap_or_else(|error| panic!("{error:#}"));
    let patch = imported
        .weights
        .named_initializer("visual.patch_embed.proj.weight")
        .unwrap();
    let WeightRef::External { offset, length, .. } = patch.weight() else {
        panic!("patch projection must point to the original mapped BF16 tensor")
    };
    assert_eq!(
        (*offset, *length),
        (8 + header.len() + patch_range.start, patch_range.len())
    );
    assert_eq!(patch.weight().dtype(), DataType::BFloat16);
    assert_eq!(patch.weight().dims(), [WIDTH, 1, 2, 2, 2]);
    assert_eq!(
        imported.weights.bytes(patch.weight()).unwrap(),
        &body[patch_range]
    );
    for &output in imported.graph.outputs() {
        assert_eq!(imported.graph.value(output).dtype(), DataType::BFloat16);
    }
}

use super::{Admission, SourceTensor, Weights, gelu_exact, linear, norm, write_mapped_checkpoint};
use half::bf16;
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_qwen3_5_vision_checkpoint, import_qwen4_vision_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const H: usize = 4;
const MERGE: usize = 2;
const GROUP: usize = MERGE * MERGE;
const PATCH: usize = 2;
const SIDE: usize = 3;
const OUT: usize = 3;
const EPS: f32 = 1e-6;
const PREFIX: &str = "model.visual.";
const PATCH_WEIGHT: &str = "patch_embed.proj.weight";

fn narrow(v: f32, dtype: DataType) -> f32 {
    if dtype == DataType::BFloat16 {
        bf16::from_f32(v).to_f32()
    } else {
        v
    }
}

fn fixture(dtype: DataType) -> Weights {
    let mut weights = Weights::new();
    let mut put = |name: &str, shape: &[usize], values: Vec<f32>| {
        weights.insert(
            name.into(),
            SourceTensor {
                shape: shape.to_vec(),
                values: values.into_iter().map(|v| narrow(v, dtype)).collect(),
            },
        );
    };
    put(
        PATCH_WEIGHT,
        &[H, 1, PATCH, 1, 1],
        vec![0.3, -0.5, 0.1, 0.7, -0.4, 0.3, 0.1, 0.2],
    );
    put("patch_embed.proj.bias", &[H], vec![0.1, 0.7, -0.5, 0.2]);
    put(
        "pos_embed.weight",
        &[SIDE * SIDE, H],
        (0..SIDE * SIDE * H)
            .map(|i| (i as f32 * 0.38).cos() * 0.7)
            .collect(),
    );
    for role in ["blocks.0.norm1", "blocks.0.norm2", "merger.norm"] {
        put(&format!("{role}.weight"), &[H], vec![0.7, 1.2, 0.8, 1.3]);
        put(&format!("{role}.bias"), &[H], vec![0.2, -0.4, 0.1, 0.5]);
    }
    let identity = |n: usize| {
        (0..n * n)
            .map(|i| if i / n == i % n { 1. } else { 0. })
            .collect::<Vec<_>>()
    };
    let mut qkv = vec![0.; 2 * H * H];
    qkv.extend(identity(H));
    put("blocks.0.attn.qkv.weight", &[3 * H, H], qkv);
    put("blocks.0.attn.qkv.bias", &[3 * H], vec![0.; 3 * H]);
    put("blocks.0.attn.proj.weight", &[H, H], identity(H));
    put(
        "blocks.0.attn.proj.bias",
        &[H],
        vec![0.12, -0.17, 0.09, -0.03],
    );
    put("blocks.0.mlp.linear_fc1.weight", &[5, H], vec![0.; 5 * H]);
    put("blocks.0.mlp.linear_fc1.bias", &[5], vec![0.; 5]);
    put("blocks.0.mlp.linear_fc2.weight", &[H, 5], vec![0.; H * 5]);
    put("blocks.0.mlp.linear_fc2.bias", &[H], vec![0.; H]);
    let merged = H * GROUP;
    put(
        "merger.linear_fc1.weight",
        &[merged, merged],
        identity(merged),
    );
    put(
        "merger.linear_fc1.bias",
        &[merged],
        (0..merged).map(|i| i as f32 * 0.019).collect(),
    );
    put(
        "merger.linear_fc2.weight",
        &[OUT, merged],
        (0..OUT * merged)
            .map(|i| (i as f32 * 0.47).sin() * 0.3)
            .collect(),
    );
    put("merger.linear_fc2.bias", &[OUT], vec![0.07, 0.3, -0.1]);
    weights
}

fn checkpoint(path: &Path, config: &Value, weights: &Weights, parent: Option<(&str, &str)>) {
    let Some((model_type, class)) = parent else {
        write_mapped_checkpoint(path, weights, config, |n| Some(n.into()), &[]);
        return;
    };
    let config = json!({
        "model_type":model_type, "architectures":[class],
        "vision_config":config, "text_config":{"dtype":"bfloat16"}
    });
    fs::write(
        path.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut put = |name: String, shape: &[usize], values: &[f32]| {
        let start = data.len();
        data.extend(values.iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()));
        header.insert(
            name,
            json!({"dtype":"BF16","shape":shape,"data_offsets":[start,data.len()]}),
        );
    };
    for (name, tensor) in weights {
        put(format!("{PREFIX}{name}"), &tensor.shape, &tensor.values);
    }
    put("model.language_model.norm.weight".into(), &[H], &[1.; H]);
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(&header);
    file.extend(&data);
    fs::write(path.join("model.safetensors"), file).unwrap();
}

fn reference(
    w: &Weights,
    grid: &[[i64; 3]],
    patches: &[f32],
    dtype: DataType,
) -> (Vec<f32>, Vec<f32>) {
    let table = &w["pos_embed.weight"].values;
    let mut patches = patches.chunks_exact(PATCH);
    let mut hidden = Vec::new();
    let mut merged = Vec::new();
    let pack = |x: Vec<f32>| x.into_iter().map(|v| narrow(v, dtype)).collect::<Vec<_>>();
    let taps = |idx: usize, extent: usize| {
        let x = idx as f32 * (SIDE - 1) as f32 / (extent - 1).max(1) as f32;
        let lo = x.floor() as usize;
        [(lo, 1. - x.fract()), ((lo + 1).min(SIDE - 1), x.fract())]
    };
    for &[frames, height, width] in grid {
        let (height, width) = (height as usize, width as usize);
        for _ in 0..frames {
            let mut rows = Vec::new();
            for block_row in (0..height).step_by(MERGE) {
                for block_col in (0..width).step_by(MERGE) {
                    for iy in block_row..block_row + MERGE {
                        for ix in block_col..block_col + MERGE {
                            let pixels = pack(patches.next().unwrap().to_vec());
                            let x = pack(linear(w, "patch_embed.proj", &pixels));
                            let pos = (0..H)
                                .map(|c| {
                                    let mut sum = 0.;
                                    for (ry, a) in taps(iy, height) {
                                        for (cx, b) in taps(ix, width) {
                                            sum += (a * b) * table[(ry * SIDE + cx) * H + c];
                                        }
                                    }
                                    narrow(sum, dtype)
                                })
                                .collect::<Vec<_>>();
                            rows.push(pack(x.into_iter().zip(pos).map(|(x, p)| x + p).collect()));
                        }
                    }
                }
            }
            // With zero Q and K and identity V, attention is uniform within each frame.
            let count = rows.len();
            let p = narrow(1. / count as f32, dtype);
            let mut mean = vec![0.; H];
            for x in &rows {
                let v = pack(norm(w, "blocks.0.norm1", x, EPS));
                for (mean, v) in mean.iter_mut().zip(v) {
                    *mean += p * v;
                }
            }
            let a = pack(linear(w, "blocks.0.attn.proj", &pack(mean)));
            let rows: Vec<_> = rows
                .into_iter()
                .map(|x| pack(x.into_iter().zip(&a).map(|(x, a)| x + a).collect()))
                .collect();
            for group in rows.chunks_exact(GROUP) {
                let x: Vec<_> = group
                    .iter()
                    .flat_map(|x| pack(norm(w, "merger.norm", x, EPS)))
                    .collect();
                let g = pack(linear(w, "merger.linear_fc1", &x))
                    .into_iter()
                    .map(gelu_exact)
                    .collect();
                merged.extend(pack(linear(w, "merger.linear_fc2", &pack(g))));
            }
            hidden.extend(rows.into_iter().flatten());
        }
    }
    assert!(patches.next().is_none());
    (hidden, merged)
}

fn close(t: &Tensor, expected: &[f32], dtype: DataType) {
    assert_eq!(t.dtype, dtype);
    let actual = if dtype == DataType::BFloat16 {
        t.as_bytes()
            .chunks_exact(2)
            .map(|p| bf16::from_le_bytes([p[0], p[1]]).to_f32())
            .collect()
    } else {
        t.to_vec_f32()
    };
    assert_eq!(actual.len(), expected.len());
    for (i, (a, &b)) in actual.into_iter().zip(expected).enumerate() {
        let tolerance = if dtype == DataType::BFloat16 {
            0.009 + 0.01 * b.abs()
        } else {
            4e-5
        };
        assert!(
            (a - b).abs() <= tolerance,
            "{dtype:?} row element {i}: {a} != {b}"
        );
    }
}

#[test]
fn qwen_positioned_vision_preserves_interpolation_frame_isolation_and_merger() {
    let grid = [[2, 2, 4], [1, 4, 2], [1, 2, 2]];
    let patch_count = 28;
    let input: Vec<_> = (0..patch_count * PATCH)
        .map(|i| (i as f32 * 0.28).sin())
        .collect();
    let pixels = Tensor::from_f32(&[patch_count, PATCH], &input).unwrap();
    let geometry = Tensor::from_i64(&[3, 3], &grid.concat()).unwrap();
    for (class, model, dtype, parent) in [
        (
            Some("Qwen4VisionModel"),
            "qwen4_vision",
            DataType::Float32,
            None,
        ),
        (
            Some("Qwen4ExpVisionModel"),
            "qwen4_exp_vision",
            DataType::Float32,
            None,
        ),
        (
            Some("Qwen4MoeVisionModel"),
            "qwen4_moe_vision",
            DataType::BFloat16,
            Some(("qwen4_moe", "Qwen4MoeForConditionalGeneration")),
        ),
        (
            None,
            "qwen3_5",
            DataType::BFloat16,
            Some(("qwen3_5", "Qwen3_5ForConditionalGeneration")),
        ),
        (
            None,
            "qwen3_5_moe",
            DataType::BFloat16,
            Some(("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration")),
        ),
        (
            Some("Qwen3_5VisionModel"),
            "qwen3_5_vision",
            DataType::Float32,
            None,
        ),
        (
            Some("Qwen3_5MoeVisionModel"),
            "qwen3_5_moe_vision",
            DataType::Float32,
            None,
        ),
    ] {
        let root = tempfile::tempdir().unwrap();
        let weights = fixture(dtype);
        let config = json!({
            "model_type":model, "architectures":class.map(|class| [class]),
            "dtype":if parent.is_some() { json!(null) } else { json!("float32") },
            "hidden_size":H, "intermediate_size":5, "num_heads":1, "depth":1,
            "in_channels":1, "patch_size":1, "temporal_patch_size":PATCH, "spatial_merge_size":MERGE,
            "num_position_embeddings":SIDE * SIDE, "out_hidden_size":OUT,
        });
        checkpoint(root.path(), &config, &weights, parent);
        let (graph, mapped, layout, output_dtype) = if model.starts_with("qwen3_5") {
            let m = import_qwen3_5_vision_checkpoint(
                root.path(),
                Arc::new(Admission),
                ImportOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{model}: {e:#}"));
            (m.graph, m.weights, m.layout, m.output_dtype)
        } else {
            let m = import_qwen4_vision_checkpoint(
                root.path(),
                Arc::new(Admission),
                ImportOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{model}: {e:#}"));
            (m.graph, m.weights, m.layout, m.output_dtype)
        };
        assert_eq!(
            layout
                .validate_inputs([patch_count, PATCH], &grid, 256)
                .unwrap(),
            7
        );
        assert!(
            layout
                .validate_inputs([patch_count, PATCH], &grid, 255)
                .is_err()
        );
        assert_eq!(output_dtype, dtype);
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().values().all(|n| n.is_default_domain()));
        assert!(
            mapped
                .named_initializer("model.language_model.norm.weight")
                .is_none()
        );
        let name = if parent.is_some() {
            format!("{PREFIX}{PATCH_WEIGHT}")
        } else {
            PATCH_WEIGHT.into()
        };
        let initial = mapped.named_initializer(&name).unwrap();
        assert_eq!(initial.weight().dims(), [H, 1, PATCH, 1, 1]);
        let (_, _, size) = mapped.external_mmap_provenance(initial.weight()).unwrap();
        assert_eq!(size, H * PATCH * if parent.is_some() { 2 } else { 4 });
        let (hidden, merged) = reference(&weights, &grid, &input, dtype);
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), mapped.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            let y = session
                .run(&[("grid_thw", &geometry), ("flattened_patches", &pixels)])
                .unwrap_or_else(|e| panic!("{model} {optimization}: {e:#}"));
            assert_eq!(session.outputs()[0].name, "last_hidden_state");
            assert_eq!(session.outputs()[1].name, "pooler_output");
            assert_eq!(y[0].shape, [patch_count, H]);
            assert_eq!(y[1].shape, [7, OUT]);
            close(&y[0], &hidden, dtype);
            close(&y[1], &merged, dtype);
        }
    }
}

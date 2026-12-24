use super::{Admission, SourceTensor, Weights, gelu_exact, norm, write_mapped_checkpoint};
use half::bf16;
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_glm5_next_vision_checkpoint};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const H: usize = 4;
const MERGE: usize = 2;
const GROUP: usize = MERGE * MERGE;
const PATCH: usize = 2;
const OUT: usize = 3;
const EPS: f32 = 1e-5;
const LIMIT: f32 = 0.25;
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
    let mut seed = 0x6a34_69c3u32;
    let mut put = |name: String, shape: &[usize], center: f32| {
        let values = (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                narrow(center + (seed >> 24) as f32 * (0.9 / 255.) - 0.45, dtype)
            })
            .collect();
        weights.insert(
            name,
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    };
    put(PATCH_WEIGHT.into(), &[H, 1, PATCH, 1, 1], 0.);
    put("patch_embed.proj.bias".into(), &[H], 0.);
    for role in [
        "blocks.0.norm1",
        "blocks.0.norm2",
        "blocks.0.attn.q_norm",
        "blocks.0.attn.k_norm",
        "post_layernorm",
    ] {
        put(format!("{role}.weight"), &[H], 1.);
    }
    put("downsample.weight".into(), &[OUT, H, MERGE, MERGE], 0.);
    put("downsample.bias".into(), &[OUT], 0.);
    put("merger.post_projection_norm.weight".into(), &[OUT], 1.);
    put("merger.post_projection_norm.bias".into(), &[OUT], 0.);
    for (role, out, width, bias) in [
        ("blocks.0.attn.qkv", H * 3, H, true),
        ("blocks.0.attn.proj", H, H, true),
        ("blocks.0.mlp.gate_proj", 6, H, true),
        ("blocks.0.mlp.up_proj", 6, H, true),
        ("blocks.0.mlp.down_proj", H, 6, true),
        ("merger.proj", OUT, OUT, false),
        ("merger.gate_proj", 5, OUT, false),
        ("merger.up_proj", 5, OUT, false),
        ("merger.down_proj", OUT, 5, false),
    ] {
        put(
            format!("{role}.weight"),
            &[out, width],
            if role == "merger.gate_proj" { 0.25 } else { 0. },
        );
        if bias {
            put(
                format!("{role}.bias"),
                &[out],
                if role.ends_with("gate_proj") { 0.9 } else { 0. },
            );
        }
    }
    weights
}

fn checkpoint(path: &Path, config: &Value, weights: &Weights, parent: bool) {
    if !parent {
        write_mapped_checkpoint(path, weights, config, |n| Some(n.into()), &[]);
        return;
    }
    let config = json!({
        "model_type":"glm5_next","architectures":["Glm5NextForConditionalGeneration"],"vision_config":config
    });
    fs::write(
        path.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let mut header = serde_json::Map::new();
    let mut bytes = Vec::new();
    let mut put = |key: String, shape: &[usize], values: &[f32]| {
        let start = bytes.len();
        bytes.extend(values.iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()));
        header.insert(
            key,
            json!({"dtype":"BF16","shape":shape,"data_offsets":[start,bytes.len()]}),
        );
    };
    for (key, tensor) in weights {
        put(format!("{PREFIX}{key}"), &tensor.shape, &tensor.values);
    }
    put("model.language_model.norm.weight".into(), &[H], &[1.; H]);
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(&header);
    file.extend(&bytes);
    fs::write(path.join("model.safetensors"), file).unwrap();
}

fn reference(
    w: &Weights,
    grid: &[[i64; 3]],
    patches: &[f32],
    dtype: DataType,
) -> (Vec<f32>, Vec<f32>) {
    let r = |x| narrow(x, dtype);
    let dense = |role: &str, x: &[f32]| {
        let bias = w.get(&format!("{role}.bias"));
        w[&format!("{role}.weight")]
            .values
            .chunks_exact(x.len())
            .enumerate()
            .map(|(i, row)| {
                r(row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>()
                    + bias.map_or(0., |b| b.values[i]))
            })
            .collect::<Vec<_>>()
    };
    let rms = |role: &str, x: &[f32]| {
        let inv = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + EPS)
            .sqrt()
            .recip();
        w[&format!("{role}.weight")]
            .values
            .iter()
            .zip(x)
            .map(|(scale, v)| r(scale * r(v * inv)))
            .collect::<Vec<_>>()
    };
    let gated = |role: &str, x: &[f32]| {
        let g = dense(&format!("{role}.gate_proj"), x);
        let u = dense(&format!("{role}.up_proj"), x);
        let gu: Vec<_> = g
            .into_iter()
            .zip(u)
            .map(|(g, u)| {
                let g = r(g.min(LIMIT));
                let u = r(u.clamp(-LIMIT, LIMIT));
                r(r(g / (1. + (-g).exp())) * u)
            })
            .collect();
        dense(&format!("{role}.down_proj"), &gu)
    };
    let rotate = |mut x: Vec<f32>, row: usize, col: usize| {
        for (i, phase) in [row, col].into_iter().enumerate() {
            let (s, c) = (phase as f32).sin_cos();
            let (a, b) = (x[i], x[i + H / 2]);
            x[i] = r(a * c - b * s);
            x[i + H / 2] = r(b * c + a * s);
        }
        x
    };
    let mut patches = patches.chunks_exact(PATCH);
    let (mut downsampled, mut merged) = (Vec::new(), Vec::new());
    for &[frames, height, width] in grid {
        let (height, width) = (height as usize, width as usize);
        for _ in 0..frames {
            let (mut rows, mut qkv) = (Vec::new(), Vec::new());
            for block_row in (0..height).step_by(MERGE) {
                for block_col in (0..width).step_by(MERGE) {
                    for y in block_row..block_row + MERGE {
                        for x in block_col..block_col + MERGE {
                            let pixels: Vec<_> =
                                patches.next().unwrap().iter().map(|&v| r(v)).collect();
                            let row = dense("patch_embed.proj", &pixels);
                            let p = dense("blocks.0.attn.qkv", &rms("blocks.0.norm1", &row));
                            let q = rotate(rms("blocks.0.attn.q_norm", &p[..H]), y, x);
                            let k = rotate(rms("blocks.0.attn.k_norm", &p[H..2 * H]), y, x);
                            qkv.push((q, k, p[2 * H..].to_vec()));
                            rows.push(row);
                        }
                    }
                }
            }
            for (row, (q, _, _)) in rows.iter_mut().zip(&qkv) {
                let scores: Vec<_> = qkv
                    .iter()
                    .map(|(_, k, _)| r(0.5 * r(q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>())))
                    .collect();
                let denom: f32 = scores.iter().map(|s| s.exp()).sum();
                let mut mix = [0.; H];
                for (s, (_, _, values)) in scores.into_iter().zip(&qkv) {
                    let p = r(s.exp() / denom);
                    for (dst, v) in mix.iter_mut().zip(values) {
                        *dst += p * v;
                    }
                }
                let x = dense("blocks.0.attn.proj", &mix.map(r));
                for (a, b) in row.iter_mut().zip(x) {
                    *a = r(*a + b);
                }
                let ff = gated("blocks.0.mlp", &rms("blocks.0.norm2", row));
                for (a, b) in row.iter_mut().zip(ff) {
                    *a = r(*a + b);
                }
                *row = rms("post_layernorm", row);
            }
            for group in rows.chunks_exact(GROUP) {
                let wgt = &w["downsample.weight"].values;
                let bias = &w["downsample.bias"].values;
                let down: Vec<_> = (0..OUT)
                    .map(|o| {
                        let sum: f32 = (0..H)
                            .flat_map(|c| {
                                (0..GROUP)
                                    .map(move |pos| wgt[(o * H + c) * GROUP + pos] * group[pos][c])
                            })
                            .sum();
                        r(sum + bias[o])
                    })
                    .collect();
                let p = dense("merger.proj", &down);
                let p: Vec<_> = norm(w, "merger.post_projection_norm", &p, EPS)
                    .into_iter()
                    .map(|v| r(gelu_exact(r(v))))
                    .collect();
                merged.extend(gated("merger", &p));
                downsampled.extend(down);
            }
        }
    }
    assert!(patches.next().is_none());
    (downsampled, merged)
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
            0.006 + 0.012 * b.abs()
        } else {
            5e-5
        };
        assert!(
            (a - b).abs() <= tolerance,
            "{dtype:?} output element {i}: got {a}, expected {b}"
        );
    }
}

#[test]
fn glm5_next_vision_matches_original_downsampling_and_clamped_gates() {
    let grid = [[2, 2, 2], [1, 2, 4]];
    let input: Vec<_> = (0..16 * PATCH).map(|i| (i as f32 * 0.29).sin()).collect();
    let raw = Tensor::from_f32(&[16, PATCH], &input).unwrap();
    let geometry = Tensor::from_i64(&[2, 3], &grid.concat()).unwrap();
    for (dtype, parent) in [(DataType::Float32, false), (DataType::BFloat16, true)] {
        let root = tempfile::tempdir().unwrap();
        let c = json!({
            "model_type":"glm5_next_vision", "dtype":if parent { json!(null) } else { json!("float32") },
            "depth":1, "hidden_size":H, "out_hidden_size":OUT, "intermediate_size":6,
            "projection_intermediate_size":5, "in_channels":1, "temporal_patch_size":PATCH,
            "patch_size":1, "spatial_merge_size":MERGE, "num_heads":1, "swiglu_limit":LIMIT,
        });
        let w = fixture(dtype);
        checkpoint(root.path(), &c, &w, parent);
        let m = import_glm5_next_vision_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{dtype:?}: {e:#}"));
        assert_eq!(
            m.layout.validate_inputs([16, PATCH], &grid, 192).unwrap(),
            4
        );
        assert_eq!(m.dtype, dtype);
        assert_eq!(m.graph.opset_import(""), Some(29));
        assert!(m.graph.nodes().values().all(|n| n.is_default_domain()));
        assert!(
            m.weights
                .named_initializer("model.language_model.norm.weight")
                .is_none()
        );
        let key = if parent {
            format!("{PREFIX}{PATCH_WEIGHT}")
        } else {
            PATCH_WEIGHT.into()
        };
        let patch = m.weights.named_initializer(&key).unwrap();
        assert_eq!(patch.weight().dims(), [H, 1, PATCH, 1, 1]);
        let (_, _, size) = m.weights.external_mmap_provenance(patch.weight()).unwrap();
        assert_eq!(size, H * PATCH * if parent { 2 } else { 4 });
        let (downsampled, merged) = reference(&w, &grid, &input, dtype);
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(m.graph.clone(), m.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            let out = session
                .run(&[("grid_thw", &geometry), ("hidden_states", &raw)])
                .unwrap_or_else(|e| panic!("{dtype:?} {optimization}: {e:#}"));
            assert_eq!(session.outputs()[0].name, "last_hidden_state");
            assert_eq!(session.outputs()[1].name, "pooler_output");
            assert_eq!(out[0].shape, [4, OUT]);
            assert_eq!(out[1].shape, [4, OUT]);
            close(&out[0], &downsampled, dtype);
            close(&out[1], &merged, dtype);
        }
    }
}

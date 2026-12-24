use super::{Admission, SourceTensor, Weights, gelu_exact, norm, write_mapped_checkpoint};
use half::bf16;
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_lfm3_vision_checkpoint};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const H: usize = 8;
const HEAD: usize = 4;
const HEADS: usize = H / HEAD;
const FF: usize = 11;
const MID: usize = 7;
const OUT: usize = 5;
const PATCH: usize = 2;
const MERGE: usize = 2;
const GROUP: usize = MERGE * MERGE;
const KERNEL: usize = 3;
const HEIGHT: usize = 2;
const WIDTH: usize = 4;
const AREA: usize = HEIGHT * WIDTH;
const FRAMES: usize = 2;
const EPS: f32 = 1e-5;
const PROJ_EPS: f32 = 1e-6;
const VISION: &str = "model.vision_tower.";
const PROJ: &str = "model.multi_modal_projector.";

fn narrow(v: f32, dtype: DataType) -> f32 {
    if dtype == DataType::BFloat16 {
        bf16::from_f32(v).to_f32()
    } else {
        v
    }
}

fn fixture(dtype: DataType) -> Weights {
    let mut weights = Weights::new();
    let mut seed = 0x9ca9_e156_u32;
    let mut put = |name: String, shape: &[usize], center: f32| {
        let values = (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                narrow(center + (seed >> 24) as f32 * (0.66 / 255.) - 0.33, dtype)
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
    put("patch_embed.weight".into(), &[H, PATCH], 0.);
    put("embedding_norm.weight".into(), &[H], 1.);
    for i in 0..2 {
        for role in ["operator_norm", "ffn_norm"] {
            put(format!("layers.{i}.{role}.weight"), &[H], 1.);
        }
        for (role, o, n) in [("w1", FF, H), ("w3", FF, H), ("w2", H, FF)] {
            put(
                format!("layers.{i}.feed_forward.{role}.weight"),
                &[o, n],
                0.,
            );
        }
    }
    put("layers.0.conv.in_proj.weight".into(), &[3 * H, H], 0.);
    put(
        "layers.0.conv.spatial_conv.weight".into(),
        &[H, 1, KERNEL, KERNEL],
        0.,
    );
    put("layers.0.conv.out_proj.weight".into(), &[H, H], 0.);
    for (role, o, n) in [
        ("q_proj", H, H),
        ("k_proj", HEAD, H),
        ("v_proj", HEAD, H),
        ("out_proj", H, H),
    ] {
        put(format!("layers.1.self_attn.{role}.weight"), &[o, n], 0.);
    }
    for role in ["q_norm", "k_norm"] {
        put(format!("layers.1.self_attn.{role}.weight"), &[HEAD], 1.);
    }
    put("projector.layer_norm.weight".into(), &[H], 1.);
    put("projector.layer_norm.bias".into(), &[H], 0.);
    put("projector.linear_1.weight".into(), &[MID, H * GROUP], 0.);
    put("projector.linear_1.bias".into(), &[MID], 0.);
    put("projector.linear_2.weight".into(), &[OUT, MID], 0.);
    put("projector.linear_2.bias".into(), &[OUT], 0.);
    weights
}

fn checkpoint(path: &Path, config: &Value, w: &Weights, parent: bool) {
    if !parent {
        write_mapped_checkpoint(
            path,
            w,
            config,
            |n| (!n.starts_with("projector.")).then(|| n.into()),
            &[],
        );
        return;
    }
    let parent_config = json!({
        "model_type":"lfm3_vl", "architectures":["Lfm3VlForConditionalGeneration"], "dtype":"bfloat16",
        "auto_map":{
            "AutoConfig":"configuration_lfm3_vl.Lfm3VlConfig",
            "AutoModel":"modeling_lfm3_vl.Lfm3VlModel",
            "AutoModelForImageTextToText":"modeling_lfm3_vl.Lfm3VlForConditionalGeneration",
        },
        "vision_config":config, "text_config":{"hidden_size":OUT}, "downsample_factor":MERGE,
        "projector_hidden_size":MID, "projector_hidden_act":"gelu", "projector_bias":true,
        "projector_layer_norm_eps":PROJ_EPS,
    });
    fs::write(
        path.join("config.json"),
        serde_json::to_vec(&parent_config).unwrap(),
    )
    .unwrap();
    let mut header = serde_json::Map::new();
    let mut bytes = Vec::new();
    let mut put = |key: String, dims: &[usize], values: &[f32]| {
        let start = bytes.len();
        bytes.extend(values.iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()));
        header.insert(
            key,
            json!({"dtype":"BF16","shape":dims,"data_offsets":[start,bytes.len()]}),
        );
    };
    for (name, t) in w {
        let key = if let Some(role) = name.strip_prefix("projector.") {
            format!("{PROJ}{role}")
        } else {
            let role = name
                .replace("patch_embed.", "patchifier.")
                .replace("self_attn.q_norm.", "self_attn.q_layernorm.")
                .replace("self_attn.k_norm.", "self_attn.k_layernorm.");
            format!("{VISION}{role}")
        };
        put(key, &t.shape, &t.values);
    }
    put(
        "model.language_model.embedding_norm.weight".into(),
        &[OUT],
        &[1.; OUT],
    );
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(&header);
    file.extend(&bytes);
    fs::write(path.join("model.safetensors"), file).unwrap();
}

fn reference(w: &Weights, patches: &[f32], dtype: DataType) -> (Vec<f32>, Vec<f32>) {
    let r = |v| narrow(v, dtype);
    let linear = |role: &str, x: &[f32]| {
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
            .map(|(s, v)| r(s * r(v * inv)))
            .collect::<Vec<_>>()
    };
    let ffn = |i, x: &[f32]| {
        let x = rms(&format!("layers.{i}.ffn_norm"), x);
        let gate = linear(&format!("layers.{i}.feed_forward.w1"), &x);
        let up = linear(&format!("layers.{i}.feed_forward.w3"), &x);
        let values: Vec<_> = gate
            .into_iter()
            .zip(up)
            .map(|(g, u)| r(r(g / (1. + (-g).exp())) * u))
            .collect();
        linear(&format!("layers.{i}.feed_forward.w2"), &values)
    };
    let rotate = |mut x: Vec<f32>, y: usize, col: usize| {
        for (i, p) in [y, col].into_iter().enumerate() {
            let (s, c) = (p as f32).sin_cos();
            let (a, b) = (x[i], x[i + 2]);
            x[i] = r(a * c - b * s);
            x[i + 2] = r(b * c + a * s);
        }
        x
    };
    let coords: Vec<_> = (0..HEIGHT)
        .step_by(MERGE)
        .flat_map(|by| {
            (0..WIDTH).step_by(MERGE).flat_map(move |bx| {
                (0..MERGE).flat_map(move |y| (0..MERGE).map(move |x| (by + y, bx + x)))
            })
        })
        .collect();
    let mut raster = [[0; WIDTH]; HEIGHT];
    for (i, &(y, x)) in coords.iter().enumerate() {
        raster[y][x] = i;
    }
    let (mut vision, mut proj) = (Vec::new(), Vec::new());
    for frame in patches.chunks_exact(AREA * PATCH) {
        let mut rows: Vec<_> = frame
            .chunks_exact(PATCH)
            .map(|p| {
                let p: Vec<_> = p.iter().copied().map(r).collect();
                rms("embedding_norm", &linear("patch_embed", &p))
            })
            .collect();
        let bcx: Vec<_> = rows
            .iter()
            .map(|x| linear("layers.0.conv.in_proj", &rms("layers.0.operator_norm", x)))
            .collect();
        let weight = &w["layers.0.conv.spatial_conv.weight"].values;
        for (i, (row, &(y, x))) in rows.iter_mut().zip(&coords).enumerate() {
            let mut gated = vec![0.; H];
            for c in 0..H {
                let mut acc = 0.;
                for dy in 0..KERNEL {
                    for dx in 0..KERNEL {
                        if let Some((py, px)) = (y + dy)
                            .checked_sub(1)
                            .zip((x + dx).checked_sub(1))
                            .filter(|&(py, px)| py < HEIGHT && px < WIDTH)
                        {
                            let p = &bcx[raster[py][px]];
                            acc += r(p[c] * p[2 * H + c]) * weight[(c * KERNEL + dy) * KERNEL + dx];
                        }
                    }
                }
                gated[c] = r(bcx[i][H + c] * r(acc));
            }
            for (a, b) in row.iter_mut().zip(linear("layers.0.conv.out_proj", &gated)) {
                *a = r(*a + b);
            }
            let update = ffn(0, row);
            for (a, b) in row.iter_mut().zip(update) {
                *a = r(*a + b);
            }
        }
        let qkv: Vec<_> = rows
            .iter()
            .zip(&coords)
            .map(|(row, &(y, x))| {
                let x0 = rms("layers.1.operator_norm", row);
                let q: Vec<_> = linear("layers.1.self_attn.q_proj", &x0)
                    .chunks_exact(HEAD)
                    .map(|q| rotate(rms("layers.1.self_attn.q_norm", q), y, x))
                    .collect();
                let k = rotate(
                    rms(
                        "layers.1.self_attn.k_norm",
                        &linear("layers.1.self_attn.k_proj", &x0),
                    ),
                    y,
                    x,
                );
                (q, k, linear("layers.1.self_attn.v_proj", &x0))
            })
            .collect();
        for (row, (q, _, _)) in rows.iter_mut().zip(&qkv) {
            let mut heads = Vec::new();
            for q in q {
                let scores: Vec<_> = qkv
                    .iter()
                    .map(|(_, k, _)| {
                        r(0.5 * r(q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>())).exp()
                    })
                    .collect();
                let sum: f32 = scores.iter().sum();
                for d in 0..HEAD {
                    heads.push(r(scores
                        .iter()
                        .zip(&qkv)
                        .map(|(s, (_, _, v))| r(s / sum) * v[d])
                        .sum()));
                }
            }
            for (a, b) in row
                .iter_mut()
                .zip(linear("layers.1.self_attn.out_proj", &heads))
            {
                *a = r(*a + b);
            }
            let update = ffn(1, row);
            for (a, b) in row.iter_mut().zip(update) {
                *a = r(*a + b);
            }
        }
        for group in rows.chunks_exact(GROUP) {
            let n: Vec<_> = group
                .iter()
                .flat_map(|row| {
                    norm(w, "projector.layer_norm", row, PROJ_EPS)
                        .into_iter()
                        .map(r)
                })
                .collect();
            let y: Vec<_> = linear("projector.linear_1", &n)
                .into_iter()
                .map(|v| r(gelu_exact(v)))
                .collect();
            proj.extend(linear("projector.linear_2", &y));
        }
        vision.extend(rows.into_iter().flatten());
    }
    (vision, proj)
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
            0.016 + 0.012 * b.abs()
        } else {
            6e-5
        };
        assert!(
            (a - b).abs() <= tolerance,
            "{dtype:?} feature {i}: got {a}, reference {b}"
        );
    }
}

#[test]
fn lfm3_vision_matches_raster_conv_grouped_attention_and_parent_projection() {
    let values: Vec<_> = (0..FRAMES * AREA * PATCH)
        .map(|i| (i as f32 * 0.423).sin())
        .collect();
    let pixel = Tensor::from_f32(&[FRAMES * AREA, PATCH], &values).unwrap();
    let grid = Tensor::from_i64(&[1, 3], &[FRAMES as i64, HEIGHT as i64, WIDTH as i64]).unwrap();
    for (dtype, parent) in [(DataType::Float32, false), (DataType::BFloat16, true)] {
        let root = tempfile::tempdir().unwrap();
        let config = json!({
            "model_type":"lfm3_vl_vision","architectures":["Lfm3VlVisionModel"],
            "dtype":if parent {"bfloat16"} else {"float32"},
            "hidden_size":H,"intermediate_size":FF,"num_hidden_layers":2,
            "num_attention_heads":HEADS,"num_key_value_heads":1,"in_channels":1,
            "patch_size":1,"temporal_patch_size":PATCH,"spatial_merge_size":MERGE,
            "conv_kernel_size":KERNEL,"layer_types":["conv","full_attention"],
        });
        let w = fixture(dtype);
        checkpoint(root.path(), &config, &w, parent);
        let m = import_lfm3_vision_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{dtype:?}: {e:#}"));
        assert_eq!(
            m.layout
                .validate_inputs(
                    [FRAMES * AREA, PATCH],
                    &[[FRAMES as i64, HEIGHT as i64, WIDTH as i64]],
                    256
                )
                .unwrap(),
            FRAMES * AREA / GROUP
        );
        assert_eq!(m.graph.opset_import(""), Some(29));
        assert!(m.graph.nodes().values().all(|n| n.is_default_domain()));
        assert!(
            m.weights
                .named_initializer("model.language_model.embedding_norm.weight")
                .is_none()
        );
        let key = if parent {
            format!("{VISION}patchifier.weight")
        } else {
            "patch_embed.weight".into()
        };
        let patch = m.weights.named_initializer(&key).unwrap();
        let (_, _, size) = m.weights.external_mmap_provenance(patch.weight()).unwrap();
        assert_eq!(size, H * PATCH * if parent { 2 } else { 4 });
        let (vision, pooled) = reference(&w, &values, dtype);
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(m.graph.clone(), m.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            let out = session
                .run(&[("pixel_values", &pixel), ("grid_thw", &grid)])
                .unwrap_or_else(|e| panic!("{dtype:?} {optimization}: {e:#}"));
            assert_eq!(session.outputs()[0].name, "last_hidden_state");
            assert_eq!(out[0].shape, [FRAMES * AREA, H]);
            close(&out[0], &vision, dtype);
            if parent {
                assert_eq!(session.outputs()[1].name, "pooler_output");
                assert_eq!(out[1].shape, [FRAMES * AREA / GROUP, OUT]);
                close(&out[1], &pooled, dtype);
            } else {
                assert_eq!(out.len(), 1);
            }
        }
    }
}

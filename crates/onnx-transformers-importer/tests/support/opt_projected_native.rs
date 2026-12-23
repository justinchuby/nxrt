use super::{Admission, SourceTensor, assert_original, import, near, session, write_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::Tensor;
use serde_json::json;
use std::{collections::BTreeMap, sync::Arc};

const E: usize = 3;
const H: usize = 4;
const FF: usize = 5;
const HEADS: usize = 2;
const V: usize = 6;
const CONTEXT: usize = 9;
const DEC: &str = "model.decoder";
const LAYER: &str = "model.decoder.layers.0";
type Weights = BTreeMap<String, Vec<f32>>;

fn fixture() -> (Weights, Vec<SourceTensor>) {
    let mut weights = Weights::new();
    let mut tensors = Vec::new();
    let mut state = 0x7f918a5bu32;
    let mut add = |name: String, shape: &[usize], center: f32| {
        let values: Vec<_> = (0..shape.iter().product())
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                center + (state >> 24) as f32 * (0.9 / 255.) - 0.45
            })
            .collect();
        tensors.push(SourceTensor {
            name: name.clone(),
            shape: shape.to_vec(),
            bytes: values.iter().flat_map(|x| x.to_le_bytes()).collect(),
            dtype: "F32",
        });
        weights.insert(name, values);
    };
    add(format!("{DEC}.embed_tokens.weight"), &[V, E], 0.);
    add(
        format!("{DEC}.embed_positions.weight"),
        &[CONTEXT + 2, H],
        0.,
    );
    add(format!("{DEC}.project_in.weight"), &[H, E], 0.);
    add(format!("{DEC}.project_out.weight"), &[E, H], 0.);
    for (role, n, k) in [
        ("self_attn.q_proj", H, H),
        ("self_attn.k_proj", H, H),
        ("self_attn.v_proj", H, H),
        ("self_attn.out_proj", H, H),
        ("fc1", FF, H),
        ("fc2", H, FF),
    ] {
        add(format!("{LAYER}.{role}.weight"), &[n, k], 0.);
        add(format!("{LAYER}.{role}.bias"), &[n], 0.);
    }
    for role in ["self_attn_layer_norm", "final_layer_norm"] {
        add(format!("{LAYER}.{role}.weight"), &[H], 1.);
        add(format!("{LAYER}.{role}.bias"), &[H], 0.);
    }
    (weights, tensors)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn linear(w: &Weights, stem: &str, x: &[f32]) -> Vec<f32> {
    let bias = w.get(&format!("{stem}.bias"));
    w[&format!("{stem}.weight")]
        .chunks_exact(x.len())
        .enumerate()
        .map(|(i, row)| dot(row, x) + bias.map_or(0., |b| b[i]))
        .collect()
}

fn norm(w: &Weights, role: &str, row: &[f32]) -> Vec<f32> {
    let mean: f32 = row.iter().sum::<f32>() / H as f32;
    let eps = 1e-5;
    let denom = (row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / H as f32 + eps).sqrt();
    let weight = &w[&format!("{LAYER}.{role}.weight")];
    let bias = &w[&format!("{LAYER}.{role}.bias")];
    row.iter()
        .enumerate()
        .map(|(i, x)| (x - mean) / denom * weight[i] + bias[i])
        .collect()
}

fn add(x: &[f32], y: &[f32]) -> Vec<f32> {
    x.iter().zip(y).map(|(a, b)| a + b).collect()
}

fn reference(
    w: &Weights,
    ids: &[i64],
    positions: &[i64],
    post: bool,
) -> BTreeMap<&'static str, Vec<f32>> {
    let embedding = &w[&format!("{DEC}.embed_tokens.weight")];
    let table = &w[&format!("{DEC}.embed_positions.weight")];
    let x: Vec<_> = ids
        .iter()
        .zip(positions)
        .map(|(&id, &pos)| {
            let id = id as usize;
            let pos = pos as usize + 2;
            add(
                &linear(
                    w,
                    &format!("{DEC}.project_in"),
                    &embedding[id * E..(id + 1) * E],
                ),
                &table[pos * H..(pos + 1) * H],
            )
        })
        .collect();
    let attention = |name: &str| {
        x.iter()
            .map(|x| {
                let input = if post {
                    x.clone()
                } else {
                    norm(w, "self_attn_layer_norm", x)
                };
                linear(w, &format!("{LAYER}.self_attn.{name}_proj"), &input)
            })
            .collect::<Vec<_>>()
    };
    let (q, k, v) = (attention("q"), attention("k"), attention("v"));
    let mut hidden = Vec::new();
    let mut logits = Vec::new();
    for (i, input) in x.iter().enumerate() {
        let mut context = Vec::new();
        for h in 0..HEADS {
            let range = h * 2..(h + 1) * 2;
            let scores: Vec<_> = (0..=i)
                .map(|j| (dot(&q[i][range.clone()], &k[j][range.clone()]) / 2f32.sqrt()).exp())
                .collect();
            let sum: f32 = scores.iter().sum();
            context.extend(range.map(|d| (0..=i).map(|j| scores[j] * v[j][d] / sum).sum::<f32>()));
        }
        let attn = linear(w, &format!("{LAYER}.self_attn.out_proj"), &context);
        let residual = add(input, &attn);
        let residual = if post {
            norm(w, "self_attn_layer_norm", &residual)
        } else {
            residual
        };
        let ff_input = if post {
            residual.clone()
        } else {
            norm(w, "final_layer_norm", &residual)
        };
        let ff: Vec<_> = linear(w, &format!("{LAYER}.fc1"), &ff_input)
            .into_iter()
            .map(|x| x.max(0.))
            .collect();
        let y = add(&residual, &linear(w, &format!("{LAYER}.fc2"), &ff));
        let y = if post {
            norm(w, "final_layer_norm", &y)
        } else {
            y
        };
        let projected = linear(w, &format!("{DEC}.project_out"), &y);
        logits.extend(embedding.chunks_exact(E).map(|row| dot(row, &projected)));
        hidden.extend(projected);
    }
    let cache = |rows: Vec<Vec<f32>>| {
        (0..HEADS)
            .flat_map(|h| {
                rows.iter()
                    .flat_map(move |row| row[h * 2..(h + 1) * 2].iter().copied())
            })
            .collect::<Vec<_>>()
    };
    BTreeMap::from([
        ("logits", logits),
        ("last_hidden_state", hidden),
        ("present.0.key", cache(k)),
        ("present.0.value", cache(v)),
    ])
}

#[test]
fn opt_projected_post_norm_matches_residual_sums_and_tied_head() {
    let root = tempfile::tempdir().unwrap();
    let (w, tensors) = fixture();
    let config = json!({
        "model_type":"opt", "architectures":["OPTForCausalLM"],
        "hidden_size":H, "word_embed_proj_dim":E, "ffn_dim":FF, "num_attention_heads":HEADS,
        "num_hidden_layers":1, "vocab_size":V, "max_position_embeddings":CONTEXT,
        "do_layer_norm_before":false, "dtype":"float32"
    });
    let windows = write_checkpoint(root.path(), &config, &tensors, true);
    let admission = Arc::new(Admission::default());
    let imported = import(root.path(), admission.clone());
    assert_original(&imported, &tensors, &windows, &admission, 2, true);
    assert!(
        imported
            .weights
            .named_initializer("lm_head.weight")
            .is_none()
    );
    assert_eq!(imported.model.input_embedding.storage_shape, [V, E]);
    let graph = imported.model.graph;
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(graph.nodes().iter().all(|(_, n)| n.is_default_domain()));
    assert_eq!(
        graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "LayerNormalization")
            .count(),
        2
    );
    let ids = [2, 1, 4, 2];
    let pos = [0, 3, 5, 6];
    let expected = reference(&w, &ids, &pos, true);
    let wrong = reference(&w, &ids, &pos, false);
    assert!(
        expected["logits"]
            .iter()
            .zip(&wrong["logits"])
            .any(|(a, b)| (a - b).abs() > 0.01)
    );
    for opt in ["none", "all"] {
        let mut sess = session(graph.clone(), imported.weights.clone(), opt);
        let names = sess
            .outputs()
            .iter()
            .map(|p| p.name.clone())
            .collect::<Vec<_>>();
        let mut past: Vec<_> = (0..2)
            .map(|_| Tensor::zeros(DataType::Float32, vec![1, HEADS, 0, 2]).unwrap())
            .collect();
        for (start, end) in [(0, 2), (2, 3), (3, 4)] {
            let ids = Tensor::from_i64(&[1, end - start], &ids[start..end]).unwrap();
            let positions = Tensor::from_i64(&[1, end - start], &pos[start..end]).unwrap();
            let output = sess
                .run(&[
                    ("input_ids", &ids),
                    ("position_ids", &positions),
                    ("past_key_values.0.key", &past[0]),
                    ("past_key_values.0.value", &past[1]),
                ])
                .unwrap();
            for (name, tensor) in names.iter().zip(&output) {
                let expected = &expected[name.as_str()];
                let actual = tensor.to_vec_f32();
                if name.starts_with("present.") {
                    let prefix: Vec<_> = expected
                        .chunks_exact(8)
                        .flat_map(|h| h[..end * 2].iter().copied())
                        .collect();
                    assert_eq!(tensor.shape, [1, HEADS, end, 2]);
                    near(&actual, &prefix, name);
                } else {
                    let width = if name == "logits" { V } else { E };
                    assert_eq!(tensor.shape, [1, end - start, width]);
                    near(&actual, &expected[start * width..end * width], name);
                }
            }
            past = output.into_iter().skip(2).collect();
        }
    }
}

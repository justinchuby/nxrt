use super::{
    Admission, SourceTensor, assert_original, import, near, reject, session, write_checkpoint,
};
use nxrt_ir::DataType;
use nxrt_session::Tensor;
use serde_json::{Value, json};
use std::{collections::BTreeMap, sync::Arc};

const H: usize = 4;
const D: usize = 4;
const I: usize = 3;
const V: usize = 6;
const L: usize = 2;
const C: usize = 8; // (one Q head + one K head + two V heads) * L
const K: usize = 3;
const EPS: f32 = 0.0002;

fn config() -> Value {
    json!({
        "model_type": "qwen3_5_text", "architectures": ["Qwen3_5ForCausalLM"],
        "dtype": "float32", "hidden_size": H, "intermediate_size": I,
        "vocab_size": V, "num_hidden_layers": 2, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": D, "max_position_embeddings": 32,
        "layer_types": ["full_attention", "linear_attention"],
        "full_attention_interval": 2,
        "attention_bias": true, "rms_norm_eps": EPS,
        "linear_conv_kernel_dim": K, "linear_key_head_dim": L, "linear_value_head_dim": L,
        "linear_num_key_heads": 1, "linear_num_value_heads": 2,
        "rope_parameters": {
            "rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
            "mrope_interleaved": true, "mrope_section": [1, 0, 0],
        },
    })
}

struct Fixture {
    tensors: Vec<SourceTensor>,
    values: BTreeMap<String, Vec<f32>>,
}

impl Fixture {
    fn new() -> Self {
        let mut f = Self {
            tensors: Vec::new(),
            values: BTreeMap::new(),
        };
        f.add("model.embed_tokens.weight", &[V, H], 0., 0.5);
        f.add("model.norm.weight", &[H], 0., 0.25);
        f.add("lm_head.weight", &[V, H], 0., 0.4);
        for i in 0..2 {
            let prefix = format!("model.layers.{i}");
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                f.add(&format!("{prefix}.{norm}.weight"), &[H], 0., 0.2);
            }
            for (p, out, input) in [("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I)] {
                f.add(&format!("{prefix}.mlp.{p}.weight"), &[out, input], 0., 0.25);
            }
        }
        for (p, out, input) in [
            ("q_proj", 4 * D, H),
            ("k_proj", D, H),
            ("v_proj", D, H),
            ("o_proj", H, 2 * D),
        ] {
            f.add(
                &format!("model.layers.0.self_attn.{p}.weight"),
                &[out, input],
                0.,
                0.4,
            );
            f.add(
                &format!("model.layers.0.self_attn.{p}.bias"),
                &[out],
                0.,
                0.2,
            );
        }
        for p in ["q_norm", "k_norm"] {
            f.add(
                &format!("model.layers.0.self_attn.{p}.weight"),
                &[D],
                0.,
                0.3,
            );
        }
        for (p, out, input) in [
            ("in_proj_qkv", C, H),
            ("in_proj_z", 2 * L, H),
            ("in_proj_a", 2, H),
            ("in_proj_b", 2, H),
            ("out_proj", H, 2 * L),
        ] {
            f.add(
                &format!("model.layers.1.linear_attn.{p}.weight"),
                &[out, input],
                0.,
                0.4,
            );
        }
        f.add(
            "model.layers.1.linear_attn.conv1d.weight",
            &[C, 1, K],
            0.18,
            0.4,
        );
        f.add("model.layers.1.linear_attn.A_log", &[2], -0.55, 0.45);
        f.add("model.layers.1.linear_attn.dt_bias", &[2], -0.15, 0.3);
        f.add("model.layers.1.linear_attn.norm.weight", &[L], 0.85, 0.4);
        f
    }

    fn add(&mut self, name: &str, shape: &[usize], center: f32, scale: f32) {
        let seed = self.tensors.len() * 7;
        let values = (0..shape.iter().product())
            .map(|x| center + scale * (((x * 19 + seed) % 31) as f32 / 15. - 1.))
            .collect::<Vec<_>>();
        self.tensors.push(SourceTensor {
            name: name.into(),
            shape: shape.to_vec(),
            bytes: values.iter().flat_map(|x| x.to_le_bytes()).collect(),
            dtype: "F32",
        });
        self.values.insert(name.into(), values);
    }

    fn linear(&self, stem: &str, input: &[f32]) -> Vec<f32> {
        let bias = self.values.get(&format!("{stem}.bias"));
        self.values[&format!("{stem}.weight")]
            .chunks_exact(input.len())
            .enumerate()
            .map(|(i, row)| dot(row, input) + bias.map_or(0., |b| b[i]))
            .collect()
    }

    fn norm(&self, stem: &str, input: &[f32], offset: f32) -> Vec<f32> {
        let scale = &self.values[&format!("{stem}.weight")];
        let inv = (dot(input, input) / input.len() as f32 + EPS)
            .sqrt()
            .recip();
        input
            .iter()
            .zip(scale)
            .map(|(&x, &g)| x * inv * (g + offset))
            .collect()
    }

    fn ffn(&self, layer: usize, mut hidden: Vec<f32>, branch: Vec<f32>) -> Vec<f32> {
        let prefix = format!("model.layers.{layer}");
        for (x, y) in hidden.iter_mut().zip(branch) {
            *x += y;
        }
        let ffn_in = self.norm(&format!("{prefix}.post_attention_layernorm"), &hidden, 1.);
        let mut ffn = self.linear(&format!("{prefix}.mlp.gate_proj"), &ffn_in);
        for (g, u) in ffn
            .iter_mut()
            .zip(self.linear(&format!("{prefix}.mlp.up_proj"), &ffn_in))
        {
            *g = silu(*g) * u;
        }
        for (x, y) in hidden
            .iter_mut()
            .zip(self.linear(&format!("{prefix}.mlp.down_proj"), &ffn))
        {
            *x += y;
        }
        hidden
    }

    fn reference(&self, ids: &[i64], positions: &[i64]) -> BTreeMap<&'static str, Vec<f32>> {
        let a = "model.layers.0.self_attn";
        let d = "model.layers.1.linear_attn";
        let mut keys = Vec::new();
        let mut values = Vec::new();
        let mut history = vec![vec![0.; C]; K - 1];
        let mut matrix = [[[0.; L]; L]; 2];
        let mut hidden_states = Vec::new();
        let mut logits = Vec::new();
        for (&id, &pos) in ids.iter().zip(positions) {
            let row = id as usize * H;
            let x = self.values["model.embed_tokens.weight"][row..row + H].to_vec();
            let n = self.norm("model.layers.0.input_layernorm", &x, 1.);
            let q_gate = self.linear(&format!("{a}.q_proj"), &n);
            let mut k = self.norm(
                &format!("{a}.k_norm"),
                &self.linear(&format!("{a}.k_proj"), &n),
                1.,
            );
            rotate(&mut k, pos);
            keys.push(k);
            values.push(self.linear(&format!("{a}.v_proj"), &n));
            let mut attn = Vec::new();
            for qg in q_gate.chunks_exact(2 * D) {
                let mut q = self.norm(&format!("{a}.q_norm"), &qg[..D], 1.);
                rotate(&mut q, pos);
                let scores: Vec<_> = keys
                    .iter()
                    .map(|k| dot(&q, k) / (D as f32).sqrt())
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = weights.iter().sum();
                attn.extend((0..D).map(|j| {
                    let context = weights
                        .iter()
                        .zip(&values)
                        .map(|(w, v)| w * v[j])
                        .sum::<f32>();
                    context / sum * sigmoid(qg[D + j])
                }));
            }
            let x = self.ffn(0, x, self.linear(&format!("{a}.o_proj"), &attn));
            let n = self.norm("model.layers.1.input_layernorm", &x, 1.);
            history.push(self.linear(&format!("{d}.in_proj_qkv"), &n));
            let conv = &self.values[&format!("{d}.conv1d.weight")];
            let qkv = (0..C)
                .map(|c| {
                    silu(
                        history
                            .iter()
                            .enumerate()
                            .map(|(t, row)| row[c] * conv[c * K + t])
                            .sum(),
                    )
                })
                .collect::<Vec<_>>();
            history.remove(0);
            let (q, k) = (l2(&qkv[..L]), l2(&qkv[L..2 * L]));
            let b = self.linear(&format!("{d}.in_proj_b"), &n);
            let step = self.linear(&format!("{d}.in_proj_a"), &n);
            let z = self.linear(&format!("{d}.in_proj_z"), &n);
            let mut y = Vec::new();
            for (h, state) in matrix.iter_mut().enumerate() {
                let alpha = step[h] + self.values[&format!("{d}.dt_bias")][h];
                let rate = -self.values[&format!("{d}.A_log")][h].exp();
                let decay = (rate * alpha.exp().ln_1p()).exp();
                let mut attended = [0.; L];
                for (j, out) in attended.iter_mut().enumerate() {
                    let remembered: f32 = state.iter().zip(&k).map(|(r, k)| r[j] * decay * k).sum();
                    let delta = (qkv[(2 + h) * L + j] - remembered) * sigmoid(b[h]);
                    for (r, (&q, &k)) in state.iter_mut().zip(q.iter().zip(&k)) {
                        r[j] = r[j] * decay + k * delta;
                        *out += q * r[j] / (L as f32).sqrt();
                    }
                }
                let norm = self.norm(&format!("{d}.norm"), &attended, 0.);
                y.extend(
                    norm.into_iter()
                        .zip(&z[h * L..(h + 1) * L])
                        .map(|(x, &gate)| x * silu(gate)),
                );
            }
            let x = self.ffn(1, x, self.linear(&format!("{d}.out_proj"), &y));
            let x = self.norm("model.norm", &x, 1.);
            logits.extend(self.linear("lm_head", &x));
            hidden_states.extend(x);
        }
        BTreeMap::from([
            ("logits", logits),
            ("last_hidden_state", hidden_states),
            ("present.0.key", keys.into_iter().flatten().collect()),
            ("present.0.value", values.into_iter().flatten().collect()),
            (
                "present_state.1.gdn_conv",
                (0..C)
                    .flat_map(|c| history.iter().map(move |row| row[c]))
                    .collect(),
            ),
            (
                "present_state.1.gdn_recurrent",
                matrix.into_iter().flatten().flatten().collect(),
            ),
        ])
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn l2(x: &[f32]) -> Vec<f32> {
    let inv = (dot(x, x) + 1e-6).sqrt().recip();
    x.iter().map(|v| v * inv).collect()
}

fn rotate(x: &mut [f32], pos: i64) {
    let (sin, cos) = (pos as f32).sin_cos();
    (x[0], x[1]) = (x[0] * cos - x[1] * sin, x[1] * cos + x[0] * sin);
}

#[test]
fn qwen3_5_prefill_and_decode_match_scalar_hybrid_state() {
    let root = tempfile::tempdir().unwrap();
    let fixture = Fixture::new();
    let windows = write_checkpoint(root.path(), &config(), &fixture.tensors, true);
    let admission = Arc::new(Admission::default());
    let imported = import(root.path(), admission.clone());
    assert_original(&imported, &fixture.tensors, &windows, &admission, 2, false);
    let graph = imported.model.graph;
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(graph.nodes().values().all(|node| node.is_default_domain()));
    assert_eq!(imported.model.decoder.state_groups.len(), 2);
    assert!(imported.model.decoder.attention_mask_input.is_none());
    let mut native = session(graph, imported.weights, "none");
    let mut feedback = BTreeMap::from([
        (
            "past_key_values.0.key".to_owned(),
            Tensor::zeros(DataType::Float32, vec![1, 1, 0, D]).unwrap(),
        ),
        (
            "past_key_values.0.value".to_owned(),
            Tensor::zeros(DataType::Float32, vec![1, 1, 0, D]).unwrap(),
        ),
        (
            "past_state.1.gdn_conv".to_owned(),
            Tensor::zeros(DataType::Float32, vec![1, C, K - 1]).unwrap(),
        ),
        (
            "past_state.1.gdn_recurrent".to_owned(),
            Tensor::zeros(DataType::Float32, vec![1, 2, L, L]).unwrap(),
        ),
    ]);
    let ports: BTreeMap<_, _> = imported
        .model
        .decoder
        .state_groups
        .iter()
        .flat_map(|group| {
            group
                .ports
                .iter()
                .map(|p| (p.output.as_str(), p.input.clone()))
        })
        .collect();
    let ids = [1, 4, 2, 5, 3];
    let positions = [0, 3, 5, 6, 8];
    let mut before = 0;
    for after in [2, 3, 5] {
        let shape = [1, after - before];
        let input = Tensor::from_i64(&shape, &ids[before..after]).unwrap();
        let position = Tensor::from_i64(&shape, &positions[before..after]).unwrap();
        let mut feed = vec![("input_ids", &input), ("position_ids", &position)];
        feed.extend(
            feedback
                .iter()
                .map(|(name, tensor)| (name.as_str(), tensor)),
        );
        let names: Vec<_> = native.outputs().iter().map(|p| p.name.clone()).collect();
        let result = native.run(&feed).unwrap();
        let expected = fixture.reference(&ids[..after], &positions[..after]);
        assert_eq!(result.len(), expected.len());
        feedback.clear();
        for (name, tensor) in names.into_iter().zip(result) {
            let (start, shape) = match name.as_str() {
                "logits" => (before * V, vec![1, after - before, V]),
                "last_hidden_state" => (before * H, vec![1, after - before, H]),
                "present.0.key" | "present.0.value" => (0, vec![1, 1, after, D]),
                "present_state.1.gdn_conv" => (0, vec![1, C, K - 1]),
                "present_state.1.gdn_recurrent" => (0, vec![1, 2, L, L]),
                _ => panic!("unexpected Qwen3_5 output {name}"),
            };
            assert_eq!(tensor.dtype, DataType::Float32, "{name}");
            assert_eq!(tensor.shape, shape, "{name}");
            near(
                &tensor.to_vec_f32(),
                &expected[name.as_str()][start..],
                &name,
            );
            if let Some(input) = ports.get(name.as_str()) {
                feedback.insert(input.clone(), tensor);
            }
        }
        before = after;
    }
}

#[test]
fn qwen3_5_rejects_nontext_narrow_and_inconsistent_source() {
    let fixture = Fixture::new();
    for (field, invalid, diagnostic) in [
        (
            "architectures",
            json!(["Qwen3_5ForConditionalGeneration"]),
            "Qwen3_5ForCausalLM",
        ),
        ("mtp_num_hidden_layers", json!(1), "speculative/MTP heads"),
        ("dtype", json!("bfloat16"), "BF16/F16 projection"),
        (
            "layer_types",
            json!(["full_attention", "full_attention"]),
            "hybrid layer_types",
        ),
    ] {
        let root = tempfile::tempdir().unwrap();
        let mut cfg = config();
        cfg[field] = invalid;
        write_checkpoint(root.path(), &cfg, &fixture.tensors, false);
        reject(root.path(), diagnostic);
    }
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config();
    cfg["model_type"] = json!("qwen3_5");
    cfg["attention_bias"] = json!(false);
    write_checkpoint(root.path(), &cfg, &fixture.tensors, false);
    reject(root.path(), "bias geometry without extra components");
}

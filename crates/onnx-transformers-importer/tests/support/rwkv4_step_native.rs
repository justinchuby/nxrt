use super::{
    Admission, HIDDEN, INTERMEDIATE, LAYERS, POSITIONS, SourceTensor, VOCAB, Weights, add, norm,
    write_mapped_checkpoint,
};
use nxrt_metadata::{LiteralValue, ScalarValue, StateUpdate, TensorDimension};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_checkpoint, import_rwkv4_step_checkpoint};
use serde_json::json;
use std::{collections::BTreeMap, sync::Arc};

const EMBEDDING: &str = "rwkv.embeddings.weight";
const EPS: f32 = 3e-4;

fn fixture() -> Weights {
    let mut weights = Weights::new();
    let mut seed = 0xa2e3_3ca3u32;
    let mut parameter = |key: &str, dims: &[usize], center: f32| {
        let values = (0..dims.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                center + (seed >> 24) as f32 * (0.9 / 255.) - 0.45
            })
            .collect();
        weights.insert(
            key.to_owned(),
            SourceTensor {
                shape: dims.to_vec(),
                values,
            },
        );
    };
    parameter(EMBEDDING, &[VOCAB, HIDDEN], 0.);
    parameter("head.weight", &[VOCAB, HIDDEN], 0.);
    for stem in ["rwkv.blocks.0.pre_ln".into(), "rwkv.ln_out".into()]
        .into_iter()
        .chain(
            (0..LAYERS).flat_map(|i| ["ln1", "ln2"].map(|role| format!("rwkv.blocks.{i}.{role}"))),
        )
    {
        parameter(&format!("{stem}.weight"), &[HIDDEN], 1.);
        parameter(&format!("{stem}.bias"), &[HIDDEN], 0.);
    }
    for i in 0..LAYERS {
        let root = format!("rwkv.blocks.{i}");
        for role in ["key", "value", "receptance"] {
            parameter(
                &format!("{root}.attention.time_mix_{role}"),
                &[1, 1, HIDDEN],
                0.5,
            );
        }
        for role in ["key", "receptance"] {
            parameter(
                &format!("{root}.feed_forward.time_mix_{role}"),
                &[1, 1, HIDDEN],
                0.5,
            );
        }
        parameter(&format!("{root}.attention.time_first"), &[HIDDEN], 1.7);
        parameter(&format!("{root}.attention.time_decay"), &[HIDDEN], -0.5);
        for role in ["key", "value", "receptance", "output"] {
            parameter(
                &format!("{root}.attention.{role}.weight"),
                &[HIDDEN, HIDDEN],
                0.,
            );
        }
        for (role, shape) in [
            ("key", [INTERMEDIATE, HIDDEN]),
            ("value", [HIDDEN, INTERMEDIATE]),
            ("receptance", [HIDDEN, HIDDEN]),
        ] {
            parameter(&format!("{root}.feed_forward.{role}.weight"), &shape, 0.);
        }
    }
    weights
}

fn project(w: &Weights, role: &str, x: &[f32]) -> Vec<f32> {
    w[&format!("{role}.weight")]
        .values
        .chunks_exact(x.len())
        .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

struct LayerHistory {
    attention: Vec<f32>,
    channel: Vec<f32>,
    rows: Vec<(Vec<f32>, Vec<f32>)>,
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

fn reference(w: &Weights, ids: &[i64]) -> Vec<BTreeMap<String, Vec<f32>>> {
    let mut histories: Vec<_> = (0..LAYERS)
        .map(|_| LayerHistory {
            attention: vec![0.; HIDDEN],
            channel: vec![0.; HIDDEN],
            rows: Vec::new(),
        })
        .collect();
    ids.iter()
        .enumerate()
        .map(|(t, &id)| {
            let mut expected = BTreeMap::new();
            let embed = &w[EMBEDDING].values[id as usize * HIDDEN..][..HIDDEN];
            let mut hidden = norm(w, "rwkv.blocks.0.pre_ln", embed, EPS);
            for (i, history) in histories.iter_mut().enumerate() {
                let scope = format!("rwkv.blocks.{i}");
                let scaled = 0.5_f32.powi(i as i32);
                let mix = |stem: &str, role: &str, current: &[f32], prior: &[f32]| {
                    let f = &w[&format!("{stem}.time_mix_{role}")].values;
                    let x: Vec<_> = (0..HIDDEN)
                        .map(|j| current[j] * f[j] + prior[j] * (1. - f[j]))
                        .collect();
                    project(w, &format!("{stem}.{role}"), &x)
                };
                let attn = format!("{scope}.attention");
                let a = norm(w, &format!("{scope}.ln1"), &hidden, EPS);
                let k = mix(&attn, "key", &a, &history.attention);
                let v = mix(&attn, "value", &a, &history.attention);
                let r = mix(&attn, "receptance", &a, &history.attention);
                history.attention = a;
                history.rows.push((k, v));
                let first = &w[&format!("{attn}.time_first")].values;
                let decay = &w[&format!("{attn}.time_decay")].values;
                let mut attended = Vec::new();
                let mut acc = [Vec::new(), Vec::new(), Vec::new()];
                for j in 0..HIDDEN {
                    // Sum over all prior tokens directly instead of feeding the tested recurrence.
                    let d = f64::from(decay[j]).exp();
                    let retained = |p: usize| f64::from(history.rows[p].0[j]) - (t - p) as f64 * d;
                    let visible = |p| {
                        if p == t {
                            retained(p) + f64::from(first[j])
                        } else {
                            retained(p) + d
                        }
                    };
                    let sums = |score: &dyn Fn(usize) -> f64| {
                        let pivot = (0..=t).map(score).fold(f64::NEG_INFINITY, f64::max);
                        let (num, den) = (0..=t).fold((0., 0.), |(num, den), p| {
                            let coeff = (score(p) - pivot).exp();
                            (num + coeff * f64::from(history.rows[p].1[j]), den + coeff)
                        });
                        [num as f32, den as f32, pivot as f32]
                    };
                    let [num, den, _] = sums(&visible);
                    attended.push(sigmoid(r[j]) * num / den);
                    for (port, value) in acc.iter_mut().zip(sums(&retained)) {
                        port.push(value);
                    }
                }
                let branch: Vec<_> = project(w, &format!("{attn}.output"), &attended)
                    .into_iter()
                    .map(|v| v * scaled)
                    .collect();
                let residual = add(&hidden, &branch);
                let ff = format!("{scope}.feed_forward");
                let c = norm(w, &format!("{scope}.ln2"), &residual, EPS);
                let key: Vec<_> = mix(&ff, "key", &c, &history.channel)
                    .into_iter()
                    .map(|k| k.max(0.).powi(2))
                    .collect();
                let val = project(w, &format!("{ff}.value"), &key);
                let gate = mix(&ff, "receptance", &c, &history.channel);
                history.channel = c;
                hidden = residual
                    .into_iter()
                    .zip(val)
                    .zip(gate)
                    .map(|((h, v), r)| 0.5 * (h + v * scaled * sigmoid(r)))
                    .collect();
                let shift = history
                    .attention
                    .iter()
                    .chain(&history.channel)
                    .copied()
                    .collect();
                expected.insert(format!("present_state.{i}.rwkv_shift"), shift);
                for (name, value) in ["numerator", "denominator", "log_magnitude"]
                    .into_iter()
                    .zip(acc)
                {
                    expected.insert(format!("present_state.{i}.{name}"), value);
                }
            }
            let hidden = norm(w, "rwkv.ln_out", &hidden, 1e-5);
            expected.insert("logits".into(), project(w, "head", &hidden));
            expected.insert("last_hidden_state".into(), hidden);
            expected
        })
        .collect()
}

#[test]
fn rwkv4_step_matches_original_logits_and_all_recurrent_successors() {
    let root = tempfile::tempdir().unwrap();
    let source = fixture();
    let config = json!({
        "model_type":"rwkv", "architectures":["RwkvForCausalLM"], "dtype":"float32",
        "hidden_size":HIDDEN, "intermediate_size":INTERMEDIATE, "num_hidden_layers":LAYERS,
        "vocab_size":VOCAB, "context_length":POSITIONS, "rescale_every":1,
        "layer_norm_epsilon":EPS, "activation_function":"gelu", "n_positions":512,
    });
    write_mapped_checkpoint(root.path(), &source, &config, |n| Some(n.into()), &[]);
    let Err(err) = import_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
    else {
        panic!("one-token RWKV4 must not be presented as a general prefill decoder");
    };
    assert!(format!("{err:#}").contains("use import_rwkv4_step_checkpoint"));
    let imported =
        import_rwkv4_step_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    let graph = &imported.model.graph;
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(graph.nodes().values().all(|n| n.is_default_domain()));
    let [group] = imported.model.decoder.state_groups.as_slice() else {
        panic!("one transactional recurrent group for the complete step");
    };
    assert_eq!(group.update, Some(StateUpdate::Replace));
    assert_eq!(group.ports.len(), LAYERS * 4);
    let weight = imported
        .weights
        .named_initializer("rwkv.blocks.1.attention.output.weight")
        .unwrap();
    assert!(
        imported
            .weights
            .external_mmap_provenance(weight.weight())
            .is_some()
    );

    let ids = [2, 0, 3, 1];
    let expected = reference(&source, &ids);
    for optimization in ["none", "all"] {
        let mut session = InferenceSession::builder()
            .model_graph(graph.clone(), imported.weights.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", optimization)
            .build()
            .unwrap();
        let mut state: Vec<_> = group
            .ports
            .iter()
            .map(|port| {
                let init = port.initializer.as_ref().unwrap();
                let LiteralValue::Scalar(ScalarValue::Float(value)) = init.value else {
                    panic!("expected a scalar Float32 seed for {}", port.input);
                };
                let magnitude = port.input.ends_with(".log_magnitude");
                assert_eq!(value as f32, if magnitude { -1e30 } else { 0. });
                let shape = init
                    .contract
                    .shape
                    .iter()
                    .map(|d| {
                        let TensorDimension::Fixed(size) = d else {
                            panic!("expected fixed recurrent geometry")
                        };
                        usize::try_from(*size).unwrap()
                    })
                    .collect::<Vec<_>>();
                let expected_slots = if port.input.ends_with(".rwkv_shift") {
                    2
                } else {
                    1
                };
                assert_eq!(shape, [1, expected_slots, HIDDEN]);
                Tensor::from_f32(&shape, &vec![value as f32; shape.iter().product()]).unwrap()
            })
            .collect();
        for (i, id) in ids.into_iter().enumerate() {
            let token = Tensor::from_i64(&[1, 1], &[id]).unwrap();
            let inputs: Vec<_> = std::iter::once(("input_ids", &token))
                .chain(
                    group
                        .ports
                        .iter()
                        .zip(&state)
                        .map(|(port, value)| (port.input.as_str(), value)),
                )
                .collect();
            let outputs = session.run(&inputs).unwrap();
            assert_eq!(outputs.len(), expected[i].len());
            let named: BTreeMap<_, _> = session
                .outputs()
                .iter()
                .map(|p| p.name.as_str())
                .zip(outputs)
                .collect();
            for (&name, tensor) in &named {
                let actual = tensor.to_vec_f32();
                let wanted = &expected[i][name];
                assert_eq!(actual.len(), wanted.len(), "{name}");
                for (a, &b) in actual.into_iter().zip(wanted) {
                    assert!(
                        (a - b).abs() < 5e-5,
                        "{optimization} step {i} {name}: {a} != {b}"
                    );
                }
            }
            state = group
                .ports
                .iter()
                .map(|p| named[p.output.as_str()].clone())
                .collect();
        }
    }
}

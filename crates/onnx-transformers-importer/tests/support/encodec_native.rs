use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_encodec_decoder_checkpoint};
use serde_json::{Value, json};
use std::{fs, num::NonZeroUsize, sync::Arc};

const WIDTH: usize = 3;
const INITIAL: usize = 8;
const VOCAB: usize = 4;
const STRIDES: [usize; 2] = [2, 3];
const QUANTIZERS: NonZeroUsize = NonZeroUsize::new(2).unwrap();
type Rows = Vec<Vec<f32>>;

fn config(reflect: bool, shortcut: bool) -> Value {
    json!({
        "model_type":"encodec", "architectures":["EncodecModel"], "torch_dtype":"float32",
        "hidden_size":WIDTH, "codebook_size":VOCAB, "sampling_rate":24000, "num_filters":2,
        "upsampling_ratios":STRIDES, "kernel_size":5, "last_kernel_size":3,
        "residual_kernel_size":3, "dilation_growth_rate":2, "num_residual_layers":2,
        "pad_mode":if reflect { "reflect" } else { "constant" },
        "use_conv_shortcut":shortcut, "trim_right_ratio":0.25,
    })
}

fn names(stem: &str, legacy: bool) -> (String, String) {
    if legacy {
        (format!("{stem}.weight_g"), format!("{stem}.weight_v"))
    } else {
        (
            format!("{stem}.parametrizations.weight.original0"),
            format!("{stem}.parametrizations.weight.original1"),
        )
    }
}

fn fixture(legacy: bool, shortcut: bool) -> Weights {
    let mut weights = Weights::new();
    let mut seed = 0x3c15_a4d9u32;
    let mut put = |name, shape: Vec<usize>, center| {
        let values = (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                center + (seed >> 24) as f32 * (0.6 / 255.) - 0.3
            })
            .collect();
        weights.insert(name, SourceTensor { shape, values });
    };
    for i in 0..3 {
        put(
            format!("quantizer.layers.{i}.codebook.embed"),
            vec![VOCAB, WIDTH],
            0.,
        );
    }
    for i in 0..2 {
        for part in ["ih", "hh"] {
            put(
                format!("decoder.layers.1.lstm.weight_{part}_l{i}"),
                vec![4 * INITIAL, INITIAL],
                0.,
            );
            put(
                format!("decoder.layers.1.lstm.bias_{part}_l{i}"),
                vec![4 * INITIAL],
                0.,
            );
        }
    }
    let mut conv = |stem: &str, shape: [usize; 3], out| {
        let (g, v) = names(stem, legacy);
        put(g, vec![shape[0], 1, 1], 0.8);
        put(v, shape.to_vec(), 0.);
        put(format!("{stem}.bias"), vec![out], 0.);
    };
    conv("decoder.layers.0.conv", [INITIAL, WIDTH, 5], INITIAL);
    let mut layer = 2;
    let mut channels = INITIAL;
    for stride in STRIDES {
        let out = channels / 2;
        conv(
            &format!("decoder.layers.{}.conv", layer + 1),
            [channels, out, 2 * stride],
            out,
        );
        for i in 0..2 {
            let stem = format!("decoder.layers.{}", layer + 2 + i);
            conv(&format!("{stem}.block.1.conv"), [out / 2, out, 3], out / 2);
            conv(&format!("{stem}.block.3.conv"), [out, out / 2, 1], out);
            if shortcut {
                conv(&format!("{stem}.shortcut.conv"), [out, out, 1], out);
            }
        }
        channels = out;
        layer += 4;
    }
    conv(
        &format!("decoder.layers.{}.conv", layer + 1),
        [1, channels, 3],
        1,
    );
    weights
}

fn weight(w: &Weights, stem: &str, legacy: bool) -> (Vec<f32>, [usize; 3]) {
    let (g, v) = names(stem, legacy);
    let direction = &w[&v];
    let shape: [usize; 3] = direction.shape.as_slice().try_into().unwrap();
    let values = direction
        .values
        .chunks_exact(shape[1] * shape[2])
        .zip(&w[&g].values)
        .flat_map(|(row, &g)| {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            row.iter().map(move |x| g * x / norm)
        })
        .collect();
    (values, shape)
}

fn causal(
    w: &Weights,
    stem: &str,
    x: &[Vec<f32>],
    dilation: usize,
    legacy: bool,
    reflect: bool,
) -> Rows {
    let (kernel, [out, input, taps]) = weight(w, stem, legacy);
    let left = ((taps - 1) * dilation) as isize;
    let bias = &w[&format!("{stem}.bias")].values;
    (0..x.len())
        .map(|t| {
            (0..out)
                .map(|o| {
                    let mut value = bias[o];
                    for i in 0..input {
                        for k in 0..taps {
                            let pos = (t + k * dilation) as isize - left;
                            let row = if reflect {
                                Some(pos.unsigned_abs())
                            } else {
                                usize::try_from(pos).ok()
                            };
                            if let Some(frame) = row.and_then(|j| x.get(j)) {
                                value += frame[i] * kernel[(o * input + i) * taps + k];
                            }
                        }
                    }
                    value
                })
                .collect()
        })
        .collect()
}

fn lstm(w: &Weights, x: &[Vec<f32>], layer: usize) -> Rows {
    let base = "decoder.layers.1.lstm";
    let iw = &w[&format!("{base}.weight_ih_l{layer}")].values;
    let hw = &w[&format!("{base}.weight_hh_l{layer}")].values;
    let ib = &w[&format!("{base}.bias_ih_l{layer}")].values;
    let hb = &w[&format!("{base}.bias_hh_l{layer}")].values;
    let (mut h, mut c) = ([0.; INITIAL], [0.; INITIAL]);
    let sigmoid = |v: f32| 1. / (1. + (-v).exp());
    x.iter()
        .map(|row| {
            let mut gates = [0.; 4 * INITIAL];
            for (i, dst) in gates.iter_mut().enumerate() {
                let span = i * INITIAL..(i + 1) * INITIAL;
                *dst = row
                    .iter()
                    .zip(&iw[span.clone()])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    + ib[i]
                    + h.iter().zip(&hw[span]).map(|(a, b)| a * b).sum::<f32>()
                    + hb[i];
            }
            for (i, h) in h.iter_mut().enumerate() {
                c[i] = sigmoid(gates[INITIAL + i]) * c[i]
                    + sigmoid(gates[i]) * gates[2 * INITIAL + i].tanh();
                *h = sigmoid(gates[3 * INITIAL + i]) * c[i].tanh();
            }
            h.to_vec()
        })
        .collect()
}

fn elu(mut x: Rows) -> Rows {
    x.iter_mut()
        .flatten()
        .filter(|x| **x < 0.)
        .for_each(|x| *x = x.exp_m1());
    x
}

fn upsample(w: &Weights, stem: &str, x: &[Vec<f32>], stride: usize, legacy: bool) -> Rows {
    let (kernel, [out_in, out, taps]) = weight(w, stem, legacy);
    let bias = &w[&format!("{stem}.bias")].values;
    let mut full = vec![bias.clone(); (x.len() - 1) * stride + taps];
    for (t, row) in x.iter().enumerate() {
        for (i, &v) in row.iter().enumerate().take(out_in) {
            for (k, frame) in full[t * stride..][..taps].iter_mut().enumerate() {
                for (o, sample) in frame.iter_mut().enumerate() {
                    *sample += v * kernel[(i * out + o) * taps + k];
                }
            }
        }
    }
    full[stride - 1..full.len() - 1].to_vec()
}

fn reference(w: &Weights, codes: &[i64], frames: usize, reflect: bool, shortcut: bool) -> Vec<f32> {
    let embeddings: Rows = (0..frames)
        .map(|t| {
            (0..WIDTH)
                .map(|c| {
                    (0..QUANTIZERS.get())
                        .map(|q| {
                            w[&format!("quantizer.layers.{q}.codebook.embed")].values
                                [codes[q * frames + t] as usize * WIDTH + c]
                        })
                        .sum()
                })
                .collect()
        })
        .collect();
    let x = causal(w, "decoder.layers.0.conv", &embeddings, 1, reflect, reflect);
    let first = lstm(w, &x, 0);
    let mut y = lstm(w, &first, 1);
    y.iter_mut()
        .flatten()
        .zip(x.into_iter().flatten())
        .for_each(|(a, b)| *a += b);
    let mut layer = 2;
    for stride in STRIDES {
        y = upsample(
            w,
            &format!("decoder.layers.{}.conv", layer + 1),
            &elu(y),
            stride,
            reflect,
        );
        for i in 0..2 {
            let stem = format!("decoder.layers.{}", layer + 2 + i);
            let hidden = causal(
                w,
                &format!("{stem}.block.1.conv"),
                &elu(y.clone()),
                i + 1,
                reflect,
                reflect,
            );
            let hidden = causal(
                w,
                &format!("{stem}.block.3.conv"),
                &elu(hidden),
                1,
                reflect,
                reflect,
            );
            if shortcut {
                y = causal(w, &format!("{stem}.shortcut.conv"), &y, 1, reflect, reflect);
            }
            y.iter_mut()
                .flatten()
                .zip(hidden.into_iter().flatten())
                .for_each(|(a, b)| *a += b);
        }
        layer += 4;
    }
    causal(
        w,
        &format!("decoder.layers.{}.conv", layer + 1),
        &elu(y),
        1,
        reflect,
        reflect,
    )
    .into_iter()
    .map(|row| row[0])
    .collect()
}

#[test]
fn encodec_decoder_matches_per_chunk_rvq_lstm_and_causal_synthesis() {
    for (reflect, shortcut) in [(true, true), (false, false)] {
        let root = tempfile::tempdir().unwrap();
        let w = fixture(reflect, shortcut);
        write_mapped_checkpoint(
            root.path(),
            &w,
            &config(reflect, shortcut),
            |name| Some(name.into()),
            &[
                ("encoder.layers.0.conv.bias", &[1], &[0.1]),
                ("quantizer.layers.0.codebook.cluster_size", &[4], &[1.; 4]),
            ],
        );
        let model = import_encodec_decoder_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            QUANTIZERS,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(
            (
                model.codebook_size,
                model.hop_length,
                model.sampling_rate,
                model.audio_channels
            ),
            (VOCAB, 6, 24000, 1)
        );
        assert_eq!(model.graph.opset_import(""), Some(29));
        assert!(
            model
                .graph
                .nodes()
                .values()
                .all(|node| node.is_default_domain())
        );
        for key in [
            "encoder.layers.0.conv.bias",
            "quantizer.layers.2.codebook.embed",
            "quantizer.layers.0.codebook.cluster_size",
        ] {
            assert!(model.weights.named_initializer(key).is_none());
        }
        let file = fs::read(root.path().join("model.safetensors")).unwrap();
        let data = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&file[8..data]).unwrap();
        for key in [
            "decoder.layers.1.lstm.weight_ih_l1",
            "quantizer.layers.0.codebook.embed",
        ] {
            let weight = model.weights.named_initializer(key).unwrap();
            let (_, offset, len) = model
                .weights
                .external_mmap_provenance(weight.weight())
                .unwrap();
            let range = &header[key]["data_offsets"];
            let from = data + range[0].as_u64().unwrap() as usize;
            let to = data + range[1].as_u64().unwrap() as usize;
            assert_eq!((offset, len), (from, to - from));
            assert_eq!(
                model.weights.bytes(weight.weight()).unwrap(),
                &file[from..to]
            );
        }
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(model.graph.clone(), model.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            assert_eq!(session.outputs()[0].name, "audio_values");
            for frames in [1, 5, 1] {
                let codes: Vec<_> = (0..2 * QUANTIZERS.get() * frames)
                    .map(|i| ((i * 3 + i / 3) % VOCAB) as i64)
                    .collect();
                let input = Tensor::from_i64(&[2, QUANTIZERS.get(), frames], &codes).unwrap();
                let actual = session.run(&[("audio_codes", &input)]).unwrap();
                assert_eq!(actual[0].shape, [2, 1, frames * 6]);
                let expected: Vec<_> = codes
                    .chunks_exact(QUANTIZERS.get() * frames)
                    .flat_map(|codes| reference(&w, codes, frames, reflect, shortcut))
                    .collect();
                let values = actual[0].to_vec_f32();
                assert_eq!(values.len(), expected.len());
                for (i, (&a, &b)) in values.iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{reflect} {opt} {frames} [{i}]: Native={a} scalar={b}"
                    );
                }
            }
            let invalid = Tensor::from_i64(&[1, 2, 1], &[-1, 0]).unwrap();
            assert!(session.run(&[("audio_codes", &invalid)]).is_err());
        }
    }
}

#[test]
fn encodec_decoder_rejects_more_quantizers_than_the_checkpoint_declares() {
    let root = tempfile::tempdir().unwrap();
    fs::write(
        root.path().join("config.json"),
        config(true, true).to_string(),
    )
    .unwrap();
    let Err(err) = import_encodec_decoder_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        NonZeroUsize::new(4).unwrap(),
    ) else {
        panic!("this configuration declares only three original codebooks");
    };
    assert!(format!("{err:#}").contains("declares 3"), "{err:#}");
}

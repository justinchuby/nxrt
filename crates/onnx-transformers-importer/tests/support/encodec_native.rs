use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_session::{InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_encodec_decoder_checkpoint, import_encodec_encoder_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, num::NonZeroUsize, sync::Arc};

const WIDTH: usize = 3;
const INITIAL: usize = 8;
const VOCAB: usize = 4;
const STRIDES: [usize; 2] = [2, 3];
const QUANTIZERS: NonZeroUsize = NonZeroUsize::new(2).unwrap();
type Rows = Vec<Vec<f32>>;

#[derive(Clone, Copy)]
struct Layout {
    reflect: bool,
    shortcut: bool,
    stereo: bool,
}

fn config(layout: Layout) -> Value {
    json!({
        "model_type":"encodec", "architectures":["EncodecModel"], "torch_dtype":"float32",
        "hidden_size":WIDTH, "codebook_size":VOCAB,
        "sampling_rate":if layout.stereo { 48000 } else { 24000 },
        "audio_channels":if layout.stereo { 2 } else { 1 },
        "target_bandwidths":if layout.stereo { vec![16., 32., 48.] } else { vec![8., 16., 24.] },
        "norm_type":if layout.stereo { "time_group_norm" } else { "weight_norm" },
        "normalize":layout.stereo, "use_causal_conv":!layout.stereo,
        "num_filters":2, "upsampling_ratios":STRIDES,
        "kernel_size":if layout.stereo { 4 } else { 5 }, "last_kernel_size":3,
        "residual_kernel_size":3, "dilation_growth_rate":2, "num_residual_layers":2,
        "pad_mode":if layout.reflect { "reflect" } else { "constant" },
        "use_conv_shortcut":layout.shortcut, "trim_right_ratio":if layout.stereo { 1. } else { 0.25 },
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

fn fixture(layout: Layout) -> Weights {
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
    for lstm in ["decoder.layers.1.lstm", "encoder.layers.9.lstm"] {
        for i in 0..2 {
            for part in ["ih", "hh"] {
                put(
                    format!("{lstm}.weight_{part}_l{i}"),
                    vec![4 * INITIAL, INITIAL],
                    0.,
                );
                put(format!("{lstm}.bias_{part}_l{i}"), vec![4 * INITIAL], 0.);
            }
        }
    }
    let mut conv = |stem: &str, shape: [usize; 3], out| {
        if layout.stereo {
            let norm = stem.strip_suffix(".conv").unwrap();
            put(format!("{stem}.weight"), shape.to_vec(), 0.);
            put(format!("{norm}.norm.weight"), vec![out], 0.9);
            put(format!("{norm}.norm.bias"), vec![out], 0.);
        } else {
            let (g, v) = names(stem, layout.reflect);
            put(g, vec![shape[0], 1, 1], 0.8);
            put(v, shape.to_vec(), 0.);
        }
        put(format!("{stem}.bias"), vec![out], 0.);
    };
    conv(
        "decoder.layers.0.conv",
        [INITIAL, WIDTH, if layout.stereo { 4 } else { 5 }],
        INITIAL,
    );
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
            if layout.shortcut {
                conv(&format!("{stem}.shortcut.conv"), [out, out, 1], out);
            }
        }
        channels = out;
        layer += 4;
    }
    let output = if layout.stereo { 2 } else { 1 };
    conv(
        &format!("decoder.layers.{}.conv", layer + 1),
        [output, channels, 3],
        output,
    );
    conv(
        "encoder.layers.0.conv",
        [2, output, if layout.stereo { 4 } else { 5 }],
        2,
    );
    let mut channels = 2;
    let mut layer = 1;
    for stride in STRIDES.into_iter().rev() {
        for i in 0..2 {
            let stem = format!("encoder.layers.{}", layer + i);
            conv(
                &format!("{stem}.block.1.conv"),
                [channels / 2, channels, 3],
                channels / 2,
            );
            conv(
                &format!("{stem}.block.3.conv"),
                [channels, channels / 2, 1],
                channels,
            );
            if layout.shortcut {
                conv(
                    &format!("{stem}.shortcut.conv"),
                    [channels, channels, 1],
                    channels,
                );
            }
        }
        conv(
            &format!("encoder.layers.{}.conv", layer + 3),
            [2 * channels, channels, 2 * stride],
            2 * channels,
        );
        channels *= 2;
        layer += 4;
    }
    conv(
        &format!("encoder.layers.{}.conv", layer + 2),
        [WIDTH, channels, 3],
        WIDTH,
    );
    weights
}

fn weight(w: &Weights, stem: &str, layout: Layout) -> (Vec<f32>, [usize; 3]) {
    if layout.stereo {
        let weight = &w[&format!("{stem}.weight")];
        return (
            weight.values.clone(),
            weight.shape.as_slice().try_into().unwrap(),
        );
    }
    let (g, v) = names(stem, layout.reflect);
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

fn normalize(w: &Weights, stem: &str, mut rows: Rows, layout: Layout) -> Rows {
    if layout.stereo {
        let stem = stem.strip_suffix(".conv").unwrap();
        let scale = &w[&format!("{stem}.norm.weight")].values;
        let shift = &w[&format!("{stem}.norm.bias")].values;
        let count = (rows.len() * scale.len()) as f32;
        let mean = rows.iter().flatten().sum::<f32>() / count;
        let variance = rows
            .iter()
            .flatten()
            .map(|x| (x - mean).powi(2))
            .sum::<f32>()
            / count;
        let denominator = (variance + 1e-5).sqrt();
        for row in &mut rows {
            for (i, value) in row.iter_mut().enumerate() {
                *value = (*value - mean) / denominator * scale[i] + shift[i];
            }
        }
    }
    rows
}

fn convolution(
    w: &Weights,
    stem: &str,
    x: &[Vec<f32>],
    dilation: usize,
    stride: usize,
    layout: Layout,
) -> Rows {
    let (kernel, [out, input, taps]) = weight(w, stem, layout);
    let total = (taps - 1) * dilation + 1 - stride;
    let right = if layout.stereo { total / 2 } else { 0 };
    let left = total - right;
    let right = right + (stride - x.len() % stride) % stride;
    let reflection_extent = x.len().max(left.max(right) + 1) as isize;
    let bias = &w[&format!("{stem}.bias")].values;
    let y = (0..x.len().div_ceil(stride))
        .map(|t| {
            (0..out)
                .map(|o| {
                    let mut value = bias[o];
                    for i in 0..input {
                        for k in 0..taps {
                            let pos = (t * stride + k * dilation) as isize - left as isize;
                            let row = if layout.reflect && pos >= reflection_extent {
                                Some((2 * reflection_extent - 2 - pos) as usize)
                            } else if layout.reflect {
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
        .collect();
    normalize(w, stem, y, layout)
}

fn lstm(w: &Weights, x: &[Vec<f32>], base: &str, layer: usize) -> Rows {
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

fn upsample(w: &Weights, stem: &str, x: &[Vec<f32>], stride: usize, layout: Layout) -> Rows {
    let (kernel, [out_in, out, taps]) = weight(w, stem, layout);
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
    let full = normalize(w, stem, full, layout);
    full[stride - 1..full.len() - 1].to_vec()
}

fn reference(w: &Weights, codes: &[i64], frames: usize, layout: Layout, scale: f32) -> Vec<f32> {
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
    let x = convolution(w, "decoder.layers.0.conv", &embeddings, 1, 1, layout);
    let first = lstm(w, &x, "decoder.layers.1.lstm", 0);
    let mut y = lstm(w, &first, "decoder.layers.1.lstm", 1);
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
            layout,
        );
        for i in 0..2 {
            let stem = format!("decoder.layers.{}", layer + 2 + i);
            let hidden = convolution(
                w,
                &format!("{stem}.block.1.conv"),
                &elu(y.clone()),
                i + 1,
                1,
                layout,
            );
            let hidden = convolution(
                w,
                &format!("{stem}.block.3.conv"),
                &elu(hidden),
                1,
                1,
                layout,
            );
            if layout.shortcut {
                y = convolution(w, &format!("{stem}.shortcut.conv"), &y, 1, 1, layout);
            }
            y.iter_mut()
                .flatten()
                .zip(hidden.into_iter().flatten())
                .for_each(|(a, b)| *a += b);
        }
        layer += 4;
    }
    let waveform = convolution(
        w,
        &format!("decoder.layers.{}.conv", layer + 1),
        &elu(y),
        1,
        1,
        layout,
    );
    (0..waveform[0].len())
        .flat_map(|i| waveform.iter().map(move |row| row[i] * scale))
        .collect()
}

#[test]
fn encodec_decoder_matches_per_chunk_rvq_lstm_and_synthesis() {
    for layout in [
        Layout {
            reflect: true,
            shortcut: true,
            stereo: false,
        },
        Layout {
            reflect: false,
            shortcut: false,
            stereo: false,
        },
        Layout {
            reflect: true,
            shortcut: true,
            stereo: true,
        },
    ] {
        let root = tempfile::tempdir().unwrap();
        let w = fixture(layout);
        write_mapped_checkpoint(
            root.path(),
            &w,
            &config(layout),
            |name| Some(name.into()),
            &[("quantizer.layers.0.codebook.cluster_size", &[4], &[1.; 4])],
        );
        let model = import_encodec_decoder_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            QUANTIZERS,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let (rate, channels) = if layout.stereo {
            (48000, 2)
        } else {
            (24000, 1)
        };
        assert_eq!(
            (
                model.codebook_size,
                model.hop_length,
                model.sampling_rate,
                model.audio_channels
            ),
            (VOCAB, 6, rate, channels)
        );
        assert_eq!(model.requires_audio_scale, layout.stereo);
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
        let mut original_weights = vec![
            "decoder.layers.1.lstm.weight_ih_l1",
            "quantizer.layers.0.codebook.embed",
        ];
        if layout.stereo {
            original_weights.push("decoder.layers.3.norm.weight");
        }
        for key in original_weights {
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
        let scales = if layout.stereo {
            [0.83, 1.31]
        } else {
            [1., 1.]
        };
        let scale = Tensor::from_f32(&[2, 1], &scales).unwrap();
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(
                    super::quality::checked(model.graph.clone()),
                    model.weights.clone(),
                )
                .execution_provider(crate::cpu_for_test(opt))
                .build()
                .unwrap();
            assert_eq!(session.outputs()[0].name, "audio_values");
            for frames in [1, 5, 1] {
                let codes: Vec<_> = (0..2 * QUANTIZERS.get() * frames)
                    .map(|i| ((i * 3 + i / 3) % VOCAB) as i64)
                    .collect();
                let input = Tensor::from_i64(&[2, QUANTIZERS.get(), frames], &codes).unwrap();
                let mut feeds = vec![("audio_codes", &input)];
                if layout.stereo {
                    feeds.push(("audio_scale", &scale));
                }
                let actual = session.run(&feeds).unwrap();
                assert_eq!(actual[0].shape, [2, channels, frames * 6]);
                let expected: Vec<_> = codes
                    .chunks_exact(QUANTIZERS.get() * frames)
                    .zip(scales)
                    .flat_map(|(codes, scale)| reference(&w, codes, frames, layout, scale))
                    .collect();
                let values = actual[0].to_vec_f32();
                assert_eq!(values.len(), expected.len());
                for (i, (&a, &b)) in values.iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "stereo={} reflect={} {opt} {frames} [{i}]: Native={a} scalar={b}",
                        layout.stereo,
                        layout.reflect,
                    );
                }
            }
            let invalid = Tensor::from_i64(&[1, 2, 1], &[-1, 0]).unwrap();
            if layout.stereo {
                let scale = Tensor::from_f32(&[1, 1], &[1.]).unwrap();
                assert!(
                    session
                        .run(&[("audio_codes", &invalid), ("audio_scale", &scale)])
                        .is_err()
                );
            } else {
                assert!(session.run(&[("audio_codes", &invalid)]).is_err());
            }
        }
    }
}

#[test]
fn encodec_decoder_rejects_more_quantizers_than_the_checkpoint_declares() {
    let root = tempfile::tempdir().unwrap();
    fs::write(
        root.path().join("config.json"),
        config(Layout {
            reflect: true,
            shortcut: true,
            stereo: false,
        })
        .to_string(),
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

#[test]
fn encodec_decoder_rejects_causal_trim_override_for_centered_convolution() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config(Layout {
        reflect: true,
        shortcut: true,
        stereo: true,
    });
    cfg["trim_right_ratio"] = json!(0.25);
    fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
    let Err(err) = import_encodec_decoder_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        QUANTIZERS,
    ) else {
        panic!("source centered convolution does not allow an asymmetric causal trim override");
    };
    assert!(
        format!("{err:#}").contains("noncausal EnCodec requires"),
        "{err:#}"
    );
}

fn reference_encoder(
    w: &Weights,
    input: &[f32],
    samples: usize,
    layout: Layout,
    q: usize,
) -> (Vec<i64>, f32) {
    let channels = if layout.stereo { 2 } else { 1 };
    let mut x: Rows = (0..samples)
        .map(|i| (0..channels).map(|c| input[c * samples + i]).collect())
        .collect();
    let scale = if layout.stereo {
        let energy: f32 = x
            .iter()
            .map(|row| (row.iter().sum::<f32>() / channels as f32).powi(2))
            .sum();
        let scale = (energy / samples as f32).sqrt() + 1e-8;
        x.iter_mut().flatten().for_each(|v| *v /= scale);
        scale
    } else {
        1.
    };
    let mut x = convolution(w, "encoder.layers.0.conv", &x, 1, 1, layout);
    let mut layer = 1;
    for stride in STRIDES.into_iter().rev() {
        for i in 0..2 {
            let stem = format!("encoder.layers.{}", layer + i);
            let y = convolution(
                w,
                &format!("{stem}.block.1.conv"),
                &elu(x.clone()),
                i + 1,
                1,
                layout,
            );
            let y = convolution(w, &format!("{stem}.block.3.conv"), &elu(y), 1, 1, layout);
            if layout.shortcut {
                x = convolution(w, &format!("{stem}.shortcut.conv"), &x, 1, 1, layout);
            }
            x.iter_mut()
                .flatten()
                .zip(y.into_iter().flatten())
                .for_each(|(a, b)| *a += b);
        }
        x = convolution(
            w,
            &format!("encoder.layers.{}.conv", layer + 3),
            &elu(x),
            1,
            stride,
            layout,
        );
        layer += 4;
    }
    let prefix = format!("encoder.layers.{layer}.lstm");
    let first = lstm(w, &x, &prefix, 0);
    let mut y = lstm(w, &first, &prefix, 1);
    y.iter_mut()
        .flatten()
        .zip(x.into_iter().flatten())
        .for_each(|(a, b)| *a += b);
    let mut residual = convolution(
        w,
        &format!("encoder.layers.{}.conv", layer + 2),
        &elu(y),
        1,
        1,
        layout,
    );
    let mut codes = Vec::new();
    for book in 0..q {
        let rows: Vec<_> = w[&format!("quantizer.layers.{book}.codebook.embed")]
            .values
            .chunks_exact(WIDTH)
            .collect();
        for frame in &mut residual {
            let mut selected = 0;
            let mut lowest = f32::INFINITY;
            for (i, row) in rows.iter().enumerate() {
                let distance = frame
                    .iter()
                    .zip(*row)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f32>();
                if distance < lowest {
                    lowest = distance;
                    selected = i;
                }
            }
            codes.push(selected as i64);
            frame
                .iter_mut()
                .zip(rows[selected])
                .for_each(|(a, b)| *a -= b);
        }
    }
    (codes, scale)
}

#[test]
fn encodec_encoder_uses_exact_strided_padding_and_source_residual_codebooks() {
    for stereo in [false, true] {
        let layout = Layout {
            reflect: true,
            shortcut: true,
            stereo,
        };
        let root = tempfile::tempdir().unwrap();
        let mut cfg = config(layout);
        if stereo {
            cfg["chunk_length_s"] = json!(0.001);
            cfg["overlap"] = json!(0.25);
        }
        let mut w = fixture(layout);
        if stereo {
            // Equal distances in the first table must select the first row.
            let table = &mut w
                .get_mut("quantizer.layers.0.codebook.embed")
                .unwrap()
                .values;
            let first = table[..WIDTH].to_vec();
            for row in table.chunks_exact_mut(WIDTH) {
                row.copy_from_slice(&first);
            }
        }
        write_mapped_checkpoint(root.path(), &w, &cfg, |name| Some(name.into()), &[]);
        let model = import_encodec_encoder_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            stereo.then_some(32.),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let (channels, books) = if stereo { (2, 2) } else { (1, 1) };
        assert_eq!(
            (
                model.audio_channels,
                model.codebooks.get(),
                model.hop_length
            ),
            (channels, books, 6)
        );
        assert_eq!(model.returns_audio_scale, stereo);
        assert_eq!(
            model.chunking.as_ref().map(|c| (c.samples, c.stride)),
            stereo.then_some((48, 36))
        );
        assert_eq!(model.graph.opset_import(""), Some(29));
        assert!(
            model
                .graph
                .nodes()
                .values()
                .all(|node| node.is_default_domain())
        );
        assert!(
            model
                .weights
                .named_initializer("decoder.layers.0.conv.bias")
                .is_none()
        );
        assert!(
            model
                .weights
                .named_initializer("quantizer.layers.2.codebook.embed")
                .is_none()
        );
        let file = fs::read(root.path().join("model.safetensors")).unwrap();
        let start = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&file[8..start]).unwrap();
        for key in [
            "encoder.layers.9.lstm.weight_ih_l1",
            "quantizer.layers.0.codebook.embed",
        ] {
            let weight = model.weights.named_initializer(key).unwrap();
            let (_, offset, len) = model
                .weights
                .external_mmap_provenance(weight.weight())
                .unwrap();
            let range = &header[key]["data_offsets"];
            let from = start + range[0].as_u64().unwrap() as usize;
            let to = start + range[1].as_u64().unwrap() as usize;
            assert_eq!((offset, len), (from, to - from));
            assert_eq!(
                model.weights.bytes(weight.weight()).unwrap(),
                &file[from..to]
            );
        }
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(
                    super::quality::checked(model.graph.clone()),
                    model.weights.clone(),
                )
                .execution_provider(crate::cpu_for_test(opt))
                .build()
                .unwrap();
            assert_eq!(session.outputs()[0].name, "audio_codes");
            for samples in [1, 13, 1] {
                let audio: Vec<_> = (0..2 * channels * samples)
                    .map(|i| ((i * 13 + 19) % 31) as f32 * 0.051 - 0.47)
                    .collect();
                let expected: Vec<_> = audio
                    .chunks_exact(channels * samples)
                    .map(|row| reference_encoder(&w, row, samples, layout, books))
                    .collect();
                let input = Tensor::from_f32(&[2, channels, samples], &audio).unwrap();
                let outputs = session.run(&[("input_values", &input)]).unwrap();
                assert_eq!(outputs.len(), if stereo { 2 } else { 1 });
                assert_eq!(outputs[0].shape, [2, books, samples.div_ceil(6)]);
                let codes: Vec<_> = expected
                    .iter()
                    .flat_map(|(codes, _)| codes.iter().copied())
                    .collect();
                assert_eq!(
                    outputs[0].to_vec_i64(),
                    codes,
                    "stereo={stereo} {opt} {samples}"
                );
                if stereo {
                    assert_eq!(session.outputs()[1].name, "audio_scale");
                    assert_eq!(outputs[1].shape, [2, 1]);
                    for (a, (_, b)) in outputs[1].to_vec_f32().iter().zip(&expected) {
                        assert!(
                            (a - b).abs() < 5e-6,
                            "Native scale {a} differs from scalar {b}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn encodec_encoder_rejects_unlisted_bandwidth_before_opening_weights() {
    let root = tempfile::tempdir().unwrap();
    let cfg = config(Layout {
        reflect: true,
        shortcut: true,
        stereo: false,
    });
    fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
    let Err(err) = import_encodec_encoder_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        Some(9.),
    ) else {
        panic!("source EnCodec encoding only accepts the configured rates");
    };
    assert!(
        format!("{err:#}").contains("bandwidth 9 kb/s is unsupported"),
        "{err:#}"
    );
}

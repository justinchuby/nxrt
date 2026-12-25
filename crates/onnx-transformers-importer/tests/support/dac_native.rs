use super::{
    Admission, SourceTensor, Weights,
    audio_reference::{Rows, filter, filter_strided, transpose},
    write_mapped_checkpoint,
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    DacDecoderInput, ImportOptions, import_checkpoint, import_dac_decoder_checkpoint,
    import_dac_encoder_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, num::NonZeroUsize, sync::Arc};

const WIDTH: usize = 4;
const INITIAL: usize = 8;
const DIM: usize = 2;
const VOCAB: usize = 4;
const STRIDES: [usize; 2] = [3, 2];

fn config() -> Value {
    json!({
        "model_type": "dac", "architectures": ["DacModel"], "torch_dtype": "float32",
        "encoder_hidden_size": 1, "decoder_hidden_size": INITIAL, "hidden_size": WIDTH,
        "downsampling_ratios": [2, 3], "upsampling_ratios": STRIDES,
        "hop_length": 71, "sampling_rate": 16000, "codebook_size": VOCAB,
        "codebook_dim": DIM, "n_codebooks": 2,
    })
}

fn fixture() -> Weights {
    let mut weights = Weights::new();
    let mut seed = 0x8910_e59cu32;
    let mut put = |name, shape: Vec<usize>, center| {
        let values = (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                center + (seed >> 24) as f32 * (0.32 / 255.) - 0.16
            })
            .collect();
        weights.insert(name, SourceTensor { shape, values });
    };
    let mut conv = |stem: &str, shape: [usize; 3], out| {
        put(format!("{stem}.weight"), shape.to_vec(), 0.);
        put(format!("{stem}.bias"), vec![out], 0.);
    };
    conv("decoder.conv1", [INITIAL, WIDTH, 7], INITIAL);
    let mut channels = INITIAL;
    for (i, stride) in STRIDES.into_iter().enumerate() {
        let out = channels / 2;
        conv(
            &format!("decoder.block.{i}.conv_t1"),
            [channels, out, 2 * stride],
            out,
        );
        for j in 1..=3 {
            let prefix = format!("decoder.block.{i}.res_unit{j}");
            conv(&format!("{prefix}.conv1"), [out, out, 7], out);
            conv(&format!("{prefix}.conv2"), [out, out, 1], out);
        }
        channels = out;
    }
    conv("decoder.conv2", [1, channels, 7], 1);
    for i in 0..2 {
        conv(
            &format!("quantizer.quantizers.{i}.out_proj"),
            [WIDTH, DIM, 1],
            WIDTH,
        );
    }
    for i in 0..2 {
        put(
            format!("quantizer.quantizers.{i}.codebook.weight"),
            vec![VOCAB, DIM],
            0.,
        );
    }
    let mut channels = INITIAL;
    for i in 0..STRIDES.len() {
        let prefix = format!("decoder.block.{i}");
        put(format!("{prefix}.snake1.alpha"), vec![1, channels, 1], 0.8);
        channels /= 2;
        for j in 1..=3 {
            for snake in 1..=2 {
                put(
                    format!("{prefix}.res_unit{j}.snake{snake}.alpha"),
                    vec![1, channels, 1],
                    0.7,
                );
            }
        }
    }
    put("decoder.snake1.alpha".into(), vec![1, channels, 1], 1.1);
    weights
}

fn snake(w: &Weights, stem: &str, mut x: Rows) -> Rows {
    let alpha = &w[&format!("{stem}.alpha")].values;
    for row in &mut x {
        for (v, &alpha) in row.iter_mut().zip(alpha) {
            *v += (alpha * *v).sin().powi(2) / (alpha + 1e-9);
        }
    }
    x
}

fn from_codes(w: &Weights, indices: &[i64], frames: usize) -> Rows {
    let mut sum = vec![vec![0.; WIDTH]; frames];
    for (i, book) in indices.chunks_exact(frames).enumerate() {
        let prefix = format!("quantizer.quantizers.{i}");
        let table = &w[&format!("{prefix}.codebook.weight")].values;
        let embedding: Rows = book
            .iter()
            .map(|&id| {
                let start = id as usize * DIM;
                table[start..start + DIM].to_vec()
            })
            .collect();
        for (out, x) in sum
            .iter_mut()
            .zip(filter(w, &format!("{prefix}.out_proj"), &embedding, 1))
        {
            for (out, x) in out.iter_mut().zip(x) {
                *out += x;
            }
        }
    }
    sum
}

fn reference(w: &Weights, latent: &[Vec<f32>]) -> Vec<f32> {
    let mut x = filter(w, "decoder.conv1", latent, 1);
    for (i, stride) in STRIDES.into_iter().enumerate() {
        let p = format!("decoder.block.{i}");
        let activated = snake(w, &format!("{p}.snake1"), x);
        x = transpose(
            w,
            &format!("{p}.conv_t1"),
            &activated,
            stride,
            if i == 0 { 2 } else { 1 },
        );
        for (j, dilation) in [1, 3, 9].into_iter().enumerate() {
            let unit = format!("{p}.res_unit{}", j + 1);
            let y = snake(w, &format!("{unit}.snake1"), x.clone());
            let y = filter(w, &format!("{unit}.conv1"), &y, dilation);
            let y = snake(w, &format!("{unit}.snake2"), y);
            let y = filter(w, &format!("{unit}.conv2"), &y, 1);
            for (x, y) in x.iter_mut().flatten().zip(y.into_iter().flatten()) {
                *x += y;
            }
        }
    }
    let x = snake(w, "decoder.snake1", x);
    filter(w, "decoder.conv2", &x, 1)
        .into_iter()
        .map(|x| x[0].tanh())
        .collect()
}

#[test]
fn dac_waveform_preserves_projected_codes_and_odd_stride_geometry() {
    let w = fixture();
    let dir = tempfile::tempdir().unwrap();
    write_mapped_checkpoint(dir.path(), &w, &config(), |key| Some(key.into()), &[]);
    let bytes = fs::read(dir.path().join("model.safetensors")).unwrap();
    let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..data]).unwrap();
    for count in [0, 1, 2] {
        let kind = NonZeroUsize::new(count).map_or(
            DacDecoderInput::QuantizedRepresentation,
            DacDecoderInput::Codes,
        );
        let model = import_dac_decoder_checkpoint(
            dir.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            kind,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(model.sampling_rate, 16000);
        assert_eq!(model.graph.opset_import(""), Some(29));
        assert!(model.graph.nodes().values().all(|n| n.is_default_domain()));
        for i in 0..2 {
            let name = format!("quantizer.quantizers.{i}.out_proj.weight");
            let weight = model.weights.named_initializer(&name);
            assert_eq!(weight.is_some(), i < count);
            if let Some(weight) = weight {
                let (.., offset, len) = model
                    .weights
                    .external_mmap_provenance(weight.weight())
                    .unwrap();
                let range = &header[&name]["data_offsets"];
                let from = data + range[0].as_u64().unwrap() as usize;
                let to = data + range[1].as_u64().unwrap() as usize;
                assert_eq!((offset, len), (from, to - from));
                assert_eq!(
                    model.weights.bytes(weight.weight()).unwrap(),
                    &bytes[from..to]
                );
            }
        }
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(model.graph.clone(), model.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            assert_eq!(session.outputs()[0].name, "audio_values");
            for frames in [1, 4, 12] {
                let codes: Vec<_> = (0..2 * count * frames)
                    .map(|i| ((i * 3 + i / frames) % VOCAB) as i64)
                    .collect();
                let latent: Vec<_> = (0..2 * WIDTH * frames)
                    .map(|i| (i as f32 * 0.73).sin() * 0.5)
                    .collect();
                let (name, tensor) = if count == 0 {
                    (
                        "quantized_representation",
                        Tensor::from_f32(&[2, WIDTH, frames], &latent).unwrap(),
                    )
                } else {
                    (
                        "audio_codes",
                        Tensor::from_i64(&[2, count, frames], &codes).unwrap(),
                    )
                };
                let expected: Vec<_> = (0..2)
                    .flat_map(|b| {
                        let rows: Rows = if count == 0 {
                            (0..frames)
                                .map(|t| {
                                    (0..WIDTH)
                                        .map(|c| latent[(b * WIDTH + c) * frames + t])
                                        .collect()
                                })
                                .collect()
                        } else {
                            from_codes(
                                &w,
                                &codes[b * count * frames..(b + 1) * count * frames],
                                frames,
                            )
                        };
                        reference(&w, &rows)
                    })
                    .collect();
                let output = session.run(&[(name, &tensor)]).unwrap();
                assert_eq!(output[0].shape, [2, 6 * frames - 2]);
                let actual = output[0].to_vec_f32();
                assert_eq!(actual.len(), expected.len());
                for (i, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() < 3e-5,
                        "codebooks={count} frames={frames} opt={opt} sample={i}: {actual} != {expected}"
                    );
                }
            }
            if count > 0 {
                let mut invalid_ids = vec![0; count];
                for id in [-1, VOCAB as i64] {
                    invalid_ids[0] = id;
                    let tensor = Tensor::from_i64(&[1, count, 1], &invalid_ids).unwrap();
                    assert!(session.run(&[("audio_codes", &tensor)]).is_err());
                }
            }
        }
    }
}

#[test]
fn dac_decoder_rejects_mismatched_geometry_and_storage_roles() {
    let mut weights = fixture();
    weights.remove("decoder.block.0.res_unit3.snake2.alpha");
    let dir = tempfile::tempdir().unwrap();
    for (overrides, count, error) in [
        (None, 3, "declares 2"),
        (
            Some(("upsampling_ratios", json!([2, 3]))),
            2,
            "must match their reverse",
        ),
        (
            Some(("torch_dtype", json!("float16"))),
            2,
            "original Float32",
        ),
        (None, 1, "decoder.block.0.res_unit3.snake2.alpha"),
    ] {
        let mut cfg = config();
        if let Some((field, value)) = overrides {
            cfg[field] = value;
        }
        write_mapped_checkpoint(dir.path(), &weights, &cfg, |key| Some(key.into()), &[]);
        let input = DacDecoderInput::Codes(NonZeroUsize::new(count).unwrap());
        let Err(err) = import_dac_decoder_checkpoint(
            dir.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            input,
        ) else {
            panic!("bad DAC configuration or weights accepted: {error}");
        };
        assert!(format!("{err:#}").contains(error), "{err:#}");
    }
    let Err(err) = import_checkpoint(dir.path(), Arc::new(Admission), ImportOptions::default())
    else {
        panic!("DAC is not a causal decoder");
    };
    assert!(
        format!("{err:#}").contains("use import_dac_decoder_checkpoint"),
        "{err:#}"
    );
}

fn encoder_fixture() -> Weights {
    let mut weights = fixture();
    let mut seed = 0x7d1c_63f2u32;
    let mut put = |name, shape: Vec<usize>, center| {
        let values = (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                center + (seed >> 24) as f32 * (0.68 / 255.) - 0.34
            })
            .collect();
        weights.insert(name, SourceTensor { shape, values });
    };
    let mut conv = |stem: &str, shape: [usize; 3], out| {
        put(format!("{stem}.weight"), shape.to_vec(), 0.);
        put(format!("{stem}.bias"), vec![out], 0.);
    };
    conv("encoder.conv1", [1, 1, 7], 1);
    let mut channels = 1;
    for (i, stride) in STRIDES.into_iter().rev().enumerate() {
        let out = channels * 2;
        conv(
            &format!("encoder.block.{i}.conv1"),
            [out, channels, 2 * stride],
            out,
        );
        for j in 1..=3 {
            let prefix = format!("encoder.block.{i}.res_unit{j}");
            conv(
                &format!("{prefix}.conv1"),
                [channels, channels, 7],
                channels,
            );
            conv(
                &format!("{prefix}.conv2"),
                [channels, channels, 1],
                channels,
            );
        }
        channels = out;
    }
    conv("encoder.conv2", [WIDTH, channels, 3], WIDTH);
    for i in 0..2 {
        conv(
            &format!("quantizer.quantizers.{i}.in_proj"),
            [DIM, WIDTH, 1],
            DIM,
        );
    }
    let mut channels = 1;
    for i in 0..STRIDES.len() {
        let prefix = format!("encoder.block.{i}");
        put(format!("{prefix}.snake1.alpha"), vec![1, channels, 1], 0.9);
        for j in 1..=3 {
            for snake in 1..=2 {
                put(
                    format!("{prefix}.res_unit{j}.snake{snake}.alpha"),
                    vec![1, channels, 1],
                    0.7,
                );
            }
        }
        channels *= 2;
    }
    put("encoder.snake1.alpha".into(), vec![1, channels, 1], 1.1);
    weights
}

fn analysis_reference(w: &Weights, samples: &[f32]) -> Rows {
    let rows: Rows = samples.iter().map(|&x| vec![x]).collect();
    let mut x = filter(w, "encoder.conv1", &rows, 1);
    for (i, stride) in [2, 3].into_iter().enumerate() {
        let p = format!("encoder.block.{i}");
        for (j, dilation) in [1, 3, 9].into_iter().enumerate() {
            let unit = format!("{p}.res_unit{}", j + 1);
            let y = snake(w, &format!("{unit}.snake1"), x.clone());
            let y = filter(w, &format!("{unit}.conv1"), &y, dilation);
            let y = snake(w, &format!("{unit}.snake2"), y);
            let y = filter(w, &format!("{unit}.conv2"), &y, 1);
            for (x, y) in x.iter_mut().flatten().zip(y.into_iter().flatten()) {
                *x += y;
            }
        }
        let x_snake = snake(w, &format!("{p}.snake1"), x);
        x = filter_strided(w, &format!("{p}.conv1"), &x_snake, 1, stride, i + 1);
    }
    let x = snake(w, "encoder.snake1", x);
    filter(w, "encoder.conv2", &x, 1)
}

fn code_reference(w: &Weights, mut residual: Rows, count: usize) -> (Rows, Vec<i64>, Rows) {
    fn normalize(row: &[f32]) -> Vec<f32> {
        let length = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        row.iter().map(|&x| x / length).collect()
    }
    let frames = residual.len();
    let mut sum = vec![vec![0.; WIDTH]; frames];
    let mut codes = Vec::new();
    let mut latents = vec![vec![]; frames];
    for i in 0..count {
        let prefix = format!("quantizer.quantizers.{i}");
        let table = &w[&format!("{prefix}.codebook.weight")].values;
        let projected = filter(w, &format!("{prefix}.in_proj"), &residual, 1);
        let embeddings: Rows = projected
            .iter()
            .enumerate()
            .map(|(t, row)| {
                latents[t].extend(row);
                let x = normalize(row);
                let norm = x.iter().map(|x| x * x).sum::<f32>();
                let mut best = (0, f32::NEG_INFINITY);
                for (i, weights) in table.chunks_exact(DIM).enumerate() {
                    let weights = normalize(weights);
                    let dot = x
                        .iter()
                        .zip(&weights)
                        .map(|(&x, &y)| (2. * x) * y)
                        .sum::<f32>();
                    let norm_book = weights.iter().map(|x| x * x).sum::<f32>();
                    let score = -(norm - dot) + norm_book;
                    if score > best.1 {
                        best = (i, score);
                    }
                }
                codes.push(best.0 as i64);
                let selected = &table[best.0 * DIM..(best.0 + 1) * DIM];
                row.iter()
                    .zip(selected)
                    .map(|(&x, &y)| x + (y - x))
                    .collect()
            })
            .collect();
        let quantized = filter(w, &format!("{prefix}.out_proj"), &embeddings, 1);
        for ((target, residual), x) in sum
            .iter_mut()
            .flatten()
            .zip(residual.iter_mut().flatten())
            .zip(quantized.into_iter().flatten())
        {
            *target += x;
            *residual -= x;
        }
    }
    (sum, codes, latents)
}

#[test]
fn higgs_acoustic_analysis_matches_dac_stem_without_loading_quantizer() {
    use onnx_transformers_importer::import_higgs_audio_v2_acoustic_encoder_checkpoint;

    let w = encoder_fixture();
    let dir = tempfile::tempdir().unwrap();
    let cfg = serde_json::json!({
        "model_type": "higgs_audio_v2_tokenizer", "dtype": "float32",
        "codebook_dim": 1, "codebook_size": 2, "sample_rate": 24000, "target_bandwidths": [2.],
        "acoustic_model_config": {"model_type": "dac", "hidden_size": WIDTH,
            "encoder_hidden_size": 1, "decoder_hidden_size": 4, "downsampling_ratios": [2, 3],
            "upsampling_ratios": [3, 2]},
        "semantic_model_config": {"hidden_size": 1}
    });
    write_mapped_checkpoint(
        dir.path(),
        &w,
        &cfg,
        |key| {
            key.strip_prefix("encoder.")
                .map(|name| format!("acoustic_encoder.{name}"))
        },
        &[("quantizer.foreign", &[1], &[1.])],
    );
    let model = import_higgs_audio_v2_acoustic_encoder_checkpoint(
        dir.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    assert_eq!((model.hop_length, model.sample_rate), (6, 24000));
    assert_eq!(model.graph.opset_import(""), Some(29));
    assert!(model.graph.nodes().values().all(|n| n.is_default_domain()));
    assert!(
        model
            .weights
            .named_initializer("quantizer.foreign")
            .is_none()
    );
    let original = model
        .weights
        .named_initializer("acoustic_encoder.conv1.weight")
        .unwrap();
    assert!(
        model
            .weights
            .external_mmap_provenance(original.weight())
            .is_some()
    );
    let mut session = InferenceSession::builder()
        .model_graph(model.graph, model.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    for length in [17, 23] {
        let waveform: Vec<_> = (0..length).map(|i| (0.19 * i as f32).sin()).collect();
        let expected = analysis_reference(&w, &waveform);
        let input = Tensor::from_f32(&[1, 1, length], &waveform).unwrap();
        let out = session.run(&[("input_values", &input)]).unwrap();
        assert_eq!(out[0].shape, [1, WIDTH, expected.len()]);
        let values = out[0].to_vec_f32();
        for (frame, row) in expected.iter().enumerate() {
            for (channel, &want) in row.iter().enumerate() {
                let got = values[channel * expected.len() + frame];
                assert!((got - want).abs() < 5e-5, "{got} vs {want}");
            }
        }
    }
}

#[test]
fn dac_encoder_preserves_frame_geometry_and_residual_code_sequence() {
    let w = encoder_fixture();
    let dir = tempfile::tempdir().unwrap();
    write_mapped_checkpoint(dir.path(), &w, &config(), |key| Some(key.into()), &[]);
    let width_key = "quantizer.quantizers.1.in_proj.weight";
    for prefix in [NonZeroUsize::new(1), None] {
        let count = prefix.map_or(2, NonZeroUsize::get);
        let model = import_dac_encoder_checkpoint(
            dir.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            prefix,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(model.minimum_samples, 4);
        assert_eq!(model.sampling_rate, 16000);
        assert_eq!(model.graph.opset_import(""), Some(29));
        assert!(model.graph.nodes().values().all(|n| n.is_default_domain()));
        assert!(
            model
                .weights
                .named_initializer("decoder.conv1.weight")
                .is_none()
        );
        assert_eq!(
            model.weights.named_initializer(width_key).is_some(),
            count == 2
        );
        if count == 2 {
            let weight = model.weights.named_initializer(width_key).unwrap();
            let expected = w[width_key]
                .values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>();
            assert_eq!(
                model.weights.bytes(weight.weight()).unwrap(),
                expected.as_slice()
            );
            assert!(
                model
                    .weights
                    .external_mmap_provenance(weight.weight())
                    .is_some()
            );
        }
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(model.graph.clone(), model.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            assert_eq!(
                session
                    .outputs()
                    .iter()
                    .map(|o| o.name.as_str())
                    .collect::<Vec<_>>(),
                [
                    "quantized_representation",
                    "audio_codes",
                    "projected_latents"
                ]
            );
            for samples in [4, 11, 77] {
                let input: Vec<_> = (0..2 * samples)
                    .map(|i| (i as f32 * 0.53).sin() + 0.2 * (i as f32 * 0.1).cos())
                    .collect();
                let tensor = Tensor::from_f32(&[2, 1, samples], &input).unwrap();
                let actual = session.run(&[("input_values", &tensor)]).unwrap();
                let frames = (samples / 2 + 1) / 3;
                assert_eq!(actual[0].shape, [2, WIDTH, frames]);
                assert_eq!(actual[1].shape, [2, count, frames]);
                assert_eq!(actual[2].shape, [2, count * DIM, frames]);
                let mut expected = [vec![], vec![]];
                let mut codes = Vec::new();
                for row in input.chunks_exact(samples) {
                    let (quantized, ids, projected) =
                        code_reference(&w, analysis_reference(&w, row), count);
                    codes.extend(ids);
                    for (dst, rows) in expected.iter_mut().zip([quantized, projected]) {
                        for c in 0..rows[0].len() {
                            dst.extend(rows.iter().map(|row| row[c]));
                        }
                    }
                }
                assert_eq!(
                    actual[1].to_vec_i64(),
                    codes,
                    "{opt}, prefix {count}, samples {samples}"
                );
                for (port, expected) in [0, 2].into_iter().zip(expected) {
                    for (i, (a, b)) in actual[port]
                        .to_vec_f32()
                        .into_iter()
                        .zip(expected)
                        .enumerate()
                    {
                        assert!(
                            (a - b).abs() < 3e-5,
                            "{opt}, prefix {count}, samples {samples}, output {port}[{i}]: {a} != {b}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn dac_encoder_normalizes_codes_and_preserves_first_tie() {
    let mut weights = encoder_fixture();
    let prefix = "quantizer.quantizers.0";
    weights
        .get_mut(&format!("{prefix}.in_proj.weight"))
        .unwrap()
        .values
        .fill(0.);
    weights
        .get_mut(&format!("{prefix}.in_proj.bias"))
        .unwrap()
        .values = vec![10., 0.];
    weights
        .get_mut(&format!("{prefix}.codebook.weight"))
        .unwrap()
        .values = vec![1., 0., -1., 0., 10., 0., 0., 0.];
    let dir = tempfile::tempdir().unwrap();
    write_mapped_checkpoint(dir.path(), &weights, &config(), |key| Some(key.into()), &[]);
    let Err(err) = import_dac_encoder_checkpoint(
        dir.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        NonZeroUsize::new(3),
    ) else {
        panic!("requesting an absent codebook must fail");
    };
    assert!(format!("{err:#}").contains("declares 2"), "{err:#}");
    let model = import_dac_encoder_checkpoint(
        dir.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        NonZeroUsize::new(1),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let mut session = InferenceSession::builder()
        .model_graph(model.graph, model.weights)
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let input = Tensor::from_f32(&[1, 1, 4], &[0.; 4]).unwrap();
    let output = session.run(&[("input_values", &input)]).unwrap();
    assert_eq!(output[1].to_vec_i64(), [0]);
    assert_eq!(output[2].to_vec_f32(), [10., 0.]);
}

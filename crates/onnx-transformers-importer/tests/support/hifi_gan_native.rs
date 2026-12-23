use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_checkpoint, import_hifi_gan_checkpoint};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const BINS: usize = 2;
const STAGES: [(usize, usize, usize); 2] = [(3, 4, 2), (2, 4, 1)];
const BRANCHES: [(usize, &[usize]); 2] = [(3, &[1, 2]), (5, &[2])];
const FAST_STAGES: [(usize, usize, usize); 4] = [(8, 16, 8), (8, 16, 4), (2, 4, 2), (2, 4, 1)];
const FAST_BRANCHES: [(usize, &[usize]); 3] = [(3, &[1, 3, 5]), (5, &[1, 3, 5]), (7, &[1, 3, 5])];
const SLOPE: f32 = 0.31;

fn config(legacy: bool, normalize: bool) -> Value {
    json!({
        "model_type": if legacy { "hifigan" } else { "speecht5_hifigan" },
        "architectures":["SpeechT5HifiGan"], "torch_dtype":"float32",
        "model_in_dim": BINS, "sampling_rate": 16000, "upsample_initial_channel": 4,
        "upsample_rates": STAGES.map(|(stride, _, _)| stride),
        "upsample_kernel_sizes": STAGES.map(|(_, kernel, _)| kernel),
        "resblock_kernel_sizes": BRANCHES.map(|(kernel, _)| kernel),
        "resblock_dilation_sizes": BRANCHES.map(|(_, d)| d),
        "normalize_before": normalize, "leaky_relu_slope":SLOPE
    })
}

fn fixture(stages: &[(usize, usize, usize)], branches: &[(usize, &[usize])]) -> Weights {
    let mut weights = Weights::new();
    let mut seed = 0xac2e_5815u32;
    let mut put = |name: String, shape: Vec<usize>| {
        let values = (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 24) as f32 * (0.36 / 255.) - 0.19
            })
            .collect();
        weights.insert(name, SourceTensor { shape, values });
    };
    let mut conv = |stem: &str, dims: [usize; 3], out| {
        put(format!("{stem}.weight"), dims.to_vec());
        put(format!("{stem}.bias"), vec![out]);
    };
    let mut channels = 2 * stages[0].2;
    conv("conv_pre", [channels, BINS, 7], channels);
    for (i, &(_, filter, out)) in stages.iter().enumerate() {
        conv(&format!("upsampler.{i}"), [channels, out, filter], out);
        for (j, &(kernel, dilations)) in branches.iter().enumerate() {
            let block = i * branches.len() + j;
            for k in 0..dilations.len() {
                for tag in ["convs1", "convs2"] {
                    conv(
                        &format!("resblocks.{block}.{tag}.{k}"),
                        [out, out, kernel],
                        out,
                    );
                }
            }
        }
        channels = out;
    }
    conv("conv_post", [1, channels, 7], 1);
    for (name, values) in [("mean", vec![0.12, -0.46]), ("scale", vec![0.68, 1.31])] {
        weights.insert(
            name.into(),
            SourceTensor {
                shape: vec![BINS],
                values,
            },
        );
    }
    weights
}

fn write(root: &Path, weights: &Weights, cfg: &Value) {
    write_mapped_checkpoint(root, weights, cfg, |name| Some(name.into()), &[]);
}

type Rows = Vec<Vec<f32>>;

fn leaky(mut signal: Rows, slope: f32) -> Rows {
    signal
        .iter_mut()
        .flatten()
        .filter(|x| **x < 0.)
        .for_each(|x| *x *= slope);
    signal
}

fn filter(w: &Weights, name: &str, x: &[Vec<f32>], dilation: usize) -> Rows {
    let kernel = &w[&format!("{name}.weight")];
    let bias = &w[&format!("{name}.bias")].values;
    let [out, input, taps]: [usize; 3] = kernel.shape.as_slice().try_into().unwrap();
    let padding = (taps - 1) * dilation / 2;
    (0..x.len())
        .map(|t| {
            (0..out)
                .map(|o| {
                    let mut value = bias[o];
                    for c in 0..input {
                        for k in 0..taps {
                            if let Some(frame) = (t + k * dilation)
                                .checked_sub(padding)
                                .and_then(|n| x.get(n))
                            {
                                value += frame[c] * kernel.values[(o * input + c) * taps + k];
                            }
                        }
                    }
                    value
                })
                .collect()
        })
        .collect()
}

fn upsample(w: &Weights, name: &str, x: &[Vec<f32>], stride: usize) -> Rows {
    let wgt = &w[&format!("{name}.weight")];
    let bias = &w[&format!("{name}.bias")].values;
    let [input, output, taps]: [usize; 3] = wgt.shape.as_slice().try_into().unwrap();
    let padding = (taps - stride) / 2;
    let mut y = vec![bias.clone(); (x.len() - 1) * stride + taps - 2 * padding];
    for (t, row) in x.iter().enumerate() {
        for (i, &v) in row.iter().enumerate().take(input) {
            for k in 0..taps {
                if let Some(frame) = (t * stride + k)
                    .checked_sub(padding)
                    .and_then(|n| y.get_mut(n))
                {
                    for (o, sample) in frame.iter_mut().enumerate() {
                        *sample += v * wgt.values[(i * output + o) * taps + k];
                    }
                }
            }
        }
    }
    y
}

fn reference(
    w: &Weights,
    x: &[f32],
    normalize: bool,
    stages: &[(usize, usize, usize)],
    branches: &[(usize, &[usize])],
) -> Vec<f32> {
    let x: Rows = x
        .chunks_exact(BINS)
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(i, &v)| {
                    if normalize {
                        (v - w["mean"].values[i]) / w["scale"].values[i]
                    } else {
                        v
                    }
                })
                .collect()
        })
        .collect();
    let mut x = filter(w, "conv_pre", &x, 1);
    for (i, &(stride, _, out)) in stages.iter().enumerate() {
        let original = upsample(w, &format!("upsampler.{i}"), &leaky(x, SLOPE), stride);
        let mut sum = vec![vec![0.; out]; original.len()];
        for (j, &(_, dilations)) in branches.iter().enumerate() {
            let block = i * branches.len() + j;
            let mut x = original.clone();
            for (k, &d) in dilations.iter().enumerate() {
                let y = filter(
                    w,
                    &format!("resblocks.{block}.convs1.{k}"),
                    &leaky(x.clone(), SLOPE),
                    d,
                );
                let y = filter(
                    w,
                    &format!("resblocks.{block}.convs2.{k}"),
                    &leaky(y, SLOPE),
                    1,
                );
                x.iter_mut()
                    .flatten()
                    .zip(y.into_iter().flatten())
                    .for_each(|(a, b)| *a += b);
            }
            sum.iter_mut()
                .flatten()
                .zip(x.into_iter().flatten())
                .for_each(|(a, b)| *a += b);
        }
        sum.iter_mut()
            .flatten()
            .for_each(|v| *v /= branches.len() as f32);
        x = sum;
    }
    filter(w, "conv_post", &leaky(x, 0.01), 1)
        .into_iter()
        .map(|row| row[0].tanh())
        .collect()
}

#[test]
fn hifi_gan_matches_dilated_branches_and_exact_upsample_geometry() {
    let w = fixture(&STAGES, &BRANCHES);
    for (legacy, normalize) in [(true, true), (false, false)] {
        let root = tempfile::tempdir().unwrap();
        write(root.path(), &w, &config(legacy, normalize));
        let imported =
            import_hifi_gan_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(imported.sampling_rate, Some(16000));
        assert_eq!(
            (
                imported.geometry.mel_bins,
                imported.geometry.samples_per_frame,
                imported.geometry.sample_offset
            ),
            (BINS, 6, 2)
        );
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        assert_eq!(
            imported.weights.named_initializer("mean").is_some(),
            normalize
        );
        let file = fs::read(root.path().join("model.safetensors")).unwrap();
        let start = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&file[8..start]).unwrap();
        for key in [
            "upsampler.0.weight",
            "resblocks.0.convs1.1.weight",
            "conv_post.weight",
        ] {
            let weight = imported.weights.named_initializer(key).unwrap();
            let (.., offset, len) = imported
                .weights
                .external_mmap_provenance(weight.weight())
                .unwrap();
            let range = &header[key]["data_offsets"];
            let from = start + range[0].as_u64().unwrap() as usize;
            let to = start + range[1].as_u64().unwrap() as usize;
            assert_eq!((offset, len), (from, to - from));
            assert_eq!(
                imported.weights.bytes(weight.weight()).unwrap(),
                &file[from..to]
            );
        }
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            assert_eq!(session.outputs()[0].name, "waveform");
            for frames in [2, 4] {
                let mel: Vec<_> = (0..2 * frames * BINS)
                    .map(|i| (i as f32 * 0.83).sin() - 0.3)
                    .collect();
                let input = Tensor::from_f32(&[2, frames, BINS], &mel).unwrap();
                let outputs = session.run(&[("spectrogram", &input)]).unwrap();
                let [audio] = outputs.as_slice() else {
                    panic!("expected only the waveform")
                };
                let samples = 6 * frames + 2;
                assert_eq!(imported.geometry.samples(frames), Some(samples));
                assert_eq!(audio.shape, [2, samples]);
                let expected: Vec<_> = mel
                    .chunks_exact(frames * BINS)
                    .flat_map(|x| reference(&w, x, normalize, &STAGES, &BRANCHES))
                    .collect();
                let actual = audio.to_vec_f32();
                assert_eq!(actual.len(), expected.len());
                for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 3e-5,
                        "{legacy} {opt} {frames} samples[{i}]: Native={a} scalar={b}"
                    );
                }
            }
        }
    }
}

#[test]
fn hifi_gan_rejects_bad_geometry_or_invalid_mel_scale() {
    let root = tempfile::tempdir().unwrap();
    let mut w = fixture(&STAGES, &BRANCHES);
    w.get_mut("scale").unwrap().values[1] = 0.;
    for (rates, expected) in [
        (json!([5, 2]), "strides"),
        (json!([3, 2]), "mel statistics"),
    ] {
        let mut cfg = config(false, true);
        cfg["upsample_rates"] = rates;
        write(root.path(), &w, &cfg);
        let Err(err) =
            import_hifi_gan_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
        else {
            panic!("bad vocoder geometry or original statistics must fail closed");
        };
        assert!(format!("{err:#}").contains(expected), "{err:#}");
    }
    let Err(err) = import_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
    else {
        panic!("vocoder is not a causal decoder");
    };
    assert!(
        format!("{err:#}").contains("use import_hifi_gan_checkpoint"),
        "{err:#}"
    );
}

fn fastspeech_config(paired: bool) -> Value {
    let nested = json!({
        "model_type": if paired { "hifigan" } else { "fastspeech2_conformer_hifigan" },
        "architectures": if paired { Value::Null } else { json!(["FastSpeech2ConformerHifiGan"]) },
        "torch_dtype": if paired { Value::Null } else { json!("float32") },
        "model_in_dim": BINS, "upsample_initial_channel": 16,
        "resblock_kernel_sizes": FAST_BRANCHES.map(|(k, _)| k),
        "resblock_dilation_sizes": null, "normalize_before": !paired,
        "leaky_relu_slope": SLOPE,
        "sampling_rate": if paired { json!(22050) } else { Value::Null },
        "tf_legacy_loss": false, "begin_suppress_tokens": null, "eos_token_id": null,
        "pruned_heads": {}, "add_cross_attention": false
    });
    if paired {
        json!({
            "model_type":"fastspeech2_conformer_with_hifigan",
            "architectures":["FastSpeech2ConformerWithHifiGan"], "torch_dtype":"float32",
            "model_config":{"model_type":"fastspeech2_conformer"}, "vocoder_config":nested
        })
    } else {
        nested
    }
}

#[test]
fn fastspeech2_hifi_gan_uses_family_defaults_and_admits_the_paired_namespace() {
    let w = fixture(&FAST_STAGES, &FAST_BRANCHES);
    for paired in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let cfg = fastspeech_config(paired);
        let prefix = if paired { "vocoder." } else { "" };
        let other: &[(&str, &[usize], &[f32])] = if paired {
            &[("model.encoder.weight", &[1], &[0.2])]
        } else {
            &[]
        };
        write_mapped_checkpoint(
            root.path(),
            &w,
            &cfg,
            |name| Some(format!("{prefix}{name}")),
            other,
        );
        let model =
            import_hifi_gan_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("paired={paired}: {e:#}"));
        assert_eq!(model.sampling_rate, paired.then_some(22050));
        assert_eq!(model.geometry.samples_per_frame, 256);
        assert_eq!(model.geometry.sample_offset, 0);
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
                .named_initializer("model.encoder.weight")
                .is_none()
        );
        let weight = model
            .weights
            .named_initializer(&format!("{prefix}upsampler.0.weight"))
            .unwrap();
        assert_eq!(weight.weight().dims(), [16, 8, 16]);
        assert!(
            model
                .weights
                .external_mmap_provenance(weight.weight())
                .is_some()
        );

        let mel: Vec<_> = (0..2 * BINS)
            .map(|i| (i as f32 * 0.79).sin() - 0.2)
            .collect();
        let input = Tensor::from_f32(&[1, 2, BINS], &mel).unwrap();
        let expected = reference(&w, &mel, !paired, &FAST_STAGES, &FAST_BRANCHES);
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(model.graph.clone(), model.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            let actual = session.run(&[("spectrogram", &input)]).unwrap();
            assert_eq!(actual[0].shape, [1, 512]);
            let actual = actual[0].to_vec_f32();
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() < 3e-5,
                    "paired={paired} {opt} {i}: Native={a} scalar={b}"
                );
            }
        }
    }
}

#[test]
fn fastspeech2_paired_vocoder_rejects_conflicting_dtype_and_sample_rate() {
    let root = tempfile::tempdir().unwrap();
    for (field, value, expected) in [
        ("sampling_rate", json!(16_000), "disagrees with paired rate"),
        (
            "torch_dtype",
            json!("float16"),
            "explicitly declared original Float32 weights",
        ),
    ] {
        let mut cfg = fastspeech_config(true);
        cfg["vocoder_config"]["torch_dtype"] = json!("float32");
        cfg[field] = value;
        fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
        let Err(err) =
            import_hifi_gan_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
        else {
            panic!("conflicting paired vocoder metadata must fail before loading weights");
        };
        assert!(format!("{err:#}").contains(expected), "{err:#}");
    }
}

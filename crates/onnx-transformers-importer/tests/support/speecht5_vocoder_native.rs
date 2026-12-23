use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_checkpoint, import_speecht5_vocoder_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const BINS: usize = 2;
const STAGES: [(usize, usize, usize); 2] = [(3, 4, 2), (2, 4, 1)];
const BRANCHES: [(usize, &[usize]); 2] = [(3, &[1, 2]), (5, &[2])];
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

fn fixture() -> Weights {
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
    conv("conv_pre", [4, BINS, 7], 4);
    let mut channels = 4;
    for (i, (_, filter, out)) in STAGES.into_iter().enumerate() {
        conv(&format!("upsampler.{i}"), [channels, out, filter], out);
        for (j, (kernel, dilations)) in BRANCHES.into_iter().enumerate() {
            let block = i * BRANCHES.len() + j;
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

fn reference(w: &Weights, x: &[f32], normalize: bool) -> Vec<f32> {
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
    for (i, (stride, _, out)) in STAGES.into_iter().enumerate() {
        let original = upsample(w, &format!("upsampler.{i}"), &leaky(x, SLOPE), stride);
        let mut sum = vec![vec![0.; out]; original.len()];
        for (j, (_, dilations)) in BRANCHES.into_iter().enumerate() {
            let block = i * BRANCHES.len() + j;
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
            .for_each(|v| *v /= BRANCHES.len() as f32);
        x = sum;
    }
    filter(w, "conv_post", &leaky(x, 0.01), 1)
        .into_iter()
        .map(|row| row[0].tanh())
        .collect()
}

#[test]
fn speecht5_vocoder_matches_dilated_branches_and_exact_upsample_geometry() {
    let w = fixture();
    for (legacy, normalize) in [(true, true), (false, false)] {
        let root = tempfile::tempdir().unwrap();
        write(root.path(), &w, &config(legacy, normalize));
        let imported = import_speecht5_vocoder_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(imported.sampling_rate, 16000);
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
                    .flat_map(|x| reference(&w, x, normalize))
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
fn speecht5_vocoder_rejects_bad_geometry_or_invalid_mel_scale() {
    let root = tempfile::tempdir().unwrap();
    let mut w = fixture();
    w.get_mut("scale").unwrap().values[1] = 0.;
    for (rates, expected) in [
        (json!([5, 2]), "strides"),
        (json!([3, 2]), "mel statistics"),
    ] {
        let mut cfg = config(false, true);
        cfg["upsample_rates"] = rates;
        write(root.path(), &w, &cfg);
        let Err(err) = import_speecht5_vocoder_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        ) else {
            panic!("bad vocoder geometry or original statistics must fail closed");
        };
        assert!(format!("{err:#}").contains(expected), "{err:#}");
    }
    let Err(err) = import_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
    else {
        panic!("vocoder is not a causal decoder");
    };
    assert!(
        format!("{err:#}").contains("use import_speecht5_vocoder_checkpoint"),
        "{err:#}"
    );
}

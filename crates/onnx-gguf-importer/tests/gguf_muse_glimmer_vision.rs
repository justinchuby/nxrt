//! Muse Glimmer 1.5 image and ordered video-pair projection against an
//! independent scalar transcription of the llama.cpp b13581 graph.
#[path = "support/build_gguf_lora.rs"]
mod wire;
use nxrt_loader::{KeyedWeightFile, OpenedWeightSource};
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_gguf_importer::{
    MmprojFrontend,
    clip::{self, BuildOptions, MUSE_GLIMMER_1_5},
    mmproj_frontend,
};
use std::{path::Path, sync::Arc};

#[derive(Debug)]
struct Mapping;
impl ExternalMappingAdmission for Mapping {
    fn reserve(
        &self,
        _: &Path,
        _: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(Box::new(()))
    }
}

const H: usize = 8;
const HEADS: usize = 2;
const FF: usize = 12;
const LAYERS: usize = 6;
const SIDE: usize = 4;
const MID: usize = 16;
const OUT: usize = 12;
const EPS: f32 = 1e-5;
const BUDGET: usize = 64 << 20;

fn opts() -> BuildOptions {
    BuildOptions {
        max_layers: 8,
        max_tensors: 512,
        max_nodes: 16384,
        max_inline_bytes: 2 * 1024 * 1024,
    }
}

/// Deterministic values that vary between neighbouring elements. The 0.91 rad
/// step is far from a multiple of 2π, so channels and pixels differ and
/// LayerNorm cannot cancel an order-dependent temporal term.
fn values(seed: usize, count: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|i| ((seed * 131) as f32 * 0.37 + i as f32 * 0.91).sin() * scale)
        .collect()
}

/// Source weights in row-major logical layout, kept for the scalar oracle.
struct Weights {
    tensors: Vec<(String, Vec<usize>, Vec<f32>)>,
}

impl Weights {
    fn new() -> Self {
        let mut w = Self {
            tensors: Vec::new(),
        };
        let mut seed = 1;
        let mut add = |w: &mut Self, name: &str, shape: &[usize], scale: f32| {
            seed += 1;
            let count = shape.iter().product();
            w.tensors
                .push((name.into(), shape.to_vec(), values(seed, count, scale)));
        };
        add(&mut w, "v.patch_embd.weight", &[H, 3, 1, 1], 0.6);
        add(&mut w, "v.patch_embd.weight.1", &[H, 3, 1, 1], 0.6);
        add(&mut w, "v.position_embd.weight", &[SIDE * SIDE, H], 0.5);
        for stem in ["v.pre_ln", "v.post_ln"] {
            add(&mut w, &format!("{stem}.weight"), &[H], 0.3);
            add(&mut w, &format!("{stem}.bias"), &[H], 0.1);
        }
        for layer in 0..LAYERS {
            let stem = format!("v.blk.{layer}");
            for norm in ["ln1", "ln2"] {
                add(&mut w, &format!("{stem}.{norm}.weight"), &[H], 0.3);
                add(&mut w, &format!("{stem}.{norm}.bias"), &[H], 0.1);
            }
            for proj in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                add(&mut w, &format!("{stem}.{proj}.weight"), &[H, H], 0.5);
                add(&mut w, &format!("{stem}.{proj}.bias"), &[H], 0.1);
            }
            add(&mut w, &format!("{stem}.ffn_up.weight"), &[FF, H], 0.4);
            add(&mut w, &format!("{stem}.ffn_up.bias"), &[FF], 0.1);
            add(&mut w, &format!("{stem}.ffn_down.weight"), &[H, FF], 0.4);
            add(&mut w, &format!("{stem}.ffn_down.bias"), &[H], 0.1);
        }
        add(&mut w, "mm.0.weight", &[MID, 4 * H], 0.3);
        add(&mut w, "mm.1.weight", &[MID, MID], 0.3);
        add(&mut w, "mm.2.weight", &[OUT, MID], 0.3);
        w
    }

    fn get(&self, name: &str) -> &[f32] {
        &self
            .tensors
            .iter()
            .find(|(n, _, _)| n == name)
            .unwrap_or_else(|| panic!("{name}"))
            .2
    }

    fn container(&self, selector: &str, skip: &[&str]) -> Vec<u8> {
        let mut facts: Vec<wire::Fact> = Vec::new();
        let mut text = |k: &str, v: &str| facts.push((k.into(), 8, wire::string(v)));
        text("general.architecture", "clip");
        text("clip.vision.projector_type", selector);
        facts.push(("clip.has_vision_encoder".into(), 7, vec![1]));
        facts.push(("clip.use_gelu".into(), 7, vec![1]));
        for (key, value) in [
            ("image_size", 8u32),
            ("patch_size", 1),
            ("embedding_length", H as u32),
            ("feed_forward_length", FF as u32),
            ("block_count", LAYERS as u32),
            ("attention.head_count", HEADS as u32),
            ("projection_dim", OUT as u32),
            ("spatial_merge_size", 2),
        ] {
            facts.push((
                format!("clip.vision.{key}"),
                4,
                value.to_le_bytes().to_vec(),
            ));
        }
        facts.push((
            "clip.vision.attention.layer_norm_epsilon".into(),
            6,
            EPS.to_le_bytes().to_vec(),
        ));
        let tensors = self
            .tensors
            .iter()
            .filter(|(name, _, _)| !skip.contains(&name.as_str()))
            .map(|(name, shape, data)| {
                (
                    name.clone(),
                    0,
                    shape.iter().map(|&d| d as u64).collect(),
                    data.iter().flat_map(|v| v.to_le_bytes()).collect(),
                )
            })
            .collect::<Vec<_>>();
        wire::container(&facts, &tensors)
    }
}

fn erf(x: f32) -> f32 {
    // Abramowitz-Stegun 7.1.26 in f64; absolute error below 1.5e-7.
    let x = f64::from(x);
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-x * x).exp();
    (if x < 0.0 { -y } else { y }) as f32
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2))
}

fn linear(w: &Weights, stem: &str, x: &[f32], bias: bool) -> Vec<f32> {
    let weight = w.get(&format!("{stem}.weight"));
    let out = weight.len() / x.len();
    (0..out)
        .map(|o| {
            let dot: f32 = (0..x.len()).map(|i| weight[o * x.len() + i] * x[i]).sum();
            dot + if bias {
                w.get(&format!("{stem}.bias"))[o]
            } else {
                0.0
            }
        })
        .collect()
}

fn layer_norm(w: &Weights, stem: &str, x: &[f32]) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let scale = w.get(&format!("{stem}.weight"));
    let bias = w.get(&format!("{stem}.bias"));
    x.iter()
        .enumerate()
        .map(|(i, v)| (v - mean) / (var + EPS).sqrt() * scale[i] + bias[i])
        .collect()
}

fn half_pixel(out: usize, i: usize) -> (usize, usize, f32) {
    let src = ((i as f32 + 0.5) * SIDE as f32 / out as f32 - 0.5).clamp(0.0, (SIDE - 1) as f32);
    let lo = src.floor() as usize;
    (lo, (lo + 1).min(SIDE - 1), src - lo as f32)
}

/// Independent transcription of `mtmd_graph_muse_glimmer::build` for 1.5.
/// `frames` holds one (image) or two (ordered video pair) planar RGB frames.
fn reference(w: &Weights, frames: &[Vec<f32>], width: usize, height: usize) -> Vec<f32> {
    let n = width * height;
    let w0 = w.get("v.patch_embd.weight");
    let w1 = w.get("v.patch_embd.weight.1");
    let second = frames.get(1).unwrap_or(&frames[0]);
    let table = w.get("v.position_embd.weight");
    let mut x: Vec<Vec<f32>> = (0..n)
        .map(|p| {
            let (row, col) = (p / width, p % width);
            let (y0, y1, dy) = half_pixel(height, row);
            let (x0, x1, dx) = half_pixel(width, col);
            (0..H)
                .map(|h| {
                    let conv: f32 = (0..3)
                        .map(|c| {
                            w0[h * 3 + c] * frames[0][c * n + p] + w1[h * 3 + c] * second[c * n + p]
                        })
                        .sum();
                    let at = |y: usize, x: usize| table[(y * SIDE + x) * H + h];
                    let top = at(y0, x0) * (1.0 - dx) + at(y0, x1) * dx;
                    let bottom = at(y1, x0) * (1.0 - dx) + at(y1, x1) * dx;
                    conv + top * (1.0 - dy) + bottom * dy
                })
                .collect()
        })
        .collect();
    x = x.iter().map(|row| layer_norm(w, "v.pre_ln", row)).collect();
    let head_dim = H / HEADS;
    let window = |p: usize| (p / width / SIDE, p % width / SIDE);
    let rope = |v: &mut [f32], p: usize| {
        let (pos_w, pos_h) = ((p % width + 1) as f32, (p / width + 1) as f32);
        let half = head_dim / 2;
        for head in 0..HEADS {
            for (part, pos) in [(0, pos_w), (1, pos_h)] {
                for pair in 0..half / 2 {
                    let theta = pos * 10_000f32.powf(-2.0 * pair as f32 / half as f32);
                    let (sin, cos) = theta.sin_cos();
                    let i = head * head_dim + part * half + 2 * pair;
                    (v[i], v[i + 1]) = (v[i] * cos - v[i + 1] * sin, v[i] * sin + v[i + 1] * cos);
                }
            }
        }
    };
    for layer in 0..LAYERS {
        let stem = format!("v.blk.{layer}");
        let global = layer == LAYERS - 1 || (layer + 1) % 4 == 0;
        let normed: Vec<_> = x
            .iter()
            .map(|r| layer_norm(w, &format!("{stem}.ln1"), r))
            .collect();
        let mut q: Vec<_> = normed
            .iter()
            .map(|r| linear(w, &format!("{stem}.attn_q"), r, true))
            .collect();
        let mut k: Vec<_> = normed
            .iter()
            .map(|r| linear(w, &format!("{stem}.attn_k"), r, true))
            .collect();
        let v: Vec<_> = normed
            .iter()
            .map(|r| linear(w, &format!("{stem}.attn_v"), r, true))
            .collect();
        for p in 0..n {
            rope(&mut q[p], p);
            rope(&mut k[p], p);
        }
        let mut context = vec![vec![0.0f32; H]; n];
        for p in 0..n {
            for head in 0..HEADS {
                let lanes = head * head_dim..(head + 1) * head_dim;
                let scores: Vec<f32> = (0..n)
                    .map(|j| {
                        if !global && window(p) != window(j) {
                            f32::NEG_INFINITY
                        } else {
                            lanes.clone().map(|i| q[p][i] * k[j][i]).sum::<f32>()
                                / (head_dim as f32).sqrt()
                        }
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f32 = exp.iter().sum();
                for i in lanes {
                    context[p][i] = (0..n).map(|j| exp[j] / total * v[j][i]).sum();
                }
            }
        }
        for p in 0..n {
            let attended = linear(w, &format!("{stem}.attn_out"), &context[p], true);
            x[p].iter_mut().zip(attended).for_each(|(a, b)| *a += b);
            let normed = layer_norm(w, &format!("{stem}.ln2"), &x[p]);
            let up: Vec<f32> = linear(w, &format!("{stem}.ffn_up"), &normed, true)
                .into_iter()
                .map(gelu)
                .collect();
            let down = linear(w, &format!("{stem}.ffn_down"), &up, true);
            x[p].iter_mut().zip(down).for_each(|(a, b)| *a += b);
        }
    }
    x = x
        .iter()
        .map(|row| layer_norm(w, "v.post_ln", row))
        .collect();
    let (mut gw, mut gh) = (width, height);
    if frames.len() == 2 {
        let (pw, ph) = (gw / 2, gh / 2);
        x = (0..pw * ph)
            .map(|o| {
                let (oy, ox) = (o / pw, o % pw);
                (0..H)
                    .map(|c| {
                        [(0, 0), (0, 1), (1, 0), (1, 1)]
                            .iter()
                            .map(|(dy, dx)| x[(oy * 2 + dy) * gw + ox * 2 + dx][c])
                            .sum::<f32>()
                            / 4.0
                    })
                    .collect()
            })
            .collect();
        (gw, gh) = (pw, ph);
    }
    let mut output = Vec::new();
    for oy in 0..gh / 2 {
        for ox in 0..gw / 2 {
            let mut shuffled = vec![0.0f32; 4 * H];
            for c in 0..H {
                for s in 0..4 {
                    shuffled[c * 4 + s] = x[(oy * 2 + s / 2) * gw + ox * 2 + s % 2][c];
                }
            }
            let a: Vec<f32> = linear(w, "mm.0", &shuffled, false)
                .into_iter()
                .map(gelu)
                .collect();
            let b: Vec<f32> = linear(w, "mm.1", &a, false).into_iter().map(gelu).collect();
            output.extend(linear(w, "mm.2", &b, false));
        }
    }
    output
}

struct Mapped {
    policy: Arc<Mapping>,
    source: nxrt_loader::AdmittedWeightSource,
    _dir: tempfile::TempDir,
}

fn map(bytes: Vec<u8>) -> Mapped {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("muse.gguf"), bytes).unwrap();
    let policy = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "muse.gguf", "muse.gguf")
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    Mapped {
        policy,
        source,
        _dir: dir,
    }
}

fn run(
    mapped: &Mapped,
    built: nxrt_mobius::models::clip::BuiltClip,
    shape: &[usize],
    pixels: &[f32],
) -> Vec<f32> {
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            built.artifact.into_parts().0,
            vec![KeyedWeightFile::gguf_source(mapped.source.clone())],
        )
        .external_weight_mapping_admission(mapped.policy.clone())
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let input = Tensor::from_f32(shape, pixels).unwrap();
    let output = session.run(&[("pixel_values", &input)]).unwrap();
    assert_eq!(output[0].shape[1], OUT);
    output[0].to_vec_f32()
}

fn assert_close(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what} length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= 2e-4 + 2e-4 * e.abs(),
            "{what} element {i}: got {a}, expected {e}"
        );
    }
}

fn frame(seed: usize, n: usize) -> Vec<f32> {
    values(seed + 1000, 3 * n, 0.9)
}

#[test]
fn image_and_ordered_video_pair_match_scalar_oracle() {
    let weights = Weights::new();
    let mapped = map(weights.container(MUSE_GLIMMER_1_5, &[]));
    let index = mapped.source.gguf_index().unwrap();
    assert_eq!(mmproj_frontend(&index).unwrap(), MmprojFrontend::Vision);
    let vision = clip::resolve_media_projector(&index, opts())
        .unwrap()
        .expect("muse-glimmer-1.5 declares a per-input media projector");
    let profile = vision.profile;
    assert_eq!(
        (
            profile.contract.image_max_tokens,
            profile.contract.video_max_pair_tokens,
            profile.contract.video_max_frames,
            profile.video_pool,
        ),
        (1024, 256, 600, 2)
    );
    assert_eq!(
        (profile.prompt.image_marker, profile.prompt.video_marker),
        ("<|patch|>", "<|video|>")
    );
    assert_eq!(
        (vision.image_unit_pixels(), vision.video_unit_pixels()),
        (2, 4)
    );

    // 6x4 patches: the second sparse window column is clipped to two patches.
    let (width, height) = (6, 4);
    let image = frame(0, width * height);
    let built = vision.build_image((width, height), BUDGET).unwrap();
    assert_eq!(built.patch_rows, 6);
    let actual = run(&mapped, built, &[1, 3, height, width], &image);
    assert_close(
        &actual,
        &reference(&weights, std::slice::from_ref(&image), width, height),
        "image",
    );

    // 8x4 patches pool to 4x2 and shuffle to two rows per frame pair.
    let (width, height) = (8, 4);
    let first = frame(1, width * height);
    let second = frame(2, width * height);
    let build = || vision.build_video_pair((width, height), BUDGET).unwrap();
    assert_eq!(build().patch_rows, 2);
    let ordered = [first.clone(), second.clone()].concat();
    let actual = run(&mapped, build(), &[2, 3, height, width], &ordered);
    let expected = reference(&weights, &[first.clone(), second.clone()], width, height);
    assert_close(&actual, &expected, "video pair");
    let reversed = run(
        &mapped,
        build(),
        &[2, 3, height, width],
        &[second.clone(), first.clone()].concat(),
    );
    assert_close(
        &reversed,
        &reference(&weights, &[second, first], width, height),
        "reversed pair",
    );
    assert!(
        actual
            .iter()
            .zip(&reversed)
            .any(|(a, b)| (a - b).abs() > 1e-3),
        "frame order must change the temporal convolution"
    );
}

#[test]
fn muse_glimmer_geometry_and_selector_errors_are_actionable() {
    let weights = Weights::new();
    let mapped = map(weights.container(MUSE_GLIMMER_1_5, &[]));
    let index = mapped.source.gguf_index().unwrap();
    let error = |r: nxrt_mobius::Result<nxrt_mobius::models::clip::BuiltClip>| match r {
        Ok(_) => panic!("expected refusal"),
        Err(e) => e.to_string(),
    };
    let fixed = clip::build(&index, opts()).err().unwrap().to_string();
    assert!(fixed.contains("resolve_media_projector"), "{fixed}");

    let vision = clip::resolve_muse_glimmer(&index, opts()).unwrap();
    let odd = error(vision.build_image((5, 4), BUDGET));
    assert!(odd.contains("2-pixel") && odd.contains("5x4"), "{odd}");
    let unpooled = error(vision.build_video_pair((6, 4), BUDGET));
    assert!(
        unpooled.contains("4-pixel") && unpooled.contains("2-frame"),
        "{unpooled}"
    );
    let budget = error(vision.build_image((6, 4), 1024));
    assert!(budget.contains("attention budget"), "{budget}");

    let legacy = map(weights.container("muse-glimmer", &[]));
    let legacy_index = legacy.source.gguf_index().unwrap();
    assert!(
        clip::resolve_media_projector(&legacy_index, opts())
            .unwrap()
            .is_none(),
        "legacy muse-glimmer is not a selector alias"
    );
    let selector = clip::resolve_muse_glimmer(&legacy_index, opts())
        .err()
        .unwrap()
        .to_string();
    assert!(
        selector.contains("muse-glimmer-1.5") && selector.contains("\"muse-glimmer\""),
        "{selector}"
    );

    let folded = map(weights.container(MUSE_GLIMMER_1_5, &["v.patch_embd.weight.1"]));
    let folded_index = folded.source.gguf_index().unwrap();
    let missing = clip::resolve_muse_glimmer(&folded_index, opts())
        .err()
        .unwrap()
        .to_string();
    assert!(missing.contains("v.patch_embd.weight.1"), "{missing}");
}

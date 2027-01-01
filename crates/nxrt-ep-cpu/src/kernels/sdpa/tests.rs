use super::*;

/// Straightforward f32 SDPA reference for cross-checking the core on small
/// shapes (single head, no bias/mask, PostDot scale).
fn reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    s: usize,
    dh: usize,
    dv: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; s * dv];
    for i in 0..s {
        let mut scores = vec![0.0f32; s];
        for (j, sc) in scores.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for p in 0..dh {
                acc += q[i * dh + p] * k[j * dh + p];
            }
            *sc = acc * scale;
        }
        let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = scores.iter().map(|x| (x - m).exp()).sum();
        for c in 0..dv {
            let mut acc = 0.0f32;
            for (j, sc) in scores.iter().enumerate() {
                acc += ((sc - m).exp() / sum) * v[j * dv + c];
            }
            out[i * dv + c] = acc;
        }
    }
    out
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
fn deterministic_values(n: usize, seed: u64, magnitude: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            s ^= s >> 30;
            s = s.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            s ^= s >> 27;
            let unit = ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
            unit * magnitude
        })
        .collect()
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
struct PatternBias {
    q_seq: usize,
    kv_seq: usize,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
impl AttnBias for PatternBias {
    fn at(&self, b: usize, head: usize, i: usize, j: usize) -> f32 {
        let idx = (((b * 17 + head * 13 + i) * self.kv_seq + j) % 19) as f32;
        debug_assert!(i < self.q_seq);
        (idx - 9.0) * 0.03125
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
struct PatternMask {
    q_seq: usize,
    kv_seq: usize,
    fully_masked_query: Option<usize>,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
impl KeyMask for PatternMask {
    fn at(&self, b: usize, i: usize, j: usize) -> f32 {
        debug_assert!(i < self.q_seq && j < self.kv_seq);
        if self
            .fully_masked_query
            .is_some_and(|query| query == b * self.q_seq + i)
        {
            return f32::NEG_INFINITY;
        }
        if (b * 31 + i * 7 + j * 3).is_multiple_of(11) {
            f32::NEG_INFINITY
        } else if (i + j).is_multiple_of(13) {
            -37.0
        } else {
            0.0
        }
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
fn sdpa_f64_reference(
    t: &SdpaTensors,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    mask: &dyn KeyMask,
) -> Vec<f32> {
    let SdpaTensors {
        q,
        k,
        v,
        batch,
        num_heads,
        num_kv_heads,
        q_seq,
        kv_seq,
        head_size,
        v_head_size,
    } = *t;
    let heads_per_kv = num_heads / num_kv_heads;
    let (post_scale, operand_scale) = match cfg.scale {
        ScaleMode::PostDot(s) => (s as f64, 1.0f64),
        ScaleMode::SplitSqrt(s) => (1.0f64, (s as f64).sqrt()),
    };
    let mut y = vec![0.0f32; batch * num_heads * q_seq * v_head_size];
    let mut scores = vec![0.0f64; kv_seq];
    for b in 0..batch {
        for n in 0..num_heads {
            let kv_n = n / heads_per_kv;
            for i in 0..q_seq {
                let q_base = ((b * num_heads + n) * q_seq + i) * head_size;
                for (j, score) in scores.iter_mut().enumerate() {
                    let k_base = ((b * num_kv_heads + kv_n) * kv_seq + j) * head_size;
                    let mut acc = 0.0f64;
                    for p in 0..head_size {
                        acc += (q[q_base + p] as f64 * operand_scale)
                            * (k[k_base + p] as f64 * operand_scale);
                    }
                    let mut s = acc * post_scale;
                    if let Some(softcap) = cfg.softcap {
                        let softcap = softcap as f64;
                        s = softcap * (s / softcap).tanh();
                    }
                    s += bias.at(b, n, i, j) as f64;
                    s += mask.at(b, i, j) as f64;
                    if cfg.causal && (j as i64) > cfg.past_seq as i64 + i as i64 {
                        s = cfg.causal_fill as f64;
                    }
                    *score = s;
                }
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let y_base = ((b * num_heads + n) * q_seq + i) * v_head_size;
                if max == f64::NEG_INFINITY {
                    y[y_base..y_base + v_head_size].fill(0.0);
                    continue;
                }
                let mut denominator = 0.0f64;
                for score in &mut scores {
                    *score = (*score - max).exp();
                    denominator += *score;
                }
                let mut acc = vec![0.0f64; v_head_size];
                if denominator > 0.0 {
                    for (j, &weight) in scores.iter().enumerate() {
                        let probability = weight / denominator;
                        if probability == 0.0 {
                            continue;
                        }
                        let v_base = ((b * num_kv_heads + kv_n) * kv_seq + j) * v_head_size;
                        for c in 0..v_head_size {
                            acc[c] += probability * v[v_base + c] as f64;
                        }
                    }
                }
                for c in 0..v_head_size {
                    y[y_base + c] = acc[c] as f32;
                }
            }
        }
    }
    y
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
trait ToBitsVec {
    fn to_bits_vec(&self) -> Vec<u32>;
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
impl ToBitsVec for [f32] {
    fn to_bits_vec(&self) -> Vec<u32> {
        self.iter().map(|value| value.to_bits()).collect()
    }
}

/// A hook that contributes nothing but refuses to advertise itself as an
/// identity, forcing the fast path's general per-element epilogue. The
/// specialized branch must agree with it bit for bit.
struct OpaqueZeroBias;
impl AttnBias for OpaqueZeroBias {
    fn at(&self, _b: usize, _head: usize, _i: usize, _j: usize) -> f32 {
        0.0
    }
}
struct OpaqueZeroMask;
impl KeyMask for OpaqueZeroMask {
    fn at(&self, _b: usize, _i: usize, _j: usize) -> f32 {
        0.0
    }
}

mod decode;
mod dispatch;
mod masking;
mod zero_mask;

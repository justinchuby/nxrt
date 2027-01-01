use super::*;
use crate::kernels::testutil::Owned;

/// The element-at-a-time scatter `concat_cache` used to be, kept as an
/// independent oracle. Walks `d` outermost and writes with stride `dim`,
/// so it shares no index arithmetic with the memcpy form under test.
fn concat_cache_scalar_reference(past: &Bhsd, cur: &Bhsd) -> Vec<f32> {
    let (batch, heads, dim) = (cur.batch, cur.heads, cur.dim);
    let total = past.seq + cur.seq;
    let mut data = vec![0.0f32; batch * heads * total * dim];
    for b in 0..batch {
        for h in 0..heads {
            for d in 0..dim {
                for j in 0..past.seq {
                    let dst = ((b * heads + h) * total + j) * dim + d;
                    data[dst] = past.data[((b * heads + h) * past.seq + j) * dim + d];
                }

                for j in 0..cur.seq {
                    let dst = ((b * heads + h) * total + past.seq + j) * dim + d;
                    data[dst] = cur.data[((b * heads + h) * cur.seq + j) * dim + d];
                }
            }
        }
    }
    data
}

fn ramp(batch: usize, heads: usize, seq: usize, dim: usize, base: f32) -> Bhsd<'static> {
    let n = batch * heads * seq * dim;
    Bhsd {
        data: Cow::Owned((0..n).map(|i| base + i as f32 * 0.25).collect()),
        batch,
        heads,
        seq,
        dim,
    }
}

/// Naive reference SDPA oracle over dense `[batch, heads, seq, dim]` f32
/// buffers, supporting GQA head sharing, an additive bias, and causal
/// masking with a `past_seq` offset. Independent of the kernel's loops.
#[allow(clippy::too_many_arguments)]
fn reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    q_heads: usize,
    kv_heads: usize,
    q_seq: usize,
    total_seq: usize,
    head_size: usize,
    v_head_size: usize,
    scale: f32,
    is_causal: bool,
    causal_offset: i64,
    bias: impl Fn(usize, usize, usize, usize) -> f32,
) -> Vec<f32> {
    let group = q_heads / kv_heads;
    let mut out = vec![0.0f32; batch * q_heads * q_seq * v_head_size];
    for b in 0..batch {
        for qh in 0..q_heads {
            let kvh = qh / group;
            for i in 0..q_seq {
                let mut scores = vec![0.0f32; total_seq];
                for (j, sc) in scores.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for p in 0..head_size {
                        let qi = ((b * q_heads + qh) * q_seq + i) * head_size + p;
                        let kj = ((b * kv_heads + kvh) * total_seq + j) * head_size + p;
                        acc += q[qi] * k[kj];
                    }
                    let mut s = acc * scale + bias(b, qh, i, j);
                    if is_causal && (j as i64) > i as i64 + causal_offset {
                        s = f32::NEG_INFINITY;
                    }
                    *sc = s;
                }
                let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                if max == f32::NEG_INFINITY {
                    continue; // zero row
                }
                let mut sum = 0.0f32;
                for sc in scores.iter_mut() {
                    *sc = (*sc - max).exp();
                    sum += *sc;
                }
                for sc in scores.iter_mut() {
                    *sc /= sum;
                }
                for c in 0..v_head_size {
                    let mut acc = 0.0f32;
                    for (j, &p) in scores.iter().enumerate() {
                        let vj = ((b * kv_heads + kvh) * total_seq + j) * v_head_size + c;
                        acc += p * v[vj];
                    }
                    out[((b * q_heads + qh) * q_seq + i) * v_head_size + c] = acc;
                }
            }
        }
    }
    out
}

fn approx(a: &[f32], b: &[f32], atol: f32) {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() < atol,
            "element {i}: {x} vs {y}\n{a:?}\nvs\n{b:?}"
        );
    }
}

fn bsh_to_bhsd(src: &[f32], batch: usize, seq: usize, heads: usize, dim: usize) -> Vec<f32> {
    let mut dst = vec![0.0; src.len()];
    for b in 0..batch {
        for s in 0..seq {
            for h in 0..heads {
                for d in 0..dim {
                    dst[((b * heads + h) * seq + s) * dim + d] =
                        src[((b * seq + s) * heads + h) * dim + d];
                }
            }
        }
    }
    dst
}

fn bhsd_to_bsh(src: &[f32], batch: usize, heads: usize, seq: usize, dim: usize) -> Vec<f32> {
    let mut dst = vec![0.0; src.len()];
    for b in 0..batch {
        for h in 0..heads {
            for s in 0..seq {
                for d in 0..dim {
                    dst[((b * seq + s) * heads + h) * dim + d] =
                        src[((b * heads + h) * seq + s) * dim + d];
                }
            }
        }
    }
    dst
}

fn concat_bsh(
    first: &[f32],
    second: &[f32],
    batch: usize,
    first_seq: usize,
    second_seq: usize,
    hidden: usize,
) -> Vec<f32> {
    let total_seq = first_seq + second_seq;
    let mut dst = vec![0.0; batch * total_seq * hidden];
    for b in 0..batch {
        let first_src = b * first_seq * hidden;
        let second_src = b * second_seq * hidden;
        let dst_base = b * total_seq * hidden;
        dst[dst_base..dst_base + first_seq * hidden]
            .copy_from_slice(&first[first_src..first_src + first_seq * hidden]);
        dst[dst_base + first_seq * hidden..dst_base + total_seq * hidden]
            .copy_from_slice(&second[second_src..second_src + second_seq * hidden]);
    }
    dst
}

#[allow(clippy::too_many_arguments)]
fn concat_bhsd(
    past: &[f32],
    current: &[f32],
    batch: usize,
    heads: usize,
    past_seq: usize,
    current_seq: usize,
    dim: usize,
) -> Vec<f32> {
    let total_seq = past_seq + current_seq;
    let mut dst = vec![0.0; batch * heads * total_seq * dim];
    for b in 0..batch {
        for h in 0..heads {
            for s in 0..past_seq {
                let src = ((b * heads + h) * past_seq + s) * dim;
                let out = ((b * heads + h) * total_seq + s) * dim;
                dst[out..out + dim].copy_from_slice(&past[src..src + dim]);
            }
            for s in 0..current_seq {
                let src = ((b * heads + h) * current_seq + s) * dim;
                let out = ((b * heads + h) * total_seq + past_seq + s) * dim;
                dst[out..out + dim].copy_from_slice(&current[src..src + dim]);
            }
        }
    }
    dst
}

fn conformance_values(len: usize, salt: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 17 + salt * 29) % 97) as f32 - 48.0) / 128.0)
        .collect()
}

fn kernel(
    scale: Option<f32>,
    is_causal: bool,
    q_num_heads: Option<usize>,
    kv_num_heads: Option<usize>,
    qk_mode: i64,
    softcap: f32,
) -> AttentionKernel {
    kernel_v(
        24,
        scale,
        is_causal,
        q_num_heads,
        kv_num_heads,
        qk_mode,
        softcap,
    )
}

#[allow(clippy::too_many_arguments)]
fn kernel_v(
    since_version: u32,
    scale: Option<f32>,
    is_causal: bool,
    q_num_heads: Option<usize>,
    kv_num_heads: Option<usize>,
    qk_mode: i64,
    softcap: f32,
) -> AttentionKernel {
    AttentionKernel {
        window: AttentionWindow::default(),
        scale,
        is_causal,
        q_num_heads,
        kv_num_heads,
        capture: QkCaptureStage::from_mode(qk_mode).unwrap(),
        softcap,
        since_version,
        storage: None,
    }
}

/// An omitted optional input slot (null-backed placeholder view).
fn absent() -> TensorView<'static> {
    TensorView::absent(DataType::Float32)
}

fn asymmetric_3d_prefill_decode_case(kv_heads: usize) {
    let (batch, q_heads, prefill_seq, decode_seq) = (1usize, 4usize, 3usize, 1usize);
    let (qk_head_dim, v_head_dim) = (192usize, 128usize);
    assert_ne!(qk_head_dim, v_head_dim);

    let q_prefill = conformance_values(batch * prefill_seq * q_heads * qk_head_dim, 1 + kv_heads);
    let k_prefill = conformance_values(batch * prefill_seq * kv_heads * qk_head_dim, 3 + kv_heads);
    let v_prefill = conformance_values(batch * prefill_seq * kv_heads * v_head_dim, 5 + kv_heads);
    let q_prefill_bhsd = bsh_to_bhsd(&q_prefill, batch, prefill_seq, q_heads, qk_head_dim);
    let k_prefill_bhsd = bsh_to_bhsd(&k_prefill, batch, prefill_seq, kv_heads, qk_head_dim);
    let v_prefill_bhsd = bsh_to_bhsd(&v_prefill, batch, prefill_seq, kv_heads, v_head_dim);
    let scale = 1.0 / (qk_head_dim as f32).sqrt();
    let prefill_oracle_bhsd = reference(
        &q_prefill_bhsd,
        &k_prefill_bhsd,
        &v_prefill_bhsd,
        batch,
        q_heads,
        kv_heads,
        prefill_seq,
        prefill_seq,
        qk_head_dim,
        v_head_dim,
        scale,
        true,
        0,
        |_, _, _, _| 0.0,
    );
    let prefill_oracle = bhsd_to_bsh(
        &prefill_oracle_bhsd,
        batch,
        q_heads,
        prefill_seq,
        v_head_dim,
    );

    let mut prefill_y = Owned::zeros_f32(&[batch, prefill_seq, q_heads * v_head_dim]);
    let mut present_key = Owned::zeros_f32(&[batch, kv_heads, prefill_seq, qk_head_dim]);
    let mut present_value = Owned::zeros_f32(&[batch, kv_heads, prefill_seq, v_head_dim]);
    kernel(None, true, Some(q_heads), Some(kv_heads), 0, 0.0)
        .execute(
            &[
                Owned::f32(&[batch, prefill_seq, q_heads * qk_head_dim], &q_prefill).view(),
                Owned::f32(&[batch, prefill_seq, kv_heads * qk_head_dim], &k_prefill).view(),
                Owned::f32(&[batch, prefill_seq, kv_heads * v_head_dim], &v_prefill).view(),
            ],
            &mut [
                prefill_y.view_mut(),
                present_key.view_mut(),
                present_value.view_mut(),
            ],
        )
        .unwrap();

    assert_eq!(
        prefill_y.shape,
        [batch, prefill_seq, q_heads * v_head_dim],
        "3D Attention output hidden width must use V head width"
    );
    assert_eq!(
        present_key.shape,
        [batch, kv_heads, prefill_seq, qk_head_dim],
        "present_key must preserve Q/K head width"
    );
    assert_eq!(
        present_value.shape,
        [batch, kv_heads, prefill_seq, v_head_dim],
        "present_value must preserve V head width"
    );
    approx(&prefill_y.to_f32(), &prefill_oracle, 1e-5);
    assert_eq!(present_key.to_f32(), k_prefill_bhsd);
    assert_eq!(present_value.to_f32(), v_prefill_bhsd);

    let q_decode = conformance_values(batch * decode_seq * q_heads * qk_head_dim, 7 + kv_heads);
    let k_decode = conformance_values(batch * decode_seq * kv_heads * qk_head_dim, 9 + kv_heads);
    let v_decode = conformance_values(batch * decode_seq * kv_heads * v_head_dim, 11 + kv_heads);
    let q_decode_bhsd = bsh_to_bhsd(&q_decode, batch, decode_seq, q_heads, qk_head_dim);
    let k_decode_bhsd = bsh_to_bhsd(&k_decode, batch, decode_seq, kv_heads, qk_head_dim);
    let v_decode_bhsd = bsh_to_bhsd(&v_decode, batch, decode_seq, kv_heads, v_head_dim);
    let full_key = concat_bhsd(
        &k_prefill_bhsd,
        &k_decode_bhsd,
        batch,
        kv_heads,
        prefill_seq,
        decode_seq,
        qk_head_dim,
    );
    let full_value = concat_bhsd(
        &v_prefill_bhsd,
        &v_decode_bhsd,
        batch,
        kv_heads,
        prefill_seq,
        decode_seq,
        v_head_dim,
    );
    let total_seq = prefill_seq + decode_seq;
    let decode_oracle_bhsd = reference(
        &q_decode_bhsd,
        &full_key,
        &full_value,
        batch,
        q_heads,
        kv_heads,
        decode_seq,
        total_seq,
        qk_head_dim,
        v_head_dim,
        scale,
        true,
        prefill_seq as i64,
        |_, _, _, _| 0.0,
    );
    let decode_oracle = bhsd_to_bsh(&decode_oracle_bhsd, batch, q_heads, decode_seq, v_head_dim);

    let mut decode_y = Owned::zeros_f32(&[batch, decode_seq, q_heads * v_head_dim]);
    let mut decode_present_key = Owned::zeros_f32(&[batch, kv_heads, total_seq, qk_head_dim]);
    let mut decode_present_value = Owned::zeros_f32(&[batch, kv_heads, total_seq, v_head_dim]);
    kernel(None, true, Some(q_heads), Some(kv_heads), 0, 0.0)
        .execute(
            &[
                Owned::f32(&[batch, decode_seq, q_heads * qk_head_dim], &q_decode).view(),
                Owned::f32(&[batch, decode_seq, kv_heads * qk_head_dim], &k_decode).view(),
                Owned::f32(&[batch, decode_seq, kv_heads * v_head_dim], &v_decode).view(),
                absent(),
                present_key.view(),
                present_value.view(),
            ],
            &mut [
                decode_y.view_mut(),
                decode_present_key.view_mut(),
                decode_present_value.view_mut(),
            ],
        )
        .unwrap();

    assert_eq!(decode_y.shape, [batch, decode_seq, q_heads * v_head_dim]);
    assert_eq!(
        decode_present_key.shape,
        [batch, kv_heads, total_seq, qk_head_dim]
    );
    assert_eq!(
        decode_present_value.shape,
        [batch, kv_heads, total_seq, v_head_dim]
    );
    approx(&decode_y.to_f32(), &decode_oracle, 1e-5);
    assert_eq!(decode_present_key.to_f32(), full_key);
    assert_eq!(decode_present_value.to_f32(), full_value);

    let full_q_bsh = concat_bsh(
        &q_prefill,
        &q_decode,
        batch,
        prefill_seq,
        decode_seq,
        q_heads * qk_head_dim,
    );
    let full_k_bsh = concat_bsh(
        &k_prefill,
        &k_decode,
        batch,
        prefill_seq,
        decode_seq,
        kv_heads * qk_head_dim,
    );
    let full_v_bsh = concat_bsh(
        &v_prefill,
        &v_decode,
        batch,
        prefill_seq,
        decode_seq,
        kv_heads * v_head_dim,
    );
    let mut full_y = Owned::zeros_f32(&[batch, total_seq, q_heads * v_head_dim]);
    let mut full_present_key = Owned::zeros_f32(&[batch, kv_heads, total_seq, qk_head_dim]);
    let mut full_present_value = Owned::zeros_f32(&[batch, kv_heads, total_seq, v_head_dim]);
    kernel(None, true, Some(q_heads), Some(kv_heads), 0, 0.0)
        .execute(
            &[
                Owned::f32(&[batch, total_seq, q_heads * qk_head_dim], &full_q_bsh).view(),
                Owned::f32(&[batch, total_seq, kv_heads * qk_head_dim], &full_k_bsh).view(),
                Owned::f32(&[batch, total_seq, kv_heads * v_head_dim], &full_v_bsh).view(),
            ],
            &mut [
                full_y.view_mut(),
                full_present_key.view_mut(),
                full_present_value.view_mut(),
            ],
        )
        .unwrap();

    let expected_full_y = concat_bsh(
        &prefill_oracle,
        &decode_oracle,
        batch,
        prefill_seq,
        decode_seq,
        q_heads * v_head_dim,
    );
    approx(&full_y.to_f32(), &expected_full_y, 1e-5);
    assert_eq!(full_present_key.to_f32(), decode_present_key.to_f32());
    assert_eq!(full_present_value.to_f32(), decode_present_value.to_f32());
}

mod concat;
mod grouped;
mod lengths;
mod offsets;
mod precision;
mod storage;

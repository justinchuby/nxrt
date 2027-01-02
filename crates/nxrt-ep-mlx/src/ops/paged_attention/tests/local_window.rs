use super::*;

#[test]
fn fp16_local_window_vector_matches_fp32_reference() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let n_heads = 4usize;
    let n_kv = 2usize;
    let d = 64usize;
    let blk = 64usize;
    let past = 200usize;
    let n_pages = 4usize;
    let scale = 1.0f32 / (d as f32).sqrt();

    for &(nq, window) in &[(1usize, 1i32), (1, 64), (8, 1), (8, 64), (8, 128)] {
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut st = 0x9e37_79b9_7f4a_7c15u64 ^ ((nq as u64) << 16) ^ (window as u64);
        let mut next_f = || -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((st >> 33) % 201) as f32 - 100.0) * 0.01
        };

        let q_f32: Vec<f32> = (0..n_heads * nq * d).map(|_| next_f()).collect();
        let k_f32: Vec<f32> = (0..n_pages * blk * n_kv * d).map(|_| next_f()).collect();
        let v_f32: Vec<f32> = (0..n_pages * blk * n_kv * d).map(|_| next_f()).collect();
        let nk_f32: Vec<f32> = (0..n_kv * nq * d).map(|_| next_f()).collect();
        let nv_f32: Vec<f32> = (0..n_kv * nq * d).map(|_| next_f()).collect();
        // Shuffle physical page order to exercise block_table indirection.
        let table: [i32; 4] = [2, 0, 3, 1];
        let mut pos = vec![-1i32; nq + 5];
        pos[0] = past as i32;
        pos[1] = nq as i32;
        pos[2] = n_pages as i32;
        pos[3] = 0;
        pos[4] = 0;

        let q_f32_arr = ctx.keep(Array::from_data(
            q_f32.as_ptr().cast(),
            &[1, n_heads as i32, nq as i32, d as i32],
            crate::sys::mlx::mlx_dtype__MLX_FLOAT32,
        ));
        let k_f32_arr = ctx.keep(Array::from_data(
            k_f32.as_ptr().cast(),
            &[n_pages as i32, blk as i32, n_kv as i32, d as i32],
            crate::sys::mlx::mlx_dtype__MLX_FLOAT32,
        ));
        let v_f32_arr = ctx.keep(Array::from_data(
            v_f32.as_ptr().cast(),
            &[n_pages as i32, blk as i32, n_kv as i32, d as i32],
            crate::sys::mlx::mlx_dtype__MLX_FLOAT32,
        ));
        let nk_f32_arr = ctx.keep(Array::from_data(
            nk_f32.as_ptr().cast(),
            &[1, n_kv as i32, nq as i32, d as i32],
            crate::sys::mlx::mlx_dtype__MLX_FLOAT32,
        ));
        let nv_f32_arr = ctx.keep(Array::from_data(
            nv_f32.as_ptr().cast(),
            &[1, n_kv as i32, nq as i32, d as i32],
            crate::sys::mlx::mlx_dtype__MLX_FLOAT32,
        ));
        let q = ctx
            .astype(q_f32_arr, crate::sys::mlx::mlx_dtype__MLX_FLOAT16)
            .unwrap();
        let kc = ctx
            .astype(k_f32_arr, crate::sys::mlx::mlx_dtype__MLX_FLOAT16)
            .unwrap();
        let vc = ctx
            .astype(v_f32_arr, crate::sys::mlx::mlx_dtype__MLX_FLOAT16)
            .unwrap();
        let nk = ctx
            .astype(nk_f32_arr, crate::sys::mlx::mlx_dtype__MLX_FLOAT16)
            .unwrap();
        let nv = ctx
            .astype(nv_f32_arr, crate::sys::mlx::mlx_dtype__MLX_FLOAT16)
            .unwrap();
        let bt = ctx.keep(Array::from_data(
            table.as_ptr().cast(),
            &[1, n_pages as i32],
            crate::sys::mlx::mlx_dtype__MLX_INT32,
        ));
        let pos_arr = ctx.keep(Array::from_data(
            pos.as_ptr().cast(),
            &[(nq + 5) as i32],
            crate::sys::mlx::mlx_dtype__MLX_INT32,
        ));

        let arrays = [q, kc, vc, bt, nk, nv, pos_arr];
        let out = super::super::vector(
            &mut ctx,
            &arrays,
            n_heads as i32,
            n_kv as i32,
            d as i32,
            blk as i32,
            n_pages as i32,
            0,
            nq as i32,
            (past + nq) as i32,
            true,
            window,
            scale,
        )
        .expect("local window paged_attention::vector");

        let out_f32 = ctx
            .astype(out, crate::sys::mlx::mlx_dtype__MLX_FLOAT32)
            .unwrap();
        let out_f32 = ctx.contiguous(out_f32).unwrap();
        let mut outs = VectorArray::new();
        outs.append(out_f32);
        crate::mlx::eval(&outs).unwrap();
        let actual = unsafe {
            std::slice::from_raw_parts(
                crate::sys::mlx::mlx_array_data_float32(out_f32),
                n_heads * nq * d,
            )
        };

        let mut expected = vec![0.0f32; n_heads * nq * d];
        let ratio = n_heads / n_kv;
        for h in 0..n_heads {
            let kh = h / ratio;
            for qi in 0..nq {
                let q_pos = past + qi;
                let win_start = (q_pos + 1).saturating_sub(window as usize);
                let mut scores = Vec::with_capacity(q_pos + 1 - win_start);
                let mut max_s = f32::NEG_INFINITY;
                for t in win_start..=q_pos {
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        let kv = if t < past {
                            let page = table[t / blk] as usize;
                            let off = t % blk;
                            k_f32[((page * blk + off) * n_kv + kh) * d + j]
                        } else {
                            nk_f32[(kh * nq + (t - past)) * d + j]
                        };
                        dot += q_f32[(h * nq + qi) * d + j] * kv;
                    }
                    let sc = dot * scale;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }
                let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let denom: f32 = exps.iter().sum();
                for (idx, t) in (win_start..=q_pos).enumerate() {
                    let p = exps[idx] / denom;
                    for j in 0..d {
                        let vv = if t < past {
                            let page = table[t / blk] as usize;
                            let off = t % blk;
                            v_f32[((page * blk + off) * n_kv + kh) * d + j]
                        } else {
                            nv_f32[(kh * nq + (t - past)) * d + j]
                        };
                        expected[(h * nq + qi) * d + j] += p * vv;
                    }
                }
            }
        }
        assert_matches_oracle(
            actual,
            &expected,
            5e-3,
            &format!("fp16_local_window_nq{nq}_w{window}"),
        );
    }
}

#[test]
fn fp16_local_window_noncausal_ring_vector_matches_fp64_oracle() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    // Exact dflash2 draft geometry: 32 Q heads, 8 KV heads, head=128, block=256,
    // 10-page ring buffer, local_window_size=2048, is_causal=0, nq in 8..=16.
    let n_heads = 32usize;
    let n_kv = 8usize;
    let d = 128usize;
    let blk = 256usize;
    let n_pages = 10usize;
    let window = 2048i32;
    let scale = 1.0f32 / (d as f32).sqrt();
    let perm = [7i32, 2, 9, 0, 5, 1, 8, 3, 6, 4];

    for &(past, nq) in &[
        (2500usize, 8usize),
        (2500, 12),
        (16395, 9),
        (16395, 15),
        (16395, 16),
    ] {
        let max_blocks = (past + nq).div_ceil(blk);
        let table: Vec<i32> = (0..max_blocks).map(|i| perm[i % n_pages]).collect();

        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut rng = Lcg::new(0x51a7_c0de_u64 ^ ((past as u64) << 8) ^ (nq as u64));

        let q_f32: Vec<f32> = (0..n_heads * nq * d)
            .map(|_| rng.next_f32(-0.5, 0.5))
            .collect();
        let k_f32: Vec<f32> = (0..n_pages * blk * n_kv * d)
            .map(|_| rng.next_f32(-0.5, 0.5))
            .collect();
        let v_f32: Vec<f32> = (0..n_pages * blk * n_kv * d)
            .map(|_| rng.next_f32(-0.5, 0.5))
            .collect();
        let nk_f32: Vec<f32> = (0..n_kv * nq * d)
            .map(|_| rng.next_f32(-0.5, 0.5))
            .collect();
        let nv_f32: Vec<f32> = (0..n_kv * nq * d)
            .map(|_| rng.next_f32(-0.5, 0.5))
            .collect();

        let mut pos = Vec::with_capacity(nq + 5);
        pos.extend_from_slice(&[past as i32, nq as i32, max_blocks as i32, 0, nq as i32]);
        for row in 0..nq {
            let logical = past + row;
            let physical = table[logical / blk];
            pos.push(physical * (blk as i32) + (logical % blk) as i32);
        }

        let q_arr = f32_array(&mut ctx, &q_f32, &[1, n_heads as i32, nq as i32, d as i32]);
        let k_arr = f32_array(
            &mut ctx,
            &k_f32,
            &[n_pages as i32, blk as i32, n_kv as i32, d as i32],
        );
        let v_arr = f32_array(
            &mut ctx,
            &v_f32,
            &[n_pages as i32, blk as i32, n_kv as i32, d as i32],
        );
        let nk_arr = f32_array(&mut ctx, &nk_f32, &[1, n_kv as i32, nq as i32, d as i32]);
        let nv_arr = f32_array(&mut ctx, &nv_f32, &[1, n_kv as i32, nq as i32, d as i32]);
        let q = ctx.astype(q_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
        let kc = ctx.astype(k_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
        let vc = ctx.astype(v_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
        let nk = ctx.astype(nk_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
        let nv = ctx.astype(nv_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
        let bt = i32_array(&mut ctx, &table, &[1, max_blocks as i32]);
        let pos_arr = i32_array(&mut ctx, &pos, &[pos.len() as i32]);

        let arrays = [q, kc, vc, bt, nk, nv, pos_arr];
        let out = super::super::vector(
            &mut ctx,
            &arrays,
            n_heads as i32,
            n_kv as i32,
            d as i32,
            blk as i32,
            max_blocks as i32,
            0,
            nq as i32,
            (past + nq) as i32,
            false,
            window,
            scale,
        )
        .expect("dflash2 non-causal ring paged_attention::vector");

        let out_f32 = ctx.astype(out, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
        let out_f32 = ctx.contiguous(out_f32).unwrap();
        let mut outs = VectorArray::new();
        outs.append(out_f32);
        crate::mlx::eval(&outs).unwrap();
        let actual = unsafe {
            std::slice::from_raw_parts(mlx::mlx_array_data_float32(out_f32), n_heads * nq * d)
        };

        // Independent FP64 oracle for non-causal sliding window with ring-buffer wrap.
        let mut expected = vec![0.0f32; n_heads * nq * d];
        let ratio = n_heads / n_kv;
        let total = past + nq;
        let written_slots = &pos[5..];
        for h in 0..n_heads {
            let kh = h / ratio;
            for qi in 0..nq {
                let win_start = (past + qi).saturating_sub((window - 1) as usize);
                let mut scores = Vec::with_capacity(total - win_start);
                let mut max_s = f64::NEG_INFINITY;
                for t in win_start..total {
                    let source_row = if t >= past {
                        Some(t - past)
                    } else {
                        let slot = table[t / blk] * (blk as i32) + (t % blk) as i32;
                        written_slots.iter().position(|&s| s == slot)
                    };
                    let mut dot = 0.0f64;
                    for j in 0..d {
                        let kv = match source_row {
                            Some(sr) => nk_f32[(kh * nq + sr) * d + j] as f64,
                            None => {
                                let page = table[t / blk] as usize;
                                let off = t % blk;
                                k_f32[((page * blk + off) * n_kv + kh) * d + j] as f64
                            }
                        };
                        dot += (q_f32[(h * nq + qi) * d + j] as f64) * kv;
                    }
                    let sc = dot * (scale as f64);
                    if sc > max_s {
                        max_s = sc;
                    }
                    scores.push((sc, source_row, t));
                }
                let mut denom = 0.0f64;
                let exps: Vec<f64> = scores
                    .iter()
                    .map(|&(s, _, _)| {
                        let e = (s - max_s).exp();
                        denom += e;
                        e
                    })
                    .collect();
                for j in 0..d {
                    let mut acc = 0.0f64;
                    for (idx, &(_, source_row, t)) in scores.iter().enumerate() {
                        let vv = match source_row {
                            Some(sr) => nv_f32[(kh * nq + sr) * d + j] as f64,
                            None => {
                                let page = table[t / blk] as usize;
                                let off = t % blk;
                                v_f32[((page * blk + off) * n_kv + kh) * d + j] as f64
                            }
                        };
                        acc += (exps[idx] / denom) * vv;
                    }
                    expected[(h * nq + qi) * d + j] = acc as f32;
                }
            }
        }
        assert_matches_oracle(
            actual,
            &expected,
            5e-3,
            &format!("dflash2_noncausal_ring_past{past}_nq{nq}"),
        );
    }
}

#[test]
fn fp16_local_window_vector_preserves_partition_alignment_and_occupancy() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let n_heads = 6usize;
    let n_kv = 2usize;
    let blk = 256usize;
    let n_pages = 5usize;
    let length = 1023usize;
    let window = 3i32;
    let table: [i32; 5] = [3, 1, 4, 0, 2];

    for &d in &[64usize, 96, 128, 256] {
        let scale = 1.0f32 / (d as f32).sqrt();
        for &(nq, causal) in &[(1usize, true), (8, false), (8, true)] {
            let past = length - nq;
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut rng = Lcg::new(0x1023_0003u64 ^ ((d as u64) << 16) ^ (nq as u64));

            let q_f32: Vec<f32> = (0..n_heads * nq * d)
                .map(|_| rng.next_f32(-0.3, 0.3))
                .collect();
            let k_f32: Vec<f32> = (0..n_pages * blk * n_kv * d)
                .map(|_| rng.next_f32(-0.3, 0.3))
                .collect();
            let v_f32: Vec<f32> = (0..n_pages * blk * n_kv * d)
                .map(|_| rng.next_f32(-2000.0, 2000.0))
                .collect();
            let nk_f32: Vec<f32> = (0..n_kv * nq * d)
                .map(|_| rng.next_f32(-0.3, 0.3))
                .collect();
            let nv_f32: Vec<f32> = (0..n_kv * nq * d)
                .map(|_| rng.next_f32(-2000.0, 2000.0))
                .collect();

            let mut pos = vec![-1i32; nq + 5];
            pos[0] = past as i32;
            pos[1] = nq as i32;
            pos[2] = n_pages as i32;
            pos[3] = 0;
            pos[4] = 0;

            let q_arr = f32_array(&mut ctx, &q_f32, &[1, n_heads as i32, nq as i32, d as i32]);
            let k_arr = f32_array(
                &mut ctx,
                &k_f32,
                &[n_pages as i32, blk as i32, n_kv as i32, d as i32],
            );
            let v_arr = f32_array(
                &mut ctx,
                &v_f32,
                &[n_pages as i32, blk as i32, n_kv as i32, d as i32],
            );
            let nk_arr = f32_array(&mut ctx, &nk_f32, &[1, n_kv as i32, nq as i32, d as i32]);
            let nv_arr = f32_array(&mut ctx, &nv_f32, &[1, n_kv as i32, nq as i32, d as i32]);
            let q = ctx.astype(q_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
            let kc = ctx.astype(k_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
            let vc = ctx.astype(v_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
            let nk = ctx.astype(nk_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
            let nv = ctx.astype(nv_arr, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
            let bt = i32_array(&mut ctx, &table, &[1, n_pages as i32]);
            let pos_arr = i32_array(&mut ctx, &pos, &[pos.len() as i32]);

            let arrays = [q, kc, vc, bt, nk, nv, pos_arr];
            let out = super::super::vector(
                &mut ctx,
                &arrays,
                n_heads as i32,
                n_kv as i32,
                d as i32,
                blk as i32,
                n_pages as i32,
                0,
                nq as i32,
                length as i32,
                causal,
                window,
                scale,
            )
            .expect("window=3 paged_attention::vector");

            // Compare bit-for-bit against MLX FP32 SDPA with the exact additive mask.
            let mut dense_k = vec![0.0f32; n_heads * length * d];
            let mut dense_v = vec![0.0f32; n_heads * length * d];
            let ratio = n_heads / n_kv;
            for h in 0..n_heads {
                let kh = h / ratio;
                for t in 0..length {
                    for j in 0..d {
                        let (kv_val, vv_val) = if t < past {
                            let page = table[t / blk] as usize;
                            let off = t % blk;
                            let idx = ((page * blk + off) * n_kv + kh) * d + j;
                            (k_f32[idx], v_f32[idx])
                        } else {
                            let idx = (kh * nq + (t - past)) * d + j;
                            (nk_f32[idx], nv_f32[idx])
                        };
                        dense_k[(h * length + t) * d + j] = kv_val;
                        dense_v[(h * length + t) * d + j] = vv_val;
                    }
                }
            }
            let q_ref = ctx.astype(q, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
            let k_dense_f32 = f32_array(
                &mut ctx,
                &dense_k,
                &[1, n_heads as i32, length as i32, d as i32],
            );
            let v_dense_f32 = f32_array(
                &mut ctx,
                &dense_v,
                &[1, n_heads as i32, length as i32, d as i32],
            );
            let k_f16 = ctx
                .astype(k_dense_f32, mlx::mlx_dtype__MLX_FLOAT16)
                .unwrap();
            let v_f16 = ctx
                .astype(v_dense_f32, mlx::mlx_dtype__MLX_FLOAT16)
                .unwrap();
            let k_ref = ctx.astype(k_f16, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
            let v_ref = ctx.astype(v_f16, mlx::mlx_dtype__MLX_FLOAT32).unwrap();
            let mut mask = vec![0.0f32; nq * length];
            for qi in 0..nq {
                let row = past + qi;
                for col in 0..length {
                    if (causal && col > row) || col + (window as usize) <= row {
                        mask[qi * length + col] = f32::NEG_INFINITY;
                    }
                }
            }
            let mask_arr = f32_array(&mut ctx, &mask, &[1, 1, nq as i32, length as i32]);
            let ref_f32 = ctx
                .emit(|res, s| unsafe {
                    mlx::mlx_fast_scaled_dot_product_attention(
                        res,
                        q_ref,
                        k_ref,
                        v_ref,
                        scale,
                        -1,
                        c"".as_ptr(),
                        mask_arr,
                        mlx::mlx_array {
                            ctx: std::ptr::null_mut(),
                        },
                        false,
                        s,
                    )
                })
                .unwrap();
            let ref_f16 = ctx.astype(ref_f32, mlx::mlx_dtype__MLX_FLOAT16).unwrap();
            let out_c = ctx.contiguous(out).unwrap();
            let ref_c = ctx.contiguous(ref_f16).unwrap();
            let mut outs = VectorArray::new();
            outs.append(out_c);
            outs.append(ref_c);
            crate::mlx::eval(&outs).unwrap();
            let actual_bits = unsafe {
                std::slice::from_raw_parts(
                    mlx::mlx_array_data_float16(out_c).cast::<u16>(),
                    n_heads * nq * d,
                )
            };
            let ref_bits = unsafe {
                std::slice::from_raw_parts(
                    mlx::mlx_array_data_float16(ref_c).cast::<u16>(),
                    n_heads * nq * d,
                )
            };
            assert_eq!(
                actual_bits, ref_bits,
                "d={d}, nq={nq}, causal={causal}: bit-exact FP16 parity with MLX FP32 SDPA failed"
            );
        }
    }
}

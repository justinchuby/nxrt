//! Regression tests for in-place KV-cache growth in the default-domain
//! `Attention` kernel. DeepSeek-V2-Lite (MLA) binds the `present_key` /
//! `present_value` outputs onto the SAME device buffer as the `past_key` /
//! `past_value` inputs. `build_kv` re-lays-out the whole cache at a WIDER
//! per-head stride (`total_seq` vs `past_seq`) in that shared buffer, so a
//! head's current-token write collides with the next head's past read across
//! unordered CUDA threads — nondeterministic for every head > 0. The fix
//! stages the rebuild into a disjoint scratch buffer and copies it back, so
//! the aliased result must equal a non-aliased reference and be stable across
//! repeated runs.
use super::*;
use nxrt_ep_api::{DevicePtr, DevicePtrMut};
use nxrt_ir::{DeviceId, compute_contiguous_strides};
use std::ffi::c_void;

fn maybe_runtime() -> Option<crate::test_support::NativeRuntimeFixture> {
    crate::test_support::maybe_native_runtime()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// Deterministic pseudo-random fill in [-1, 1).
fn fill(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e3779b97f4a7c15);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0
        })
        .collect()
}

#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
fn masked_external_fp16_cache_reads_stable_capacity_without_rebuilding_kv() {
    use crate::runtime::NativeDeviceAllocation;
    use nxrt_memory_api::MemoryRole;

    let (_provider, rt) = maybe_runtime().expect("masked FP16 cache test requires CUDA device 0");
    let device = DeviceId::cuda(0);
    let allocate = |bytes| {
        NativeDeviceAllocation::allocate_shared(
            &rt,
            bytes,
            MemoryRole::Workspace { step_scoped: false },
        )
        .unwrap()
    };
    let kernel = StandardAttentionKernel {
        window: AttentionWindow::default(),
        runtime: rt.clone(),
        narrow_kv_storage: true,
        recorded_singleton_flash: false,
        scale: None,
        is_causal: true,
        q_num_heads: None,
        kv_num_heads: None,
        qk_matmul_output_mode: 0,
        softcap: 0.,
        output_slots: [true, false, false, false],
        since_version: 25,
        warm_state: Mutex::new(None),
    };
    let encode = |values: &[f32]| {
        values
            .iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let capacity = 6;
    let q = allocate(16);
    let k = allocate(2 * 6 * 2);
    let v = allocate(2 * 6 * 2);
    let mask = allocate(capacity);
    let live = allocate(8);
    let y = allocate(16);
    let keys = encode(&[0., 0., 0., 1., 9., 9., 0., 2., 0., 0., 9., 9.]);
    let values = encode(&[
        2., 4., 8., 16., 1000., 1000., 10., 20., 40., 80., 1000., 1000.,
    ]);
    // SAFETY: each upload fits the owner and completes before changing Host bytes.
    unsafe {
        rt.htod(&f32_bytes(&[1.; 4]), q.ptr()).unwrap();
        rt.htod(&keys, k.ptr()).unwrap();
        rt.htod(&values, v.ptr()).unwrap();
    }
    let read = |ptr, len| {
        let mut bytes = vec![0; len];
        // SAFETY: callers use a live allocation and its valid byte range.
        unsafe { rt.dtoh(&mut bytes, ptr).unwrap() };
        bytes
    };
    let kv_shape = [1, 2, capacity, 1];
    let kv_strides = compute_contiguous_strides(&kv_shape).unwrap();
    assert_eq!(kv_strides, [12, 6, 1, 1]);
    let dp = |ptr: CUdeviceptr| DevicePtr(ptr as *const c_void);
    let dpm = |ptr: CUdeviceptr| DevicePtrMut(ptr as *mut c_void);
    let run = |rows, length: i64, visibility: [u8; 6], mask_shape: &[usize]| {
        let q_shape = [1, 2, rows, 1];
        let strides = compute_contiguous_strides(&q_shape).unwrap();
        let mask_strides = compute_contiguous_strides(mask_shape).unwrap();
        let inputs = [
            TensorView::new(dp(q.ptr()), DataType::Float32, &q_shape, &strides, device),
            TensorView::new(
                dp(k.ptr()),
                DataType::Float16,
                &kv_shape,
                &kv_strides,
                device,
            ),
            TensorView::new(
                dp(v.ptr()),
                DataType::Float16,
                &kv_shape,
                &kv_strides,
                device,
            ),
            TensorView::new(
                dp(mask.ptr()),
                DataType::Bool,
                mask_shape,
                &mask_strides,
                device,
            ),
            TensorView::absent(DataType::Float16),
            TensorView::absent(DataType::Float16),
            TensorView::new(dp(live.ptr()), DataType::Int64, &[1], &[1], device),
        ];
        let mut outputs = [TensorMut::new(
            dpm(y.ptr()),
            DataType::Float32,
            &q_shape,
            &strides,
            device,
        )];
        // SAFETY: the buffers remain owned and every upload matches its allocation.
        unsafe {
            rt.htod(&visibility, mask.ptr()).unwrap();
            rt.htod(&length.to_le_bytes(), live.ptr()).unwrap();
            rt.htod(&[0xff; 16], y.ptr()).unwrap();
        }
        if mask_shape == [1, 3, 1, 2] {
            kernel.run(&inputs, &mut outputs, None)?;
        } else {
            execute_prepared(&kernel, &inputs, &mut outputs)?;
        }
        Ok::<_, EpError>(bytes_f32(&read(y.ptr(), 8 * rows)))
    };
    let actual = run(2, 4, [0, 1, 0, 1, 1, 1], &[1, 1, 1, 6]).unwrap();
    let (e, e2) = (1_f32.exp(), 2_f32.exp());
    for (actual, expected) in actual.into_iter().zip([
        4.,
        (4. + 16. * e) / (1. + e),
        20.,
        (20. * e2 + 80.) / (1. + e2),
    ]) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "CUDA {actual} vs masked expected {expected}"
        );
    }
    assert_eq!(
        run(1, 2, [0, 1, 0, 1, 1, 1], &[1, 1, 1, 6]).unwrap(),
        [4., 20.]
    );
    assert_eq!(run(1, 4, [0; 6], &[1, 1, 1, 6]).unwrap(), [0., 0.]);
    assert_eq!(
        run(1, 4, [0, 1, 1, 1, 1, 1], &[1, 1, 1, 2]).unwrap(),
        [4., 20.],
        "a short mask must still hide later valid cache positions"
    );
    let dirty_keys = encode(&[
        0.,
        0.,
        f32::NAN,
        f32::INFINITY,
        9.,
        9.,
        0.,
        2.,
        f32::NEG_INFINITY,
        f32::NAN,
        9.,
        9.,
    ]);
    let dirty_values = encode(&[
        2.,
        4.,
        f32::NAN,
        f32::INFINITY,
        1000.,
        1000.,
        10.,
        20.,
        f32::NEG_INFINITY,
        f32::NAN,
        1000.,
        1000.,
    ]);
    // Model the inactive bank bytes left by a longer, fenced but refused
    // attempt. Keep the owners and strides, and only certify two rows on retry.
    // SAFETY: the fixed owners cover the complete fixtures.
    unsafe {
        rt.htod(&dirty_keys, k.ptr()).unwrap();
        rt.htod(&dirty_values, v.ptr()).unwrap();
    }
    assert!(
        run(2, 4, [0; 6], &[1, 3, 1, 2])
            .unwrap_err()
            .to_string()
            .contains("cannot address")
    );
    assert_eq!(
        read(y.ptr(), 16),
        [0xff; 16],
        "invalid mask cannot publish Y"
    );
    let sparse = [0, 1, 0, 1, 1, 1];
    assert_eq!(
        run(2, 2, sparse, &[1, 1, 1, 6]).unwrap(),
        [0., 4., 0., 20.],
        "Flash prefill must exclude the dirty tail, including an all-masked causal row"
    );
    assert_eq!(
        run(1, 2, sparse, &[1, 1, 1, 6]).unwrap(),
        [4., 20.],
        "singleton must not multiply a masked probability by nonfinite tail V"
    );
    assert_eq!(run(1, 2, [0; 6], &[1, 1, 1, 6]).unwrap(), [0., 0.]);
    assert_eq!(run(1, 0, [1; 6], &[1, 1, 1, 6]).unwrap(), [0., 0.]);
    assert_eq!(
        read(k.ptr(), dirty_keys.len()),
        dirty_keys,
        "reader cannot mutate K"
    );
    assert_eq!(
        read(v.ptr(), dirty_values.len()),
        dirty_values,
        "reader cannot mutate V"
    );
}

/// Reproduces the DeepSeek MLA decode step: multi-head KV cache grown by one
/// token, with `present` optionally aliasing `past` in one device buffer.
#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
fn decode_kv_growth_alias_matches_reference_and_is_deterministic() {
    let Some((_provider, rt)) = maybe_runtime() else {
        eprintln!("skipping: no CUDA device available");
        return;
    };
    let device = DeviceId::cuda(0);

    // MLA-flavoured shape: multi-head, asymmetric K (192-style) vs V head size.
    let heads = 4usize;
    let past = 3usize;
    let qlen = 1usize;
    let total = past + qlen;
    let kdim = 6usize; // key/query head size
    let vdim = 4usize; // value head size

    // Fixed inputs.
    let q = fill(heads * qlen * kdim, 1);
    let k_cur = fill(heads * qlen * kdim, 2);
    let v_cur = fill(heads * qlen * vdim, 3);
    let past_k = fill(heads * past * kdim, 4);
    let past_v = fill(heads * past * vdim, 5);

    let kernel = StandardAttentionKernel {
        window: AttentionWindow::default(),
        runtime: rt.clone(),
        narrow_kv_storage: false,
        recorded_singleton_flash: false,
        scale: None,
        is_causal: true,
        q_num_heads: Some(heads),
        kv_num_heads: Some(heads),
        qk_matmul_output_mode: 0,
        softcap: 0.0,
        output_slots: [true, true, true, false],
        since_version: 24,
        warm_state: Mutex::new(None),
    };

    // Runs one decode step; when `alias` the present KV outputs share the
    // past KV buffers. `governed` routes the score + staged K/V composite
    // through an executor-shaped prepared workspace.
    let run = |alias: bool| -> Vec<f32> {
        let q_sh = [1usize, heads, qlen, kdim];
        let kcur_sh = [1usize, heads, qlen, kdim];
        let vcur_sh = [1usize, heads, qlen, vdim];
        let pastk_sh = [1usize, heads, past, kdim];
        let pastv_sh = [1usize, heads, past, vdim];
        let presk_sh = [1usize, heads, total, kdim];
        let presv_sh = [1usize, heads, total, vdim];
        let y_sh = [1usize, heads, qlen, vdim];

        let q_st = compute_contiguous_strides(&q_sh)
            .expect("fixture shape has representable contiguous strides");
        let kcur_st = compute_contiguous_strides(&kcur_sh)
            .expect("fixture shape has representable contiguous strides");
        let vcur_st = compute_contiguous_strides(&vcur_sh)
            .expect("fixture shape has representable contiguous strides");
        let pastk_st = compute_contiguous_strides(&pastk_sh)
            .expect("fixture shape has representable contiguous strides");
        let pastv_st = compute_contiguous_strides(&pastv_sh)
            .expect("fixture shape has representable contiguous strides");
        let presk_st = compute_contiguous_strides(&presk_sh)
            .expect("fixture shape has representable contiguous strides");
        let presv_st = compute_contiguous_strides(&presv_sh)
            .expect("fixture shape has representable contiguous strides");
        let y_st = compute_contiguous_strides(&y_sh)
            .expect("fixture shape has representable contiguous strides");

        // Cache buffers sized for the grown (total) length.
        let key_cap = heads * total * kdim * 4;
        let val_cap = heads * total * vdim * 4;
        let q_bytes = f32_bytes(&q);
        let kcur_bytes = f32_bytes(&k_cur);
        let vcur_bytes = f32_bytes(&v_cur);

        unsafe {
            let key_buf = rt.alloc_raw(key_cap).unwrap();
            let val_buf = rt.alloc_raw(val_cap).unwrap();
            let q_buf = rt.alloc_raw(q_bytes.len()).unwrap();
            let kcur_buf = rt.alloc_raw(kcur_bytes.len()).unwrap();
            let vcur_buf = rt.alloc_raw(vcur_bytes.len()).unwrap();
            // Past occupies the dense [heads, past, dim] prefix of the cache buffer.
            rt.htod(&f32_bytes(&past_k), key_buf).unwrap();
            rt.htod(&f32_bytes(&past_v), val_buf).unwrap();
            rt.htod(&q_bytes, q_buf).unwrap();
            rt.htod(&kcur_bytes, kcur_buf).unwrap();
            rt.htod(&vcur_bytes, vcur_buf).unwrap();

            let (presk_buf, presv_buf) = if alias {
                (key_buf, val_buf)
            } else {
                (
                    rt.alloc_raw(key_cap).unwrap(),
                    rt.alloc_raw(val_cap).unwrap(),
                )
            };
            let y_buf = rt.alloc_raw(heads * qlen * vdim * 4).unwrap();
            let dp = |p: CUdeviceptr| DevicePtr(p as *const c_void);
            let dpm = |p: CUdeviceptr| DevicePtrMut(p as *mut c_void);

            let inputs = [
                TensorView::new(dp(q_buf), DataType::Float32, &q_sh, &q_st, device),
                TensorView::new(dp(kcur_buf), DataType::Float32, &kcur_sh, &kcur_st, device),
                TensorView::new(dp(vcur_buf), DataType::Float32, &vcur_sh, &vcur_st, device),
                TensorView::absent(DataType::Float32),
                TensorView::new(dp(key_buf), DataType::Float32, &pastk_sh, &pastk_st, device),
                TensorView::new(dp(val_buf), DataType::Float32, &pastv_sh, &pastv_st, device),
            ];
            let mut outputs = [
                TensorMut::new(dpm(y_buf), DataType::Float32, &y_sh, &y_st, device),
                TensorMut::new(
                    dpm(presk_buf),
                    DataType::Float32,
                    &presk_sh,
                    &presk_st,
                    device,
                ),
                TensorMut::new(
                    dpm(presv_buf),
                    DataType::Float32,
                    &presv_sh,
                    &presv_st,
                    device,
                ),
            ];

            execute_prepared(&kernel, &inputs, &mut outputs).unwrap();

            let mut y_bytes = vec![0u8; heads * qlen * vdim * 4];
            rt.dtoh(&mut y_bytes, y_buf).unwrap();

            rt.free_raw(key_buf).unwrap();
            rt.free_raw(val_buf).unwrap();
            rt.free_raw(q_buf).unwrap();
            rt.free_raw(kcur_buf).unwrap();
            rt.free_raw(vcur_buf).unwrap();
            rt.free_raw(y_buf).unwrap();
            if !alias {
                rt.free_raw(presk_buf).unwrap();
                rt.free_raw(presv_buf).unwrap();
            }
            bytes_f32(&y_bytes)
        }
    };

    // Non-aliased present/past buffers give the race-free ground truth.
    let reference = run(false);
    // Prepared aliased execution must reproduce the disjoint reference and
    // remain stable across repeated uses of the same kernel.
    let aliased = run(true);
    assert_eq!(
        aliased, reference,
        "in-place KV-cache growth (present aliases past) must match the non-aliased reference"
    );
    assert_eq!(
        run(true),
        reference,
        "governed staged KV growth must match the non-aliased reference"
    );
    for i in 0..4 {
        assert_eq!(
            run(true),
            aliased,
            "aliased KV-cache growth must be deterministic across runs (iteration {i})"
        );
    }
}

/// Fixed-capacity / fixed-slot append path (the eager perf deliverable):
/// when the `present` KV output is bound at a *physical capacity* wider than
/// the valid length, `build_kv` must lay the cache out at the CAPACITY
/// per-head stride and append the new token into slot `[past_seq]`, while the
/// attention read is bounded to the valid `[0, total_seq)` rows. Physical
/// slots `[total_seq, cap)` hold uninitialised padding that must never be
/// read. This guards against a regression to reading the KV tensor *extent*
/// as the sequence length: if the kernel used `cap` (or the padded buffer) as
/// the loop bound it would fold the non-zero padding into the scores and
/// diverge from the dense reference.
#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
fn decode_kv_capacity_append_matches_reference_and_ignores_padding() {
    let Some((_provider, rt)) = maybe_runtime() else {
        eprintln!("skipping: no CUDA device available");
        return;
    };
    let device = DeviceId::cuda(0);

    let heads = 4usize;
    let past = 3usize;
    let qlen = 1usize;
    let total = past + qlen;
    let kdim = 6usize;
    let vdim = 4usize;

    let q = fill(heads * qlen * kdim, 1);
    let k_cur = fill(heads * qlen * kdim, 2);
    let v_cur = fill(heads * qlen * vdim, 3);
    let past_k = fill(heads * past * kdim, 4);
    let past_v = fill(heads * past * vdim, 5);

    let kernel = |kv: DataType| StandardAttentionKernel {
        window: AttentionWindow::default(),
        runtime: rt.clone(),
        narrow_kv_storage: kv != DataType::Float32,
        recorded_singleton_flash: false,
        scale: None,
        is_causal: true,
        q_num_heads: Some(heads),
        kv_num_heads: Some(heads),
        qk_matmul_output_mode: 0,
        softcap: 0.0,
        output_slots: [true, true, true, false],
        since_version: 24,
        warm_state: Mutex::new(None),
    };

    // Lay a `[heads, valid, dim]` contiguous tensor into a `[heads, cap, dim]`
    // capacity-strided buffer; the padding `[valid, cap)` is filled with
    // `garbage` to prove the kernel never reads it.
    let cap_strided =
        |rows: &[f32], valid: usize, dim: usize, cap: usize, garbage: f32| -> Vec<f32> {
            let mut buf = vec![garbage; heads * cap * dim];
            for h in 0..heads {
                for t in 0..valid {
                    for d in 0..dim {
                        buf[(h * cap + t) * dim + d] = rows[(h * valid + t) * dim + d];
                    }
                }
            }
            buf
        };

    // `cap == total` + non-aliased is the dense, race-free ground truth.
    // `cap > total` + aliased is the fixed-slot capacity append under test.
    // Float16 K/V is the narrow storage form (Float32 query arithmetic).
    let encode = |values: &[f32], kv: DataType| -> Vec<u8> {
        match kv {
            DataType::Float16 => values
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect(),
            _ => f32_bytes(values),
        }
    };
    let run = |alias: bool, cap: usize, kv: DataType| -> Vec<f32> {
        let kernel = kernel(kv);
        let esz = kv.storage_bytes(1);
        let q_sh = [1usize, heads, qlen, kdim];
        let kcur_sh = [1usize, heads, qlen, kdim];
        let vcur_sh = [1usize, heads, qlen, vdim];
        let pastk_sh = [1usize, heads, past, kdim];
        let pastv_sh = [1usize, heads, past, vdim];
        let presk_sh = [1usize, heads, cap, kdim];
        let presv_sh = [1usize, heads, cap, vdim];
        let y_sh = [1usize, heads, qlen, vdim];

        let q_st = compute_contiguous_strides(&q_sh)
            .expect("fixture shape has representable contiguous strides");
        let kcur_st = compute_contiguous_strides(&kcur_sh)
            .expect("fixture shape has representable contiguous strides");
        let vcur_st = compute_contiguous_strides(&vcur_sh)
            .expect("fixture shape has representable contiguous strides");
        let pastk_st = compute_contiguous_strides(&pastk_sh)
            .expect("fixture shape has representable contiguous strides");
        let pastv_st = compute_contiguous_strides(&pastv_sh)
            .expect("fixture shape has representable contiguous strides");
        let presk_st = compute_contiguous_strides(&presk_sh)
            .expect("fixture shape has representable contiguous strides");
        let presv_st = compute_contiguous_strides(&presv_sh)
            .expect("fixture shape has representable contiguous strides");
        let y_st = compute_contiguous_strides(&y_sh)
            .expect("fixture shape has representable contiguous strides");

        let key_cap_bytes = heads * cap * kdim * esz;
        let val_cap_bytes = heads * cap * vdim * esz;
        // The kernel reads `past` at the *past_cap* per-head stride: the full
        // physical capacity `cap` for the capacity/fixed-slot path (aliased,
        // cap > total), or the dense valid `past` length otherwise. Lay the
        // past buffer out at exactly that stride, with non-zero padding in the
        // physical slots beyond the valid length so a stride/bound regression
        // is caught.
        let capacity_case = alias && cap > total;
        let pcap = if capacity_case { cap } else { past };
        let key_init = cap_strided(&past_k, past, kdim, pcap, 7.5);
        let val_init = cap_strided(&past_v, past, vdim, pcap, -4.25);
        let key_past_bytes = heads * pcap * kdim * esz;
        let val_past_bytes = heads * pcap * vdim * esz;
        let q_bytes = f32_bytes(&q);
        let kcur_bytes = encode(&k_cur, kv);
        let vcur_bytes = encode(&v_cur, kv);

        unsafe {
            let key_buf = rt.alloc_raw(key_past_bytes.max(key_cap_bytes)).unwrap();
            let val_buf = rt.alloc_raw(val_past_bytes.max(val_cap_bytes)).unwrap();
            let q_buf = rt.alloc_raw(q_bytes.len()).unwrap();
            let kcur_buf = rt.alloc_raw(kcur_bytes.len()).unwrap();
            let vcur_buf = rt.alloc_raw(vcur_bytes.len()).unwrap();
            rt.htod(&encode(&key_init, kv), key_buf).unwrap();
            rt.htod(&encode(&val_init, kv), val_buf).unwrap();
            rt.htod(&q_bytes, q_buf).unwrap();
            rt.htod(&kcur_bytes, kcur_buf).unwrap();
            rt.htod(&vcur_bytes, vcur_buf).unwrap();

            let (presk_buf, presv_buf) = if alias {
                (key_buf, val_buf)
            } else {
                (
                    rt.alloc_raw(key_cap_bytes).unwrap(),
                    rt.alloc_raw(val_cap_bytes).unwrap(),
                )
            };
            let y_buf = rt.alloc_raw(heads * qlen * vdim * 4).unwrap();

            let dp = |p: CUdeviceptr| DevicePtr(p as *const c_void);
            let dpm = |p: CUdeviceptr| DevicePtrMut(p as *mut c_void);

            let inputs = [
                TensorView::new(dp(q_buf), DataType::Float32, &q_sh, &q_st, device),
                TensorView::new(dp(kcur_buf), kv, &kcur_sh, &kcur_st, device),
                TensorView::new(dp(vcur_buf), kv, &vcur_sh, &vcur_st, device),
                TensorView::absent(DataType::Float32),
                TensorView::new(dp(key_buf), kv, &pastk_sh, &pastk_st, device),
                TensorView::new(dp(val_buf), kv, &pastv_sh, &pastv_st, device),
            ];
            let mut outputs = [
                TensorMut::new(dpm(y_buf), DataType::Float32, &y_sh, &y_st, device),
                TensorMut::new(dpm(presk_buf), kv, &presk_sh, &presk_st, device),
                TensorMut::new(dpm(presv_buf), kv, &presv_sh, &presv_st, device),
            ];

            execute_prepared(&kernel, &inputs, &mut outputs).unwrap();

            let mut y_bytes = vec![0u8; heads * qlen * vdim * 4];
            rt.dtoh(&mut y_bytes, y_buf).unwrap();

            rt.free_raw(key_buf).unwrap();
            rt.free_raw(val_buf).unwrap();
            rt.free_raw(q_buf).unwrap();
            rt.free_raw(kcur_buf).unwrap();
            rt.free_raw(vcur_buf).unwrap();
            rt.free_raw(y_buf).unwrap();
            if !alias {
                rt.free_raw(presk_buf).unwrap();
                rt.free_raw(presv_buf).unwrap();
            }
            bytes_f32(&y_bytes)
        }
    };

    // Float16 is the narrow StorageAttention form, which must take the same
    // fixed-slot capacity append as Float32.
    for kv in [DataType::Float32, DataType::Float16] {
        // Dense reference at exactly the valid length (no padding).
        let reference = run(false, total, kv);
        // Fixed-slot append into a wider physical capacity with non-zero
        // padding must reproduce the reference exactly (padding ignored)
        // and be stable.
        let capacity = run(true, total + 5, kv);
        assert_eq!(
            run(false, total + 5, kv),
            reference,
            "{kv:?} a dense past copied into a wider, separately bound present \
                 must be read at its own stride"
        );
        assert_eq!(
            capacity, reference,
            "{kv:?} capacity/fixed-slot KV append must match the dense reference and \
                 ignore the non-zero physical padding beyond the valid length"
        );
        for i in 0..4 {
            assert_eq!(
                run(true, total + 5, kv),
                capacity,
                "{kv:?} capacity KV append must be deterministic across runs (iteration {i})"
            );
        }
    }
}

/// The on-device valid-length ABI must be correct for BOTH decode and
/// prefill: scanning the LAST query row of the additive mask returns
/// `total_seq` for a single-token decode and `prompt_len` for a multi-token
/// causal prefill. This locks the last-row behavior — a row-0 (decode-only)
/// scan would wrongly report 1 for a causal prefill mask, so this test fails
/// if the kernel reverts to scanning row 0 or to host shape metadata.
#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
fn derive_len_reads_valid_length_from_device_for_prefill_and_decode() {
    let Some((_provider, rt)) = maybe_runtime() else {
        eprintln!("skipping: no CUDA device available");
        return;
    };
    let kernel = StandardAttentionKernel {
        window: AttentionWindow::default(),
        runtime: rt.clone(),
        narrow_kv_storage: false,
        recorded_singleton_flash: false,
        scale: None,
        is_causal: false,
        q_num_heads: Some(1),
        kv_num_heads: Some(1),
        qk_matmul_output_mode: 0,
        softcap: 0.0,
        output_slots: [true, false, false, false],
        since_version: 24,
        warm_state: Mutex::new(None),
    };
    const NEG: f32 = -65504.0;
    let mask_kind = 1i32; // f32 additive bias

    // Launch derive_len over `mask` scanning the row at `row_base` and read
    // the device-written i32 back to the host.
    let derive_batch =
        |mask: &[f32], batch: usize, key_len: u64, row_base: u64, batch_stride: u64| -> Vec<i32> {
            let mask_buf = rt.alloc_raw(mask.len() * 4).unwrap();
            unsafe { rt.htod(&f32_bytes(mask), mask_buf).unwrap() };
            let out_buf = rt.alloc_raw(batch * std::mem::size_of::<i32>()).unwrap();
            kernel
                .launch_derive_len(
                    mask_buf,
                    mask_kind,
                    batch,
                    key_len,
                    row_base,
                    batch_stride,
                    out_buf,
                )
                .unwrap();
            rt.synchronize().unwrap();
            let mut out = vec![0u8; batch * 4];
            unsafe { rt.dtoh(&mut out, out_buf).unwrap() };
            unsafe { rt.free_raw(mask_buf).unwrap() };
            unsafe { rt.free_raw(out_buf).unwrap() };
            out.chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
    let derive = |mask: &[f32], key_len: u64, row_base: u64| -> i32 {
        derive_batch(mask, 1, key_len, row_base, 0)[0]
    };

    // Decode: mask row [1,1,1,cap] with `total` valid then padding.
    let cap = 8u64;
    let total = 5i32;
    let mut decode = vec![0.0f32; total as usize];
    decode.extend(std::iter::repeat_n(NEG, cap as usize - total as usize));
    assert_eq!(
        derive(&decode, cap, 0),
        total,
        "decode: device valid length must equal total_seq"
    );

    // Ragged batch=2 decode: mask [2,1,1,cap] with distinct valid lengths [2, 5].
    let mut ragged = Vec::with_capacity(2 * cap as usize);
    for valid in [2usize, 5usize] {
        ragged.extend(std::iter::repeat_n(0.0f32, valid));
        ragged.extend(std::iter::repeat_n(NEG, cap as usize - valid));
    }
    assert_eq!(
        derive_batch(&ragged, 2, cap, 0, cap),
        vec![2, 5],
        "ragged batch: derive_len must return each row's own valid length"
    );

    // Prefill: causal mask [1,1,prompt_len,cap], row i valid for keys [0,i].
    let prompt_len = 4usize;
    let mut prefill = Vec::with_capacity(prompt_len * cap as usize);
    for i in 0..prompt_len {
        for j in 0..cap as usize {
            prefill.push(if j <= i { 0.0 } else { NEG });
        }
    }
    let last_row_base = (prompt_len as u64 - 1) * cap;
    assert_eq!(
        derive(&prefill, cap, last_row_base),
        prompt_len as i32,
        "prefill: last-row scan must return prompt_len"
    );
    // Row 0 (the decode-only bug) reports 1 for a causal prefill mask, which
    // is why the ABI scans the last query row.
    assert_eq!(
        derive(&prefill, cap, 0),
        1,
        "row-0 scan reports 1 for a causal prefill mask (decode-only bug guard)"
    );

    // Wide-context decode spanning many thread strides (key_len > the 256
    // reduction threads) with an unaligned frontier: locks the block-parallel
    // min-index reduction against the prior serial scan. The valid run is
    // [0, wide_total) followed by padding; the derived length must be exactly
    // wide_total regardless of which thread stride owns the frontier.
    let wide_cap = 2600u64;
    for wide_total in [1i32, 255, 256, 257, 617, 2599, 2600] {
        let mut wide = vec![0.0f32; wide_total as usize];
        wide.extend(std::iter::repeat_n(
            NEG,
            wide_cap as usize - wide_total as usize,
        ));
        assert_eq!(
            derive(&wide, wide_cap, 0),
            wide_total,
            "wide decode: parallel frontier must equal valid length {wide_total}"
        );
    }
}

/// Capture eligibility of the default-domain Attention path is gated on a
/// warmed, fixed-capacity, device-valid-length single-token decode step: the
/// kernel only reports `Supported` after such a step records its capture
/// signature. A fresh kernel (and every eager/dense/growing path, which never
/// records a signature) must decline capture. This locks the gate — the test
/// fails if `capture_support` reverts to unconditionally returning `Supported`
/// or the device-valid-length signature requirement is dropped.
#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
fn capture_support_gated_on_warmed_device_valid_length_signature() {
    let Some((_provider, rt)) = maybe_runtime() else {
        eprintln!("skipping: no CUDA device available");
        return;
    };
    let kernel = StandardAttentionKernel {
        window: AttentionWindow::default(),
        runtime: rt.clone(),
        narrow_kv_storage: false,
        recorded_singleton_flash: false,
        scale: None,
        is_causal: false,
        q_num_heads: Some(1),
        kv_num_heads: Some(1),
        qk_matmul_output_mode: 0,
        softcap: 0.0,
        output_slots: [true, false, false, false],
        since_version: 24,
        warm_state: Mutex::new(None),
    };
    // No warmed decode step yet -> capture declined.
    assert!(
        !matches!(
            kernel.capture_support(),
            nxrt_ep_api::CaptureSupport::Supported
        ),
        "fresh kernel must decline capture until a fixed-capacity device-valid-length decode step is warmed"
    );
    // Simulate a warmed single-token decode step recording its signature.
    *kernel.warm_state.lock().unwrap() = Some(StdAttnCaptureSignature {
        dtype: DataType::Float16,
        inputs: Vec::new(),
        outputs: Vec::new(),
        batch: 1,
        q_heads: 1,
        kv_heads: 1,
        q_seq: 1,
        key_cap: 4096,
        head_size: 192,
        v_head_size: 128,
        workspace_base: 256,
        workspace_bytes: 4096,
        split: None,
        default_offset: 0,
    });
    assert!(
        matches!(
            kernel.capture_support(),
            nxrt_ep_api::CaptureSupport::Supported
        ),
        "capture must be Supported once a device-valid-length single-token decode step is warmed"
    );
}
#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
fn shared_workspace_capture_controls_survive_overwrite_and_require_real_pins() {
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_memory_api::MemoryRole;
    let ep = crate::CudaExecutionProvider::new_default()
        .expect("Attention capture regression requires CUDA");
    let rt = ep.runtime();
    let make_kernel = || StandardAttentionKernel {
        runtime: rt.clone(),
        narrow_kv_storage: false,
        recorded_singleton_flash: false,
        scale: None,
        is_causal: true,
        window: AttentionWindow::default(),
        q_num_heads: None,
        kv_num_heads: None,
        qk_matmul_output_mode: 0,
        softcap: 0.0,
        output_slots: [true, true, true, false],
        since_version: 24,
        warm_state: Mutex::new(None),
    };
    let first = make_kernel();
    let second = make_kernel();
    let q = rt.alloc_raw(8).unwrap();
    let k = rt.alloc_raw(8).unwrap();
    let v = rt.alloc_raw(8).unwrap();
    let key_a = rt.alloc_raw(16).unwrap();
    let value_a = rt.alloc_raw(16).unwrap();
    let key_b = rt.alloc_raw(24).unwrap();
    let value_b = rt.alloc_raw(24).unwrap();
    let y_a = rt.alloc_raw(8).unwrap();
    let y_b = rt.alloc_raw(8).unwrap();
    // SAFETY: each allocation covers its exact typed source bytes.
    unsafe {
        rt.htod(&f32_bytes(&[1.0, 0.5]), q).unwrap();
        rt.htod(&f32_bytes(&[0.25, 1.0]), k).unwrap();
        rt.htod(&f32_bytes(&[1.0, -1.0]), v).unwrap();
        rt.htod(&f32_bytes(&[0.5, 0.25, 0.0, 0.0]), key_a).unwrap();
        rt.htod(&f32_bytes(&[0.2, 0.7, 0.0, 0.0]), value_a).unwrap();
        rt.htod(&f32_bytes(&[0.5, 0.25, 0.75, 0.5, 0.0, 0.0]), key_b)
            .unwrap();
        rt.htod(&f32_bytes(&[0.2, 0.7, 0.8, 0.3, 0.0, 0.0]), value_b)
            .unwrap();
    }
    let requirement = |kernel: &StandardAttentionKernel, past: usize| {
        let current = [1, 1, 1, 2];
        let old = [1, 1, past, 2];
        let present = [1, 1, past + 1, 2];
        let inputs = [
            TensorMetadata::new(DataType::Float32, &current, true),
            TensorMetadata::new(DataType::Float32, &current, true),
            TensorMetadata::new(DataType::Float32, &current, true),
            TensorMetadata::new(DataType::Float32, &[], false),
            TensorMetadata::new(DataType::Float32, &old, true),
            TensorMetadata::new(DataType::Float32, &old, true),
        ];
        let outputs = [
            OutputMetadata::tensor(DataType::Float32, &current),
            OutputMetadata::tensor(DataType::Float32, &present),
            OutputMetadata::tensor(DataType::Float32, &present),
        ];
        kernel
            .workspace_requirement(&inputs, &outputs)
            .unwrap()
            .require_ready()
            .unwrap()
    };
    let bytes = requirement(&first, 1)
        .capacity
        .minimum()
        .max(requirement(&second, 2).capacity.minimum()) as usize;
    let mut workspace = ep
        .allocate_workspace(
            nxrt_ep_api::CapacityRange::exact((bytes) as u64),
            STD_SCORES_ALIGN,
            MemoryRole::Workspace { step_scoped: false },
        )
        .unwrap();
    let view = WorkspaceView::new(DevicePtrMut(workspace.as_mut_ptr()), workspace.len());
    let execute = |kernel: &StandardAttentionKernel,
                   past: usize,
                   key: CUdeviceptr,
                   value: CUdeviceptr,
                   y: CUdeviceptr,
                   view: Option<WorkspaceView>| {
        let current = [1, 1, 1, 2];
        let old = [1, 1, past, 2];
        let present = [1, 1, past + 1, 2];
        let current_st = compute_contiguous_strides(&current)
            .expect("fixture shape has representable contiguous strides");
        let old_st = compute_contiguous_strides(&old)
            .expect("fixture shape has representable contiguous strides");
        let present_st = compute_contiguous_strides(&present)
            .expect("fixture shape has representable contiguous strides");
        let device = ep.device_id();
        let dp = |ptr| DevicePtr(ptr as *const c_void);
        let dpm = |ptr| DevicePtrMut(ptr as *mut c_void);
        let inputs = [
            TensorView::new(dp(q), DataType::Float32, &current, &current_st, device),
            TensorView::new(dp(k), DataType::Float32, &current, &current_st, device),
            TensorView::new(dp(v), DataType::Float32, &current, &current_st, device),
            TensorView::absent(DataType::Float32),
            TensorView::new(dp(key), DataType::Float32, &old, &old_st, device),
            TensorView::new(dp(value), DataType::Float32, &old, &old_st, device),
        ];
        let mut outputs = [
            TensorMut::new(dpm(y), DataType::Float32, &current, &current_st, device),
            TensorMut::new(dpm(key), DataType::Float32, &present, &present_st, device),
            TensorMut::new(dpm(value), DataType::Float32, &present, &present_st, device),
        ];
        kernel.execute_in_context(
            &inputs,
            &mut outputs,
            nxrt_ep_api::resources::KernelExecutionContext::new(view, None),
        )
    };
    assert!(
        execute(&first, 1, key_a, value_a, y_a, None)
            .unwrap_err()
            .to_string()
            .contains("workspace")
    );
    execute(&first, 1, key_a, value_a, y_a, Some(view)).unwrap();
    execute(&second, 2, key_b, value_b, y_b, Some(view)).unwrap();
    let read = |ptr| {
        let mut bytes = vec![0u8; 8];
        unsafe { rt.dtoh(&mut bytes, ptr).unwrap() };
        bytes
    };
    let expected = [read(y_a), read(y_b)];
    rt.begin_graph_capture(&[&first]).unwrap();
    let missing_pin = execute(&first, 1, key_a, value_a, y_a, Some(view))
        .unwrap_err()
        .to_string();
    rt.abort_graph_capture().unwrap();
    assert!(
        missing_pin.contains("real workspace owner"),
        "{missing_pin}"
    );
    execute(&first, 1, key_a, value_a, y_a, Some(view)).unwrap();
    let pin = workspace
        .device_graph_resource()
        .unwrap()
        .expect("provider workspace needs a true owner pin");
    let counts = rt.allocation_counts();
    rt.begin_graph_capture_with_resources(&[&first, &second], vec![pin])
        .unwrap();
    execute(&first, 1, key_a, value_a, y_a, Some(view)).unwrap();
    execute(&second, 2, key_b, value_b, y_b, Some(view)).unwrap();
    rt.end_graph_capture().unwrap();
    // Deliberately destroy all warmup contents between every replay. Each
    // op must reconstruct scratch or take controls from its own arguments.
    for _ in 0..3 {
        unsafe {
            rt.htod(&vec![0xff; view.bytes()], cuptr(view.ptr().0.cast_const()))
                .unwrap()
        };
        rt.replay_graph().unwrap();
        assert_eq!([read(y_a), read(y_b)], expected);
    }
    assert_eq!(rt.allocation_counts(), counts);
    rt.reset_graph().unwrap();
    ep.deallocate_workspace(workspace).unwrap();
    for ptr in [q, k, v, key_a, value_a, key_b, value_b, y_a, y_b] {
        unsafe { rt.free_raw(ptr).unwrap() };
    }
}

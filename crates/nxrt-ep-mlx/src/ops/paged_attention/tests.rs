mod accumulation;
mod cancellation;
mod dispatch;
mod local_window;
mod logits;
mod nax_logits;
mod nax_precision;
mod nax_weights;
mod nonfinite;
mod partition_precision;
mod prescale;

use super::{
    INT8_BLOCK, INT8_HEAD, INT8_HEADS, INT8_KV_HEADS, Int8NaxScaleMode,
    TEST_INT8_GATHER_DISPATCHES, TEST_INT8_NAX_DECODE_DISPATCHES, TEST_INT8_NAX_PREFILL_DISPATCHES,
    f16_bits_to_f32, int8_attention, int8_gather_sdpa_safe, int8_nax_decode_parts,
    int8_scales_nax_mode, nax, partitions, prepare_nax_inputs, supports_metal4_nax,
};
use crate::engine::{Plan, TranslationContext};
use crate::mlx::{self as mlx_wrap, Array, VectorArray};
use crate::resources::OperationResources;
use crate::sys::mlx;
use std::cell::Cell;
use std::ffi::{OsStr, OsString, c_void};
use std::sync::{Mutex, MutexGuard};

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvGuard {
    _lock: MutexGuard<'static, ()>,
    saved: Vec<(&'static str, Option<OsString>)>,
}

impl EnvGuard {
    fn set(vars: &[(&'static str, Option<&str>)]) -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut saved = Vec::with_capacity(vars.len());
        for &(key, val) in vars {
            saved.push((key, std::env::var_os(key)));
            match val {
                Some(v) => unsafe { std::env::set_var(key, OsStr::new(v)) },
                None => unsafe { std::env::remove_var(key) },
            }
        }
        Self { _lock: lock, saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (key, old) in self.saved.drain(..).rev() {
            match old {
                Some(v) => unsafe { std::env::set_var(key, v) },
                None => unsafe { std::env::remove_var(key) },
            }
        }
    }
}

struct GpuStream(mlx::mlx_stream);

impl GpuStream {
    fn new() -> Option<Self> {
        let mut dev = unsafe { mlx::mlx_device_new() };
        if unsafe { mlx::mlx_get_default_device(&mut dev) } != 0 {
            unsafe { mlx::mlx_device_free(dev) };
            return None;
        }
        let mut kind = mlx::mlx_device_type__MLX_CPU;
        let rc = unsafe { mlx::mlx_device_get_type(&mut kind, dev) };
        unsafe { mlx::mlx_device_free(dev) };
        if rc != 0 || kind != mlx::mlx_device_type__MLX_GPU {
            return None;
        }
        let stream = unsafe { mlx::mlx_default_gpu_stream_new() };
        if stream.ctx.is_null() {
            return None;
        }
        Some(Self(stream))
    }
}

impl Drop for GpuStream {
    fn drop(&mut self) {
        unsafe { mlx::mlx_stream_free(self.0) };
    }
}

fn make_gpu_ctx<'a>(plan: &'a mut Plan, stream: &GpuStream) -> TranslationContext<'a> {
    TranslationContext::new(
        plan,
        std::ptr::null(),
        std::ptr::null_mut(),
        stream.0,
        &OperationResources::UNMANAGED,
    )
}

fn f32_array(ctx: &mut TranslationContext, data: &[f32], shape: &[i32]) -> mlx::mlx_array {
    let arr = Array::from_data(
        data.as_ptr() as *const c_void,
        shape,
        mlx::mlx_dtype__MLX_FLOAT32,
    );
    ctx.keep(arr)
}

fn i8_array(ctx: &mut TranslationContext, data: &[i8], shape: &[i32]) -> mlx::mlx_array {
    let arr = Array::from_data(
        data.as_ptr() as *const c_void,
        shape,
        mlx::mlx_dtype__MLX_INT8,
    );
    ctx.keep(arr)
}

fn i32_array(ctx: &mut TranslationContext, data: &[i32], shape: &[i32]) -> mlx::mlx_array {
    let arr = Array::from_data(
        data.as_ptr() as *const c_void,
        shape,
        mlx::mlx_dtype__MLX_INT32,
    );
    ctx.keep(arr)
}

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() as f32) / (u32::MAX as f32);
        lo + u * (hi - lo)
    }

    fn next_i8(&mut self) -> i8 {
        ((self.next_u32() % 121) as i32 - 60) as i8
    }
}

struct Int8Case {
    nq: i32,
    past: i32,
    num_blocks: i32,
    scale: f32,
    query_f32: Vec<f32>,
    keys: Vec<i8>,
    values: Vec<i8>,
    table: Vec<i32>,
    new_key: Vec<i8>,
    new_value: Vec<i8>,
    key_scales: Vec<f32>,
    value_scales: Vec<f32>,
}

impl Int8Case {
    fn new(nq: i32, past: i32, seed: u64) -> Self {
        let total = past + nq;
        let needed_blocks = (total + INT8_BLOCK - 1) / INT8_BLOCK;
        let num_blocks = needed_blocks + 2;
        let mut rng = Lcg::new(seed);

        // Non-identity physical page permutation to catch any linear-vs-paged bugs.
        let mut table: Vec<i32> = (0..num_blocks).collect();
        for i in (1..table.len()).rev() {
            let j = (rng.next_u32() as usize) % (i + 1);
            table.swap(i, j);
        }

        let h = INT8_HEADS as usize;
        let kv = INT8_KV_HEADS as usize;
        let d = INT8_HEAD as usize;
        let blk = INT8_BLOCK as usize;
        let nqu = nq as usize;

        let query_f32: Vec<f32> = (0..h * nqu * d).map(|_| rng.next_f32(-0.6, 0.6)).collect();
        let cache_len = (num_blocks as usize) * blk * kv * d;
        // Initialize untouched cache slots to a non-zero sentinel (-99) so scatter tests
        // prove untouched slots remain untouched and written slots match new_key/new_value.
        let mut keys = vec![-99i8; cache_len];
        let mut values = vec![-99i8; cache_len];
        for tok in 0..past as usize {
            let page = table[tok / blk] as usize;
            let off = tok % blk;
            let base = (page * blk + off) * kv * d;
            for i in 0..kv * d {
                keys[base + i] = rng.next_i8();
                values[base + i] = rng.next_i8();
            }
        }
        let new_key: Vec<i8> = (0..nqu * kv * d).map(|_| rng.next_i8()).collect();
        let new_value: Vec<i8> = (0..nqu * kv * d).map(|_| rng.next_i8()).collect();
        let key_scales: Vec<f32> = (0..kv * d).map(|_| rng.next_f32(0.008, 0.03)).collect();
        let value_scales: Vec<f32> = (0..kv * d).map(|_| rng.next_f32(0.008, 0.03)).collect();

        Self {
            nq,
            past,
            num_blocks,
            scale: 1.0 / (INT8_HEAD as f32).sqrt(),
            query_f32,
            keys,
            values,
            table,
            new_key,
            new_value,
            key_scales,
            value_scales,
        }
    }

    fn build_arrays(&self, ctx: &mut TranslationContext) -> [mlx::mlx_array; 9] {
        let q32 = f32_array(ctx, &self.query_f32, &[1, INT8_HEADS, self.nq, INT8_HEAD]);
        let q16 = ctx
            .astype(q32, mlx::mlx_dtype__MLX_FLOAT16)
            .expect("cast query to fp16");
        let keys = i8_array(
            ctx,
            &self.keys,
            &[self.num_blocks, INT8_BLOCK, INT8_KV_HEADS, INT8_HEAD],
        );
        let values = i8_array(
            ctx,
            &self.values,
            &[self.num_blocks, INT8_BLOCK, INT8_KV_HEADS, INT8_HEAD],
        );
        let table = i32_array(ctx, &self.table, &[1, self.num_blocks]);
        let new_key = i8_array(ctx, &self.new_key, &[self.nq, 1, INT8_KV_HEADS, INT8_HEAD]);
        let new_value = i8_array(
            ctx,
            &self.new_value,
            &[self.nq, 1, INT8_KV_HEADS, INT8_HEAD],
        );
        let position = i32_array(ctx, &[self.past, 0], &[2]);
        let ks = f32_array(ctx, &self.key_scales, &[1, 1, INT8_KV_HEADS, INT8_HEAD]);
        let vs = f32_array(ctx, &self.value_scales, &[1, 1, INT8_KV_HEADS, INT8_HEAD]);
        [
            q16, keys, values, table, new_key, new_value, position, ks, vs,
        ]
    }

    /// Exact FP32 reference oracle returning `[nq, H * D]` row-major output.
    fn reference_fp32(&self) -> Vec<f32> {
        let h = INT8_HEADS as usize;
        let kv = INT8_KV_HEADS as usize;
        let gqa = h / kv;
        let d = INT8_HEAD as usize;
        let blk = INT8_BLOCK as usize;
        let nqu = self.nq as usize;
        let past = self.past as usize;
        let total = past + nqu;

        // Pre-dequantize K and V for [kv, total, d].
        let mut k_deq = vec![0.0f32; kv * total * d];
        let mut v_deq = vec![0.0f32; kv * total * d];
        for tok in 0..total {
            for kh in 0..kv {
                let dst = (kh * total + tok) * d;
                let ks_off = kh * d;
                if tok < past {
                    let page = self.table[tok / blk] as usize;
                    let src = ((page * blk + tok % blk) * kv + kh) * d;
                    for j in 0..d {
                        k_deq[dst + j] = (self.keys[src + j] as f32) * self.key_scales[ks_off + j];
                        v_deq[dst + j] =
                            (self.values[src + j] as f32) * self.value_scales[ks_off + j];
                    }
                } else {
                    let src = ((tok - past) * kv + kh) * d;
                    for j in 0..d {
                        k_deq[dst + j] =
                            (self.new_key[src + j] as f32) * self.key_scales[ks_off + j];
                        v_deq[dst + j] =
                            (self.new_value[src + j] as f32) * self.value_scales[ks_off + j];
                    }
                }
            }
        }

        let mut out = vec![0.0f32; nqu * h * d];
        let mut scores = vec![0.0f32; total];
        for hi in 0..h {
            let kh = hi / gqa;
            for r in 0..nqu {
                let causal_len = past + r + 1;
                let q_off = (hi * nqu + r) * d;
                let mut max_s = f32::NEG_INFINITY;
                for (t, slot) in scores.iter_mut().enumerate().take(causal_len) {
                    let k_off = (kh * total + t) * d;
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += self.query_f32[q_off + j] * k_deq[k_off + j];
                    }
                    let s = dot * self.scale;
                    *slot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0f32;
                for s in &mut scores[..causal_len] {
                    let w = (*s - max_s).exp();
                    *s = w;
                    denom += w;
                }
                let out_off = (r * h + hi) * d;
                for (t, &score) in scores.iter().enumerate().take(causal_len) {
                    let w = score / denom;
                    let v_off = (kh * total + t) * d;
                    for j in 0..d {
                        out[out_off + j] += w * v_deq[v_off + j];
                    }
                }
            }
        }
        out
    }

    /// Round an FP32 value to IEEE-754 binary16 (round-to-nearest-even) and return as FP32,
    /// matching the `MLX_FLOAT16` query cast in `build_arrays`.
    fn round_f32_to_f16(x: f32) -> f32 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;
        let f16_bits = if exp == 0xFF {
            if frac == 0 {
                sign | 0x7C00
            } else {
                sign | 0x7E00 | ((frac >> 13) as u16)
            }
        } else {
            let e16 = exp - 127 + 15;
            if e16 >= 31 {
                sign | 0x7C00
            } else if e16 <= 0 {
                if e16 < -10 {
                    sign
                } else {
                    let sig = 0x0080_0000u32 | frac;
                    let shift = (14 - e16) as u32;
                    let mant = sig >> shift;
                    let rem = sig & ((1u32 << shift) - 1);
                    let half = 1u32 << (shift - 1);
                    let round_up = rem > half || (rem == half && (mant & 1) != 0);
                    sign | (mant + u32::from(round_up)) as u16
                }
            } else {
                let rem = frac & 0x1FFF;
                let mut mant = frac >> 13;
                let mut e_out = e16 as u32;
                if rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0) {
                    mant += 1;
                    if mant == 0x0400 {
                        mant = 0;
                        e_out += 1;
                        if e_out >= 31 {
                            return f16_bits_to_f32(sign | 0x7C00);
                        }
                    }
                }
                sign | ((e_out as u16) << 10) | (mant as u16)
            }
        };
        f16_bits_to_f32(f16_bits)
    }

    /// Exact FP64 reference oracle returning `[nq, H * D]` row-major output,
    /// avoiding FP32 exp/scale underflow or overflow on extreme-range regression tests.
    /// Queries are rounded through IEEE-754 FP16 to match `build_arrays`.
    fn reference_fp64(&self) -> Vec<f32> {
        self.reference_fp64_with_query_rounding(true)
    }

    /// Exact FP64 reference oracle using unrounded FP32 queries (for tests that replace
    /// `arrays[0]` with an `MLX_FLOAT32` query tensor).
    fn reference_fp64_f32_query(&self) -> Vec<f32> {
        self.reference_fp64_with_query_rounding(false)
    }

    fn reference_fp64_with_query_rounding(&self, round_query_to_f16: bool) -> Vec<f32> {
        let h = INT8_HEADS as usize;
        let kv = INT8_KV_HEADS as usize;
        let gqa = h / kv;
        let d = INT8_HEAD as usize;
        let blk = INT8_BLOCK as usize;
        let nqu = self.nq as usize;
        let past = self.past as usize;
        let total = past + nqu;

        let mut k_deq = vec![0.0f64; kv * total * d];
        let mut v_raw = vec![0.0f64; kv * total * d];
        for tok in 0..total {
            for kh in 0..kv {
                let dst = (kh * total + tok) * d;
                let ks_off = kh * d;
                if tok < past {
                    let page = self.table[tok / blk] as usize;
                    let src = ((page * blk + tok % blk) * kv + kh) * d;
                    for j in 0..d {
                        k_deq[dst + j] =
                            (self.keys[src + j] as f64) * (self.key_scales[ks_off + j] as f64);
                        v_raw[dst + j] = self.values[src + j] as f64;
                    }
                } else {
                    let src = ((tok - past) * kv + kh) * d;
                    for j in 0..d {
                        k_deq[dst + j] =
                            (self.new_key[src + j] as f64) * (self.key_scales[ks_off + j] as f64);
                        v_raw[dst + j] = self.new_value[src + j] as f64;
                    }
                }
            }
        }

        let mut out = vec![0.0f32; nqu * h * d];
        let mut scores = vec![0.0f64; total];
        let mut acc = vec![0.0f64; d];
        for hi in 0..h {
            let kh = hi / gqa;
            let vs_off = kh * d;
            for r in 0..nqu {
                let causal_len = past + r + 1;
                let q_off = (hi * nqu + r) * d;
                let mut max_s = f64::NEG_INFINITY;
                for (t, slot) in scores.iter_mut().enumerate().take(causal_len) {
                    let k_off = (kh * total + t) * d;
                    let mut dot = 0.0f64;
                    for j in 0..d {
                        let q_val = if round_query_to_f16 {
                            Self::round_f32_to_f16(self.query_f32[q_off + j]) as f64
                        } else {
                            self.query_f32[q_off + j] as f64
                        };
                        dot += q_val * k_deq[k_off + j];
                    }
                    let s = dot * (self.scale as f64);
                    *slot = s;
                    if s.is_nan() {
                        max_s = f64::NAN;
                    } else if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0f64;
                for s in &mut scores[..causal_len] {
                    let w = (*s - max_s).exp();
                    *s = w;
                    denom += w;
                }
                acc.fill(0.0);
                for (t, &score) in scores.iter().enumerate().take(causal_len) {
                    let w = score / denom;
                    let v_off = (kh * total + t) * d;
                    for j in 0..d {
                        let vs = self.value_scales[vs_off + j] as f64;
                        if vs.is_finite() {
                            acc[j] += w * v_raw[v_off + j];
                        } else {
                            acc[j] += w * (v_raw[v_off + j] * vs);
                        }
                    }
                }
                let out_off = (r * h + hi) * d;
                for j in 0..d {
                    let vs = self.value_scales[vs_off + j] as f64;
                    out[out_off + j] = if vs.is_finite() {
                        (acc[j] * vs) as f32
                    } else {
                        acc[j] as f32
                    };
                }
            }
        }
        out
    }
}

fn eval_output_row_major_f32(
    ctx: &mut TranslationContext,
    out: mlx::mlx_array,
    nq: i32,
) -> Vec<f32> {
    let shape = ctx.shape_of(out);
    let flat = if shape.len() == 2 {
        out
    } else {
        let t = ctx.transpose(out, &[0, 2, 1, 3]).expect("transpose out");
        ctx.reshape(t, &[nq, INT8_HEADS * INT8_HEAD])
            .expect("reshape out")
    };
    let f32_out = ctx
        .astype(flat, mlx::mlx_dtype__MLX_FLOAT32)
        .expect("cast out to f32");
    let f32_out = ctx.contiguous(f32_out).expect("contiguous out");
    let mut vec = VectorArray::new();
    vec.append(f32_out);
    mlx_wrap::eval(&vec).expect("eval attention output");
    let n = (nq * INT8_HEADS * INT8_HEAD) as usize;
    let ptr = unsafe { mlx::mlx_array_data_float32(f32_out) };
    assert!(!ptr.is_null());
    unsafe { std::slice::from_raw_parts(ptr, n) }.to_vec()
}

fn assert_matches_oracle(actual: &[f32], expected: &[f32], max_abs_tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut worst = (0usize, 0.0f32, 0.0f32);
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(a.is_finite(), "{label}[{idx}]: non-finite value {a}");
        let diff = (a - e).abs();
        if diff > max_abs {
            max_abs = diff;
            worst = (idx, a, e);
        }
    }
    assert!(
        max_abs <= max_abs_tol,
        "{label}: max_abs {max_abs:.6} at idx {} (actual={:.6}, expected={:.6}) exceeds tolerance {max_abs_tol:.6}",
        worst.0,
        worst.1,
        worst.2
    );
}

fn verify_inplace_scatter(case: &Int8Case, keys_arr: mlx::mlx_array, values_arr: mlx::mlx_array) {
    let kv = INT8_KV_HEADS as usize;
    let d = INT8_HEAD as usize;
    let blk = INT8_BLOCK as usize;
    let total_elems = (case.num_blocks as usize) * blk * kv * d;
    let k_slice =
        unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_int8(keys_arr), total_elems) };
    let v_slice =
        unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_int8(values_arr), total_elems) };
    let mut expected_k = case.keys.clone();
    let mut expected_v = case.values.clone();
    for r in 0..case.nq as usize {
        let tok = case.past as usize + r;
        let page = case.table[tok / blk] as usize;
        let dst = (page * blk + tok % blk) * kv * d;
        let src = r * kv * d;
        expected_k[dst..dst + kv * d].copy_from_slice(&case.new_key[src..src + kv * d]);
        expected_v[dst..dst + kv * d].copy_from_slice(&case.new_value[src..src + kv * d]);
    }
    assert_eq!(
        k_slice,
        expected_k.as_slice(),
        "in-place K scatter mismatch"
    );
    assert_eq!(
        v_slice,
        expected_v.as_slice(),
        "in-place V scatter mismatch"
    );
}

#[test]
fn fp32_dense_partition_boundaries() {
    for (architecture, length, queries, expected) in [
        (b'd', 1023, 8, 0),
        (b'd', 1024, 1, 128),
        (b'd', 8192, 1, 128),
        (b'd', 8193, 1, 256),
        (b'd', 16384, 5, 128),
        (b'd', 16384, 8, 512),
        (b'd', 65536, 8, 1024),
        (b's', 1024, 8, 64),
        (b's', 1025, 5, 128),
        (b's', 8193, 5, 256),
        (b's', 32769, 5, 512),
        (b's', 65537, 5, 1024),
        (b's', 65537, 4, 64),
        (b'g', 16384, 8, 0),
    ] {
        assert_eq!(partitions(architecture, length, queries), expected);
    }
}

#[test]
fn int8_gather_prefill_matches_fp32_oracle() {
    let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None)]);
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let mut plan = Plan::new(Vec::new());
    let mut ctx = make_gpu_ctx(&mut plan, &stream);
    // Crosses the 256-token page boundary while staying below the 2048 NAX threshold.
    let case = Int8Case::new(16, 250, 101);
    let arrays = case.build_arrays(&mut ctx);
    let (out, scattered) = int8_attention(
        &mut ctx,
        &arrays,
        case.nq,
        case.past + case.nq,
        case.scale,
        true,
    )
    .expect("int8 gather prefill");
    assert!(
        !scattered,
        "Metal 3.x gather path must not claim GPU scatter"
    );
    let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
    let expected = case.reference_fp32();
    assert_matches_oracle(&actual, &expected, 2e-2, "int8_gather_prefill");
}

fn nax_required() -> bool {
    std::env::var_os("ONNXRUNTIME_EP_MLX_REQUIRE_NAX").as_deref() == Some(OsStr::new("1"))
}

fn require_gpu_stream_or_skip() -> Option<GpuStream> {
    let stream = GpuStream::new();
    assert!(
        stream.is_some() || !nax_required(),
        "ONNXRUNTIME_EP_MLX_REQUIRE_NAX=1 set, but Metal GPU stream is unavailable"
    );
    stream
}

fn require_nax_or_skip(ctx: &TranslationContext) -> bool {
    if supports_metal4_nax(ctx) {
        return true;
    }
    assert!(
        !nax_required(),
        "ONNXRUNTIME_EP_MLX_REQUIRE_NAX=1 set, but Metal 4.0 NAX is unavailable"
    );
    false
}

fn probe_nax_prescale(
    ctx: &mut TranslationContext,
    arrays: &[mlx::mlx_array],
    nq: i32,
    scale: f32,
    is_prefill: bool,
) -> (Vec<f32>, Vec<u8>) {
    let outputs = mlx_wrap::primitive::apply(
        nax::Prescale {
            scale,
            prefill: is_prefill,
        },
        ctx.stream(),
        &[arrays[0], arrays[7], arrays[8]],
    )
    .expect("NAX prescale");
    let [row_scale, need_exact] = outputs.each_ref().map(Array::as_raw);
    let rs_c = ctx.contiguous(row_scale).expect("contiguous row_scale");
    let ne_c = ctx.contiguous(need_exact).expect("contiguous need_exact");
    let mut vec = VectorArray::new();
    vec.append(rs_c);
    vec.append(ne_c);
    mlx_wrap::eval(&vec).expect("eval prescale probe");

    let nq_pad = if is_prefill { ((nq + 7) / 8) * 8 } else { 8 };
    let rs_ptr = unsafe { mlx::mlx_array_data_float32(rs_c) };
    assert!(!rs_ptr.is_null());
    let rs_all =
        unsafe { std::slice::from_raw_parts(rs_ptr, (INT8_KV_HEADS * nq_pad * 6) as usize) };
    let mut active_rs = Vec::with_capacity((INT8_HEADS * nq) as usize);
    for kh in 0..INT8_KV_HEADS as usize {
        for r in 0..nq as usize {
            for g in 0..6usize {
                let idx = if is_prefill {
                    (kh * (nq_pad as usize) + r) * 6 + g
                } else {
                    kh * 48 + g * 8 + r
                };
                active_rs.push(rs_all[idx]);
            }
        }
    }
    let ne_ptr = unsafe { mlx::mlx_array_data_uint8(ne_c) };
    assert!(!ne_ptr.is_null());
    let ne_vec = unsafe { std::slice::from_raw_parts(ne_ptr, (INT8_HEADS * nq) as usize) }.to_vec();
    (active_rs, ne_vec)
}

fn assert_prescale_fast_path(
    ctx: &mut TranslationContext,
    arrays: &[mlx::mlx_array],
    nq: i32,
    scale: f32,
    is_prefill: bool,
    label: &str,
) {
    let (row_scale, need_exact) = probe_nax_prescale(ctx, arrays, nq, scale, is_prefill);
    assert!(
        row_scale.iter().all(|&s| s.is_finite() && s > 0.0),
        "{label}: expected positive radix row_scale on NAX fast path, got min={:?}",
        row_scale.iter().copied().reduce(f32::min)
    );
    assert!(
        need_exact.iter().all(|&f| f == 0),
        "{label}: expected need_exact_row == 0 on NAX fast path, got {} flagged rows",
        need_exact.iter().filter(|&&f| f != 0).count()
    );
}

#[derive(Debug, Clone, Copy, Default)]
struct NaxPvStats {
    nax_1pass_tiles: u64,
    nax_2pass_tiles: u64,
    scalar_tiles: u64,
    need_exact_rows: usize,
}

fn int8_nax_decode_part_stride(past: i32, nq: i32, parts: i32) -> usize {
    let total = (past + nq) as usize;
    let page = INT8_BLOCK as usize;
    let total_pages = total.div_ceil(page).max(1);
    let pages_per_part = total_pages.div_ceil(parts as usize).max(1);
    pages_per_part * page
}

fn probe_nax_pv_stats(
    ctx: &mut TranslationContext,
    arrays: &[mlx::mlx_array; 9],
    nq: i32,
    scale: f32,
    partitions: i32,
    scatter_inplace: bool,
    is_prefill: bool,
) -> (Vec<f32>, NaxPvStats) {
    let inputs = prepare_nax_inputs(ctx, arrays, scatter_inplace).expect("prepare_nax_inputs");
    let outputs = mlx_wrap::primitive::apply(
        nax::Attention {
            scale,
            scatter: scatter_inplace,
            mode: super::Int8NaxScaleMode::Fast,
            partitions: (!is_prefill).then_some(partitions),
            stats: true,
        },
        ctx.stream(),
        &inputs,
    )
    .expect("NAX PV stats");
    let [out_arr, stats_arr, need_exact] = outputs.each_ref().map(Array::as_raw);
    let flat = if ctx.shape_of(out_arr).len() == 2 {
        out_arr
    } else {
        let t = ctx.transpose(out_arr, &[0, 2, 1, 3]).expect("transpose");
        ctx.reshape(t, &[nq, INT8_HEADS * INT8_HEAD])
            .expect("reshape")
    };
    let out_f32 = ctx
        .astype(flat, mlx::mlx_dtype__MLX_FLOAT32)
        .expect("cast out f32");
    let out_c = ctx.contiguous(out_f32).expect("contiguous out");
    let stats_c = ctx.contiguous(stats_arr).expect("contiguous pv_stats");
    let ne_c = ctx.contiguous(need_exact).expect("contiguous need_exact");
    let mut vec = VectorArray::new();
    vec.append(out_c);
    vec.append(stats_c);
    vec.append(ne_c);
    mlx_wrap::eval(&vec).expect("eval pv_stats probe");

    let out_len = (nq * INT8_HEADS * INT8_HEAD) as usize;
    let out_ptr = unsafe { mlx::mlx_array_data_float32(out_c) };
    assert!(!out_ptr.is_null());
    let out_vec = unsafe { std::slice::from_raw_parts(out_ptr, out_len) }.to_vec();

    let nq_pad = ((nq + 7) / 8) * 8;
    let num_tgs = if is_prefill {
        ((nq_pad / 8) * INT8_KV_HEADS) as usize
    } else {
        (INT8_KV_HEADS * partitions) as usize
    };
    let stats_ptr = unsafe { mlx::mlx_array_data_uint32(stats_c) };
    assert!(!stats_ptr.is_null());
    let stats_raw = unsafe { std::slice::from_raw_parts(stats_ptr, num_tgs * 3) };
    let mut totals = NaxPvStats::default();
    for tg in 0..num_tgs {
        totals.nax_1pass_tiles += u64::from(stats_raw[tg * 3]);
        totals.nax_2pass_tiles += u64::from(stats_raw[tg * 3 + 1]);
        totals.scalar_tiles += u64::from(stats_raw[tg * 3 + 2]);
    }

    let ne_ptr = unsafe { mlx::mlx_array_data_uint8(ne_c) };
    assert!(!ne_ptr.is_null());
    let ne_raw = unsafe { std::slice::from_raw_parts(ne_ptr, (INT8_HEADS * nq) as usize) };
    totals.need_exact_rows = ne_raw.iter().filter(|&&f| f != 0).count();

    (out_vec, totals)
}

fn assert_prescale_exact_fallback(
    ctx: &mut TranslationContext,
    arrays: &[mlx::mlx_array],
    nq: i32,
    scale: f32,
    is_prefill: bool,
    label: &str,
) {
    let (row_scale, need_exact) = probe_nax_prescale(ctx, arrays, nq, scale, is_prefill);
    assert!(
        row_scale.iter().all(|&s| s == -1.0),
        "{label}: expected row_scale == -1.0 for exact DF fallback, got {:?}",
        row_scale.first()
    );
    assert!(
        need_exact.iter().all(|&f| f == 1),
        "{label}: expected need_exact_row == 1 for exact DF fallback"
    );
}

//! MLX CustomKernel cannot infer output shapes during shapeless replay. Keep
//! the traced kernel and supply its shape rule when the live row count changes.
use crate::engine::TranslationContext;
use crate::mlx::{
    metal::Trace,
    primitive::{self, Captured, Encoder, Primitive, Result, Spec, View},
};
use crate::sys::mlx::{
    self, mlx_array, mlx_dtype, mlx_dtype__MLX_FLOAT32 as F32, mlx_dtype__MLX_UINT32 as U32,
};
use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::{Arc, Mutex, OnceLock, Weak};

const BLOCKS: i32 = 128;
#[derive(PartialEq, Eq, Hash, Clone, Copy)]
enum Kernel {
    Gemv {
        k: i32,
        n: i32,
        bits: i32,
        group: i32,
        params: mlx_dtype,
    },
    Partials {
        kv: i32,
        groups: i32,
        d: i32,
        scale: u32,
    },
    Merge {
        heads: i32,
        d: i32,
    },
}
#[derive(PartialEq, Eq, Hash, Clone, Copy)]
struct Key {
    index: i32,
    dtype: mlx_dtype,
    kernel: Kernel,
}
#[derive(PartialEq)]
struct Wrapped {
    key: Key,
    inner: Arc<Captured>,
}
impl Key {
    fn trace(self, ctx: &mut TranslationContext) -> Result<Captured> {
        let t = self.dtype;
        match self.kernel {
            Kernel::Gemv {
                k,
                n,
                bits,
                group,
                params,
            } => {
                let x = ctx.zeros(&[1, k], t)?;
                let w = ctx.zeros(&[n, k / (32 / bits)], U32)?;
                let p = ctx.zeros(&[n, k / group], params)?;
                Trace {
                    name: c"onnxruntime_mlx_exact_qgemv",
                    source: include_str!("../metal/matmul/exact_qgemv.metal"),
                    contiguous: true,
                    inputs: &[("x", x), ("w", w), ("scales", p), ("biases", p)],
                    outputs: &[("y", &[1, n], t)],
                    types: &[(c"T", t), (c"P", params)],
                    ints: &[(c"K", k), (c"N", n), (c"BITS", bits), (c"GROUP", group)],
                    grid: [64, (n - 1) / 8 + 1, 1],
                    threads: 64,
                }
                .capture(ctx.stream())
            }
            Kernel::Partials {
                kv,
                groups,
                d,
                scale,
            } => {
                // Size the placeholders for device-address-space arguments even on the first token.
                let heads = kv * groups;
                let q = ctx.zeros(&[1, heads, 1, d], t)?;
                let past = ctx.zeros(&[1, kv, BLOCKS, d], t)?;
                let row = ctx.zeros(&[1, kv, 1, d], t)?;
                Trace {
                    name: c"onnxruntime_mlx_decode_attention_partials",
                    source: include_str!("../metal/attention/decode_attention_partials.metal"),
                    contiguous: false,
                    inputs: &[("q", q), ("k", past), ("v", past), ("kn", row), ("vn", row)],
                    outputs: &[
                        ("part", &[1, heads, BLOCKS, d], F32),
                        ("sums", &[1, heads, BLOCKS], F32),
                        ("maxs", &[1, heads, BLOCKS], F32),
                    ],
                    types: &[(c"T", t)],
                    ints: &[
                        (c"D", d),
                        (c"G", groups),
                        (c"BLOCKS", BLOCKS),
                        (c"SCALE", scale as i32),
                    ],
                    grid: [32 * kv, BLOCKS, 1],
                    threads: 32,
                }
                .capture(ctx.stream())
            }
            Kernel::Merge { heads, d } => {
                let part = ctx.zeros(&[1, heads, BLOCKS, d], F32)?;
                let stats = ctx.zeros(&[1, heads, BLOCKS], F32)?;
                Trace {
                    name: c"onnxruntime_mlx_decode_attention_merge",
                    source: include_str!("../metal/attention/decode_attention_merge.metal"),
                    contiguous: true,
                    inputs: &[("part", part), ("sums", stats), ("maxs", stats)],
                    outputs: &[("out", &[1, heads, 1, d], t)],
                    types: &[(c"T", t)],
                    ints: &[(c"D", d), (c"BLOCKS", BLOCKS)],
                    grid: [1024 * heads, 1, 1],
                    threads: 1024,
                }
                .capture(ctx.stream())
            }
        }
    }
}
impl Wrapped {
    fn get(ctx: &mut TranslationContext, kernel: Kernel, dtype: mlx_dtype) -> Result<Self> {
        static CACHE: OnceLock<Mutex<HashMap<Key, Weak<Captured>>>> = OnceLock::new();
        let mut index = 0;
        if unsafe { mlx::mlx_stream_get_index(&mut index, ctx.stream()) } != 0 {
            return Err("cannot identify MLX GPU stream for specialization".into());
        }
        let key = Key {
            index,
            dtype,
            kernel,
        };
        let cache = CACHE.get_or_init(Default::default);
        if let Some(inner) = cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .and_then(Weak::upgrade)
        {
            return Ok(Self { key, inner });
        }
        let inner = Arc::new(key.trace(ctx)?);
        let mut map = cache.lock().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, v| v.strong_count() != 0);
        map.insert(key, Arc::downgrade(&inner));
        Ok(Self { key, inner })
    }
}
impl Primitive for Wrapped {
    fn name(&self) -> &'static CStr {
        match self.key.kernel {
            Kernel::Gemv { .. } => c"ExactQuantizedGemv",
            Kernel::Partials { .. } => c"DecodeAttentionPartials",
            Kernel::Merge { .. } => c"DecodeAttentionMerge",
        }
    }
    fn infer(&self, x: &[View<'_>]) -> Result<Vec<Spec>> {
        let t = self.key.dtype;
        match self.key.kernel {
            Kernel::Gemv {
                k,
                n,
                bits,
                group,
                params,
            } => {
                let [a, w, s, b] = x else {
                    return Err("expected X, W, scales and biases".into());
                };
                let &[m, width] = a.shape() else {
                    return Err("expected rank-2 activation".into());
                };
                if width != k
                    || a.dtype() != t
                    || w.dtype() != U32
                    || w.shape() != [n, k / (32 / bits)]
                    || s.shape() != [n, k / group]
                    || b.shape() != s.shape()
                    || s.dtype() != params
                    || b.dtype() != params
                {
                    return Err(format!(
                        "weight/scale/bias shape or dtype mismatch for [{n},{k}] group {group}"
                    ));
                }
                Ok(vec![(vec![m, n], t)])
            }
            Kernel::Partials { kv, groups, d, .. } => {
                let [q, k, v, kn, vn] = x else {
                    return Err("expected Q, past K/V and new K/V".into());
                };
                let &[b, h, 1, dim] = q.shape() else {
                    return Err("expected Q [B,H,1,D]".into());
                };
                if h != kv * groups
                    || dim != d
                    || !matches!(k.shape(),[batch,heads,_,width] if (*batch,*heads,*width)==(b,kv,d))
                    || v.shape() != k.shape()
                    || kn.shape() != [b, kv, 1, d]
                    || vn.shape() != kn.shape()
                    || x.iter().any(|a| a.dtype() != t)
                {
                    return Err(format!(
                        "K/V views and new rows must match Q {:?} with {kv} KV heads",
                        q.shape()
                    ));
                }
                Ok(vec![
                    (vec![b, h, BLOCKS, d], F32),
                    (vec![b, h, BLOCKS], F32),
                    (vec![b, h, BLOCKS], F32),
                ])
            }
            Kernel::Merge { heads, d } => {
                let &[b, h, BLOCKS, width] = x[0].shape() else {
                    return Err("invalid attention partials layout".into());
                };
                if h != heads
                    || width != d
                    || x[1].shape() != [b, h, BLOCKS]
                    || x[2].shape() != x[1].shape()
                {
                    return Err("inconsistent attention partials".into());
                }
                Ok(vec![(vec![b, h, 1, d], t)])
            }
        }
    }
    fn encode<'a>(&self, e: &Encoder<'a>, _: &[View<'a>], _: &[View<'a>]) -> Result<()> {
        self.inner.eval(e)
    }
}

pub(super) fn gemv(
    ctx: &mut TranslationContext,
    inputs: [mlx_array; 4],
    n: i32,
    bits: i32,
    group: i32,
) -> Result<mlx_array> {
    let [x, _, s, _] = inputs;
    let shape = ctx.shape_of(x);
    let &[_, k] = shape.as_slice() else {
        return Err("exact GEMV requires [M,K]".into());
    };
    let (t, params) = (ctx.dtype_of(x), ctx.dtype_of(s));
    if n <= 0
        || k <= 0
        || group <= 0
        || group % 16 != 0
        || k % group != 0
        || !matches!(bits, 2 | 4 | 8)
        || !matches!(
            t,
            F32 | mlx::mlx_dtype__MLX_FLOAT16 | mlx::mlx_dtype__MLX_BFLOAT16
        )
        || (params != t && params != F32)
    {
        return Err(format!(
            "invalid exact GEMV geometry or dtype, K={k}, N={n}, bits={bits}, group={group}"
        ));
    }
    let op = Wrapped::get(
        ctx,
        Kernel::Gemv {
            k,
            n,
            bits,
            group,
            params,
        },
        t,
    )?;
    let [y] = primitive::apply(op, ctx.stream(), &inputs)?;
    Ok(ctx.keep(y))
}
pub(super) fn attention(
    ctx: &mut TranslationContext,
    inputs: [mlx_array; 5],
    scale: f32,
) -> Result<mlx_array> {
    let q = ctx.shape_of(inputs[0]);
    let &[_, heads, 1, d] = q.as_slice() else {
        return Err("expected query [B,H,1,D]".into());
    };
    let kv = ctx.shape_of(inputs[1])[1];
    let t = ctx.dtype_of(inputs[0]);
    if kv <= 0
        || heads <= 0
        || heads > i32::MAX / 1024
        || heads % kv != 0
        || d <= 0
        || d % 32 != 0
        || d > 256
        || heads / kv > 2048 / d
    {
        return Err(format!(
            "unsupported decode attention geometry H={heads}, KV={kv}, D={d}"
        ));
    }
    let op = Wrapped::get(
        ctx,
        Kernel::Partials {
            kv,
            groups: heads / kv,
            d,
            scale: scale.to_bits(),
        },
        t,
    )?;
    let parts = primitive::apply::<3, _>(op, ctx.stream(), &inputs)?;
    let merge = Wrapped::get(ctx, Kernel::Merge { heads, d }, t)?;
    let [out] = primitive::apply(merge, ctx.stream(), &parts.each_ref().map(|a| a.as_raw()))?;
    Ok(ctx.keep(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Plan;
    use crate::mlx::{Array, Closure, Stream, VectorArray};
    use crate::resources::OperationResources;
    use std::{
        ffi::c_void,
        ptr,
        sync::atomic::{AtomicUsize, Ordering},
    };

    struct TraceState {
        stream: Stream,
        calls: AtomicUsize,
    }

    unsafe extern "C" fn trace(
        out: *mut mlx::mlx_vector_array,
        inputs: mlx::mlx_vector_array,
        payload: *mut c_void,
    ) -> i32 {
        let result = std::panic::catch_unwind(|| -> Result<()> {
            let state = unsafe { &*payload.cast::<TraceState>() };
            state.calls.fetch_add(1, Ordering::Relaxed);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = TranslationContext::new(
                &mut plan,
                ptr::null(),
                ptr::null_mut(),
                state.stream.as_raw(),
                &OperationResources::UNMANAGED,
            );
            let mut args = Vec::new();
            for i in 0..unsafe { mlx::mlx_vector_array_size(inputs) } {
                let mut a = Array::new();
                if unsafe { mlx::mlx_vector_array_get(a.as_mut_ptr(), inputs, i) } != 0 {
                    return Err("missing trace operand".into());
                }
                args.push(ctx.keep(a));
            }
            let y = match *args.as_slice() {
                [a, w, s, b] => gemv(&mut ctx, [a, w, s, b], 9, 4, 32)?,
                [q, k, v, kn, vn] => attention(&mut ctx, [q, k, v, kn, vn], 0.125)?,
                _ => return Err("unexpected trace operand count".into()),
            };
            let mut outputs = VectorArray::new();
            outputs.append(y);
            unsafe { *out = outputs.into_raw() };
            Ok(())
        });
        i32::from(!matches!(result, Ok(Ok(()))))
    }
    fn filled(shape: &[i32], v: f32) -> Array {
        let values = vec![v; shape.iter().product::<i32>() as usize];
        Array::from_data(values.as_ptr().cast(), shape, F32)
    }
    #[test]
    fn compiled_projection_and_attention_reuse_shapes_on_gpu() -> Result<()> {
        for projection in [true, false] {
            let mut state = TraceState {
                stream: Stream::new_default_gpu(),
                calls: AtomicUsize::new(0),
            };
            let base = Closure::new_func_payload(trace, ptr::from_mut(&mut state).cast());
            let compiled = Closure::compile(&base, true)?;
            for (batch, past) in [(1, 3), (2, 7), (1, 5)] {
                let mut args = VectorArray::new();
                let (shape, expected) = if projection {
                    let w = [0x11111111u32; 9 * 4];
                    for a in [
                        filled(&[batch, 32], 1.),
                        Array::from_data(w.as_ptr().cast(), &[9, 4], U32),
                        filled(&[9, 1], 0.5),
                        filled(&[9, 1], 0.25),
                    ] {
                        args.append(a.as_raw())
                    }
                    (vec![i64::from(batch), 9], 24.0)
                } else {
                    for a in [
                        filled(&[batch, 2, 1, 64], 0.),
                        filled(&[batch, 1, past, 64], 0.),
                        filled(&[batch, 1, past, 64], 2.),
                        filled(&[batch, 1, 1, 64], 0.),
                        filled(&[batch, 1, 1, 64], 4.),
                    ] {
                        args.append(a.as_raw())
                    }
                    (
                        vec![i64::from(batch), 2, 1, 64],
                        2. + 2. / (past + 1) as f32,
                    )
                };
                let out = compiled.apply(&args)?;
                crate::mlx::eval(&out)?;
                let y = out.get(0);
                assert_eq!(y.shape(), shape);
                assert!(y.is_row_contiguous());
                let data = unsafe { mlx::mlx_array_data_float32(y.as_raw()) };
                assert!(!data.is_null());
                for &v in unsafe { std::slice::from_raw_parts(data, y.size()) } {
                    assert!((v - expected).abs() < 1e-5, "expected {expected}, got {v}");
                }
            }
            assert_eq!(state.calls.load(Ordering::Relaxed), 1);
        }
        Ok(())
    }
    #[test]
    fn rejects_wrong_weight_layout_before_dispatch() {
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            ptr::null(),
            ptr::null_mut(),
            stream.as_raw(),
            &OperationResources::UNMANAGED,
        );
        let x = ctx.zeros(&[1, 32], F32).unwrap();
        let w = ctx.zeros(&[9, 3], U32).unwrap();
        let s = ctx.zeros(&[9, 1], F32).unwrap();
        let error = gemv(&mut ctx, [x, w, s, s], 9, 4, 32).unwrap_err();
        assert!(error.contains("weight/scale/bias"), "{error}");
        assert!(gemv(&mut ctx, [x, w, s, s], 9, 4, 0).is_err());
    }
}

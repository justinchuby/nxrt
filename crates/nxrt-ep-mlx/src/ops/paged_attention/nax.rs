//! NAX is a specialization of the existing paged INT8 layout. Keep cache
//! destinations intact and allocate scratch on the evaluating MLX stream.
use super::{
    INT8_BLOCK, INT8_HEAD as D, INT8_HEADS as H, INT8_KV_HEADS as KV, Int8NaxScaleMode as Mode,
};
use crate::mlx::primitive::{Arg::*, Encoder, Primitive, Result, ShaderLibrary, Spec, View};
use crate::sys::mlx::{
    mlx_dtype__MLX_FLOAT16 as F16, mlx_dtype__MLX_FLOAT32 as F32, mlx_dtype__MLX_INT8 as I8,
    mlx_dtype__MLX_INT32 as I32, mlx_dtype__MLX_UINT8 as U8, mlx_dtype__MLX_UINT32 as U32,
};
use std::ffi::CStr;

#[cfg(has_metal4_nax)]
static LIB: ShaderLibrary = ShaderLibrary::new(include_bytes!(concat!(
    env!("OUT_DIR"),
    "/int8_paged_nax.metallib"
)));
#[cfg(not(has_metal4_nax))]
static LIB: ShaderLibrary = ShaderLibrary::new(&[]);

#[derive(PartialEq)]
pub(super) struct Attention {
    pub scale: f32,
    pub scatter: bool,
    pub mode: Mode,
    pub partitions: Option<i32>,
    pub stats: bool,
}
#[derive(Clone, Copy)]
struct Geometry {
    n: i32,
    pad: i32,
    width: i32,
    parts: Option<i32>,
}
impl Geometry {
    fn new(q: View<'_>, width: i32, parts: Option<i32>) -> Result<Self> {
        let &[1, H, n, D] = q.shape() else {
            return Err(format!(
                "NAX query must be [1,{H},N,{D}], got {:?}",
                q.shape()
            ));
        };
        if q.dtype() != F16
            || !(1..=i32::MAX / (H * D)).contains(&n)
            || parts.is_some_and(|p| !(1..=64).contains(&p) || n > 8)
        {
            return Err(format!(
                "expected positive f16 query extent, decode supports 1..8 rows and 1..64 partitions, got {n} rows and {parts:?}"
            ));
        }
        Ok(Self {
            n,
            pad: ((n + 7) / 8) * 8,
            width,
            parts,
        })
    }
    fn rows(self) -> i32 {
        (if self.parts.is_some() { 8 } else { self.pad }) * (H / KV)
    }
    fn params(self, op: &Attention) -> [u32; 7] {
        let (a, b) = match self.parts {
            Some(p) => (self.width, p),
            None => (self.pad, self.width),
        };
        [
            self.n as u32,
            a as u32,
            b as u32,
            op.scatter as u32,
            (op.mode != Mode::ExactPv) as u32,
            op.scale.to_bits(),
            op.stats as u32,
        ]
    }
    fn prescale<'a>(
        self,
        e: &Encoder<'a>,
        [query, keys, values]: [View<'a>; 3],
        row_scale: View<'a>,
        exact: View<'a>,
        params: &[u32],
    ) -> Result<View<'a>> {
        let q = e.scratch(&[3, KV, self.rows(), D], F16)?;
        let (kernel, grid) = if self.parts.is_some() {
            (
                c"ort_mlx_int8_dec_prescale_q",
                [KV as usize, (H / KV) as usize, 1],
            )
        } else {
            (
                c"ort_mlx_int8_pref_prescale_q_gqa6",
                [H as usize, (self.pad / 8) as usize, 1],
            )
        };
        e.dispatch(
            &LIB,
            kernel,
            &[
                Read(query),
                Read(keys),
                Read(values),
                Write(q),
                Write(row_scale),
                Write(exact),
                Words(params),
            ],
            grid,
            256,
        )?;
        Ok(q)
    }
}
impl Primitive for Attention {
    fn name(&self) -> &'static CStr {
        if self.partitions.is_some() {
            c"OrtMlxInt8PagedDecodeNax"
        } else {
            c"OrtMlxInt8PagedPrefillNax"
        }
    }
    fn infer(&self, x: &[View<'_>]) -> Result<Vec<Spec>> {
        let [q, k, v, table, kn, vn, pos, ks, vs] = x else {
            return Err("expected 9 paged INT8 inputs".into());
        };
        let &[blocks, width] = table.shape() else {
            return Err("expected rank-2 block table".into());
        };
        let g = Geometry::new(*q, width, self.partitions)?;
        if blocks < 1 || width < 1 || table.dtype() != I32 || pos.dtype() != I32 || pos.len() < 2 {
            return Err(
                "expected nonempty i32 block table and at least two i32 position elements".into(),
            );
        }
        if !matches!(k.shape(), [_, INT8_BLOCK, KV, D])
            || k.shape() != v.shape()
            || k.dtype() != I8
            || v.dtype() != I8
            || [kn, vn]
                .iter()
                .any(|a| a.dtype() != I8 || a.len() != (g.n * KV * D) as usize)
            || [ks, vs]
                .iter()
                .any(|a| a.dtype() != F32 || a.len() != (KV * D) as usize)
        {
            return Err(format!(
                "invalid int8 KV layout, expected cache [blocks,{INT8_BLOCK},{KV},{D}], {} new rows and f32 scales per channel",
                g.n
            ));
        }
        if self.mode == Mode::Unsafe || (self.stats && self.mode != Mode::Fast) {
            return Err("incompatible NAX scales or PV statistics mode".into());
        }
        let mut out = vec![(vec![g.n, H * D], F16)];
        if self.stats {
            out.extend([
                (vec![KV * self.partitions.unwrap_or(g.pad / 8), 3], U32),
                (vec![H, g.n], U8),
            ])
        }
        Ok(out)
    }
    fn encode<'a>(&self, e: &Encoder<'a>, inputs: &[View<'a>], outputs: &[View<'a>]) -> Result<()> {
        if !inputs.iter().all(|a| a.contiguous()) {
            return Err("paged NAX requires row-contiguous inputs".into());
        }
        if self.scatter {
            crate::mlx::primitive::check_state_writes(inputs, 1, [true, true])?;
            for cache in &inputs[1..3] {
                let (base, offset) = cache.address()?;
                if (base | offset) % 16 != 0 {
                    return Err("in-place KV scatter requires 16-byte aligned cache buffers".into());
                }
            }
        }
        let x = e.aligned(
            &LIB,
            c"ort_mlx_copy_bytes",
            inputs.try_into().map_err(|_| "expected 9 NAX inputs")?,
            [16; 9],
        )?;
        for dst in outputs {
            dst.allocate()?
        }
        let g = Geometry::new(x[0], x[3].shape()[1], self.partitions)?;
        let params = g.params(self);
        let flags = if self.stats {
            outputs[2]
        } else {
            e.scratch(&[H, g.n], U8)?
        };
        let out = outputs[0];
        let scatter = || -> Result<()> {
            if !self.scatter {
                return Ok(());
            }
            let groups = ((g.n * KV * D / 16) as usize).div_ceil(256);
            e.dispatch(
                &LIB,
                c"ort_mlx_int8_scatter_kv",
                &[
                    Write(x[1]),
                    Write(x[2]),
                    Read(x[3]),
                    Read(x[4]),
                    Read(x[5]),
                    Read(x[6]),
                    Words(&[g.n as u32]),
                    Words(&[g.width as u32]),
                ],
                [groups, 1, 1],
                256,
            )?;
            e.barrier()
        };
        let overlay = |mask, params: &[u32]| {
            e.dispatch(
                &LIB,
                c"ort_mlx_int8_pref_exact_df",
                &[
                    Read(x[0]),
                    Read(x[1]),
                    Read(x[2]),
                    Read(x[3]),
                    Read(x[4]),
                    Read(x[5]),
                    Read(x[6]),
                    Read(x[7]),
                    Read(x[8]),
                    Write(out),
                    Read(mask),
                    Words(params),
                ],
                [H as usize, g.n as usize, 1],
                32,
            )
        };
        if self.partitions.is_none() || self.mode == Mode::ExactPv {
            scatter()?
        }
        let fast = if self.mode != Mode::ExactPv {
            let row_scale = e.scratch(&[KV, g.rows()], F32)?;
            let q = g.prescale(e, [x[0], x[7], x[8]], row_scale, flags, &params)?;
            if self.partitions.is_some() {
                scatter()?
            }
            let stats = if self.stats {
                outputs[1]
            } else {
                e.scratch(&[4], U32)?
            };
            Some((q, row_scale, stats))
        } else {
            None
        };
        let Some(parts) = self.partitions else {
            if let Some((q, row_scale, stats)) = fast {
                e.dispatch(
                    &LIB,
                    c"ort_mlx_int8_pref_thalf_48x128_8sg",
                    &[
                        Read(q),
                        Read(row_scale),
                        Read(x[1]),
                        Read(x[2]),
                        Read(x[3]),
                        Read(x[4]),
                        Read(x[5]),
                        Read(x[6]),
                        Read(x[8]),
                        Write(out),
                        Read(x[0]),
                        Read(x[7]),
                        Words(&params),
                        Write(stats),
                    ],
                    [(g.pad / 8) as usize, KV as usize, 1],
                    256,
                )?;
                e.barrier()?;
            }
            return overlay(flags, &params);
        };
        // The conditional exact pass reuses the high and low partial buffers.
        let partials = || e.scratch(&[H, g.n, parts, D], F32);
        let sums = || e.scratch(&[H, g.n, parts], F32);
        let (p, lo, s, sl) = (partials()?, partials()?, sums()?, sums()?);
        let rows = [H as usize, g.n as usize, 1];
        let overlay_params = [
            g.n as u32,
            g.pad as u32,
            g.width as u32,
            self.scatter as u32,
            1,
            self.scale.to_bits(),
            0,
        ];
        if let Some((q, row_scale, stats)) = fast {
            let (max, ml, me) = (sums()?, sums()?, e.scratch(&[H, g.n, parts], I32)?);
            e.dispatch(
                &LIB,
                c"ort_mlx_int8_dec_nax_8sg_128",
                &[
                    Read(q),
                    Read(row_scale),
                    Read(x[1]),
                    Read(x[2]),
                    Read(x[3]),
                    Read(x[4]),
                    Read(x[5]),
                    Read(x[6]),
                    Write(p),
                    Write(s),
                    Write(max),
                    Read(x[0]),
                    Read(x[7]),
                    Read(x[8]),
                    Write(ml),
                    Write(me),
                    Write(lo),
                    Write(sl),
                    Words(&params),
                    Write(stats),
                ],
                [KV as usize, 1, parts as usize],
                256,
            )?;
            e.dispatch(
                &LIB,
                c"ort_mlx_int8_dec_reduce_any",
                &[
                    Read(p),
                    Read(lo),
                    Read(s),
                    Read(sl),
                    Read(max),
                    Read(ml),
                    Read(me),
                    Read(x[8]),
                    Write(out),
                    Words(&params),
                ],
                rows,
                256,
            )?;
            e.barrier()?;
            if self.mode == Mode::Fast {
                return overlay(flags, &overlay_params);
            }
        }
        let pe = e.scratch(&[H, g.n, parts, D], I32)?;
        let se = e.scratch(&[H, g.n, parts], I32)?;
        let max = e.scratch(&[H, g.n, parts, 20], U32)?;
        let min = e.scratch(&[H, g.n, parts, 20], U32)?;
        let cancelled = e.scratch(&[H, g.n, parts], U8)?;
        let kulisch = e.scratch(&[H, g.n], U8)?;
        e.dispatch(
            &LIB,
            c"ort_mlx_int8_dec_exact_df",
            &[
                Read(x[0]),
                Read(x[1]),
                Read(x[2]),
                Read(x[3]),
                Read(x[4]),
                Read(x[5]),
                Read(x[6]),
                Read(x[7]),
                Read(x[8]),
                Write(p),
                Write(lo),
                Write(pe),
                Write(s),
                Write(sl),
                Write(se),
                Write(max),
                Write(min),
                Read(flags),
                Write(cancelled),
                Words(&params),
            ],
            [H as usize, g.n as usize, parts as usize],
            32,
        )?;
        e.barrier()?;
        e.dispatch(
            &LIB,
            c"ort_mlx_int8_dec_reduce_exact_df",
            &[
                Read(p),
                Read(lo),
                Read(pe),
                Read(s),
                Read(sl),
                Read(se),
                Read(max),
                Read(min),
                Read(x[8]),
                Write(out),
                Read(flags),
                Read(cancelled),
                Write(kulisch),
                Words(&params),
            ],
            rows,
            256,
        )?;
        e.barrier()?;
        overlay(kulisch, &overlay_params)
    }
}

#[cfg(test)]
#[derive(PartialEq)]
pub(super) struct Prescale {
    pub scale: f32,
    pub prefill: bool,
}
#[cfg(test)]
impl Primitive for Prescale {
    fn name(&self) -> &'static CStr {
        c"OrtMlxInt8NaxPrescaleProbe"
    }
    fn infer(&self, x: &[View<'_>]) -> Result<Vec<Spec>> {
        let g = Geometry::new(x[0], 1, (!self.prefill).then_some(1))?;
        if x.len() != 3
            || x[1..]
                .iter()
                .any(|a| a.dtype() != F32 || a.len() != (KV * D) as usize)
        {
            return Err("prescale requires f32 KV channel scales".into());
        }
        Ok(vec![(vec![KV, g.rows()], F32), (vec![H, g.n], U8)])
    }
    fn encode<'a>(&self, e: &Encoder<'a>, x: &[View<'a>], y: &[View<'a>]) -> Result<()> {
        let g = Geometry::new(x[0], 1, (!self.prefill).then_some(1))?;
        let args = e.aligned(&LIB, c"ort_mlx_copy_bytes", [x[0], x[1], x[2]], [16; 3])?;
        for dst in y {
            dst.allocate()?
        }
        let op = Attention {
            scale: self.scale,
            scatter: false,
            mode: Mode::Fast,
            partitions: g.parts,
            stats: false,
        };
        g.prescale(e, args, y[0], y[1], &g.params(&op))?;
        Ok(())
    }
}

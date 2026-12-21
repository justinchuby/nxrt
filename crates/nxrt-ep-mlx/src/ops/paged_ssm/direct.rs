//! Direct state writes must preserve the original destination views. The tiny
//! sentinel output keeps those writes live when no state tensor is returned.
use crate::engine::TranslationContext;
use crate::mlx::primitive::{self, Arg::*, Encoder, Primitive, Result, ShaderLibrary, Spec, View};
use crate::sys::mlx::{
    mlx_array, mlx_dtype__MLX_FLOAT16 as F16, mlx_dtype__MLX_FLOAT32 as F32,
    mlx_dtype__MLX_UINT8 as U8,
};
use std::ffi::CStr;

static LIB: ShaderLibrary = ShaderLibrary::new(include_bytes!(concat!(
    env!("OUT_DIR"),
    "/gdn_direct.metallib"
)));

#[derive(PartialEq)]
pub(super) enum Scan {
    Delta {
        hq: i32,
        active: bool,
        decay: bool,
        beta: bool,
        retrieve: bool,
        softplus: bool,
        sigmoid: bool,
        norm: i32,
        scale: f32,
    },
    Conv {
        dilation: i32,
        bias: bool,
        silu: bool,
    },
}
#[derive(PartialEq)]
pub(super) struct Direct {
    pub scan: Scan,
    pub capacity: i32,
    pub state: bool,
    pub updates: bool,
}
impl Direct {
    pub fn run(
        self,
        ctx: &mut TranslationContext,
        mut inputs: Vec<mlx_array>,
    ) -> Result<Vec<mlx_array>> {
        // The last two operands are external destinations, never materialize copies.
        let n = inputs.len() - 2;
        for a in &mut inputs[..n] {
            *a = ctx.contiguous(*a)?;
        }
        let arrays = if self.capacity > 0 {
            Vec::from(primitive::apply::<3, _>(self, ctx.stream(), &inputs)?)
        } else {
            Vec::from(primitive::apply::<2, _>(self, ctx.stream(), &inputs)?)
        };
        Ok(arrays.into_iter().map(|a| ctx.keep(a)).collect())
    }
    fn specs(&self, x: &[View<'_>]) -> Result<[Spec; 3]> {
        let cap = self.capacity;
        match self.scan {
            Scan::Delta { hq, .. } => {
                let ([n, _], [b, h, v, k]) = (x[0].shape(), x[2].shape()) else {
                    return Err("expected QKV [N,W] and state [B,H,V,K]".into());
                };
                if x.len() != 11 || *k != 128 || x[0].dtype() != F16 || x[2].dtype() != F32 {
                    return Err(
                        "direct delta kernel requires f16 QKV and f32 state with K=128".into(),
                    );
                }
                let width = hq
                    .checked_mul(*k)
                    .and_then(|w| w.checked_add(*h))
                    .and_then(|w| w.checked_add(h.checked_mul(*v)?))
                    .and_then(|w| cap.checked_mul(w))
                    .ok_or("delta capsule width exceeds i32")?;
                Ok([
                    (vec![*n, *h, *v], F16),
                    (x[2].shape().to_vec(), F32),
                    (vec![*b, width], F32),
                ])
            }
            Scan::Conv { .. } => {
                let ([_, c], [b, ch, _]) = (x[0].shape(), x[3].shape()) else {
                    return Err("expected input [N,C] and convolution history [B,C,L]".into());
                };
                if x.len() != 8
                    || c != ch
                    || x[1].shape().len() != 3
                    || [0, 1, 3, 4].iter().any(|&i| x[i].dtype() != F16)
                {
                    return Err(
                        "expected matching f16 convolution inputs, filters, history and bias"
                            .into(),
                    );
                }
                Ok([
                    (x[0].shape().to_vec(), F16),
                    (x[3].shape().to_vec(), F16),
                    (vec![*b, cap, *c], F16),
                ])
            }
        }
    }
}
impl Primitive for Direct {
    fn name(&self) -> &'static CStr {
        match self.scan {
            Scan::Delta { .. } => c"OrtMlxGatedDeltaNetDirect",
            Scan::Conv { .. } => c"OrtMlxCausalConvDirect",
        }
    }
    fn infer(&self, x: &[View<'_>]) -> Result<Vec<Spec>> {
        let mut specs = self.specs(x)?;
        if self.state {
            specs[1] = (vec![1], U8)
        }
        if self.updates {
            specs[2] = (vec![1], U8)
        }
        Ok(specs
            .into_iter()
            .take(if self.capacity > 0 { 3 } else { 2 })
            .collect())
    }
    fn encode<'a>(&self, e: &Encoder<'a>, x: &[View<'a>], y: &[View<'a>]) -> Result<()> {
        let n = x.len() - 2;
        if !x[..n].iter().all(|a| a.contiguous()) {
            return Err("direct state kernels require contiguous inputs".into());
        }
        let specs = self.specs(x)?;
        let cap = self.capacity > 0;
        for (i, write) in [self.state, self.updates && cap].into_iter().enumerate() {
            if !write {
                continue;
            }
            let dst = x[n + i];
            let (shape, dtype) = &specs[i + 1];
            if !dst.contiguous() || dst.dtype() != *dtype || dst.shape() != shape {
                return Err(format!(
                    "state destination {i} must be contiguous {shape:?}, dtype {dtype}"
                ));
            }
            let addr = dst.address()?.0;
            for (j, input) in x[..n + i].iter().enumerate() {
                if (j < n || self.state) && input.len() != 0 && addr == input.address()?.0 {
                    return Err(format!(
                        "state destination {i} aliases input {j}, provide disjoint storage"
                    ));
                }
            }
        }
        y[0].allocate()?;
        y[1].allocate()?;
        if cap {
            if self.state && self.updates {
                y[2].share(y[1])?
            } else {
                y[2].allocate()?
            }
        }
        let sentinel = if self.state {
            y[1]
        } else if self.updates && cap {
            y[2]
        } else {
            y[0]
        };
        let state = if self.state { x[n] } else { y[1] };
        let updates = if !cap {
            y[0]
        } else if self.updates {
            x[n + 1]
        } else {
            y[2]
        };
        let write = i32::from(self.state || (cap && self.updates));
        let count = x[0].shape()[0];
        let (kernel, grid, params) = match self.scan {
            Scan::Delta {
                hq,
                active,
                decay,
                beta,
                retrieve,
                softplus,
                sigmoid,
                norm,
                scale,
            } => {
                let &[b, h, v, k] = x[2].shape() else {
                    return Err("invalid delta state rank".into());
                };
                let tg = v % 16 == 0 && count <= 8 && self.capacity <= 8;
                let paired = v % 2 == 0;
                let kernel = match (tg, cap, paired) {
                    (true, true, _) => c"ort_mlx_gdn_direct_f16_k128_tg_cap",
                    (true, false, _) => c"ort_mlx_gdn_direct_f16_k128_tg_nocap",
                    (false, true, true) => c"ort_mlx_gdn_direct_f16_k128_cap_paired",
                    (false, true, false) => c"ort_mlx_gdn_direct_f16_k128_cap",
                    (false, false, true) => c"ort_mlx_gdn_direct_f16_k128_nocap_paired",
                    (false, false, false) => c"ort_mlx_gdn_direct_f16_k128_nocap",
                };
                let rows = b as usize * h as usize * v as usize;
                let grid = if tg {
                    rows / 16
                } else {
                    rows.div_ceil(if paired { 16 } else { 8 })
                };
                let params = [
                    b,
                    count,
                    h,
                    hq,
                    k,
                    v,
                    x[0].shape()[1],
                    self.capacity,
                    active as i32,
                    decay as i32,
                    beta as i32,
                    retrieve as i32,
                    softplus as i32,
                    sigmoid as i32,
                    norm,
                    write,
                    scale.to_bits() as i32,
                ];
                (kernel, grid, params.map(|v| v as u32).to_vec())
            }
            Scan::Conv {
                dilation,
                bias,
                silu,
            } => {
                let &[b, c, l] = x[3].shape() else {
                    return Err("invalid convolution history rank".into());
                };
                let kernel = if cap {
                    c"ort_mlx_causal_conv_direct_f16_cap"
                } else {
                    c"ort_mlx_causal_conv_direct_f16_nocap"
                };
                let params = [
                    b,
                    count,
                    c,
                    x[1].shape()[2],
                    l,
                    dilation,
                    bias as i32,
                    self.capacity,
                    silu as i32,
                    write,
                ];
                (
                    kernel,
                    (b as usize * c as usize).div_ceil(256),
                    params.map(|v| v as u32).to_vec(),
                )
            }
        };
        let mut args = x[..n].iter().copied().map(Read).collect::<Vec<_>>();
        args.extend([
            Write(y[0]),
            Write(sentinel),
            Write(state),
            Write(updates),
            Words(&params),
        ]);
        e.dispatch(&LIB, kernel, &args, [grid, 1, 1], 256)
    }
}

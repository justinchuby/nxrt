//! Metal 4 split-K and cooperative-tensor pipelines for packed and standard weights.
use crate::mlx::primitive::{Arg::*, Encoder, Primitive, Result, ShaderLibrary, Spec, View};
use crate::sys::mlx::{mlx_dtype__MLX_FLOAT16 as F16, mlx_dtype__MLX_UINT32 as U32};
use std::ffi::{CStr, CString};

#[cfg(has_metal4_nax)]
static LIB: ShaderLibrary = ShaderLibrary::new(include_bytes!(concat!(
    env!("OUT_DIR"),
    "/nax_matmul.metallib"
)));
#[cfg(not(has_metal4_nax))]
static LIB: ShaderLibrary = ShaderLibrary::new(&[]);

#[derive(PartialEq)]
pub(super) enum Layout {
    Standard,
    Packed { int3: bool },
}
#[derive(PartialEq)]
pub(super) struct Matmul {
    pub n: i32,
    pub k: i32,
    pub layout: Layout,
}

impl Matmul {
    fn pipeline(&self, m: usize) -> (String, [usize; 3], usize) {
        let tiles = self.n as usize / 32;
        let groups = self.k / 32;
        let rows = if m > 8 { 16 } else { 8 };
        let Layout::Packed { int3 } = self.layout else {
            let tile = if self.n >= 32768 && groups >= 16 {
                "k16_v2"
            } else {
                "k8p"
            };
            return (
                format!("ort_mlx_nax_std_int4_coop_ks8_{tile}_m{rows}"),
                [tiles, m.div_ceil(16), 1],
                256,
            );
        };
        let bits = if int3 { 3 } else { 4 };
        if m > 16 {
            let sm = if m > 64 { 64 } else { 32 };
            return (
                format!("ort_mlx_nax_packed_prefill_int{bits}_sm{sm}"),
                [tiles.div_ceil(2), m.div_ceil(sm * 2), 1],
                128,
            );
        }
        // Limit split-K to the available scale groups and instantiated tile variants.
        let ks = if int3 {
            if m <= 8 && groups >= 8 && self.n >= 16384 {
                8
            } else if groups >= 4 {
                4
            } else if groups >= 2 {
                2
            } else {
                1
            }
        } else if groups < 2 {
            1
        } else if m <= 8 && (4..=160).contains(&groups) && (14336..=65536).contains(&self.n) {
            4
        } else {
            2
        };
        (
            format!("ort_mlx_nax_packed_int{bits}_ks{ks}_m{rows}"),
            [tiles, 1, 1],
            32 * ks,
        )
    }
}
impl Primitive for Matmul {
    fn name(&self) -> &'static CStr {
        match self.layout {
            Layout::Standard => c"OrtMlxNaxStdInt4MatMul",
            Layout::Packed { .. } => c"OrtMlxNaxPackedMatMul",
        }
    }
    fn infer(&self, x: &[View<'_>]) -> Result<Vec<Spec>> {
        let [a, w, s] = x else {
            return Err("expected activation, weights and scales".into());
        };
        let (n, k) = (self.n, self.k);
        let mut shape = a.shape().to_vec();
        if k <= 0
            || n <= 0
            || k % 32 != 0
            || n % 32 != 0
            || shape.last() != Some(&k)
            || a.dtype() != F16
            || w.dtype() != U32
            || s.dtype() != F16
        {
            return Err(format!(
                "expected f16 [...,{k}], uint32 weights and f16 scales with positive K and N divisible by 32, got {shape:?}, K={k}, N={n}"
            ));
        }
        let valid = match self.layout {
            Layout::Standard => {
                shape.len() == 2 && w.shape() == [n, k / 8] && s.shape() == [n, k / 32]
            }
            Layout::Packed { int3 } => {
                w.shape() == [n / 32, k / 32, 32, if int3 { 3 } else { 4 }]
                    && s.shape() == [n / 32, k / 32, 8, 4]
            }
        };
        if !valid {
            return Err(format!(
                "invalid weight {:?} or scale {:?} layout for K={k}, N={n}",
                w.shape(),
                s.shape()
            ));
        }
        *shape.last_mut().unwrap() = n;
        Ok(vec![(shape, F16)])
    }
    fn encode<'a>(&self, e: &Encoder<'a>, x: &[View<'a>], y: &[View<'a>]) -> Result<()> {
        if !x.iter().all(|a| a.contiguous()) {
            return Err("NAX matmul requires contiguous inputs".into());
        }
        y[0].allocate()?;
        let m = x[0].len() / self.k as usize;
        if m == 0 {
            return Ok(());
        }
        let params = [
            u32::try_from(m).map_err(|_| "activation row count exceeds u32")?,
            self.k as u32,
            self.n as u32,
            self.k as u32 / 32,
        ];
        let [a, w, s] = e.aligned(
            &LIB,
            c"ort_mlx_nax_copy_bytes",
            [x[0], x[1], x[2]],
            [
                8,
                16,
                if self.layout == Layout::Standard {
                    1
                } else {
                    8
                },
            ],
        )?;
        let (name, grid, threads) = self.pipeline(m);
        let kernel = CString::new(name).map_err(|_| "invalid NAX pipeline name")?;
        e.dispatch(
            &LIB,
            &kernel,
            &[Read(a), Read(w), Read(s), Write(y[0]), Words(&params)],
            grid,
            threads,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_tiles_cover_row_boundaries() {
        for int3 in [true, false] {
            let op = Matmul {
                n: 16384,
                k: 1024,
                layout: Layout::Packed { int3 },
            };
            for (m, suffix) in [
                (8, "m8"),
                (9, "m16"),
                (16, "m16"),
                (17, "sm32"),
                (64, "sm32"),
                (65, "sm64"),
            ] {
                assert!(op.pipeline(m).0.ends_with(suffix));
            }
        }
    }
}

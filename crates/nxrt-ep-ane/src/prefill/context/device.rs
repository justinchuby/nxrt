//! A single attention tile can publish directly into a projection's input
//! while its bank is locked. No intermediate host tensor is allocated.
use super::super::attention::Ports;
use super::*;
use crate::lower;
use ane::{DataType::Float32, TensorData};

pub(super) struct Device {
    ports: Ports<4>,
    mask: Vec<usize>,
    kv: [usize; 4],
    staged: usize,
}

impl Device {
    pub(super) fn compile(
        a: &Attention,
        shapes: &[Vec<usize>],
        profile: Profile,
    ) -> Result<Option<Self>> {
        let [batch, h, s, d] = a.shape;
        let [_, _, _, key, _, mask] = shapes else {
            return Ok(None);
        };
        let &[_, kh, t, _] = key.as_slice() else {
            return Ok(None);
        };
        let rows = a.layout.rows;
        if rows < profile.min_rows.get().max(2)
            || rows > profile.tile_rows.get()
            || !matches!(mask.as_slice(), [l,r] | [1,1,l,r] if *l==s && *r==t)
            || t == 0
            || !t.is_multiple_of(Float32.aligned_row_stride(1))
            || !a.layout.width.is_multiple_of(Float32.aligned_row_stride(1))
            || !profile.exact_prefill.map_or_else(
                || procedure_widths(profile.tile_rows.get(), false).any(|w| w == rows),
                |p| p.widths().any(|w| w.get() == rows),
            )
        {
            return Ok(None);
        }
        let scores = rows as f64 * h as f64 * t as f64;
        let bytes = 4.
            * (rows as f64 * a.layout.width as f64
                + 2. * batch as f64 * kh as f64 * t as f64 * d as f64
                + s as f64 * t as f64);
        if !profile.attention_fits(scores, d, bytes) {
            return Ok(None);
        }
        let g = ane::Graph::new();
        let kv = [batch, kh, t, d];
        let q = g.placeholder([batch, s, h, d], Float32).map_err(error)?;
        let k = g.placeholder(kv, Float32).map_err(error)?;
        let v = g.placeholder(kv, Float32).map_err(error)?;
        let m = g.placeholder([s, t], Float32).map_err(error)?;
        let qt = g.transpose(&q, [0, 2, 1, 3]).map_err(error)?;
        let z = lower::attention(&g, &qt, &k, &v, None, lower::Mask::Visible(&m), false)?;
        let z = g.transpose(&z, [0, 2, 1, 3]).map_err(error)?;
        let z = g.reshape(&z, [rows, a.layout.width]).map_err(error)?;
        let ports = Ports::compile(&g, [q, k, v, m], z)?;
        Ok(Some(Self {
            ports,
            mask: mask.clone(),
            kv,
            staged: bytes as usize,
        }))
    }

    pub(super) fn run(
        &self,
        x: &TensorView,
        extra: &[TensorView],
        dst: &TensorData,
    ) -> Result<Option<usize>> {
        let [k, v, m] = extra else { return Ok(None) };
        if k.shape != self.kv
            || v.shape != self.kv
            || m.shape != self.mask
            || m.dtype != DataType::Bool
            || !m.device.is_host_accessible()
            || !m.is_contiguous()
            || !k.is_contiguous()
            || !v.is_contiguous()
            || self.ports.output.validate(dst).is_err()
        {
            return Ok(None);
        }
        m.validate()?;
        // SAFETY: validated contiguous host Bool is one byte per entry,
        // borrowed only for this synchronous invocation.
        let mask = unsafe { std::slice::from_raw_parts(m.data_ptr::<u8>(), m.byte_size()) };
        if mask
            .chunks_exact(self.kv[2])
            .any(|row| row.iter().all(|&x| x == 0))
        {
            return Ok(None);
        }
        for (port, view) in self.ports.feeds.iter().zip([x, k, v]) {
            port.write(host::contiguous_f32_slice(view)?)
                .map_err(error)?;
        }
        {
            let mut data = self.ports.feeds[3].as_f32_slice_mut().map_err(error)?;
            for (y, &b) in data.iter_mut().zip(mask) {
                *y = if b != 0 { 1. } else { 0. };
            }
        }
        self.ports.run(dst)?;
        Ok(Some(self.staged))
    }
}

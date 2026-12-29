//! Reuse a masked specialization for multi-row append. Left padding shifts
//! the causal origin and all keys together, including local causal windows.
use super::*;
use nxrt_ep_api::{DevicePtr, DevicePtrMut};
use nxrt_ir::{DeviceId, compute_contiguous_strides};

pub(super) fn capacity(a: &Attention<'_>) -> Option<usize> {
    let [_, _, _, query, keys, past, ..] = a.geometry;
    (a.has_past
        && a.mask.is_none()
        && a.outputs.len() == 3
        && query == keys
        && query > 1
        && past > 0)
        .then(|| (past as usize).next_multiple_of(128))
}

pub(super) struct Bucket {
    kernel: AttentionKernel,
    mask: Vec<f32>,
    history: [Vec<f32>; 2],
    present: [Vec<f32>; 2],
}

impl Bucket {
    pub(super) fn run(
        slot: &mut Option<Self>,
        parent: &DynamicAttention,
        logical: &Attention<'_>,
        cap: usize,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed("ML Drift invalid append Attention buffers or capacity".into())
        };
        let mut shapes = logical.inputs.to_vec();
        let past = shapes[4][2];
        let total = cap + logical.geometry[4] as usize;
        shapes[3] = vec![1, total];
        shapes[4][2] = cap;
        shapes[5][2] = cap;
        if slot.as_ref().is_none_or(|b| b.kernel.inputs != shapes) {
            let spec = AttentionSpec {
                mask_present: true,
                ..parent.spec
            };
            let physical = spec.geometry(&shapes).ok_or_else(invalid)?;
            let kernel = physical.compile(Arc::clone(&parent.backend))?;
            let zeros = |shape: &[usize]| vec![0.; shape.iter().product()];
            *slot = Some(Self {
                history: std::array::from_fn(|i| zeros(&shapes[4 + i])),
                present: std::array::from_fn(|i| zeros(&kernel.outputs[1 + i])),
                mask: vec![0.; total],
                kernel,
            });
        }
        let b = slot.as_mut().ok_or_else(invalid)?;
        if outputs.len() != 3
            || outputs.iter().zip(&logical.outputs).any(|(v, s)| {
                v.shape != s
                    || v.dtype != DataType::Float32
                    || !v.device.is_host_accessible()
                    || !v.is_contiguous()
                    || v.is_absent()
                    || v.validate().is_err()
            })
        {
            return Err(invalid());
        }
        let mut feeds = inputs.to_vec();
        let mut outs: Vec<_> = outputs
            .iter_mut()
            .map(|y| {
                TensorMut::new(y.data, y.dtype, y.shape, y.strides, y.device)
                    .with_byte_offset(y.byte_offset)
            })
            .collect();
        let host = DeviceId::cpu();
        let pad = cap - past;
        b.mask[..pad].fill(f32::NEG_INFINITY);
        b.mask[pad..].fill(0.);
        let strides: Vec<_> = shapes
            .iter()
            .map(|s| compute_contiguous_strides(s))
            .collect::<std::result::Result<_, _>>()
            .map_err(|_| invalid())?;
        let out_strides: Vec<_> = b
            .kernel
            .outputs
            .iter()
            .map(|s| compute_contiguous_strides(s))
            .collect::<std::result::Result<_, _>>()
            .map_err(|_| invalid())?;
        feeds[3] = TensorView::new(
            DevicePtr(b.mask.as_ptr().cast()),
            DataType::Float32,
            &shapes[3],
            &strides[3],
            host,
        );
        // This host executable bypasses GraphKernel staging. Count its actual
        // FP32 ports (including the mask and padding), not device bus traffic.
        let dispatch = |inputs: &[TensorView], outputs: &mut [TensorMut]| {
            let started = crate::drift::graph::graph_timer();
            b.kernel.execute(inputs, outputs)?;
            if let Some(started) = started {
                let elapsed = started.elapsed();
                let input_bytes: usize = inputs.iter().map(|v| v.byte_size()).sum();
                let output_bytes: usize = outputs.iter().map(|v| v.byte_size()).sum();
                eprintln!(
                    "drift-attention-append past={past} capacity={cap} host_input_bytes={input_bytes} host_output_bytes={output_bytes} run_ms={:.3}",
                    elapsed.as_secs_f64() * 1000.0,
                );
            }
            Ok(())
        };
        if pad == 0 {
            return dispatch(&feeds, outputs);
        }
        for i in 0..2 {
            let view = &inputs[4 + i];
            let depth = view.shape[3];
            view.validate()?;
            let ptr = view.data_ptr::<f32>();
            if view.dtype != DataType::Float32
                || !view.device.is_host_accessible()
                || !view.is_contiguous()
                || view.is_absent()
                || ptr.is_null()
                || !ptr.is_aligned()
            {
                return Err(invalid());
            }
            // SAFETY: geometry and view validation bound a dense host FP32 history.
            let data = unsafe { std::slice::from_raw_parts(ptr, view.numel()) };
            stage_history(data, &mut b.history[i], past * depth, cap * depth);
            feeds[4 + i] = TensorView::new(
                DevicePtr(b.history[i].as_ptr().cast()),
                DataType::Float32,
                &shapes[4 + i],
                &strides[4 + i],
                host,
            );
            outs[1 + i] = TensorMut::new(
                DevicePtrMut(b.present[i].as_mut_ptr().cast()),
                DataType::Float32,
                &b.kernel.outputs[1 + i],
                &out_strides[1 + i],
                host,
            );
        }
        dispatch(&feeds, &mut outs)?;
        for (src, y) in b.present.iter().zip(&mut outputs[1..]) {
            let depth = y.shape[3];
            let ptr = y.data_ptr_mut::<f32>();
            if ptr.is_null() || !ptr.is_aligned() {
                return Err(invalid());
            }
            // SAFETY: validated logical outputs are dense, writable host FP32.
            let data = unsafe { std::slice::from_raw_parts_mut(ptr, y.numel()) };
            for (row, dst) in src
                .chunks_exact(total * depth)
                .zip(data.chunks_exact_mut((total - pad) * depth))
            {
                dst.copy_from_slice(&row[pad * depth..]);
            }
        }
        Ok(())
    }
}

fn stage_history(data: &[f32], padded: &mut [f32], width: usize, stride: usize) {
    for (src, dst) in data
        .chunks_exact(width)
        .zip(padded.chunks_exact_mut(stride))
    {
        let (prefix, tail) = dst.split_at_mut(stride - width);
        prefix.fill(0.);
        tail.copy_from_slice(src);
    }
}

#[test]
fn rewind_clears_stale_keys_in_every_head() {
    let mut storage = [f32::NAN; 12];
    stage_history(&[1., 2., 3., 4., 5., 6., 7., 8.], &mut storage, 4, 6);
    assert_eq!(storage, [0., 0., 1., 2., 3., 4., 0., 0., 5., 6., 7., 8.]);
    stage_history(&[10., 11., 12., 13.], &mut storage, 2, 6);
    assert_eq!(
        storage,
        [0., 0., 0., 0., 10., 11., 0., 0., 0., 0., 12., 13.]
    );
}

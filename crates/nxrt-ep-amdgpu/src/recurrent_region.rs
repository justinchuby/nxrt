#[cfg(target_os = "linux")]
use crate::hip::{GraphApi, HipKernel, InvocationGraph, overlaps, ptr_arg};
use crate::rms_norm;
#[cfg(target_os = "linux")]
use nxrt_ep_api::{
    Kernel, TensorMut, TensorView,
    device_recording::{DeviceRecording, DeviceRecordingKernel, OwnedI64Shape},
};
use nxrt_ep_api::{Result, TensorMetadata};
use nxrt_ir::DataType;
#[cfg(target_os = "linux")]
use nxrt_ir::DeviceId;
#[cfg(target_os = "linux")]
use std::{
    ffi::{CStr, c_void},
    num::NonZeroUsize,
    sync::Arc,
};
pub(crate) mod corridor;
#[cfg(target_os = "linux")]
pub(crate) mod paired_recording;
mod proof;
#[cfg(any(target_os = "linux", all(test, feature = "fusion-ablation")))]
pub(crate) use proof::{Fuse, matches, paired_q8, spec};
#[cfg(target_os = "linux")]
pub(crate) const SOURCE: &str = concat!(include_str!("recurrent_region.hip"), "\0");
#[cfg(target_os = "linux")]
const THREADS: u32 = 128;
const F32: DataType = DataType::Float32;
const RMS_SCALE_INPUT: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Spec {
    Conv {
        channels: usize,
        taps: usize,
        history: usize,
    },
    Readout {
        key_heads: usize,
        value_heads: usize,
        d_k: usize,
        d_v: usize,
        scale: f32,
        rms: Option<rms_norm::Spec>,
    },
}

fn refuse(detail: impl std::fmt::Display) -> nxrt_ep_api::EpError {
    crate::fp32_pair::unsupported("recurrent region", detail)
}

impl Spec {
    #[cfg(target_os = "linux")]
    pub(crate) fn entry(self) -> &'static CStr {
        match self {
            Self::Conv { .. } => c"recurrent_conv",
            Self::Readout { .. } => c"recurrent_gated_delta",
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn rms(self) -> Option<rms_norm::Spec> {
        match self {
            Self::Conv { .. } => None,
            Self::Readout { rms, .. } => rms,
        }
    }

    fn geometry(self, inputs: &[TensorMetadata<'_>]) -> Result<(usize, usize, [Vec<usize>; 2])> {
        let valid = |m: &TensorMetadata<'_>, shape: &[usize]| {
            m.present && m.dtype == F32 && m.shape == shape
        };
        let bad = || {
            refuse(
                "bind nonempty batch-one FP32 rows, exact compiled operand shapes, and both invariant state ports",
            )
        };
        match self {
            Self::Conv {
                channels,
                taps,
                history,
            } => {
                let [x, w, bias, prior, shape] = inputs else {
                    return Err(bad());
                };
                let &[1, c, t] = x.shape else {
                    return Err(bad());
                };
                if c != channels
                    || t == 0
                    || !valid(x, &[1, channels, t])
                    || !valid(w, &[channels, taps])
                    || bias.present
                    || !valid(prior, &[1, channels, history])
                    || !shape.present
                    || shape.dtype != DataType::Int64
                    || shape.shape != [3]
                {
                    return Err(bad());
                }
                let work = t
                    .checked_add(history)
                    .and_then(|n| n.checked_mul(channels))
                    .ok_or_else(bad)?;
                Ok((t, work, [x.shape.to_vec(), prior.shape.to_vec()]))
            }
            Self::Readout {
                key_heads,
                value_heads,
                d_k,
                d_v,
                rms,
                ..
            } => {
                let [x, d, b, prior, qe, ke, metadata @ ..] = inputs else {
                    return Err(bad());
                };
                let metadata = if rms.is_some() {
                    let Some((scale, rest)) = metadata.split_first() else {
                        return Err(bad());
                    };
                    if !valid(scale, &[d_v]) {
                        return Err(refuse("bind the original immutable FP32 RMS scale"));
                    }
                    rest
                } else {
                    metadata
                };
                let &[1, _, t] = x.shape else {
                    return Err(bad());
                };
                let width = value_heads * d_v;
                let channels = 2 * key_heads * d_k + width;
                if t == 0
                    || !valid(x, &[1, channels, t])
                    || !valid(d, &[1, t, value_heads])
                    || !valid(b, &[1, t, value_heads])
                    || !valid(prior, &[1, value_heads, d_k, d_v])
                    || !valid(qe, &[])
                    || !valid(ke, &[])
                    || metadata.iter().any(|m| {
                        !m.present || m.dtype != DataType::Int64 || !matches!(m.shape, [1..=5])
                    })
                {
                    return Err(bad());
                }
                Ok((
                    t,
                    width,
                    [vec![1, t, value_heads, d_v], prior.shape.to_vec()],
                ))
            }
        }
    }
}

#[cfg(target_os = "linux")]
struct Addresses {
    operands: [*const c_void; 7],
    primary: *mut c_void,
    successor: *mut c_void,
}

#[cfg(target_os = "linux")]
fn bind_addresses(
    device: DeviceId,
    inputs: &[TensorView<'_>],
    y: &mut TensorMut<'_>,
    next: &mut TensorMut<'_>,
) -> Result<Addresses> {
    let primary = y.data_ptr_mut::<c_void>();
    let successor = if next.byte_size() == 0 {
        std::ptr::null_mut()
    } else {
        next.data_ptr_mut::<c_void>()
    };
    let ranges = [
        (primary.addr(), y.byte_size()),
        (successor.addr(), next.byte_size()),
    ];
    if ranges
        .iter()
        .any(|&(p, n)| n != 0 && (p == 0 || !p.is_multiple_of(4)))
        || overlaps(ranges[0].0, ranges[0].1, ranges[1].0, ranges[1].1)
    {
        return Err(refuse(
            "acquire aligned disjoint primary and successor buffers",
        ));
    }
    let mut operands = [std::ptr::null::<c_void>(); 7];
    for (slot, input) in inputs.iter().enumerate() {
        if input.is_absent() {
            continue;
        }
        input.validate()?;
        let size = input.byte_size();
        if input.device != device || !input.is_contiguous() {
            return Err(refuse("bind dense operands on the compiled Device"));
        }
        if size == 0 {
            continue;
        }
        let address = input.data_ptr::<c_void>();
        if address.is_null()
            || !address.addr().is_multiple_of(input.dtype.byte_size())
            || ranges
                .iter()
                .any(|&(p, n)| overlaps(p, n, address.addr(), size))
        {
            return Err(refuse(
                "bind aligned Device operands disjoint from both outputs",
            ));
        }
        if let Some(ptr) = operands.get_mut(slot) {
            *ptr = address;
        }
    }
    Ok(Addresses {
        operands,
        primary,
        successor,
    })
}

#[cfg(target_os = "linux")]
pub(crate) struct Writer {
    pub(crate) spec: Spec,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) rms_kernel: Option<Arc<HipKernel>>,
    pub(crate) api: GraphApi,
    pub(crate) device: DeviceId,
    pub(crate) inputs: usize,
    pub(crate) shape_operands: Vec<OwnedI64Shape>,
}

#[cfg(target_os = "linux")]
impl Kernel for Writer {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if inputs.len() != self.inputs {
            return Err(refuse("bind every compiled recurrent operand in order"));
        }
        let (_, _, outputs) = self.spec.geometry(inputs)?;
        for shape in &outputs {
            nxrt_ir::checked_expected_bytes(F32, shape)
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or_else(|| {
                    refuse("split the invocation to keep both FP32 outputs addressable")
                })?;
        }
        Ok(Some(Vec::from(outputs)))
    }

    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, _: &[TensorView<'_>], _: &mut [TensorMut<'_>]) -> Result<()> {
        Err(refuse(
            "direct execution is disabled; use a certified retained Device graph",
        ))
    }

    fn device_recording(&self) -> Option<&dyn DeviceRecordingKernel> {
        Some(self)
    }
}

#[cfg(target_os = "linux")]
impl DeviceRecordingKernel for Writer {
    fn owned_i64_shape_inputs(&self) -> &[OwnedI64Shape] {
        &self.shape_operands
    }

    fn begin_recording(&self, stream: NonZeroUsize) -> Result<Box<dyn DeviceRecording>> {
        InvocationGraph::for_partition(&self.kernel, self.api, stream)
    }

    unsafe fn record(
        &self,
        recording: &mut dyn DeviceRecording,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
    ) -> Result<()> {
        let recording = InvocationGraph::from_recording(recording)?;
        if !recording.is_retained() || inputs.len() != self.inputs {
            return Err(refuse(
                "bind the exact retained Native stream and compiled operands",
            ));
        }
        let metadata = inputs
            .iter()
            .map(|view| TensorMetadata::new(view.dtype, view.shape, !view.is_absent()))
            .collect::<Vec<_>>();
        let (rows, work, [primary, successor]) = self.spec.geometry(&metadata)?;
        let rms = match (self.spec.rms(), &self.rms_kernel) {
            (Some(spec), Some(kernel)) => {
                let (width, blocks) = spec.geometry(&primary, inputs[RMS_SCALE_INPUT].shape)?;
                Some((spec, kernel, width, blocks))
            }
            (None, None) => None,
            _ => {
                return Err(refuse(
                    "compile the certified recurrent RMS epilogue and its recording kernel together",
                ));
            }
        };
        let [y, next] = outputs else {
            return Err(refuse("acquire both recurrent outputs"));
        };
        for (tensor, shape) in [(&*y, primary), (&*next, successor)] {
            tensor.validate()?;
            if tensor.is_absent()
                || tensor.dtype != F32
                || tensor.device != self.device
                || tensor.shape != shape
                || !tensor.is_contiguous()
            {
                return Err(refuse(format_args!(
                    "acquire the dense FP32 output {shape:?} on the compiled Device"
                )));
            }
        }
        let Addresses {
            operands,
            primary: mut y_ptr,
            successor: mut next_ptr,
        } = bind_addresses(self.device, inputs, y, next)?;
        let blocks = work.div_ceil(THREADS as usize).min(65_535) as u32;
        let mut rows = rows as u64;
        let [mut x, mut a, mut b, mut past, mut qe, mut ke, rms_scale] = operands;
        // SAFETY: Dense checked shapes, aligned nonempty addresses and disjoint
        // destinations match the HIP ABI. The Native graph owns every allocation.
        unsafe {
            match self.spec {
                Spec::Conv { channels, taps, .. } => {
                    let (mut channels, mut taps, mut dilation) =
                        (channels as u64, taps as u64, 1_u64);
                    self.kernel.record_graph_node(
                        recording,
                        "recurrent convolution",
                        blocks,
                        THREADS,
                        &mut [
                            ptr_arg(&mut x),
                            ptr_arg(&mut a),
                            ptr_arg(&mut past),
                            ptr_arg(&mut y_ptr),
                            ptr_arg(&mut next_ptr),
                            ptr_arg(&mut rows),
                            ptr_arg(&mut channels),
                            ptr_arg(&mut taps),
                            ptr_arg(&mut dilation),
                        ],
                    )
                }
                Spec::Readout {
                    key_heads,
                    value_heads,
                    d_k,
                    d_v,
                    mut scale,
                    ..
                } => {
                    let (mut key_heads, mut value_heads, mut d_k, mut d_v) =
                        (key_heads as u64, value_heads as u64, d_k as u64, d_v as u64);
                    self.kernel.record_graph_node(
                        recording,
                        "gated delta readout",
                        blocks,
                        THREADS,
                        &mut [
                            ptr_arg(&mut x),
                            ptr_arg(&mut a),
                            ptr_arg(&mut b),
                            ptr_arg(&mut past),
                            ptr_arg(&mut qe),
                            ptr_arg(&mut ke),
                            ptr_arg(&mut y_ptr),
                            ptr_arg(&mut next_ptr),
                            ptr_arg(&mut rows),
                            ptr_arg(&mut key_heads),
                            ptr_arg(&mut value_heads),
                            ptr_arg(&mut d_k),
                            ptr_arg(&mut d_v),
                            ptr_arg(&mut scale),
                        ],
                    )?;
                    if let Some((spec, kernel, width, blocks)) = rms {
                        // The unpublished context is this node's private input
                        // until both graph nodes finish; no other reader can see it.
                        rms_norm::record_rms(
                            kernel,
                            recording,
                            blocks,
                            width as u64,
                            spec.epsilon,
                            [y_ptr.cast_const(), rms_scale],
                            y_ptr,
                        )?;
                    }
                    Ok(())
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};

    #[cfg(target_os = "linux")]
    #[test]
    fn recurrent_binding_preserves_empty_history_and_rejects_aliases() {
        let device = DeviceId::cpu();
        let x = [0.25f32, 0.5];
        let mut y = [0.0f32; 2];
        let mut history = [0.0f32; 2];
        let x_view = TensorView::new(
            DevicePtr(x.as_ptr().cast()),
            F32,
            &[1, 1, 2],
            &[2, 2, 1],
            device,
        );
        let shape = [1, 1, 0];
        let no_history =
            TensorView::new(DevicePtr(std::ptr::null()), F32, &shape, &[0, 0, 1], device);
        let mut y_view = TensorMut::new(
            DevicePtrMut(y.as_mut_ptr().cast()),
            F32,
            &[1, 1, 2],
            &[2, 2, 1],
            device,
        );
        let mut empty = TensorMut::new(
            DevicePtrMut(history.as_mut_ptr().cast()),
            F32,
            &shape,
            &[0, 0, 1],
            device,
        );
        let bindings =
            bind_addresses(device, &[x_view, no_history], &mut y_view, &mut empty).unwrap();
        assert!(bindings.successor.is_null());
        assert!(!empty.is_absent());
        let alias = TensorView::new(
            DevicePtr(history.as_ptr().cast()),
            F32,
            &[1, 1, 2],
            &[2, 2, 1],
            device,
        );
        let mut next = TensorMut::new(
            DevicePtrMut(history.as_mut_ptr().cast()),
            F32,
            &[1, 1, 2],
            &[2, 2, 1],
            device,
        );
        assert!(
            bind_addresses(device, &[x_view, alias], &mut y_view, &mut next)
                .err()
                .unwrap()
                .to_string()
                .contains("disjoint")
        );
    }

    #[test]
    fn recurrent_context_follows_value_heads_not_query_width() {
        let spec = Spec::Readout {
            key_heads: 2,
            value_heads: 6,
            d_k: 4,
            d_v: 5,
            scale: 0.5,
            rms: None,
        };
        let m = |dims| TensorMetadata::new(F32, dims, true);
        let mut inputs = [
            m(&[1, 46, 3]),
            m(&[1, 3, 6]),
            m(&[1, 3, 6]),
            m(&[1, 6, 4, 5]),
            m(&[]),
            m(&[]),
        ];
        let (_, work, [context, state]) = spec.geometry(&inputs).unwrap();
        assert_eq!(
            (work, context.as_slice(), state.as_slice()),
            (30, &[1, 3, 6, 5][..], &[1, 6, 4, 5][..])
        );
        inputs[3] = m(&[1, 6, 5, 4]);
        assert!(spec.geometry(&inputs).is_err());
    }

    #[test]
    fn recurrent_rms_requires_exact_fp32_value_width_scale() {
        let rms = rms_norm::Spec::parse(
            &nxrt_ir::Node::new(
                nxrt_ir::NodeId(0),
                "RMSNormalization",
                vec![Some(nxrt_ir::ValueId(0)), Some(nxrt_ir::ValueId(1))],
                vec![nxrt_ir::ValueId(2)],
            ),
            29,
        )
        .unwrap();
        let spec = Spec::Readout {
            key_heads: 2,
            value_heads: 6,
            d_k: 4,
            d_v: 5,
            scale: 0.5,
            rms: Some(rms),
        };
        let m = |dims| TensorMetadata::new(F32, dims, true);
        let mut inputs = [
            m(&[1, 46, 3]),
            m(&[1, 3, 6]),
            m(&[1, 3, 6]),
            m(&[1, 6, 4, 5]),
            m(&[]),
            m(&[]),
            m(&[5]),
            TensorMetadata::new(DataType::Int64, &[4], true),
        ];
        let (_, _, outputs) = spec.geometry(&inputs).unwrap();
        assert_eq!(outputs, [vec![1, 3, 6, 5], vec![1, 6, 4, 5]]);
        for bad in [
            m(&[4]),
            TensorMetadata::new(DataType::Float16, &[5], true),
            TensorMetadata::new(F32, &[5], false),
        ] {
            inputs[RMS_SCALE_INPUT] = bad;
            assert!(spec.geometry(&inputs).is_err());
        }
    }
}

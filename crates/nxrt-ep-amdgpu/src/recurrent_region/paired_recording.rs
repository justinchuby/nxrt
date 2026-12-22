use std::{ffi::c_void, num::NonZeroUsize, sync::Arc};

use nxrt_ep_api::{
    Result, TensorMut, TensorView,
    device_recording::{
        DeviceRecording, DeviceRecordingKernel, PairedRecurrentLoan, PairedRecurrentRouteV1,
        ReplaySubmission,
    },
    tensor::{DevicePtr, DevicePtrMut},
};
use nxrt_ir::DeviceId;

use super::{F32, THREADS, Writer, refuse};
use crate::{
    hip::{HipKernel, InvocationGraph, overlaps, ptr_arg},
    packed_projection::Projection,
};

pub(crate) const SOURCE: &str = concat!(include_str!("paired_materialize.hip"), "\0");

pub(crate) struct Recorder {
    pub projections: [Projection; 3],
    pub conv: Writer,
    pub readout: Writer,
    pub materialize: Arc<HipKernel>,
    pub gate: Arc<HipKernel>,
    pub conv_shape: usize,
    pub route: PairedRecurrentRouteV1,
}

fn read<'a>(view: &'a mut TensorMut<'_>) -> TensorView<'a> {
    let address = view.data_ptr_mut::<c_void>().cast_const();
    TensorView::new(
        DevicePtr(address),
        view.dtype,
        view.shape,
        view.strides,
        view.device,
    )
}

fn write<'a>(view: &'a mut TensorMut<'_>) -> TensorMut<'a> {
    let address = view.data_ptr_mut::<c_void>();
    TensorMut::new(
        DevicePtrMut(address),
        view.dtype,
        view.shape,
        view.strides,
        view.device,
    )
}

fn valid_ranges(
    device: DeviceId,
    inputs: &[TensorView<'_>],
    outputs: &mut [TensorMut<'_>],
    workspace: &mut [PairedRecurrentLoan<'_>; PairedRecurrentRouteV1::RANGES],
) -> Result<()> {
    let bad = || {
        refuse(
            "paired recorder needs dense, aligned, disjoint Device workspace and outputs, separate from all inputs and weights",
        )
    };
    let mut ranges = Vec::new();
    for input in inputs {
        input.validate()?;
        if input.is_absent() || !input.is_contiguous() || input.device != device {
            return Err(bad());
        }
        let ptr = input.data_ptr::<c_void>().addr();
        let bytes = input.byte_size();
        if bytes != 0
            && (ptr == 0
                || !ptr.is_multiple_of(input.dtype.byte_size())
                || ptr.checked_add(bytes).is_none())
        {
            return Err(bad());
        }
        ranges.push((ptr, bytes));
    }
    if (0..6).any(|i| {
        ranges[..i]
            .iter()
            .any(|&(p, n)| overlaps(p, n, ranges[i].0, ranges[i].1))
    }) {
        return Err(bad());
    }
    let mut add = |view: &mut TensorMut<'_>, align| -> Result<()> {
        view.validate()?;
        let ptr = view.data_ptr_mut::<c_void>().addr();
        let bytes = view.byte_size();
        if view.is_absent()
            || !view.is_contiguous()
            || view.device != device
            || view.dtype != F32
            || (bytes != 0
                && (ptr == 0
                    || !ptr.is_multiple_of(align)
                    || ptr.checked_add(bytes).is_none()
                    || ranges.iter().any(|&(p, n)| overlaps(p, n, ptr, bytes))))
        {
            return Err(bad());
        }
        ranges.push((ptr, bytes));
        Ok(())
    };
    outputs.iter_mut().try_for_each(|view| add(view, 4))?;
    workspace
        .iter_mut()
        .try_for_each(|loan| add(&mut loan.tensor, PairedRecurrentRouteV1::ALIGNMENT))?;
    Ok(())
}

fn validate_loans(
    submission: ReplaySubmission,
    expected: &[Vec<usize>; PairedRecurrentRouteV1::RANGES],
    loans: &[PairedRecurrentLoan<'_>; PairedRecurrentRouteV1::RANGES],
) -> Result<()> {
    for (slot, (loan, shape)) in loans.iter().zip(expected).enumerate() {
        if loan.slot != slot
            || loan.submission != submission
            || loan.tensor.is_absent()
            || loan.tensor.shape != shape
        {
            return Err(refuse(format_args!(
                "paired recurrent workspace slot {slot} is missing, reordered, stale, or has different geometry; bind the exact current Native loans"
            )));
        }
    }
    Ok(())
}

impl Recorder {
    pub fn begin(&self, stream: NonZeroUsize) -> Result<Box<dyn DeviceRecording>> {
        self.conv.begin_recording(stream)
    }

    pub fn supports_replay(&self) -> bool {
        self.conv.kernel.replay_supported()
    }

    pub unsafe fn record(
        &self,
        recording: &mut dyn DeviceRecording,
        submission: ReplaySubmission,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        workspace: &mut [PairedRecurrentLoan<'_>; PairedRecurrentRouteV1::RANGES],
    ) -> Result<()> {
        let bad = || {
            refuse(
                "bind the exact paired recurrent submission and compiled output/workspace geometry",
            )
        };
        let graph = InvocationGraph::from_recording(recording)?;
        if !graph.matches_submission(submission) {
            return Err(bad());
        }
        let &[1, rows, hidden] = inputs[0].shape else {
            return Err(bad());
        };
        let route = self.route;
        let expected = route
            .workspace(rows)
            .filter(|_| hidden == route.hidden)
            .ok_or_else(bad)?;
        let [result, next_history, next_matrix] = outputs else {
            return Err(bad());
        };
        if result.shape != inputs[0].shape
            || next_history.shape != inputs[1].shape
            || next_matrix.shape != inputs[2].shape
        {
            return Err(bad());
        }
        validate_loans(submission, &expected, workspace)?;
        valid_ranges(self.conv.device, inputs, outputs, workspace)?;
        let [result, next_history, next_matrix] = outputs else {
            unreachable!()
        };
        let [raw_qkvz, raw_ba, x, z, beta, decay, filtered, context] =
            workspace.each_mut().map(|loan| &mut loan.tensor);
        let [qkvz_projection, ba_projection, output_projection] = &self.projections;
        // SAFETY: All loans and public destinations above are disjoint and
        // owned by this exact submission. Every graph node depends on its predecessor.
        unsafe {
            qkvz_projection.record(
                recording,
                &[inputs[0], inputs[3]],
                std::slice::from_mut(raw_qkvz),
            )?;
            ba_projection.record(
                recording,
                &[inputs[0], inputs[4]],
                std::slice::from_mut(raw_ba),
            )?;
        }

        let declared_values = route.heads * route.head_width;
        let work = rows * (route.channels + declared_values + route.heads);
        {
            let graph = InvocationGraph::from_recording(recording)?;
            let (mut qkvz, mut ba, mut dt, mut negative_a) = (
                read(raw_qkvz).data_ptr::<c_void>(),
                read(raw_ba).data_ptr::<c_void>(),
                inputs[6].data_ptr::<c_void>(),
                inputs[7].data_ptr::<c_void>(),
            );
            let (mut xp, mut zp, mut bp, mut dp) = (
                x.data_ptr_mut::<c_void>(),
                z.data_ptr_mut::<c_void>(),
                beta.data_ptr_mut::<c_void>(),
                decay.data_ptr_mut::<c_void>(),
            );
            let (mut rows, mut channels, mut values, mut heads) = (
                rows as u64,
                route.channels as u64,
                declared_values as u64,
                route.heads as u64,
            );
            // SAFETY: The eight arguments and dimensions match paired_materialize.hip;
            // four disjoint private destinations were checked before the first graph node.
            unsafe {
                self.materialize.record_graph_node(
                    graph,
                    "paired recurrent materialize",
                    work.div_ceil(THREADS as usize).min(65_535) as u32,
                    THREADS,
                    &mut [
                        ptr_arg(&mut qkvz),
                        ptr_arg(&mut ba),
                        ptr_arg(&mut dt),
                        ptr_arg(&mut negative_a),
                        ptr_arg(&mut xp),
                        ptr_arg(&mut zp),
                        ptr_arg(&mut bp),
                        ptr_arg(&mut dp),
                        ptr_arg(&mut rows),
                        ptr_arg(&mut channels),
                        ptr_arg(&mut values),
                        ptr_arg(&mut heads),
                    ],
                )?;
            }
        }
        // SAFETY: Write each state only into its acquired, unpublished successor.
        unsafe {
            self.conv.record(
                recording,
                &[
                    read(x),
                    inputs[8],
                    TensorView::absent(F32),
                    inputs[1],
                    inputs[self.conv_shape],
                ],
                &mut [write(filtered), write(next_history)],
            )?;
            self.readout.record(
                recording,
                &[
                    read(filtered),
                    read(decay),
                    read(beta),
                    inputs[2],
                    inputs[9],
                    inputs[10],
                    inputs[11],
                ],
                &mut [write(context), write(next_matrix)],
            )?;
        }
        {
            let graph = InvocationGraph::from_recording(recording)?;
            let mut gate = read(z).data_ptr::<c_void>();
            let mut destination = context.data_ptr_mut::<c_void>();
            let mut up = destination.cast_const();
            let mut count = (rows * declared_values) as u64;
            // SAFETY: The stock elementwise gate reads only its own context
            // element before writing it. Context stays private to this region.
            unsafe {
                self.gate.record_graph_node(
                    graph,
                    "paired recurrent gate",
                    (count as usize).div_ceil(THREADS as usize).min(65_535) as u32,
                    THREADS,
                    &mut [
                        ptr_arg(&mut gate),
                        ptr_arg(&mut up),
                        ptr_arg(&mut destination),
                        ptr_arg(&mut count),
                    ],
                )?;
            }
        }
        let shape = [1, rows, declared_values];
        let strides = nxrt_ir::compute_contiguous_strides(&shape).map_err(|error| {
            refuse(format_args!(
                "invalid dense output projection view: {error}"
            ))
        })?;
        let flat = TensorView::new(
            DevicePtr(read(context).data_ptr::<c_void>()),
            F32,
            &shape,
            &strides,
            context.device,
        );
        // SAFETY: The authored terminal Reshape is a dense view of this private
        // context and the verified packed output owns the only public result.
        unsafe {
            output_projection.record(recording, &[flat, inputs[5]], std::slice::from_mut(result))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_loans_reject_reorder_stale_identity_and_missing_equal_shape_views() {
        let route = PairedRecurrentRouteV1 {
            hidden: 32,
            channels: 96,
            heads: 2,
            head_width: 16,
            history: 3,
        };
        check_loan_refusals(route);
        check_loan_refusals(PairedRecurrentRouteV1 {
            hidden: 1024,
            channels: 6144,
            heads: 16,
            head_width: 128,
            history: 3,
        });
    }

    fn check_loan_refusals(route: PairedRecurrentRouteV1) {
        let submission = ReplaySubmission {
            stream: 7,
            plan: 1,
            slot: 2,
            generation: 3,
        };
        let shapes = route.workspace(3).unwrap();
        let strides = shapes
            .each_ref()
            .map(|shape| nxrt_ir::compute_contiguous_strides(shape).unwrap());
        let mut storage = shapes
            .each_ref()
            .map(|shape| vec![0f32; shape.iter().product()]);
        let mut loans = storage
            .each_mut()
            .into_iter()
            .enumerate()
            .map(|(slot, backing)| PairedRecurrentLoan {
                slot,
                submission,
                tensor: TensorMut::new(
                    DevicePtrMut(backing.as_mut_ptr().cast()),
                    F32,
                    &shapes[slot],
                    &strides[slot],
                    DeviceId::cpu(),
                ),
            })
            .collect::<Vec<_>>()
            .try_into()
            .ok()
            .unwrap();
        assert!(validate_loans(submission, &shapes, &loans).is_ok());
        loans.swap(4, 5);
        assert!(validate_loans(submission, &shapes, &loans).is_err());
        loans.swap(4, 5);
        for stale in [
            ReplaySubmission {
                generation: 2,
                ..submission
            },
            ReplaySubmission {
                slot: 3,
                ..submission
            },
            ReplaySubmission {
                plan: 5,
                ..submission
            },
            ReplaySubmission {
                stream: 6,
                ..submission
            },
        ] {
            loans[4].submission = stale;
            assert!(validate_loans(submission, &shapes, &loans).is_err());
        }
        loans[4].submission = submission;
        loans[4].tensor.shape = &shapes[0];
        assert!(validate_loans(submission, &shapes, &loans).is_err());
        loans[4].tensor.shape = &shapes[4];
        loans[4].tensor.absent = true;
        assert!(validate_loans(submission, &shapes, &loans).is_err());
    }
}

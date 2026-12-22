//! Shared checked axis/output geometry for Softmax and LogSoftmax.

use super::typed_workspace::TypedWorkspace;
use crate::dtype::{
    can_borrow_dense, output_direct_write_eligible_typed, slice_byte_range, to_dense_borrowed,
    to_dense_into, validate_host_output, write_dense,
};
use nxrt_ep_api::{
    EpError, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView, WorkspaceRequirement,
    WorkspaceView,
};
use nxrt_ir::DataType;
use std::mem::MaybeUninit;

pub(super) struct SoftmaxGeometry {
    pub(super) outer: usize,
    pub(super) width: usize,
    pub(super) inner: usize,
    pub(super) count: usize,
    pub(super) output_dtype: DataType,
    pub(super) workspace: TypedWorkspace<f32, 1>,
    wide_workspace: Option<TypedWorkspace<f64, 1>>,
}

impl SoftmaxGeometry {
    pub(super) fn new(
        op: &'static str,
        raw_axis: i64,
        coerce_2d: bool,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<Self> {
        let fail = |reason: String| EpError::KernelFailed(format!("{op}: {reason}"));
        let [input] = inputs else {
            return Err(fail(format!(
                "provide exactly one present X input, got {} slots",
                inputs.len()
            )));
        };
        if !input.present || !super::FLOAT_DTYPES.contains(&input.dtype) {
            return Err(fail(format!(
                "X must be a present floating tensor, got present={} dtype {:?}",
                input.present, input.dtype
            )));
        }
        let shape = input.shape;
        let rank = shape.len();
        let axis=if raw_axis<0 {raw_axis.checked_add(rank as i64)} else {Some(raw_axis)}
            .filter(|&axis|axis>=0 && (axis as usize)<rank)
            .ok_or_else(||fail(format!("axis {raw_axis} out of range for rank {rank}; provide rank >= 1 and axis in [-rank, rank)")))? as usize;
        let [output] = outputs else {
            return Err(fail(format!(
                "provide exactly one Y output, got {} slots",
                outputs.len()
            )));
        };
        let dtype = match output {
            OutputMetadata::Tensor { dtype, shape: out } => {
                if out.as_ref() != shape {
                    return Err(fail(format!(
                        "Y shape {out:?} must match X shape {shape:?}"
                    )));
                }
                *dtype
            }
            OutputMetadata::Unresolved { dtype } => *dtype,
            OutputMetadata::Absent => {
                return Err(fail(
                    "required Y output is absent; bind one floating output matching X shape".into(),
                ));
            }
        };
        if !super::FLOAT_DTYPES.contains(&dtype) {
            return Err(fail(format!("Y dtype {dtype:?} must be floating point")));
        }
        let product = |dims: &[usize]| {
            dims.iter().rev().try_fold(1usize,|n,&d|n.checked_mul(d)).ok_or_else(||fail(format!("shape {shape:?} has overflowing dense strides; reduce the tensor dimensions")))
        };
        let count = product(shape)?;
        let outer = product(&shape[..axis])?;
        let (width, inner) = if coerce_2d {
            (product(&shape[axis..])?, 1)
        } else {
            (shape[axis], product(&shape[axis + 1..])?)
        };
        let wide = input.dtype == DataType::Float64 && dtype == DataType::Float64;
        Ok(Self {
            outer,
            width,
            inner,
            count,
            output_dtype: dtype,
            workspace: TypedWorkspace::new(op, [("f32 staging", if wide { 0 } else { count })])?,
            wide_workspace: if wide {
                Some(TypedWorkspace::new(op, [("f64 staging", count)])?)
            } else {
                None
            },
        })
    }

    pub(super) fn is_wide(&self) -> bool {
        self.wide_workspace.is_some()
    }

    fn wide_source<'a>(
        &self,
        op: &str,
        input: &'a TensorView<'_>,
        output: &TensorMut,
    ) -> Result<Option<&'a [f64]>> {
        input.validate()?;
        if !input.device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "{op}: X on {:?} is not Host-accessible; transfer it to CPU",
                input.device
            )));
        }
        validate_host_output(op, output)?;
        if self.count == 0 || cfg!(target_endian = "big") || !can_borrow_dense::<f64>(input) {
            return Ok(None);
        }
        if let std::borrow::Cow::Borrowed(x) = to_dense_borrowed::<f64>(op, input)?
            && output_direct_write_eligible_typed::<f64>(output, self.count, &[slice_byte_range(x)])
        {
            return Ok(Some(x));
        }
        Ok(None)
    }

    pub(super) fn wide_requirement(
        &self,
        op: &str,
        views: Option<(&TensorView, &TensorMut)>,
    ) -> Result<WorkspaceRequirement> {
        let direct = if let Some((input, output)) = views {
            self.wide_source(op, input, output)?.is_some()
        } else {
            false
        };
        Ok(if self.count == 0 || direct {
            WorkspaceRequirement::NONE
        } else {
            self.wide_workspace.as_ref().unwrap().requirement()
        })
    }

    pub(super) fn run_wide<const LOG: bool>(
        &self,
        op: &str,
        input: &TensorView,
        output: &mut TensorMut,
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let source = self.wide_source(op, input, output)?;
        if self.count == 0 {
            return Ok(());
        }
        if let Some(source) = source {
            // SAFETY: wide_source proved complete, aligned, disjoint Host output.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    output.data_ptr_mut::<MaybeUninit<f64>>(),
                    self.count,
                )
            };
            let slab_len = self.width * self.inner;
            self.wide_slab_runs(dst, |first, run| {
                let start = first * slab_len;
                let src = &source[start..start + run.len()];
                for (src, dst) in src
                    .chunks_exact(slab_len)
                    .zip(run.chunks_exact_mut(slab_len))
                {
                    normalize_slab::<LOG>(dst.write_copy_of_slice(src), self.inner);
                }
            });
            return Ok(());
        }
        // SAFETY: the execution context lends exclusive live Host scratch.
        // Snapshot all of X before publishing Y, including overlapping views.
        unsafe {
            self.wide_workspace
                .as_ref()
                .unwrap()
                .with_buffers(workspace, |[dst]| {
                    to_dense_into(op, input, dst)?;
                    let slab_len = self.width * self.inner;
                    self.wide_slab_runs(dst, |_, run| {
                        for slab in run.chunks_exact_mut(slab_len) {
                            normalize_slab::<LOG>(slab, self.inner);
                        }
                    });
                    write_dense(output, dst)
                })
        }
    }

    fn wide_slab_runs<T: Send>(&self, data: &mut [T], run: impl Fn(usize, &mut [T]) + Sync) {
        let slab_len = self.width * self.inner;
        let slabs_per_task = (4096 / slab_len).max(1);
        if self.count >= 16 * 1024
            && self.outer / slabs_per_task >= 2
            && crate::task_runtime::caller_has_standard_fp_mode()
        {
            crate::task_runtime::chunk_runs_mut(data, slab_len, slabs_per_task, |first, data| {
                let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                run(first, data);
            });
        } else {
            run(0, data);
        }
    }
}

fn normalize_slab<const LOG: bool>(data: &mut [f64], inner: usize) {
    if inner == 1 {
        let mut max = f64::NEG_INFINITY;
        for &v in data.iter() {
            if v > max {
                max = v;
            }
        }
        let mut sum = 0.0;
        for slot in data.iter_mut() {
            let shifted = *slot - max;
            let exp = shifted.exp();
            sum += exp;
            *slot = if LOG { shifted } else { exp };
        }
        let scale = if LOG { sum.ln() } else { sum.recip() };
        for slot in data {
            *slot = if LOG { *slot - scale } else { *slot * scale };
        }
        return;
    }

    const TILE: usize = 64;
    for col in (0..inner).step_by(TILE) {
        let end = (col + TILE).min(inner);
        let len = end - col;
        let mut maxima = [f64::NEG_INFINITY; TILE];
        let mut sums = [0.0; TILE];
        for row in data.chunks_exact(inner) {
            for (max, &v) in maxima[..len].iter_mut().zip(&row[col..end]) {
                if v > *max {
                    *max = v;
                }
            }
        }
        for row in data.chunks_exact_mut(inner) {
            for ((slot, &max), sum) in row[col..end].iter_mut().zip(&maxima).zip(&mut sums) {
                let shifted = *slot - max;
                let exp = shifted.exp();
                *sum += exp;
                *slot = if LOG { shifted } else { exp };
            }
        }
        for scale in &mut sums[..len] {
            *scale = if LOG { scale.ln() } else { scale.recip() };
        }
        for row in data.chunks_exact_mut(inner) {
            for (slot, &scale) in row[col..end].iter_mut().zip(&sums) {
                *slot = if LOG { *slot - scale } else { *slot * scale };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::CpuExecutionProvider;
    use crate::kernels::testutil::{Owned, PreparedTestKernel};
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, ExecutionProvider, TensorMut, TensorView};
    use nxrt_ir::{Attribute, DataType, DeviceId, Node, NodeId};

    fn check_pair(log: bool, delta: f64, [a, b]: [f64; 2]) {
        let expected = [-(-delta).exp().ln_1p(), -delta.exp().ln_1p()];
        for (got, want) in [a, b].into_iter().zip(expected) {
            let want = if log { want } else { want.exp() };
            assert!((got - want).abs() < 5e-15, "{got} vs {want}");
        }
    }

    #[test]
    fn native_f64_softmax_preserves_axis_precision_and_strided_outputs() {
        let ep = CpuExecutionProvider::new().unwrap();
        let shape = [2, 65];
        let mut values = [1e10; 130];
        values[65..].fill(1e10 + 1.0);
        let physical = values
            .iter()
            .flat_map(|&v| [v, f64::NAN])
            .collect::<Vec<_>>();
        let dense = Owned::f64(&shape, &values);
        let strided = Owned::f64(&[260], &physical).with_view(&shape, &[130, 2]);
        for (opset, op) in [21, 29]
            .into_iter()
            .flat_map(|opset| ["Softmax", "LogSoftmax"].map(|op| (opset, op)))
        {
            let mut node = Node::new(NodeId(0), op, vec![], vec![]);
            node.attributes.insert("axis".into(), Attribute::Int(0));
            let claim = ep.supports_op(
                &node,
                opset,
                &[nxrt_ir::static_shape(shape)],
                &[DataType::Float64],
                &[],
            );
            assert!(claim.is_supported(), "{op} at opset {opset}: {claim:?}");
            let kernel = ep.get_kernel(&node, &[shape.to_vec()], opset).unwrap();
            let mut out = Owned::f64(&shape, &[f64::NAN; 130]);
            kernel
                .execute_prepared(&[dense.view()], &mut [out.view_mut()])
                .unwrap();
            let expected = out.to_f64();
            for col in 0..65 {
                check_pair(
                    op == "LogSoftmax",
                    -1.0,
                    [expected[col], expected[65 + col]],
                );
            }
            let mut out = Owned::f64(&[260], &[f64::NAN; 260]).with_view(&shape, &[130, 2]);
            kernel
                .execute_prepared(&[strided.view()], &mut [out.view_mut()])
                .unwrap();
            for (i, pair) in out.to_f64().chunks_exact(2).enumerate() {
                assert_eq!(pair[0], expected[i]);
                assert!(pair[1].is_nan());
            }
        }
    }

    #[test]
    fn native_f64_softmax_parallel_legacy_rows() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
            .install(|| {
                let registry = crate::kernels::build_cpu_registry().unwrap();
                let shape = [8193, 1, 2];
                let values = (0..shape[0])
                    .flat_map(|row| [1e10, 1e10 + (row % 4) as f64])
                    .collect::<Vec<_>>();
                let input = Owned::f64(&shape, &values);
                for op in ["Softmax", "LogSoftmax"] {
                    let mut node = Node::new(NodeId(0), op, vec![], vec![]);
                    node.attributes.insert("axis".into(), Attribute::Int(1));
                    let kernel = registry
                        .lookup(op, "", 12)
                        .unwrap()
                        .create(&node, &[])
                        .unwrap();
                    let mut out = Owned::f64(&shape, &vec![f64::NAN; values.len()]);
                    kernel
                        .execute_prepared(&[input.view()], &mut [out.view_mut()])
                        .unwrap();
                    for (src, dst) in values.chunks_exact(2).zip(out.to_f64().chunks_exact(2)) {
                        check_pair(op == "LogSoftmax", src[0] - src[1], [dst[0], dst[1]]);
                    }
                }
            });
    }

    #[test]
    fn native_f64_softmax_snapshots_partially_overlapping_views() {
        let registry = crate::kernels::build_cpu_registry().unwrap();
        let shape = [2, 2];
        let strides = [2, 1];
        let device = DeviceId::cpu();
        for op in ["Softmax", "LogSoftmax"] {
            let mut backing = [1e10, 1e10 + 1.0, 1e10 - 2.0, 1e10, f64::NAN];
            let base = backing.as_mut_ptr();
            let input = TensorView::new(
                DevicePtr(base.cast()),
                DataType::Float64,
                &shape,
                &strides,
                device,
            );
            let output = TensorMut::new(
                DevicePtrMut(base.wrapping_add(1).cast()),
                DataType::Float64,
                &shape,
                &strides,
                device,
            );
            let node = Node::new(NodeId(0), op, vec![], vec![]);
            let kernel = registry
                .lookup(op, "", 21)
                .unwrap()
                .create(&node, &[])
                .unwrap();
            kernel.execute_prepared(&[input], &mut [output]).unwrap();
            assert_eq!(backing[0], 1e10);
            check_pair(op == "LogSoftmax", -1.0, [backing[1], backing[2]]);
            check_pair(op == "LogSoftmax", -2.0, [backing[3], backing[4]]);
        }
    }

    #[test]
    fn native_f64_softmax_handles_zero_sized_extents() {
        let registry = crate::kernels::build_cpu_registry().unwrap();
        for (opset, op) in [12, 21, 29]
            .into_iter()
            .flat_map(|opset| ["Softmax", "LogSoftmax"].map(|op| (opset, op)))
        {
            for (shape, axis) in [
                (vec![0, 3], 0),
                (vec![0, 3], 1),
                (vec![2, 0], 1),
                (vec![2, 0, 3], 0),
                (vec![2, 0, 3], 2),
            ] {
                let mut node = Node::new(NodeId(0), op, vec![], vec![]);
                node.attributes.insert("axis".into(), Attribute::Int(axis));
                let kernel = registry
                    .lookup(op, "", opset)
                    .unwrap()
                    .create(&node, std::slice::from_ref(&shape))
                    .unwrap();
                let input = Owned::f64(&shape, &[]);
                let mut out = Owned::f64(&shape, &[]);
                kernel
                    .execute_prepared(&[input.view()], &mut [out.view_mut()])
                    .unwrap_or_else(|e| panic!("{op}-{opset} {shape:?} axis {axis}: {e}"));
                assert!(out.to_f64().is_empty());
            }
        }
    }
}

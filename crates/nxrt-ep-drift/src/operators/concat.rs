//! Bit-preserving concatenation on Drift graphs and shared subword storage.

use std::sync::{Arc, Mutex};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{DataType, Node, Shape};

use super::{Backend, DeviceGraph, bhwc, diagnostic, region::builder::Builder};

fn axis(raw: i64, rank: usize) -> Option<usize> {
    if !(1..=4).contains(&rank) {
        return None;
    }
    nxrt_ir::squeeze::normalize_axes(&[raw], rank)
        .ok()?
        .first()
        .copied()
}

pub(super) fn output_shape(raw_axis: i64, shapes: &[Vec<usize>]) -> Option<(usize, Vec<usize>)> {
    let first = shapes.first()?;
    let axis = nxrt_ir::squeeze::normalize_axes(&[raw_axis], first.len()).ok()?[0];
    let mut output = first.clone();
    output[axis] = 0;
    for shape in shapes {
        if shape.len() != first.len()
            || shape
                .iter()
                .zip(first)
                .enumerate()
                .any(|(dim, (a, b))| dim != axis && a != b)
        {
            return None;
        }
        output[axis] = output[axis].checked_add(shape[axis])?;
    }
    Some((axis, output))
}

pub(super) fn supports(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    let (Some(first), Some(dtype), Some(raw_axis)) = (
        shapes.first(),
        dtypes.first(),
        node.attr("axis").and_then(|value| value.as_int()),
    ) else {
        return false;
    };
    let Some(axis) = axis(raw_axis, first.len()) else {
        return false;
    };
    shapes.len() == dtypes.len()
        && (matches!(
            dtype,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Bool
        ) || (cfg!(target_endian = "little") && *dtype == DataType::Int64))
        && dtypes.iter().all(|kind| kind == dtype)
        && shapes.iter().enumerate().all(|(index, shape)| {
            shape.len() == first.len()
                && shapes[index + 1..].iter().all(|other| {
                    shape.iter().zip(other).enumerate().all(|(dim, (a, b))| {
                        dim == axis || a.as_static().zip(b.as_static()).is_none_or(|(a, b)| a == b)
                    })
                })
        })
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let axis = node
        .attr("axis")
        .and_then(|value| value.as_int())
        .ok_or_else(|| EpError::KernelFailed("ML Drift Concat requires an integer axis".into()))?;
    Ok(Box::new(Concat {
        axis,
        backend,
        graph: Mutex::new(None),
    }))
}

struct Concat {
    axis: i64,
    backend: Arc<Backend>,
    graph: Mutex<Option<Compiled>>,
}

struct Compiled {
    inputs: Vec<Vec<usize>>,
    dtype: DataType,
    graph: DeviceGraph,
}

// Mask and half rows can end mid-word. Small standalone joins also use shared
// storage to avoid a graph submission and repacking.
fn use_shared_storage(dtype: DataType, bytes: Option<usize>) -> bool {
    matches!(
        dtype,
        DataType::Float16 | DataType::BFloat16 | DataType::Bool
    ) || (matches!(dtype, DataType::Float32 | DataType::Int64)
        && bytes.is_some_and(|size| size <= super::MAX_HOST_LAYOUT_BYTES))
}

impl Kernel for Concat {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[nxrt_ep_api::TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let shapes = inputs
            .iter()
            .map(|input| input.shape.to_vec())
            .collect::<Vec<_>>();
        let (_, shape) = output_shape(self.axis, &shapes).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift Concat axis {} is incompatible with {shapes:?}",
                self.axis
            ))
        })?;
        Ok(Some(vec![shape]))
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let [output] = outputs else {
            return Err(EpError::KernelFailed(
                "ML Drift Concat requires one output".into(),
            ));
        };
        let dtype = output.dtype;
        if use_shared_storage(dtype, output.checked_byte_size()) {
            // SAFETY: Kernel execution provides live initialized inputs and
            // writable output. The helper handles host access and aliasing.
            return unsafe {
                nxrt_ep_api::tensor::host_concat::copy_concat(self.axis, inputs, outputs)
            };
        }
        let valid = |input: &TensorView<'_>| {
            input.dtype == dtype
                && input.is_contiguous()
                && !input.is_absent()
                && input.device.device_type.is_host_accessible()
        };
        if !matches!(dtype, DataType::Float32 | DataType::Int64)
            || !inputs.iter().all(valid)
            || !output.is_contiguous()
            || output.is_absent()
            || !output.device.device_type.is_host_accessible()
        {
            return Err(EpError::KernelFailed(
                "ML Drift Concat needs dense matching host buffers".into(),
            ));
        }
        let shapes = inputs
            .iter()
            .map(|input| input.shape.to_vec())
            .collect::<Vec<_>>();
        let (axis, expected) = output_shape(self.axis, &shapes).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift Concat axis {} is incompatible with {shapes:?}",
                self.axis
            ))
        })?;
        if output.shape != expected {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Concat expected {expected:?}, got {:?}",
                output.shape
            )));
        }
        if expected.contains(&0) {
            return Ok(());
        }
        let input_views = inputs.iter().filter(|input| input.shape[axis] != 0);
        let mut sources = Vec::new();
        for input in input_views {
            input.validate()?;
            let pointer = input.data_ptr::<u32>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(EpError::KernelFailed(
                    "ML Drift Concat requires aligned input words".into(),
                ));
            }
            sources.push(pointer.cast());
        }
        output.validate()?;
        let destination = output.data_ptr_mut::<u32>();
        if destination.is_null() || !destination.is_aligned() {
            return Err(EpError::KernelFailed(
                "ML Drift Concat requires aligned output words".into(),
            ));
        }
        let mut graph = self
            .graph
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift Concat graph cache is poisoned".into()))?;
        if graph
            .as_ref()
            .is_none_or(|compiled| compiled.inputs != shapes || compiled.dtype != dtype)
        {
            let word_shape = |shape: &[usize]| {
                let mut physical = shape.to_vec();
                if dtype == DataType::Int64 {
                    let last = physical.last_mut()?;
                    *last = last.checked_mul(2)?;
                }
                bhwc(&physical)
            };
            let bad_shape = || {
                EpError::KernelFailed(format!(
                    "ML Drift Concat cannot bind {dtype:?} geometry {shapes:?} to GPU ports"
                ))
            };
            let mut builder = Builder::new(&self.backend.builder_api)?;
            let ports = shapes
                .iter()
                .filter(|shape| shape[axis] != 0)
                .map(|shape| {
                    let shape = word_shape(shape).ok_or_else(bad_shape)?;
                    if dtype == DataType::Int64 {
                        builder.word_input(shape)
                    } else {
                        builder.float_input(shape)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            let result = builder.concat(
                &ports,
                word_shape(&expected).ok_or_else(bad_shape)?,
                4 - expected.len() + axis,
            )?;
            *graph = Some(Compiled {
                graph: DeviceGraph {
                    handle: builder.finish(&[result])?,
                    backend: Arc::clone(&self.backend),
                },
                inputs: shapes,
                dtype,
            });
        }
        let mut error = [0; 1024];
        let graph = graph
            .as_ref()
            .expect("Concat graph compiled for the validated operands");
        // SAFETY: all buffers match the current graph's ports and stay live through the call.
        let status = unsafe {
            graph
                .graph
                .handle
                .run(&sources, &[destination.cast()], &mut error)
        };
        if status != 0 {
            return Err(diagnostic("execute Concat", &error));
        }
        Ok(())
    }
}

#[test]
fn concat_admits_matching_subword_inputs_with_odd_row_width() {
    use nxrt_ir::{Attribute, NodeId, static_shape};
    let mut node = Node::new(NodeId(0), "Concat", vec![], vec![]);
    node.attributes.insert("axis".into(), Attribute::Int(-2));
    let shapes = [static_shape([1, 2, 0, 3]), static_shape([1, 2, 5, 3])];
    for dt in [DataType::Float16, DataType::BFloat16, DataType::Bool] {
        assert!(supports(&node, &shapes, &[dt, dt]));
        assert!(!supports(&node, &shapes, &[dt, DataType::Float32]));
    }
}

#[test]
fn standalone_concat_uses_the_shared_layout_budget() {
    let limit = super::MAX_HOST_LAYOUT_BYTES;
    for dt in [DataType::Float32, DataType::Int64] {
        assert!(use_shared_storage(dt, Some(limit)));
        assert!(!use_shared_storage(dt, Some(limit + 8)));
        assert!(!use_shared_storage(dt, None));
    }
    for dt in [DataType::BFloat16, DataType::Float16, DataType::Bool] {
        assert!(use_shared_storage(dt, Some(limit + 2)));
    }
    assert!(!use_shared_storage(DataType::Int32, Some(4)));
}

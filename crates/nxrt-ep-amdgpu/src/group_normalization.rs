//! Device-resident GroupNormalization using the shared CUDA/HIP arithmetic.

use std::{ffi::c_void, sync::Arc};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::group_normalization::declared_stash_type;
use nxrt_ir::{DataType, DeviceId, Node, Shape, TensorLayout};

use crate::hip::{HipKernel, overlaps, ptr_arg};

const THREADS: u32 = 256;

pub(crate) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "GroupNormalization"
}

fn invalid(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU GroupNormalization: {reason}"))
}

pub(crate) struct Spec {
    groups: usize,
    per_channel: bool,
    stash_type: Option<DataType>,
    epsilon: f32,
}

struct Geometry {
    blocks: u32,
    group_size: u64,
    spatial: u64,
    channels_per_group: u64,
}

impl Spec {
    pub(crate) fn parse(node: &Node, opset: u64) -> Result<Self> {
        let per_channel = opset >= 21;
        if !matches(node)
            || !(18..=crate::ONNX_OPSET).contains(&opset)
            || !node.overload.is_empty()
            || !matches!(node.inputs(), [Some(_), Some(_), Some(_)])
            || !matches!(node.outputs(), [Some(_)])
            || node.attributes.keys().any(|key| {
                !matches!(key.as_str(), "num_groups" | "epsilon")
                    && !(per_channel && key == "stash_type")
            })
        {
            return Err(invalid(
                "use the standard schema with X, scale and bias, and one output; declare stash_type only from opset 21",
            ));
        }
        let groups = node
            .attr("num_groups")
            .and_then(|value| value.as_int())
            .and_then(|groups| usize::try_from(groups).ok())
            .filter(|&groups| groups != 0)
            .ok_or_else(|| invalid("set num_groups to a positive integer"))?;
        let stash_type = match declared_stash_type(node, opset).map_err(invalid)? {
            None => None,
            Some(1) => Some(DataType::Float32),
            Some(10) => Some(DataType::Float16),
            Some(11) => Some(DataType::Float64),
            Some(16) => Some(DataType::BFloat16),
            Some(stash) => {
                return Err(invalid(format!(
                    "stash_type={stash} is invalid; use FLOAT (1), FLOAT16 (10), DOUBLE (11), or BFLOAT16 (16)"
                )));
            }
        };
        let epsilon = match node.attr("epsilon") {
            None => 1e-5,
            Some(value) => value
                .as_float()
                .ok_or_else(|| invalid("set epsilon as a FLOAT attribute"))?,
        };
        Ok(Self {
            groups,
            per_channel,
            stash_type,
            epsilon,
        })
    }

    fn affine(&self, channels: Option<usize>) -> Option<usize> {
        if self.per_channel {
            channels
        } else {
            Some(self.groups)
        }
    }

    fn validate_dtype(dtypes: &[DataType]) -> Result<DataType> {
        match dtypes {
            [
                x
                @ (DataType::Float32 | DataType::Float16 | DataType::Float64 | DataType::BFloat16),
                scale,
                bias,
            ] if scale == x && bias == x => Ok(*x),
            _ => Err(invalid(format!(
                "bind X, scale and bias with matching Float32, Float16, Float64 or BFloat16 dtype, got {dtypes:?}"
            ))),
        }
    }

    pub(crate) fn admit(
        &self,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> Result<()> {
        let dtype = Self::validate_dtype(dtypes)?;
        let ([x, scale, bias], [_, _, _]) = (shapes, layouts) else {
            return Err(invalid(
                "bind shape and layout metadata for X, scale and bias",
            ));
        };
        let [_, channels, spatial @ ..] = x.as_slice() else {
            return Err(invalid("bind X with batch, channel and spatial axes"));
        };
        if spatial.is_empty()
            || channels
                .as_static()
                .is_some_and(|n| n == 0 || !n.is_multiple_of(self.groups))
            || spatial.iter().any(|dim| dim.as_static() == Some(0))
        {
            return Err(invalid(format!(
                "X must have nonempty channel and spatial dimensions with channels divisible by {}",
                self.groups
            )));
        }
        let affine = self.affine(channels.as_static());
        if [scale, bias].into_iter().any(|shape| {
            !matches!(shape.as_slice(), [width]
                if !matches!((width.as_static(), affine), (Some(a), Some(b)) if a != b))
        }) {
            return Err(invalid(format!(
                "scale and bias must be rank-one affine vectors with expected extent {affine:?}"
            )));
        }
        if shapes.iter().zip(layouts).any(|(shape, layout)| {
            layout.strides.is_some()
                && !nxrt_ir::as_static_shape(shape)
                    .is_some_and(|shape| layout.is_contiguous(&shape))
        }) {
            return Err(invalid(
                "materialize noncontiguous X, scale and bias before binding",
            ));
        }
        if let (Some(x), Some(scale), Some(bias)) = (
            nxrt_ir::as_static_shape(x),
            nxrt_ir::as_static_shape(scale),
            nxrt_ir::as_static_shape(bias),
        ) {
            self.geometry(dtype, &x, &scale, &bias)?;
        }
        Ok(())
    }

    fn geometry(
        &self,
        dtype: DataType,
        x: &[usize],
        scale: &[usize],
        bias: &[usize],
    ) -> Result<Geometry> {
        let [batch, channels, spatial @ ..] = x else {
            return Err(invalid("bind X with batch, channel and spatial axes"));
        };
        if *channels == 0 || spatial.is_empty() || !channels.is_multiple_of(self.groups) {
            return Err(invalid(format!(
                "X shape {x:?} must have nonempty spatial axes and channels divisible by {}",
                self.groups
            )));
        }
        let affine = self.affine(Some(*channels)).unwrap_or(self.groups);
        if scale != [affine] || bias != [affine] {
            return Err(invalid(format!(
                "scale and bias must have shape [{affine}], got {scale:?} and {bias:?}"
            )));
        }
        let channels_per_group = channels / self.groups;
        let sizes = || {
            let spatial = nxrt_ir::checked_numel(spatial).filter(|&size| size != 0)?;
            let group_size = channels_per_group.checked_mul(spatial)?;
            let elements = batch.checked_mul(*channels)?.checked_mul(spatial)?;
            if elements.checked_mul(dtype.byte_size())? > isize::MAX as usize {
                return None;
            }
            let blocks = u32::try_from(batch.checked_mul(self.groups)?).ok()?;
            blocks.checked_mul(THREADS)?;
            Some(Geometry {
                blocks,
                group_size: group_size as u64,
                spatial: spatial as u64,
                channels_per_group: channels_per_group as u64,
            })
        };
        sizes().ok_or_else(|| invalid(format!("X shape {x:?} exceeds HIP grid or buffer limits, or has an empty spatial axis; reduce the batch or spatial extents")))
    }
}

pub(crate) struct GroupNorm {
    pub(crate) spec: Spec,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
}

impl Kernel for GroupNorm {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([x, scale, bias], [y]) = (inputs, outputs) else {
            return Err(invalid("bind X, scale, bias and Y"));
        };
        let dtype = Spec::validate_dtype(&[x.dtype, scale.dtype, bias.dtype])?;
        let geometry = self
            .spec
            .geometry(dtype, x.shape, scale.shape, bias.shape)?;
        for input in inputs {
            input.validate()?;
        }
        y.validate()?;
        if inputs
            .iter()
            .any(|v| v.device != self.device || !v.is_contiguous() || v.is_absent())
            || y.dtype != dtype
            || y.shape != x.shape
            || y.device != self.device
            || !y.is_contiguous()
            || y.is_absent()
        {
            return Err(invalid(format!(
                "bind contiguous {dtype:?} X, scale, bias and Y on {:?}, with Y matching X shape {:?}",
                self.device, x.shape
            )));
        }
        if geometry.blocks == 0 {
            return Ok(());
        }
        let mut src = x.data_ptr::<c_void>();
        let mut weights = scale.data_ptr::<c_void>();
        let mut offsets = bias.data_ptr::<c_void>();
        let mut dst = y.data_ptr_mut::<c_void>();
        if [
            (src, x.byte_size()),
            (weights, scale.byte_size()),
            (offsets, bias.byte_size()),
        ]
        .into_iter()
        .any(|(ptr, len)| overlaps(ptr.addr(), len, dst.addr(), y.byte_size()))
        {
            return Err(invalid("bind Y in storage disjoint from X, scale and bias"));
        }
        let Geometry {
            blocks,
            mut group_size,
            mut spatial,
            mut channels_per_group,
        } = geometry;
        let mut groups = self.spec.groups as u64;
        let mut per_channel = i32::from(self.spec.per_channel);
        let mut epsilon = self.spec.epsilon;
        let mut storage = dtype.to_onnx();
        let mut stash = self.spec.stash_type.unwrap_or(dtype).to_onnx();
        let mut args = [
            ptr_arg(&mut src),
            ptr_arg(&mut weights),
            ptr_arg(&mut offsets),
            ptr_arg(&mut dst),
            ptr_arg(&mut group_size),
            ptr_arg(&mut spatial),
            ptr_arg(&mut channels_per_group),
            ptr_arg(&mut groups),
            ptr_arg(&mut per_channel),
            ptr_arg(&mut epsilon),
            ptr_arg(&mut storage),
            ptr_arg(&mut stash),
        ];
        // SAFETY: checked geometry bounds the launch; validated buffers match the ABI,
        // are disjoint from Y and stay live through the synchronous dispatch.
        unsafe { self.kernel.launch(blocks, THREADS, &mut args) }
    }
}

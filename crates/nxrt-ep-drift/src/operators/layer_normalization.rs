//! Layer, instance, group and RMS normalization on the GPU.

use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{Attribute, DataType, Graph, Node, Shape, checked_numel, gemm::bias_broadcasts};

use super::{
    Backend, DeviceGraph, diagnostic,
    lowering_binary::ElementwiseOperation as Binary,
    region::builder::{Api, Builder, ReductionPrimitive, UnaryPrimitive, Value, WordFormat},
    word_buffer::{WordInput, with_word_output},
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Swish {
    alpha: u32,
    add: Option<Residual>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Residual {
    Dense,
    Channel,
}

impl Residual {
    fn matches<T: PartialEq>(self, x: &[T], rhs: &[T], one: T) -> bool {
        x.len() >= 2
            && rhs.len() == x.len()
            && match self {
                Self::Dense => x == rhs,
                Self::Channel => x[..2] == rhs[..2] && rhs[2..].iter().all(|v| *v == one),
            }
    }
    fn elements(self, g: &Descriptor) -> i32 {
        match self {
            Self::Dense => g.rows * g.columns,
            Self::Channel => g.input[1] * g.input[2],
        }
    }

    fn private(
        g: &Graph,
        norm: &Node,
        exposed: &std::collections::HashSet<nxrt_ir::ValueId>,
    ) -> Option<(nxrt_ir::NodeId, [nxrt_ir::ValueId; 2], Self)> {
        let x = norm.inputs()[0]?;
        if exposed.contains(&x) || g.uses(x).len() != 1 {
            return None;
        }
        let add = g.node(g.value(x).producer()?);
        let [left, right] = crate::elementwise::narrow_add_data_first(add, g)?;
        let rhs = right.tensor_shape()?;
        let mode = [Self::Dense, Self::Channel]
            .into_iter()
            .find(|mode| mode.matches(left.shape(), rhs, nxrt_ir::Dim::Static(1)))?;
        Some((add.id(), [left.id(), right.id()], mode))
    }
}

#[derive(PartialEq, Eq)]
struct Descriptor {
    input: [i32; 4],
    scale: [i32; 4],
    bias: [i32; 4],
    rows: i32,
    columns: i32,
    storage: i32,
    flags: i32,
    epsilon_bits: u32,
    stash: i32,
    scale_storage: i32,
    stat_storage: i32,
    swish: Option<Swish>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift LayerNormalization: {reason}"))
}

pub(super) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "LayerNormalization"
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

#[derive(Clone)]
enum Kind {
    Layer,
    Rms {
        simplified: bool,
        stash: i32,
    },
    Instance,
    Group {
        groups: usize,
        per_channel: bool,
        stash: Option<i32>,
    },
}

struct RmsAttributes {
    simplified: bool,
    stash: i32,
    axis: i64,
    epsilon: f32,
}

#[derive(Clone)]
pub(super) struct Spec {
    swish: Option<Swish>,
    kind: Kind,
    axis: usize,
    epsilon: f32,
    bias: bool,
    outputs: Vec<bool>,
}

pub(crate) const GROUP_SWISH: &str = "GroupNormSwish";

pub(super) struct FuseSwish {
    pub tensor_ops: bool,
}

impl nxrt_ir::graph_rewrite::OptimizationPass for FuseSwish {
    fn name(&self) -> &str {
        "DriftGroupNormSwish"
    }
    fn run(
        &self,
        g: &mut Graph,
        _: &nxrt_ir::graph_rewrite::PassContext,
    ) -> nxrt_ir::graph_rewrite::Result<()> {
        // A captured sum must remain an input to the shorter fusion. A
        // captured normalization result prevents either form. Other captures
        // do not expose these edges. Selection checks the final contraction.
        let exposed = nxrt_optimizer::selection::exposed_values(g);
        let groups: Vec<_> = g
            .nodes()
            .values()
            .filter_map(|gate| {
                let version = g.effective_opset(gate)?;
                let alpha = crate::elementwise::swish_alpha(gate, version)?;
                let mid = gate.inputs()[0]?;
                let norm = g.node(g.value(mid).producer()?);
                if norm.op_type != "GroupNormalization"
                    || exposed.contains(&mid)
                    || g.uses(mid).len() != 1
                    || [gate, norm]
                        .iter()
                        .any(|n| n.has_runtime_artifact() || !n.overload.is_empty())
                    || !(g.value(mid).dtype() == DataType::Float16
                        || self.tensor_ops && g.value(mid).dtype() == DataType::BFloat16)
                {
                    return None;
                }
                crate::elementary_contrib::Spec::claim(gate, g, version)?;
                let version = g.effective_opset(norm)?;
                let spec = Spec::claim_channel(norm, g, version)?;
                let mut ids = vec![norm.id(), gate.id()];
                let mut inputs = norm.inputs().to_vec();
                let add = if matches!(
                    spec.kind,
                    Kind::Group {
                        per_channel: true,
                        ..
                    }
                ) && let Some((add, operands, mode)) =
                    Residual::private(g, norm, &exposed)
                {
                    ids.insert(0, add);
                    inputs.splice(0..1, operands.map(Some));
                    Some(mode)
                } else {
                    None
                };
                let mut fused = Node::new(gate.id(), GROUP_SWISH, inputs, vec![gate.outputs()[0]?]);
                fused.set_domain(crate::drift::DRIFT_DOMAIN);
                fused.version = Some(1);
                // Preserve the affine convention of the original GroupNormalization.
                fused.attributes.clone_from(&norm.attributes);
                fused.attributes.insert(
                    "norm_opset".into(),
                    Attribute::Int(version.try_into().ok()?),
                );
                fused
                    .attributes
                    .insert("alpha".into(), Attribute::Float(alpha));
                fused.attributes.insert(
                    "residual".into(),
                    Attribute::Int(match add {
                        None => 0,
                        Some(Residual::Dense) => 1,
                        Some(Residual::Channel) => 2,
                    }),
                );
                Spec::claim_channel(&fused, g, 1)?;
                Some((ids, fused))
            })
            .collect();
        if !groups.is_empty() {
            crate::drift::rewrite::install(g, groups)?;
        }
        Ok(())
    }
}

impl Spec {
    fn statistics_shape(&self, shape: &[usize]) -> Result<Vec<usize>> {
        let mut stats = shape.to_vec();
        stats
            .get_mut(self.axis..)
            .ok_or_else(|| self.failure("runtime rank cannot resolve axis"))?
            .fill(1);
        Ok(stats)
    }

    fn output_shapes(&self, shape: &[usize]) -> Result<Vec<Vec<usize>>> {
        self.outputs
            .iter()
            .enumerate()
            .map(|(slot, &live)| {
                if !live {
                    Ok(Vec::new())
                } else if slot == 0 {
                    Ok(shape.to_vec())
                } else {
                    self.statistics_shape(shape)
                }
            })
            .collect()
    }

    pub(crate) fn epsilon_value(&self) -> f32 {
        self.epsilon
    }

    pub(crate) fn last_axis_layer_epsilon(node: &Node, opset: u64, rank: usize) -> Option<f32> {
        let spec = Self::new(node, opset, rank).ok()?;
        (spec.axis + 1 == rank).then_some(spec.epsilon)
    }

    fn new(node: &Node, opset: u64, rank: usize) -> Result<Self> {
        if !(1..=4).contains(&rank) {
            return Err(failure("bind X with rank 1 through 4"));
        }
        let (axis, epsilon) = Self::layer_parameters(node, opset, rank)?;
        Ok(Self {
            kind: Kind::Layer,
            axis,
            epsilon,
            bias: node.inputs().get(2).is_some_and(Option::is_some),
            swish: None,
            outputs: node.outputs().iter().map(Option::is_some).collect(),
        })
    }

    /// Graph lowering can compact singleton dimensions before emission.
    /// Keep logical-axis validation independent of the physical rank limit.
    pub(crate) fn layer_parameters(node: &Node, opset: u64, rank: usize) -> Result<(usize, f32)> {
        if opset < 17
            || !matches!(node.inputs(), [Some(_), Some(_)] | [Some(_), Some(_), _])
            || !matches!(node.outputs(), [Some(_)] | [Some(_), _] | [Some(_), _, _])
            || node
                .attributes
                .keys()
                .any(|key| !matches!(key.as_str(), "axis" | "epsilon" | "stash_type"))
        {
            return Err(failure(
                "use opset 17 or later with X, Scale, optional B, Y and optional statistics",
            ));
        }
        if let Some(stash) = node.attr("stash_type")
            && stash.as_int() != Some(1)
        {
            return Err(failure("stash_type must be FLOAT (1) on Drift"));
        }
        let axis = match node.attr("axis") {
            None => -1,
            Some(axis) => axis.as_int().ok_or_else(|| failure("axis must be INT"))?,
        };
        let axis = nxrt_ir::squeeze::normalize_axes(&[axis], rank)
            .map_err(|_| failure(format_args!("axis {axis} is invalid for rank {rank}")))?[0];
        let epsilon = Self::epsilon(node)
            .ok_or_else(|| failure("epsilon must be a finite nonnegative FLOAT"))?;
        Ok((axis, epsilon))
    }

    fn epsilon(node: &Node) -> Option<f32> {
        match node.attr("epsilon") {
            None => Some(1e-5),
            Some(value) => value.as_float().filter(|v| v.is_finite() && *v >= 0.0),
        }
    }

    fn rms_attributes(node: &Node, opset: u64) -> Option<RmsAttributes> {
        let simplified = match node.op_type.as_str() {
            "RMSNormalization" if node.is_default_domain() && opset >= 23 => false,
            "SimplifiedLayerNormalization"
                if opset >= 1 && (node.is_default_domain() || node.domain() == "com.microsoft") =>
            {
                true
            }
            _ => return None,
        };
        if node
            .attributes
            .keys()
            .any(|key| !matches!(key.as_str(), "axis" | "epsilon" | "stash_type"))
        {
            return None;
        }
        let stash = match node.attr("stash_type").map(Attribute::as_int) {
            None | Some(Some(1)) => 0,
            Some(Some(10)) if !simplified => 1,
            Some(Some(16)) if !simplified => 2,
            _ => return None,
        };
        let ([Some(_), Some(_)], [Some(_), stats @ ..]) = (node.inputs(), node.outputs()) else {
            return None;
        };
        if stats.len() > usize::from(simplified) {
            return None;
        }
        let axis = match node.attr("axis") {
            Some(axis) => axis.as_int()?,
            None => -1,
        };
        Some(RmsAttributes {
            simplified,
            stash,
            axis,
            epsilon: Self::epsilon(node)?,
        })
    }

    pub(super) fn rms(node: &Node, opset: u64, rank: usize) -> Option<Self> {
        let RmsAttributes {
            simplified,
            stash,
            axis,
            epsilon,
        } = Self::rms_attributes(node, opset)?;
        if rank == 0 || (simplified && rank > 4) {
            return None;
        }
        let axis = nxrt_ir::try_resolve_axis(axis, rank)?;
        Some(Self {
            kind: Kind::Rms { simplified, stash },
            axis,
            epsilon,
            bias: false,
            swish: None,
            outputs: node.outputs().iter().map(Option::is_some).collect(),
        })
    }

    /// Fixed last-axis FP32 calls carry their validated epsilon directly.
    pub(crate) fn last_axis_fp32_rms(rank: usize, epsilon: f32) -> Option<Self> {
        if !epsilon.is_finite() || epsilon < 0. {
            return None;
        }
        Some(Self {
            kind: Kind::Rms {
                simplified: false,
                stash: 0,
            },
            axis: rank.checked_sub(1)?,
            epsilon,
            bias: false,
            swish: None,
            outputs: vec![true],
        })
    }

    pub(crate) fn emit_graph_rms(
        &self,
        builder: &mut crate::drift::builder::Builder,
        x: &crate::drift::builder::Value,
        scale: &crate::drift::builder::Value,
        wire_axes: &[usize],
        subgroup: bool,
    ) -> Result<crate::drift::builder::Value> {
        self.emit_graph_gated_rms(builder, x, scale, None, wire_axes, subgroup)
    }

    pub(crate) fn emit_graph_gated_rms(
        &self,
        builder: &mut crate::drift::builder::Builder,
        x: &crate::drift::builder::Value,
        scale: &crate::drift::builder::Value,
        gate: Option<(&crate::drift::builder::Value, Option<&str>)>,
        wire_axes: &[usize],
        subgroup: bool,
    ) -> Result<crate::drift::builder::Value> {
        use crate::drift::builder::{Binary, Scalar, Tensor};
        if !matches!(
            self.kind,
            Kind::Rms {
                simplified: false,
                stash: 0
            }
        ) {
            return Err(self.failure("whole-graph RMS requires the FP32 stash type"));
        }
        let axes = wire_axes.iter().enumerate().fold(0, |mask, (slot, &axis)| {
            mask | (u32::from(axis >= self.axis) << (4 - wire_axes.len() + slot))
        });
        let [batch, height, width, channels] = x.shape();
        // Keep very wide rows on the native tiled reduction. Within this
        // range one subgroup can normalize a row without global scratch.
        const MAX_SUBGROUP_CHANNELS: i32 = 2048;
        if subgroup
            && channels <= MAX_SUBGROUP_CHANNELS
            && axes == 8
            && channels % 4 == 0
            && scale.shape() == [1, 1, 1, channels]
            && builder.supports_x_workgroup(32)?
            && let Some(planes) = batch.checked_mul(height)
        {
            // Drift expands the standalone word "batch" in tensor selectors
            // to the tensor extent. Keep the coordinate distinct from that field.
            let epilogue = if let Some((_, read)) = gate {
                let read = read.unwrap_or("float4 gate = args.gate.Read(x, y, slice, row_batch);");
                // These were separate FP32 outputs before fusion. Retain each
                // original rounding point under Metal's fast-math compilation.
                format!(
                    r#"
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      float4 normalized = (value / ucl::Init<float4>(rms)) * scale;
      {read}
      float4 sigmoid = 1.0f / (1.0f + exp(-gate));
      result = normalized * sigmoid;
    }}
"#
                )
            } else {
                "float4 result = (value / ucl::Init<float4>(rms)) * scale;".to_owned()
            };
            // Avoid materializing a pending flat->grouped reshape on `x`
            // (e.g. QSA K `[1,1,1,512]` -> `[1,1,2,256]`): read flat storage
            // directly when `batch == 1 && height == 1`.
            let stored_x = x.storage_view()?;
            let flat_x = batch == 1
                && height == 1
                && width > 1
                && width
                    .checked_mul(channels)
                    .is_some_and(|total| stored_x.shape() == [1, 1, 1, total]);
            let x_port = if flat_x { &stored_x } else { x };
            let read_x = if flat_x {
                format!("args.input.Read(0, 0, x * {} + slice)", channels / 4)
            } else {
                "args.input.Read(x, y, slice, row_batch)".to_owned()
            };
            let source = format!(
                r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  int x = ucl::GetGlobalId<1>();
  int plane = ucl::GetGlobalId<2>();
  int y = plane % {height};
  int row_batch = plane / {height};
  float4 sum = ucl::Init<float4>(0.0f);
  for (int slice = lane; slice < {channels} / 4; slice += 32) {{
    float4 value = {read_x};
    sum += value * value;
  }}
  float total = ucl::SubGroupReduceAdd(sum.x + sum.y + sum.z + sum.w);
  float rms = sqrt(total / float({channels}) + ucl::Reinterpret<uint, float>({epsilon}u));
  for (int slice = lane; slice < {channels} / 4; slice += 32) {{
    float4 value = {read_x};
    float4 scale = args.scale.Read(0, 0, slice);
    {epilogue}
    args.output.Write(result, x, y, slice, row_batch);
  }}
}}
"#,
                epsilon = self.epsilon.to_bits()
            );
            let mut inputs = vec![(c"input", x_port), (c"scale", scale)];
            if let Some((gate, read)) = gate {
                if read.is_none() && gate.shape() != x.shape() {
                    return Err(
                        self.failure("gated RMS expects the same gate and activation extents")
                    );
                }
                inputs.push((c"gate", gate));
            }
            // SAFETY: each subgroup owns exactly one row, with disjoint
            // channel slices and matched scale and activation extents.
            return Ok(unsafe {
                builder.shader(
                    &source,
                    &inputs,
                    &[(c"output", Tensor::new(x.shape(), Scalar::F32)?)],
                    Some([32, width as u32, planes as u32]),
                    Some([32, 1, 1]),
                )
            }?[0]
                .clone());
        }
        if gate.is_some() {
            return Err(self.failure("gated RMS requires subgroup normalization"));
        }
        let deviation = self.rms_deviation(builder, x, axes)?;
        let normalized = builder.binary(Binary::Div, x, &deviation)?;
        builder.binary(Binary::Mul, &normalized, scale)
    }

    fn rms_deviation(
        &self,
        builder: &mut crate::drift::builder::Builder,
        x: &crate::drift::builder::Value,
        axes: u32,
    ) -> Result<crate::drift::builder::Value> {
        use crate::drift::builder::{Binary, Reduction, Scalar, Tensor, Unary};
        let square = builder.binary(Binary::Mul, x, x)?;
        let mean = if axes == 0 {
            square
        } else {
            builder.reduce(Reduction::Mean, &square, axes)?
        };
        let epsilon = builder.constant(
            Tensor::new([1; 4], Scalar::F32)?,
            &self.epsilon.to_le_bytes(),
        )?;
        let stable = builder.binary(Binary::Add, &mean, &epsilon)?;
        builder.unary(Unary::Sqrt, &stable)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_flat_grouped_rms(
        &self,
        builder: &mut crate::drift::builder::Builder,
        x: &crate::drift::builder::Value,
        scale: &crate::drift::builder::Value,
        tokens: i32,
        streams: i32,
        width: i32,
        subgroup: bool,
    ) -> Result<crate::drift::builder::Value> {
        use crate::drift::builder::{Scalar, Tensor};
        let slices = width / 4;
        if subgroup && width % 4 == 0 && builder.supports_x_workgroup(128)? {
            // Consume underlying storage directly when `x` or `scale` carries a
            // pending `[1, tokens, streams, width] <-> [1, 1, tokens, streams * width]`
            // reshape, avoiding 80 GPU reshape dispatches across 40 layers.
            let stored_x = x.storage_view()?;
            let grouped_x = stored_x.shape() == [1, tokens, streams, width];
            let x_port = if grouped_x { &stored_x } else { x };
            let read_x = |idx: &str| {
                if grouped_x {
                    format!("args.input.Read(stream, row, {idx})")
                } else {
                    format!("args.input.Read(row, 0, base + {idx})")
                }
            };
            let stored_scale = scale.storage_view()?;
            let flat_scale = streams
                .checked_mul(width)
                .is_some_and(|total| stored_scale.shape() == [1, 1, 1, total]);
            let scale_port = if flat_scale { &stored_scale } else { scale };
            let read_scale = |idx: &str| {
                if flat_scale {
                    format!("args.scale.Read(0, 0, base + {idx})")
                } else {
                    format!("args.scale.Read(stream, 0, {idx})")
                }
            };
            // 128 threads (4 simdgroups) per (token, stream): for width <= 2048
            // (<=512 float4 slices), keep all <=4 input vectors in registers so
            // input is loaded once from global memory instead of twice.
            let reg_cached = slices <= 512;
            let rx0 = read_x("local");
            let rx1 = read_x("local + 128");
            let rx2 = read_x("local + 256");
            let rx3 = read_x("local + 384");
            let rs0 = read_scale("local");
            let rs1 = read_scale("local + 128");
            let rs2 = read_scale("local + 256");
            let rs3 = read_scale("local + 384");
            let rx_s = read_x("s");
            let rs_s = read_scale("s");
            let body = if reg_cached {
                format!(
                    r#"
  float4 v0 = float4(0.0f), v1 = float4(0.0f), v2 = float4(0.0f), v3 = float4(0.0f);
  float4 sum = float4(0.0f);
  if (local < {slices}) {{ v0 = {rx0}; sum += v0 * v0; }}
  if (local + 128 < {slices}) {{ v1 = {rx1}; sum += v1 * v1; }}
  if (local + 256 < {slices}) {{ v2 = {rx2}; sum += v2 * v2; }}
  if (local + 384 < {slices}) {{ v3 = {rx3}; sum += v3 * v3; }}
  float sg_sum = ucl::SubGroupReduceAdd(sum.x + sum.y + sum.z + sum.w);
  if (lane == 0) partials[sg] = sg_sum;
  ucl::SyncThreads<WorkGroup, Local>();
  float total = partials[0] + partials[1] + partials[2] + partials[3];
  float rms = sqrt(total / float({width}) + ucl::Reinterpret<uint, float>({epsilon}u));
  float4 inv = ucl::Init<float4>(rms);
  if (local < {slices}) {{
    float4 sc = {rs0};
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      result = (v0 / inv) * sc;
    }}
    args.output.Write(result, row, 0, base + local);
  }}
  if (local + 128 < {slices}) {{
    float4 sc = {rs1};
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      result = (v1 / inv) * sc;
    }}
    args.output.Write(result, row, 0, base + local + 128);
  }}
  if (local + 256 < {slices}) {{
    float4 sc = {rs2};
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      result = (v2 / inv) * sc;
    }}
    args.output.Write(result, row, 0, base + local + 256);
  }}
  if (local + 384 < {slices}) {{
    float4 sc = {rs3};
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      result = (v3 / inv) * sc;
    }}
    args.output.Write(result, row, 0, base + local + 384);
  }}
"#,
                    epsilon = self.epsilon.to_bits()
                )
            } else {
                format!(
                    r#"
  float4 sum = float4(0.0f);
  for (int s = local; s < {slices}; s += 128) {{
    float4 value = {rx_s};
    sum += value * value;
  }}
  float sg_sum = ucl::SubGroupReduceAdd(sum.x + sum.y + sum.z + sum.w);
  if (lane == 0) partials[sg] = sg_sum;
  ucl::SyncThreads<WorkGroup, Local>();
  float total = partials[0] + partials[1] + partials[2] + partials[3];
  float rms = sqrt(total / float({width}) + ucl::Reinterpret<uint, float>({epsilon}u));
  float4 inv = ucl::Init<float4>(rms);
  for (int s = local; s < {slices}; s += 128) {{
    float4 value = {rx_s};
    float4 sc = {rs_s};
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      result = (value / inv) * sc;
    }}
    args.output.Write(result, row, 0, base + s);
  }}
"#,
                    epsilon = self.epsilon.to_bits()
                )
            };
            let source = format!(
                r#"
MAIN_FUNCTION($0) {{
  threadgroup float partials[4];
  int local = ucl::GetLocalId<0>();
  int lane = local % 32;
  int sg = local / 32;
  int row = ucl::GetGroupId<1>();
  int stream = ucl::GetGroupId<2>();
  int base = stream * {slices};
  {body}
}}
"#
            );
            // SAFETY: each 128-thread workgroup owns one disjoint (token, stream)
            // of `slices` float4 vectors, reading either flat or grouped storage.
            return Ok(unsafe {
                builder.shader(
                    &source,
                    &[(c"input", x_port), (c"scale", scale_port)],
                    &[(c"output", Tensor::new(x.shape(), Scalar::F32)?)],
                    Some([128, tokens as u32, streams as u32]),
                    Some([128, 1, 1]),
                )
            }?[0]
                .clone());
        }
        let grouped = builder.reshape(x, [1, 1, streams, width])?;
        let deviation = self.rms_deviation(builder, &grouped, 1 << 3)?;
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  int slice = ucl::GetGlobalId<0>();
  if (slice >= {streams} * {slices}) return;
  int stream = slice / {slices};
  float4 value = args.input.Read(0, 0, slice);
  float rms = args.deviation.Read(stream, 0, 0).x;
  float4 scale = args.scale.Read(stream, 0, slice % {slices});
  float4 result;
  {{
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    float4 normalized = value / ucl::Init<float4>(rms);
    result = normalized * scale;
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#
        );
        // The matched graph has disjoint, float4-aligned groups and the
        // original reduction supplies each group's deviation.
        Ok(unsafe {
            builder.shader(
                &source,
                &[(c"input", x), (c"deviation", &deviation), (c"scale", scale)],
                &[(c"output", Tensor::new(x.shape(), Scalar::F32)?)],
                Some([(streams * slices) as u32, 1, 1]),
                Some([32, 1, 1]),
            )
        }?[0]
            .clone())
    }

    fn rms_layout_supported<D>(
        &self,
        input: &[D],
        scale: &[D],
        extent: impl Fn(&D) -> Option<usize>,
    ) -> bool {
        input.len() <= 4
            || (self.axis + 1 == input.len()
                && scale.iter().rev().skip(1).all(|dim| extent(dim) == Some(1)))
    }

    pub(crate) fn last_axis_rms_epsilon(node: &Node, opset: u64, rank: usize) -> Option<f32> {
        let spec = Self::rms(node, opset, rank)?;
        (matches!(
            spec.kind,
            Kind::Rms {
                simplified: false,
                stash: 0
            }
        ) && spec.axis + 1 == rank)
            .then_some(spec.epsilon)
    }

    pub(super) fn claim_rms(node: &Node, graph: &Graph, opset: u64) -> Option<Self> {
        let ([Some(x), Some(scale)], [Some(y), stats @ ..]) = (node.inputs(), node.outputs())
        else {
            return None;
        };
        let [x, scale, y] = [x, scale, y].map(|&id| graph.value(id));
        let spec = Self::rms(node, opset, x.shape().len())?;
        let Kind::Rms { simplified, stash } = spec.kind else {
            return None;
        };
        let x_storage = storage(x.dtype())?;
        let scale_storage = storage(scale.dtype())?;
        if x_storage == 0 && scale_storage == 0 && stash == 0 {
            // Use the existing FP32 normalization and fusion lane.
            return None;
        }
        if !spec.rms_layout_supported(x.shape(), scale.shape(), |dim| dim.as_static()) {
            return None;
        }
        let expected_y = if simplified { x.dtype() } else { scale.dtype() };
        if y.dtype() != expected_y
            || !bias_broadcasts(scale.shape(), x.shape(), |dim| dim.as_static())
            || stats
                .iter()
                .flatten()
                .any(|&id| graph.value(id).dtype() != x.dtype())
        {
            return None;
        }
        Some(spec)
    }

    pub(crate) fn packed_group(g: &Graph, n: &Node) -> Option<Self> {
        if !matches!(n.op_type.as_str(), "GroupNormalization" | GROUP_SWISH)
            || !n.overload.is_empty()
            || (n.op_type == "GroupNormalization" && n.has_runtime_artifact())
        {
            return None;
        }
        let spec = Self::claim_channel(n, g, g.effective_opset(n)?)?;
        let Kind::Group {
            groups,
            per_channel: true,
            stash: Some(0),
        } = spec.kind
        else {
            return None;
        };
        let x = g.value(n.inputs()[0]?);
        let shape = x.tensor_shape()?;
        let axis = *shape.get(1)?;
        let channels = match axis.as_static() {
            Some(c) => c,
            None if crate::drift::graph::internal_extent(g, axis) => {
                // Both channel vectors must agree. Specialization validates
                // the actual activation extent before the shader is emitted.
                let scale = n.inputs().iter().rev().nth(1).copied().flatten()?;
                g.value(scale).shape().first()?.as_static()?
            }
            None => return None,
        };
        // Affine vectors pack channel pairs. Activation words span a
        // whole group row, so an even spatial extent also aligns rows.
        if !matches!(x.dtype(), DataType::Float16 | DataType::BFloat16)
            || channels == 0
            || !channels.is_multiple_of(2)
            || !channels.is_multiple_of(groups)
            || (!(channels / groups).is_multiple_of(2)
                && !shape[2..]
                    .iter()
                    .any(|d| d.as_static().is_some_and(|v| v.is_multiple_of(2))))
            || shape.iter().any(|d| d.as_static() == Some(0))
            || n.inputs()
                .iter()
                .rev()
                .take(2)
                .flatten()
                .any(|&v| g.value(v).shape() != [nxrt_ir::Dim::Static(channels)])
        {
            return None;
        }
        Some(spec)
    }

    pub(crate) fn emit_packed_group(
        &self,
        g: &Graph,
        n: &Node,
        builder: &mut crate::drift::builder::Builder,
        inputs: &[crate::drift::builder::Value],
        target: crate::drift::builder::Tensor,
        subgroup: bool,
    ) -> Result<crate::drift::builder::Value> {
        let logical_shape = |g: &Graph, id| {
            nxrt_ir::as_static_shape(g.value(id).shape())
                .ok_or_else(|| failure("group normalization needs resolved shapes"))
        };
        let fail = || {
            failure(
                "expected dense packed group rows, channel parameters and 256-thread SIMD reduction",
            )
        };
        let Kind::Group { groups, .. } = self.kind else {
            return Err(fail());
        };
        let x = n.inputs()[0].ok_or_else(fail)?;
        let shape = logical_shape(g, x)?;
        let y = n.outputs()[0].ok_or_else(fail)?;
        let count = checked_numel(&shape)
            .filter(|&v| v > 0 && v <= (i32::MAX - 256) as usize)
            .ok_or_else(fail)?;
        let [batch, channels, spatial @ ..] = shape.as_slice() else {
            return Err(fail());
        };
        let rows = batch * groups;
        let width = count / rows;
        let add = self.swish.and_then(|v| v.add);
        if logical_shape(g, y)? != shape
            || inputs.len() != n.inputs().len()
            || !subgroup
            || !builder.supports_x_workgroup(256)?
            || builder.max_workgroup_bytes()? < 64
            || !channels.is_multiple_of(2)
            || !channels.is_multiple_of(groups)
            || !width.is_multiple_of(2)
            || target.shape() != [1, 1, 1, (count / 2) as i32]
        {
            return Err(fail());
        }
        let mut ports = Vec::new();
        let mut port = |slot: usize, name, elements: usize| -> Result<()> {
            let v = inputs.get(slot).ok_or_else(fail)?;
            if v.shape() != [1, 1, 1, (elements / 2) as i32] {
                return Err(fail());
            }
            ports.push((name, v));
            Ok(())
        };
        port(0, c"source", count)?;
        if let Some(mode) = add {
            let rhs = logical_shape(g, n.inputs()[1].ok_or_else(fail)?)?;
            if !mode.matches(&shape, &rhs, 1) {
                return Err(fail());
            }
            port(1, c"residual", rhs.iter().product())?;
        }
        port(inputs.len() - 2, c"scale", *channels)?;
        port(inputs.len() - 1, c"bias", *channels)?;
        let ty = if g.value(x).dtype() == DataType::Float16 {
            "half"
        } else {
            "bfloat"
        };
        let source = packed_source(
            ty,
            width as i32,
            self.epsilon,
            true,
            256,
            Some([
                1,
                *batch as i32,
                *channels as i32,
                spatial.iter().product::<usize>() as i32,
            ]),
            self.swish,
        );
        // SAFETY: each workgroup owns one even-width row. Port checks above
        // cover every full activation, optional addend and affine channel.
        let out = unsafe {
            builder.shader(
                &source,
                &ports,
                &[(c"output", target)],
                Some([256, rows as u32, 1]),
                Some([256, 1, 1]),
            )
        }?;
        Ok(out[0].clone())
    }

    pub(super) fn claim_channel(node: &Node, graph: &Graph, opset: u64) -> Option<Self> {
        if node.op_type == GROUP_SWISH {
            if opset != 1 || !crate::drift::rewrite::dense_call(graph, node, GROUP_SWISH) {
                return None;
            }
            let mut norm = node.clone();
            let version = u64::try_from(norm.attributes.remove("norm_opset")?.as_int()?).ok()?;
            let alpha = norm.attributes.remove("alpha")?.as_float()?;
            if !(18..=29).contains(&version) || !alpha.is_finite() {
                return None;
            }
            let add = match norm.attributes.remove("residual")?.as_int()? {
                0 => None,
                1 if version >= 21 => Some(Residual::Dense),
                2 if version >= 21 => Some(Residual::Channel),
                _ => return None,
            };
            let [Some(x), rest @ ..] = node.inputs() else {
                return None;
            };
            let [Some(y)] = node.outputs() else {
                return None;
            };
            let lhs = graph.try_value(*x)?;
            let out = graph.try_value(*y)?;
            if !matches!(lhs.dtype(), DataType::Float16 | DataType::BFloat16)
                || lhs.tensor_shape()? != out.tensor_shape()?
                || rest.len() != 2 + usize::from(add.is_some())
            {
                return None;
            }
            if let Some(mode) = add {
                let rhs = graph.try_value(rest[0]?)?;
                if rhs.dtype() != lhs.dtype()
                    || !mode.matches(
                        lhs.tensor_shape()?,
                        rhs.tensor_shape()?,
                        nxrt_ir::Dim::Static(1),
                    )
                {
                    return None;
                }
            }
            norm.set_domain("");
            norm.op_type = "GroupNormalization".into();
            norm.version = None;
            norm.set_inputs(vec![Some(*x), rest[rest.len() - 2], rest[rest.len() - 1]]);
            let mut spec = Self::channel(&norm, graph, version)?;
            if !channel_storage_supported(&spec.kind, storage(lhs.dtype())?) {
                return None;
            }
            spec.swish = Some(Swish {
                alpha: alpha.to_bits(),
                add,
            });
            return Some(spec);
        }
        let spec = Self::channel(node, graph, opset)?;
        let dtype = graph.value(node.inputs()[0]?).dtype();
        channel_storage_supported(&spec.kind, storage(dtype)?).then_some(spec)
    }

    pub(crate) fn channel(node: &Node, graph: &Graph, opset: u64) -> Option<Self> {
        if !node.is_default_domain() {
            return None;
        }
        let (kind, affine_extent) = match node.op_type.as_str() {
            "InstanceNormalization" if opset >= 6 => {
                if node.attributes.keys().any(|key| key != "epsilon") {
                    return None;
                }
                (Kind::Instance, None)
            }
            "GroupNormalization" if opset >= 18 => {
                let per_channel = opset >= 21;
                if node.attributes.keys().any(|key| {
                    !matches!(key.as_str(), "epsilon" | "num_groups")
                        && !(per_channel && key == "stash_type")
                }) {
                    return None;
                }
                let groups = usize::try_from(node.attr("num_groups")?.as_int()?).ok()?;
                if groups == 0 || groups > i32::MAX as usize {
                    return None;
                }
                let stash = match nxrt_ep_ops::group_normalization::declared_stash_type(node, opset)
                    .ok()?
                {
                    None => None,
                    Some(1) => Some(0),
                    Some(10) => Some(1),
                    Some(16) => Some(2),
                    _ => return None,
                };
                (
                    Kind::Group {
                        groups,
                        per_channel,
                        stash,
                    },
                    (!per_channel).then_some(groups),
                )
            }
            _ => return None,
        };
        let ([Some(x), Some(scale), Some(bias)], [Some(y)]) = (node.inputs(), node.outputs())
        else {
            return None;
        };
        let [x, scale, bias, y] = [x, scale, bias, y].map(|&id| graph.value(id));
        if [scale, bias, y]
            .iter()
            .any(|value| value.dtype() != x.dtype())
        {
            return None;
        }
        let [_, channels, spatial @ ..] = x.shape() else {
            return None;
        };
        let channels = channels.as_static();
        match kind {
            Kind::Instance
                if spatial.is_empty() || (x.dtype() == DataType::BFloat16 && opset < 22) =>
            {
                return None;
            }
            Kind::Group { groups, .. } if channels.is_some_and(|c| !c.is_multiple_of(groups)) => {
                return None;
            }
            _ => {}
        }
        let expected = affine_extent.or(channels);
        let affine_matches = |shape: &[nxrt_ir::Dim]| {
            matches!(shape, [n]
                if !matches!((n.as_static(), expected), (Some(a), Some(b)) if a != b))
        };
        if !affine_matches(scale.shape()) || !affine_matches(bias.shape()) {
            return None;
        }
        Some(Self {
            kind,
            axis: 2,
            epsilon: Self::epsilon(node)?,
            bias: true,
            swish: None,
            outputs: vec![true],
        })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(Normalization {
            spec: self,
            backend,
            compiled: Mutex::new(None),
        })
    }

    fn op(&self) -> &'static str {
        match self.kind {
            Kind::Layer => "LayerNormalization",
            Kind::Rms {
                simplified: false, ..
            } => "RMSNormalization",
            Kind::Rms {
                simplified: true, ..
            } => "SimplifiedLayerNormalization",
            Kind::Instance => "InstanceNormalization",
            Kind::Group { .. } => "GroupNormalization",
        }
    }

    fn failure(&self, reason: impl std::fmt::Display) -> EpError {
        EpError::KernelFailed(format!("ML Drift {}: {reason}", self.op()))
    }

    fn flags(&self) -> i32 {
        if matches!(self.kind, Kind::Rms { .. }) {
            return i32::from(self.outputs.get(1) == Some(&true)) << 2;
        }
        i32::from(self.bias)
            | i32::from(self.outputs.get(1) == Some(&true)) << 1
            | i32::from(self.outputs.get(2) == Some(&true)) << 2
    }
}

fn rms_fp32(node: &Node, opset: u64, x: &Shape, scale: &Shape) -> Option<Spec> {
    let spec = Spec::rms(node, opset, x.len())?;
    (matches!(
        spec.kind,
        Kind::Rms {
            simplified: false,
            stash: 0
        }
    ) && bias_broadcasts(scale, x, |dim| dim.as_static()))
    .then_some(spec)
}

fn channel_storage_supported(kind: &Kind, storage: i32) -> bool {
    // Let ordinary FP32 channel normalization keep its separate fusion lane.
    storage != 0
        || matches!(
            kind,
            Kind::Group {
                stash: Some(1 | 2),
                ..
            }
        )
}

fn graph_rms_fp32_shapes<'a>(
    node: &Node,
    graph: &'a Graph,
    accepts_dtype: impl Fn(DataType) -> bool,
) -> Option<[Option<&'a Shape>; 2]> {
    let ([Some(x), Some(scale)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return None;
    };
    let [x, scale, y] = [x, scale, y].map(|&id| graph.value(id));
    if [x, scale, y]
        .iter()
        .any(|value| !accepts_dtype(value.dtype()))
    {
        return None;
    }
    Some([x.tensor_shape(), scale.tensor_shape()])
}

pub(super) fn admits_graph_rms_fp32(node: &Node, graph: &Graph, opset: u64) -> bool {
    match graph_rms_fp32_shapes(node, graph, |dtype| {
        matches!(dtype, DataType::Float32 | DataType::Undefined)
    }) {
        Some([Some(x), Some(scale)]) => rms_fp32(node, opset, x, scale).is_some(),
        Some(_) => {
            // Intermediate ranks may require specializing a shape-derived
            // view. Parse all rank-independent properties before deferring.
            matches!(
                Spec::rms_attributes(node, opset),
                Some(RmsAttributes {
                    simplified: false,
                    stash: 0,
                    ..
                })
            )
        }
        None => false,
    }
}

pub(super) fn graph_rms_fp32(node: &Node, graph: &Graph, opset: u64) -> Option<Spec> {
    let [Some(x), Some(scale)] =
        graph_rms_fp32_shapes(node, graph, |dtype| dtype == DataType::Float32)?
    else {
        return None;
    };
    rms_fp32(node, opset, x, scale)
}

pub(super) fn supports_rms_fp32(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
    dtypes: &[DataType],
) -> bool {
    let [x, scale] = shapes else {
        return false;
    };
    dtypes == [DataType::Float32; 2]
        && rms_fp32(node, opset, x, scale)
            .is_some_and(|spec| spec.rms_layout_supported(x, scale, |dim| dim.as_static()))
}

pub(super) fn admit(node: &Node, opset: u64, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let [x, scale, tail @ ..] = shapes else {
        return Err(failure("bind shapes for X and Scale"));
    };
    let spec = Spec::new(node, opset, x.len())?;
    let dtype = dtypes
        .first()
        .copied()
        .filter(|dtype| storage(*dtype).is_some())
        .ok_or_else(|| failure("bind FP32, FP16 or BF16 X"))?;
    if dtypes.get(1) != Some(&dtype) || (spec.bias && dtypes.get(2) != Some(&dtype)) {
        return Err(failure("Scale and B must have the same dtype as X"));
    }
    if !bias_broadcasts(scale, x, |dim| dim.as_static())
        || (spec.bias
            && tail
                .first()
                .is_none_or(|bias| !bias_broadcasts(bias, x, |dim| dim.as_static())))
    {
        return Err(failure("Scale and B must broadcast to X"));
    }
    Ok(())
}

pub(super) fn prepare(
    node: &Node,
    opset: u64,
    rank: usize,
    backend: Arc<Backend>,
) -> Result<Box<dyn Kernel>> {
    Ok(Spec::new(node, opset, rank)?.prepare(backend))
}

struct Normalization {
    spec: Spec,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Descriptor, DeviceGraph)>>,
}

impl Kernel for Normalization {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[nxrt_ep_api::TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let x = inputs
            .first()
            .filter(|input| input.present)
            .ok_or_else(|| {
                self.spec
                    .failure("bind X before resolving normalization outputs")
            })?;
        self.spec.output_shapes(x.shape).map(Some)
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let add = self.spec.swish.and_then(|v| v.add);
        let [x, rest @ ..] = inputs else {
            return Err(self.spec.failure("bind X"));
        };
        let (residual, rest) = if let Some(mode) = add {
            let [rhs, tail @ ..] = rest else {
                return Err(self.spec.failure("bind residual"));
            };
            if !mode.matches(x.shape, rhs.shape, 1) {
                return Err(self
                    .spec
                    .failure("residual must match X or its batch and channel axes"));
            }
            (Some(rhs), tail)
        } else {
            (None, rest)
        };
        let [scale, tail @ ..] = rest else {
            return Err(self.spec.failure("bind X and Scale"));
        };
        let bias = tail.first().filter(|input| !input.is_absent());
        if bias.is_some() != self.spec.bias || tail.len() > 1 {
            return Err(self
                .spec
                .failure("runtime B slot differs from the compiled signature"));
        }
        let rms = matches!(self.spec.kind, Kind::Rms { .. });
        let simplified = matches!(
            self.spec.kind,
            Kind::Rms {
                simplified: true,
                ..
            }
        );
        let y_dtype = if simplified { x.dtype } else { scale.dtype };
        let stats_dtype = if simplified {
            x.dtype
        } else {
            DataType::Float32
        };
        let scale_storage = storage(scale.dtype).ok_or_else(|| {
            self.spec
                .failure("Scale requires FP32, FP16 or BF16 storage")
        })?;
        let storage = storage(x.dtype)
            .filter(|&storage| {
                rms || matches!(self.spec.kind, Kind::Layer)
                    || channel_storage_supported(&self.spec.kind, storage)
            })
            .ok_or_else(|| {
                self.spec
                    .failure("X dtype differs from the supported floating-point signature")
            })?;
        if self.spec.swish.is_some() && (!matches!(storage, 1 | 2) || storage != scale_storage) {
            return Err(self
                .spec
                .failure("fused Swish requires matching FP16 or BF16 storage"));
        }
        if outputs.len() != self.spec.outputs.len() {
            return Err(self
                .spec
                .failure("bind the requested Y and statistic slots"));
        }
        let data_inputs = [Some(x), residual, Some(scale), bias];
        for input in data_inputs.into_iter().flatten() {
            if (!rms && input.dtype != x.dtype)
                || input.is_absent()
                || !input.is_contiguous()
                || !input.device.is_host_accessible()
            {
                return Err(self
                    .spec
                    .failure("bind matching dense host-accessible X, Scale and B"));
            }
            input.validate()?;
        }
        let stats_shape = self.spec.statistics_shape(x.shape)?;
        for (slot, (output, &requested)) in outputs.iter_mut().zip(&self.spec.outputs).enumerate() {
            if !requested {
                if !output.is_absent() {
                    return Err(self
                        .spec
                        .failure("unexpected live output in an omitted statistic slot"));
                }
                continue;
            }
            let (dtype, shape) = if slot == 0 {
                (y_dtype, x.shape)
            } else {
                (stats_dtype, stats_shape.as_slice())
            };
            if output.is_absent()
                || output.dtype != dtype
                || output.shape != shape
                || !output.is_contiguous()
                || !output.device.is_host_accessible()
            {
                return Err(self.spec.failure(format_args!(
                    "output {slot} must be dense {dtype:?} with shape {shape:?}"
                )));
            }
            output.validate()?;
        }
        let concrete = |shape: &[usize]| {
            if shape.len() > 4 {
                return Err(self
                    .spec
                    .failure("tensor rank exceeds the GPU layout range"));
            }
            let mut padded = [1; 4];
            for (target, &extent) in padded[4 - shape.len()..].iter_mut().zip(shape) {
                *target = i32::try_from(extent).map_err(|_| {
                    self.spec
                        .failure("tensor extent exceeds signed GPU indexing limits")
                })?;
            }
            Ok(padded)
        };
        if matches!(self.spec.kind, Kind::Instance | Kind::Group { .. }) {
            let [_, channels, spatial @ ..] = x.shape else {
                return Err(self.spec.failure("bind X with batch and channel axes"));
            };
            let affine_extent = match self.spec.kind {
                Kind::Group {
                    groups,
                    per_channel,
                    ..
                } => {
                    if !channels.is_multiple_of(groups) {
                        return Err(self.spec.failure(format_args!(
                            "num_groups {groups} must divide channel count {channels}"
                        )));
                    }
                    if per_channel { *channels } else { groups }
                }
                Kind::Instance if spatial.is_empty() => {
                    return Err(self.spec.failure("bind X with at least one spatial axis"));
                }
                _ => *channels,
            };
            if scale.shape != [affine_extent]
                || bias.is_none_or(|bias| bias.shape != [affine_extent])
            {
                return Err(self.spec.failure(format_args!(
                    "Scale and B must have shape [{affine_extent}]"
                )));
            }
            if x.shape.contains(&0) {
                return Ok(());
            }
        } else if !bias_broadcasts(scale.shape, x.shape, |d| Some(*d))
            || bias.is_some_and(|bias| !bias_broadcasts(bias.shape, x.shape, |d| Some(*d)))
        {
            return Err(self.spec.failure("Scale and B must broadcast to X"));
        }
        let (outer, inner) = x.shape.split_at(self.spec.axis);
        let count = |shape: &[usize]| {
            checked_numel(shape)
                .and_then(|count| i32::try_from(count).ok())
                .filter(|&count| count <= i32::MAX - 3)
                .ok_or_else(|| {
                    self.spec
                        .failure("tensor exceeds signed GPU indexing limits")
                })
        };
        let (rows, columns) = if let Kind::Group { groups, .. } = self.spec.kind {
            let rows = count(&[outer[0], groups][..])?;
            let columns = count(inner)?
                .checked_mul(count(&[outer[1] / groups][..])?)
                .ok_or_else(|| {
                    self.spec
                        .failure("group width exceeds signed GPU indexing limits")
                })?;
            (rows, columns)
        } else {
            (count(outer)?, count(inner)?)
        };
        if rows == 0 || columns == 0 {
            // Empty suffix reductions produce NaN per surviving row.
            for (output, &requested) in outputs.iter_mut().zip(&self.spec.outputs).skip(1) {
                if requested && rows != 0 {
                    if simplified && stats_dtype != DataType::Float32 {
                        let nan = if stats_dtype == DataType::Float16 {
                            0x7e00_u16
                        } else {
                            0x7fc0
                        };
                        // SAFETY: the validated dense output contains rows live 16-bit words.
                        let bytes = unsafe {
                            std::slice::from_raw_parts_mut(
                                output.data_ptr_mut::<u8>(),
                                output.byte_size(),
                            )
                        };
                        for word in bytes.chunks_exact_mut(2) {
                            word.copy_from_slice(&nan.to_le_bytes());
                        }
                    } else {
                        let pointer = output.data_ptr_mut::<f32>();
                        if !pointer.is_aligned() {
                            return Err(self
                                .spec
                                .failure("statistic output is not aligned for FLOAT storage"));
                        }
                        // SAFETY: the validated dense statistic output holds one FLOAT per row.
                        unsafe {
                            std::slice::from_raw_parts_mut(pointer, rows as usize).fill(f32::NAN)
                        };
                    }
                }
            }
            return Ok(());
        }
        let (input, scale_dims, bias_dims) = match self.spec.kind {
            Kind::Rms { .. } if x.shape.len() > 4 => {
                if !self
                    .spec
                    .rms_layout_supported(x.shape, scale.shape, |extent| Some(*extent))
                {
                    return Err(self.spec.failure(
                        "high-rank RMS requires final-axis reduction and row-shared Scale",
                    ));
                }
                (
                    [1, 1, rows, columns],
                    [1, 1, 1, count(scale.shape)?],
                    [1; 4],
                )
            }
            Kind::Layer | Kind::Rms { .. } => (
                concrete(x.shape)?,
                concrete(scale.shape)?,
                bias.map_or(Ok([1; 4]), |bias| concrete(bias.shape))?,
            ),
            Kind::Group {
                groups,
                per_channel: false,
                ..
            } => {
                let groups = groups as i32;
                let affine = [1, 1, groups, 1];
                ([1, rows / groups, groups, columns], affine, affine)
            }
            Kind::Instance | Kind::Group { .. } => {
                let batch = count(&x.shape[..1])?;
                let channels = count(&x.shape[1..2])?;
                let affine = [1, 1, channels, 1];
                ([1, batch, channels, count(inner)?], affine, affine)
            }
        };
        let descriptor = Descriptor {
            input,
            scale: scale_dims,
            bias: bias_dims,
            rows,
            columns,
            storage,
            flags: self.spec.flags(),
            epsilon_bits: self.spec.epsilon.to_bits(),
            scale_storage,
            swish: self.spec.swish,
            stat_storage: if simplified { storage } else { 0 },
            stash: match self.spec.kind {
                Kind::Group { stash, .. } => stash.unwrap_or(storage),
                Kind::Rms { stash, .. } => stash,
                _ => 0,
            },
        };
        let mut sources = Vec::with_capacity(3);
        for input in data_inputs.into_iter().flatten() {
            count(input.shape)?;
            // SAFETY: dense validated host storage covers the checked extent.
            let bytes =
                unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) };
            sources.push(WordInput::new(bytes));
        }
        let source: Vec<_> = sources.iter().map(|input| input.as_ptr().cast()).collect();
        let mut stats = Vec::with_capacity(2);
        let mut packed_stat = None;
        for (output, &requested) in outputs.iter_mut().zip(&self.spec.outputs).skip(1) {
            if requested {
                if stats_dtype != DataType::Float32 {
                    packed_stat = Some((output.data_ptr_mut::<u8>(), output.byte_size()));
                    continue;
                }
                let pointer = output.data_ptr_mut::<f32>();
                if !pointer.is_aligned() {
                    return Err(self
                        .spec
                        .failure("statistic output is not aligned for FLOAT storage"));
                }
                stats.push(pointer.cast::<c_void>());
            }
        }
        let mut error = [0; 1024];
        let mut cache = self.compiled.lock().map_err(|_| {
            self.spec
                .failure("compiled graph cache is poisoned; recreate the Session")
        })?;
        let graph = match cache.as_ref() {
            Some((key, graph)) if *key == descriptor => graph,
            _ => {
                let handle = compile(&self.backend.builder_api, &self.spec.kind, &descriptor)?;
                &cache
                    .insert((
                        descriptor,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let y = &mut outputs[0];
        // SAFETY: all ports are disjoint validated views held for the synchronous call.
        unsafe {
            with_word_output(y.data_ptr_mut::<u8>(), y.byte_size(), |destination| {
                let launch = |packed_stat: Option<*mut u32>| {
                    let outputs: Vec<_> = std::iter::once(destination.cast())
                        .chain(stats)
                        .chain(packed_stat.map(|pointer| pointer.cast()))
                        .collect();
                    let status = graph.handle.run(&source, &outputs, &mut error);
                    if status != 0 {
                        return Err(diagnostic(self.spec.op(), &error));
                    }
                    Ok(())
                };
                if let Some((pointer, len)) = packed_stat {
                    with_word_output(pointer, len, |output| launch(Some(output)))
                } else {
                    launch(None)
                }
            })
        }
    }
}

fn format(storage: i32) -> Option<WordFormat> {
    match storage {
        1 => Some(WordFormat::Float16),
        2 => Some(WordFormat::BFloat16),
        _ => None,
    }
}

fn round(builder: &mut Builder<'_>, value: Value, storage: i32) -> Result<Value> {
    let Some(format) = format(storage) else {
        return Ok(value);
    };
    let shape = value.shape();
    let count = shape.iter().product();
    let value = builder.reshape(value, [1, 1, 1, count])?;
    let packed = builder.cast_float16_words(value, count, format, false)?;
    let value = builder.cast_float16_words(packed, count, format, true)?;
    builder.reshape(value, shape)
}

fn broadcast(builder: &mut Builder<'_>, op: Binary, left: Value, right: Value) -> Result<Value> {
    let right = builder.tile(right, left.shape())?;
    builder.elementwise(op, left, right, left.shape())
}

// Only lower a single dense result with FP32 statistics. Each parameter
// vector and row must occupy complete transport words.
fn packed_affine(kind: &Kind, g: &Descriptor) -> Option<i32> {
    if g.stash != 0
        || !matches!(g.storage, 1 | 2)
        || g.scale_storage != g.storage
        || g.flags & !1 != 0
        || g.columns < 32
        || g.columns % 2 != 0
        || g.columns > i32::MAX - 256
        || (g.flags & 1 != 0 && g.bias != g.scale)
    {
        return None;
    }
    match kind {
        Kind::Layer if g.scale == [1, 1, 1, g.columns] && g.columns <= 8192 => Some(g.columns),
        Kind::Group {
            per_channel: true, ..
        } if g.input[2] % 2 == 0 && g.scale == [1, 1, g.input[2], 1] => Some(g.input[2]),
        _ => None,
    }
}

// A single workgroup reduces a contiguous row without widening whole
// activations. The affine steps retain ONNX's intermediate rounding.
fn packed_layer(
    mut builder: Builder<'_>,
    g: &Descriptor,
    params: i32,
    group: bool,
    threads: u32,
) -> Result<crate::drift::HostExecutable> {
    let words = [1, 1, 1, g.rows * g.columns / 2];
    let params = [1, 1, 1, params / 2];
    let mut ports = vec![(c"source", builder.word_input(words)?)];
    if let Some(add) = g.swish.and_then(|v| v.add) {
        ports.push((
            c"residual",
            builder.word_input([1, 1, 1, add.elements(g) / 2])?,
        ));
    }
    ports.push((c"scale", builder.word_input(params)?));
    let bias = g.flags & 1 != 0;
    if bias {
        ports.push((c"bias", builder.word_input(params)?));
    }
    let ty = if g.storage == 1 { "half" } else { "bfloat" };
    let source = packed_source(
        ty,
        g.columns,
        f32::from_bits(g.epsilon_bits),
        bias,
        threads,
        group.then_some(g.input),
        g.swish,
    );
    let out = builder.named_word_shader_workgroup(
        &ports,
        words,
        [threads as i32, g.rows, 1],
        [threads, 1, 1],
        &source,
    )?;
    builder.finish(&[out])
}

pub(crate) fn packed_source(
    ty: &str,
    width: i32,
    epsilon: f32,
    bias: bool,
    threads: u32,
    group: Option<[i32; 4]>,
    swish: Option<Swish>,
) -> String {
    // A complete subgroup stripe assigns the same number of elements to
    // each lane. Keep a bounded private copy at source precision through
    // both reductions and the affine pass, preserving the FP32 sum order.
    // Cap at 128 half values per lane. Longer rows keep streaming, as
    // do tails that would need a different trip count for some lanes.
    let keep_row =
        group.is_none() && threads == 32 && (32..=4096).contains(&width) && width % 32 == 0;
    let unroll = if keep_row {
        "#pragma clang loop unroll(full)"
    } else if group.is_some() && width >= 32768 {
        // Expose independent loads in long group rows without changing
        // the reduction order or retaining the entire row.
        "#pragma clang loop unroll_count(8)"
    } else {
        ""
    };
    let reduce = if threads == 1 { "" } else { "simd_sum" };
    let bias = if bias {
        format!(
            "y = float({ty}(y)) + float(reinterpret_cast<device const {ty}*>(args.bias.GetHandle())[index]);"
        )
    } else {
        String::new()
    };
    // Preserve the Add output rounding before both reads of the activation.
    let load = match (swish.and_then(|v| v.add), group) {
        (Some(mode), Some(input)) => {
            let offset = match mode {
                Residual::Dense => "(start+col)".to_owned(),
                Residual::Channel => format!("((start+col)/{})", input[3]),
            };
            format!(
                "float({ty}(float(x[col])+float(reinterpret_cast<device const {ty}*>(args.residual.GetHandle())[{offset}])))"
            )
        }
        _ => "float(x[col])".to_owned(),
    };
    let iterations = if keep_row {
        format!("for (int i=0; i<{}; ++i)", width / 32)
    } else {
        format!("for (int col=lane; col<{width}; col+={threads})")
    };
    let column = if keep_row {
        "int col = lane + i*32;\n    "
    } else {
        ""
    };
    let (stats, index, normalized) = if let Some(input) = group {
        (
            format!(
                r#"
  float2 moments = float2(0.0f);
  {unroll}
  for (int col=lane; col<{width}; col+={threads}) {{
    float v = {load};
    moments += float2(v, v*v);
  }}
  threadgroup float2 sums[8];
  moments = simd_sum(moments);
  if ((lane & 31)==0) sums[lane >> 5] = moments;
  ucl::SyncThreads<WorkGroup, Local>();
  float2 partial = (lane & 31)<8 ? sums[lane & 31] : float2(0.0f);
  float2 averages = simd_sum(partial) / float({width});
  float mean = averages.x;
  float variance = averages.y - mean*mean;
  // When subtraction loses ten or more bits, FP32 moments leave
  // little headroom over half precision. All simdgroups reduce the
  // same eight partials, so the retry is uniform across the row.
  threadgroup float deviations[8];
  if (variance <= averages.y * 0x1p-10f) {{
    float ss = 0.0f;
    for (int col=lane; col<{width}; col+={threads}) {{
      float d = {load} - mean;
      ss += d*d;
    }}
    ss = simd_sum(ss);
    if ((lane & 31)==0) deviations[lane >> 5] = ss;
    ucl::SyncThreads<WorkGroup, Local>();
    float part = (lane & 31)<8 ? deviations[lane & 31] : 0.0f;
    variance = simd_sum(part) / float({width});
  }}
  float stddev = sqrt(variance + {epsilon:e}f);
"#
            ),
            format!("((start + col) / {}) % {}", input[3], input[2]),
            format!("({load}-mean)/stddev"),
        )
    } else {
        let (declaration, read, element) = if keep_row {
            (
                format!("{ty} cached[{}];", width / 32),
                "cached[i] = x[lane + i*32];",
                "float(cached[i])",
            )
        } else {
            (String::new(), "", "float(x[col])")
        };
        (
            format!(
                r#"  {declaration}
  float sum = 0.0f;
  {unroll}
  {iterations} {{
    {read}
    sum += {element};
  }}
  float mean = {reduce}(sum) / float({width});
  float ss = 0.0f;
  {unroll}
  {iterations} {{
    float v = {element}-mean;
    ss = fma(v,v,ss);
  }}
  float inv = 1.0f / sqrt({reduce}(ss) / float({width}) + {epsilon:e}f);
"#
            ),
            "col".to_string(),
            format!("({element}-mean)*inv"),
        )
    };
    let store = if let Some(Swish { alpha: bits, .. }) = swish {
        let gate = crate::elementary_contrib::swish_body(ty, bits, "");
        format!("float v = float({ty}(y));{gate}\n    out[col] = {ty}(v);")
    } else {
        format!("out[col] = {ty}(y);")
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  // Keep mean rounding separate from centering and the variance difference.
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  int lane = ucl::GetLocalId<0>();
  int start = ucl::GetGroupId<1>() * {width};
  device const {ty}* x = reinterpret_cast<device const {ty}*>(args.source.GetHandle()) + start;
  device const {ty}* gamma = reinterpret_cast<device const {ty}*>(args.scale.GetHandle());
  device {ty}* out = reinterpret_cast<device {ty}*>(args.output.GetHandle()) + start;
  {stats}
  {unroll}
  {iterations} {{
    {column}int index = {index};
    float y = float({ty}({normalized})) * float(gamma[index]);
    {bias}
    {store}
  }}
}}
"#
    )
}

pub(crate) fn row_affine(channels: i32, scale: [i32; 4], bias: Option<[i32; 4]>) -> bool {
    let shared = |v| v == [1; 4] || v == [1, 1, 1, channels];
    (128..=4096).contains(&channels)
        && channels % 4 == 0
        && shared(scale)
        && bias.is_none_or(shared)
}

pub(crate) fn row_source(
    height: i32,
    channels: i32,
    epsilon: f32,
    scale: [i32; 4],
    bias: Option<[i32; 4]>,
) -> String {
    let read = |name: &str, shape| {
        if shape == [1; 4] {
            format!("ucl::Init<float4>(args.{name}.Read(0, 0, 0).x)")
        } else {
            format!("args.{name}.Read(0, 0, slice)")
        }
    };
    let gain = read("gain", scale);
    let add = bias
        .map(|shape| format!("result += {};", read("bias", shape)))
        .unwrap_or_default();
    // Retain centered variance even for nearly constant rows. No activation
    // or row statistic crosses a dispatch boundary. Subtract the residual
    // mean separately so it survives when the offset dwarfs the variation.
    format!(
        r#"
MAIN_FUNCTION($0) {{
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  int lane = ucl::GetLocalId<0>();
  int x = ucl::GetGlobalId<1>();
  int plane = ucl::GetGlobalId<2>();
  int y = plane % {height};
  int b = plane / {height};
  float4 sum = ucl::Init<float4>(0.0f);
  for (int slice = lane; slice < {slices}; slice += 32) {{
    sum += args.src.Read(x, y, slice, b);
  }}
  float mean = ucl::SubGroupReduceAdd(sum.x + sum.y + sum.z + sum.w) / float({channels});
  float4 residual = ucl::Init<float4>(0.0f);
  float4 ss = ucl::Init<float4>(0.0f);
  for (int slice = lane; slice < {slices}; slice += 32) {{
    float4 d = args.src.Read(x, y, slice, b) - ucl::Init<float4>(mean);
    residual += d;
    ss += d * d;
  }}
  float correction = ucl::SubGroupReduceAdd(residual.x + residual.y + residual.z + residual.w) / float({channels});
  float variance = ucl::SubGroupReduceAdd(ss.x + ss.y + ss.z + ss.w) / float({channels}) - correction * correction;
  if (variance < 0.0f) variance = 0.0f;
  float dev = sqrt(variance + ucl::Reinterpret<uint, float>({eps}u));
  for (int slice = lane; slice < {slices}; slice += 32) {{
    float4 d = args.src.Read(x, y, slice, b) - ucl::Init<float4>(mean);
    d -= ucl::Init<float4>(correction);
    float4 result = (d / ucl::Init<float4>(dev)) * {gain};
    {add}
    args.output.Write(result, x, y, slice, b);
  }}
}}
"#,
        slices = channels / 4,
        eps = epsilon.to_bits()
    )
}

fn fp32_rows(kind: &Kind, g: &Descriptor) -> bool {
    matches!(kind, Kind::Layer)
        && g.storage == 0
        && g.stash == 0
        && g.scale_storage == 0
        && g.flags & !1 == 0
        && g.swish.is_none()
        && row_affine(g.columns, g.scale, (g.flags & 1 != 0).then_some(g.bias))
}

fn compile(api: &Api, kind: &Kind, g: &Descriptor) -> Result<crate::drift::HostExecutable> {
    let mut builder = Builder::new(api)?;
    if builder.supports_subgroup() && builder.max_workgroup_x() >= 32 && fp32_rows(kind, g) {
        let shape = [1, 1, g.rows, g.columns];
        let mut ports = vec![
            (c"src", builder.float_input(shape)?),
            (c"gain", builder.float_input(g.scale)?),
        ];
        let bias = g.flags & 1 != 0;
        if bias {
            ports.push((c"bias", builder.float_input(g.bias)?));
        }
        let source = row_source(
            1,
            g.columns,
            f32::from_bits(g.epsilon_bits),
            g.scale,
            bias.then_some(g.bias),
        );
        let y =
            builder.named_shader_workgroup(ports, shape, [32, g.rows, 1], [32, 1, 1], &source)?;
        return builder.finish(&[y]);
    }
    if builder.supports_subgroup()
        && (g.storage == 1 || builder.supports_tensor_ops())
        && let Some(params) = packed_affine(kind, g)
    {
        let group = matches!(kind, Kind::Group { .. });
        let threads = if group { 256 } else { 32 };
        if builder.max_workgroup_x() >= threads && (!group || builder.max_workgroup_bytes() >= 64) {
            return packed_layer(builder, g, params, group, threads);
        }
    }
    let group = matches!(kind, Kind::Group { .. });
    let instance = matches!(kind, Kind::Instance);
    let layer = matches!(kind, Kind::Layer);
    let rms = matches!(kind, Kind::Rms { .. });
    let simplified = matches!(
        kind,
        Kind::Rms {
            simplified: true,
            ..
        }
    );
    let count = g.rows * g.columns;
    let mut x = builder.flat_float_input(count, format(g.storage))?;
    if let Some(add) = g.swish.and_then(|v| v.add) {
        let rhs = builder.flat_float_input(add.elements(g), format(g.storage))?;
        let shape = match add {
            Residual::Dense => g.input,
            Residual::Channel => [1, g.input[1], g.input[2], 1],
        };
        let lhs = builder.reshape(x, g.input)?;
        let rhs = builder.reshape(rhs, shape)?;
        let sum = broadcast(&mut builder, Binary::Add, lhs, rhs)?;
        x = round(&mut builder, sum, g.storage)?;
    }
    let x = builder.reshape(x, [1, 1, g.rows, g.columns])?;
    let compute = if (group || rms) && g.stash != g.storage {
        round(&mut builder, x, g.stash)?
    } else {
        x
    };
    let scale = builder.flat_float_input(g.scale.iter().product(), format(g.scale_storage))?;
    let scale = builder.reshape(scale, g.scale)?;
    let reduce_mean = |builder: &mut Builder<'_>, value| {
        let reduced = builder.reduce(value, ReductionPrimitive::Mean, 8)?;
        round(builder, reduced, g.stash)
    };
    let mean = if rms {
        None
    } else {
        Some(reduce_mean(&mut builder, compute)?)
    };
    let mut centered = if let Some(mean) = mean {
        let value = broadcast(&mut builder, Binary::Sub, compute, mean)?;
        round(&mut builder, value, g.stash)?
    } else {
        compute
    };
    if instance {
        let residual = reduce_mean(&mut builder, centered)?;
        centered = broadcast(&mut builder, Binary::Sub, centered, residual)?;
    }
    // Keep the specified intermediate rounding for low precision stash.
    // FP32 statistics can reuse the centered values, as in whole graphs.
    let raw_moments = group && g.stash != 0;
    let square_input = if raw_moments { compute } else { centered };
    let squares = builder.elementwise(
        Binary::Mul,
        square_input,
        square_input,
        square_input.shape(),
    )?;
    let squares = round(&mut builder, squares, g.stash)?;
    let mut variance = reduce_mean(&mut builder, squares)?;
    if raw_moments {
        let mean = mean.ok_or_else(|| failure("missing group mean"))?;
        let mean_square = builder.elementwise(Binary::Mul, mean, mean, mean.shape())?;
        let mean_square = round(&mut builder, mean_square, g.stash)?;
        let value = builder.elementwise(Binary::Sub, variance, mean_square, variance.shape())?;
        variance = round(&mut builder, value, g.stash)?;
    }
    let epsilon = builder.float_constant([1; 4], &[f32::from_bits(g.epsilon_bits)])?;
    let epsilon = round(&mut builder, epsilon, g.stash)?;
    let stable = broadcast(&mut builder, Binary::Add, variance, epsilon)?;
    let stable = round(&mut builder, stable, g.stash)?;
    let stddev = builder.unary(stable, UnaryPrimitive::Sqrt)?;
    let stddev = round(&mut builder, stddev, g.stash)?;
    let inverse = if layer || g.flags & 4 != 0 {
        let numerator = builder.float_constant([1; 4], &[1.0])?;
        let numerator = builder.tile(numerator, stddev.shape())?;
        Some(builder.elementwise(Binary::Div, numerator, stddev, stddev.shape())?)
    } else {
        None
    };
    let normalized = if layer {
        broadcast(
            &mut builder,
            Binary::Mul,
            centered,
            inverse.ok_or_else(|| failure("missing inverse standard deviation"))?,
        )?
    } else {
        let divided = broadcast(&mut builder, Binary::Div, centered, stddev)?;
        round(&mut builder, divided, g.stash)?
    };
    let round_affine = |builder: &mut Builder<'_>, value| {
        if instance || simplified {
            Ok(value)
        } else {
            round(builder, value, g.scale_storage)
        }
    };
    let normalized = builder.reshape(normalized, g.input)?;
    let normalized = round_affine(&mut builder, normalized)?;
    let mut y = broadcast(&mut builder, Binary::Mul, normalized, scale)?;
    if g.flags & 1 != 0 {
        let bias = builder.flat_float_input(g.bias.iter().product(), format(g.storage))?;
        let bias = builder.reshape(bias, g.bias)?;
        let scaled = round_affine(&mut builder, y)?;
        y = broadcast(&mut builder, Binary::Add, scaled, bias)?;
    }
    let flat = |builder: &mut Builder<'_>, value, len, storage| {
        let value = builder.reshape(value, [1, 1, 1, len])?;
        if let Some(format) = format(storage) {
            builder.cast_float16_words(value, len, format, false)
        } else {
            Ok(value)
        }
    };
    let y = flat(
        &mut builder,
        y,
        count,
        if simplified {
            g.storage
        } else {
            g.scale_storage
        },
    )?;
    let y = if let Some(Swish { alpha: bits, .. }) = g.swish {
        crate::elementary_contrib::packed_swish(&mut builder, y, g.storage, bits)?
    } else {
        y
    };
    let mut outputs = vec![y];
    for (flag, value) in [(2, mean), (4, inverse)] {
        if g.flags & flag != 0 {
            let value =
                value.ok_or_else(|| failure("missing requested normalization statistic"))?;
            outputs.push(flat(&mut builder, value, g.rows, g.stat_storage)?);
        }
    }
    builder.finish(&outputs)
}

#[test]
fn normalization_metadata_preserves_optional_statistic_slots() {
    let spec = Spec {
        axis: 2,
        swish: None,
        outputs: vec![true, false, true],
        kind: Kind::Layer,
        epsilon: 1e-5,
        bias: false,
    };
    for rows in [1, 9] {
        assert_eq!(
            spec.output_shapes(&[2, rows, 16, 4]).unwrap(),
            [vec![2, rows, 16, 4], vec![], vec![2, rows, 1, 1]]
        );
    }
    assert!(spec.output_shapes(&[2]).is_err());
}

#[test]
fn fp32_row_affine_requires_complete_vectors_and_private_statistics() {
    for (width, eligible) in [
        (124, false),
        (128, true),
        (130, false),
        (132, true),
        (4096, true),
        (4100, false),
    ] {
        let vector = [1, 1, 1, width];
        assert_eq!(row_affine(width, vector, None), eligible);
        assert_eq!(row_affine(width, vector, Some(vector)), eligible);
        assert_eq!(row_affine(width, [1; 4], None), eligible);
        assert_eq!(row_affine(width, vector, Some([1; 4])), eligible);
        assert!(!row_affine(width, vector, Some([1, 1, 2, width])));
        assert!(!row_affine(width, [1, 1, 1, width - 1], None));
    }
    let mut g = Descriptor {
        input: [1, 2, 3, 320],
        scale: [1, 1, 1, 320],
        bias: [1, 1, 1, 320],
        rows: 6,
        columns: 320,
        storage: 0,
        flags: 0,
        epsilon_bits: 1e-5f32.to_bits(),
        stash: 0,
        scale_storage: 0,
        swish: None,
        stat_storage: 0,
    };
    for flags in 0..8 {
        g.flags = flags;
        assert_eq!(fp32_rows(&Kind::Layer, &g), flags < 2);
    }
    g.flags = 0;
    g.storage = 1;
    assert!(!fp32_rows(&Kind::Layer, &g));
}

#[test]
fn packed_layer_keeps_only_complete_bounded_subgroup_rows() {
    for ty in ["half", "bfloat"] {
        for (width, threads, group, keep) in [
            (32, 32, None, true),
            (1280, 32, None, true),
            (4096, 32, None, true),
            (4128, 32, None, false),
            (318, 32, None, false),
            (320, 1, None, false),
            (1280, 256, Some([1, 1, 4, 320]), false),
        ] {
            let source = packed_source(ty, width, 1e-5, true, threads, group, None);
            assert_eq!(source.contains("cached["), keep);
            if keep {
                assert!(source.contains(&format!("{ty} cached[{}]", width / 32)));
                assert_eq!(source.matches("x[").count(), 1);
                assert_eq!(source.matches("float(cached[i])").count(), 3);
            }
        }
    }
}

#[test]
fn packed_affine_preserves_stash_outputs_and_broadcast_contracts() {
    let mut g = Descriptor {
        input: [1, 2, 3, 96],
        scale: [1, 1, 1, 96],
        bias: [1, 1, 1, 96],
        rows: 6,
        columns: 96,
        storage: 1,
        flags: 1,
        epsilon_bits: 1e-5f32.to_bits(),
        stash: 0,
        scale_storage: 1,
        swish: None,
        stat_storage: 0,
    };
    assert_eq!(packed_affine(&Kind::Layer, &g), Some(96));
    for flags in [2, 3, 4, 5, 7] {
        g.flags = flags;
        assert_eq!(packed_affine(&Kind::Layer, &g), None);
    }
    g.flags = 1;
    g.bias = [1, 1, 1, 1];
    assert_eq!(packed_affine(&Kind::Layer, &g), None);
    g.input = [1, 2, 6, 48];
    g.scale = [1, 1, 6, 1];
    g.bias = g.scale;
    let group = Kind::Group {
        groups: 3,
        per_channel: true,
        stash: Some(0),
    };
    assert_eq!(packed_affine(&group, &g), Some(6));
    for stash in [1, 2] {
        g.stash = stash;
        assert_eq!(packed_affine(&group, &g), None);
    }
}

#[test]
fn group_swish_only_replaces_private_supported_edges() {
    use nxrt_ir::{
        NodeId,
        graph_rewrite::{OptimizationPass, PassContext},
        static_shape,
    };
    for dtype in [DataType::Float16, DataType::BFloat16, DataType::Float32] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(dtype, static_shape([2, 4, 9, 17]));
        let gamma = g.create_value(dtype, static_shape([4]));
        let beta = g.create_value(dtype, static_shape([4]));
        for v in [x, gamma, beta] {
            g.add_input(v);
        }
        let mid = g.create_value(dtype, static_shape([2, 4, 9, 17]));
        let y = g.create_value(dtype, static_shape([2, 4, 9, 17]));
        let mut norm = Node::new(
            NodeId(0),
            "GroupNormalization",
            vec![Some(x), Some(gamma), Some(beta)],
            vec![mid],
        );
        norm.attributes
            .insert("num_groups".into(), Attribute::Int(2));
        g.insert_node(norm);
        g.insert_node(Node::new(NodeId(1), "Swish", vec![Some(mid)], vec![y]));
        g.add_output(y);
        for tensor_ops in [false, true] {
            let pass = FuseSwish { tensor_ops };
            let mut candidate = g.clone();
            let fused = dtype == DataType::Float16 || tensor_ops && dtype == DataType::BFloat16;
            if fused {
                crate::drift::rewrite::controlled(&pass, &mut candidate);
            } else {
                pass.run(&mut candidate, &PassContext::new()).unwrap();
            }
            assert_eq!(candidate.nodes().len(), if fused { 1 } else { 2 });
            if fused {
                let candidate = crate::drift::rewrite::reload(candidate);
                let n = candidate.nodes().values().next().unwrap();
                assert!(n.input_values().eq(candidate.inputs().iter().copied()));
                let mut invalid = n.clone();
                invalid
                    .attributes
                    .insert("residual".into(), Attribute::Int(1));
                assert!(Spec::claim_channel(&invalid, &candidate, 1).is_none());
                assert_eq!(
                    Spec::claim_channel(n, &candidate, 1)
                        .unwrap()
                        .swish
                        .map(|s| s.alpha),
                    Some(1f32.to_bits())
                );
            }
        }
        let mut visible = g.clone();
        visible.add_output(mid);
        let pass = FuseSwish { tensor_ops: true };
        pass.run(&mut visible, &PassContext::new()).unwrap();
        assert_eq!(visible.nodes().len(), 2);
        let z = g.create_value(dtype, static_shape([2, 4, 9, 17]));
        g.insert_node(Node::new(NodeId(2), "Neg", vec![Some(mid)], vec![z]));
        g.add_output(z);
        pass.run(&mut g, &PassContext::new()).unwrap();
        assert_eq!(g.nodes().len(), 3);
    }
}

#[test]
fn residual_requires_private_add_and_proven_channel_geometry() {
    use nxrt_ir::{
        NodeId,
        graph_rewrite::{OptimizationPass, PassContext},
        static_shape,
    };
    for (rhs, visible, fused, reverse) in [
        ([2, 4, 1, 1], false, true, false),
        ([2, 4, 1, 1], false, true, true),
        ([2, 4, 9, 17], false, true, false),
        ([2, 4, 1, 1], true, false, false),
        ([2, 4, 1, 1], true, false, true),
        ([1, 4, 1, 1], false, false, false),
        ([2, 4, 9, 1], false, false, false),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let dtype = DataType::Float16;
        let shape = || static_shape([2, 4, 9, 17]);
        let [x, sum, mid, y] =
            ["x", "sum", "mid", "y"].map(|name| g.create_named_value(name, dtype, shape()));
        let [scale, bias] = std::array::from_fn(|_| g.create_value(dtype, static_shape([4])));
        let r = g.create_value(dtype, static_shape(rhs));
        g.set_inputs(vec![x, r, scale, bias]);
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            if reverse {
                vec![Some(r), Some(x)]
            } else {
                vec![Some(x), Some(r)]
            },
            vec![sum],
        ));
        let mut norm = Node::new(
            NodeId(1),
            "GroupNormalization",
            vec![Some(sum), Some(scale), Some(bias)],
            vec![mid],
        );
        norm.attributes
            .insert("num_groups".into(), Attribute::Int(2));
        g.insert_node(norm);
        g.insert_node(Node::new(NodeId(2), "Swish", vec![Some(mid)], vec![y]));
        g.add_output(y);
        if visible {
            g.add_output(sum);
        }
        if fused && reverse {
            for (name, captured, expected) in [("x", x, 2), ("sum", sum, 3), ("mid", mid, 4)] {
                let mut graph = g.clone();
                let condition = graph.create_value(DataType::Bool, static_shape([]));
                graph.add_input(condition);
                let output = graph.create_value(dtype, shape());
                graph.add_output(output);
                let owner = graph.insert_node(Node::new(
                    NodeId(0),
                    "If",
                    vec![Some(condition)],
                    vec![output],
                ));
                let mut body = Graph::new();
                let read = body.create_named_value(name, dtype, shape());
                let result = body.create_value(dtype, shape());
                body.insert_node(Node::new(
                    NodeId(0),
                    "Identity",
                    vec![Some(read)],
                    vec![result],
                ));
                body.add_output(result);
                graph.set_subgraph(owner, "then_branch", body.clone());
                graph.set_subgraph(owner, "else_branch", body);
                FuseSwish { tensor_ops: true }
                    .run(&mut graph, &PassContext::new())
                    .unwrap();
                graph.validate().unwrap();
                assert_eq!(graph.captured_inputs_by_node()[&owner], [captured]);
                assert_eq!(graph.num_nodes(), expected, "captured {name}");
                let gate = graph.node(graph.value(y).producer().unwrap());
                assert_eq!(
                    gate.op_type,
                    if captured == mid {
                        "Swish"
                    } else {
                        GROUP_SWISH
                    }
                );
                assert_eq!(gate.inputs()[0], Some(captured));
            }
        }
        FuseSwish { tensor_ops: true }
            .run(&mut g, &PassContext::new())
            .unwrap();
        g.validate().unwrap();
        let n = g.node(g.value(y).producer().unwrap());
        let spec = Spec::claim_channel(n, &g, 1).unwrap();
        assert_eq!(spec.swish.unwrap().add.is_some(), fused);
        assert_eq!(g.num_nodes(), if fused { 1 } else { 2 });
        assert_eq!(n.inputs()[0], Some(if fused { x } else { sum }));
        if fused {
            assert_eq!(n.inputs()[1], Some(r));
        }
    }
}

//! Reduce a private FP32 non-finite mask without materializing its columns.
use super::*;
use nxrt_ep_api::registry::KernelSpec;

pub(super) static PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(x, limit, axes) => {
        magnitude = Abs(x)
        finite = LessOrEqual(magnitude, limit)
        invalid = Not(finite)
        mask = Cast(invalid)
        output = ReduceMax(mask, axes)
        return output
    }",
    )
});

nxrt_ir::define_operator!(pub(super) AnyNonFinite,crate::drift::DRIFT_DOMAIN,"AnyNonFinite",1,
    inputs [x], optional [], outputs [output], optional [], attributes []);

pub(super) struct Rows;
impl KernelSpec for Rows {
    type Op<'g> = AnyNonFinite;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &AnyNonFinite, g: &Graph) -> bool {
        if [op.x, op.output].into_iter().any(|v| {
            g.try_value(v)
                .is_none_or(|t| t.dtype() != DataType::Float32)
        }) {
            return false;
        }
        let (Ok(mut shape), Ok(out)) = (logical_shape(g, op.x), logical_shape(g, op.output)) else {
            return false;
        };
        let Some([1, 1, rows, columns]) = crate::bhwc(&shape) else {
            return false;
        };
        if rows <= 0 || columns < 4096 || columns % 256 != 0 || rows.checked_mul(columns).is_none()
        {
            return false;
        }
        shape.pop();
        shape.push(1);
        out == shape
    }
}

nxrt_ir::define_operator!(pub(super) CheckedMax,crate::drift::DRIFT_DOMAIN,"ArgMaxWithNonFinite",1,
    inputs [x], optional [], outputs [output,index], optional [], attributes []);

// The final subgroup reads one partial buffer and writes two outputs.
pub(super) fn supports_pair(info: &ffi::NxrtDriftDeviceInfo, subgroup: bool) -> bool {
    subgroup && crate::drift::builder::supports_x(info, 32) && info.max_buffer_arguments >= 3
}

#[test]
fn paired_reduction_requires_one_full_subgroup_and_three_buffers() {
    let mut info = ffi::NxrtDriftDeviceInfo {
        capabilities: u64::from(ffi::NXRT_DRIFT_FFI_SUBGROUP_32),
        subgroup_width: 32,
        max_threads_per_group: 32,
        max_group_size: [32, 1, 1],
        max_workgroup_bytes: 0,
        max_buffer_arguments: 3,
    };
    assert!(supports_pair(&info, true));
    assert!(!supports_pair(&info, false));
    info.max_group_size[0] = 31;
    assert!(!supports_pair(&info, true));
    info.max_group_size[0] = 32;
    info.max_threads_per_group = 31;
    assert!(!supports_pair(&info, true));
    info.max_threads_per_group = 32;
    info.max_buffer_arguments = 2;
    assert!(!supports_pair(&info, true));
}

pub(super) struct CheckedRows;
impl KernelSpec for CheckedRows {
    type Op<'g> = CheckedMax;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] = Rows::PORT_LAYOUT;
    fn admits(&self, op: &CheckedMax, g: &Graph) -> bool {
        cfg!(target_endian = "little")
            && Rows.admits(
                &AnyNonFinite {
                    x: op.x,
                    output: op.output,
                },
                g,
            )
            && g.try_value(op.index).is_some_and(|v| {
                v.dtype() == DataType::Int64 && v.shape() == g.value(op.output).shape()
            })
            && tensor(g, op.index).is_ok_and(|t| t.shape()[2] <= 256)
    }
}

pub(super) fn paired(g: &Graph, check: &AnyNonFinite) -> Option<(NodeId, CheckedMax)> {
    let x = check.x;
    g.consumers(x).iter().find_map(|&id| {
        let node = g.node(id);
        if node.op_type != "ArgMax" || !node.overload.is_empty() || node.has_runtime_artifact() {
            return None;
        }
        let reduction = crate::arg_reduce::ArgReduction::parse(
            node,
            g.effective_opset(node)?,
            &[logical_shape(g, x).ok()?],
        )?;
        let op = CheckedMax {
            x,
            output: check.output,
            index: node.outputs()[0]?,
        };
        (reduction.first_row_max(&logical_shape(g, op.index).ok()?)
            && CheckedRows.admits(&op, g)
            && nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(g, &op.into_node()))
        .then_some((id, op))
    })
}

pub(super) fn recognize(
    g: &Graph,
    m: &nxrt_ir::pattern::Match<'_>,
) -> Option<(NodeId, AnyNonFinite)> {
    if !no_artifacts_or_overload(g, m) {
        return None;
    }
    let value = |name| capture_value(m, name).ok();
    let op = AnyNonFinite {
        x: value("x")?,
        output: value("output")?,
    };
    if !Rows.admits(&op, g)
        || !nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(g, &op.into_node())
    {
        return None;
    }
    let limit = value("limit")?;
    let axes = value("axes")?;
    let WeightRef::Inline(data) = g.initializers().get(&limit)? else {
        return None;
    };
    if !g.is_constant_initializer(limit)
        || !g.is_constant_initializer(axes)
        || g.value(limit).dtype() != DataType::Float32
        || data.dtype != DataType::Float32
        || !(data.dims.is_empty() || data.dims == [1])
        || data.dims != logical_shape(g, limit).ok()?
        || data.data.as_ref() != f32::MAX.to_le_bytes().as_slice()
        || g.value(axes).dtype() != DataType::Int64
        || logical_shape(g, axes).ok()? != [1]
    {
        return None;
    }
    let root = capture_node(m, "output").ok()?;
    if constant_i64(g, g.node(root), 1).ok()? != [-1] {
        return None;
    }
    for &id in m.nodes() {
        let n = g.node(id);
        if !n.is_default_domain() || g.effective_opset(n)? < 18 {
            return None;
        }
        match n.op_type.as_str() {
            "Cast" if n.attributes.len() == 1 && n.attr("to")?.as_int() == Some(1) => (),
            "ReduceMax"
                if n.attributes.is_empty()
                    || (n.attributes.len() == 1 && n.attr("keepdims")?.as_int() == Some(1)) => {}
            "Abs" | "LessOrEqual" | "Not" if n.attributes.is_empty() => (),
            _ => return None,
        }
    }
    for (name, dtype) in [
        ("magnitude", DataType::Float32),
        ("finite", DataType::Bool),
        ("invalid", DataType::Bool),
        ("mask", DataType::Float32),
    ] {
        let v = g.value(value(name)?);
        if v.dtype() != dtype || v.shape() != g.value(op.x).shape() {
            return None;
        }
    }
    Some((root, op))
}

pub(super) fn emit(
    builder: &mut Builder,
    x: &Value,
    target: Tensor,
    parallel: bool,
) -> Result<Value> {
    let [1, 1, rows, columns] = x.shape() else {
        return Err(invalid("invalid finite check layout"));
    };
    if target.shape() != [1, 1, rows, 1] || columns % 256 != 0 {
        return Err(invalid(
            "finite check requires whole tiles and one output per row",
        ));
    }
    let tiles = columns / 256;
    let threads = if parallel { 32 } else { 1 };
    let reduce = if parallel {
        "flag = ucl::SubGroupReduceAdd(flag);"
    } else {
        ""
    };
    // Absolute IEEE-754 bit patterns are ordered as unsigned integers.
    // Both infinities and every NaN payload compare above the finite range.
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  int tile = ucl::GetGroupId<1>();
  int row = ucl::GetGroupId<2>();
  uint bits = 0u;
  for (int s = lane; s < 64; s += {threads}) {{
    float4 v = args.x.Read(row, 0, tile * 64 + s);
    uint a = ucl::Reinterpret<float, uint>(v.x) & 0x7fffffffu;
    uint b = ucl::Reinterpret<float, uint>(v.y) & 0x7fffffffu;
    uint c = ucl::Reinterpret<float, uint>(v.z) & 0x7fffffffu;
    uint d = ucl::Reinterpret<float, uint>(v.w) & 0x7fffffffu;
    bits = max(bits, max(max(a,b),max(c,d)));
  }}
  float flag = bits >= 0x7f800000u ? 1.0f : 0.0f;
  {reduce}
  if (lane == 0) args.partial.Write(ucl::Init<float4>(min(flag, 1.0f)), tile, row, 0);
}}
"#
    );
    // SAFETY: One workgroup owns a full 256-element tile and writes a single flag.
    let out = unsafe {
        builder.shader(
            &source,
            &[(c"x", x)],
            &[(c"partial", Tensor::new([1, rows, tiles, 1], Scalar::F32)?)],
            Some([threads, tiles as u32, rows as u32]),
            Some([threads, 1, 1]),
        )?
    };
    let reduced = builder.reduce(crate::drift::builder::Reduction::Max, &out[0], 4)?;
    builder.reshape(&reduced, target.shape())
}

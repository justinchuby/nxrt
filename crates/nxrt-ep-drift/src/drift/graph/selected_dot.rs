//! One FP32 dot per selected BF16 table row. Keep indices checked even
//! when the upstream operation usually produces in-range row numbers.
use super::*;
use nxrt_ep_api::registry::KernelSpec;

pub(super) static PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(table, indices, x, axes) => {
        rows = Gather(table, indices)
        wide = Cast(rows)
        products = Mul(wide, x)
        output = ReduceSum(products, axes)
        return output
    }",
    )
});

nxrt_ir::define_operator!(pub(super) SelectedRowDot,crate::drift::DRIFT_DOMAIN,"SelectedRowDot",1,
    inputs [table, indices, x], optional [], outputs [output], optional [], attributes []);

pub(super) struct Rows;
impl KernelSpec for Rows {
    type Op<'g> = SelectedRowDot;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &SelectedRowDot, g: &Graph) -> bool {
        geometry(g, op).is_some()
    }
}

fn geometry(g: &Graph, op: &SelectedRowDot) -> Option<(usize, usize, usize)> {
    for (id, dtype) in [
        (op.table, DataType::BFloat16),
        (op.indices, DataType::Int64),
        (op.x, DataType::Float32),
        (op.output, DataType::Float32),
    ] {
        if g.try_value(id)?.dtype() != dtype {
            return None;
        }
    }
    let [rows, k] = *logical_shape(g, op.table).ok()?.as_slice() else {
        return None;
    };
    let shape = logical_shape(g, op.indices).ok()?;
    let (&count, prefix) = shape.split_last()?;
    let x = logical_shape(g, op.x).ok()?;
    let (&width, outer) = x.split_last()?;
    (cfg!(target_endian = "little")
        && rows > 0
        && k >= 256
        && k % 8 == 0
        && k == width
        && count >= 4
        && count % 4 == 0
        && count / 4 <= 65_535
        && prefix.iter().chain(outer).all(|&d| d == 1)
        && x.len() <= shape.len() + 1
        && shape == logical_shape(g, op.output).ok()?
        && rows.max(count).checked_mul(k)? <= i32::MAX as usize
        && tensor(g, op.output).ok()?.shape() == [1, 1, 1, count as i32])
    .then_some((rows, k, count))
}

pub(super) fn recognize(
    g: &Graph,
    m: &nxrt_ir::pattern::Match<'_>,
) -> Option<(NodeId, SelectedRowDot)> {
    if !no_artifacts_or_overload(g, m) {
        return None;
    }
    let value = |name| capture_value(m, name).ok();
    let op = SelectedRowDot {
        table: value("table")?,
        indices: value("indices")?,
        x: value("x")?,
        output: value("output")?,
    };
    let (_, k, _) = geometry(g, &op)?;
    if !nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(g, &op.into_node()) {
        return None;
    }
    let mut expected = logical_shape(g, op.indices).ok()?;
    expected.push(k);
    for (key, dtype) in [
        ("rows", DataType::BFloat16),
        ("wide", DataType::Float32),
        ("products", DataType::Float32),
    ] {
        let id = value(key)?;
        if g.value(id).dtype() != dtype || logical_shape(g, id).ok()? != expected {
            return None;
        }
    }
    let root = capture_node(m, "output").ok()?;
    let axes = value("axes")?;
    if !g.is_constant_initializer(axes)
        || g.value(axes).dtype() != DataType::Int64
        || logical_shape(g, axes).ok()? != [1]
    {
        return None;
    }
    let [axis] = *constant_i64(g, g.node(root), 1).ok()?.as_slice() else {
        return None;
    };
    if axis != -1 && axis != expected.len() as i64 - 1 {
        return None;
    }
    for &id in m.nodes() {
        let n = g.node(id);
        if !n.is_default_domain() || g.effective_opset(n)? < 13 {
            return None;
        }
        match n.op_type.as_str() {
            "Gather"
                if n.attributes.is_empty()
                    || (n.attributes.len() == 1 && n.attr("axis")?.as_int() == Some(0)) => {}
            "Cast" if n.attributes.len() == 1 && n.attr("to")?.as_int() == Some(1) => {}
            "Mul" if n.attributes.is_empty() => {}
            "ReduceSum" if n.attributes.len() == 1 && n.attr("keepdims")?.as_int() == Some(0) => {}
            _ => return None,
        }
    }
    Some((root, op))
}

pub(super) fn supports(info: &ffi::NxrtDriftDeviceInfo, subgroup: bool) -> bool {
    subgroup && crate::drift::builder::supports_x(info, 32) && info.max_buffer_arguments >= 5
}

pub(super) fn emit(
    g: &Graph,
    op: SelectedRowDot,
    builder: &mut Builder,
    values: &mut HashMap<ValueId, Value>,
    parallel: bool,
) -> Result<Value> {
    let (rows, k, count) =
        geometry(g, &op).ok_or_else(|| invalid("invalid selected row dot geometry"))?;
    let [table, indices, x] =
        [op.table, op.indices, op.x].map(|v| bind_value(g, builder, values, v));
    let table = table?.storage_view()?;
    if table.shape() != [1, 1, 1, (rows * k / 2) as i32] {
        return Err(invalid(
            "selected row dot requires flat packed BF16 storage",
        ));
    }
    let indices = builder.reshape(&indices?, [1, 1, 1, (count * 2) as i32])?;
    let x = builder.reshape(&x?, [1, 1, 1, k as i32])?;
    let slices = k / 8;
    let groups = (count / 4) as u32;
    let threads = if parallel { 32 } else { 1 };
    let reduce = if parallel {
        "total = ucl::SubGroupReduceAdd(total);"
    } else {
        ""
    };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  int group = ucl::GetGroupId<1>();
  float4 result = ucl::Init<float4>(0.0f);
  float failed = 0.0f;
  for (int j = 0; j < 4; ++j) {{
    int4 pair = args.indices.Read(0, 0, group * 2 + j / 2);
    int slot = (j & 1) * 2;
    int index = pair[slot];
    bool valid = pair[slot + 1] == (index < 0 ? -1 : 0) &&
        index >= -{rows} && index < {rows};
    if (valid && index < 0) index += {rows};
    float total = 0.0f;
    if (valid) {{
      for (int s = lane; s < {slices}; s += {threads}) {{
        int4 words = args.table.Read(0, 0, index * {slices} + s);
        float4 lo, hi;
        for (int i = 0; i < 4; ++i) {{
          uint word = ucl::Reinterpret<int, uint>(words[i]);
          float a = ucl::Reinterpret<uint, float>(word << 16u);
          float b = ucl::Reinterpret<uint, float>(word & 0xffff0000u);
          if (i < 2) {{ lo[2*i] = a; lo[2*i+1] = b; }}
          else {{ hi[2*i-4] = a; hi[2*i-3] = b; }}
        }}
        total += dot(lo, args.x.Read(0, 0, s * 2)) + dot(hi, args.x.Read(0, 0, s * 2 + 1));
      }}
    }} else {{
      failed = 1.0f;
    }}
    {reduce}
    result[j] = total;
  }}
  if (lane == 0) {{
    args.output.Write(result, 0, 0, group);
    args.failed.Write(ucl::Init<float4>(failed), group, 0, 0);
  }}
}}
"#
    );
    // SAFETY: each group writes one complete four-score slice and a status.
    // Both words of each signed row index are checked before addressing the table.
    let out = unsafe {
        builder.shader(
            &source,
            &[(c"table", &table), (c"indices", &indices), (c"x", &x)],
            &[
                (c"output", tensor(g, op.output)?),
                (
                    c"failed",
                    Tensor::new([1, 1, groups as i32, 1], Scalar::F32)?,
                ),
            ],
            Some([threads, groups, 1]),
            Some([threads, 1, 1]),
        )
    }?;
    values.insert(op.output, out[0].clone());
    builder.reduce(crate::drift::builder::Reduction::Max, &out[1], 1 << 2)
}

#[cfg(test)]
pub(super) fn fixture(axis: i64, shared: bool) -> Graph {
    use nxrt_ir::{Node, TensorData, WeightRef, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let table = g.create_value(DataType::BFloat16, static_shape([7, 264]));
    let indices = g.create_value(DataType::Int64, static_shape([1, 1, 8]));
    let x = g.create_value(DataType::Float32, static_shape([1, 1, 1, 264]));
    let rows = g.create_value(DataType::BFloat16, static_shape([1, 1, 8, 264]));
    let [wide, products] =
        [0, 1].map(|_| g.create_value(DataType::Float32, static_shape([1, 1, 8, 264])));
    let y = g.create_value(DataType::Float32, static_shape([1, 1, 8]));
    let axes = g.create_value(DataType::Int64, static_shape([1]));
    g.set_initializer(
        axes,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], axis.to_le_bytes().to_vec()).into(),
        ),
    );
    for id in [table, indices, x] {
        g.add_input(id);
    }
    g.add_output(y);
    if shared {
        g.add_output(wide);
    }
    for (op, inputs, out, attr) in [
        ("Gather", vec![table, indices], rows, Some(("axis", 0))),
        ("Cast", vec![rows], wide, Some(("to", 1))),
        ("Mul", vec![wide, x], products, None),
        ("ReduceSum", vec![products, axes], y, Some(("keepdims", 0))),
    ] {
        let mut n = Node::new(
            NodeId(0),
            op,
            inputs.into_iter().map(Some).collect(),
            vec![out],
        );
        if let Some((key, val)) = attr {
            n.attributes
                .insert(key.into(), nxrt_ir::Attribute::Int(val));
        }
        g.insert_node(n);
    }

    g
}

#[test]
fn selected_dot_requires_closed_last_axis_reduction() {
    for (axis, shared, expected) in [
        (-1, false, true),
        (3, false, true),
        (0, false, false),
        (-1, true, false),
    ] {
        let graph = fixture(axis, shared);
        let matcher = MatchSession::new(&graph).unwrap();
        let matches = matcher.find_matches(&PATTERN, closed_options()).unwrap();
        assert_eq!(
            matches.iter().any(|m| recognize(&graph, m).is_some()),
            expected
        );
    }
}

#[test]
fn selected_dot_needs_one_full_subgroup_and_five_buffers() {
    let mut info = ffi::NxrtDriftDeviceInfo {
        capabilities: u64::from(ffi::NXRT_DRIFT_FFI_SUBGROUP_32),
        subgroup_width: 32,
        max_threads_per_group: 32,
        max_group_size: [32, 1, 1],
        max_workgroup_bytes: 0,
        max_buffer_arguments: 5,
    };
    assert!(supports(&info, true));
    assert!(!supports(&info, false));
    info.max_group_size[0] = 31;
    assert!(!supports(&info, true));
    info.max_group_size[0] = 32;
    info.max_buffer_arguments = 4;
    assert!(!supports(&info, true));
}

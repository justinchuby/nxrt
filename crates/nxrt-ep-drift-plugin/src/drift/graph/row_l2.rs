//! Private last-axis L2 normalization with scalar epsilon.
use super::*;

pub(super) static PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(x, axes, epsilon) => {
        sum = ReduceSumSquare(x, axes)
        shifted = Add(sum, epsilon)
        norm = Sqrt(shifted)
        out = Div(x, norm)
        return out
    }",
    )
});

pub(super) struct RowNorm {
    pub input: ValueId,
    pub epsilon: ValueId,
    pub output: ValueId,
    rows: i32,
}

impl RowNorm {
    pub fn recognize(graph: &Graph, matched: &nxrt_ir::pattern::Match<'_>) -> Option<Self> {
        let sum = capture_node(matched, "sum").ok()?;
        let reduction = graph.node(sum);
        if !no_artifacts_or_overload(graph, matched)
            || !matched.nodes().iter().all(|&id| {
                let n = graph.node(id);
                n.is_default_domain()
                    && graph.effective_opset(n).is_some_and(|v| v >= 18)
                    && (id == sum || n.attributes.is_empty())
                    && n.output_values()
                        .all(|v| graph.value(v).dtype() == DataType::Float32)
            })
            || !reduction
                .attributes
                .iter()
                .all(|(k, v)| k == "keepdims" && v.as_int() == Some(1))
        {
            return None;
        }
        let get = |name| capture_value(matched, name).ok();
        let input = get("x")?;
        let epsilon = get("epsilon")?;
        let output = get("out")?;
        let shape = logical_shape(graph, input).ok()?;
        let (&channels, leading) = shape.split_last()?;
        // One 32-lane subgroup loads a complete row of float4 vectors.
        let [axis] = *constant_i64(graph, reduction, 1).ok()?.as_slice() else {
            return None;
        };
        if channels != 4 * 32
            || (axis != -1 && axis != leading.len() as i64)
            || graph.value(input).dtype() != DataType::Float32
            || graph.value(epsilon).dtype() != DataType::Float32
            || !matches!(logical_shape(graph, epsilon).ok()?.as_slice(), [] | [1])
            || logical_shape(graph, output).ok()? != shape
        {
            return None;
        }
        let mut reduced = leading.to_vec();
        reduced.push(1);
        for name in ["sum", "shifted", "norm"] {
            if logical_shape(graph, get(name)?).ok()? != reduced {
                return None;
            }
        }
        let rows =
            i32::try_from(leading.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?).ok()?;
        rows.checked_mul(32)?;
        Some(Self {
            input,
            epsilon,
            output,
            rows,
        })
    }

    pub fn emit(
        &self,
        builder: &mut Builder,
        input: &Value,
        epsilon: &Value,
        target: Tensor,
    ) -> Result<Value> {
        let flat = [1, 1, self.rows, 128];
        let x = builder.reshape(input, flat)?;
        let out = Tensor::new(flat, Scalar::F32)?;
        // SAFETY: every group owns one row. The scalar epsilon is shared across all rows.
        let result = unsafe {
            builder.shader(
                SHADER,
                &[(c"x", &x), (c"epsilon", epsilon)],
                &[(c"output", out)],
                Some([self.rows as u32 * 32, 1, 1]),
                Some([32, 1, 1]),
            )
        }?;
        builder.reshape(
            &result.into_iter().next().expect("one normalized output"),
            target.shape(),
        )
    }
}

const SHADER: &str = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetLocalId<0>();
  int row = ucl::GetGroupId<0>();
  float4 x = args.x.Read(row, 0, slice);
  float4 sq = x * x;
  float sum = ucl::SubGroupReduceAdd(sq.x + sq.y + sq.z + sq.w);
  float denom = sqrt(sum + args.epsilon.Read(0, 0, 0).x);
  args.output.Write(x / ucl::Init<float4>(denom), row, 0, slice);
}
"#;

#[cfg(test)]
fn norm_graph(width: usize, axis: i64, expose_sum: bool) -> Graph {
    use nxrt_ir::{TensorData, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_value(DataType::Float32, static_shape([2, 3, 4, width]));
    let axes = graph.create_value(DataType::Int64, static_shape([1]));
    graph.set_initializer(
        axes,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], axis.to_le_bytes().to_vec()).into(),
        ),
    );
    let y = graph.create_value(DataType::Float32, static_shape([2, 3, 4, 1]));
    let epsilon = graph.create_value(DataType::Float32, static_shape([]));
    let shifted = graph.create_value(DataType::Float32, static_shape([2, 3, 4, 1]));
    let norm = graph.create_value(DataType::Float32, static_shape([2, 3, 4, 1]));
    let out = graph.create_value(DataType::Float32, static_shape([2, 3, 4, width]));
    graph.set_inputs(vec![x, epsilon]);
    graph.set_outputs(if expose_sum { vec![out, y] } else { vec![out] });
    graph.insert_node(Node::new(
        NodeId(0),
        "ReduceSumSquare",
        vec![Some(x), Some(axes)],
        vec![y],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(y), Some(epsilon)],
        vec![shifted],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Sqrt",
        vec![Some(shifted)],
        vec![norm],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Div",
        vec![Some(x), Some(norm)],
        vec![out],
    ));
    graph
}

#[test]
fn only_private_last_axis_rows_fit_a_subgroup() {
    let recognizes = |g: &Graph| {
        let matcher = MatchSession::new(g).unwrap();
        matcher
            .find_matches(&PATTERN, closed_options())
            .unwrap()
            .into_iter()
            .any(|m| RowNorm::recognize(g, &m).is_some())
    };
    assert!(recognizes(&norm_graph(128, -1, false)));
    assert!(recognizes(&norm_graph(128, 3, false)));
    assert!(!recognizes(&norm_graph(128, -1, true)));
    assert!(!recognizes(&norm_graph(127, -1, false)));
    assert!(!recognizes(&norm_graph(128, 2, false)));
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_row_l2_keeps_batches_and_rows_separate() -> anyhow::Result<()> {
    let graph = norm_graph(128, -1, false);
    let mut data: Vec<_> = (0..24 * 128)
        .map(|i| (i / 128 + i % 7) as f32 - 10.)
        .collect();
    data[..128].fill(0.);
    let actual = run_static_metal(&graph, &[&data, &[0.25]])?;
    for (src, dst) in data.chunks_exact(128).zip(actual.chunks_exact(128)) {
        let denom = (src.iter().map(|v| v * v).sum::<f32>() + 0.25).sqrt();
        for (x, y) in src.iter().zip(dst) {
            assert!((x / denom - y).abs() < 1e-6);
        }
    }
    Ok(())
}

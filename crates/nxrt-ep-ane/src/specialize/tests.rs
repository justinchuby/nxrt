use super::*;
use nxrt_ir::TensorData;
use nxrt_ir::{Attribute, NodeId, static_shape};

fn weight<T: bytemuck::Pod>(
    g: &mut Graph,
    dtype: DataType,
    shape: &[usize],
    data: &[T],
) -> ValueId {
    let id = g.create_value(dtype, static_shape(shape.iter().copied()));
    g.set_initializer(
        id,
        WeightRef::Inline(
            TensorData::from_raw(dtype, shape.to_vec(), bytemuck::cast_slice(data).to_vec()).into(),
        ),
    );
    id
}
fn op(
    g: &mut Graph,
    kind: &str,
    args: &[ValueId],
    shape: &[usize],
    attrs: &[(&str, Attribute)],
) -> ValueId {
    let y = g.create_value(DataType::Float32, static_shape(shape.iter().copied()));
    let mut n = Node::new(
        NodeId(0),
        kind,
        args.iter().copied().map(Some).collect(),
        vec![y],
    );
    for (name, a) in attrs {
        n.attributes.insert((*name).into(), a.clone());
    }
    g.insert_node(n);
    y
}

use Upsample::{Spatial, Temporal, Width};

fn visibility_graph(dtype: DataType) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let q = g.create_value(DataType::Float32, static_shape([1, 2, 2, 8]));
    let [k, v] =
        std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1, 1, 3, 8])));
    let raw = g.create_value(dtype, static_shape([1, 2, 3]));
    g.set_inputs(vec![q, k, v, raw]);
    let axes = weight(&mut g, DataType::Int64, &[1], &[1i64]);
    let mask = g.create_value(dtype, static_shape([1, 1, 2, 3]));
    g.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(raw), Some(axes)],
        vec![mask],
    ));
    let y = op(&mut g, "Attention", &[q, k, v, mask], &[1, 2, 2, 8], &[]);
    g.add_output(y);
    g
}

fn wide_grouped_attention(width: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [q, k, v] = [4, 2, 2].map(|heads| {
        let id = g.create_value(DataType::Float32, static_shape([1, heads, 8, width]));
        g.add_input(id);
        id
    });
    let out = op(&mut g, "Attention", &[q, k, v], &[1, 4, 8, width], &[]);
    g.add_output(out);
    g
}

fn run_native(g: Graph, data: &[&[f32]]) -> Vec<Vec<f32>> {
    run_native_inputs(g, data, None)
}

fn run_native_inputs(g: Graph, data: &[&[f32]], typed: Option<&[u8]>) -> Vec<Vec<f32>> {
    run_native_policy(g, data, typed, GroupNorm::Strict)
}
impl From<GroupNorm> for Normalization {
    fn from(group: GroupNorm) -> Self {
        Self {
            group,
            ..Default::default()
        }
    }
}
impl GroupNorm {
    fn plan(self, g: &Graph) -> nxrt_ep_api::Result<lower::Plan> {
        Normalization::from(self).plan(g)
    }
}
fn run_native_policy(
    g: Graph,
    data: &[&[f32]],
    typed: Option<&[u8]>,
    normalization: impl Into<Normalization>,
) -> Vec<Vec<f32>> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DeviceId, compute_contiguous_strides};
    assert_eq!(data.len() + usize::from(typed.is_some()), g.inputs().len());
    let k = crate::AneExecutionProvider {
        allow_fp16_compute: true,
        normalization: normalization.into(),
        ..Default::default()
    }
    .compile_fp32_with_fp16_compute(&g)
    .unwrap();
    let layout = |&id| {
        let d = dims(&g, id).unwrap();
        let s = compute_contiguous_strides(&d).unwrap();
        (d, s)
    };
    let feeds = g.inputs().iter().map(layout).collect::<Vec<_>>();
    let dst = g.outputs().iter().map(layout).collect::<Vec<_>>();
    let mut inputs = feeds
        .iter()
        .zip(data)
        .map(|((d, s), x)| {
            assert_eq!(d.iter().product::<usize>(), x.len());
            TensorView::new(
                DevicePtr(x.as_ptr().cast()),
                DataType::Float32,
                d,
                s,
                DeviceId::cpu(),
            )
        })
        .collect::<Vec<_>>();
    if let Some(bytes) = typed {
        let dtype = g.value(*g.inputs().last().unwrap()).dtype();
        let (d, s) = feeds.last().unwrap();
        assert_eq!(d.iter().product::<usize>() * dtype.byte_size(), bytes.len());
        inputs.push(TensorView::new(
            DevicePtr(bytes.as_ptr().cast()),
            dtype,
            d,
            s,
            DeviceId::cpu(),
        ));
    }
    let mut out = dst
        .iter()
        .map(|(d, _)| vec![0f32; d.iter().product()])
        .collect::<Vec<_>>();
    let mut outputs = dst
        .iter()
        .zip(&mut out)
        .map(|((d, s), x)| {
            TensorMut::new(
                DevicePtrMut(x.as_mut_ptr().cast()),
                DataType::Float32,
                d,
                s,
                DeviceId::cpu(),
            )
        })
        .collect::<Vec<_>>();
    k.execute(&inputs, &mut outputs).unwrap();
    out
}

fn rotary_graph(adjacent: bool, packed: bool, first: i64) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = if packed {
        vec![1, 4, 32]
    } else {
        vec![1, 2, 4, 16]
    };
    let f = DataType::Float32;
    let x = g.create_value(f, static_shape(shape.iter().copied()));
    g.add_input(x);
    let positions = weight(&mut g, DataType::Int64, &[1, 4], &[first, 0, 1, -1]);
    let [cos, sin] = [[1., 0., -1.], [0., 1., 0.]].map(|rows: [f32; 3]| {
        let data = rows.into_iter().flat_map(|v| [v; 4]).collect::<Vec<_>>();
        let table = weight(&mut g, f, &[3, 4], &data);
        op(&mut g, "Gather", &[table, positions], &[1, 4, 4], &[])
    });
    let out = op(
        &mut g,
        "RotaryEmbedding",
        &[x, cos, sin],
        &shape,
        &[
            ("num_heads", Attribute::Int(if packed { 2 } else { 0 })),
            ("rotary_embedding_dim", Attribute::Int(8)),
            ("interleaved", Attribute::Int(adjacent.into())),
        ],
    );
    g.add_output(out);
    g
}

fn prefix_attention(lengths: &[i64], expand: bool) -> Graph {
    prefix_attention_shape(lengths, expand, 2, 4)
}

fn prefix_attention_shape(lengths: &[i64], expand: bool, queries: usize, keys: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let batch = lengths.len();
    let [q, k, v] = [queries, keys, keys].map(|rows| {
        let x = g.create_value(DataType::Float32, static_shape([batch, 1, rows, 8]));
        g.add_input(x);
        x
    });
    let ids = if expand {
        let scalar = weight(&mut g, DataType::Int64, &[], &lengths[..1]);
        let shape = weight(&mut g, DataType::Int64, &[1], &[batch as i64]);
        let y = op(&mut g, "Expand", &[scalar, shape], &[batch], &[]);
        g.value_mut(y).set_dtype(DataType::Int64);
        y
    } else {
        weight(&mut g, DataType::Int64, &[batch], lengths)
    };
    let out = g.create_value(DataType::Float32, static_shape([batch, 1, queries, 8]));
    let mut n = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), None, None, None, Some(ids)],
        vec![out],
    );
    n.attributes.insert("is_causal".into(), Attribute::Int(1));
    g.insert_node(n);
    g.add_output(out);
    g
}

fn window_attention(
    version: u64,
    len: usize,
    keys: usize,
    left: i64,
    right: i64,
    causal: bool,
) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", version);
    let args = [[1, len, 16], [1, keys, 8], [1, keys, 8]].map(|dims| {
        let id = g.create_value(DataType::Float32, static_shape(dims));
        g.add_input(id);
        id
    });
    let mut attrs = vec![
        ("q_num_heads", Attribute::Int(2)),
        ("kv_num_heads", Attribute::Int(1)),
        ("left_window_size", Attribute::Int(left)),
        ("right_window_size", Attribute::Int(right)),
    ];
    if causal {
        attrs.push(("is_causal", Attribute::Int(1)));
    }
    let y = op(&mut g, "Attention", &args, &[1, len, 16], &attrs);
    g.add_output(y);
    g
}

fn cross_attention(dtype: DataType) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 4, 64]));
    g.add_input(x);
    let q = g.create_value(dtype, static_shape([1, 4, 64]));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![q]);
    cast.attributes
        .insert("to".into(), Attribute::Int(dtype.to_onnx().into()));
    g.insert_node(cast);
    let encode = |v| half_bits(dtype, v);
    let k = weight(&mut g, dtype, &[1, 8, 32], &[0u16; 256]);
    let values = (0..256)
        .map(|j| encode((j % 32) as f32 / 32. + (j / 32) as f32 / 8.))
        .collect::<Vec<_>>();
    let v = weight(&mut g, dtype, &[1, 8, 32], &values);
    let y = g.create_value(dtype, static_shape([1, 4, 64]));
    let mut n = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v)],
        vec![y],
    );
    n.attributes.insert("q_num_heads".into(), Attribute::Int(4));
    n.attributes
        .insert("kv_num_heads".into(), Attribute::Int(2));
    n.attributes.insert("softcap".into(), Attribute::Float(0.));
    g.insert_node(n);
    let out = op(
        &mut g,
        "Cast",
        &[y],
        &[1, 4, 64],
        &[("to", Attribute::Int(1))],
    );
    g.add_output(out);
    g
}

fn recurrence(seq: usize, mode: &str) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let f = DataType::Float32;
    let mut inputs = Vec::new();
    for (i, shape) in [
        vec![1, seq, 32],
        vec![1, seq, 32],
        vec![1, seq, 16],
        vec![1, 2, 16, 8],
        vec![1, seq, 2],
        vec![1, seq, 2],
    ]
    .into_iter()
    .enumerate()
    {
        if (i == 4 && !mode.contains("gated")) || (i == 5 && !mode.contains("delta")) {
            inputs.push(None);
            continue;
        }
        let v = g.create_value(f, static_shape(shape));
        g.add_input(v);
        inputs.push(Some(v));
    }
    let y = g.create_value(f, static_shape([1, seq, 16]));
    let state = g.create_value(f, static_shape([1, 2, 16, 8]));
    let mut n = Node::new(NodeId(0), "LinearAttention", inputs, vec![y, state]);
    for key in ["q_num_heads", "kv_num_heads"] {
        n.attributes.insert(key.into(), Attribute::Int(2));
    }
    n.attributes.insert(
        "update_rule".into(),
        Attribute::String(mode.as_bytes().to_vec()),
    );
    g.insert_node(n);
    g.set_outputs(vec![y, state]);
    g
}

fn reverse_softplus(indices: &[i64]) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 4]));
    g.add_input(x);
    let idx = weight(&mut g, DataType::Int64, &[4], indices);
    let y = op(
        &mut g,
        "Gather",
        &[x, idx],
        &[1, 4],
        &[("axis", Attribute::Int(-1))],
    );
    let z = op(&mut g, "Softplus", &[y], &[1, 4], &[]);
    g.set_outputs(vec![z]);
    g
}

fn residual_norm(shared: bool, width: usize) -> (Graph, ValueId, Vec<ValueId>) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = [1, 1, 4, width];
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let mut weights = vec![];
    let mut conv = |g: &mut Graph, x, factor: f32, offset: f32| {
        let w = weight(g, DataType::Float32, &[1, 1, 1, 1], &[factor]);
        let b = weight(g, DataType::Float32, &[1], &[offset]);
        weights.extend([w, b]);
        op(g, "Conv", &[x, w, b], &shape, &[])
    };
    let first = conv(&mut g, x, 512., 256.);
    let next = conv(&mut g, first, 2., 1024.);
    let other = conv(&mut g, x, 128., -512.);
    let sum = op(&mut g, "Add", &[next, other], &shape, &[]);
    let scale = if shared {
        weights[1]
    } else {
        weight(&mut g, DataType::Float32, &[1], &[1f32])
    };
    let bias = weight(&mut g, DataType::Float32, &[1], &[0f32]);
    let y = op(
        &mut g,
        "GroupNormalization",
        &[sum, scale, bias],
        &shape,
        &[("num_groups", Attribute::Int(1))],
    );
    g.add_output(y);
    (g, first, weights)
}

fn image_group_norm() -> Graph {
    image_group_norm_shape([1, 8, 4, 6])
}

fn image_group_norm_shape(shape: [usize; 4]) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape(shape));
    g.add_input(x);
    let scale = weight(
        &mut g,
        DataType::Float32,
        &[8],
        &[1f32, 2., 1., 2., 1., 2., 1., 2.],
    );
    let bias = weight(
        &mut g,
        DataType::Float32,
        &[8],
        &[0f32, 1., 0., 1., 0., 1., 0., 1.],
    );
    let y = op(
        &mut g,
        "GroupNormalization",
        &[x, scale, bias],
        &shape,
        &[("num_groups", Attribute::Int(4))],
    );
    g.add_output(y);
    g
}

// Lift the reference's state tensors into one opaque input and successor.
// Only the test author knows the original tensor slots.
fn bundle_source(
    mut g: Graph,
    links: &[(usize, usize)],
) -> Result<nxrt_ir::state::NativeStateGraph> {
    use nxrt_ir::state::{self, BundleField, BundleSpec};
    g.ir_version = Some(14);
    g.set_opset_import(state::DOMAIN, state::VERSION);
    let [prior, next] = ["prior", "next"].map(|name| {
        let id = g.create_named_value(name, DataType::Float32, vec![]);
        g.value_mut(id)
            .set_declared_type(Some(state::bundle_type()));
        id
    });
    let mut read = Vec::new();
    let mut write = vec![Some(prior)];
    let mut fields = Vec::new();
    for &(i, o) in links {
        let id = g.inputs()[i];
        read.push(id);
        write.push(Some(g.outputs()[o]));
        fields.push(BundleField {
            name: format!("field_{i}"),
            dtype: g.value(id).dtype(),
            shape: g.value(id).tensor_shape().unwrap().clone(),
        });
    }
    let spec = BundleSpec {
        schema: "history.v1".into(),
        fields,
    };
    g.retain_inputs(|id| !read.contains(&id));
    g.retain_outputs(|id| !write.contains(&Some(id)));
    for id in g
        .inputs()
        .iter()
        .chain(g.outputs())
        .copied()
        .collect::<Vec<_>>()
    {
        g.value_mut(id).set_name(Some(format!("tensor_{id:?}")));
    }
    g.add_input(prior);
    g.add_output(next);
    for node in [
        Node::new(NodeId(0), "StateRead", vec![Some(prior)], read),
        Node::new(NodeId(0), "StateReplace", write, vec![next]),
    ] {
        let mut node = node.with_domain(state::DOMAIN);
        node.attributes.extend(spec.attributes());
        g.insert_node(node);
    }
    Ok(state::NativeStateGraph::new(g, &[])?)
}

mod handoff;

mod fp16_pair {
    use super::*;
    use half::f16;
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DataType::Float16, DeviceId};
    pub(super) fn graph(update: &str) -> Result<nxrt_ir::state::NativeStateGraph> {
        shaped(update, &[1, 16])
    }
    pub(super) fn shaped(
        update: &str,
        shape: &[usize],
    ) -> Result<nxrt_ir::state::NativeStateGraph> {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [x, a, b, c, d, y] =
            std::array::from_fn(|_| g.create_value(Float16, static_shape(shape.iter().copied())));
        g.set_inputs(vec![b, x, a]);
        g.set_outputs(vec![c, y, d]);
        for (op, left, right, out) in [("Add", x, a, c), (update, c, b, d), ("Add", x, d, y)] {
            g.insert_node(Node::new(
                NodeId(0),
                op,
                vec![Some(left), Some(right)],
                vec![out],
            ));
        }
        bundle_source(g, &[(2, 0), (0, 2)])
    }
    pub(super) fn view(v: &[f16; 16]) -> TensorView<'_> {
        TensorView::new(
            DevicePtr(v.as_ptr().cast()),
            Float16,
            &[1, 16],
            &[16, 1],
            DeviceId::cpu(),
        )
    }
    pub(super) fn out(v: &mut [f16; 16]) -> TensorMut<'_> {
        TensorMut::new(
            DevicePtrMut(v.as_mut_ptr().cast()),
            Float16,
            &[1, 16],
            &[16, 1],
            DeviceId::cpu(),
        )
    }
    pub(super) fn fill(v: f32) -> [f16; 16] {
        [f16::from_f32(v); 16]
    }
}

fn row_projection(dt: DataType, index: i64) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    let id = weight(&mut g, DataType::Int64, &[1], &[index]);
    let mut selected = |width, data: Vec<f32>| {
        let table = if dt == DataType::Float32 {
            weight(&mut g, dt, &[2, width], &data)
        } else {
            let values = data.iter().map(|&x| half_bits(dt, x)).collect::<Vec<_>>();
            weight(&mut g, dt, &[2, width], &values)
        };
        if dt == DataType::Float32 {
            op(&mut g, "Gather", &[table, id], &[1, width], &[])
        } else {
            widened_embedding(&mut g, table, id, &[1, width]).1
        }
    };
    let w = selected(
        16,
        (0..32).map(|i| f32::from(i >= 16 && i % 5 == 1)).collect(),
    );
    let bias = selected(4, vec![0., 0., 0., 0., 1., 2., 3., 4.]);
    let shape = weight(&mut g, DataType::Int64, &[2], &[4i64, 4]);
    let matrix = op(&mut g, "Reshape", &[w, shape], &[4, 4], &[]);
    let y = op(&mut g, "Gemm", &[x, matrix, bias], &[2, 4], &[]);
    g.add_output(y);
    g
}

mod admission;
mod batching;
mod conditioning;
mod filtering;
mod history;
mod image;
mod normalization;
mod patches;
mod precision;
mod projection_admission;
mod resize;
mod schedule;
mod video;
mod volume;
mod window;

mod video_fixtures;
use video_fixtures::*;

mod signal_fixtures;
use signal_fixtures::*;

mod spatial_fixtures;
use spatial_fixtures::*;

mod mask_fixtures;
use mask_fixtures::*;

mod volume_fixtures;
use volume_fixtures::*;

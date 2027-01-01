use super::*;
use crate::test_support::EnvVarGuard;
use nxrt_ir::{Dim, Node, NodeId, ValueId};

/// Falsifiable guard against re-introducing the parallel-test env race this
/// module was fixed for: every environment mutation in `optimizer.rs` must go
/// through [`EnvVarGuard`] (which serialises on a process-global lock and
/// restores on drop), never a bare `std::env` setter. If a future edit adds a
/// direct `set_var`/`remove_var` here, this test fails at once instead of the
/// flake resurfacing under the parallel harness.
///
/// The needles are assembled from fragments so this assertion never matches
/// itself. Production code in this file only *reads* the environment
/// (`env::var`/`env::var_os`), which is race-free, so a zero-mutation source
/// is the correct invariant.
#[test]
fn optimizer_source_routes_all_env_mutation_through_guard() {
    let src = concat!(
        include_str!("packed.rs"),
        "\n",
        include_str!("activation.rs"),
        "\n",
        include_str!("linear_attention.rs"),
        "\n",
        include_str!("normalization.rs"),
        "\n",
        include_str!("constants.rs"),
        "\n",
        include_str!("nbits_bias.rs"),
        "\n",
        include_str!("projection_norm.rs"),
        "\n",
        include_str!("swiglu.rs"),
        "\n",
        include_str!("qkv.rs"),
        "\n",
        include_str!("constant_select.rs"),
        "\n",
        include_str!("gemm.rs"),
        "\n",
        include_str!("../optimizer.rs"),
        "\n",
        include_str!("tests.rs"),
        "\n",
        include_str!("tests/casts.rs"),
        "\n",
        include_str!("tests/constants.rs"),
        "\n",
        include_str!("tests/residual.rs"),
        "\n",
        include_str!("tests/swiglu.rs"),
        "\n",
        include_str!("tests/source_ablation.rs"),
        "\n",
        include_str!("tests/admission.rs"),
        "\n",
        include_str!("tests/normalization.rs"),
        "\n",
        include_str!("tests/projection.rs"),
        "\n",
        include_str!("gguf_packed_arithmetic_tests.rs"),
        "\n",
        include_str!("half_weight_matmul_tests.rs")
    );
    let set_needle = format!("env::{}", ["set", "_var"].concat());
    let remove_needle = format!("env::{}", ["remove", "_var"].concat());
    assert!(
        !src.contains(&set_needle),
        "found a direct `env::{}` in optimizer.rs; route it through \
             EnvVarGuard (test_support) so it cannot race parallel tests",
        ["set", "_var"].concat()
    );
    assert!(
        !src.contains(&remove_needle),
        "found a direct `env::{}` in optimizer.rs; route it through \
             EnvVarGuard (test_support) so it cannot race parallel tests",
        ["remove", "_var"].concat()
    );
}

fn value(graph: &mut Graph, name: &str, dtype: DataType, width: usize) -> ValueId {
    graph.create_named_value(name, dtype, vec![Dim::Static(1), Dim::Static(width)])
}

/// Build the bf16 residual seam `CudaSkipRmsNormFusion` targets:
/// `Add(a, b) → SimplifiedLayerNormalization(sum, gamma) → Identity → out`,
/// with the residual sum also feeding a second consumer (the next block's
/// residual add) so its rewiring onto the fused node's `sum` output is
/// observable.
fn bf16_skip_seam_graph(hidden: usize, gamma_dtype: DataType) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let a = value(&mut graph, "a", DataType::BFloat16, hidden);
    let b = value(&mut graph, "b", DataType::BFloat16, hidden);
    graph.add_input(a);
    graph.add_input(b);
    let sum = value(&mut graph, "sum", DataType::BFloat16, hidden);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![sum],
    ));

    let gamma = vec1d(&mut graph, "gamma", gamma_dtype, hidden);
    graph.set_initializer(
        gamma,
        WeightRef::Inline(
            TensorData::from_raw(
                gamma_dtype,
                vec![hidden],
                vec![0u8; hidden * gamma_dtype.byte_size()],
            )
            .into(),
        ),
    );
    let normalized = value(&mut graph, "normalized", DataType::BFloat16, hidden);
    let mut norm = Node::new(
        NodeId(0),
        "SimplifiedLayerNormalization",
        vec![Some(sum), Some(gamma)],
        vec![normalized],
    );
    norm.attributes
        .insert("epsilon".into(), Attribute::Float(9.999_999e-7));
    graph.insert_node(norm);

    // Norm output sink.
    let out = value(&mut graph, "out", DataType::BFloat16, hidden);
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(normalized)],
        vec![out],
    ));
    graph.add_output(out);

    // Second consumer of the residual sum (the next block's residual add).
    let next_res = value(&mut graph, "next_res", DataType::BFloat16, hidden);
    let next_sum = value(&mut graph, "next_sum", DataType::BFloat16, hidden);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(sum), Some(next_res)],
        vec![next_sum],
    ));
    graph.add_input(next_res);
    graph.add_output(next_sum);

    graph
}

fn swiglu_graph(dtype: DataType, gate_width: usize, up_width: usize) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);
    let gate = value(&mut graph, "gate", dtype, gate_width);
    let up = value(&mut graph, "up", dtype, up_width);
    let silu_output = value(&mut graph, "silu", dtype, gate_width);
    let output = value(&mut graph, "output", dtype, gate_width);
    graph.add_input(gate);
    graph.add_input(up);
    let mut silu = Node::new(NodeId(0), "Silu", vec![Some(gate)], vec![silu_output]);
    silu.set_domain(MICROSOFT_DOMAIN);
    graph.insert_node(silu);
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(silu_output), Some(up)],
        vec![output],
    ));
    graph.add_output(output);
    graph
}

/// `swiglu_graph`, but with the gate spelled as the standard-domain `Swish`
/// that current exporters emit (Muse-Glimmer's decoder carries one per
/// layer) instead of the `com.microsoft.Silu` contrib op.
fn swish_swiglu_graph(alpha: Option<f32>) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    let gate = value(&mut graph, "gate", DataType::BFloat16, 7);
    let up = value(&mut graph, "up", DataType::BFloat16, 7);
    let swish_output = value(&mut graph, "swish", DataType::BFloat16, 7);
    let output = value(&mut graph, "output", DataType::BFloat16, 7);
    graph.add_input(gate);
    graph.add_input(up);
    let mut swish = Node::new(NodeId(0), "Swish", vec![Some(gate)], vec![swish_output]);
    if let Some(alpha) = alpha {
        swish
            .attributes
            .insert("alpha".into(), Attribute::Float(alpha));
    }
    graph.insert_node(swish);
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(swish_output), Some(up)],
        vec![output],
    ));
    graph.add_output(output);
    graph
}

/// `Sigmoid(x)` + `Mul(x, sigmoid)` + `Mul(silu, up)` in a narrow stream
/// collapses through `CudaSiluFusion` -> `CudaSwiGluFusion` into a single
/// decomposed SwiGLU call, deleting the standalone
/// `Sigmoid` and the intermediate `Mul`. The plain (non-projection) `up`
/// value means `CudaGateUpSwiGluFusion` cannot fold the GEMVs, so the glue
/// collapse is observed in isolation.
fn decomposed_swiglu_glue_graph(dtype: DataType) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = value(&mut graph, "x", dtype, 7);
    let up = value(&mut graph, "up", dtype, 7);
    let sigmoid_out = value(&mut graph, "sigmoid", dtype, 7);
    let silu_out = value(&mut graph, "silu", dtype, 7);
    let output = value(&mut graph, "output", dtype, 7);
    graph.add_input(x);
    graph.add_input(up);
    graph.insert_node(Node::new(
        NodeId(0),
        "Sigmoid",
        vec![Some(x)],
        vec![sigmoid_out],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(x), Some(sigmoid_out)],
        vec![silu_out],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(silu_out), Some(up)],
        vec![output],
    ));
    graph.add_output(output);
    graph
}

fn reload(graph: Graph) -> Graph {
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
    drop(graph);
    nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap()
}

// === Rsqrt fusion (Reciprocal(Sqrt(x)) -> tagged Reciprocal) ===

/// `Add(sumsq, eps) → Sqrt → Reciprocal → Mul(x, scale)`, the SSM
/// normalize-scale glue `CudaRsqrtFusion` targets. The `Add` and trailing
/// `Mul` bracket the pair so the single-consumer rewrite is observable.
/// Returns the graph plus the `denom` (pre-Sqrt) and `root` (Sqrt output)
/// value ids for assertions.
fn rsqrt_glue_graph(dtype: DataType) -> (Graph, ValueId, ValueId) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let sumsq = value(&mut graph, "sumsq", dtype, 5);
    let eps = value(&mut graph, "eps", dtype, 5);
    let x = value(&mut graph, "x", dtype, 5);
    let denom = value(&mut graph, "denom", dtype, 5);
    let root = value(&mut graph, "root", dtype, 5);
    let scale = value(&mut graph, "scale", dtype, 5);
    let output = value(&mut graph, "output", dtype, 5);
    graph.add_input(sumsq);
    graph.add_input(eps);
    graph.add_input(x);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(sumsq), Some(eps)],
        vec![denom],
    ));
    graph.insert_node(Node::new(NodeId(0), "Sqrt", vec![Some(denom)], vec![root]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Reciprocal",
        vec![Some(root)],
        vec![scale],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(x), Some(scale)],
        vec![output],
    ));
    graph.add_output(output);
    (graph, denom, root)
}

// === L2 normalize fold (Gated-DeltaNet Q/K norm) ===

/// Build the Gated-DeltaNet Q/K L2-normalize glue the
/// [`CudaL2NormalizeFusion`] targets: `ReduceSumSquare(x, axes=[-1],
/// keepdims=1) → Sqrt → Div(x, ·) → output`. Returns the graph plus the
/// intermediate `sq`/`nrm` values so escape tests can add a second consumer.
fn l2_norm_glue_graph(dtype: DataType, width: usize) -> (Graph, ValueId, ValueId) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    let x = value(&mut graph, "x", dtype, width);
    let sq = graph.create_named_value("sq", dtype, vec![Dim::Static(1), Dim::Static(1)]);
    let nrm = graph.create_named_value("nrm", dtype, vec![Dim::Static(1), Dim::Static(1)]);
    let output = value(&mut graph, "output", dtype, width);
    graph.add_input(x);
    let mut rss = Node::new(NodeId(0), "ReduceSumSquare", vec![Some(x)], vec![sq]);
    rss.attributes
        .insert("axes".into(), Attribute::Ints(vec![-1]));
    rss.attributes.insert("keepdims".into(), Attribute::Int(1));
    graph.insert_node(rss);
    graph.insert_node(Node::new(NodeId(0), "Sqrt", vec![Some(sq)], vec![nrm]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Div",
        vec![Some(x), Some(nrm)],
        vec![output],
    ));
    graph.add_output(output);
    (graph, sq, nrm)
}

/// The mobius Gated-DeltaNet form: `Mul(x, x) -> ReduceSum(axes=[-1],
/// keepdims=1) -> [Add(sum, eps) | Add(eps, sum)] -> Sqrt -> Div(x, ·)`.
/// Returns the graph and the `ReduceSum` output for escape tests.
fn l2_square_glue_graph(width: usize, epsilon: Option<(Vec<u8>, bool)>) -> (Graph, ValueId) {
    let dtype = DataType::Float32;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    let x = value(&mut graph, "x", dtype, width);
    let sq = value(&mut graph, "sq", dtype, width);
    let sum = graph.create_named_value("sum", dtype, vec![Dim::Static(1), Dim::Static(1)]);
    let axes = graph.create_named_value("axes", DataType::Int64, vec![Dim::Static(1)]);
    graph.set_initializer(
        axes,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], (-1i64).to_le_bytes().to_vec()).into(),
        ),
    );
    let output = value(&mut graph, "output", dtype, width);
    graph.add_input(x);
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(x), Some(x)],
        vec![sq],
    ));
    let mut reduce = Node::new(
        NodeId(0),
        "ReduceSum",
        vec![Some(sq), Some(axes)],
        vec![sum],
    );
    reduce
        .attributes
        .insert("keepdims".into(), Attribute::Int(1));
    graph.insert_node(reduce);
    let mut norm_input = sum;
    if let Some((bytes, eps_first)) = epsilon {
        let eps = graph.create_named_value("eps", dtype, vec![]);
        let numel = bytes.len() / 4;
        graph.set_initializer(
            eps,
            WeightRef::Inline(
                TensorData::from_raw(dtype, if numel == 1 { vec![] } else { vec![numel] }, bytes)
                    .into(),
            ),
        );
        let biased =
            graph.create_named_value("biased", dtype, vec![Dim::Static(1), Dim::Static(1)]);
        let inputs = if eps_first {
            vec![Some(eps), Some(sum)]
        } else {
            vec![Some(sum), Some(eps)]
        };
        graph.insert_node(Node::new(NodeId(0), "Add", inputs, vec![biased]));
        norm_input = biased;
    }
    let nrm = graph.create_named_value("nrm", dtype, vec![Dim::Static(1), Dim::Static(1)]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Sqrt",
        vec![Some(norm_input)],
        vec![nrm],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Div",
        vec![Some(x), Some(nrm)],
        vec![output],
    ));
    graph.add_output(output);
    (graph, sum)
}

// === QKV bias fold ===

use nxrt_ir::{TensorData, WeightRef};

// === Constant Transpose fold ===

/// Build a graph: `Transpose(const [rows, cols], perm) -> Identity consumer`,
/// with the constant provided as an inline fp16 initializer whose element
/// `(r, c)` holds `r * cols + c`. Model-agnostic: nothing is named after any
/// architecture.
fn const_transpose_graph(rows: usize, cols: usize, perm: Option<Vec<i64>>) -> (Graph, ValueId) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let weight = graph.create_named_value(
        "weight",
        DataType::Float16,
        vec![Dim::Static(rows), Dim::Static(cols)],
    );
    let mut bytes = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        for c in 0..cols {
            let v = half::f16::from_f32((r * cols + c) as f32);
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    graph.set_initializer(
        weight,
        WeightRef::Inline(TensorData::from_raw(DataType::Float16, vec![rows, cols], bytes).into()),
    );

    let transposed = graph.create_named_value(
        "transposed",
        DataType::Float16,
        vec![Dim::Static(cols), Dim::Static(rows)],
    );
    let mut node = Node::new(NodeId(0), "Transpose", vec![Some(weight)], vec![transposed]);
    if let Some(perm) = perm {
        node.attributes.insert("perm".into(), Attribute::Ints(perm));
    }
    graph.insert_node(node);

    // A consumer keeps the transposed value live (so it survives folding).
    let out = graph.create_named_value(
        "out",
        DataType::Float16,
        vec![Dim::Static(cols), Dim::Static(rows)],
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(transposed)],
        vec![out],
    ));
    graph.add_output(out);
    (graph, transposed)
}

fn f16_at(bytes: &[u8], index: usize) -> f32 {
    half::f16::from_le_bytes([bytes[index * 2], bytes[index * 2 + 1]]).to_f32()
}

fn static_shape_of(graph: &Graph, value: ValueId) -> Vec<usize> {
    nxrt_ir::as_static_shape(graph.value(value).shape()).unwrap()
}

// === Constant Cast fold ===

/// Build a graph `Cast(const [n], to=dst) -> Identity consumer`, with the
/// constant provided as an inline initializer of `src_dtype` holding the
/// bytes `src_bytes`.
fn const_cast_graph(
    n: usize,
    src_dtype: DataType,
    src_bytes: Vec<u8>,
    dst_dtype: DataType,
) -> (Graph, ValueId) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let weight = graph.create_named_value("weight", src_dtype, vec![Dim::Static(n)]);
    graph.set_initializer(
        weight,
        WeightRef::Inline(TensorData::from_raw(src_dtype, vec![n], src_bytes).into()),
    );

    let cast_out = graph.create_named_value("cast_out", dst_dtype, vec![Dim::Static(n)]);
    let mut node = Node::new(NodeId(0), "Cast", vec![Some(weight)], vec![cast_out]);
    node.attributes
        .insert("to".into(), Attribute::Int(dst_dtype.to_onnx() as i64));
    graph.insert_node(node);

    let out = graph.create_named_value("out", dst_dtype, vec![Dim::Static(n)]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(cast_out)],
        vec![out],
    ));
    graph.add_output(out);
    (graph, cast_out)
}

fn vec1d(graph: &mut Graph, name: &str, dtype: DataType, width: usize) -> ValueId {
    graph.create_named_value(name, dtype, vec![Dim::Static(width)])
}

fn matmul_nbits(inputs: Vec<Option<ValueId>>, output: ValueId, k: usize, n: usize) -> Node {
    let mut node = Node::new(NodeId(0), "MatMulNBits", inputs, vec![output]);
    node.set_domain(MICROSOFT_DOMAIN);
    node.attributes.insert("K".into(), Attribute::Int(k as i64));
    node.attributes.insert("N".into(), Attribute::Int(n as i64));
    node.attributes
        .insert("block_size".into(), Attribute::Int(32));
    node.attributes.insert("bits".into(), Attribute::Int(4));
    node
}

/// `Add(MatMulNBits(x), bias)` with a 1-D `[N]` initializer bias. When
/// `bias_is_initializer` is false the bias is a graph input instead.
fn qkv_bias_graph(dtype: DataType, n: usize, bias_is_initializer: bool) -> Graph {
    let k = 896usize;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);
    let x = value(&mut graph, "x", dtype, k);
    let packed = graph.create_named_value("packed", DataType::Uint8, static_shape([n, k / 32, 16]));
    let scales = vec1d(&mut graph, "scales", dtype, n * (k / 32));
    let mm_out = value(&mut graph, "mm_out", dtype, n);
    let bias = vec1d(&mut graph, "bias", dtype, n);
    let out = value(&mut graph, "out", dtype, n);
    graph.add_input(x);
    graph.set_initializer(
        packed,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Uint8,
                vec![n, k / 32, 16],
                vec![0u8; n * (k / 32) * 16],
            )
            .into(),
        ),
    );
    graph.set_initializer(
        scales,
        WeightRef::Inline(
            TensorData::from_raw(dtype, vec![n * (k / 32)], vec![0u8; n * (k / 32) * 2]).into(),
        ),
    );
    if bias_is_initializer {
        graph.set_initializer(
            bias,
            WeightRef::Inline(TensorData::from_raw(dtype, vec![n], vec![0u8; n * 2]).into()),
        );
    } else {
        graph.add_input(bias);
    }
    graph.insert_node(matmul_nbits(
        vec![Some(x), Some(packed), Some(scales)],
        mm_out,
        k,
        n,
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(mm_out), Some(bias)],
        vec![out],
    ));
    graph.add_output(out);
    graph
}

/// `qkv_bias_graph` with one extra optional `MatMulNBits` input wired at
/// `slot` (3 = zero-points, 4 = group index), built as part of the node so
/// the graph's input edges stay consistent. Returns the graph and the id of
/// the extra input.
fn qkv_bias_graph_with_extra_input(dtype: DataType, n: usize, slot: usize) -> (Graph, ValueId) {
    let k = 896usize;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);
    let x = value(&mut graph, "x", dtype, k);
    let packed = graph.create_named_value("packed", DataType::Uint8, static_shape([n, k / 32, 16]));
    let scales = vec1d(&mut graph, "scales", dtype, n * (k / 32));
    let is_group_index = slot == 4;
    let extra_dtype = if is_group_index {
        DataType::Int32
    } else {
        DataType::Uint8
    };
    let extra_elems = if is_group_index { k } else { n * (k / 32) };
    let extra_bytes = extra_elems * if is_group_index { 4 } else { 1 };
    let extra = vec1d(&mut graph, "extra", extra_dtype, extra_elems);
    let mm_out = value(&mut graph, "mm_out", dtype, n);
    let bias = vec1d(&mut graph, "bias", dtype, n);
    let out = value(&mut graph, "out", dtype, n);
    graph.add_input(x);
    graph.set_initializer(
        packed,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Uint8,
                vec![n * (k / 32) * 16],
                vec![0u8; n * (k / 32) * 16],
            )
            .into(),
        ),
    );
    graph.set_initializer(
        scales,
        WeightRef::Inline(
            TensorData::from_raw(dtype, vec![n * (k / 32)], vec![0u8; n * (k / 32) * 2]).into(),
        ),
    );
    graph.set_initializer(
        extra,
        WeightRef::Inline(
            TensorData::from_raw(extra_dtype, vec![extra_elems], vec![0u8; extra_bytes]).into(),
        ),
    );
    graph.set_initializer(
        bias,
        WeightRef::Inline(TensorData::from_raw(dtype, vec![n], vec![0u8; n * 2]).into()),
    );
    let mut inputs = vec![Some(x), Some(packed), Some(scales)];
    while inputs.len() < slot {
        inputs.push(None);
    }
    inputs.push(Some(extra));
    graph.insert_node(matmul_nbits(inputs, mm_out, k, n));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(mm_out), Some(bias)],
        vec![out],
    ));
    graph.add_output(out);
    (graph, extra)
}

fn private_projections(graph: &mut Graph, revision: u64) {
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, revision);
    let ids: Vec<_> = graph
        .nodes()
        .iter()
        .filter_map(|(id, node)| (node.op_type == "MatMulNBits").then_some(id))
        .collect();
    assert!(!ids.is_empty());
    for id in ids {
        graph.node_mut(id).set_domain(nxrt_ir::RUNTIME_DOMAIN);
    }
}

// === Paired gate/up + SwiGLU fusion ===

// Representative gate/up (K=hidden, N=intermediate) shapes. These are test
// fixtures only — the pass itself gates on structure + capability, never on
// these dimensions. `QWEN_*` is the 762 tok/s non-regression shape; the
// others exercise unrelated architectures to prove genericity.
const QWEN_GATE_UP_K: usize = 896;
const QWEN_GATE_UP_N: usize = 4864;
// (K, N) pairs from non-Qwen architectures, all block-32/4-bit/fp16.
const NON_QWEN_GATE_UP_SHAPES: [(usize, usize); 2] = [
    (2048, 5632),  // Llama-ish: hidden 2048, intermediate 5632
    (2048, 16384), // Gemma-ish: hidden 2048, intermediate 16384
];

fn projection(graph: &mut Graph, tag: &str, x: ValueId, k: usize, n: usize) -> ValueId {
    projection_dtype(graph, tag, x, k, n, DataType::Float16)
}

fn projection_dtype(
    graph: &mut Graph,
    tag: &str,
    x: ValueId,
    k: usize,
    n: usize,
    dtype: DataType,
) -> ValueId {
    let scale_bytes = if dtype == DataType::Float32 { 4 } else { 2 };
    let packed = graph.create_named_value(
        format!("{tag}_packed"),
        DataType::Uint8,
        static_shape([n, k / 32, 16]),
    );
    let scales = vec1d(graph, &format!("{tag}_scales"), dtype, n * (k / 32));
    let out = value(graph, &format!("{tag}_out"), dtype, n);
    graph.set_initializer(
        packed,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Uint8,
                vec![n, k / 32, 16],
                vec![0u8; n * (k / 32) * 16],
            )
            .into(),
        ),
    );
    graph.set_initializer(
        scales,
        WeightRef::Inline(
            TensorData::from_raw(
                dtype,
                vec![n * (k / 32)],
                vec![0u8; n * (k / 32) * scale_bytes],
            )
            .into(),
        ),
    );
    graph.insert_node(matmul_nbits(
        vec![Some(x), Some(packed), Some(scales)],
        out,
        k,
        n,
    ));
    out
}

/// A post-`CudaSwiGluFusion` graph: two `MatMulNBits` projections (gate, up)
/// feeding the ORT SwiGLU checkpoint. When `shared` is false
/// the up projection consumes a *different* activation.
fn gate_up_graph(k: usize, n: usize, shared: bool) -> Graph {
    gate_up_graph_dtype_impl(k, n, shared, DataType::Float16)
}

fn gate_up_graph_dtype(k: usize, n: usize, dtype: DataType) -> Graph {
    gate_up_graph_dtype_impl(k, n, true, dtype)
}

fn gate_up_graph_dtype_impl(k: usize, n: usize, shared: bool, dtype: DataType) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);
    let x = value(&mut graph, "x", dtype, k);
    graph.add_input(x);
    let up_x = if shared {
        x
    } else {
        let x2 = value(&mut graph, "x2", dtype, k);
        graph.add_input(x2);
        x2
    };
    let gate_out = projection_dtype(&mut graph, "gate", x, k, n, dtype);
    let up_out = projection_dtype(&mut graph, "up", up_x, k, n, dtype);
    let out = value(&mut graph, "output", dtype, n);
    let mut mul = Node::new(
        NodeId(0),
        "Mul",
        vec![Some(gate_out), Some(up_out)],
        vec![out],
    );
    mul.set_runtime_artifact(Arc::new(OrtSiluMul {
        round_sigmoid: false,
    }));
    graph.insert_node(mul);
    graph.add_output(out);
    graph
}

/// A gate/up graph where the two projections have *different* output widths
/// (`gate.N = n_gate`, `up.N = n_up`). Such a pair cannot feed one
/// elementwise `Mul`, so it must never fuse.
fn gate_up_graph_asymmetric(k: usize, n_gate: usize, n_up: usize) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);
    let x = value(&mut graph, "x", DataType::Float16, k);
    graph.add_input(x);
    let gate_out = projection(&mut graph, "gate", x, k, n_gate);
    let up_out = projection(&mut graph, "up", x, k, n_up);
    let out = value(&mut graph, "output", DataType::Float16, n_gate);
    let mut mul = Node::new(
        NodeId(0),
        "Mul",
        vec![Some(gate_out), Some(up_out)],
        vec![out],
    );
    mul.set_runtime_artifact(Arc::new(OrtSiluMul {
        round_sigmoid: false,
    }));
    graph.insert_node(mul);
    graph.add_output(out);
    graph
}

fn replace_checkpoint_mul(graph: &mut Graph, op: &str) -> NodeId {
    let id = graph.value(graph.outputs()[0]).producer().unwrap();
    let n = graph.node(id);
    graph.replace_node(
        id,
        Node::new(id, op, n.inputs().to_vec(), n.output_values().collect()),
    );
    id
}

fn standard_gate_up(k: usize, n: usize, dtype: DataType) -> Graph {
    let mut graph = gate_up_graph_dtype(k, n, dtype);
    graph.set_opset_import("", 29);
    replace_checkpoint_mul(&mut graph, "SwiGLU");
    graph
}

/// Set an integer attribute on every `MatMulNBits` in the graph.
fn set_matmul_attr(graph: &mut Graph, name: &str, value: i64) {
    let ids: Vec<NodeId> = graph
        .nodes()
        .iter()
        .filter_map(|(id, node)| (node.op_type == "MatMulNBits").then_some(id))
        .collect();
    for id in ids {
        graph
            .node_mut(id)
            .attributes_mut()
            .insert(name.into(), Attribute::Int(value));
    }
}

fn asserts_not_fused(graph: &Graph) {
    assert_eq!(
        graph.num_nodes(),
        3,
        "incompatible projections must stay separate"
    );
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| !ProjectionArithmetic::read(node).pair)
    );
}

#[cfg(feature = "fusion-ablation")]
mod source_ablation;

fn decomposed_gate_up_graph() -> Graph {
    // End-to-end through the real CUDA pass list: the exported
    // x*Sigmoid(x) decomposition becomes Silu, then the SwiGLU passes
    // collapse both projections and the trailing activation/multiply.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);
    let x = value(&mut graph, "x", DataType::Float16, 96);
    graph.add_input(x);
    let gate_out = projection(&mut graph, "gate", x, 96, 16);
    let up_out = projection(&mut graph, "up", x, 96, 16);
    let sigmoid_out = value(&mut graph, "sigmoid", DataType::Float16, 16);
    let silu_out = value(&mut graph, "silu", DataType::Float16, 16);
    let out = value(&mut graph, "output", DataType::Float16, 16);
    graph.insert_node(Node::new(
        NodeId(0),
        "Sigmoid",
        vec![Some(gate_out)],
        vec![sigmoid_out],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(gate_out), Some(sigmoid_out)],
        vec![silu_out],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(silu_out), Some(up_out)],
        vec![out],
    ));
    graph.add_output(out);

    graph
}

// === SkipSimplifiedLayerNormalization <-> MatMulNBits fold ===

/// Build the decode hot chain the fusion targets:
///
/// ```text
///   preceding MatMulNBits (down, N == norm_size) ─┐
///                                                 ├─► SkipSimplifiedLayerNormalization
///   residual (fp16 activation) ────────────────────┘        │ normalized │ sum
///                                                            ▼            ▼
///                                       following MatMulNBits (K==norm_size)   Identity → out
/// ```
///
/// `norm_size` is the hidden width, and the following GEMV runs `K==norm_size
/// → N==following_n`. Nothing is named after any architecture. The middle
/// `mean`/`inv_std` outputs are anonymous (unused), matching how the loader
/// materializes omitted optional outputs.
fn skip_rms_graph(norm_size: usize, following_n: usize) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);

    // Preceding GEMV: any activation width → the hidden width.
    let pre_x = value(&mut graph, "pre_x", DataType::Float16, norm_size + 128);
    graph.add_input(pre_x);
    let pre_out = projection(&mut graph, "pre", pre_x, norm_size + 128, norm_size);

    // The residual (skip) term is a plain fp16 activation of the hidden width.
    let residual = value(&mut graph, "residual", DataType::Float16, norm_size);
    graph.add_input(residual);

    // Gamma scale initializer `[norm_size]`.
    let gamma = vec1d(&mut graph, "gamma", DataType::Float16, norm_size);
    graph.set_initializer(
        gamma,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float16, vec![norm_size], vec![0u8; norm_size * 2])
                .into(),
        ),
    );

    let normalized = value(&mut graph, "normalized", DataType::Float16, norm_size);
    let stat_mean = graph.create_value(DataType::Float32, Vec::new());
    let stat_inv_std = graph.create_value(DataType::Float32, Vec::new());
    let sum = value(&mut graph, "sum", DataType::Float16, norm_size);
    let mut skip = Node::new(
        NodeId(0),
        "SkipSimplifiedLayerNormalization",
        vec![Some(pre_out), Some(residual), Some(gamma)],
        vec![normalized, stat_mean, stat_inv_std, sum],
    );
    skip.set_domain(MICROSOFT_DOMAIN);
    skip.attributes
        .insert("epsilon".into(), Attribute::Float(9.999_999e-7));
    graph.insert_node(skip);

    // Following GEMV normalizes and projects; K == norm_size, N == following_n.
    let post_out = projection(&mut graph, "post", normalized, norm_size, following_n);
    graph.add_output(post_out);

    // Keep the residual sum live so its rewiring onto the preceding GEMV
    // output is observable.
    let sum_sink = value(&mut graph, "sum_sink", DataType::Float16, norm_size);
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(sum)],
        vec![sum_sink],
    ));
    graph.add_output(sum_sink);

    graph
}

fn value_id_by_name(graph: &Graph, name: &str) -> ValueId {
    graph
        .values()
        .iter()
        .find_map(|(id, v)| (v.name.as_deref() == Some(name)).then_some(id))
        .unwrap()
}

fn node_producing(graph: &Graph, output: ValueId) -> &Node {
    let producer = graph.value(output).producer().unwrap();
    graph.node(producer)
}

/// `o_proj MatMulNBits (N == hidden)` → `SkipSimplifiedLayerNormalization`
/// → gate + up `MatMulNBits` → `Silu(gate)` → `Mul(silu, up)`. Running the
/// full CUDA pass list first collapses gate+up into one SwiGLU node, then the
/// skip-rmsnorm fold must route its RMS prologue through that single node.
fn post_attention_swiglu_graph(hidden: usize, intermediate: usize) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);

    let pre_x = value(&mut graph, "pre_x", DataType::Float16, hidden + 128);
    graph.add_input(pre_x);
    let pre_out = projection(&mut graph, "pre", pre_x, hidden + 128, hidden);

    let residual = value(&mut graph, "residual", DataType::Float16, hidden);
    graph.add_input(residual);

    let gamma = vec1d(&mut graph, "gamma", DataType::Float16, hidden);
    graph.set_initializer(
        gamma,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float16, vec![hidden], vec![0u8; hidden * 2]).into(),
        ),
    );

    let normalized = value(&mut graph, "normalized", DataType::Float16, hidden);
    let stat_mean = graph.create_value(DataType::Float32, Vec::new());
    let stat_inv_std = graph.create_value(DataType::Float32, Vec::new());
    let sum = value(&mut graph, "sum", DataType::Float16, hidden);
    let mut skip = Node::new(
        NodeId(0),
        "SkipSimplifiedLayerNormalization",
        vec![Some(pre_out), Some(residual), Some(gamma)],
        vec![normalized, stat_mean, stat_inv_std, sum],
    );
    skip.set_domain(MICROSOFT_DOMAIN);
    skip.attributes
        .insert("epsilon".into(), Attribute::Float(9.999_999e-7));
    graph.insert_node(skip);

    // Fan-out 2: the normalized output feeds both the gate and up projection.
    let gate_out = projection(&mut graph, "gate", normalized, hidden, intermediate);
    let up_out = projection(&mut graph, "up", normalized, hidden, intermediate);
    let silu_out = value(&mut graph, "silu", DataType::Float16, intermediate);
    let out = value(&mut graph, "output", DataType::Float16, intermediate);
    let mut silu = Node::new(NodeId(0), "Silu", vec![Some(gate_out)], vec![silu_out]);
    silu.set_domain(MICROSOFT_DOMAIN);
    graph.insert_node(silu);
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(silu_out), Some(up_out)],
        vec![out],
    ));
    graph.add_output(out);

    let sum_sink = value(&mut graph, "sum_sink", DataType::Float16, hidden);
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(sum)],
        vec![sum_sink],
    ));
    graph.add_output(sum_sink);

    graph
}

/// Build a `Cast(input) -> output` node and return the fresh output value.
fn cast_node(graph: &mut Graph, name: &str, input: ValueId, to: DataType, width: usize) -> ValueId {
    let out = value(graph, name, to, width);
    let mut node = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![out]);
    node.attributes
        .insert("to".into(), Attribute::Int(to as i64));
    graph.insert_node(node);
    out
}

/// A `SkipSimplifiedLayerNormalization` exported in fp32 with a `Cast` on
/// every fp16 activation input and every fp32 result (the Phi-4-mini shape).
/// The `gamma` weight stays fp32. Returns the graph plus the pre-cast fp16
/// activation values and the fp32 gamma so tests can assert the rewiring.
fn cast_wrapped_skip_norm_graph(hidden: usize) -> (Graph, ValueId, ValueId, ValueId) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);

    let residual = value(&mut graph, "residual", DataType::Float16, hidden);
    let mm = value(&mut graph, "mm", DataType::Float16, hidden);
    graph.add_input(residual);
    graph.add_input(mm);
    let gamma = vec1d(&mut graph, "gamma", DataType::Float32, hidden);
    graph.set_initializer(
        gamma,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![hidden], vec![0u8; hidden * 4]).into(),
        ),
    );

    let in0 = cast_node(&mut graph, "in0", residual, DataType::Float32, hidden);
    let in1 = cast_node(&mut graph, "in1", mm, DataType::Float32, hidden);
    let norm_out = value(&mut graph, "norm_out", DataType::Float32, hidden);
    let sum_out = value(&mut graph, "sum_out", DataType::Float32, hidden);
    let mut skip = Node::new(
        NodeId(0),
        "SkipSimplifiedLayerNormalization",
        vec![Some(in0), Some(in1), Some(gamma)],
        vec![norm_out, sum_out],
    );
    skip.set_domain(MICROSOFT_DOMAIN);
    skip.attributes
        .insert("epsilon".into(), Attribute::Float(1e-5));
    graph.insert_node(skip);

    let normalized = cast_node(
        &mut graph,
        "normalized",
        norm_out,
        DataType::Float16,
        hidden,
    );
    let residual_out = cast_node(
        &mut graph,
        "residual_out",
        sum_out,
        DataType::Float16,
        hidden,
    );
    graph.add_output(normalized);
    graph.add_output(residual_out);
    (graph, residual, mm, gamma)
}

/// A bf16 `RMSNormalization` exported in fp32 with a `Cast(bf16 -> f32)` on
/// its activation input and a `Cast(f32 -> bf16)` on its result — the
/// Muse-Glimmer shape. The `scale` weight stays fp32 (in the real model it is
/// a constant `Cast(weight_bf16 -> f32) + 1` expression; here we model it as a
/// plain fp32 initializer, since the pass only touches activation index 0).
fn cast_wrapped_rms_norm_graph_bf16(hidden: usize) -> (Graph, ValueId, ValueId) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let x_bf16 = value(&mut graph, "x_bf16", DataType::BFloat16, hidden);
    graph.add_input(x_bf16);
    let scale = vec1d(&mut graph, "scale", DataType::Float32, hidden);
    graph.set_initializer(
        scale,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![hidden], vec![0u8; hidden * 4]).into(),
        ),
    );

    let x_f32 = cast_node(&mut graph, "x_f32", x_bf16, DataType::Float32, hidden);
    let norm_out = value(&mut graph, "norm_out", DataType::Float32, hidden);
    let mut rms = Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(x_f32), Some(scale)],
        vec![norm_out],
    );
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(1e-6));
    graph.insert_node(rms);

    let normalized = cast_node(
        &mut graph,
        "normalized",
        norm_out,
        DataType::BFloat16,
        hidden,
    );
    graph.add_output(normalized);
    (graph, x_bf16, scale)
}

// ---- CudaOnDeviceConstantSelect ----------------------------------------

fn fp16_bytes(rows: usize, cols: usize, fill: u16) -> Vec<u8> {
    (0..rows * cols).flat_map(|_| fill.to_le_bytes()).collect()
}

const THEN_COS_SENTINEL: u16 = 0x3C00; // 1.0
const THEN_SIN_SENTINEL: u16 = 0x4000; // 2.0
const ELSE_COS_SENTINEL: u16 = 0x4200; // 3.0
const ELSE_SIN_SENTINEL: u16 = 0x4400; // 4.0

fn constant_branch(outputs: &[(&str, DataType, Vec<usize>, Vec<u8>)]) -> Graph {
    let mut branch = Graph::new();
    for (name, dtype, dims, bytes) in outputs {
        let out = branch.create_named_value(
            *name,
            *dtype,
            dims.iter().map(|&d| Dim::Static(d)).collect::<Vec<_>>(),
        );
        branch.add_output(out);
        let mut node = Node::new(NodeId(0), "Constant", vec![], vec![out]);
        node.attributes.insert(
            "value".into(),
            Attribute::Tensor(TensorData::from_raw(*dtype, dims.clone(), bytes.clone())),
        );
        branch.insert_node(node);
    }
    branch
}

/// Build `Greater(seq_len, threshold) → If → (cos, sin)` with pure-constant
/// branches. `cond_from_greater` toggles whether the predicate is produced by
/// a `Greater` (with a scalar-int threshold initializer) or is a plain bool
/// graph input (exercising the equal-shape path that needs no threshold tie).
fn longrope_if_graph(
    then_dims: Vec<usize>,
    else_dims: Vec<usize>,
    threshold: i64,
    cond_from_greater: bool,
) -> (Graph, ValueId, ValueId) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let cond = if cond_from_greater {
        let seq = graph.create_named_value("seq_len", DataType::Int64, Vec::new());
        graph.add_input(seq);
        let thr = graph.create_named_value("threshold", DataType::Int64, Vec::new());
        graph.set_initializer(
            thr,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Int64,
                    Vec::new(),
                    threshold.to_le_bytes().to_vec(),
                )
                .into(),
            ),
        );
        let cond = graph.create_named_value("cond", DataType::Bool, Vec::new());
        graph.insert_node(Node::new(
            NodeId(0),
            "Greater",
            vec![Some(seq), Some(thr)],
            vec![cond],
        ));
        cond
    } else {
        let cond = graph.create_named_value("cond", DataType::Bool, Vec::new());
        graph.add_input(cond);
        cond
    };

    let cos = graph.create_named_value(
        "cos_cache",
        DataType::Float16,
        then_dims
            .iter()
            .map(|&d| Dim::Static(d))
            .collect::<Vec<_>>(),
    );
    let sin = graph.create_named_value(
        "sin_cache",
        DataType::Float16,
        then_dims
            .iter()
            .map(|&d| Dim::Static(d))
            .collect::<Vec<_>>(),
    );
    let if_node = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![cos, sin]));
    graph.add_output(cos);
    graph.add_output(sin);

    let then_cos = fp16_bytes(then_dims[0], then_dims[1], THEN_COS_SENTINEL);
    let then_sin = fp16_bytes(then_dims[0], then_dims[1], THEN_SIN_SENTINEL);
    let else_cos = fp16_bytes(else_dims[0], else_dims[1], ELSE_COS_SENTINEL);
    let else_sin = fp16_bytes(else_dims[0], else_dims[1], ELSE_SIN_SENTINEL);
    graph.set_subgraph(
        if_node,
        "then_branch",
        constant_branch(&[
            ("cos_large", DataType::Float16, then_dims.clone(), then_cos),
            ("sin_large", DataType::Float16, then_dims.clone(), then_sin),
        ]),
    );
    graph.set_subgraph(
        if_node,
        "else_branch",
        constant_branch(&[
            ("cos_small", DataType::Float16, else_dims.clone(), else_cos),
            ("sin_small", DataType::Float16, else_dims.clone(), else_sin),
        ]),
    );
    (graph, cos, sin)
}

fn where_nodes(graph: &Graph) -> Vec<NodeId> {
    graph
        .nodes()
        .iter()
        .filter_map(|(id, n)| (n.op_type == "Where").then_some(id))
        .collect()
}

// === QKV projection fusion ===

struct QkvGraph {
    graph: Graph,
    q_weight: ValueId,
    k_weight: ValueId,
    v_weight: ValueId,
    q_out: ValueId,
    k_out: ValueId,
    v_out: ValueId,
}

/// Build one `q_proj`/`k_proj`/`v_proj` → (Reshape, Reshape, direct) → GQA
/// block over a shared activation, with block-32 4-bit weights. Each
/// projection's weight/scale/zero-point bytes are filled with a distinct
/// constant so concatenation order is checkable.
fn qkv_graph(k: usize, nq: usize, nk: usize, nv: usize, with_zp: bool) -> QkvGraph {
    assert!(k.is_multiple_of(32));
    let n_blocks = k / 32;
    let blob = 16; // 32 * 4 / 8
    let dt = DataType::BFloat16;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);

    let x = graph.create_named_value("x", dt, vec![Dim::Static(1), Dim::Static(k)]);
    graph.add_input(x);

    let make_proj = |graph: &mut Graph, tag: &str, n: usize, fill: u8| -> (ValueId, ValueId) {
        let w = graph.create_named_value(
            format!("{tag}.weight"),
            DataType::Uint8,
            vec![Dim::Static(n), Dim::Static(n_blocks), Dim::Static(blob)],
        );
        graph.set_initializer(
            w,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Uint8,
                    vec![n, n_blocks, blob],
                    vec![fill; n * n_blocks * blob],
                )
                .into(),
            ),
        );
        let s =
            graph.create_named_value(format!("{tag}.scales"), dt, vec![Dim::Static(n * n_blocks)]);
        graph.set_initializer(
            s,
            WeightRef::Inline(
                TensorData::from_raw(
                    dt,
                    vec![n * n_blocks],
                    vec![fill.wrapping_add(1); n * n_blocks * 2],
                )
                .into(),
            ),
        );
        let mut inputs = vec![Some(x), Some(w), Some(s)];
        if with_zp {
            let zp_bytes = n * n_blocks / 2;
            let z = graph.create_named_value(
                format!("{tag}.zp"),
                DataType::Uint8,
                vec![Dim::Static(zp_bytes)],
            );
            graph.set_initializer(
                z,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Uint8,
                        vec![zp_bytes],
                        vec![fill.wrapping_add(2); zp_bytes],
                    )
                    .into(),
                ),
            );
            inputs.push(Some(z));
        }
        let out = graph.create_named_value(
            format!("{tag}.out"),
            dt,
            vec![Dim::Static(1), Dim::Static(n)],
        );
        let mut mm = Node::new(NodeId(0), "MatMulNBits", inputs, vec![out]);
        mm.set_domain(MICROSOFT_DOMAIN);
        mm.attributes.insert("K".into(), Attribute::Int(k as i64));
        mm.attributes.insert("N".into(), Attribute::Int(n as i64));
        mm.attributes
            .insert("block_size".into(), Attribute::Int(32));
        mm.attributes.insert("bits".into(), Attribute::Int(4));
        graph.insert_node(mm);
        (w, out)
    };

    let (q_weight, q_out) = make_proj(&mut graph, "q", nq, 0x11);
    let (k_weight, k_out) = make_proj(&mut graph, "k", nk, 0x22);
    let (v_weight, v_out) = make_proj(&mut graph, "v", nv, 0x33);

    // Q and K flow through a Reshape before attention; V feeds it directly.
    let q_res = graph.create_named_value("q_res", dt, vec![Dim::Static(1), Dim::Static(nq)]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(q_out)],
        vec![q_res],
    ));
    let k_res = graph.create_named_value("k_res", dt, vec![Dim::Static(1), Dim::Static(nk)]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(k_out)],
        vec![k_res],
    ));

    let attn = graph.create_named_value("attn", dt, vec![Dim::Static(1), Dim::Static(nq)]);
    graph.add_output(attn);
    let mut gqa = Node::new(
        NodeId(0),
        "GroupQueryAttention",
        vec![Some(q_res), Some(k_res), Some(v_out)],
        vec![attn],
    );
    gqa.set_domain(MICROSOFT_DOMAIN);
    graph.insert_node(gqa);

    QkvGraph {
        graph,
        q_weight,
        k_weight,
        v_weight,
        q_out,
        k_out,
        v_out,
    }
}

fn inline_bytes(graph: &Graph, value: ValueId) -> &[u8] {
    match graph.initializers().get(&value).unwrap() {
        WeightRef::Inline(t) => &t.data,
        WeightRef::External { .. } | WeightRef::Unresolved { .. } => panic!("expected inline"),
    }
}

fn identity_cast_graph() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let x = value(&mut g, "x", DataType::Float32, 4);
    g.add_input(x);
    let y = cast_node(&mut g, "y", x, DataType::Float32, 4);
    let out = value(&mut g, "out", DataType::Float32, 4);
    g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(y)], vec![out]));
    g.add_output(out);

    g
}

/// Build a single gated-delta `LinearAttention` (`com.microsoft`) fed by its
/// exported standalone gate chains:
/// * beta: `Sigmoid(raw) → LA.input[5]`
/// * decay: `Add(a, dt_bias) → Softplus → Mul(neg_exp_A, ·) → [Cast] → LA.input[4]`
///
/// `trailing_cast` toggles the optional identity `Cast` between the decay
/// `Mul` and the kernel (present on the fp32 text export).
fn gated_delta_la_graph(heads: usize, trailing_cast: bool) -> Graph {
    gated_delta_la_graph_ext(heads, trailing_cast, false)
}

/// `neg_exp_from_a_log`: when true the decay coefficient is the exported
/// `Neg(Exp(A_log))` constant chain (A_log the initializer) instead of a
/// ready `neg_exp_A` initializer, exercising the inline constant-chain fold.
fn gated_delta_la_graph_ext(heads: usize, trailing_cast: bool, neg_exp_from_a_log: bool) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import(MICROSOFT_DOMAIN, 1);

    let value = |g: &mut Graph, name: &str, dtype: DataType, h: usize| {
        let shape = match name {
            "past" | "present" => static_shape([1, h, 1, 1]),
            "exp_out" | "neg_exp_A" => static_shape([h]),
            _ => static_shape([1, 1, h]),
        };
        g.create_named_value(name, dtype, shape)
    };
    let q = value(&mut graph, "q", DataType::Float32, heads);
    let k = value(&mut graph, "k", DataType::Float32, heads);
    let v = value(&mut graph, "v", DataType::Float32, heads);
    let past = value(&mut graph, "past", DataType::Float32, heads);
    let a = value(&mut graph, "a", DataType::Float32, heads);
    let raw = value(&mut graph, "raw", DataType::Float32, heads);
    for input in [q, k, v, past, a, raw] {
        graph.add_input(input);
    }

    // dt_bias is always a graph initializer. The decay coefficient is either
    // a ready `neg_exp_A` initializer, or `A_log` (initializer) feeding an
    // `Exp → Neg` chain that produces the `neg_exp_A` value.
    let dt_bias = vec1d(&mut graph, "dt_bias", DataType::Float32, heads);
    let coeff_init_name = if neg_exp_from_a_log {
        "A_log"
    } else {
        "neg_exp_A"
    };
    let coeff_init = vec1d(&mut graph, coeff_init_name, DataType::Float32, heads);
    for init in [dt_bias, coeff_init] {
        graph.set_initializer(
            init,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float32,
                    vec![heads],
                    vec![0u8; heads * DataType::Float32.byte_size()],
                )
                .into(),
            ),
        );
    }
    let neg_exp_a = if neg_exp_from_a_log {
        let exp_out = value(&mut graph, "exp_out", DataType::Float32, heads);
        graph.insert_node(Node::new(
            NodeId(0),
            "Exp",
            vec![Some(coeff_init)],
            vec![exp_out],
        ));
        let neg_out = value(&mut graph, "neg_exp_A", DataType::Float32, heads);
        graph.insert_node(Node::new(
            NodeId(0),
            "Neg",
            vec![Some(exp_out)],
            vec![neg_out],
        ));
        neg_out
    } else {
        coeff_init
    };

    // decay chain.
    let add_out = value(&mut graph, "add_out", DataType::Float32, heads);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(dt_bias)],
        vec![add_out],
    ));
    let sp_out = value(&mut graph, "sp_out", DataType::Float32, heads);
    graph.insert_node(Node::new(
        NodeId(0),
        "Softplus",
        vec![Some(add_out)],
        vec![sp_out],
    ));
    let mul_out = value(&mut graph, "mul_out", DataType::Float32, heads);
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(neg_exp_a), Some(sp_out)],
        vec![mul_out],
    ));
    let decay = if trailing_cast {
        let cast_out = value(&mut graph, "decay", DataType::Float32, heads);
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(mul_out)], vec![cast_out]);
        cast.attributes.insert(
            "to".into(),
            Attribute::Int(DataType::Float32.to_onnx() as i64),
        );
        graph.insert_node(cast);
        cast_out
    } else {
        mul_out
    };

    // beta chain.
    let beta = value(&mut graph, "beta", DataType::Float32, heads);
    graph.insert_node(Node::new(NodeId(0), "Sigmoid", vec![Some(raw)], vec![beta]));

    let out = value(&mut graph, "out", DataType::Float32, heads);
    let present = value(&mut graph, "present", DataType::Float32, heads);
    let mut la = Node::new(
        NodeId(0),
        "LinearAttention",
        vec![
            Some(q),
            Some(k),
            Some(v),
            Some(past),
            Some(decay),
            Some(beta),
        ],
        vec![out, present],
    );
    la.set_domain(MICROSOFT_DOMAIN);
    for key in ["q_num_heads", "kv_num_heads"] {
        la.attributes
            .insert(key.into(), Attribute::Int(heads as i64));
    }
    graph.insert_node(la);
    graph.add_output(out);
    graph.add_output(present);
    graph
}

fn epilogue_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 20);
    let a = graph.create_named_value("a", DataType::Float32, static_shape([2, 3]));
    let b1 = graph.create_named_value("b1", DataType::Float32, static_shape([3, 4]));
    let bias1 = graph.create_named_value("bias1", DataType::Float32, static_shape([4]));
    let b2 = graph.create_named_value("b2", DataType::Float32, static_shape([4, 4]));
    let bias2 = graph.create_named_value("bias2", DataType::Float32, static_shape([4]));
    let bias3 = graph.create_named_value("bias3", DataType::Float32, static_shape([4]));
    for v in [a, b1, bias1, b2, bias2, bias3] {
        graph.add_input(v);
    }

    // MatMul + Add + Relu -> FusedGemm
    let mm1 = graph.create_value(DataType::Float32, static_shape([2, 4]));
    let s1 = graph.create_value(DataType::Float32, static_shape([2, 4]));
    let r1 = graph.create_named_value("r1", DataType::Float32, static_shape([2, 4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(a), Some(b1)],
        vec![mm1],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(mm1), Some(bias1)],
        vec![s1],
    ));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(s1)], vec![r1]));

    // MatMul + Add -> FusedMatMulBias
    let mm2 = graph.create_value(DataType::Float32, static_shape([2, 4]));
    let s2 = graph.create_named_value("s2", DataType::Float32, static_shape([2, 4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(r1), Some(b2)],
        vec![mm2],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(mm2), Some(bias2)],
        vec![s2],
    ));

    for approximation in ["none", "tanh"] {
        let sum = graph.create_value(DataType::Float32, static_shape([2, 4]));
        let y = graph.create_value(DataType::Float32, static_shape([2, 4]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(bias3), Some(s2)],
            vec![sum],
        ));
        let mut gelu = Node::new(NodeId(0), "Gelu", vec![Some(sum)], vec![y]);
        gelu.attributes.insert(
            "approximate".into(),
            Attribute::String(approximation.into()),
        );
        graph.insert_node(gelu);
        graph.add_output(y);
    }

    graph
}

mod admission;
mod casts;
mod constants;
mod normalization;
mod projection;
mod residual;
mod swiglu;

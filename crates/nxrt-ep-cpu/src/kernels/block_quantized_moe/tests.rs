mod borrowed_inputs_tests;
mod packed_byte_workspace_tests;

use super::*;
use crate::CpuExecutionProvider;
use crate::kernels::block_quantized_matmul::packed_for_format;
use crate::kernels::testutil::{Owned, PreparedTestKernel};
use crate::kernels::weight_cache::DEFAULT_DENSE_WEIGHT_CACHE_BYTES;
use nxrt_ep_api::{DevicePtrMut, ExecutionProvider};
use nxrt_ir::{Attribute, Dim, Graph, NodeId, SymbolId, static_shape};

const H: usize = 32;
const E: usize = 2;

fn attrs(
    activation: &str,
    k: usize,
    normalize: bool,
    swiglu_fusion: usize,
) -> Vec<(&'static str, Attribute)> {
    vec![
        ("fc1_format", Attribute::String(b"mxfp4".to_vec())),
        ("fc2_format", Attribute::String(b"mxfp4".to_vec())),
        ("block_layout_version", Attribute::Int(1)),
        (
            "activation_type",
            Attribute::String(activation.as_bytes().to_vec()),
        ),
        ("k", Attribute::Int(k as i64)),
        (
            "normalize_routing_weights",
            Attribute::Int(i64::from(normalize)),
        ),
        ("swiglu_fusion", Attribute::Int(swiglu_fusion as i64)),
    ]
}

/// Extend a uniform-format attribute set with `fc3_format` for the unfused
/// gated (fc3-wired) paths.
fn with_fc3_format(
    mut spec: Vec<(&'static str, Attribute)>,
    fc3_format: &str,
) -> Vec<(&'static str, Attribute)> {
    spec.push((
        "fc3_format",
        Attribute::String(fc3_format.as_bytes().to_vec()),
    ));
    spec
}

fn model_node(
    shapes: &[Option<(DataType, Vec<usize>)>],
    attrs: &[(&str, Attribute)],
) -> (Graph, NodeId) {
    let mut graph = Graph::new();
    graph.set_opset_import("pkg.nxrt._private", 1);
    let inputs = shapes
        .iter()
        .enumerate()
        .map(|(index, input)| {
            input.as_ref().map(|(dtype, shape)| {
                let value = graph.create_named_value(
                    format!("input_{index}"),
                    *dtype,
                    static_shape(shape.iter().copied()),
                );
                graph.add_input(value);
                value
            })
        })
        .collect();
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1, H]));
    let mut node = Node::new(NodeId(0), OP, inputs, vec![output]);
    node.set_domain("pkg.nxrt._private");
    for (name, value) in attrs {
        node.attributes.insert((*name).into(), value.clone());
    }
    let node = graph.insert_node(node);
    graph.add_output(output);
    (graph, node)
}

fn packed_matrix(
    experts: usize,
    out_features: usize,
    mut code: impl FnMut(usize, usize, usize) -> u8,
) -> Vec<u8> {
    let mut packed = vec![0u8; experts * out_features * 17];
    for expert in 0..experts {
        for output in 0..out_features {
            let block = &mut packed[(expert * out_features + output) * 17..][..17];
            block[0] = 127;
            for input in 0..H {
                let value = code(expert, output, input) & 0x0f;
                let byte = &mut block[1 + input % 16];
                if input < 16 {
                    *byte |= value;
                } else {
                    *byte |= value << 4;
                }
            }
        }
    }
    packed
}

fn identity_projection(scales: [u8; E]) -> Vec<u8> {
    packed_matrix(
        E,
        H,
        |expert, output, input| {
            if output == input { scales[expert] } else { 0 }
        },
    )
}

fn run(
    activation: &str,
    k: usize,
    normalize: bool,
    swiglu_fusion: usize,
    input: &[f32],
    logits: &[f32],
    fc1: &[u8],
    fc1_out: usize,
    fc2: &[u8],
    router_weights: Option<&[f32]>,
) -> Vec<f32> {
    run_with_attrs(
        &attrs(activation, k, normalize, swiglu_fusion),
        input,
        logits,
        fc1,
        fc1_out,
        fc2,
        router_weights,
    )
}

fn run_with_attrs(
    attrs: &[(&str, Attribute)],
    input: &[f32],
    logits: &[f32],
    fc1: &[u8],
    fc1_out: usize,
    fc2: &[u8],
    router_weights: Option<&[f32]>,
) -> Vec<f32> {
    run_with_attrs_and_experts(attrs, E, input, logits, fc1, fc1_out, fc2, router_weights)
}

fn run_with_attrs_and_experts(
    attrs: &[(&str, Attribute)],
    experts: usize,
    input: &[f32],
    logits: &[f32],
    fc1: &[u8],
    fc1_out: usize,
    fc2: &[u8],
    router_weights: Option<&[f32]>,
) -> Vec<f32> {
    let mut shapes = vec![
        Some((DataType::Float32, vec![1, H])),
        Some((DataType::Float32, vec![1, experts])),
        Some((DataType::Uint8, vec![experts, fc1_out, 1, 17])),
        None,
        Some((DataType::Uint8, vec![experts, H, 1, 17])),
        None,
        None,
        None,
    ];
    if router_weights.is_some() {
        shapes.push(Some((DataType::Float32, vec![1, experts])));
    }
    let (graph, node) = model_node(&shapes, attrs);
    let kernel = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(
            graph.node(node),
            &shapes
                .iter()
                .map(|shape| {
                    shape
                        .as_ref()
                        .map_or_else(Vec::new, |(_, shape)| shape.clone())
                })
                .collect::<Vec<_>>(),
            1,
        )
        .expect("valid BlockQuantizedMoE kernel");
    let input = Owned::f32(&[1, H], input);
    let logits = Owned::f32(&[1, experts], logits);
    let fc1 = Owned::u8(&[experts, fc1_out, 1, 17], fc1);
    let fc2 = Owned::u8(&[experts, H, 1, 17], fc2);
    let router = router_weights.map(|weights| Owned::f32(&[1, experts], weights));
    let mut views = vec![
        input.view(),
        logits.view(),
        fc1.view(),
        TensorView::absent(DataType::Float32),
        fc2.view(),
        TensorView::absent(DataType::Float32),
        TensorView::absent(DataType::Uint8),
        TensorView::absent(DataType::Float32),
    ];
    if let Some(router) = &router {
        views.push(router.view());
    }
    let mut output = Owned::f32(&[1, H], &[0.0; H]);
    kernel
        .execute_prepared(&views, &mut [output.view_mut()])
        .expect("execute BlockQuantizedMoE");
    output.to_f32()
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-5,
            "index {index}: got {actual}, expected {expected}"
        );
    }
}

fn claim_fixture() -> (Graph, NodeId, Vec<Shape>, Vec<DataType>) {
    let shapes = vec![
        Some((DataType::Float32, vec![1, H])),
        Some((DataType::Float32, vec![1, E])),
        Some((DataType::Uint8, vec![E, H, 1, 17])),
        None,
        Some((DataType::Uint8, vec![E, H, 1, 17])),
        None,
        None,
        None,
    ];
    let (graph, node) = model_node(&shapes, &attrs("identity", 1, false, 0));
    let claim_shapes = shapes
        .iter()
        .map(|shape| {
            shape
                .as_ref()
                .map_or_else(Vec::new, |(_, shape)| static_shape(shape.iter().copied()))
        })
        .collect();
    let dtypes = shapes
        .iter()
        .map(|shape| {
            shape
                .as_ref()
                .map_or(DataType::Undefined, |(dtype, _)| *dtype)
        })
        .collect();
    (graph, node, claim_shapes, dtypes)
}

mod mixed;
mod nonconstant;
mod reference;
mod resident;
mod workspace;

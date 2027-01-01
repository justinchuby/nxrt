use super::*;
use crate::CpuExecutionProvider;
use crate::kernels::testutil::{Owned, PreparedTestKernel};
use nxrt_ep_api::ExecutionProvider;
use nxrt_ir::{Attribute, Graph, NodeId, static_shape};
use nxrt_loader::Model;
use std::hint::black_box;
use std::time::{Duration, Instant};

fn model_node(
    input_shapes: &[Option<&[usize]>],
    output_shape: &[usize],
    attrs: &[(&str, Attribute)],
) -> (Graph, NodeId) {
    let mut graph = Graph::new();
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let inputs = input_shapes
        .iter()
        .enumerate()
        .map(|(i, shape)| {
            shape.map(|shape| {
                let value = graph.create_named_value(
                    format!("input_{i}"),
                    DataType::Float32,
                    static_shape(shape.iter().copied()),
                );
                graph.add_input(value);
                value
            })
        })
        .collect();
    let output = graph.create_named_value(
        "output",
        DataType::Float32,
        static_shape(output_shape.iter().copied()),
    );
    let mut node = Node::new(NodeId(0), "SelectedExperts", inputs, vec![output]);
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    for (name, value) in attrs {
        node.attributes.insert((*name).into(), value.clone());
    }
    let node = graph.insert_node(node);
    graph.add_output(output);
    (graph, node)
}

fn test_accumulator(backing: &mut [f32]) -> ProjectionScratch<'_> {
    let bytes = std::mem::size_of_val(backing);
    // SAFETY: this initialized Host slice is exclusively lent by the test.
    unsafe {
        ProjectionScratch::bind(
            "MoE test accumulator",
            bytes,
            Some(WorkspaceView::new(
                nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
                bytes,
            )),
        )
    }
    .unwrap()
}

fn test_scratch(backing: &mut [f32]) -> MoeWorkspace<'_> {
    let mid = backing.len() / 2;
    let (a, b) = backing.split_at_mut(mid);
    let bind = |slice: &mut [f32]| {
        let bytes = std::mem::size_of_val(slice);
        // SAFETY: each independent Host slice is exclusively lent.
        unsafe {
            ProjectionScratch::bind(
                "MoE test",
                bytes,
                Some(WorkspaceView::new(
                    nxrt_ep_api::DevicePtrMut(slice.as_mut_ptr().cast()),
                    bytes,
                )),
            )
        }
        .unwrap()
    };
    MoeWorkspace {
        input: bind(a),
        projection: bind(b),
    }
}

fn kernel(graph: &Graph, node: NodeId) -> Box<dyn Kernel> {
    let model = Model::new(graph);
    CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .unwrap()
}

fn workspace_kernel(min_work: u64) -> MoEKernel {
    let (graph, node) = model_node(
        &[],
        &[],
        &[
            ("k", Attribute::Int(2)),
            ("activation_type", Attribute::String(b"identity".to_vec())),
            ("normalize_routing_weights", Attribute::Int(1)),
        ],
    );
    MoEKernel {
        attributes: float_moe_attributes(graph.node(node)).unwrap(),
        grouped_min_work: min_work,
    }
}

fn assert_close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (i, (&got, &want)) in got.iter().zip(want).enumerate() {
        assert!(
            (got - want).abs() <= 1e-5,
            "index {i}: got {got}, want {want}"
        );
    }
}

fn measure_grouped_vs_dense(rows: usize, iterations: usize) -> (Duration, Duration) {
    const HIDDEN: usize = 128;
    const INTER: usize = 256;
    const EXPERTS: usize = 8;
    let attributes = MoeAttributes {
        k: 2,
        activation: Activation::Silu,
        normalize_routing_weights: true,
        swiglu_fusion: 0,
        activation_alpha: 1.0,
        activation_beta: 0.0,
        swiglu_limit: DEFAULT_SWIGLU_LIMIT,
    };
    let input: Vec<f32> = (0..rows * HIDDEN)
        .map(|index| ((index * 17 % 101) as f32 - 50.0) * 0.01)
        .collect();
    let fc1: Vec<f32> = (0..EXPERTS * INTER * HIDDEN)
        .map(|index| ((index * 11 % 67) as f32 - 33.0) * 0.002)
        .collect();
    let fc2: Vec<f32> = (0..EXPERTS * HIDDEN * INTER)
        .map(|index| ((index * 13 % 71) as f32 - 35.0) * 0.002)
        .collect();
    let routes: Vec<[(usize, f32); 2]> = (0..rows)
        .map(|row| [(row % EXPERTS, 0.6), ((row + 1) % EXPERTS, 0.4)])
        .collect();

    let dense_start = Instant::now();
    for _ in 0..iterations {
        let mut selected = vec![0.0f32; rows * HIDDEN];
        for row in 0..rows {
            for expert in 0..EXPERTS {
                let expert_output = run_expert(
                    &input[row * HIDDEN..(row + 1) * HIDDEN],
                    &fc1[expert * INTER * HIDDEN..(expert + 1) * INTER * HIDDEN],
                    None,
                    &fc2[expert * HIDDEN * INTER..(expert + 1) * HIDDEN * INTER],
                    None,
                    None,
                    None,
                    INTER,
                    HIDDEN,
                    INTER,
                    &attributes,
                );
                if let Some((_, weight)) = routes[row]
                    .iter()
                    .find(|&&(selected, _)| selected == expert)
                {
                    for feature in 0..HIDDEN {
                        selected[row * HIDDEN + feature] += weight * expert_output[feature];
                    }
                }
            }
        }
        black_box(selected);
    }
    let dense = dense_start.elapsed();

    let grouped_start = Instant::now();
    for _ in 0..iterations {
        let mut output = vec![0.0f32; rows * HIDDEN];
        for expert in 0..EXPERTS {
            let tasks: Vec<(usize, f32)> = routes
                .iter()
                .enumerate()
                .flat_map(|(row, route)| {
                    route
                        .iter()
                        .filter(move |&&(selected, _)| selected == expert)
                        .map(move |&(_, weight)| (row, weight))
                })
                .collect();
            if tasks.is_empty() {
                continue;
            }
            let mut grouped_input = Vec::with_capacity(tasks.len() * HIDDEN);
            for &(row, _) in &tasks {
                grouped_input.extend_from_slice(&input[row * HIDDEN..(row + 1) * HIDDEN]);
            }
            let expert_output = run_expert_grouped(
                &grouped_input,
                tasks.len(),
                &fc1[expert * INTER * HIDDEN..(expert + 1) * INTER * HIDDEN],
                None,
                &fc2[expert * HIDDEN * INTER..(expert + 1) * HIDDEN * INTER],
                None,
                None,
                None,
                INTER,
                HIDDEN,
                INTER,
                &attributes,
            )
            .unwrap();
            for (grouped_row, &(row, weight)) in tasks.iter().enumerate() {
                for feature in 0..HIDDEN {
                    output[row * HIDDEN + feature] +=
                        weight * expert_output[grouped_row * HIDDEN + feature];
                }
            }
        }
        black_box(output);
    }
    (dense, grouped_start.elapsed())
}

/// Reference MoE forward built entirely out of [`run_expert`]'s scalar dot
/// products - no GEMM, no grouping, no transposes.
#[allow(clippy::too_many_arguments)]
fn reference_moe(
    rows: usize,
    hidden: usize,
    inter: usize,
    experts: usize,
    k: usize,
    fc1_size: usize,
    input: &[f32],
    router: &[f32],
    fc1: &[f32],
    fc2: &[f32],
    fc3: Option<&[f32]>,
    fc1_bias: Option<&[f32]>,
    fc2_bias: Option<&[f32]>,
    fc3_bias: Option<&[f32]>,
    attributes: &MoeAttributes,
) -> Vec<f32> {
    let mut dense = vec![0.0f32; rows * hidden];
    for row in 0..rows {
        for (expert, weight) in reference_routing_weights(
            &router[row * experts..(row + 1) * experts],
            None,
            k,
            attributes.normalize_routing_weights,
        ) {
            let expert_output = run_expert(
                &input[row * hidden..(row + 1) * hidden],
                &fc1[expert * fc1_size * hidden..(expert + 1) * fc1_size * hidden],
                fc1_bias.map(|bias| &bias[expert * fc1_size..(expert + 1) * fc1_size]),
                &fc2[expert * hidden * inter..(expert + 1) * hidden * inter],
                fc2_bias.map(|bias| &bias[expert * hidden..(expert + 1) * hidden]),
                fc3.map(|fc3| &fc3[expert * inter * hidden..(expert + 1) * inter * hidden]),
                fc3_bias.map(|bias| &bias[expert * inter..(expert + 1) * inter]),
                fc1_size,
                hidden,
                inter,
                attributes,
            );
            for feature in 0..hidden {
                dense[row * hidden + feature] += weight * expert_output[feature];
            }
        }
    }
    dense
}

/// The exact algorithm `run_moe_grouped` replaced: gather each expert's
/// rows into a fresh buffer, run `run_expert_grouped`, then accumulate the
/// weighted result into the output in ascending expert order.
#[allow(clippy::too_many_arguments)]
fn per_expert_loop_reference(
    rows: usize,
    hidden: usize,
    inter: usize,
    experts: usize,
    fc1_size: usize,
    input: &[f32],
    router: &[f32],
    fc1: &[f32],
    fc2: &[f32],
    fc3: Option<&[f32]>,
    fc1_bias: Option<&[f32]>,
    fc2_bias: Option<&[f32]>,
    fc3_bias: Option<&[f32]>,
    attributes: &MoeAttributes,
) -> Vec<f32> {
    let mut output = vec![0.0f32; rows * hidden];
    let mut tasks = BTreeMap::<usize, Vec<(usize, f32)>>::new();
    for row in 0..rows {
        for (expert, weight) in reference_routing_weights(
            &router[row * experts..(row + 1) * experts],
            None,
            attributes.k,
            attributes.normalize_routing_weights,
        ) {
            tasks.entry(expert).or_default().push((row, weight));
        }
    }
    for (expert, expert_tasks) in tasks {
        let mut grouped_input = Vec::with_capacity(expert_tasks.len() * hidden);
        for &(row, _) in &expert_tasks {
            grouped_input.extend_from_slice(&input[row * hidden..(row + 1) * hidden]);
        }
        let expert_out = run_expert_grouped(
            &grouped_input,
            expert_tasks.len(),
            &fc1[expert * fc1_size * hidden..(expert + 1) * fc1_size * hidden],
            fc1_bias.map(|b| &b[expert * fc1_size..(expert + 1) * fc1_size]),
            &fc2[expert * hidden * inter..(expert + 1) * hidden * inter],
            fc2_bias.map(|b| &b[expert * hidden..(expert + 1) * hidden]),
            fc3.map(|w| &w[expert * inter * hidden..(expert + 1) * inter * hidden]),
            fc3_bias.map(|b| &b[expert * inter..(expert + 1) * inter]),
            fc1_size,
            hidden,
            inter,
            attributes,
        )
        .unwrap();
        for (grouped_row, &(row, weight)) in expert_tasks.iter().enumerate() {
            for feature in 0..hidden {
                output[row * hidden + feature] +=
                    weight * expert_out[grouped_row * hidden + feature];
            }
        }
    }
    output
}

fn ramp(len: usize, modulus: usize, offset: f32, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|index| ((index * 7 + 3) % modulus) as f32 * scale - offset)
        .collect()
}

mod grouping;
mod reference;
mod routing;
mod workspace;

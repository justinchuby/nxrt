#![cfg(all(target_os = "macos", target_arch = "aarch64"))]
//! Generated encoder, cross-attention and grouped causal blocks. All paths
//! use the standard ONNX graph and compare against an independent scalar oracle.
use half::f16;
use nxrt_ep_ane::AneExecutionProvider;
use nxrt_ep_api::{DevicePtr, DevicePtrMut, ExecutionProvider, TensorMut, TensorView};
use nxrt_ir::{
    Attribute, DataType, DeviceId, Graph, Node, NodeId, compute_contiguous_strides, static_shape,
};

fn block(
    dtype: DataType,
    shapes: &[Vec<usize>; 3],
    heads: Option<(usize, usize)>,
    causal: bool,
    act: &str,
) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let ports = shapes.each_ref().map(|shape| {
        let id = g.create_value(dtype, static_shape(shape.iter().copied()));
        g.add_input(id);
        id
    });
    let mut node = |ty: &str, inputs: Vec<_>, attrs: Vec<(&str, Attribute)>| {
        let y = g.create_value(dtype, static_shape(shapes[0].iter().copied()));
        let mut n = Node::new(NodeId(0), ty, inputs, vec![y]);
        for (key, val) in attrs {
            n.attributes.insert(key.into(), val);
        }
        g.insert_node(n);
        Some(y)
    };
    let mut attrs = vec![("is_causal", Attribute::Int(i64::from(causal)))];
    if let Some((q, kv)) = heads {
        attrs.extend([
            ("q_num_heads", Attribute::Int(q as i64)),
            ("kv_num_heads", Attribute::Int(kv as i64)),
        ]);
    }
    let a = node("Attention", ports.map(Some).to_vec(), attrs);
    let z = match act {
        "none" | "tanh" => node(
            "Gelu",
            vec![a],
            vec![("approximate", Attribute::String(act.as_bytes().to_vec()))],
        ),
        _ => node(act, vec![a], vec![]),
    };
    let y = node("Add", vec![z, Some(ports[0])], vec![]);
    g.add_output(y.unwrap());
    g
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn generated_attention_blocks() -> Result<(), Box<dyn std::error::Error>> {
    for (h, kh, s, t, d, causal, act) in [
        (2, 2, 2, 2, 8, false, "none"),
        (4, 4, 64, 64, 32, false, "none"),
        (2, 2, 32, 96, 64, false, "tanh"),
        (4, 2, 64, 64, 64, true, "Swish"),
        (4, 1, 32, 64, 32, false, "Relu"),
    ] {
        let shapes = [[1, h, s, d], [1, kh, t, d], [1, kh, t, d]];
        let values = std::array::from_fn::<_, 3, _>(|i| {
            (0..shapes[i].iter().product::<usize>())
                .map(|j| {
                    f16::from_f32((((j * 53 + i * 37 + j / 13) % 227) as f32 - 113.) / 128.)
                        .to_f32()
                })
                .collect::<Vec<_>>()
        });
        let [q, k, v] = &values;
        let mut expected = Vec::new();
        for head in 0..h {
            let base = (head / (h / kh)) * t * d;
            for row in 0..s {
                let q = &q[(head * s + row) * d..][..d];
                let weights = (0..if causal { row + 1 } else { t })
                    .map(|j| {
                        let key = &k[base + j * d..][..d];
                        (q.iter().zip(key).map(|(x, y)| x * y).sum::<f32>() / (d as f32).sqrt())
                            .exp()
                    })
                    .collect::<Vec<_>>();
                let sum = weights.iter().sum::<f32>();
                for i in 0..d {
                    let x = weights
                        .iter()
                        .enumerate()
                        .map(|(j, w)| w * v[base + j * d + i])
                        .sum::<f32>()
                        / sum;
                    let y = match act {
                        "Relu" => x.max(0.),
                        "Swish" => x / (1. + (-x).exp()),
                        "tanh" => 0.5 * x * (1. + (0.7978846 * (x + 0.044715 * x.powi(3))).tanh()),
                        _ => {
                            // erf series on |x/sqrt(2)| < 1
                            let u = x * std::f32::consts::FRAC_1_SQRT_2;
                            let mut term = u;
                            let mut total = u;
                            for n in 1..10 {
                                term *= -u * u / n as f32;
                                total += term / (2 * n + 1) as f32;
                            }
                            0.5 * x * (1. + std::f32::consts::FRAC_2_SQRT_PI * total)
                        }
                    };
                    expected.push(q[i] + y);
                }
            }
        }
        for packed in [false, true] {
            let layout = |[_, heads, rows, width]: [usize; 4], xs: &[f32]| {
                if !packed {
                    return xs.to_vec();
                }
                (0..rows)
                    .flat_map(|r| {
                        (0..heads).flat_map(move |h| {
                            let start = (h * rows + r) * width;
                            xs[start..start + width].iter().copied()
                        })
                    })
                    .collect::<Vec<_>>()
            };
            let expected = layout(shapes[0], &expected);
            let values = std::array::from_fn::<_, 3, _>(|i| layout(shapes[i], &values[i]));
            let shapes = shapes.map(|shape| {
                if packed {
                    vec![1, shape[2], shape[1] * shape[3]]
                } else {
                    shape.to_vec()
                }
            });
            let strides = shapes
                .each_ref()
                .map(|s| compute_contiguous_strides(s).unwrap());
            for dtype in [DataType::Float32, DataType::Float16] {
                eprintln!("{act} {shapes:?} {dtype:?}");
                let g = block(dtype, &shapes, packed.then_some((h, kh)), causal, act);
                let ep = AneExecutionProvider::default();
                let kernel = if dtype == DataType::Float32 {
                    ep.compile_fp32_with_fp16_compute(&g)?
                } else {
                    ep.compile_claimed_partition(&g, &Default::default())?
                        .unwrap()
                };
                let narrow = values
                    .each_ref()
                    .map(|xs| xs.iter().copied().map(f16::from_f32).collect::<Vec<_>>());
                let inputs = std::array::from_fn::<_, 3, _>(|i| {
                    TensorView::new(
                        DevicePtr(if dtype == DataType::Float32 {
                            values[i].as_ptr().cast()
                        } else {
                            narrow[i].as_ptr().cast()
                        }),
                        dtype,
                        &shapes[i],
                        &strides[i],
                        DeviceId::cpu(),
                    )
                });
                let mut output = vec![0f32; expected.len()];
                let mut times = vec![];
                for _ in 0..11 {
                    let mut y = TensorMut::new(
                        DevicePtrMut(output.as_mut_ptr().cast()),
                        dtype,
                        &shapes[0],
                        &strides[0],
                        DeviceId::cpu(),
                    );
                    let start = std::time::Instant::now();
                    kernel.execute(&inputs, std::slice::from_mut(&mut y))?;
                    times.push(start.elapsed());
                }
                times.remove(0);
                times.sort();
                let mut max = 0f32;
                for (i, &x) in expected.iter().enumerate() {
                    let y = if dtype == DataType::Float32 {
                        output[i]
                    } else {
                        bytemuck::cast_slice::<_, f16>(&output)[i].to_f32()
                    };
                    assert!((x - y).abs() < 0.002, "{act} {i}: {x} vs {y}");
                    max = max.max((x - y).abs());
                }
                eprintln!("median {:?}, max error {max}", times[5]);
            }
        }
    }
    Ok(())
}

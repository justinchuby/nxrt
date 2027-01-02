//! Compare the same decoder-block graph across primitive execution boundaries.
use std::time::Instant;

use super::metal_device;
use crate::drift::{
    Buffer, Device, Dispatch, Result,
    builder::{Executable, Scalar, Tensor},
    call, entry,
};

type Shape = [i32; 4];

#[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
fn float_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

#[derive(Clone, Copy)]
enum Op {
    MatMul,
    ConcatRows,
    TransposeMatrix,
    Add,
    Mul,
    Sigmoid,
    Softmax,
}

impl Op {
    fn node(
        self,
        id: usize,
        inputs: Vec<nxrt_ir::ValueId>,
        output: nxrt_ir::ValueId,
    ) -> nxrt_ir::Node {
        use nxrt_ir::{Attribute, Node, NodeId};
        let (name, attribute) = match self {
            Self::MatMul => ("MatMul", None),
            Self::ConcatRows => ("Concat", Some(("axis", Attribute::Int(2)))),
            Self::TransposeMatrix => (
                "Transpose",
                Some(("perm", Attribute::Ints(vec![0, 1, 3, 2]))),
            ),
            Self::Add => ("Add", None),
            Self::Mul => ("Mul", None),
            Self::Sigmoid => ("Sigmoid", None),
            Self::Softmax => ("Softmax", None),
        };
        let mut node = Node::new(
            NodeId(id as u32),
            name,
            inputs.into_iter().map(Some).collect(),
            vec![output],
        );
        if let Some((key, value)) = attribute {
            node.attributes.insert(key.into(), value);
        }
        node
    }
}

fn ir() -> nxrt_ir::Graph {
    let mut graph = nxrt_ir::Graph::new();
    graph.set_opset_import(String::new(), 18);
    graph
}

fn value(graph: &mut nxrt_ir::Graph, index: usize, shape: Shape) -> nxrt_ir::ValueId {
    graph.create_named_value(
        format!("block_value_{index}"),
        nxrt_ir::DataType::Float32,
        nxrt_ir::static_shape(shape.map(|dim| dim as usize)),
    )
}

struct Step {
    op: Op,
    inputs: &'static [usize],
    shape: Shape,
}

fn block(width: i32, history: i32) -> (Vec<Shape>, Vec<Step>) {
    use Op::*;
    let token = [1, 1, 1, width];
    let projection = [1, 1, width, width];
    let past = [1, 1, history, width];
    let present = [1, 1, history + 1, width];
    let scores = [1, 1, 1, history + 1];
    let inputs = vec![
        token, projection, projection, projection, past, past, [1; 4], projection, projection,
        projection, projection,
    ];
    let steps = [
        (MatMul, &[0, 1][..], token),        // 11 query
        (MatMul, &[0, 2][..], token),        // 12 current key
        (MatMul, &[0, 3][..], token),        // 13 current value
        (ConcatRows, &[4, 12][..], present), // 14 present key
        (ConcatRows, &[5, 13][..], present), // 15 present value
        (TransposeMatrix, &[14][..], [1, 1, width, history + 1]),
        (MatMul, &[11, 16][..], scores),
        (Mul, &[17, 6][..], scores),
        (Softmax, &[18][..], scores),
        (MatMul, &[19, 15][..], token),
        (MatMul, &[20, 7][..], token),
        (Add, &[0, 21][..], token),    // 22 attention residual
        (MatMul, &[22, 8][..], token), // 23 gate
        (Sigmoid, &[23][..], token),
        (Mul, &[23, 24][..], token),   // 25 SiLU
        (MatMul, &[22, 9][..], token), // 26 up projection
        (Mul, &[25, 26][..], token),
        (MatMul, &[27, 10][..], token),
        (Add, &[22, 28][..], token), // 29 block output
    ]
    .into_iter()
    .map(|(op, inputs, shape)| Step { op, inputs, shape })
    .collect();
    (inputs, steps)
}

pub(in crate::drift) fn host_run(
    executable: &Executable,
    values: &mut [Vec<f32>],
    input: &[usize],
    output: &[usize],
) -> Result<()> {
    host_run_elapsed(executable, values, input, output).map(|_| ())
}

// Keep pointer validation and vector allocation outside the synchronous
// backend interval. As with host_run, completion includes host transfers.
pub(in crate::drift) fn host_run_elapsed(
    executable: &Executable,
    values: &mut [Vec<f32>],
    input: &[usize],
    output: &[usize],
) -> Result<std::time::Duration> {
    assert_eq!(input.len(), executable.inputs.len());
    assert_eq!(output.len(), executable.outputs.len());
    let ptr = values.as_mut_ptr();
    let ins: Vec<_> = input
        .iter()
        .zip(&executable.inputs)
        .map(|(&i, tensor)| {
            assert_eq!(values[i].len() * 4, tensor.bytes);
            values[i].as_ptr().cast()
        })
        .collect();
    let outs: Vec<_> = output
        .iter()
        .enumerate()
        .zip(&executable.outputs)
        .map(|((index, &i), tensor)| {
            assert!(i < values.len() && !input.contains(&i) && !output[..index].contains(&i));
            assert_eq!(values[i].len() * 4, tensor.bytes);
            // SAFETY: the index is in bounds and each output is distinct from every other port.
            unsafe { (*ptr.add(i)).as_mut_ptr().cast() }
        })
        .collect();
    let run = entry(executable.device.table().run_host, "run_host")?;
    let started = Instant::now();
    call("execute decoder block probe", |error| {
        // SAFETY: each live, disjoint output and live input covers its validated port.
        unsafe {
            run(
                executable.handle.ptr(),
                ins.as_ptr(),
                outs.as_ptr(),
                error.data,
                error.capacity,
            )
        }
    })?;
    Ok(started.elapsed())
}

fn shared(device: &Device, values: &[f32]) -> Result<Buffer<'static>> {
    let bytes = super::f32_bytes(values);
    let mut buffer = device.allocate(bytes.len(), true)?;
    buffer.host_bytes()?.copy_from_slice(&bytes);
    Ok(buffer)
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_decoder_block_graph_boundary() -> anyhow::Result<()> {
    let device = metal_device()?;
    let width = 128;
    let history = 64;
    let (inputs, steps) = block(width, history);
    let shapes: Vec<_> = inputs
        .iter()
        .copied()
        .chain(steps.iter().map(|step| step.shape))
        .collect();
    let tensors = shapes
        .iter()
        .map(|&shape| Tensor::new(shape, Scalar::F32))
        .collect::<Result<Vec<_>>>()?;
    let results = [29, 14, 15];
    let input_ids: Vec<_> = (0..inputs.len()).collect();
    let mut graph = ir();
    let ids = shapes
        .iter()
        .enumerate()
        .map(|(index, &shape)| value(&mut graph, index, shape))
        .collect::<Vec<_>>();
    for &index in &input_ids {
        graph.add_input(ids[index]);
    }
    for &index in &results {
        graph.add_output(ids[index]);
    }
    let mut serial = Vec::new();
    for (index, step) in steps.iter().enumerate() {
        let output = inputs.len() + index;
        graph.insert_node(step.op.node(
            index,
            step.inputs.iter().map(|&i| ids[i]).collect(),
            ids[output],
        ));
        let mut one = ir();
        let ordered_inputs = step
            .inputs
            .iter()
            .map(|&i| {
                let id = value(&mut one, i, shapes[i]);
                one.add_input(id);
                id
            })
            .collect();
        let result = value(&mut one, output, shapes[output]);
        one.add_output(result);
        one.insert_node(step.op.node(0, ordered_inputs, result));
        serial.push(crate::drift::graph::compile(&device, &one)?);
    }
    let whole = crate::drift::graph::compile(&device, &graph)?;
    let mut values: Vec<Vec<f32>> = tensors
        .iter()
        .enumerate()
        .map(|(i, tensor)| {
            if i == 6 {
                return vec![1. / (width as f32).sqrt()];
            }
            (0..tensor.bytes / 4)
                .map(|j| {
                    if i < inputs.len() {
                        (((i * 17 + j * 37) % 251) as f32 - 125.) / 1024.
                    } else {
                        0.
                    }
                })
                .collect()
        })
        .collect();
    let mut expected = Vec::new();
    let iterations = 12;
    for mode in ["serial", "whole"] {
        let mut samples = Vec::new();
        for iteration in 0..=iterations {
            eprintln!("decoder-block-probe mode={mode} sample={iteration}");
            let start = Instant::now();
            if mode == "serial" {
                for (index, (step, executable)) in steps.iter().zip(&serial).enumerate() {
                    host_run(
                        executable,
                        &mut values,
                        step.inputs,
                        &[inputs.len() + index],
                    )?;
                }
            } else {
                host_run(&whole, &mut values, &input_ids, &results)?;
            }
            if iteration > 0 {
                samples.push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        samples.sort_by(f64::total_cmp);
        let traffic = if mode == "serial" {
            steps
                .iter()
                .map(|step| {
                    step.inputs.iter().map(|&i| tensors[i].bytes).sum::<usize>()
                        + step
                            .shape
                            .into_iter()
                            .map(|dim| dim as usize)
                            .product::<usize>()
                            * 4
                })
                .sum()
        } else {
            input_ids
                .iter()
                .chain(&results)
                .map(|&i| tensors[i].bytes)
                .sum::<usize>()
        };
        println!(
            "decoder-block mode={mode} calls={} logical_port_bytes={traffic} median_ms={:.6}",
            if mode == "serial" { steps.len() } else { 1 },
            (samples[5] + samples[6]) * 0.5
        );
        if mode == "serial" {
            expected = results.map(|i| values[i].clone()).to_vec();
        }
    }

    // Bind the same compiled graph to shared device allocations. The two
    // present-cache buffers are published at the graph boundary, alongside Y.
    let resident_inputs = input_ids
        .iter()
        .map(|&i| shared(&device, &values[i]))
        .collect::<Result<Vec<_>>>()?;
    let input_spans = resident_inputs
        .iter()
        .zip(&input_ids)
        .map(|(buffer, &i)| buffer.span(0..tensors[i].bytes))
        .collect::<Result<Vec<_>>>()?;
    let mut resident_outputs = results
        .iter()
        .map(|&i| device.allocate(tensors[i].bytes, true))
        .collect::<Result<Vec<_>>>()?;
    let output_spans = resident_outputs
        .iter()
        .zip(&results)
        .map(|(buffer, &i)| buffer.span(0..tensors[i].bytes))
        .collect::<Result<Vec<_>>>()?;
    eprintln!("decoder-block-probe mode=resident sample=1");
    let start = Instant::now();
    device.execute(&[Dispatch {
        executable: &whole,
        inputs: &input_spans,
        outputs: &output_spans,
    }])?;
    println!(
        "decoder-block mode=resident calls=1 elapsed_ms={:.6}",
        start.elapsed().as_secs_f64() * 1000.
    );
    for ((slot, expected), output) in results
        .into_iter()
        .zip(&expected)
        .zip(&mut resident_outputs)
    {
        let resident: Vec<_> = output
            .host_bytes()?
            .chunks_exact(4)
            .map(|v| f32::from_ne_bytes(v.try_into().unwrap()))
            .collect();
        let tolerance = if slot == results[0] { 1e-5 } else { 0. };
        for (label, actual) in [("whole", &values[slot]), ("resident", &resident)] {
            let max = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f32::max);
            assert!(
                actual.iter().all(|v| v.is_finite())
                    && expected.iter().all(|v| v.is_finite())
                    && max <= tolerance,
                "{label} output {slot} differs from serial by {max}"
            );
            println!("decoder-block parity mode={label} output={slot} max_abs={max}");
        }
    }
    use nxrt_ep_api::{
        DevicePtr, DevicePtrMut, ExecutionProvider, GraphKernelScope, TensorBodyOutputStorage,
        TensorBodyRequest, TensorMut, TensorView,
    };
    use nxrt_ir::{DataType, DeviceId};
    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let provider =
        crate::DriftProvider::new(crate::Backend::load(std::path::Path::new(&path))?, None)?;
    let body_nodes = graph.topological_order()?;
    let kernel = provider.get_tensor_body_kernel(TensorBodyRequest {
        initializer_resolver: None,
        execution_resources: None,
        output_storage: TensorBodyOutputStorage::CallerProvided,
        scope: GraphKernelScope::Unscoped,
        graph: &graph,
        nodes: &body_nodes,
        inputs: graph.inputs(),
        outputs: graph.outputs(),
    })?;
    let dims: Vec<_> = shapes
        .iter()
        .map(|shape| shape.map(|n| n as usize))
        .collect();
    let strides: Vec<_> = dims
        .iter()
        .map(|&[_, h, w, c]| [h * w * c, w * c, c, 1].map(|n| n as i64))
        .collect();
    let views: Vec<_> = input_ids
        .iter()
        .map(|&i| {
            TensorView::new(
                DevicePtr(values[i].as_ptr().cast()),
                DataType::Float32,
                &dims[i],
                &strides[i],
                DeviceId::cpu(),
            )
        })
        .collect();
    let mut body_results = results.map(|i| vec![0_f32; values[i].len()]);
    let mut mut_views: Vec<_> = results
        .iter()
        .zip(&mut body_results)
        .map(|(&i, data)| {
            TensorMut::new(
                DevicePtrMut(data.as_mut_ptr().cast()),
                DataType::Float32,
                &dims[i],
                &strides[i],
                DeviceId::cpu(),
            )
        })
        .collect();
    eprintln!("decoder-block-probe mode=provider-tensor-body sample=1");
    kernel.execute(&views, &mut mut_views)?;
    // Compare the two bindings of the same fused program exactly. Its
    // reduction order can differ from the serial reference, whose error
    // bound was checked above. Both K/V ports remain exact against serial.
    for (slot, actual) in results.into_iter().zip(&body_results) {
        assert_eq!(
            actual, &values[slot],
            "provider tensor-body output {slot} differs from whole-graph execution"
        );
    }
    println!("decoder-block parity mode=provider-tensor-body reference=whole output_and_kv=exact");
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend and a GGUF member with a named Q8_0 weight"]
fn whole_graph_original_gguf_q8_projection() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};
    use std::io::{Read, Seek, SeekFrom};

    let device = metal_device()?;
    let members = std::env::var_os("NXRT_DRIFT_TEST_GGUF_MEMBERS").ok_or_else(|| {
        anyhow::anyhow!("set NXRT_DRIFT_TEST_GGUF_MEMBERS to the complete original GGUF group")
    })?;
    let paths: Vec<_> = std::env::split_paths(&members).collect();
    let mut files = paths
        .iter()
        .map(std::fs::File::open)
        .collect::<std::io::Result<Vec<_>>>()?;
    anyhow::ensure!((1..=64).contains(&files.len()), "provide 1–64 GGUF members");
    let headers = files
        .iter_mut()
        .map(|source| {
            let file_len = source.metadata()?.len();
            let mut header = Vec::new();
            source.take(16 * 1024 * 1024).read_to_end(&mut header)?;
            Ok((header, file_len))
        })
        .collect::<std::io::Result<Vec<_>>>()?;
    let index = nxrt_loader::gguf_group_index(
        headers
            .iter()
            .map(|(prefix, file_len)| nxrt_loader::GgufMemberHeader {
                prefix,
                file_len: *file_len,
            })
            .collect(),
    )?;
    let requested = std::env::var("NXRT_DRIFT_TEST_GGUF_TENSOR").ok();
    let (name, tensor) = index
        .index
        .tensors
        .iter()
        .find(|(name, value)| {
            value.packed_format == Some("gguf:q8_0")
                && matches!(value.decoded_shape.as_deref(), Some([_, _]))
                && requested.as_ref().map_or_else(
                    || name.contains(".attn_") && name.ends_with(".weight"),
                    |wanted| *name == wanted,
                )
        })
        .ok_or_else(|| anyhow::anyhow!("the GGUF group has no matching Q8_0 attention matrix"))?;
    let [columns, depth] = tensor.decoded_shape.as_deref().unwrap() else {
        unreachable!()
    };
    let (columns, depth) = (*columns, *depth);
    let mut weight_bytes = vec![0; tensor.storage.bytes];
    let source = &mut files[index.tensor_sources[name]];
    source.seek(SeekFrom::Start(tensor.storage.offset as u64))?;
    source.read_exact(&mut weight_bytes)?;

    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let activation =
        graph.create_named_value("activation", DataType::Float32, static_shape([1, 1, depth]));
    let norm = std::env::var("NXRT_DRIFT_TEST_GGUF_NORM")
        .ok()
        .map(|name| load_gguf_projection_norm(&index, &mut files, &name, depth))
        .transpose()?;
    let normalized = if let Some((width, epsilon, scale)) = &norm {
        gguf_grouped_norm(&mut graph, activation, *width, *epsilon, scale)?
    } else {
        activation
    };
    let weights =
        graph.create_named_value(name, DataType::Uint8, static_shape([weight_bytes.len()]));
    let addend =
        graph.create_named_value("addend", DataType::Float32, static_shape([1, 1, columns]));
    let decoded =
        graph.create_named_value("decoded", DataType::Float32, static_shape([columns, depth]));
    let transposed = graph.create_named_value(
        "transposed",
        DataType::Float32,
        static_shape([depth, columns]),
    );
    let projected = graph.create_named_value(
        "projection",
        DataType::Float32,
        static_shape([1, 1, columns]),
    );
    let output =
        graph.create_named_value("output", DataType::Float32, static_shape([1, 1, columns]));
    graph.add_input(activation);
    graph.add_input(weights);
    let up = std::env::var("NXRT_DRIFT_TEST_GGUF_UP").ok();
    if up.is_some() {
        anyhow::ensure!(
            norm.is_some(),
            "the stream mixer requires the GGUF normalization scale"
        );
    } else if norm.is_some() {
        graph.add_output(projected);
    } else {
        graph.add_input(addend);
        graph.add_output(output);
    }
    let mut decode = Node::new(
        NodeId(0),
        "DequantizePacked",
        vec![Some(weights)],
        vec![decoded],
    );
    decode
        .attributes
        .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
    decode.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![columns as i64, depth as i64]),
    );
    graph.insert_node(decode);
    graph.insert_node(Node::new(
        NodeId(1),
        "Transpose",
        vec![Some(decoded)],
        vec![transposed],
    ));
    graph.insert_node(Node::new(
        NodeId(2),
        "MatMul",
        vec![Some(normalized), Some(transposed)],
        vec![projected],
    ));
    if norm.is_none() {
        graph.insert_node(Node::new(
            NodeId(3),
            "Add",
            vec![Some(projected), Some(addend)],
            vec![output],
        ));
    }

    let mixer = if let Some(up) = up {
        let tensor = index
            .index
            .tensors
            .get(&up)
            .ok_or_else(|| anyhow::anyhow!("GGUF has no projection {up}"))?;
        let Some([channels, lowrank]) = tensor.decoded_shape.as_deref() else {
            anyhow::bail!("GGUF stream up must be a matrix");
        };
        let width = norm.as_ref().unwrap().0;
        let streams = depth / width;
        anyhow::ensure!(
            tensor.packed_format == Some("gguf:q8_0")
                && *channels == depth
                && *lowrank + streams == columns,
            "GGUF stream projection dimensions disagree"
        );
        add_gguf_mixer(
            &mut graph,
            normalized,
            projected,
            &up,
            tensor.storage.bytes,
            streams,
            width,
            *lowrank,
        );
        Some((
            up,
            *lowrank,
            streams,
            width,
            tensor.storage.offset,
            tensor.storage.bytes,
        ))
    } else {
        None
    };

    // Compile the source graph so the test exercises the production rewrite.
    let executable = crate::drift::graph::compile(&device, &graph)?;

    let x: Vec<f32> = (0..depth)
        .map(|i| ((i * 37 % 131) as f32 - 65.) / 512.)
        .collect();
    let b: Vec<f32> = (0..columns)
        .map(|i| {
            if norm.is_some() {
                0.
            } else {
                (i % 11) as f32 / 32.
            }
        })
        .collect();
    let x_buffer = shared(&device, &x)?;
    let path = &paths[index.tensor_sources[name]];
    let mut store = nxrt_loader::WeightStore::new();
    store.map_external(path)?;
    let weight = nxrt_ir::WeightRef::External {
        path: path.clone(),
        offset: tensor.storage.offset,
        length: weight_bytes.len(),
        dtype: DataType::Uint8,
        dims: vec![weight_bytes.len()],
    };
    let (mapping, offset, length) = store
        .external_mmap_provenance(&weight)
        .ok_or_else(|| anyhow::anyhow!("could not certify the GGUF mapping for {name}"))?;
    let backing = store
        .mmap_full_bytes(mapping)
        .ok_or_else(|| anyhow::anyhow!("GGUF file mapping for {name} expired"))?;
    let mapped_weight = &backing[offset..offset + length];
    let (weights_buffer, weight_range) = crate::drift::graph::import_input(
        &device,
        backing,
        mapped_weight.as_ptr(),
        mapped_weight.len(),
    )?;
    let bias_buffer = shared(&device, &b)?;
    let mapped_up = mixer
        .as_ref()
        .map(|(name, _, _, _, offset, bytes)| -> anyhow::Result<_> {
            let path = &paths[index.tensor_sources[name]];
            let mut owner = nxrt_loader::WeightStore::new();
            owner.map_external(path)?;
            let weight = nxrt_ir::WeightRef::External {
                path: path.clone(),
                offset: *offset,
                length: *bytes,
                dtype: DataType::Uint8,
                dims: vec![*bytes],
            };
            let (mapping, _, _) = owner
                .external_mmap_provenance(&weight)
                .ok_or_else(|| anyhow::anyhow!("could not certify stream up mapping"))?;
            Ok((owner, mapping, *offset..*offset + *bytes))
        })
        .transpose()?;
    let imported_up = mapped_up
        .as_ref()
        .map(|(owner, mapping, range)| -> anyhow::Result<_> {
            let backing = owner
                .mmap_full_bytes(*mapping)
                .ok_or_else(|| anyhow::anyhow!("stream up mapping expired"))?;
            let bytes = &backing[range.clone()];
            let (buffer, span) =
                crate::drift::graph::import_input(&device, backing, bytes.as_ptr(), bytes.len())?;
            Ok((buffer, span, bytes))
        })
        .transpose()?;
    let mut y_buffer = device.allocate(mixer.as_ref().map_or(columns, |m| m.3) * 4, true)?;
    let mut injection = mixer
        .as_ref()
        .map(|m| device.allocate(m.2 * 4, true))
        .transpose()?;
    eprintln!(
        "gguf-q8-graph {name} [{columns},{depth}] packed_bytes={}",
        weight_bytes.len()
    );
    let mut inputs = vec![
        x_buffer.span(0..depth * 4)?,
        weights_buffer.span(weight_range)?,
    ];
    if norm.is_none() {
        inputs.push(bias_buffer.span(0..columns * 4)?);
    }
    if let Some((buffer, span, _)) = &imported_up {
        inputs.push(buffer.span(span.clone())?);
    }
    let mut outputs = vec![y_buffer.span(0..mixer.as_ref().map_or(columns, |m| m.3) * 4)?];
    if let (Some(buffer), Some(m)) = (&injection, &mixer) {
        outputs.push(buffer.span(0..m.2 * 4)?);
    }
    let start = Instant::now();
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &inputs,
        outputs: &outputs,
    }])?;
    let wall_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut reference_input = x;
    if let Some((width, epsilon, scale)) = norm {
        for (group, scale) in reference_input
            .chunks_exact_mut(width)
            .zip(scale.chunks_exact(width))
        {
            let rms = (group.iter().map(|x| x * x).sum::<f32>() / width as f32 + epsilon).sqrt();
            for (value, scale) in group.iter_mut().zip(scale) {
                *value = *value / rms * scale;
            }
        }
    }
    let down = q8_reference(&weight_bytes, &reference_input);
    let max_abs =
        if let (Some((_, lowrank, streams, width, _, _)), Some((_, _, up)), Some(injection)) =
            (mixer, imported_up, injection.as_mut())
        {
            let (down, inject) = down.split_at(lowrank);
            let sigmoid = |x: f32| 1. / (1. + (-x).exp());
            let activated: Vec<_> = down
                .iter()
                .map(|v| {
                    let v = v / streams as f32;
                    v * sigmoid(v)
                })
                .collect();
            let up = q8_reference(up, &activated);
            let mut mixed = vec![0.; width];
            for (gate, activation) in up
                .chunks_exact(width)
                .zip(reference_input.chunks_exact(width))
            {
                for ((sum, &gate), &activation) in mixed.iter_mut().zip(gate).zip(activation) {
                    *sum += sigmoid(gate) * activation / streams as f32;
                }
            }
            let inject: Vec<_> = inject
                .iter()
                .map(|v| 2. * sigmoid(v / streams as f32))
                .collect();
            let mixed_error = max_abs_difference(y_buffer.host_bytes()?, &mixed);
            let injection_error = max_abs_difference(injection.host_bytes()?, &inject);
            eprintln!(
                "stream mixer mixed_max_abs={mixed_error:.8} injection_max_abs={injection_error:.8}"
            );
            mixed_error.max(injection_error)
        } else {
            let expected: Vec<_> = down
                .into_iter()
                .zip(b)
                .map(|(dot, bias)| dot + bias)
                .collect();
            max_abs_difference(y_buffer.host_bytes()?, &expected)
        };
    anyhow::ensure!(
        max_abs <= 2e-4,
        "Q8_0 graph disagrees with scalar GGUF dot products by {max_abs}"
    );
    println!(
        "gguf-q8-graph result tensor={name} rows={columns} depth={depth} elapsed_ms={wall_ms:.6} max_abs={max_abs:.8}"
    );
    Ok(())
}

mod cache;
use cache::*;

mod projections;
use projections::*;

mod routing;

mod masks;

mod packed_rows;
use packed_rows::*;

mod attention;

mod finite;
mod gated_projection;
mod partition;
use gated_projection::*;

mod rotary;
use rotary::*;

mod experts;

mod recurrence;
pub(in crate::drift) use recurrence::*;

mod matrix;

mod stream;
pub(in crate::drift) use stream::*;

mod ngram;
use ngram::*;

mod prefill;
use prefill::*;

mod convolution;

mod visibility;

mod half_precision;

mod scatter;

mod spatial;

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_v5_host_copy_async_completes_before_returning_its_fence() -> anyhow::Result<()> {
    use crate::drift::row_host::test_storage::GovernedHost;
    use nxrt_ep_api::{DeviceBuffer, ExecutionProvider};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{AllocationRegistry, LeaseLedger, MemoryAuthority, MemoryLedger};
    use std::sync::Arc;

    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
    let provider =
        crate::DriftProvider::new(crate::Backend::load(std::path::Path::new(&path))?, None)?;
    let leaf = provider.control_flow_leaf();
    assert!(Arc::ptr_eq(&provider.host_backing, &leaf.host_backing));
    assert!(Arc::ptr_eq(&provider.row_host, &leaf.row_host));
    let mut raw = provider.row_host.allocate(7, 64)?;
    assert_eq!(raw.len(), 7);
    assert_eq!(raw.as_ptr().addr() % 64, 0);
    provider.copy_from_host(&[1; 7], &mut raw)?;
    let mut readback = [0; 7];
    leaf.copy_to_host(&raw, &mut readback)?;
    raw.require_backing_release();
    leaf.deallocate(raw)?;
    assert_eq!(readback, [1; 7]);

    let manager = AllocationRegistry::new()?;
    let governor = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1024,
        0,
    )));
    let memory = GovernedHost::new(&manager, governor.clone())?;
    let managed = memory.allocate(17, 64)?;
    assert!(managed.is_bound());
    assert_eq!(governor.used(Tier::Host), 17);
    leaf.deallocate(managed)?;
    assert_eq!(governor.used(Tier::Host), 0);

    let data = [0x01_u8, 0x02, 0x03];
    let mut output = [0xff_u8; 4];
    let device = provider.device_id();
    // SAFETY: Both arrays outlive the descriptors, no aliases write through
    // either descriptor, and the destination is writable.
    let (source, mut target) = unsafe {
        (
            DeviceBuffer::from_borrowed_parts(
                data.as_ptr().cast_mut().cast(),
                device,
                data.len(),
                1,
            ),
            DeviceBuffer::from_borrowed_mut_parts(
                output.as_mut_ptr().cast(),
                device,
                output.len(),
                1,
            )
            .unwrap(),
        )
    };
    let fence = provider.copy_async(&source, &mut target, data.len())?;
    assert!(fence.is_signalled());
    provider.deallocate(target)?;
    provider.deallocate(source)?;
    assert_eq!(output, [0x01, 0x02, 0x03, 0xff]);
    Ok(())
}

pub(in crate::drift) fn snake_graph(batch: i32) -> nxrt_ir::Graph {
    snake_with_scales(batch, 1)
}

fn snake_with_scales(batch: i32, scale_batch: i32) -> nxrt_ir::Graph {
    use nxrt_ir::{Node, NodeId};
    let mut g = ir();
    g.set_opset_import(String::new(), 29);
    let x = value(&mut g, 0, [batch, 2, 3, 5]);
    let a = value(&mut g, 1, [scale_batch, 1, 1, 5]);
    let gain = value(&mut g, 2, [scale_batch, 1, 1, 5]);
    for id in [x, a, gain] {
        g.add_input(id);
    }
    let [p, s, sq, r, y] = [3, 4, 5, 6, 7].map(|i| value(&mut g, i, [batch, 2, 3, 5]));
    for (op, args, out) in [
        ("Mul", vec![x, a], p),
        ("Sin", vec![p], s),
        ("Mul", vec![s, s], sq),
        ("Mul", vec![sq, gain], r),
        ("Add", vec![x, r], y),
    ] {
        g.insert_node(Node::new(
            NodeId(0),
            op,
            args.into_iter().map(Some).collect(),
            vec![out],
        ));
    }
    g.add_output(y);
    g
}

#[cfg(target_os = "macos")]
#[test]
fn snake_activation_is_one_dispatch() -> anyhow::Result<()> {
    super::assert_single_shader(&snake_graph(1))?;
    super::assert_single_shader(&snake_graph(2))
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_snake_activation_preserves_tails_and_shared_sine() -> anyhow::Result<()> {
    let device = metal_device()?;
    for (batch, shared) in [(1, false), (1, true), (2, false)] {
        let count = 30 * batch as usize;
        let mut g = snake_graph(batch);
        if shared {
            let wave = g
                .nodes()
                .values()
                .find(|n| n.op_type == "Sin")
                .unwrap()
                .output_values()
                .next()
                .unwrap();
            g.add_output(wave);
        }
        let exe = crate::drift::graph::compile(&device, &g)?;
        let mut v = vec![
            (0..count).map(|i| (i as f32 - 15.) * 0.25).collect(),
            vec![1., 2., 3., 4., 5.],
            vec![0.1, 0.2, 0.3, 0.4, 0.5],
            vec![0.; count],
            vec![0.; count],
        ];
        host_run(
            &exe,
            &mut v,
            &[0, 1, 2],
            if shared { &[3, 4] } else { &[3] },
        )?;
        for i in 0..count {
            let wave = (v[0][i] * v[1][i % 5]).sin();
            let want = v[0][i] + wave * wave * v[2][i % 5];
            assert!((v[3][i] - want).abs() < 2e-6);
            if shared {
                assert!((v[4][i] - wave).abs() < 2e-6);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_batched_snake_feeds_convolution() -> anyhow::Result<()> {
    use nxrt_ir::{Node, NodeId};
    let device = metal_device()?;
    for scales in [1, 3] {
        let mut g = snake_with_scales(3, scales);
        let activation = g.outputs()[0];
        let filter = value(&mut g, 8, [1, 2, 1, 1]);
        let output = value(&mut g, 9, [3, 1, 3, 5]);
        g.add_input(filter);
        g.insert_node(Node::new(
            NodeId(0),
            "Conv",
            vec![Some(activation), Some(filter)],
            vec![output],
        ));
        g.set_outputs(vec![output]);
        let exe = crate::drift::graph::compile(&device, &g)?;
        let mut v = vec![
            (0..90).map(|i| (i as f32 - 45.) / 16.).collect(),
            (0..5 * scales).map(|i| 0.25 + i as f32 / 8.).collect(),
            (0..5 * scales).map(|i| 1. - i as f32 / 20.).collect(),
            vec![1., -0.5],
            vec![0.; 45],
        ];
        host_run(&exe, &mut v, &[0, 1, 2, 3], &[4])?;
        for i in 0..45 {
            let batch = i / 15;
            let j = (batch % scales as usize) * 5 + i % 5;
            let snake = |channel: usize| {
                let x = v[0][batch * 30 + channel * 15 + i % 15];
                x + (x * v[1][j]).sin().powi(2) * v[2][j]
            };
            let want = snake(0) - 0.5 * snake(1);
            assert!(
                (v[4][i] - want).abs() < 2e-6,
                "scales={scales} i={i}: {} vs {want}",
                v[4][i]
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_attention_short_queries_with_additive_bias() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    for (queries, keys) in [(2, 257), (8, 2056), (32, 256), (33, 259)] {
        let mut graph = ir();
        graph.set_opset_import(String::new(), 29);
        let [q, k, v, mask, y] = [
            [1, 4, queries, 8],
            [1, 2, keys, 8],
            [1, 2, keys, 8],
            [1, 1, queries, keys],
            [1, 4, queries, 8],
        ]
        .map(|shape| graph.create_value(DataType::Float32, static_shape(shape)));
        for id in [q, k, v, mask] {
            graph.add_input(id);
        }
        graph.add_output(y);
        graph.insert_node(Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v), Some(mask)],
            vec![y],
        ));
        let executable = crate::drift::graph::compile(&device, &graph)?;
        let mut data = vec![
            vec![0.; 4 * queries * 8],
            vec![0.; 2 * keys * 8],
            vec![f32::NAN; 2 * keys * 8],
            vec![f32::NEG_INFINITY; queries * keys],
            vec![0.; 4 * queries * 8],
        ];
        // Broadcast one bias across both KV groups. Masked NaNs must not
        // leak through zero probabilities, including on a fully masked row.
        for (head, values) in data[2].chunks_exact_mut(keys * 8).enumerate() {
            values[..8].fill(2.);
            values[(keys - 1) * 8..].fill(4. + 2. * head as f32);
        }
        for (i, row) in data[3].chunks_exact_mut(keys).enumerate() {
            if i % 3 != 0 {
                row[keys - 1] = 0.;
            }
            if i % 3 == 1 {
                row[0] = 0.;
            }
        }
        host_run(&executable, &mut data, &[0, 1, 2, 3], &[4])?;
        for (i, row) in data[4].chunks_exact(8).enumerate() {
            let group = (i / queries / 2) as f32;
            let expected = [0., 3. + group, 4. + 2. * group][(i % queries) % 3];
            assert_eq!(row, &[expected; 8], "keys={keys}, row={i}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_attention_simd_row_softmax_matches_scalar_rows() -> anyhow::Result<()> {
    use crate::attention::lowering::{simd_row_softmax, softmax};

    let device = metal_device()?;
    for keys in [256, 257, 1026, 3075, 4096] {
        let mut builder = device.builder()?;
        let scores = builder.input(Tensor::new([1, 2, 3, keys], Scalar::F32)?)?;
        let reference = softmax(&mut builder, scores.clone(), None, false)?;
        let parallel = simd_row_softmax(&mut builder, scores)?;
        let executable = builder.compile(&[reference, parallel])?;
        let keys = keys as usize;
        let count = keys * 6;
        let mut data = vec![vec![0.; count]; 3];
        for (row, scores) in data[0].chunks_exact_mut(keys).enumerate() {
            for (i, x) in scores.iter_mut().enumerate() {
                *x = match row {
                    0 => ((i * 43 % 113) as f32 - 120.) * 0.25,
                    1 => f32::NEG_INFINITY,
                    2 if i == 1 || i + 1 == keys => f32::INFINITY,
                    3 if i + 1 == keys => f32::NAN,
                    4 if i + 1 < keys => f32::NEG_INFINITY,
                    _ => -2.,
                };
            }
        }
        host_run(&executable, &mut data, &[0], &[1, 2])?;
        for (i, (&expected, &actual)) in data[1].iter().zip(&data[2]).enumerate() {
            assert!(
                (expected.is_nan() && actual.is_nan()) || expected == actual,
                "keys={keys}, index={i}, {expected} vs {actual}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_dense_prefill_keeps_adjacent_rows_independent() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    // Complete matrix tiles, an overlapping final key tile, paired queries
    // and the odd-row fallback. Even key counts keep both signs balanced.
    for (queries, keys, heads, kv_heads, dim) in [
        (1024, 1024, 1, 1, 512),
        (1056, 1030, 4, 2, 512),
        (1026, 1024, 1, 1, 512),
        (1027, 1024, 1, 1, 512),
        (750, 754, 4, 2, 128),
    ] {
        let mut graph = ir();
        graph.set_opset_import(String::new(), 29);
        let [q, k, v, y] = [
            (heads, queries),
            (kv_heads, keys),
            (kv_heads, keys),
            (heads, queries),
        ]
        .map(|(h, n)| graph.create_value(DataType::Float32, static_shape([1, h, n, dim])));
        for id in [q, k, v] {
            graph.add_input(id);
        }
        graph.add_output(y);
        graph.insert_node(Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v)],
            vec![y],
        ));
        let executable = crate::drift::graph::compile(&device, &graph)?;
        // Alternating logits +/-1, so each channel is scaled by +/-tanh(1).
        let signs = |n: usize, scale: f32| {
            (0..n * dim)
                .map(|i| if i / dim % 2 == 0 { scale } else { -scale })
                .collect::<Vec<_>>()
        };
        // Distinguish both output stripes and each KV bank. Copying the
        // lower 256 channels into the upper half must fail this comparison.
        let weighted = |len: usize, repeats: usize, scale: f32| {
            let mut values = signs(len * repeats * kv_heads, scale);
            for (i, x) in values.iter_mut().enumerate() {
                let bank = i / (len * repeats * dim);
                *x *= (1 + i % dim) as f32 / dim as f32 * if bank == 0 { 1.0 } else { -1.0 };
            }
            values
        };
        let queries_total = heads * queries;
        let keys_total = kv_heads * keys;
        let query = shared(&device, &signs(queries_total, 1.0 / (dim as f32).sqrt()))?;
        let key = shared(&device, &signs(keys_total, 1.0))?;
        let value = shared(&device, &weighted(keys, 1, 1.0))?;
        let mut out = device.allocate(queries_total * dim * 4, true)?;
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[
                query.span(0..queries_total * dim * 4)?,
                key.span(0..keys_total * dim * 4)?,
                value.span(0..keys_total * dim * 4)?,
            ],
            outputs: &[out.span(0..queries_total * dim * 4)?],
        }])?;
        assert!(
            max_abs_difference(
                out.host_bytes()?,
                &weighted(queries, heads / kv_heads, 1f32.tanh())
            ) < 1e-4
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_fixed_attention_aligns_queries_to_each_valid_prefix() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};
    let device = metal_device()?;
    for batch in [1, 3] {
        for queries in [1, 4] {
            let mut g = ir();
            g.set_opset_import("", 29);
            let q = value(&mut g, 0, [batch, 1, queries, 4]);
            let k = value(&mut g, 1, [batch, 1, 8, 4]);
            let v = value(&mut g, 2, [batch, 1, 8, 4]);
            let lengths =
                g.create_named_value("lengths", DataType::Int64, static_shape([batch as usize]));
            let y = value(&mut g, 4, [batch, 1, queries, 4]);
            g.set_inputs(vec![q, k, v, lengths]);
            g.add_output(y);
            let mut node = Node::new(
                NodeId(0),
                "Attention",
                vec![Some(q), Some(k), Some(v), None, None, None, Some(lengths)],
                vec![y],
            );
            node.attributes
                .insert("is_causal".into(), Attribute::Int(1));
            g.insert_node(node);
            let exec = crate::drift::graph::compile(&device, &g)?;
            for base in [4, 6] {
                // Zero scores give a uniform average of the visible positions.
                let mut data = vec![
                    vec![0.; (batch * queries * 4) as usize],
                    vec![0.; (batch * 8 * 4) as usize],
                    (0..batch * 8 * 4).map(|i| ((i / 4) % 8) as f32).collect(),
                    (0..batch)
                        .flat_map(|i| [f32::from_bits((base + i) as u32), 0.])
                        .collect(),
                    vec![f32::NAN; (batch * queries * 4) as usize],
                ];
                host_run(&exec, &mut data, &[0, 1, 2, 3], &[4])?;
                for (i, row) in data[4].chunks_exact(4).enumerate() {
                    let lane = i as i32 / queries;
                    let expected = (base + lane - queries + i as i32 % queries) as f32 * 0.5;
                    assert!(
                        row.iter().all(|&x| (x - expected).abs() < 1e-5),
                        "batch {batch}, query count {queries}, row {i}: {row:?} vs {expected}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_dense_attention_keeps_last_query_and_key() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    // Only the final key has a nonzero value. Only the final query assigns
    // extra weight to that key. Alternate signs across independent batches.
    for (batch, queries, keys, dim) in [
        (2, 1025, 1025, 64),
        (2, 1024, 1027, 64),
        (1, 375, 375, 128),
        (1, 751, 751, 128),
    ] {
        let mut graph = ir();
        graph.set_opset_import(String::new(), 29);
        let [q, k, v, y] = [queries, keys, keys, queries]
            .map(|n| graph.create_value(DataType::Float32, static_shape([batch, 1, n, dim])));
        for id in [q, k, v] {
            graph.add_input(id);
        }
        graph.add_output(y);
        graph.insert_node(Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v)],
            vec![y],
        ));
        let executable = crate::drift::graph::compile(&device, &graph)?;
        let last = |n: usize, scale: f32, alternate: bool| {
            let mut data = vec![0.; batch * n * dim];
            for (b, rows) in data.chunks_exact_mut(n * dim).enumerate() {
                rows[(n - 1) * dim..].fill(if alternate && b % 2 != 0 {
                    -scale
                } else {
                    scale
                });
            }
            data
        };
        let query = shared(&device, &last(queries, 1. / (dim as f32).sqrt(), false))?;
        let key = shared(&device, &last(keys, 1., false))?;
        let value = shared(&device, &last(keys, keys as f32, true))?;
        let qb = batch * queries * dim * 4;
        let kb = batch * keys * dim * 4;
        let mut out = device.allocate(qb, true)?;
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[query.span(0..qb)?, key.span(0..kb)?, value.span(0..kb)?],
            outputs: &[out.span(0..qb)?],
        }])?;
        let e = std::f32::consts::E;
        let mut expected = last(queries, keys as f32 * e / (keys as f32 - 1. + e), true);
        for (b, rows) in expected.chunks_exact_mut(queries * dim).enumerate() {
            rows[..(queries - 1) * dim].fill(if b % 2 == 0 { 1. } else { -1. });
        }
        assert!(max_abs_difference(out.host_bytes()?, &expected) < 1e-4);
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_local_prefill_clips_asymmetric_window_at_both_ends() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};
    let device = metal_device()?;
    let n = 39usize;
    let dim = 8;
    for (left, right) in [(0, 0), (16, 3), (2, 17), (5, 0), (7, 55)] {
        let mut graph = ir();
        graph.set_opset_import(String::new(), 29);
        let [q, k, v, y] = [2, 1, 1, 2]
            .map(|heads| graph.create_value(DataType::Float32, static_shape([1, heads, n, dim])));
        for id in [q, k, v] {
            graph.add_input(id);
        }
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v)],
            vec![y],
        );
        node.attributes
            .insert("left_window_size".into(), Attribute::Int(left as i64));
        node.attributes
            .insert("right_window_size".into(), Attribute::Int(right as i64));
        graph.insert_node(node);
        let executable = crate::drift::graph::compile(&device, &graph)?;
        // Equal logits average the visible absolute key positions.
        let q = shared(&device, &vec![0.; 2 * n * dim])?;
        let k = shared(&device, &vec![0.; n * dim])?;
        let v = shared(
            &device,
            &(0..n * dim).map(|i| (i / dim) as f32).collect::<Vec<_>>(),
        )?;
        let bytes = n * dim * 4;
        let mut out = device.allocate(2 * bytes, true)?;
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[q.span(0..2 * bytes)?, k.span(0..bytes)?, v.span(0..bytes)?],
            outputs: &[out.span(0..2 * bytes)?],
        }])?;
        let expected = (0..2 * n * dim)
            .map(|i| {
                let row = i / dim % n;
                (row.saturating_sub(left) + (row + right).min(n - 1)) as f32 * 0.5
            })
            .collect::<Vec<_>>();
        assert!(
            max_abs_difference(out.host_bytes()?, &expected) < 1e-4,
            "left={left}, right={right}"
        );
    }
    Ok(())
}

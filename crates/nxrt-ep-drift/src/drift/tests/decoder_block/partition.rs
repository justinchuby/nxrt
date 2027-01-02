use super::*;
use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, RUNTIME_DOMAIN, static_shape};

const DEPTH: usize = 64;
const WIDTH: usize = 2052;
const CUT: usize = 132;
const BYTES: usize = WIDTH * (DEPTH / 32) * 34;

fn graph(rows: usize, cut: usize, start: usize, expose: bool) -> Graph {
    let mut g = ir();
    g.set_opset_import(String::new(), 29);
    g.set_opset_import(RUNTIME_DOMAIN, 1);
    let shape = |width| static_shape([1, rows, width]);
    let x = g.create_value(DataType::Float32, shape(DEPTH));
    let w = g.create_value(DataType::Uint8, static_shape([BYTES]));
    let y = g.create_value(DataType::Float32, shape(WIDTH));
    g.add_input(x);
    g.add_input(w);
    let mut n = Node::new(
        NodeId(0),
        nxrt_ir::packed_matmul::OP,
        vec![Some(x), Some(w)],
        vec![y],
    );
    n.set_domain(RUNTIME_DOMAIN);
    n.version = Some(1);
    n.attributes
        .insert("format".into(), Attribute::String("gguf:q8_0".into()));
    n.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![WIDTH as i64, DEPTH as i64]),
    );
    g.insert_node(n);
    // Request the tail first. Its binding must survive sorting by offset.
    for (i, (a, b)) in [(start, WIDTH), (0, cut)].into_iter().enumerate() {
        let mut inputs = vec![Some(y)];
        for v in [a as i64, b as i64, -1] {
            inputs.push(Some(super::rotary::add_i64(&mut g, &[v])));
        }
        let z = g.create_value(DataType::Float32, shape(b - a));
        g.insert_node(Node::new(NodeId(i as u32 + 1), "Slice", inputs, vec![z]));
        g.add_output(z);
    }
    if expose {
        g.add_output(y);
    }
    g
}

#[test]
fn q8_partition_writes_both_slices_in_one_shader() -> anyhow::Result<()> {
    for rows in 2..=4 {
        let ports = super::super::record_shader_ports(|api| {
            let device = Device::open_device(api, 0)?;
            crate::drift::graph::compile(&device, &graph(rows, CUT, CUT, false))?;
            Ok(())
        })?;
        assert_eq!(ports, [(2, 2)]);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_q8_partition() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut weights = vec![0u8; BYTES];
    for (i, b) in weights.chunks_exact_mut(34).enumerate() {
        b[..2].copy_from_slice(&half::f16::from_f32(0.0625).to_bits().to_le_bytes());
        for (j, q) in b[2..].iter_mut().enumerate() {
            *q = (((i * 31 + j * 17) % 251) as i16 - 125) as u8;
        }
    }
    for (rows, cut, start, expose, eligible) in [
        (2, CUT, CUT, false, true),
        (3, CUT, CUT, false, true),
        (4, CUT, CUT, false, true),
        (3, CUT, CUT, true, false),
        (3, CUT, CUT - 4, false, false),
        (3, CUT, CUT + 4, false, false),
        (3, CUT + 1, CUT + 1, false, false),
        (5, CUT, CUT, false, false),
    ] {
        let g = graph(rows, cut, start, expose);
        let x: Vec<_> = (0..rows * DEPTH)
            .map(|i| ((i * 7 % 33) as f32 - 16.) / 32.)
            .collect();
        let mut expected = vec![Vec::new(); 2 + usize::from(expose)];
        for row in x.chunks_exact(DEPTH) {
            let y = q8_reference(&weights, row);
            expected[0].extend_from_slice(&y[start..]);
            expected[1].extend_from_slice(&y[..cut]);
            if expose {
                expected[2].extend_from_slice(&y);
            }
        }
        let check = |exe: &Executable| -> anyhow::Result<()> {
            let words = weights
                .chunks_exact(4)
                .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
                .collect();
            let mut buffers = vec![x.clone(), words];
            buffers.extend(expected.iter().map(|v| vec![0.; v.len()]));
            let outputs: &[usize] = if expose { &[2, 3, 4] } else { &[2, 3] };
            host_run(exe, &mut buffers, &[0, 1], outputs)?;
            for (values, want) in buffers[2..].iter().zip(&expected) {
                assert!(values == want, "incorrect partition for {rows} rows");
            }
            Ok(())
        };
        check(&crate::drift::graph::compile(&device, &g)?)?;
        if !eligible {
            continue;
        }
        #[cfg(feature = "fusion-ablation")]
        {
            let rule = crate::fusion::Rules::DriftQ8Partition;
            let mut api = device.api().clone();
            api.ablation = nxrt_optimizer::ablation::Ablation::default()
                .without_exact([rule.clone()])
                .observed();
            let disabled = Device::open_device(api, 0)?;
            check(&crate::drift::graph::compile(&disabled, &g)?)?;
            assert_eq!(disabled.api().ablation.snapshot()[&rule].skipped, 1);
            crate::drift::graph::check_replay(g, rule, "Q8Partition", check)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_q8_permuted_head_rows() -> anyhow::Result<()> {
    let device = metal_device()?;
    // Eight heads with odd slice counts put adjacent float4s on different
    // heads. Exercise both unsplit and split K, then the multi-tile fallback.
    for (rows, width) in [(2usize, 12usize), (3, 132), (4, 132), (5, 12)] {
        let (groups, channels, columns) = (2usize, 4usize, 6usize);
        let heads = groups * channels;
        let depth = heads * width;
        let mut weights = vec![0u8; columns * (depth / 32) * 34];
        for (i, block) in weights.chunks_exact_mut(34).enumerate() {
            block[..2].copy_from_slice(&half::f16::from_f32(0.125).to_bits().to_le_bytes());
            for (j, q) in block[2..].iter_mut().enumerate() {
                *q = ((i * 5 + j * 7) % 23) as u8;
            }
        }
        let mut g = ir();
        g.set_opset_import(String::new(), 29);
        g.set_opset_import(RUNTIME_DOMAIN, 1);
        let x = g.create_value(DataType::Float32, static_shape([1, rows, heads, width]));
        let w = g.create_value(DataType::Uint8, static_shape([weights.len()]));
        g.add_input(x);
        g.add_input(w);
        let grouped = g.create_value(
            DataType::Float32,
            static_shape([1, rows, groups, channels, width]),
        );
        let swapped = g.create_value(
            DataType::Float32,
            static_shape([1, rows, channels, groups, width]),
        );
        let flat = g.create_value(DataType::Float32, static_shape([1, rows, depth]));
        let y = g.create_value(DataType::Float32, static_shape([1, rows, columns]));
        let shape = super::rotary::add_i64(
            &mut g,
            &[1, rows as i64, groups as i64, channels as i64, width as i64],
        );
        let target = super::rotary::add_i64(&mut g, &[1, rows as i64, depth as i64]);
        g.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(x), Some(shape)],
            vec![grouped],
        ));
        let mut tr = Node::new(NodeId(1), "Transpose", vec![Some(grouped)], vec![swapped]);
        tr.attributes
            .insert("perm".into(), Attribute::Ints(vec![0, 1, 3, 2, 4]));
        g.insert_node(tr);
        g.insert_node(Node::new(
            NodeId(2),
            "Reshape",
            vec![Some(swapped), Some(target)],
            vec![flat],
        ));
        let mut mm = Node::new(
            NodeId(3),
            nxrt_ir::packed_matmul::OP,
            vec![Some(flat), Some(w)],
            vec![y],
        );
        mm.set_domain(RUNTIME_DOMAIN);
        mm.version = Some(1);
        mm.attributes
            .insert("format".into(), Attribute::String("gguf:q8_0".into()));
        mm.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![columns as i64, depth as i64]),
        );
        g.insert_node(mm);
        g.add_output(y);
        let x: Vec<_> = (0..rows * depth)
            .map(|i| ((i * 3 % 37) as f32 - 18.) / 32.)
            .collect();
        let mut expected = Vec::new();
        for row in x.chunks_exact(depth) {
            let mut values = Vec::new();
            for channel in 0..channels {
                for group in 0..groups {
                    let first = (group * channels + channel) * width;
                    values.extend_from_slice(&row[first..first + width]);
                }
            }
            expected.extend(q8_reference(&weights, &values));
        }
        let words = weights
            .chunks_exact(4)
            .map(|w| f32::from_ne_bytes(w.try_into().unwrap()))
            .collect();
        let mut buffers = vec![x, words, vec![0.; rows * columns]];
        let executable = crate::drift::graph::compile(&device, &g)?;
        host_run(&executable, &mut buffers, &[0, 1], &[2])?;
        assert_eq!(buffers[2], expected);
    }
    Ok(())
}

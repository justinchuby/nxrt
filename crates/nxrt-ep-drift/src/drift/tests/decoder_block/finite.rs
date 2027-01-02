use super::*;
use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
use std::sync::Arc;

fn check_graph(width: usize, limit: f32, expose: bool) -> Graph {
    let mut g = ir();
    let mut input = |dtype| g.create_value(dtype, static_shape([4, width]));
    let x = input(DataType::Float32);
    let mag = input(DataType::Float32);
    let yes = input(DataType::Bool);
    let no = input(DataType::Bool);
    let mask = input(DataType::Float32);
    let output = g.create_value(DataType::Float32, static_shape([4, 1]));
    let max = g.create_value(DataType::Float32, static_shape([]));
    g.set_initializer(
        max,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![],
            limit.to_le_bytes().to_vec(),
        ))),
    );
    let axes = super::rotary::add_i64(&mut g, &[-1]);
    g.add_input(x);
    for (id, (op, inputs, y)) in [
        ("Abs", vec![x], mag),
        ("LessOrEqual", vec![mag, max], yes),
        ("Not", vec![yes], no),
        ("Cast", vec![no], mask),
        ("ReduceMax", vec![mask, axes], output),
    ]
    .into_iter()
    .enumerate()
    {
        let mut node = Node::new(
            NodeId(id as u32),
            op,
            inputs.into_iter().map(Some).collect(),
            vec![y],
        );
        if op == "Cast" {
            node.attributes.insert("to".into(), Attribute::Int(1));
        }
        g.insert_node(node);
    }
    g.add_output(output);
    if expose {
        g.add_output(mask);
    }
    g
}

#[test]
fn finite_check_requires_closed_complete_rows() -> anyhow::Result<()> {
    let ports = |graph: Graph| {
        super::super::record_shader_ports(|api| {
            let device = Device::open_device(api, 0)?;
            crate::drift::graph::compile(&device, &graph)?;
            Ok(())
        })
    };
    assert_eq!(ports(check_graph(4096, f32::MAX, false))?, [(1, 1), (1, 1)]);
    Ok(())
}

fn check(exe: &Executable) -> anyhow::Result<()> {
    let n = 4096;
    let mut data = vec![f32::MAX; 4 * n];
    data[1] = -f32::MAX;
    data[n - 1] = -0.;
    data[n] = f32::INFINITY;
    data[2 * n + 256] = f32::NEG_INFINITY;
    data[4 * n - 1] = f32::from_bits(0xffc00001);
    let mut buffers = [data, vec![-1.; 4]];
    host_run(exe, &mut buffers, &[0], &[1])?;
    assert_eq!(buffers[1], [0., 1., 1., 1.]);
    buffers[0].fill(f32::from_bits(1));
    host_run(exe, &mut buffers, &[0], &[1])?;
    assert_eq!(buffers[1], [0.; 4]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_finite_check() -> anyhow::Result<()> {
    let device = metal_device()?;
    // Keep the threshold and every observable mask element intact when
    // fusion is ineligible. Exercise both full and partial tiles.
    for (width, limit, expose) in [
        (4096, 1., false),
        (4096, f32::MAX, true),
        (4095, f32::MAX, false),
        (4097, f32::MAX, false),
    ] {
        let fallback = check_graph(width, limit, expose);
        let exe = crate::drift::graph::compile(&device, &fallback)?;
        let mut data = vec![0.; 4 * width];
        data[width - 1] = 2.;
        data[2 * width] = f32::INFINITY;
        let mut values = [data, vec![-1.; 4], vec![-1.; 4 * width]];
        let outputs: &[usize] = if expose { &[1, 2] } else { &[1] };
        host_run(&exe, &mut values, &[0], outputs)?;
        assert_eq!(values[1], [if limit < 2. { 1. } else { 0. }, 0., 1., 0.]);
        if expose {
            for (i, &flag) in values[2].iter().enumerate() {
                assert_eq!(flag, if i == 2 * width { 1. } else { 0. });
            }
        }
    }
    let g = check_graph(4096, f32::MAX, false);
    #[cfg(feature = "fusion-ablation")]
    {
        let mut api = device.api().clone();
        api.ablation = nxrt_optimizer::ablation::Ablation::default()
            .without_exact([crate::fusion::Rules::DriftAnyNonFinite])
            .observed();
        let disabled = Device::open_device(api, 0)?;
        check(&crate::drift::graph::compile(&disabled, &g)?)?;
        assert_eq!(
            disabled.api().ablation.snapshot()[&crate::fusion::Rules::DriftAnyNonFinite].skipped,
            1
        );
    }
    check(&crate::drift::graph::compile(&device, &g)?)?;
    #[cfg(feature = "fusion-ablation")]
    crate::drift::graph::check_replay(
        g,
        crate::fusion::Rules::DriftAnyNonFinite,
        "AnyNonFinite",
        check,
    )?;
    Ok(())
}

fn paired_graph(op: &str, last: bool, expose: bool) -> Graph {
    let mut g = check_graph(4096, f32::MAX, expose);
    let index = g.create_value(DataType::Int64, static_shape([4, 1]));
    let mut n = Node::new(NodeId(5), op, vec![Some(g.inputs()[0])], vec![index]);
    n.attributes.insert("axis".into(), Attribute::Int(-1));
    n.attributes
        .insert("select_last_index".into(), Attribute::Int(last.into()));
    g.insert_node(n);
    g.add_output(index);
    g
}

#[test]
fn checked_max_requires_first_argmax() -> anyhow::Result<()> {
    let ports = |graph: Graph| {
        super::super::record_shader_ports(|api| {
            let device = Device::open_device(api, 0)?;
            crate::drift::graph::compile(&device, &graph)?;
            Ok(())
        })
    };
    assert_eq!(
        ports(paired_graph("ArgMax", false, false))?,
        [(1, 1), (1, 2)]
    );
    for g in [
        paired_graph("ArgMin", false, false),
        paired_graph("ArgMax", true, false),
    ] {
        assert!(!ports(g)?.contains(&(1, 2)));
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_checked_max() -> anyhow::Result<()> {
    let g = paired_graph("ArgMax", false, false);
    let run = |exe: &Executable, expose: bool| -> anyhow::Result<()> {
        let n = 4096;
        let mut x = vec![-1.; 4 * n];
        x[31] = -0.;
        x[n - 1] = 0.;
        x[n] = f32::NAN;
        x[n + 42] = 10.;
        x[2 * n + 55] = f32::NEG_INFINITY;
        x[2 * n + 3000] = 5.;
        x[3 * n + 129] = f32::from_bits(0xffc00001);
        x[4 * n - 1] = f32::INFINITY;
        let mut buffers = [x, vec![-1.; 4], vec![-1.; 8], vec![-1.; 4 * n]];
        let outputs: &[usize] = if expose { &[1, 3, 2] } else { &[1, 2] };
        host_run(exe, &mut buffers, &[0], outputs)?;
        if expose {
            for (&v, &mask) in buffers[0].iter().zip(&buffers[3]) {
                assert_eq!(mask, if v.is_finite() { 0. } else { 1. });
            }
        }
        assert_eq!(buffers[1], [0., 1., 1., 1.]);
        assert_eq!(
            buffers[2].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [31, 0, 0, 0, 3000, 0, 4095, 0]
        );
        Ok(())
    };
    let device = metal_device()?;
    let exposed = paired_graph("ArgMax", false, true);
    run(&crate::drift::graph::compile(&device, &exposed)?, true)?;
    let check = |exe: &Executable| run(exe, false);
    #[cfg(feature = "fusion-ablation")]
    {
        use crate::fusion::Rules;
        let mut api = device.api().clone();
        api.ablation = nxrt_optimizer::ablation::Ablation::default()
            .without_exact([Rules::DriftArgMaxWithNonFinite])
            .observed();
        let disabled = Device::open_device(api, 0)?;
        check(&crate::drift::graph::compile(&disabled, &g)?)?;
        let counts = disabled.api().ablation.snapshot();
        assert_eq!(counts[&Rules::DriftArgMaxWithNonFinite].skipped, 1);
        assert_eq!(counts[&Rules::DriftAnyNonFinite].changed, 1);
    }
    check(&crate::drift::graph::compile(&device, &g)?)?;
    #[cfg(feature = "fusion-ablation")]
    crate::drift::graph::check_replay(
        g,
        crate::fusion::Rules::DriftArgMaxWithNonFinite,
        "ArgMaxWithNonFinite",
        check,
    )?;
    Ok(())
}

use super::*;

#[test]
fn view_capable_identity_materializes_into_external_output_binding() {
    use crate::tensor::DeviceBindingSpec;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![y]));

    let ep = auto_detect_cpu_ep().unwrap();
    let mut exec = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::clone(&ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let mut x_binding = DeviceIoBinding::allocate(
        Arc::clone(&ep),
        DeviceBindingSpec {
            input_name: "x".into(),
            bind_input: true,
            output_name: None,
            dtype: DataType::Float32,
            physical_shape: vec![4],
            logical_shape: vec![4],
            expose_logical_input_shape: false,
            decode_freeze_safe_mask: false,
            fixed_physical_strides: false,
            allocation_bytes: None,
            committed_ranges: None,
        },
    )
    .unwrap();
    let mut y_binding = DeviceIoBinding::allocate(
        Arc::clone(&ep),
        DeviceBindingSpec {
            input_name: "y".into(),
            bind_input: false,
            output_name: Some("y".into()),
            dtype: DataType::Float32,
            physical_shape: vec![4],
            logical_shape: vec![4],
            expose_logical_input_shape: false,
            decode_freeze_safe_mask: false,
            fixed_physical_strides: false,
            allocation_bytes: None,
            committed_ranges: None,
        },
    )
    .unwrap();

    let input_vals = [1.5f32, -2.25, 3.0, 4.75];
    let in_bytes: Vec<u8> = input_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let nan_bytes: Vec<u8> = [f32::NAN; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
    x_binding.write_bytes(0, &in_bytes).unwrap();
    y_binding.write_bytes(0, &nan_bytes).unwrap();

    let mut bindings = vec![x_binding, y_binding];
    exec.run_with_device_bindings(&[], &mut bindings).unwrap();

    let out_bytes = bindings[1].read_bytes().unwrap();
    let out_vals: Vec<f32> = out_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(out_vals, input_vals);
}

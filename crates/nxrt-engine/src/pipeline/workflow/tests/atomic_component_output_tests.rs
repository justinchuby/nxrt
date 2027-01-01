use super::*;

fn component_with_packed_outputs() -> nxrt_metadata::WorkflowComponent {
    serde_yaml::from_str(
        r#"
implementation: { kind: binding }
ports:
  inputs: {}
  outputs:
    good:
      dtype: int64
      shape: [batch]
      batch_layout: { kind: request_aligned, axis: 0 }
    packed:
      dtype: int64
      shape: [items]
      batch_layout:
        kind: token_packed
        axis: 0
        levels:
          - { offsets: packed_offsets, owner: packed_owner }
    packed_offsets:
      dtype: int64
      shape: [offset_rows]
      batch_layout: { kind: shared }
    packed_owner:
      dtype: int64
      shape: [owner_rows]
      batch_layout: { kind: shared }
"#,
    )
    .expect("component")
}

fn output_bindings() -> BTreeMap<String, String> {
    BTreeMap::from([
        ("good".to_string(), "good_value".to_string()),
        ("packed".to_string(), "packed_value".to_string()),
        (
            "packed_offsets".to_string(),
            "packed_offsets_value".to_string(),
        ),
        ("packed_owner".to_string(), "packed_owner_value".to_string()),
    ])
}

fn produced_packed_outputs(offsets: &[i64], owners: &[i64]) -> Vec<(String, Value)> {
    vec![
        (
            "good".to_string(),
            Value::from_slice_i64(&[7], &[1]).expect("good"),
        ),
        (
            "packed".to_string(),
            Value::from_slice_i64(&[10, 11], &[2]).expect("packed"),
        ),
        (
            "packed_offsets".to_string(),
            Value::from_slice_i64(offsets, &[offsets.len() as i64]).expect("offsets"),
        ),
        (
            "packed_owner".to_string(),
            Value::from_slice_i64(owners, &[owners.len() as i64]).expect("owners"),
        ),
    ]
}

#[test]
fn malformed_packed_output_publishes_no_sibling_outputs() {
    let mut values = PipelineTensors::default();
    let error = validate_and_publish_component_outputs(
        "encoder",
        &component_with_packed_outputs(),
        &BTreeMap::new(),
        &output_bindings(),
        produced_packed_outputs(&[0, 1], &[0]),
        &mut values,
        &mut HashMap::new(),
        &std::collections::HashSet::new(),
        None,
        1,
    )
    .expect_err("the packed terminal extent must be validated before publication");

    assert!(matches!(
        error.downcast_ref::<super::super::batching::BatchContractError>(),
        Some(super::super::batching::BatchContractError::TerminalExtent { .. })
    ));
    assert!(
        output_bindings()
            .values()
            .all(|value| !values.contains_key(value)),
        "no output may become visible when any sibling output is malformed"
    );
}

#[test]
fn packed_output_request_count_must_match_the_inputs() {
    let mut values = PipelineTensors::default();
    let error = validate_and_publish_component_outputs(
        "encoder",
        &component_with_packed_outputs(),
        &BTreeMap::new(),
        &output_bindings(),
        produced_packed_outputs(&[0, 1, 2], &[0, 1]),
        &mut values,
        &mut HashMap::new(),
        &std::collections::HashSet::new(),
        None,
        1,
    )
    .expect_err("two output owners cannot be published for one input request");

    assert!(matches!(
        error.downcast_ref::<super::super::batching::BatchContractError>(),
        Some(super::super::batching::BatchContractError::RequestExtent { .. })
    ));
    assert!(values.is_empty());
}

#[test]
fn ownership_companions_are_not_planned_as_native_device_outputs() {
    let declaration = component_with_packed_outputs();
    let shapes = resolve_component_output_shapes(
        &declaration,
        &output_bindings(),
        &HashMap::from([
            ("batch".to_string(), 1),
            ("items".to_string(), 2),
            ("offset_rows".to_string(), 2),
            ("owner_rows".to_string(), 2),
        ]),
        &std::collections::HashSet::new(),
        None,
        None,
    );

    assert_eq!(shapes.get("packed"), Some(&vec![2]));
    assert_eq!(shapes.get("good"), Some(&vec![1]));
    assert!(!shapes.contains_key("packed_offsets"));
    assert!(!shapes.contains_key("packed_owner"));
}

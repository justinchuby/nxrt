use super::*;

#[test]
fn scalar_active_control_broadcasts_across_generation_requests() {
    assert_eq!(
        active_generation_request_count(&[true], None, 2).expect("broadcast active rows"),
        2
    );
    assert_eq!(
        active_generation_request_count(&[false], None, 2).expect("broadcast inactive rows"),
        0
    );
}

#[test]
fn generation_activity_applies_row_selection_after_broadcast() {
    let row_plan = RowPlan::select(3, vec![2, 0]).expect("valid row selection");
    assert_eq!(
        active_generation_request_count(&[true], Some(&row_plan), 3)
            .expect("selected broadcast active rows"),
        2
    );
    assert_eq!(
        active_generation_request_count(&[true, false, false], Some(&row_plan), 3)
            .expect("selected per-request active rows"),
        1
    );
}

#[test]
fn generation_activity_rejects_mismatched_cardinality() {
    let error = active_generation_request_count(&[true, false], None, 3)
        .expect_err("mismatched active cardinality must fail");
    assert!(
        error.to_string().contains("2 rows for 3 logical requests"),
        "{error:#}"
    );
}

#[test]
fn text_assembly_is_admitted_as_an_api_boundary_adapter() {
    assert!(supports_workflow_adapter("onnx-genai.text-assembly", "1"));
}

#[test]
fn batched_loop_predicate_preserves_rows() {
    let mut values = PipelineTensors::new();
    values.insert(
        "done".to_string(),
        Value::from_raw_bytes(vec![0, 1], &[2], DataType::Bool).expect("bool tensor"),
    );

    assert_eq!(
        workflow_bool_rows(&values, "done").expect("batched predicate"),
        [false, true]
    );
}

#[test]
fn batched_branch_key_is_not_silently_reduced() {
    let mut values = PipelineTensors::new();
    values.insert(
        "case".to_string(),
        Value::from_slice_i64(&[0, 1], &[2]).expect("integer tensor"),
    );

    let error = workflow_scalar_key(&values, "case").expect_err("batched branch key fails");
    assert!(error.to_string().contains("exactly one value"));
}

#[test]
fn inactive_rows_keep_their_previous_carry() {
    let current = Value::from_slice_i64(&[1, 2, 3, 4], &[2, 2]).expect("current");
    let next = Value::from_slice_i64(&[10, 20, 30, 40], &[2, 2]).expect("next");
    let state: nxrt_metadata::WorkflowStateCell = serde_yaml::from_str(
        "contract: { dtype: int64, shape: [batch, 2], batch_layout: { kind: \
             request_aligned, axis: 0 } }\nscope: invocation\ninitializer: initial\nrecurrence: { \
             kind: invariant }",
    )
    .expect("state");
    let merged =
        merge_inactive_rows(&current, &next, &[true, false], &state).expect("merge active rows");
    assert_eq!(merged.to_vec_i64().expect("merged values"), [10, 20, 3, 4]);
}

#[test]
fn inactive_requests_keep_all_of_their_expanded_guidance_rows() {
    let current = Value::from_slice_i64(&[1, 2, 3, 4, 5, 6, 7, 8], &[4, 2]).expect("current");
    let next = Value::from_slice_i64(&[10, 20, 30, 40, 50, 60, 70, 80], &[4, 2]).expect("next");
    let state: nxrt_metadata::WorkflowStateCell = serde_yaml::from_str(
        "contract: { dtype: int64, shape: [guidance_rows, 2], batch_layout: { \
             kind: request_expanded, axis: 0, factor: 2 } }\nscope: invocation\ninitializer: \
             initial\nrecurrence: { kind: invariant }",
    )
    .expect("state");
    let merged = merge_inactive_rows(&current, &next, &[true, false], &state)
        .expect("merge expanded request rows");
    assert_eq!(
        merged.to_vec_i64().expect("merged values"),
        [10, 20, 30, 40, 5, 6, 7, 8]
    );
}

#[test]
fn inactive_rows_keep_their_prefix_when_dense_state_grows() {
    let current = Value::from_slice_i64(&[1, 2, 3, 4], &[2, 2]).expect("current");
    let next = Value::from_slice_i64(&[10, 20, 30, 40, 50, 60], &[2, 3]).expect("next");
    let state: nxrt_metadata::WorkflowStateCell = serde_yaml::from_str(
        "contract: { dtype: int64, shape: [batch, context], batch_layout: { kind: \
             request_aligned, axis: 0 } }\nscope: invocation\ninitializer: initial\nrecurrence: { \
             kind: growing, axis: 1, increment: one, max: limit }",
    )
    .expect("state");
    let merged =
        merge_inactive_rows(&current, &next, &[true, false], &state).expect("merge growing rows");
    assert_eq!(
        merged.to_vec_i64().expect("merged values"),
        [10, 20, 30, 3, 4, 60]
    );
}

#[test]
fn inactive_rows_follow_the_declared_nonleading_batch_axis() {
    let current = Value::from_slice_i64(&[1, 2, 3, 4], &[2, 2]).expect("current");
    let next = Value::from_slice_i64(&[10, 20, 30, 40], &[2, 2]).expect("next");
    let state: nxrt_metadata::WorkflowStateCell = serde_yaml::from_str(
        "contract: { dtype: int64, shape: [features, batch], batch_layout: { kind: \
             request_aligned, axis: 1 } }\nscope: invocation\ninitializer: initial\nrecurrence: { \
             kind: invariant }",
    )
    .expect("state");
    let merged =
        merge_inactive_rows(&current, &next, &[true, false], &state).expect("merge active rows");
    assert_eq!(merged.to_vec_i64().expect("merged values"), [10, 2, 30, 4]);
}

#[test]
fn shared_loop_output_remains_available_for_multiple_carries() {
    let mut values = PipelineTensors::new();
    values.insert(
        "body.output".to_string(),
        Value::from_slice_i64(&[7, 8], &[2]).expect("body output"),
    );

    let first = share_workflow_value(&mut values, "body.output").expect("first carry alias");
    let second = share_workflow_value(&mut values, "body.output").expect("second carry alias");

    assert_eq!(first.to_vec_i64().expect("first values"), [7, 8]);
    assert_eq!(second.to_vec_i64().expect("second values"), [7, 8]);
    assert_eq!(
        values["body.output"]
            .to_vec_i64()
            .expect("retained output values"),
        [7, 8]
    );
}

#[test]
fn row_emit_slices_each_runtime_prefix_and_suppresses_guarded_rows() {
    let tensor = Value::from_slice_i64(&[10, 11, 12, 20, 21, 22], &[2, 3]).expect("row tensor");
    let mut values = PipelineTensors::new();
    let mut counts = HashMap::new();
    let mut telemetry = WorkflowRunTelemetry::default();
    let contract: TensorContract =
        serde_yaml::from_str("{ dtype: int64, shape: [batch, sequence] }").expect("contract");
    emit_workflow_rows(
        &mut values,
        &tensor,
        "token",
        "tokens",
        &contract,
        &WorkflowEmitMode::Replace,
        Some(&[true, false][..]),
        Some(&[2, 1][..]),
        None,
        &mut counts,
        &mut telemetry,
        &HashMap::new(),
        &std::collections::HashSet::new(),
    )
    .expect("row emit");

    assert_eq!(
        values["tokens.row.0"]
            .to_vec_i64()
            .expect("first row values"),
        [10, 11]
    );
    assert!(!values.contains_key("tokens.row.1"));
    assert_eq!(telemetry.emit_events, 1);
}

#[test]
fn single_row_vector_control_still_uses_ragged_output_namespace() {
    let tensor = Value::from_slice_i64(&[10, 11, 12], &[1, 3]).expect("row tensor");
    let mut values = PipelineTensors::new();
    let mut counts = HashMap::new();
    let mut telemetry = WorkflowRunTelemetry::default();
    let contract: TensorContract =
        serde_yaml::from_str("{ dtype: int64, shape: [batch, sequence] }").expect("contract");
    emit_workflow_rows(
        &mut values,
        &tensor,
        "token",
        "tokens",
        &contract,
        &WorkflowEmitMode::Replace,
        None,
        Some(&[2][..]),
        None,
        &mut counts,
        &mut telemetry,
        &HashMap::new(),
        &std::collections::HashSet::new(),
    )
    .expect("row emit");
    assert_eq!(
        values["tokens.row.0"].to_vec_i64().expect("row values"),
        [10, 11]
    );
    assert!(!values.contains_key("tokens"));
}

#[test]
fn row_replace_without_ragged_length_preserves_declared_extent_validation() {
    let tensor = Value::from_slice_i64(&[10, 11, 12], &[1, 3]).expect("row tensor");
    let contract: TensorContract =
        serde_yaml::from_str("{ dtype: int64, shape: [batch, 4] }").expect("contract");
    let error = emit_workflow_rows(
        &mut PipelineTensors::new(),
        &tensor,
        "token",
        "tokens",
        &contract,
        &WorkflowEmitMode::Replace,
        Some(&[true][..]),
        None,
        None,
        &mut HashMap::new(),
        &mut WorkflowRunTelemetry::default(),
        &HashMap::new(),
        &std::collections::HashSet::new(),
    )
    .expect_err("fixed output extent must be checked");
    let message = error.to_string();
    assert!(message.contains("axis 1 is 3, expected 4"), "{message}");
}

#[test]
fn row_emit_keeps_every_active_row_in_its_own_positional_slot() {
    let tensor = Value::from_slice_i64(&[10, 20], &[2, 1]).expect("row tensor");
    let contract: TensorContract =
        serde_yaml::from_str("{ dtype: int64, shape: [batch, sequence] }").expect("contract");
    let mut values = PipelineTensors::new();
    let mut telemetry = WorkflowRunTelemetry::default();
    emit_workflow_rows(
        &mut values,
        &tensor,
        "token",
        "tokens",
        &contract,
        &WorkflowEmitMode::Append,
        Some(&[true, true]),
        Some(&[1, 1]),
        None,
        &mut HashMap::new(),
        &mut telemetry,
        &HashMap::new(),
        &std::collections::HashSet::new(),
    )
    .expect("row emit");
    // Two rows that would previously have collided on a duplicated identity
    // now occupy distinct positions, so no identity uniqueness check is
    // needed and none can be violated.
    assert_eq!(values["tokens.row.0"].to_vec_i64().expect("row 0"), [10]);
    assert_eq!(values["tokens.row.1"].to_vec_i64().expect("row 1"), [20]);
    assert_eq!(
        telemetry.row_outputs["tokens"],
        vec!["tokens.row.0".to_string(), "tokens.row.1".to_string()]
    );
}

#[test]
fn true_zero_length_row_emits_an_empty_value() {
    let tensor = Value::from_slice_i64(&[10], &[1, 1]).expect("row tensor");
    let contract: TensorContract =
        serde_yaml::from_str("{ dtype: int64, shape: [batch, sequence] }").expect("contract");
    let mut values = PipelineTensors::new();
    let mut telemetry = WorkflowRunTelemetry::default();
    emit_workflow_rows(
        &mut values,
        &tensor,
        "token",
        "tokens",
        &contract,
        &WorkflowEmitMode::Append,
        Some(&[true]),
        Some(&[0]),
        None,
        &mut HashMap::new(),
        &mut telemetry,
        &HashMap::new(),
        &std::collections::HashSet::new(),
    )
    .expect("zero-length emit");
    assert_eq!(values["tokens.row.0"].shape(), [1, 0]);
    assert_eq!(
        telemetry.row_outputs["tokens"].first().map(String::as_str),
        Some("tokens.row.0")
    );
}

#[test]
fn growing_state_uses_recurrence_instead_of_freezing_its_symbol() {
    let contract: TensorContract =
        serde_yaml::from_str("{ dtype: int64, shape: [batch, sequence] }").expect("contract");
    let mut symbols = HashMap::new();
    let dynamic_symbols = std::collections::HashSet::from(["sequence".to_string()]);
    let current = Value::from_slice_i64(&[1, 2], &[1, 2]).expect("current");
    let next = Value::from_slice_i64(&[1, 2, 3], &[1, 3]).expect("next");
    validate_workflow_value(
        "current",
        &current,
        &contract,
        &mut symbols,
        &dynamic_symbols,
    )
    .expect("current contract");
    validate_workflow_value("next", &next, &contract, &mut symbols, &dynamic_symbols)
        .expect("growing symbol remains dynamic");

    let state: nxrt_metadata::WorkflowStateCell = serde_yaml::from_str(
        r#"
contract: { dtype: int64, shape: [batch, sequence] }
scope: invocation
initializer: initial
recurrence: { kind: growing, axis: 1, increment: accepted, max: max_context }
"#,
    )
    .expect("state");
    let mut values = PipelineTensors::new();
    values.insert(
        "accepted".to_string(),
        Value::from_slice_i64(&[1], &[]).expect("increment"),
    );
    values.insert(
        "max_context".to_string(),
        Value::from_slice_i64(&[4], &[]).expect("limit"),
    );
    validate_state_recurrence("tokens", &current, &next, &state, &values)
        .expect("bounded growth validates");

    let invalid = Value::from_slice_i64(&[1, 2, 3, 4], &[1, 4]).expect("invalid next");
    let error = validate_state_recurrence("tokens", &current, &invalid, &state, &values)
        .expect_err("wrong increment fails");
    assert!(error.to_string().contains("expected 3"));
}

#[test]
fn kv_service_accepts_per_row_growth_controls() {
    let state: nxrt_metadata::WorkflowStateCell = serde_yaml::from_str(
        r#"
contract: { dtype: int64, shape: [batch, sequence] }
scope: invocation
initializer: initial
recurrence: { kind: growing, axis: 1, increment: accepted, max: max_context }
service_group: decoder_cache
"#,
    )
    .expect("state");
    let current = Value::from_slice_i64(&[1, 2, 3, 4], &[2, 2]).expect("current");
    let next = Value::from_slice_i64(&[1, 2, 9, 3, 4, 0], &[2, 3]).expect("next");
    let mut values = PipelineTensors::new();
    values.insert(
        "accepted".to_string(),
        Value::from_slice_i64(&[1, 0], &[2]).expect("per-row growth"),
    );
    values.insert(
        "max_context".to_string(),
        Value::from_slice_i64(&[4], &[]).expect("limit"),
    );
    validate_state_recurrence("cache", &current, &next, &state, &values)
        .expect("KV service owns per-row logical lengths");
}

#[test]
fn literals_and_append_support_declared_runtime_dtypes() {
    let int_contract: TensorContract =
        serde_yaml::from_str("{ dtype: int16, shape: [2] }").expect("contract");
    let integer = workflow_literal_value(
        &LiteralValue::Scalar(ScalarValue::Integer(7)),
        &int_contract,
    )
    .expect("int16 literal");
    assert_eq!(integer.dtype(), DataType::Int16);

    let half_contract: TensorContract =
        serde_yaml::from_str("{ dtype: float16, shape: [2] }").expect("contract");
    let left = workflow_literal_value(
        &LiteralValue::Scalar(ScalarValue::Float(1.0)),
        &half_contract,
    )
    .expect("half literal");
    let right = workflow_literal_value(
        &LiteralValue::Scalar(ScalarValue::Float(2.0)),
        &half_contract,
    )
    .expect("half literal");
    let appended = append_workflow_value(&left, &right, 0).expect("half append");
    assert_eq!(appended.dtype(), DataType::Float16);
    assert_eq!(appended.shape(), &[4]);
}

#[test]
fn empty_element_literals_preserve_declared_dtype_and_zero_extent() {
    for (name, dtype) in [
        ("float16", DataType::Float16),
        ("int64", DataType::Int64),
        ("bool", DataType::Bool),
    ] {
        let contract: TensorContract =
            serde_yaml::from_str(&format!("{{ dtype: {name}, shape: [1, 1, 0, 2] }}")).unwrap();
        let literal = LiteralValue::Elements(Vec::new());
        let value = workflow_literal_value(&literal, &contract).unwrap();
        assert_eq!(value.dtype(), dtype);
        assert_eq!(value.shape(), &[1, 1, 0, 2]);
        let nonempty: TensorContract =
            serde_yaml::from_str(&format!("{{ dtype: {name}, shape: [1] }}")).unwrap();
        let Err(error) = workflow_literal_value(&literal, &nonempty) else {
            panic!("empty elements must refuse a nonempty contract");
        };
        assert!(error.to_string().contains("contract holds 1"));
    }
}

#[test]
fn element_literals_carry_per_position_constants() {
    // Interleaved full-duplex models publish a per-stream delay pattern; it
    // is a tensor constant, not a broadcast scalar.
    let contract: TensorContract =
        serde_yaml::from_str("{ dtype: int64, shape: [5] }").expect("contract");
    let delays = LiteralValue::Elements(vec![
        ScalarValue::Integer(0),
        ScalarValue::Integer(0),
        ScalarValue::Integer(1),
        ScalarValue::Integer(1),
        ScalarValue::Integer(1),
    ]);
    let value = workflow_literal_value(&delays, &contract).expect("delay literal");
    assert_eq!(value.dtype(), DataType::Int64);
    assert_eq!(value.shape(), &[5]);
    assert_eq!(value.to_vec_i64().expect("elements"), vec![0, 0, 1, 1, 1]);

    let short = LiteralValue::Elements(vec![ScalarValue::Integer(0)]);
    let Err(error) = workflow_literal_value(&short, &contract) else {
        panic!("element count must be checked against the contract");
    };
    assert!(error.to_string().contains("elements"), "{error}");
}

#[test]
fn append_interleaves_along_a_non_final_axis() {
    // Video frames grow along axis 2 of [batch, channels, frames, height],
    // so appending must interleave per (batch, channel) slice instead of
    // concatenating at the end of the buffer like a token sequence does.
    let previous = Value::from_slice_i64(&[1, 2, 3, 4], &[1, 2, 1, 2]).expect("published frames");
    let next = Value::from_slice_i64(&[5, 6, 7, 8], &[1, 2, 1, 2]).expect("next chunk");

    let appended = append_workflow_value(&previous, &next, 2).expect("temporal append");

    assert_eq!(appended.shape(), &[1, 2, 2, 2]);
    assert_eq!(
        appended.to_vec_i64().expect("appended frames"),
        // channel 0 keeps [1, 2] then [5, 6]; channel 1 keeps [3, 4] then [7, 8]
        [1, 2, 5, 6, 3, 4, 7, 8]
    );

    let last_axis = append_workflow_value(&previous, &next, 3).expect("trailing append");
    assert_eq!(last_axis.shape(), &[1, 2, 1, 4]);
    assert_eq!(
        last_axis.to_vec_i64().expect("appended row"),
        [1, 2, 5, 6, 3, 4, 7, 8]
    );

    assert!(
        append_workflow_value(&previous, &next, 4).is_err(),
        "axis must be within rank"
    );
}

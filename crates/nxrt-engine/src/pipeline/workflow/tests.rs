use super::*;

#[cfg(test)]
mod missing_input_tests {
    use super::*;

    #[test]
    fn a_missing_required_input_is_recognized_through_the_context_wrapped_around_it() {
        let raw =
            anyhow::anyhow!("{MISSING_REQUIRED_INPUT}'encoder.pixel_values' was not supplied");
        assert!(is_missing_required_input(&raw));
        assert!(is_missing_required_input(
            &raw.context("decoder forward failed")
        ));
    }

    #[test]
    fn an_unrelated_failure_is_not_mistaken_for_a_missing_input() {
        let oom = anyhow::anyhow!("cuda_ep: cuMemAlloc: CUDA_ERROR_OUT_OF_MEMORY")
            .context("decoder forward failed");
        assert!(!is_missing_required_input(&oom));

        // An input the request supplied but the workflow never declared is a
        // caller/package mismatch, not a forgotten attachment, so it must not be
        // advised as one.
        let undeclared = anyhow::anyhow!(
            "workflow request supplied undeclared application inputs: [\"encoder.pixel_values\"]"
        );
        assert!(!is_missing_required_input(&undeclared));
    }
}

#[cfg(test)]
mod servingless_generation_tests {
    use super::*;

    fn contract(yaml: &str) -> nxrt_metadata::TensorContract {
        serde_yaml::from_str(yaml).expect("test token contract")
    }

    #[test]
    fn servingless_generation_requires_a_provably_single_physical_lane() {
        let is_single_lane = |contract: &nxrt_metadata::TensorContract, symbols: &_| {
            GenerationTokenOutput::new("tokens", contract, true).is_ok_and(|output| {
                output
                    .servingless_contract_is_single_lane(contract, symbols)
                    .unwrap()
            })
        };
        let symbols = HashMap::from([("batch".to_string(), 1)]);
        for contract in [
            contract("dtype: int64\nshape: [1, 1]\nbatch_layout: { kind: shared }\n"),
            contract("dtype: int64\nshape: [tokens]\nbatch_layout: { kind: shared }\n"),
            contract(
                "dtype: int64\nshape: [1, 1]\nbatch_layout: { kind: request_aligned, axis: 0 }\n",
            ),
            contract(
                "dtype: int64\nshape: [1, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 1 }\n",
            ),
            contract(
                "dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: request_aligned, axis: 0 }\n",
            ),
            contract(
                "dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 1 }\n",
            ),
        ] {
            assert!(is_single_lane(&contract, &symbols));
        }

        let two_requests = HashMap::from([("batch".to_string(), 2)]);
        let unresolved = HashMap::new();
        for (contract, symbols) in [
            (
                contract("dtype: int64\nshape: [2, 1]\nbatch_layout: { kind: shared }\n"),
                &symbols,
            ),
            (
                contract("dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: shared }\n"),
                &two_requests,
            ),
            (
                contract("dtype: int64\nshape: [Any, 1]\nbatch_layout: { kind: shared }\n"),
                &symbols,
            ),
            (
                contract("dtype: int64\nshape: [1, 1, 1]\nbatch_layout: { kind: shared }\n"),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [2, 1]\nbatch_layout: { kind: request_aligned, axis: 0 }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [1, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 2 }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [2, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 2 }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 2 }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: request_expanded, axis: 0, factor: 2 }\n",
                ),
                &two_requests,
            ),
            (
                contract(
                    "dtype: int64\nshape: [Any, 1]\nbatch_layout: { kind: request_aligned, axis: 0 }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [batch, 1]\nbatch_layout: { kind: request_aligned, axis: 0 }\n",
                ),
                &unresolved,
            ),
            (
                contract(
                    "dtype: int64\nshape: [items, 1]\nbatch_layout: { kind: token_packed, axis: 0, levels: [{ offsets: offsets, owner: owner }] }\n",
                ),
                &symbols,
            ),
            (
                contract(
                    "dtype: int64\nshape: [1, 1]\nbatch_layout: { kind: runtime_sequence_state }\n",
                ),
                &symbols,
            ),
        ] {
            assert!(!is_single_lane(&contract, symbols));
        }
    }
}

#[cfg(test)]
mod delivery_only_append_tests {
    use super::*;

    #[test]
    fn selected_delivery_slot_retains_one_chunk_while_ordinary_append_keeps_aggregate()
    -> anyhow::Result<()> {
        let mut selected = None;
        let mut ordinary = None;
        for i in 0..64 {
            let chunk = || Value::from_slice_f32(&[i as f32; 6], &[1, 2, 3]);
            selected = Some(retain_append_value(
                selected.as_ref(),
                chunk()?,
                Some(2),
                true,
            )?);
            ordinary = Some(retain_append_value(
                ordinary.as_ref(),
                chunk()?,
                Some(2),
                false,
            )?);
            assert_eq!(selected.as_ref().unwrap().shape(), &[1, 2, 3]);
            assert_eq!(selected.as_ref().unwrap().to_vec_f32()?, vec![i as f32; 6]);
            assert_eq!(ordinary.as_ref().unwrap().shape(), &[1, 2, 3 * (i + 1)]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod workflow_scalar_tests;

#[cfg(test)]
mod workflow_sampling_binding_tests;

/// The node-host seam: a runtime executor runs, or the declared step fails.
#[cfg(test)]
mod node_host_tests {
    use super::*;

    fn batching_workflow(implementation: &str) -> WorkflowSpec {
        serde_yaml::from_str(&format!(
            r#"
manifest: {{}}
inputs: {{}}
outputs: {{}}
components:
  encoder:
    implementation: {implementation}
    contract: {{ id: onnx-genai.token-policy, version: "1" }}
    batch_capacity:
      budgets:
        - {{ dimensions: [items], max_total: 1 }}
    ports:
      inputs:
        payload:
          dtype: int64
          shape: [items]
          batch_layout:
            kind: token_packed
            axis: 0
            levels:
              - {{ offsets: offsets, owner: owner }}
        offsets:
          dtype: int64
          shape: [offset_rows]
          batch_layout: {{ kind: shared }}
        owner:
          dtype: int64
          shape: [owner_rows]
          batch_layout: {{ kind: shared }}
      outputs: {{}}
state: {{}}
steps: []
"#
        ))
        .expect("test workflow")
    }

    fn request_aligned_workflow() -> WorkflowSpec {
        serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  rows:
    contract:
      dtype: int64
      shape: [batch, hidden]
      batch_layout: { kind: request_aligned, axis: 0 }
    role: { kind: opaque }
    source: { kind: application, name: rows }
outputs: {}
components:
  encoder:
    implementation: { kind: onnx, artifact: encoder.onnx }
    contract: { id: onnx-genai.token-policy, version: "1" }
    ports:
      inputs:
        rows:
          dtype: int64
          shape: [batch, hidden]
          batch_layout: { kind: request_aligned, axis: 0 }
      outputs: {}
state: {}
steps: []
"#,
        )
        .expect("request-aligned workflow")
    }

    fn shared_branch_workflow() -> WorkflowSpec {
        serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  rows:
    contract:
      dtype: int64
      shape: [batch, hidden]
      batch_layout: { kind: request_aligned, axis: 0 }
    role: { kind: opaque }
    source: { kind: application, name: rows }
  seed:
    contract:
      dtype: int64
      shape: [seed_items]
      batch_layout: { kind: shared }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  choose:
    contract:
      dtype: int64
      shape: [one]
      batch_layout: { kind: shared }
    role: { kind: opaque }
    source: { kind: application, name: choose }
outputs: {}
components:
  encoder:
    implementation: { kind: onnx, artifact: encoder.onnx }
    contract: { id: onnx-genai.token-policy, version: "1" }
    batch_capacity: {}
    ports:
      inputs:
        seed:
          dtype: int64
          shape: [seed_items]
          batch_layout: { kind: shared }
      outputs:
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
state: {}
steps:
  - kind: branch
    predicate: choose
    cases:
      "1":
        kind: invoke
        component: encoder
        inputs: { seed: seed }
        outputs:
          packed: branch.packed
          packed_offsets: branch.packed_offsets
          packed_owner: branch.packed_owner
"#,
        )
        .expect("shared branch workflow")
    }

    fn lifecycle_workflow() -> WorkflowSpec {
        serde_yaml::from_str(
            r#"
manifest: {}
inputs:
  seed:
    contract: { dtype: int64, shape: [1] }
    role: { kind: opaque }
    source: { kind: application, name: seed }
  active:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: active }
  limit:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: application, name: limit }
outputs: {}
components:
  setup:
    implementation: { kind: binding }
    contract: { id: test.loop.lifecycle, version: "1" }
    ports:
      inputs:
        value: { dtype: int64, shape: [1] }
      outputs:
        value: { dtype: int64, shape: [1] }
  body:
    implementation: { kind: binding }
    contract: { id: test.loop.lifecycle, version: "1" }
    ports:
      inputs:
        value: { dtype: int64, shape: [1] }
      outputs:
        value: { dtype: int64, shape: [1] }
state: {}
steps:
  - kind: loop
    setup:
      - kind: invoke
        component: setup
        inputs: { value: seed }
        outputs: { value: setup.value }
    steps:
      - kind: invoke
        component: body
        inputs: { value: setup.value }
        outputs: { value: body.value }
    continue_when: active
    max_iterations: limit
"#,
        )
        .expect("loop lifecycle workflow")
    }

    fn lifecycle_request(active: i64, limit: i64) -> PipelineGenerateRequest {
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new())))
            .with_input(
                "seed",
                Value::from_slice_i64(&[7], &[1]).expect("seed value"),
            )
            .with_input(
                "active",
                Value::from_raw_bytes(vec![u8::from(active != 0)], &[], DataType::Bool)
                    .expect("active value"),
            )
            .with_input(
                "limit",
                Value::from_slice_i64(&[limit], &[]).expect("limit value"),
            )
    }

    fn over_budget_values() -> PipelineTensors {
        PipelineTensors::from([
            (
                "payload_value".to_string(),
                Value::from_slice_i64(&[10, 11], &[2]).expect("payload"),
            ),
            (
                "offsets_value".to_string(),
                Value::from_slice_i64(&[0, 2], &[2]).expect("offsets"),
            ),
            (
                "owner_value".to_string(),
                Value::from_slice_i64(&[0, 0], &[2]).expect("owners"),
            ),
        ])
    }

    fn packed_invoke() -> WorkflowNode {
        WorkflowNode::Invoke {
            component: "encoder".to_string(),
            inputs: BTreeMap::from([
                ("payload".to_string(), "payload_value".to_string()),
                ("offsets".to_string(), "offsets_value".to_string()),
                ("owner".to_string(), "owner_value".to_string()),
            ]),
            outputs: BTreeMap::new(),
            effects: BTreeMap::new(),
        }
    }

    pub(super) fn test_runtime(workflow: WorkflowSpec) -> WorkflowRuntime {
        test_runtime_with_backend(workflow, crate::EngineDecodeBackend::Ort)
    }

    fn test_runtime_with_backend(
        workflow: WorkflowSpec,
        backend: crate::EngineDecodeBackend,
    ) -> WorkflowRuntime {
        let directory = nxrt_model_io::PipelineModelDirectory {
            root: std::path::PathBuf::from("."),
            metadata_path: None,
            spec: nxrt_metadata::PipelineSpec {
                additional_workflows: Default::default(),
                workflow: workflow.clone(),
            },
            adapters: None,
            metadata: None,
            preprocessing: None,
            model_paths: BTreeMap::new(),
            tokenizer_assets: nxrt_model_io::PipelineTokenizerAssets {
                shared: None,
                per_component: BTreeMap::new(),
            },
        };
        WorkflowRuntime::hosted(
            std::path::PathBuf::from("."),
            workflow,
            backend,
            crate::MemoryStrategyPlan::unknown(0, None, "batch admission test"),
            crate::pipeline::WorkflowModels::hosted(
                directory,
                crate::engine::LoadOptions::default(),
                None,
            ),
            None,
            crate::ProcessorAllocationScope::standalone(16 * 1024 * 1024),
        )
        .expect("test runtime")
    }

    fn exercise_hosted_encoder_source(internal: bool) -> anyhow::Result<()> {
        let spec = r#"
manifest: {}
inputs:
  features:
    contract: { dtype: int64, shape: [3] }
    role: { kind: opaque }
    source: { kind: application, name: features }
  prompt:
    contract: { dtype: int64, shape: [sequence] }
    role: { kind: runtime, version: "1.0", role: prompt_tokens }
    source: { kind: request }
  bound:
    contract: { dtype: int64, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: 16
  active:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: true
  done:
    contract: { dtype: bool, shape: [] }
    role: { kind: opaque }
    source: { kind: literal }
    required: false
    default: false
outputs:
  tokens:
    contract: { dtype: int64, shape: [generated] }
    role: tokens
    stage: pre_adapter
components:
  decoder:
    implementation: { kind: binding }
    contract: { id: test.source.decoder, version: "1" }
    ports:
      inputs: { memory: { dtype: int64, shape: [3] } }
      outputs:
        memory: { dtype: int64, shape: [3] }
        token: { dtype: int64, shape: [1] }
state:
  memory:
    contract: { dtype: int64, shape: [3] }
    scope: session
    initializer: features
    recurrence: { kind: invariant }
    management: runtime
    release_boundary: session
    service_group: source
  history:
    contract: { dtype: int64, shape: [sequence] }
    scope: session
    initializer: prompt
    recurrence: { kind: bounded, axis: 0, max: bound }
    management: runtime
    release_boundary: session
    session:
      policy: exclusive
      continuation: { kind: prompt_prefix, prompt_input: prompt, tokens_output: tokens }
serving:
  active: active
  done: done
  state_service:
    groups:
      source:
        binding:
          kind: encoder
          layout: source_frames
          sequence_axis: 0
          update: { kind: replace }
          ports:
            decoder: { memory: { input: memory, output: memory } }
steps:
  - kind: invoke
    component: decoder
    inputs: { memory: features }
    outputs: { memory: recorded, token: decoded }
  - kind: emit
    value: decoded
    output: tokens
    mode: append
"#;
        let spec = if internal {
            spec.replace(
                "components:\n  decoder:\n    implementation: { kind: binding }\n    contract: { id: test.source.decoder, version: \"1\" }",
                "components:\n  encoder:\n    implementation: { kind: onnx, artifact: encoder.onnx.textproto }\n    ports:\n      inputs: { features: { dtype: int64, shape: [3] } }\n      outputs: { encoded: { dtype: int64, shape: [3] } }\n  decoder:\n    implementation: { kind: onnx, artifact: decoder.onnx.textproto }",
            )
            .replace("initializer: features", "initializer: encoded")
            .replace("steps:\n", "steps:\n  - kind: invoke\n    component: encoder\n    inputs: { features: features }\n    outputs: { encoded: encoded }\n")
            .replace("inputs: { memory: features }", "inputs: { memory: encoded }")
            .replace("        memory: { dtype:", "        present: { dtype:")
            .replace("input: memory, output: memory", "input: memory, output: present")
            .replace("outputs: { memory: recorded", "outputs: { present: recorded")
        } else {
            spec.to_owned()
        };
        let workflow: WorkflowSpec = serde_yaml::from_str(&spec)?;
        let mut runtime = test_runtime_with_backend(workflow, crate::EngineDecodeBackend::Native);
        let models = tempfile::tempdir()?;
        if internal {
            use super::super::native_component::{NativeComponentSet, NativeComponentSources};
            let encoder = models.path().join("encoder.onnx.textproto");
            let decoder = models.path().join("decoder.onnx.textproto");
            std::fs::write(
                &encoder,
                r#"
ir_version: 9
opset_import { version: 18 }
graph {
  name: "encoder"
  input { name: "features" type { tensor_type { elem_type: 7 shape { dim { dim_value: 3 } } } } }
  output { name: "encoded" type { tensor_type { elem_type: 7 shape { dim { dim_value: 3 } } } } }
  initializer { name: "offset" data_type: 7 int64_data: 1 }
  node { op_type: "Abs" input: "features" output: "magnitude" }
  node { op_type: "Add" input: "magnitude" input: "offset" output: "encoded" }
}
"#,
            )?;
            std::fs::write(
                &decoder,
                r#"
ir_version: 9
opset_import { version: 18 }
graph {
  name: "decoder"
  input { name: "memory" type { tensor_type { elem_type: 7 shape { dim { dim_value: 3 } } } } }
  output { name: "present" type { tensor_type { elem_type: 7 shape { dim { dim_value: 3 } } } } }
  output { name: "token" type { tensor_type { elem_type: 7 shape { dim { dim_value: 1 } } } } }
  initializer { name: "index" data_type: 7 dims: 1 int64_data: 0 }
  node { op_type: "Identity" input: "memory" output: "present" }
  node { op_type: "Gather" input: "memory" input: "index" output: "token" }
}
"#,
            )?;
            let mut components = NativeComponentSet::load(
                NativeComponentSources::Files {
                    placement: None,
                    models: &BTreeMap::from([
                        ("encoder".into(), encoder),
                        ("decoder".into(), decoder),
                    ]),
                    weights: &Default::default(),
                },
                &crate::NativeDecodeDevice::Cpu,
                Default::default(),
                None,
                &Default::default(),
            )?;
            components
                .bind_semantic_payload_scope(runtime.worker.session_allocation_scope.clone())?;
            runtime.backend.native_components =
                Some(std::rc::Rc::new(std::cell::RefCell::new(components)));
        }
        #[derive(Default)]
        struct SourceHost {
            invocations: usize,
            node_boundaries: usize,
        }
        impl WorkflowNodeHost for SourceHost {
            fn observe_boundary(&mut self, boundary: GenerationBoundary) -> anyhow::Result<()> {
                if matches!(boundary, GenerationBoundary::BeforeWorkflowNode) {
                    self.node_boundaries += 1;
                }
                Ok(())
            }

            fn hosted_contracts(&self) -> &'static [&'static str] {
                &["test.source.decoder"]
            }
            fn execute_contract_node(
                &mut self,
                call: WorkflowNodeRequest<'_>,
            ) -> anyhow::Result<bool> {
                self.invocations += 1;
                let source = clone_value(&call.values[&call.inputs["memory"]])?;
                let token = source.to_vec_i64()?[0];
                call.values.insert(call.outputs["memory"].clone(), source);
                call.values.insert(
                    call.outputs["token"].clone(),
                    Value::from_slice_i64(&[token], &[1])?,
                );
                Ok(true)
            }
        }
        fn run(
            runtime: &WorkflowRuntime,
            id: &str,
            data: &[i64; 3],
            host: &mut SourceHost,
        ) -> anyhow::Result<Vec<i64>> {
            let mut generation = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2]));
            generation.options.max_new_tokens = 1;
            let request = PipelineGenerateRequest::new(generation)
                .with_session_id(id)
                .with_input("features", Value::from_slice_i64(data, &[3])?);
            let mut execution =
                WorkflowExecutionPlan::new_hosted(runtime, request, host.hosted_contracts())?;
            let (outputs, _) = execution.execute_retained_with_host(&mut Some(host))?;
            Ok(outputs["tokens"].to_vec_i64()?)
        }
        let mut host = SourceHost::default();
        let tokens = run(&runtime, "a", &[3, 5, 7], &mut host)?;
        assert_eq!(tokens, [if internal { 4 } else { 3 }]);
        let checkpoint = runtime.checkpoint_session("a")?;
        let calls = host.invocations;
        let boundaries = host.node_boundaries;
        let error = run(&runtime, "a", &[4, 5, 7], &mut host).unwrap_err();
        assert!(format!("{error:#}").contains("source changed"));
        assert_eq!(host.invocations, calls);
        assert_eq!(host.node_boundaries - boundaries, usize::from(internal));
        assert_eq!(runtime.session_conversation_len("a"), Some(3));
        let parent = runtime.bind_session_turn_version("a")?;
        let snapshot =
            runtime.capture_session_state("a", &runtime.worker.session_allocation_scope)?;
        runtime.install_session_fork("child", snapshot, Some(&parent))?;
        let can_select = |runtime: &WorkflowRuntime| -> anyhow::Result<bool> {
            Ok(runtime
                .bind_session_turn_version("child")?
                .branches_from(&parent))
        };
        runtime.rewind_encoder_session_decoder("child", 3)?;
        assert!(can_select(&runtime)?);
        let pin = runtime.checkpoint_session("child")?;
        runtime.rewind_encoder_session_decoder("child", 1)?;
        assert!(!can_select(&runtime)?);
        runtime.restore_session_checkpoint("child", &pin)?;
        assert!(can_select(&runtime)?);

        runtime.rewind_encoder_session_decoder("a", 1)?;
        assert_eq!(runtime.session_conversation_len("a"), Some(1));
        assert_eq!(
            runtime
                .worker
                .session_state
                .borrow()
                .get_cell("a", "memory")
                .unwrap()
                .to_vec_i64()?,
            if internal { [4, 6, 8] } else { [3, 5, 7] }
        );
        // The real graph may map different request bytes to the same frozen
        // encoder output. After rewind, only the output identifies the source.
        let equivalent_input = if internal { [-3, -5, -7] } else { [3, 5, 7] };
        assert_eq!(run(&runtime, "a", &equivalent_input, &mut host)?, tokens);
        assert_eq!(runtime.session_conversation_len("a"), Some(4));
        runtime.restore_session_checkpoint("a", &checkpoint)?;
        assert_eq!(runtime.session_conversation_len("a"), Some(3));
        if internal {
            let calls = host.invocations;
            assert!(
                format!(
                    "{:#}",
                    run(&runtime, "a", &[-4, -5, -7], &mut host).unwrap_err()
                )
                .contains("source changed")
            );
            assert_eq!(host.invocations, calls);
            assert_eq!(runtime.session_conversation_len("a"), Some(3));
        }
        runtime.reset_session_state("a")?;
        run(&runtime, "a", &[4, 5, 7], &mut host)?;
        assert!(
            runtime
                .restore_session_checkpoint("a", &checkpoint)
                .map(drop)
                .unwrap_err()
                .to_string()
                .contains("source identity")
        );
        assert_eq!(
            runtime
                .worker
                .session_state
                .borrow()
                .get_cell("a", "memory")
                .unwrap()
                .to_vec_i64()?,
            if internal { [5, 6, 8] } else { [4, 5, 7] }
        );
        runtime.reset_session_state("a")?;
        run(&runtime, "a", &[3, 5, 7], &mut host)?;
        assert!(
            runtime
                .restore_session_checkpoint("a", &checkpoint)
                .map(drop)
                .unwrap_err()
                .to_string()
                .contains("reset epoch")
        );
        Ok(())
    }

    fn run_test_node(
        runtime: &WorkflowRuntime,
        workflow: &WorkflowSpec,
        node: &WorkflowNode,
        values: &mut PipelineTensors,
        host: &mut Option<&mut dyn WorkflowNodeHost>,
    ) -> anyhow::Result<()> {
        let request_count =
            super::super::batching::validate_workflow_batch_inputs(workflow, values)?;
        runtime.run_workflow_node(
            node,
            workflow,
            values,
            &mut HashMap::new(),
            &std::collections::HashSet::new(),
            request_count,
            &mut HashMap::new(),
            &mut HashMap::new(),
            &HashMap::new(),
            &mut None,
            &mut WorkflowRunTelemetry::default(),
            host,
        )
    }

    /// A host that records what it was asked to run and defines its outputs by
    /// copying the first input, so a test can tell "the executor ran" from
    /// "the interpreter fell through to a port copy".
    struct RecordingHost {
        contract: String,
        seen: Vec<String>,
    }

    struct WrongCardinalityHost {
        seen: usize,
    }

    struct StateAdvanceHost;

    #[derive(Default)]
    struct LifecycleHost {
        receiver: Option<crate::pipeline::PublicationReceiver>,
        prefix_runs: usize,
        setup_runs: usize,
        body_runs: usize,
        supports_publication: bool,
        fail_before_commit: bool,
        provisional: Vec<(String, String, OutputFinality)>,
        terminal: Vec<&'static str>,
        abort_streams: Vec<OutputStreamBaseline>,
        cancel_after_body: Option<(usize, GenerationControl)>,
    }

    impl WorkflowNodeHost for LifecycleHost {
        fn begin_turn(&mut self, turn: &TurnTransaction) -> anyhow::Result<()> {
            if let Some(receiver) = &mut self.receiver {
                receiver.begin(turn.id(), turn.baseline_id())?;
            }
            Ok(())
        }
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &["test.loop.lifecycle"]
        }

        fn before_turn_commit(&mut self, _turn: &TurnTransaction) -> anyhow::Result<()> {
            anyhow::ensure!(
                !self.fail_before_commit,
                "injected lifecycle pre-commit failure"
            );
            Ok(())
        }

        fn supports_provisional_output_publications(&self) -> bool {
            self.supports_publication
        }

        fn publish_provisional_output_publications(
            &mut self,
            publications: &[WorkflowOutputPublication],
        ) -> anyhow::Result<()> {
            for publication in publications {
                if let Some(receiver) = &mut self.receiver {
                    receiver.receive(publication)?;
                }
                let WorkflowOutputPublication::Revision(envelope) = publication else {
                    anyhow::bail!(
                        "lifecycle provisional transport received a non-revision publication"
                    );
                };
                self.provisional.push((
                    envelope.output.clone(),
                    envelope.stream.0.clone(),
                    envelope.finality,
                ));
            }
            Ok(())
        }

        fn publish_transaction_outcome(
            &mut self,
            publication: &WorkflowOutputPublication,
        ) -> anyhow::Result<()> {
            if let Some(receiver) = &mut self.receiver {
                receiver.receive(publication)?;
            }
            match publication {
                WorkflowOutputPublication::TransactionCommitted { .. } => {
                    self.terminal.push("commit")
                }
                WorkflowOutputPublication::AbortToBaseline { streams, .. } => {
                    self.terminal.push("abort");
                    self.abort_streams = streams.clone();
                }
                _ => anyhow::bail!("lifecycle transport received a non-terminal outcome"),
            }
            Ok(())
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            if request.contract != "test.loop.lifecycle" {
                return Ok(false);
            }
            match request.component {
                "prefix" => self.prefix_runs += 1,
                "setup" => self.setup_runs += 1,
                "body" => self.body_runs += 1,
                component => anyhow::bail!("unexpected lifecycle component '{component}'"),
            }
            if request.component == "body"
                && let Some((after, control)) = &self.cancel_after_body
                && self.body_runs == *after
            {
                assert!(control.cancel());
            }
            let input = request
                .inputs
                .get("value")
                .context("lifecycle input is bound")?;
            let output = request
                .outputs
                .get("value")
                .context("lifecycle output is bound")?;
            let value = request
                .values
                .get(input)
                .context("lifecycle input is available")?
                .to_vec_i64()?;
            request
                .values
                .insert(output.clone(), Value::from_slice_i64(&value, &[1])?);
            Ok(true)
        }
    }

    impl WorkflowNodeHost for StateAdvanceHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &["test.state.advance"]
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            if request.contract != "test.state.advance" {
                return Ok(false);
            }
            let input = request
                .inputs
                .get("state")
                .context("state advance input is bound")?;
            let current = request
                .values
                .get(input)
                .context("state advance input is available")?
                .to_vec_i64()?[0];
            let increment = match request.component {
                "prefill" => 1,
                "decode" => 10,
                component => anyhow::bail!("unexpected state advance component '{component}'"),
            };
            let output = request
                .outputs
                .get("state")
                .context("state advance output is bound")?;
            request.values.insert(
                output.clone(),
                Value::from_slice_i64(&[current + increment], &[1])?,
            );
            Ok(true)
        }
    }

    struct BranchStateAdvanceHost;

    impl WorkflowNodeHost for BranchStateAdvanceHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            &["test.state.branch_advance"]
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            if request.contract != "test.state.branch_advance" {
                return Ok(false);
            }
            let state = request
                .inputs
                .get("state")
                .and_then(|input| request.values.get(input))
                .context("branch writer state is available")?
                .to_vec_i64()?[0];
            let increment = request
                .inputs
                .get("increment")
                .and_then(|input| request.values.get(input))
                .context("branch writer increment is available")?
                .to_vec_i64()?[0];
            let output = request
                .outputs
                .get("state")
                .context("branch writer state output is bound")?;
            request.values.insert(
                output.clone(),
                Value::from_slice_i64(&[state + increment], &[1])?,
            );
            Ok(true)
        }
    }

    impl WorkflowNodeHost for WrongCardinalityHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            super::super::generation::DECODE_CORE_CONTRACTS
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            if request.contract != "onnx-genai.token-policy" {
                return Ok(false);
            }
            self.seen += 1;
            for (port, value_ref) in request.outputs {
                let value = match port.as_str() {
                    "packed" => Value::from_slice_i64(&[10], &[1])?,
                    "packed_offsets" => Value::from_slice_i64(&[0, 1], &[2])?,
                    "packed_owner" => Value::from_slice_i64(&[0], &[1])?,
                    _ => continue,
                };
                request.values.insert(value_ref.clone(), value);
            }
            Ok(true)
        }
    }

    impl WorkflowNodeHost for RecordingHost {
        fn hosted_contracts(&self) -> &'static [&'static str] {
            super::super::generation::DECODE_CORE_CONTRACTS
        }

        fn execute_contract_node(
            &mut self,
            request: WorkflowNodeRequest<'_>,
        ) -> anyhow::Result<bool> {
            if request.contract != self.contract {
                return Ok(false);
            }
            self.seen.push(request.component.to_string());
            let source = request
                .inputs
                .values()
                .next()
                .context("the test host expects one input")?;
            let tensor = clone_value(
                request
                    .values
                    .get(source)
                    .context("the test host's input must be bound")?,
            )?;
            for output in request.outputs.values() {
                request.values.insert(output.clone(), clone_value(&tensor)?);
            }
            Ok(true)
        }
    }

    fn provisional_lifecycle_workflow() -> WorkflowSpec {
        let mut workflow = lifecycle_workflow();
        workflow.publication_mode = nxrt_metadata::WorkflowPublicationMode::ProvisionalRevisions;
        workflow.outputs.insert(
            "answer".to_string(),
            nxrt_metadata::WorkflowOutput {
                contract: serde_yaml::from_str("{ dtype: int64, shape: [sequence] }")
                    .expect("revision contract"),
                role: nxrt_metadata::WorkflowOutputRole::Tensor,
                family: nxrt_metadata::WorkflowOutputFamily::Revisions {
                    version: TYPED_REVISION_PROTOCOL_VERSION.to_string(),
                },
                value_range: None,
                stage: nxrt_metadata::OutputStage::PreAdapter,
                media: None,
            },
        );
        let nxrt_metadata::WorkflowStep::Loop { steps, .. } = &mut workflow.steps[0] else {
            unreachable!("lifecycle workflow has one loop");
        };
        steps.push(nxrt_metadata::WorkflowStep::Emit {
            value: "body.value".to_string(),
            when: None,
            valid_length: None,
            output: "answer".to_string(),
            stream: Some("main".to_string()),
            mode: WorkflowEmitMode::Append,
            axis: None,
        });
        workflow
    }

    mod batch;
    mod execution;
    mod lifecycle;
    mod turns;
}

#[cfg(test)]
mod atomic_component_output_tests;

/// The loop records why it stopped.
#[cfg(test)]
mod loop_stop_cause_tests;

#[cfg(test)]
mod native_publication_destination_tests;

#[cfg(test)]
mod loop_carry_zero_copy_tests;

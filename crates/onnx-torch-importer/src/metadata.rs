//! Stage 6: Synthesize canonical `nxrt-metadata` (`InferenceMetadata`) for imported models,
//! especially stateful models with mutated buffers, parameters, or user inputs.

use std::collections::BTreeMap;

use half::{bf16, f16};
use nxrt_ir::{DataType, Graph, TensorData, WeightRef};
use nxrt_metadata::{
    BatchLayout, ComponentImplementation, ComponentPorts, InferenceMetadata, LiteralValue,
    OutputStage, PipelineSpec, ScalarValue, SemanticInputRole, SessionLeaseContract,
    SessionMutationPolicy, ShapeRecurrence, StateAliasing, StateKind, StateManagement,
    StatePortAccess, StatePortAlias, StatePortRole, StateRecovery, StateReleaseBoundary,
    StateReuse, StateUpdate, TensorContract, TensorStateGroup, WorkflowComponent, WorkflowEmitMode,
    WorkflowInput, WorkflowInputSource, WorkflowOutput, WorkflowOutputFamily, WorkflowOutputRole,
    WorkflowSpec, WorkflowStateCell, WorkflowStateClass, WorkflowStateScope, WorkflowStep,
    schema::{ServingServiceContract, StateServiceContract},
};

/// Maximum element count for embedding a nonuniform state initializer inline as
/// `LiteralValue::Elements` inside `InferenceMetadata`. Uniform tensors of any size
/// serialize compactly as a single `LiteralValue::Scalar`.
const MAX_INLINE_NONUNIFORM_STATE_ELEMENTS: usize = 65_536;

use crate::error::{ImportError, Result};
use crate::signature::{ProgramSignature, StatePortPair, sanitize_ident};

/// Explicit per-state metadata overrides supplied via [`crate::ImportOptions::state_hints`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StateHint {
    /// State service group name (defaults to `"model_state"`).
    pub group: Option<String>,
    /// Semantic kind (defaults to [`StateKind::Recurrent`]).
    pub kind: Option<StateKind>,
    /// Aliasing contract (defaults to [`StateAliasing::Forbidden`]).
    pub aliasing: Option<StateAliasing>,
    /// Layout label (defaults to `"contiguous"`).
    pub layout: Option<String>,
    /// Sequence axis when the state varies along a sequence dimension.
    pub sequence_axis: Option<usize>,
    /// Shape recurrence across steps (defaults to [`ShapeRecurrence::Invariant`]).
    pub recurrence: Option<ShapeRecurrence>,
    /// State update discipline (defaults to [`StateUpdate::Replace`]).
    pub update: Option<StateUpdate>,
    /// Optional split-attention role (`Key` / `Value` / `Combined` / ...).
    pub role: Option<StatePortRole>,
    /// Optional zero-based layer index for multi-layer state groups.
    pub layer: Option<usize>,
    /// Optional explicit batch layout (defaults to `RequestAligned { axis: 0 }` for rank >= 1).
    pub batch_layout: Option<BatchLayout>,
}

/// Translate PT2-specific mutations and defaults into one canonical declaration.
pub(crate) fn declare_inference_metadata(
    model_name: &str,
    artifact_name: &str,
    graph: &Graph,
    signature: &ProgramSignature,
    state_hints: &BTreeMap<String, StateHint>,
) -> Result<InferenceMetadata> {
    let component_name = sanitize_ident(model_name);
    let mut ports_in: BTreeMap<String, TensorContract> = BTreeMap::new();
    let mut ports_out: BTreeMap<String, TensorContract> = BTreeMap::new();
    let mut wf_inputs: BTreeMap<String, WorkflowInput> = BTreeMap::new();
    let mut wf_outputs: BTreeMap<String, WorkflowOutput> = BTreeMap::new();
    let mut wf_state: BTreeMap<String, WorkflowStateCell> = BTreeMap::new();
    let mut invoke_inputs: BTreeMap<String, String> = BTreeMap::new();
    let mut invoke_outputs: BTreeMap<String, String> = BTreeMap::new();
    let mut emit_steps: Vec<WorkflowStep> = Vec::new();

    // A rank >= 1 state pair binds a serving state group whose rows are requests. Caller-facing
    // tensors then share that row axis, so the runtime can associate result rows with requests.
    let request_rows = signature
        .state_pairs
        .iter()
        .any(|pair| !pair.shape.is_empty());
    let caller_contract = |value| -> Result<TensorContract> {
        let contract = port_contract(graph, value, BatchLayout::Shared)?;
        if request_rows && contract.rank() > 0 {
            port_contract(graph, value, BatchLayout::RequestAligned { axis: 0 })
        } else {
            Ok(contract)
        }
    };

    // Register caller-facing user inputs.
    for inp in &signature.user_inputs {
        let contract = caller_contract(inp.value_id)?;
        ports_in.insert(inp.name.clone(), contract.clone());
        let ssa_name = format!("in_{}", sanitize_ident(&inp.name));
        wf_inputs.insert(
            ssa_name.clone(),
            WorkflowInput {
                contract,
                role: SemanticInputRole::Opaque,
                source: WorkflowInputSource::Application {
                    name: inp.name.clone(),
                },
                required: true,
                default: None,
                present_as: None,
                externally_suppliable: false,
                prompt_template: None,
            },
        );
        invoke_inputs.insert(inp.name.clone(), ssa_name);
    }

    // Register caller-facing user outputs.
    for out in &signature.user_outputs {
        let contract = caller_contract(out.value_id)?;
        ports_out.insert(out.name.clone(), contract.clone());
        let ssa_name = format!("out_{}", sanitize_ident(&out.name));
        invoke_outputs.insert(out.name.clone(), ssa_name.clone());
        wf_outputs.insert(
            out.name.clone(),
            WorkflowOutput {
                contract,
                role: WorkflowOutputRole::Tensor,
                family: WorkflowOutputFamily::Materialized,
                value_range: None,
                stage: OutputStage::PreAdapter,
                media: None,
            },
        );
        emit_steps.push(WorkflowStep::Emit {
            value: ssa_name,
            when: None,
            valid_length: None,
            output: out.name.clone(),
            stream: None,
            mode: WorkflowEmitMode::Replace,
            axis: None,
        });
    }

    // Group stateful I/O pairs into state cells and serving.state_service.groups.
    #[derive(PartialEq)]
    struct GroupSettings {
        kind: StateKind,
        aliasing: StateAliasing,
        layout: String,
        sequence_axis: Option<usize>,
        update: Option<StateUpdate>,
    }

    struct GroupAccum {
        settings: GroupSettings,
        ports: BTreeMap<String, StatePortAlias>,
    }

    let mut groups: BTreeMap<String, GroupAccum> = BTreeMap::new();

    for pair in &signature.state_pairs {
        let by_key = state_hints.get(&pair.fqn);
        let by_port = state_hints.get(&pair.input_name);
        if let (Some(key), Some(port)) = (by_key, by_port)
            && key != port
        {
            return Err(ImportError::MetadataSynthesis(format!(
                "PT2 state key {:?} and graph input {:?} have conflicting hints; keep one declaration for the mutation",
                pair.fqn, pair.input_name
            )));
        }
        let hint = by_key.or(by_port);

        let cell_name = format!("state_{}", sanitize_ident(&pair.fqn));
        let init_name = format!("init_{}", sanitize_ident(&pair.fqn));
        let next_name = format!("next_{}", sanitize_ident(&pair.fqn));

        let rank = pair.shape.len();
        let can_bind_service_group = rank >= 1;

        let batch_layout =
            hint.and_then(|h| h.batch_layout.clone())
                .unwrap_or(if can_bind_service_group {
                    BatchLayout::RequestAligned { axis: 0 }
                } else {
                    BatchLayout::Shared
                });

        let contract = port_contract(graph, pair.input_value, batch_layout.clone())?;
        let successor = port_contract(graph, pair.output_value, batch_layout)?;

        let recurrence = hint
            .and_then(|h| h.recurrence.clone())
            .unwrap_or(ShapeRecurrence::Invariant);
        let update = hint.and_then(|h| h.update.clone()).or(match &recurrence {
            ShapeRecurrence::Growing { .. } => Some(StateUpdate::Append),
            _ => Some(StateUpdate::Replace),
        });

        // User-input mutations share the user input port; buffer/parameter mutations have dedicated ports.
        ports_in
            .entry(pair.input_name.clone())
            .or_insert_with(|| contract.clone());
        if let Some(existing) = ports_in.get_mut(&pair.input_name) {
            *existing = contract.clone();
        }
        ports_out.insert(pair.output_name.clone(), successor);

        // Ensure workflow input SSA value exists as the state cell initializer.
        let init_ssa = if !pair.has_initial_tensor {
            // Mutated user input: reuse its application workflow input with aligned batch layout.
            let app_ssa = format!("in_{}", sanitize_ident(&pair.input_name));
            if let Some(wf_in) = wf_inputs.get_mut(&app_ssa) {
                wf_in.contract = contract.clone();
            }
            app_ssa
        } else {
            let init_lit = match graph.initializer(pair.input_value) {
                Some(WeightRef::Inline(td)) => decode_initializer_literal(&pair.fqn, td)?,
                _ => {
                    return Err(ImportError::MetadataSynthesis(format!(
                        "stateful input '{}' (fqn '{}') is missing its inline overridable initializer; \
                         cannot synthesize a lossless workflow state default",
                        pair.input_name, pair.fqn
                    )));
                }
            };
            wf_inputs.insert(
                init_name.clone(),
                WorkflowInput {
                    contract: contract.clone(),
                    role: SemanticInputRole::Opaque,
                    source: WorkflowInputSource::Literal,
                    required: false,
                    default: Some(init_lit),
                    present_as: None,
                    externally_suppliable: false,
                    prompt_template: None,
                },
            );
            invoke_inputs.insert(pair.input_name.clone(), init_name.clone());
            init_name.clone()
        };
        invoke_outputs.insert(pair.output_name.clone(), next_name);

        let service_group = if can_bind_service_group {
            let group_name = hint
                .and_then(|h| h.group.clone())
                .unwrap_or_else(|| "model_state".to_string());
            let settings = GroupSettings {
                kind: hint.and_then(|h| h.kind).unwrap_or(StateKind::Recurrent),
                aliasing: hint
                    .and_then(|h| h.aliasing)
                    .unwrap_or(StateAliasing::Forbidden),
                layout: hint
                    .and_then(|h| h.layout.clone())
                    .unwrap_or_else(|| "contiguous".to_string()),
                sequence_axis: hint.and_then(|h| h.sequence_axis),
                update: update.clone(),
            };
            let entry = match groups.entry(group_name.clone()) {
                std::collections::btree_map::Entry::Vacant(entry) => entry.insert(GroupAccum {
                    settings,
                    ports: BTreeMap::new(),
                }),
                std::collections::btree_map::Entry::Occupied(entry)
                    if entry.get().settings == settings =>
                {
                    entry.into_mut()
                }
                _ => {
                    return Err(ImportError::MetadataSynthesis(format!(
                        "PT2 mutation {:?} conflicts with group {group_name:?} kind, aliasing, layout, axis or update; use consistent hints or distinct groups",
                        pair.fqn
                    )));
                }
            };
            entry.ports.insert(
                cell_name.clone(),
                StatePortAlias {
                    input: pair.input_name.clone(),
                    output: Some(pair.output_name.clone()),
                    access: StatePortAccess::ReadWrite,
                    role: hint.and_then(|h| h.role),
                    layer: hint.and_then(|h| h.layer),
                },
            );
            Some(group_name)
        } else {
            None
        };

        // Declare any scalar bounds referenced by Growing / Bounded recurrences.
        if let ShapeRecurrence::Growing { increment, max, .. } = &recurrence {
            ensure_scalar_i64_literal(&mut wf_inputs, increment, 1);
            ensure_scalar_i64_literal(&mut wf_inputs, max, 0);
        } else if let ShapeRecurrence::Bounded { max, .. } = &recurrence {
            ensure_scalar_i64_literal(&mut wf_inputs, max, 0);
        }

        wf_state.insert(
            cell_name,
            WorkflowStateCell {
                contract,
                class: WorkflowStateClass::Semantic,
                scope: WorkflowStateScope::Session,
                initializer: init_ssa,
                recurrence,
                management: StateManagement::Runtime,
                release_boundary: Some(StateReleaseBoundary::Session),
                service_group,
                session: Some(SessionLeaseContract {
                    policy: SessionMutationPolicy::Exclusive,
                    continuation: None,
                }),
            },
        );
    }

    // Build typed serving contract when at least one state_service group exists.
    let serving = if !groups.is_empty() {
        let active_name = "serving_active".to_string();
        let done_name = "serving_done".to_string();
        let accepted_len_name = "serving_accepted_len".to_string();
        ensure_scalar_bool_literal(&mut wf_inputs, &active_name, true);
        ensure_scalar_bool_literal(&mut wf_inputs, &done_name, false);
        ensure_scalar_i64_literal(&mut wf_inputs, &accepted_len_name, 1);

        let mut typed_groups = BTreeMap::new();
        for (gname, g) in groups {
            let mut comp_ports = BTreeMap::new();
            comp_ports.insert(component_name.clone(), g.ports);
            typed_groups.insert(
                gname,
                TensorStateGroup {
                    retention: None,
                    extension: None,
                    reuse: StateReuse::default(),
                    recovery: StateRecovery::default(),
                    checkpoint: None,
                    binding: nxrt_metadata::TensorStateBinding {
                        kind: g.settings.kind,
                        compression: None,
                        sequence_axis: g.settings.sequence_axis,
                        layout: g.settings.layout,
                        logical_lengths: None,
                        aliasing: g.settings.aliasing,
                        update: g.settings.update,
                        total_length: None,
                        quantization: None,
                        ports: comp_ports,
                        port_templates: BTreeMap::new(),
                    },
                },
            );
        }

        Some(ServingServiceContract {
            active: active_name,
            done: done_name,
            accepted_len: Some(accepted_len_name),
            state_service: StateServiceContract {
                groups: typed_groups,
            },
        })
    } else {
        None
    };

    let mut steps = vec![WorkflowStep::Invoke {
        component: component_name.clone(),
        inputs: invoke_inputs,
        outputs: invoke_outputs,
        state_groups: Default::default(),
    }];
    steps.extend(emit_steps);

    let mut components = BTreeMap::new();
    components.insert(
        component_name,
        WorkflowComponent {
            implementation: ComponentImplementation::Onnx {
                artifact: artifact_name.to_string(),
            },
            ports: ComponentPorts {
                inputs: ports_in,
                outputs: ports_out,
                roles: BTreeMap::new(),
            },
            contract: None,
            application_overridable: false,
            effects: Vec::new(),
            row_scope: None,
            cache_affects_state: Default::default(),
            batch_capacity: None,
            extensions: Default::default(),
        },
    );

    let workflow = WorkflowSpec {
        slot_groups: BTreeMap::new(),
        storage_policy: Default::default(),
        manifest: Default::default(),
        inputs: wf_inputs,
        outputs: wf_outputs,
        publication_mode: Default::default(),
        components: components.into(),
        state: wf_state,
        effects: BTreeMap::new(),
        serving,
        steps,
    };

    let mut metadata = InferenceMetadata::default();
    metadata.schema_version = Some(nxrt_metadata::SCHEMA_VERSION.to_string());
    metadata.pipeline = Some(PipelineSpec {
        workflow,
        additional_workflows: BTreeMap::new(),
    });
    Ok(metadata)
}

fn port_contract(
    graph: &Graph,
    port: nxrt_ir::ValueId,
    batch_layout: BatchLayout,
) -> Result<TensorContract> {
    nxrt_mobius::assembly::tensor_contract(graph, port, batch_layout)
        .map_err(|error| ImportError::MetadataSynthesis(error.to_string()))
}

/// Decode an overridable state initializer [`TensorData`] into a lossless `LiteralValue`.
///
/// Uniform tensors of any size collapse to `LiteralValue::Scalar`. Nonuniform tensors emit
/// `LiteralValue::Elements` up to [`MAX_INLINE_NONUNIFORM_STATE_ELEMENTS`], and fail explicitly
/// when any element cannot be represented losslessly in JSON (`NaN`, `±Inf`, `u64 > i64::MAX`,
/// FP8, or oversized nonuniform buffers).
fn decode_initializer_literal(fqn: &str, td: &TensorData) -> Result<LiteralValue> {
    let numel = td.checked_numel().ok_or_else(|| {
        ImportError::MetadataSynthesis(format!(
            "state initializer '{fqn}' shape {:?} overflows element count",
            td.dims
        ))
    })?;
    if numel == 0 {
        return Ok(LiteralValue::Elements(Vec::new()));
    }
    let bytes = td.data.as_slice();
    let elem_size = td.dtype.byte_size();
    if elem_size == 0 || bytes.len() != numel * elem_size {
        return Err(ImportError::MetadataSynthesis(format!(
            "state initializer '{fqn}' ({:?}, shape {:?}) has byte length {}, expected {}",
            td.dtype,
            td.dims,
            bytes.len(),
            numel.saturating_mul(elem_size)
        )));
    }

    // Check uniformity on raw bytes first so large uniform nonzero buffers (e.g. ones/constant fill)
    // collapse directly to a single ScalarValue without allocating an elements vector.
    let first_chunk = &bytes[..elem_size];
    let is_uniform = bytes.chunks_exact(elem_size).all(|c| c == first_chunk);
    if is_uniform {
        let scalar = decode_single_scalar(fqn, td.dtype, first_chunk)?;
        return Ok(LiteralValue::Scalar(scalar));
    }

    if numel > MAX_INLINE_NONUNIFORM_STATE_ELEMENTS {
        return Err(ImportError::MetadataSynthesis(format!(
            "nonuniform state initializer '{fqn}' has {numel} elements (limit {MAX_INLINE_NONUNIFORM_STATE_ELEMENTS}), \
             which cannot be embedded losslessly as an inline workflow literal; initialize the buffer uniformly \
             or import with `MetadataPolicy::Never`"
        )));
    }

    let mut elements = Vec::with_capacity(numel);
    for chunk in bytes.chunks_exact(elem_size) {
        elements.push(decode_single_scalar(fqn, td.dtype, chunk)?);
    }
    Ok(LiteralValue::Elements(elements))
}

fn decode_single_scalar(fqn: &str, dtype: DataType, bytes: &[u8]) -> Result<ScalarValue> {
    let finite_float = |v: f64| -> Result<ScalarValue> {
        if !v.is_finite() {
            return Err(ImportError::MetadataSynthesis(format!(
                "state initializer '{fqn}' contains non-finite value {v} which JSON InferenceMetadata literals cannot represent; \
                 use finite initial state values or `MetadataPolicy::Never`"
            )));
        }
        Ok(ScalarValue::Float(v))
    };

    match dtype {
        DataType::Float32 => {
            let v = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            finite_float(f64::from(v))
        }
        DataType::Float16 => {
            let v = f16::from_le_bytes([bytes[0], bytes[1]]).to_f64();
            finite_float(v)
        }
        DataType::BFloat16 => {
            let v = bf16::from_le_bytes([bytes[0], bytes[1]]).to_f64();
            finite_float(v)
        }
        DataType::Int64 => Ok(ScalarValue::Integer(i64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))),
        DataType::Int32 => Ok(ScalarValue::Integer(i64::from(i32::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ])))),
        DataType::Int16 => Ok(ScalarValue::Integer(i64::from(i16::from_le_bytes([
            bytes[0], bytes[1],
        ])))),
        DataType::Int8 => Ok(ScalarValue::Integer(i64::from(bytes[0] as i8))),
        DataType::Uint64 => {
            let u = u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            let i = i64::try_from(u).map_err(|_| {
                ImportError::MetadataSynthesis(format!(
                    "state initializer '{fqn}' contains uint64 value {u} exceeding JSON/i64 range; \
                     use int64 or values <= i64::MAX for metadata-backed state"
                ))
            })?;
            Ok(ScalarValue::Integer(i))
        }
        DataType::Uint32 => Ok(ScalarValue::Integer(i64::from(u32::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ])))),
        DataType::Uint16 => Ok(ScalarValue::Integer(i64::from(u16::from_le_bytes([
            bytes[0], bytes[1],
        ])))),
        DataType::Uint8 => Ok(ScalarValue::Integer(i64::from(bytes[0]))),
        DataType::Bool => Ok(ScalarValue::Bool(bytes[0] != 0)),
        other => Err(ImportError::MetadataSynthesis(format!(
            "state initializer '{fqn}' has dtype {other:?} whose nonzero elements cannot be decoded losslessly \
             into InferenceMetadata literals; use float32/float16/bfloat16/int*/uint*/bool or `MetadataPolicy::Never`"
        ))),
    }
}

fn ensure_scalar_bool_literal(
    inputs: &mut BTreeMap<String, WorkflowInput>,
    name: &str,
    default_val: bool,
) {
    inputs.entry(name.to_string()).or_insert(WorkflowInput {
        contract: TensorContract {
            dtype: "bool".to_string(),
            shape: Vec::new(),
            optional: false,
            batch_layout: BatchLayout::Shared,
            padding: Vec::new(),
        },
        role: SemanticInputRole::Opaque,
        source: WorkflowInputSource::Literal,
        required: false,
        default: Some(LiteralValue::Scalar(ScalarValue::Bool(default_val))),
        present_as: None,
        externally_suppliable: false,
        prompt_template: None,
    });
}

fn ensure_scalar_i64_literal(
    inputs: &mut BTreeMap<String, WorkflowInput>,
    name: &str,
    default_val: i64,
) {
    inputs.entry(name.to_string()).or_insert(WorkflowInput {
        contract: TensorContract {
            dtype: "int64".to_string(),
            shape: Vec::new(),
            optional: false,
            batch_layout: BatchLayout::Shared,
            padding: Vec::new(),
        },
        role: SemanticInputRole::Opaque,
        source: WorkflowInputSource::Literal,
        required: false,
        default: Some(LiteralValue::Scalar(ScalarValue::Integer(default_val))),
        present_as: None,
        externally_suppliable: false,
        prompt_template: None,
    });
}

/// Inspect whether a stateful model has any state port pairs.
pub fn has_stateful_io(pairs: &[StatePortPair]) -> bool {
    !pairs.is_empty()
}

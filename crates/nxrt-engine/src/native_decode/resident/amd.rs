//! Explicit retained AMD scheduling for a single-sequence decoder.

use nxrt_ep_api::abi::PluginPartitionArtifact;
use nxrt_metadata::{
    DecoderAbi, KvOwnership, SequenceInputKind, StateAliasing, StateKind, StatePortRole,
};
use nxrt_session::IoMeta;

use super::*;

/// Bound the activation and scratch geometry of each forward, independently
/// of the authored logical context ceiling.
const DEFAULT_QUERY_LIMIT: usize = 32;
const PREFERRED_QUERY_LIMIT: usize = 128;

fn select_query_limit(
    maximum: usize,
    fits: impl FnOnce(usize) -> anyhow::Result<bool>,
) -> anyhow::Result<usize> {
    let fallback = maximum.min(DEFAULT_QUERY_LIMIT);
    let preferred = maximum.min(PREFERRED_QUERY_LIMIT);
    if preferred > fallback && fits(preferred)? {
        Ok(preferred)
    } else {
        Ok(fallback)
    }
}

pub(crate) fn retained_amd_dimension_overrides(
    io: &DecoderAbi,
) -> anyhow::Result<[(String, usize, usize); 2]> {
    let tokens = io
        .token_input
        .clone()
        .context("retained AMD generation requires a declared token port")?;
    let indices = io
        .logits_indices_input
        .clone()
        .context("retained AMD generation requires a declared logits index port")?;
    Ok([(tokens, 0, 1), (indices, 0, 1)])
}

pub(crate) fn validate_retained_amd_gguf_graph(
    graph: &nxrt_ir::Graph,
    io: &DecoderAbi,
    maximum: usize,
) -> anyhow::Result<()> {
    let graph = {
        let mut graph = graph.clone();
        nxrt_session::apply_dimension_overrides(
            &mut graph,
            &retained_amd_dimension_overrides(io)?,
        )?;
        graph
    };
    let ports = |ids: &[nxrt_ir::ValueId]| {
        ids.iter()
            .map(|&id| {
                let value = graph.value(id);
                Ok(IoMeta {
                    name: value
                        .name
                        .clone()
                        .context("retained AMD GGUF boundary has an unnamed port")?,
                    dtype: value.dtype(),
                    shape: value.shape().to_vec(),
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()
    };
    let inputs = ports(graph.inputs())?;
    let outputs = ports(graph.outputs())?;
    let proven = contract(&inputs, &outputs, io, Some(maximum))?;
    ensure_hidden_independent_of_indices(
        &graph,
        &outputs[proven.hidden].name,
        &inputs[proven.host_inputs[3]].name,
    )?;
    Ok(())
}

struct Contract {
    growth: Growth,
    pairs: Vec<(usize, usize)>,
    logits: usize,
    hidden: usize,
    logits_shape: Vec<usize>,
    host_inputs: [usize; 4],
}

fn contract(
    inputs: &[IoMeta],
    outputs: &[IoMeta],
    io: &DecoderAbi,
    maximum: Option<usize>,
) -> anyhow::Result<Contract> {
    ensure!(
        io.sequence_source == Some(SequenceInputKind::TokenIds)
            && io.inputs_embeds_input.is_none()
            && io.kv_ownership != Some(KvOwnership::Shared),
        "retained AMD generation requires explicitly authored token IDs and owned Dense attention state"
    );
    let locate = |ports: &[IoMeta], name: Option<&str>, role: &str| {
        let name =
            name.with_context(|| format!("retained AMD decoder requires an authored {role} port"))?;
        ports.iter().position(|port| port.name == name)
            .with_context(|| format!("retained AMD decoder omitted {role} port '{name}'; correct the authored graph and decoder roles"))
    };
    let token = locate(inputs, io.token_input.as_deref(), "token IDs")?;
    let positions = locate(inputs, io.position_ids_input.as_deref(), "position IDs")?;
    let mask = locate(inputs, io.attention_mask_input.as_deref(), "attention mask")?;
    let indices = locate(inputs, io.logits_indices_input.as_deref(), "logits indices")?;
    let logits = locate(outputs, io.logits_output.as_deref(), "logits")?;
    let hidden = locate(outputs, io.hidden_output.as_deref(), "hidden")?;
    let host_inputs = [token, positions, mask, indices];
    let mut input_slots = std::collections::HashSet::from(host_inputs);
    let mut output_slots = std::collections::HashSet::from([logits, hidden]);
    ensure!(
        input_slots.len() == 4 && output_slots.len() == 2,
        "retained AMD token, position, mask, index, logits and hidden roles must bind separate ports"
    );
    let mut growth = Growth {
        maximum,
        ..Growth::default()
    };
    for (slot, extent) in [
        (token, CursorExtent::Query),
        (positions, CursorExtent::Query),
        (mask, CursorExtent::Present),
    ] {
        let port = &inputs[slot];
        let (DataType::Int64, [Dim::Static(1), Dim::Symbolic(symbol)]) =
            (port.dtype, port.shape.as_slice())
        else {
            anyhow::bail!(
                "retained AMD input '{}' requires INT64 [1, symbolic extent], got {:?} {:?}; correct the authored port",
                port.name,
                port.dtype,
                port.shape
            )
        };
        growth.bind(*symbol, extent, &port.name)?;
    }
    ensure!(
        inputs[indices].dtype == DataType::Int64 && inputs[indices].shape == [Dim::Static(1)],
        "retained AMD logits indices require INT64 [1]; export a single index for the selected row"
    );
    let port = &outputs[hidden];
    let (DataType::Float32, [Dim::Static(1), Dim::Symbolic(symbol), Dim::Static(width)]) =
        (port.dtype, port.shape.as_slice())
    else {
        anyhow::bail!(
            "retained AMD hidden output '{}' requires FP32 [1, query, features]",
            port.name
        )
    };
    ensure!(
        *width > 0,
        "retained AMD hidden output requires a positive feature width"
    );
    growth.bind(*symbol, CursorExtent::Query, &port.name)?;
    let logits_shape = nxrt_ir::as_static_shape(&outputs[logits].shape)
        .context("retained AMD logits require static FP32 [1, 1, vocabulary] geometry")?;
    ensure!(
        outputs[logits].dtype == DataType::Float32
            && matches!(logits_shape.as_slice(), [1, 1, width] if *width > 0),
        "retained AMD logits require static FP32 [1, 1, vocabulary] geometry"
    );

    let mut pairs = Vec::new();
    let mut layers = std::collections::BTreeMap::new();
    for group in &io.state_groups {
        ensure!(
            group.kind == StateKind::FullAttention
                && group.update == Some(StateUpdate::Append)
                && group.sequence_axis == Some(2)
                && group.layout == "head_major_bnsh"
                && group.aliasing != StateAliasing::Required
                && group.quantization.is_none()
                && group.reuse.prefix_reusable,
            "retained AMD state group '{}' must be reusable bounded append-only Dense attention with separate head-major FP16 buffers",
            group.name
        );
        for port in &group.ports {
            let a = locate(inputs, Some(&port.input), "past")?;
            let b = locate(outputs, Some(&port.output), "present")?;
            ensure!(
                input_slots.insert(a) && output_slots.insert(b),
                "retained AMD state pair '{}'/'{}' overlaps another bound port",
                port.input,
                port.output
            );
            let layer = port.layer.with_context(|| {
                format!(
                    "retained AMD carry '{}' needs its authored attention layer",
                    port.input
                )
            })?;
            let role = match port.role {
                Some(StatePortRole::Key) => 1,
                Some(StatePortRole::Value) => 2,
                _ => anyhow::bail!(
                    "retained AMD carry '{}' needs an authored key or value role",
                    port.input
                ),
            };
            let roles = layers.entry(layer).or_insert(0);
            ensure!(
                *roles & role == 0,
                "retained AMD layer {layer} declares a duplicate key or value carry"
            );
            *roles |= role;
            ensure!(
                port.batch_axis == Some(0)
                    && matches!(port.recurrence, ShapeRecurrence::Bounded { axis: 2, .. })
                    && port.contract.dtype == "float16"
                    && port.initializer.is_some(),
                "retained AMD carry '{}' requires a bounded axis-2 FP16 append port with an authored empty seed",
                port.input
            );
            let (input, output) = (&inputs[a], &outputs[b]);
            let (
                [
                    Dim::Static(1),
                    Dim::Static(h),
                    Dim::Symbolic(past),
                    Dim::Static(w),
                ],
                [
                    Dim::Static(1),
                    Dim::Static(next_h),
                    Dim::Symbolic(total),
                    Dim::Static(next_w),
                ],
            ) = (input.shape.as_slice(), output.shape.as_slice())
            else {
                anyhow::bail!(
                    "retained AMD carry '{}' requires ranked [1, heads, length, width] with symbolic length",
                    port.input
                )
            };
            ensure!(
                input.dtype == DataType::Float16
                    && output.dtype == DataType::Float16
                    && h == next_h
                    && w == next_w
                    && *h != 0
                    && *w != 0,
                "retained AMD carry '{}' and successor must preserve positive non-growing FP16 geometry",
                port.input
            );
            growth.bind(*past, CursorExtent::Past, &port.input)?;
            growth.bind(*total, CursorExtent::Present, &port.output)?;
            let end = port.maximum_extent.filter(|&n| n > 0).with_context(|| {
                format!(
                    "retained AMD carry '{}' requires a resolved positive authored context ceiling",
                    port.input
                )
            })?;
            growth.maximum = Some(growth.maximum.map_or(end, |old| old.min(end)));
            pairs.push((a, b));
        }
    }
    ensure!(
        !pairs.is_empty()
            && layers.values().all(|role| *role == 3)
            && input_slots.len() == inputs.len()
            && output_slots.len() == outputs.len(),
        "retained AMD decoder requires exactly one key and one value per attention layer and no unbound inputs or outputs"
    );
    Ok(Contract {
        growth,
        pairs,
        logits,
        hidden,
        logits_shape,
        host_inputs,
    })
}

impl NativeDecodeSession {
    pub(crate) fn configure_retained_amd_plan(
        &mut self,
        provider: &PluginExecutionProvider,
        io: &DecoderAbi,
        maximum: Option<usize>,
        backing_limit: usize,
    ) -> anyhow::Result<()> {
        let inputs = self.session.inputs();
        let outputs = self.session.outputs();
        let config = contract(inputs, outputs, io, maximum)?;
        ensure!(
            self.cuda.is_none()
                && self.compact_gqa.is_empty()
                && self.prefix_window.is_none()
                && self.step_inputs.len() == 4,
            "retained AMD generation only admits the authored single-sequence Dense buffered-text contract"
        );
        for (role, slot) in [
            NativeStepInputSource::TokenIds,
            NativeStepInputSource::PositionIds,
            NativeStepInputSource::AttentionMask,
            NativeStepInputSource::LogitsIndices,
        ]
        .into_iter()
        .zip(config.host_inputs)
        {
            ensure!(
                self.step_input_name(role) == Some(inputs[slot].name.as_str()),
                "retained AMD generated role {role:?} does not match authored input '{}'",
                inputs[slot].name
            );
        }

        let mut carry = vec![None; inputs.len()];
        for &(a, b) in &config.pairs {
            ensure!(
                self.present_to_past.get(&outputs[b].name) == Some(&inputs[a].name),
                "retained AMD carry input '{}' does not match the resolved decoder state binding",
                inputs[a].name
            );
            let seed = self.make_empty_past(&inputs[a].name)?;
            let shape = &inputs[a].shape;
            ensure!(
                seed.shape.as_slice()
                    == [
                        1,
                        shape[1].as_static().unwrap(),
                        0,
                        shape[3].as_static().unwrap()
                    ],
                "retained AMD carry input '{}' requires the authored empty-history seed",
                inputs[a].name
            );
            carry[a] = Some(b);
        }
        let artifact = self
            .session
            .graph()
            .nodes()
            .values()
            .next()
            .and_then(|node| node.runtime_artifact::<PluginPartitionArtifact>())
            .context("retained AMD decoder requires its exact compiled strict Device partition")?;
        ensure_hidden_independent_of_indices(
            artifact.shape_graph(),
            &outputs[config.hidden].name,
            &inputs[config.host_inputs[3]].name,
        )?;
        let maximum = config
            .growth
            .maximum
            .expect("checked positive authored maximum");
        ensure!(
            maximum > 0 && maximum <= i64::MAX as usize,
            "retained AMD context ceiling must be positive and fit signed positions"
        );
        let mut dispositions = vec![PluginOutputDisposition::Resident; outputs.len()];
        dispositions[config.logits] = PluginOutputDisposition::Host;
        dispositions[config.hidden] = PluginOutputDisposition::Host;
        let invocation = provider.prepare_resident_invocation(&self.session, &dispositions)?;
        let ceilings_for = |query_limit| {
            config
                .growth
                .symbols
                .iter()
                .map(|(&symbol, role)| {
                    (
                        symbol,
                        match role {
                            CursorExtent::Query => query_limit,
                            CursorExtent::Past => maximum - 1,
                            CursorExtent::Present => maximum,
                        },
                    )
                })
                .collect()
        };
        let query_limit = select_query_limit(maximum, |preferred| {
            invocation
                .replay_turn_backing_fits(&ceilings_for(preferred), &config.pairs, backing_limit)
                .context("price retained AMD prefill backing for the compiled Device route")
        })?;
        let ceilings = ceilings_for(query_limit);
        self.resident_plan = Some(ResidentPlan {
            invocation: ResidentInvocation::RetainedAmd {
                invocation,
                ceilings,
                pairs: config.pairs.clone(),
                backing_limit,
                query_limit,
            },
            inputs: inputs
                .iter()
                .map(|port| port.name.clone())
                .zip(carry)
                .collect(),
            logits_slot: config.logits,
            hidden: None,
            resident_count: config.pairs.len(),
            logits_shape: config.logits_shape,
            growth: Some(config.growth),
            explicit_fixed_turns: false,
            multi_row: false,
        });
        Ok(())
    }

    pub(super) fn retained_amd_next_logits(
        &mut self,
        candidate: &mut ResidentCandidate,
        pending: &[TokenId],
    ) -> anyhow::Result<LogitsRow> {
        let Some(plan) = self.resident_plan.as_ref() else {
            unreachable!("retained AMD already selected");
        };
        let ResidentInvocation::RetainedAmd { query_limit, .. } = plan.invocation else {
            anyhow::bail!(
                "missing the retained AMD invocation; reload the explicit trusted decoder"
            )
        };
        let replay = candidate.retained.as_mut().context(
            "missing the owning AMD turn checkout; admit a named buffered turn before decoding",
        )?;
        let end = candidate.position.checked_add(pending.len()).context(
            "retained AMD generation would overflow the logical cursor; shorten the conversation",
        )?;
        plan.growth
            .as_ref()
            .expect("retained AMD growth")
            .check_limit(end)?;
        let mut last = None;
        for tokens in pending.chunks(query_limit) {
            let past = candidate.position;
            let total = past + tokens.len();
            let tensors = self.prepare_cpu_step_inputs(tokens, past, total, &[], true)?;
            let plan = self
                .resident_plan
                .as_ref()
                .expect("retained AMD plan is stable during a forward");
            let extents = plan
                .growth
                .as_ref()
                .expect("retained AMD growth")
                .invocation(past, total);
            let submitted = (|| {
                let inputs = plan
                    .inputs
                    .iter()
                    .map(|(name, carry)| {
                        if carry.is_some() {
                            Ok(None)
                        } else {
                            resident_host_input_bytes(&tensors, name).map(Some)
                        }
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?;
                replay.run(&inputs, &extents).context(
                    "execute the exact retained AMD Device turn; eager execution is disabled",
                )
            })();
            let shape = plan.logits_shape.clone();
            let slot = plan.logits_slot;
            self.reclaim_cpu_step_inputs(tensors);
            let mut outputs = submitted?;
            let logits = outputs.get_mut(slot).and_then(Option::take).context(
                "retained AMD returned no fenced Host logits; rebuild the authored partition",
            )?;
            let tensor = self.session.host_tensor_allocator()?.from_raw(
                DataType::Float32,
                shape,
                &logits,
            )?;
            last = LogitsBatch::from_host_rows(tensor::extract_logits(&tensor)?).pop();
            candidate.position = total;
        }
        last.context("retained AMD turn needs a nonempty pending token suffix")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_metadata::{
        BatchLayout, DecoderStateGroup, DecoderStateInitializer, DecoderStateInitializerOrigin,
        DecoderStatePort, LiteralValue, ScalarValue, TensorContract, TensorDimension,
    };

    #[test]
    fn retained_amd_query_limit_uses_only_a_valid_preferred_quote() -> anyhow::Result<()> {
        // A short authored context does not require the wider plan to be priced.
        assert_eq!(
            select_query_limit(17, |_| panic!("no wider query fits the context"))?,
            17
        );
        for (maximum, expected_quote, limit, selected) in [
            (2048, 128, 27_328, 128),
            (2048, 128, 27_327, 32),
            (64, 64, 27_328, 64),
        ] {
            assert_eq!(
                select_query_limit(maximum, |rows| {
                    assert_eq!(rows, expected_quote);
                    Ok(27_328 <= limit)
                })?,
                selected
            );
        }
        assert!(
            select_query_limit(2048, |_| anyhow::bail!("missing compiled scratch route"))
                .unwrap_err()
                .to_string()
                .contains("missing compiled scratch route")
        );
        Ok(())
    }

    #[test]
    fn authored_amd_admission_requires_explicit_trusted_aggregate_profile() -> anyhow::Result<()> {
        use nxrt_ep_api::abi::{
            PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry,
            PluginSessionOptions,
        };
        let device = |name, kind, value: &str| {
            let options = PluginSessionOptions::new([(
                "nxrt.pre_factory.amdgpu.masked_flash_graph".into(),
                value.into(),
            )])?;
            // SAFETY: this test checks the spec only, and does not load an image.
            Ok::<_, anyhow::Error>(NativeDecodeDevice::TrustedDevicePlugin(unsafe {
                crate::StrictDevicePluginSpec::new(
                    "unused-admission-test.so".into(),
                    None,
                    name,
                    kind,
                    options,
                    PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                    PluginDeviceGeometry::Symbolic,
                )?
            }))
        };
        assert!(NativeDecodeSession::requests_retained_amd(&device(
            "amdgpu_ep",
            DeviceType::Rocm,
            "aggregate"
        )?));
        for refused in [
            NativeDecodeDevice::Cpu,
            device("amdgpu_ep", DeviceType::Rocm, "1")?,
            device("unrelated", DeviceType::Rocm, "aggregate")?,
            device("amdgpu_ep", DeviceType::Cuda, "aggregate")?,
        ] {
            assert!(!NativeDecodeSession::requests_retained_amd(&refused));
        }
        Ok(())
    }

    fn authored() -> (Vec<IoMeta>, Vec<IoMeta>, DecoderAbi) {
        let dim = |i| Dim::Symbolic(SymbolId(i));
        let port = |name: &str, dtype, shape| IoMeta {
            name: name.into(),
            dtype,
            shape,
        };
        let cache = |s| vec![1.into(), 2.into(), s, 64.into()];
        let inputs = vec![
            port("ids", DataType::Int64, vec![1.into(), dim(1)]),
            port("pos", DataType::Int64, vec![1.into(), dim(1)]),
            port("mask", DataType::Int64, vec![1.into(), dim(4)]),
            port("index", DataType::Int64, vec![1.into()]),
            port("past_k", DataType::Float16, cache(dim(2))),
            port("past_v", DataType::Float16, cache(dim(2))),
        ];
        let outputs = vec![
            port(
                "logits",
                DataType::Float32,
                vec![1.into(), 1.into(), 7.into()],
            ),
            port(
                "hidden",
                DataType::Float32,
                vec![1.into(), dim(1), 128.into()],
            ),
            port("new_k", DataType::Float16, cache(dim(5))),
            port("new_v", DataType::Float16, cache(dim(6))),
        ];
        let tensor_contract = |length| TensorContract {
            dtype: "float16".into(),
            shape: vec![
                TensorDimension::Fixed(1),
                TensorDimension::Fixed(2),
                length,
                TensorDimension::Fixed(64),
            ],
            optional: false,
            batch_layout: BatchLayout::RequestAligned { axis: 0 },
            padding: vec![],
        };
        let state_groups = vec![DecoderStateGroup {
            name: "attention".into(),
            kind: StateKind::FullAttention,
            retention: None,
            compression: None,
            extension: None,
            sequence_axis: Some(2),
            layout: "head_major_bnsh".into(),
            aliasing: StateAliasing::Forbidden,
            update: Some(StateUpdate::Append),
            reuse: nxrt_metadata::StateReuse {
                prefix_reusable: true,
                evictable_prefix: false,
            },
            capabilities: Default::default(),
            quantization: None,
            ports: [
                (StatePortRole::Key, "past_k", "new_k"),
                (StatePortRole::Value, "past_v", "new_v"),
            ]
            .into_iter()
            .map(|(role, input, output)| DecoderStatePort {
                contract: tensor_contract(TensorDimension::Any),
                recurrence: ShapeRecurrence::Bounded {
                    axis: 2,
                    max: "package.context".into(),
                },
                maximum_extent: Some(40),
                initializer: Some(DecoderStateInitializer {
                    origin: DecoderStateInitializerOrigin::Literal,
                    contract: tensor_contract(TensorDimension::Fixed(0)),
                    value: LiteralValue::Scalar(ScalarValue::Float(0.)),
                }),
                role: Some(role),
                layer: Some(0),
                batch_axis: Some(0),
                input: input.into(),
                output: output.into(),
            })
            .collect(),
        }];
        (
            inputs,
            outputs,
            DecoderAbi {
                sequence_source: Some(SequenceInputKind::TokenIds),
                token_input: Some("ids".into()),
                position_ids_input: Some("pos".into()),
                attention_mask_input: Some("mask".into()),
                logits_indices_input: Some("index".into()),
                logits_output: Some("logits".into()),
                hidden_output: Some("hidden".into()),
                state_groups,
                ..Default::default()
            },
        )
    }

    #[test]
    fn authored_amd_admission_binds_separate_mask_and_present_symbols() -> anyhow::Result<()> {
        let (inputs, outputs, io) = authored();
        let admitted = contract(&inputs, &outputs, &io, Some(24))?;
        assert_eq!(admitted.pairs, [(4, 2), (5, 3)]);
        assert_eq!(
            admitted.growth.invocation(5, 8),
            HashMap::from([
                (SymbolId(1), 3),
                (SymbolId(2), 5),
                (SymbolId(4), 8),
                (SymbolId(5), 8),
                (SymbolId(6), 8)
            ])
        );
        assert!(admitted.growth.check_limit(25).is_err());
        Ok(())
    }

    #[test]
    fn authored_amd_admission_refuses_shared_or_unproved_geometry() {
        let (inputs, outputs, io) = authored();
        let error = |inputs: &[IoMeta], outputs: &[IoMeta], io: &DecoderAbi| {
            contract(inputs, outputs, io, None)
                .err()
                .unwrap()
                .to_string()
        };
        let mut bad = inputs.clone();
        bad[2].shape[1] = Dim::Symbolic(SymbolId(2));
        assert!(error(&bad, &outputs, &io).contains("conflicting query, past or present extents"));
        let mut bad = outputs.clone();
        bad[3].dtype = DataType::Float32;
        assert!(error(&inputs, &bad, &io).contains("non-growing FP16"));
        let mut bad = io.clone();
        bad.kv_ownership = Some(KvOwnership::Shared);
        assert!(error(&inputs, &outputs, &bad).contains("owned Dense attention"));
        let mut bad = io;
        bad.state_groups[0].ports[1].maximum_extent = None;
        assert!(error(&inputs, &outputs, &bad).contains("positive authored context ceiling"));
    }
}

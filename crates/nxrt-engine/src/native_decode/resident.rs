//! Thread-affine state for a trusted resident decoder turn.

use std::{cell::RefCell, rc::Rc};

use anyhow::{Context, ensure};
use nxrt_ir::SymbolId;
use nxrt_metadata::{ShapeRecurrence, StateUpdate};
use nxrt_session::{
    PluginExecutionProvider, plugin_interop::PluginDeviceInput, plugin_interop::PluginDeviceOutput,
    plugin_interop::PluginDeviceTensor, plugin_interop::PluginOutputDisposition,
    plugin_interop::PreparedDeviceInvocation,
};

use super::*;

pub(super) struct ResidentPlan {
    invocation: PreparedDeviceInvocation,
    inputs: Vec<(String, Option<usize>)>,
    logits_slot: usize,
    resident_count: usize,
    logits_shape: Vec<usize>,
    growth: Option<Growth>,
    explicit_fixed_turns: bool,
    multi_row: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CursorExtent {
    Query,
    Past,
    Present,
}

#[derive(Default)]
struct Growth {
    symbols: HashMap<SymbolId, CursorExtent>,
    maximum: Option<usize>,
}

impl Growth {
    fn bind(&mut self, symbol: SymbolId, extent: CursorExtent, port: &str) -> anyhow::Result<()> {
        ensure!(
            self.symbols
                .get(&symbol)
                .is_none_or(|bound| *bound == extent),
            "trusted Device port '{port}' reuses symbol {symbol:?} for conflicting query, past or present extents; declare distinct ONNX dimensions"
        );
        self.symbols.insert(symbol, extent);
        Ok(())
    }

    fn check_limit(&self, present: usize) -> anyhow::Result<()> {
        ensure!(
            self.maximum.is_none_or(|maximum| present <= maximum),
            "trusted Device state would grow to {present} above its authored maximum {:?}; shorten the conversation",
            self.maximum
        );
        Ok(())
    }

    fn invocation(&self, past: usize, present: usize) -> HashMap<SymbolId, usize> {
        self.symbols
            .iter()
            .map(|(&symbol, &extent)| {
                (
                    symbol,
                    match extent {
                        CursorExtent::Past => past,
                        CursorExtent::Present => present,
                        CursorExtent::Query => present - past,
                    },
                )
            })
            .collect()
    }
}

impl NativeDecodeSession {
    pub(super) fn configure_resident_plan(
        &mut self,
        provider: &PluginExecutionProvider,
        io: &nxrt_metadata::DecoderAbi,
        explicit_extents: bool,
        multi_row: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            !self.kv_inputs.is_empty()
                && self.hidden_output.is_none()
                && self.cuda.is_none()
                && self.compact_gqa.is_empty()
                && self.prefix_window.is_none()
                && self.step_inputs.iter().all(|binding| !matches!(
                    binding.source,
                    NativeStepInputSource::InputsEmbeds | NativeStepInputSource::Routed
                )),
            "trusted Device decoder requires authored recurrent state, token inputs and logits only; select Host for other decoder contracts"
        );
        let outputs = self.session.outputs();
        let logits_slot = outputs.iter().position(|port| port.name == self.logits)
            .context("trusted Device decoder is missing its resolved logits output; check decoder I/O metadata")?;
        ensure!(
            outputs.len() == self.kv_inputs.len() + 1,
            "trusted Device decoder requires exactly one logits output and one output per recurrent state port"
        );
        let logits = &outputs[logits_slot];
        let mut growth = Growth::default();
        if multi_row {
            ensure!(
                explicit_extents,
                "symbolic CUDA prefill requires a symbolic Device invocation"
            );
            let token_port = self
                .step_input_name(NativeStepInputSource::TokenIds)
                .context("symbolic CUDA prefill needs a declared token input")?;
            let token = self
                .session
                .inputs()
                .iter()
                .find(|input| input.name == token_port)
                .context("symbolic CUDA prefill is missing its declared token input")?;
            let (DataType::Int64, [Dim::Static(1), Dim::Symbolic(query)]) =
                (token.dtype, token.shape.as_slice())
            else {
                anyhow::bail!("symbolic CUDA token port '{token_port}' must be INT64 [1, query]");
            };
            growth.bind(*query, CursorExtent::Query, token_port)?;
            for binding in &self.step_inputs {
                let input = self
                    .session
                    .inputs()
                    .iter()
                    .find(|input| input.name == binding.name)
                    .with_context(|| {
                        format!("missing declared symbolic CUDA input '{}'", binding.name)
                    })?;
                match (binding.source, input.dtype, input.shape.as_slice()) {
                    (NativeStepInputSource::TokenIds, _, _) if input.name == token_port => {}
                    (
                        NativeStepInputSource::PositionIds,
                        DataType::Int64,
                        [Dim::Static(1), Dim::Symbolic(rows)],
                    ) => {
                        growth.bind(*rows, CursorExtent::Query, &binding.name)?;
                    }
                    (NativeStepInputSource::LogitsIndices, DataType::Int64, [Dim::Static(1)]) => {}
                    _ => anyhow::bail!(
                        "symbolic CUDA prefill cannot bind '{}' ({:?}, {:?} {:?}); use INT64 token/position ports [1, query] and optionally a one-element INT64 last-logit index",
                        binding.name,
                        binding.source,
                        input.dtype,
                        input.shape
                    ),
                }
            }
        }
        let logits_shape = nxrt_ir::as_static_shape(&logits.shape)
            .context("trusted Device decoder needs fixed single-token logits; export last-token logits for symbolic CUDA prefill")?;
        ensure!(
            logits.dtype == DataType::Float32
                && matches!(logits_shape.as_slice(), [1, width] | [1, 1, width] if *width > 0),
            "trusted Device decoder requires fixed single-row FP32 logits"
        );
        let replacements = self.session.inputs().iter().map(|input| {
            if !self.kv_inputs.contains(&input.name) {
                ensure!(multi_row || nxrt_ir::as_static_shape(&input.shape).is_some(),
                    "trusted Device decoder input '{}' must have static dimensions outside authored append state", input.name);
                return Ok(None);
            }
            let slot = outputs.iter().position(|out| self.present_to_past.get(&out.name) == Some(&input.name))
                .with_context(|| format!("trusted Device decoder has no successor for state port '{}'; check decoder I/O metadata", input.name))?;
            let output = &outputs[slot];
            let (group, port) = io.state_groups.iter().find_map(|group| {
                group.ports.iter().find(|port| port.input == input.name && port.output == output.name)
                    .map(|port| (group, port))
            }).with_context(|| format!("trusted Device state '{}' requires authored input and successor ports", input.name))?;
            let binding = self.state_bindings.get(&input.name)
                .with_context(|| format!("missing resolved binding for trusted Device state '{}'", input.name))?;
            ensure!(slot != logits_slot && input.dtype == output.dtype && port.initializer.is_some(),
                "trusted Device state '{}' must have an authored seed and a same-dtype successor distinct from logits", input.name);
            match (&binding.update, &port.recurrence) {
                (StateUpdate::Replace, ShapeRecurrence::Invariant) if !multi_row => ensure!(
                    input.shape == output.shape && nxrt_ir::as_static_shape(&input.shape).is_some(),
                    "trusted Device replacement '{}' must match its successor's fixed shape", input.name
                ),
                (StateUpdate::Append, recurrence @ (ShapeRecurrence::Growing { axis, .. } | ShapeRecurrence::Bounded { axis, .. }))
                    if explicit_extents && (multi_row || matches!(recurrence, ShapeRecurrence::Growing { .. })) => {
                    ensure!(group.update == Some(StateUpdate::Append)
                        && group.aliasing != nxrt_metadata::StateAliasing::Required
                        && group.sequence_axis == Some(*axis)
                        && binding.sequence_axis == Some(*axis) && input.shape.len() == output.shape.len(),
                        "trusted Device append state '{}' requires separate owners and an authored growing axis shared by both ranked ports", input.name);
                    let (Some(Dim::Symbolic(past)), Some(Dim::Symbolic(present))) =
                        (input.shape.get(*axis), output.shape.get(*axis)) else {
                        anyhow::bail!("trusted Device append state '{}' requires symbolic past and present axes", input.name);
                    };
                    ensure!(input.shape.iter().zip(&output.shape).enumerate().all(|(index, (a, b))|
                        index == *axis || matches!(a, Dim::Static(extent) if *extent > 0) && a == b),
                        "trusted Device append state '{}' requires equal fixed non-growing dimensions", input.name);
                    let seed = self.make_empty_past(&input.name)?;
                    ensure!(seed.shape.get(*axis) == Some(&0)
                        && seed.shape.iter().zip(&input.shape).enumerate().all(|(index, (&extent, dim))|
                            index == *axis || dim.as_static() == Some(extent)),
                        "trusted Device append state '{}' requires a zero-history seed with the resolved non-growing dimensions", input.name);
                    growth.bind(*past, CursorExtent::Past, &input.name)?;
                    growth.bind(*present, CursorExtent::Present, &output.name)?;
                    let maximum = port.maximum_extent.filter(|maximum| *maximum > 0)
                        .with_context(|| format!(
                            "trusted Device append state '{}' requires a resolved positive authored maximum; bind a literal maximum in its workflow",
                            input.name
                        ))?;
                    growth.maximum = Some(growth.maximum.map_or(maximum, |old| old.min(maximum)));
                }
                _ => anyhow::bail!("trusted Device state '{}' requires invariant replacement or explicitly enabled authored append growth; select Host for other recurrence", input.name),
            }
            Ok(Some(if slot > logits_slot { slot - 1 } else { slot }))
        }).collect::<anyhow::Result<Vec<_>>>()?;
        ensure!(
            !explicit_extents || growth.maximum.is_some(),
            "explicit Device geometry requires at least one authored append-growing state port; use the fixed Device profile for invariant replacements"
        );
        let mut dispositions = vec![PluginOutputDisposition::Resident; outputs.len()];
        dispositions[logits_slot] = PluginOutputDisposition::Host;
        let invocation = provider
            .prepare_resident_invocation(&self.session, &dispositions)
            .context("prepare the complete trusted Device decoder invocation; check plugin support and decoder I/O metadata")?;
        self.resident_plan = Some(ResidentPlan {
            invocation,
            inputs: self
                .session
                .inputs()
                .iter()
                .map(|port| port.name.clone())
                .zip(replacements)
                .collect(),
            logits_slot,
            resident_count: self.kv_inputs.len(),
            logits_shape,
            growth: explicit_extents.then_some(growth),
            explicit_fixed_turns: false,
            multi_row,
        });
        Ok(())
    }

    pub(crate) fn has_resident_plan(&self) -> bool {
        self.resident_plan.is_some()
    }

    pub(crate) fn supports_explicit_fixed_resident_turns(&self) -> bool {
        self.resident_plan
            .as_ref()
            .is_some_and(|plan| plan.explicit_fixed_turns)
    }

    pub(crate) fn may_close_resident_owner(&self) -> bool {
        self.resident_plan
            .as_ref()
            .is_some_and(|plan| plan.explicit_fixed_turns || plan.multi_row)
    }

    pub(crate) fn admit_explicit_fixed_cuda_turns(&mut self) -> anyhow::Result<()> {
        let plan = self.resident_plan.as_mut().context(
            "explicit CUDA did not produce a resident decoder plan; use a compatible authored decoder",
        )?;
        ensure!(
            plan.growth.is_none(),
            "explicit CUDA turn requires fixed resident state geometry"
        );
        plan.explicit_fixed_turns = true;
        Ok(())
    }

    pub(super) fn resident_next_logits(
        &mut self,
        candidate: &mut ResidentCandidate,
        pending: &[TokenId],
    ) -> anyhow::Result<LogitsRow> {
        let plan = self
            .resident_plan
            .as_ref()
            .context("missing trusted Device decoder plan; reload the model")?;
        let multi_row = plan.multi_row;
        if let Some(growth) = &plan.growth {
            let end = candidate.position.checked_add(pending.len()).context(
                "trusted Device decoder suffix overflows its position; shorten the conversation",
            )?;
            growth.check_limit(end)?;
        }
        let mut chunks = if multi_row {
            self.next_token_chunks(pending, candidate.position)
                .unwrap_or_else(|| vec![pending.len()])
                .into_iter()
        } else {
            Vec::new().into_iter()
        };
        let mut logits = None;
        let mut offset = 0;
        while offset < pending.len() {
            let rows = if multi_row {
                chunks
                    .next()
                    .context("symbolic CUDA prefill chunk plan omitted pending tokens")?
            } else {
                1
            };
            let end = offset
                .checked_add(rows)
                .context("symbolic CUDA prefill chunk offset overflow")?;
            let tokens = pending
                .get(offset..end)
                .filter(|tokens| !tokens.is_empty())
                .context("symbolic CUDA prefill chunk plan does not match the pending suffix")?;
            let position = candidate.position;
            let next = position
                .checked_add(rows)
                .context("trusted Device decoder position overflow; shorten the conversation")?;
            ensure!(
                candidate.current.is_some() == (position != 0),
                "trusted Device recurrent owners and decoder cursor disagree at position {position}; reload the decoder"
            );
            self.check_fixed_attention_context(position, rows)?;
            let mut tensors = self.prepare_cpu_step_inputs(tokens, position, next, &[], true)?;
            if candidate.current.is_none() {
                for name in &self.kv_inputs {
                    tensors.push((name.clone(), self.make_empty_past(name)?));
                }
            }
            let plan = self
                .resident_plan
                .as_ref()
                .context("missing trusted Device decoder plan; reload the model")?;
            let extents = plan
                .growth
                .as_ref()
                .map(|growth| growth.invocation(position, next));
            let bindings = plan.inputs.iter().map(|(port, slot)| {
                let host = || tensors.iter().find(|(name, _)| name == port)
                    .with_context(|| format!("trusted Device decoder input '{port}' has no Host value; check decoder I/O metadata"))
                    .and_then(|(_, tensor)| Ok(tensor.try_as_host_bytes()?));
                match slot {
                    None => Ok(ResidentBinding::Host(host()?)),
                    Some(index) => Ok(ResidentBinding::Replacement {
                        index: *index, seed: if candidate.current.is_none() { host()? } else { &[] },
                    }),
                }
            }).collect::<anyhow::Result<Vec<_>>>()?;
            let bytes = candidate.step(plan, &bindings, extents.as_ref())?;
            #[cfg(all(test, target_os = "linux", feature = "native-cuda"))]
            if multi_row {
                PREFILL_ROWS.with(|widths| widths.borrow_mut().push(rows));
            }
            let logits_shape = plan.logits_shape.clone();
            drop(bindings);
            self.reclaim_cpu_step_inputs(tensors);
            let tensor = self.session.host_tensor_allocator()?.from_raw(
                DataType::Float32,
                logits_shape,
                &bytes,
            )?;
            logits = LogitsBatch::from_host_rows(tensor::extract_logits(&tensor)?).pop();
            candidate.position = next;
            if candidate.committed.is_some() {
                self.current_len = next;
            }
            offset = end;
        }
        logits.context("trusted Device decoder requires a nonempty pending token suffix")
    }
}

type Owners = Rc<Vec<PluginDeviceTensor>>;

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
thread_local! {
    static LAST_DISPOSABLE_SUCCESSOR: RefCell<Option<std::rc::Weak<Vec<PluginDeviceTensor>>>> =
        const { RefCell::new(None) };
}

#[cfg(all(test, target_os = "linux", feature = "native-cuda"))]
thread_local! {
    static PREFILL_ROWS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

#[cfg(all(test, target_os = "linux", feature = "native-cuda"))]
pub(crate) fn take_prefill_rows() -> Vec<usize> {
    PREFILL_ROWS.with(|rows| std::mem::take(&mut *rows.borrow_mut()))
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
pub(crate) fn disposable_successor_retired() -> bool {
    LAST_DISPOSABLE_SUCCESSOR.with(|slot| {
        slot.borrow_mut()
            .take()
            .is_some_and(|owner| owner.strong_count() == 0)
    })
}

/// Owned by the local runtime, never by the Send compiled decoder cache.
#[derive(Default)]
pub(crate) struct ResidentState(Rc<RefCell<Option<Owners>>>);

/// Dropping a candidate abandons all turn-private versions.
pub(crate) struct ResidentCandidate {
    committed: Option<Rc<RefCell<Option<Owners>>>>,
    current: Option<Owners>,
    position: usize,
}

impl ResidentState {
    pub(crate) fn clear(&mut self) {
        self.0.borrow_mut().take();
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
    pub(crate) fn retirement_probe(&self) -> Option<impl Fn() -> bool + use<>> {
        let owner = self.0.borrow().as_ref().map(Rc::downgrade)?;
        Some(move || owner.strong_count() == 0)
    }

    pub(crate) fn begin(&self, position: usize) -> ResidentCandidate {
        ResidentCandidate {
            committed: Some(self.0.clone()),
            current: self.0.borrow().clone(),
            position,
        }
    }
}

enum ResidentBinding<'a> {
    Host(&'a [u8]),
    Replacement { index: usize, seed: &'a [u8] },
}

impl ResidentCandidate {
    pub(crate) fn disposable() -> Self {
        Self {
            committed: None,
            current: None,
            position: 0,
        }
    }

    pub(crate) fn position(&self) -> usize {
        self.position
    }

    pub(crate) fn commit(self) {
        if let Some(committed) = self.committed {
            *committed.borrow_mut() = self.current;
        }
    }

    /// `index` addresses resident successors in Session output order, excluding logits.
    fn step(
        &mut self,
        plan: &ResidentPlan,
        bindings: &[ResidentBinding<'_>],
        extents: Option<&HashMap<SymbolId, usize>>,
    ) -> anyhow::Result<Vec<u8>> {
        let resident_count = plan.resident_count;
        let inputs = bindings
            .iter()
            .map(|binding| match *binding {
                ResidentBinding::Host(bytes) => Ok(PluginDeviceInput::Host(bytes)),
                ResidentBinding::Replacement { index, seed } => {
                    ensure!(index < resident_count, "replacement index {index} does not name a resident decoder output; check decoder I/O metadata");
                    match &self.current {
                        None => Ok(PluginDeviceInput::Host(seed)),
                        Some(current) => current
                            .get(index)
                            .map(PluginDeviceInput::Resident)
                            .with_context(|| format!("resident decoder has no successor at index {index}; reload the decoder")),
                    }
                }
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let outputs = plan.invocation.run(inputs, extents)
            .context("execute trusted resident decoder partition; check Device plugin support for the complete decoder graph")?;
        let mut logits = None;
        let mut successors = Vec::with_capacity(resident_count);
        for (slot, output) in outputs.into_iter().enumerate() {
            match output {
                PluginDeviceOutput::Host(bytes) if slot == plan.logits_slot => logits = Some(bytes),
                PluginDeviceOutput::Resident(owner) if slot != plan.logits_slot => {
                    successors.push(owner)
                }
                _ => anyhow::bail!(
                    "trusted decoder returned the wrong disposition at output {slot}; check plugin output bindings"
                ),
            }
        }
        let logits = logits
            .context("trusted decoder omitted resolved logits; check plugin output bindings")?;
        ensure!(
            successors.len() == resident_count,
            "trusted decoder omitted recurrent successors; check plugin output bindings"
        );
        let successors = Rc::new(successors);
        #[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
        if self.committed.is_none() {
            LAST_DISPOSABLE_SUCCESSOR
                .with(|slot| *slot.borrow_mut() = Some(Rc::downgrade(&successors)));
        }
        self.current = Some(successors);
        Ok(logits)
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
pub(crate) fn fixture_decoder(
    governor: &crate::EngineResourceGovernor,
    growing: bool,
) -> anyhow::Result<(tempfile::TempDir, NativeDecodeSession)> {
    fixture_decoder_with_registration(
        governor,
        growing,
        if growing {
            "decoder-growing"
        } else {
            "resident-mixed"
        },
    )
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
pub(crate) fn fixture_decoder_with_registration(
    governor: &crate::EngineResourceGovernor,
    growing: bool,
    registration: &str,
) -> anyhow::Result<(tempfile::TempDir, NativeDecodeSession)> {
    use nxrt_session::{
        plugin_interop::PluginDeviceEnumeration, plugin_interop::PluginDeviceFactory,
        plugin_interop::PluginDeviceGeometry,
    };
    let (directory, library) = tests::fixture_library()?;
    // SAFETY: the fixture finishes transfer and compute before each stream is released.
    // The growing fixture validates concrete output geometry before writing.
    let trusted = unsafe {
        crate::StrictDevicePluginSpec::new(
            library,
            Some(registration.into()),
            "fixture",
            nxrt_ir::DeviceType::Custom(42),
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            if growing {
                PluginDeviceGeometry::Symbolic
            } else {
                PluginDeviceGeometry::Static
            },
        )?
    };
    let decoder = load_resident_fixture(governor, directory.path(), growing, trusted)?;
    Ok((directory, decoder))
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
pub(crate) fn load_resident_fixture(
    governor: &crate::EngineResourceGovernor,
    directory: &std::path::Path,
    growing: bool,
    trusted: crate::StrictDevicePluginSpec,
) -> anyhow::Result<NativeDecodeSession> {
    let (model, io) = write_resident_fixture(directory, growing, false)?;
    NativeDecodeSession::load_with_resources(
        crate::native_model_source::NativeModelSource::File(model),
        crate::NativeDecodeDevice::TrustedDevicePlugin(trusted),
        NativeDecodeLoadOptions {
            onnx_load_limits: &Default::default(),
            state_scope: crate::ProcessorAllocationScope::external_host(
                Arc::new(governor.memory().clone()),
                &governor.process_memory_manager(),
            )?,
            parameter_overlay_sources: &[],
            external_mapping_admission: Some(governor.mapping_admission()),
            keyed_weight_files: &[],
            cpu_resources: governor.cpu_memory_resources(Default::default()),
            #[cfg(feature = "native-cuda")]
            cuda_offload_policy: None,
            #[cfg(feature = "native-cuda")]
            cuda_memory_governor: Arc::new(governor.memory().clone()),
            #[cfg(feature = "native-cuda")]
            process_memory_manager: governor.process_memory_manager(),
            io: Some(&io),
            metadata_max_len: Some(16),
            key_sequence_lengths_policy: crate::decode::KeySequenceLengthsPolicy::Canonical,
            decode_precision: nxrt_session::DecodePrecision::Model,
            decode_batch: Some(1),
        },
    )
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
pub(crate) fn write_resident_fixture(
    directory: &std::path::Path,
    growing: bool,
    discriminating_logits: bool,
) -> anyhow::Result<(std::path::PathBuf, nxrt_metadata::DecoderAbi)> {
    use nxrt_metadata::{
        BatchLayout, DecoderAbi, DecoderStateGroup, DecoderStateInitializer,
        DecoderStateInitializerOrigin, DecoderStatePort, LiteralValue, LoopStatePair, ScalarValue,
        ShapeRecurrence, StateAliasing, StateKind, StateUpdate, TensorContract, TensorDimension,
    };
    let model = directory.join("decoder.onnx.textproto");
    let text = r#"
        ir_version: 10
        opset_import { domain: "" version: 13 }
        graph {
            name: "resident-decoder"
            node { input: "ids" output: "logits" op_type: "Cast" attribute { name: "to" type: INT i: 1 } }
            node { input: "state" input: "logits" output: "next" op_type: "Add" }
            input { name: "ids" type { tensor_type { elem_type: 7 shape { dim { dim_value: 1 } dim { dim_value: 1 } } } } }
            input { name: "state" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 1 } } } } }
            output { name: "logits" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 1 } } } } }
            output { name: "next" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 1 } } } } }
        }
    "#;
    let text = if discriminating_logits {
        assert!(!growing);
        text.replace("output: \"logits\" op_type: \"Cast\"", "output: \"score\" op_type: \"Cast\"")
            .replace("input: \"state\" input: \"logits\" output: \"next\" op_type: \"Add\" }",
                "input: \"state\" input: \"score\" output: \"next\" op_type: \"Add\" }\n\
                 node { input: \"score\" input: \"state\" output: \"logits\" op_type: \"Concat\" attribute { name: \"axis\" type: INT i: 1 } }")
            .replace("name: \"logits\" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 1 }", "name: \"logits\" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 2 }")
    } else if growing {
        text.replace(
            "output: \"next\" op_type: \"Add\"",
            "output: \"next\" op_type: \"Concat\" attribute { name: \"axis\" type: INT i: 1 }",
        )
        .replace("name: \"state\" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 1 }", "name: \"state\" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_param: \"past\" }")
        .replace("name: \"next\" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 1 }", "name: \"next\" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_param: \"present\" }")
    } else {
        text.to_owned()
    };
    std::fs::write(&model, text)?;
    let contract = TensorContract {
        dtype: "float32".into(),
        shape: vec![
            TensorDimension::Fixed(1),
            if growing {
                TensorDimension::Any
            } else {
                TensorDimension::Fixed(1)
            },
        ],
        optional: false,
        batch_layout: if discriminating_logits {
            BatchLayout::RequestAligned { axis: 0 }
        } else {
            BatchLayout::Shared
        },
        padding: vec![],
    };
    let mut seed_contract = contract.clone();
    if growing {
        seed_contract.shape[1] = TensorDimension::Fixed(0);
    }
    let io = DecoderAbi {
        token_input: Some("ids".into()),
        logits_output: Some("logits".into()),
        state_pairs: Some(vec![LoopStatePair {
            input: "state".into(),
            output: "next".into(),
        }]),
        state_groups: vec![DecoderStateGroup {
            name: "carry".into(),
            kind: if growing || discriminating_logits {
                StateKind::FullAttention
            } else {
                StateKind::Recurrent
            },
            properties: None,
            sequence_axis: growing.then_some(1),
            layout: "scalar".into(),
            aliasing: StateAliasing::Forbidden,
            update: Some(if growing {
                StateUpdate::Append
            } else {
                StateUpdate::Replace
            }),
            reuse: Default::default(),
            capabilities: Default::default(),
            quantization: None,
            ports: vec![DecoderStatePort {
                contract: contract.clone(),
                recurrence: if growing {
                    ShapeRecurrence::Growing {
                        axis: 1,
                        increment: "accepted_len".into(),
                        max: "fixture_limit".into(),
                    }
                } else {
                    ShapeRecurrence::Invariant
                },
                maximum_extent: growing.then_some(5),
                initializer: Some(DecoderStateInitializer {
                    origin: DecoderStateInitializerOrigin::Literal,
                    contract: seed_contract,
                    value: LiteralValue::Scalar(ScalarValue::Float(7.)),
                }),
                role: None,
                layer: None,
                batch_axis: None,
                input: "state".into(),
                output: "next".into(),
            }],
        }],
        ..Default::default()
    };
    Ok((model, io))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbolic_cuda_prefill_extents_separate_query_past_and_present() -> anyhow::Result<()> {
        let mut graph = nxrt_ir::Graph::new();
        let query = graph.intern_symbol("query");
        let past = graph.intern_symbol("past");
        let present = graph.intern_symbol("present");
        let mut growth = Growth::default();
        growth.bind(query, CursorExtent::Query, "ids")?;
        growth.bind(past, CursorExtent::Past, "past")?;
        growth.bind(present, CursorExtent::Present, "present")?;
        growth.bind(query, CursorExtent::Query, "logits")?;
        assert!(growth.bind(past, CursorExtent::Query, "ids").is_err());
        assert_eq!(
            growth.invocation(0, 3),
            [(query, 3), (past, 0), (present, 3)].into()
        );
        assert_eq!(
            growth.invocation(3, 5),
            [(query, 2), (past, 3), (present, 5)].into()
        );
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub(super) fn fixture_library() -> anyhow::Result<(tempfile::TempDir, std::path::PathBuf)> {
        let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let directory = tempfile::tempdir()?;
        let library = directory.path().join("fixture.so");
        ensure!(
            std::process::Command::new("cc")
                .args(["-shared", "-fPIC", "-I"])
                .arg(crates.join("nxrt-ort-sys/third_party/onnxruntime/include"))
                .arg(crates.join("nxrt-session/tests/fixtures/plugin_device_profile.c"))
                .arg("-o")
                .arg(&library)
                .status()?
                .success(),
            "compile the resident Device plugin fixture with cc"
        );
        Ok((directory, library))
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn configured_cuda_selection_does_not_use_a_legacy_factory() -> anyhow::Result<()> {
        let (_directory, library) = fixture_library()?;
        let authority =
            crate::DeviceMemoryAuthority::new(crate::DeviceCompatibilityDomain::Cuda(0), 64 << 20);
        let memory = nxrt_ep_api::abi::GovernedDeviceMemory::new(0, Arc::new(authority))?;
        // SAFETY: this repository fixture is trusted. The CUDA-specific
        // selection must reject its missing configured factory before calling it.
        let spec = unsafe {
            nxrt_session::plugin_interop::cuda::configured_device_spec(
                library,
                memory,
                nxrt_session::plugin_interop::PluginDeviceGeometry::Static,
            )?
        };
        let Err(error) = (unsafe { nxrt_ep_api::abi::PluginLibrary::open_native(spec.spec()) })
        else {
            anyhow::bail!("explicit configured CUDA accepted a legacy factory");
        };
        assert!(
            error
                .to_string()
                .contains("CAP_CREATE_CONFIGURED_FACTORY_V1")
        );
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn resident_plugin_handoff_abort_and_commit() -> anyhow::Result<()> {
        use nxrt_session::{
            InferenceSession, plugin_interop::PluginDeviceEnumeration,
            plugin_interop::PluginDeviceFactory, plugin_interop::PluginDeviceGeometry,
        };
        let (directory, library) = fixture_library()?;
        let cpu = Arc::new(
            nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(Default::default())?,
        );
        // SAFETY: the fixture finishes transfer and compute before each stream is released.
        let spec = unsafe {
            crate::StrictDevicePluginSpec::new(
                library,
                Some("resident-mixed".into()),
                "fixture",
                nxrt_ir::DeviceType::Custom(42),
                Default::default(),
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                PluginDeviceGeometry::Static,
            )?
        };
        let provider = Arc::new(PluginExecutionProvider::new(spec, cpu)?);
        let model = directory.path().join("decoder.onnx.textproto");
        std::fs::write(
            &model,
            r#"
            ir_version: 10
            opset_import { domain: "" version: 13 }
            graph {
                name: "resident-turn"
                node { input: "state" output: "next" op_type: "Neg" }
                node { input: "next" output: "logits" op_type: "Neg" }
                input { name: "state" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
                output { name: "next" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
                output { name: "logits" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
            }
        "#,
        )?;
        let session = InferenceSession::builder()
            .model(model)
            .device(nxrt_session::DevicePreference::Cpu)
            .execution_provider(provider.clone())
            .build()?;
        let plan = ResidentPlan {
            invocation: provider.prepare_resident_invocation(
                &session,
                &[
                    PluginOutputDisposition::Resident,
                    PluginOutputDisposition::Host,
                ],
            )?,
            inputs: vec![("state".into(), Some(0))],
            logits_slot: 1,
            resident_count: 1,
            logits_shape: vec![1],
            growth: None,
            explicit_fixed_turns: false,
            multi_row: false,
        };
        drop(session);
        let seed = 7_f32.to_ne_bytes();
        let bindings = [ResidentBinding::Replacement {
            index: 0,
            seed: &seed,
        }];
        let state = ResidentState::default();
        let mut first = state.begin(0);
        assert_eq!(first.step(&plan, &bindings, None)?, seed);
        first.commit();
        {
            let mut abort = state.begin(1);
            assert_eq!(abort.step(&plan, &bindings, None)?, 8_f32.to_ne_bytes());
            assert_eq!(abort.step(&plan, &bindings, None)?, 9_f32.to_ne_bytes());
        }
        let mut retry = state.begin(1);
        assert_eq!(retry.step(&plan, &bindings, None)?, 8_f32.to_ne_bytes());
        retry.commit();
        assert_eq!(
            state.begin(2).step(&plan, &bindings, None)?,
            9_f32.to_ne_bytes()
        );
        Ok(())
    }

    #[test]
    fn resident_decoder_keeps_compiled_session_send() {
        fn require_send<T: Send>() {}
        require_send::<super::super::NativeDecodeSession>();
    }
    #[test]
    fn resident_growth_shares_only_equal_cursor_roles() -> anyhow::Result<()> {
        let past = SymbolId(0);
        let present = SymbolId(1);
        let mut growth = Growth {
            maximum: Some(3),
            ..Default::default()
        };
        growth.bind(past, CursorExtent::Past, "layer_0_past")?;
        growth.bind(past, CursorExtent::Past, "layer_1_past")?;
        growth.bind(present, CursorExtent::Present, "layer_0_present")?;
        let error = growth
            .bind(past, CursorExtent::Present, "layer_1_present")
            .unwrap_err();
        assert!(error.to_string().contains("layer_1_present"));
        assert_eq!(
            growth.invocation(0, 1),
            HashMap::from([(past, 0), (present, 1)])
        );
        assert_eq!(
            growth.invocation(2, 3),
            HashMap::from([(past, 2), (present, 3)])
        );
        growth.check_limit(3)?;
        assert!(growth.check_limit(4).is_err());
        Ok(())
    }
}

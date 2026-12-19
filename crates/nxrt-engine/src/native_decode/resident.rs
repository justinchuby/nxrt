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

#[cfg(all(test, feature = "native-cuda"))]
#[derive(Debug)]
pub(crate) struct WindowedCudaForward {
    pub past: usize,
    pub present: usize,
    pub owners: usize,
    pub position_shape: Vec<usize>,
    pub positions: Vec<i64>,
}

#[cfg(all(test, feature = "native-cuda"))]
thread_local! {
    static WINDOWED_CUDA_FORWARDS: RefCell<Vec<WindowedCudaForward>> = const { RefCell::new(Vec::new()) };
}

#[cfg(all(test, feature = "native-cuda"))]
pub(crate) fn take_windowed_cuda_forwards() -> Vec<WindowedCudaForward> {
    WINDOWED_CUDA_FORWARDS.with(|forwards| std::mem::take(&mut *forwards.borrow_mut()))
}

pub(super) struct ResidentPlan {
    invocation: PreparedDeviceInvocation,
    inputs: Vec<(String, Option<usize>)>,
    logits_slot: usize,
    resident_count: usize,
    logits_shape: Vec<usize>,
    growth: Option<Growth>,
    serves_stateless: bool,
    eager: Option<EagerGeometry>,
}

struct EagerGeometry {
    inputs: Vec<nxrt_session::IoMeta>,
    logits: nxrt_session::IoMeta,
    output_count: usize,
    successors: Vec<usize>,
    fixed_extents: HashMap<SymbolId, usize>,
    funded_kv: Option<nxrt_ep_api::resources::ResourceFunding>,
    windowed_cuda_limit: Option<usize>,
}

fn bind_port_extent(
    extents: &mut HashMap<SymbolId, usize>,
    dim: Dim,
    actual: usize,
    port: &str,
    axis: usize,
) -> anyhow::Result<()> {
    let matches = match dim {
        Dim::Static(expected) => expected == actual,
        Dim::Symbolic(symbol) => extents
            .insert(symbol, actual)
            .is_none_or(|old| old == actual),
    };
    ensure!(
        matches,
        "Device decoder port '{port}' axis {axis} cannot bind extent {actual} to {dim:?}; use consistent declared boundary geometry"
    );
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CursorExtent {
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
            "trusted Device state port '{port}' reuses symbol {symbol:?} for conflicting past and present extents; declare distinct ONNX dimensions"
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
        context_max: Option<usize>,
        windowed: bool,
    ) -> anyhow::Result<()> {
        let sequence = self.step_input_name(if windowed {
            NativeStepInputSource::InputsEmbeds
        } else {
            NativeStepInputSource::TokenIds
        });
        let sequence_port = self
            .session
            .inputs()
            .iter()
            .find(|port| Some(port.name.as_str()) == sequence);
        let eager = provider.spec().cuda_factory().is_some()
            && explicit_extents
            && sequence_port.is_some_and(|port| {
                if windowed {
                    // This route binds a symbolic batch to one using the actual
                    // [1, S, H] producer tensor and checks it against the KV seed.
                    matches!(
                        port.shape.as_slice(),
                        [Dim::Static(1) | Dim::Symbolic(_), Dim::Symbolic(_), Dim::Static(width)]
                            if *width > 0
                    )
                } else {
                    matches!(port.shape.as_slice(), [_, Dim::Symbolic(_)])
                }
            });
        ensure!(
            !windowed || eager,
            "windowed CUDA requires a strict configured Device plan with [batch, rows, hidden] embeddings; batch must be one or symbolic, rows symbolic, and hidden a positive fixed extent (port {sequence:?}, declared shape {:?}, explicit extents {explicit_extents})",
            sequence_port.map(|port| port.shape.as_slice()),
        );
        if eager {
            return self.configure_eager_resident_plan(provider, io, context_max, windowed);
        }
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
        let logits_shape = nxrt_ir::as_static_shape(&logits.shape)
            .context("trusted Device decoder logits must have a fixed single-token shape")?;
        ensure!(
            logits.dtype == DataType::Float32
                && matches!(logits_shape.as_slice(), [1, width] | [1, 1, width] if *width > 0),
            "trusted Device decoder requires fixed single-row FP32 logits"
        );
        let mut growth = Growth::default();
        let replacements = self.session.inputs().iter().map(|input| {
            if !self.kv_inputs.contains(&input.name) {
                ensure!(nxrt_ir::as_static_shape(&input.shape).is_some(),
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
                (StateUpdate::Replace, ShapeRecurrence::Invariant) => ensure!(
                    input.shape == output.shape && nxrt_ir::as_static_shape(&input.shape).is_some(),
                    "trusted Device replacement '{}' must match its successor's fixed shape", input.name
                ),
                (StateUpdate::Append, ShapeRecurrence::Growing { axis, .. }) if explicit_extents => {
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
            !explicit_extents || !growth.symbols.is_empty(),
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
            serves_stateless: provider.spec().cuda_factory().is_some(),
            eager: None,
        });
        Ok(())
    }

    fn configure_eager_resident_plan(
        &mut self,
        provider: &PluginExecutionProvider,
        io: &nxrt_metadata::DecoderAbi,
        context_max: Option<usize>,
        windowed: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            self.cuda.is_none()
                && self.compact_gqa.is_empty()
                && self.prefix_window.is_none()
                && !self.kv_inputs.is_empty()
                && self.step_inputs.iter().all(|binding| match binding.source {
                    NativeStepInputSource::InputsEmbeds => windowed,
                    NativeStepInputSource::Routed => false,
                    _ => true,
                }),
            "eager Device decoding requires typed sequence inputs and separate append state; use a model with that decoder contract"
        );
        let (inputs, outputs) = provider.resident_invocation_ports(&self.session)?;
        let logits_slot = outputs
            .iter()
            .position(|port| port.name == self.logits)
            .context("eager Device decoder needs a declared logits output")?;
        let logits = outputs[logits_slot].clone();
        ensure!(
            logits.dtype == DataType::Float32 && matches!(logits.shape.len(), 2 | 3),
            "eager Device logits '{}' require rank two or three FP32, got {:?} {:?}; export compatible logits",
            logits.name,
            logits.dtype,
            logits.shape
        );
        let mut growth = Growth {
            maximum: context_max,
            ..Default::default()
        };
        let mut fixed_extents = HashMap::new();
        let mut successors = Vec::new();
        let mut bindings = Vec::with_capacity(inputs.len());
        for input in &inputs {
            let Some(binding) = self.state_bindings.get(&input.name) else {
                ensure!(
                    !self.kv_inputs.contains(&input.name),
                    "eager Device state '{}' has no resolved append contract",
                    input.name
                );
                bindings.push((input.name.clone(), None));
                continue;
            };
            let output = outputs.get(binding.output_slot).with_context(|| {
                format!(
                    "eager Device state '{}' has no compiled successor",
                    input.name
                )
            })?;
            let (group, port) = io
                .state_groups
                .iter()
                .find_map(|group| {
                    group
                        .ports
                        .iter()
                        .find(|port| port.input == input.name && port.output == output.name)
                        .map(|port| (group, port))
                })
                .with_context(|| {
                    format!(
                        "eager Device state '{}' needs an authored successor",
                        input.name
                    )
                })?;
            let axis = binding.sequence_axis.with_context(|| {
                format!(
                    "eager Device state '{}' needs a resolved sequence axis",
                    input.name
                )
            })?;
            ensure!(
                binding.update == StateUpdate::Append
                    && group.aliasing != nxrt_metadata::StateAliasing::Required
                    && input.dtype == output.dtype
                    && input.shape.len() == output.shape.len()
                    && binding.seed_shape().get(axis) == Some(&0),
                "eager Device state '{}' requires zero-history append with separate equal-rank Device bindings",
                input.name
            );
            let (Some(Dim::Symbolic(past)), Some(Dim::Symbolic(present))) =
                (input.shape.get(axis), output.shape.get(axis))
            else {
                anyhow::bail!(
                    "eager Device state '{}' must declare symbolic past and present axes",
                    input.name
                );
            };
            growth.bind(*past, CursorExtent::Past, &input.name)?;
            growth.bind(*present, CursorExtent::Present, &output.name)?;
            for (dim_axis, ((&src, &dst), &seed)) in input
                .shape
                .iter()
                .zip(&output.shape)
                .zip(binding.seed_shape())
                .enumerate()
            {
                if dim_axis != axis {
                    ensure!(
                        seed > 0,
                        "eager Device state '{}' needs a positive fixed extent at axis {dim_axis}",
                        input.name
                    );
                    bind_port_extent(&mut fixed_extents, src, seed, &input.name, dim_axis)?;
                    bind_port_extent(&mut fixed_extents, dst, seed, &output.name, dim_axis)?;
                }
            }
            let maximum = port.maximum_extent;
            ensure!(
                maximum.is_none_or(|value| value > 0)
                    && (maximum.is_some()
                        || !matches!(
                            port.recurrence,
                            ShapeRecurrence::Growing { .. } | ShapeRecurrence::Bounded { .. }
                        )),
                "eager Device state '{}' has an unresolved or zero authored maximum; resolve its positive limit before admitting growth",
                input.name
            );
            if let Some(maximum) = maximum {
                growth.maximum = Some(growth.maximum.map_or(maximum, |old| old.min(maximum)));
            }
            bindings.push((input.name.clone(), Some(successors.len())));
            successors.push(binding.output_slot);
        }
        ensure!(
            successors.len() == self.kv_inputs.len()
                && outputs.iter().enumerate().all(|(index, port)| {
                    index == logits_slot
                        || successors.contains(&index)
                        || self.hidden_output.as_ref() == Some(&port.name)
                }),
            "eager Device text can bind the declared logits, KV successors and optional hidden output only"
        );
        let invocation = provider
            .prepare_resident_invocation(
                &self.session,
                &vec![PluginOutputDisposition::Resident; outputs.len()],
            )
            .context("prepare caller-owned outputs for the complete eager Device decoder")?;
        let windowed_cuda_limit = if windowed {
            anyhow::ensure!(
                provider
                    .spec()
                    .cuda_factory()
                    .is_some_and(|factory| factory.commits_on_demand()),
                "windowed CUDA requires a governed configured Device allocator that commits on demand"
            );
            let bytes = self.kv_reservation(1)?.0.try_into()?;
            let limit = super::cuda_policy::resolve_cuda_kv_capacity(
                None,
                super::cuda_policy::cuda_kv_max_len_from_env()?,
                growth.maximum,
                bytes,
                None,
            )?;
            growth.maximum = Some(limit.max_len);
            Some(limit.max_len)
        } else {
            None
        };
        self.resident_plan = Some(ResidentPlan {
            invocation,
            inputs: bindings,
            logits_slot,
            resident_count: successors.len(),
            logits_shape: Vec::new(),
            growth: Some(growth),
            serves_stateless: !windowed,
            eager: Some(EagerGeometry {
                inputs,
                logits,
                output_count: outputs.len(),
                successors,
                fixed_extents,
                funded_kv: None,
                windowed_cuda_limit,
            }),
        });
        Ok(())
    }

    pub(crate) fn has_resident_plan(&self) -> bool {
        self.resident_plan.is_some()
    }

    #[cfg(feature = "native-cuda")]
    pub(super) fn attach_funded_eager_kv(
        &mut self,
        funding: nxrt_ep_api::resources::ResourceFunding,
    ) -> anyhow::Result<()> {
        let geometry = self
            .resident_plan
            .as_mut()
            .and_then(|plan| plan.eager.as_mut())
            .context(
                "funded CUDA KV requires a complete eager append-state plan with separate outputs",
            )?;
        geometry.funded_kv = Some(funding);
        Ok(())
    }

    pub(super) fn funded_kv_tier(&self) -> Option<nxrt_memory_api::Tier> {
        self.resident_plan
            .as_ref()
            .and_then(|plan| plan.eager.as_ref())
            .and_then(|geometry| geometry.funded_kv.as_ref())
            .map(|funding| funding.device().tier)
    }

    pub(crate) fn supports_funded_token_verification(&self) -> bool {
        // Token-only proposals do not consume hidden outputs. The eager
        // plan has already certified separate append successors.
        self.funded_kv_tier().is_some() && !self.has_non_kv_recurrent_state()
    }

    pub(crate) fn resident_windowed_cuda_limit(&self) -> Option<usize> {
        self.resident_plan
            .as_ref()?
            .eager
            .as_ref()?
            .windowed_cuda_limit
    }

    pub(crate) fn kv_commits_on_demand(&self) -> bool {
        self.resident_windowed_cuda_limit().is_some()
            || self.funded_kv_tier().is_some()
            || self.commits_on_demand()
    }

    pub(crate) fn supports_resident_stateless(&self) -> bool {
        self.resident_plan
            .as_ref()
            .is_some_and(|plan| plan.serves_stateless)
    }

    pub(crate) fn resident_next_logits(
        &mut self,
        candidate: &mut ResidentCandidate,
        pending: &[TokenId],
    ) -> anyhow::Result<LogitsRow> {
        ensure!(
            !pending.is_empty(),
            "trusted Device decoder requires a nonempty pending token suffix"
        );
        if let Some(growth) = self
            .resident_plan
            .as_ref()
            .context("missing trusted Device decoder plan; reload the model")?
            .growth
            .as_ref()
        {
            let end = self.current_len.checked_add(pending.len()).context(
                "trusted Device decoder suffix overflows its position; shorten the conversation",
            )?;
            growth.check_limit(end)?;
        }
        let eager = self
            .resident_plan
            .as_ref()
            .is_some_and(|plan| plan.eager.is_some());
        let chunks = if eager {
            self.plan_text_prefill_chunks(self.current_len, pending.len(), false)
                .unwrap_or_else(|| vec![pending.len()])
        } else {
            vec![1; pending.len()]
        };
        let mut offset = 0;
        let mut logits = None;
        for rows in chunks {
            if eager {
                logits = self
                    .resident_eager_logits(candidate, &pending[offset..offset + rows], true, &[])?
                    .pop();
                offset += rows;
                self.report_text_prefill_chunk(offset, pending.len())?;
                continue;
            }
            let next = self
                .current_len
                .checked_add(rows)
                .context("trusted Device decoder position overflow; shorten the conversation")?;
            ensure!(
                candidate.current.is_some() == (self.current_len != 0),
                "trusted Device recurrent owners and decoder cursor disagree at position {}; reload the decoder",
                self.current_len
            );
            self.check_fixed_attention_context(self.current_len, rows)?;
            let mut tensors = self.prepare_cpu_step_inputs(
                &pending[offset..offset + rows],
                self.current_len,
                next,
                &[],
                true,
            )?;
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
                .map(|growth| growth.invocation(self.current_len, next));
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
            let logits_shape = plan.logits_shape.clone();
            drop(bindings);
            self.reclaim_cpu_step_inputs(tensors);
            let tensor = self.session.host_tensor_allocator()?.from_raw(
                DataType::Float32,
                logits_shape,
                &bytes,
            )?;
            logits = LogitsBatch::from_host_rows(tensor::extract_logits(&tensor)?).pop();
            self.current_len = next;
            offset += rows;
        }
        logits.context("trusted Device decoder requires a nonempty pending token suffix")
    }

    pub(crate) fn resident_verify_logits(
        &mut self,
        candidate: &mut ResidentCandidate,
        pending: &[TokenId],
    ) -> anyhow::Result<LogitsBatch> {
        ensure!(
            self.supports_funded_token_verification(),
            "resident verification requires a funded append-only target without recurrent side state"
        );
        self.resident_eager_logits(candidate, pending, false, &[])
    }

    pub(super) fn resident_workflow_logits(
        &mut self,
        candidate: &mut ResidentCandidate,
        pending: &[TokenId],
        supplied: &[(String, Tensor)],
    ) -> anyhow::Result<LogitsRow> {
        ensure!(
            self.resident_windowed_cuda_limit().is_some(),
            "routed eager Device inputs require the dedicated windowed CUDA image plan"
        );
        self.resident_eager_logits(candidate, pending, true, supplied)?
            .pop()
            .context("windowed CUDA decoder produced no logits")
    }

    fn resident_eager_logits(
        &mut self,
        candidate: &mut ResidentCandidate,
        pending: &[TokenId],
        last_logits: bool,
        supplied: &[(String, Tensor)],
    ) -> anyhow::Result<LogitsBatch> {
        let past = self.current_len;
        let rows = self.invocation_sequence_rows(pending, supplied)?;
        ensure!(
            rows > 0 && candidate.current.is_some() == (past != 0),
            "eager Device KV owners and requested token suffix disagree with cursor {past}"
        );
        let next = past
            .checked_add(rows)
            .context("eager Device decoder cursor overflows; shorten the conversation")?;
        self.check_fixed_attention_context(past, rows)?;
        let growth = self
            .resident_plan
            .as_ref()
            .and_then(|plan| plan.growth.as_ref())
            .context("eager Device decoder has no resolved append geometry")?;
        growth.check_limit(next)?;
        let extents = growth.invocation(past, next);
        let windowed = self.resident_windowed_cuda_limit().is_some();
        let mut tensors = if windowed {
            self.prepare_eager_workflow_step_inputs(pending, past, next, supplied)?
        } else {
            self.prepare_cpu_step_inputs(pending, past, next, &[], last_logits)?
        };
        if candidate.current.is_none() {
            for name in &self.kv_inputs {
                tensors.push((name.clone(), self.make_empty_past(name)?));
            }
        }
        let plan = self.resident_plan.as_ref().expect("checked eager plan");
        let result = candidate.eager_step(
            plan,
            plan.eager.as_ref().expect("checked eager geometry"),
            &tensors,
            supplied.iter().find(|(name, _)| {
                Some(name.as_str()) == self.step_input_name(NativeStepInputSource::InputsEmbeds)
            }),
            extents,
        );
        #[cfg(all(test, feature = "native-cuda"))]
        if windowed
            && result.is_ok()
            && let Some(name) = self.step_input_name(NativeStepInputSource::PositionIds)
            && let Some((_, tensor)) = tensors.iter().find(|(port, _)| port == name)
        {
            let bytes = tensor.try_as_host_bytes()?;
            let positions = match tensor.dtype {
                DataType::Int64 => bytes
                    .chunks_exact(8)
                    .map(|p| i64::from_le_bytes(p.try_into().unwrap()))
                    .collect(),
                DataType::Int32 => bytes
                    .chunks_exact(4)
                    .map(|p| i64::from(i32::from_le_bytes(p.try_into().unwrap())))
                    .collect(),
                dtype => anyhow::bail!("unexpected windowed CUDA test position dtype {dtype:?}"),
            };
            WINDOWED_CUDA_FORWARDS.with(|forwards| {
                forwards.borrow_mut().push(WindowedCudaForward {
                    past,
                    present: next,
                    owners: candidate.current.as_ref().map_or(0, |owners| owners.len()),
                    position_shape: tensor.shape.clone(),
                    positions,
                })
            });
        }
        self.reclaim_cpu_step_inputs(tensors);
        let (shape, bytes) = result?;
        let tensor =
            self.session
                .host_tensor_allocator()?
                .from_raw(DataType::Float32, shape, &bytes)?;
        let logits = LogitsBatch::from_host_rows(tensor::extract_logits(&tensor)?);
        ensure!(
            last_logits || logits.len() == rows,
            "eager Device verification requires {rows} per-token logits rows, got {}; export complete target logits",
            logits.len()
        );
        tracing::debug!(
            past,
            rows,
            present = next,
            "eager Device text decoder forward"
        );
        self.current_len = next;
        Ok(logits)
    }
}

type Owners = Rc<Vec<PluginDeviceTensor>>;

/// Owned by the local runtime, never by the Send compiled decoder cache.
#[derive(Default)]
pub(crate) struct ResidentState(Rc<RefCell<Option<Owners>>>);

/// Dropping a candidate abandons all turn-private versions.
pub(crate) struct ResidentCandidate {
    committed: Rc<RefCell<Option<Owners>>>,
    current: Option<Owners>,
}

pub(crate) struct ResidentVerifyBase {
    committed: Rc<RefCell<Option<Owners>>>,
    owners: Option<Owners>,
    cursor: usize,
}

impl ResidentState {
    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn committed_owner_identity(&self) -> Option<usize> {
        self.0
            .borrow()
            .as_ref()
            .map(|owners| Rc::as_ptr(owners) as usize)
    }

    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn has_committed_owners(&self) -> bool {
        self.0.borrow().is_some()
    }

    pub(crate) fn begin(&self) -> ResidentCandidate {
        ResidentCandidate {
            committed: self.0.clone(),
            current: self.0.borrow().clone(),
        }
    }

    /// Close abandons the entire eager text cache. Unlike rewind or reset,
    /// it never asks a live recurrent owner to reconstruct an older state.
    pub(crate) fn close_eager_text(
        &mut self,
        decoder: &mut NativeDecodeSession,
    ) -> anyhow::Result<bool> {
        if !decoder
            .resident_plan
            .as_ref()
            .is_some_and(|plan| plan.eager.is_some())
        {
            return Ok(false);
        }
        let current = Rc::get_mut(&mut self.0)
            .context("cannot close the eager Device cache while a turn is borrowing it; settle that turn before retrying")?
            .get_mut();
        ensure!(
            current.is_some() == (decoder.current_len != 0),
            "cannot close the eager Device cache: resident owners and decoder cursor disagree at {}; reload the model",
            decoder.current_len
        );
        *current = None;
        decoder.current_len = 0;
        Ok(true)
    }
}

enum ResidentBinding<'a> {
    Host(&'a [u8]),
    Replacement { index: usize, seed: &'a [u8] },
}

impl ResidentCandidate {
    pub(crate) fn verification_base(&self, cursor: usize) -> ResidentVerifyBase {
        ResidentVerifyBase {
            committed: self.committed.clone(),
            owners: self.current.clone(),
            cursor,
        }
    }

    pub(crate) fn restore_verification_base(
        &mut self,
        cursor: &mut usize,
        base: &ResidentVerifyBase,
    ) -> anyhow::Result<()> {
        ensure!(
            Rc::ptr_eq(&self.committed, &base.committed) && base.cursor <= *cursor,
            "cannot restore a foreign resident verification base; abort the enclosing generation turn"
        );
        self.current = base.owners.clone();
        *cursor = base.cursor;
        Ok(())
    }

    pub(crate) fn commit(self) {
        *self.committed.borrow_mut() = self.current;
    }

    fn eager_step(
        &mut self,
        plan: &ResidentPlan,
        geometry: &EagerGeometry,
        tensors: &[(String, Tensor)],
        embeddings: Option<&(String, Tensor)>,
        mut extents: HashMap<SymbolId, usize>,
    ) -> anyhow::Result<(Vec<usize>, Vec<u8>)> {
        for (&symbol, &extent) in &geometry.fixed_extents {
            bind_port_extent(&mut extents, Dim::Symbolic(symbol), extent, "KV state", 0)?;
        }
        let host_inputs = plan
            .inputs
            .iter()
            .zip(&geometry.inputs)
            .map(|((name, state), port)| {
                if state.is_some() && self.current.is_some() {
                    return Ok(None);
                }
                let tensor = tensors
                    .iter()
                    .chain(embeddings)
                    .find(|(candidate, _)| candidate == name)
                    .map(|(_, tensor)| tensor)
                    .with_context(|| {
                        format!("eager Device input '{name}' has no generated value")
                    })?;
                ensure!(
                    tensor.dtype == port.dtype && tensor.shape.len() == port.shape.len(),
                    "eager Device input '{name}' requires {:?} rank {}, got {:?} {:?}",
                    port.dtype,
                    port.shape.len(),
                    tensor.dtype,
                    tensor.shape
                );
                for (axis, (&dim, &actual)) in port.shape.iter().zip(&tensor.shape).enumerate() {
                    bind_port_extent(&mut extents, dim, actual, name, axis)?;
                }
                Ok(Some(tensor))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let extents = Some(&extents);
        let funded_outputs = geometry.funded_kv.as_ref().map(|funding| {
            plan.invocation.allocate_funded_outputs(funding, &geometry.successors, extents)
                .context("stage host-funded CUDA KV successors; the committed owner remains unchanged")
        }).transpose()?;
        let uploaded = host_inputs
            .into_iter()
            .enumerate()
            .map(|(slot, tensor)| {
                tensor
                    .map(|t| {
                        Ok(plan
                            .invocation
                            .upload_input(slot, t.try_as_host_bytes()?, extents)?)
                    })
                    .transpose()
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let inputs = plan
            .inputs
            .iter()
            .enumerate()
            .map(|(slot, (name, state))| {
                uploaded[slot]
                    .as_ref()
                    .or_else(|| state.and_then(|index| self.current.as_ref()?.get(index)))
                    .with_context(|| format!("eager Device input '{name}' has no retained state"))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let mut outputs = match funded_outputs {
            Some(outputs) => outputs,
            None => (0..geometry.output_count)
                .map(|slot| plan.invocation.allocate_output_buffer(slot, extents))
                .collect::<nxrt_ep_api::Result<Vec<_>>>()?,
        };
        plan.invocation
            .run_into(
                &inputs,
                &mut outputs.iter_mut().collect::<Vec<_>>(),
                extents,
            )
            .context("execute eager caller-owned Device decoder")?;
        let bytes = plan.invocation.read_output_buffer(
            plan.logits_slot,
            &outputs[plan.logits_slot],
            extents,
        )?;
        let shape = geometry
            .logits
            .shape
            .iter()
            .map(|dim| {
                match dim {
                    Dim::Static(size) => Some(*size),
                    Dim::Symbolic(symbol) => extents.and_then(|map| map.get(symbol)).copied(),
                }
                .with_context(|| {
                    format!(
                        "eager Device logits '{}' have an unresolved dimension {dim:?}",
                        geometry.logits.name
                    )
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let mut owners: Vec<_> = outputs
            .into_iter()
            .map(|output| output.into_completed())
            .collect();
        let retained = geometry
            .successors
            .iter()
            .map(|&slot| {
                owners[slot]
                    .take()
                    .with_context(|| format!("eager Device KV successor {slot} was not completed"))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        self.current = Some(Rc::new(retained));
        Ok((shape, bytes))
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
        self.current = Some(Rc::new(successors));
        Ok(logits)
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
pub(crate) fn fixture_decoder(
    governor: &crate::EngineResourceGovernor,
    growing: bool,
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
            Some(
                if growing {
                    "decoder-growing"
                } else {
                    "resident-mixed"
                }
                .into(),
            ),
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
pub(crate) fn configured_cuda_fixture_decoder(
    governor: &crate::EngineResourceGovernor,
) -> anyhow::Result<(tempfile::TempDir, NativeDecodeSession)> {
    use nxrt_session::plugin_interop::{CudaPluginFactoryHandle, PluginDeviceGeometry};

    let (directory, library) = tests::fixture_library_with_flags(&["-DFIXTURE_CONFIGURED_CUDA"])?;
    // SAFETY: the first-party fixture emulates completed Device storage and
    // refuses a second factory for its image.
    let factory = unsafe { CudaPluginFactoryHandle::open_path(&library, 7, None, None) }?;
    let spec =
        crate::StrictDevicePluginSpec::from_cuda_factory(factory, PluginDeviceGeometry::Static)?;
    std::fs::rename(&library, directory.path().join("pinned-fixture.so"))?;
    crate::engine::validate_native_decode_device(crate::NativeDecodeDevice::TrustedDevicePlugin(
        spec.clone(),
    ))?;
    let decoder = load_resident_fixture(governor, directory.path(), false, spec)?;
    Ok((directory, decoder))
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
pub(crate) fn load_resident_fixture(
    governor: &crate::EngineResourceGovernor,
    directory: &std::path::Path,
    growing: bool,
    trusted: crate::StrictDevicePluginSpec,
) -> anyhow::Result<NativeDecodeSession> {
    load_resident_fixture_with_rows(governor, directory, growing, false, trusted)
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
pub(crate) fn load_resident_fixture_with_rows(
    governor: &crate::EngineResourceGovernor,
    directory: &std::path::Path,
    growing: bool,
    multi_row: bool,
    trusted: crate::StrictDevicePluginSpec,
) -> anyhow::Result<NativeDecodeSession> {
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
    let text = if growing {
        text.replace(
            "output: \"next\" op_type: \"Add\"",
            "output: \"next\" op_type: \"Concat\" attribute { name: \"axis\" type: INT i: 1 }",
        )
        .replace("name: \"state\" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 1 }", "name: \"state\" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_param: \"past\" }")
        .replace("name: \"next\" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 1 }", "name: \"next\" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_param: \"present\" }")
    } else {
        text.to_owned()
    };
    let text = if multi_row {
        assert!(growing);
        r#"
            ir_version: 10
            opset_import { domain: "" version: 11 }
            graph {
                name: "eager-resident-decoder"
                initializer { name: "threshold" data_type: 1 dims: 1 dims: 1 float_data: 17.5 }
                node { input: "ids" output: "rows" op_type: "Cast" attribute { name: "to" type: INT i: 1 } }
                node { input: "state" input: "rows" output: "next" op_type: "Concat" attribute { name: "axis" type: INT i: 1 } }
                node { input: "next" output: "sum" op_type: "ReduceSum" attribute { name: "axes" type: INTS ints: 1 } }
                node { input: "sum" input: "threshold" output: "signed" op_type: "Sub" }
                node { input: "signed" output: "negative" op_type: "Neg" }
                node { input: "signed" input: "negative" output: "logits" op_type: "Concat" attribute { name: "axis" type: INT i: 1 } }
                input { name: "ids" type { tensor_type { elem_type: 7 shape { dim { dim_value: 1 } dim { dim_param: "query" } } } } }
                input { name: "state" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_param: "past" } } } } }
                output { name: "logits" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 2 } } } } }
                output { name: "next" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_param: "present" } } } } }
            }
        "#.to_owned()
    } else {
        text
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
        batch_layout: BatchLayout::Shared,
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
            kind: if growing {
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
                maximum_extent: growing.then_some(if multi_row { 16 } else { 5 }),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub(super) fn fixture_library() -> anyhow::Result<(tempfile::TempDir, std::path::PathBuf)> {
        fixture_library_with_flags(&[])
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub(super) fn fixture_library_with_flags(
        flags: &[&str],
    ) -> anyhow::Result<(tempfile::TempDir, std::path::PathBuf)> {
        let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let directory = tempfile::tempdir()?;
        let library = directory.path().join("fixture.so");
        ensure!(
            std::process::Command::new("cc")
                .args(flags)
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
            serves_stateless: false,
            eager: None,
        };
        drop(session);
        let seed = 7_f32.to_ne_bytes();
        let bindings = [ResidentBinding::Replacement {
            index: 0,
            seed: &seed,
        }];
        let state = ResidentState::default();
        let mut first = state.begin();
        assert_eq!(first.step(&plan, &bindings, None)?, seed);
        first.commit();
        {
            let mut abort = state.begin();
            let base = abort.verification_base(1);
            let foreign_state = ResidentState::default();
            let foreign_base = foreign_state.begin().verification_base(0);
            assert_eq!(abort.step(&plan, &bindings, None)?, 8_f32.to_ne_bytes());
            assert_eq!(abort.step(&plan, &bindings, None)?, 9_f32.to_ne_bytes());
            let mut cursor = 3;
            assert!(
                abort
                    .restore_verification_base(&mut cursor, &foreign_base)
                    .is_err()
            );
            assert_eq!(cursor, 3);
            abort.restore_verification_base(&mut cursor, &base)?;
            assert_eq!(cursor, 1);
            assert_eq!(
                abort.step(&plan, &bindings, None)?,
                8_f32.to_ne_bytes(),
                "replay reads the owner from before verification, not the rejected successor"
            );
        }
        let mut retry = state.begin();
        assert_eq!(retry.step(&plan, &bindings, None)?, 8_f32.to_ne_bytes());
        retry.commit();
        assert_eq!(
            state.begin().step(&plan, &bindings, None)?,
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

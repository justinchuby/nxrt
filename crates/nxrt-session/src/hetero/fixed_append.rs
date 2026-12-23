//! Exclusive, synchronous publication of a compiled Device append region.
use super::*;
use crate::session_plan::SessionPlan;
use nxrt_ep_api::{
    abi::{
        PluginOutputDisposition, PluginPartitionArtifact, PreparedDeviceReplay,
        PreparedDeviceReplayTurn,
    },
    device_recording::FixedReplayStorage,
};
use nxrt_ir::{Dim, SymbolId};

/// A thread-local lane retaining two private, fixed-capacity state ports.
/// The lane starts with an empty prefix. Dropping it retires the replay.
pub struct FixedAppendLane<'a> {
    target: Target<'a>,
    route: Route,
    replay: PreparedDeviceReplay,
}

enum Target<'a> {
    Single(&'a Graph, TensorInputPlan<&'a Graph>),
    Mixed(&'a mut HeterogeneousExecutor, HostBindings),
}

struct Route {
    inputs: Vec<ValueId>,
    past: [ValueId; 2],
    output: ValueId,
    slot: usize,
}

fn unsupported() -> SessionError {
    SessionError::UnsupportedModel { reason: "fixed append requires one strict Device region with external inputs and two private, terminal state pairs. Supply the compiled key/value names in order or use ordinary execution".into() }
}

impl<'a> SessionExecutionLane<'a> {
    /// Bind [(past_key, present_key), (past_value, present_value)] on the
    /// actual compiled region. Never substitute a different provider on refusal.
    /// For a symbolic query axis, reserve up to maximum_rows per call.
    /// A static writer requires its exact row count.
    pub fn bind_fixed_append(
        self,
        pairs: [(&str, &str); 2],
        maximum_rows: usize,
    ) -> Result<FixedAppendLane<'a>> {
        let graph = self.plan.graph();
        let (inputs, outputs, writer) = match &*self.plan {
            SessionPlan::Selected(exec) => {
                let provider = exec
                    .provider()
                    .as_any()
                    .and_then(|p| p.downcast_ref::<crate::PluginExecutionProvider>())
                    .ok_or_else(unsupported)?;
                let artifact = provider.resident_partition_artifact(graph)?;
                let compiled = artifact.shape_graph();
                let aligned = |ports: &[ValueId], ids: &[ValueId]| {
                    ports.len() == ids.len()
                        && ports.iter().zip(ids).all(|(&port, &id)| {
                            let a = compiled.value(port);
                            let b = graph.value(id);
                            a.name == b.name && a.dtype() == b.dtype() && a.shape() == b.shape()
                        })
                };
                if !aligned(compiled.inputs(), graph.inputs())
                    || !aligned(compiled.outputs(), graph.outputs())
                {
                    return Err(unsupported());
                }
                (
                    graph.inputs().to_vec(),
                    graph.outputs(),
                    Writer::Single(artifact),
                )
            }
            SessionPlan::Mixed { execution, .. } => {
                let index = execution.first_device.ok_or_else(unsupported)?;
                let part = &execution.partitions[index];
                let PartitionRunner::Device(call) = &part.runner else {
                    return Err(unsupported());
                };
                if execution
                    .partitions
                    .iter()
                    .skip(index + 1)
                    .any(|p| matches!(p.runner, PartitionRunner::Device(_)))
                    || part
                        .input_feeds
                        .iter()
                        .any(|f| !matches!(f.source, InputSource::External))
                {
                    return Err(unsupported());
                }
                for (input, output) in pairs {
                    if execution.boundary_ports().route(Some(input), output)?.0 != index {
                        return Err(unsupported());
                    }
                }
                (
                    part.input_feeds.iter().map(|f| f.value).collect(),
                    part.output_values.as_slice(),
                    Writer::Mixed(call),
                )
            }
        };

        if inputs.len() != 6
            || outputs.len() != 3
            || maximum_rows == 0
            || inputs.iter().any(|&id| graph.is_initializer(id))
        {
            return Err(unsupported());
        }
        let slot = |values: &[ValueId], name: &str| {
            values
                .iter()
                .position(|&v| graph.value(v).name.as_deref() == Some(name))
                .ok_or_else(unsupported)
        };
        let [key, value] =
            pairs.map(|(i, o)| -> Result<_> { Ok((slot(&inputs, i)?, slot(outputs, o)?)) });
        let pairs = [key?, value?];
        let past = pairs.map(|(i, _)| inputs[i]);
        let present = pairs.map(|(_, o)| outputs[o]);
        if past[0] == past[1]
            || present[0] == present[1]
            || past.iter().any(|id| graph.outputs().contains(id))
            || past
                .iter()
                .chain(&present)
                .any(|&id| !nxrt_ir::is_fully_static(graph.value(id).shape()))
        {
            return Err(unsupported());
        }
        let slot = outputs
            .iter()
            .position(|id| !present.contains(id))
            .ok_or_else(unsupported)?;
        let route = Route {
            inputs,
            past,
            output: outputs[slot],
            slot,
        };
        let capacity = match graph.value(route.output).shape() {
            [_, _, Dim::Symbolic(rows), _] => HashMap::from([(*rows, maximum_rows)]),
            [_, _, Dim::Static(rows), _] if *rows == maximum_rows => HashMap::new(),
            _ => return Err(unsupported()),
        };
        let mut policy = [PluginOutputDisposition::Resident; 3];
        policy[slot] = PluginOutputDisposition::Host;
        let invocation = match writer {
            Writer::Single(artifact) => artifact.kernel().prepare_device_invocation(&policy)?,
            Writer::Mixed(call) => call.invocation.with_output_dispositions(&policy)?,
        };
        let replay =
            invocation.prepare_fixed_pair_replay(&capacity, &pairs, FixedReplayStorage::Append)?;
        let target = match self.plan {
            SessionPlan::Selected(exec) => {
                Target::Single(exec.graph(), TensorInputPlan::from_graph(exec.graph()))
            }
            SessionPlan::Mixed { execution, .. } => {
                let mut bindings = HostBindings::default();
                bindings.bound.extend(present);
                Target::Mixed(execution, bindings)
            }
        };
        Ok(FixedAppendLane {
            target,
            route,
            replay,
        })
    }
}

enum Writer<'a> {
    Single(&'a PluginPartitionArtifact),
    Mixed(&'a DeviceCall),
}

pub(super) struct Submission<'a, 'p> {
    route: &'a Route,
    extents: &'a HashMap<SymbolId, usize>,
    turn: &'a mut PreparedDeviceReplayTurn<'p>,
}

impl Submission<'_, '_> {
    pub(super) fn run(
        &mut self,
        ports: &TensorInputPlan<impl std::ops::Deref<Target = Graph>>,
        inputs: RegionInputs<'_>,
    ) -> Result<(ValueId, Vec<u8>)> {
        let mut payloads = [None; 6];
        for (&value, payload) in self.route.inputs.iter().zip(&mut payloads) {
            if !self.route.past.contains(&value) {
                *payload = Some(
                    ports
                        .feed(value, inputs)
                        .ok_or_else(unsupported)?
                        .host_bytes()?,
                );
            }
        }
        let mut outputs = self.turn.run(&payloads, self.extents)?;
        Ok((
            self.route.output,
            outputs[self.route.slot].take().ok_or_else(unsupported)?,
        ))
    }
}

impl FixedAppendLane<'_> {
    /// Discard an unaccepted suffix. Use zero to start a fresh request.
    pub fn truncate(&mut self, rows: usize) -> Result<()> {
        Ok(self.replay.truncate_fixed_prefix(rows)?)
    }

    /// Supply only ordinary graph inputs. Private outputs are None in graph
    /// order. The new prefix becomes visible only after every region and
    /// output conversion succeeds. Retry errors at the last committed position.
    pub fn run(&mut self, inputs: RegionInputs<'_>) -> Result<crate::DeviceBindingOutputs> {
        if matches!(inputs, RegionInputs::ScopedHost(_)) {
            return Err(crate::executor::scoped_host_graph_error().into());
        }
        let route = &self.route;
        let private = |id| route.past.contains(&id);
        let extents = match &mut self.target {
            Target::Single(_, ports) => ports.bind_extents(inputs, private)?,
            Target::Mixed(exec, _) => exec.inputs.bind_extents(inputs, private)?,
        };
        let mut turn = self.replay.begin_turn()?;
        let mut binding = Submission {
            route,
            extents: &extents,
            turn: &mut turn,
        };
        let outputs = match &mut self.target {
            Target::Single(graph, ports) => {
                let (id, bytes) = binding.run(ports, inputs)?;
                let metadata = graph.value(id);
                let mut outputs = crate::DeviceBindingOutputs::from_iter([None, None, None]);
                outputs[route.slot] = Some(Tensor::from_raw(
                    metadata.dtype(),
                    metadata
                        .shape()
                        .iter()
                        .map(|dim| match dim {
                            Dim::Static(n) => Ok(*n),
                            Dim::Symbolic(s) => extents.get(s).copied().ok_or_else(unsupported),
                        })
                        .collect::<Result<Vec<_>>>()?,
                    &bytes,
                )?);
                outputs
            }
            Target::Mixed(exec, plan) => {
                let mut outputs = crate::DeviceBindingOutputs::with_capacity(exec.outputs.len());
                exec.execute_bound_plan(
                    inputs,
                    &mut DeviceLane::default(),
                    Publication::Bound(plan, &mut outputs),
                    Some(binding),
                )?;
                outputs
            }
        };
        turn.commit()?;
        Ok(outputs)
    }
}

#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod tests {
    use super::*;
    use crate::{
        InferenceSession, PluginExecutionProvider,
        plugin_interop::{PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec},
    };
    use nxrt_ep_cpu::CpuExecutionProvider;
    use nxrt_ir::static_shape;

    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
    const PAIRS: [(&str, &str); 2] = [("pk", "k"), ("pv", "v")];

    fn build(path: &Path, mixed: bool, ledger: Arc<LeaseLedger>) -> InferenceSession {
        // SAFETY: the local fixture authorizes only the six inputs below,
        // preserves the committed prefix and finishes Y in stream Flush.
        let spec = unsafe {
            StrictDevicePluginSpec::new(
                path.to_owned(),
                Some("fixed-append".into()),
                "fixture",
                DeviceType::Custom(42),
                Default::default(),
                PluginDeviceFactory::Governed(
                    nxrt_ep_api::abi::GovernedDeviceMemory::new(
                        7,
                        Arc::new(LedgerGovernor::new(ledger)),
                    )
                    .unwrap(),
                ),
                if mixed {
                    PluginDeviceGeometry::Static
                } else {
                    PluginDeviceGeometry::Symbolic
                },
            )
        }
        .unwrap();
        let provider = Arc::new(
            PluginExecutionProvider::new(spec, Arc::new(CpuExecutionProvider::new().unwrap()))
                .unwrap(),
        );
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        g.set_opset_import("fixture", 1);
        let [pk, pv, k, v] = ["pk", "pv", "k", "v"]
            .map(|name| g.create_named_value(name, DataType::Float16, static_shape([1, 1, 4, 1])));
        let [dk, dv] = ["dk", "dv"]
            .map(|name| g.create_named_value(name, DataType::Float16, static_shape([1, 1, 1, 1])));
        let [q, y] = ["q", "y"]
            .map(|name| g.create_named_value(name, DataType::Float32, static_shape([1, 1, 1, 1])));
        let pos = g.create_named_value("pos", DataType::Int64, static_shape([1, 1]));
        if !mixed {
            let rows = Dim::Symbolic(g.intern_symbol("rows"));
            for id in [dk, dv, q, y, pos] {
                let mut shape = g.value(id).shape().to_vec();
                shape[if id == pos { 1 } else { 2 }] = rows;
                g.value_mut(id).set_shape(shape);
            }
        }
        let ids = vec![pk, pv, dk, dv, q, pos];
        let mut node = Node::new(
            NodeId(0),
            "TestAppend",
            ids.iter().copied().map(Some).collect(),
            vec![k, v, y],
        );
        node.set_domain("fixture");
        let writer = g.insert_node(node);
        g.set_inputs(ids);
        g.set_outputs(vec![k, v, y]);
        if !mixed {
            return InferenceSession::builder()
                .model_graph(g, Default::default())
                .device(crate::DevicePreference::Cpu)
                .execution_provider(provider)
                .option("optimization", "none")
                .build()
                .unwrap();
        }
        let idx = g.create_named_value("idx", DataType::Int64, static_shape([1]));
        let z = g.create_named_value("z", DataType::Float32, static_shape([1, 1, 1, 1]));
        g.add_input(idx);
        g.insert_node(Node::new(
            NodeId(1),
            "Gather",
            vec![Some(y), Some(idx)],
            vec![z],
        ));
        g.set_outputs(vec![z, k, v, y]);
        let limits = OnnxLoadLimits::default();
        let weights = Arc::new(WeightStore::new());
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        let host = Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    limits,
                ))),
        );
        let offers = SourceRegionClaim::query_with_retained_regions(
            host.as_ref(),
            &g,
            &resolver,
            None,
            &[&[writer]],
        )
        .unwrap();
        // SAFETY: the fixture compiles one writer and keeps its ComputeInfo live.
        unsafe {
            InferenceSession::from_selected_device_regions(
                &g,
                &weights,
                host,
                offers,
                provider,
                Some(&[&[writer]]),
                64 << 10,
                &limits,
            )
        }
        .unwrap()
    }

    #[test]
    fn fixed_append_publication() {
        let (_dir, path) = crate::plugin_provider::domain_tests::device_fixture("fixed-append");
        // SAFETY: this test built the library above. Its synchronous stats
        // callback fills exactly four size_t entries on this thread.
        let fixture = unsafe { libloading::Library::new(&path) }.unwrap();
        let stats =
            unsafe { fixture.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_append_stats\0") }
                .unwrap();
        let counts = || {
            let mut values = [0; 4];
            // SAFETY: stats cannot outlive the library or retain this array.
            unsafe { stats(values.as_mut_ptr()) };
            values
        };
        for mixed in [false, true] {
            let before = counts();
            let ledger = LeaseLedger::new_for_device(DeviceKey::device(7), 64 << 20, 0, 0);
            let mut session = build(&path, mixed, ledger.clone());
            let width = if mixed { 1 } else { 2 };
            let mut swapped = PAIRS;
            swapped.reverse();
            assert!(
                session
                    .execution_lane()
                    .bind_fixed_append(swapped, width)
                    .is_err()
            );
            let mut lane = session
                .execution_lane()
                .bind_fixed_append(PAIRS, width)
                .unwrap();
            let prepared = counts();
            assert_eq!(prepared[0] - before[0], 7);
            let bytes = ledger.used(Tier::Device);
            assert!(bytes > 0);
            let step = |lane: &mut FixedAppendLane<'_>, pos: i64, tag: u16, idx: i64| {
                let row = |tag: u16| {
                    Tensor::from_raw(DataType::Float16, vec![1, 1, 1, 1], &tag.to_ne_bytes())
                        .unwrap()
                };
                let k = row(tag);
                let v = row(10 * tag);
                let q = Tensor::from_f32(&[1, 1, 1, 1], &[0.]).unwrap();
                let pos = Tensor::from_i64(&[1, 1], &[pos]).unwrap();
                let idx = Tensor::from_i64(&[1], &[idx]).unwrap();
                let mut args = vec![("q", &q), ("pos", &pos), ("dv", &v), ("dk", &k)];
                if mixed {
                    args.push(("idx", &idx));
                }
                let out = lane.run(RegionInputs::Tensors(&args))?;
                let offset = usize::from(mixed);
                assert_eq!(out.len(), offset + 3);
                assert!(out[offset].is_none() && out[offset + 1].is_none());
                let y = out[offset + 2].as_ref().unwrap().to_vec_f32();
                if mixed {
                    assert_eq!(out[0].as_ref().unwrap().to_vec_f32(), y);
                }
                Ok::<_, SessionError>(y[0])
            };
            if !mixed {
                let prefill = |lane: &mut FixedAppendLane<'_>, rows: usize| {
                    let shape = [1, 1, rows, 1];
                    let data: Vec<_> = (1..=rows as u16).flat_map(u16::to_ne_bytes).collect();
                    let row = Tensor::from_raw(DataType::Float16, shape.to_vec(), &data).unwrap();
                    let query = Tensor::from_f32(&shape, &vec![0.; rows]).unwrap();
                    let pos = Tensor::from_i64(&[1, rows], &(0..rows as i64).collect::<Vec<_>>())
                        .unwrap();
                    lane.run(RegionInputs::Tensors(&[
                        ("dk", &row),
                        ("dv", &row),
                        ("q", &query),
                        ("pos", &pos),
                    ]))
                };
                assert!(prefill(&mut lane, 3).is_err());
                let outputs = prefill(&mut lane, 2).unwrap();
                let y = outputs[2].as_ref().unwrap();
                assert_eq!(y.shape(), [1, 1, 2, 1]);
                assert_eq!(y.to_vec_f32(), [3., 6.]);
                assert_eq!(step(&mut lane, 2, 3, 0).unwrap(), 40.);
                lane.truncate(0).unwrap();
            }
            assert_eq!(step(&mut lane, 0, 1, 0).unwrap(), 12.);
            if mixed {
                let error = step(&mut lane, 1, 9, 1).unwrap_err();
                assert!(error.to_string().contains("out of"), "{error}");
                assert!(lane.truncate(2).is_err());
            }
            assert!(step(&mut lane, 2, 3, 0).is_err());
            assert_eq!(step(&mut lane, 1, 2, 0).unwrap(), 34.);
            lane.truncate(1).unwrap();
            assert_eq!(step(&mut lane, 1, 3, 0).unwrap(), 45.);
            lane.truncate(0).unwrap();
            assert_eq!(step(&mut lane, 0, 4, 0).unwrap(), 45.);
            // Q, updates and positions cost 16 bytes per row. The sole
            // downloaded value is Y, even when both Host and caller use it.
            let rows = if mixed { 5 } else { 7 };
            let calls = if mixed { 5 } else { 6 };
            let after = counts();
            assert_eq!(
                after,
                [
                    prepared[0],
                    prepared[1] + rows * 16,
                    prepared[2] + rows * 4,
                    prepared[3] + calls
                ]
            );
            assert_eq!(ledger.used(Tier::Device), bytes);
            drop(lane);
            drop(session);
            assert_eq!(ledger.used(Tier::Device), 0);
        }
    }
}

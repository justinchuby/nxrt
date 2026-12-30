//! Exclusive, synchronous publication of compiled Device append regions.
use super::*;
use nxrt_ep_api::{
    abi::{
        PluginOutputDisposition, PreparedDeviceReplay, PreparedDeviceReplayTurn,
        SharedReplayPositions,
    },
    device_recording::FixedReplayStorage,
};
use nxrt_ir::{Dim, SymbolId};

/// A thread-local lane retaining a pair of private state ports per writer.
/// The lane starts with an empty prefix. Dropping it retires the replay.
pub struct FixedAppendLane<'a> {
    execution: &'a mut RegionRouting,
    native: &'a mut NativeRegions,
    bindings: HostBindings<'static>,
    routes: Vec<Route>,
    replays: Vec<PreparedDeviceReplay>,
    // Always empty between calls. No writer or position proof survives.
    scratch: Vec<PreparedDeviceReplayTurn<'static>>,
}

struct Route {
    region: usize,
    positions_from: Option<usize>,
    past: [ValueId; 2],
}

fn rejected(reason: impl std::fmt::Display) -> SessionError {
    SessionError::UnsupportedModel {
        reason: format!(
            "fixed append rejected: {reason}. Bind one private K/V pair group per Device writer or use ordinary execution"
        ),
    }
}

impl<'a> SessionExecutionLane<'a> {
    /// Bind one [(past_key, present_key), (past_value, present_value)] per
    /// Device writer in any region order. All writers advance together.
    /// A symbolic query axis may use up to maximum_rows per call.
    /// A static writer requires its exact row count.
    pub fn bind_fixed_append(
        mut self,
        writers: &[[(&str, &str); 2]],
        maximum_rows: usize,
    ) -> Result<FixedAppendLane<'a>> {
        self.plan.prepare_stateless_context()?;
        // The previous submission has settled. Retire recordings and release
        // the consumed lane's bindings before charging private append ports.
        self.device.retire_captures(None)?;
        drop(self.device);
        let Some((execution, native)) = self.plan.routed_mut() else {
            return Err(rejected("this session has no Device region plan"));
        };
        if writers.is_empty() || maximum_rows == 0 {
            return Err(rejected(
                "supply at least one writer and a positive maximum_rows",
            ));
        }
        let mut requested = HashMap::new();
        let ports = execution.boundary_ports();
        for pairs in writers {
            let [key, value] = pairs.map(|(i, o)| ports.paired_values(i, o));
            let ((region, pk, k), (other, pv, v)) = (key?, value?);
            if region != other || pk == pv || k == v {
                return Err(rejected(format!(
                    "expected two distinct state pairs on one writer, got {pairs:?} on regions {region} and {other}"
                )));
            }
            if requested.insert(region, ([pk, pv], [k, v])).is_some() {
                return Err(rejected(format!("duplicate writer for region {region}")));
            }
        }
        let graph = execution.graph();
        let mut bindings = HostBindings::default();
        let mut routes = Vec::with_capacity(requested.len());
        let mut replays: Vec<PreparedDeviceReplay> = Vec::with_capacity(requested.len());
        // Remember only the original upload on the selected destination.
        // The ABI checks both actual position ports before sharing a buffer.
        let mut uploads = HashMap::new();
        for (region, part) in execution.program.steps.iter().enumerate() {
            let RegionTarget::Device(call) = &part.runner else {
                continue;
            };
            let (past, present) = requested.remove(&region).ok_or_else(|| {
                rejected(format!("missing state pairs for Device region {region}"))
            })?;
            let mut shared = None;
            for (slot, feed) in part.input_feeds.iter().enumerate() {
                let key = (feed.value, feed.owner);
                if feed.can_refill_from_host() && !graph.is_initializer(feed.value) {
                    continue;
                }
                if matches!(feed.source, InputSource::Resident(_))
                    && shared.is_none()
                    && let Some(&(source, source_input)) = uploads.get(&key)
                {
                    shared = Some((
                        source,
                        SharedReplayPositions {
                            source: &replays[source],
                            source_input,
                            destination_input: slot,
                        },
                    ));
                } else {
                    return Err(rejected(format!(
                        "region {region} input '{}' requires a fresh Host feed or one earlier position upload",
                        graph
                            .value(feed.value)
                            .name
                            .as_deref()
                            .unwrap_or(&feed.name)
                    )));
                }
            }
            if past
                .iter()
                .chain(&present)
                .any(|&id| !nxrt_ir::is_fully_static(graph.value(id).shape()))
            {
                return Err(rejected(format!(
                    "region {region} requires static state shapes"
                )));
            }
            let inputs = &part.input_feeds;
            let outputs = execution.program.plan.partitions[region].outputs.as_slice();
            let writer = call.invocation.kernel();

            if inputs.len() != 6 || outputs.len() != 3 {
                return Err(rejected(format!(
                    "region {region} needs six inputs and three outputs, got {} and {}",
                    inputs.len(),
                    outputs.len()
                )));
            }
            let [key, value] = [0, 1].map(|i| -> Result<_> {
                let missing =
                    |id| rejected(format!("region {region} lacks compiled state port {id:?}"));
                let input = inputs
                    .iter()
                    .position(|feed| feed.value == past[i])
                    .ok_or_else(|| missing(past[i]))?;
                let output = outputs
                    .iter()
                    .position(|&id| id == present[i])
                    .ok_or_else(|| missing(present[i]))?;
                Ok((input, output))
            });
            let pairs = [key?, value?];
            let slot = outputs
                .iter()
                .position(|id| !present.contains(id))
                .ok_or_else(|| rejected(format!("region {region} has no public result")))?;
            let route = Route {
                region,
                positions_from: shared.as_ref().map(|(index, _)| *index),
                past,
            };
            let capacity = match graph.value(outputs[slot]).shape() {
                [_, _, Dim::Symbolic(rows), _] => HashMap::from([(*rows, maximum_rows)]),
                [_, _, Dim::Static(rows), _] if *rows == maximum_rows => HashMap::new(),
                shape => {
                    return Err(rejected(format!(
                        "region {region} result {shape:?} needs a symbolic query axis or width {maximum_rows}"
                    )));
                }
            };
            let mut policy = [PluginOutputDisposition::Resident; 3];
            policy[slot] = PluginOutputDisposition::Host;
            let invocation = writer.prepare_device_invocation(&policy)?;
            let replay = invocation.prepare_fixed_pair_replay(
                &capacity,
                &pairs,
                FixedReplayStorage::Append,
                shared.map(|(_, link)| link),
            )?;
            if !requested.is_empty()
                && let Some(slot) = replay.uploaded_position_input()
            {
                let feed = &part.input_feeds[slot];
                uploads.insert((feed.value, feed.owner), (replays.len(), slot));
            }
            // BoundaryPorts::pair excludes passthroughs and shared readers.
            // One set covers both omitted feeds and private results.
            bindings.bound.extend(past);
            bindings.bound.extend(present);
            routes.push(route);
            replays.push(replay);
        }
        if let Some(region) = requested.keys().min() {
            return Err(rejected(format!("region {region} is not a Device writer")));
        }
        Ok(FixedAppendLane {
            native,
            execution,
            bindings,
            routes,
            scratch: if replays.len() > 1 {
                Vec::with_capacity(replays.len())
            } else {
                Vec::new()
            },
            replays,
        })
    }
}

pub(super) struct Submission<'a, 'p> {
    routes: &'a [Route],
    turns: &'a mut [PreparedDeviceReplayTurn<'p>],
    next: usize,
}

impl Submission<'_, '_> {
    pub(super) fn run<'a>(
        &mut self,
        region: usize,
        feeds: &[RegionInput],
        extents: &HashMap<SymbolId, usize>,
        owner: &Arc<dyn ExecutionProvider>,
        mut read: impl FnMut(&RegionInput) -> Result<&'a [u8]>,
    ) -> Result<(usize, nxrt_ep_api::abi::PluginHostReadback)> {
        let route = self
            .routes
            .get(self.next)
            .filter(|route| route.region == region)
            .ok_or_else(|| {
                SessionError::Internal(format!(
                    "missing prepared append turn for region {region}. Rebind the session lane"
                ))
            })?;
        let (completed, remaining) = self.turns.split_at_mut(self.next);
        let source = route.positions_from.map(|writer| &completed[writer]);
        self.next += 1;
        let mut payloads = [None; 6];
        for (feed, payload) in feeds.iter().zip(&mut payloads) {
            if !route.past.contains(&feed.value) && !matches!(feed.source, InputSource::Resident(_))
            {
                *payload = Some(read(feed)?);
            }
        }
        Ok(remaining[0].run_single_in(&payloads, extents, owner, source)?)
    }
}

impl FixedAppendLane<'_> {
    /// Discard an unaccepted suffix. Use zero to start a fresh request.
    pub fn truncate(&mut self, rows: usize) -> Result<()> {
        Ok(PreparedDeviceReplay::truncate_fixed_prefixes(
            &mut self.replays,
            rows,
        )?)
    }

    /// Supply only ordinary graph inputs. Scoped feeds to Device writers
    /// are copied into their owned upload slots. Private outputs are None in graph
    /// order. The new prefix becomes visible only after every region and
    /// output conversion succeeds. Retry errors at the last committed position.
    pub fn run(&mut self, inputs: RegionInputs<'_>) -> Result<crate::DeviceBindingOutputs> {
        let mut dispatch = |turns: &mut [PreparedDeviceReplayTurn<'_>]| {
            let binding = Submission {
                routes: &self.routes,
                turns,
                next: 0,
            };
            self.execution.dispatch_bindings(
                self.native,
                inputs,
                &mut self.bindings,
                DeviceSubmission::Append(binding),
            )
        };
        if let [writer] = self.replays.as_mut_slice() {
            let mut turn = writer.begin_turn()?;
            let outputs = dispatch(std::slice::from_mut(&mut turn))?;
            turn.commit()?;
            return Ok(outputs);
        }

        let mut turns = std::mem::take(&mut self.scratch);
        let writers = self.replays.iter_mut();
        let result = (|| {
            for writer in writers {
                turns.push(writer.begin_turn()?);
            }
            let outputs = dispatch(&mut turns)?;
            PreparedDeviceReplayTurn::commit_fixed_appends(&mut turns)?;
            Ok(outputs)
        })();
        // Also drop a partial group if preparation or dispatch failed.
        turns.clear();
        self.scratch = turns.into_iter().map(|_| unreachable!()).collect();
        result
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
    const SECOND: [(&str, &str); 2] = [("pk2", "k2"), ("pv2", "v2")];
    const PAIRS: [(&str, &str); 2] = [("pk", "k"), ("pv", "v")];

    #[derive(Clone, Copy)]
    enum Cover {
        Whole,
        HostTail,
        HostBothSides,
        TwoWriters,
        SharedInput,
    }

    fn build(path: &Path, cover: Cover, ledger: Arc<LeaseLedger>) -> InferenceSession {
        let mixed = !matches!(cover, Cover::Whole);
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
        g.set_inputs(vec![pk, pv, dk, dv, q, pos]);
        let query = if matches!(cover, Cover::HostBothSides) {
            let projected =
                g.create_named_value("projected", DataType::Float32, static_shape([1, 1, 1, 1]));
            g.insert_node(Node::new(NodeId(0), "Neg", vec![Some(q)], vec![projected]));
            projected
        } else {
            q
        };
        let ids = [pk, pv, dk, dv, query, pos];
        let mut node = Node::new(
            NodeId(0),
            "TestAppend",
            ids.iter().copied().map(Some).collect(),
            vec![k, v, y],
        );
        node.set_domain("fixture");
        let writer = g.insert_node(node);
        g.set_outputs(vec![k, v, y]);
        if !mixed {
            return InferenceSession::builder()
                .model_graph(g, Default::default())
                .device(crate::DevicePreference::Cpu)
                .execution_provider(provider)
                .build()
                .unwrap();
        }
        let mut writers = vec![[writer]];
        let (y, private) = if matches!(cover, Cover::TwoWriters | Cover::SharedInput) {
            let [pk2, pv2, k2, v2] = ["pk2", "pv2", "k2", "v2"].map(|name| {
                g.create_named_value(name, DataType::Float16, static_shape([1, 1, 4, 1]))
            });
            let [dk2, dv2] = ["dk2", "dv2"].map(|name| {
                g.create_named_value(name, DataType::Float16, static_shape([1, 1, 1, 1]))
            });
            let [q2, y2] = ["q2", "y2"].map(|name| {
                g.create_named_value(name, DataType::Float32, static_shape([1, 1, 1, 1]))
            });
            for id in [pk2, pv2, dk2, dv2] {
                g.add_input(id);
            }
            let pos2 = if matches!(cover, Cover::SharedInput) {
                pos
            } else {
                let id = g.create_named_value("pos2", DataType::Int64, static_shape([1, 1]));
                g.add_input(id);
                id
            };
            g.insert_node(Node::new(NodeId(1), "Neg", vec![Some(y)], vec![q2]));
            let mut next = Node::new(
                NodeId(2),
                "TestAppend",
                [pk2, pv2, dk2, dv2, q2, pos2]
                    .into_iter()
                    .map(Some)
                    .collect(),
                vec![k2, v2, y2],
            );
            next.set_domain("fixture");
            writers.push([g.insert_node(next)]);
            (y2, vec![k2, v, k, v2])
        } else {
            (y, vec![k, v])
        };
        let regions: Vec<_> = writers.iter().map(|r| r.as_slice()).collect();
        let idx = g.create_named_value("idx", DataType::Int64, static_shape([1]));
        let z = g.create_named_value("z", DataType::Float32, static_shape([1, 1, 1, 1]));
        g.add_input(idx);
        g.insert_node(Node::new(
            NodeId(1),
            "Gather",
            vec![Some(y), Some(idx)],
            vec![z],
        ));
        g.set_outputs([vec![z], private, vec![y]].concat());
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
            &regions,
        )
        .unwrap();
        // SAFETY: the fixture compiles each writer and keeps its ComputeInfo live.
        unsafe {
            InferenceSession::from_selected_device_regions(
                &g,
                &weights,
                host,
                offers,
                provider,
                Some(&regions),
                64 << 10,
                &limits,
            )
        }
        .unwrap()
    }

    fn append_counts(path: &Path) -> impl Fn() -> [usize; 4] {
        // SAFETY: this test built the library above. Its synchronous stats
        // callback fills exactly four size_t entries on this thread.
        let fixture = unsafe { libloading::Library::new(path) }.unwrap();
        move || {
            let stats = unsafe {
                fixture.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_append_stats\0")
            }
            .unwrap();

            let mut values = [0; 4];
            // SAFETY: stats cannot outlive the library or retain this array.
            unsafe { stats(values.as_mut_ptr()) };
            values
        }
    }

    #[test]
    fn fixed_append_commits_across_host_bridge() {
        let (_dir, path) = crate::plugin_provider::domain_tests::device_fixture("append-bridge");
        let ledger = LeaseLedger::new_for_device(DeviceKey::device(7), 64 << 20, 0, 0);
        let counts = append_counts(&path);
        // SAFETY: this locally compiled fixture returns the most recent
        // Compute input addresses as integers without dereferencing them.
        let fixture = unsafe { libloading::Library::new(&path) }.unwrap();
        let positions = || unsafe {
            let read = fixture
                .get::<unsafe extern "C" fn(usize) -> usize>(b"fixture_append_positions\0")
                .unwrap();
            [read(1), read(0)]
        };
        for cover in [Cover::TwoWriters, Cover::SharedInput] {
            let shared = matches!(cover, Cover::SharedInput);
            let mut session = build(&path, cover, ledger.clone());
            assert_eq!(session.heterogeneous_plan().unwrap().partitions.len(), 4);
            for invalid in [
                &[][..],
                &[PAIRS],
                &[PAIRS, PAIRS],
                &[[PAIRS[0], SECOND[1]], [SECOND[0], PAIRS[1]]],
            ] {
                assert!(
                    session
                        .execution_lane()
                        .bind_fixed_append(invalid, 1)
                        .is_err()
                );
            }
            let before = counts();
            let mut lane = session
                .execution_lane()
                .bind_fixed_append(&[SECOND, PAIRS], 1)
                .unwrap();
            let prepared = counts();
            assert_eq!(prepared[0] - before[0], if shared { 13 } else { 14 });
            let charged = ledger.used(Tier::Device);
            assert!(charged > 0);
            let step = |lane: &mut FixedAppendLane<'_>,
                        pos: i64,
                        pos2: i64,
                        a: u16,
                        b: u16,
                        index: i64| {
                let update = |tag: u16| {
                    Tensor::from_raw(DataType::Float16, vec![1, 1, 1, 1], &tag.to_ne_bytes())
                        .unwrap()
                };
                let a = update(a);
                let b = update(b);
                let q = Tensor::from_f32(&[1, 1, 1, 1], &[0.]).unwrap();
                let pos = Tensor::from_i64(&[1, 1], &[pos]).unwrap();
                let pos2 = Tensor::from_i64(&[1, 1], &[pos2]).unwrap();
                let idx = Tensor::from_i64(&[1], &[index]).unwrap();
                let mut args = vec![
                    ("q", &q),
                    ("pos", &pos),
                    ("idx", &idx),
                    ("dk", &a),
                    ("dv", &a),
                    ("dk2", &b),
                    ("dv2", &b),
                ];
                if !shared {
                    args.push(("pos2", &pos2));
                }
                let out = if shared {
                    let views = args
                        .iter()
                        .map(|&(name, tensor)| (name, tensor.borrow_host().unwrap()))
                        .collect::<Vec<_>>();
                    lane.run(RegionInputs::ScopedHost(&views))?
                } else {
                    lane.run(RegionInputs::Tensors(&args))?
                };
                assert_eq!(out.len(), 6);
                assert!(out[1..5].iter().all(Option::is_none));
                let y = out[5].as_ref().unwrap().to_vec_f32();
                assert_eq!(out[0].as_ref().unwrap().to_vec_f32(), y);
                assert_eq!(lane.execution.last_transfer_count(), 3);
                Ok::<_, SessionError>(y[0])
            };
            let storage = lane.scratch.as_ptr();
            assert!(lane.scratch.capacity() >= 2);
            // Flush adds one to each Y. Neg between the two writers cancels
            // those increments, leaving twice the difference of the prefix sums.
            assert_eq!(step(&mut lane, 0, 0, 1, 4, 0).unwrap(), 6.);
            assert_eq!(lane.scratch.as_ptr(), storage);
            let addresses = positions();
            assert!(!addresses.contains(&0));
            assert_eq!(addresses[0] == addresses[1], shared);
            let first = counts();
            assert_eq!(first[1] - prepared[1], if shared { 24 } else { 32 });
            if shared {
                assert!(step(&mut lane, 2, 2, 21, 25, 0).is_err());
            } else {
                assert!(step(&mut lane, 1, 2, 21, 25, 0).is_err());
            }
            assert!(lane.scratch.is_empty());
            assert_eq!(lane.scratch.as_ptr(), storage);
            let error = step(&mut lane, 1, 1, 22, 99, 0).unwrap_err();
            assert!(lane.scratch.is_empty());
            assert_eq!(lane.scratch.as_ptr(), storage);
            assert!(
                error.to_string().contains("failed after private append"),
                "{error}"
            );
            let error = step(&mut lane, 1, 1, 23, 30, 1).unwrap_err();
            assert!(error.to_string().contains("out of"), "{error}");
            assert!(lane.truncate(2).is_err());
            assert_eq!(step(&mut lane, 1, 1, 2, 7, 0).unwrap(), 16.);
            lane.truncate(1).unwrap();
            assert_eq!(step(&mut lane, 1, 1, 5, 6, 0).unwrap(), 8.);
            lane.truncate(0).unwrap();
            assert_eq!(step(&mut lane, 0, 0, 4, 6, 0).unwrap(), 4.);
            assert_eq!(positions(), addresses);
            // The invalid position stops at its uploader. The failed second
            // writer still consumes its feeds but never downloads a result.
            let first_calls = if shared { 6 } else { 7 };
            let second_calls = 6;
            let calls = first_calls + second_calls;
            assert_eq!(
                counts(),
                [
                    prepared[0],
                    prepared[1] + first_calls * 16 + second_calls * if shared { 8 } else { 16 },
                    prepared[2] + (calls - 1) * 4,
                    prepared[3] + calls,
                ]
            );
            assert_eq!(ledger.used(Tier::Device), charged);
            drop(lane);
            drop(session);
            assert_eq!(ledger.used(Tier::Device), 0);
        }
    }

    #[test]
    fn fixed_append_checks_position_provenance_and_quarantine() {
        let (_dir, path) =
            crate::plugin_provider::domain_tests::device_fixture("position-provenance");
        let ledger = LeaseLedger::new_for_device(DeviceKey::device(7), 64 << 20, 0, 0);
        let counts = append_counts(&path);
        let mut session = build(&path, Cover::SharedInput, ledger.clone());
        let mut lane = session
            .execution_lane()
            .bind_fixed_append(&[PAIRS, SECOND], 1)
            .unwrap();
        let sibling_ledger = LeaseLedger::new_for_device(DeviceKey::device(7), 64 << 20, 0, 0);
        let mut foreign = build(&path, Cover::HostTail, sibling_ledger.clone());
        let mut other = foreign
            .execution_lane()
            .bind_fixed_append(&[PAIRS], 1)
            .unwrap();
        let owner = lane.execution.host_output_allocator.provider();
        let [first, second] = lane.replays.as_mut_slice() else {
            unreachable!()
        };
        let mut source = first.begin_turn().unwrap();
        let mut wrong = other.replays[0].begin_turn().unwrap();
        let row = 1u16.to_ne_bytes();
        let query = 0f32.to_ne_bytes();
        let pos = 0i64.to_ne_bytes();
        let mut args: [Option<&[u8]>; 6] =
            [None, None, Some(&row), Some(&row), Some(&query), Some(&pos)];
        let shape = HashMap::new();
        let mut shared = args;
        shared[5] = None;
        wrong.run(&args, &shape).unwrap();
        let before = counts();
        for candidate in [None, Some(&source), Some(&wrong)] {
            assert!(
                second
                    .begin_turn()
                    .unwrap()
                    .run_in(&shared, &shape, owner, candidate)
                    .is_err()
            );
        }
        assert_eq!(counts(), before);
        source.run(&args, &shape).unwrap();
        let uploaded = counts();
        assert!(
            second
                .begin_turn()
                .unwrap()
                .run_in(&args, &shape, owner, Some(&source))
                .is_err()
        );
        assert_eq!(counts(), uploaded);
        // A later successful upload cannot stand in for the original range.
        let next = 1i64.to_ne_bytes();
        args[5] = Some(&next);
        source.run(&args, &shape).unwrap();
        let advanced = counts();
        assert!(
            second
                .begin_turn()
                .unwrap()
                .run_in(&shared, &shape, owner, Some(&source))
                .is_err()
        );
        assert_eq!(counts(), advanced);
        source.rollback().unwrap();
        args[5] = Some(&pos);
        let mut source = first.begin_turn().unwrap();
        source.run(&args, &shape).unwrap();
        // A failed refill overwrites the sealed bytes even though it did
        // not advance the cursor. The earlier success cannot authorize a read.
        let failure = 99u16.to_ne_bytes();
        let mut failed = args;
        failed[2] = Some(&failure);
        failed[5] = Some(&next);
        assert!(source.run(&failed, &shape).is_err());
        let after_failure = counts();
        assert!(
            second
                .begin_turn()
                .unwrap()
                .run_in(&shared, &shape, owner, Some(&source))
                .is_err()
        );
        assert_eq!(counts(), after_failure);
        source.rollback().unwrap();
        let mut source = first.begin_turn().unwrap();
        source.run(&args, &shape).unwrap();
        let fault = 98u16.to_ne_bytes();
        shared[2] = Some(&fault);
        let error = second
            .begin_turn()
            .unwrap()
            .run_in(&shared, &shape, owner, Some(&source))
            .err()
            .unwrap();
        assert!(
            error.to_string().to_lowercase().contains("quarantin"),
            "{error}"
        );
        source.rollback().unwrap();
        let stopped = counts();
        assert!(lane.truncate(0).is_err());
        assert!(
            lane.replays[0]
                .begin_turn()
                .unwrap()
                .run(&args, &shape)
                .is_err()
        );
        assert_eq!(
            counts(),
            stopped,
            "unconfirmed reader must prevent another upload"
        );
        drop(lane);
        // The compiled call owns the failed fence even after the lane dies.
        let retained = ledger.used(Tier::Device);
        let error = session
            .execution_lane()
            .bind_fixed_append(&[PAIRS, SECOND], 1)
            .err()
            .expect("a new lane cannot clear a failed writer fence");
        assert!(
            error.to_string().to_lowercase().contains("quarantin"),
            "{error}"
        );
        assert_eq!(ledger.used(Tier::Device), retained);
        assert_eq!(counts(), stopped);
        drop(session);
        assert!(ledger.used(Tier::Device) > 0);
        // Quarantine is local to the reader's runtime.
        args[5] = Some(&next);
        wrong.run(&args, &shape).unwrap();
        wrong.commit().unwrap();
        drop(other);
        drop(foreign);
        assert_eq!(sibling_ledger.used(Tier::Device), 0);
    }

    #[test]
    fn fixed_append_releases_previous_bindings_before_reserving_private_ports() {
        let (_dir, path) = crate::plugin_provider::domain_tests::device_fixture("append-rebind");
        let ledger = LeaseLedger::new_for_device(DeviceKey::device(7), 64 << 20, 0, 0);
        let mut session = build(&path, Cover::HostTail, ledger.clone());
        let fresh = session
            .execution_lane()
            .bind_fixed_append(&[PAIRS], 1)
            .unwrap();
        let bytes = ledger.used(Tier::Device);
        assert!(bytes > 0);
        drop(fresh);
        assert_eq!(ledger.used(Tier::Device), 0);

        let mut lane = session.execution_lane();
        lane.enable_fixed_sequence_reuse().unwrap();
        let past = Tensor::from_raw(DataType::Float16, vec![1, 1, 4, 1], &[0; 8]).unwrap();
        let row =
            Tensor::from_raw(DataType::Float16, vec![1, 1, 1, 1], &97u16.to_ne_bytes()).unwrap();
        let q = Tensor::from_f32(&[1, 1, 1, 1], &[0.]).unwrap();
        let pos = Tensor::from_i64(&[1, 1], &[0]).unwrap();
        let idx = Tensor::from_i64(&[1], &[0]).unwrap();
        lane.run(&[
            ("pk", &past),
            ("pv", &past),
            ("dk", &row),
            ("dv", &row),
            ("q", &q),
            ("pos", &pos),
            ("idx", &idx),
        ])
        .unwrap();
        assert!(ledger.used(Tier::Device) > 0);

        // A fresh binding fits, but retaining both layouts would exceed the budget.
        ledger.set_limit(Tier::Device, bytes);
        let append = lane.bind_fixed_append(&[PAIRS], 1).unwrap();
        assert_eq!(ledger.used(Tier::Device), bytes);
        drop(append);
        assert_eq!(ledger.used(Tier::Device), 0);
    }

    #[test]
    fn fixed_append_publication() {
        let (_dir, path) = crate::plugin_provider::domain_tests::device_fixture("fixed-append");
        let address = crate::plugin_provider::domain_tests::readback_address(&path);
        let counts = append_counts(&path);
        for cover in [Cover::Whole, Cover::HostTail, Cover::HostBothSides] {
            let mixed = !matches!(cover, Cover::Whole);
            let projected = matches!(cover, Cover::HostBothSides);
            let before = counts();
            let ledger = LeaseLedger::new_for_device(DeviceKey::device(7), 64 << 20, 0, 0);
            let mut session = build(&path, cover, ledger.clone());
            assert_eq!(
                session.heterogeneous_plan().unwrap().partitions.len(),
                1 + usize::from(mixed) + usize::from(projected)
            );
            let width = if mixed { 1 } else { 2 };
            let mut swapped = PAIRS;
            swapped.reverse();
            assert!(
                session
                    .execution_lane()
                    .bind_fixed_append(&[swapped], width)
                    .is_err()
            );
            let mut lane = session
                .execution_lane()
                .bind_fixed_append(&[PAIRS], width)
                .unwrap();
            let prepared = counts();
            assert_eq!(prepared[0] - before[0], 7);
            let bytes = ledger.used(Tier::Device);
            assert!(bytes > 0);
            // The same boundary plan excludes private inputs and outputs.
            // Reject conflicting feeds before any upload or writer runs.
            let past = Tensor::from_raw(DataType::Float16, vec![1, 1, 4, 1], &[0; 8]).unwrap();
            for name in ["pk", "pv"] {
                let error = lane
                    .run(RegionInputs::Tensors(&[(name, &past)]))
                    .unwrap_err();
                let message = error.to_string();
                assert!(
                    message.contains(name) && message.contains("exactly one owner"),
                    "{message}"
                );
            }
            assert_eq!(counts(), prepared);
            assert_eq!(ledger.used(Tier::Device), bytes);
            let step = |lane: &mut FixedAppendLane<'_>, pos: i64, tag: u16, idx: i64| {
                let row = |tag: u16| {
                    Tensor::from_raw(DataType::Float16, vec![1, 1, 1, 1], &tag.to_ne_bytes())
                        .unwrap()
                };
                let k = row(tag);
                let v = row(10 * tag);
                let q = Tensor::from_f32(
                    &[1, 1, 1, 1],
                    &[if projected { f32::from(tag) } else { 0. }],
                )
                .unwrap();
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
                let output = out[offset + 2].as_ref().unwrap();
                assert_eq!(output.device_ptr().addr(), address(0));
                let y = output.to_vec_f32();
                if mixed {
                    assert_eq!(out[0].as_ref().unwrap().to_vec_f32(), y);
                }
                assert_eq!(
                    lane.execution.last_transfer_count(),
                    usize::from(mixed) + usize::from(projected)
                );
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
                assert_eq!(y.device_ptr().addr(), address(0));
                assert_eq!(y.shape, [1, 1, 2, 1]);
                assert_eq!(y.to_vec_f32(), [3., 6.]);
                assert_eq!(step(&mut lane, 2, 3, 0).unwrap(), 40.);
                lane.truncate(0).unwrap();
            }
            let projection = |tag: u16| if projected { f32::from(tag) } else { 0. };
            assert_eq!(step(&mut lane, 0, 1, 0).unwrap(), 12. - projection(1));
            let before_failure = counts();
            let error = step(&mut lane, 1, 99, 0).unwrap_err();
            assert!(
                error.to_string().contains("failed after private append"),
                "{error}"
            );
            assert!(lane.truncate(2).is_err());
            assert_eq!(
                counts()[2],
                before_failure[2],
                "failed append must not download Y"
            );
            if mixed {
                let error = step(&mut lane, 1, 9, 1).unwrap_err();
                assert!(error.to_string().contains("out of"), "{error}");
                assert!(lane.truncate(2).is_err());
            }
            assert!(step(&mut lane, 2, 3, 0).is_err());
            assert_eq!(step(&mut lane, 1, 2, 0).unwrap(), 34. - projection(2));
            lane.truncate(1).unwrap();
            assert_eq!(step(&mut lane, 1, 3, 0).unwrap(), 45. - projection(3));
            lane.truncate(0).unwrap();
            assert_eq!(step(&mut lane, 0, 4, 0).unwrap(), 45. - projection(4));
            // Q, updates and positions cost 16 bytes per row. The sole
            // downloaded value is Y, even when both Host and caller use it.
            let rows = if mixed { 5 } else { 7 };
            let calls = if mixed { 5 } else { 6 };
            let after = counts();
            assert_eq!(
                after,
                [
                    prepared[0],
                    prepared[1] + (rows + 1) * 16, // includes the failed append
                    prepared[2] + rows * 4,
                    prepared[3] + calls + 1
                ]
            );
            assert_eq!(ledger.used(Tier::Device), bytes);
            drop(lane);
            drop(session);
            assert_eq!(ledger.used(Tier::Device), 0);
        }
    }
}

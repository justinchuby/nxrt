//! Plan public outputs, fixed spans, submissions and last-use releases.

use super::*;

pub(super) fn public_output_host_mirrors(
    graph: &Graph,
    transfers: impl Iterator<Item = Transfer>,
) -> HashMap<(ValueId, EpId), EpId> {
    // Only Device producers consult this map. plan_transfers proved
    // every cross-provider edge from such a port ends on Host.
    let mut mirrors = HashMap::new();
    for transfer in transfers {
        if graph.value(transfer.value).is_graph_output() {
            mirrors
                .entry((transfer.value, transfer.from_ep))
                .or_insert(transfer.to_ep);
        }
    }
    mirrors
}

pub(super) fn plan_outputs(
    graph: &Graph,
    partitions: &[Partition],
    parts: &[RegionStep],
    slots: &RegionSlots,
) -> Result<Box<[OutputSlot]>> {
    let mirrors = public_output_host_mirrors(
        graph,
        parts.iter().flat_map(|part| {
            part.input_feeds
                .iter()
                .filter_map(|input| match input.source {
                    InputSource::Materialize { transfer, .. } => Some(transfer),
                    _ => None,
                })
        }),
    );
    let mut owners = HashMap::new();
    for (part, partition) in parts.iter().zip(partitions) {
        for &value in &partition.outputs {
            if graph.value(value).is_graph_output() {
                let owner = match part.runner {
                    RegionTarget::Device(_) => {
                        mirrors.get(&(value, part.ep)).copied().unwrap_or(part.ep)
                    }
                    RegionTarget::Native(_) => part.ep,
                };
                owners.insert(value, owner);
            }
        }
    }
    // The cover admits only tensor boundary values.
    let positions = OutputPositions::new(graph, |_| false);
    graph
        .outputs()
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            if let Some(copy) = host_output_copy(graph, &positions, index, value) {
                return Ok(copy);
            }
            let owner = owners.get(&value).ok_or_else(|| {
                SessionError::Internal(format!(
                    "graph output value {} has no producing region",
                    value.0
                ))
            })?;
            Ok(OutputSlot::Resident(
                value,
                *owner,
                slots.get(value, *owner)?,
            ))
        })
        .collect()
}

/// Use the eager port map to bound fixed submissions once per program.
/// A later stream decline can shorten the submission only at a closed cut.
pub(super) fn plan_fixed_spans(partitions: &[Partition], parts: &mut [RegionStep]) {
    let mut produced = HashMap::<ValueId, (EpId, ProducerPort)>::new();
    let mut uploads = HashMap::new();
    for (index, partition) in partitions.iter().enumerate() {
        let (prior, rest) = parts.split_at_mut(index);
        let step = &mut rest[0];
        for input in &mut step.input_feeds {
            let origin = if let Some(&(ep, port)) = produced.get(&input.value) {
                if matches!(step.runner, RegionTarget::Native(_)) && input.owner != ep {
                    continue;
                }
                Some((ep, port.region, Some(port)))
            } else {
                let RegionTarget::Device(_) = &step.runner else {
                    continue;
                };
                let key = (input.value, input.owner);
                if input.can_refill_from_host() {
                    uploads.insert(key, index);
                    continue;
                }
                // Duplicate slots can read the first upload of this call.
                match uploads.get(&key) {
                    Some(&region) if region == index => continue,
                    region => region.map(|&region| (input.owner, region, None)),
                }
            };
            let Some((ep, region, port)) = origin.filter(|&(_, region, _)| region < index) else {
                if let RegionTarget::Device(reader) = &mut step.runner {
                    reader.ports.streamed_mut().fixed = None;
                }
                continue;
            };
            let RegionTarget::Device(writer) = &mut prior[region].runner else {
                unreachable!("only Device calls produce resident ports and uploads")
            };
            if let RegionTarget::Device(reader) = &mut step.runner
                && step.ep == ep
                && input.owner == ep
                && let InputSource::Resident(producer) = &mut input.source
            {
                *producer = port;
                if let Some(span) = &mut writer.ports.streamed_mut().fixed {
                    span.last = index;
                }
                if let Some(span) = &mut reader.ports.streamed_mut().fixed {
                    span.first = span.first.min(region);
                }
            } else {
                writer.ports.streamed_mut().fixed = None;
                if let RegionTarget::Device(reader) = &mut step.runner {
                    reader.ports.streamed_mut().fixed = None;
                }
            }
        }
        if matches!(step.runner, RegionTarget::Device(_)) {
            for (output, &value) in partition.outputs.iter().enumerate() {
                produced.insert(
                    value,
                    (
                        step.ep,
                        ProducerPort {
                            region: index,
                            output,
                        },
                    ),
                );
            }
        }
    }
}

/// Record every legal submission start, including suffixes needed when a
/// stream declines a call in the middle. Eager batches can move ready Host
/// uploads to their start but cannot delay a scheduled Device release.
pub(super) fn plan_device_submissions(
    plan: &HeterogeneousPlan,
    parts: &mut [RegionStep],
    native: &[Executor],
) {
    for next in (1..parts.len()).rev() {
        let (before, after) = parts.split_at_mut(next);
        let current = &mut before[next - 1];
        let following = &after[0];
        let RegionTarget::Device(call) = &mut current.runner else {
            continue;
        };
        // The first import, queue edge or transfer ends the independent
        // prefix. Never reorder a later CPU call across a blocked region.
        call.independent_cpu = after
            .iter()
            .zip(&plan.partitions[next..])
            .take_while(|(part, source)| {
                let RegionTarget::Native(index) = part.runner else {
                    return false;
                };
                matches!(source.execution, PartitionExecution::CompiledHost(_))
                    && source.device.is_host_accessible()
                    && part.input_feeds.iter().all(|input| {
                        input.owner == part.ep
                            && matches!(
                                input.source,
                                InputSource::External | InputSource::Resident(_)
                            )
                    })
                    && native[index.0].require_stateless_inventory().is_ok()
            })
            .count();
        if let RegionTarget::Device(next_call) = &following.runner
            && current.ep == following.ep
            && can_share_fence(current.ep, &current.release_after, &following.input_feeds)
        {
            call.max_calls = 1 + next_call.max_calls;
        }
    }
}

/// Track each realization through its last consumer. Publication extends
/// only the selected backing, which can be a Host mirror of a Device output.
pub(super) fn plan_releases(
    outputs: &[OutputSlot],
    partitions: &[Partition],
    parts: &mut [RegionStep],
) -> FixedPorts {
    let mut ports = FixedPorts::default();
    let mut last = HashMap::new();
    for (index, part) in parts.iter_mut().enumerate() {
        let first_refill = ports.refills.len();
        let staged = matches!(&part.runner, RegionTarget::Device(call) if matches!(call.ports, DevicePorts::Inline(_)));
        for (port, input) in part.input_feeds.iter().enumerate() {
            match input.source {
                // External Host inputs are borrowed. Device uploads have
                // their own lifetime even when the Host input is returned.
                InputSource::External if matches!(part.runner, RegionTarget::Native(_)) => {
                    continue;
                }
                InputSource::Materialize {
                    transfer: Transfer { from_ep, .. },
                    source: source_slot,
                    ..
                }
                | InputSource::Upload(from_ep, source_slot) => {
                    last.insert((input.value, from_ep), (index, false, source_slot));
                }
                InputSource::External | InputSource::Resident(_) => {}
            }
            // A synchronous upload lives inside Compute. Its Host source
            // still retires above, but there is no separate Device loan.
            if !staged {
                let device_port =
                    matches!(part.runner, RegionTarget::Device(_)) && input.owner == part.ep;
                if matches!(part.runner, RegionTarget::Device(_)) && input.can_refill_from_host() {
                    ports.refills.push((index, port));
                }
                last.insert((input.value, input.owner), (index, device_port, input.slot));
            }
        }
        if let RegionTarget::Device(call) = &mut part.runner
            && let DevicePorts::Streamed(stream) = &mut call.ports
        {
            stream.refills = first_refill..ports.refills.len();
        }
    }
    for &slot in outputs {
        if let OutputSlot::Resident(value, owner, _) = slot {
            last.remove(&(value, owner));
        }
    }
    // Every fixed sequence is closed over Device readers. Only results
    // published directly or copied to Host need a routing entry on replay.
    for (index, part) in parts.iter_mut().enumerate() {
        // The same last-use proof controls both retirement and the right
        // to move a completed download. Never scan releases during Compute.
        for input in &mut part.input_feeds {
            if let InputSource::Materialize {
                transfer,
                action: Materialization::Readback(usage),
                ..
            } = &mut input.source
            {
                usage.last_reader = last
                    .get(&(input.value, transfer.from_ep))
                    .is_some_and(|&(reader, _, _)| reader == index);
            }
        }
        if let RegionTarget::Device(call) = &mut part.runner
            && let DevicePorts::Streamed(stream) = &mut call.ports
        {
            let start = ports.readbacks.len();
            for (slot, &value) in partitions[index].outputs.iter().enumerate() {
                if !matches!(last.get(&(value, part.ep)), Some((_, true, _))) {
                    ports.readbacks.push((index, slot));
                }
            }
            stream.readbacks = start..ports.readbacks.len();
        }
    }
    for ((value, ep), (index, device_port, slot)) in last {
        parts[index].release_after.push(if device_port {
            RegionRelease::DevicePort(value, ep, slot)
        } else {
            RegionRelease::Resident(value, ep, slot)
        });
    }
    for part in parts {
        part.release_after.sort_unstable_by_key(|release| {
            let (value, ep) = release.key();
            (value.0, ep.0)
        });
    }
    ports
}

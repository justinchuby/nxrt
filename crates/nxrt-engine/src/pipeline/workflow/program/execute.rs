use super::*;
use values::{check, count, predicate};

pub(super) struct Frame<'a> {
    plan: &'a TypedPlan,
    allocator: &'a HostTensorAllocator,
    bindings: &'a [Option<Bound>],
    sessions: &'a mut [InferenceSession],
    state: &'a mut state::Stateful,
    budget: Budget,
    cancelled: &'a dyn Fn() -> bool,
    pub(super) registers: Vec<Option<Arc<Tensor>>>,
    symbols: Names<usize>,
    outputs: Vec<Option<Arc<Tensor>>>,
    events: Vec<(usize, Arc<Tensor>)>,
    calls: Vec<usize>,
    pub(super) sink: Option<(RevisionId, &'a mut dyn RevisionSink)>,
    streams: Vec<Option<revisions::Stream>>,
    pub(super) device_program: Option<&'a dyn DeviceExecutable>,
    flags: [Option<Arc<Tensor>>; 2],
    pub(super) pending: Vec<(Register, Arc<Tensor>)>,
    // Only the private decoder driver can attach a request-scoped participant.
    pub(super) decoder: Option<&'a mut dyn decoder::Participant>,
    pub(super) candidate: Option<Arc<StateSlots>>,
}
impl<'a> Frame<'a> {
    pub(super) fn new(
        plan: &'a TypedPlan,
        allocator: &'a HostTensorAllocator,
        bindings: &'a [Option<Bound>],
        sessions: &'a mut [InferenceSession],
        state: &'a mut state::Stateful,
        budget: Budget,
        cancelled: &'a dyn Fn() -> bool,
    ) -> Self {
        Self {
            plan,
            allocator,
            bindings,
            sessions,
            candidate: state.slots.clone(),
            state,
            budget,
            cancelled,
            registers: Vec::new(),
            symbols: Names::new(),
            outputs: vec![None; plan.outputs.len()],
            events: vec![],
            calls: vec![0; bindings.len()],
            sink: None,
            streams: vec![],
            device_program: None,
            flags: [None, None],
            pending: Vec::new(),
            decoder: None,
        }
    }
    fn check_steps(&self) -> Result<()> {
        for id in &self.plan.components {
            if let Some(Bound {
                target: Target::Host(step),
                ..
            }) = &self.bindings[id.0]
            {
                step.check()?;
            }
        }
        Ok(())
    }
    fn live(&self) -> Result<()> {
        ensure!(
            !(self.cancelled)(),
            "program cancelled, retry with a live request"
        );
        Ok(())
    }
    pub(super) fn tick(&mut self) -> Result<()> {
        self.live()?;
        self.budget.instructions = self.budget.instructions.checked_sub(1).context(
            "program instruction budget exhausted, lower the limit or increase the budget",
        )?;
        Ok(())
    }
    pub(super) fn get(&self, r: Register) -> Result<&Arc<Tensor>> {
        self.registers[r.0]
            .as_ref()
            .with_context(|| format!("missing register {}, check value availability", r.0))
    }
    fn set(&mut self, r: Register, t: Arc<Tensor>) -> Result<()> {
        check(&self.plan.types[r.0], &t, &mut self.symbols, None).with_context(|| {
            format!(
                "register {} expected {:?}, received {:?}",
                r.0, self.plan.types[r.0], t.shape
            )
        })?;
        self.registers[r.0] = Some(t);
        Ok(())
    }
    fn fill(&mut self, r: Register, x: &Scalar) -> Result<()> {
        let value = self
            .budget
            .fill(self.allocator, &self.plan.types[r.0], x, &self.symbols)?;
        self.set(r, Arc::new(value))
    }
    pub(super) fn run<T: Into<Arc<Tensor>>>(
        &mut self,
        program: &Program,
        view: Option<&Interface>,
        inputs: Names<T>,
    ) -> Result<Committed> {
        self.live()?;
        self.check_steps()?;
        self.registers.resize_with(self.plan.types.len(), || None);
        for (k, t) in inputs {
            let t = t.into();
            let key = match view.and_then(|v| v.inputs.as_ref()) {
                Some(map) => map.get(&k).with_context(|| {
                    format!("unknown projection input {k}, supply a declared alias")
                })?,
                None => &k,
            };
            let r = *self
                .plan
                .inputs
                .get(key)
                .with_context(|| format!("unknown input {key}, supply a declared input"))?;
            self.budget.charge(t.validated_byte_len()?)?;
            self.set(r, t).with_context(|| format!("inputs.{k}"))?;
        }
        for (k, &r) in &self.plan.inputs {
            let supplied = self.registers[r.0].is_some();
            if let Some(&flag) = self.plan.presence.get(k) {
                self.fill(flag, &Scalar::Boolean(supplied))?;
            } else if !supplied {
                self.fill(
                    r,
                    program.inputs[k]
                        .default
                        .as_ref()
                        .with_context(|| format!("supply the required input {k}"))?,
                )?;
            }
        }
        for (r, x) in &self.plan.fills {
            self.fill(*r, x)?;
        }
        if program
            .outputs
            .values()
            .any(|o| o.family == Family::Revisions)
        {
            self.streams = self
                .plan
                .outputs
                .iter()
                .map(|(k, _)| {
                    (program.outputs[k].family == Family::Revisions)
                        .then(revisions::Stream::default)
                })
                .collect();
        }
        if let Some(device) = self.device_program
            && self
                .registers
                .iter()
                .flatten()
                .all(|t| t.device().is_host_accessible() || t.device() == device.device())
            && device.accepts(&self.registers)
        {
            self.run_device(device)?;
        } else {
            self.block(&self.plan.body)?;
        }
        let names: Vec<_> = self
            .plan
            .outputs
            .iter()
            .map(|(k, _)| {
                view.and_then(|v| v.outputs.as_ref())
                    .and_then(|m| {
                        m.iter()
                            .find(|(_, target)| *target == k)
                            .map(|(alias, _)| alias)
                    })
                    .unwrap_or(k)
            })
            .collect();
        let mut values = Names::new();
        for (i, (name, t)) in self.plan.outputs.iter().enumerate() {
            if let Some(Some(stream)) = self.streams.get(i) {
                ensure!(
                    stream.complete(),
                    "outputs.{name}: finalize the stream before committing"
                );
            }
            if let Some(value) = self.outputs[i].take() {
                check(t, &value, &mut self.symbols, None)
                    .with_context(|| format!("outputs.{name}"))?;
                values.insert(names[i].clone(), value);
            } else {
                let out = &program.outputs[name];
                ensure!(
                    out.optional || out.family == Family::Events,
                    "missing output {name}, define it on every path"
                );
            }
        }
        let events = self
            .events
            .drain(..)
            .map(|(i, t)| (names[i].clone(), t))
            .collect();
        self.live()?;
        self.check_steps()?;
        Ok(Committed {
            values,
            events,
            invocations: std::mem::take(&mut self.calls),
        })
    }
    fn run_device(&mut self, device: &dyn DeviceExecutable) -> Result<()> {
        let cancelled = || (self.cancelled)() || self.check_steps().is_err();
        self.live()?;
        self.check_steps()?;
        let result = device.run(&self.registers, self.budget, &cancelled)?;
        self.live()?;
        self.check_steps()?;
        self.budget.instructions = self
            .budget
            .instructions
            .checked_sub(result.instructions)
            .context("device program exceeded its instruction budget")?;
        self.budget.charge(result.bytes)?;
        ensure!(
            result.outputs.len() == self.outputs.len(),
            "device program returned the wrong number of materialized outputs"
        );
        let mut remaining = result
            .instructions
            .checked_sub(self.outputs.len())
            .context("missing device output instructions")?;
        for (id, calls) in result.calls {
            ensure!(
                self.plan.components.contains(&id),
                "device program reported an unbound component"
            );
            remaining = remaining
                .checked_sub(calls)
                .context("device calls exceed executed instructions")?;
            self.calls[id.0] = calls;
        }
        for (slot, value) in self.outputs.iter_mut().zip(result.outputs) {
            ensure!(
                value.device() == device.output_device(),
                "device program returned an output with incompatible residency"
            );
            value.validated_byte_len()?;
            *slot = Some(value);
        }
        Ok(())
    }
    pub(super) fn invoke(
        &mut self,
        id: ComponentIndex,
        inputs: &[Option<Register>],
        outputs: &[Register],
    ) -> Result<()> {
        if self.decoder.is_some() {
            let ([Some(active)], [more, tokens]) = (inputs, outputs) else {
                bail!("decoder transition requires an active predicate and two outputs")
            };
            ensure!(
                id.0 == 0 && predicate(self.get(*active)?)?,
                "invalid decoder transition or inactive cursor"
            );
            let out = self
                .decoder
                .as_deref_mut()
                .context("missing decoder participant")?
                .stage()?;
            self.calls[id.0] += 1;
            self.budget.charge(1)?;
            self.budget
                .charge(std::mem::size_of_val(out.tokens.as_slice()))?;
            let flag = usize::from(out.more);
            let running = match &self.flags[flag] {
                Some(t) => t.clone(),
                None => {
                    let t = Arc::new(self.allocator.from_raw(
                        DataType::Bool,
                        vec![],
                        &[flag as u8],
                    )?);
                    self.flags[flag] = Some(t.clone());
                    t
                }
            };
            write_integers(&mut self.registers[tokens.0], self.allocator, &out.tokens)?;
            check(
                &self.plan.types[tokens.0],
                self.registers[tokens.0]
                    .as_deref()
                    .context("missing token block")?,
                &mut self.symbols,
                None,
            )?;
            return self.set(*more, running);
        }
        let bound = self.bindings[id.0]
            .as_ref()
            .context("component lacks a bound session, prepare the requested graph")?;
        // Invoke outputs are fresh SSA definitions. Retire the previous trip's
        // register leases before the provider asks its pool for output storage.
        // Live carries, aliases and publications retain their own Arc.
        for output in outputs {
            self.registers[output.0] = None;
        }
        let feeds = bound
            .inputs
            .iter()
            .zip(inputs)
            .filter_map(|(name, r)| r.map(|r| (name, r)))
            .map(|(name, r)| {
                Ok((
                    name.as_str(),
                    self.registers[r.0]
                        .as_deref()
                        .context("graph input is unavailable, check the presence guard")?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        for &(port, tensor) in &feeds {
            let device = tensor.device();
            let accepted = match &bound.target {
                Target::Host(host) => host.step.accepts_input(port, tensor),
                Target::Tensor(_) | Target::State(_) => device.is_host_accessible(),
            };
            ensure!(
                accepted,
                "component {} input {port} cannot consume {device:?}, bind a compatible step or transfer explicitly",
                bound.key
            );
        }
        let results = match &bound.target {
            Target::Host(host) => {
                host.check()?;
                let stopped = std::cell::Cell::new(false);
                let cancelled = || {
                    if (self.cancelled)() || host.check().is_err() {
                        stopped.set(true);
                    }
                    stopped.get()
                };
                let result = host
                    .step
                    .invoke(self.allocator, &feeds, &cancelled)
                    .and_then(|completion| match completion {
                        StepCompletion::Ready(outputs) => Ok(outputs),
                        StepCompletion::Pending(event) => event.wait(&cancelled),
                    });
                host.check()?;
                ensure!(!cancelled(), "program cancelled, retry with a live request");
                result
            }
            Target::Tensor(index) => self.sessions[*index]
                .run(&feeds)
                .map_err(anyhow::Error::from),
            Target::State(names) => state::invoke(
                self.state.invocations[id.0]
                    .as_mut()
                    .context("stateful component is unavailable, bind the requested session")?,
                &mut self.candidate,
                &feeds,
                names,
            ),
        }
        .with_context(|| {
            let ports = feeds
                .iter()
                .map(|(name, value)| format!("{name} {:?}{:?}", value.dtype, value.shape))
                .collect::<Vec<_>>()
                .join(", ");
            format!("component {} failed with inputs [{ports}]", bound.key)
        })?;
        self.calls[id.0] += 1;
        ensure!(
            results.len() == outputs.len(),
            "component {} changed its output count, prepare again",
            bound.key
        );
        for (t, &port) in results.into_iter().zip(&bound.outputs) {
            self.budget.charge(t.validated_byte_len()?)?;
            self.set(outputs[port], Arc::new(t))
                .with_context(|| format!("component {} output {port}", bound.key))?;
        }
        Ok(())
    }
    pub(super) fn event(&mut self, output: usize, value: Arc<Tensor>) -> Result<()> {
        self.budget.events = self
            .budget
            .events
            .checked_sub(1)
            .context("event budget exhausted, shorten the turn or increase capacity")?;
        if let Some(decoder) = &mut self.decoder {
            ensure!(output == 0, "decoder stream has only one bound output");
            return decoder.publish(&value);
        }
        self.events.push((output, value));
        Ok(())
    }
    fn carry(
        &mut self,
        edges: &[CarryEdge],
        initial: bool,
        maxima: &[Option<usize>],
    ) -> Result<()> {
        // This parallel copy finishes before any nested block can run.
        // One frame-wide scratch vector therefore covers every loop depth.
        debug_assert!(self.pending.is_empty());
        for (i, edge) in edges.iter().enumerate() {
            let t = self
                .get(if initial { edge.initial } else { edge.next })?
                .clone();
            if let Some((axis, _)) = edge.bound {
                let max = maxima[i].context("missing checked carry limit")?;
                ensure!(
                    t.shape[axis] <= max,
                    "carry axis {axis} extent {} exceeds bound {max}, reduce the extent",
                    t.shape[axis]
                );
                if let Dim::Symbol(k) = &self.plan.types[edge.dest.0].shape[axis] {
                    self.symbols.remove(k);
                }
            }
            self.pending.push((edge.dest, t));
        }
        while let Some((r, t)) = self.pending.pop() {
            self.set(r, t)?;
        }
        Ok(())
    }
    fn block(&mut self, block: &Block) -> Result<()> {
        for op in block {
            self.tick()?;
            match op {
                Instruction::Bind { source, dest } => {
                    self.set(*dest, self.get(*source)?.clone())?
                }
                Instruction::CheckExtent {
                    value,
                    axis,
                    min,
                    max,
                    field,
                } => {
                    let extent = self.get(*value)?.shape[*axis];
                    ensure!(
                        (*min..=*max).contains(&extent),
                        "{field}: axis {axis} extent {extent} outside {min}..={max}"
                    );
                }
                Instruction::Invoke {
                    component,
                    inputs,
                    outputs,
                } => self.invoke(*component, inputs, outputs)?,
                Instruction::Branch {
                    predicate: r,
                    yes,
                    no,
                    results,
                } => {
                    let yes_selected = predicate(self.get(*r)?)?;
                    self.block(if yes_selected { yes } else { no })?;
                    for &(r, a, b) in results {
                        self.set(r, self.get(if yes_selected { a } else { b })?.clone())?;
                    }
                }
                Instruction::Loop {
                    setup,
                    limit,
                    condition,
                    carry,
                    index,
                    body,
                    local_symbols,
                    ..
                } => {
                    self.block(setup)?;
                    let n = count(self.get(*limit)?)?;
                    ensure!(
                        n <= self.budget.instructions,
                        "loop limit {n} exceeds remaining instruction budget {}, reduce the limit",
                        self.budget.instructions
                    );
                    let maxima = if carry.iter().any(|edge| edge.bound.is_some()) {
                        carry
                            .iter()
                            .map(|c| c.bound.map(|(_, r)| count(self.get(r)?)).transpose())
                            .collect::<Result<Vec<_>>>()?
                    } else {
                        Vec::new()
                    };
                    self.carry(carry, true, &maxima)?;
                    for i in 0..n {
                        if !predicate(self.get(*condition)?)? {
                            break;
                        }
                        self.tick()?;
                        for symbol in local_symbols {
                            self.symbols.remove(symbol);
                        }
                        if let Some(r) = index {
                            self.budget.charge(8)?;
                            write_integers(
                                &mut self.registers[r.0],
                                self.allocator,
                                &[i64::try_from(i)?],
                            )?;
                        }
                        self.block(body)?;
                        self.carry(carry, false, &maxima)?;
                    }
                }
                Instruction::Emit {
                    output,
                    mode,
                    value,
                    axis,
                    parameters,
                } => {
                    let data = value.map(|r| self.get(r).cloned()).transpose()?;
                    if let Some(Some(stream)) = self.streams.get_mut(*output) {
                        let name = &self.plan.outputs[*output].0;
                        ensure!(
                            parameters.as_ref().is_none_or(Names::is_empty),
                            "outputs.{name}: remove unsupported chunk parameters"
                        );
                        self.budget.events = self
                            .budget
                            .events
                            .checked_sub(1)
                            .context("revision budget exhausted, increase event capacity")?;
                        let sequence = stream.advance(
                            name,
                            *mode,
                            *axis,
                            data.as_deref(),
                            self.outputs[*output].as_deref(),
                        )?;
                        if let Some((id, sink)) = &mut self.sink {
                            sink.stage(Update {
                                id: *id,
                                stream: name,
                                sequence,
                                mode: *mode,
                                axis: *axis,
                                value: data.as_deref(),
                            })?;
                        }
                        if *mode == Mode::Finalize {
                            continue;
                        }
                    }
                    let value = data.context("emit requires a value")?;
                    match mode {
                        Mode::Event => self.event(*output, value)?,
                        Mode::Replace => self.outputs[*output] = Some(value),
                        Mode::Append => {
                            let axis = axis.context("append requires an axis")?;
                            check(
                                &self.plan.outputs[*output].1,
                                &value,
                                &mut self.symbols,
                                Some(axis),
                            )?;
                            self.outputs[*output] =
                                Some(if let Some(old) = &self.outputs[*output] {
                                    Arc::new(self.budget.append(
                                        self.allocator,
                                        old,
                                        &value,
                                        axis,
                                    )?)
                                } else {
                                    value
                                });
                        }
                        _ => bail!(
                            "install the declared revision protocol before running this program"
                        ),
                    }
                }
            }
        }
        Ok(())
    }
}

// Only overwrite storage when both the register and underlying allocation
// are exclusive. An event, carried alias or branch result pins the old value.
fn write_integers(
    slot: &mut Option<Arc<Tensor>>,
    allocator: &HostTensorAllocator,
    values: &[i64],
) -> Result<()> {
    if let Some(bytes) = slot
        .as_mut()
        .and_then(Arc::get_mut)
        .filter(|v| v.dtype == DataType::Int64 && v.shape == [values.len()])
        .and_then(|v| v.unique_host_bytes_mut().ok())
    {
        for (dst, value) in bytes.chunks_exact_mut(8).zip(values) {
            dst.copy_from_slice(&value.to_ne_bytes());
        }
    } else {
        *slot = Some(Arc::new(allocator.from_i64(&[values.len()], values)?));
    }
    Ok(())
}

#[test]
fn integer_scratch_reuses_unique_storage_and_preserves_retained_values() -> Result<()> {
    let allocator = HostTensorAllocator::standalone();
    let mut slot = None;
    write_integers(&mut slot, &allocator, &[1])?;
    let original = slot.as_ref().unwrap().device_ptr();
    write_integers(&mut slot, &allocator, &[2])?;
    assert_eq!(original, slot.as_ref().unwrap().device_ptr());
    let pinned = slot.clone().unwrap();
    write_integers(&mut slot, &allocator, &[3])?;
    assert_ne!(original, slot.as_ref().unwrap().device_ptr());
    assert_eq!(pinned.to_vec_i64(), [2]);
    assert_eq!(slot.as_ref().unwrap().to_vec_i64(), [3]);
    Ok(())
}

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
    registers: Vec<Option<Arc<Tensor>>>,
    symbols: Names<usize>,
    outputs: Vec<Option<Arc<Tensor>>>,
    events: Vec<(usize, Arc<Tensor>)>,
    calls: Vec<usize>,
    pub(super) sink: Option<(RevisionId, &'a mut dyn RevisionSink)>,
    streams: Vec<Option<revisions::Stream>>,
    pub(super) strategy: Strategy,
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
            registers: vec![None; plan.types.len()],
            symbols: Names::new(),
            outputs: vec![None; plan.outputs.len()],
            events: vec![],
            calls: vec![0; bindings.len()],
            sink: None,
            streams: vec![],
            strategy: Strategy::default(),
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
        self.block(&self.plan.body)?;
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
            let (running, block) = self
                .decoder
                .as_deref_mut()
                .context("missing decoder participant")?
                .stage(self.allocator)?;
            self.calls[id.0] += 1;
            self.budget.charge(running.validated_byte_len()?)?;
            self.budget.charge(block.validated_byte_len()?)?;
            self.set(*more, Arc::new(running))?;
            return self.set(*tokens, Arc::new(block));
        }
        let bound = self.bindings[id.0]
            .as_ref()
            .context("component lacks a bound session, prepare the requested graph")?;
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
        pending: &mut Vec<(Register, Arc<Tensor>)>,
    ) -> Result<()> {
        if self.strategy == Strategy::Reference {
            *pending = Vec::with_capacity(edges.len());
        }
        for (edge, max) in edges.iter().zip(maxima) {
            let t = self
                .get(if initial { edge.initial } else { edge.next })?
                .clone();
            if let (Some((axis, _)), Some(max)) = (edge.bound, max) {
                ensure!(
                    t.shape[axis] <= *max,
                    "carry axis {axis} extent {} exceeds bound {max}, reduce the extent",
                    t.shape[axis]
                );
                if let Dim::Symbol(k) = &self.plan.types[edge.dest.0].shape[axis] {
                    self.symbols.remove(k);
                }
            }
            pending.push((edge.dest, t));
        }
        for (r, t) in pending.drain(..) {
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
                    // An invariant single carry needs neither extent checks nor
                    // scratch to preserve simultaneous assignment.
                    let direct = match carry.as_slice() {
                        [edge] if edge.bound.is_none() && self.strategy == Strategy::Specialize => {
                            Some(edge)
                        }
                        _ => None,
                    };
                    let maxima = if direct.is_some() {
                        Vec::new()
                    } else {
                        carry
                            .iter()
                            .map(|c| c.bound.map(|(_, r)| count(self.get(r)?)).transpose())
                            .collect::<Result<Vec<_>>>()?
                    };
                    let mut pending = Vec::new();
                    let events = specialize::EventLoop::select(body, self.strategy);
                    if self.decoder.is_some() && self.strategy == Strategy::Specialize {
                        ensure!(
                            events.is_some() && direct.is_some(),
                            "decoder specialization requires a proven event loop and invariant single carry"
                        );
                    }
                    let mut transfer = |frame: &mut Self, initial: bool| {
                        if let Some(edge) = direct {
                            let src = if initial { edge.initial } else { edge.next };
                            frame.set(edge.dest, frame.get(src)?.clone())
                        } else {
                            frame.carry(carry, initial, &maxima, &mut pending)
                        }
                    };
                    transfer(self, true)?;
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
                            self.set(
                                *r,
                                Arc::new(self.allocator.from_i64(&[1], &[i64::try_from(i)?])?),
                            )?;
                        }
                        if let Some(plan) = &events {
                            plan.run(self)?;
                        } else {
                            self.block(body)?;
                        }
                        transfer(self, false)?;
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

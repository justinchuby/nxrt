//! Lexical binding does not require a graph loader. Resolve every arm and
//! local definition, even when not reachable from the default program.
use super::check::{contract, error};
use super::*;
use crate::MetadataError;
use std::collections::BTreeSet as Set;

type Result<T> = std::result::Result<T, MetadataError>;

#[derive(Default, Clone)]
struct Scope<'a> {
    names: Set<&'a str>,
    guarded: Names<&'a str>,
    published: Set<&'a str>,
}
impl<'a> Scope<'a> {
    fn define(&mut self, name: &'a str) -> Result<()> {
        if name.is_empty() || self.guarded.values().any(|n| *n == name) || !self.names.insert(name)
        {
            return Err(error(format!(
                "value {name:?} needs a fresh nonempty local name"
            )));
        }
        Ok(())
    }
    fn read(&self, name: &str) -> Result<()> {
        if !self.names.contains(name) {
            return Err(error(format!(
                "unbound value {name:?}, define it first in this scope or guard its presence"
            )));
        }
        Ok(())
    }
    fn operand(&self, value: &Operand) -> Result<()> {
        if let Operand::Name(name) = value {
            self.read(name)?;
        }
        Ok(())
    }
}

struct Body<'a> {
    doc: &'a Document,
    formals: Option<&'a Names<Formal>>,
    outputs: &'a Names<Output>,
    calls: Vec<(&'a str, usize)>,
    hosts: Set<&'a str>,
    steps: usize,
    depth: usize,
    limits: Limits,
}

fn shape(name: &str, shape: &[Dim]) -> Result<()> {
    if shape
        .iter()
        .any(|d| matches!(d,Dim::Symbol(s) if s.is_empty()))
    {
        return Err(error(format!(
            "tensor {name}: use a nonempty dimension symbol"
        )));
    }
    Ok(())
}

fn same_keys<A, B>(expected: &Names<A>, actual: &Names<B>, kind: &str) -> Result<()> {
    if expected.keys().ne(actual.keys()) {
        return Err(error(format!(
            "bind exactly the declared {kind} keys {:?}, got {:?}",
            expected.keys(),
            actual.keys()
        )));
    }
    Ok(())
}

impl<'a> Body<'a> {
    fn invoke(&self, op: &'a Invoke, scope: &mut Scope<'a>) -> Result<()> {
        if let Some(formals) = self.formals {
            let f = formals
                .get(&op.component)
                .ok_or_else(|| error(format!("declare component formal {:?}", op.component)))?;
            same_keys(&f.inputs, &op.inputs, "input")?;
            same_keys(&f.outputs, &op.outputs, "output")?;
        } else {
            let c = self
                .doc
                .components
                .get(&op.component)
                .ok_or_else(|| error(format!("declare component {:?}", op.component)))?;
            for port in c.slots().values() {
                if op.inputs.contains_key(&port.input)
                    || port
                        .successor
                        .as_ref()
                        .is_some_and(|p| op.outputs.contains_key(p))
                {
                    return Err(error(format!(
                        "component {:?} binds a private state port as ordinary data, remove that binding",
                        op.component
                    )));
                }
            }
        }
        for v in op.inputs.values() {
            scope.operand(v)?;
        }
        for name in op.outputs.values() {
            scope.define(name)?;
        }
        Ok(())
    }

    fn bind(&self, formal: &Formal, binding: &Binding) -> Result<()> {
        let empty = Names::new();
        let (name, slots) = match binding {
            Binding::Name(name) => (name, &empty),
            Binding::Bound { component, slots } => (component, slots),
        };
        same_keys(&formal.slots, slots, "slot")?;
        let missing = || {
            error(format!(
                "component {name:?} missing from the caller's scope, supply a local component"
            ))
        };
        let mismatch = || {
            error(format!(
                "component {name:?} has incompatible slots, bind every input and successor exactly once"
            ))
        };
        let actual_contract = if let Some(fs) = self.formals {
            let actual = fs.get(name).ok_or_else(missing)?;
            same_keys(&formal.inputs, &actual.inputs, "forwarded input")?;
            same_keys(&formal.outputs, &actual.outputs, "forwarded output")?;
            if slots.len() != actual.slots.len()
                || slots
                    .iter()
                    .any(|(k, v)| actual.slots.get(v) != formal.slots.get(k))
            {
                return Err(mismatch());
            }
            actual.contract.as_ref()
        } else {
            let c = self.doc.components.get(name).ok_or_else(missing)?;
            if slots.len() != c.slots().len() {
                return Err(mismatch());
            }
            for (key, id) in slots {
                let p = c.slots().get(id).ok_or_else(mismatch)?;
                let expected = &formal.slots[key];
                if expected.r#type != self.doc.state[id].r#type
                    || expected.successor != p.successor.is_some()
                {
                    return Err(mismatch());
                }
            }
            match c {
                Component::Host { host, .. } => Some(host),
                Component::Graph { .. } => None,
            }
        };
        if slots.values().collect::<Set<_>>().len() != slots.len() {
            return Err(mismatch());
        }
        if formal.contract.is_some() && actual_contract != formal.contract.as_ref() {
            return Err(error(format!(
                "component {name:?} must implement {:?}, supply the exact contract",
                formal.contract
            )));
        }
        Ok(())
    }

    fn call(&mut self, op: &'a Call, scope: &mut Scope<'a>, depth: usize) -> Result<()> {
        let f = self.doc.functions.get(&op.function).ok_or_else(|| {
            error(format!(
                "missing function {:?}, include its definition",
                op.function
            ))
        })?;
        self.calls.push((&op.function, depth));
        same_keys(&f.inputs, &op.inputs, "input")?;
        same_keys(&f.components, &op.components, "component")?;
        same_keys(&f.outputs, &op.outputs, "publication")?;
        same_keys(&f.returns, &op.returns, "return")?;
        for v in op.inputs.values() {
            scope.operand(v)?;
        }
        for (k, b) in &op.components {
            self.bind(&f.components[k], b)?;
            let (Binding::Name(key) | Binding::Bound { component: key, .. }) = b;
            self.record_host(key);
        }
        for (port, target) in &op.outputs {
            let out = self.output(target)?;
            let src = &f.outputs[port];
            if (
                src.family,
                src.optional,
                &src.protocol,
                src.dtype,
                src.shape.len(),
            ) != (
                out.family,
                out.optional,
                &out.protocol,
                out.dtype,
                out.shape.len(),
            ) {
                return Err(error(format!(
                    "incompatible publication {port:?} forwarded to {target:?}, match payload type, optionality, family and protocol"
                )));
            }
            if !src.optional && src.family == Family::Materialized {
                scope.published.insert(target);
            }
        }
        for name in op.returns.values() {
            scope.define(name)?;
        }
        Ok(())
    }

    fn output(&self, key: &str) -> Result<&Output> {
        self.outputs.get(key).ok_or_else(|| {
            error(format!(
                "output {key:?} is not declared, select a public output"
            ))
        })
    }

    fn emit(&self, e: &'a Emit, scope: &mut Scope<'a>) -> Result<()> {
        let out = self.output(&e.output)?;
        if let Some(parameters) = &e.parameters {
            super::check::check_parameters(parameters, &format!("emit.{}", e.output))?;
        }
        let allowed = match out.family {
            Family::Events => e.mode == Mode::Event,
            Family::Revisions => e.mode != Mode::Event,
            Family::Materialized => matches!(e.mode, Mode::Append | Mode::Replace),
        };
        if !allowed
            || e.value.is_some() == matches!(e.mode, Mode::Retract | Mode::Finalize)
            || (e.parameters.is_some() && out.family != Family::Revisions)
            || (e.mode == Mode::Append) != e.axis.is_some()
            || e.axis.is_some_and(|a| a >= out.shape.len())
        {
            return Err(error(format!(
                "output {:?}: check {:?} emit mode, payload and append axis against its {:?} family and rank {}",
                e.output,
                e.mode,
                out.family,
                out.shape.len()
            )));
        }
        if let Some(value) = &e.value {
            scope.operand(value)?;
        }
        scope.published.insert(&e.output);
        Ok(())
    }

    fn walk(&mut self, steps: &'a [Step], scope: &mut Scope<'a>, depth: usize) -> Result<()> {
        if depth > self.limits.nesting.min(64) {
            return Err(error(
                "workflow nesting limit exceeded, reduce control depth",
            ));
        }
        self.depth = self.depth.max(depth);
        for (index, step) in steps.iter().enumerate() {
            self.steps += 1;
            if self.steps > self.limits.expanded_steps {
                return Err(error("step limit exceeded, split this body"));
            }
            self.step(step, scope, depth)
                .map_err(|e| error(format!("step[{index}]: {e}")))?;
        }
        Ok(())
    }
    // Functions only see formal components. Their callers must bind every
    // formal, including those forwarded through nested function calls.
    fn record_host(&mut self, key: &'a str) {
        if self.formals.is_none()
            && matches!(self.doc.components.get(key), Some(Component::Host { .. }))
        {
            self.hosts.insert(key);
        }
    }
    fn step(&mut self, step: &'a Step, scope: &mut Scope<'a>, depth: usize) -> Result<()> {
        match step {
            Step::Invoke(op) => {
                self.invoke(op, scope)?;
                self.record_host(&op.component);
            }
            Step::Call(op) => self.call(op, scope, depth)?,
            Step::Emit(e) => self.emit(e, scope)?,
            Step::Sequence(seq) => self.walk(seq, scope, depth + 1)?,
            Step::Branch(b) => {
                scope.operand(&b.when)?;
                let mut left = scope.clone();
                let mut right = scope.clone();
                if let Operand::Name(flag) = &b.when
                    && let Some(value) = left.guarded.get(flag)
                {
                    left.names.insert(value);
                }
                self.walk(&b.then, &mut left, depth + 1)?;
                self.walk(&b.r#else, &mut right, depth + 1)?;
                scope.published = left
                    .published
                    .intersection(&right.published)
                    .copied()
                    .collect();
                for (name, [yes, no]) in &b.results {
                    left.operand(yes)?;
                    right.operand(no)?;
                    scope.define(name)?;
                }
            }
            Step::Loop(l) => {
                if l.body.is_empty() {
                    return Err(error("empty loop, supply at least one step"));
                }
                let mut inner = scope.clone();
                self.walk(&l.setup, &mut inner, depth + 1)?;
                scope.published.clone_from(&inner.published);
                inner.operand(&l.limit)?;
                for c in l.carry.values() {
                    inner.operand(&c.initial)?;
                    if let Some(bound) = &c.bound {
                        inner.operand(&bound.max)?;
                    }
                }
                for key in l.carry.keys() {
                    inner.define(key)?;
                }
                inner.operand(&l.r#while)?;
                if let Some(i) = &l.index {
                    inner.define(i)?;
                }
                self.walk(&l.body, &mut inner, depth + 1)?;
                for (key, c) in &l.carry {
                    inner.operand(&c.next)?;
                    scope.define(key)?;
                }
            }
        }
        Ok(())
    }
}

struct Size<'a> {
    steps: usize,
    depth: usize,
    calls: Vec<(&'a str, usize)>,
    hosts: Set<&'a str>,
}

fn measure<'a>(
    node: &Size<'a>,
    defs: &Names<Size<'a>>,
    limits: Limits,
    visiting: &mut Set<&'a str>,
    memo: &mut Names<(usize, usize)>,
) -> Result<(usize, usize)> {
    let (mut steps, mut depth) = (node.steps, node.depth);
    for &(name, site) in &node.calls {
        if !visiting.insert(name) {
            return Err(error(format!("recursive call to {name}, remove the cycle")));
        }
        if visiting.len() > limits.nesting.min(64) {
            return Err(error(format!(
                "call depth exceeds limit at {name}, reduce nesting"
            )));
        }
        let (child, height) = if let Some(&size) = memo.get(name) {
            size
        } else {
            let size = measure(&defs[name], defs, limits, visiting, memo)?;
            memo.insert(name.to_owned(), size);
            size
        };
        visiting.remove(name);
        steps = steps
            .checked_add(child)
            .ok_or_else(|| error("expanded step count overflows, reduce function reuse"))?;
        depth = depth.max(site + height);
        if steps > limits.expanded_steps || depth > limits.nesting.min(64) {
            return Err(error(format!(
                "expansion at {name} exceeds step or nesting limit, simplify the call graph"
            )));
        }
    }
    Ok((steps, depth))
}

impl<'a> Body<'a> {
    fn inspect(
        mut self,
        steps: &'a [Step],
        mut scope: Scope<'a>,
        returns: Option<&Names<Return>>,
    ) -> Result<Size<'a>> {
        if steps.is_empty() {
            return Err(error("empty body, supply at least one step"));
        }
        self.walk(steps, &mut scope, 1)?;
        for (key, out) in self.outputs {
            shape(key, &out.shape)?;
            if let Some(protocol) = &out.protocol {
                contract(protocol)?;
            }
            if (out.family == Family::Revisions) != out.protocol.is_some() {
                return Err(error(format!(
                    "output {key}: declare protocol exactly for revisions"
                )));
            }
            if !out.optional
                && out.family == Family::Materialized
                && !scope.published.contains(key.as_str())
            {
                return Err(error(format!(
                    "output {key}: emit on all paths including zero iterations or declare optional"
                )));
            }
        }
        if let Some(rs) = returns {
            for r in rs.values() {
                scope.read(&r.source)?;
            }
        }
        Ok(Size {
            steps: self.steps,
            depth: self.depth,
            calls: self.calls,
            hosts: self.hosts,
        })
    }
}

#[derive(Clone, Debug)]
pub(super) struct Requirements {
    pub steps: usize,
    pub hosts: Vec<String>,
}
pub(super) fn validate(doc: &Document, limits: Limits) -> Result<Names<Requirements>> {
    let mut defs = Names::new();
    for (id, f) in &doc.functions {
        contract(id)?;
        for (key, t) in &f.inputs {
            shape(key, &t.shape)?;
        }
        for (key, t) in &f.returns {
            shape(key, &t.r#type.shape)?;
        }
        for formal in f.components.values() {
            for (key, t) in formal.inputs.iter().chain(&formal.outputs) {
                shape(key, &t.shape)?;
            }
            if let Some(c) = &formal.contract {
                contract(c)?;
            }
        }
        let mut scope = Scope::default();
        for name in f.inputs.keys() {
            scope.define(name)?;
        }
        let body = Body {
            doc,
            formals: Some(&f.components),
            outputs: &f.outputs,
            calls: vec![],
            hosts: Set::new(),
            steps: 0,
            depth: 0,
            limits,
        };
        let size = body
            .inspect(&f.body, scope, Some(&f.returns))
            .map_err(|e| error(format!("functions.{id}: {e}")))?;
        defs.insert(id.clone(), size);
    }
    let mut memo = Names::new();
    for (name, node) in &defs {
        let size = measure(
            node,
            &defs,
            limits,
            &mut Set::from([name.as_str()]),
            &mut memo,
        )?;
        memo.insert(name.clone(), size);
    }
    let mut requirements = Names::new();
    for (id, p) in &doc.programs {
        let mut scope = Scope::default();
        let mut symbols = Set::new();
        for (name, input) in &p.inputs {
            shape(name, &input.shape)?;
            if let Some(v) = &input.default
                && !input.dtype.accepts(v)
            {
                return Err(error(format!(
                    "programs.{id}.inputs.{name}: supply a default in range for {:?}",
                    input.dtype
                )));
            }
            for dim in &input.shape {
                if let Dim::Symbol(s) = dim {
                    symbols.insert(s);
                }
            }
            if let Some(flag) = &input.present_as {
                if input.default.is_some() || p.inputs.contains_key(flag) {
                    return Err(error(format!(
                        "programs.{id}.inputs.{name}: present_as needs a fresh flag and no default"
                    )));
                }
                scope.define(flag)?;
                scope.guarded.insert(flag.clone(), name);
            } else {
                scope.define(name)?;
            }
        }
        for (name, c) in &p.constants {
            shape(name, &c.shape)?;
            if !c.dtype.accepts(&c.fill) {
                return Err(error(format!(
                    "programs.{id}.constants.{name}: supply a fill in range for {:?}",
                    c.dtype
                )));
            }
            for dim in &c.shape {
                if let Dim::Symbol(s) = dim
                    && !symbols.contains(s)
                {
                    return Err(error(format!(
                        "programs.{id}.constants.{name}: dimension {s:?} is unbound, use a fixed extent or input symbol"
                    )));
                }
            }
            scope.define(name)?;
        }
        if p.publication == Publication::ProvisionalRevisions
            && p.outputs.values().any(|o| o.family != Family::Revisions)
        {
            return Err(error(format!(
                "programs.{id}: provisional delivery requires revision outputs throughout"
            )));
        }
        let body = Body {
            doc,
            formals: None,
            outputs: &p.outputs,
            calls: vec![],
            hosts: Set::new(),
            steps: 0,
            depth: 0,
            limits,
        };
        let size = body
            .inspect(&p.body, scope, None)
            .map_err(|e| error(format!("programs.{id}: {e}")))?;
        let (cost, _) = measure(&size, &defs, limits, &mut Set::new(), &mut memo)
            .map_err(|e| error(format!("programs.{id}: {e}")))?;
        requirements.insert(
            id.clone(),
            Requirements {
                steps: cost,
                hosts: size.hosts.into_iter().map(str::to_owned).collect(),
            },
        );
    }
    Ok(requirements)
}

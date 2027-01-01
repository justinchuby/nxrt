use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Register(pub usize);
pub type Block = Vec<Instruction>;
#[derive(Debug)]
pub struct CarryEdge {
    pub dest: Register,
    pub initial: Register,
    pub next: Register,
    pub bound: Option<(usize, Register)>,
}
#[derive(Debug)]
pub enum Instruction {
    Bind {
        source: Register,
        dest: Register,
    },
    CheckExtent {
        value: Register,
        axis: usize,
        min: usize,
        max: usize,
        field: &'static str,
    },
    /// Port order is the sorted signature order, independent of graph storage.
    Invoke {
        component: ComponentIndex,
        inputs: Vec<Option<Register>>,
        outputs: Vec<Register>,
    },
    Branch {
        predicate: Register,
        yes: Block,
        no: Block,
        results: Vec<(Register, Register, Register)>,
    },
    Loop {
        setup: Block,
        limit: Register,
        condition: Register,
        carry: Vec<CarryEdge>,
        body_registers: std::ops::Range<usize>,
        local_symbols: Vec<String>,
        index: Option<Register>,
        body: Block,
    },
    Emit {
        output: usize,
        mode: Mode,
        value: Option<Register>,
        axis: Option<usize>,
        parameters: Option<Parameters>,
    },
}
#[derive(Debug, Default)]
pub struct TypedPlan {
    pub inputs: Names<Register>,
    pub presence: Names<Register>,
    pub fills: Vec<(Register, Scalar)>,
    pub outputs: Vec<(String, TensorType)>,
    pub types: Vec<TensorType>,
    pub body: Block,
    pub components: BTreeSet<ComponentIndex>,
}
#[derive(Clone, Default)]
struct Scope {
    arm: Option<(usize, usize)>,
    values: Names<Register>,
    signatures: Names<usize>,
    components: Names<ComponentIndex>,
    outputs: Names<usize>,
}
struct Compiler<'a> {
    doc: &'a Document,
    components: &'a [(String, Outcome<Signature>)],
    plan: TypedPlan,
    shapes: Shapes,
    replacements: Vec<(usize, Register)>,
    append_axes: BTreeSet<(usize, usize)>,
}
fn invalid(message: impl Into<String>) -> Issue {
    Issue::Invalid(message.into())
}
fn ty(dtype: Dtype, shape: &[Dim]) -> TensorType {
    TensorType {
        dtype,
        shape: shape.to_vec(),
    }
}

// Names from separate signatures must never compare equal by accident.
// Union symbolic dimensions and propagate fixed constraints in either direction.
#[derive(Default)]
struct Shapes {
    links: Names<Dim>,
    scope: usize,
}
impl Shapes {
    fn fresh(&mut self) -> usize {
        self.scope += 1;
        self.scope
    }
    fn root(&mut self, dim: &Dim) -> Dim {
        let mut result = dim;
        while let Dim::Symbol(s) = result
            && let Some(d) = self.links.get(s)
        {
            result = d;
        }
        let result = result.clone();
        if let Dim::Symbol(s) = dim
            && *dim != result
        {
            self.links.insert(s.clone(), result.clone());
        }
        result
    }
    fn unify(&mut self, a: &TensorType, b: &TensorType, except: Option<usize>) -> Outcome<()> {
        let mismatch = || {
            invalid(format!(
                "expected {a:?}, got {b:?}, match dtype, rank and dimensions"
            ))
        };
        if a.dtype != b.dtype || a.shape.len() != b.shape.len() {
            return Err(mismatch());
        }
        for (axis, (x, y)) in a.shape.iter().zip(&b.shape).enumerate() {
            if Some(axis) == except {
                continue;
            }
            let (x, y) = (self.root(x), self.root(y));
            if x == y {
                continue;
            }
            match (x, y) {
                (Dim::Symbol(s), d) | (d, Dim::Symbol(s)) => {
                    self.links.insert(s, d);
                }
                _ => return Err(mismatch()),
            }
        }
        Ok(())
    }
}
fn fresh(t: &TensorType, scope: usize) -> TensorType {
    let mut result = t.clone();
    for d in &mut result.shape {
        if let Dim::Symbol(s) = d {
            *s = format!("{scope}/{s}");
        }
    }
    result
}
impl Compiler<'_> {
    fn alloc(&mut self, t: TensorType) -> Register {
        let id = Register(self.plan.types.len());
        self.plan.types.push(t);
        id
    }
    fn lookup(&self, s: &Scope, o: &Operand) -> Option<TensorType> {
        if let Operand::Name(key) = o {
            return Some(self.plan.types[s.values[key].0].clone());
        }
        None
    }
    fn value(
        &mut self,
        s: &Scope,
        o: &Operand,
        expected: Option<&TensorType>,
    ) -> Outcome<Register> {
        let literal = match o {
            Operand::Name(key) => {
                let r = s.values[key];
                if let Some(t) = expected {
                    self.shapes
                        .unify(t, &self.plan.types[r.0], None)
                        .map_err(|e| e.at(key))?
                }
                return Ok(r);
            }
            Operand::Boolean(b) => Scalar::Boolean(*b),
            Operand::Number(n) => Scalar::Number(n.clone()),
            Operand::Text { literal } => Scalar::Text(literal.clone()),
        };
        let t = match (expected, literal.clone()) {
            (Some(t), _) => t.clone(),
            (None, Scalar::Boolean(_)) => ty(Dtype::Bool, &[]),
            (None, Scalar::Text(_)) => ty(Dtype::String, &[]),
            _ => {
                return Err(invalid(
                    "ambiguous numeric literal, supply a typed constant",
                ));
            }
        };
        if !t.shape.is_empty() || !t.dtype.accepts(&literal) {
            return Err(invalid(format!(
                "literal {literal:?} needs a compatible scalar, got {t:?}"
            )));
        }
        let r = self.alloc(t);
        self.plan.fills.push((r, literal));
        Ok(r)
    }
    fn control(&mut self, s: &Scope, o: &Operand, predicate: bool) -> Outcome<Register> {
        let t = self
            .lookup(s, o)
            .unwrap_or_else(|| ty(if predicate { Dtype::Bool } else { Dtype::Int64 }, &[]));
        use Dtype::*;
        let valid = if predicate {
            t.dtype == Bool
        } else {
            matches!(
                t.dtype,
                Int2 | Int4
                    | Int8
                    | Int16
                    | Int32
                    | Int64
                    | Uint2
                    | Uint4
                    | Uint8
                    | Uint16
                    | Uint32
                    | Uint64
            ) && !matches!(o,Operand::Number(n) if n.as_u64().is_none())
        };
        if !valid || t.shape.len() > 1 {
            return Err(invalid(format!(
                "expected a {} control scalar, got {o:?} of type {t:?}",
                if predicate {
                    "Boolean"
                } else {
                    "nonnegative integer"
                }
            )));
        }
        if !t.shape.is_empty() {
            self.shapes
                .unify(&ty(t.dtype, &[Dim::Fixed(1)]), &t, None)?
        }
        self.value(s, o, Some(&t))
    }
    fn signature(&self, id: ComponentIndex) -> Outcome<&Signature> {
        self.components[id.0].1.as_ref().map_err(Clone::clone)
    }
    fn invoke(&mut self, s: &mut Scope, op: &Invoke) -> Outcome<Instruction> {
        let component = s.components[&op.component];
        let sig = self.signature(component)?.clone();
        if let Some(port) = op.inputs.keys().find(|k| !sig.inputs.contains_key(*k)) {
            return Err(invalid(format!(
                "components.{}.inputs.{port}: bind only public input ports {:?}, remove this binding",
                op.component,
                sig.inputs.keys()
            )));
        }
        if sig
            .inputs
            .keys()
            .any(|k| !op.inputs.contains_key(k) && !sig.defaults.contains(k))
            || !sig.outputs.keys().eq(op.outputs.keys())
        {
            return Err(invalid(format!(
                "component {} must bind ordinary inputs {:?} except graph defaults {:?}, and all outputs {:?} exactly",
                op.component,
                sig.inputs.keys(),
                sig.defaults,
                sig.outputs.keys()
            )));
        }
        let scope = s
            .signatures
            .get(&op.component)
            .copied()
            .unwrap_or_else(|| self.shapes.fresh());
        let mut inputs = vec![];
        let mut outputs = vec![];
        for (k, t) in sig.inputs {
            inputs.push(
                op.inputs
                    .get(&k)
                    .map(|o| {
                        self.value(s, o, Some(&fresh(&t, scope)))
                            .map_err(|e| e.at(&format!("{}.inputs.{k}", op.component)))
                    })
                    .transpose()?,
            );
        }
        for (k, t) in sig.outputs {
            let r = self.alloc(fresh(&t, scope));
            s.values.insert(op.outputs[&k].clone(), r);
            outputs.push(r);
        }
        self.plan.components.insert(component);
        Ok(Instruction::Invoke {
            component,
            inputs,
            outputs,
        })
    }
    fn call(&mut self, s: &mut Scope, c: &Call) -> Outcome<Block> {
        let f = &self.doc.functions[&c.function];
        let mut local = Scope::default();
        let scope = self.shapes.fresh();
        for (k, t) in &f.inputs {
            let r = self.value(s, &c.inputs[k], Some(&fresh(t, scope)))?;
            local.values.insert(k.clone(), r);
        }
        for (k, t) in &f.outputs {
            let idx = s.outputs[&c.outputs[k]];
            self.shapes.unify(
                &fresh(&ty(t.dtype, &t.shape), scope),
                &self.plan.outputs[idx].1,
                None,
            )?;
            local.outputs.insert(k.clone(), idx);
        }
        for (k, formal) in &f.components {
            let key = match &c.components[k] {
                Binding::Name(n) | Binding::Bound { component: n, .. } => n,
            };
            let id = s.components[key];
            let sig = self.signature(id)?.clone();
            if formal.contract.is_none() && !sig.effects.is_empty() {
                return Err(invalid(format!(
                    "component {key} introduces effects {:?}, declare the matching host contract for {k}",
                    sig.effects
                )));
            }
            let actual = s
                .signatures
                .get(key)
                .copied()
                .unwrap_or_else(|| self.shapes.fresh());
            local.signatures.insert(k.clone(), actual);
            for (a, b) in [
                (&formal.inputs, &sig.inputs),
                (&formal.outputs, &sig.outputs),
            ] {
                if !a.keys().eq(b.keys()) {
                    return Err(invalid(format!(
                        "component {key} must match {k} ports {:?}, found {:?}",
                        a.keys(),
                        b.keys()
                    )));
                }
                for (port, t) in a {
                    self.shapes
                        .unify(&fresh(t, scope), &fresh(&b[port], actual), None)
                        .map_err(|e| e.at(&format!("{k}.{port}")))?;
                }
            }
            local.components.insert(k.clone(), id);
        }
        let block = self.block(&mut local, &f.body)?;
        for (k, t) in &f.returns {
            let r = local.values[&t.source];
            self.shapes
                .unify(&fresh(&t.r#type, scope), &self.plan.types[r.0], None)?;
            s.values.insert(c.returns[k].clone(), r);
        }
        Ok(block)
    }
    // A conditional call can constrain a captured dimension only on its
    // selected path. Give captured tensors local names, preserving equal
    // dimensions within this arm. Bind by reference when the path executes.
    fn capture<'i>(
        &mut self,
        s: &mut Scope,
        inputs: impl Iterator<Item = &'i Operand>,
        block: &mut Block,
    ) {
        let Some((start, scope)) = s.arm else { return };
        for input in inputs {
            let Operand::Name(key) = input else { continue };
            let source = s.values[key];
            if source.0 >= start {
                continue;
            }
            let mut t = self.plan.types[source.0].clone();
            for d in &mut t.shape {
                *d = self.shapes.root(d);
            }
            if t.shape.iter().any(|d| matches!(d, Dim::Symbol(_))) {
                let dest = self.alloc(fresh(&t, scope));
                block.push(Instruction::Bind { source, dest });
                s.values.insert(key.clone(), dest);
            }
        }
    }
    fn branch(&mut self, s: &mut Scope, b: &Branch) -> Outcome<Instruction> {
        let predicate = self.control(s, &b.when, true)?;
        let (mut left, mut right) = (s.clone(), s.clone());
        left.arm = Some((self.plan.types.len(), self.shapes.fresh()));
        let mut yes = self.block(&mut left, &b.then)?;
        self.capture(&mut left, b.results.values().map(|[x, _]| x), &mut yes);
        right.arm = Some((self.plan.types.len(), self.shapes.fresh()));
        let mut no = self.block(&mut right, &b.r#else)?;
        self.capture(&mut right, b.results.values().map(|[_, y]| y), &mut no);
        let mut results = vec![];
        for (key, [x, y]) in &b.results {
            let expected = self.lookup(&left, x).or_else(|| self.lookup(&right, y));
            let a = self.value(&left, x, expected.as_ref())?;
            let t = self.plan.types[a.0].clone();
            let other = self.value(&right, y, Some(&t))?;
            let r = self.alloc(t);
            s.values.insert(key.clone(), r);
            results.push((r, a, other));
        }
        Ok(Instruction::Branch {
            predicate,
            yes,
            no,
            results,
        })
    }
    fn repeat(&mut self, s: &mut Scope, l: &Loop) -> Outcome<Instruction> {
        let mut init = s.clone();
        let setup = self.block(&mut init, &l.setup)?;
        let limit = self.control(&init, &l.limit, false)?;
        let mut inner = init.clone();
        let mut pending = vec![];
        for (name, c) in &l.carry {
            let initial = self.value(&init, &c.initial, None)?;
            let mut t = self.plan.types[initial.0].clone();
            let bound = if let Some(b) = &c.bound {
                let d = t.shape.get_mut(b.axis).ok_or_else(|| {
                    invalid(format!(
                        "carry {name}: bound axis {} outside rank, select a valid axis",
                        b.axis
                    ))
                })?;
                *d = Dim::Symbol(format!("{}/extent", self.shapes.fresh()));
                Some((b.axis, self.control(&init, &b.max, false)?))
            } else {
                None
            };
            let dest = self.alloc(t);
            inner.values.insert(name.clone(), dest);
            pending.push((name, c, initial, dest, bound));
        }
        let condition = self.control(&inner, &l.r#while, true)?;
        let index = l.index.as_ref().map(|key| {
            let r = self.alloc(ty(Dtype::Int64, &[Dim::Fixed(1)]));
            inner.values.insert(key.clone(), r);
            r
        });
        let start = self.plan.types.len();
        let body = self.block(&mut inner, &l.body)?;
        let body_registers = start..self.plan.types.len();
        let mut carry = vec![];
        for (name, c, initial, dest, bound) in pending {
            let t = self.plan.types[dest.0].clone();
            let next = if let Some((axis, _)) = bound {
                let r = self.value(&inner, &c.next, None)?;
                self.shapes.unify(&t, &self.plan.types[r.0], Some(axis))?;
                r
            } else {
                self.value(&inner, &c.next, Some(&t))?
            };
            s.values.insert(name.clone(), dest);
            carry.push(CarryEdge {
                dest,
                initial,
                next,
                bound,
            });
        }
        Ok(Instruction::Loop {
            body_registers,
            local_symbols: vec![],
            setup,
            limit,
            condition,
            carry,
            index,
            body,
        })
    }
    fn block(&mut self, s: &mut Scope, steps: &[Step]) -> Outcome<Block> {
        let mut block = vec![];
        for (i, step) in steps.iter().enumerate() {
            let result = (|| {
                match step {
                    Step::Sequence(steps) => block.extend(self.block(s, steps)?),
                    Step::Call(c) => {
                        self.capture(s, c.inputs.values(), &mut block);
                        block.extend(self.call(s, c).map_err(|e| e.at(&c.function))?)
                    }
                    Step::Invoke(op) => {
                        self.capture(s, op.inputs.values(), &mut block);
                        block.push(self.invoke(s, op)?)
                    }
                    Step::Branch(b) => block.push(self.branch(s, b)?),
                    Step::Loop(l) => block.push(self.repeat(s, l)?),
                    Step::Emit(e) => {
                        let output = s.outputs[&e.output];
                        let t = self.plan.outputs[output].1.clone();
                        let value = e
                            .value
                            .as_ref()
                            .map(|o| {
                                if let Some(axis) = e.axis {
                                    self.append_axes.insert((output, axis));
                                    let r = self.value(s, o, None)?;
                                    self.shapes.unify(&t, &self.plan.types[r.0], Some(axis))?;
                                    Ok(r)
                                } else if e.mode == Mode::Replace && matches!(o, Operand::Name(_)) {
                                    let r = self.value(s, o, None)?;
                                    self.replacements.push((output, r));
                                    Ok(r)
                                } else {
                                    self.value(s, o, Some(&t))
                                }
                            })
                            .transpose()?;
                        block.push(Instruction::Emit {
                            output,
                            mode: e.mode,
                            value,
                            axis: e.axis,
                            parameters: e.parameters.clone(),
                        });
                    }
                }
                Ok(())
            })();
            result.map_err(|e: Issue| e.at(&format!("body[{i}]")))?;
        }
        Ok(block)
    }
}
pub(super) fn compile(
    doc: &Document,
    p: &Program,
    indices: &Names<ComponentIndex>,
    components: &[(String, Outcome<Signature>)],
) -> Outcome<TypedPlan> {
    let mut c = Compiler {
        doc,
        components,
        plan: TypedPlan::default(),
        shapes: Shapes::default(),
        replacements: vec![],
        append_axes: BTreeSet::new(),
    };
    let mut s = Scope {
        components: indices.clone(),
        ..Scope::default()
    };
    for (k, t) in &p.inputs {
        let r = c.alloc(fresh(&ty(t.dtype, &t.shape), 0));
        c.plan.inputs.insert(k.clone(), r);
        s.values.insert(k.clone(), r);
        if let Some(flag) = &t.present_as {
            let r = c.alloc(ty(Dtype::Bool, &[]));
            s.values.insert(flag.clone(), r);
            c.plan.presence.insert(k.clone(), r);
        }
    }
    for (k, t) in &p.constants {
        let r = c.alloc(fresh(&ty(t.dtype, &t.shape), 0));
        s.values.insert(k.clone(), r);
        c.plan.fills.push((r, t.fill.clone()));
    }
    for (k, t) in &p.outputs {
        s.outputs.insert(k.clone(), c.plan.outputs.len());
        c.plan
            .outputs
            .push((k.clone(), fresh(&ty(t.dtype, &t.shape), 0)));
    }
    c.plan.body = c.block(&mut s, &p.body)?;
    // A replacement can seed an append with an empty value. Only the final
    // accumulated extent must match the materialized result on growth axes.
    for (index, r) in c.replacements {
        let (key, t) = &c.plan.outputs[index];
        let mut actual = c.plan.types[r.0].clone();
        for (axis, (d, declared)) in actual.shape.iter_mut().zip(&t.shape).enumerate() {
            if c.append_axes.contains(&(index, axis)) {
                *d = declared.clone();
            }
        }
        c.shapes
            .unify(t, &actual, None)
            .map_err(|e| e.at(&format!("outputs.{key}")))?;
    }
    for t in c
        .plan
        .types
        .iter_mut()
        .chain(c.plan.outputs.iter_mut().map(|(_, t)| t))
    {
        for d in &mut t.shape {
            *d = c.shapes.root(d);
        }
    }
    // Equality is scoped to a dynamic invocation. Find dimensions introduced
    // inside each loop body after unification, retaining all caller dimensions.
    let mut first = Names::new();
    for (i, t) in c.plan.types.iter().enumerate() {
        for d in &t.shape {
            if let Dim::Symbol(key) = d {
                first.entry(key.clone()).or_insert(i);
            }
        }
    }
    for (_, t) in &c.plan.outputs {
        for d in &t.shape {
            if let Dim::Symbol(key) = d {
                first.remove(key);
            }
        }
    }
    let mut introduced = vec![vec![]; c.plan.types.len()];
    for (key, i) in first {
        introduced[i].push(key);
    }
    bind_symbols(&mut c.plan.body, &introduced);
    Ok(c.plan)
}

fn bind_symbols(block: &mut Block, introduced: &[Vec<String>]) {
    for instruction in block {
        match instruction {
            Instruction::Loop {
                body_registers,
                local_symbols,
                setup,
                body,
                ..
            } => {
                *local_symbols = introduced[body_registers.clone()]
                    .iter()
                    .flatten()
                    .cloned()
                    .collect();
                bind_symbols(setup, introduced);
                bind_symbols(body, introduced);
            }
            Instruction::Branch { yes, no, .. } => {
                bind_symbols(yes, introduced);
                bind_symbols(no, introduced);
            }
            _ => {}
        }
    }
}

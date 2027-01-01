//! Source-neutral authoring of v3 declarations. Handles are local to the
//! issuing scope. Only ordinary wire types survive document construction.
use super::{check::error, *};
use crate::MetadataError;
use std::{collections::BTreeSet, sync::Arc};
type Result<T> = std::result::Result<T, MetadataError>;

fn insert<T>(map: &mut Names<T>, kind: &str, key: &str, value: T) -> Result<()> {
    use std::collections::btree_map::Entry;
    match map.entry(key.into()) {
        Entry::Vacant(slot) => {
            slot.insert(value);
            Ok(())
        }
        Entry::Occupied(_) => Err(error(format!(
            "duplicate {kind} {key:?}, choose a unique name"
        ))),
    }
}

#[derive(Clone, Debug)]
pub struct ComponentRef {
    owner: Arc<()>,
    key: String,
}

#[derive(Clone, Debug)]
pub struct Value {
    scope: Arc<()>,
    name: String,
}

pub struct DocumentBuilder {
    owner: Arc<()>,
    doc: Document,
}
impl Default for DocumentBuilder {
    fn default() -> Self {
        Self {
            owner: Arc::new(()),
            doc: Document {
                schema_version: Revision::V3,
                default: None,
                programs: Names::new(),
                components: Names::new(),
                functions: Names::new(),
                state: Names::new(),
                groups: Names::new(),
                interfaces: Names::new(),
                extensions: Names::new(),
            },
        }
    }
}
impl DocumentBuilder {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn graph(&mut self, key: &str, path: &str) -> Result<ComponentRef> {
        self.component(
            key,
            Component::Graph {
                graph: path.into(),
                slots: Names::new(),
            },
        )
    }
    pub fn component(&mut self, key: &str, component: Component) -> Result<ComponentRef> {
        insert(&mut self.doc.components, "component", key, component)?;
        Ok(ComponentRef {
            owner: self.owner.clone(),
            key: key.into(),
        })
    }
    pub fn slot(&mut self, key: &str, slot: Slot) -> Result<()> {
        insert(&mut self.doc.state, "slot", key, slot)
    }
    /// Function formals have a private component namespace. Returned values
    /// are distinct from the outputs forwarded to the enclosing program.
    pub fn define(
        &mut self,
        key: &str,
        components: Names<Formal>,
        inputs: Names<TensorType>,
        build: impl FnOnce(
            &mut Body,
            &Names<ComponentRef>,
            &Names<Value>,
        ) -> Result<Names<(TensorType, Value)>>,
    ) -> Result<()> {
        let owner = Arc::new(());
        let formals = components
            .keys()
            .map(|name| {
                (
                    name.clone(),
                    ComponentRef {
                        owner: owner.clone(),
                        key: name.clone(),
                    },
                )
            })
            .collect();
        let mut body = Body::new(&owner, &self.doc.functions, key);
        let args = inputs
            .keys()
            .map(|name| Ok((name.clone(), body.named(name)?)))
            .collect::<Result<_>>()?;
        let private = build(&mut body, &formals, &args)
            .map_err(|e| error(format!("functions.{key}: {e}")))?;
        if !body.inputs.is_empty() || !body.constants.is_empty() {
            return Err(error(format!(
                "functions.{key}: supply parameters as formal inputs"
            )));
        }
        let mut returns = Names::new();
        for (name, (ty, value)) in private {
            body.read(&value)?;
            returns.insert(
                name,
                Return {
                    source: value.name,
                    r#type: ty,
                },
            );
        }
        self.function(
            key,
            Function {
                components,
                inputs,
                outputs: body.outputs,
                returns,
                body: body.steps,
            },
        )
    }
    pub fn function(&mut self, key: &str, body: Function) -> Result<()> {
        insert(&mut self.doc.functions, "function", key, body)
    }
    pub fn interface(&mut self, key: &str, view: Interface) -> Result<()> {
        insert(&mut self.doc.interfaces, "interface", key, view)
    }
    /// Forward every public input under its original name. Keep the output
    /// selection explicit so that private intermediates stay private.
    pub fn project_all_inputs<'a>(
        &mut self,
        key: &str,
        program: &str,
        outputs: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) -> Result<()> {
        let names = self
            .doc
            .programs
            .get(program)
            .ok_or_else(|| {
                error(format!(
                    "programs.{program}: declare the program before projecting its inputs"
                ))
            })?
            .inputs
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        self.project(
            key,
            program,
            names.iter().map(|s| (s.as_str(), s.as_str())),
            outputs,
        )
    }
    pub fn project<'a, 'b>(
        &mut self,
        key: &str,
        program: &str,
        inputs: impl IntoIterator<Item = (&'a str, &'a str)>,
        outputs: impl IntoIterator<Item = (&'b str, &'b str)>,
    ) -> Result<()> {
        fn ports<'a>(
            bindings: impl IntoIterator<Item = (&'a str, &'a str)>,
        ) -> Result<Names<String>> {
            let mut ports = Names::new();
            for (alias, target) in bindings {
                insert(&mut ports, "alias", alias, target.to_owned())?;
            }
            Ok(ports)
        }
        self.interface(
            key,
            Interface {
                program: Some(program.into()),
                programs: None,
                inputs: Some(ports(inputs)?),
                outputs: Some(ports(outputs)?),
                contract: None,
                parameters: None,
                requirement: Requirement::Optional,
            },
        )
    }
    pub fn default_program(&mut self, key: &str) -> Result<()> {
        if self.doc.default.is_some() {
            return Err(error("choose only one default program"));
        }
        self.doc.default = Some(key.into());
        Ok(())
    }
    pub fn program(
        &mut self,
        key: &str,
        build: impl FnOnce(&mut Body) -> Result<()>,
    ) -> Result<()> {
        if self.doc.programs.contains_key(key) {
            return Err(error(format!(
                "duplicate program {key}, choose a unique name"
            )));
        }
        let mut body = Body::new(&self.owner, &self.doc.functions, key);
        build(&mut body).map_err(|e| error(format!("programs.{key}: {e}")))?;
        let p = Program {
            inputs: body.inputs,
            outputs: body.outputs,
            constants: body.constants,
            publication: Publication::CommitOnly,
            body: body.steps,
        };
        insert(&mut self.doc.programs, "program", key, p)
    }
    /// Unchecked declaration for composition before final document checking.
    pub fn into_document(self) -> Document {
        self.doc
    }
    pub fn finish(self, limits: Limits) -> Result<CheckedDocument> {
        self.doc.check(limits)
    }
}

/// Program inputs and outputs are declared at the root. A child can read
/// outer values but only explicit control-flow results cross its boundary.
pub struct Body<'a> {
    owner: &'a Arc<()>,
    functions: &'a Names<Function>,
    path: String,
    scope: Arc<()>,
    ancestors: Vec<Arc<()>>,
    names: BTreeSet<String>,
    serial: usize,
    steps: Vec<Step>,
    inputs: Names<Input>,
    outputs: Names<Output>,
    constants: Names<Constant>,
}
impl<'a> Body<'a> {
    fn new(owner: &'a Arc<()>, functions: &'a Names<Function>, key: &str) -> Self {
        Self {
            owner,
            functions,
            path: key.into(),
            scope: Arc::new(()),
            ancestors: vec![],
            names: BTreeSet::new(),
            serial: 0,
            steps: vec![],
            inputs: Names::new(),
            outputs: Names::new(),
            constants: Names::new(),
        }
    }
    fn child(&self, kind: &str) -> Self {
        let mut child = Self::new(self.owner, self.functions, &format!("{}.{kind}", self.path));
        child.ancestors = self.ancestors.clone();
        child.ancestors.push(self.scope.clone());
        child.names = self.names.clone();
        child.serial = self.serial;
        child
    }
    fn root(&self) -> Result<()> {
        if self.ancestors.is_empty() {
            Ok(())
        } else {
            Err(error(format!(
                "{}: declare public ports and constants on the program",
                self.path
            )))
        }
    }
    fn named(&mut self, name: &str) -> Result<Value> {
        self.root()?;
        if !self.steps.is_empty() {
            return Err(error(
                "declare named inputs and constants before the first step",
            ));
        }
        if !self.names.insert(name.into()) {
            return Err(error(format!("duplicate input or constant {name:?}")));
        }
        Ok(Value {
            scope: self.scope.clone(),
            name: name.into(),
        })
    }
    fn fresh(&mut self) -> Value {
        loop {
            let name = format!("result_{}", self.serial);
            self.serial += 1;
            if self.names.insert(name.clone()) {
                return Value {
                    scope: self.scope.clone(),
                    name,
                };
            }
        }
    }
    fn read(&self, v: &Value) -> Result<Operand> {
        if !Arc::ptr_eq(&v.scope, &self.scope)
            && !self.ancestors.iter().any(|s| Arc::ptr_eq(s, &v.scope))
        {
            return Err(error(format!(
                "{}: foreign or escaped value {}, pass an input or return a branch result or carry",
                self.path, v.name
            )));
        }
        Ok(Operand::Name(v.name.clone()))
    }
    fn key(&self, c: &ComponentRef) -> Result<String> {
        if !Arc::ptr_eq(self.owner, &c.owner) {
            return Err(error(format!(
                "{}: register component {} in this document",
                self.path, c.key
            )));
        }
        Ok(c.key.clone())
    }
    pub fn input(&mut self, name: &str, ty: TensorType) -> Result<Value> {
        self.input_spec(
            name,
            Input {
                dtype: ty.dtype,
                shape: ty.shape,
                default: None,
                present_as: None,
            },
        )
    }
    pub fn input_spec(&mut self, name: &str, spec: Input) -> Result<Value> {
        let v = self.named(name)?;
        if let Some(flag) = &spec.present_as {
            self.named(flag)?;
        }
        insert(&mut self.inputs, "input", name, spec)?;
        Ok(v)
    }
    /// Return the input and its request-local presence flag together.
    pub fn optional_input(
        &mut self,
        name: &str,
        ty: TensorType,
        flag: &str,
    ) -> Result<(Value, Value)> {
        let input = self.input_spec(
            name,
            Input {
                dtype: ty.dtype,
                shape: ty.shape,
                default: None,
                present_as: Some(flag.into()),
            },
        )?;
        Ok((
            input,
            Value {
                scope: self.scope.clone(),
                name: flag.into(),
            },
        ))
    }
    pub fn constant(&mut self, name: &str, spec: Constant) -> Result<Value> {
        let v = self.named(name)?;
        insert(&mut self.constants, "constant", name, spec)?;
        Ok(v)
    }
    pub fn output(&mut self, name: &str, spec: Output) -> Result<()> {
        self.root()?;
        insert(&mut self.outputs, "output", name, spec)
    }

    fn operands(&self, inputs: Names<Value>) -> Result<Names<Operand>> {
        inputs
            .into_iter()
            .map(|(k, v)| {
                self.read(&v)
                    .map(|op| (k.clone(), op))
                    .map_err(|e| error(format!("input {k}: {e}")))
            })
            .collect()
    }
    fn results(&mut self, keys: impl IntoIterator<Item = String>) -> Result<Names<Value>> {
        let mut result = Names::new();
        for name in keys {
            insert(&mut result, "result port", &name, self.fresh())?;
        }
        Ok(result)
    }
    pub fn invoke(
        &mut self,
        component: &ComponentRef,
        inputs: Names<Value>,
        outputs: impl IntoIterator<Item = String>,
    ) -> Result<Names<Value>> {
        let component = self.key(component)?;
        let inputs = self
            .operands(inputs)
            .map_err(|e| error(format!("component {component}: {e}")))?;
        let values = self.results(outputs)?;
        self.steps.push(Step::Invoke(Invoke {
            component,
            inputs,
            outputs: local_names(&values),
        }));
        Ok(values)
    }
    /// Calls forward public outputs separately from private returns.
    pub fn call(
        &mut self,
        function: &str,
        components: Names<ComponentRef>,
        inputs: Names<Value>,
        outputs: Names<String>,
    ) -> Result<Names<Value>> {
        let def = self.functions.get(function).ok_or_else(|| {
            error(format!(
                "{}: register function {function} before calling it",
                self.path
            ))
        })?;
        let components = components
            .into_iter()
            .map(|(k, c)| Ok((k, Binding::Name(self.key(&c)?))))
            .collect::<Result<_>>()?;
        let inputs = self.operands(inputs)?;
        let returns = self.results(def.returns.keys().cloned())?;
        self.steps.push(Step::Call(Call {
            function: function.into(),
            components,
            inputs,
            outputs,
            returns: local_names(&returns),
        }));
        Ok(returns)
    }
    pub fn emit(
        &mut self,
        output: &str,
        value: &Value,
        mode: Mode,
        axis: Option<usize>,
    ) -> Result<()> {
        let value = Some(self.read(value)?);
        self.steps.push(Step::Emit(Emit {
            output: output.into(),
            value,
            mode,
            axis,
            parameters: None,
        }));
        Ok(())
    }
    /// An explicit sequence shares the surrounding scope.
    pub fn sequence<T>(&mut self, build: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let start = self.steps.len();
        let result = build(self)?;
        let steps = self.steps.split_off(start);
        self.steps.push(Step::Sequence(steps));
        Ok(result)
    }
    pub fn branch(
        &mut self,
        when: &Value,
        yes: impl FnOnce(&mut Body) -> Result<Names<Value>>,
        no: impl FnOnce(&mut Body) -> Result<Names<Value>>,
    ) -> Result<Names<Value>> {
        let when = self.read(when)?;
        let mut left = self.child("then");
        let yes = yes(&mut left)?;
        let mut right = self.child("else");
        let no = no(&mut right)?;
        if !yes.keys().eq(no.keys()) {
            return Err(error(format!(
                "{}: provide the same results in both branch arms, got {:?} and {:?}",
                self.path,
                yes.keys(),
                no.keys()
            )));
        }
        let mut results = Names::new();
        let mut values = Names::new();
        for (name, v) in yes {
            let pair = [left.read(&v)?, right.read(&no[&name])?];
            let fresh = self.fresh();
            results.insert(fresh.name.clone(), pair);
            values.insert(name, fresh);
        }
        self.steps.push(Step::Branch(Branch {
            when,
            then: left.steps,
            r#else: right.steps,
            results,
        }));
        Ok(values)
    }
    pub fn repeat(
        &mut self,
        limit: &Value,
        condition: &Value,
        initial: Names<Value>,
        body: impl FnOnce(&mut Body, &Names<Value>) -> Result<Names<Value>>,
    ) -> Result<Names<Value>> {
        self.build_loop(limit, condition, initial, |inner, locals| {
            Ok((None, body(inner, locals)?))
        })
    }

    /// Bind a zero-based INT64[1] index only within the loop body.
    pub fn repeat_indexed(
        &mut self,
        limit: &Value,
        condition: &Value,
        initial: Names<Value>,
        body: impl FnOnce(&mut Body, &Names<Value>, &Value) -> Result<Names<Value>>,
    ) -> Result<Names<Value>> {
        self.build_loop(limit, condition, initial, |inner, locals| {
            let index = inner.fresh();
            let next = body(inner, locals, &index)?;
            Ok((Some(index.name), next))
        })
    }

    fn build_loop(
        &mut self,
        limit: &Value,
        condition: &Value,
        initial: Names<Value>,
        body: impl FnOnce(&mut Body, &Names<Value>) -> Result<(Option<String>, Names<Value>)>,
    ) -> Result<Names<Value>> {
        let limit = self.read(limit)?;
        let condition = self.read(condition)?;
        let initial = self.operands(initial)?;
        let mut inner = self.child("loop");
        let locals = inner.results(initial.keys().cloned())?;
        let (index, next) = body(&mut inner, &locals)?;
        if !initial.keys().eq(next.keys()) {
            return Err(error(format!(
                "{}: provide one next value per loop carry",
                self.path
            )));
        }
        let mut carry = Names::new();
        let mut values = Names::new();
        for (name, initial) in initial {
            let key = locals[&name].name.clone();
            carry.insert(
                key.clone(),
                Carry {
                    initial,
                    next: inner.read(&next[&name])?,
                    bound: None,
                },
            );
            values.insert(
                name,
                Value {
                    scope: self.scope.clone(),
                    name: key,
                },
            );
        }
        self.names.extend(values.values().map(|v| v.name.clone()));
        self.serial = inner.serial;
        self.steps.push(Step::Loop(Loop {
            setup: vec![],
            limit,
            r#while: condition,
            index,
            carry,
            body: inner.steps,
        }));
        Ok(values)
    }
}
fn local_names(values: &Names<Value>) -> Names<String> {
    values
        .iter()
        .map(|(k, v)| (k.clone(), v.name.clone()))
        .collect()
}

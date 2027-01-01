//! Lower closed, pure V3 tensor programs into a single plugin partition.
//! Only literal control is evaluated here. A data-dependent decision,
//! publication inside the loop, or partial provider claim declines the plan.
use super::*;
use nxrt_ir::{DeviceId, DeviceType, Graph, Node, NodeId, ValueId, WeightRef};
use nxrt_session::{PluginExecutionProvider, SessionResources};
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

pub(super) struct Compiler<'a> {
    pub sources: &'a BTreeMap<ComponentIndex, &'a Graph>,
    pub weights: Arc<nxrt_loader::WeightStore>,
    pub resources: &'a SessionResources,
    pub provider: Arc<PluginExecutionProvider>,
}

// Bound expansion independently of the logical run budget. A miss keeps
// the original loop, including arbitrary trip counts.
const MAX_EXPANSION: usize = 1024;

pub(super) struct Builder<'a> {
    pub(super) graph: Graph,
    plan: &'a TypedPlan,
    sources: &'a BTreeMap<ComponentIndex, &'a Graph>,
    registers: Vec<Option<ValueId>>,
    constants: HashMap<(usize, ValueId), ValueId>,
    pub(super) feeds: Vec<(String, Register)>,
    outputs: Vec<Option<ValueId>>,
    calls: BTreeMap<ComponentIndex, usize>,
    pub(super) instructions: usize,
    pub(super) bytes: usize,
}
pub(super) fn candidate(g: &Graph) -> bool {
    g.num_nodes() <= MAX_EXPANSION && g.num_values() <= MAX_EXPANSION * 8
}

impl Builder<'_> {
    fn tick(&mut self) -> Option<()> {
        self.instructions += 1;
        (self.instructions <= MAX_EXPANSION).then_some(())
    }
    fn literal(&self, r: Register) -> Option<&Scalar> {
        self.plan
            .fills
            .iter()
            .find(|(id, _)| *id == r)
            .map(|(_, v)| v)
    }
    fn block(&mut self, ops: &Block, in_loop: bool) -> Option<()> {
        for op in ops {
            self.tick()?;
            match op {
                Instruction::Invoke {
                    component,
                    inputs,
                    outputs,
                } => self.invoke(*component, inputs, outputs)?,
                Instruction::Bind { source, dest } => {
                    self.registers[dest.0] = Some(self.registers[source.0]?)
                }
                Instruction::Branch {
                    predicate,
                    yes,
                    no,
                    results,
                } => {
                    let Scalar::Boolean(left) = *self.literal(*predicate)? else {
                        return None;
                    };
                    self.block(if left { yes } else { no }, in_loop)?;
                    for (dest, a, b) in results {
                        self.registers[dest.0] =
                            Some(self.registers[if left { a.0 } else { b.0 }]?);
                    }
                }
                Instruction::Loop {
                    limit,
                    condition,
                    setup,
                    carry,
                    body,
                    index: None,
                    ..
                } => {
                    self.block(setup, true)?;
                    let Scalar::Number(n) = self.literal(*limit)? else {
                        return None;
                    };
                    let n = usize::try_from(n.as_u64()?).ok()?;
                    let Scalar::Boolean(active) = *self.literal(*condition)? else {
                        return None;
                    };
                    if !active || n > MAX_EXPANSION || carry.iter().any(|c| c.bound.is_some()) {
                        return None;
                    }
                    for edge in carry {
                        self.registers[edge.dest.0] = Some(self.registers[edge.initial.0]?);
                    }
                    {
                        let mut pending = Vec::with_capacity(carry.len());
                        for _ in 0..n {
                            self.tick()?;
                            self.block(body, true)?;
                            for edge in carry {
                                pending.push((edge.dest, self.registers[edge.next.0]?));
                            }
                            for (dest, v) in pending.drain(..) {
                                self.registers[dest.0] = Some(v);
                            }
                        }
                    }
                }
                Instruction::Emit {
                    mode: Mode::Replace,
                    value: Some(r),
                    output,
                    axis: None,
                    parameters: None,
                } if !in_loop => {
                    if self.outputs[*output]
                        .replace(self.registers[r.0]?)
                        .is_some()
                    {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        Some(())
    }
    fn invoke(
        &mut self,
        id: ComponentIndex,
        inputs: &[Option<Register>],
        outputs: &[Register],
    ) -> Option<()> {
        let source = self.sources.get(&id)?;
        if source.num_nodes() > MAX_EXPANSION - self.graph.num_nodes()
            || source.num_values() > MAX_EXPANSION * 8 - self.graph.num_values()
            || !source.subgraphs().is_empty()
            || !source.sparse_initializers().is_empty()
        {
            return None;
        }
        let version = source.opset_import("")?;
        if self.graph.opset_import("").is_some_and(|v| v != version) {
            return None;
        }
        self.graph.set_opset_import("", version);
        let mut map = HashMap::new();
        let mut ordered = source
            .inputs()
            .iter()
            .map(|&v| Some((source.value(v).name.as_deref()?, v)))
            .collect::<Option<Vec<_>>>()?;
        ordered.sort_unstable();
        if inputs.len() != ordered.len() || outputs.len() != source.outputs().len() {
            return None;
        }
        for (r, (_, v)) in inputs.iter().zip(ordered) {
            if source.is_initializer(v) {
                return None;
            }
            let reg = (*r)?;
            let actual = self.registers[reg.0]?;
            let a = self.graph.value(actual);
            let b = source.value(v);
            if a.tensor_dtype() != b.tensor_dtype() || a.tensor_shape() != b.tensor_shape() {
                return None;
            }
            map.insert(v, actual);
        }
        for (&v, weight) in source.initializers() {
            let (WeightRef::Inline(_) | WeightRef::External { .. }) = weight else {
                return None;
            };
            let value = source.value(v);
            let dtype = value.tensor_dtype()?;
            let shape = nxrt_ir::as_static_shape(value.tensor_shape()?)?;
            let target = *self.constants.entry((id.0, v)).or_insert_with(|| {
                let r = self.graph.create_named_value(
                    format!("w{}_{}", id.0, v.0),
                    dtype,
                    nxrt_ir::static_shape(shape),
                );
                self.graph.set_initializer(r, weight.clone());
                r
            });
            map.insert(v, target);
        }
        for node in source.topological_order().ok()? {
            let op = source.node(node);
            // Limit graph composition to deterministic standard tensor operators.
            if !op.is_default_domain()
                || !op.overload.is_empty()
                || !matches!(
                    op.op_type.as_str(),
                    "Add"
                        | "Sub"
                        | "Mul"
                        | "Div"
                        | "MatMul"
                        | "Gemm"
                        | "Relu"
                        | "Sigmoid"
                        | "Tanh"
                        | "Neg"
                        | "Abs"
                        | "Sqrt"
                        | "Exp"
                        | "Log"
                        | "Identity"
                        | "Transpose"
                        | "Reshape"
                        | "ReduceSum"
                        | "ReduceMean"
                        | "Softmax"
                        | "Conv"
                        | "Clip"
                )
            {
                return None;
            }
            let args = op
                .inputs()
                .iter()
                .map(|v| match v {
                    None => Some(None),
                    Some(v) => Some(Some(*map.get(v)?)),
                })
                .collect::<Option<Vec<_>>>()?;
            let mut dest = Vec::new();
            for v in op.outputs() {
                let v = (*v)?;
                let ty = source.value(v);
                let shape = nxrt_ir::as_static_shape(ty.tensor_shape()?)?;
                let new = self.graph.create_named_value(
                    format!("t{}", self.graph.num_values()),
                    ty.tensor_dtype()?,
                    nxrt_ir::static_shape(shape),
                );
                map.insert(v, new);
                dest.push(new);
            }
            let mut n = Node::new(NodeId(0), op.op_type.clone(), args, dest);
            n.attributes = op.attributes.clone();
            n.version = op.version;
            self.graph.insert_node(n);
        }
        let mut ordered = source
            .outputs()
            .iter()
            .map(|&v| Some((source.value(v).name.as_deref()?, v)))
            .collect::<Option<Vec<_>>>()?;
        ordered.sort_unstable();
        for (r, (_, v)) in outputs.iter().zip(ordered) {
            let actual = *map.get(&v)?;
            let t = self.graph.value(actual);
            let shape = nxrt_ir::as_static_shape(t.tensor_shape()?)?;
            if tensor_type(t.tensor_dtype()?, t.tensor_shape()?).ok()? != self.plan.types[r.0] {
                return None;
            }
            self.bytes = self
                .bytes
                .checked_add(nxrt_ir::checked_expected_bytes(t.tensor_dtype()?, &shape)?)?;
            self.registers[r.0] = Some(actual);
        }
        *self.calls.entry(id).or_default() += 1;
        Some(())
    }
}

impl<'a> Builder<'a> {
    pub(super) fn lower(
        plan: &'a TypedPlan,
        sources: &'a BTreeMap<ComponentIndex, &'a Graph>,
    ) -> Option<Self> {
        if plan
            .types
            .iter()
            .any(|t| t.shape.iter().any(|d| !matches!(d, Dim::Fixed(_))))
            || plan.outputs.is_empty()
            || !plan.presence.is_empty()
            || plan.types.len() > MAX_EXPANSION * 8
        {
            return None;
        }
        let mut b = Self {
            graph: Graph::new(),
            plan,
            sources,
            registers: vec![None; plan.types.len()],
            constants: HashMap::new(),
            feeds: vec![],
            outputs: vec![None; plan.outputs.len()],
            calls: BTreeMap::new(),
            instructions: 0,
            bytes: 0,
        };
        for &reg in plan.inputs.values() {
            let ty = &plan.types[reg.0];
            let shape = ty
                .shape
                .iter()
                .map(|d| {
                    if let Dim::Fixed(n) = d {
                        usize::try_from(*n).ok()
                    } else {
                        None
                    }
                })
                .collect::<Option<Vec<_>>>()?;
            let dtype = match ty.dtype {
                Dtype::Float32 => DataType::Float32,
                Dtype::Float16 => DataType::Float16,
                _ => return None,
            };
            let name = format!("in{}", reg.0);
            let v = b
                .graph
                .create_named_value(name.clone(), dtype, nxrt_ir::static_shape(shape));
            b.graph.add_input(v);
            b.feeds.push((name, reg));
            b.registers[reg.0] = Some(v);
        }
        b.block(&plan.body, false)?;
        // Never introduce a new provider-visible input on an untaken branch.
        if b.calls.values().sum::<usize>() < 2
            || b.graph.inputs().iter().any(|v| b.graph.uses(*v).is_empty())
        {
            return None;
        }
        for v in &b.outputs {
            let v = (*v)?;
            if b.graph.outputs().contains(&v) || b.graph.value(v).producer().is_none() {
                return None;
            }
            b.graph.add_output(v);
        }
        Some(b)
    }
}

impl DeviceCompiler for Compiler<'_> {
    fn compile(
        &self,
        plan: &TypedPlan,
        ops: &BTreeMap<ComponentIndex, u64>,
    ) -> Result<Option<Box<dyn DeviceExecutable>>> {
        let kind = self.provider.spec().device_type();
        if kind == DeviceType::Cpu
            || self.provider.spec().contract().allows_cpu_fallback()
            || ops.keys().ne(self.sources.keys())
            || ops.iter().any(|(id, op)| *op != id.0 as u64)
        {
            return Ok(None);
        }
        let Some(b) = Builder::lower(plan, self.sources) else {
            return Ok(None);
        };
        let session = self
            .resources
            .clone()
            .with_providers(nxrt_session::ExecutionProviderOrder::new(
                self.provider.clone(),
            ))
            .builder()
            .model_graph(b.graph, self.weights.clone())
            .build()?;
        let Some(native) = session.whole_native_graph() else {
            return Ok(None);
        };
        if session.execution_provider_fallback_report().is_some()
            || native.num_nodes() != 1
            || !native
                .nodes()
                .values()
                .all(nxrt_session::plugin_interop::is_plugin_fused_node)
        {
            tracing::debug!(
                nodes = native.num_nodes(),
                "whole program needs a single complete plugin kernel"
            );
            return Ok(None);
        }
        Ok(Some(Box::new(Executable {
            session: Mutex::new(session),
            device: DeviceId::new(kind, 0),
            feeds: b.feeds,
            calls: b.calls,
            bytes: b.bytes,
            instructions: b.instructions,
        })))
    }
}
struct Executable {
    session: Mutex<InferenceSession>,
    device: DeviceId,
    feeds: Vec<(String, Register)>,
    calls: BTreeMap<ComponentIndex, usize>,
    instructions: usize,
    bytes: usize,
}
impl DeviceExecutable for Executable {
    fn device(&self) -> DeviceId {
        self.device
    }
    fn output_device(&self) -> DeviceId {
        DeviceId::cpu()
    }
    fn accepts(&self, regs: &[Option<Arc<Tensor>>]) -> bool {
        self.feeds.iter().all(|(_, r)| {
            regs[r.0]
                .as_ref()
                .is_some_and(|t| t.device().is_host_accessible())
        })
    }
    fn run(
        &self,
        regs: &[Option<Arc<Tensor>>],
        remaining: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<DeviceResult> {
        ensure!(
            remaining.instructions >= self.instructions,
            "plugin program needs {} instructions, increase the instruction budget",
            self.instructions
        );
        ensure!(
            remaining.bytes >= self.bytes,
            "plugin program needs {} logical bytes, increase the byte budget",
            self.bytes
        );
        let feeds = self
            .feeds
            .iter()
            .map(|(name, r)| {
                Ok((
                    name.as_str(),
                    regs[r.0]
                        .as_deref()
                        .context("missing device program input")?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut session = self.session.lock().map_err(|_| {
            anyhow::anyhow!("plugin program was interrupted, prepare the program again")
        })?;
        ensure!(!cancelled(), "program cancelled before plugin submission");
        let _span = nxrt_tracer::prof_span!("v3.device.graph");
        let outputs = session.run(&feeds)?;
        Ok(DeviceResult {
            outputs: outputs.into_iter().map(Arc::new).collect(),
            calls: self.calls.clone(),
            instructions: self.instructions,
            bytes: self.bytes,
        })
    }
}

impl ProgramRuntime {
    pub(super) fn compile_plugin_program(
        &mut self,
        key: &str,
        sources: &Names<(Graph, Arc<nxrt_loader::WeightStore>)>,
        resources: &SessionResources,
    ) -> Result<bool> {
        let plan = self.resolved.program(key)?;
        let program = &self.resolved.declaration().document().programs[key];
        if program.publication != Publication::CommitOnly
            || program
                .outputs
                .values()
                .any(|o| o.optional || o.family != Family::Materialized)
        {
            return Ok(false);
        }
        let mut weights = None;
        let mut selected = BTreeMap::new();
        let mut provider: Option<Arc<PluginExecutionProvider>> = None;
        for &id in &plan.components {
            let Some(Bound {
                target: Target::Tensor(_),
                key,
                ..
            }) = &self.bindings[id.0]
            else {
                return Ok(false);
            };
            let Some((source, store)) = sources.get(key) else {
                return Ok(false);
            };
            let Some(owner) = self.placements.get(key).and_then(|p| p.program_plugin()) else {
                return Ok(false);
            };
            if provider.get_or_insert_with(|| owner.clone()).spec() != owner.spec() {
                return Ok(false);
            }
            if source
                .initializers()
                .values()
                .any(|w| matches!(w, WeightRef::External { .. }))
                && !Arc::ptr_eq(weights.get_or_insert_with(|| store.clone()), store)
            {
                return Ok(false);
            }
            selected.insert(id, source);
        }
        let Some(provider) = provider else {
            return Ok(false);
        };
        let ops = selected.keys().map(|id| (*id, id.0 as u64)).collect();
        let compiler = Compiler {
            sources: &selected,
            weights: weights.unwrap_or_default(),
            resources,
            provider,
        };
        let Some(exe) = compiler.compile(plan, &ops)? else {
            return Ok(false);
        };
        self.device_programs.insert(key.to_owned(), exe);
        Ok(true)
    }
}

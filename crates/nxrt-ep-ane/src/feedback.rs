//! Explicit feedback on fixed, plan-local IOSurfaces.
use super::*;
use ane::{TensorData, TensorSpec};
use std::sync::Arc;

mod pending;
pub use pending::PendingAneFeedback;

/// Fixed capacity for one in-process feedback plan.
#[derive(Clone, Copy, Debug)]
pub struct FeedbackCapacity {
    /// Include the committed base, retained snapshots and every in-flight write.
    pub banks: usize,
    /// One staging set per outstanding invocation, including unread outputs.
    pub lanes: usize,
    /// Includes all banks and lanes. Excludes the program and driver resources.
    pub max_surface_bytes: usize,
}

/// Limits and telemetry refer to the actual IOSurface allocations, excluding
/// the compiled model, driver resources, and host-owned input/output tensors.
#[derive(Clone, Copy, Debug)]
pub struct FeedbackStorage {
    pub lanes: usize,
    pub banks: usize,
    /// Logical bytes of one complete state.
    pub state_bytes: usize,
    /// Physical bytes across all state banks, including padding.
    pub bank_bytes: usize,
    /// Physical bytes used by ordinary input and output surfaces.
    pub staging_bytes: usize,
}

struct Layout {
    dtype: DataType,
    shapes: Vec<Vec<usize>>,
}

/// A complete immutable version. Cloning shares a pin. Retaining the last
/// pin prevents reuse and permits explicit export after plan destruction.
#[derive(Clone)]
pub struct AneFeedbackState {
    layout: Arc<Layout>,
    bank: Arc<[TensorData]>,
}

impl AneFeedbackState {
    /// Read state into host outputs in the declared link order.
    pub fn read(&self, outputs: &mut [TensorMut]) -> Result<()> {
        if outputs.len() != self.bank.len() {
            return Err(error(format!(
                "provide {} state destinations in link order, got {}",
                self.bank.len(),
                outputs.len()
            )));
        }
        for (out, shape) in outputs.iter().zip(&self.layout.shapes) {
            validate_output(out, self.layout.dtype, shape)?;
        }
        for (out, buffer) in outputs.iter_mut().zip(self.bank.iter()) {
            read_surface(out, buffer, false)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Port {
    State(usize),
    Host(usize),
}

fn ports(
    count: usize,
    indices: impl Iterator<Item = usize>,
    kind: &str,
) -> Result<(Vec<Port>, usize)> {
    let mut map = vec![None; count];
    for (slot, index) in indices.enumerate() {
        let entry = map.get_mut(index).ok_or_else(|| {
            error(format!(
                "invalid feedback {kind} {index}, choose a zero-based index below {count}"
            ))
        })?;
        if entry.replace(slot).is_some() {
            return Err(error(format!(
                "duplicate feedback {kind} {index}, link each port once"
            )));
        }
    }
    let mut host = 0;
    let ports = map
        .into_iter()
        .map(|slot| match slot {
            Some(i) => Port::State(i),
            None => {
                let port = Port::Host(host);
                host += 1;
                port
            }
        })
        .collect();
    Ok((ports, host))
}

// Port bounds and uniqueness were checked when assigning the compact indices.
fn state_layout(graph: &Graph, links: &[(usize, usize)]) -> Result<(Vec<Vec<usize>>, usize)> {
    let mut shapes = Vec::new();
    let mut state_bytes = 0usize;
    for &(i, o) in links {
        let x = graph.value(graph.inputs()[i]);
        let y = graph.value(graph.outputs()[o]);
        let mismatch = || {
            error(format!(
                "feedback input {i} and output {o} need equal fixed tensor shapes and types, use explicit host conversion otherwise"
            ))
        };
        if x.tensor_shape() != y.tensor_shape()
            || x.tensor_dtype().is_none()
            || x.tensor_dtype() != y.tensor_dtype()
        {
            return Err(mismatch());
        }
        let shape = x
            .tensor_shape()
            .and_then(|s| nxrt_ir::as_static_shape(s))
            .filter(|dims| !dims.contains(&0))
            .ok_or_else(mismatch)?;
        state_bytes = nxrt_ir::checked_expected_bytes(x.dtype(), &shape)
            .and_then(|n| state_bytes.checked_add(n))
            .ok_or_else(|| error("feedback size overflow, reduce the state shape"))?;
        shapes.push(shape);
    }
    Ok((shapes, state_bytes))
}

struct Budget {
    limit: usize,
    used: usize,
}

impl Budget {
    fn check(&self, bytes: usize) -> Result<usize> {
        self.used
            .checked_add(bytes)
            .filter(|&total| total <= self.limit)
            .ok_or_else(|| {
                error(format!(
                    "feedback IOSurfaces need {bytes} bytes beyond {} allocated, budget {}. Increase the surface limit or use fewer banks or lanes",
                    self.used, self.limit
                ))
            })
    }
    fn preflight(
        &self,
        feeds: &[Feed],
        inputs: &[Port],
        outputs: &[Port],
        specs: &[&TensorSpec],
        capacity: FeedbackCapacity,
    ) -> Result<()> {
        // Check the whole request before allocating any surfaces, then charge
        // the actual sizes returned by the OS as each binding is created.
        let mut requested = Budget {
            limit: self.limit,
            used: 0,
        };
        let mut charge = |spec: &TensorSpec, count: usize| -> Result<()> {
            let bytes = spec
                .requested_surface_bytes()
                .checked_mul(count)
                .ok_or_else(|| {
                    error("feedback surface size overflow, reduce bank or lane count")
                })?;
            requested.used = requested.check(bytes)?;
            Ok(())
        };
        for feed in feeds {
            if matches!(inputs[feed.index], Port::Host(_)) {
                charge(&feed.spec, capacity.lanes)?;
            }
        }
        for (port, spec) in outputs.iter().zip(specs) {
            charge(
                spec,
                match port {
                    Port::State(_) => capacity.banks,
                    Port::Host(_) => capacity.lanes,
                },
            )?;
        }
        Ok(())
    }

    fn allocate(&mut self, spec: &TensorSpec) -> Result<TensorData> {
        self.check(spec.requested_surface_bytes())?;
        let data = spec.allocate().map_err(|e| {
            error(format!(
                "allocating feedback surface {:?}: {e}",
                spec.shape()
            ))
        })?;
        self.used = self.check(data.allocation_size())?;
        Ok(data)
    }
}

struct HostOutput {
    data: TensorData,
    shape: Vec<usize>,
    restore_nan: bool,
}

struct Lane {
    // Physical feed order can differ from graph order. State ports have
    // no staging allocation. Their bindings come from the pinned base.
    inputs: Vec<Option<TensorData>>,
    outputs: Vec<HostOutput>,
}

impl Lane {
    fn validate(&self, outputs: &[TensorMut], dtype: DataType) -> Result<()> {
        if outputs.len() != self.outputs.len() {
            return Err(error(format!(
                "expected {} ordinary outputs in graph order, got {}",
                self.outputs.len(),
                outputs.len()
            )));
        }
        for (out, port) in outputs.iter().zip(&self.outputs) {
            validate_output(out, dtype, &port.shape)?;
        }
        Ok(())
    }

    fn read(&self, outputs: &mut [TensorMut]) -> Result<()> {
        for (out, port) in outputs.iter_mut().zip(&self.outputs) {
            read_surface(out, &port.data, port.restore_nan)?;
        }
        Ok(())
    }
}

/// One ANE program with bounded in-flight capacity. The caller owns version selection,
/// cancellation and publication. The program retains no current head.
pub struct AneFeedback {
    program: ane::Executable,
    layout: Arc<Layout>,
    banks: Vec<Arc<[TensorData]>>,
    feeds: Vec<Feed>,
    inputs: Vec<Port>,
    input_count: usize,
    outputs: Vec<Port>,
    lanes: Vec<Arc<Lane>>,
    storage: FeedbackStorage,
}

impl AneExecutionProvider {
    /// Opt into whole-graph feedback for fixed pkg.nxrt.state TensorBundles.
    /// Seed and read in source input order, then field order within a bundle.
    /// Ordinary ports retain their graph order. The caller controls publication.
    pub fn compile_bundle_feedback(
        &self,
        source: nxrt_ir::state::NativeStateGraph,
        capacity: FeedbackCapacity,
    ) -> Result<AneFeedback> {
        let fixed = source.lower_fixed_feedback().map_err(error)?;
        self.compile_feedback(&fixed.projection.graph, &fixed.links, capacity)
    }

    /// Compile a closed static graph with inline constants. Each link is
    /// (graph input index, graph output index). Link order defines the state
    /// tuple. Remaining host ports retain their relative graph order.
    /// FP32 ports require explicit `allow_fp16_compute` as on the plugin.
    pub fn compile_feedback(
        &self,
        graph: &Graph,
        links: &[(usize, usize)],
        capacity: FeedbackCapacity,
    ) -> Result<AneFeedback> {
        let FeedbackCapacity {
            banks,
            lanes,
            max_surface_bytes,
        } = capacity;
        if banks < 2 || links.is_empty() {
            return Err(error(
                "feedback needs at least one input/output link and two banks for private writes",
            ));
        }
        if lanes == 0 || lanes >= banks {
            return Err(error(format!(
                "requested {lanes} lanes with {banks} feedback banks. Reserve one base bank plus one bank per lane, with at least one lane"
            )));
        }
        graph.validate().map_err(|e| {
            error(format!(
                "invalid feedback graph, fix the graph before binding: {e:?}"
            ))
        })?;
        let (inputs, input_count) =
            ports(graph.inputs().len(), links.iter().map(|p| p.0), "input")?;
        let (outputs, _) = ports(graph.outputs().len(), links.iter().map(|p| p.1), "output")?;
        let (shapes, state_bytes) = state_layout(graph, links)?;
        let mut budget = Budget {
            limit: max_surface_bytes,
            used: 0,
        };
        budget.check(
            state_bytes
                .checked_mul(banks)
                .ok_or_else(|| error("feedback bank size overflow, reduce bank count"))?,
        )?;
        probe()?;
        let g = &*current_opset(graph)?;
        if g.inputs() != graph.inputs() || g.outputs() != graph.outputs() {
            return Err(error(
                "opset conversion changed the feedback interface. Supply a graph with stable opset 29 ports",
            ));
        }
        let (plan, dtype) = self.partition_plan(g, &Default::default(), true)?;
        let program = compile_program(g, &plan, dtype, self.require_cached_model)?;
        let feeds = partition_feeds(g, &plan, dtype, &program, InputStorage::Deferred)?;
        let specs = plan
            .outputs
            .iter()
            .map(|&t| program.output(t).map_err(error))
            .collect::<Result<Vec<_>>>()?;
        budget.preflight(&feeds, &inputs, &outputs, &specs, capacity)?;
        let mut state_inputs = vec![None; links.len()];
        for feed in &feeds {
            if let Port::State(slot) = inputs[feed.index]
                && (feed.fourier.is_some()
                    || feed.dtype != dtype
                    || feed.shape != shapes[slot]
                    || state_inputs[slot].replace(&feed.spec).is_some())
            {
                return Err(error(format!(
                    "feedback input {} requires conversion or multiple native ports, use host feedback",
                    feed.index
                )));
            }
        }
        let mut staging = Vec::new();
        for _ in 0..lanes {
            let mut stage_inputs = Vec::new();
            for feed in &feeds {
                stage_inputs.push(match inputs[feed.index] {
                    Port::State(_) => None,
                    Port::Host(_) => Some(budget.allocate(&feed.spec)?),
                });
            }
            let mut host_outputs = Vec::new();
            for (o, spec) in specs.iter().enumerate() {
                let restore_nan = restore_nan(g, o);
                match outputs[o] {
                    Port::State(slot) if restore_nan || shapes[slot] != plan.output_shapes[o] => {
                        return Err(error(format!(
                            "output {o} requires host restoration, use host feedback"
                        )));
                    }
                    Port::State(_) => (),
                    Port::Host(_) => host_outputs.push(HostOutput {
                        data: budget.allocate(spec)?,
                        shape: plan.output_shapes[o].clone(),
                        restore_nan,
                    }),
                }
            }
            staging.push(Arc::new(Lane {
                inputs: stage_inputs,
                outputs: host_outputs,
            }));
        }
        let staging_bytes = budget.used;
        let mut pool = Vec::new();
        for _ in 0..banks {
            let mut bank = Vec::new();
            for (slot, &(i, o)) in links.iter().enumerate() {
                let spec = state_inputs[slot].ok_or_else(|| {
                    error(format!("feedback input {i} was pruned, bind a live input"))
                })?;
                let data = budget.allocate(specs[o])?;
                spec.validate(&data).map_err(|e| {
                    error(format!(
                        "output {o} cannot feed input {i} directly: {e}. Use host feedback"
                    ))
                })?;
                bank.push(data);
            }
            pool.push(Arc::from(bank));
        }
        Ok(AneFeedback {
            program,
            layout: Arc::new(Layout { dtype, shapes }),
            banks: pool,
            feeds,
            inputs,
            input_count,
            outputs,
            lanes: staging,
            storage: FeedbackStorage {
                lanes,
                banks,
                state_bytes,
                bank_bytes: budget.used - staging_bytes,
                staging_bytes,
            },
        })
    }
}

// Only the plan and its outstanding results own these allocations. A
// pending request keeps all three leases until the completion fence.
fn free<T: ?Sized>(pool: &mut [Arc<T>]) -> Option<&Arc<T>> {
    pool.iter_mut()
        .find_map(|item| Arc::get_mut(item).is_some().then_some(&*item))
}

fn available(banks: &mut [Arc<[TensorData]>]) -> Result<&Arc<[TensorData]>> {
    free(banks).ok_or_else(|| {
        error("all ANE feedback banks are pinned. Drop an unused version or prepare more banks")
    })
}

struct Dispatch<'a> {
    program: &'a ane::Executable,
    inputs: Vec<&'a TensorData>,
    outputs: Vec<&'a TensorData>,
    lane: &'a Arc<Lane>,
    bank: &'a Arc<[TensorData]>,
}

impl AneFeedback {
    pub fn storage(&self) -> FeedbackStorage {
        self.storage
    }

    /// Upload one complete host snapshot in link order.
    pub fn seed(&mut self, values: &[TensorView]) -> Result<AneFeedbackState> {
        if values.len() != self.layout.shapes.len() {
            return Err(error(format!(
                "provide {} state tensors in link order, got {}",
                self.layout.shapes.len(),
                values.len()
            )));
        }
        let bank = available(&mut self.banks)?;
        for feed in &self.feeds {
            if let Port::State(i) = self.inputs[feed.index] {
                let value = &values[i];
                feed.validate(!value.is_absent(), value.dtype, value.shape)?;
                feed.write(value, &bank[i])?;
            }
        }
        Ok(AneFeedbackState {
            layout: self.layout.clone(),
            bank: bank.clone(),
        })
    }

    /// Return a private successor after synchronous completion. Only ordinary
    /// inputs and outputs cross the host boundary. Keep host outputs private
    /// until publication succeeds. Drop the result to abort.
    pub fn stage(
        &mut self,
        base: &AneFeedbackState,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> Result<AneFeedbackState> {
        let dispatch = self.prepare(base, inputs)?;
        dispatch.lane.validate(outputs, base.layout.dtype)?;
        dispatch
            .program
            .run(&dispatch.inputs, Some(&dispatch.outputs), None)
            .map_err(|e| error(format!("executing ANE feedback: {e}")))?;
        dispatch.lane.read(outputs)?;
        Ok(AneFeedbackState {
            layout: base.layout.clone(),
            bank: dispatch.bank.clone(),
        })
    }

    fn prepare<'a>(
        &'a mut self,
        base: &'a AneFeedbackState,
        inputs: &[TensorView],
    ) -> Result<Dispatch<'a>> {
        if !Arc::ptr_eq(&self.layout, &base.layout) {
            return Err(error(
                "foreign ANE feedback state, read it back and seed the destination plan explicitly",
            ));
        }
        if inputs.len() != self.input_count {
            return Err(error(format!(
                "expected {} ordinary inputs in graph order, got {}",
                self.input_count,
                inputs.len()
            )));
        }
        let lane = free(&mut self.lanes).ok_or_else(|| {
            error("all ANE feedback lanes are busy. Finish or discard an outstanding submission")
        })?;
        let bank = available(&mut self.banks)?;
        let mut feeds = Vec::with_capacity(self.feeds.len());
        for (feed, staging) in self.feeds.iter().zip(&lane.inputs) {
            feeds.push(match self.inputs[feed.index] {
                Port::State(slot) => &base.bank[slot],
                Port::Host(i) => {
                    let v = &inputs[i];
                    feed.validate(!v.is_absent(), v.dtype, v.shape)?;
                    let buf = staging.as_ref().expect("preallocated host feed");
                    feed.write(v, buf)?;
                    buf
                }
            });
        }
        let results = self
            .outputs
            .iter()
            .map(|port| match *port {
                Port::Host(i) => &lane.outputs[i].data,
                Port::State(i) => &bank[i],
            })
            .collect::<Vec<_>>();
        Ok(Dispatch {
            program: &self.program,
            inputs: feeds,
            outputs: results,
            lane,
            bank,
        })
    }
}

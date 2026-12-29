//! Explicit feedback on fixed, plan-local IOSurfaces.
use super::*;
use ane::{TensorData, TensorSpec};
use nxrt_ep_api::resources::{ResourceClass, ResourceFunding, ResourceGrant};
use nxrt_memory_api::DeviceKey;
use std::{borrow::Cow, sync::Arc};

mod borrowed;
use borrowed::Endpoint;
mod pending;
pub use pending::PendingAneFeedback;

mod bundle;
#[cfg(test)]
pub(crate) mod funding_tests;
use nxrt_ep_api::state_region::{
    FeedbackAvailability, FeedbackCapacity, FeedbackFieldOrder, FeedbackStorage,
};

#[derive(Clone)]
struct Layout {
    // Native consumer specs in logical field order, shared by every
    // binding of the compiled program. No mapping or executable is held.
    native_inputs: Arc<[TensorSpec]>,
    dtype: DataType,
    shapes: Vec<Vec<usize>>,
}

// A bank can outlive the program. Keep its capacity with the surfaces,
// and release it last, including when completion or validation fails.
struct Bank {
    // Drop the shared mapping before fields and their funding.
    exported: std::sync::Mutex<Option<Endpoint<ane::Executable>>>,
    home: Arc<Layout>,
    fields: Vec<TensorData>,
    grant: Option<ResourceGrant>,
}

// Snapshot import checks the tuple width before indexing. Use this same
// mapping for layout validation, explicit reads and device bindings.
fn bank_index(order: &FeedbackFieldOrder, slot: usize) -> usize {
    order.indices().map_or(slot, |indices| indices[slot])
}

/// A complete immutable version. Cloning shares a pin. Retaining the last
/// pin prevents reuse and permits explicit export after plan destruction.
#[derive(Clone)]
pub struct AneFeedbackState {
    layout: Arc<Layout>,
    bank: Arc<Bank>,
    // Directly indexes the original bank. Fresh writes always use local order.
    order: FeedbackFieldOrder,
}

impl AneFeedbackState {
    fn field(&self, slot: usize) -> &TensorData {
        &self.bank.fields[bank_index(&self.order, slot)]
    }

    /// Read state into host outputs in the declared link order.
    pub fn read(&self, outputs: &mut [TensorMut]) -> Result<()> {
        if outputs.len() != self.bank.fields.len() {
            return Err(error(format!(
                "provide {} state destinations in link order, got {}",
                self.bank.fields.len(),
                outputs.len()
            )));
        }
        for (out, shape) in outputs.iter().zip(&self.layout.shapes) {
            validate_output(out, self.layout.dtype, shape)?;
        }
        for (slot, out) in outputs.iter_mut().enumerate() {
            read_surface(out, self.field(slot), false)?;
            #[cfg(test)]
            funding_tests::record(|t| t.read += out.byte_size());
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
    fn charge(&mut self, spec: &TensorSpec, count: usize) -> Result<()> {
        let bytes = spec
            .surface_page_bytes()
            .checked_mul(count)
            .ok_or_else(|| error("feedback surface size overflow, reduce bank or lane count"))?;
        self.used = self.check(bytes)?;
        Ok(())
    }

    fn charge_output(
        &mut self,
        spec: &TensorSpec,
        port: Port,
        capacity: FeedbackCapacity,
    ) -> Result<()> {
        self.charge(
            spec,
            match port {
                Port::State(_) => capacity.banks,
                Port::Host(_) => capacity.lanes,
            },
        )
    }

    fn allocate(&mut self, spec: &TensorSpec, funded: bool) -> Result<TensorData> {
        let expected = spec.surface_page_bytes();
        self.check(expected)?;
        let data = spec.allocate().map_err(|e| {
            error(format!(
                "allocating feedback surface {:?}: {e}",
                spec.shape()
            ))
        })?;
        self.account_surface(spec, data.allocation_size(), funded)?;
        Ok(data)
    }

    fn account_surface(&mut self, spec: &TensorSpec, actual: usize, funded: bool) -> Result<()> {
        // IOSurface can report a sub-page extent even when the grant must
        // retain the entire last page. Only the reported extent is addressable.
        let requested = spec.requested_surface_bytes();
        let reserved = spec.surface_page_bytes();
        if actual < requested || (funded && actual > reserved) {
            return Err(error(format!(
                "feedback IOSurface {:?} returned {actual} bytes for {requested} requested and {reserved} reserved. Check the OS page layout or use Host feedback",
                spec.shape()
            )));
        }
        self.used = self.check(reserved.max(actual))?;
        Ok(())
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
    grant: Option<ResourceGrant>,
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
            #[cfg(test)]
            funding_tests::record(|t| t.output += out.byte_size());
        }
        Ok(())
    }
}

/// One ANE program with bounded in-flight capacity. The caller owns version selection,
/// cancellation and publication. The program retains no current head.
pub struct AneFeedback {
    // Destination endpoint must retire before any local bank or lane.
    imported: Option<Endpoint<ane::Executable>>,
    program: ane::Executable,
    layout: Arc<Layout>,
    banks: Vec<Arc<Bank>>,
    prepared: Arc<PreparedFeedback>,
    lanes: Vec<Arc<Lane>>,
    storage: FeedbackStorage,
}

// The executable here is never dispatched. Each instance gets a private
// request cache, bank identity and funding grants, even for identical sizes.
struct PreparedFeedback {
    program: ane::Executable,
    provider: AneExecutionProvider,
    feeds: Vec<FeedSpec>,
    inputs: Vec<Port>,
    input_count: usize,
    outputs: Vec<Port>,
    output_shapes: Vec<Vec<usize>>,
    restore_nan: Vec<bool>,
    links: Vec<(usize, usize)>,
    layout: Layout,
    state_bytes: usize,
}

impl AneExecutionProvider {
    /// Charge all fixed feedback IOSurfaces to the caller's shared physical
    /// Host books, in addition to the per-program buffer limit. Applies to
    /// direct compilation and to in-process fixed bundle selection.
    pub fn with_feedback_funding(mut self, funding: ResourceFunding) -> Result<Self> {
        if funding.device() != DeviceKey::HOST {
            return Err(error(format!(
                "feedback IOSurfaces require Host funding, got {:?}. Register the shared Host authority",
                funding.device()
            )));
        }
        self.feedback_funding = Some(funding);
        Ok(self)
    }

    fn reserve_feedback(&self, bytes: usize) -> Result<Option<ResourceGrant>> {
        let Some(funding) = &self.feedback_funding else {
            return Ok(None);
        };
        if bytes == 0 {
            return Ok(None);
        }
        // A failed admission must not wait on pins held by this same caller.
        let grant = funding.try_reserve(ResourceClass::SessionWorkspace, bytes as u64)?
            .ok_or_else(|| error(format!(
                "cannot reserve {bytes} Host bytes for ANE feedback IOSurfaces. Release unused plans or pins, reduce banks or lanes, or retry on Host"
            )))?;
        Ok(Some(grant))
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
        self.prepare_feedback(graph, links, capacity)?
            .instantiate(capacity)
    }

    fn prepare_feedback(
        &self,
        graph: &Graph,
        links: &[(usize, usize)],
        capacity: FeedbackCapacity,
    ) -> Result<Arc<PreparedFeedback>> {
        capacity.validate()?;
        if links.is_empty() {
            return Err(error("feedback needs at least one input/output link"));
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
        let budget = Budget {
            limit: capacity.max_buffer_bytes,
            used: 0,
        };
        budget.check(
            state_bytes
                .checked_mul(capacity.banks)
                .ok_or_else(|| error("feedback bank size overflow, reduce bank count"))?,
        )?;
        probe()?;
        let g = &*self.compute_graph(graph)?;
        if g.inputs() != graph.inputs() || g.outputs() != graph.outputs() {
            return Err(error(
                "opset conversion changed the feedback interface. Supply a graph with stable opset 29 ports",
            ));
        }
        let (plan, dtype) = self.partition_plan(g, &Default::default(), true)?;
        let program = compile_program(g, &plan, dtype, self.require_cached_model)?;
        let feeds = partition_feeds(g, &plan, dtype, &program)?;
        // Resolve the compiler's feed order once for both bank allocation
        // and import. Reject pruned or converted state before provisioning.
        let mut state_inputs = vec![None; links.len()];
        for feed in &feeds {
            if feed
                .auxiliary()
                .is_some_and(|j| matches!(inputs[j], Port::State(_)))
            {
                return Err(error(
                    "transformed feeds require auxiliary inputs on the host",
                ));
            }
            if let Port::State(slot) = inputs[feed.index]
                && (feed.transform.is_some()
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
        let native_inputs = state_inputs
            .into_iter()
            .zip(links)
            .map(|(spec, &(i, _))| {
                spec.cloned().ok_or_else(|| {
                    error(format!("feedback input {i} was pruned, bind a live input"))
                })
            })
            .collect::<Result<Arc<[_]>>>()?;
        Ok(Arc::new(PreparedFeedback {
            program,
            provider: self.clone(),
            feeds,
            inputs,
            input_count,
            outputs,
            output_shapes: plan.output_shapes,
            restore_nan: (0..g.outputs().len()).map(|o| restore_nan(g, o)).collect(),
            links: links.to_vec(),
            layout: Layout {
                native_inputs,
                dtype,
                shapes,
            },
            state_bytes,
        }))
    }
}

impl PreparedFeedback {
    fn output_specs(&self) -> Result<Vec<&TensorSpec>> {
        self.program
            .target_tensors()
            .iter()
            .map(|&t| self.program.output(t).map_err(error))
            .collect()
    }

    fn requirements(
        &self,
        capacity: FeedbackCapacity,
        specs: &[&TensorSpec],
    ) -> Result<(usize, usize)> {
        let FeedbackCapacity { banks, lanes, .. } = capacity;
        // The compiler may require additional padding. Check every binding
        // before allocating, then charge the actual OS sizes independently.
        let mut requested = Budget {
            limit: capacity.max_buffer_bytes,
            used: 0,
        };
        for feed in &self.feeds {
            if matches!(self.inputs[feed.index], Port::Host(_)) {
                requested.charge(&feed.spec, lanes)?;
            }
        }
        for (&port, spec) in self.outputs.iter().zip(specs) {
            if matches!(port, Port::Host(_)) {
                requested.charge(spec, lanes)?;
            }
        }
        let lane_bytes = requested.used / lanes;
        let staging_capacity = requested.used;
        for (o, (&port, spec)) in self.outputs.iter().zip(specs).enumerate() {
            if let Port::State(slot) = port {
                if self.restore_nan[o] || self.layout.shapes[slot] != self.output_shapes[o] {
                    return Err(error(format!(
                        "output {o} requires host restoration, use host feedback"
                    )));
                }
                requested.charge(spec, banks)?;
            }
        }
        let bank_bytes = (requested.used - staging_capacity) / banks;
        Ok((lane_bytes, bank_bytes))
    }

    fn instantiate(self: Arc<Self>, capacity: FeedbackCapacity) -> Result<AneFeedback> {
        capacity.validate()?;
        let FeedbackCapacity {
            banks,
            lanes,
            max_buffer_bytes,
        } = capacity;
        let mut budget = Budget {
            limit: max_buffer_bytes,
            used: 0,
        };
        let Self {
            feeds,
            inputs,
            outputs,
            links,
            ..
        } = &*self;
        let specs = self.output_specs()?;
        let (lane_bytes, bank_bytes) = self.requirements(capacity, &specs)?;
        let program = self.program.with_private_requests().map_err(error)?;
        let mut staging = Vec::new();
        for _ in 0..lanes {
            let grant = self.provider.reserve_feedback(lane_bytes)?;
            let mut stage_inputs = Vec::new();
            for feed in feeds {
                stage_inputs.push(match inputs[feed.index] {
                    Port::State(_) => None,
                    Port::Host(_) => Some(budget.allocate(&feed.spec, grant.is_some())?),
                });
            }
            let mut host_outputs = Vec::new();
            for (o, spec) in specs.iter().enumerate() {
                if matches!(outputs[o], Port::Host(_)) {
                    host_outputs.push(HostOutput {
                        data: budget.allocate(spec, grant.is_some())?,
                        shape: self.output_shapes[o].clone(),
                        restore_nan: self.restore_nan[o],
                    });
                }
            }
            staging.push(Arc::new(Lane {
                inputs: stage_inputs,
                outputs: host_outputs,
                grant,
            }));
        }
        let staging_bytes = budget.used;
        let layout = Arc::new(self.layout.clone());
        let mut pool = Vec::new();
        for _ in 0..banks {
            let grant = self.provider.reserve_feedback(bank_bytes)?;
            let mut bank = Vec::new();
            for (&(i, o), spec) in links.iter().zip(self.layout.native_inputs.iter()) {
                let data = budget.allocate(specs[o], grant.is_some())?;
                spec.validate(&data).map_err(|e| {
                    error(format!(
                        "output {o} cannot feed input {i} directly: {e}. Use host feedback"
                    ))
                })?;
                bank.push(data);
            }
            pool.push(Arc::new(Bank {
                exported: Default::default(),
                home: layout.clone(),
                fields: bank,
                grant,
            }));
        }
        Ok(AneFeedback {
            imported: None,
            program,
            layout,
            banks: pool,
            prepared: self.clone(),
            lanes: staging,
            storage: FeedbackStorage {
                lanes,
                banks,
                state_bytes: self.state_bytes,
                bank_bytes: budget.used - staging_bytes,
                staging_bytes,
            },
        })
    }
}

// An imported snapshot pins the home bank too. Pending requests keep
// their input, output and lane leases until the completion fence.
fn unleased<T: ?Sized>(pool: &mut [Arc<T>]) -> impl Iterator<Item = &Arc<T>> {
    pool.iter_mut()
        .filter_map(|item| Arc::get_mut(item).is_some().then_some(&*item))
}

fn free<T: ?Sized>(pool: &mut [Arc<T>]) -> Option<&Arc<T>> {
    unleased(pool).next()
}

fn available(banks: &mut [Arc<Bank>]) -> Result<&Arc<Bank>> {
    free(banks).ok_or_else(|| {
        error("all ANE feedback banks are pinned. Drop an unused version or prepare more banks")
    })
}

#[derive(Clone, Copy)]
enum Inputs<'a> {
    Host(&'a [TensorView<'a>]),
    Resident(&'a Arc<Lane>, &'a [usize]),
}

struct Dispatch<'a> {
    program: Cow<'a, ane::Executable>,
    inputs: Vec<&'a TensorData>,
    outputs: Vec<&'a TensorData>,
    lane: &'a Arc<Lane>,
    bank: &'a Arc<Bank>,
}

impl AneFeedback {
    pub fn storage(&self) -> FeedbackStorage {
        self.storage
    }

    /// Scan only on request, using the same exclusive access test as checkout.
    pub fn availability(&mut self) -> FeedbackAvailability {
        FeedbackAvailability {
            free_banks: unleased(&mut self.banks).count(),
            free_lanes: unleased(&mut self.lanes).count(),
        }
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
        for feed in &self.prepared.feeds {
            if let Port::State(i) = self.prepared.inputs[feed.index] {
                let value = &values[i];
                feed.validate(!value.is_absent(), value.dtype, value.shape)?;
                feed.write(value, &bank.fields[i], None)?;
                #[cfg(test)]
                funding_tests::record(|t| t.seed += value.byte_size());
            }
        }
        Ok(AneFeedbackState {
            order: Default::default(),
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
        let dispatch = self.prepare(base, Inputs::Host(inputs))?;
        dispatch.lane.validate(outputs, base.layout.dtype)?;
        dispatch
            .program
            .run(&dispatch.inputs, Some(&dispatch.outputs), None)
            .map_err(|e| error(format!("executing ANE feedback: {e}")))?;
        dispatch.lane.read(outputs)?;
        Ok(AneFeedbackState {
            order: Default::default(),
            layout: base.layout.clone(),
            bank: dispatch.bank.clone(),
        })
    }

    fn prepare<'a>(
        &'a mut self,
        base: &'a AneFeedbackState,
        inputs: Inputs<'a>,
    ) -> Result<Dispatch<'a>> {
        if !Arc::ptr_eq(&self.layout, &base.layout) {
            return Err(error(
                "foreign ANE feedback state, read it back and seed the destination plan explicitly",
            ));
        }
        if let Inputs::Host(inputs) = inputs
            && inputs.len() != self.prepared.input_count
        {
            return Err(error(format!(
                "expected {} ordinary inputs in graph order, got {}",
                self.prepared.input_count,
                inputs.len()
            )));
        }
        let lane = free(&mut self.lanes).ok_or_else(|| {
            error("all ANE feedback lanes are busy. Finish or discard an outstanding submission")
        })?;
        let bank = available(&mut self.banks)?;
        let mut feeds = Vec::with_capacity(self.prepared.feeds.len());
        for (feed, staging) in self.prepared.feeds.iter().zip(&lane.inputs) {
            let surface = match (self.prepared.inputs[feed.index], inputs) {
                (Port::State(slot), _) => base.field(slot),
                (Port::Host(i), Inputs::Resident(source, order)) => &source.outputs[order[i]].data,
                (Port::Host(i), Inputs::Host(inputs)) => {
                    let v = &inputs[i];
                    feed.validate(!v.is_absent(), v.dtype, v.shape)?;
                    let buf = staging.as_ref().expect("preallocated host feed");
                    let rhs = feed
                        .auxiliary()
                        .and_then(|j| match self.prepared.inputs[j] {
                            Port::Host(k) => Some(&inputs[k]),
                            Port::State(_) => None,
                        });
                    feed.write(v, buf, rhs)?;
                    #[cfg(test)]
                    funding_tests::record(|t| t.input += v.byte_size());
                    buf
                }
            };
            feeds.push(surface);
        }
        let results = self
            .prepared
            .outputs
            .iter()
            .map(|port| match *port {
                Port::Host(i) => &lane.outputs[i].data,
                Port::State(i) => &bank.fields[i],
            })
            .collect::<Vec<_>>();
        // The binding cache still checks every input/output IOSurface ID.
        // The peer pair only controls how long it is safe to keep it.
        let create = || {
            let private = self.program.with_private_requests().map_err(error)?;
            #[cfg(test)]
            funding_tests::record(|t| t.private_caches += 1);
            Ok(private)
        };
        let program = if matches!(inputs, Inputs::Resident(..)) {
            // Neither the local cache nor a bank pair owns the borrowed
            // lane. Keep its IOSurface mappings scoped to this submission.
            Cow::Owned(create()?)
        } else if Arc::ptr_eq(&base.bank.home, &self.layout) {
            Cow::Borrowed(&self.program)
        } else {
            Cow::Owned(Endpoint::get(
                &base.bank.exported,
                &mut self.imported,
                create,
            )?)
        };
        Ok(Dispatch {
            program,
            inputs: feeds,
            outputs: results,
            lane,
            bank,
        })
    }
}

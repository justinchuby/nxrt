//! Persistent row inputs on one executor. These bindings are a disposable
//! read cache. The page store alone owns the committed versions.
use super::dispatch::ReaderPorts;
use super::{
    PagedKvStore, Placement, ReplicaInput, ReplicaLayout, ReplicaWrites, Source, index_plan, pack,
    unchanged,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_session::{DeviceGraphCaptureResult, DeviceIoBinding, InferenceSession, Tensor};

enum Phase {
    Eager,
    Warmup,
    Record,
    Replay,
    Failed,
}

pub(super) struct BoundPools {
    pub(super) ports: Vec<DeviceIoBinding>,
    pub(super) decline: Option<String>,
    phase: Phase,
    resident: Option<Vec<Option<Source>>>,
    table: Tensor,
    page: Tensor,
    context: Tensor,
}

impl BoundPools {
    pub(super) fn new(
        session: &InferenceSession,
        layout: ReplicaLayout,
        shapes: &ReaderPorts,
        limit: usize,
        capture: bool,
    ) -> Result<Self> {
        let inputs = session.inputs();
        let outputs = session.outputs();
        ensure!(
            inputs.len() == 5 && outputs.len() == 1,
            "placement changed the paged reader ports, use the ordinary tensor reader"
        );
        let mut total = 0usize;
        for (port, (name, dtype, shape)) in inputs.iter().chain(outputs).zip(shapes) {
            ensure!(
                port.name == *name
                    && port.dtype == *dtype
                    && nxrt_ir::as_static_shape(&port.shape).as_ref() == Some(shape),
                "paged binding '{name}' requires {dtype:?} {shape:?}, check reader placement"
            );
            let bytes = nxrt_ir::checked_expected_bytes(*dtype, shape)
                .filter(|n| *n <= isize::MAX as usize)
                .with_context(|| {
                    format!("paged binding '{name}' size overflow, reduce the layout")
                })?;
            total = total
                .checked_add(bytes)
                .context("paged binding total overflow, reduce the layout")?;
        }
        ensure!(
            total <= limit,
            "paged reader requires {total} binding bytes, increase the limit from {limit} or reduce the layout"
        );
        let mut ports = Vec::with_capacity(shapes.len());
        for (name, dtype, shape) in shapes {
            let binding = if *name == "context" {
                session.allocate_device_output_binding(*name, *dtype, shape.clone(), shape.clone())
            } else {
                session.allocate_device_binding(
                    *name,
                    None::<String>,
                    *dtype,
                    shape.clone(),
                    shape.clone(),
                )
            };
            let binding = binding.with_context(|| format!(
                "allocate paged binding '{name}', select an executor with persistent I/O or use the ordinary tensor reader"
            ))?;
            ensure!(
                binding.device() == session.device_id()
                    && Some(binding.allocation_bytes())
                        == nxrt_ir::checked_expected_bytes(*dtype, shape),
                "paged binding '{name}' requires a contiguous payload on {:?}, use the ordinary tensor reader",
                session.device_id()
            );
            ports.push(binding);
        }
        let host = session.host_tensor_allocator()?;
        let stride = ports[3].allocation_bytes().max(ports[4].allocation_bytes()) / layout.blocks;
        Ok(Self {
            ports,
            decline: None,
            phase: if capture { Phase::Warmup } else { Phase::Eager },
            resident: None,
            table: host.zeros(DataType::Int32, shapes[2].2.clone())?,
            page: host.zeros(DataType::Uint8, vec![stride])?,
            context: host.zeros(DataType::Float32, shapes[5].2.clone())?,
        })
    }

    pub(super) fn upload(
        &mut self,
        store: &PagedKvStore,
        layout: ReplicaLayout,
        inputs: &[ReplicaInput<'_>],
    ) -> Result<ReplicaWrites> {
        ensure!(
            !matches!(self.phase, Phase::Failed),
            "paged reader execution failed previously, rebuild the bound reader before retrying"
        );
        let mut loan = store.borrow()?;
        let cache = loan.cache();
        let plan = index_plan(store, cache, layout, inputs)?;
        let placement = Placement::build(cache, &plan, layout, self.resident.as_deref())?;
        // A ranged write may fail after changing memory. Trust no cached bytes
        // again until a complete refresh (including all padding) succeeds.
        let old = self.resident.take();
        let mut writes = ReplicaWrites::default();
        for (slot, &source) in placement.slots.iter().enumerate() {
            let previous = old.as_ref().map(|s| s[slot]);
            if unchanged(previous, source) {
                continue;
            }
            for (i, port) in self.ports[3..5].iter_mut().enumerate() {
                let stride = port.allocation_bytes() / layout.blocks;
                let scratch = &mut self.page.unique_host_bytes_mut()?[..stride];
                let copied = pack(scratch, cache, source, i, cache.page_table.layer_configs[0])?;
                let prior = match previous {
                    None => stride,
                    Some(None) => 0,
                    Some(Some(s)) => s.rows * (stride / cache.page_table.page_size),
                };
                let upload = copied.max(prior);
                scratch[copied..upload].fill(0);
                if upload > 0 {
                    port.write_bytes(slot*stride,&scratch[..upload])
                        .with_context(||format!("upload paged KV component {i} at slot {slot}, retry the entire batch"))?;
                }
                writes.kv_bytes += copied;
                writes.cleared_bytes += upload - copied;
            }
            writes.pages += usize::from(source.is_some());
        }
        drop(loan);
        let bytes = self.table.unique_host_bytes_mut()?;
        let mut start = None;
        for (i, value) in placement.table.iter().enumerate() {
            let offset = i * 4;
            let word = value.to_ne_bytes();
            if old.is_none() || bytes[offset..offset + 4] != word {
                start.get_or_insert(offset);
                bytes[offset..offset + 4].copy_from_slice(&word);
                writes.index_bytes += 4;
            } else if let Some(begin) = start.take() {
                self.ports[2]
                    .write_bytes(begin, &bytes[begin..offset])
                    .context("upload paged block indices, retry the entire batch")?;
            }
        }
        if let Some(begin) = start {
            self.ports[2]
                .write_bytes(begin, &bytes[begin..])
                .context("upload final paged block indices, retry the entire batch")?;
        }
        self.resident = Some(placement.slots);
        Ok(writes)
    }

    pub(super) fn read(
        &mut self,
        session: &mut InferenceSession,
        q: &Tensor,
        mask: &Tensor,
    ) -> Result<&Tensor> {
        self.ports[0]
            .write_bytes(0, q.try_as_host_bytes()?)
            .context("upload paged queries")?;
        self.ports[1]
            .write_bytes(0, mask.try_as_host_bytes()?)
            .context("upload paged visibility")?;
        // Only an explicit pre-submit decline can fall back. A failed launch
        // or download leaves no proof that these addresses are reusable.
        let previous = std::mem::replace(&mut self.phase, Phase::Failed);
        let result = self.execute(session, previous).and_then(|next| {
            self.ports[5]
                .read_bytes_into(self.context.unique_host_bytes_mut()?)
                .context("complete paged reader and download its context")?;
            Ok(next)
        });
        self.phase = match result {
            Ok(next) => next,
            Err(error) => {
                let sync = self.ports[5].allocator().sync();
                let reset = session.reset_device_graph();
                if sync.is_err() || reset.is_err() {
                    return Err(error.context(format!("retiring failed paged reader (sync {sync:?}, reset {reset:?}), rebuild the executor")));
                }
                return Err(error);
            }
        };
        Ok(&self.context)
    }

    fn execute(&mut self, session: &mut InferenceSession, previous: Phase) -> Result<Phase> {
        let (outputs, next) = match previous {
            Phase::Warmup => (
                session.run_with_device_bindings(&[], &mut self.ports)?,
                Phase::Record,
            ),
            Phase::Eager => (
                session.run_with_device_bindings(&[], &mut self.ports)?,
                Phase::Eager,
            ),
            Phase::Record => {
                match session.try_capture_with_device_bindings(&[], &mut self.ports)? {
                    DeviceGraphCaptureResult::Captured(outputs) => (outputs.into(), Phase::Replay),
                    DeviceGraphCaptureResult::NotCapturable(report) => {
                        self.decline = Some(report.to_string());
                        (
                            session.run_with_device_bindings(&[], &mut self.ports)?,
                            Phase::Eager,
                        )
                    }
                }
            }
            Phase::Replay => {
                return Ok(if session.replay_device_graph(&mut self.ports)? {
                    Phase::Replay
                } else {
                    Phase::Warmup
                });
            }
            Phase::Failed => anyhow::bail!("rebuild the bound paged reader after failed execution"),
        };
        ensure!(
            matches!(outputs.as_slice(), [None]),
            "executor did not bind the paged context, select an executor with persistent outputs"
        );
        Ok(next)
    }
}

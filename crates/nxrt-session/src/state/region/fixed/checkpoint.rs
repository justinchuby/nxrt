//! A Host checkpoint is a complete named StateSlots cut. Keep the same
//! version across representation changes and move write authority only
//! after the last fallible device operation.
use super::*;
use crate::{
    HostTensorAllocator, PendingHostTensor, Tensor,
    state::{BundleOwner, ForkPoint, SharedStateInput, StateHandle, VersionPin, WriteTicket},
};
use nxrt_ep_api::{DevicePtr, DevicePtrMut};
use nxrt_ir::{DataType, as_static_shape, checked_expected_bytes, compute_contiguous_strides};
use std::collections::{HashMap, HashSet};

/// Bind a local opaque input to a logical slot. Sharing requires the same
/// slot, owner and ordered schema. Local graph names and port order can vary.
#[derive(Clone, Copy)]
pub struct FixedBundleBinding<'a> {
    pub input: &'a str,
    pub slot: &'a str,
    pub owner: &'a BundleOwner,
}

/// Limit the complete logical payload and choose what the uploaded version
/// keeps alive. Retaining a Host cut shares its existing immutable allocation.
#[derive(Clone, Copy, Debug)]
pub enum FixedBundleUpload {
    DeviceOnly { max_bytes: usize },
    KeepHost { max_bytes: usize },
}

pub(super) struct Field {
    dtype: DataType,
    shape: Vec<usize>,
    strides: Vec<i64>,
}

// Tie the raw EP view's lifetime to the actual Host allocation as well as
// the shape. The EP may only access this storage during the call.
impl Field {
    pub(super) fn output(index: usize, tensor: &Tensor) -> Result<Self> {
        let strides = compute_contiguous_strides(&tensor.shape).map_err(|error| {
            rejected(format!(
                "cannot lay out fixed output #{index}: {error}. Use a smaller dense Host tensor"
            ))
        })?;
        Ok(Self {
            dtype: tensor.dtype,
            shape: tensor.shape.clone(),
            strides,
        })
    }

    pub(super) fn destination<'a>(
        &'a self,
        tensor: &'a mut PendingHostTensor,
    ) -> Result<TensorMut<'a>> {
        let device = tensor.tensor().device();
        let ptr = tensor.unique_host_bytes_mut()?.as_mut_ptr();
        Ok(TensorMut::new(
            DevicePtrMut(ptr.cast()),
            self.dtype,
            &self.shape,
            &self.strides,
            device,
        ))
    }

    fn feed<'a>(&'a self, name: &str, value: crate::HostTensorRef<'a>) -> Result<TensorView<'a>> {
        if value.dtype() != self.dtype || value.shape() != self.shape {
            return Err(rejected(format!(
                "fixed input {name:?} expects {:?} {:?}, got {:?} {:?}. Select a matching profile or convert the input explicitly",
                self.dtype,
                self.shape,
                value.dtype(),
                value.shape()
            )));
        }
        let bytes = value.try_as_bytes()?;
        Ok(TensorView::new(
            DevicePtr(bytes.as_ptr().cast()),
            self.dtype,
            &self.shape,
            &self.strides,
            DeviceId::cpu(),
        )
        .with_retained_backing(value.retained_backing()))
    }

    fn bytes<'a>(&self, tensor: &'a Tensor) -> Result<&'a [u8]> {
        if tensor.dtype != self.dtype || tensor.shape != self.shape {
            return Err(rejected(format!(
                "checkpoint field has {:?} {:?}, expected {:?} {:?}. Restore a matching static profile",
                tensor.dtype, tensor.shape, self.dtype, self.shape
            )));
        }
        Ok(tensor.try_as_host_bytes()?)
    }

    fn source<'a>(&'a self, tensor: &'a Tensor) -> Result<TensorView<'a>> {
        Ok(TensorView::new(
            DevicePtr(self.bytes(tensor)?.as_ptr().cast()),
            self.dtype,
            &self.shape,
            &self.strides,
            tensor.device(),
        ))
    }
}

/// Keep only ordinary port descriptions with reusable programs. Unsupported
/// ports must not disable the caller-buffer or state-only APIs.
#[derive(Clone)]
pub(super) enum HostPorts {
    Local,
    Unsupported(Arc<str>),
    Named(Arc<NamedPorts>),
}

pub(super) struct NamedPorts {
    fields: Vec<(String, Field)>,
    pub(super) bytes: usize,
}

impl HostPorts {
    pub(super) fn capture(
        source: &NativeStateGraph,
        bound: bool,
        kind: &str,
        ports: &[nxrt_ir::ValueId],
    ) -> Self {
        if !bound {
            return Self::Local;
        }
        match NamedPorts::capture(source, kind, ports) {
            Ok(layout) => Self::Named(Arc::new(layout)),
            Err(reason) => Self::Unsupported(reason.into()),
        }
    }
    pub(super) fn layout(&self, kind: &str) -> Result<&Arc<NamedPorts>> {
        match self {
            Self::Named(layout) => Ok(layout),
            Self::Unsupported(reason) => Err(rejected(format!(
                "cannot bind named fixed {kind}s: {reason}. Provide named static tensors or use private buffers"
            ))),
            Self::Local => Err(rejected(format!(
                "fixed {kind}s require named slots. Select with explicit checkpoint bindings"
            ))),
        }
    }
}

impl NamedPorts {
    fn find(&self, name: &str, kind: &str) -> Result<(usize, &Field)> {
        self.fields
            .iter()
            .enumerate()
            .find(|(_, (port, _))| port == name)
            .map(|(i, (_, field))| (i, field))
            .ok_or_else(|| {
                rejected(format!(
                    "unknown fixed {kind} {name:?}, link an ordinary {kind}"
                ))
            })
    }

    fn capture(
        source: &NativeStateGraph,
        kind: &str,
        ports: &[nxrt_ir::ValueId],
    ) -> std::result::Result<Self, String> {
        let mut fields = Vec::new();
        let mut bytes = 0usize;
        let mut names = HashSet::new();
        // Native lowering keeps ordinary values in graph order. A state
        // port can expand to many fields and never names a tensor link.
        for &id in ports {
            if source.plan().schema().bundle_spec(id).is_some() {
                continue;
            }
            let value = source.graph().value(id);
            let name = value
                .name
                .as_deref()
                .filter(|n| !n.is_empty() && names.insert(*n))
                .ok_or_else(|| format!("missing or duplicate {kind} name at {id:?}"))?;
            let dtype = value
                .tensor_dtype()
                .filter(|&d| d != DataType::String)
                .ok_or_else(|| format!("{kind} {name:?} needs a fixed-width tensor dtype"))?;
            let shape = value
                .tensor_shape()
                .and_then(|s| as_static_shape(s))
                .ok_or_else(|| format!("{kind} {name:?} needs a static shape"))?;
            bytes = checked_expected_bytes(dtype, &shape)
                .and_then(|n| bytes.checked_add(n))
                .ok_or_else(|| format!("size overflow at {kind} {name:?}"))?;
            let strides = compute_contiguous_strides(&shape)
                .map_err(|e| format!("invalid {kind} {name:?} strides: {e}"))?;
            fields.push((
                name.to_owned(),
                Field {
                    dtype,
                    shape,
                    strides,
                },
            ));
        }
        Ok(Self { fields, bytes })
    }
}

/// Private Host destinations for a submitted fixed forward. The pending
/// operation owns this storage until completion or retirement.
pub struct FixedHostReadback {
    pub(super) ordinary: FixedOutputReadback,
    slots: Vec<PendingHostTensor>,
}

/// Only ordinary outputs cross to Host. The state stays in its fixed bank.
pub struct FixedOutputReadback {
    layout: Arc<NamedPorts>,
    outputs: Vec<PendingHostTensor>,
}

impl FixedBundleProgram {
    pub(super) fn resident_inputs(
        &self,
        source: &Origin,
        links: &[crate::state::TensorLink<'_>],
    ) -> Result<Vec<usize>> {
        let inputs = self.origin.inputs.layout("input")?;
        let outputs = source.outputs.layout("output")?;
        let mut order = vec![None; inputs.fields.len()];
        for &crate::state::TensorLink { output, input } in links {
            let (i, dest) = inputs.find(input, "input")?;
            let (j, src) = outputs.find(output, "output")?;
            if dest.dtype != src.dtype || dest.shape != src.shape {
                return Err(rejected(format!(
                    "incompatible fixed link {output:?} to {input:?}, match both dtype and shape"
                )));
            }
            if order[i].replace(j).is_some() {
                return Err(rejected(format!(
                    "duplicate fixed input {input:?}, link each input once"
                )));
            }
        }
        order.into_iter().zip(&inputs.fields).map(|(index, (name, _))| {
            index.ok_or_else(|| rejected(format!("missing fixed input {name:?}, link every input or use submit_for_link with Host feeds")))
        }).collect()
    }

    // Borrow the allocation owners through submission. Only the small view
    // table is reordered. Both the direct feeds and links use one namespace.
    pub(in crate::state) fn with_host_inputs<'a, R>(
        &mut self,
        feeds: impl Iterator<Item = Result<(&'a str, crate::HostTensorRef<'a>)>>,
        run: impl FnOnce(&mut Self, usize, &[TensorView]) -> R,
    ) -> Result<R> {
        let origin = self.origin.clone();
        let layout = origin.inputs.layout("input")?;
        let views = layout.host_views(feeds)?;
        Ok(run(self, layout.bytes, &views))
    }

    fn host_return(&self) -> Result<(&Slots, &Arc<NamedPorts>, usize)> {
        let slots = self.origin.bindings()?;
        let layout = self.origin.outputs.layout("output")?;
        let bytes = layout.bytes.checked_add(slots.bytes).ok_or_else(|| {
            rejected(
                "combined fixed state and output size overflow. Select a smaller profile".into(),
            )
        })?;
        Ok((slots, layout, bytes))
    }

    /// Peak Host staging for the complete result, including state fields
    /// and all ordinary outputs. An input bridge reuses the field buffers.
    pub fn host_return_bytes(&self) -> Result<usize> {
        Ok(self.host_return()?.2)
    }

    pub(super) fn reserve_return(
        &self,
        host: &HostTensorAllocator,
        limits: crate::state::ResidentTransferLimits,
    ) -> Result<FixedHostReadback> {
        let (slots, layout, bytes) = self.host_return()?;
        limits.check("fixed Host result", bytes, 0)?;
        Ok(FixedHostReadback {
            ordinary: FixedOutputReadback::reserve(layout, host)?,
            slots: slots.reserve(host)?,
        })
    }

    /// Host payload of all ordinary outputs, excluding state and bridge storage.
    pub fn host_output_bytes(&self) -> Result<usize> {
        Ok(self.origin.outputs.layout("output")?.bytes)
    }

    pub(super) fn reserve_ordinary(
        &self,
        host: &HostTensorAllocator,
    ) -> Result<FixedOutputReadback> {
        FixedOutputReadback::reserve(self.origin.outputs.layout("output")?, host)
    }
}

impl FixedOutputReadback {
    pub(super) fn reserve(layout: &Arc<NamedPorts>, host: &HostTensorAllocator) -> Result<Self> {
        let outputs = layout
            .fields
            .iter()
            .enumerate()
            .map(|(index, (_, field))| {
                host.zeros(field.dtype, field.shape.clone())
                    .map(PendingHostTensor::new)
                    .map_err(|source| SessionError::FixedOutputStaging { index, source })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            layout: layout.clone(),
            outputs,
        })
    }
}

// Move field handles only. The same permutation applies to readback
// views for a Host bridge and unused reservations on a Device handoff.
fn reorder_fields<T>(fields: &mut Vec<T>, order: &FeedbackFieldOrder) {
    if let Some(indices) = order.indices() {
        let mut old = fields.drain(..).map(Some).collect::<Vec<_>>();
        fields.extend(
            indices
                .iter()
                .map(|&i| old[i].take().expect("complete field permutation")),
        );
    }
}

impl FixedHostReadback {
    // Seed borrows Host inputs only until it returns. Reuse the eventual
    // successor allocations for the bridge, even across a slot permutation.
    pub(super) fn bridge<T>(
        &mut self,
        source: &FixedBundleVersion,
        target: &mut FixedBundleProgram,
        ticket: &WriteTicket<T>,
    ) -> Result<FixedBundleVersion> {
        let layout = target.origin.bindings()?;
        // Read in producer order directly into the consumer's destinations.
        let order = source.origin.bindings()?.field_order(layout)?;
        {
            let mut fields = layout
                .fields
                .iter()
                .zip(&mut self.slots)
                .map(|(field, slot)| field.destination(slot))
                .collect::<Result<Vec<_>>>()?;
            reorder_fields(&mut fields, &order);
            source.read(&mut fields)?;
        }
        ticket.ensure_active()?;
        let inputs = layout
            .fields
            .iter()
            .zip(&self.slots)
            .map(|(field, slot)| field.source(slot.tensor()))
            .collect::<Result<Vec<_>>>()?;
        let value = target
            .kernel
            .seed(&inputs)
            .map_err(|e| target.origin.error("checkpoint upload", e))?;
        Ok(target.origin.version(value))
    }

    pub(super) fn complete<T>(
        self,
        ticket: WriteTicket<T>,
        candidate: FixedBundleVersion,
    ) -> Result<crate::state::PendingInvocation<T>> {
        ticket.ensure_active()?;
        let state = candidate.read_reserved(candidate.origin.bindings()?, self.slots)?;
        ticket.ensure_active()?;
        let outputs = self.ordinary.into_map();
        Ok(crate::state::PendingInvocation::from_fixed(
            ticket, state, outputs,
        ))
    }
}

impl FixedOutputReadback {
    pub(super) fn views(&mut self) -> Result<Vec<TensorMut<'_>>> {
        self.layout
            .fields
            .iter()
            .zip(&mut self.outputs)
            .map(|((_, field), tensor)| field.destination(tensor))
            .collect()
    }

    // Indices are resolved against these same named ports before completion.
    pub(super) fn feeds(&self, indices: &[usize]) -> Result<Vec<TensorView<'_>>> {
        indices
            .iter()
            .map(|&i| {
                let (name, field) = &self.layout.fields[i];
                field.feed(name, self.outputs[i].tensor().borrow_host()?)
            })
            .collect()
    }

    // Build every descriptor before committing. On a lost ticket the
    // provisional payloads still require immediate backing release.
    pub(super) fn commit<T>(
        self,
        commit: impl FnOnce() -> std::result::Result<T, crate::state::StateConflict>,
    ) -> Result<(T, HashMap<String, crate::SessionOutput>)> {
        let names = self
            .layout
            .fields
            .iter()
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>();
        let mut outputs = HashMap::with_capacity(names.len());
        let published = commit()?;
        for (name, tensor) in names.into_iter().zip(self.outputs) {
            outputs.insert(name, crate::SessionOutput::Tensor(tensor.publish()));
        }
        Ok((published, outputs))
    }

    pub(super) fn into_map(self) -> HashMap<String, crate::SessionOutput> {
        self.layout
            .fields
            .iter()
            .zip(self.outputs)
            .map(|((name, _), tensor)| {
                (name.clone(), crate::SessionOutput::Tensor(tensor.publish()))
            })
            .collect()
    }
}

struct Slot {
    input: String,
    name: String,
    binding: SharedStateInput,
}

pub(super) struct Slots {
    pub(super) bytes: usize,
    slots: Vec<Slot>,
    fields: Vec<Field>,
}

fn count_field(
    input: &str,
    field: &nxrt_ir::state::BundleField,
    bytes: &mut usize,
) -> Result<Vec<usize>> {
    let shape = as_static_shape(&field.shape).ok_or_else(|| rejected(format!(
        "field {:?} on {input:?} needs static extents for fixed feedback, use a guarded invocation",
        field.name
    )))?;
    *bytes = checked_expected_bytes(field.dtype, &shape)
        .and_then(|n| bytes.checked_add(n))
        .ok_or_else(|| {
            rejected(format!(
                "fixed state size overflow at {input:?} field {:?}, reduce field extents",
                field.name
            ))
        })?;
    Ok(shape)
}

pub(super) fn local_bytes<'a>(
    schema: impl Iterator<Item = (&'a str, &'a BundleSpec)>,
) -> Result<usize> {
    let mut bytes = 0;
    for (input, spec) in schema {
        for field in &spec.fields {
            count_field(input, field, &mut bytes)?;
        }
    }
    Ok(bytes)
}

impl Slots {
    fn reserve(&self, host: &HostTensorAllocator) -> Result<Vec<PendingHostTensor>> {
        // Acquire the whole cut before the first provider read. A late
        // allocation or read failure must release even already-filled fields.
        self.fields
            .iter()
            .enumerate()
            .map(|(index, f)| {
                host.zeros(f.dtype, f.shape.clone())
                    .map(PendingHostTensor::new)
                    .map_err(|source| SessionError::CheckpointAllocation {
                        index,
                        bytes: self.bytes,
                        source,
                    })
            })
            .collect()
    }

    // Match every slot before asking the EP about physical sharing.
    // Whole slot ranges move together, preserving field order within a slot.
    fn field_order(&self, source: &Self) -> Result<FeedbackFieldOrder> {
        self.match_order(source)?.ok_or_else(|| rejected(format!(
            "fixed bundle sharing requires the entire atomic group. Bind the same logical slots on both programs (source {:?}, target {:?})",
            source.slots.iter().map(|s| &s.name).collect::<Vec<_>>(),
            self.slots.iter().map(|s| &s.name).collect::<Vec<_>>()
        )))
    }

    // A different slot set is a normal component boundary in a workflow.
    // A conflicting owner or schema for a shared slot is an error.
    fn match_order(&self, source: &Self) -> Result<Option<FeedbackFieldOrder>> {
        if source.slots.len() != self.slots.len() {
            return Ok(None);
        }
        let same_order = self
            .slots
            .iter()
            .map(|s| &s.name)
            .eq(source.slots.iter().map(|s| &s.name));
        let by_name = (!same_order).then(|| {
            let mut start = 0;
            source
                .slots
                .iter()
                .map(|s| {
                    let count = s.binding.bundle_spec().expect("fixed bundle").fields.len();
                    let range = start..start + count;
                    start += count;
                    (s.name.as_str(), (s, range))
                })
                .collect::<HashMap<_, _>>()
        });
        let mut indices = if same_order {
            Vec::new()
        } else {
            Vec::with_capacity(source.fields.len())
        };
        for (a, b) in source.slots.iter().zip(&self.slots) {
            let from = if let Some(index) = &by_name {
                let Some((slot, range)) = index.get(b.name.as_str()) else {
                    return Ok(None);
                };
                indices.extend(range.clone());
                *slot
            } else {
                a
            };
            b.binding
                .clone()
                .intersect(from.binding.clone())
                .map_err(|e| {
                    rejected(format!("cannot share fixed bundle slot {:?}: {e}", b.name))
                })?;
        }
        FeedbackFieldOrder::new(indices)
            .map(Some)
            .map_err(|e| rejected(e.to_string()))
    }

    pub(super) fn schema(&self) -> Vec<(String, BundleSpec)> {
        self.slots
            .iter()
            .map(|s| {
                (
                    s.input.clone(),
                    s.binding.bundle_spec().expect("fixed bundle").clone(),
                )
            })
            .collect()
    }

    pub(super) fn bind<'a>(
        schema: impl Iterator<Item = (&'a str, &'a BundleSpec)>,
        bindings: &[FixedBundleBinding<'_>],
    ) -> Result<Option<Self>> {
        if bindings.is_empty() {
            return Ok(None);
        }
        let mut by_input = HashMap::new();
        let mut names = HashSet::new();
        for binding in bindings {
            if binding.slot.is_empty()
                || !names.insert(binding.slot)
                || by_input.insert(binding.input, binding).is_some()
            {
                return Err(rejected(format!(
                    "invalid fixed feedback binding {:?} for slot {:?}. Supply unique inputs and nonempty unique slots",
                    binding.input, binding.slot
                )));
            }
        }
        let mut fields = Vec::new();
        let mut slots = Vec::new();
        let mut bytes = 0usize;
        for (input, spec) in schema {
            let Some(binding) = by_input.remove(input) else {
                return Err(rejected(format!(
                    "missing fixed feedback binding for {input:?}. Bind every bundle or omit all bindings for local execution"
                )));
            };
            for f in &spec.fields {
                let shape = count_field(input, f, &mut bytes)?;
                let strides = compute_contiguous_strides(&shape).map_err(|e| {
                    rejected(format!(
                        "cannot lay out fixed field {:?} on {input:?}: {e}",
                        f.name
                    ))
                })?;
                fields.push(Field {
                    dtype: f.dtype,
                    shape,
                    strides,
                });
            }
            slots.push(Slot {
                input: input.to_owned(),
                name: binding.slot.to_owned(),
                binding: SharedStateInput::fixed_bundle(binding.owner.clone(), spec.clone()),
            });
        }
        if let Some(name) = by_input.keys().min() {
            return Err(rejected(format!(
                "unknown fixed bundle input {name:?}, bind only opaque TensorBundle inputs"
            )));
        }
        Ok(Some(Self {
            bytes,
            slots,
            fields,
        }))
    }

    // Upload and independent Host capture both follow the receiving
    // program's field order. The saved cut can come from a sibling plan.
    fn visit_fields<'a>(
        &'a self,
        slots: &'a StateSlots,
        mut visit: impl FnMut(usize, &'a Field, &'a Tensor) -> Result<()>,
    ) -> Result<()> {
        let mut fields = self.fields.iter().enumerate();
        for slot in &self.slots {
            let values = slot.binding.fixed_fields(slots.get(&slot.name)?)?;
            for (tensor, (index, field)) in values.iter().zip(&mut fields) {
                visit(index, field, tensor)?;
            }
        }
        Ok(())
    }

    fn check_count(&self, slots: &StateSlots) -> Result<()> {
        if self.slots.len() != slots.slot_count() {
            return Err(rejected(format!(
                "fixed feedback expects {} complete slots, got {}. Bind the entire atomic group",
                self.slots.len(),
                slots.slot_count()
            )));
        }
        Ok(())
    }
}

impl Origin {
    fn bindings(&self) -> Result<&Slots> {
        self.slots.as_ref().ok_or_else(|| rejected(format!(
            "{} program has no checkpoint bindings, select it with one FixedBundleBinding per input", self.provider
        )))
    }

    pub(super) fn upload_layout(&self, slots: &StateSlots, limit: usize) -> Result<&Slots> {
        let layout = self.transfer(limit)?;
        layout.check_count(slots)?;
        Ok(layout)
    }

    // Match logical bindings only. Neither side needs a spare bank or a
    // readable device to publish an already completed child snapshot.
    fn check_group(&self, slots: &StateSlots) -> Result<()> {
        let layout = self.bindings()?;
        layout.check_count(slots)?;
        for slot in &layout.slots {
            slot.binding
                .validate(slots.get(&slot.name)?)
                .map_err(|error| {
                    rejected(format!("cannot promote slot {:?}: {error}", slot.name))
                })?;
        }
        Ok(())
    }

    fn transfer(&self, limit: usize) -> Result<&Slots> {
        let slots = self.bindings()?;
        if slots.bytes > limit {
            return Err(rejected(format!(
                "fixed bundle transfer requires {} payload bytes, limit {limit}. Increase the transfer limit or keep the original version",
                slots.bytes
            )));
        }
        Ok(slots)
    }
}

impl WriteTicket<FixedBundleVersion> {
    /// Accept a direct child's complete Host cut as the next parent epoch.
    /// Retire the fixed writer atomically without uploading the winner.
    pub fn promote_to_host(
        self,
        point: &ForkPoint,
        selected: &VersionPin<StateSlots>,
    ) -> Result<(StateHandle<StateSlots>, VersionPin<StateSlots>)> {
        self.base().get().origin.check_group(selected.get())?;
        Ok(self.promote_into(point, selected)?)
    }
}

impl WriteTicket<StateSlots> {
    /// Continue the parent on a direct child's completed bank, retaining
    /// its existing standby policy. No readback or new bank is required.
    pub fn promote_to_fixed(
        self,
        point: &ForkPoint,
        selected: &VersionPin<FixedBundleVersion>,
    ) -> Result<(
        StateHandle<FixedBundleVersion>,
        VersionPin<FixedBundleVersion>,
    )> {
        selected.get().origin.check_group(self.base().get())?;
        Ok(self.promote_into(point, selected)?)
    }
}

impl FixedBundleVersion {
    /// Prepare a complete Host replica before installing a seed or publishing a
    /// candidate. The limit covers logical field bytes. A later step starts
    /// device-only again. Reapplying this to the same value reuses the copy.
    pub fn with_host_standby(mut self, host: &HostTensorAllocator, limit: usize) -> Result<Self> {
        let layout = self.origin.transfer(limit)?;
        if self.standby.is_none() {
            self.standby = Some(Arc::new(self.read_slots(host, layout)?));
        }
        Ok(self)
    }

    pub(super) fn into_slots(self, host: &HostTensorAllocator, limit: usize) -> Result<StateSlots> {
        let layout = self.origin.transfer(limit)?;
        if let Some(saved) = self.standby {
            return Ok(Arc::unwrap_or_clone(saved));
        }
        self.read_slots(host, layout)
    }

    pub(super) fn checkpoint(
        &self,
        host: &HostTensorAllocator,
        limit: usize,
    ) -> Result<StateSlots> {
        self.read_slots(host, self.origin.transfer(limit)?)
    }

    fn read_slots(&self, host: &HostTensorAllocator, layout: &Slots) -> Result<StateSlots> {
        self.read_reserved(layout, layout.reserve(host)?)
    }

    fn read_reserved(
        &self,
        layout: &Slots,
        mut tensors: Vec<PendingHostTensor>,
    ) -> Result<StateSlots> {
        if let Some(saved) = &self.standby {
            layout.check_count(saved)?;
            layout.visit_fields(saved, |i, field, tensor| {
                tensors[i]
                    .unique_host_bytes_mut()?
                    .copy_from_slice(field.bytes(tensor)?);
                Ok(())
            })?;
        } else {
            let mut outputs = tensors
                .iter_mut()
                .zip(&layout.fields)
                .map(|(t, f)| f.destination(t))
                .collect::<Result<Vec<_>>>()?;
            self.read(&mut outputs)?;
        }
        let mut tensors = tensors.into_iter().map(PendingHostTensor::publish);
        let mut values = Vec::with_capacity(layout.slots.len());
        for slot in &layout.slots {
            let spec = slot.binding.bundle_spec().expect("fixed bundle");
            let named = spec
                .fields
                .iter()
                .map(|field| field.name.as_str())
                .zip(&mut tensors)
                .collect();
            values.push((slot.name.as_str(), slot.binding.initial_fields(named)?));
        }
        StateSlots::new(&values)
    }
}

impl VersionPin<FixedBundleVersion> {
    /// Pin this version's prepared Host replica without touching the provider.
    /// The returned pin retains no device bank.
    pub fn host_standby(&self) -> Option<VersionPin<StateSlots>> {
        self.get()
            .standby
            .as_ref()
            .map(|copy| self.verified_replica(copy.clone()))
    }

    /// Export a fresh Host cut, without moving or reserving a writer.
    /// Copy an existing standby first, so a lost device cannot break capture.
    /// The limit covers the complete logical payload, excluding allocator
    /// padding and any provider-private scratch.
    pub fn host_checkpoint(
        &self,
        host: &HostTensorAllocator,
        limit: usize,
    ) -> Result<VersionPin<StateSlots>> {
        Ok(self.verified_replica(self.get().checkpoint(host, limit)?))
    }
}

impl VersionPin<StateSlots> {
    /// Resume on Host from a previously exported cut. This needs no device
    /// readback and works after the originating program has been dropped.
    pub fn take_over_fixed(
        &self,
        head: &StateHandle<FixedBundleVersion>,
    ) -> Result<StateHandle<StateSlots>> {
        let source = head.pin()?;
        Ok(head.transfer_to(&source, self.clone())?)
    }
}

impl FixedBundleProgram {
    // Compare only logical bindings. Recovery from a checkpoint must
    // never ask a provider to open or share the original snapshot.
    pub(super) fn field_order(&self, base: &FixedBundleVersion) -> Result<FeedbackFieldOrder> {
        let (Some(from), Some(to)) = (&base.origin.slots, &self.origin.slots) else {
            return Err(rejected(
                "local fixed bundle cannot cross programs. Bind named slots on both programs"
                    .into(),
            ));
        };
        to.field_order(from)
    }

    /// Pin the same completed bank for use on this program without an
    /// upload. Both programs must authorize the same complete logical slots.
    /// The EP may decline a field permutation or incompatible backing.
    /// No writer moves until take_over_replica.
    pub fn try_share(
        &self,
        source: &VersionPin<FixedBundleVersion>,
    ) -> Result<Option<VersionPin<FixedBundleVersion>>> {
        if self.owns(source.get()) {
            return Ok(Some(source.clone()));
        }
        Ok(self
            .import_bank(source.get())?
            .map(|shared| source.verified_replica(shared)))
    }

    // Private candidates have no public version. Import their storage with
    // exactly the same checks as an already committed snapshot.
    pub(super) fn import_bank(
        &self,
        base: &FixedBundleVersion,
    ) -> Result<Option<FixedBundleVersion>> {
        let order = self.field_order(base)?;
        let Some(mut replica) =
            self.origin
                .import_bank(&*self.kernel, &base.origin, &*base.value, &order)
        else {
            return Ok(None);
        };
        replica.standby = base.standby.clone();
        Ok(Some(replica))
    }

    /// Upload a read-only replica of the exact pin, without reserving,
    /// retiring or advancing a writer. The source may be historical.
    /// Fork the result to diverge, or promote a verified child through
    /// its original fork point. Neither operation needs a second upload.
    pub fn replicate(
        &mut self,
        source: &VersionPin<StateSlots>,
        upload: FixedBundleUpload,
    ) -> Result<VersionPin<FixedBundleVersion>> {
        let max_bytes = match upload {
            FixedBundleUpload::DeviceOnly { max_bytes }
            | FixedBundleUpload::KeepHost { max_bytes } => max_bytes,
        };
        let mut replica = self.upload(source.get(), max_bytes)?;
        if matches!(upload, FixedBundleUpload::KeepHost { .. }) {
            replica.standby = Some(source.shared_value().clone());
        }
        Ok(source.verified_replica(replica))
    }

    pub(super) fn upload(
        &mut self,
        slots: &StateSlots,
        max_bytes: usize,
    ) -> Result<FixedBundleVersion> {
        let value = self.origin.upload(&mut *self.kernel, slots, max_bytes)?;
        Ok(self.origin.version(value))
    }

    /// Move an idle Host or fixed writer onto a completed replica of its
    /// current version. No provider call, upload or free bank is needed.
    /// Retains the replica's existing standby policy. A failed move leaves
    /// the pin available for retry and never revokes the writer.
    pub fn take_over_replica<T>(
        &self,
        head: &StateHandle<T>,
        replica: &VersionPin<FixedBundleVersion>,
    ) -> Result<StateHandle<FixedBundleVersion>> {
        self.check(replica.get())?;
        // Only a verified replica can carry the writer's lineage and epoch
        // across representations. transfer_to also checks the physical pin
        // and writer under the same lock that retires all old aliases.
        Ok(head.transfer_to(&head.pin()?, replica.clone())?)
    }

    /// Resume a Host writer at its exact version. Failure leaves the
    /// original handle live unless a competing operation retired it.
    pub fn take_over_host(
        &mut self,
        head: &StateHandle<StateSlots>,
        source: &VersionPin<StateSlots>,
        upload: FixedBundleUpload,
    ) -> Result<StateHandle<FixedBundleVersion>> {
        head.check_transfer(source)?;
        let replica = self.replicate(source, upload)?;
        Ok(head.transfer_to(source, replica)?)
    }

    /// Restore a different program from a saved Host cut, even if the old
    /// device is inaccessible. Fail before upload on a stale or busy head.
    pub fn take_over_checkpoint(
        &mut self,
        head: &StateHandle<FixedBundleVersion>,
        checkpoint: &VersionPin<StateSlots>,
        upload: FixedBundleUpload,
    ) -> Result<StateHandle<FixedBundleVersion>> {
        let source = head.pin()?;
        checkpoint.version().check(source.version())?;
        head.check_transfer(&source)?;
        let replica = self.replicate(checkpoint, upload)?;
        Ok(head.transfer_to(&source, replica)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{state::BundleField, static_shape};

    #[test]
    fn sharing_moves_complete_slot_ranges_in_consumer_order() -> Result<()> {
        let owner = BundleOwner::new();
        let bindings = ["a", "b", "c"].map(|input| FixedBundleBinding {
            input,
            slot: input,
            owner: &owner,
        });
        let spec = |names: &[&str]| BundleSpec {
            schema: "test.v1".into(),
            fields: names
                .iter()
                .map(|name| BundleField {
                    name: (*name).into(),
                    dtype: DataType::Float32,
                    shape: static_shape([2]),
                })
                .collect(),
        };
        let one = spec(&["value"]);
        let pair = spec(&["hidden", "cell"]);
        let bind = |slots: [(&str, &BundleSpec); 3]| {
            Slots::bind(slots.into_iter(), &bindings).map(Option::unwrap)
        };
        let source = bind([("a", &one), ("b", &pair), ("c", &one)])?;
        let target = bind([("b", &pair), ("c", &one), ("a", &one)])?;
        let order = target.field_order(&source)?;
        assert_eq!(order.indices().unwrap(), [1, 2, 3, 0]);
        assert!(
            source
                .field_order(&target)?
                .through(&order, 4)
                .unwrap()
                .indices()
                .is_none()
        );
        // A permutation of fields *within* one logical schema is not a match.
        let wrong = bind([("b", &spec(&["cell", "hidden"])), ("c", &one), ("a", &one)])?;
        let err = wrong.field_order(&source).unwrap_err();
        assert!(err.to_string().contains("slot \"b\""), "{err}");
        Ok(())
    }
}

impl NamedPorts {
    fn host_views<'a, 'b: 'a>(
        &'a self,
        feeds: impl Iterator<Item = Result<(&'b str, crate::HostTensorRef<'b>)>>,
    ) -> Result<Vec<TensorView<'a>>> {
        let mut named = HashMap::with_capacity(self.fields.len());
        for feed in feeds {
            let (name, value) = feed?;
            if named.insert(name, value).is_some() {
                return Err(rejected(format!(
                    "duplicate fixed input {name:?}, bind each port once across links and feeds"
                )));
            }
        }
        let mut views = Vec::with_capacity(self.fields.len());
        for (name, field) in &self.fields {
            let value = named.remove(name.as_str()).ok_or_else(|| {
                rejected(format!(
                    "missing fixed input {name:?}, supply a tensor link or a named Host feed"
                ))
            })?;
            views.push(field.feed(name, value)?);
        }
        if let Some(name) = named.keys().next() {
            return Err(rejected(format!(
                "unknown fixed tensor input {name:?}, bind only ordinary ports and supply opaque inputs through slots"
            )));
        }
        Ok(views)
    }
}

impl Origin {
    fn import_bank(
        self: &Arc<Self>,
        kernel: &dyn FixedBundleKernel,
        source: &Origin,
        bank: &dyn FeedbackSnapshot,
        order: &FeedbackFieldOrder,
    ) -> Option<FixedBundleVersion> {
        if self.device != source.device {
            return None;
        }
        Some(self.version(kernel.share_snapshot(bank, order)?))
    }

    fn upload(
        &self,
        kernel: &mut dyn FixedBundleKernel,
        slots: &StateSlots,
        max_bytes: usize,
    ) -> Result<Box<dyn FeedbackSnapshot>> {
        let layout = self.upload_layout(slots, max_bytes)?;
        let mut inputs = Vec::with_capacity(layout.fields.len());
        layout.visit_fields(slots, |_, field, tensor| {
            inputs.push(field.source(tensor)?);
            Ok(())
        })?;
        kernel
            .seed(&inputs)
            .map_err(|e| self.error("checkpoint upload", e))
    }
}

mod invocation;
pub(in crate::state) use invocation::{FixedBase, FixedInvocation, FixedStep};

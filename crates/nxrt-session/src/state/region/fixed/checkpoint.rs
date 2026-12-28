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

struct Field {
    dtype: DataType,
    shape: Vec<usize>,
    strides: Vec<i64>,
}

// Tie the raw EP view's lifetime to the actual Host allocation as well as
// the shape. The EP may only access this storage during the call.
impl Field {
    fn destination<'a>(&'a self, tensor: &'a mut PendingHostTensor) -> Result<TensorMut<'a>> {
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

    fn source<'a>(&'a self, tensor: &'a Tensor) -> Result<TensorView<'a>> {
        if tensor.dtype != self.dtype || tensor.shape != self.shape {
            return Err(rejected(format!(
                "checkpoint field has {:?} {:?}, expected {:?} {:?}. Restore a matching static profile",
                tensor.dtype, tensor.shape, self.dtype, self.shape
            )));
        }
        Ok(TensorView::new(
            DevicePtr(tensor.try_as_host_bytes()?.as_ptr().cast()),
            self.dtype,
            &self.shape,
            &self.strides,
            tensor.device(),
        ))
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
    // Exact binding sets may use different physical orders. Validate the
    // whole group even when an early mismatch rules out direct sharing.
    fn matches_order(&self, source: &Self) -> Result<bool> {
        if source.slots.len() != self.slots.len() {
            return Err(rejected(format!(
                "fixed bundle sharing requires all {} source slots, got {}. Bind the entire atomic group",
                source.slots.len(),
                self.slots.len()
            )));
        }
        let mut index = None;
        for (a, b) in source.slots.iter().zip(&self.slots) {
            let from = if a.name == b.name {
                a
            } else {
                let by_name = index.get_or_insert_with(|| {
                    source
                        .slots
                        .iter()
                        .map(|s| (s.name.as_str(), s))
                        .collect::<HashMap<_, _>>()
                });
                *by_name.get(b.name.as_str()).ok_or_else(|| rejected(format!(
                    "missing fixed bundle slot {:?} in the source. Bind the same logical slots on both programs",
                    b.name
                )))?
            };
            b.binding
                .clone()
                .intersect(from.binding.clone())
                .map_err(|e| {
                    rejected(format!("cannot share fixed bundle slot {:?}: {e}", b.name))
                })?;
        }
        Ok(index.is_none())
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

    fn read_slots(&self, host: &HostTensorAllocator, layout: &Slots) -> Result<StateSlots> {
        // Acquire the whole cut before the first provider read. A late
        // allocation or read failure must release even already-filled fields.
        let mut tensors = layout
            .fields
            .iter()
            .enumerate()
            .map(|(index, f)| {
                host.zeros(f.dtype, f.shape.clone())
                    .map(PendingHostTensor::new)
                    .map_err(|source| SessionError::CheckpointAllocation {
                        index,
                        bytes: layout.bytes,
                        source,
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut outputs = tensors
            .iter_mut()
            .zip(&layout.fields)
            .map(|(t, f)| f.destination(t))
            .collect::<Result<Vec<_>>>()?;
        self.read(&mut outputs)?;
        drop(outputs);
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
    /// The limit covers the complete logical payload, excluding allocator
    /// padding and any provider-private scratch.
    pub fn host_checkpoint(
        &self,
        host: &HostTensorAllocator,
        limit: usize,
    ) -> Result<VersionPin<StateSlots>> {
        let layout = self.get().origin.transfer(limit)?;
        Ok(self.verified_replica(self.get().read_slots(host, layout)?))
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
    pub(super) fn matches_slot_order(&self, base: &FixedBundleVersion) -> Result<bool> {
        let (Some(from), Some(to)) = (&base.origin.slots, &self.origin.slots) else {
            return Err(rejected(
                "local fixed bundle cannot cross programs. Bind named slots on both programs"
                    .into(),
            ));
        };
        to.matches_order(from)
    }

    /// Pin the same completed bank for use on this program without an
    /// upload. Both programs must authorize the same ordered logical slots.
    /// A different physical order or EP decline returns None. Use a Host checkpoint
    /// for conversion or reordering. No writer moves until take_over_replica.
    pub fn try_share(
        &self,
        source: &VersionPin<FixedBundleVersion>,
    ) -> Result<Option<VersionPin<FixedBundleVersion>>> {
        let base = source.get();
        if Arc::ptr_eq(&base.origin, &self.origin) {
            return Ok(Some(source.clone()));
        }
        if !self.matches_slot_order(base)? || self.device() != base.origin.device {
            return Ok(None);
        }
        Ok(self.kernel.share_snapshot(&*base.value).map(|shared| {
            let mut replica = self.origin.version(shared);
            replica.standby = base.standby.clone();
            source.verified_replica(replica)
        }))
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
        let slots = source.get();
        let layout = self.origin.upload_layout(slots, max_bytes)?;
        // Borrow dense checkpoint fields directly. A retargeted plan may
        // have a different input order. Never discard an unrelated slot.
        let mut fields = layout.fields.iter();
        let mut inputs = Vec::with_capacity(layout.fields.len());
        for slot in &layout.slots {
            let values = slot.binding.fixed_fields(slots.get(&slot.name)?)?;
            for (t, f) in values.iter().zip(&mut fields) {
                inputs.push(f.source(t)?);
            }
        }
        let value = self
            .kernel
            .seed(&inputs)
            .map_err(|e| self.origin.error("checkpoint upload", e))?;
        let mut replica = self.origin.version(value);
        if matches!(upload, FixedBundleUpload::KeepHost { .. }) {
            replica.standby = Some(source.shared_value().clone());
        }
        Ok(source.verified_replica(replica))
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

//! Logical state only. Rebind each field to the receiving program's owner.
use super::*;
use crate::managed::{SlotRestoreEstimate, SlotRestoreGroup};
use anyhow::ensure;
use nxrt_ir::{DataType as Dtype, state::KvHistory};
use nxrt_session::{
    HostTensorAllocator,
    state::{HostTransferFootprint, SharedStateInput, StateSlots},
};
use std::collections::BTreeMap;

/// The explicit API binds a caller-supplied deployment digest. Generation
/// binds the admitted package in a separate domain and carries token counts.
#[derive(Clone, Copy)]
pub(crate) enum SlotFileSource {
    Explicit([u8; 32]),
    Generation,
}

pub(crate) struct SlotFile<'a> {
    pub slots: &'a BTreeMap<String, (nxrt_metadata::SlotInitializer, SharedStateInput)>,
    pub allocator: &'a HostTensorAllocator,
    pub source: SlotFileSource,
    pub program: [u8; 32],
    pub limits: WorkflowStateFileLimits,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
enum Layout {
    Initial,
    Committed { turn: u64, slots: Vec<Slot> },
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Slot {
    name: String,
    // None is a logical KV pair. Some identifies an ordered TensorBundle.
    schema: Option<String>,
    fields: Vec<Field>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Field {
    name: String,
    dtype: i32,
    shape: Vec<usize>,
}

impl Field {
    fn kind(&self) -> anyhow::Result<Dtype> {
        Dtype::from_onnx(self.dtype)
            .filter(|d| d.bit_size() >= 8)
            .with_context(|| {
                format!(
                    "checkpoint field {:?} needs a byte-addressable numeric dtype, got {}",
                    self.name, self.dtype
                )
            })
    }

    fn bytes(&self) -> anyhow::Result<u64> {
        let bytes =
            nxrt_ir::checked_expected_bytes(self.kind()?, &self.shape).with_context(|| {
                format!(
                    "checkpoint field {:?} shape {:?} overflows, use a smaller value",
                    self.name, self.shape
                )
            })?;
        Ok(u64::try_from(bytes)?)
    }
}

impl Slot {
    fn shapes(&self) -> Vec<&[usize]> {
        self.fields.iter().map(|f| f.shape.as_slice()).collect()
    }

    fn logical_bytes(&self) -> anyhow::Result<u64> {
        self.fields
            .iter()
            .try_fold(0, |n, field| add(n, field.bytes()?))
    }

    fn import_cost(&self, input: &SharedStateInput) -> anyhow::Result<HostTransferFootprint> {
        if self.schema.is_some() {
            return Ok(HostTransferFootprint {
                retained_bytes: self.logical_bytes()?,
                scratch_bytes: 0,
            });
        }
        input
            .kv_row_import_footprint(self.history()?)
            .with_context(|| format!("price checkpoint slot {:?} before restoring", self.name))
    }

    fn history(&self) -> anyhow::Result<KvHistory> {
        if let [k, v] = self.fields.as_slice()
            && k.name == "key"
            && v.name == "value"
            && k.kind()? == Dtype::Float32
            && v.kind()? == Dtype::Float32
            && let [batch, heads, length, key_width] = k.shape.as_slice()
            && let [_, _, _, value_width] = v.shape.as_slice()
            && k.shape[..3] == v.shape[..3]
        {
            return Ok(KvHistory {
                batch: *batch,
                heads: *heads,
                length: *length,
                key_width: *key_width,
                value_width: *value_width,
            });
        }
        anyhow::bail!(
            "slot {:?} requires matching rank-four FP32 key and value fields, restore a complete KV pair",
            self.name
        )
    }
}

impl Inventory for Layout {
    const MARKER: &'static [u8; 8] = b"NXRTWS04";

    fn measure(
        &self,
        mut entries: usize,
        mut bytes: u64,
        limits: WorkflowStateFileLimits,
    ) -> anyhow::Result<(usize, u64)> {
        let Self::Committed { turn, slots } = self else {
            return Ok((entries, bytes));
        };
        ensure!(
            *turn != u64::MAX,
            "exhausted checkpoint turn, restore an earlier cut"
        );
        entries = entries
            .checked_add(slots.len())
            .context("checkpoint slot count overflow")?;
        for slot in slots {
            entries = entries
                .checked_add(slot.fields.len())
                .context("checkpoint field count overflow")?;
            if slot.schema.is_none() {
                let rows = slot.history()?.length;
                ensure!(
                    rows <= limits.max_logical_tokens,
                    "slot {:?} has {rows} KV rows, raise max_logical_tokens within capacity",
                    slot.name
                );
            }
            for field in &slot.fields {
                ensure!(
                    field.shape.len() <= limits.max_entries,
                    "slot {:?} exceeds checkpoint rank limit",
                    slot.name
                );
                bytes = add(bytes, field.bytes()?)?;
            }
        }
        Ok((entries, bytes))
    }
}

// A peer envelope has a distinct marker. It contains the checked slot
// inventory but cannot restore any slot without its private immutable pin.
#[derive(Serialize, Deserialize)]
struct PeerLayout(Layout);

impl Inventory for PeerLayout {
    const MARKER: &'static [u8; 8] = b"NXRTWP02";
    fn measure(
        &self,
        entries: usize,
        bytes: u64,
        limits: WorkflowStateFileLimits,
    ) -> anyhow::Result<(usize, u64)> {
        let (entries, _) = self.0.measure(entries, 0, limits)?;
        Ok((entries, bytes))
    }
}

pub(crate) struct SharedSlotPin {
    domain: std::sync::Weak<()>,
    frame: Option<Arc<StateSlots>>,
    bytes: u64,
}

impl SharedSlotPin {
    fn check_domain(
        &self,
        backend: &crate::managed::ManagedBackend,
        allow_rebind: bool,
    ) -> anyhow::Result<bool> {
        let same_domain = self.domain.ptr_eq(&Arc::downgrade(backend.peer_domain()));
        ensure!(
            same_domain || allow_rebind,
            "shared slots belong to a different worker factory, capture MigratableSlots, Host or Disk before reloading"
        );
        Ok(same_domain)
    }

    fn validate(
        &self,
        file: &SlotFile<'_>,
        manifest: &Manifest<PeerLayout>,
        same_domain: bool,
    ) -> anyhow::Result<()> {
        let layout = &manifest.components.0;
        file.validate(layout, manifest)?;
        ensure!(
            self.frame.is_some() == matches!(layout, Layout::Committed { .. }),
            "shared slot pin disagrees with its checkpoint, restore the original cut"
        );
        let Some(frame) = &self.frame else {
            return Ok(());
        };
        if !same_domain {
            // Foreign owners need migration negotiation instead.
            return Ok(());
        }
        for (name, (_, input)) in file.slots {
            input.validate(frame.get(name)?).with_context(|| {
                format!("cannot share slot {name:?}, restore on a compatible sibling worker")
            })?;
        }
        Ok(())
    }

    pub(crate) fn logical_bytes(&self) -> u64 {
        self.bytes
    }
}

struct SlotCut {
    layout: Layout,
    maps: CommittedWorkflowSessionState,
    contract: FileContract,
    bound: u64,
    _metadata: crate::ProcessorExternalAdmission,
}

impl SlotFile<'_> {
    pub(super) fn identity(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(Layout::MARKER);
        match self.source {
            SlotFileSource::Explicit(artifacts) => hash.update(artifacts),
            SlotFileSource::Generation => hash.update(b"nxrt.managed.generation.v1"),
        }
        hash.update(self.program);
        hash.finalize().into()
    }

    fn contract(&self, runtime: &WorkflowRuntime) -> anyhow::Result<FileContract> {
        self.limits.validate()?;
        if matches!(self.source, SlotFileSource::Explicit(_)) {
            ensure!(
                runtime.session_continuation_cell().is_none(),
                "managed checkpoint cannot reconstruct generation accounting, use an explicit tensor workflow"
            );
        }
        Ok(FileContract {
            identity: self.identity(),
            limits: self.limits,
        })
    }

    // Bound escaped strings and decimal dimensions before allocating the
    // inventory. A bundle's rank is fixed even if extents are dynamic.
    fn metadata_bound(&self) -> anyhow::Result<u64> {
        let text = |s: &str| {
            (s.len() as u64)
                .checked_mul(6)
                .context("escaped checkpoint name size overflows")
        };
        let mut bytes = 128;
        for (name, (_, input)) in self.slots {
            bytes = add(bytes, add(128, text(name)?)?)?;
            if let Some(spec) = input.bundle_spec() {
                bytes = add(bytes, text(&spec.schema)?)?;
                for field in &spec.fields {
                    let dims = (field.shape.len() as u64)
                        .checked_mul(32)
                        .context("checkpoint rank size overflows")?;
                    bytes = add(bytes, add(add(128, text(&field.name)?)?, dims)?)?;
                }
            } else {
                // Two named rank-four fields.
                bytes = add(bytes, 512)?;
            }
        }
        Ok(bytes)
    }

    fn layout(&self, frame: &StateSlots, turn: u64) -> anyhow::Result<Layout> {
        let mut slots = Vec::with_capacity(self.slots.len());
        for (name, (_, input)) in self.slots {
            let value = frame.get(name)?;
            input.validate(value)?;
            value
                .check_exact_export()
                .with_context(|| format!("cannot checkpoint slot {name:?}"))?;
            let (schema, fields) = if let Some(spec) = input.bundle_spec() {
                let shapes = value.field_shapes()?;
                ensure!(
                    spec.fields.len() == shapes.len(),
                    "incomplete bundle in slot {name:?}, check the schema"
                );
                (
                    Some(spec.schema.clone()),
                    spec.fields
                        .iter()
                        .zip(shapes)
                        .map(|(f, shape)| Field {
                            name: f.name.clone(),
                            dtype: f.dtype.to_onnx(),
                            shape: shape.to_vec(),
                        })
                        .collect(),
                )
            } else {
                let h = value.history()?;
                (
                    None,
                    [("key", h.key_width), ("value", h.value_width)]
                        .into_iter()
                        .map(|(id, width)| Field {
                            name: id.into(),
                            dtype: Dtype::Float32.to_onnx(),
                            shape: vec![h.batch, h.heads, h.length, width],
                        })
                        .collect(),
                )
            };
            slots.push(Slot {
                name: name.clone(),
                schema,
                fields,
            });
        }
        Ok(Layout::Committed { turn, slots })
    }

    fn validate<C>(&self, layout: &Layout, manifest: &Manifest<C>) -> anyhow::Result<()> {
        let Layout::Committed { slots, .. } = layout else {
            ensure!(
                matches!(self.source, SlotFileSource::Generation)
                    && manifest.logical_tokens == 0
                    && manifest.cells.iter().all(|cell| cell.tensor.is_none())
                    && manifest.outputs.iter().all(|out| out.streams.is_empty())
                    && manifest.effects.iter().all(|(_, cursor)| *cursor == 0),
                "initial checkpoint requires a managed session without committed data, restore a complete cut"
            );
            return Ok(());
        };
        ensure!(
            slots.len() == self.slots.len(),
            "incomplete checkpoint slot inventory, restore the entire group"
        );
        for ((name, (_, input)), slot) in self.slots.iter().zip(slots) {
            ensure!(
                name == &slot.name,
                "checkpoint expected slot {name:?}, got {:?}, restore canonical slot order",
                slot.name
            );
            if let Some(spec) = input.bundle_spec() {
                ensure!(
                    slot.schema.as_ref() == Some(&spec.schema)
                        && slot.fields.len() == spec.fields.len(),
                    "slot {name:?} needs complete schema {:?}, restore its original fields",
                    spec.schema
                );
                for (f, target) in slot.fields.iter().zip(&spec.fields) {
                    ensure!(
                        f.name == target.name && f.kind()? == target.dtype,
                        "slot {name:?} field {:?} differs from the declared name or dtype, use the original schema",
                        target.name
                    );
                }
                input
                    .check_bundle_shapes(&slot.shapes())
                    .with_context(|| format!("cannot restore slot {name:?}"))?;
            } else {
                ensure!(
                    slot.schema.is_none(),
                    "slot {name:?} expects KV, restore a key/value pair"
                );
                input
                    .check_exact_kv_import(slot.history()?)
                    .with_context(|| format!("cannot restore slot {name:?}"))?;
            }
        }
        Ok(())
    }

    fn validate_serialized(&self, manifest: &Manifest<Layout>) -> anyhow::Result<()> {
        if matches!(self.source, SlotFileSource::Explicit(_)) {
            ensure!(
                manifest.logical_tokens == 0,
                "unexpected generation accounting, restore an explicit workflow cut"
            );
        }
        self.validate(&manifest.components, manifest)
    }

    // Only a serialized restore needs block/pair staging. A peer envelope
    // prices the actual pin after checksum and authority verification.
    fn restore_bounds(&self, layout: &Layout) -> anyhow::Result<Vec<HostTransferFootprint>> {
        let (Some(_), Layout::Committed { slots, .. }) =
            (self.limits.max_restore_slot_host_bytes, layout)
        else {
            return Ok(Vec::new());
        };
        let mut total = HostTransferFootprint::default();
        let mut bounds = Vec::new();
        bounds
            .try_reserve_exact(slots.iter().filter(|slot| slot.schema.is_none()).count())
            .context("reserve KV restore bounds, release Host memory or reduce slot count")?;
        for ((_, input), slot) in self.slots.values().zip(slots) {
            let bound = slot.import_cost(input)?;
            total.include_serial(bound)?;
            if slot.schema.is_none() {
                bounds.push(bound);
            }
        }
        self.limits.check_slot_restore(total)?;
        Ok(bounds)
    }

    fn read(
        &self,
        layout: Layout,
        bounds: Vec<HostTransferFootprint>,
        source: &mut dyn Read,
    ) -> anyhow::Result<Option<(StateSlots, u64)>> {
        let Layout::Committed { turn, slots } = layout else {
            return Ok(None);
        };
        let mut values = Vec::with_capacity(self.slots.len());
        let mut bounds = bounds.into_iter();
        for ((name, (_, input)), slot) in self.slots.iter().zip(slots) {
            let state = if slot.schema.is_none() {
                let bound = self
                    .limits
                    .max_restore_slot_host_bytes
                    .map(|_| bounds.next().context("missing KV restore admission"))
                    .transpose()?;
                input.read_kv_rows_with_limit(slot.history()?, self.allocator, source, bound)
            } else {
                input.read_bundle_fields(&slot.shapes(), self.allocator, source)
            }
            .with_context(|| {
                format!("restore checkpoint slot {name:?} under the destination owner")
            })?;
            values.push((name.as_str(), state));
        }
        Ok(Some((StateSlots::new(&values)?, turn)))
    }

    fn write(&self, frame: &StateSlots, sink: &mut dyn Write) -> anyhow::Result<()> {
        let mut writer = std::io::BufWriter::new(sink);
        let result = self.slots.iter().try_for_each(|(name, (_, input))| {
            let value = frame.get(name)?;
            let (kind, result) = if input.bundle_spec().is_some() {
                ("TensorBundle", value.write_bundle_fields(&mut writer))
            } else {
                ("KV", value.write_kv_rows(self.allocator, &mut writer))
            };
            let result = result
                .map_err(anyhow::Error::from)
                .and_then(|()| Ok(writer.flush()?));
            result.with_context(|| {
                format!("write {kind} slot {name:?}, discard partial output and retry")
            })
        });
        // Never retry a failed checkpoint write in BufWriter::drop.
        let _ = writer.into_parts();
        result
    }
}

impl WorkflowRuntime {
    pub(crate) fn write_slot_file<W: std::io::Write>(
        &self,
        session: &str,
        frame: Option<&StateSlots>,
        logical_tokens: usize,
        file: SlotFile<'_>,
        writer: impl FnOnce(u64) -> anyhow::Result<W>,
    ) -> anyhow::Result<(SessionStateFileSummary, W)> {
        let SlotCut {
            layout,
            maps,
            contract,
            bound,
            _metadata,
        } = self.prepare_slot_cut(session, frame, logical_tokens, &file)?;
        let manifest = self.file_manifest(&maps, logical_tokens, layout)?;
        self.encode_file(&maps, manifest, contract, bound, writer, |sink| {
            frame.map_or(Ok(()), |frame| file.write(frame, sink))
        })
    }

    fn prepare_slot_cut(
        &self,
        session: &str,
        frame: Option<&StateSlots>,
        logical_tokens: usize,
        file: &SlotFile<'_>,
    ) -> anyhow::Result<SlotCut> {
        let contract = file.contract(self)?;
        let scope = &self.worker.session_allocation_scope;
        let bound = add(self.metadata_bound(session)?, file.metadata_bound()?)?;
        let _metadata = scope.reserve_external(
            bound
                .checked_mul(16)
                .context("checkpoint metadata size overflows")?,
            ProcessorAllocationRole::Scratch,
        )?;
        let layout = match frame {
            Some(frame) => file.layout(frame, self.session_turn_version(session))?,
            None => Layout::Initial,
        };
        let maps = self.capture_committed_maps(session, scope)?;
        if frame.is_none() {
            maps.require_initial(logical_tokens)?;
        }
        Ok(SlotCut {
            layout,
            maps,
            contract,
            bound,
            _metadata,
        })
    }

    pub(crate) fn capture_shared_slots<W: Write>(
        &self,
        session: &str,
        logical_tokens: usize,
        limits: WorkflowStateFileLimits,
        writer: impl FnOnce(u64) -> anyhow::Result<W>,
    ) -> anyhow::Result<(W, SharedSlotPin)> {
        let backend = self
            .backend
            .managed
            .as_ref()
            .context(
                "shared slots require a managed package, use Host or Disk for tensor workflows",
            )?
            .try_borrow()
            .context("wait for the managed turn before pinning slots")?;
        let domain = Arc::downgrade(backend.peer_domain());
        let frame = backend.committed_slots(session);
        let SlotCut {
            layout,
            maps,
            contract,
            bound,
            _metadata,
        } = self.prepare_slot_cut(
            session,
            frame.map(Arc::as_ref),
            logical_tokens,
            &backend.session_file(limits)?,
        )?;
        let (_, bytes) = layout.measure(0, 0, limits)?;
        let manifest = self.file_manifest(&maps, logical_tokens, PeerLayout(layout))?;
        let prepare = |encoded| {
            let total = add(bytes, encoded)?;
            ensure!(
                total <= limits.max_bytes,
                "shared transfer needs {bytes} logical slot bytes and {encoded} encoded bytes, \
                 raise max_bytes to {total} within your retention budget"
            );
            writer(encoded)
        };
        let (_, encoded) =
            self.encode_file(&maps, manifest, contract, bound, prepare, |_| Ok(()))?;
        Ok((
            encoded,
            SharedSlotPin {
                domain,
                frame: frame.cloned(),
                bytes,
            },
        ))
    }

    pub(crate) fn estimate_managed_restore(
        &self,
        reader: &mut impl Read,
        limits: WorkflowStateFileLimits,
        shared: Option<(&SharedSlotPin, bool)>,
    ) -> anyhow::Result<SlotRestoreEstimate> {
        let backend = self
            .backend
            .managed
            .as_ref()
            .context(
                "slot estimates require a managed workflow, choose a worker with opaque slots",
            )?
            .try_borrow()
            .context("wait for the managed turn before estimating slot storage")?;
        let file = backend.session_file(limits)?;
        let Some((pin, allow_rebind)) = shared else {
            return self.estimate_slot_file(file, reader);
        };
        let same_domain = pin.check_domain(&backend, allow_rebind)?;
        let inventory = self.read_inventory::<PeerLayout>(
            reader,
            file.contract(self)?,
            &self.worker.session_allocation_scope,
        )?;
        pin.validate(&file, &inventory.manifest, same_domain)?;
        match &pin.frame {
            Some(frame) => backend.estimate_pinned_slots(self, frame, pin.bytes, limits),
            None => SlotRestoreEstimate::new(limits, BTreeMap::new()),
        }
    }

    pub(crate) fn estimate_slot_file(
        &self,
        file: SlotFile<'_>,
        reader: &mut impl Read,
    ) -> anyhow::Result<SlotRestoreEstimate> {
        let inventory = self.read_inventory::<Layout>(
            reader,
            file.contract(self)?,
            &self.worker.session_allocation_scope,
        )?;
        file.validate_serialized(&inventory.manifest)?;
        let mut groups = BTreeMap::new();
        if let Layout::Committed { slots, .. } = &inventory.manifest.components {
            // validate_serialized proved canonical order and complete coverage.
            for (name, group) in self.resolved_state_plan().opaque_slots().groups() {
                let mut cost = SlotRestoreGroup::default();
                for id in group.binding.slots.keys() {
                    let index = slots.binary_search_by(|s| s.name.cmp(id)).map_err(|_| {
                        anyhow::anyhow!("missing slot {id:?}, restore a complete checkpoint")
                    })?;
                    let slot = &slots[index];
                    cost.imported_slots += 1;
                    cost.import_bytes = add(cost.import_bytes, slot.logical_bytes()?)?;
                    cost.host
                        .include_serial(slot.import_cost(&file.slots[id].1)?)?;
                }
                groups.insert(name.clone(), cost);
            }
        }
        SlotRestoreEstimate::new(file.limits, groups)
    }

    pub(crate) fn restore_shared_slots(
        &self,
        target: &str,
        pin: &SharedSlotPin,
        allow_rebind: bool,
        reader: &mut impl Read,
        limits: WorkflowStateFileLimits,
    ) -> anyhow::Result<SessionStateFileSummary> {
        self.require_session_idle(target)?;
        let mut backend = self
            .backend
            .managed
            .as_ref()
            .context("pinned slots require a compatible managed destination")?
            .try_borrow_mut()
            .context("wait for the managed turn before restoring slots")?;
        let same_domain = pin.check_domain(&backend, allow_rebind)?;
        let file = backend.session_file(limits)?;
        let decoded = self.decode_file(
            reader,
            file.contract(self)?,
            &self.worker.session_allocation_scope,
            |manifest: &Manifest<PeerLayout>| pin.validate(&file, manifest, same_domain),
            |_, (), _, _| Ok(()),
        )?;
        let slots = match &pin.frame {
            Some(frame) if !same_domain => {
                Some(backend.rebind_pinned_slots(frame, pin.bytes, limits)?)
            }
            _ => pin.frame.clone(),
        };
        self.install_managed_cut(&mut backend, target, slots, decoded.maps)?;
        Ok(decoded.summary)
    }

    fn decode_slot_file(
        &self,
        file: SlotFile<'_>,
        reader: &mut impl Read,
    ) -> anyhow::Result<DecodedFile<Option<(StateSlots, u64)>>> {
        let contract = file.contract(self)?;
        self.decode_file(
            reader,
            contract,
            &self.worker.session_allocation_scope,
            |manifest: &Manifest<Layout>| {
                file.validate_serialized(manifest)?;
                file.restore_bounds(&manifest.components)
            },
            |layout, bounds, source, _| file.read(layout, bounds, source),
        )
    }

    pub(super) fn restore_managed_file(
        &self,
        backend: &mut crate::managed::ManagedBackend,
        target: &str,
        reader: &mut impl Read,
        limits: WorkflowStateFileLimits,
    ) -> anyhow::Result<SessionStateFileSummary> {
        let decoded = self.decode_slot_file(backend.session_file(limits)?, reader)?;
        let slots = decoded.components.map(|(slots, _)| Arc::new(slots));
        self.install_managed_cut(backend, target, slots, decoded.maps)?;
        Ok(decoded.summary)
    }

    pub(crate) fn read_slot_file(
        &self,
        session: &str,
        file: SlotFile<'_>,
        reader: &mut impl Read,
    ) -> anyhow::Result<StateSlots> {
        let decoded = self.decode_slot_file(file, reader)?;
        let (slots, turn) = decoded
            .components
            .context("explicit checkpoint requires initialized slots")?;
        let mut maps = decoded.maps;
        maps.turn_version = turn;
        self.install_session_fork(
            session,
            WorkflowSessionSnapshot {
                maps,
                managed: None,
                native_components: None,
            },
            None,
        )?;
        Ok(slots)
    }
}

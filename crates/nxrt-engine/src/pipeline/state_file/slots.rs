//! Logical state only. Rebind each field to the receiving program's owner.
use super::*;
use anyhow::ensure;
use nxrt_ir::{DataType as Dtype, state::KvHistory};
use nxrt_session::{
    HostTensorAllocator, PendingHostTensor, Tensor,
    state::{SharedStateInput, StateSlots},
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
#[serde(deny_unknown_fields)]
struct Layout {
    turn: u64,
    slots: Vec<Slot>,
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

    fn read(
        &self,
        source: &mut dyn Read,
        allocator: &HostTensorAllocator,
    ) -> anyhow::Result<Tensor> {
        let dtype = self.kind()?;
        let mut value = PendingHostTensor::new(allocator.zeros(dtype, self.shape.clone())?);
        let bytes = value.unique_host_bytes_mut()?;
        source.read_exact(bytes).with_context(|| {
            format!(
                "read checkpoint field {:?}, restore an intact file",
                self.name
            )
        })?;
        ensure!(
            dtype != Dtype::Bool || bytes.iter().all(|&b| b <= 1),
            "invalid Bool field {:?}, restore an intact file",
            self.name
        );
        Ok(value.publish())
    }
}

impl Slot {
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
    const MARKER: &'static [u8; 8] = b"NXRTWS02";

    fn measure(
        &self,
        mut entries: usize,
        mut bytes: u64,
        limits: WorkflowStateFileLimits,
    ) -> anyhow::Result<(usize, u64)> {
        ensure!(
            self.turn != u64::MAX,
            "exhausted checkpoint turn, restore an earlier cut"
        );
        entries = entries
            .checked_add(self.slots.len())
            .context("checkpoint slot count overflow")?;
        for slot in &self.slots {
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
        Ok(Layout { turn, slots })
    }

    fn validate(&self, layout: &Layout) -> anyhow::Result<()> {
        ensure!(
            layout.slots.len() == self.slots.len(),
            "incomplete checkpoint slot inventory, restore the entire group"
        );
        for ((name, (_, input)), slot) in self.slots.iter().zip(&layout.slots) {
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
                        f.name == target.name
                            && f.kind()? == target.dtype
                            && f.shape.len() == target.shape.len()
                            && target
                                .shape
                                .iter()
                                .zip(&f.shape)
                                .all(|(d, n)| d.as_static().is_none_or(|v| v == *n)),
                        "slot {name:?} field {:?} differs from the declared name, dtype or shape, use the original schema",
                        target.name
                    );
                }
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

    fn read(&self, layout: Layout, source: &mut dyn Read) -> anyhow::Result<(StateSlots, u64)> {
        let mut values = Vec::with_capacity(self.slots.len());
        for ((name, (_, input)), slot) in self.slots.iter().zip(layout.slots) {
            let state = if let [k, v] = slot.fields.as_slice()
                && slot.schema.is_none()
            {
                let pair = [
                    k.read(source, self.allocator)?,
                    v.read(source, self.allocator)?,
                ];
                input.check_exact_kv_import(slot.history()?)?;
                input.initial(name, pair)
            } else {
                let fields = slot
                    .fields
                    .iter()
                    .map(|f| Ok((f.name.as_str(), f.read(source, self.allocator)?)))
                    .collect::<anyhow::Result<Vec<_>>>()?;
                input.initial_fields(fields)
            }
            .with_context(|| {
                format!("restore checkpoint slot {name:?} under the destination owner")
            })?;
            values.push((name.as_str(), state));
        }
        Ok((StateSlots::new(&values)?, layout.turn))
    }

    fn write(&self, frame: &StateSlots, sink: &mut dyn Write) -> anyhow::Result<()> {
        for (name, (_, input)) in self.slots {
            let value = frame.get(name)?;
            if input.bundle_spec().is_some() {
                for (_, tensor) in value.export_fields_in(self.allocator)? {
                    sink.write_all(tensor.try_as_host_bytes()?)?;
                }
            } else {
                for tensor in value.export_in(self.allocator)? {
                    sink.write_all(tensor.try_as_host_bytes()?)?;
                }
            }
        }
        Ok(())
    }
}

impl WorkflowRuntime {
    pub(crate) fn write_slot_file<W: std::io::Write>(
        &self,
        session: &str,
        frame: &StateSlots,
        logical_tokens: usize,
        file: SlotFile<'_>,
        writer: impl FnOnce(u64) -> anyhow::Result<W>,
    ) -> anyhow::Result<(WorkflowStateFileSummary, W)> {
        let contract = file.contract(self)?;
        let scope = &self.worker.session_allocation_scope;
        let bound = add(self.metadata_bound(session)?, file.metadata_bound()?)?;
        let _metadata = scope.reserve_external(
            bound
                .checked_mul(16)
                .context("checkpoint metadata size overflows")?,
            ProcessorAllocationRole::Scratch,
        )?;
        let layout = file.layout(frame, self.session_turn_version(session))?;
        let maps = self.capture_committed_maps(session, scope)?;
        let manifest = self.file_manifest(&maps, logical_tokens, layout)?;
        self.encode_file(&maps, manifest, contract, bound, writer, |sink| {
            file.write(frame, sink)
        })
    }

    fn decode_slot_file(
        &self,
        file: SlotFile<'_>,
        reader: &mut impl Read,
    ) -> anyhow::Result<DecodedFile<(StateSlots, u64)>> {
        let contract = file.contract(self)?;
        self.decode_file(
            reader,
            contract,
            &self.worker.session_allocation_scope,
            |manifest: &Manifest<Layout>| {
                if matches!(file.source, SlotFileSource::Explicit(_)) {
                    ensure!(
                        manifest.logical_tokens == 0,
                        "unexpected generation accounting, restore an explicit workflow cut"
                    );
                }
                file.validate(&manifest.components)
            },
            |layout, source, _| file.read(layout, source),
        )
    }

    pub(super) fn restore_managed_file(
        &self,
        backend: &mut crate::managed::ManagedBackend,
        target: &str,
        reader: &mut impl Read,
        limits: WorkflowStateFileLimits,
    ) -> anyhow::Result<WorkflowStateFileSummary> {
        let decoded = self.decode_slot_file(backend.session_file(limits)?, reader)?;
        let (slots, _) = decoded.components;
        let publish = backend.prepare_restore(target, slots)?;
        let version = self.prepare_session_replacement_version(target)?;
        decoded.maps.install(&self.worker, target, version)?;
        publish();
        Ok(decoded.summary)
    }

    pub(crate) fn read_slot_file(
        &self,
        session: &str,
        file: SlotFile<'_>,
        reader: &mut impl Read,
    ) -> anyhow::Result<StateSlots> {
        let decoded = self.decode_slot_file(file, reader)?;
        let (slots, turn) = decoded.components;
        let mut maps = decoded.maps;
        maps.turn_version = turn;
        self.install_session_fork(
            session,
            WorkflowSessionSnapshot {
                maps,
                managed: None,
                native_components: None,
            },
        )?;
        Ok(slots)
    }
}

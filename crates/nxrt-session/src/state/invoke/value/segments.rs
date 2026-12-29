//! Persistent append-only Host fields. Each tail owns just the caller's
//! detached step. No stored chunk points at a session or a mutable buffer.
use super::*;
use crate::HostTensorAllocator;

struct Chunk {
    step: Tensor,
    previous: Option<Arc<Chunk>>,
}

impl Chunk {
    fn newest_first(&self) -> impl Iterator<Item = &Chunk> {
        std::iter::successors(Some(self), |c| c.previous.as_deref())
    }
}

impl Drop for Chunk {
    fn drop(&mut self) {
        // A long stream must not recurse once per token. Stop when another
        // branch still owns the prefix, even under concurrent final drops.
        let mut link = self.previous.take();
        while let Some(mut chunk) = link.and_then(Arc::into_inner) {
            link = chunk.previous.take();
        }
    }
}

pub(super) struct Segments {
    // Always a dense, single-field bundle, even after a branch or handoff.
    pub(super) base: StateValue,
    pub(super) bytes: usize,
    pub(super) shape: Vec<usize>,
    axis: usize,
    tail: Arc<Chunk>,
}

impl Segments {
    pub(super) fn record_storage<'a>(&'a self, units: &mut StateStorageUnits<'a>) -> Result<()> {
        self.base.record_storage(units)?;
        let mut tail = Some(&self.tail);
        while let Some(chunk) = tail {
            units.record(
                chunk,
                0,
                StateUnitBytes {
                    allocated: chunk.step.try_as_host_bytes()?.len() as u64,
                    copied_on_write: 0,
                },
            )?;
            tail = chunk.previous.as_ref();
        }
        Ok(())
    }

    // Only a link to this exact parent proves a recoverable boundary.
    // Siblings may have the same shape and owner but different contents.
    pub(super) fn parent_rows(&self, previous: &StateValue) -> Option<usize> {
        match (&self.tail.previous, previous.0.as_ref()) {
            (None, Snapshot::Bundle(_, fields)) if Arc::ptr_eq(&self.base.0, &previous.0) => {
                Some(fields[0].shape[self.axis])
            }
            (Some(tail), Snapshot::Segments(parent))
                if self.axis == parent.axis
                    && Arc::ptr_eq(&self.base.0, &parent.base.0)
                    && Arc::ptr_eq(tail, &parent.tail) =>
            {
                Some(parent.shape[self.axis])
            }
            _ => None,
        }
    }

    // Walk only the discarded suffix. A trajectory selects complete steps,
    // so a cut inside a chunk would be a broken recovery plan.
    pub(super) fn fork_prefix(&self, rows: usize) -> Result<StateValue> {
        let total = self.shape[self.axis];
        let unavailable = || {
            rejected(format!(
                "cannot recover {rows} of {total} rows on axis {} at a segment boundary, retain the original version",
                self.axis
            ))
        };
        if rows >= total {
            return Err(unavailable());
        }
        if rows == self.base.field_rows(self.axis)? {
            return Ok(self.base.clone());
        }
        let mut tail = &self.tail;
        let mut length = total;
        while length > rows {
            length -= tail.step.shape[self.axis];
            tail = tail.previous.as_ref().ok_or_else(unavailable)?;
        }
        if length != rows {
            return Err(unavailable());
        }
        let mut shape = self.shape.clone();
        shape[self.axis] = rows;
        let prefix = Self {
            base: self.base.clone(),
            bytes: self.bytes / total * rows,
            shape,
            axis: self.axis,
            tail: tail.clone(),
        };
        Ok(StateValue(Arc::new(Snapshot::Segments(Box::new(prefix)))))
    }

    // The wire order is the dense Concat order, even when the append axis
    // follows several outer dimensions. Reverse the links in small runs.
    // Only index every RUNth chunk, even for single-byte steps. Never
    // recurse or retain another version.
    fn visit_bytes(&self, mut visit: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        const RUN: usize = 128;
        let mut runs = Vec::new();
        for first in self.tail.newest_first().step_by(RUN) {
            runs.try_reserve(1).map_err(|err| rejected(format!(
                "cannot index TensorBundle segments on axis {}: {err}, free Host memory before exporting",
                self.axis
            )))?;
            runs.push(first);
        }

        let base = self.base.dense().expect("dense base")[0].try_as_host_bytes()?;
        let lanes = self.shape[..self.axis].iter().product::<usize>();
        let mut parts = [&[][..]; RUN];
        for lane in 0..lanes {
            let slice = |bytes: &[u8]| {
                let width = bytes.len() / lanes;
                lane * width..(lane + 1) * width
            };
            visit(&base[slice(base)])?;
            for first in runs.iter().rev() {
                let mut start = RUN;
                for chunk in first.newest_first().take(RUN) {
                    let bytes = chunk.step.try_as_host_bytes()?;
                    start -= 1;
                    parts[start] = &bytes[slice(bytes)];
                }
                for part in &parts[start..] {
                    visit(part)?;
                }
            }
        }
        Ok(())
    }

    // Concat interleaves the segments once per outer lane. Walk newest
    // first, writing backwards within each lane, without a staging Vec.
    pub(super) fn materialize(&self, allocator: Option<&HostTensorAllocator>) -> Result<Tensor> {
        let owner;
        let allocator = match allocator {
            Some(a) => a,
            None => {
                owner = self.tail.step.host_tensor_allocator()?;
                &owner
            }
        };
        Ok(
            allocator.fill(self.tail.step.dtype, self.shape.clone(), |dst| {
                if dst.is_empty() {
                    return Ok(());
                }
                let lanes = self.shape[..self.axis].iter().product::<usize>();
                let width = dst.len() / lanes;
                let mut end = width;
                let chunks = self.tail.newest_first();
                let base = &self.base.dense().expect("dense base")[0];
                for t in chunks.map(|c| &c.step).chain([base]) {
                    let src = t.try_as_host_bytes()?;
                    if src.is_empty() {
                        continue;
                    }
                    let n = src.len() / lanes;
                    for (out, part) in dst.chunks_exact_mut(width).zip(src.chunks_exact(n)) {
                        out[end - n..end].copy_from_slice(part);
                    }
                    end -= n;
                }
                debug_assert_eq!(end, 0);
                Ok(())
            })?,
        )
    }
}

impl StateValue {
    /// Write the dense Host bytes of each TensorBundle field in schema order.
    /// No names, shapes or framing are included. The caller owns the stream
    /// and must discard partial writes. Use a buffered writer for small steps.
    /// The source stays immutable, including across forks and failed writes.
    pub fn write_bundle_fields(&self, writer: &mut dyn std::io::Write) -> Result<()> {
        let binding = self.bundle().ok_or_else(|| {
            rejected("expected TensorBundle, use write_kv_rows for KVCache".into())
        })?;
        let mut write = |index: usize, bytes: &[u8]| {
            writer
                .write_all(bytes)
                .map_err(|source| crate::SessionError::BundleFieldIo {
                    operation: "write",
                    schema: binding.spec.schema.clone(),
                    field: binding.spec.fields[index].name.clone(),
                    source,
                })
        };
        match self.0.as_ref() {
            Snapshot::Segments(parts) => parts.visit_bytes(|bytes| write(0, bytes)),
            Snapshot::Bundle(_, fields) => {
                for (i, field) in fields.iter().enumerate() {
                    write(i, field.try_as_host_bytes()?)?;
                }
                Ok(())
            }
            Snapshot::Kv(_) => unreachable!("checked bundle"),
        }
    }

    pub(in super::super) fn bind_fields(
        &self,
        spec: &state::BundleSpec,
        symbols: &mut HashMap<nxrt_ir::SymbolId, usize>,
    ) -> Result<()> {
        match self.0.as_ref() {
            Snapshot::Segments(s) => bundle::bind_symbols(spec, [s.shape.as_slice()], symbols),
            Snapshot::Bundle(_, fields) => {
                bundle::bind_symbols(spec, fields.iter().map(|t| t.shape.as_slice()), symbols)
            }
            Snapshot::Kv(_) => unreachable!("validated bundle"),
        }
    }

    pub(in super::super) fn projected_bundle(
        &self,
        allocator: Option<&HostTensorAllocator>,
    ) -> Result<Self> {
        let Snapshot::Segments(parts) = self.0.as_ref() else {
            unreachable!("segmented bundle")
        };
        let binding = parts.base.bundle().expect("bundle base").clone();
        Ok(Self::from_bundle(
            binding,
            Box::new([parts.materialize(allocator)?]),
        ))
    }

    fn field_shape(&self) -> Result<&[usize]> {
        match self.0.as_ref() {
            Snapshot::Segments(s) => Ok(&s.shape),
            Snapshot::Bundle(_, fields) if fields.len() == 1 => Ok(&fields[0].shape),
            _ => Err(rejected(
                "expected a single-field TensorBundle, bind the append input to its matching slot"
                    .into(),
            )),
        }
    }

    pub(in super::super) fn field_rows(&self, axis: usize) -> Result<usize> {
        self.field_shape()?.get(axis).copied().ok_or_else(|| {
            rejected(format!(
                "missing append axis {axis}, supply a matching TensorBundle"
            ))
        })
    }

    /// The selected graph output proves a direct Concat of this input and
    /// one public step. Retain no bytes from the rejected end of that step.
    pub(in super::super) fn accept_field_rows(
        &self,
        prior: &Self,
        axis: usize,
        start: usize,
        accepted: NonZeroUsize,
    ) -> Result<Self> {
        // A projected result contains old and new rows. A storage-only
        // writer has already separated the step from its immutable base.
        let (source, offset) = match self.0.as_ref() {
            Snapshot::Segments(s) => (&s.tail.step, 0),
            Snapshot::Bundle(_, fields) => (&fields[0], start),
            Snapshot::Kv(_) => unreachable!("validated field append"),
        };
        // A different growing axis requires a new contiguous anchor.
        let rebase = matches!(prior.0.as_ref(), Snapshot::Segments(s) if s.axis != axis);
        let (offset, keep) = if rebase {
            (0, start + accepted.get())
        } else {
            (offset, accepted.get())
        };
        let mut shape = source.shape.clone();
        let rows = shape[axis];
        shape[axis] = keep;
        let bytes = source.try_as_host_bytes()?;
        let block = source
            .host_tensor_allocator()?
            .fill(source.dtype, shape, |dst| {
                if !dst.is_empty() {
                    let lanes = source.shape[..axis].iter().product::<usize>();
                    let stride = bytes.len() / lanes;
                    let begin = offset * (stride / rows);
                    let width = dst.len() / lanes;
                    for (src, out) in bytes.chunks_exact(stride).zip(dst.chunks_exact_mut(width)) {
                        out.copy_from_slice(&src[begin..begin + width]);
                    }
                }
                Ok(())
            })?;
        if rebase {
            return Ok(Self::from_bundle(
                prior.bundle().expect("validated field").clone(),
                Box::new([block]),
            ));
        }
        let mut shape = prior.field_shape()?.to_vec();
        shape[axis] += accepted.get();
        // Both sums are bounded by the checked full candidate.
        let payload = prior.export_bytes()? + block.try_as_host_bytes()?.len();
        Ok(prior.attach(axis, shape, payload, block))
    }

    /// Called after checking owner, schema and all public dimensions. The
    /// admitted step shares every non-append dimension with the input field.
    pub(in super::super) fn append_field(
        &self,
        axis: usize,
        step: Input<'_>,
        allocator: &HostTensorAllocator,
        retain: bool,
    ) -> Result<Option<Self>> {
        let mut shape = self.field_shape()?.to_vec();
        let data = step.bytes()?;
        let overflow = || {
            rejected(format!(
                "TensorBundle append exceeds the Host tensor limit on axis {axis}, shorten the history or step {:?}",
                step.shape()
            ))
        };
        shape[axis] = shape[axis]
            .checked_add(step.shape()[axis])
            .filter(|n| i64::try_from(*n).is_ok())
            .ok_or_else(overflow)?;
        let bytes = self
            .export_bytes()?
            .checked_add(data.len())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(overflow)?;
        if !retain {
            return Ok(None);
        }
        if step.shape()[axis] == 0 {
            return Ok(Some(self.clone()));
        }
        let step = allocator.from_raw(step.dtype(), step.shape().to_vec(), data)?;
        Ok(Some(self.attach(axis, shape, bytes, step)))
    }

    fn attach(&self, axis: usize, shape: Vec<usize>, bytes: usize, step: Tensor) -> Self {
        let (base, previous) = match self.0.as_ref() {
            Snapshot::Segments(s) => {
                debug_assert_eq!(s.axis, axis);
                (&s.base, Some(&s.tail))
            }
            Snapshot::Bundle(..) => (self, None),
            Snapshot::Kv(_) => unreachable!("proven bundle append"),
        };
        // The first block is already the entire contiguous field. A reader
        // can borrow it directly until a later append introduces a seam.
        if shape == step.shape {
            let binding = base.bundle().expect("proven bundle").clone();
            return Self::from_bundle(binding, Box::new([step]));
        }
        let parts = Segments {
            base: base.clone(),
            bytes,
            shape,
            axis,
            tail: Arc::new(Chunk {
                step,
                previous: previous.cloned(),
            }),
        };
        Self(Arc::new(Snapshot::Segments(Box::new(parts))))
    }
}

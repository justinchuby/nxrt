//! Persistent append-only Host fields. Each tail owns just the caller's
//! detached step. No stored chunk points at a session or a mutable buffer.
use super::*;
use crate::HostTensorAllocator;

struct Chunk {
    step: Tensor,
    previous: Option<Arc<Chunk>>,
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
    shape: Vec<usize>,
    axis: usize,
    tail: Arc<Chunk>,
}

impl Segments {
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
                let chunks =
                    std::iter::successors(Some(self.tail.as_ref()), |c| c.previous.as_deref());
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

    pub(in super::super) fn join_segments(
        &self,
        allocator: &HostTensorAllocator,
    ) -> Result<Option<Tensor>> {
        match self.0.as_ref() {
            Snapshot::Segments(s) => Ok(Some(s.materialize(Some(allocator))?)),
            _ => Ok(None),
        }
    }

    pub(in super::super) fn projected_bundle(&self) -> Result<Self> {
        let Snapshot::Segments(parts) = self.0.as_ref() else {
            unreachable!("segmented bundle")
        };
        let binding = parts.base.bundle().expect("bundle base").clone();
        Ok(Self::from_bundle(
            binding,
            Box::new([parts.materialize(None)?]),
        ))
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
        let (base, previous, mut shape) = match self.0.as_ref() {
            Snapshot::Segments(s) => {
                debug_assert_eq!(s.axis, axis);
                (&s.base, Some(&s.tail), s.shape.clone())
            }
            Snapshot::Bundle(_, fields) => (self, None, fields[0].shape.clone()),
            Snapshot::Kv(_) => unreachable!("proven bundle append"),
        };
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
        // The first block is already the entire contiguous field. A reader
        // can borrow it directly until a later append introduces a seam.
        if shape == step.shape {
            let binding = base.bundle().expect("proven bundle").clone();
            return Ok(Some(Self::from_bundle(binding, Box::new([step]))));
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
        Ok(Some(Self(Arc::new(Snapshot::Segments(Box::new(parts))))))
    }
}

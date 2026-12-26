//! Transactional execution over prepared spatial frame-bank graphs.

use anyhow::{Context, Result, ensure};
use nxrt_session::{
    Tensor,
    state::{InvocationSession, StateHandle, StateValue, VersionPin},
};

/// A committed frame bank and its caller-owned frame-to-slot metadata.
pub struct FrameBankSnapshot<M> {
    bank: StateValue,
    metadata: M,
}

impl<M> FrameBankSnapshot<M> {
    pub fn metadata(&self) -> &M {
        &self.metadata
    }
}

pub struct FrameBankRead {
    pub features: Tensor,
    pub positions: Tensor,
    pub pointers: Tensor,
}

pub struct FrameBankEntry<'a> {
    pub slot: usize,
    pub features: &'a Tensor,
    pub positions: &'a Tensor,
    pub pointer: &'a Tensor,
}

/// Executes a read-only and a write-only frame-bank graph sharing one bundle
/// schema and owner. Graph construction and frame selection stay with the caller.
pub struct FrameBankRuntime<M> {
    reader: InvocationSession,
    writer: InvocationSession,
    state: StateHandle<FrameBankSnapshot<M>>,
}

impl<M> FrameBankRuntime<M> {
    pub fn new(
        reader: InvocationSession,
        writer: InvocationSession,
        seed_fields: Vec<(&str, Tensor)>,
        metadata: M,
    ) -> Result<Self> {
        let reader_input = reader.shared_state_input("prior_frames")?;
        let writer_input = writer.shared_state_input("prior_frames")?;
        let input = reader_input
            .intersect(writer_input)
            .context("frame-bank reader and writer must share a bundle schema and owner")?;
        let bank = input
            .initial_fields(seed_fields)
            .context("initialize the frame bank with its complete seed fields")?;
        Ok(Self {
            reader,
            writer,
            state: StateHandle::new(FrameBankSnapshot { bank, metadata }),
        })
    }

    pub fn pin(&self) -> Result<VersionPin<FrameBankSnapshot<M>>> {
        self.state.pin().context("pin the committed frame bank")
    }

    /// Read from a pinned version, including an older committed version.
    pub fn read(
        &mut self,
        prior: &VersionPin<FrameBankSnapshot<M>>,
        slots: &[i64],
        offsets: &[i64],
        pointer_slots: &[i64],
    ) -> Result<FrameBankRead> {
        ensure!(
            slots.len() == offsets.len(),
            "provide one relative offset per selected frame slot"
        );
        ensure!(
            slots
                .iter()
                .chain(pointer_slots)
                .chain(offsets)
                .all(|&n| n >= 0),
            "frame slots and relative offsets must be nonnegative"
        );
        let indices = |values: &[i64]| Tensor::from_i64(&[values.len()], values);
        let result = self
            .reader
            .invoke(
                &[
                    ("read_slots", &indices(slots)?),
                    ("relative_offsets", &indices(offsets)?),
                    ("read_pointer_slots", &indices(pointer_slots)?),
                ],
                &[("prior_frames", &prior.get().bank)],
            )
            .context("read selected frame-bank history")?;
        Ok(FrameBankRead {
            features: result.tensor("memory_features")?.clone(),
            positions: result.tensor("memory_positions")?.clone(),
            pointers: result.tensor("frame_pointers")?.clone(),
        })
    }

    /// Apply replacements privately and commit them alongside their metadata.
    /// An invalid entry, stale prior, or failed invocation publishes nothing.
    pub fn commit(
        &mut self,
        prior: &VersionPin<FrameBankSnapshot<M>>,
        entries: &[FrameBankEntry<'_>],
        metadata: M,
    ) -> Result<VersionPin<FrameBankSnapshot<M>>> {
        let ticket = self
            .state
            .reserve(prior.version())
            .context("reserve the frame-bank version used for inference")?;
        let mut bank = prior.get().bank.clone();
        for entry in entries {
            let slot = i64::try_from(entry.slot).context("frame-bank slot must fit Int64")?;
            let slot = Tensor::from_i64(&[1], &[slot])?;
            let result = self
                .writer
                .invoke(
                    &[
                        ("write_slot", &slot),
                        ("frame_features", entry.features),
                        ("frame_positions", entry.positions),
                        ("frame_pointer", entry.pointer),
                    ],
                    &[("prior_frames", &bank)],
                )
                .with_context(|| format!("stage frame-bank replacement at slot {}", entry.slot))?;
            bank = result.state("next_frames")?.clone();
        }
        ticket
            .publish_pinned(FrameBankSnapshot { bank, metadata })
            .context("publish the frame bank and metadata together")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, TensorData, WeightRef};
    use nxrt_loader::WeightStore;
    use nxrt_mobius::{
        builder::{Limits, Parameter},
        component::TensorBinding,
        models::spatial_frame_bank::SpatialFrameBank,
    };
    use nxrt_session::{ExecutionProviderOrder, cpu_allocator, state::BundleOwner};
    use std::{num::NonZeroUsize, sync::Arc};

    #[test]
    fn frame_bank_runtime_rolls_back_failed_batch_and_rejects_stale_writes() {
        let model = SpatialFrameBank {
            capacity: NonZeroUsize::new(2).unwrap(),
            pixels: NonZeroUsize::MIN,
            memory_width: NonZeroUsize::MIN,
            pointer_width: NonZeroUsize::MIN,
        };
        let limits = Limits {
            max_nodes: 64,
            max_inline_bytes: 4096,
        };
        let temporal = Parameter::new(TensorBinding {
            name: "temporal".into(),
            storage_dtype: DataType::Float32,
            storage_shape: vec![1; 4],
            logical_shape: vec![1; 4],
            packed_format: None,
        });
        let mut reader = model.build_read(&temporal, limits).unwrap();
        let weight = reader
            .values()
            .iter()
            .find_map(|(id, v)| (v.name.as_deref() == Some("temporal")).then_some(id))
            .unwrap();
        reader.set_initializer(
            weight,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![1; 4], 0f32.to_le_bytes().to_vec())
                    .into(),
            ),
        );
        let owner = BundleOwner::new();
        let session = |graph, owner| {
            InvocationSession::new(
                graph,
                Arc::new(WeightStore::new()),
                ExecutionProviderOrder::new(cpu_allocator()),
                &[("prior_frames", owner)],
            )
            .unwrap()
        };
        let reader = session(reader, owner.clone());
        let writer = session(model.build_write(limits).unwrap(), owner);
        let seed = vec![
            (
                "features",
                Tensor::zeros(DataType::BFloat16, vec![2, 1, 1, 1]).unwrap(),
            ),
            (
                "positions",
                Tensor::zeros(DataType::Float32, vec![2, 1, 1, 1]).unwrap(),
            ),
            (
                "pointers",
                Tensor::zeros(DataType::Float32, vec![2, 1, 1]).unwrap(),
            ),
        ];
        let mut runtime = FrameBankRuntime::new(reader, writer, seed, 0).unwrap();
        let prior = runtime.pin().unwrap();
        let features = Tensor::zeros(DataType::BFloat16, vec![1, 1, 1]).unwrap();
        let positions = Tensor::from_f32(&[1, 1, 1], &[3.]).unwrap();
        let pointer = Tensor::from_f32(&[1, 1], &[7.]).unwrap();
        let entry = |slot| FrameBankEntry {
            slot,
            features: &features,
            positions: &positions,
            pointer: &pointer,
        };
        assert!(runtime.commit(&prior, &[entry(0), entry(2)], 1).is_err());
        assert_eq!(*runtime.pin().unwrap().get().metadata(), 0);
        assert_eq!(
            runtime
                .read(&prior, &[0], &[0], &[0])
                .unwrap()
                .pointers
                .to_vec_f32(),
            [0.]
        );
        let committed = runtime.commit(&prior, &[entry(0), entry(1)], 2).unwrap();
        assert_eq!(*committed.get().metadata(), 2);
        let rows = runtime.read(&committed, &[1, 0], &[0, 0], &[1]).unwrap();
        assert_eq!(rows.positions.to_vec_f32(), [3., 3.]);
        assert_eq!(rows.pointers.to_vec_f32(), [7.]);
        assert!(runtime.commit(&prior, &[entry(1)], 3).is_err());
        assert_eq!(*runtime.pin().unwrap().get().metadata(), 2);
    }
}

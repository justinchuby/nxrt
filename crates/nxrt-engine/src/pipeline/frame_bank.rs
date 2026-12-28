//! Transactional execution over prepared spatial frame-bank graphs.

use anyhow::{Context, Result, ensure};
use nxrt_ir::Dim;
use nxrt_session::{
    InferenceSession, Tensor,
    state::{InvocationSession, StateHandle, StateValue, VersionPin},
};
use std::num::NonZeroUsize;

mod detector;
pub use detector::{DetectedFrame, FrameDetector, FrameDetectorPrompt, PyramidFrameDetector};
mod prompt;
pub use prompt::{EncodedFramePrompt, FramePromptEncoder};
mod external_masks;
pub use external_masks::{
    ExternalMaskFrame, ExternalMaskFrameInitializer, ExternalMaskPrediction,
    InitializedExternalMaskBatch,
};
mod mask_projection;
mod memory;
pub use mask_projection::FrameMaskProjector;
pub use memory::{EncodedFrameMemory, FrameMemoryEncoder, PlannedFrameMemory};
mod propagation;
pub use propagation::{FrameHistory, FramePropagation, FramePropagationInput, PropagatedFrame};
mod slots;
mod update;
pub use slots::{FrameBankSlots, FrameHistoryKind, PlacedFrame};
mod vision;
pub use update::{
    ExternalFrameUpdate, FramePredictionRequest, FrameUpdatePlan, FrameUpdateResult,
    FrameUpdateRuntime, PropagatedFrameUpdate,
};
pub use vision::{
    EncodedTrackingFrameRequest, PreparedTrackingFrame, PreprocessedTrackingFrameRequest,
    TrackingFrameRequest, TrackingFrameRuntime, TrackingFrameVision,
};

fn output_indices<const N: usize>(
    session: &InferenceSession,
    names: [&str; N],
) -> Result<[usize; N]> {
    let mut indices = [0; N];
    for (index, name) in indices.iter_mut().zip(names) {
        *index = session
            .outputs()
            .iter()
            .position(|port| port.name == name)
            .with_context(|| {
                format!("missing output {name:?}; provide a graph that declares this port")
            })?;
    }
    Ok(indices)
}

fn clone_output(outputs: &[Tensor], index: usize) -> Result<Tensor> {
    outputs.get(index).cloned().with_context(|| {
        format!(
            "prepared graph returned {} outputs; expected output index {index}",
            outputs.len()
        )
    })
}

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

#[derive(Clone, Copy)]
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
        let input = Self::shared_input(&reader, &writer)?;
        let bank = input
            .initial_fields(seed_fields)
            .context("initialize the frame bank with its complete seed fields")?;
        Ok(Self::from_seed(reader, writer, bank, metadata))
    }

    /// Initialize a new bank using the graphs' common bundle schema. Resolve
    /// the shared batch dimension explicitly; reject multiple unresolved symbols.
    /// The budget covers the complete seed, not later versions.
    /// No slot is logically occupied until the caller commits its placement.
    pub fn new_zeroed(
        reader: InvocationSession,
        writer: InvocationSession,
        batch: NonZeroUsize,
        max_seed_bytes: NonZeroUsize,
        metadata: M,
    ) -> Result<Self> {
        let input = Self::shared_input(&reader, &writer)?;
        let spec = input
            .bundle_spec()
            .context("frame-bank seed requires a TensorBundle input")?;
        let mut total = 0usize;
        let mut batch_symbol = None;
        let fields = spec.fields.iter().map(|field| {
            let shape = field.shape.iter().map(|dim| match dim {
                Dim::Static(size) => Ok(*size),
                Dim::Symbolic(symbol) => {
                    ensure!(
                        *batch_symbol.get_or_insert(*symbol) == *symbol,
                        "frame-bank field {:?} has another dynamic dimension besides batch; supply explicit seed tensors",
                        field.name
                    );
                    Ok(batch.get())
                }
            }).collect::<Result<Vec<_>>>()?;
            let bytes = shape.iter()
                .try_fold(field.dtype.byte_size(), |bytes, &size| bytes.checked_mul(size))
                .with_context(|| format!("frame-bank field {:?} size overflows; use a smaller bank", field.name))?;
            total = total.checked_add(bytes).context("frame-bank seed size overflows; use a smaller bank")?;
            Ok((field.name.as_str(), field.dtype, shape))
        }).collect::<Result<Vec<_>>>()?;
        ensure!(
            total <= max_seed_bytes.get(),
            "frame-bank seed needs {total} bytes, exceeding its {max_seed_bytes}-byte budget; reduce bank capacity or raise the seed budget"
        );
        let fields = fields
            .into_iter()
            .map(|(name, dtype, shape)| {
                let tensor = Tensor::zeros(dtype, shape)
                    .with_context(|| format!("allocate zeroed frame-bank field {name:?}"))?;
                Ok((name, tensor))
            })
            .collect::<Result<Vec<_>>>()?;
        let bank = input
            .initial_fields(fields)
            .context("bind the zeroed frame-bank seed")?;
        Ok(Self::from_seed(reader, writer, bank, metadata))
    }

    fn shared_input(
        reader: &InvocationSession,
        writer: &InvocationSession,
    ) -> Result<nxrt_session::state::SharedStateInput> {
        let reader_input = reader.shared_state_input("prior_frames")?;
        let writer_input = writer.shared_state_input("prior_frames")?;
        reader_input
            .intersect(writer_input)
            .context("frame-bank reader and writer must share a bundle schema and owner")
    }

    fn from_seed(
        reader: InvocationSession,
        writer: InvocationSession,
        bank: StateValue,
        metadata: M,
    ) -> Self {
        Self {
            reader,
            writer,
            state: StateHandle::new(FrameBankSnapshot { bank, metadata }),
        }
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
    use nxrt_ir::{DataType, Graph, TensorData, WeightRef};
    use nxrt_loader::WeightStore;
    use nxrt_mobius::{
        builder::{GraphBuilder, Limits, Parameter},
        component::TensorBinding,
        models::spatial_frame_bank::SpatialFrameBank,
    };
    use nxrt_session::{ExecutionProviderOrder, cpu_allocator, state::BundleOwner};
    use std::{num::NonZeroUsize, sync::Arc};

    pub(super) fn bank_fixture() -> FrameBankRuntime<i32> {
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
        FrameBankRuntime::new(reader, writer, seed, 0).unwrap()
    }

    #[test]
    fn frame_bank_runtime_rolls_back_failed_batch_and_rejects_stale_writes() {
        let mut runtime = bank_fixture();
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

    pub(super) fn external_mask_fixture() -> (ExternalMaskFrameInitializer, FrameMemoryEncoder) {
        let limits = Limits {
            max_nodes: 32,
            max_inline_bytes: 1024,
        };
        let tensor_session =
            |graph: Graph| nxrt_session::InferenceSession::from_graph(graph).unwrap();
        let dims = || vec![1.into(); 4];
        let mut prediction = GraphBuilder::new(limits);
        let mask = prediction
            .input("input_masks", DataType::Float32, dims())
            .unwrap();
        prediction
            .input("image_embeddings", DataType::Float32, dims())
            .unwrap();
        prediction
            .input("high_res_features.0", DataType::Float32, dims())
            .unwrap();
        prediction
            .input("high_res_features.1", DataType::Float32, dims())
            .unwrap();
        let mut op = prediction.ops();
        let high = op.add(&mask, &mask).unwrap();
        let pointer = op.reshape_to(&mask, &[1, 1]).unwrap();
        let score = op.reshape_to(&mask, &[1, 1, 1]).unwrap();
        for (name, value) in [
            ("selected_mask_logits", &mask),
            ("high_res_mask_logits", &high),
            ("iou_scores", &pointer),
            ("object_score_logits", &score),
            ("object_pointer", &pointer),
        ] {
            prediction.output(name, value).unwrap();
        }
        let mut memory = GraphBuilder::new(limits);
        let coarse = memory
            .input("vision_features", DataType::Float32, vec![1.into(); 3])
            .unwrap();
        let mask_logits = memory
            .input("mask_logits", DataType::Float32, dims())
            .unwrap();
        let score = memory
            .input("object_score_logits", DataType::Float32, vec![1.into(); 2])
            .unwrap();
        let mut op = memory.ops();
        let mask_logits = op.reshape_to(&mask_logits, &[1, 1, 1]).unwrap();
        let score = op.reshape_to(&score, &[1, 1, 1]).unwrap();
        let encoded = op.add(&coarse, &mask_logits).unwrap();
        let positions = op.add(&encoded, &score).unwrap();
        let features = op.cast(&positions, DataType::BFloat16).unwrap();
        memory.output("memory_features", &features).unwrap();
        memory.output("memory_positions", &positions).unwrap();
        let memory = memory.finish().unwrap();
        let propagation_encoder = FrameMemoryEncoder::new(tensor_session(memory.clone())).unwrap();
        let initializer = ExternalMaskFrameInitializer::new(
            tensor_session(prediction.finish().unwrap()),
            tensor_session(memory),
        )
        .unwrap();
        (initializer, propagation_encoder)
    }

    #[test]
    fn frame_bank_runtime_external_mask_batch_publishes_only_after_encoding() {
        let (mut initializer, mut propagation_encoder) = external_mask_fixture();
        let mut bank = bank_fixture();
        let prior = bank.pin().unwrap();
        let coarse = Tensor::zeros(DataType::Float32, vec![1; 4]).unwrap();
        let rows = Tensor::from_f32(&[1; 3], &[10.]).unwrap();
        let a = Tensor::from_f32(&[1; 4], &[2.]).unwrap();
        let b = Tensor::from_f32(&[1; 4], &[3.]).unwrap();
        let invalid = Tensor::zeros(DataType::Int64, vec![1; 3]).unwrap();
        let frame = |slot, mask, vision_features| ExternalMaskFrame {
            slot,
            mask,
            image_embeddings: &coarse,
            vision_features,
            fine_features: &coarse,
            middle_features: &coarse,
        };
        let error = initializer
            .commit_batch(
                &mut bank,
                &prior,
                &[],
                &[frame(0, &a, &rows), frame(1, &b, &invalid)],
                1,
            )
            .err()
            .expect("second frame must fail before publication");
        let error = format!("{error:#}");
        assert!(
            error.contains("frame-bank slot 1") && error.contains("encode the external prediction")
        );
        assert_eq!(bank.pin().unwrap().version(), prior.version());
        let committed = initializer
            .commit_batch(
                &mut bank,
                &prior,
                &[],
                &[frame(1, &b, &rows), frame(0, &a, &rows)],
                2,
            )
            .unwrap();
        assert_eq!(*committed.version.get().metadata(), 2);
        assert_eq!(committed.predictions[0].slot, 1);
        assert_eq!(
            committed.predictions[0].high_res_mask_logits.to_vec_f32(),
            [6.]
        );
        let rows = bank
            .read(&committed.version, &[0, 1], &[0, 0], &[1, 0])
            .unwrap();
        assert_eq!(rows.positions.to_vec_f32(), [16., 19.]);
        assert_eq!(rows.features.dtype, DataType::BFloat16);
        let expected = [16., 19.]
            .into_iter()
            .flat_map(|value| half::bf16::from_f32(value).to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(rows.features.try_as_host_bytes().unwrap(), expected);
        assert_eq!(rows.pointers.to_vec_f32(), [3., 2.]);

        let prior = committed.version;
        let raw_rows = Tensor::from_f32(&[1; 3], &[10.]).unwrap();
        let planned_logits = Tensor::from_f32(&[1; 4], &[6.]).unwrap();
        let planned_score = Tensor::from_f32(&[1, 1], &[-10.]).unwrap();
        let pointer = Tensor::from_f32(&[1; 2], &[13.]).unwrap();
        let memory = propagation_encoder
            .encode(&raw_rows, &planned_logits, &planned_score)
            .unwrap();
        let propagated = [memory.entry(1, &pointer)];
        assert_eq!(bank.pin().unwrap().version(), prior.version());
        let conflict = initializer
            .commit_batch(
                &mut bank,
                &prior,
                &propagated,
                &[frame(1, &a, &raw_rows)],
                3,
            )
            .err()
            .expect("propagated and initialized entries cannot replace the same slot");
        assert!(format!("{conflict:#}").contains("duplicate frame-bank slot 1"));
        assert_eq!(bank.pin().unwrap().version(), prior.version());
        let failure = initializer
            .commit_batch(&mut bank, &prior, &propagated, &[frame(0, &b, &invalid)], 3)
            .err()
            .expect("initialization failure must also discard propagated entries");
        assert!(format!("{failure:#}").contains("encode the external prediction"));
        assert_eq!(bank.pin().unwrap().version(), prior.version());
        let mixed = initializer
            .commit_batch(
                &mut bank,
                &prior,
                &propagated,
                &[frame(0, &b, &raw_rows)],
                4,
            )
            .unwrap();
        assert_eq!(*mixed.version.get().metadata(), 4);
        assert_eq!(mixed.version.version().epoch(), prior.version().epoch() + 1);
        assert_eq!(mixed.predictions.len(), 1);
        let rows = bank
            .read(&mixed.version, &[0, 1], &[0, 0], &[0, 1])
            .unwrap();
        assert_eq!(rows.positions.to_vec_f32(), [19., 6.]);
        assert_eq!(rows.pointers.to_vec_f32(), [3., 13.]);

        let prior = mixed.version;
        let planned = |slot, raw_vision_features| PlannedFrameMemory {
            slot,
            raw_vision_features,
            mask_logits: &planned_logits,
            object_score_logits: &planned_score,
            pointer: &pointer,
        };
        let error = initializer
            .commit_planned_batch(
                &mut bank,
                &prior,
                &mut propagation_encoder,
                &[planned(0, &raw_rows), planned(1, &invalid)],
                &[],
                5,
            )
            .err()
            .expect("second propagated encoding must discard the first entry");
        assert!(format!("{error:#}").contains("encode propagated memory at frame-bank slot 1"));
        assert_eq!(bank.pin().unwrap().version(), prior.version());
        let updated = initializer
            .commit_planned_batch(
                &mut bank,
                &prior,
                &mut propagation_encoder,
                &[planned(0, &raw_rows)],
                &[frame(1, &a, &raw_rows)],
                6,
            )
            .unwrap();
        assert_eq!(
            updated.version.version().epoch(),
            prior.version().epoch() + 1
        );
        assert_eq!(*updated.version.get().metadata(), 6);
        let current = bank
            .read(&updated.version, &[0, 1], &[0, 0], &[0, 1])
            .unwrap();
        assert_eq!(current.positions.to_vec_f32(), [6., 16.]);
        assert_eq!(current.pointers.to_vec_f32(), [13., 2.]);
        let old = bank.read(&prior, &[0, 1], &[0, 0], &[0, 1]).unwrap();
        assert_eq!(old.positions.to_vec_f32(), [19., 6.]);
        assert_eq!(old.pointers.to_vec_f32(), [3., 13.]);
    }
}

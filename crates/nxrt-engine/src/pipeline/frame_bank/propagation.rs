use super::{FrameBankRuntime, FrameBankSnapshot, clone_output, output_indices};
use anyhow::{Context, Result, ensure};
use nxrt_session::{InferenceSession, Tensor, state::VersionPin};

/// Caller-selected history for one propagation step. Pointer slots are
/// independent of spatial slots; their normalized offsets are optional.
pub struct FrameHistory<'a> {
    pub slots: &'a [i64],
    pub relative_offsets: &'a [i64],
    pub pointer_slots: &'a [i64],
    pub normalized_pointer_offsets: Option<&'a [f32]>,
}

pub struct FramePropagationInput<'a> {
    pub vision_features: &'a Tensor,
    pub vision_positions: &'a Tensor,
    pub fine_features: &'a Tensor,
    pub middle_features: &'a Tensor,
}

pub struct PropagatedFrame {
    pub selected_mask_logits: Tensor,
    pub high_res_mask_logits: Tensor,
    pub object_score_logits: Tensor,
    pub object_pointer: Tensor,
}

/// Predicts a continuing track from selected committed memory. The caller
/// applies frame policy to these predictions before encoding new entries.
pub struct FramePropagation {
    packing: InferenceSession,
    packing_outputs: [usize; 2],
    temporal_pointers: bool,
    attention: InferenceSession,
    attention_output: usize,
    spatial_attention: InferenceSession,
    spatial_output: usize,
    decoder: InferenceSession,
    decoder_outputs: [usize; 4],
    readout: InferenceSession,
    readout_outputs: [usize; 3],
}

impl FramePropagation {
    pub fn new(
        packing: InferenceSession,
        attention: InferenceSession,
        spatial_attention: InferenceSession,
        decoder: InferenceSession,
        readout: InferenceSession,
    ) -> Result<Self> {
        let packing_outputs = output_indices(&packing, ["object_pointers", "pointer_positions"])
            .context("validate pointer packing outputs")?;
        let temporal_pointers = packing
            .inputs()
            .iter()
            .any(|port| port.name == "normalized_temporal_offsets");
        let [attention_output] = output_indices(&attention, ["conditioned_features"])
            .context("validate pointer-aware attention output")?;
        let [spatial_output] = output_indices(&spatial_attention, ["conditioned_features"])
            .context("validate spatial-only attention output")?;
        let decoder_outputs = output_indices(
            &decoder,
            [
                "pred_masks",
                "iou_scores",
                "mask_tokens",
                "object_score_logits",
            ],
        )
        .context("validate propagation decoder outputs")?;
        let readout_outputs = output_indices(
            &readout,
            [
                "selected_mask_logits",
                "high_res_mask_logits",
                "object_pointer",
            ],
        )
        .context("validate propagation readout outputs")?;
        Ok(Self {
            packing,
            packing_outputs,
            temporal_pointers,
            attention,
            attention_output,
            spatial_attention,
            spatial_output,
            decoder,
            decoder_outputs,
            readout,
            readout_outputs,
        })
    }

    /// Read from `prior` without modifying it, even if it is no longer the head.
    /// Use external-mask or sparse initialization when no spatial history exists.
    pub fn predict<M>(
        &mut self,
        bank: &mut FrameBankRuntime<M>,
        prior: &VersionPin<FrameBankSnapshot<M>>,
        history: FrameHistory<'_>,
        frame: FramePropagationInput<'_>,
    ) -> Result<PropagatedFrame> {
        ensure!(
            !history.slots.is_empty(),
            "propagation requires spatial history; initialize the track before propagating"
        );
        let offsets = self.pointer_offsets(&history)?;
        let memory = bank.read(
            prior,
            history.slots,
            history.relative_offsets,
            history.pointer_slots,
        )?;
        let spatial_feeds = [
            ("vision_features", frame.vision_features),
            ("vision_positions", frame.vision_positions),
            ("memory_features", &memory.features),
            ("memory_positions", &memory.positions),
        ];
        let conditioned = if history.pointer_slots.is_empty() {
            let outputs = self
                .spatial_attention
                .run(&spatial_feeds)
                .context("condition the frame with spatial memory only")?;
            clone_output(&outputs, self.spatial_output)?
        } else {
            let mut feeds = vec![("frame_pointers", &memory.pointers)];
            if let Some(offsets) = &offsets {
                feeds.push(("normalized_temporal_offsets", offsets));
            }
            let packed = self
                .packing
                .run(&feeds)
                .context("pack selected frame pointers")?;
            let [pointers, positions] = self.packing_outputs;
            let pointers = clone_output(&packed, pointers)?;
            let positions = clone_output(&packed, positions)?;
            let mut feeds = spatial_feeds.to_vec();
            feeds.extend([
                ("object_pointers", &pointers),
                ("pointer_positions", &positions),
            ]);
            let outputs = self
                .attention
                .run(&feeds)
                .context("condition the frame with spatial memory and pointers")?;
            clone_output(&outputs, self.attention_output)?
        };
        let decoded = self
            .decoder
            .run(&[
                ("image_embeddings", &conditioned),
                ("high_res_features.0", frame.fine_features),
                ("high_res_features.1", frame.middle_features),
            ])
            .context("decode the memory-conditioned frame")?;
        let [masks, iou, tokens, score] = self.decoder_outputs;
        let masks = clone_output(&decoded, masks)?;
        let iou = clone_output(&decoded, iou)?;
        let tokens = clone_output(&decoded, tokens)?;
        let score = clone_output(&decoded, score)?;
        let selected = self
            .readout
            .run(&[
                ("mask_logits", &masks),
                ("iou_scores", &iou),
                ("mask_tokens", &tokens),
                ("object_score_logits", &score),
            ])
            .context("select the propagated mask and matching pointer")?;
        let [low, high, pointer] = self.readout_outputs;
        Ok(PropagatedFrame {
            selected_mask_logits: clone_output(&selected, low)?,
            high_res_mask_logits: clone_output(&selected, high)?,
            object_score_logits: score,
            object_pointer: clone_output(&selected, pointer)?,
        })
    }

    fn pointer_offsets(&self, history: &FrameHistory<'_>) -> Result<Option<Tensor>> {
        let count = history.pointer_slots.len();
        match history.normalized_pointer_offsets {
            Some(offsets) if self.temporal_pointers => {
                ensure!(
                    offsets.len() == count && offsets.iter().all(|offset| offset.is_finite()),
                    "supply one finite normalized temporal offset per selected pointer slot"
                );
                Ok(Some(Tensor::from_f32(&[count], offsets)?))
            }
            None if !self.temporal_pointers || count == 0 => Ok(None),
            None => anyhow::bail!(
                "pointer packing requires normalized temporal offsets; supply one per selected pointer slot"
            ),
            Some(_) => anyhow::bail!(
                "pointer packing has no temporal position input; omit normalized pointer offsets"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::frame_bank::{
        ExternalMaskFrame, FrameBankEntry, FramePredictionRequest, FrameUpdatePlan,
        FrameUpdateRuntime, PropagatedFrameUpdate,
        tests::{bank_fixture, external_mask_fixture},
    };
    use nxrt_ir::DataType;
    use nxrt_mobius::builder::{GraphBuilder, Limits};

    #[test]
    fn frame_bank_runtime_propagates_from_pinned_spatial_and_pointer_history() {
        let limits = Limits {
            max_nodes: 32,
            max_inline_bytes: 1024,
        };
        let rows = || vec![1.into(); 3];
        let map = || vec![1.into(); 4];
        let session =
            |graph: GraphBuilder| InferenceSession::from_graph(graph.finish().unwrap()).unwrap();

        let mut packing = GraphBuilder::new(limits);
        let pointer = packing
            .input("frame_pointers", DataType::Float32, rows())
            .unwrap();
        let offset = packing
            .input(
                "normalized_temporal_offsets",
                DataType::Float32,
                vec![1.into()],
            )
            .unwrap();
        let position = packing.ops().reshape_to(&offset, &[1, 1, 1]).unwrap();
        packing.output("pointer_positions", &position).unwrap();
        packing.output("object_pointers", &pointer).unwrap();

        let attention = |with_pointers| {
            let mut graph = GraphBuilder::new(limits);
            let vision = graph
                .input("vision_features", DataType::Float32, rows())
                .unwrap();
            let vision_pos = graph
                .input("vision_positions", DataType::Float32, rows())
                .unwrap();
            let memory = graph
                .input("memory_features", DataType::BFloat16, map())
                .unwrap();
            let memory_pos = graph
                .input("memory_positions", DataType::Float32, map())
                .unwrap();
            let mut op = graph.ops();
            let memory = op.cast(&memory, DataType::Float32).unwrap();
            let memory = op.reshape_to(&memory, &[1, 1, 1]).unwrap();
            let memory_pos = op.reshape_to(&memory_pos, &[1, 1, 1]).unwrap();
            let vision = op.add(&vision, &vision_pos).unwrap();
            let vision = op.add(&vision, &memory).unwrap();
            let mut result = op.add(&vision, &memory_pos).unwrap();
            if with_pointers {
                let pointer = graph
                    .input("object_pointers", DataType::Float32, rows())
                    .unwrap();
                let positions = graph
                    .input("pointer_positions", DataType::Float32, rows())
                    .unwrap();
                let mut op = graph.ops();
                result = op.add(&result, &pointer).unwrap();
                result = op.add(&result, &positions).unwrap();
            }
            let output = graph.ops().reshape_to(&result, &[1, 1, 1, 1]).unwrap();
            graph.output("conditioned_features", &output).unwrap();
            session(graph)
        };
        let mut decoder = GraphBuilder::new(limits);
        let conditioned = decoder
            .input("image_embeddings", DataType::Float32, map())
            .unwrap();
        let fine = decoder
            .input("high_res_features.0", DataType::Float32, map())
            .unwrap();
        let middle = decoder
            .input("high_res_features.1", DataType::Float32, map())
            .unwrap();
        let mut op = decoder.ops();
        let logits = op.add(&conditioned, &fine).unwrap();
        let logits = op.add(&logits, &middle).unwrap();
        let logits = op.reshape_to(&logits, &[1, 1, 1, 1, 1]).unwrap();
        let score = op.reshape_to(&conditioned, &[1, 1, 1]).unwrap();
        decoder.output("object_score_logits", &score).unwrap();
        decoder.output("mask_tokens", &conditioned).unwrap();
        decoder.output("iou_scores", &score).unwrap();
        decoder.output("pred_masks", &logits).unwrap();
        let mut readout = GraphBuilder::new(limits);
        let mask = readout
            .input("mask_logits", DataType::Float32, vec![1.into(); 5])
            .unwrap();
        readout
            .input("iou_scores", DataType::Float32, rows())
            .unwrap();
        let token = readout
            .input("mask_tokens", DataType::Float32, map())
            .unwrap();
        readout
            .input("object_score_logits", DataType::Float32, rows())
            .unwrap();
        let mut op = readout.ops();
        let mask = op.reshape_to(&mask, &[1, 1, 1, 1]).unwrap();
        let pointer = op.reshape_to(&token, &[1, 1]).unwrap();
        readout.output("object_pointer", &pointer).unwrap();
        readout.output("high_res_mask_logits", &mask).unwrap();
        readout.output("selected_mask_logits", &mask).unwrap();
        let mut runtime = FramePropagation::new(
            session(packing),
            attention(true),
            attention(false),
            session(decoder),
            session(readout),
        )
        .unwrap();
        let mut bank = bank_fixture();
        let seed = bank.pin().unwrap();
        let memory = Tensor::zeros(DataType::BFloat16, vec![1; 3]).unwrap();
        let spatial = Tensor::from_f32(&[1; 3], &[5.]).unwrap();
        let pointer = Tensor::from_f32(&[1; 2], &[20.]).unwrap();
        let prior = bank
            .commit(
                &seed,
                &[FrameBankEntry {
                    slot: 0,
                    features: &memory,
                    positions: &spatial,
                    pointer: &pointer,
                }],
                1,
            )
            .unwrap();
        let vision = Tensor::from_f32(&[1; 3], &[2.]).unwrap();
        let skip = Tensor::from_f32(&[1; 4], &[3.]).unwrap();
        let mut predict = |snapshot, pointer_slots, normalized_pointer_offsets| {
            runtime.predict(
                &mut bank,
                snapshot,
                FrameHistory {
                    slots: &[0],
                    relative_offsets: &[0],
                    pointer_slots,
                    normalized_pointer_offsets,
                },
                FramePropagationInput {
                    vision_features: &vision,
                    vision_positions: &vision,
                    fine_features: &skip,
                    middle_features: &skip,
                },
            )
        };
        let spatial = predict(&prior, &[], None).unwrap();
        assert_eq!(spatial.high_res_mask_logits.to_vec_f32(), [15.]);
        let temporal = predict(&prior, &[0], Some(&[0.5])).unwrap();
        assert_eq!(temporal.high_res_mask_logits.to_vec_f32(), [35.5]);
        assert_eq!(temporal.object_pointer.to_vec_f32(), [29.5]);
        assert!(predict(&prior, &[0], None).is_err());
        assert_eq!(
            predict(&seed, &[], None)
                .unwrap()
                .high_res_mask_logits
                .to_vec_f32(),
            [10.]
        );
        assert_eq!(bank.pin().unwrap().version(), prior.version());

        let (initializer, encoder) = external_mask_fixture();
        let mut driver = FrameUpdateRuntime::new(runtime, encoder, initializer);
        let requests = || {
            vec![FramePredictionRequest {
                history: FrameHistory {
                    slots: &[0],
                    relative_offsets: &[0],
                    pointer_slots: &[0],
                    normalized_pointer_offsets: Some(&[0.5]),
                },
                input: FramePropagationInput {
                    vision_features: &vision,
                    vision_positions: &vision,
                    fine_features: &skip,
                    middle_features: &skip,
                },
            }]
        };
        let mask = Tensor::from_f32(&[1; 4], &[2.]).unwrap();
        let external = [ExternalMaskFrame {
            slot: 1,
            mask: &mask,
            image_embeddings: &skip,
            vision_features: &vision,
            fine_features: &skip,
            middle_features: &skip,
        }];
        let apply_policy = |index, metadata: &i32, predictions: &[PropagatedFrame]| {
            assert_eq!(*metadata, 1);
            assert_eq!(predictions[0].high_res_mask_logits.to_vec_f32(), [35.5]);
            Ok(FrameUpdatePlan {
                propagated: vec![PropagatedFrameUpdate {
                    prediction_index: index,
                    slot: 0,
                    mask_logits: Tensor::from_f32(&[1; 4], &[-10.])?,
                    object_score_logits: Tensor::from_f32(&[1; 2], &[-2.])?,
                }],
                external_masks: &external,
                metadata: 2,
            })
        };
        let error = driver
            .update(&mut bank, requests(), |metadata, predictions| {
                apply_policy(1, metadata, predictions)
            })
            .err()
            .expect("an invalid prediction reference must not publish");
        assert!(format!("{error:#}").contains("references prediction 1"));
        assert_eq!(bank.pin().unwrap().version(), prior.version());

        let error = driver
            .update(&mut bank, requests(), |metadata, predictions| {
                let mut plan = apply_policy(0, metadata, predictions)?;
                plan.propagated[0].mask_logits = Tensor::zeros(DataType::Int64, vec![1; 4])?;
                Ok(plan)
            })
            .err()
            .expect("a memory encoding failure must not publish");
        assert!(format!("{error:#}").contains("encode propagated memory at frame-bank slot 0"));
        assert_eq!(bank.pin().unwrap().version(), prior.version());

        let result = driver
            .update(&mut bank, requests(), |metadata, predictions| {
                apply_policy(0, metadata, predictions)
            })
            .unwrap();
        let next = result.initialized.version;
        assert_eq!(next.version().epoch(), prior.version().epoch() + 1);
        assert_eq!(*next.get().metadata(), 2);
        assert_eq!(result.propagated[0].object_pointer.to_vec_f32(), [29.5]);
        let memory = bank.read(&next, &[0, 1], &[0, 0], &[0, 1]).unwrap();
        assert_eq!(memory.positions.to_vec_f32(), [-10., 8.]);
        assert_eq!(memory.pointers.to_vec_f32(), [29.5, 2.]);
    }
}

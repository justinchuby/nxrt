use super::{clone_output, output_indices};
use anyhow::{Context, Result, ensure};
use nxrt_session::{InferenceSession, Tensor};
use std::collections::HashSet;

/// Unfiltered queries for one frame and one prompt, in detector order.
pub struct DetectedFrame {
    pub mask_logits: Tensor,
    pub boxes: Tensor,
    pub class_logits: Tensor,
    pub presence_logits: Tensor,
}

/// Execute a prepared prompted detector without assigning track IDs.
pub struct FrameDetector {
    session: InferenceSession,
    outputs: [usize; 4],
}

impl FrameDetector {
    pub fn new(session: InferenceSession) -> Result<Self> {
        let outputs = output_indices(
            &session,
            ["pred_masks", "pred_boxes", "pred_logits", "presence_logits"],
        )
        .context("validate outputs of the prepared frame detector")?;
        Ok(Self { session, outputs })
    }

    /// Run one frame and prompt with caller-prepared detector inputs.
    /// Keep filters, score interpretation, and association with the caller.
    pub fn detect(&mut self, feeds: &[(&str, &Tensor)]) -> Result<DetectedFrame> {
        let result = self
            .session
            .run(feeds)
            .context("run the prepared frame detector")?;
        let [masks, boxes, classes, presence] = self.outputs;
        let mask_logits = clone_output(&result, masks)?;
        let boxes = clone_output(&result, boxes)?;
        let class_logits = clone_output(&result, classes)?;
        let presence_logits = clone_output(&result, presence)?;
        let [1, queries, height, width] = mask_logits.shape.as_slice() else {
            anyhow::bail!(
                "frame detector pred_masks has shape {:?}; supply one frame and one prompt producing [1, queries, height, width]",
                mask_logits.shape
            )
        };
        ensure!(
            *height > 0
                && *width > 0
                && boxes.shape == [1, *queries, 4]
                && class_logits.shape == [1, *queries]
                && presence_logits.shape == [1, 1],
            "frame detector outputs do not align: masks {:?}, boxes {:?}, class logits {:?}, presence logits {:?}; bind a detector with one score and four box coordinates per query and one presence score per prompt",
            mask_logits.shape,
            boxes.shape,
            class_logits.shape,
            presence_logits.shape
        );
        Ok(DetectedFrame {
            mask_logits,
            boxes,
            class_logits,
            presence_logits,
        })
    }
}

/// Prepared text features and token mask for one detector prompt.
pub struct FrameDetectorPrompt<'a> {
    pub id: usize,
    pub features: &'a Tensor,
    pub mask: &'a Tensor,
}

/// Reuse a frame's detector pyramid across prompts, without mixing tracker maps.
pub struct PyramidFrameDetector {
    vision: InferenceSession,
    head: FrameDetector,
    coarse: [usize; 2],
    skips: Vec<(String, usize)>,
}

impl PyramidFrameDetector {
    /// Bind the detector's declared number of skips in coarsest-to-finest order.
    /// Pyramid levels are numbered finest first; the first level not consumed
    /// as a skip supplies the detector's coarse map.
    pub fn new(vision: InferenceSession, head: FrameDetector, skip_levels: usize) -> Result<Self> {
        ensure!(
            skip_levels < vision.outputs().len(),
            "frame detector requests {skip_levels} skip levels from a pyramid with only {} outputs; supply a matching detector head and feature pyramid",
            vision.outputs().len()
        );
        let coarse_features = format!("fpn_hidden_states.{skip_levels}");
        let coarse_positions = format!("fpn_position_encoding.{skip_levels}");
        let coarse = output_indices(&vision, [&coarse_features, &coarse_positions])
            .context("bind the coarse detector feature and position maps")?;
        let skips = (0..skip_levels)
            .rev()
            .enumerate()
            .map(|(port, level)| {
                let feature = format!("fpn_hidden_states.{level}");
                let [index] = output_indices(&vision, [&feature])?;
                Ok((format!("skip_features.{port}"), index))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            vision,
            head,
            coarse,
            skips,
        })
    }

    /// Run the pyramid once, then run each prompt in request order.
    pub fn detect_frame(
        &mut self,
        pixels: &Tensor,
        prompts: &[FrameDetectorPrompt<'_>],
    ) -> Result<Vec<(usize, DetectedFrame)>> {
        ensure!(
            !prompts.is_empty(),
            "frame detection needs at least one prepared prompt"
        );
        let mut ids = HashSet::new();
        for prompt in prompts {
            ensure!(
                ids.insert(prompt.id),
                "duplicate detector prompt ID {}; supply each prompt once per frame",
                prompt.id
            );
        }
        let maps = self
            .vision
            .run(&[("pixel_values", pixels)])
            .context("compute the frame detector's feature pyramid")?;
        let [features, positions] = self.coarse;
        let coarse = clone_output(&maps, features)?;
        let positions = clone_output(&maps, positions)?;
        let skips = self
            .skips
            .iter()
            .map(|(name, index)| Ok((name.as_str(), clone_output(&maps, *index)?)))
            .collect::<Result<Vec<_>>>()?;
        let mut feeds = Vec::with_capacity(4 + skips.len());
        feeds.extend([
            ("vision_features", &coarse),
            ("vision_positions", &positions),
        ]);
        feeds.extend(skips.iter().map(|(name, tensor)| (*name, tensor)));
        let base = feeds.len();
        let mut detected = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            feeds.truncate(base);
            feeds.extend([
                ("prompt_features", prompt.features),
                ("prompt_mask", prompt.mask),
            ]);
            let result = self
                .head
                .detect(&feeds)
                .with_context(|| format!("detect frame objects for prompt {}", prompt.id))?;
            detected.push((prompt.id, result));
        }
        Ok(detected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::DataType;
    use nxrt_mobius::builder::{GraphBuilder, Limits};

    #[test]
    fn detector_rejects_misaligned_queries_even_when_all_ports_exist() {
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 16,
            max_inline_bytes: 1024,
        });
        let shapes: [(&str, &str, &[usize]); 4] = [
            ("masks", "pred_masks", &[1, 2, 2, 2]),
            ("boxes", "pred_boxes", &[1, 3, 4]),
            ("presence", "presence_logits", &[1, 1]),
            ("scores", "pred_logits", &[1, 2]),
        ];
        let mut values = Vec::new();
        for (input, output, shape) in shapes {
            let dims = shape.iter().copied().map(Into::into).collect();
            let port = graph.input(input, DataType::Float32, dims).unwrap();
            graph.output(output, &port).unwrap();
            values.push((
                input,
                Tensor::zeros(DataType::Float32, shape.to_vec()).unwrap(),
            ));
        }
        let session = InferenceSession::from_graph(graph.finish().unwrap()).unwrap();
        let mut detector = FrameDetector::new(session).unwrap();
        let feeds = values
            .iter()
            .map(|(name, tensor)| (*name, tensor))
            .collect::<Vec<_>>();
        let error = detector
            .detect(&feeds)
            .err()
            .expect("three boxes cannot describe two masks");
        assert!(error.to_string().contains("boxes [1, 3, 4]"), "{error:#}");
    }
}

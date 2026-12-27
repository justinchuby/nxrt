use super::{clone_output, output_indices};
use anyhow::{Context, Result, ensure};
use nxrt_session::{InferenceSession, Tensor};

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

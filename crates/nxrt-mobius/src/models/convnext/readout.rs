use super::{ChannelNorm, ConvNext, invalid};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Value},
};
use nxrt_ir::{Attribute, DataType, Graph};

pub enum FeatureReadout {
    NormalizedTokens(ChannelNorm),
    SpatialStages(Vec<usize>),
}

impl ConvNext {
    pub fn build_features(
        &self,
        readout: &FeatureReadout,
        limits: Limits,
    ) -> Result<(Graph, usize)> {
        if self.channels == 0 || self.stages.is_empty() || self.head.is_some() {
            return Err(invalid(
                "feature readout requires a nonempty encoder without a classifier",
            ));
        }
        let selected = match readout {
            FeatureReadout::SpatialStages(stages) => {
                if stages.is_empty()
                    || stages.iter().any(|&stage| stage > self.stages.len())
                    || stages.windows(2).any(|s| s[0] >= s[1])
                {
                    return Err(invalid(
                        "spatial stage indices must be distinct, increasing and in range",
                    ));
                }
                stages.as_slice()
            }
            FeatureReadout::NormalizedTokens(_) => &[],
        };
        let mut graph = GraphBuilder::new(limits);
        let height = graph.symbol("image_height")?;
        let width = graph.symbol("image_width")?;
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![1usize.into(), self.channels.into(), height, width],
        )?;
        let (outputs, channels) = graph.ops().with_scope("convnext_features", |op| {
            let mut outputs = Vec::new();
            let (x, channels) = self.encode(op, &pixels, |stage, value| {
                if selected.contains(&stage) {
                    let name = if stage == 0 {
                        "feature_map_stem".into()
                    } else {
                        format!("feature_map_stage{stage}")
                    };
                    outputs.push((name, value.clone()));
                }
            })?;
            if let FeatureReadout::NormalizedTokens(norm) = readout {
                let to_tokens = |op: &mut crate::builder::OpBuilder<'_>, x: &Value| {
                    let x = op.reshape_to(x, &[0, 0, -1])?;
                    op.transpose(&x, &[0, 2, 1])
                };
                let pooled = op.unary("GlobalAveragePool", &x)?;
                let pooled = to_tokens(op, &pooled)?;
                let tokens = to_tokens(op, &x)?;
                let tokens = op.onnx(
                    "Concat",
                    &[(&pooled).into(), (&tokens).into()],
                    &[("axis", Attribute::Int(1))],
                )?;
                let tokens = self.norm(op, tokens, channels, norm)?;
                let pooled = op.onnx(
                    "Gather",
                    &[(&tokens).into(), Input::I64(0)],
                    &[("axis", Attribute::Int(1))],
                )?;
                outputs.push(("hidden_states".to_string(), tokens));
                outputs.push(("pooler_output".to_string(), pooled));
            }
            Ok((outputs, channels))
        })?;
        for (name, value) in outputs {
            graph.output(&name, &value)?;
        }
        Ok((graph.finish()?, channels))
    }
}

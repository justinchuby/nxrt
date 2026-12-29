//! Offline waveform encoding with per-layer asymmetric attention windows.

use super::{
    absolute_seq2seq::{additive_mask, dimension, unsqueeze},
    causal_waveform_embedder::CausalWaveformEmbedder,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    functional::{SdpaLayout, SdpaOptions, sdpa},
    nn::{LayerNorm, Linear, Mlp},
};
use nxrt_ir::{DataType, Graph};
use std::{
    collections::{BTreeMap, btree_map::Entry},
    num::NonZeroUsize,
};

pub struct WindowedWaveformBlock {
    pub attention_scale: Parameter,
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub output: Linear,
    pub mlp_scale: Parameter,
    pub mlp: Mlp,
    /// Exclusive left and right distances from the query.
    pub window: [i64; 2],
}

pub struct WindowedWaveformEncoder {
    pub frontend: CausalWaveformEmbedder,
    pub query_heads: NonZeroUsize,
    pub kv_heads: NonZeroUsize,
    pub blocks: Vec<WindowedWaveformBlock>,
    pub final_scale: Parameter,
}

fn norm(op: &mut OpBuilder<'_>, x: Value, scale: &Parameter) -> Result<Value> {
    LayerNorm::new(scale.clone(), None, 1e-5, DataType::Float32)?
        .with_storage_scale_offset(1.)?
        .forward(op, x)
}

impl WindowedWaveformEncoder {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let (x, mask) = self.forward(&mut graph, "attention_mask")?;
        graph.output("last_hidden_state", &x)?;
        graph.output("audio_attention_mask", &mask)?;
        graph.finish()
    }

    pub(super) fn forward(
        &self,
        graph: &mut GraphBuilder,
        mask_name: &str,
    ) -> Result<(Value, Value)> {
        let invalid = || {
            MobiusError::InvalidArgument(
            "windowed waveform attention needs positive Int64 query and KV head counts with exact grouping".into(),
        )
        };
        let query_heads = i64::try_from(self.query_heads.get()).map_err(|_| invalid())?;
        let kv_heads = i64::try_from(self.kv_heads.get()).map_err(|_| invalid())?;
        if query_heads % kv_heads != 0 {
            return Err(invalid());
        }
        let (mut x, mask) = self.frontend.forward(graph, mask_name)?;
        let mut op = graph.ops();
        let frames = dimension(&mut op, &x, 1)?;
        let axis = op.onnx(
            "Range",
            &[Input::I64(0), (&frames).into(), Input::I64(1)],
            &[],
        )?;
        let query = unsqueeze(&mut op, &axis, &[1])?;
        let distance = op.sub(&query, &axis)?;
        let valid_keys = super::absolute_seq2seq::key_visibility(&mut op, &mask)?;
        let mut masks = BTreeMap::new();
        for (i, block) in self.blocks.iter().enumerate() {
            let [left, right] = block.window;
            if left <= 0 || right < 0 {
                return Err(MobiusError::InvalidArgument(format!(
                    "waveform layer {i} needs a positive left window and nonnegative right window"
                )));
            }
            let bias = match masks.entry(block.window) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let past = op.onnx("Less", &[(&distance).into(), Input::I64(left)], &[])?;
                    let future = if right == 0 { 0 } else { 1 - right };
                    let future = op.onnx(
                        "GreaterOrEqual",
                        &[(&distance).into(), Input::I64(future)],
                        &[],
                    )?;
                    let keep = op.onnx("And", &[(&past).into(), (&future).into()], &[])?;
                    let keep = op.onnx("And", &[(&keep).into(), (&valid_keys).into()], &[])?;
                    let bias = additive_mask(&mut op, &keep)?;
                    entry.insert(bias)
                }
            };
            x = op.with_scope(format!("encoder/layers/{i}"), |op| {
                let z = norm(op, x.clone(), &block.attention_scale)?;
                let q = block.query.forward(op, z.clone())?;
                let k = block.key.forward(op, z.clone())?;
                let v = block.value.forward(op, z)?;
                let z = sdpa(
                    op,
                    &q,
                    &k,
                    &v,
                    SdpaOptions {
                        layout: SdpaLayout::Packed {
                            query_heads,
                            kv_heads,
                        },
                        mask: Some(bias),
                        scale: None,
                        right_aligned_causal: None,
                    },
                )?;
                let update = block.output.forward(op, z)?;
                let x = op.add(&x, &update)?;
                let z = norm(op, x.clone(), &block.mlp_scale)?;
                let update = block.mlp.forward(op, z)?;
                op.add(&x, &update)
            })?;
        }
        let x = norm(&mut op, x, &self.final_scale)?;
        Ok((x, mask))
    }
}

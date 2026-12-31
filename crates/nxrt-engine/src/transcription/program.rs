//! CTC adapter for committed tensor outputs. It never advances program state.
use super::{
    FrameRules, ResolvedVocabulary, TranscriptionLimits, TranscriptionResult, bounded,
    decode_frames,
};
use crate::pipeline::program::{Committed, ProgramRuntime};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_metadata::program::ctc::Ctc;
use std::collections::HashSet;

pub struct FrameDecoder {
    program: String,
    parameters: Ctc,
    table: ResolvedVocabulary,
}

impl ProgramRuntime {
    pub fn frame_decoder(&self, key: &str) -> Result<FrameDecoder> {
        let package = self.package();
        package
            .interfaces()
            .get(key)
            .with_context(|| format!("interfaces.{key}: select a declared CTC view"))?
            .as_ref()
            .map_err(Clone::clone)?;
        let doc = package.declaration().document();
        let view = &doc.interfaces[key];
        let mut parameters = Ctc::bind(view, &doc.programs)?;
        let tokens = std::mem::take(&mut parameters.vocabulary.tokens);
        let ignored: HashSet<_> = parameters.vocabulary.ignored_tokens.iter().collect();
        let ignored = tokens.iter().map(|token| ignored.contains(token)).collect();
        Ok(FrameDecoder {
            program: view.program.clone().context("select a CTC program")?,
            parameters,
            table: ResolvedVocabulary { tokens, ignored },
        })
    }
}

impl FrameDecoder {
    pub fn program(&self) -> &str {
        &self.program
    }
    /// Decode independently with per-row transcription limits. Padded scores
    /// outside each valid prefix are never inspected.
    pub fn decode(
        &self,
        out: &Committed,
        limits: TranscriptionLimits,
    ) -> Result<Vec<TranscriptionResult>> {
        let c = &self.parameters;
        let get = |key: &str| {
            out.values.get(key).with_context(|| {
                format!(
                    "outputs.{key}: run the declared CTC program {}",
                    self.program
                )
            })
        };
        let scores = get(&c.scores)?;
        let lengths = get(&c.lengths)?;
        let shape = &scores.shape;
        ensure!(
            shape.len() == 3
                && shape[c.class_axis] == self.table.tokens.len()
                && scores.dtype == DataType::Float32
                && lengths.dtype == DataType::Int64
                && lengths.shape == shape[..1],
            "CTC outputs: supply float32 scores matching the vocabulary and one int64 length per row"
        );
        let data = scores
            .try_as_slice_f32()
            .context("CTC scores: supply contiguous float32 logits on the host")?;
        let counts = lengths.try_as_host_bytes()?;
        let frames = shape[c.time_axis];
        let width = frames
            .checked_mul(self.table.tokens.len())
            .context("CTC row size overflow, shorten the clip")?;
        ensure!(
            shape[0].checked_mul(width) == Some(data.len())
                && shape[0].checked_mul(8) == Some(counts.len()),
            "CTC payload length differs from shape, supply contiguous tensors"
        );
        let mut results = Vec::new();
        results.try_reserve_exact(shape[0])?;
        for (i, n) in counts.chunks_exact(8).enumerate() {
            let count = i64::from_ne_bytes(n.try_into()?);
            let valid = usize::try_from(count).with_context(|| {
                format!("outputs.{}[{i}]: use a nonnegative valid length", c.lengths)
            })?;
            ensure!(
                valid <= frames,
                "outputs.{}[{i}]: length {valid} exceeds {frames} frames, correct the valid prefix",
                c.lengths
            );
            bounded("valid frames", valid, limits.max_frames)?;
            results.push(decode_frames(
                FrameRules {
                    logits: &c.scores,
                    time_axis: c.time_axis,
                    class_axis: c.class_axis,
                    blank_id: Some(c.blank_id),
                    collapse_repeats: c.collapse_repeats,
                    word_delimiter: c.vocabulary.word_delimiter.as_deref(),
                },
                &self.table,
                shape,
                &data[i * width..(i + 1) * width],
                valid,
                limits,
                None,
            )?);
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::program::{Budget, NativeDrivers};
    use nxrt_metadata::program::{Limits, Names};
    use nxrt_session::{HostTensorAllocator, Tensor};
    use std::sync::Arc;

    #[test]
    fn padded_ctc() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        std::fs::create_dir(root.join("wav2vec2"))?;
        std::fs::copy(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../examples/inference_metadata/v3/05-wav2vec2-ctc.yaml"),
            root.join("inference_metadata.yaml"),
        )?;
        // The distance to each class center determines the winning logit.
        std::fs::write(
            root.join("wav2vec2/encoder_ctc.onnx.textproto"),
            r#"
ir_version: 10
opset_import {domain:"" version:18}
graph {
 name:"nearest"
 input {name:"input_values" type{tensor_type{elem_type:1 shape{dim{dim_param:"batch"} dim{dim_param:"samples"}}}}}
 input {name:"attention_mask" type{tensor_type{elem_type:7 shape{dim{dim_param:"batch"} dim{dim_param:"samples"}}}}}
 initializer {name:"axis" data_type:7 dims:1 int64_data:1}
 initializer {name:"last" data_type:7 dims:1 int64_data:2}
 initializer {name:"centers" data_type:1 dims:4 float_data:0 float_data:1 float_data:2 float_data:3}
 node {op_type:"Unsqueeze" input:"input_values" input:"last" output:"x"}
 node {op_type:"Sub" input:"x" input:"centers" output:"d"}
 node {op_type:"Abs" input:"d" output:"a"}
 node {op_type:"Neg" input:"a" output:"logits"}
 node {op_type:"ReduceSum" input:"attention_mask" input:"axis" output:"frame_lengths" attribute{name:"keepdims" type:INT i:0}}
 output {name:"logits" type{tensor_type{elem_type:1 shape{dim{dim_param:"batch"} dim{dim_param:"samples"} dim{dim_value:4}}}}}
 output {name:"frame_lengths" type{tensor_type{elem_type:7 shape{dim{dim_param:"batch"}}}}}
}
"#,
        )?;
        let model = nxrt_model_io::program::Inspection::discover(
            root,
            Limits::default(),
            &Default::default(),
        )?
        .unwrap()
        .prepare_in(None, &[], 0, None, &NativeDrivers)?;
        let resources = nxrt_session::ExecutionProviderOrder::new(Arc::new(
            nxrt_ep_cpu::CpuExecutionProvider::new()?,
        ))
        .into();
        let mut rt = ProgramRuntime::from_product(
            &model,
            &["main"],
            &resources,
            &Names::new(),
            Names::new(),
            HostTensorAllocator::standalone(),
        )?;
        let decoder = rt.frame_decoder("transcribe")?;
        let mut values = [f32::NAN; 14];
        values[..6].copy_from_slice(&[1., 1., 0., 1., 3., 2.]);
        let mut mask = [0; 14];
        mask[..6].fill(1);
        let feeds = Names::from([
            (
                "request.input_values".into(),
                Tensor::from_f32(&[2, 7], &values)?,
            ),
            (
                "request.attention_mask".into(),
                Tensor::from_i64(&[2, 7], &mask)?,
            ),
        ]);
        let mut out = rt.run(
            decoder.program(),
            feeds,
            Budget {
                instructions: 16,
                events: 0,
                bytes: 4096,
            },
            &|| false,
        )?;
        let rows = decoder.decode(&out, Default::default())?;
        assert_eq!(rows[0].text, "AA B");
        assert_eq!(rows[0].token_ids, [1, 1, 3, 2]);
        assert_eq!(rows[0].frames, 6);
        assert_eq!(rows[1].text, "");
        for count in [-1, 7, 8] {
            out.values.insert(
                "frame_lengths".into(),
                Arc::new(Tensor::from_i64(&[2], &[count, 0])?),
            );
            assert!(decoder.decode(&out, Default::default()).is_err());
        }
        Ok(())
    }
}

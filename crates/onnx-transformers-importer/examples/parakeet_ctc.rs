use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_session::{InferenceSession, Tensor, cpu_allocator};
use onnx_transformers_importer::{ImportOptions, import_parakeet_ctc_checkpoint};
use std::path::Path;

#[path = "support/parakeet.rs"]
mod parakeet;

fn greedy(logits: &Tensor, mask: &Tensor, blank: usize) -> Result<Vec<u32>> {
    let [1, frames, classes] = *logits.shape.as_slice() else {
        anyhow::bail!(
            "expected one CTC logit row [1, frames, classes], got {:?}",
            logits.shape
        );
    };
    ensure!(
        blank < classes
            && logits.dtype == DataType::Float32
            && mask.shape == [1, frames]
            && mask.dtype == DataType::Int32,
        "invalid Parakeet logits, blank ID, or output mask; use the original CTC graph"
    );
    let mut tokens = Vec::new();
    let mut previous = None;
    let mut padding = false;
    let values = logits.to_vec_f32();
    for (frame, (row, valid)) in values
        .chunks_exact(classes)
        .zip(mask.as_bytes().chunks_exact(4))
        .enumerate()
    {
        match i32::from_le_bytes(valid.try_into()?) {
            0 => {
                padding = true;
                continue;
            }
            1 if !padding => {}
            _ => anyhow::bail!(
                "CTC mask frame {frame} breaks the valid prefix; check the encoder mask"
            ),
        }
        let mut best = (0, f32::NEG_INFINITY);
        for (id, &score) in row.iter().enumerate() {
            ensure!(
                score.is_finite(),
                "CTC logit at frame {frame}, class {id} is nonfinite; check the input and checkpoint"
            );
            if score > best.1 {
                best = (id, score);
            }
        }
        if best.0 != blank && previous != Some(best.0) {
            tokens.push(u32::try_from(best.0)?);
        }
        previous = Some(best.0);
    }
    Ok(tokens)
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [checkpoint, clip] = args.as_slice() else {
        anyhow::bail!("usage: parakeet_ctc CHECKPOINT_DIRECTORY AUDIO_FILE");
    };
    let checkpoint = Path::new(checkpoint);
    let (input, mask) = parakeet::preprocess(checkpoint, Path::new(clip))?;
    let tokenizer = parakeet::tokenizer(checkpoint)?;
    let imported = import_parakeet_ctc_checkpoint(
        checkpoint,
        parakeet::mapping_admission(),
        ImportOptions::default(),
    )?;
    let mut session = InferenceSession::builder()
        .model_graph(imported.graph, imported.weights)
        .execution_provider(cpu_allocator())
        .build()?;
    let outputs = session.run(&[("input_features", &input), ("attention_mask", &mask)])?;
    let [logits, mask] = outputs.as_slice() else {
        anyhow::bail!("expected Parakeet CTC logits and their output mask");
    };
    println!(
        "{}",
        tokenizer.decode(&greedy(logits, mask, imported.blank_token_id)?)?
    );
    Ok(())
}

fn main() -> Result<()> {
    std::thread::Builder::new()
        .name("parakeet-ctc".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(run)
        .context("start the Parakeet CTC worker")?
        .join()
        .map_err(|_| anyhow::anyhow!("Parakeet CTC worker panicked"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_collapses_before_removing_blanks_and_ignores_padding() {
        let logits = Tensor::from_f32(
            &[1, 6, 2],
            &[2., 0., 2., 0., 0., 2., 2., 0., 0., 2., f32::NAN, 1.],
        )
        .unwrap();
        let make_mask = |values: [i32; 6]| {
            Tensor::from_raw(
                DataType::Int32,
                vec![1, 6],
                &values
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        assert_eq!(
            greedy(&logits, &make_mask([1, 1, 1, 1, 0, 0]), 1).unwrap(),
            [0, 0]
        );
        assert!(
            greedy(&logits, &make_mask([1, 1, 0, 1, 0, 0]), 1)
                .unwrap_err()
                .to_string()
                .contains("valid prefix")
        );
    }
}

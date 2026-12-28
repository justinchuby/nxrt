use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_session::{
    ExecutionProviderOrder, InferenceSession, Tensor, cpu_allocator,
    state::{BundleOwner, InvocationSession, InvocationType, StateRequirements},
};
use onnx_transformers_importer::{
    ImportOptions, import_parakeet_encoder_checkpoint, import_parakeet_rnnt_step_checkpoint,
    import_parakeet_tdt_step_checkpoint,
};
use std::{num::NonZeroUsize, path::Path};

#[path = "support/parakeet.rs"]
mod parakeet;

enum Advance {
    Rnnt { cap: NonZeroUsize, symbols: usize },
    Tdt(Vec<usize>),
}

impl Advance {
    fn frames(&mut self, blank: bool, durations: &[f32]) -> Result<usize> {
        match self {
            Self::Rnnt { cap, symbols } => {
                ensure!(
                    durations.is_empty(),
                    "RNN-T logits unexpectedly contain duration lanes"
                );
                *symbols += usize::from(!blank);
                let advance = blank || *symbols == cap.get();
                if advance {
                    *symbols = 0;
                }
                Ok(usize::from(advance))
            }
            Self::Tdt(table) => {
                ensure!(
                    durations.len() == table.len(),
                    "TDT duration lanes do not match the checkpoint table"
                );
                Ok(table[argmax(durations)?].max(usize::from(blank)))
            }
        }
    }

    fn step_budget(&self, valid_frames: usize) -> Result<usize> {
        let per_frame = match self {
            Self::Rnnt { cap, .. } => cap.get(),
            Self::Tdt(_) => 10,
        };
        valid_frames
            .checked_mul(per_frame)
            .context("transducer step budget overflows; use a shorter clip")
    }
}

fn argmax(row: &[f32]) -> Result<usize> {
    ensure!(!row.is_empty(), "transducer logit row is empty");
    let mut best = (0, f32::NEG_INFINITY);
    for (index, &score) in row.iter().enumerate() {
        ensure!(
            score.is_finite(),
            "transducer logit {index} is nonfinite; check the input and checkpoint"
        );
        if score > best.1 {
            best = (index, score);
        }
    }
    Ok(best.0)
}

fn valid_frames(mask: &Tensor, frames: usize) -> Result<usize> {
    ensure!(
        mask.shape == [1, frames] && mask.dtype == DataType::Int32,
        "Parakeet encoder must return an Int32 validity mask for its frame rows"
    );
    let mut valid = 0;
    let mut padding = false;
    for bytes in mask.as_bytes().chunks_exact(4) {
        match i32::from_le_bytes(bytes.try_into()?) {
            1 if !padding => valid += 1,
            0 => padding = true,
            _ => anyhow::bail!("Parakeet encoder mask is not a binary valid prefix"),
        }
    }
    Ok(valid)
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [mode, checkpoint, clip] = args.as_slice() else {
        anyhow::bail!("usage: parakeet_transducer (rnnt|tdt) CHECKPOINT_DIRECTORY AUDIO_FILE");
    };
    let mode = match mode.to_str() {
        Some(value @ ("rnnt" | "tdt")) => value,
        _ => anyhow::bail!("Parakeet transducer mode must be rnnt or tdt"),
    };
    let checkpoint = Path::new(checkpoint);
    let (features, mask) = parakeet::preprocess(checkpoint, Path::new(clip))?;
    let opts = ImportOptions::default();
    let admission = parakeet::mapping_admission();
    let acoustic = {
        let (graph, weights) =
            import_parakeet_encoder_checkpoint(checkpoint, admission.clone(), opts)?;
        InferenceSession::builder()
            .model_graph(graph, weights)
            .execution_provider(cpu_allocator())
            .build()?
            .run(&[("input_features", &features), ("attention_mask", &mask)])?
    };
    let [encoded, mask] = acoustic.as_slice() else {
        anyhow::bail!("expected the Parakeet encoder rows and their mask");
    };
    let [1, frames, width] = *encoded.shape.as_slice() else {
        anyhow::bail!(
            "expected one Parakeet encoder row [1, frames, hidden], got {:?}",
            encoded.shape
        );
    };
    ensure!(
        encoded.dtype == DataType::Float32 && width > 0,
        "expected Float32 Parakeet encoder rows"
    );
    let valid = valid_frames(mask, frames)?;
    let (component, weights, vocab, blank, mut advance) = if mode == "rnnt" {
        let imported = import_parakeet_rnnt_step_checkpoint(checkpoint, admission, opts)?;
        (
            imported.component,
            imported.weights,
            imported.vocab_size.get(),
            imported.blank_token_id,
            Advance::Rnnt {
                cap: imported.max_symbols_per_step,
                symbols: 0,
            },
        )
    } else {
        let imported = import_parakeet_tdt_step_checkpoint(checkpoint, admission, opts)?;
        (
            imported.component,
            imported.weights,
            imported.vocab_size.get(),
            imported.blank_token_id,
            Advance::Tdt(imported.durations),
        )
    };
    let (graph, groups) = component.into_parts();
    ensure!(
        groups.is_empty(),
        "expected only opaque Parakeet predictor state ports"
    );
    let names = graph
        .inputs()
        .iter()
        .filter_map(|&id| {
            let value = graph.value(id);
            value.declared_type.as_ref()?.opaque_type()?;
            value.name.clone()
        })
        .collect::<Vec<_>>();
    ensure!(
        !names.is_empty(),
        "Parakeet predictor exposes no carried state"
    );
    let out_names = names
        .iter()
        .map(|name| {
            name.strip_prefix("past_")
                .map(|suffix| format!("present_{suffix}"))
                .with_context(|| format!("unexpected Parakeet carry name {name:?}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let owner = BundleOwner::new();
    let owners = names
        .iter()
        .map(|name| (name.as_str(), owner.clone()))
        .collect::<Vec<_>>();
    let mut predictor = InvocationSession::new(
        graph,
        weights,
        ExecutionProviderOrder::new(cpu_allocator()),
        &owners,
    )?;
    let mut state = names
        .iter()
        .map(|name| {
            let port = predictor
                .inputs()
                .iter()
                .find(|port| port.name == *name)
                .with_context(|| format!("missing predictor state input {name}"))?;
            let InvocationType::State {
                requirements: StateRequirements::Bundle(bundle),
                ..
            } = &port.kind
            else {
                anyhow::bail!("Parakeet predictor input {name} is not a tensor bundle")
            };
            let fields = bundle
                .fields
                .iter()
                .map(|field| {
                    // The predictor's only symbolic axis is the singleton request batch.
                    let shape = field
                        .shape
                        .iter()
                        .map(|dim| dim.as_static().unwrap_or(1))
                        .collect();
                    Ok((field.name.as_str(), Tensor::zeros(field.dtype, shape)?))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(predictor.initial_fields(name, fields)?)
        })
        .collect::<Result<Vec<_>>>()?;
    let row_bytes = width
        .checked_mul(4)
        .context("Parakeet encoder row width overflows")?;
    let mut previous = blank;
    let mut token_ids = Vec::new();
    let mut frame = 0usize;
    for _ in 0..advance.step_budget(valid)? {
        if frame >= valid {
            break;
        }
        let start = frame * row_bytes;
        let acoustic = Tensor::from_raw(
            DataType::Float32,
            vec![1, 1, width],
            &encoded.as_bytes()[start..start + row_bytes],
        )?;
        let ids = Tensor::from_i64(&[1, 1], &[previous])?;
        let bindings = names
            .iter()
            .zip(&state)
            .map(|(name, value)| (name.as_str(), value))
            .collect::<Vec<_>>();
        let result = predictor.invoke(
            &[("encoder_frame", &acoustic), ("decoder_input_ids", &ids)][..],
            &bindings,
        )?;
        let logits = result.tensor("logits")?;
        let [1, 1, 1, lanes] = *logits.shape.as_slice() else {
            anyhow::bail!(
                "expected one Parakeet predictor logit row, got {:?}",
                logits.shape
            );
        };
        ensure!(
            lanes >= vocab && logits.dtype == DataType::Float32,
            "Parakeet logits do not match the vocabulary"
        );
        let logits = logits.to_vec_f32();
        previous = i64::try_from(argmax(&logits[..vocab])?)?;
        if previous != blank {
            token_ids.push(u32::try_from(previous)?);
        }
        let step = advance.frames(previous == blank, &logits[vocab..])?;
        frame = frame
            .checked_add(step)
            .context("Parakeet frame position overflows; check the duration table")?;
        state = out_names
            .iter()
            .map(|name| {
                result
                    .state(name)
                    .cloned()
                    .with_context(|| format!("read Parakeet decoder state {name}"))
            })
            .collect::<Result<Vec<_>>>()?;
    }
    ensure!(
        frame >= valid,
        "Parakeet decoding exhausted its step budget before the last frame; use a shorter or clearer clip"
    );
    println!("{}", parakeet::tokenizer(checkpoint)?.decode(&token_ids)?);
    Ok(())
}

fn main() -> Result<()> {
    std::thread::Builder::new()
        .name("parakeet-transducer".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(run)
        .context("start the Parakeet transducer worker")?
        .join()
        .map_err(|_| anyhow::anyhow!("Parakeet transducer worker panicked"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rnnt_advances_on_blank_or_cap_and_resets_the_count() {
        let mut advance = Advance::Rnnt {
            cap: NonZeroUsize::new(2).unwrap(),
            symbols: 0,
        };
        for (blank, expected) in [(false, 0), (false, 1), (false, 0), (true, 1), (false, 0)] {
            assert_eq!(advance.frames(blank, &[]).unwrap(), expected);
        }
    }

    #[test]
    fn tdt_uses_duration_values_and_only_forces_progress_for_blank() {
        let mut advance = Advance::Tdt(vec![0, 3]);
        assert_eq!(advance.frames(false, &[2., 1.]).unwrap(), 0);
        assert_eq!(advance.frames(true, &[2., 1.]).unwrap(), 1);
        assert_eq!(advance.frames(false, &[1., 2.]).unwrap(), 3);
        assert!(advance.frames(false, &[1.]).is_err());
    }
}

//! Resolve the two public program roles before opening either graph.
use super::*;
use crate::pipeline::program::ProgramRuntime;
use nxrt_metadata::program::{
    Dim, Dtype, Family, Interface, Names, Program, Publication, feedback::validate_successors,
};
use nxrt_session::Tensor;
use std::sync::Arc;

pub(crate) const CONTRACT: &str = "pkg.nxrt.speech.encoder_decoder@1";

pub(crate) struct Roles {
    pub(crate) profile: Profile,
    encoder: String,
    tokenizer: String,
    classes: usize,
    eos: u32,
    seeds: Names<(nxrt_ir::DataType, Vec<usize>)>,
}

fn input<'a>(p: &'a Program, key: &str, dtype: Dtype, rank: usize) -> Result<&'a [Dim]> {
    let x = p
        .inputs
        .get(key)
        .with_context(|| format!("declare speech input {key}"))?;
    ensure!(
        x.default.is_none() && x.dtype == dtype && x.shape.len() == rank,
        "bind required {key} with {dtype:?} and rank {rank}"
    );
    Ok(&x.shape)
}

fn output<'a>(p: &'a Program, key: &str, dtype: Dtype, rank: usize) -> Result<&'a [Dim]> {
    let y = p
        .outputs
        .get(key)
        .with_context(|| format!("declare speech output {key}"))?;
    ensure!(
        y.dtype == dtype
            && y.shape.len() == rank
            && !y.optional
            && y.family == Family::Materialized
            && y.protocol.is_none(),
        "emit required {key} with {dtype:?} and rank {rank}"
    );
    Ok(&y.shape)
}

impl Roles {
    pub(crate) fn read(view: &Interface, programs: &Names<Program>) -> Result<Self> {
        ensure!(
            view.contract.as_deref() == Some(CONTRACT)
                && view.inputs.is_none()
                && view.outputs.is_none(),
            "bind {CONTRACT} by encode and decode roles"
        );
        let roles = view
            .programs
            .as_ref()
            .filter(|r| r.len() == 2)
            .context("bind exactly encode and decode roles")?;
        let role = |name: &str| -> Result<_> {
            let key = roles
                .get(name)
                .with_context(|| format!("bind speech role {name}"))?;
            let p = programs
                .get(key)
                .with_context(|| format!("missing speech program {key}"))?;
            ensure!(
                p.publication == Publication::CommitOnly,
                "use committed results for {name}"
            );
            Ok((key.clone(), p))
        };
        let (encoder, encode) = role("encode")?;
        let (decoder, decode) = role("decode")?;
        let mut parameters = view
            .parameters
            .clone()
            .context("supply paired speech parameters")?;
        let mut take = |name: &str| {
            parameters
                .remove(name)
                .with_context(|| format!("declare paired speech {name}"))
        };
        let tokenizer: String = serde_json::from_value(take("tokenizer")?)?;
        let classes = serde_json::from_value(take("vocab_size")?)?;
        let eos = serde_json::from_value(take("eos")?)?;
        ensure!(
            parameters
                .insert("decode_program".into(), decoder.into())
                .is_none(),
            "select the decoder only through programs.decode"
        );
        let profile: Profile = serde_json::from_value(serde_json::to_value(parameters)?)?;
        profile.validate(classes, eos).map_err(anyhow::Error::msg)?;
        ensure!(
            encode.body.iter().any(|step| {
                matches!(step, nxrt_metadata::program::Step::Invoke(call) if call.component == profile.alignment.component)
            }),
            "bind the timing component {:?} in the encode role", profile.alignment.component
        );
        let Epoch::Tensors { feedback } = &profile.epoch else {
            anyhow::bail!("bind explicit tensor feedback for paired programs")
        };
        ensure!(
            encode.inputs.len() == 1 && decode.inputs.len() == 2 + feedback.len(),
            "supply only features to encode and tokens, conditioning and feedback to decode"
        );
        let features = input(encode, "input_features", Dtype::Float32, 3)?;
        let memory = output(encode, "last_hidden_state", Dtype::Float32, 3)?;
        let ctc = output(encode, "word_timestamp_logits", Dtype::Float32, 3)?;
        let boundaries = output(encode, "word_boundary_logits", Dtype::Float32, 3)?;
        let ids = input(decode, "input_ids", Dtype::Int64, 2)?;
        let hidden = input(decode, "encoder_hidden_states", Dtype::Float32, 3)?;
        let logits = output(decode, "logits", Dtype::Float32, 3)?;
        ensure!(
            [features, memory, ctc, boundaries, ids, hidden, logits]
                .iter()
                .all(|s| matches!(s[0], Dim::Symbol(_) | Dim::Fixed(1))),
            "use batch size one for paired speech"
        );
        ensure!(
            features[2] == Dim::Fixed(profile.frontend.feature_size.try_into()?)
                && ctc[2] == Dim::Fixed(profile.alignment.classes.try_into()?)
                && boundaries[2] == Dim::Fixed(2)
                && logits[2] == Dim::Fixed(classes.try_into()?),
            "speech feature, timing or vocabulary width disagrees with the profile"
        );
        if let (Dim::Fixed(x), Dim::Fixed(y)) = (&memory[2], &hidden[2]) {
            ensure!(x == y, "match encoder and decoder conditioning widths");
        }
        validate_successors(decode, feedback.keys().map(|k| (k, k)))?;
        let mut seeds = Names::new();
        for (name, &axis) in feedback {
            ensure!(
                !matches!(
                    name.as_str(),
                    "input_ids" | "encoder_hidden_states" | "logits"
                ),
                "bind distinct speech feedback {name}"
            );
            let x = decode
                .inputs
                .get(name)
                .with_context(|| format!("declare feedback input {name}"))?;
            let y = output(decode, name, x.dtype, x.shape.len())?;
            ensure!(
                axis < x.shape.len() && x.default.is_none(),
                "select a valid empty axis for {name}"
            );
            let mut seed = Vec::new();
            for (i, (before, after)) in x.shape.iter().zip(y).enumerate() {
                match (before, after) {
                    (Dim::Symbol(_), Dim::Symbol(_)) if i == axis => seed.push(0),
                    (Dim::Fixed(n), Dim::Fixed(m)) if i != axis && n == m && *n > 0 => {
                        seed.push(usize::try_from(*n)?)
                    }
                    _ => anyhow::bail!(
                        "declare one empty axis and invariant payload dimensions on {name}"
                    ),
                }
            }
            seeds.insert(
                name.clone(),
                (crate::application::feedback_dtype(name, x.dtype)?, seed),
            );
        }
        Ok(Self {
            profile,
            encoder,
            tokenizer,
            classes,
            eos,
            seeds,
        })
    }
}

type Values = Names<Arc<Tensor>>;

pub(super) struct Native {
    runtime: ProgramRuntime,
    resources: crate::EngineResources,
    owner: Arc<()>,
    encoder: String,
    seeds: Names<(nxrt_ir::DataType, Vec<usize>)>,
}

fn take(result: &mut Values, name: &str) -> Result<Value> {
    let tensor = result
        .remove(name)
        .with_context(|| format!("missing speech output {name}"))?;
    let tensor = match Arc::try_unwrap(tensor) {
        Ok(t) => t,
        Err(t) => t.try_clone()?,
    };
    crate::pipeline::native_tensor_to_value("speech", name, tensor)
}

impl Roles {
    pub(crate) fn bind(
        self,
        product: &nxrt_model_io::program::Product,
        prepare: impl FnOnce(&[&str]) -> Result<ProgramRuntime>,
        resources: crate::EngineResources,
    ) -> Result<SpeechModel> {
        let load = |path: &str| -> Result<_> {
            let asset = product
                .assets()
                .get(path)
                .with_context(|| format!("include speech tokenizer {path}"))?;
            Ok(Tokenizer::from_json_bytes(asset.as_slice(), path)?)
        };
        let tokenizer = load(&self.tokenizer)?;
        let alignment = load(&self.profile.alignment.tokenizer)?;
        ensure!(
            tokenizer.contiguous_token_id_prefix_len() >= self.classes,
            "text tokenizer cannot decode the declared vocabulary"
        );
        ensure!(
            alignment.token_id("▁") == Some(self.profile.alignment.blank),
            "alignment blank does not match tokenizer"
        );
        let frontend = nxrt_preprocess::audio::SpeechFrontend::new(&self.profile.frontend)?;
        let runtime = prepare(&[&self.encoder, &self.profile.decode_program])?;
        Ok(SpeechModel {
            programs: Programs::Native(Box::new(Native {
                runtime,
                resources,
                owner: Arc::new(()),
                encoder: self.encoder,
                seeds: self.seeds,
            })),
            profile: self.profile,
            frontend,
            tokenizer,
            alignment,
            eos: self.eos,
            classes: self.classes,
        })
    }
}

impl Native {
    pub(super) fn encode(
        &mut self,
        profile: &Profile,
        mel: &[f32],
        frames: usize,
    ) -> Result<EncodedAudio> {
        let features = self
            .runtime
            .allocator()
            .from_f32(&[1, frames, profile.frontend.feature_size], mel)?;
        let mut result = self
            .runtime
            .run(
                &self.encoder,
                [("input_features".into(), features)].into(),
                crate::application::finite_budget(&self.resources),
                &|| false,
            )?
            .values;
        let hidden = result
            .remove("last_hidden_state")
            .context("missing acoustic memory")?;
        let steps = frames.div_ceil(profile.subsampling_factor);
        ensure!(
            matches!(hidden.shape.as_slice(),[1,t,_] if *t==steps),
            "expected {steps} acoustic rows, got {:?}",
            hidden.shape
        );
        let ctc = take(&mut result, "word_timestamp_logits")?;
        let boundaries = take(&mut result, "word_boundary_logits")?;
        ensure!(
            ctc.shape() == [1, steps as i64, profile.alignment.classes as i64]
                && boundaries.shape() == [1, frames as i64, 2],
            "check speech timing head dimensions for {frames} frames"
        );
        Ok(EncodedAudio {
            source: Source::Native {
                owner: self.owner.clone(),
                hidden,
            },
            ctc,
            boundaries,
            frames,
        })
    }

    pub(super) fn check(&self, owner: &Arc<()>) -> Result<()> {
        ensure!(
            Arc::ptr_eq(owner, &self.owner),
            "use audio from this speech model"
        );
        Ok(())
    }

    pub(super) fn start(&self) -> Result<Values> {
        let allocator = self.runtime.allocator();
        self.seeds
            .iter()
            .map(|(name, (dtype, shape))| {
                Ok((
                    name.clone(),
                    Arc::new(allocator.zeros(*dtype, shape.clone())?),
                ))
            })
            .collect()
    }

    pub(super) fn decode(
        &mut self,
        profile: &Profile,
        hidden: &Arc<Tensor>,
        feedback: &Values,
        tokens: &[i64],
    ) -> Result<(Value, Values)> {
        let ids = self
            .runtime
            .allocator()
            .from_i64(&[1, tokens.len()], tokens)?;
        let mut inputs = feedback.clone();
        inputs.insert("encoder_hidden_states".into(), hidden.clone());
        inputs.insert("input_ids".into(), Arc::new(ids));
        let mut result = self
            .runtime
            .run_shared(
                &profile.decode_program,
                inputs,
                crate::application::finite_budget(&self.resources),
                &|| false,
            )?
            .values;
        let logits = take(&mut result, "logits")?;
        let Epoch::Tensors { feedback: ports } = &profile.epoch else {
            anyhow::bail!("expected explicit speech feedback")
        };
        let mut next = Values::new();
        for (name, &axis) in ports {
            let value = result
                .remove(name)
                .with_context(|| format!("missing speech feedback {name}"))?;
            ensure!(
                value.shape[axis] <= profile.context_capacity,
                "speech feedback {name} exceeds the declared context capacity"
            );
            next.insert(name.clone(), value);
        }
        Ok((logits, next))
    }
}

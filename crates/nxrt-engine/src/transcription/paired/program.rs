//! Resolve the two public program roles before opening either graph.
use super::*;
use crate::pipeline::program::{BranchState, ProgramRuntime};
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
    feature_dtype: DataType,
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
        let float = |name: &str, dtype: Dtype| -> Result<DataType> {
            ensure!(
                matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16),
                "{name} needs a floating-point tensor"
            );
            crate::application::feedback_dtype(name, dtype)
        };
        let feature = encode
            .inputs
            .get("input_features")
            .context("declare input_features")?;
        let feature_dtype = float("input_features", feature.dtype)?;
        let features = input(encode, "input_features", feature.dtype, 3)?;
        let ctc = output(encode, "word_timestamp_logits", Dtype::Float32, 3)?;
        let boundaries = output(encode, "word_boundary_logits", Dtype::Float32, 3)?;
        let ids = input(decode, "input_ids", Dtype::Int64, 2)?;
        let scores = decode.outputs.get("logits").context("declare logits")?;
        float("logits", scores.dtype)?;
        let logits = output(decode, "logits", scores.dtype, 3)?;
        ensure!(
            features[2] == Dim::Fixed(profile.frontend.feature_size.try_into()?)
                && ctc[2] == Dim::Fixed(profile.alignment.classes.try_into()?)
                && boundaries[2] == Dim::Fixed(2)
                && logits[2] == Dim::Fixed(classes.try_into()?),
            "speech feature, timing or vocabulary width disagrees with the profile"
        );
        let mut shapes = vec![features, ctc, boundaries, ids, logits];
        let empty = Names::new();
        let feedback = match &profile.epoch {
            Epoch::Slots { mask, .. } => {
                ensure!(
                    encode.inputs.len() == 2 && decode.inputs.len() == 3,
                    "supply features and attention_mask to encode and tokens, positions and mask to decode"
                );
                let attention = input(encode, "attention_mask", Dtype::Bool, 2)?;
                let memory = output(encode, mask, Dtype::Int32, 2)?;
                let hidden = input(decode, mask, Dtype::Int32, 2)?;
                let positions = input(decode, "position_ids", Dtype::Int64, 2)?;
                ensure!(ids == positions, "match position_ids to input_ids");
                shapes.extend([attention, memory, hidden, positions]);
                &empty
            }
            Epoch::Tensors { feedback } => {
                ensure!(
                    encode.inputs.len() == 1 && decode.inputs.len() == 2 + feedback.len(),
                    "supply only features to encode and tokens, conditioning and feedback to decode"
                );
                let memory = output(encode, "last_hidden_state", Dtype::Float32, 3)?;
                let hidden = input(decode, "encoder_hidden_states", Dtype::Float32, 3)?;
                shapes.extend([memory, hidden]);
                if let (Dim::Fixed(x), Dim::Fixed(y)) = (&memory[2], &hidden[2]) {
                    ensure!(x == y, "match encoder and decoder conditioning widths");
                }
                validate_successors(decode, feedback.keys().map(|k| (k, k)))?;
                feedback
            }
        };
        ensure!(
            shapes
                .iter()
                .all(|s| matches!(s[0], Dim::Symbol(_) | Dim::Fixed(1))),
            "use batch size one for paired speech"
        );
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
            feature_dtype,
            seeds,
        })
    }
}

type Values = Names<Arc<Tensor>>;

pub(super) struct Native {
    runtime: ProgramRuntime,
    feature_dtype: DataType,
    root: Option<String>,
    resources: Arc<crate::EngineResources>,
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
    /// Validate the complete fork cut before opening any sessions. The encoder
    /// publishes acoustic state once, the decoder can only read that group.
    pub(crate) fn slot_root(
        &self,
        checked: &nxrt_metadata::program::CheckedDocument,
    ) -> Result<Option<String>> {
        use nxrt_metadata::program::{Initial, Step};
        use std::collections::BTreeSet;
        let Epoch::Slots {
            immutable_group,
            append_group,
            ..
        } = &self.profile.epoch
        else {
            return Ok(None);
        };
        let doc = checked.document();
        let members = |key: &str| -> Result<_> {
            let group = doc
                .groups
                .get(key)
                .with_context(|| format!("declare speech state group {key}"))?;
            ensure!(
                !group.members.is_empty(),
                "supply slots for speech group {key}"
            );
            Ok(group
                .members
                .iter()
                .map(String::as_str)
                .collect::<BTreeSet<_>>())
        };
        let audio = members(immutable_group)?;
        let text = members(append_group)?;
        let root = text.first().context("supply a text history slot")?;
        let all = checked.recovery_slots(root, true)?;
        ensure!(
            all == audio.union(&text).copied().collect(),
            "authorize a fork of {append_group} with exactly its acoustic dependency {immutable_group}"
        );
        for key in &all {
            let slot = &doc.state[*key];
            ensure!(
                slot.initial == Initial::Empty && slot.r#type == "pkg.nxrt.state.KVCache",
                "state.{key}: supply empty KVCache state for a fresh speech epoch"
            );
        }
        for (entry, expected, writes) in [
            (&self.encoder, &audio, &audio),
            (&self.profile.decode_program, &all, &text),
        ] {
            let mut used = BTreeSet::new();
            let mut changed = BTreeSet::new();
            for step in &doc.programs[entry].body {
                let call = match step {
                    Step::Invoke(call) => call,
                    Step::Emit(_) => continue,
                    _ => anyhow::bail!(
                        "programs.{entry}: use direct invocations and emits for a slot-backed speech epoch"
                    ),
                };
                for (key, port) in doc.components[&call.component].slots() {
                    used.insert(key.as_str());
                    if port.successor.is_some() {
                        ensure!(
                            changed.insert(key.as_str()),
                            "programs.{entry}: multiple writes to speech slot {key}"
                        );
                    }
                }
            }
            ensure!(
                used == *expected && changed == *writes,
                "programs.{entry}: bind speech slots {expected:?} and publish only {writes:?}, found {used:?} and writes {changed:?}"
            );
        }
        Ok(Some((*root).to_owned()))
    }

    pub(crate) fn bind(
        self,
        product: &nxrt_model_io::program::Product,
        prepare: impl FnOnce(&[&str], &Names<nxrt_session::state::StateOwner>) -> Result<ProgramRuntime>,
        resources: Arc<crate::EngineResources>,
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
        let checked = product
            .metadata()
            .context("bind a checked speech product")?
            .declaration();
        let root = self.slot_root(checked)?;
        let mut owners = Names::new();
        if let Some(root) = &root {
            let capacity = self.profile.required_capacity().try_into()?;
            for slot in checked.recovery_slots(root, true)? {
                owners.insert(
                    slot.to_owned(),
                    nxrt_session::state::KvOwner::dense(capacity).into(),
                );
            }
        }
        let mut runtime = prepare(&[&self.encoder, &self.profile.decode_program], &owners)?;
        // Clip length changes between drafts. Late-bound intermediate shapes
        // can escape the executor's pre-run activation estimate.
        runtime.stream_phase_activations(&self.encoder, &self.profile.decode_program)?;
        Ok(SpeechModel {
            programs: Programs::Native(Box::new(Native {
                runtime,
                feature_dtype: self.feature_dtype,
                root,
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
        let allocator = self.runtime.allocator();
        let shape = [1, frames, profile.frontend.feature_size];
        let features = if self.feature_dtype == DataType::Float32 {
            allocator.from_f32(&shape, mel)?
        } else {
            let cast = Value::from_f32_slice_as(mel, &shape.map(|n| n as i64), self.feature_dtype)?;
            allocator.from_raw(self.feature_dtype, shape.to_vec(), cast.as_raw_bytes()?)?
        };
        let mut inputs = Names::from([("input_features".into(), features)]);
        let budget = crate::application::finite_budget(&self.resources);
        let (mut result, epoch, conditioning) = match &profile.epoch {
            Epoch::Slots { mask, .. } => {
                let mut branch = self
                    .runtime
                    .fork(self.root.as_deref().context("bind speech state groups")?)?;
                inputs.insert(
                    "attention_mask".into(),
                    allocator.from_raw(DataType::Bool, vec![1, frames], &vec![1; frames])?,
                );
                let result =
                    self.runtime
                        .run_branch(&mut branch, &self.encoder, inputs, budget, &|| false)?;
                (result.values, Some(branch), mask.as_str())
            }
            Epoch::Tensors { .. } => (
                self.runtime
                    .run(&self.encoder, inputs, budget, &|| false)?
                    .values,
                None,
                "last_hidden_state",
            ),
        };
        let hidden = result
            .remove(conditioning)
            .with_context(|| format!("missing acoustic output {conditioning}"))?;
        let steps = frames.div_ceil(profile.subsampling_factor);
        ensure!(
            hidden.shape.get(..2) == Some(&[1, steps][..]),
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
                epoch,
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
        epoch: &mut Option<BranchState>,
        position: usize,
        tokens: &[i64],
    ) -> Result<(Value, Values)> {
        let ids = self
            .runtime
            .allocator()
            .from_i64(&[1, tokens.len()], tokens)?;
        let mut inputs = feedback.clone();
        inputs.insert("input_ids".into(), Arc::new(ids));
        if let Epoch::Slots { mask, .. } = &profile.epoch {
            let mut candidate = epoch
                .as_ref()
                .context("start a speech cursor from an encoded clip")?
                .clone();
            let positions = (position..position + tokens.len())
                .map(|i| i as i64)
                .collect::<Vec<_>>();
            inputs.insert(
                "position_ids".into(),
                Arc::new(
                    self.runtime
                        .allocator()
                        .from_i64(&[1, tokens.len()], &positions)?,
                ),
            );
            inputs.insert(mask.clone(), hidden.clone());
            let mut result = self
                .runtime
                .run_branch_shared(
                    &mut candidate,
                    &profile.decode_program,
                    inputs,
                    crate::application::finite_budget(&self.resources),
                    &|| false,
                )?
                .values;
            let logits = take(&mut result, "logits")?;
            *epoch = Some(candidate);
            return Ok((logits, Values::new()));
        }
        inputs.insert("encoder_hidden_states".into(), hidden.clone());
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

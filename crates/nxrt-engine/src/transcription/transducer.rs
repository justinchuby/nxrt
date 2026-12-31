//! Frame-synchronous greedy transducers. The encoder consumes a complete
//! context including lookahead. Only the declared hop advances the clock.
mod stream;
use crate::managed::{ManagedEntrypoint, ManagedLoadOptions, ManagedWorkflow, ProgramState};
use crate::pipeline::PipelineTensors;
use anyhow::{Context, Result, ensure};
use nxrt_metadata::{TensorDimension::Fixed, WorkflowInputSource, WorkflowSpec};
use nxrt_model_io::{InspectedPackage, Value};
use serde::{Deserialize, Serialize};
pub use stream::{Request, Step};

pub const ID: &str = "pkg.nxrt.speech.transducer";

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Feedback {
    MatchingZero,
}

/// Version one advances at most once per encoded frame. Skip IDs leave
/// prediction history unchanged. Silent IDs advance history without text.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub sample_rate: u32,
    pub window: usize,
    pub hop: usize,
    pub reflect: usize,
    pub flush: usize,
    pcm: String,
    frames: String,
    feedback: Feedback,
    predictor: String,
    history: String,
    seed: Vec<i64>,
    prediction: String,
    joiner: String,
    frame: String,
    context: String,
    scores: String,
    classes: u32,
    tokens: String,
    extra_rows: u32,
    skip: Vec<u32>,
    silent: Vec<u32>,
    word_marker: String,
}

fn input<'a>(w: &'a WorkflowSpec, name: &str) -> Result<&'a nxrt_metadata::TensorContract> {
    let port = w
        .inputs
        .values()
        .find(|i| matches!(&i.source,WorkflowInputSource::Application{name:n} if n==name))
        .with_context(|| format!("bind transducer input {name:?} to an application source"))?;
    ensure!(
        !port.contract.optional,
        "make transducer input {name:?} required"
    );
    Ok(&port.contract)
}
fn output<'a>(w: &'a WorkflowSpec, name: &str) -> Result<&'a nxrt_metadata::TensorContract> {
    let port = w
        .outputs
        .get(name)
        .with_context(|| format!("declare transducer output {name:?}"))?;
    ensure!(
        port.contract.padding.is_empty()
            && port.contract.dtype == "float32"
            && matches!(
                port.family,
                nxrt_metadata::WorkflowOutputFamily::Materialized
            ),
        "emit {name:?} as an unpadded float32 materialized tensor"
    );
    Ok(&port.contract)
}
impl Profile {
    pub(crate) fn read(m: &nxrt_metadata::InferenceMetadata) -> Result<Self> {
        let ext = m
            .extensions
            .get(ID)
            .context("declare the transducer extension")?;
        ensure!(
            ext.version == "1",
            "unsupported transducer version {:?}, use version 1",
            ext.version
        );
        let p: Self = serde_json::from_value(serde_json::to_value(&ext.config)?)
            .context("bind transducer window, programs, token roles and feedback")?;
        ensure!(
            p.sample_rate > 0
                && p.hop > 0
                && p.hop <= p.window
                && p.reflect <= p.window / 2
                && p.window <= i64::MAX as usize
                && p.flush.checked_add(p.window).is_some(),
            "require positive rate and hop, hop <= window, reflection <= half the window and representable padding, got {}/{}/{}/{}/{}",
            p.sample_rate,
            p.hop,
            p.window,
            p.reflect,
            p.flush
        );
        ensure!(
            !p.seed.is_empty()
                && !p.skip.is_empty()
                && !p.tokens.is_empty()
                && !p.word_marker.is_empty()
                && p.classes > 1
                && p.skip.len() < p.classes as usize
                && p.skip.iter().chain(&p.silent).all(|&i| i < p.classes)
                && p.silent
                    .iter()
                    .chain(&p.skip)
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    == p.silent.len() + p.skip.len()
                && p.skip.len() + p.silent.len() < p.classes as usize
                && p.classes.checked_add(p.extra_rows).is_some(),
            "supply prediction history, vocabulary, word marker and distinct in-range skip and silent roles for {} classes",
            p.classes
        );
        let pipeline = m
            .pipeline
            .as_ref()
            .context("declare transducer workflow programs")?;
        let enc = &pipeline.workflow;
        let predict = pipeline
            .selected_workflow(Some(&p.predictor))
            .map_err(anyhow::Error::msg)?
            .program;
        let join = pipeline
            .selected_workflow(Some(&p.joiner))
            .map_err(anyhow::Error::msg)?
            .program;
        let pcm = input(enc, &p.pcm)?;
        ensure!(
            pcm.dtype == "float32" && pcm.shape == [Fixed(p.window as i64)] && p.pcm != p.frames,
            "bind {:?} to a float32 [{}] input distinct from the encoded frames",
            p.pcm,
            p.window
        );
        for i in enc.inputs.values() {
            let WorkflowInputSource::Application { name } = &i.source else {
                anyhow::bail!("supply only application PCM and explicit matching encoder feedback")
            };
            if name == &p.pcm {
                continue;
            }
            let carry = enc
                .outputs
                .get(name)
                .with_context(|| format!("emit feedback {name:?} under its application name"))?;
            ensure!(
                name != &p.frames
                    && carry.contract.dtype == i.contract.dtype
                    && carry.contract.shape.len() == i.contract.shape.len()
                    && i.contract
                        .shape
                        .iter()
                        .zip(&carry.contract.shape)
                        .all(|(d, o)| matches!(d,Fixed(n) if *n>=0)
                            && (!matches!(o, Fixed(_)) || d == o)),
                "feedback {name:?} needs a concrete input shape and matching output type and dimensions"
            );
        }
        let frames = output(enc, &p.frames)?;
        let history = input(predict, &p.history)?;
        let pred = output(predict, &p.prediction)?;
        let frame = input(join, &p.frame)?;
        let context = input(join, &p.context)?;
        let scores = output(join, &p.scores)?;
        ensure!(
            predict.inputs.len() == 1
                && history.dtype == "int64"
                && history.shape == [Fixed(1), Fixed(p.seed.len() as i64)],
            "bind predictor {:?} to int64 [1,{}] matching the seed",
            p.history,
            p.seed.len()
        );
        ensure!(
            join.inputs.len() == 2
                && p.frame != p.context
                && frame.dtype == "float32"
                && context.dtype == "float32"
                && pred.shape == context.shape
                && matches!(frames.shape.as_slice(),[Fixed(1),_,Fixed(width)] if *width>0 && frame.shape==[Fixed(1),Fixed(*width)])
                && scores.shape == [Fixed(1), Fixed(i64::from(p.classes))],
            "match encoder [1,time,width] and prediction to joiner inputs {:?} and {:?}, emit [1,{}] scores",
            p.frame,
            p.context,
            p.classes
        );
        Ok(p)
    }

    pub(crate) fn bind(
        self,
        source: InspectedPackage,
        options: ManagedLoadOptions,
    ) -> Result<Transducer> {
        let table = source.text_artifact(&self.tokens, "transducer indexed vocabulary")?;
        let mut tokens = super::acoustic::table(&table, self.classes + self.extra_rows)?.tokens;
        tokens.truncate(self.classes as usize);
        for token in &mut tokens {
            *token = token.replace(&self.word_marker, " ");
        }
        let [encoder, predictor, joiner]: [_; 3] = ManagedWorkflow::bind_inspected_group(
            source,
            &[
                ManagedEntrypoint::new(None),
                ManagedEntrypoint::new(Some(&self.predictor)),
                ManagedEntrypoint::new(Some(&self.joiner)),
            ],
            options,
        )?
        .try_into()
        .ok()
        .context("bind all three transducer programs")?;
        Ok(Transducer {
            encoder,
            predictor,
            joiner,
            tokens,
            profile: self,
        })
    }
}

pub struct Transducer {
    encoder: ManagedWorkflow,
    predictor: ManagedWorkflow,
    joiner: ManagedWorkflow,
    tokens: Vec<String>,
    profile: Profile,
}
struct Cursor {
    encoder: ProgramState,
    predictor: ProgramState,
    joiner: ProgramState,
    carry: PipelineTensors,
    history: Vec<i64>,
    prediction: Value,
    blanks: usize,
    visible: bool,
}
impl Transducer {
    pub fn profile(&self) -> &Profile {
        &self.profile
    }
    fn predict(&mut self, state: &mut ProgramState, history: &[i64]) -> Result<Value> {
        let p = &self.profile;
        let y = Value::from_slice_i64(history, &[1, history.len() as i64])?;
        self.predictor
            .run_program(state, PipelineTensors::from([(p.history.clone(), y)]))?
            .into_tensors()
            .remove(&p.prediction)
            .with_context(|| format!("predictor omitted {:?}, check its emit step", p.prediction))
    }
    fn start(&mut self) -> Result<Cursor> {
        let history = self.profile.seed.clone();
        let mut predictor = self.predictor.start_program()?;
        let prediction = self.predict(&mut predictor, &history)?;
        Ok(Cursor {
            encoder: self.encoder.start_program()?,
            predictor,
            joiner: self.joiner.start_program()?,
            carry: self.encoder.initial_feedback()?,
            history,
            prediction,
            blanks: 0,
            visible: false,
        })
    }

    fn advance(
        &mut self,
        c: &mut Cursor,
        pcm: &[f32],
        request: &Request,
        cancelled: impl Fn() -> bool,
    ) -> Result<String> {
        let p = &self.profile;
        let mut inputs = std::mem::take(&mut c.carry);
        inputs.insert(
            p.pcm.clone(),
            Value::from_slice_f32(pcm, &[pcm.len() as i64])?,
        );
        let mut out = self
            .encoder
            .run_program(&mut c.encoder, inputs)?
            .into_tensors();
        let frames = out
            .remove(&p.frames)
            .with_context(|| format!("encoder omitted {:?}, check emit conditions", p.frames))?;
        for i in self
            .encoder
            .assets()
            .directory
            .spec
            .workflow
            .inputs
            .values()
        {
            let WorkflowInputSource::Application { name } = &i.source else {
                continue;
            };
            if *name == p.pcm {
                continue;
            }
            let v = out
                .remove(name)
                .with_context(|| format!("missing encoder feedback {name:?}, emit every step"))?;
            ensure!(
                v.shape().len() == i.contract.shape.len()
                    && v.shape()
                        .iter()
                        .zip(&i.contract.shape)
                        .all(|(n, d)| Fixed(*n) == *d),
                "feedback {name:?} changed shape to {:?}, restore declared dimensions",
                v.shape()
            );
            c.carry.insert(name.clone(), v);
        }
        let [1, _, width] = frames.shape() else {
            anyhow::bail!("expected encoder [1,time,width], got {:?}", frames.shape())
        };
        ensure!(*width > 0, "encoder width must be positive");
        let mut text = String::new();
        for row in frames.as_slice_f32()?.chunks_exact(*width as usize) {
            if cancelled() {
                break;
            }
            let p = &self.profile;
            let frame = Value::from_slice_f32(row, &[1, *width])?;
            let pred = c
                .prediction
                .try_alias_clone()
                .unwrap_or_else(|| c.prediction.clone_owned())?;
            let input =
                PipelineTensors::from([(p.frame.clone(), frame), (p.context.clone(), pred)]);
            let scores = self
                .joiner
                .run_program(&mut c.joiner, input)?
                .into_tensors()
                .remove(&p.scores)
                .with_context(|| format!("joiner omitted {:?}, check its emit step", p.scores))?;
            let values = scores.as_slice_f32()?;
            ensure!(
                values.len() == self.tokens.len() && values.iter().all(|x| x.is_finite()),
                "joiner needs {} finite scores, got {} values",
                self.tokens.len(),
                values.len()
            );
            let mut best = 0;
            for i in 1..values.len() {
                if values[i] > values[best] {
                    best = i
                }
            }
            if p.skip.contains(&(best as u32)) {
                c.blanks = c.blanks.saturating_add(1);
                continue;
            }
            c.history.rotate_left(1);
            *c.history
                .last_mut()
                .context("declare a nonempty predictor seed")? = best as i64;
            if !p.silent.contains(&(best as u32)) {
                append(
                    &mut text,
                    &self.tokens[best],
                    &mut c.visible,
                    request
                        .line_break_after
                        .is_some_and(|g| c.blanks >= g.get()),
                    request.output.bytes.get(),
                )?;
                c.blanks = 0;
            }
            c.prediction = self.predict(&mut c.predictor, &c.history)?;
        }
        Ok(text)
    }
}

fn append(
    text: &mut String,
    token: &str,
    visible: &mut bool,
    gap: bool,
    limit: usize,
) -> Result<()> {
    let token = if !*visible || gap {
        token.trim_start_matches(' ')
    } else {
        token
    };
    if token.is_empty() {
        return Ok(());
    }
    let newline = gap && *visible;
    let count = token.len() + usize::from(newline);
    ensure!(
        count <= limit.saturating_sub(text.len()),
        "transducer step exceeds {limit} UTF-8 bytes, raise the output limit"
    );
    text.try_reserve_exact(count)
        .context("allocate transducer text for one step")?;
    if newline {
        text.push('\n');
    }
    text.push_str(token);
    *visible = true;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deltas_preserve_boundaries_and_limit_utf8_bytes() -> Result<()> {
        let mut visible = false;
        let mut step = String::new();
        append(&mut step, " ", &mut visible, true, 5)?;
        append(&mut step, "  初", &mut visible, true, 5)?;
        assert_eq!(step, "初");
        assert!(append(&mut step, "文", &mut visible, false, 5).is_err());
        assert_eq!(step, "初");
        step.clear();
        append(&mut step, " 字", &mut visible, true, 4)?;
        assert_eq!(step, "\n字");
        Ok(())
    }
}

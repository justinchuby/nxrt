//! Frame-synchronous greedy transducers. The encoder consumes a complete
//! context including lookahead. Only the declared hop advances the clock.
mod stream;
use crate::pipeline::program::ProgramRuntime;
use anyhow::{Context, Result, ensure};
use nxrt_metadata::program::{Dim::Fixed, Dtype, Family, Interface, Names, Program};
use nxrt_session::Tensor;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
pub use stream::{Request, Step};

pub(crate) const CONTRACT: &str = "pkg.nxrt.speech.transducer@1";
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
    #[serde(skip_deserializing)]
    encoder: String,
    #[serde(skip_deserializing)]
    predictor: String,
    #[serde(skip)]
    feedback_shapes: Names<(nxrt_ir::DataType, Vec<usize>)>,
    history: String,
    seed: Vec<i64>,
    prediction: String,
    #[serde(skip_deserializing)]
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

fn input<'a>(w: &'a Program, name: &str) -> Result<&'a nxrt_metadata::program::Input> {
    let port = w
        .inputs
        .get(name)
        .with_context(|| format!("bind transducer input {name:?}"))?;
    ensure!(
        port.default.is_none(),
        "make transducer input {name:?} required"
    );
    Ok(port)
}
fn output<'a>(w: &'a Program, name: &str) -> Result<&'a nxrt_metadata::program::Output> {
    let port = w
        .outputs
        .get(name)
        .with_context(|| format!("declare transducer output {name:?}"))?;
    ensure!(
        !port.optional && port.dtype == Dtype::Float32 && port.family == Family::Materialized,
        "emit {name:?} as a required float32 materialized tensor"
    );
    Ok(port)
}
impl Profile {
    pub(crate) fn read(view: &Interface, programs: &Names<Program>) -> Result<Self> {
        ensure!(
            view.contract.as_deref() == Some(CONTRACT),
            "select {CONTRACT}"
        );
        let roles = view
            .programs
            .as_ref()
            .context("bind encode, predict and join programs")?;
        let role = |name: &str| -> Result<_> {
            let key = roles
                .get(name)
                .with_context(|| format!("bind transducer role {name}"))?;
            let program = programs
                .get(key)
                .with_context(|| format!("bind {name} to a public program, got {key}"))?;
            ensure!(
                program
                    .outputs
                    .values()
                    .all(|out| out.family == Family::Materialized),
                "use materialized outputs for transducer role {name}"
            );
            Ok((key.clone(), program))
        };
        let mut p: Self = serde_json::from_value(serde_json::to_value(&view.parameters)?)
            .context("bind transducer window, token roles and feedback")?;
        let (encoder, enc) = role("encode")?;
        let (predictor, predict) = role("predict")?;
        let (joiner, join) = role("join")?;
        ensure!(roles.len() == 3, "bind only encode, predict and join roles");
        p.encoder = encoder;
        p.predictor = predictor;
        p.joiner = joiner;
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
        let pcm = input(enc, &p.pcm)?;
        ensure!(
            pcm.dtype == Dtype::Float32
                && pcm.shape == [Fixed(p.window as u64)]
                && p.pcm != p.frames,
            "bind {:?} to a float32 [{}] input distinct from the encoded frames",
            p.pcm,
            p.window
        );
        for (name, port) in &enc.inputs {
            if name == &p.pcm {
                continue;
            }
            let carry = enc
                .outputs
                .get(name)
                .with_context(|| format!("emit feedback {name:?} under its application name"))?;
            ensure!(
                name != &p.frames
                    && port.default.is_none()
                    && !carry.optional
                    && carry.dtype == port.dtype
                    && carry.shape.len() == port.shape.len(),
                "require matching feedback ports for {name:?}"
            );
            let shape = port
                .shape
                .iter()
                .zip(&carry.shape)
                .map(|(d, o)| {
                    let Fixed(n) = d else {
                        anyhow::bail!("feedback {name:?} requires concrete dimensions")
                    };
                    ensure!(
                        !matches!(o, Fixed(_)) || d == o,
                        "feedback {name:?} changes shape from {d:?} to {o:?}"
                    );
                    Ok(usize::try_from(*n)?)
                })
                .collect::<Result<Vec<_>>>()?;
            p.feedback_shapes.insert(
                name.clone(),
                (crate::application::feedback_dtype(name, port.dtype)?, shape),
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
                && history.dtype == Dtype::Int64
                && history.shape == [Fixed(1), Fixed(p.seed.len() as u64)],
            "bind predictor {:?} to int64 [1,{}] matching the seed",
            p.history,
            p.seed.len()
        );
        ensure!(
            join.inputs.len() == 2
                && p.frame != p.context
                && frame.dtype == Dtype::Float32
                && context.dtype == Dtype::Float32
                && pred.shape == context.shape
                && matches!(frames.shape.as_slice(),[Fixed(1),_,Fixed(width)] if *width>0 && frame.shape==[Fixed(1),Fixed(*width)])
                && scores.shape == [Fixed(1), Fixed(u64::from(p.classes))],
            "match encoder [1,time,width] and prediction to joiner inputs {:?} and {:?}, emit [1,{}] scores",
            p.frame,
            p.context,
            p.classes
        );
        Ok(p)
    }

    pub(crate) fn bind(
        self,
        product: &nxrt_model_io::program::Product,
        prepare: impl FnOnce(&[&str]) -> Result<ProgramRuntime>,
        resources: crate::EngineResources,
    ) -> Result<Transducer> {
        let bytes = product
            .assets()
            .get(&self.tokens)
            .with_context(|| format!("include transducer vocabulary {:?}", self.tokens))?;
        let table = std::str::from_utf8(bytes.as_slice())
            .context("encode transducer vocabulary as UTF-8")?;
        let mut tokens = super::acoustic::table(table, self.classes + self.extra_rows)?.tokens;
        tokens.truncate(self.classes as usize);
        for token in &mut tokens {
            *token = token.replace(&self.word_marker, " ");
        }
        let runtime = prepare(&[&self.encoder, &self.predictor, &self.joiner])?;
        Ok(Transducer {
            runtime,
            resources,
            tokens,
            profile: self,
        })
    }
}

pub struct Transducer {
    runtime: ProgramRuntime,
    resources: crate::EngineResources,
    tokens: Vec<String>,
    profile: Profile,
}
struct Cursor {
    carry: Names<Arc<Tensor>>,
    history: Vec<i64>,
    prediction: Arc<Tensor>,
    blanks: usize,
    visible: bool,
}
impl Transducer {
    pub fn profile(&self) -> &Profile {
        &self.profile
    }
    fn predict(&mut self, history: &[i64], cancelled: &dyn Fn() -> bool) -> Result<Arc<Tensor>> {
        let p = &self.profile;
        let y = self
            .runtime
            .allocator()
            .from_i64(&[1, history.len()], history)?;
        self.runtime
            .run(
                &p.predictor,
                Names::from([(p.history.clone(), y)]),
                crate::application::finite_budget(&self.resources),
                cancelled,
            )?
            .values
            .remove(&p.prediction)
            .context("predictor omitted prediction")
    }
    fn start(&mut self) -> Result<Cursor> {
        let history = self.profile.seed.clone();
        let allocator = self.runtime.allocator();
        let carry = self
            .profile
            .feedback_shapes
            .iter()
            .map(|(name, (dtype, shape))| {
                Ok((
                    name.clone(),
                    Arc::new(allocator.zeros(*dtype, shape.clone())?),
                ))
            })
            .collect::<Result<_>>()?;
        let prediction = self.predict(&history, &|| false)?;
        Ok(Cursor {
            carry,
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
        let allocator = self.runtime.allocator();
        inputs.insert(
            p.pcm.clone(),
            Arc::new(allocator.from_f32(&[pcm.len()], pcm)?),
        );
        let mut out = self
            .runtime
            .run_shared(
                &p.encoder,
                inputs,
                crate::application::finite_budget(&self.resources),
                &cancelled,
            )?
            .values;
        let frames = out.remove(&p.frames).context("encoder omitted frames")?;
        for (name, (_, shape)) in &p.feedback_shapes {
            let v = out
                .remove(name)
                .with_context(|| format!("missing encoder feedback {name:?}"))?;
            ensure!(
                &v.shape == shape,
                "feedback {name:?} changed shape to {:?}, expected {shape:?}",
                v.shape
            );
            c.carry.insert(name.clone(), v);
        }
        let [1, _, width] = frames.shape.as_slice() else {
            anyhow::bail!(
                "expected encoder [1,time,width], got {:?}",
                frames.shape.as_slice()
            )
        };
        ensure!(*width > 0, "encoder width must be positive");
        let mut text = String::new();
        for row in frames
            .try_as_slice_f32()
            .context("read float32 frames")?
            .chunks_exact(*width)
        {
            if cancelled() {
                break;
            }
            let p = &self.profile;
            let frame = Arc::new(allocator.from_f32(&[1, *width], row)?);
            let input = Names::from([
                (p.frame.clone(), frame),
                (p.context.clone(), c.prediction.clone()),
            ]);
            let scores = self
                .runtime
                .run_shared(
                    &p.joiner,
                    input,
                    crate::application::finite_budget(&self.resources),
                    &cancelled,
                )?
                .values
                .remove(&p.scores)
                .context("joiner omitted scores")?;
            let values = scores
                .try_as_slice_f32()
                .context("read float32 joiner scores")?;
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
            c.prediction = self.predict(&c.history, &cancelled)?;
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

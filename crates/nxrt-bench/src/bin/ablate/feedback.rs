//! Fixed-shape state feedback for exact, independently referenced trajectories.
use super::*;
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    state: BTreeMap<String, String>,
    frames: Vec<Frame>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    #[serde(default)]
    inputs: BTreeMap<String, PathBuf>,
    outputs: BTreeMap<String, PathBuf>,
}

struct Step {
    feeds: Vec<(usize, Tensor)>,
    expected: Vec<Tensor>,
}

pub(super) struct Trajectory {
    state: Vec<(usize, usize)>,
    steps: Vec<Step>,
}

impl Trajectory {
    pub(super) fn len(&self) -> usize {
        self.steps.len()
    }

    pub(super) fn load(
        path: &Path,
        session: &InferenceSession,
        inputs: &[(&str, &Tensor)],
        outputs: &[Tensor],
    ) -> Result<Self> {
        let spec: Manifest = serde_json::from_slice(
            &std::fs::read(path)
                .with_context(|| format!("reading feedback manifest {}", path.display()))?,
        )
        .with_context(|| format!("decoding feedback manifest {}", path.display()))?;
        ensure!(
            !spec.state.is_empty() && spec.frames.len() >= 2,
            "feedback requires state and at least two frames"
        );
        ensure!(
            outputs.len() == session.outputs().len(),
            "feedback output count mismatch"
        );
        let input = |name: &str| {
            inputs
                .iter()
                .position(|(n, _)| *n == name)
                .with_context(|| format!("unknown feedback input {name}"))
        };
        let mut state = Vec::new();
        for (dest, src) in &spec.state {
            let i = input(dest)?;
            let j = session
                .outputs()
                .iter()
                .position(|m| &m.name == src)
                .with_context(|| format!("unknown feedback output {src}"))?;
            ensure!(
                inputs[i].1.dtype == outputs[j].dtype && inputs[i].1.shape == outputs[j].shape,
                "feedback {src} to {dest} needs identical dtype and shape"
            );
            state.push((i, j));
        }
        let load = |file: &Path, like: &Tensor| -> Result<Tensor> {
            let file = path.parent().unwrap_or(Path::new(".")).join(file);
            let raw = std::fs::read(&file)
                .with_context(|| format!("reading feedback tensor {}", file.display()))?;
            Tensor::from_raw(like.dtype, like.shape.clone(), &raw)
                .with_context(|| format!("feedback tensor {} has invalid size", file.display()))
        };
        let mut steps = Vec::new();
        for (index, mut frame) in spec.frames.into_iter().enumerate() {
            ensure!(
                index != 0 || frame.inputs.is_empty(),
                "frame 0 uses the ordinary model inputs"
            );
            let mut feeds = Vec::new();
            for (name, file) in frame.inputs {
                ensure!(
                    !spec.state.contains_key(&name),
                    "frame {index} cannot replace feedback input {name}"
                );
                let i = input(&name)?;
                feeds.push((i, load(&file, inputs[i].1)?));
            }
            let mut expected = Vec::new();
            for (meta, output) in session.outputs().iter().zip(outputs) {
                let file = frame
                    .outputs
                    .remove(&meta.name)
                    .with_context(|| format!("frame {index} missing output {}", meta.name))?;
                expected.push(load(&file, output)?);
            }
            ensure!(
                frame.outputs.is_empty(),
                "frame {index} has unexpected outputs {:?}",
                frame.outputs.keys()
            );
            steps.push(Step { feeds, expected });
        }
        Ok(Self { state, steps })
    }

    // Bind the EP's actual previous outputs. Only use the golden tensors
    // for validation. Never feed a reference or another arm's cache.
    pub(super) fn follow(
        &self,
        session: &mut InferenceSession,
        inputs: &[(&str, &Tensor)],
        first: Option<&[Tensor]>,
    ) -> Result<f64> {
        // Qualification has already measured frame zero. A timed sample
        // starts from the seed and releases each result after its last read.
        let mut elapsed = 0.;
        let mut current = None;
        for (index, step) in self.steps.iter().enumerate() {
            if index == 0 && first.is_none() {
                let start = Instant::now();
                current = Some(session.run(inputs)?);
                elapsed += start.elapsed().as_secs_f64() * 1000.;
            } else if index > 0 {
                let previous = current
                    .as_deref()
                    .or(first)
                    .context("missing previous feedback state")?;
                let mut bindings = inputs.to_vec();
                for &(i, j) in &self.state {
                    bindings[i].1 = &previous[j];
                }
                for (i, feed) in &step.feeds {
                    bindings[*i].1 = feed;
                }
                let start = Instant::now();
                let result = session
                    .run(&bindings)
                    .with_context(|| format!("running feedback frame {index}"))?;
                elapsed += start.elapsed().as_secs_f64() * 1000.;
                current = Some(result);
            }
            let actual = current
                .as_deref()
                .or(first)
                .context("missing feedback output")?;
            ensure!(
                actual.len() == step.expected.len(),
                "frame {index} changed output count"
            );
            for (j, (a, b)) in actual.iter().zip(&step.expected).enumerate() {
                ensure!(
                    a.dtype == b.dtype
                        && a.shape == b.shape
                        && a.try_as_host_bytes()? == b.try_as_host_bytes()?,
                    "feedback frame {index} output {j} differs in dtype, shape or bytes"
                );
            }
        }
        Ok(elapsed)
    }
}
